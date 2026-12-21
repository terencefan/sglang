import os
import torch
import triton
import triton.language as tl

_weights = {}
_bytes = 0
_seen = set()
_eligible_bytes = 0


def cache_limit():
    return max(0, int(os.environ.get("SGLANG_C550_DENSE_MIB", "3072"))) * 1024**2


def prepare(weight, scale, *, name=""):
    global _bytes, _eligible_bytes
    if os.environ.get("PD_ROLE", "").lower() == "prefill":
        return
    if os.environ.get("ELASTIC_DECODE_C550_DENSE", "1") == "0":
        return
    if os.getenv("SGLANG_C550_DENSE_AUDIT") == "1":
        print(
            f"C550 candidate name={name} shape={tuple(weight.shape)} {weight.dtype} "
            f"scale={tuple(scale.shape)} {scale.dtype} device={weight.device}",
            flush=True,
        )
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn or not weight.is_cuda:
        return
    n, k = weight.shape
    if n % 32 or k % 32 or scale.shape != (n // 32, k // 32):
        return
    if scale.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return
    key = (weight.data_ptr(), scale.data_ptr())
    if key in _weights:
        return
    size = n * k * 2
    limit = cache_limit()
    _eligible_bytes += size
    fits = _bytes + size <= limit
    if os.environ.get("SGLANG_C550_DENSE_AUDIT") == "1":
        print(
            f"C550 dense name={name} shape={n}x{k} bytes={size} eligible={_eligible_bytes} "
            f"resident={_bytes + (size if fits else 0)} cap={limit} cached={fits}",
            flush=True,
        )
    if not fits:
        return
    buf = torch.empty_like(
        weight, dtype=torch.bfloat16, memory_format=torch.contiguous_format
    )
    for i in range(0, n, 128):
        end = min(i + 128, n)
        block = weight[i:end].float().reshape((end - i) // 32, 32, k // 32, 32)
        buf[i:end].copy_(
            (block * scale[i // 32 : end // 32, None, :, None]).reshape(end - i, k)
        )
    _weights[key] = (weight, scale, buf)
    _bytes += n * k * 2
    if (n, k) not in _seen:
        print("C550 dense prepared", n, k, scale.dtype, flush=True)
        _seen.add((n, k))


@triton.jit
def _dequant(
    X,
    S,
    Y,
    M: tl.constexpr,
    K: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = i // K
    a = tl.load(X + i, row < M, 0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    s = tl.load(S + row * S0 + ((i % K) // 32) * S1, row < M, 0).to(tl.float32)
    tl.store(Y + i, a * s, row < M)


def _lookup(x, w, sw, block, path):
    if not _weights or tuple(block) != (32, 32):
        return None
    entry = _weights.get((w.data_ptr(), sw.data_ptr()))
    if entry is not None and (
        x.shape[-1] != w.shape[-1]
        or w.shape != entry[2].shape
        or w.stride() != entry[0].stride()
        or sw.stride() != entry[1].stride()
        or sw.shape != entry[1].shape
        or sw.dtype != entry[1].dtype
        or w.dtype != torch.float8_e4m3fn
        or x.device != entry[2].device
        or os.getenv("ELASTIC_DECODE_C550_DENSE") == "0"
        or os.getenv("PD_ROLE", "").lower() == "prefill"
    ):
        entry = None
    if os.getenv("SGLANG_C550_DENSE_AUDIT") == "1":
        key = (path, w.data_ptr(), sw.data_ptr(), entry is not None)
        if key not in _seen:
            print(
                f"C550 {path} shape={tuple(w.shape)} cached={entry is not None}",
                flush=True,
            )
            _seen.add(key)
    return entry


def project(x, w, sx, sw, block, dtype):
    if (
        dtype != torch.bfloat16
        or x.dtype != torch.float8_e4m3fn
        or not x.is_contiguous()
        or sx.dtype != torch.float32
        or sx.device != x.device
    ):
        return None
    entry = _lookup(x, w, sw, block, "project")
    if entry is None:
        return None
    a = x.view(-1, x.shape[-1])
    m, k = a.shape
    if sx.shape == (*x.shape[:-1], k // 32):
        sx = sx.reshape(m, k // 32)
    elif sx.shape != (m, k // 32):
        return None
    if ("project", k, w.shape[0]) not in _seen:
        print("C550 dense projection", k, w.shape[0], flush=True)
        _seen.add(("project", k, w.shape[0]))
    d = torch.empty_like(a, dtype=torch.bfloat16)
    _dequant[(triton.cdiv(m * k, 512),)](
        a.view(torch.uint8), sx, d, m, k, *sx.stride(), 512
    )
    return (d @ entry[2].T).view(*x.shape[:-1], w.shape[0])


@triton.jit
def quant_roundtrip(X, Y, nel: tl.constexpr, BLOCK: tl.constexpr, pow2: tl.constexpr):
    tile = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(X + tile, tile < nel, 0.0).to(tl.float32)
    groups = tl.reshape(v, (BLOCK // 32, 32))
    scale = tl.maximum(tl.max(tl.abs(groups), axis=1), 1e-10) / 448.0
    if pow2:
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
    q = (groups / scale[:, None]).to(tl.float8e4nv).to(tl.float32)
    tl.store(Y + tile, tl.reshape(q * scale[:, None], (BLOCK,)), tile < nel)


def from_input(x, w, sw, block, bias, pow2):
    # A row slice (e.g. a fused projection) can go straight to BLAS.
    if x.dtype != torch.bfloat16 or not (
        x.is_contiguous() or (x.ndim == 2 and x.stride(1) == 1)
    ):
        return None
    entry = _lookup(x, w, sw, block, "from_input")
    if entry is None:
        return None
    result = x.view(-1, x.shape[-1]) @ entry[2].T
    if bias is not None:
        result += bias
    if ("fused", w.shape) not in _seen:
        print("C550 dense fused input", tuple(w.shape), pow2, flush=True)
        _seen.add(("fused", w.shape))
    return result.view(*x.shape[:-1], w.shape[0])
