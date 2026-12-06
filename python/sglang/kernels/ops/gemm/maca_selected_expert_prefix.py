"""Opt-in selected-expert FP32-output staging for controlled serving bundles.

Persistent weights remain FP4. At most four selected BF16 weights are temporary
(256 MiB cap), and only small explicit Decode batches use that path.
This deliberately synchronizes CPU routing metadata and does not support graphs.
"""

import os
import weakref

import torch
import triton
import triton.language as tl

# Cache immutable weight-validation metadata only. Routing metadata is never cached.
_scale_admission = {}


def bitdecode_scale_admitted(scale):
    if (
        os.environ.get("SGLANG_METAX_FP4_BF16_BITDECODE") != "1"
        or scale.dtype != torch.uint8
    ):
        return False
    owner = scale
    while owner._base is not None:
        owner = owner._base
    try:
        version = scale._version
    except RuntimeError:
        return False  # Inference tensors cannot prove mutation invalidation.
    signature = (
        version,
        scale.data_ptr(),
        tuple(scale.shape),
        tuple(scale.stride()),
        str(scale.device),
    )
    key = (id(owner), signature[1:])
    entry = _scale_admission.get(key)
    if entry is not None and entry[0]() is owner and entry[1] == signature:
        return entry[2]
    values = scale.detach().cpu()
    admitted = (
        bool(values.numel()) and int(values.min()) >= 2 and int(values.max()) <= 252
    )

    def release(ref):
        old = _scale_admission.get(key)
        if old is not None and old[0] is ref:
            _scale_admission.pop(key, None)

    _scale_admission[key] = (weakref.ref(owner, release), signature, admitted)
    return admitted


@triton.jit(do_not_specialize=["M"])
def _mm(
    A,
    B,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    BM: tl.constexpr = 16,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 32,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + kk
        av = tl.load(
            A + m[:, None] * A0 + k[None, :] * A1,
            (m[:, None] < M) & (k[None, :] < K),
            0,
        )
        bv = tl.load(
            B + k[:, None] * B0 + n[None, :] * B1,
            (k[:, None] < K) & (n[None, :] < N),
            0,
        )
        acc = tl.dot(av, bv, acc, input_precision="ieee")
    tl.store(C + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


def fixed_order_mm(a, b, **kwargs):
    assert kwargs == {"out_dtype": torch.float32}
    assert (
        a.ndim == b.ndim == 2
        and a.dtype == b.dtype == torch.bfloat16
        and a.shape[1] == b.shape[0]
    )
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=torch.float32)
    # EP dispatch pads segments to 128 rows. Preserve BK32 accumulation order.
    bn = 128 if m >= 128 else 64
    _mm[(triton.cdiv(m, 16), triton.cdiv(n, bn))](
        a, b, out, m, n, k, *a.stride(), *b.stride(), BN=bn, num_warps=4
    )
    return out


@triton.jit
def _weight(
    B,
    S,
    W,
    N: tl.constexpr,
    K: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    E: tl.constexpr,
    UE8: tl.constexpr,
    T: tl.constexpr,
):
    x = tl.program_id(0) * T + tl.arange(0, T)
    n = x // K
    k = x % K
    mask = x < N * K
    packed = tl.load(B + E * B0 + n * B1 + (k // 2) * B2, mask, 0).to(tl.uint8)
    nibble = (packed >> ((k % 2) * 4)) & 15
    exp = (nibble >> 1) & 3
    mantissa = nibble & 1
    magnitude = tl.where(
        exp == 0,
        mantissa.to(tl.float32) * 0.5,
        (1.0 + mantissa.to(tl.float32) * 0.5) * tl.exp2(exp.to(tl.float32) - 1.0),
    )
    v = tl.where((nibble & 8) != 0, -magnitude, magnitude)
    raw = tl.load(S + E * S0 + n * S1 + (k // 32) * S2, mask, 0).to(tl.float32)
    scale = tl.exp2(raw - 127.0) if UE8 else raw
    tl.store(W + x, v * scale, mask)


@triton.jit
def _activation(
    A,
    S,
    D,
    I,
    M: tl.constexpr,
    K: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    PACKED: tl.constexpr,
    T: tl.constexpr,
):
    x = tl.program_id(0) * T + tl.arange(0, T)
    row = x // K
    k = x % K
    mask = x < M * K
    valid = tl.load(I + row, row < M, -1) >= 0
    a = tl.load(A + row * A0 + k * A1, mask & valid, 0.0).to(tl.float32)
    g = k // 128
    if PACKED:
        raw = tl.load(S + row * S0 + (g // 4) * S1, mask & valid, 0).to(tl.uint32)
        scale = tl.exp2(((raw >> ((g % 4) * 8)) & 255).to(tl.float32) - 127.0)
    else:
        scale = tl.load(S + row * S0 + g * S1, mask & valid, 0.0).to(tl.float32)
    tl.store(D + x, a * scale, mask)


def selected_segments(rows, groups):
    segments = {}
    start = 0
    length = len(rows)
    while start < length:
        expert = rows[start]
        end = start + 1
        while end < length and rows[end] == expert:
            end += 1
        if expert >= 0:
            if expert >= groups:
                raise ValueError("Expert outside weight table")
            if expert in segments:
                raise ValueError("Selected expert rows must be contiguous")
            segments[expert] = (start, end)
        start = end
    return [(expert, *segments[expert]) for expert in sorted(segments)]


# Diagnostic-only native output-row ownership. Runtime-M variant, not a serving API.


def cropped_segments(rows, groups, valid_rows):
    segments = selected_segments(rows, groups)
    if valid_rows is None:
        return [(expert, lo, hi, hi - lo) for expert, lo, hi in segments]
    if any(type(row) is not int or not 0 <= row < len(rows) for row in valid_rows):
        raise ValueError("Valid row outside padded buffer")
    positions = {}
    for row in sorted(set(valid_rows)):
        expert = rows[row]
        if expert < 0:
            raise ValueError("Valid row points at invalid expert padding")
        positions.setdefault(expert, []).append(row)
    result = []
    for expert, lo, hi in segments:
        owned = positions.get(expert, [])
        if owned and (owned[0] != lo or owned[-1] != lo + len(owned) - 1):
            raise ValueError("Valid rows must be a contiguous expert prefix")
        if owned:
            result.append((expert, lo, lo + len(owned), hi - lo))
    return result


class _Selection:
    def __init__(self, indices, owned, groups):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Selection preparation is not graph compatible")
        self.indices = indices
        self.owned = owned
        self.groups = groups
        self.remaining = 2
        self.versions = self._versions()
        valid = None if owned is None else owned.cpu().tolist()
        self.segments = cropped_segments(indices.cpu().tolist(), groups, valid)

    def _versions(self):
        result = []
        for tensor in (self.indices, self.owned):
            if tensor is None:
                result.append(None)
                continue
            try:
                result.append(tensor._version)
            except RuntimeError:
                result.append(None)
        return tuple(result)

    def consume(self, indices, owned, groups):
        if (
            self.remaining <= 0
            or indices is not self.indices
            or owned is not self.owned
            or groups != self.groups
            or self._versions() != self.versions
        ):
            raise ValueError("Selection metadata escaped its two-GEMM owner or changed")
        self.remaining -= 1
        return self.segments


def prepare_selection(indices, owned, groups):
    # Caller is the hash-admitted contiguous MoE runner. Both GEMMs receive these
    # exact tensors without intervening mutation; this object never leaves that call.
    return _Selection(indices, owned, groups)


@triton.jit
def _batch_weight(
    B,
    S,
    W,
    D,
    N: tl.constexpr,
    K: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    UE8: tl.constexpr,
    T: tl.constexpr,
):
    slot = tl.program_id(1)
    expert = tl.load(D + slot * 3)
    x = tl.program_id(0) * T + tl.arange(0, T)
    n = x // K
    k = x % K
    mask = x < N * K
    packed = tl.load(B + expert * B0 + n * B1 + (k // 2) * B2, mask, 0).to(tl.uint8)
    nibble = (packed >> ((k % 2) * 4)) & 15
    exp = (nibble >> 1) & 3
    mantissa = nibble & 1
    magnitude = tl.where(
        exp == 0,
        mantissa.to(tl.float32) * 0.5,
        (1.0 + mantissa.to(tl.float32) * 0.5) * tl.exp2(exp.to(tl.float32) - 1.0),
    )
    v = tl.where((nibble & 8) != 0, -magnitude, magnitude)
    raw = tl.load(S + expert * S0 + n * S1 + (k // 32) * S2, mask, 0).to(tl.float32)
    scale = tl.exp2(raw - 127.0) if UE8 else raw
    tl.store(W + slot * N * K + x, v * scale, mask)


@triton.jit
def _batch_mm(
    A,
    W,
    C,
    D,
    N: tl.constexpr,
    K: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr = 16,
    BK: tl.constexpr = 32,
):
    slot = tl.program_id(2)
    lo = tl.load(D + slot * 3 + 1)
    hi = tl.load(D + slot * 3 + 2)
    local = tl.program_id(0) * BM + tl.arange(0, BM)
    m = lo + local
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + kk
        av = tl.load(
            A + m[:, None] * A0 + k[None, :] * A1,
            (m[:, None] < hi) & (k[None, :] < K),
            0,
        )
        bv = tl.load(
            W + slot * N * K + n[None, :] * K + k[:, None],
            (k[:, None] < K) & (n[None, :] < N),
            0,
        )
        acc = tl.dot(av, bv, acc, input_precision="ieee")
    tl.store(
        C + m[:, None] * C0 + n[None, :] * C1, acc, (m[:, None] < hi) & (n[None, :] < N)
    )


@triton.jit
def _batch_packed_bits(
    A,
    B,
    S,
    C,
    D,
    N: tl.constexpr,
    K: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    BM: tl.constexpr = 16,
    BN: tl.constexpr = 32,
    BK: tl.constexpr = 32,
):
    slot = tl.program_id(2)
    e = tl.load(D + slot * 3)
    lo = tl.load(D + slot * 3 + 1)
    hi = tl.load(D + slot * 3 + 2)
    m = lo + tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + kk
        mask = (k[:, None] < K) & (n[None, :] < N)
        av = tl.load(
            A + m[:, None] * A0 + k[None, :] * A1,
            (m[:, None] < hi) & (k[None, :] < K),
            0,
        )
        packed = tl.load(
            B + e * B0 + n[None, :] * B1 + (k[:, None] // 2) * B2, mask, 0
        ).to(tl.uint8)
        nib = (packed >> ((k[:, None] % 2) * 4)) & 15
        ex = (nib >> 1) & 3
        ma = nib & 1
        raw = tl.load(
            S + e * S0 + n[None, :] * S1 + (k[:, None] // 32) * S2, mask, 127
        ).to(tl.int32)
        sign = (nib & 8).to(tl.int32) << 12
        bits = (
            sign
            | ((126 + ex.to(tl.int32) + raw - 127) << 7)
            | tl.where(ex == 0, 0, ma.to(tl.int32) << 6)
        )
        bits = tl.where((nib & 7) == 0, sign, bits)
        bv = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        acc = tl.dot(av, bv, acc, input_precision="ieee")
    tl.store(
        C + m[:, None] * C0 + n[None, :] * C1, acc, (m[:, None] < hi) & (n[None, :] < N)
    )


def cropped_expert_batches(segments, n, k, max_bytes=256 * (1 << 20), max_experts=4):
    if n <= 0 or k <= 0 or max_bytes < 2 * n * k or max_experts < 1:
        raise ValueError("Invalid bounded workspace geometry")
    limit = min(max_experts, max_bytes // (2 * n * k))
    batches = []
    for bn in (64, 128):
        matching = [
            (e, lo, hi)
            for e, lo, hi, padded_m in segments
            if (128 if padded_m >= 128 else 64) == bn
        ]
        for start in range(0, len(matching), limit):
            batches.append((bn, matching[start : start + limit]))
    return batches


def grouped_gemm(
    lhs,
    rhs,
    out,
    indices,
    *,
    recipe_a=None,
    recipe_b=None,
    valid_output_rows=None,
    selection_metadata=None,
):
    if recipe_a not in (None, (1, 128)) or recipe_b not in (None, (1, 32)):
        raise ValueError("Unsupported scale recipe")
    a, sa = lhs
    b, sb = rhs
    m, k = a.shape
    groups, n, packed_k = b.shape
    expected = (groups, n, k // 32)
    transposed = (groups, k // 32, n)
    if expected == transposed:
        raise ValueError("Ambiguous weight scale layout")
    if sb.shape == transposed:
        sb = sb.transpose(-1, -2)
    if indices.dtype not in (torch.int32, torch.int64) or indices.stride(0) != 1:
        raise ValueError("Expected contiguous integer expert indices")
    if a.dtype == torch.float8_e4m3fn:
        columns = (
            (k // 128 + 3) // 4
            if sa is not None and sa.dtype == torch.int32
            else k // 128
        )
        if k % 128 or sa is None or sa.shape != (m, columns):
            raise ValueError("FP8 activation scale shape disagrees with recipe")
    if "metax" not in torch.__version__:
        raise RuntimeError("Diagnostic path requires MACA")
    if (
        a.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or k % 32
        or packed_k * 2 != k
        or m % 128
    ):
        raise ValueError("Unsupported input layout")
    if b.dtype not in (torch.uint8, torch.int8) or sb.dtype not in (
        torch.uint8,
        torch.float32,
    ):
        raise ValueError("Unsupported weight encoding")
    if (
        out.shape != (m, n)
        or out.dtype not in (torch.bfloat16, torch.float32)
        or indices.shape != (m,)
    ):
        raise ValueError("Unexpected output or indices")
    if sb.shape != (groups, n, k // 32):
        raise ValueError("Unexpected weight scale shape")
    if a.dtype == torch.float8_e4m3fn and (
        sa is None or sa.ndim != 2 or sa.dtype not in (torch.int32, torch.float32)
    ):
        raise ValueError("FP8 activation scales required")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("CPU metadata staging is not graph compatible")
    if valid_output_rows is not None:  # noqa: SIM102 -- retain the validated control flow
        if (
            valid_output_rows.device != a.device
            or valid_output_rows.dtype != torch.int64
            or valid_output_rows.ndim != 1
        ):
            raise ValueError("Expected owned same-device int64 valid rows")
    if selection_metadata is None:
        valid_rows = (
            None if valid_output_rows is None else valid_output_rows.cpu().tolist()
        )
        segments = cropped_segments(indices.cpu().tolist(), groups, valid_rows)
    else:
        if type(selection_metadata) is not _Selection:
            raise ValueError("Unexpected selection scope type")
        segments = selection_metadata.consume(indices, valid_output_rows, groups)
    out.zero_()
    if not segments:
        return
    if a.dtype == torch.bfloat16:
        ad = a
    else:
        ad = torch.empty((m, k), device=a.device, dtype=torch.bfloat16)
        _activation[(triton.cdiv(m * k, 1024),)](
            a,
            sa,
            ad,
            indices,
            m,
            k,
            *a.stride(),
            *sa.stride(),
            sa.dtype == torch.int32,
            1024,
        )
    if os.environ.get("SGLANG_METAX_SELECTED_FIXED_ORDER_MM") != "1":
        raise RuntimeError("Diagnostic requires fixed-order MM")
    # Small batches occupy at most one BM16 tile per expert. Larger prefixes
    # retain the admitted sequential path. Original padded spans still choose BN.
    small = [segment for segment in segments if segment[2] - segment[1] <= 16]
    if (
        len(small) >= 4
        and os.environ.get("SGLANG_METAX_BATCHED_SELECTED_EXPERTS") == "1"
    ):
        use_bits = bitdecode_scale_admitted(sb)
        batches = cropped_expert_batches(small, n, k)
        slots = max(len(batch) for _, batch in batches)
        workspace = (
            None
            if use_bits
            else torch.empty((slots, n, k), device=a.device, dtype=torch.bfloat16)
        )
        descriptors = torch.tensor(
            [row for _, batch in batches for row in batch],
            dtype=torch.int32,
            device=a.device,
        )
        cursor = 0
        for bn, batch in batches:
            descriptor = descriptors[cursor : cursor + len(batch)]
            cursor += len(batch)
            rows = max(hi - lo for _, lo, hi in batch)
            if use_bits:
                _batch_packed_bits[
                    (triton.cdiv(rows, 16), triton.cdiv(n, 32), len(batch))
                ](
                    ad,
                    b,
                    sb,
                    out,
                    descriptor,
                    n,
                    k,
                    *ad.stride(),
                    *b.stride(),
                    *sb.stride(),
                    *out.stride(),
                    num_warps=4,
                    num_stages=2,
                )
            else:
                _batch_weight[(triton.cdiv(n * k, 1024), len(batch))](
                    b,
                    sb,
                    workspace,
                    descriptor,
                    n,
                    k,
                    *b.stride(),
                    *sb.stride(),
                    sb.dtype == torch.uint8,
                    1024,
                )
                _batch_mm[(triton.cdiv(rows, 16), triton.cdiv(n, bn), len(batch))](
                    ad,
                    workspace,
                    out,
                    descriptor,
                    n,
                    k,
                    *ad.stride(),
                    *out.stride(),
                    BN=bn,
                    num_warps=4,
                )
        # Release batch storage before allocating the sequential workspace.
        del workspace, descriptors, descriptor
        segments = [segment for segment in segments if segment[2] - segment[1] > 16]
        if not segments:
            return
    workspace = torch.empty((n, k), device=a.device, dtype=torch.bfloat16)
    for expert, lo, hi, padded_m in segments:
        _weight[(triton.cdiv(n * k, 1024),)](
            b,
            sb,
            workspace,
            n,
            k,
            *b.stride(),
            *sb.stride(),
            expert,
            sb.dtype == torch.uint8,
            1024,
        )
        logical_m = hi - lo
        bn = 128 if padded_m >= 128 else 64
        accumulated = torch.empty((logical_m, n), device=a.device, dtype=torch.float32)
        # Keep the ORIGINAL padded-segment BN to preserve the admitted dot layout.
        _mm[(triton.cdiv(logical_m, 16), triton.cdiv(n, bn))](
            ad[lo:hi],
            workspace.T,
            accumulated,
            logical_m,
            n,
            k,
            *ad.stride(),
            *workspace.T.stride(),
            BN=bn,
            num_warps=4,
        )
        out[lo:hi].copy_(accumulated)
