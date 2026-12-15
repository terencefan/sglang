"""CPU-only tests using real torch tensors and the Triton interpreter."""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import triton

ROOT = Path(__file__).resolve().parents[2] / "python/sglang"


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class ForbiddenDeviceTensor:
    device = torch.device("cuda")

    def numel(self):
        return 16

    def max(self):
        return self

    def item(self):
        raise AssertionError("H2D/D2H sync forbidden in replay")

    cpu = tolist = __int__ = item


@dataclasses.dataclass
class Proxy:
    tensors: dict


@dataclasses.dataclass
class Key:
    size: int = 2
    attention_variant: str | None = None


@pytest.mark.parametrize(
    "live,alloc,bound,mirror,expected",
    [
        ([12, 131064], None, None, None, "mx128"),
        ([131065, 2], None, None, None, None),
        (None, [16, 131072], 200000, None, "mx128"),
        (None, [16, 131073], 12, None, None),
        (None, None, 131064, None, "mx128"),
        (None, None, 131065, None, None),
        (None, None, None, [1, 20], "mx128"),
        (None, None, None, None, None),
        (None, None, None, ForbiddenDeviceTensor(), None),
        ([1], None, None, None, None),
        ([-1, 4], None, None, None, None),
    ],
)
def test_execute_no_device_read(live, alloc, bound, mirror, expected):
    # Compile the actual execute method without importing distributed SGLang.
    tree = ast.parse(
        (ROOT / "srt/model_executor/runner/decode_cuda_graph_runner.py").read_text()
    )
    runner = next(
        n for n in tree.body if getattr(n, "name", "") == "DecodeCudaGraphRunner"
    )
    helper = next(n for n in tree.body if getattr(n, "name", "") == "_fits_mx128")
    execute = next(n for n in runner.body if getattr(n, "name", "") == "execute")
    context = {
        "torch": torch,
        "dataclasses": dataclasses,
        "device_timer_ctx": lambda *_: nullcontext(),
        "SharedReadEnds": NS(PRE_REPLAY=1, IN_REPLAY=2, POST_REPLAY=3),
        "envs": NS(SGLANG_LOG_DECODE_GRAPH_KEY=NS(get=lambda: False)),
        "LogitsProcessorOutput": tuple,
        "PPProxyTensors": Proxy,
    }
    exec(compile(ast.Module([helper, execute], []), "runner", "exec"), context)  # noqa: S102
    backend = NS(
        replay_session=nullcontext,
        can_run=lambda *_: True,
        replay=Mock(return_value=Proxy({})),
    )
    stub = NS(
        model_runner=NS(device_timer=None, is_draft_worker=False),
        _resolve_shared_read_ends=lambda *_: None,
        _replay_attn_backend=lambda: None,
        backend=backend,
        load_batch=lambda *_: None,
        _replay_graph_key=Key(),
        bs=2,
        captured_req_width=8,
        ragged_verify_mode=False,
        _process_output_after_replay=lambda x, _: x,
    )

    def tensor(x):
        return torch.tensor(x) if isinstance(x, list) else x

    batch = NS(
        batch_size=2,
        positions=ForbiddenDeviceTensor(),
        seq_lens=ForbiddenDeviceTensor(),
        seq_lens_cpu=tensor(mirror),
        forward_mode=NS(name="TARGET_VERIFY", is_target_verify=lambda: True),
        spec_info=NS(
            live_seq_lens_cpu=tensor(live),
            verify_alloc_lens_cpu=tensor(alloc),
            candidate_max_seq_len_upper_bound=bound,
        ),
    )
    context["execute"](stub, batch)
    backend.replay.assert_called_once_with(Key(2, expected), batch)


@pytest.fixture
def situ(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setenv("PD_ROLE", "decode")
    monkeypatch.delenv("ELASTIC_PREFILL_MOE_FUSED_SITU", raising=False)
    monkeypatch.delenv("ELASTIC_MOE_FUSED_SITU", raising=False)
    return load("cpu_situ", "srt/c550/moe_fused_situ.py")


@pytest.mark.parametrize("rows", [1, 48, 96, 192])
def test_situ_interpreter(situ, rows):
    x = torch.randn(
        rows, 576, generator=torch.Generator().manual_seed(32), dtype=torch.bfloat16
    )
    expected = situ.eager_situ(x, 1.7, 7.0)
    # Interpreter stores truncate BF16 on some Triton versions. Also check
    # pre-store FP32 independently of the interpreter's rounding mode.
    actual = situ.triton_situ(x, 1.7, 7.0)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.008, atol=2e-6)
    out = torch.empty(rows, 288)
    situ._situ_kernel[(triton.cdiv(out.numel(), 256),)](
        x, out, out.numel(), 1.7, 7.0, 288, 256
    )
    gate, up = x.float().chunk(2, -1)
    torch.testing.assert_close(
        out,
        1.7 * (gate / 1.7).tanh() * gate.sigmoid() * (7 * (up / 7).tanh()),
        atol=3e-6,
        rtol=2e-6,
    )


class FakeCuda(torch.Tensor):
    @property
    def is_cuda(self):
        return True


@pytest.mark.parametrize("native", [None, 209, 0])
def test_situ_dispatch(monkeypatch, situ, native):
    x = torch.ones((2, 576), dtype=torch.bfloat16).as_subclass(FakeCuda)
    expected = situ.eager_situ(x, 1.7, 7.0)
    launch = Mock(return_value=native)
    probe = Mock(return_value=launch if native is not None else None)
    monkeypatch.setattr(situ, "_load_native", probe)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: NS(cuda_stream=0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not situ.enabled()
    monkeypatch.setenv("ELASTIC_PREFILL_MOE_FUSED_SITU", "1")
    assert situ.enabled()
    monkeypatch.setenv("ELASTIC_MOE_FUSED_SITU", "0")
    assert not situ.enabled()
    monkeypatch.delenv("ELASTIC_PREFILL_MOE_FUSED_SITU")
    monkeypatch.setenv("ELASTIC_MOE_FUSED_SITU", "1")
    torch.testing.assert_close(situ.situ(x, 1.7, 7.0), expected)
    probe.assert_not_called()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fallback = Mock(return_value=expected)
    monkeypatch.setattr(situ, "triton_situ", fallback)
    for _ in range(2):
        result = situ.situ(x, 1.7, 7.0)
        if native != 0:
            torch.testing.assert_close(result, expected)
    assert fallback.call_count == (0 if native == 0 else 2)
    assert launch.call_count == {None: 0, 209: 1, 0: 2}[native]
    probe.assert_called_once()


def test_missing_so_and_no_triton(situ, monkeypatch):
    monkeypatch.setenv("ELASTIC_PREFILL_BF16_DEQUANT_SO", "/missing/so")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(situ, "triton", None)
    x = torch.randn(2, 576, dtype=torch.bfloat16).as_subclass(FakeCuda)
    torch.testing.assert_close(
        situ.fused_situ(x, 1.7, 7.0), situ.eager_situ(x, 1.7, 7.0)
    )


@pytest.mark.parametrize("count", [48, 96, 144, 192, 240, 288, 336, 384, 2052])
@pytest.mark.parametrize("enabled", [True, False])
def test_pack_rows(monkeypatch, count, enabled):
    mod = load("cpu_multitile", "kernels/ops/gemm/c550_multitile.py")
    monkeypatch.setenv("SGLANG_C550_MULTITILE_SMALL_BS_GROUPED", str(int(enabled)))
    mod._online_lib = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: NS(cuda_stream=0))
    ids = torch.arange(count).view(6, -1).T
    x = torch.empty(count // 6, 1)
    mod._identity_rows[x.device] = torch.arange(2048, dtype=torch.int32)
    _, inverse, tiles = mod.pack_rows(x, ids, 384)
    assert torch.equal(inverse.flatten(), torch.arange(count))
    if count <= 2048:
        assert inverse.data_ptr() == mod._identity_rows[x.device].data_ptr()
    grouped = count in (192, 288, 336, 384) or (enabled and count in (48, 96, 144))
    assert isinstance(tiles, tuple) == grouped
    if grouped:
        tiles, buf = tiles
        assert buf.numel() == 1 + 9 * count and (buf == -1).all()
        mod._online_lib.make.assert_called_once_with(
            tiles.data_ptr(), buf.data_ptr(), count, 384, 0
        )
    assert (
        tiles.is_contiguous() and tiles.dtype == torch.int32 and torch.equal(tiles, ids)
    )
    assert not mod._use_grouped(ids, 383)
    assert not mod._use_grouped(ids.reshape(-1, 3), 384)


def test_group_bounds():
    for n in range(1, 2049):
        # Splitting a bucket cannot reduce the number of groups. Singleton
        # buckets upper-bound every partition, even with invalid assignments.
        assert 1 + 9 * ((n + 7) // 8) <= 1 + 9 * n <= 17 * n


def test_situ_arch_mismatch(situ, monkeypatch):
    monkeypatch.setattr(Path, "exists", lambda _: True)
    monkeypatch.setattr(
        situ.subprocess, "check_output", lambda *_args, **_kwargs: "xcore9999"
    )
    load_lib = Mock()
    monkeypatch.setattr(situ.ctypes, "CDLL", load_lib)
    assert situ._load_native() is None
    load_lib.assert_not_called()


@pytest.mark.parametrize("scopes", [1, 2])
def test_sparse_dedup_scratch(monkeypatch, scopes):
    op = load("cpu_sparse", "kernels/ops/attention/dsv4/maca_fp8_sparse_decode.py")
    prefix = "sglang.kernels.ops.attention.dsv4."
    monkeypatch.setitem(
        sys.modules, prefix + "dequant_k_cache", NS(gather_k_cache_paged=None)
    )
    monkeypatch.setitem(
        sys.modules, prefix + "kv_layout", NS(KVLayout=NS(V4=1, V41=2, V41_FP4=3))
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: NS(cuda_stream=0))
    monkeypatch.setattr(op, "_get_fp8_lut", lambda _: torch.empty((256,)))
    q = torch.zeros(8, 1, 64, 512, dtype=torch.bfloat16)
    cache = torch.zeros(1, 128, 1, 528, dtype=torch.uint8)
    ids = torch.zeros(8, 128, dtype=torch.int32)
    mapped = []
    full, empty = torch.full, torch.empty

    def record_empty(shape, **kwargs):
        buf = empty(shape, **kwargs)
        if shape == ids.shape:
            mapped.append(buf)
        return buf

    def gather(*args):
        assert args[4] == mapped[-1].data_ptr()
        assert args[6] - args[5] == 16384 * 4
        mapped[-1].fill_(len(mapped) - 1)
        return 0

    def attention(q, indices, **kwargs):
        assert indices.shape == (8, 1, scopes * 128)
        if scopes == 1:
            assert indices.data_ptr() == mapped[0].data_ptr()
        for i, part in enumerate(indices.split(128, dim=-1)):
            assert (part == i).all()
        return q, None, torch.ones(8, 64)

    monkeypatch.setattr(op, "_DEDUP_LIB", NS(dedup_gather_528=gather))
    monkeypatch.setitem(sys.modules, "flash_mla", NS(flash_mla_sparse_fwd=attention))
    monkeypatch.setattr(torch, "empty", record_empty)
    monkeypatch.setattr(torch, "full", Mock(wraps=full))
    extra = (cache, ids) if scopes == 2 else ()
    op.decode(q, cache, ids, None, None, 512, 1.0, *extra, verify_tokens=8)
    assert torch.full.call_count == scopes


def test_situ_compiler_fallback(situ, monkeypatch):
    class UnsupportedTarget(Exception):
        pass

    monkeypatch.setattr(situ, "_load_native", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(triton.compiler, "CompilationError", UnsupportedTarget)
    compile_kernel = Mock(side_effect=UnsupportedTarget)
    monkeypatch.setattr(situ, "triton_situ", compile_kernel)
    x = torch.randn(2, 576, dtype=torch.bfloat16).as_subclass(FakeCuda)
    for _ in range(2):
        torch.testing.assert_close(
            situ.fused_situ(x, 1.7, 7.0), situ.eager_situ(x, 1.7, 7.0)
        )
    compile_kernel.assert_called_once()
