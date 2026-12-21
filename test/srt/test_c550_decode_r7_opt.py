"""CPU regression tests for the C550 Round-7 graph specializations."""

import ast
import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2] / "python/sglang"


@pytest.fixture
def envs(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "sglang.srt.environ", ROOT / "srt/environ.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module.envs


def test_opt_in_defaults(envs):
    for knob in (
        envs.SGLANG_C550_ENABLE_CHUNKED_VOCAB_GATHER,
        envs.SGLANG_C550_ENABLE_PACKED_MHC,
        envs.SGLANG_C550_ENABLE_ASYNC_DRAFT_COUNT,
    ):
        assert knob.default is False


def functions(path, names, **extra):
    # Like the other C550 tests, isolate the real definitions from server startup.
    source = ROOT / path
    tree = ast.parse(source.read_text())
    body = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(body) == len(names)
    ns = dict(
        torch=torch,
        tl=tl,
        triton=triton,
        List=list,
        Optional=Optional,
        is_maca=lambda: True,
        **extra,
    )
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), ns)  # noqa: S102
    return SimpleNamespace(**{k: ns[k] for k in names})


@pytest.fixture
def interpreter(monkeypatch):
    from triton.language import standard

    monkeypatch.setenv("TRITON_INTERPRET", "1")
    for module in (tl, standard):
        for name, fn in list(vars(module).items()):
            if isinstance(fn, triton.runtime.jit.JITFunction):
                monkeypatch.setattr(module, name, triton.jit(fn.fn))


@pytest.mark.parametrize("rows", [64, 65, 112, 128, 192, 193])
def test_chunked_vocab_layout(envs, rows):
    ops = functions(
        "srt/distributed/parallel_state.py",
        ["_c550_gather_vocab", "all_gather"],
        envs=envs,
    )

    class Local(torch.Tensor):
        is_cuda = True
        is_cpu = False

    # Integer bit patterns include signed zeros, infinities and NaNs.
    local = torch.arange(rows * 16160, dtype=torch.int32).view(rows, -1)
    peers = [(local + rank).short().view(torch.bfloat16) for rank in range(8)]
    ref = torch.cat(peers, dim=1)
    calls = []

    def gather(dst, src):
        start = sum(calls)
        n = src.shape[0]
        calls.append(n)
        assert src.is_contiguous() and dst.is_contiguous()
        assert torch.equal(
            src.view(torch.int16), peers[0][start : start + n].view(torch.int16)
        )
        dst.copy_(torch.cat([p[start : start + n] for p in peers]))

    group = SimpleNamespace(
        world_size=8,
        hpu_communicator=None,
        npu_communicator=None,
        use_symmetric_memory=lambda *a, **kw: nullcontext(),
        is_allocation_symmetric=lambda: False,
        all_gather_into_tensor=gather,
    )
    group._c550_gather_vocab = lambda x: ops._c550_gather_vocab(group, x)
    for enabled in (False, True):
        calls.clear()
        with envs.SGLANG_C550_ENABLE_CHUNKED_VOCAB_GATHER.override(enabled):
            actual = ops.all_gather(group, peers[0].as_subclass(Local))
        assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
        assert actual.is_contiguous()
        if enabled and 64 < rows <= 192:
            assert calls == [min(64, rows - i) for i in range(0, rows, 64)]
        else:
            assert calls == [rows]


def test_async_draft_count(envs, monkeypatch):
    ops = functions(
        "srt/speculative/dspark_components/dspark_draft.py",
        ["_draft_token_count"],
        envs=envs,
    )
    with envs.SGLANG_C550_ENABLE_ASYNC_DRAFT_COUNT.override(False):
        ref = ops._draft_token_count(112, "cpu")
    with envs.SGLANG_C550_ENABLE_ASYNC_DRAFT_COUNT.override(True):
        monkeypatch.setattr(
            torch, "tensor", lambda *a, **kw: pytest.fail("host scalar copy")
        )
        actual = ops._draft_token_count(112, "cpu")
        assert actual.shape == () and actual.dtype == torch.int32
        assert torch.equal(actual, ref)


@pytest.mark.parametrize("major", [False, True])
def test_packed_mhc_bitwise(envs, interpreter, major):
    ops = functions(
        "kernels/ops/layernorm/mhc.py",
        [
            "_hc_mix_stats_partial_kernel",
            "_hc_mix_reduce_sinkhorn_kernel",
            "hc_mix_stats_sinkhorn",
        ],
        envs=envs,
        _is_maca=True,
        _is_hip=False,
        _num_slices_for=lambda k: 80,
        _block_m_for=lambda m: 32 if major else 8,
        _num_warps_for=lambda m: 8 if major else 4,
        _part_mix_major_for=lambda m: major,
        _num_stages_for=lambda m, k: 1,
        _HC_MIX_BLOCK_K=64,
        _HC_MIX_DOT_PRECISION="ieee",
    )
    # Assert both specializations actually run, even if a guard changes.
    launches = []

    class InspectPartial:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((kwargs["PACKED"], args[2].shape, args[3] is None))
                return ops._hc_mix_stats_partial_kernel[grid](*args, **kwargs)

            return launch

    ops.hc_mix_stats_sinkhorn.__globals__["_hc_mix_stats_partial_kernel"] = (
        InspectPartial()
    )
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(7, 20480, generator=gen).bfloat16()
    x[0].zero_()
    w = torch.randn(24, 20480, generator=gen) * 0.01
    base = torch.randn(24, generator=gen)
    scale = torch.tensor([0.3, -0.2, 1.1])

    def run(flag):
        with envs.SGLANG_C550_ENABLE_PACKED_MHC.override(flag):
            return ops.hc_mix_stats_sinkhorn(x, w, scale, base, 4, 20, 1e-6, 1e-6)

    ref = run(False)
    actual = run(True)
    assert launches == [
        (False, (80, 24, 7) if major else (80, 7, 24), False),
        (True, (80, 7, 32), True),
    ]
    for a, b in zip(ref, actual):
        assert torch.isfinite(a).all()
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))
