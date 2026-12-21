"""Bounded C550 selected-expert layouts against independent CPU FP64 math."""

import argparse
import hashlib
import inspect
import json
import os
import time
from pathlib import Path

os.environ["SGLANG_METAX_FP4_BF16_BITDECODE"] = "1"
import importlib.util

import torch

helper_path = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/kernels/ops/gemm/maca_selected_expert_prefix.py"
)
spec = importlib.util.spec_from_file_location("maca_prefix_standalone", helper_path)
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)

batch_diag = {"calls": 0, "workspace": 0}


class BatchKernelProbe:
    def __init__(self, kernel, kind):
        self.kernel = kernel
        self.kind = kind

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def invoke(*args, **kwargs):
            if self.kind == "mm":
                batch_diag["calls"] += 1
            else:
                workspace = args[2]
                batch_diag["workspace"] = max(
                    batch_diag["workspace"],
                    workspace.numel() * workspace.element_size(),
                )
            return launch(*args, **kwargs)

        return invoke


candidate._batch_mm = BatchKernelProbe(candidate._batch_mm, "mm")
candidate._batch_packed_bits = BatchKernelProbe(candidate._batch_packed_bits, "mm")
candidate._batch_weight = BatchKernelProbe(candidate._batch_weight, "weight")
fixed_order_mm, grouped_gemm = candidate.fixed_order_mm, candidate.grouped_gemm

parser = argparse.ArgumentParser()
parser.add_argument(
    "--output", type=Path, default=Path("maca-selected-expert-scales.json")
)
parser.add_argument("--signed-weights", action="store_true")
parser.add_argument("--fixed-order-mm", action="store_true")
args = parser.parse_args()
if args.fixed_order_mm:
    os.environ["SGLANG_METAX_SELECTED_FIXED_ORDER_MM"] = "1"
os.environ["SGLANG_METAX_BATCHED_SELECTED_EXPERTS"] = "1"
torch.set_num_threads(2)
torch.cuda.set_device(0)
torch.manual_seed(1017)
assert torch.cuda.mem_get_info()[0] > 60 * (1 << 30)
rows = []
lut = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float64,
)
for n, k in [(128, 128), (256, 512)]:
    for activation, group in [
        ("bf16", 128),
        ("fp8_float", 128),
        ("fp8_packed", 128),
    ]:
        for weight_scale in ["ue8", "float"]:
            for layout in ["nk", "kn"]:
                for output_dtype in [torch.bfloat16, torch.float32]:
                    m, experts = 640, 5
                    a_full = torch.randn((m, k + 4), device="cuda") * 0.25
                    a = a_full[:, :k].to(torch.bfloat16)
                    sa = None
                    input_cpu = a.cpu().double()
                    if activation != "bf16":
                        a = a.to(torch.float8_e4m3fn)
                        exp = torch.randint(
                            121, 127, (m, k // group), device="cuda", dtype=torch.int32
                        )
                        scales = torch.pow(2.0, exp.float() - 127.0)
                        input_cpu = (
                            (a.float() * scales.repeat_interleave(group, -1))
                            .to(torch.bfloat16)
                            .cpu()
                            .double()
                        )
                        if activation == "fp8_float":
                            sa = scales
                        else:
                            padded = torch.zeros(
                                (m, ((k // group + 3) // 4) * 4),
                                device="cuda",
                                dtype=torch.int32,
                            )
                            padded[:, : k // group] = exp
                            sa = (
                                (
                                    padded.reshape(m, -1, 4)
                                    << (torch.arange(4, device="cuda") * 8)
                                )
                                .sum(-1)
                                .to(torch.int32)
                            )
                    b = torch.randint(
                        0, 256, (experts, n, k // 2), device="cuda", dtype=torch.uint8
                    )
                    if args.signed_weights:
                        b = b.view(torch.int8)
                    sb = torch.randint(
                        120,
                        127,
                        (experts, n, k // 32),
                        device="cuda",
                        dtype=torch.uint8,
                    )
                    if weight_scale == "float":
                        sb = torch.rand(sb.shape, device="cuda") * 0.125 + 0.001
                    idx = torch.full((m,), -1, device="cuda", dtype=torch.int32)
                    idx[:128] = 0
                    idx[128:256] = 1
                    idx[384:512] = 3
                    idx[512:640] = 4
                    backing = torch.full(
                        (m, n + 3), 789.0, device="cuda", dtype=output_dtype
                    )
                    out = backing[:, :n]
                    supplied = sb if layout == "nk" else sb.transpose(-1, -2)
                    valid_output_rows = torch.cat(
                        [
                            torch.arange(7, device="cuda"),
                            torch.arange(128, 141, device="cuda"),
                            torch.arange(384, 385, device="cuda"),
                            torch.arange(512, 527, device="cuda"),
                        ]
                    ).long()
                    grouped_gemm(
                        (a, sa),
                        (b, supplied),
                        out,
                        idx,
                        recipe_a=(1, group),
                        recipe_b=(1, 32),
                        valid_output_rows=valid_output_rows,
                    )
                    ref = torch.zeros((m, n), dtype=torch.float64)
                    bc = b.cpu().view(torch.uint8)
                    sc = sb.cpu()
                    for expert, start, count in [
                        (0, 0, 7),
                        (1, 128, 13),
                        (3, 384, 1),
                        (4, 512, 15),
                    ]:
                        bits = (
                            torch.stack((bc[expert] & 15, bc[expert] >> 4), -1)
                            .reshape(n, k)
                            .long()
                        )
                        scale = (
                            torch.pow(2.0, sc[expert].float() - 127.0)
                            if weight_scale == "ue8"
                            else sc[expert]
                        )
                        dense = (
                            (lut[bits].float() * scale.repeat_interleave(32, -1))
                            .to(torch.bfloat16)
                            .double()
                        )
                        ref[start : start + count] = (
                            input_cpu[start : start + count] @ dense.T
                        )
                    expected = ref.to(output_dtype).double()
                    actual = out.cpu().double()
                    nrms = (
                        ((actual - expected).square().sum() / expected.square().sum())
                        .sqrt()
                        .item()
                    )
                    passed = (
                        bool(
                            (
                                (actual - expected).abs()
                                <= 0.125 + 0.02 * expected.abs()
                            ).all()
                        )
                        and nrms < 0.005
                        and bool((backing[:, n:] == 789).all())
                    )
                    row = {
                        "n": n,
                        "k": k,
                        "activation": activation,
                        "activation_group": group,
                        "weight_scale": weight_scale,
                        "weight_dtype": str(b.dtype),
                        "layout": layout,
                        "output": str(output_dtype),
                        "nrms": nrms,
                        "passed": passed,
                    }
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    assert passed, row
                    # Independent FP64 bound includes BF16 final-rounding error only for BF16 outputs.
                    if output_dtype == torch.float32:
                        bound = (k * 2**-24 / (1 - k * 2**-24)) * (
                            input_cpu.abs() @ torch.ones((k, n), dtype=torch.float64)
                        )
                        # Tight per-cell absolute-product bounds below, using independently decoded weights.
                        for expert, start, count in [
                            (0, 0, 7),
                            (1, 128, 13),
                            (3, 384, 1),
                            (4, 512, 15),
                        ]:
                            bits = (
                                torch.stack((bc[expert] & 15, bc[expert] >> 4), -1)
                                .reshape(n, k)
                                .long()
                            )
                            sca = (
                                torch.pow(2.0, sc[expert].float() - 127.0)
                                if weight_scale == "ue8"
                                else sc[expert]
                            )
                            dense = (
                                (lut[bits].float() * sca.repeat_interleave(32, -1))
                                .to(torch.bfloat16)
                                .double()
                            )
                            cell_bound = (k * 2**-24 / (1 - k * 2**-24)) * (
                                input_cpu[start : start + count].abs() @ dense.abs().T
                            )
                            assert (
                                (
                                    actual[start : start + count]
                                    - ref[start : start + count]
                                ).abs()
                                <= cell_bound + 1e-30
                            ).all()
                    keep = torch.zeros(m, dtype=torch.bool)
                    keep[valid_output_rows.cpu()] = True
                    assert (
                        torch.equal(actual[~keep], torch.zeros_like(actual[~keep]))
                        and torch.isfinite(actual).all()
                    )
                    del a, a_full, b, sb, out, backing, sa

guard_cases = []
guard_scale = torch.full((2, 32, 1), 127, device="cuda", dtype=torch.uint8)
assert candidate.bitdecode_scale_admitted(guard_scale)
assert candidate.bitdecode_scale_admitted(guard_scale.transpose(0, 1).transpose(0, 1))
guard_scale[0, 0, 0] = 0
assert not candidate.bitdecode_scale_admitted(guard_scale)
guard_scale[0, 0, 0] = 127
assert candidate.bitdecode_scale_admitted(guard_scale)
os.environ["SGLANG_METAX_FP4_BF16_BITDECODE"] = "0"
assert not candidate.bitdecode_scale_admitted(guard_scale)
os.environ["SGLANG_METAX_FP4_BF16_BITDECODE"] = "1"
with torch.inference_mode():
    untracked = torch.full((2, 32, 1), 127, device="cuda", dtype=torch.uint8)
assert not candidate.bitdecode_scale_admitted(untracked)
guard_cases.append("mutable_view_invalidation_flag_and_untracked_fallback")
for m, kind in [(0, "zero_rows"), (128, "all_invalid"), (128, "empty_owned_rows")]:
    a = torch.zeros((m, 32), device="cuda", dtype=torch.bfloat16)
    b = torch.zeros((2, 32, 16), device="cuda", dtype=torch.int8)
    indices = torch.full(
        (m,), 0 if kind == "empty_owned_rows" else -1, device="cuda", dtype=torch.int32
    )
    out = torch.full((m, 32), 123.0, device="cuda", dtype=torch.float32)
    valid = (
        torch.empty(0, device="cuda", dtype=torch.int64)
        if kind == "empty_owned_rows"
        else None
    )
    grouped_gemm((a, None), (b, guard_scale), out, indices, valid_output_rows=valid)
    assert torch.equal(out, torch.zeros_like(out))
    guard_cases.append(kind)

fixed_mm_cases = []
if args.fixed_order_mm:
    for m in (1, 7, 16, 31, 127, 128, 129, 255):
        k, n = 96, 80
        a = torch.randn((m, k + 4), device="cuda", dtype=torch.bfloat16)[:, :k]
        b = torch.randn((k, n + 3), device="cuda", dtype=torch.bfloat16)[:, :n]
        out = fixed_order_mm(a, b, out_dtype=torch.float32)
        repeated = fixed_order_mm(a, b, out_dtype=torch.float32)
        permuted = fixed_order_mm(a.flip(0), b, out_dtype=torch.float32).flip(0)
        ac, bc = a.cpu().double(), b.cpu().double()
        reference = ac @ bc
        error = (out.cpu().double() - reference).abs()
        bound = (k * 2**-24 / (1 - k * 2**-24)) * (ac.abs() @ bc.abs())
        assert torch.isfinite(out).all() and (error <= bound + 1e-30).all()
        assert torch.equal(out, repeated) and torch.equal(out, permuted)
        fixed_mm_cases.append(
            {
                "m": m,
                "k": k,
                "n": n,
                "strided_inputs": True,
                "masked_tail": True,
                "oracle_cells": reference.numel(),
                "max_abs_error": float(error.max()),
                "repeat_equal": True,
                "row_reverse_equal": True,
                "within_gamma_k_bound": True,
            }
        )

assert batch_diag["calls"] == 48
assert 0 < batch_diag["workspace"] <= 256 * (1 << 20)
args.output.write_text(
    json.dumps(
        {
            "at": time.time(),
            "passed": True,
            "fixed_order_mm": args.fixed_order_mm,
            "fixed_mm_cases": fixed_mm_cases,
            "guard_and_empty_cases": guard_cases,
            "source_sha256": hashlib.sha256(
                Path(inspect.getsourcefile(grouped_gemm)).read_bytes()
            ).hexdigest(),
            "scope": "48 four-active-expert batch-prefix fixtures plus 8 fixed-MM fixtures; CPU FP64 reference; group128, nk scales; BF16/FP32 outputs; not model acceptance",
            "cases": rows,
        },
        indent=2,
    )
    + "\n"
)
