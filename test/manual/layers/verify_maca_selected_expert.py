"""Bounded C550 selected-expert layouts against independent CPU FP64 math."""

import argparse
import hashlib
import inspect
import json
import os
import time
from pathlib import Path

import torch

from sglang.kernels.ops.gemm.maca_selected_expert import fixed_order_mm, grouped_gemm

parser = argparse.ArgumentParser()
parser.add_argument(
    "--output", type=Path, default=Path("maca-selected-expert-scales.json")
)
parser.add_argument("--signed-weights", action="store_true")
parser.add_argument("--fixed-order-mm", action="store_true")
args = parser.parse_args()
if args.fixed_order_mm:
    os.environ["SGLANG_METAX_SELECTED_FIXED_ORDER_MM"] = "1"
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
        ("fp8_float", 32),
        ("fp8_packed", 32),
        ("fp8_float", 128),
        ("fp8_packed", 128),
    ]:
        for weight_scale in ["ue8", "float"]:
            for layout in ["nk", "kn"]:
                for output_dtype in [torch.bfloat16, torch.float32]:
                    m, experts = 384, 3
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
                    idx[:7] = 0
                    idx[256:279] = 2
                    backing = torch.full(
                        (m, n + 3), 789.0, device="cuda", dtype=output_dtype
                    )
                    out = backing[:, :n]
                    supplied = sb if layout == "nk" else sb.transpose(-1, -2)
                    grouped_gemm(
                        (a, sa),
                        (b, supplied),
                        out,
                        idx,
                        recipe_a=(1, group),
                        recipe_b=(1, 32),
                    )
                    ref = torch.zeros((m, n), dtype=torch.float64)
                    bc = b.cpu().view(torch.uint8)
                    sc = sb.cpu()
                    for expert, start, count in [(0, 0, 7), (2, 256, 23)]:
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
                    del a, a_full, b, sb, out, backing, sa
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

args.output.write_text(
    json.dumps(
        {
            "at": time.time(),
            "passed": True,
            "fixed_order_mm": args.fixed_order_mm,
            "fixed_mm_cases": fixed_mm_cases,
            "source_sha256": hashlib.sha256(
                Path(inspect.getsourcefile(grouped_gemm)).read_bytes()
            ).hexdigest(),
            "scope": "80 synthetic cases; CPU FP64 reference; scale32/128, two weight scale layouts and BF16/FP32 outputs; not model acceptance",
            "cases": rows,
        },
        indent=2,
    )
    + "\n"
)
