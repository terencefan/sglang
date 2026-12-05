"""Check MACA FP8-storage/BF16-dot against a dequantized reference.

Run with SGLANG_METAX_FP8_BF16_DOT=1 and --model-path pointing to a local model.
This checks block-32 dense GEMM only, not MoE, model quality or performance.
"""

import argparse
import json

import torch

from sglang.kernels.ops.gemm.fp8_kernel import w8a8_block_fp8_matmul_triton
from sglang.srt.server_args import prepare_server_args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    args = parser.parse_args()
    if "metax" not in torch.__version__:
        raise RuntimeError("This hardware check requires MACA PyTorch")
    from sglang.kernels.ops.gemm.fp8_kernel import _MACA_BF16_DOT

    if not _MACA_BF16_DOT.value:
        raise RuntimeError("Set SGLANG_METAX_FP8_BF16_DOT=1 before starting Python")
    prepare_server_args(
        ["--model-path", args.model_path, "--fp8-gemm-backend", "triton"]
    )
    torch.cuda.set_device(0)
    torch.manual_seed(1017)
    for m, n, k in [
        (1, 128, 128),
        (32, 128, 128),
        (64, 256, 256),
        (128, 384, 512),
        (1, 1536, 7168),
    ]:
        a = (torch.randn((m, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
        b = (torch.randn((n, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
        sa = torch.pow(2.0, torch.randint(-2, 3, (m, k // 32), device="cuda").float())
        sb = torch.pow(
            2.0, torch.randint(-2, 3, (n // 32, k // 32), device="cuda").float()
        )
        reference = (
            (a.float() * sa.repeat_interleave(32, dim=1))
            @ (
                b.float() * sb.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
            ).T
        ).to(torch.bfloat16)
        out = w8a8_block_fp8_matmul_triton(a, b, sa, sb, [32, 32], torch.bfloat16)
        torch.cuda.synchronize()
        passed = bool(torch.allclose(out, reference, rtol=0.02, atol=0.125))
        print(
            json.dumps(
                {
                    "shape": [m, n, k],
                    "passed": passed,
                    "max_abs_error": (out.float() - reference.float())
                    .abs()
                    .max()
                    .item(),
                }
            ),
            flush=True,
        )
        if not passed:
            raise AssertionError("Block-scaled FP8 GEMM differs from reference")


if __name__ == "__main__":
    main()
