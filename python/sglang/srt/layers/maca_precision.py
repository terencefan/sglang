"""Explicit MACA-only selection of the experimental packed expert path."""

import os

import torch


def selected_expert_fp32_enabled():
    if (
        "metax" not in torch.__version__
        or os.environ.get("SGLANG_METAX_SELECTED_EXPERT_FP32") != "1"
    ):
        return False
    if os.environ.get("SGLANG_METAX_MCCL_COMBINE") != "1":
        raise ValueError("Selected expert FP32 requires SGLANG_METAX_MCCL_COMBINE=1")
    return True


def selected_expert_prefix_enabled():
    if (
        not selected_expert_fp32_enabled()
        or os.environ.get("SGLANG_METAX_SELECTED_EXPERT_PREFIX_CROP") != "1"
    ):
        return False
    if os.environ.get("SGLANG_METAX_SELECTED_FIXED_ORDER_MM") != "1":
        raise ValueError("Selected expert prefix crop requires fixed-order GEMM")
    return True
