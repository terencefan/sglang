from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import torch
import triton
import triton.language as tl


INDEX_HEAD_DIM = 128
PAYLOAD_BYTES = tl.constexpr(64)
SCALE_BYTES = tl.constexpr(4)

HAS_FP4_TO_FP_SCALED = hasattr(tl, "fp4_to_fp_scaled")
_AUTOTUNE_ENABLED = os.environ.get(
    "SGLANG_FP4_INDEXER_LOGIT_AUTOTUNE", "0"
).lower() in {"1", "true", "yes", "on"}


def _device_arch(device: torch.device | int | None = None) -> int:
    major, minor = torch.cuda.get_device_capability(device)
    return int(major) * 10 + int(minor)


def _arch_group(arch: int) -> int | None:
    """Group CUDA-compatible architecture values for configuration selection."""
    if arch == 80:
        return 80
    if arch == 86:
        return 86
    if 87 <= arch < 90:
        return 87
    return None


def supports_fp4_to_fp_scaled(
    device: torch.device | int | None = None, *, arch: int | None = None
) -> bool:
    if os.environ.get("SGLANG_FP4_INDEXER_KERNEL") == "manual":
        return False
    if not HAS_FP4_TO_FP_SCALED:
        return False
    if arch is None:
        arch = _device_arch(device)
    return _arch_group(arch) == 87


# Normal execution uses exactly one entry from these tables.  The names make
# the checked-in winner visible without reconstructing it from helper logic.
# H32 means H < 64; H64 means H >= 64.
# MACA minreg scheduling avoids spills introduced by the uniform skip branch.
_MANUAL_MINREG_OPTIONS = " -mllvm -metaxgpu-sched-select=metaxgpu-minreg"

MANUAL_BEST_CONFIGS = {
    "arch80_H32": triton.Config(
        {"BLOCK_L": 32, "scenario": "fullstage"},
        num_warps=2,
        num_stages=3,
    ),
    "arch80_H64": triton.Config(
        {"BLOCK_L": 64, "scenario": "fullstage"},
        num_warps=4,
        num_stages=3,
    ),
    "arch86_H32": triton.Config(
        {
            "BLOCK_L": 128,
            "pipeline": "cpasync",
            "scenario": "storeCoalesce",
        },
        num_warps=2,
        num_stages=2,
    ),
    "arch86_H64": triton.Config(
        {
            "BLOCK_L": 64,
            "pipeline": "basic",
            "scenario": "storeCoalesce",
        },
        num_warps=2,
        num_stages=2,
    ),
    "arch87plus_H32": triton.Config(
        {
            "BLOCK_L": 128,
            "pipeline": "cpasync",
            "scenario": "loadCoalesce",
            "extra_options": _MANUAL_MINREG_OPTIONS,
        },
        num_warps=2,
        num_stages=1,
    ),
    "arch87plus_H64": triton.Config(
        {
            "BLOCK_L": 64,
            "pipeline": "basic",
            "scenario": "storeCoalesce",
            "extra_options": _MANUAL_MINREG_OPTIONS,
        },
        num_warps=2,
        num_stages=1,
    ),
}

CVT_BEST_CONFIGS = {
    "H32_SHORT": triton.Config(
        {
            "BLOCK_L": 128,
            "pipeline": "cpasync",
            "scenario": "loadCoalesce",
        },
        num_warps=2,
        num_stages=2,
    ),
    "H32_LONG": triton.Config(
        {
            "BLOCK_L": 128,
            "pipeline": "cpasync",
            "scenario": "storeCoalesce",
        },
        num_warps=2,
        num_stages=2,
    ),
    "H64": triton.Config(
        {
            "BLOCK_L": 64,
            "pipeline": "cpasync",
            "scenario": "storeCoalesce",
        },
        num_warps=2,
        num_stages=2,
    ),
}


def _make_arch87plus_autotune_configs() -> list[triton.Config]:
    """Shared 72-config search space validated for both arch87plus kernels."""
    return [
        triton.Config(
            {
                "BLOCK_L": block_l,
                "pipeline": pipeline,
                "scenario": scenario,
            },
            num_warps=num_warps,
            num_stages=num_stages,
        )
        for block_l in (32, 64, 128)
        for num_warps in (2, 4, 8)
        for num_stages in (1, 2)
        for pipeline in ("cpasync", "basic")
        for scenario in ("storeCoalesce", "loadCoalesce")
    ]


def _make_arch80_autotune_configs() -> list[triton.Config]:
    return [
        triton.Config(
            {"BLOCK_L": block_l, "scenario": "fullstage"},
            num_warps=num_warps,
            num_stages=num_stages,
        )
        for block_l in (32, 64, 128)
        for num_warps in (2, 4)
        for num_stages in (1, 2, 3)
    ]


def _make_arch86_autotune_configs() -> list[triton.Config]:
    """Search legacy fullstage and the 72 pipeline/scenario combinations."""
    return _make_arch80_autotune_configs() + _make_arch87plus_autotune_configs()


def _make_manual_autotune_configs() -> list[triton.Config]:
    family = _arch_group(_device_arch())
    if family == 80:
        return _make_arch80_autotune_configs()
    if family == 86:
        return _make_arch86_autotune_configs()
    configs = _make_arch87plus_autotune_configs()
    if family == 87:
        configs += [
            triton.Config(
                {**config.kwargs, "extra_options": _MANUAL_MINREG_OPTIONS},
                num_warps=config.num_warps,
                num_stages=config.num_stages,
            )
            for config in configs
        ]
    return configs


def _best_manual_config(
    configs: list[triton.Config], named_args: dict, **kwargs
) -> list[triton.Config]:
    heads = int(kwargs.get("H", named_args.get("H", 0)))
    family = _arch_group(_device_arch())
    config_group = (
        {80: "arch80", 86: "arch86", 87: "arch87plus"}.get(family, "arch80")
    )
    head_group = "H64" if heads >= 64 else "H32"
    return [MANUAL_BEST_CONFIGS[f"{config_group}_{head_group}"]]


def _best_cvt_config(
    configs: list[triton.Config], named_args: dict, **kwargs
) -> list[triton.Config]:
    heads = int(kwargs.get("H", named_args.get("H", 0)))
    length = int(kwargs.get("L", named_args.get("L", 0)))
    if heads >= 64:
        name = "H64"
    elif length >= 32768:
        name = "H32_LONG"
    else:
        name = "H32_SHORT"
    return [CVT_BEST_CONFIGS[name]]


@triton.jit
def _e2m1_decode(code):
    """Decode E2M1 through exact float32 exponent-field construction."""
    e = ((code >> 1) & 3).to(tl.int32)
    m = (code & 1).to(tl.int32)
    mf = m.to(tl.float32)
    mantissa = tl.where(e == 0, mf, 1.0 + mf * 0.5)
    exponent = tl.cast((e + 126) << 23, tl.float32, bitcast=True)
    value = mantissa * exponent
    return tl.where((code >> 3) == 1, -value, value)


@triton.jit
def _fp4_index_logits_kernel_manual(
    q_ptr,
    w_ptr,
    slots_ptr,
    lens_ptr,
    table_ptr,
    out_ptr,
    L,
    page_size,
    row_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0)
    n_vis = tl.load(lens_ptr + b)
    offs_h = tl.arange(0, H)
    offs_i = tl.arange(0, HALF_D)
    for lb in range(tl.program_id(1), tl.cdiv(tl.minimum(L,n_vis),BLOCK_L), tl.num_programs(1)):
        offs_l = lb * BLOCK_L + tl.arange(0, BLOCK_L)
        valid = offs_l < tl.minimum(n_vis, L)
        slot = tl.load(
            slots_ptr + b * L + offs_l, mask=offs_l < L, other=0
        ).to(tl.int64)
        page = slot // page_size
        off = slot % page_size
        row_base = page * row_stride

        pay = tl.load(
            table_ptr
            + row_base[:, None]
            + off[:, None] * PAYLOAD_BYTES
            + offs_i[None, :],
            mask=valid[:, None],
            other=0,
        )
        low = _e2m1_decode(pay & 0x0F)
        high = _e2m1_decode((pay >> 4) & 0x0F)
        sc_idx = offs_i // 16
        exps = tl.load(
            table_ptr
            + row_base[:, None]
            + page_size * PAYLOAD_BYTES
            + off[:, None] * SCALE_BYTES
            + sc_idx[None, :],
            mask=valid[:, None],
            other=127,
        )
        scale = tl.cast(exps.to(tl.int32) << 23, tl.float32, bitcast=True)
        k_low = (low * scale).to(tl.bfloat16)
        k_high = (high * scale).to(tl.bfloat16)

        keys = tl.interleave(k_low, k_high)
        q = tl.load(
            q_ptr
            + b * stride_qb
            + offs_h[None, :] * stride_qh
            + tl.arange(0, 2 * HALF_D)[:, None]
        )

        acc = tl.dot(keys, q)
        s = acc.to(tl.bfloat16).to(tl.float32)
        s = tl.maximum(s, 0.0)
        w = tl.load(w_ptr + b * stride_wb + offs_h).to(tl.float32)
        s = (s * w[None, :]).to(tl.bfloat16).to(tl.float32)
        logit = tl.sum(s, axis=1).to(tl.bfloat16).to(tl.float32)
        logit = tl.where(valid, logit, float("-inf"))
        tl.store(out_ptr + b * L + offs_l, logit, mask=offs_l < L)


if HAS_FP4_TO_FP_SCALED:

    @triton.jit
    def _fp4_index_logits_kernel_cvt(
        q_ptr,
        w_ptr,
        slots_ptr,
        lens_ptr,
        table_ptr,
        out_ptr,
        L: tl.constexpr,
        page_size,
        row_stride,
        stride_qb,
        stride_qh,
        stride_wb,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        b = tl.program_id(0)
        lb = tl.program_id(1)
        offs_l = lb * BLOCK_L + tl.arange(0, BLOCK_L)
        offs_h = tl.arange(0, H)
        offs_i = tl.arange(0, HALF_D)

        n_vis = tl.load(lens_ptr + b)
        # Read the live device length on every graph replay. Entirely invisible
        # tiles need only initialize output; partial tiles keep all BF16 rounds.
        if lb * BLOCK_L >= n_vis:
            tl.store(out_ptr + b * L + offs_l, float("-inf"), mask=offs_l < L)
        else:
            valid = offs_l < tl.minimum(n_vis, L)
            slot = tl.load(
                slots_ptr + b * L + offs_l, mask=offs_l < L, other=0
            ).to(tl.int64)
            page = slot // page_size
            off = slot % page_size
            row_base = page * row_stride

            pay = tl.load(
                table_ptr
                + row_base[:, None]
                + off[:, None] * PAYLOAD_BYTES
                + offs_i[None, :],
                mask=valid[:, None],
                other=0,
            )
            sc_idx = offs_i // 16
            exps = tl.load(
                table_ptr
                + row_base[:, None]
                + page_size * PAYLOAD_BYTES
                + off[:, None] * SCALE_BYTES
                + sc_idx[None, :],
                mask=valid[:, None],
                other=127,
            )
            keys = tl.fp4_to_fp_scaled(pay, exps, tl.bfloat16, axis=1)
            q = tl.load(
                q_ptr
                + b * stride_qb
                + offs_h[:, None] * stride_qh
                + tl.arange(0, 2 * HALF_D)[None, :]
            )

            acc = tl.dot(q, tl.trans(keys))
            s = acc.to(tl.bfloat16).to(tl.float32)
            s = tl.maximum(s, 0.0)
            w = tl.load(w_ptr + b * stride_wb + offs_h).to(tl.float32)
            s = (s * w[:, None]).to(tl.bfloat16).to(tl.float32)
            logit = tl.sum(s, axis=0).to(tl.bfloat16).to(tl.float32)
            logit = tl.where(valid, logit, float("-inf"))
            tl.store(out_ptr + b * L + offs_l, logit, mask=offs_l < L)

    _fp4_index_logits_kernel_cvt = triton.autotune(
        configs=(
            _make_arch87plus_autotune_configs()
            if _AUTOTUNE_ENABLED
            else list(CVT_BEST_CONFIGS.values())
        ),
        key=["H", "L"],
        prune_configs_by=(
            None
            if _AUTOTUNE_ENABLED
            else {"early_config_prune": _best_cvt_config}
        ),
    )(_fp4_index_logits_kernel_cvt)
else:
    _fp4_index_logits_kernel_cvt = None


@triton.jit
def _read_slots(slots, req, row, col, valid, L, R: tl.constexpr, S: tl.constexpr):
    if R:
        rid = tl.load(req + row).to(tl.int64)
        token = tl.load(slots + rid * S + col * R, valid, other=0)
        return token.to(tl.int64) // R
    else:
        return tl.load(slots + row * L + col, valid, other=0).to(tl.int64)


@triton.jit
def shared_logits(
    req_ptr,
    q_ptr,
    w_ptr,
    slots_ptr,
    lens_ptr,
    table_ptr,
    out_ptr,
    L,
    page_size,
    row_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_L: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr = 0,
    S: tl.constexpr = 0,
):
    b = tl.program_id(0)*G+G-1
    n_vis = tl.load(lens_ptr + b)
    rid = tl.load(req_ptr+b)
    rows = b-G+1+tl.arange(0,G)
    same = (tl.load(req_ptr+rows)==rid) & (tl.load(lens_ptr+rows)<=n_vis)
    if tl.min(same.to(tl.int32),axis=0)==1:
        offs_h = tl.arange(0, H)
        offs_i = tl.arange(0, HALF_D)
        vis_blocks = tl.cdiv(tl.minimum(L, n_vis), BLOCK_L)
        tot_blocks = tl.cdiv(L, BLOCK_L)
        for lb in range(tl.program_id(1), vis_blocks, tl.num_programs(1)):
            offs_l = lb * BLOCK_L + tl.arange(0, BLOCK_L)
            valid = offs_l < tl.minimum(n_vis, L)
            slot = _read_slots(slots_ptr, req_ptr, b, offs_l, valid, L, R, S)
            page = slot // page_size
            off = slot % page_size
            row_base = page * row_stride

            pay = tl.load(
                table_ptr
                + row_base[:, None]
                + off[:, None] * PAYLOAD_BYTES
                + offs_i[None, :],
                mask=valid[:, None],
                other=0,
            )
            low = _e2m1_decode(pay & 0x0F)
            high = _e2m1_decode((pay >> 4) & 0x0F)
            sc_idx = offs_i // 16
            exps = tl.load(
                table_ptr
                + row_base[:, None]
                + page_size * PAYLOAD_BYTES
                + off[:, None] * SCALE_BYTES
                + sc_idx[None, :],
                mask=valid[:, None],
                other=127,
            )
            scale = tl.cast(exps.to(tl.int32) << 23, tl.float32, bitcast=True)
            k_low = (low * scale).to(tl.bfloat16)
            k_high = (high * scale).to(tl.bfloat16)

            keys = tl.interleave(k_low, k_high)
            for j in tl.static_range(G):
                row = b-G+1+j
                q = tl.load(
                    q_ptr
                    + row * stride_qb
                    + offs_h[None, :] * stride_qh
                    + tl.arange(0, 2 * HALF_D)[:, None]
                )

                acc = tl.dot(keys, q)
                s = acc.to(tl.bfloat16).to(tl.float32)
                s = tl.maximum(s, 0.0)
                w = tl.load(w_ptr + row * stride_wb + offs_h).to(tl.float32)
                s = (s * w[None, :]).to(tl.bfloat16).to(tl.float32)
                logit = tl.sum(s, axis=1).to(tl.bfloat16).to(tl.float32)
                logit = tl.where(offs_l < tl.load(lens_ptr + row), logit, float("-inf"))
                tl.store(out_ptr + row * L + offs_l, logit, mask=offs_l < L)
        neg_inf = tl.full((BLOCK_L,), float("-inf"), dtype=tl.float32)
        for lb in range(vis_blocks + tl.program_id(1), tot_blocks, tl.num_programs(1)):
            offs_l = lb * BLOCK_L + tl.arange(0, BLOCK_L)
            mask_tail = offs_l < L
            for j in tl.static_range(G):
                row = b - G + 1 + j
                tl.store(out_ptr + row * L + offs_l, neg_inf, mask=mask_tail)


    else:
        tot_blocks = tl.cdiv(L, BLOCK_L)
        neg_inf = tl.full((BLOCK_L,), float("-inf"), dtype=tl.float32)
        for z in range(0,G):
            b = tl.program_id(0)*G+z
            n_vis = tl.load(lens_ptr + b)
            offs_h = tl.arange(0, H)
            offs_i = tl.arange(0, HALF_D)
            vis_blocks_z = tl.cdiv(tl.minimum(L, n_vis), BLOCK_L)
            for lb in range(tl.program_id(1), vis_blocks_z, tl.num_programs(1)):
                offs_l = lb * BLOCK_L + tl.arange(0, BLOCK_L)
                valid = offs_l < tl.minimum(n_vis, L)
                slot = _read_slots(slots_ptr, req_ptr, b, offs_l, valid, L, R, S)
                page = slot // page_size
                off = slot % page_size
                row_base = page * row_stride

                pay = tl.load(
                    table_ptr
                    + row_base[:, None]
                    + off[:, None] * PAYLOAD_BYTES
                    + offs_i[None, :],
                    mask=valid[:, None],
                    other=0,
                )
                low = _e2m1_decode(pay & 0x0F)
                high = _e2m1_decode((pay >> 4) & 0x0F)
                sc_idx = offs_i // 16
                exps = tl.load(
                    table_ptr
                    + row_base[:, None]
                    + page_size * PAYLOAD_BYTES
                    + off[:, None] * SCALE_BYTES
                    + sc_idx[None, :],
                    mask=valid[:, None],
                    other=127,
                )
                scale = tl.cast(exps.to(tl.int32) << 23, tl.float32, bitcast=True)
                k_low = (low * scale).to(tl.bfloat16)
                k_high = (high * scale).to(tl.bfloat16)

                keys = tl.interleave(k_low, k_high)
                q = tl.load(
                    q_ptr
                    + b * stride_qb
                    + offs_h[None, :] * stride_qh
                    + tl.arange(0, 2 * HALF_D)[:, None]
                )

                acc = tl.dot(keys, q)
                s = acc.to(tl.bfloat16).to(tl.float32)
                s = tl.maximum(s, 0.0)
                w = tl.load(w_ptr + b * stride_wb + offs_h).to(tl.float32)
                s = (s * w[None, :]).to(tl.bfloat16).to(tl.float32)
                logit = tl.sum(s, axis=1).to(tl.bfloat16).to(tl.float32)
                logit = tl.where(valid, logit, float("-inf"))
                tl.store(out_ptr + b * L + offs_l, logit, mask=offs_l < L)
            for lb in range(vis_blocks_z + tl.program_id(1), tot_blocks, tl.num_programs(1)):
                offs_l = lb * BLOCK_L + tl.arange(0, BLOCK_L)
                tl.store(out_ptr + b * L + offs_l, neg_inf, mask=offs_l < L)



_C550_NATIVE_DSA_CU = r"""
#include <mcr/mc_runtime.h>
#include <stdint.h>
#include <math.h>

using Fragment = float __attribute__((ext_vector_type(2)));
using Sums = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t bits = __builtin_bit_cast(uint32_t, f);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
    return (uint16_t)((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, ((uint32_t)b) << 16);
}

__device__ __forceinline__ float round_bf16(float f) {
    return bf16_to_f32(f32_to_bf16_rne(f));
}

__device__ __forceinline__ void decode_4bytes_8fp4_to_bf16(
    uint32_t pay4,
    float scale,
    uint16_t out_bf16[8]
) {
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        uint32_t byte_v = (pay4 >> (b * 8)) & 0xffu;
        uint32_t c0 = byte_v & 0xfu;
        uint32_t c1 = (byte_v >> 4) & 0xfu;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint32_t c = (sub == 0) ? c0 : c1;
            uint32_t mag = c & 7u;
            uint32_t sign = (c & 8u) << 12;
            uint32_t hi = __builtin_mxc_byte_perm(0x40404040u, 0x3f3f3f00u, mag) & 0xffu;
            uint32_t lo = __builtin_mxc_byte_perm(0xc0804000u, 0xc0800000u, mag) & 0xffu;
            uint16_t e2m1_bf16 = (uint16_t)((hi << 8) | lo | sign);
            float val = bf16_to_f32(e2m1_bf16) * scale;
            out_bf16[b * 2 + sub] = f32_to_bf16_rne(val);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void build_req_candidate_union_g8(
    const int32_t* __restrict__ blocks,
    int32_t* __restrict__ union_blocks,
    int32_t* __restrict__ union_counts,
    int32_t* __restrict__ rel_blocks,
    int N,
    int max_blocks,
    int max_union
) {
    __shared__ uint32_t bitset[4096];
    __shared__ uint16_t word_prefix[4096];
    __shared__ uint32_t thread_sums[256];
    __shared__ uint32_t warp_totals[8];

    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int nwords = (max_blocks + 31) >> 5;
    const int capped_words = nwords < 4096 ? nwords : 4096;

    for (int w = tid; w < capped_words; w += 256) bitset[w] = 0u;
    __syncthreads();

    const int total_in = 8 * N;
    const int base_in = g * total_in;
    for (int i = tid; i < total_in; i += 256) {
        int32_t b = blocks[base_in + i];
        if (b >= 0 && b < max_blocks && (b >> 5) < capped_words) {
            atomicOr(&bitset[b >> 5], 1u << (b & 31));
        }
    }
    __syncthreads();

    const int w_start = tid * 16;
    uint32_t local_sum = 0;
    uint16_t local_pref[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int w = w_start + k;
        local_pref[k] = (uint16_t)local_sum;
        if (w < capped_words) local_sum += __popc(bitset[w]);
    }
    thread_sums[tid] = local_sum;
    __syncthreads();

    if (tid < 8) {
        uint32_t s = 0;
        for (int j = 0; j < 32; ++j) {
            uint32_t v = thread_sums[tid * 32 + j];
            thread_sums[tid * 32 + j] = s;
            s += v;
        }
        warp_totals[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t s = 0;
        for (int j = 0; j < 8; ++j) {
            uint32_t v = warp_totals[j];
            warp_totals[j] = s;
            s += v;
        }
        union_counts[g] = (int32_t)(s < (uint32_t)max_union ? s : (uint32_t)max_union);
    }
    __syncthreads();

    const uint32_t thread_base = warp_totals[tid >> 5] + thread_sums[tid];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int w = w_start + k;
        if (w < capped_words) {
            uint32_t wp = thread_base + local_pref[k];
            word_prefix[w] = (uint16_t)wp;
            uint32_t mask = bitset[w];
            while (mask != 0u) {
                int bit = __ffs(mask) - 1;
                if ((int)wp < max_union) union_blocks[g * max_union + wp] = (w << 5) + bit;
                wp++;
                mask &= (mask - 1u);
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < total_in; i += 256) {
        int32_t b = blocks[base_in + i];
        int32_t rel = -1;
        if (b >= 0 && b < max_blocks && (b >> 5) < capped_words) {
            uint32_t w = (uint32_t)(b >> 5);
            uint32_t lower_mask = (1u << (b & 31)) - 1u;
            uint32_t u = (uint32_t)word_prefix[w] + (uint32_t)__popc(bitset[w] & lower_mask);
            if ((int)u < max_union) rel = (int32_t)u;
        }
        rel_blocks[base_in + i] = rel;
    }
}

template<bool IS_UNION, int DIRECT_RATIO>
__global__ __launch_bounds__(256, 3)
void native_fp4_indexer_g8_kernel(
    const int64_t* __restrict__ req_ptr,
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ w_ptr,
    const void* __restrict__ slots_or_map,
    const int64_t* __restrict__ lens_ptr,
    const uint8_t* __restrict__ table_ptr,
    const int32_t* __restrict__ union_blocks,
    const int32_t* __restrict__ union_counts,
    float* __restrict__ out_ptr,
    int64_t L,
    int64_t out_stride,
    int64_t page_size,
    int64_t row_stride,
    int64_t map_stride0,
    int max_union
) {
    __shared__ __align__(16) uint16_t smem_keys[64][136];
    __shared__ int64_t smem_row_base[64];
    __shared__ int32_t smem_off[64];
    __shared__ int64_t smem_pos[64];
    __shared__ uint8_t smem_valid[64];
    __shared__ uint8_t smem_all_same;

    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int col16 = lane & 15;
    const int grp4 = lane >> 4;

    const int g = blockIdx.x;
    const int first_row = g * 8;
    const int b_last = first_row + 7;

    const int64_t rid = req_ptr[b_last];
    const int64_t n_vis = lens_ptr[b_last];

    if (tid == 0) {
        uint8_t same = 1;
        for (int j = 0; j < 8; ++j) {
            if (req_ptr[first_row + j] != rid || lens_ptr[first_row + j] > n_vis) {
                same = 0;
                break;
            }
        }
        smem_all_same = same;
    }
    __syncthreads();

    Fragment q_frag[2][2][8];
    float w_val[2][2][4];
    int64_t q_end[2];

    #pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
        int row = first_row + wave * 2 + qi;
        q_end[qi] = lens_ptr[row];
        #pragma unroll
        for (int htile = 0; htile < 2; ++htile) {
            int head_load = htile * 16 + col16;
            const uint16_t* q_head_ptr = q_ptr + ((int64_t)row * 32 + head_load) * 128;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                uint64_t raw64 = *reinterpret_cast<const uint64_t*>(q_head_ptr + t * 16 + grp4 * 4);
                q_frag[qi][htile][t] = __builtin_bit_cast(Fragment, raw64);
            }
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                int head_out = htile * 16 + grp4 * 4 + z;
                w_val[qi][htile][z] = bf16_to_f32(w_ptr[(int64_t)row * 32 + head_out]);
            }
        }
    }

    // 256 threads = 64 keys x 4 quarters (16 payload bytes = 32 FP4 = 1 UE8M0 scale byte)
    const int load_key = tid >> 2;
    const int load_qtr = tid & 3;

    if (IS_UNION || smem_all_same) {
        const int64_t vis_lim = n_vis < L ? n_vis : L;
        int64_t active_tiles64;
        int32_t u_cnt = 0;
        if constexpr (IS_UNION) {
            u_cnt = union_counts[g];
            active_tiles64 = (u_cnt + 7) >> 3;
        } else {
            active_tiles64 = (vis_lim > 0) ? ((vis_lim + 63) >> 6) : 0;
        }

        const int64_t chunk = (active_tiles64 + gridDim.y - 1) / gridDim.y;
        const int64_t kt_begin = (int64_t)blockIdx.y * chunk;
        int64_t kt_end = kt_begin + chunk;
        if (kt_end > active_tiles64) kt_end = active_tiles64;

        for (int64_t kt = kt_begin; kt < kt_end; ++kt) {
            if (tid < 64) {
                int64_t pos;
                bool vld;
                if constexpr (IS_UNION) {
                    int32_t u_idx = (int32_t)(kt * 8 + (tid >> 3));
                    int32_t sub8 = tid & 7;
                    if (u_idx < u_cnt) {
                        int32_t blk_id = union_blocks[(int64_t)g * max_union + u_idx];
                        pos = (int64_t)blk_id * 8 + sub8;
                        vld = (pos < vis_lim);
                    } else {
                        pos = L;
                        vld = false;
                    }
                } else {
                    pos = kt * 64 + tid;
                    vld = (pos < vis_lim);
                }
                smem_pos[tid] = pos;
                smem_valid[tid] = vld ? 1 : 0;
                if (vld) {
                    int64_t slot;
                    if constexpr (DIRECT_RATIO > 0) {
                        const int32_t* map_ptr = reinterpret_cast<const int32_t*>(slots_or_map);
                        int32_t tok = map_ptr[rid * map_stride0 + pos * DIRECT_RATIO];
                        slot = (int64_t)tok / DIRECT_RATIO;
                    } else {
                        const int64_t* sl_ptr = reinterpret_cast<const int64_t*>(slots_or_map);
                        slot = sl_ptr[(int64_t)b_last * L + pos];
                    }
                    smem_row_base[tid] = (slot / page_size) * row_stride;
                    smem_off[tid] = (int32_t)(slot % page_size);
                } else {
                    smem_row_base[tid] = 0;
                    smem_off[tid] = 0;
                }
            }
            __syncthreads();

            uint16_t dec32[32];
            if (smem_valid[load_key]) {
                const uint8_t* k_base = table_ptr + smem_row_base[load_key];
                int32_t off = smem_off[load_key];
                const uint8_t* pay_ptr = k_base + off * 64 + load_qtr * 16;
                uint4 pay16;
                if ((((uintptr_t)pay_ptr) & 15u) == 0u) {
                    pay16 = *reinterpret_cast<const uint4*>(pay_ptr);
                } else {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(pay_ptr);
                    pay16 = {p32[0], p32[1], p32[2], p32[3]};
                }
                uint8_t exp_u8 = k_base[page_size * 64 + off * 4 + load_qtr];
                float sc = __builtin_bit_cast(float, ((uint32_t)exp_u8) << 23);
                decode_4bytes_8fp4_to_bf16(pay16.x, sc, &dec32[0]);
                decode_4bytes_8fp4_to_bf16(pay16.y, sc, &dec32[8]);
                decode_4bytes_8fp4_to_bf16(pay16.z, sc, &dec32[16]);
                decode_4bytes_8fp4_to_bf16(pay16.w, sc, &dec32[24]);
            } else {
                #pragma unroll
                for (int d = 0; d < 32; ++d) dec32[d] = 0;
            }
            uint4* dst4 = reinterpret_cast<uint4*>(&smem_keys[load_key][load_qtr * 32]);
            const uint4* src4 = reinterpret_cast<const uint4*>(dec32);
            dst4[0] = src4[0];
            dst4[1] = src4[1];
            dst4[2] = src4[2];
            dst4[3] = src4[3];
            __syncthreads();

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kidx = sub * 16 + col16;
                Fragment k_frag[8];
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    uint64_t kraw = *reinterpret_cast<const uint64_t*>(&smem_keys[kidx][t * 16 + grp4 * 4]);
                    k_frag[t] = __builtin_bit_cast(Fragment, kraw);
                }

                const int64_t key_pos = smem_pos[kidx];
                const bool key_vld = (smem_valid[kidx] != 0);
                const int64_t out_col = IS_UNION ? (kt * 64 + kidx) : key_pos;

                #pragma unroll
                for (int qi = 0; qi < 2; ++qi) {
                    Sums acc0 = {0.f, 0.f, 0.f, 0.f};
                    Sums acc1 = {0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        acc0 = __builtin_mxc_mma_16x16x16bf16(q_frag[qi][0][t], k_frag[t], acc0);
                        acc1 = __builtin_mxc_mma_16x16x16bf16(q_frag[qi][1][t], k_frag[t], acc1);
                    }
                    float partial = 0.0f;
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        float s0 = round_bf16(acc0[z]);
                        s0 = s0 > 0.0f ? s0 : 0.0f;
                        partial += round_bf16(s0 * w_val[qi][0][z]);

                        float s1 = round_bf16(acc1[z]);
                        s1 = s1 > 0.0f ? s1 : 0.0f;
                        partial += round_bf16(s1 * w_val[qi][1][z]);
                    }
                    partial += __shfl_xor(partial, 16, 64);
                    partial += __shfl_xor(partial, 32, 64);

                    if (grp4 == 0 && out_col < out_stride) {
                        int row = first_row + wave * 2 + qi;
                        float logit = (key_vld && key_pos < q_end[qi]) ? round_bf16(partial) : -INFINITY;
                        out_ptr[(int64_t)row * out_stride + out_col] = logit;
                    }
                }
            }
            __syncthreads();
        }

        if constexpr (!IS_UNION) {
            const int64_t total_tiles64 = (L + 63) >> 6;
            for (int64_t kt = active_tiles64 + blockIdx.y; kt < total_tiles64; kt += gridDim.y) {
                int64_t col = kt * 64 + lane;
                if (col < L) {
                    int r0 = first_row + wave * 2;
                    out_ptr[(int64_t)r0 * out_stride + col] = -INFINITY;
                    out_ptr[(int64_t)(r0 + 1) * out_stride + col] = -INFINITY;
                }
            }
        }
    }
}

template<int DIRECT_RATIO>
__global__ __launch_bounds__(256, 2)
void native_fp4_indexer_g8_mixed_kernel(
    const int64_t* __restrict__ req_ptr,
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ w_ptr,
    const void* __restrict__ slots_or_map,
    const int64_t* __restrict__ lens_ptr,
    const uint8_t* __restrict__ table_ptr,
    float* __restrict__ out_ptr,
    int64_t L,
    int64_t page_size,
    int64_t row_stride,
    int64_t map_stride0
) {
    __shared__ uint8_t smem_all_same;
    const int tid = threadIdx.x;
    const int g = blockIdx.x;
    const int first_row = g * 8;
    const int b_last = first_row + 7;
    const int64_t rid = req_ptr[b_last];
    const int64_t n_vis = lens_ptr[b_last];

    if (tid == 0) {
        uint8_t same = 1;
        for (int j = 0; j < 8; ++j) {
            if (req_ptr[first_row + j] != rid || lens_ptr[first_row + j] > n_vis) {
                same = 0;
                break;
            }
        }
        smem_all_same = same;
    }
    __syncthreads();
    if (smem_all_same) return;

    __shared__ __align__(16) uint16_t smem_keys[64][136];
    __shared__ int64_t smem_row_base[64];
    __shared__ int32_t smem_off[64];
    __shared__ int64_t smem_pos[64];
    __shared__ uint8_t smem_valid[64];

    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int col16 = lane & 15;
    const int grp4 = lane >> 4;
    const int load_key = tid >> 2;
    const int load_qtr = tid & 3;

    Fragment q_frag[2][2][8];
    float w_val[2][2][4];
    for (int qi = 0; qi < 2; ++qi) {
        int row = first_row + wave * 2 + qi;
        for (int htile = 0; htile < 2; ++htile) {
            int head_load = htile * 16 + col16;
            const uint16_t* q_head_ptr = q_ptr + ((int64_t)row * 32 + head_load) * 128;
            for (int t = 0; t < 8; ++t) {
                uint64_t raw64 = *reinterpret_cast<const uint64_t*>(q_head_ptr + t * 16 + grp4 * 4);
                q_frag[qi][htile][t] = __builtin_bit_cast(Fragment, raw64);
            }
            for (int zz = 0; zz < 4; ++zz) {
                int head_out = htile * 16 + grp4 * 4 + zz;
                w_val[qi][htile][zz] = bf16_to_f32(w_ptr[(int64_t)row * 32 + head_out]);
            }
        }
    }

    const int64_t total_tiles64 = (L + 63) >> 6;
    for (int z = 0; z < 8; ++z) {
        int row_z = first_row + z;
        int64_t rid_z = req_ptr[row_z];
        int64_t vis_z = lens_ptr[row_z];
        int64_t lim_z = vis_z < L ? (vis_z > 0 ? vis_z : 0) : L;
        int64_t act_z64 = (lim_z > 0) ? ((lim_z + 63) >> 6) : 0;
        int owner_wave = z >> 1;
        int owner_qi = z & 1;

        const int64_t chunk_z = (act_z64 + gridDim.y - 1) / gridDim.y;
        const int64_t kt_begin_z = (int64_t)blockIdx.y * chunk_z;
        int64_t kt_end_z = kt_begin_z + chunk_z;
        if (kt_end_z > act_z64) kt_end_z = act_z64;

        for (int64_t kt = kt_begin_z; kt < kt_end_z; ++kt) {
            if (tid < 64) {
                int64_t pos = kt * 64 + tid;
                bool vld = (pos < lim_z);
                smem_pos[tid] = pos;
                smem_valid[tid] = vld ? 1 : 0;
                if (vld) {
                    int64_t slot;
                    if constexpr (DIRECT_RATIO > 0) {
                        const int32_t* map_ptr = reinterpret_cast<const int32_t*>(slots_or_map);
                        slot = (int64_t)map_ptr[rid_z * map_stride0 + pos * DIRECT_RATIO] / DIRECT_RATIO;
                    } else {
                        const int64_t* sl_ptr = reinterpret_cast<const int64_t*>(slots_or_map);
                        slot = sl_ptr[(int64_t)row_z * L + pos];
                    }
                    smem_row_base[tid] = (slot / page_size) * row_stride;
                    smem_off[tid] = (int32_t)(slot % page_size);
                } else {
                    smem_row_base[tid] = 0;
                    smem_off[tid] = 0;
                }
            }
            __syncthreads();
            if (smem_valid[load_key]) {
                const uint8_t* k_base = table_ptr + smem_row_base[load_key];
                int32_t off = smem_off[load_key];
                uint8_t exp_u8 = k_base[page_size * 64 + off * 4 + load_qtr];
                float sc = __builtin_bit_cast(float, ((uint32_t)exp_u8) << 23);
                for (int w4 = 0; w4 < 4; ++w4) {
                    uint32_t pay4 = *reinterpret_cast<const uint32_t*>(k_base + off * 64 + load_qtr * 16 + w4 * 4);
                    uint16_t dec8[8];
                    decode_4bytes_8fp4_to_bf16(pay4, sc, dec8);
                    *reinterpret_cast<uint4*>(&smem_keys[load_key][load_qtr * 32 + w4 * 8]) =
                        *reinterpret_cast<const uint4*>(dec8);
                }
            } else {
                uint4 zero4 = {0u, 0u, 0u, 0u};
                uint4* dst4 = reinterpret_cast<uint4*>(&smem_keys[load_key][load_qtr * 32]);
                dst4[0] = zero4; dst4[1] = zero4; dst4[2] = zero4; dst4[3] = zero4;
            }
            __syncthreads();

            if (wave == owner_wave) {
                for (int sub = 0; sub < 4; ++sub) {
                    const int kidx = sub * 16 + col16;
                    Sums acc0 = {0.f, 0.f, 0.f, 0.f};
                    Sums acc1 = {0.f, 0.f, 0.f, 0.f};
                    for (int t = 0; t < 8; ++t) {
                        uint64_t kraw = *reinterpret_cast<const uint64_t*>(&smem_keys[kidx][t * 16 + grp4 * 4]);
                        Fragment kf = __builtin_bit_cast(Fragment, kraw);
                        acc0 = __builtin_mxc_mma_16x16x16bf16(q_frag[owner_qi][0][t], kf, acc0);
                        acc1 = __builtin_mxc_mma_16x16x16bf16(q_frag[owner_qi][1][t], kf, acc1);
                    }
                    float partial = 0.0f;
                    for (int zz = 0; zz < 4; ++zz) {
                        float s0 = round_bf16(acc0[zz]);
                        s0 = s0 > 0.0f ? s0 : 0.0f;
                        partial += round_bf16(s0 * w_val[owner_qi][0][zz]);
                        float s1 = round_bf16(acc1[zz]);
                        s1 = s1 > 0.0f ? s1 : 0.0f;
                        partial += round_bf16(s1 * w_val[owner_qi][1][zz]);
                    }
                    partial += __shfl_xor(partial, 16, 64);
                    partial += __shfl_xor(partial, 32, 64);
                    int64_t key_pos = smem_pos[kidx];
                    if (grp4 == 0 && key_pos < L) {
                        out_ptr[(int64_t)row_z * L + key_pos] =
                            (smem_valid[kidx] && key_pos < lim_z) ? round_bf16(partial) : -INFINITY;
                    }
                }
            }
            __syncthreads();
        }
        for (int64_t kt = act_z64 + blockIdx.y; kt < total_tiles64; kt += gridDim.y) {
            int64_t col = kt * 64 + lane;
            if (wave == 0 && col < L) out_ptr[(int64_t)row_z * L + col] = -INFINITY;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void gather_rel_candidates_kernel(
    const float* __restrict__ uscores,
    const int64_t* __restrict__ lens,
    const int32_t* __restrict__ orig_blocks,
    const int32_t* __restrict__ rel_blocks,
    float* __restrict__ flat_out,
    int64_t usr,
    int N,
    int64_t width
) {
    const int row = blockIdx.x;
    const int j = blockIdx.y * 256 + threadIdx.x;
    const int cand_w = N * 8;
    if (j >= cand_w) return;
    const int b_idx = j >> 3;
    const int sub8 = j & 7;
    const int64_t orig_b = (int64_t)orig_blocks[(int64_t)row * N + b_idx];
    const int64_t rel_b = (int64_t)rel_blocks[(int64_t)row * N + b_idx];
    const int64_t pos = orig_b * 8 + sub8;
    const int64_t len = lens[row];
    float val = -INFINITY;
    if (orig_b >= 0 && rel_b >= 0 && pos < width && pos < len) {
        val = uscores[(int64_t)row * usr + rel_b * 8 + sub8];
        if (!(val == val)) val = -INFINITY;
    }
    flat_out[(int64_t)row * cand_w + j] = val;
}

extern "C" __global__ __launch_bounds__(256)
void map_picked_candidates_kernel(
    const int64_t* __restrict__ indices,
    const float* __restrict__ flat_scores,
    const int32_t* __restrict__ orig_blocks,
    int64_t* __restrict__ out_pos,
    int N,
    int K,
    int keff
) {
    const int row = blockIdx.x;
    const int j = blockIdx.y * 256 + threadIdx.x;
    if (j >= K) return;
    int64_t res = -1;
    if (j < keff) {
        const int cand_w = N * 8;
        const int64_t idx = indices[(int64_t)row * keff + j];
        if (idx >= 0 && idx < cand_w) {
            float v = flat_scores[(int64_t)row * cand_w + idx];
            if ((v == v) && v > -INFINITY) {
                int64_t blk = (int64_t)orig_blocks[(int64_t)row * N + (idx >> 3)];
                if (blk >= 0) res = blk * 8 + (idx & 7);
            }
        }
    }
    out_pos[(int64_t)row * K + j] = res;
}

__device__ __forceinline__ uint16_t float_to_sortable_bf16_u16(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    uint32_t s = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    return (uint16_t)(s >> 16);
}

template<bool PAD_WITH_WIDTH>
__global__ __launch_bounds__(256)
void radix_topk_bf16_scores_kernel(
    const float* __restrict__ scores,
    const int64_t* __restrict__ lens,
    int64_t* __restrict__ out_idx,
    int64_t stride0,
    int64_t width,
    int K
) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_hi_bucket;
    __shared__ uint32_t s_need_in_hi;
    __shared__ uint32_t s_thresh16;
    __shared__ int32_t  s_tie_rem;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_take_all;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row_ptr = scores + (int64_t)row * stride0;
    int64_t lim = width;
    if (lens != nullptr) {
        int64_t l = lens[row];
        if (l < lim) lim = l;
    }
    if (lim < 0) lim = 0;

    hist[tid] = 0u;
    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();

    const bool aligned4 = ((((uintptr_t)row_ptr) & 15u) == 0u);
    const int64_t vec_lim = aligned4 ? (lim >> 2) : 0;
    const float4* row_v4 = reinterpret_cast<const float4*>(row_ptr);

    for (int64_t vc = tid; vc < vec_lim; vc += 256) {
        float4 v4 = row_v4[vc];
        float vals[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float v = vals[s];
            if ((v == v) && v > -INFINITY) {
                atomicAdd(&hist[float_to_sortable_bf16_u16(v) >> 8], 1u);
            }
        }
    }
    for (int64_t c = (vec_lim << 2) + tid; c < lim; c += 256) {
        float v = row_ptr[c];
        if ((v == v) && v > -INFINITY) {
            atomicAdd(&hist[float_to_sortable_bf16_u16(v) >> 8], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cum = 0u;
        int found = -1;
        for (int b = 255; b >= 0; --b) {
            uint32_t cnt = hist[b];
            if (cum + cnt >= (uint32_t)K) {
                found = b;
                s_hi_bucket = (uint32_t)b;
                s_need_in_hi = (uint32_t)K - cum;
                break;
            }
            cum += cnt;
        }
        s_take_all = (found < 0) ? 1u : 0u;
    }
    __syncthreads();

    const int64_t pad_val = PAD_WITH_WIDTH ? width : -1;
    if (s_take_all) {
        for (int64_t c = tid; c < lim; c += 256) {
            float v = row_ptr[c];
            if ((v == v) && v > -INFINITY) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if ((int)pos < K) out_idx[(int64_t)row * K + pos] = c;
            }
        }
        __syncthreads();
        for (int p = (int)s_out_cnt + tid; p < K; p += 256) {
            out_idx[(int64_t)row * K + p] = pad_val;
        }
        return;
    }

    hist[tid] = 0u;
    __syncthreads();
    const uint32_t target_hi = s_hi_bucket;
    for (int64_t vc = tid; vc < vec_lim; vc += 256) {
        float4 v4 = row_v4[vc];
        float vals[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float v = vals[s];
            if ((v == v) && v > -INFINITY) {
                uint16_t k16 = float_to_sortable_bf16_u16(v);
                if ((uint32_t)(k16 >> 8) == target_hi) atomicAdd(&hist[k16 & 0xffu], 1u);
            }
        }
    }
    for (int64_t c = (vec_lim << 2) + tid; c < lim; c += 256) {
        float v = row_ptr[c];
        if ((v == v) && v > -INFINITY) {
            uint16_t k16 = float_to_sortable_bf16_u16(v);
            if ((uint32_t)(k16 >> 8) == target_hi) atomicAdd(&hist[k16 & 0xffu], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cum = 0u;
        uint32_t need = s_need_in_hi;
        uint32_t lo_found = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t cnt = hist[b];
            if (cum + cnt >= need) {
                lo_found = (uint32_t)b;
                s_tie_rem = (int32_t)(need - cum);
                break;
            }
            cum += cnt;
        }
        s_thresh16 = (target_hi << 8) | lo_found;
    }
    __syncthreads();

    const uint16_t thresh = (uint16_t)s_thresh16;
    for (int64_t vc = tid; vc < vec_lim; vc += 256) {
        float4 v4 = row_v4[vc];
        float vals[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float v = vals[s];
            if ((v == v) && v > -INFINITY) {
                uint16_t k16 = float_to_sortable_bf16_u16(v);
                int64_t c = (vc << 2) + s;
                if (k16 > thresh) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    out_idx[(int64_t)row * K + pos] = c;
                } else if (k16 == thresh) {
                    int32_t rem = atomicSub(&s_tie_rem, 1);
                    if (rem > 0) {
                        uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                        out_idx[(int64_t)row * K + pos] = c;
                    }
                }
            }
        }
    }
    for (int64_t c = (vec_lim << 2) + tid; c < lim; c += 256) {
        float v = row_ptr[c];
        if ((v == v) && v > -INFINITY) {
            uint16_t k16 = float_to_sortable_bf16_u16(v);
            if (k16 > thresh) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                out_idx[(int64_t)row * K + pos] = c;
            } else if (k16 == thresh) {
                int32_t rem = atomicSub(&s_tie_rem, 1);
                if (rem > 0) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    out_idx[(int64_t)row * K + pos] = c;
                }
            }
        }
    }
}

extern "C" {
int launch_radix_topk_bf16(
    const void* scores, const void* lens, void* out_idx,
    int rows, int64_t stride0, int64_t width, int K, int pad_with_width, mcStream_t stream
) {
    if (rows <= 0 || K <= 0) return 0;
    if (pad_with_width) {
        radix_topk_bf16_scores_kernel<true><<<rows, 256, 0, stream>>>(
            (const float*)scores, (const int64_t*)lens, (int64_t*)out_idx, stride0, width, K);
    } else {
        radix_topk_bf16_scores_kernel<false><<<rows, 256, 0, stream>>>(
            (const float*)scores, (const int64_t*)lens, (int64_t*)out_idx, stride0, width, K);
    }
    return (int)mcGetLastError();
}

int launch_native_fp4_indexer_g8(
    const void* req, const void* q, const void* w, const void* slots_or_map,
    const void* lens, const void* table, void* out,
    int bs, int64_t L, int64_t page_size, int64_t row_stride,
    int direct_ratio, int64_t map_stride0, mcStream_t stream
) {
    if (bs <= 0 || L <= 0) return 0;
    int gy = (int)((L + 63) >> 6);
    int cap = 2048 / bs;
    if (cap < 1) cap = 1;
    if (gy > cap) gy = cap;
    dim3 grid(bs, gy);
    int gy_mix = gy < 16 ? gy : 16;
    dim3 grid_mix(bs, gy_mix);
    if (direct_ratio == 1) {
        native_fp4_indexer_g8_kernel<false, 1><<<grid, 256, 0, stream>>>(
            (const int64_t*)req, (const uint16_t*)q, (const uint16_t*)w, slots_or_map,
            (const int64_t*)lens, (const uint8_t*)table, nullptr, nullptr, (float*)out,
            L, L, page_size, row_stride, map_stride0, 0);
        native_fp4_indexer_g8_mixed_kernel<1><<<grid_mix, 256, 0, stream>>>(
            (const int64_t*)req, (const uint16_t*)q, (const uint16_t*)w, slots_or_map,
            (const int64_t*)lens, (const uint8_t*)table, (float*)out,
            L, page_size, row_stride, map_stride0);
    } else if (direct_ratio == 2) {
        native_fp4_indexer_g8_kernel<false, 2><<<grid, 256, 0, stream>>>(
            (const int64_t*)req, (const uint16_t*)q, (const uint16_t*)w, slots_or_map,
            (const int64_t*)lens, (const uint8_t*)table, nullptr, nullptr, (float*)out,
            L, L, page_size, row_stride, map_stride0, 0);
        native_fp4_indexer_g8_mixed_kernel<2><<<grid_mix, 256, 0, stream>>>(
            (const int64_t*)req, (const uint16_t*)q, (const uint16_t*)w, slots_or_map,
            (const int64_t*)lens, (const uint8_t*)table, (float*)out,
            L, page_size, row_stride, map_stride0);
    } else {
        native_fp4_indexer_g8_kernel<false, 0><<<grid, 256, 0, stream>>>(
            (const int64_t*)req, (const uint16_t*)q, (const uint16_t*)w, slots_or_map,
            (const int64_t*)lens, (const uint8_t*)table, nullptr, nullptr, (float*)out,
            L, L, page_size, row_stride, 0, 0);
        native_fp4_indexer_g8_mixed_kernel<0><<<grid_mix, 256, 0, stream>>>(
            (const int64_t*)req, (const uint16_t*)q, (const uint16_t*)w, slots_or_map,
            (const int64_t*)lens, (const uint8_t*)table, (float*)out,
            L, page_size, row_stride, 0);
    }
    return (int)mcGetLastError();
}

int launch_native_fp4_indexer_union_g8(
    const void* req, const void* q, const void* w, const void* slots_or_map,
    const void* lens, const void* table,
    const void* union_blocks, const void* union_counts, void* out,
    int bs, int64_t L, int64_t out_stride, int64_t page_size, int64_t row_stride,
    int direct_ratio, int64_t map_stride0, int max_union, mcStream_t stream
) {
    if (bs <= 0 || L <= 0 || max_union <= 0) return 0;
    int gy = (max_union + 7) >> 3;
    int cap = 1024 / bs;
    if (cap < 1) cap = 1;
    if (gy > cap) gy = cap;
    dim3 grid(bs, gy);
    if (direct_ratio == 1) {
        native_fp4_indexer_g8_kernel<true, 1><<<grid, 256, 0, stream>>>(
            (const int64_t*)req, (const uint16_t*)q, (const uint16_t*)w, slots_or_map,
            (const int64_t*)lens, (const uint8_t*)table,
            (const int32_t*)union_blocks, (const int32_t*)union_counts, (float*)out,
            L, out_stride, page_size, row_stride, map_stride0, max_union);
    } else if (direct_ratio == 2) {
        native_fp4_indexer_g8_kernel<true, 2><<<grid, 256, 0, stream>>>(
            (const int64_t*)req, (const uint16_t*)q, (const uint16_t*)w, slots_or_map,
            (const int64_t*)lens, (const uint8_t*)table,
            (const int32_t*)union_blocks, (const int32_t*)union_counts, (float*)out,
            L, out_stride, page_size, row_stride, map_stride0, max_union);
    } else {
        native_fp4_indexer_g8_kernel<true, 0><<<grid, 256, 0, stream>>>(
            (const int64_t*)req, (const uint16_t*)q, (const uint16_t*)w, slots_or_map,
            (const int64_t*)lens, (const uint8_t*)table,
            (const int32_t*)union_blocks, (const int32_t*)union_counts, (float*)out,
            L, out_stride, page_size, row_stride, 0, max_union);
    }
    return (int)mcGetLastError();
}

int launch_build_req_candidate_union_g8(
    const void* blocks, void* union_blocks, void* union_counts, void* rel_blocks,
    int bs, int N, int max_blocks, int max_union, mcStream_t stream
) {
    if (bs <= 0 || N <= 0) return 0;
    build_req_candidate_union_g8<<<bs, 256, 0, stream>>>(
        (const int32_t*)blocks, (int32_t*)union_blocks, (int32_t*)union_counts, (int32_t*)rel_blocks,
        N, max_blocks, max_union);
    return (int)mcGetLastError();
}

int launch_gather_rel_candidates(
    const void* uscores, const void* lens, const void* orig_blocks, const void* rel_blocks,
    void* flat_out, int rows, int64_t usr, int N, int64_t width, mcStream_t stream
) {
    if (rows <= 0 || N <= 0) return 0;
    int gy = (N * 8 + 255) >> 8;
    gather_rel_candidates_kernel<<<dim3(rows, gy), 256, 0, stream>>>(
        (const float*)uscores, (const int64_t*)lens, (const int32_t*)orig_blocks,
        (const int32_t*)rel_blocks, (float*)flat_out, usr, N, width);
    return (int)mcGetLastError();
}

int launch_map_picked_candidates(
    const void* indices, const void* flat_scores, const void* orig_blocks,
    void* out_pos, int rows, int N, int K, int keff, mcStream_t stream
) {
    if (rows <= 0 || K <= 0) return 0;
    int gy = (K + 255) >> 8;
    map_picked_candidates_kernel<<<dim3(rows, gy), 256, 0, stream>>>(
        (const int64_t*)indices, (const float*)flat_scores, (const int32_t*)orig_blocks,
        (int64_t*)out_pos, N, K, keff);
    return (int)mcGetLastError();
}
}
"""

_NATIVE_DSA_LIB = None


def _get_c550_decode_indexer_lib():
    global _NATIVE_DSA_LIB
    if _NATIVE_DSA_LIB is not None:
        return _NATIVE_DSA_LIB if _NATIVE_DSA_LIB is not False else None

    so_override = os.environ.get("SGLANG_C550_DECODE_INDEXER_SO")
    default_dir = os.environ.get(
        "ELASTIC_C550_SO_DIR", "/data-tefa/serving/muxi-elastic/c550-kernels"
    )
    src_hash = hashlib.sha256(_C550_NATIVE_DSA_CU.encode("utf-8")).hexdigest()[:12]
    candidates = []
    if so_override:
        candidates.append(Path(so_override))
    candidates.append(Path(default_dir) / f"c550_decode_fp4_indexer_{src_hash}.so")
    tmp_so = Path(f"/tmp/c550_decode_fp4_indexer_{src_hash}.so")
    candidates.append(tmp_so)

    so_path = next((p for p in candidates if p.is_file()), None)
    if so_path is None:
        mxcc = Path("/opt/maca/mxgpu_llvm/bin/mxcc")
        if not mxcc.is_file():
            _NATIVE_DSA_LIB = False
            return None
        tmp_cu = Path(f"/tmp/c550_decode_fp4_indexer_{src_hash}_{os.getpid()}.cu")
        tmp_build = Path(f"/tmp/c550_decode_fp4_indexer_{src_hash}_{os.getpid()}.so")
        try:
            tmp_cu.write_text(_C550_NATIVE_DSA_CU)
            subprocess.run(
                [
                    str(mxcc),
                    "-w",
                    "-x",
                    "maca",
                    "--offload-arch=xcore1002",
                    "--offload-arch=xcore1004",
                    "-O3",
                    "-std=c++17",
                    "-I/opt/maca/include",
                    "-shared",
                    "-fPIC",
                    str(tmp_cu),
                    "-L/opt/maca/lib",
                    "-lmcruntime",
                    "-o",
                    str(tmp_build),
                ],
                check=True,
            )
            os.replace(tmp_build, tmp_so)
            so_path = tmp_so
        except Exception:
            _NATIVE_DSA_LIB = False
            return None
        finally:
            tmp_cu.unlink(missing_ok=True)
            tmp_build.unlink(missing_ok=True)

    try:
        lib = ctypes.CDLL(str(so_path))
        lib.launch_native_fp4_indexer_g8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.launch_native_fp4_indexer_g8.restype = ctypes.c_int
        lib.launch_native_fp4_indexer_union_g8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_native_fp4_indexer_union_g8.restype = ctypes.c_int
        lib.launch_build_req_candidate_union_g8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_build_req_candidate_union_g8.restype = ctypes.c_int
        lib.launch_gather_rel_candidates.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.launch_gather_rel_candidates.restype = ctypes.c_int
        lib.launch_map_picked_candidates.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_map_picked_candidates.restype = ctypes.c_int
        lib.launch_radix_topk_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_radix_topk_bf16.restype = ctypes.c_int
        _NATIVE_DSA_LIB = lib
        return lib
    except Exception:
        _NATIVE_DSA_LIB = False
        return None


def direct_slots_enabled(q, req, mapping, ratio):
    return (
        os.environ.get("SGLANG_C550_DIRECT_INDEX") == "1"
        and 8 <= q.shape[0] <= 256
        and q.shape[0] % 8 == 0
        and q.shape[1:] == (32, 128)
        and req.numel() == q.shape[0]
        and mapping.stride(1) == 1
        and ratio in (1, 2)
        and not supports_fp4_to_fp_scaled(q.device)
    )


def sparse_candidate_consume_enabled(q, req, mapping, ratio, block_size=8):
    return (
        os.environ.get("SGLANG_C550_SPARSE_CANDIDATE_CONSUME") == "1"
        and block_size == 8
        and direct_slots_enabled(q, req, mapping, ratio)
    )


def build_candidate_block_union(
    blocks: torch.Tensor,
    lmax: int,
    block_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Build per-request 8-row union of candidate blocks (covers up to 131,072 blocks = 1M cols)."""
    rows, n = blocks.shape
    if block_size != 8 or rows < 8 or rows % 8 != 0 or n <= 0:
        return None
    max_blocks = triton.cdiv(lmax, 8)
    if max_blocks <= 0 or max_blocks > 131072:
        return None
    bs = rows // 8
    max_union = min(8 * n, max_blocks)
    blocks_c = blocks.to(torch.int32).contiguous()

    if blocks_c.is_cuda:
        lib = _get_c550_decode_indexer_lib()
        if lib is None:
            return None
        union_blocks = torch.empty((bs, max_union), dtype=torch.int32, device=blocks_c.device)
        union_counts = torch.empty((bs,), dtype=torch.int32, device=blocks_c.device)
        rel_blocks = torch.empty_like(blocks_c)
        stream = ctypes.c_void_p(torch.cuda.current_stream(blocks_c.device).cuda_stream)
        rc = lib.launch_build_req_candidate_union_g8(
            blocks_c.data_ptr(),
            union_blocks.data_ptr(),
            union_counts.data_ptr(),
            rel_blocks.data_ptr(),
            bs,
            n,
            max_blocks,
            max_union,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"build_req_candidate_union_g8 failed ({rc})")
        return union_blocks, union_counts, rel_blocks

    # CPU fallback for unit tests (TRITON_INTERPRET=1)
    union_blocks = torch.full((bs, max_union), -1, dtype=torch.int32)
    union_counts = torch.zeros((bs,), dtype=torch.int32)
    rel_blocks = torch.full_like(blocks_c, -1)
    for g in range(bs):
        grp = blocks_c[g * 8 : (g + 1) * 8]
        uniq = sorted({int(x) for x in grp.flatten().tolist() if 0 <= int(x) < max_blocks})
        uniq = uniq[:max_union]
        union_counts[g] = len(uniq)
        if uniq:
            union_blocks[g, : len(uniq)] = torch.tensor(uniq, dtype=torch.int32)
        lookup = {b_id: u_idx for u_idx, b_id in enumerate(uniq)}
        for r in range(8):
            for col in range(n):
                b_id = int(grp[r, col])
                rel_blocks[g * 8 + r, col] = lookup.get(b_id, -1)
    return union_blocks, union_counts, rel_blocks


def fp4_index_logits_decode_candidate_union(
    q: torch.Tensor,
    weights: torch.Tensor,
    mapping: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    req: torch.Tensor,
    blocks: torch.Tensor,
    union_blocks: torch.Tensor,
    union_counts: torch.Tensor,
    rel_blocks: torch.Tensor,
    *,
    direct_ratio: int,
    lmax: int,
    topk: int,
) -> torch.Tensor:
    """Score ONLY the per-request union of candidate blocks and return top-k positions [rows, topk]."""
    assert q.dtype == torch.bfloat16 and q.shape[1:] == (32, INDEX_HEAD_DIM)
    rows = q.shape[0]
    bs = rows // 8
    n = blocks.shape[1]
    max_union = union_blocks.shape[1]
    k = min(topk, lmax)
    if rows == 0 or lmax == 0 or n == 0 or k == 0:
        return torch.full((rows, k), -1, dtype=torch.int64, device=q.device)

    q_c = q.contiguous()
    w_c = weights.to(torch.bfloat16).contiguous()
    lens_c = lens.to(torch.int64).contiguous()
    req_c = req.to(torch.int64).contiguous()
    blocks_c = blocks.to(torch.int32).contiguous()
    rel_c = rel_blocks.to(torch.int32).contiguous()

    if q_c.is_cuda:
        lib = _get_c550_decode_indexer_lib()
        if lib is not None:
            uscores = torch.empty((rows, max_union * 8), dtype=torch.float32, device=q_c.device)
            flat_cand = torch.empty((rows, n * 8), dtype=torch.float32, device=q_c.device)
            out_pos = torch.empty((rows, k), dtype=torch.int64, device=q_c.device)
            stream = ctypes.c_void_p(torch.cuda.current_stream(q_c.device).cuda_stream)
            rc = lib.launch_native_fp4_indexer_union_g8(
                req_c.data_ptr(),
                q_c.data_ptr(),
                w_c.data_ptr(),
                mapping.data_ptr(),
                lens_c.data_ptr(),
                table.data_ptr(),
                union_blocks.data_ptr(),
                union_counts.data_ptr(),
                uscores.data_ptr(),
                bs,
                lmax,
                max_union * 8,
                page_size,
                table.stride(0),
                direct_ratio,
                mapping.stride(0),
                max_union,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"native_fp4_indexer_union_g8 failed ({rc})")
            rc = lib.launch_gather_rel_candidates(
                uscores.data_ptr(),
                lens_c.data_ptr(),
                blocks_c.data_ptr(),
                rel_c.data_ptr(),
                flat_cand.data_ptr(),
                rows,
                uscores.stride(0),
                n,
                lmax,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"gather_rel_candidates failed ({rc})")
            keff = min(k, n * 8)
            if os.environ.get("SGLANG_C550_RADIX_TOPK") == "1":
                picked_idx = torch.empty((rows, keff), dtype=torch.int64, device=q_c.device)
                rc = lib.launch_radix_topk_bf16(
                    flat_cand.data_ptr(),
                    ctypes.c_void_p(0),
                    picked_idx.data_ptr(),
                    rows,
                    flat_cand.stride(0),
                    n * 8,
                    keff,
                    1,
                    stream,
                )
                if rc != 0:
                    raise RuntimeError(f"radix_topk_bf16 failed ({rc})")
            else:
                picked_idx = flat_cand.topk(keff, dim=-1, sorted=False).indices.contiguous()
            rc = lib.launch_map_picked_candidates(
                picked_idx.data_ptr(),
                flat_cand.data_ptr(),
                blocks_c.data_ptr(),
                out_pos.data_ptr(),
                rows,
                n,
                k,
                keff,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"map_picked_candidates failed ({rc})")
            return out_pos

    # Fallback path (CPU TRITON_INTERPRET=1 or missing mxcc): score union slots via Triton kernel
    union_slots = torch.zeros((rows, max_union * 8), dtype=torch.int64, device=q_c.device)
    union_pos = torch.full((rows, max_union * 8), lmax, dtype=torch.int64, device=q_c.device)
    offs8 = torch.arange(8, dtype=torch.int64, device=q_c.device)
    for g in range(bs):
        u_cnt = int(union_counts[g].item())
        if u_cnt > 0:
            ub = union_blocks[g, :u_cnt].to(torch.int64)
            pos_g = (ub[:, None] * 8 + offs8[None, :]).flatten()
            clamped = pos_g.clamp(0, lmax - 1)
            for j in range(8):
                r = g * 8 + j
                rid = int(req_c[r].item())
                sl = mapping[rid, clamped * direct_ratio].to(torch.int64) // direct_ratio
                union_slots[r, : u_cnt * 8] = sl
                union_pos[r, : u_cnt * 8] = pos_g
    full_u_lens = torch.full((rows,), max_union * 8, dtype=torch.int64, device=q_c.device)
    uscores = fp4_index_logits_decode(q_c, w_c, union_slots, full_u_lens, table, page_size)
    uscores = uscores.masked_fill(union_pos >= lens_c[:, None], float("-inf"))

    flat_cand = torch.full((rows, n * 8), float("-inf"), dtype=torch.float32, device=q_c.device)
    for r in range(rows):
        row_len = int(lens_c[r].item())
        for b_i in range(n):
            ob = int(blocks_c[r, b_i].item())
            rb = int(rel_c[r, b_i].item())
            if ob >= 0 and rb >= 0:
                for sub in range(8):
                    pos = ob * 8 + sub
                    if pos < lmax and pos < row_len:
                        flat_cand[r, b_i * 8 + sub] = uscores[r, rb * 8 + sub]
    keff = min(k, n * 8)
    top = flat_cand.topk(keff, dim=-1, sorted=False)
    b_of_pick = top.indices // 8
    picked = blocks_c.to(torch.int64).gather(1, b_of_pick) * 8 + (top.indices % 8)
    picked = picked.masked_fill(~(top.values > float("-inf")), -1)
    if picked.shape[1] < k:
        picked = torch.nn.functional.pad(picked, (0, k - picked.shape[1]), value=-1)
    return picked


def decode_radix_topk_indices(
    scores: torch.Tensor,
    lens: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Exact 2-pass 8-bit radix top-k over bf16-rounded fp32 decode scores [rows, width]."""
    if (
        scores.is_cuda
        and scores.ndim == 2
        and scores.dtype == torch.float32
        and scores.stride(1) == 1
        and os.environ.get("SGLANG_C550_RADIX_TOPK") == "1"
    ):
        lib = _get_c550_decode_indexer_lib()
        if lib is not None:
            rows, width = scores.shape
            if rows == 0 or k == 0:
                return torch.empty((rows, k), dtype=torch.int64, device=scores.device)
            lens_c = lens.to(torch.int64).contiguous()
            out_idx = torch.empty((rows, k), dtype=torch.int64, device=scores.device)
            stream = ctypes.c_void_p(torch.cuda.current_stream(scores.device).cuda_stream)
            rc = lib.launch_radix_topk_bf16(
                scores.data_ptr(),
                lens_c.data_ptr(),
                out_idx.data_ptr(),
                rows,
                scores.stride(0),
                width,
                k,
                1,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"radix_topk_bf16 failed ({rc})")
            return out_idx
    return scores.topk(k, dim=-1, sorted=False).indices


def _direct_grid(rows, length):
    block = int(os.environ.get("SGLANG_C550_INDEX_TILE", "64"))
    if block not in (32, 64, 128):
        raise ValueError("SGLANG_C550_INDEX_TILE must be 32, 64 or 128")
    return block, min(triton.cdiv(length, block), 1024 // (rows // 8))


def fp4_index_logits_decode(
    q: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    req=None,
    *,
    direct_ratio=0,
    direct_length=None,
) -> torch.Tensor:
    """Return ``[B, L]`` FP4 index logits using the supported internal kernel.

    The six-argument public contract intentionally matches
    ``sm90_fp4_indexer.fp4_index_logits_decode``.  Benchmark/autotune tools may
    set ``SGLANG_FP4_INDEXER_KERNEL`` to exercise one internal kernel.
    """
    assert q.dtype == torch.bfloat16 and q.shape[-1] == INDEX_HEAD_DIM
    batch, heads, _ = q.shape
    length = slots.shape[1]
    if direct_ratio:
        assert direct_slots_enabled(q, req, slots, direct_ratio)
        assert 0 <= direct_length <= length // direct_ratio
        length = direct_length
    assert table.dtype == torch.uint8 and table.dim() == 2
    q = q.contiguous()
    weights = weights.to(torch.bfloat16).contiguous()
    if not direct_ratio:
        slots = slots.contiguous()
    lens = lens.to(torch.int64).contiguous()
    out = torch.empty((batch, length), dtype=torch.float32, device=q.device)
    if length == 0:
        return out

    kernel = _fp4_index_logits_kernel_manual
    if supports_fp4_to_fp_scaled(q.device):
        assert _fp4_index_logits_kernel_cvt is not None
        kernel = _fp4_index_logits_kernel_cvt

    if req is not None and batch % 8 == 0 and heads == 32 and req.numel()==batch and kernel is _fp4_index_logits_kernel_manual:
        req_c = req.to(torch.int64).contiguous()
        if q.is_cuda and os.environ.get("SGLANG_C550_NATIVE_DECODE_INDEXER") == "1":
            lib = _get_c550_decode_indexer_lib()
            if lib is not None:
                stream = ctypes.c_void_p(torch.cuda.current_stream(q.device).cuda_stream)
                rc = lib.launch_native_fp4_indexer_g8(
                    req_c.data_ptr(),
                    q.data_ptr(),
                    weights.data_ptr(),
                    slots.data_ptr(),
                    lens.data_ptr(),
                    table.data_ptr(),
                    out.data_ptr(),
                    batch // 8,
                    length,
                    page_size,
                    table.stride(0),
                    int(direct_ratio),
                    slots.stride(0) if direct_ratio else 0,
                    stream,
                )
                if rc != 0:
                    raise RuntimeError(f"native_fp4_indexer_g8 failed ({rc})")
                return out
        block, grid = _direct_grid(batch, length) if direct_ratio else (64, 256)
        shared_logits[(batch // 8, grid)](
            req_c, q, weights, slots, lens, table, out, length,
            page_size, table.stride(0), q.stride(0), q.stride(1), weights.stride(0),
            H=32, HALF_D=64, BLOCK_L=block, G=8, R=direct_ratio,
            S=slots.stride(0) if direct_ratio else 0, num_warps=4, num_stages=1,
        )
        return out
    out.fill_(float("-inf"))
    grid = lambda meta: (batch, min(32,triton.cdiv(length, meta["BLOCK_L"]))) if kernel is _fp4_index_logits_kernel_manual else (batch,triton.cdiv(length, meta["BLOCK_L"]))
    kernel[grid](
        q,
        weights,
        slots,
        lens,
        table,
        out,
        length,
        page_size,
        table.stride(0),
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        H=heads,
        HALF_D=INDEX_HEAD_DIM // 2,
        **({"BLOCK_L":32,"num_warps":2,"num_stages":1} if kernel is _fp4_index_logits_kernel_manual else {}),
    )
    return out
