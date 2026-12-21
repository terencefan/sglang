"""Unit tests for C550 Decode Round-8: DSpark confidence ragged verify + Engram."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGRAM_PATH = REPO_ROOT / "python" / "sglang" / "srt" / "layers" / "engram.py"


def _load_engram_module():
    """Load engram.py with minimal stubs for CPU unit testing."""

    def _ensure_pkg(name: str):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = []
            sys.modules[name] = m
        return sys.modules[name]

    for pkg in (
        "sglang",
        "sglang.kernels",
        "sglang.kernels.ops",
        "sglang.kernels.ops.attention",
        "sglang.kernels.ops.attention.dsv4",
        "sglang.kernels.ops.attention.dsv4.torch_quant",
        "sglang.kernels.ops.embeddings",
        "sglang.kernels.ops.embeddings.engram_hash",
        "sglang.kernels.ops.embeddings.engram_gate",
        "sglang.kernels.ops.embeddings.engram_gather",
        "sglang.srt",
        "sglang.srt.distributed",
        "sglang.srt.environ",
        "sglang.srt.layers",
        "sglang.srt.layers.dp_attention",
        "sglang.srt.layers.linear",
        "sglang.srt.layers.quantization",
        "sglang.srt.layers.quantization.base_config",
        "sglang.srt.managers",
        "sglang.srt.managers.schedule_batch",
        "sglang.srt.model_executor",
        "sglang.srt.model_executor.forward_batch_info",
        "sglang.srt.models",
        "sglang.srt.models.deepseek_common",
        "sglang.srt.models.deepseek_common.online_rotation",
        "sglang.srt.runtime_context",
        "sglang.srt.speculative",
        "sglang.srt.speculative.ragged_verify",
        "sglang.srt.utils",
        "sglang.srt.utils.hf_transformers",
        "sglang.srt.utils.hf_transformers.tokenizer",
    ):
        _ensure_pkg(pkg)

    tq = sys.modules["sglang.kernels.ops.attention.dsv4.torch_quant"]
    tq.FP8_BLOCK_SIZE = 128
    tq.INT8_BLOCK_SIZE = 128

    engram_hash_mod = sys.modules["sglang.kernels.ops.embeddings.engram_hash"]
    engram_hash_mod.MODE_DECODE = 0
    engram_hash_mod.MODE_VERIFY = 1
    engram_hash_mod.MODE_EXTEND = 2
    engram_hash_mod.engram_commit_history = lambda *a, **k: None
    engram_hash_mod.engram_hash_ids = lambda *a, **k: None
    engram_hash_mod.engram_hash_ids_and_commit = lambda *a, **k: None

    sys.modules["sglang.kernels.ops.embeddings.engram_gate"].fused_engram_gate = None
    sys.modules["sglang.kernels.ops.embeddings.engram_gather"].engram_gather = None
    sys.modules["sglang.srt.distributed"].tensor_model_parallel_all_reduce = None
    sys.modules["sglang.srt.environ"].envs = SimpleNamespace()
    for sym in (
        "attn_cp_all_gather_into_tensor",
        "dp_gather_replicate",
        "dp_reduce_scatter_tensor",
        "dp_scatter",
        "get_global_dp_buffer_len",
        "is_dp_gatherv_active",
    ):
        setattr(sys.modules["sglang.srt.layers.dp_attention"], sym, None)
    sys.modules["sglang.srt.layers.linear"].ReplicatedLinear = object
    sys.modules["sglang.srt.layers.quantization.base_config"].QuantizationConfig = object
    sys.modules["sglang.srt.managers.schedule_batch"].MM_PAD_SHIFT_VALUE = 1 << 30
    sys.modules["sglang.srt.model_executor.forward_batch_info"].ForwardBatch = object
    rot = sys.modules["sglang.srt.models.deepseek_common.online_rotation"]
    rot.build_rotation = None
    rot.get_online_rotation_module_config = None
    rc = sys.modules["sglang.srt.runtime_context"]
    rc.get_model = None
    rc.get_parallel = None
    rc.get_serving = None
    utils = sys.modules["sglang.srt.utils"]
    utils.add_prefix = lambda *a, **k: ""
    utils.is_cuda = lambda: False
    utils.is_maca = lambda: False
    utils.load_library_fn = None
    sys.modules["sglang.srt.utils.hf_transformers.tokenizer"].get_tokenizer = None

    def _resolve_ragged_verify_layout(fb):
        si = getattr(fb, "spec_info", None)
        return getattr(si, "ragged_verify_layout", None) if si is not None else None

    sys.modules[
        "sglang.srt.speculative.ragged_verify"
    ].resolve_ragged_verify_layout = _resolve_ragged_verify_layout

    spec = importlib.util.spec_from_file_location("test_engram_mod", ENGRAM_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_hasher(mod, pool_size=16, max_ngram=3, num_layers=2, num_heads=4, vocab=64):
    torch.manual_seed(42)
    hasher = mod.EngramHasher.__new__(mod.EngramHasher)
    torch.nn.Module.__init__(hasher)
    hasher.max_ngram_size = max_ngram
    hasher.pad_id = 0
    hasher.image_token_id = None
    hasher.register_buffer("token_map", torch.arange(vocab, dtype=torch.int64), persistent=False)
    hasher.register_buffer(
        "multipliers",
        torch.randint(1, 1000, (num_layers, max_ngram), dtype=torch.int64) * 2 + 1,
        persistent=False,
    )
    hasher.register_buffer(
        "primes",
        torch.full((num_layers, max_ngram - 1, num_heads), 97, dtype=torch.int64),
        persistent=False,
    )
    hasher.register_buffer(
        "offsets",
        torch.arange((max_ngram - 1) * num_heads, dtype=torch.int64)
        .unsqueeze(0)
        .repeat(num_layers, 1)
        * 97,
        persistent=False,
    )
    hasher.history = torch.randint(1, vocab, (pool_size, max_ngram - 1), dtype=torch.int32)
    hasher.pad_row = pool_size - 1
    return hasher


def _mode(name: str):
    return SimpleNamespace(
        is_idle=lambda: name == "idle",
        is_decode=lambda: name == "decode",
        is_target_verify=lambda: name == "target_verify",
        is_extend=lambda: name == "extend",
    )


def _make_qo_indptr(lens: list[int]) -> torch.Tensor:
    out = [0]
    for v in lens:
        out.append(out[-1] + v)
    return torch.tensor(out, dtype=torch.int32)


def test_engram_ragged_verify_matches_uniform_verify():
    mod = _load_engram_module()
    hasher = _make_hasher(mod)
    bs, block = 4, 8
    num_tokens = bs * block
    input_ids = torch.randint(1, 60, (num_tokens,), dtype=torch.int64)
    positions = torch.cat([torch.arange(10, 10 + block) for _ in range(bs)])
    req_slots = torch.tensor([1, 3, 5, 7], dtype=torch.int64)

    fb_uniform = SimpleNamespace(
        forward_mode=_mode("target_verify"),
        req_pool_indices=req_slots,
        positions=positions,
        out_cache_loc=None,
        engram_history=None,
        spec_info=SimpleNamespace(draft_token_num=block, ragged_verify_layout=None),
    )
    qo = _make_qo_indptr([block] * bs)
    fb_ragged = SimpleNamespace(
        forward_mode=_mode("target_verify"),
        req_pool_indices=req_slots,
        positions=positions,
        out_cache_loc=None,
        engram_history=None,
        spec_info=SimpleNamespace(
            draft_token_num=block,
            ragged_verify_layout=SimpleNamespace(
                qo_indptr_device=qo,
                extend_start_loc=qo[:-1].clone(),
            ),
        ),
    )

    hist_before = hasher.history.clone()
    out_uniform = hasher(input_ids, fb_uniform)
    out_ragged = hasher(input_ids, fb_ragged)

    assert torch.equal(out_uniform, out_ragged)
    assert torch.equal(hasher.history, hist_before)


def test_engram_ragged_verify_heterogeneous_and_padded_matches_extend():
    mod = _load_engram_module()
    hasher = _make_hasher(mod)
    lens = [3, 8, 1, 5]
    total_real = sum(lens)
    graph_tokens = 24
    req_slots = torch.tensor([2, 4, 6, 8], dtype=torch.int64)

    real_ids = torch.randint(1, 60, (total_real,), dtype=torch.int64)
    pad_ids = torch.zeros(graph_tokens - total_real, dtype=torch.int64)
    input_ids_padded = torch.cat([real_ids, pad_ids])

    real_pos = torch.cat([torch.arange(20 + i * 5, 20 + i * 5 + l) for i, l in enumerate(lens)])
    pos_padded = torch.cat([real_pos, torch.zeros(graph_tokens - total_real, dtype=torch.int64)])

    qo = _make_qo_indptr(lens)
    fb_ragged = SimpleNamespace(
        forward_mode=_mode("target_verify"),
        req_pool_indices=req_slots,
        positions=pos_padded,
        out_cache_loc=None,
        engram_history=None,
        spec_info=SimpleNamespace(
            draft_token_num=8,
            ragged_verify_layout=SimpleNamespace(
                qo_indptr_device=qo,
                extend_start_loc=qo[:-1].clone(),
            ),
        ),
    )

    hist_before = hasher.history.clone()
    out_ragged = hasher(input_ids_padded, fb_ragged)
    assert torch.equal(hasher.history, hist_before)
    assert out_ragged.shape[0] == graph_tokens

    hasher_ref = _make_hasher(mod)
    hasher_ref.history = hist_before.clone()
    fb_ext = SimpleNamespace(
        forward_mode=_mode("extend"),
        req_pool_indices=req_slots,
        positions=real_pos,
        out_cache_loc=None,
        engram_history=None,
        extend_seq_lens=torch.tensor(lens, dtype=torch.int32),
        extend_start_loc=qo[:-1].clone(),
        extend_seq_lens_cpu=lens,
    )
    out_ref = hasher_ref(real_ids, fb_ext)
    assert torch.equal(out_ragged[:total_real], out_ref)


def test_engram_ragged_verify_uses_refreshed_qo_indptr_not_stale_extend_start_loc():
    mod = _load_engram_module()
    hasher = _make_hasher(mod)
    req_slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64)

    cap_qo = _make_qo_indptr([4, 4, 4, 4])
    stale_starts = cap_qo[:-1].clone()
    layout = SimpleNamespace(qo_indptr_device=cap_qo, extend_start_loc=stale_starts)

    live_lens = [2, 6, 1, 3]
    live_qo = _make_qo_indptr(live_lens)
    layout.qo_indptr_device.copy_(live_qo)

    real_ids = torch.randint(1, 60, (12,), dtype=torch.int64)
    ids_padded = torch.cat([real_ids, torch.zeros(4, dtype=torch.int64)])
    real_pos = torch.cat([torch.arange(5, 5 + l) for l in live_lens])
    pos_padded = torch.cat([real_pos, torch.zeros(4, dtype=torch.int64)])

    fb_replay = SimpleNamespace(
        forward_mode=_mode("target_verify"),
        req_pool_indices=req_slots,
        positions=pos_padded,
        out_cache_loc=None,
        engram_history=None,
        spec_info=SimpleNamespace(draft_token_num=8, ragged_verify_layout=layout),
    )
    hist_before = hasher.history.clone()
    out_replay = hasher(ids_padded, fb_replay)

    hasher_ref = _make_hasher(mod)
    hasher_ref.history = hist_before.clone()
    fb_ext = SimpleNamespace(
        forward_mode=_mode("extend"),
        req_pool_indices=req_slots,
        positions=real_pos,
        out_cache_loc=None,
        engram_history=None,
        extend_seq_lens=torch.tensor(live_lens, dtype=torch.int32),
        extend_start_loc=live_qo[:-1].clone(),
        extend_seq_lens_cpu=live_lens,
    )
    out_ref = hasher_ref(real_ids, fb_ext)
    assert torch.equal(out_replay[:12], out_ref)


def test_deepseek_v4_hook_allows_ragged_on_pd_decode_only():
    hook_path = REPO_ROOT / "python" / "sglang" / "srt" / "arg_groups" / "deepseek_v4_hook.py"
    src = hook_path.read_text(encoding="utf-8")
    assert 'cfg.disaggregation_mode != "decode"' in src
    assert "requires static verify on prefill" in src


def test_token_req_indices_ragged_verify_with_padding():
    _load_engram_module()
    for pkg in (
        "sglang.kernels.ops.gemm",
        "sglang.kernels.ops.gemm.bf16_fp32",
        "sglang.kernels.ops.layernorm",
        "sglang.kernels.ops.layernorm.rmsnorm_fp32",
        "sglang.srt.layers.attention",
        "sglang.srt.layers.attention.dsv4",
        "sglang.srt.layers.attention.dsv4.index_cache_kind",
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = []
            sys.modules[pkg] = m
    tq = sys.modules["sglang.kernels.ops.attention.dsv4.torch_quant"]
    tq.fake_quant_compressed_kv = None
    tq.fake_quant_fp4 = None
    sys.modules["sglang.kernels.ops.gemm.bf16_fp32"].linear_bf16_fp32 = None
    sys.modules["sglang.kernels.ops.layernorm.rmsnorm_fp32"].rmsnorm_fp32 = None
    sys.modules["sglang.srt.layers.attention.dsv4.index_cache_kind"].dsv4_index_cache_kind = None

    sparse_path = (
        REPO_ROOT / "python" / "sglang" / "srt" / "layers" / "attention" / "dsv4" / "dsv41_sparse.py"
    )
    spec = importlib.util.spec_from_file_location("test_dsv41_sparse_mod", sparse_path)
    smod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smod)

    req_slots = torch.tensor([11, 22, 33], dtype=torch.int32)
    qo = _make_qo_indptr([3, 5, 2])
    fb = SimpleNamespace(
        forward_mode=_mode("target_verify"),
        req_pool_indices=req_slots,
        spec_info=SimpleNamespace(
            draft_token_num=8,
            ragged_verify_layout=SimpleNamespace(
                qo_indptr_device=qo,
                graph_num_tokens=16,
            ),
        ),
    )
    out = smod.token_req_indices(fb, num_tokens=16)
    expected = torch.tensor(
        [11, 11, 11, 22, 22, 22, 22, 22, 33, 33, 33, 33, 33, 33, 33, 33],
        dtype=torch.int64,
    )
    assert torch.equal(out, expected)


def test_dspark_compute_confidence_uses_runtime_gamma():
    dspark_path = (
        REPO_ROOT / "python" / "sglang" / "srt" / "models" / "deepseek_v4_dspark.py"
    )
    src = dspark_path.read_text(encoding="utf-8")
    assert "gamma = int(sampled_tokens.shape[1])" in src
    assert "x_post_hc = x_post_hc.view(bs, gamma, -1)" in src
    assert "sampled_tokens[:, : gamma - 1]" in src
