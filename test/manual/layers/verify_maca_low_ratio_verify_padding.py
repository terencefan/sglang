"""Focused GPU routing probe of the actual fork method; not full-model acceptance.

AST loading avoids importing unrelated backend extensions. The request-row
helper and field-wise slicing function are loaded from the owning sources too.
Only compressor/indexer consumers are captured instead of executing their GEMMs.
"""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import msgspec
import torch


def load_function(source, name, scope):
    tree = ast.parse(source.read_text())
    function = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    future = ast.parse("from __future__ import annotations").body[0]
    module = ast.fix_missing_locations(
        ast.Module(body=[future, function], type_ignores=[])
    )
    exec(compile(module, str(source), "exec"), scope)


class Mode:
    def is_idle(self):
        return False

    def is_decode(self):
        return False

    def is_extend(self):
        return False

    def is_target_verify(self):
        return True


class Backend:
    tail_source_kv_layer_id = -1
    forward_metadata = NS(low_ratio_req_indices=None, low_ratio_pos_i64=None)

    def _low_ratio_compress(self, layer, x, req, pos, batch):
        self.comp = (x.clone(), req.clone(), pos.clone())

    def _low_ratio_index_topk(self, layer, x, q, req, pos, batch):
        self.idx = (x.clone(), q.clone(), req.clone(), pos.clone())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend-source", type=Path)
    parser.add_argument("--sparse-source", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.backend_source is None or args.sparse_source is None:
        root = (
            Path(__file__).resolve().parents[3] / "python/sglang/srt/layers/attention"
        )
        args.backend_source = args.backend_source or root / "deepseek_v4_backend.py"
        args.sparse_source = args.sparse_source or root / "dsv4/dsv41_sparse.py"
    scope = {
        "torch": torch,
        "msgspec": msgspec,
        "os": os,
        "dsa_use_prefill_cp": lambda _: False,
    }
    load_function(args.sparse_source, "token_req_indices", scope)
    load_function(args.backend_source, "_first_rows", scope)
    load_function(args.backend_source, "forward_low_ratio_sources", scope)
    os.environ["SGLANG_METAX_PADDED_VERIFY_METADATA"] = "1"
    cases = []
    for bs in (1, 2, 3, 4, 8, 16):
        logical = bs * 7
        physical = (logical + 7) // 8 * 8
        x = torch.arange(physical * 4, device=args.device, dtype=torch.float32).reshape(
            physical, 4
        )
        q = x + 100
        pos = torch.arange(physical, device=args.device) + 200
        batch = NS(
            forward_mode=Mode(),
            encoder_swa_replay=False,
            batch_size=bs,
            spec_info=NS(draft_token_num=7),
            ragged_verify_layout=None,
            req_pool_indices=torch.arange(bs, device=args.device) + 13,
        )
        layer = NS(layer_id=2, compressor=object(), indexer=object())
        backend = Backend()
        scope["forward_low_ratio_sources"](
            backend, layer=layer, x=x, q_lora=q, positions=pos, forward_batch=batch
        )
        real_req = scope["token_req_indices"](batch, num_tokens=logical)
        expected_req = torch.cat((real_req, real_req[-1:].expand(physical - logical)))
        assert torch.equal(backend.comp[0], x[:logical])
        assert torch.equal(backend.comp[1], real_req)
        assert torch.equal(backend.comp[2], pos[:logical])
        assert torch.equal(backend.idx[0], x) and torch.equal(backend.idx[1], q)
        assert torch.equal(backend.idx[2], expected_req)
        assert torch.equal(backend.idx[3], pos)
        cases.append(
            {"batch": bs, "logical": logical, "physical": physical, "passed": True}
        )
    print(
        json.dumps(
            {
                "passed": True,
                "device": args.device,
                "cases": cases,
                "backend_sha256": hashlib.sha256(
                    args.backend_source.read_bytes()
                ).hexdigest(),
                "scope": "actual source routing with captured consumers, not full model kernels",
            }
        )
    )


if __name__ == "__main__":
    main()
