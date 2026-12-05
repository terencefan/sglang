"""CPU configuration checks of the owning fork budget helpers.

The actual helpers are AST-loaded to avoid unrelated CUDA extension imports.
These checks do not claim a complete fork model or GPU numerical validation.
Vendor-image numerical and allocation measurements are separate evidence.
"""

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def main():
    source = (
        Path(__file__).resolve().parents[3]
        / "python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py"
    )
    tree = ast.parse(source.read_text())
    functions = {"_prefill_score_budget_bytes", "_torch_prefill_score_budget_bytes"}
    nodes = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions
    ]
    nodes.extend(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "_TORCH_SCORE_BUDGET_BYTES"
            for t in n.targets
        )
    )
    assert len(nodes) == 3
    flag = "SGLANG_METAX_BOUNDED_INDEXER_SCORES"
    count = 0
    for metax in (False, True):
        for enabled in ("0", "1"):
            for large in (False, True):
                scope = {
                    "os": os,
                    "torch": SimpleNamespace(
                        __version__="2.10+metax" if metax else "2.10+cu130"
                    ),
                    "envs": SimpleNamespace(
                        SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET=SimpleNamespace(
                            get=lambda: large
                        )
                    ),
                }
                exec(
                    compile(
                        ast.Module(body=nodes, type_ignores=[]), str(source), "exec"
                    ),
                    scope,
                )
                with patch.dict(os.environ, {flag: enabled}):
                    observed = scope["_torch_prefill_score_budget_bytes"]()
                expected = (
                    64 << 20
                    if metax and enabled == "1"
                    else (2 << 30 if large else 1 << 30)
                )
                assert observed == expected, (metax, enabled, large, observed)
                # A representative 784-MiB per-head score tensor is row-chunked;
                # the output width and complete query set remain unchanged.
                rows = max(1, observed // (64 * 6272 * 2))
                if metax and enabled == "1":
                    assert rows == 83
                count += 1
    print(f"Actual fork budget helpers: {count} configuration cases passed")


if __name__ == "__main__":
    main()
