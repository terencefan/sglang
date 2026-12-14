"""Resolve MetaX C550 prebuilt .so paths via environment variables."""
import os
from pathlib import Path

DEFAULT_SO_DIR = "/data-tefa/serving/muxi-elastic/c550-kernels"


def resolve_so(env_var: str, filename: str) -> str:
    override = os.environ.get(env_var)
    if override:
        return override
    return str(Path(os.environ.get("ELASTIC_C550_SO_DIR", DEFAULT_SO_DIR)) / filename)
