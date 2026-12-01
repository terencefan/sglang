"""Failure-closed tail transaction contracts; no GPU restore is implied."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from sglang.srt.mem_cache.experimental_tail_bundle import (
    TailIdentity,
    decode_bundle,
    encode_bundle,
    lookup_bundle,
    publish_bundle,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

IDENTITY = TailIdentity("a" * 64, "b" * 64, "c" * 64, "d" * 64, 995)
DATA = {"kv": b"kv1", "index": b"index1", "swa": b"window", "pair": b"pending"}
REQUIRED = frozenset(DATA)


class Store:
    def __init__(self):
        self.data = {}
        self.calls = []

    def put(self, key, value):
        self.calls.append("put")
        self.data[key] = value
        return 0

    def get(self, key):
        self.calls.append("get")
        return self.data.get(key)


def test_single_object_publish_and_complete_read():
    store = Store()
    assert publish_bundle(store, IDENTITY, DATA, required=REQUIRED, enabled=True)
    assert store.calls == ["put"]
    assert (
        lookup_bundle(
            store, IDENTITY, required=REQUIRED, ready_aligned_prefix=768, enabled=True
        )
        == DATA
    )
    assert len(store.data) == 1


def test_disabled_and_cold_paths_do_not_access_store_or_identity():
    class Poison:
        def __getattribute__(self, name):
            raise AssertionError(name)

    assert (
        lookup_bundle(
            Poison(), Poison(), required=REQUIRED, ready_aligned_prefix=0, enabled=True
        )
        is None
    )
    assert (
        lookup_bundle(Poison(), Poison(), required=REQUIRED, ready_aligned_prefix=768)
        is None
    )
    assert not publish_bundle(Poison(), Poison(), Poison(), required=REQUIRED)


@pytest.mark.parametrize(
    "field", ["prefix_hash", "namespace_hash", "layout_hash", "model_hash", "frontier"]
)
def test_incompatible_identity_never_reuses_bytes(field):
    blob = encode_bundle(IDENTITY, DATA, required=REQUIRED)
    other = replace(IDENTITY, **{field: 997 if field == "frontier" else "e" * 64})
    with pytest.raises(ValueError):
        decode_bundle(blob, other, required=REQUIRED)


def test_truncated_corrupt_or_missing_components_never_become_hits():
    blob = encode_bundle(IDENTITY, DATA, required=REQUIRED)
    for broken in [
        blob[:-1],
        blob[:10],
        blob + b"extra",
        blob[:-1] + bytes([blob[-1] ^ 1]),
        b"",
        None,
    ]:
        store = SimpleNamespace(get=lambda key: broken)
        assert (
            lookup_bundle(
                store,
                IDENTITY,
                required=REQUIRED,
                ready_aligned_prefix=768,
                enabled=True,
            )
            is None
        )
    with pytest.raises(ValueError):
        encode_bundle(IDENTITY, {"kv": b"only kv"}, required=REQUIRED)
    with pytest.raises(ValueError):
        decode_bundle(blob, IDENTITY, required=REQUIRED | {"missing-layer"})


def test_eviction_and_writer_failure_fall_back():
    store = Store()
    assert (
        lookup_bundle(
            store, IDENTITY, required=REQUIRED, ready_aligned_prefix=768, enabled=True
        )
        is None
    )

    def fail(*args):
        raise OSError("storage unavailable")

    broken = SimpleNamespace(put=fail, get=fail)
    assert not publish_bundle(broken, IDENTITY, DATA, required=REQUIRED, enabled=True)
    assert (
        lookup_bundle(
            broken, IDENTITY, required=REQUIRED, ready_aligned_prefix=768, enabled=True
        )
        is None
    )
    assert (
        lookup_bundle(
            store, IDENTITY, required=REQUIRED, ready_aligned_prefix=512, enabled=True
        )
        is None
    )


if __name__ == "__main__":
    import sys

    import pytest

    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
