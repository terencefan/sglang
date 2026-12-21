"""Default-off, self-contained partial-tail object format for experiments.

No serving callsites. Decoding returns staging bytes, never a published cache hit.
The engine adapter must prove computed-frontier ownership, restore all components
into private pages, and reach rank consensus before advancing a request prefix.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import asdict, dataclass
from typing import Mapping

_MAGIC = b"SGTAIL1\0"
_MAX_HEADER = 65536
_MAX_BUNDLE = 64 << 20


@dataclass(frozen=True)
class TailIdentity:
    model_hash: str
    layout_hash: str
    namespace_hash: str
    prefix_hash: str
    frontier: int
    page_size: int = 256

    def validate(self):
        for value in (
            self.model_hash,
            self.layout_hash,
            self.namespace_hash,
            self.prefix_hash,
        ):
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError("identity requires SHA256 fingerprints")
            try:
                int(value, 16)
            except ValueError as exc:
                raise ValueError("identity requires hexadecimal fingerprints") from exc
        if type(self.frontier) is not int or self.frontier <= 0:
            raise ValueError("frontier must be a positive computed token count")
        if type(self.page_size) is not int or self.page_size != 256:
            raise ValueError("physical attention pages remain 256 tokens")
        if self.frontier % self.page_size == 0:
            raise ValueError("aligned checkpoints use the existing full-page path")

    def storage_key(self):
        self.validate()
        encoded = json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":")
        ).encode()
        return "sglang-experimental-tail-v1:" + hashlib.sha256(encoded).hexdigest()


def encode_bundle(
    identity: TailIdentity, components: Mapping[str, bytes], *, required: frozenset[str]
) -> bytes:
    identity.validate()
    if not required or set(components) != required:
        raise ValueError("all declared KV/index/SWA/state components must be present")
    descriptors = []
    payload = bytearray()
    for name in sorted(required):
        data = components[name]
        if not isinstance(name, str) or not name or type(data) is not bytes or not data:
            raise ValueError("each component needs a name and immutable nonempty bytes")
        descriptors.append(
            {
                "name": name,
                "offset": len(payload),
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
        payload.extend(data)
        if len(payload) > _MAX_BUNDLE:
            raise ValueError("tail object exceeds the bounded staging budget")
    header = json.dumps(
        {"identity": asdict(identity), "components": descriptors},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    if len(header) > _MAX_HEADER:
        raise ValueError("tail header too large")
    blob = _MAGIC + struct.pack("<I", len(header)) + header + payload
    if len(blob) > _MAX_BUNDLE:
        raise ValueError("tail object exceeds the bounded staging budget")
    return bytes(blob)


def decode_bundle(
    blob: bytes, expected: TailIdentity, *, required: frozenset[str]
) -> dict[str, bytes]:
    expected.validate()
    if (
        type(blob) is not bytes
        or not 12 <= len(blob) <= _MAX_BUNDLE
        or blob[:8] != _MAGIC
    ):
        raise ValueError("invalid tail object envelope")
    header_size = struct.unpack("<I", blob[8:12])[0]
    if not 0 < header_size <= _MAX_HEADER or 12 + header_size > len(blob):
        raise ValueError("invalid tail header extent")
    try:
        header = json.loads(blob[12 : 12 + header_size])
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise ValueError("invalid tail header") from exc
    if not isinstance(header, dict) or set(header) != {"identity", "components"}:
        raise ValueError("invalid tail manifest schema")
    if header["identity"] != asdict(expected):
        raise ValueError("tail prefix, namespace, model or layout mismatch")
    descriptors = header["components"]
    if (
        not isinstance(descriptors, list)
        or len(descriptors) != len(required)
        or not required
    ):
        raise ValueError("incomplete component manifest")
    payload = memoryview(blob)[12 + header_size :]
    result = {}
    end = 0
    for row in descriptors:
        if not isinstance(row, dict) or set(row) != {
            "name",
            "offset",
            "size",
            "sha256",
        }:
            raise ValueError("invalid component descriptor")
        name, offset, size = row["name"], row["offset"], row["size"]
        if not isinstance(name, str) or name not in required or name in result:
            raise ValueError("unexpected or duplicate component")
        if (
            type(offset) is not int
            or type(size) is not int
            or offset != end
            or size <= 0
            or offset + size > len(payload)
        ):
            raise ValueError("incomplete or overlapping component extent")
        data = bytes(payload[offset : offset + size])
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("tail component checksum failed")
        result[name] = data
        end += size
    if end != len(payload) or set(result) != required:
        raise ValueError("tail payload has missing or extra components")
    return result


def publish_bundle(store, identity, components, *, required, enabled=False):
    if not enabled:
        return False
    blob = encode_bundle(identity, components, required=required)
    # One self-contained object: readers can never combine separately published
    # KV and state from different writers. Torn values still fail the checksums.
    try:
        return store.put(identity.storage_key(), blob) == 0
    except Exception:
        return False


def lookup_bundle(
    store, identity, *, required, ready_aligned_prefix: int, enabled=False
):
    # Cold requests must retain the old path without even an extra store probe.
    if not enabled or ready_aligned_prefix <= 0:
        return None
    identity.validate()
    if (
        ready_aligned_prefix
        != identity.frontier // identity.page_size * identity.page_size
    ):
        return None
    try:
        blob = store.get(identity.storage_key())
        return decode_bundle(blob, identity, required=required)
    except Exception:
        return None
