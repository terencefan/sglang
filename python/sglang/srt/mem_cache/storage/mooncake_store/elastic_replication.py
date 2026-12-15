"""Construct explicit write policy for every Mooncake zero-copy write path."""

import json
import logging
import os
import secrets
import time
from pathlib import Path

logger = logging.getLogger(__name__)


def select_segments(path, replicas=2):
    topology = json.loads(Path(path).read_text())
    if (
        os.environ.get("ELASTIC_REQUIRE_TOPOLOGY") == "1"
        and time.time() - topology.get("observed_at", 0) > 10
    ):
        raise RuntimeError("Store topology is stale")
    nodes = {}
    for segment in topology["segments"]:
        if segment.get("ready") and not segment.get("draining"):
            nodes.setdefault(segment["node_uid"], []).append(segment["name"])
    if len(nodes) < replicas:
        raise RuntimeError(f"Cache writes require {replicas} physical Store nodes")
    chosen = secrets.SystemRandom().sample(list(nodes), replicas)
    return [secrets.choice(nodes[node]) for node in chosen]


def write_policy(config_type, group_ids=None):
    config = config_type()
    replicas = int(os.environ.get("ELASTIC_MOONCAKE_REPLICAS", "2"))
    if replicas < 1:
        raise ValueError("Replica count must be positive")
    config.replica_num = replicas
    config.prefer_alloc_in_same_node = False
    topology_path = os.environ.get("ELASTIC_STORE_TOPOLOGY")
    if os.environ.get("ELASTIC_REQUIRE_TOPOLOGY") == "1" and not topology_path:
        raise RuntimeError("Physical-node topology is required")
    if topology_path:
        config.preferred_segments = select_segments(topology_path, replicas)
    if group_ids is not None:
        config.group_ids = group_ids
    return config


def _put_once(
    store, config_type, keys, pointers, sizes, group_ids=None, multi_buffer=False
):
    config = write_policy(config_type, group_ids)
    operation = (
        store.batch_put_from_multi_buffers if multi_buffer else store.batch_put_from
    )
    result = operation(keys, pointers, sizes, config)
    if config.replica_num == 1 or os.environ.get("ELASTIC_REQUIRE_TOPOLOGY") != "1":
        return result
    topology = json.loads(Path(os.environ["ELASTIC_STORE_TOPOLOGY"]).read_text())
    node_by_ip = {
        s["ip"]: s["node_uid"]
        for s in topology["segments"]
        if s.get("ready") and not s.get("draining")
    }
    written = [key for key, code in zip(keys, result) if code == 0]
    if not written:
        return result
    try:
        descriptions = store.batch_get_replica_desc(written)
    except Exception:
        logger.exception("Failed to verify Mooncake replica placement")
        return [-600 if code == 0 else code for code in result]
    checked = list(result)
    for index, key in enumerate(keys):
        if result[index] != 0:
            continue
        nodes = set()
        for replica in descriptions.get(key, []):
            if str(replica.status) != "ReplicaStatus.COMPLETE":
                continue
            endpoint = (
                replica.get_memory_descriptor().buffer_descriptor.transport_endpoint
            )
            node = node_by_ip.get(endpoint.rsplit(":", 1)[0])
            if node:
                nodes.add(node)
        if len(nodes) < config.replica_num:
            # A cache miss is preferable to acknowledging a false durability proof.
            store.remove(key)
            checked[index] = -600
    return checked


def _filter_existing(store, keys, pending, result):
    if not pending or not hasattr(store, "batch_is_exist"):
        return pending
    try:
        exists = store.batch_is_exist([keys[i] for i in pending])
    except Exception:
        logger.exception("Mooncake existence check failed before retry")
        return pending
    if len(exists) != len(pending):
        return pending
    still_pending = []
    for index, flag in zip(pending, exists):
        if flag == 1:
            result[index] = 0
        else:
            still_pending.append(index)
    return still_pending


def put_buffers(
    store, config_type, keys, pointers, sizes, group_ids=None, multi_buffer=False
):
    if len(keys) != len(pointers) or len(keys) != len(sizes):
        raise ValueError("KV keys, pointers and sizes must have matching lengths")
    if group_ids is not None and len(group_ids) != len(keys):
        raise ValueError("KV group IDs must match keys")
    attempts = max(1, min(3, int(os.environ.get("ELASTIC_L3_WRITE_RETRIES", "1"))))
    pending = list(range(len(keys)))
    result = [-600] * len(keys)
    for attempt in range(attempts):
        if not pending:
            break
        try:
            values = _put_once(
                store,
                config_type,
                [keys[i] for i in pending],
                [pointers[i] for i in pending],
                [sizes[i] for i in pending],
                None if group_ids is None else [group_ids[i] for i in pending],
                multi_buffer=multi_buffer,
            )
            if len(values) != len(pending):
                raise RuntimeError("Incomplete cache write receipt")
        except Exception:
            logger.exception("Mooncake write attempt %d failed", attempt + 1)
            values = [-600] * len(pending)

        for index, value in zip(pending, values):
            result[index] = value
        pending = [i for i in pending if result[i] != 0]
        if not pending or attempt + 1 == attempts:
            break
        # Existence alone cannot prove physical replica placement.
        if os.environ.get("ELASTIC_REQUIRE_TOPOLOGY") != "1":
            pending = _filter_existing(store, keys, pending, result)
        if pending:
            time.sleep(0.05 * (2**attempt))
    return result
