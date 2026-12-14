"""Construct explicit write policy for every Mooncake zero-copy write path."""
import json
import os
from pathlib import Path
import secrets
import time


def select_segments(path):
    topology = json.loads(Path(path).read_text())
    if os.environ.get('ELASTIC_REQUIRE_TOPOLOGY') == '1':
        if time.time() - topology.get('observed_at', 0) > 10:
            raise RuntimeError('Store topology is stale')
    nodes = {}
    for segment in topology["segments"]:
        if segment.get("ready") and not segment.get("draining"):
            nodes.setdefault(segment["node_uid"], []).append(segment["name"])
    if len(nodes) < 2:
        raise RuntimeError("Two physical Store nodes are required for cache writes")
    chosen = secrets.SystemRandom().sample(list(nodes), 2)
    return [secrets.choice(nodes[node]) for node in chosen]



def write_policy(config_type, group_ids=None):
    config = config_type()
    config.replica_num = 2
    config.prefer_alloc_in_same_node = False
    topology_path = os.environ.get("ELASTIC_STORE_TOPOLOGY")
    if os.environ.get('ELASTIC_REQUIRE_TOPOLOGY') == '1' and not topology_path:
        raise RuntimeError('Physical-node topology is required')
    if topology_path:
        config.preferred_segments = select_segments(topology_path)
    if group_ids is not None:
        config.group_ids = group_ids
    return config


def _put_once(store, config_type, keys, pointers, sizes, group_ids=None,
                multi_buffer=False):
    if len(keys) != len(pointers) or len(keys) != len(sizes):
        raise ValueError("KV keys, pointers and sizes must have matching lengths")
    if group_ids is not None and len(group_ids) != len(keys):
        raise ValueError("KV group IDs must match keys")
    config = write_policy(config_type, group_ids)
    operation = (store.batch_put_from_multi_buffers if multi_buffer
                 else store.batch_put_from)
    result = operation(keys, pointers, sizes, config)
    if os.environ.get('ELASTIC_REQUIRE_TOPOLOGY') != '1':
        return result
    topology = json.loads(Path(os.environ['ELASTIC_STORE_TOPOLOGY']).read_text())
    node_by_ip = {s['ip']: s['node_uid'] for s in topology['segments']
                  if s.get('ready') and not s.get('draining')}
    written = [key for key, code in zip(keys, result) if code == 0]
    if not written:
        return result
    try:
        descriptions = store.batch_get_replica_desc(written)
    except Exception:
        return [-600 if code == 0 else code for code in result]
    checked = list(result)
    for index, key in enumerate(keys):
        if result[index] != 0:
            continue
        nodes = set()
        for replica in descriptions.get(key, []):
            if str(replica.status) != 'ReplicaStatus.COMPLETE':
                continue
            endpoint = replica.get_memory_descriptor().buffer_descriptor.transport_endpoint
            node = node_by_ip.get(endpoint.rsplit(':', 1)[0])
            if node:
                nodes.add(node)
        if len(nodes) < 2:
            # A cache miss is preferable to acknowledging a false durability proof.
            store.remove(key)
            checked[index] = -600
    return checked


def _filter_existing(store, keys, pending, result):
    if not pending or not hasattr(store, 'batch_is_exist'):
        return pending
    try:
        exists = store.batch_is_exist([keys[i] for i in pending])
    except Exception:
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


def put_buffers(store, config_type, keys, pointers, sizes, group_ids=None,
                multi_buffer=False):
    if len(keys)!=len(pointers) or len(keys)!=len(sizes):
        raise ValueError('KV keys, pointers and sizes must have matching lengths')
    if group_ids is not None and len(group_ids)!=len(keys):
        raise ValueError('KV group IDs must match keys')
    attempts=max(1,min(3,int(os.environ.get('ELASTIC_L3_WRITE_RETRIES','1'))))
    pending=list(range(len(keys)));result=[-600]*len(keys)
    for attempt in range(attempts):
        try:
            values=_put_once(store,config_type,[keys[i] for i in pending],
                [pointers[i] for i in pending],[sizes[i] for i in pending],
                None if group_ids is None else [group_ids[i] for i in pending],
                multi_buffer=multi_buffer)
            if len(values)!=len(pending):raise RuntimeError('Incomplete cache write receipt')
        except Exception:
            values=[-600]*len(pending)
        for index,value in zip(pending,values):result[index]=value
        pending=[index for index in pending if result[index]!=0]
        if pending:
            check_existing = (
                [i for i in pending if result[i] != -600]
                if os.environ.get('ELASTIC_REQUIRE_TOPOLOGY') == '1'
                else pending
            )
            if check_existing:
                still = set(_filter_existing(store, keys, check_existing, result))
                pending = [i for i in pending if i not in check_existing or i in still]
        if not pending:break
        if attempt+1<attempts:time.sleep(.05*(2**attempt))
    return result
