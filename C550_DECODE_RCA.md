# C550 Decode outage on 2026-12-15

## Finding

The TP5 traceback proves that the scheduler tried to retire more offloads than it held at dequeue time. A valid synchronous MIN of the values in this revision cannot produce that result on a single scheduler thread. The audit found two defects that can break TP ordering. The available logs do not identify the first divergent operation or prove what synchronized the failures across machines. The TP7 excerpt stops inside a collective and does not establish the exception on that rank.

Line references below use commit `7966a19bd3` under `python/sglang/srt`. The workspace's pre-existing async prefetch changes shift the wrapper assertion from line 584 to 586.

## What can reach the assertion

* `disaggregation/decode.py:3070,3332,1488,870–883` enters a TP collective during individual prefix matches with MetaX direct restore off. The restore toggle bypasses the read in `mem_cache/unified_cache/unified_cache_linker.py:195–201`. Writes remain enabled.
* `mem_cache/unified_radix_cache.py:3449–3470` creates a fresh CPU int32 tensor in the order [load count, offload count] and reads it in that order. Lines 307–314 pass MIN synchronously through nontrivial attention CP and TP groups, falling back to TP. The groups come from `mem_cache/kv_cache_builder.py:369–373`. No async handle or reused count tensor is involved.
* On each rank, wrapper lines 569–572 contribute min(backend results, pending length). A correctly matched reduction can only lower this value, even with large rank skew or different group sizes. Lines 577–581 drain loads by releasing load receipts. The normal release path at radix lines 943–954 does not remove offloads. Only commit or lifecycle cleanup shrinks the pending list. Split replacement preserves its length.
* Thus an overrun requires a violated assumption, such as a mismatched or corrupted collective, pending removal between snapshot and take, or a different deployed implementation. A worker finishing quickly, a slow store, an extra result, or a rejected submission alone cannot raise a valid MIN above the local bound. No concurrent scheduler reset was found.

## Two ordering defects

**Admission-dependent polling.** The loop at Decode lines 1425–1488 can skip a match or stop on resource gates. For example, device abort releases at 2940–2988 use local acknowledgments and deadlines, while metadata availability gates admission at 1435. A rank can reach another match while a peer advances to transfer polling. Both use the attention CPU group (scheduler lines 1531–1579), with uint8 poll states at `disaggregation/utils.py:191–198` and int32 linker counts. Such a sequence has no valid common MIN contract. A mismatch may also hang or fail in transport. No evidence identifies the actual peer operation. With no new matches, completed writes can also retain pins through idle or retraction.

**Local refusal removes a logical write.** Wrapper lines 537–550 originally unlocked immediately on False. For submissions A,B,C a rank declining B then paired its C result with peers' B, potentially publishing the wrong success, stranding peers' C and changing eviction eligibility. This defect reproduces independently of any collective fault. An uncaught queue.Full also terminated the scheduler. The stock Mooncake queue is unbounded.

## Write and teardown audit

* The wrapper sets write-through threshold one. `unified_tree_core.py:1056–1081,2461–2482,2615–2630` selects eligible nodes and builds ancestor-first backups. Radix lines 1324–1348 retarget split fragments and dispatch BackupKV to the linker. Host write-back and eviction paths at 600–722 and 1580–1595 do not dequeue direct offloads. Core lines 2650–2676 verify pending IDs and preserve independently confirmed storage on failure.
* `storage/mooncake_store/mooncake_direct_linker.py:204–207,470–510` declines empty expansion. A replicated non-owner immediately posts True. The owner waits on the device event, writes via batch_set_v2 and posts a boolean, including False on exceptions. Only the scheduler consumes results. `storage/umbp/umbp_direct_linker.py:899–957,1032–1053` posts one ordered result per task even when coalescing.
* Scheduler flush requires idle (scheduler line 5200). Radix lines 368–375 reset the linker before the tree. Mooncake lines 512–537 join workers' queues and discard old results before wrapper lines 601–615 fail pending fragments and release pins. Close similarly quiesces before unlocking. A new generation cannot consume a normal pre-reset completion.

## Timing and confidence

Both reported builds share this control path. The local controller snapshot `/tmp/muxi-state-now.json` observed at 22:49:53 CST records Decode 2 last ready at 22:31:09 and several peers at 22:31:46. For affected ordinals 6 and 1 the recorded drains started at 22:35:44 and 22:36:12, after the 22:32:04–18 window. Readiness timestamps are sampled. Independent TP groups cannot propagate one reduction across all 24 instances. A common traffic, timeout or storage event is possible. Neither a cluster-wide flush nor a Mooncake failure is established. Kubernetes denied the newapi pod listing.

The decisive missing evidence is the first per-rank collective sequence, operation, dtype, shape, local and reduced counts, pending length and reset epoch, correlated with admission skips, aborts and store errors before 22:32. Compare deployed source hashes across both builds before attributing the trigger.

## Patch and verification

Restore-disabled MetaX Decode now polls once at the start of process_decode_queue before admission gates. Restore-enabled admission remains unchanged. The wrapper stages results on pinned entries, including False for a refusal. Each round reduces the load count and 64 ordered slots with MIN (waiting -1, failure 0, success 1). Only the common ready prefix commits. A full window makes every rank repeat. A malformed vote fails before publication. Ranks must still submit the same logical node sequence. Arbitrary divergent trees or a broken process group require coordinated recovery.

The protocol changes for all direct linkers. Update every rank in a TP/CP group together. Measure step latency and queue depth on a canary before fleet rollout. No GPU performance or live rollout was tested.

The CPU test injected an unrelated [0,1] response at the old match site and reached the exact assertion. This is fault injection, not evidence that Gloo returned that value. Eight simulated ranks exercised real wrapper logic, slow completions, uneven pending lengths, split receipts, refusals, queue.Full, worker failure, multiple windows and invalid votes. A real Python Mooncake worker with stubbed device and storage verified idle flush ordering. Native Gloo socket creation was denied in the sandbox. The C550 suite passed 155 tests. Repository Ruff hook selections and git diff --check passed. Default Ruff reported the same 191 findings as HEAD in Decode and unified radix.
