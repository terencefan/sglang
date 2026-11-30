# Bounded replay 与 Decode checkpoint 恢复候选

状态：本地 CPU 协议测试通过；尚未完成 GPU 数值正确性或吞吐验收。默认关闭，未修改线上配置。不能据此宣称已提高生产命中率或冷吞吐不下降。

## 行为

保持 decoder SWA bounded replay 开启，不修改模型晚层计算、GEMM tactic、chunk 8192、CUDA graph 或调度批量。请求仍以 `N-W` 限制本地 radix；新增独立的外部恢复上限，保留调用者的 logprob 等约束和至少一个未缓存 token。L3 使用一次查询，并以所有池完整性与各 rank 可恢复边界的交集选择 checkpoint。

候选 opt-in 配置是 external linker JSON 中的 `"restore_bounded_replay_checkpoint": true`。仅支持 layer-wise + native paged windows。缺少任一 window pool、请求环布局、未实现来源隔离的 backend 会拒绝启用；prefetch 路径保持原样。Mooncake 提供来源隔离，其他 backend 默认拒绝该能力。

不能直接信任旧 SWA 页：bounded Prefill 的晚层只计算尾部，旧对象存在不代表活动窗口有正确数值。候选为全部 tree-window pool 追加 `_decode_complete_window_v1` key 后缀，保留原 TP/DCP 分片后缀。P 读取这些窗口但不写入，D 才可写入。KV/其他 sidecar key 保持原格式；同一 checkpoint 仍须满足完整的多池恢复条件。D 对落在原始输入结束之前的页对齐 checkpoint 不写这组窗口，避免窗口伸入 P 未计算的晚层区域。最后采样但尚未 forward 的 token 仍不能复用。

因此 P 和两台 D 都须使用候选代码及同一选项才能评估；只升级 P 不产生新的可信 D 窗口。该格式不会读取旧窗口对象，但会有新窗口的预热成本，必须纳入暖输入与混合负载验收。关闭选项可回到原窗口 key；不删除旧 Store 数据。实际发布需要维护窗口、P/D 控制重启与路由隔离；本地准备不授权停线上服务。

CPU 合成例子：N=4908，W=128，page=256，D 完整 checkpoint C=4864。原查找上限 4780 排除 C；候选允许 C，但本地 radix 保护不变。合成存储协议测试中恢复长度 4864，不代表运行模型后的数值正确性已通过。

## 本地回归

```sh
PYTHONPATH=python python -m pytest -q \
  test/registered/unit/mem_cache/test_unified_cache_linker.py \
  test/registered/unit/mem_cache/test_storage_prefetch_span.py \
  test/registered/unit/mem_cache/test_external_linker_factory.py \
  test/registered/unit/mem_cache/test_radix_force_miss.py \
  -k 'not RustBackend'
```

覆盖短 suffix、稀疏完整 checkpoint、窗口缺失、rank 无共同边界、logprob 上限、冷输入只查一次、来源 key 隔离、P 禁写、D prompt 前边界禁写，以及默认配置兼容。CUDA fixtures 和未编译 Rust inspector 的跳过项不能算作通过。

2026-11-28 本地结果：上述回归 109 passed、14 skipped、14 deselected，104 subtests passed；独立冷门槛测试 5 passed。跳过项为 CUDA fixtures，RustBackend 用例显式排除。两份模型计算文件 `deepseek_v4.py` 与 `decoder_swa_bounded_replay.py` 和部署源码基线 `180460876d` 字节一致。

## GPU 验收硬门槛

先在隔离 8×H200 的 1P1D / 原生 Linker 测试路径验证；测试 Router 和 P probe 必须独立于生产入口。沿用现有独立 P capture，不能把 D 的本地命中计入 P 的复用。不得在现网强制清空缓存。

- 状态正确性：恢复后在消费前核对实际使用的 SWA 窗口、压缩 KV / index / 必要状态；先固定 token ID 对齐，再覆盖真实 chat / thinking / tool 历史。验证缺池、对象过期、取消、短 generation、page 边界和 rank 缺失；输出精确一致性需结合已知 cold/cold 数值发散独立诊断。
- 复用矩阵：generation 600 / 4096，suffix 1 / 16 / 64 / 128 / 256 / 300，加页对齐边界；分别覆盖 D1、D2。用唯一历史及独立冷盐，确认 P 缓存中超出原 prompt 的生成 token 数确实增加。
- 冷输入 A/B/A：同一机器、相同模型/配置/功耗条件、相同 bounded replay ON，只切换候选选项。重新启动后均充分 JIT / graph 预热。每臂每形状至少 7 个非预热样本，4K / 8K / 32K / 8216 token，以及 C8 8K 突发；每次请求盐唯一，P cached_tokens 必须为 0。交错重复多轮，不能把噪声判为收益。
- **冷吞吐不能低于基线或回退复测，冷 prefill 中位延迟不能高于两者。** 不沿用上次允许吞吐比 0.8 的旧门槛。不确定或存在退化就拒绝上线。
- 混合负载：真实长短工具回复，记录 P 重算 token、TTFT、排队、输入吞吐、L3 读写带宽、Store 容量和失败计数，防止冷吞吐达标而热路径回退。

`cold_gate.py collect --help` 提供只发请求、不改配置的采集器，显式要求隔离入口、P/D server_info 和 P capture 日志。三臂结果使用 `cold_gate.py compare baseline.json candidate.json rollback.json`。未达标退出非零；即使冷门槛通过，输出也明确 `production_approved=false`，不能替代其余验收。
