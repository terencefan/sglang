---
title: C550 Decode TPOT Round-7
description: DeepSeek-V4.1-Flash-1214 的 TP0 静态图复盘、四项可选原型与隔离验收方案
---

# C550 Decode TPOT Round-7

2026-12-21 · Linux · MetaX C550 单机 8 卡 · DeepSeek-V4.1-Flash-1214 · TP8 / DP1 / EP1 · DSpark draft 7、verify 8

**优先隔离验证词表 AllGather 分片。** bs16 的两次大 AllGather 在十步中全部走 RING_SIMPLE，合计 5.548 ms/step。十步 900 次 AllReduce 里，第二步 draft embedding 后的一次耗时 141.583 ms，把十步均值抬高约 14.16 ms/step。bs8 和 bs16 的 AllReduce 都走 FC8。把这一次长尾计入可兑现收益会明显高估优化空间。

本报告是隔离实验的评审材料。代码基线为 `perf/c550-decode-tpot-round7-20261221` 的 `dcab957c`，画像来自 R6 `c3adc4ba1e`。本轮只读开发机的 trace 和源码，本地实现原型，未提交 AIT，未访问生产节点、Router 或 controller。所有新增开关默认关闭。尚未在 MACA 编译、捕获、回放或测量 R7。

## 数据口径与复核方法

- 读取 `d-muxi-dev:/data-tefa/serving/muxi-elastic/j-prof-r7-1221/profiles_decode/bs{1,4,8,16}/*TP-0*.trace.json.gz`，文件时间戳依次为 `1797822620.2943857`、`1797822628.1004646`、`1797822638.071927`、`1797822652.4403102`。
- 在同一远端根目录下，`bundles/281d1985*/stages/decode/stage_compact_tpot_c3adc4ba1e.py:178–226` 指向 `sglang-canary-c3adc4ba1e`。对照其 `sglang/` 与本地修改前的 SHA-256，KV 适配器、attention backend、MHC、DSpark model、logits processor、parallel state 六个文件分别一致。bundle 目录里的同名 KV 脚本版本更早。参考 stage 不能证明采集进程的每一项环境变量。
- 按 `ts` 排序，用 `args.correlation` 把 kernel 归至 `mcGraphLaunch`。每档 20 次 launch，交替为 10 个 draft 图 D 和 10 个 target verify 图 T。D 有 7 次分片采样，T 有 40 层 attention。每档各类 kernel 的 `dur` 总和除以 10,000 得 ms/step。计数区分大小写不同的 `mcclkernel` 和 `mcclKernel`，只对名称精确等于 `_gather` 的核计数。
- Graph 的 Python 栈止于 `srt/model_executor/runner_backend/full_cuda_graph_backend.py:203 replay`。下文通过静态图内相邻 kernel、grid、dtype 模板和源码推导调用点与尺寸。TP0 没有各 rank 进入时间、MCCL 选型内部日志或图内逐算子 shape 记录。源码相对 `python/sglang/`，原路径行号以修改前为准。

| bs | 无 profiler step / TPOT (ms) | agg tok/s | trace 首末设备事件跨度 | GPU busy | 空档 | MCCL | _gather | MHC 两核 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 24.41 / 3.43 | 292.4 | 28.76 | 24.38 | 4.38 | 2.765 | 1.164 | 3.822 |
| 4 | 39.62 / 5.73 | 604.4 | 40.39 | 35.81 | 4.58 | 4.011 | 3.274 | 4.252 |
| 8 | 61.37 / 8.72 | 640.6 | 51.06 | 46.58 | 4.48 | 4.550 | 5.869 | 5.026 |
| 16 | 126.60 / 18.51 | 543.9 | 98.31 | 93.89 | 4.42 | 25.489 | 11.010 | 6.705 |

表中耗时除 TPOT 外均为 ms/step。bs16 吞吐相对 bs8 下降 15.1%。无 profiler 稳态和 trace 来自不同窗口，不能用 126.60 减 93.89 推算调度开销，也不能由一次长尾解释稳态吞吐倒退。

## P0-1　MCCL 通信

### AllReduce 的异常集中在图首

| bs | D 首次 embedding | T 首次 embedding | 其余 88 次合计 | 90 次合计 | D / T 非首调用中位数 (µs) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.931 | 0.716 | 1.008 | 2.656 | 11.4 / 11.1 |
| 4 | 1.216 | 0.398 | 2.227 | 3.841 | 24.4 / 24.9 |
| 8 | 0.998 | 0.975 | 2.337 | 4.310 | 24.5 / 26.3 |
| 16 | 15.753 | 0.419 | 3.723 | 19.895 | 38.1 / 41.8 |

- D 有 1 次 embedding 和 3 层各 2 次归约。T 有 1 次 embedding、40 层各 2 次归约和 2 次 Engram。合计 7 + 83 = 90。
- `srt/models/deepseek_v4_dspark.py:1138–1159` 和目标模型的 embedding 汇入 `srt/layers/vocab_parallel_embedding.py:579–589`。图中 `_vocab_parallel_embedding_kernel` 紧接 BF16 SUM。Attention 的 `wo_b` 见 `srt/models/deepseek_v4.py:2551–2557` 与 `srt/layers/linear.py:1690–1706`。MoE 在 reorder、加权合并和残差相关逐元素核之后，见 `srt/models/deepseek_v2.py:1272,1428,1490`、`srt/layers/moe/utils.py:814–842`。TP 入口为 `srt/distributed/parallel_state.py:688 GroupCoordinator.all_reduce`。
- T 中两次 `_engram_gather_kernel → AllReduce → WKV GEMM` 对应 `srt/layers/engram.py:863–878,1029–1036`。bs16 的 grid 3072 = 128 × 24。按 `srt/c550/dense.py:27` 的 WKV [25600,6144] 推定每头 256，单次值张量为 [8B,24,256]。若模型配置不同，以实际 head_dim 和公式 8B × 24 × head_dim × 2 为准。
- bs16 第 2 步 D 的第 8 个 kernel，correlation `4355789`，`ts=6965626737821.3`，`dur=141582.754 µs`。单次占该档 900 次 AR 总时长的 71.2%。剔除此样本后余下 899 次均值 63.81 µs，按原十步分母的剩余贡献为 5.737 ms/step。bs8 也有一次 5.68 ms 的图首 T 归约。首个 collective 可能在等待其他 rank，单卡 trace 不能区分 peer 晚到、链路停顿与 profiler 扰动。

### 张量字节与协议边界

B 表示请求数。下表为每次、每 rank 的输入字节数，AG 的全量输出为输入的 8 倍。数值不代表物理链路流量。除采样摘要外均按 BF16 计算。

| 输入 | 次/步 | bs1 | bs4 | bs8 | bs16 |
|---|---:|---:|---:|---:|---:|
| D AR [7B,5120] | 7 | 71,680 | 286,720 | 573,440 | 1,146,880 |
| T AR [8B,5120] | 81 | 81,920 | 327,680 | 655,360 | 1,310,720 |
| T Engram AR，推定宽度 6144 | 2 | 98,304 | 393,216 | 786,432 | 1,572,864 |
| D 校正 logits AG [7B,16160] | 1 | 226,240 | 904,960 | 1,809,920 | 3,619,840 |
| T LM head AG [8B,16160] | 1 | 258,560 | 1,034,240 | 2,068,480 | 4,136,960 |
| D 采样摘要 AG [B,8,4] FP32 | 7 | 128 | 512 | 1,024 | 2,048 |

- AR 在 bs1 为 FC8_LL，从 bs4 开始为 FC8。按同一拓扑、单调消息阈值假设，主干首次非 LL 输入界于 (81,920, 286,720] B。bs8 和 bs16 均为 grid 32、block 512 的 FC8。现有证据不支持把 90 次 AR 全部分片或强制 LL。保留 R6 的 BF16 归约树与 collective 顺序。
- 两次词表 AG 的合计依次为 0.070 / 0.129 / 0.199 / 5.548 ms/step。bs16 的 D 为 2.496、T 为 3.051，20 次范围 2.216–3.223 ms。bs1/4/8 为 FC8，bs16 为 RING_SIMPLE。相同假设下首次 RING 输入界于 (2,068,480, 3,619,840] B，全量输出界于 (16,547,840, 28,958,720] B。2 MiB 是待测候选点，样本无法确认 MCCL 使用哪个字节口径或精确阈值。没有猜测或强制设置厂商协议变量。
- D 见 `srt/speculative/dspark_components/dspark_draft_sampler.py:138–155`、`srt/models/deepseek_v4_dspark.py:574–621`。七次 `sharded_sample_step` 通过 `NcclVocabGather.gather_stacked` 的回退路径收集小摘要，见 `kernels/ops/speculative/dspark/sharded_greedy.py:263–289` 与 `srt/distributed/device_communicators/vocab_gather.py:41–51`。随后 stack tokens，`collect_corrected=True` 将 step_locals 展平并直接调用 `_shard_group.all_gather(dim=-1)`。这才是 D 的大包。
- T 见 `srt/layers/logits_processor.py:451–464,924–940` 和 `srt/distributed/device_communicators/triton_symm_mem_ag.py:497–521`。普通 TP 的 LM head 后经 `MultimemAllGatherer` 回退到 TP gather。bs16 的 D/T 大包紧接 BF16 transpose，grid 分别 14140、16160，乘 1024 分别等于 112、128 行 × 129280 词。MCCL 名称的 int8_t 表示按字节搬运。
- **原型 A** 在 `srt/distributed/parallel_state.py:1375,1435–1449` 设置 TP8、MetaX、2D BF16、最后一维 16160、65–192 行的门控。每块最多 64 行，D 切 64+48，T 切 64+64。复用一块 rank-major scratch，转置直接写最终行段。维持完整词表、rank 顺序与随机采样，摘要路径不变。非这两处的同形状调用也会命中，需在隔离图确认次数。没有改写 AR 算法。图首等待的实验单列为开关 D。

## P0-2　81 次独立 KV 搬运

`srt/layers/attention/deepseek_v4_backend.py:3605–3617,3660–3696,3825–3849` 组装 SWA 与可选压缩缓存，调用 `kernels/ops/attention/dsv4/maca_fp8_sparse_decode.py:decode → gather_quantized → _gather`。每 CTA 处理四个候选，grid.x × 4 还原候选数。图中紧邻 RoPE、索引拼接或拷贝及 sparse attention。bs16 见 43 次 sparse attention。两个 scope 可以服务同一层。

| 来源 | 次/步 | ID 矩阵 | grid.x 随 B | bs1 / 4 / 8 / 16 耗时 (ms/step) |
|---|---:|---|---:|---|
| D 三层 SWA | 3 | [7B,192] | 336B | 0.032 / 0.074 / 0.127 / 0.231 |
| T 每层 SWA | 40 | [8B,128] | 256B | 0.349 / 0.885 / 1.494 / 2.629 |
| T 有额外缓存的层 | 38 | [8B,512] | 1024B | 0.784 / 2.315 / 4.248 / 8.149 |

D 的宽度来自 `kernels/ops/speculative/dspark/dspark_attn_metadata.py:389–396` 对窗口与 block 的对齐。T 的滑窗按 `pos-k` 逆序，见 `kernels/ops/attention/dsv4_attn_metadata_kernels.py:509–543`。写缓存的模板为 `KVLayout)0`，对应 `kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh:37` 的 V4。结合 `srt/mem_cache/deepseek_v4_memory_pool.py:160–163`，主、压缩缓存均为 584 B。已有 `dedup_gather_528` 和 528 B 专用分支都绕过此布局。

每步候选数为 200,640 × B。每行 448 个 FP8 非旋转值、64 个 BF16 RoPE 值与 8 字节 scale 槽，解码成 512 个 BF16。原核写满 [候选数,1,512] 工作区，bs16 累计写 3,135 MiB/step，含无效槽清零。该数字是逻辑写入量，不能直接当成 HBM 计数器或峰值分配。候选随 B 线性增长。

**原型 K** 在 `_gather` 内对 V4、verify_tokens=8、宽度 128 或 512 的行探测同一请求首行的原列与 ±step 列。只有当前和首行都可见且物理 token ID 完全相同才改写 mapped，保留 scope offset 和无效 -1。首行永远自有，四行全命中时整组跳过解码和写回。部分命中仍按原向量块处理。下游在整个 grid 完成后读取，未引用的 alias 槽无需初始化。没有跨 CTA 自旋、哈希表、动态长度分配或候选重排。D、ragged 和其他格式走原路径。索引随机度高时额外探测可能拖慢 512 宽度桶。

## P1-3　MHC 和 Sinkhorn

`srt/models/deepseek_v4.py:3373–3468,3718,3840` 将 attention 与 FFN 的 HC stats 路由到 `kernels/ops/layernorm/mhc.py:hc_mix_stats_sinkhorn`。每层两个边界，D 有 3 × 2 对，T 有 40 × 2 对。**每步 86 对，共 172 次 launch**。bs16 的 partial grid 为 [4,80]，reducer grid 分别为 [112] 与 [128]。

| R6 路径 | bs1 | bs4 | bs8 | bs16 |
|---|---:|---:|---:|---:|
| partial，ms/step | 1.053 | 1.476 | 1.734 | 3.098 |
| reduce + Sinkhorn，ms/step | 2.769 | 2.777 | 3.292 | 3.607 |

输入 [M,4,5120] 展平为 [M,20480]，权重 [24,20480]。每行 80 片，每片 4 个 K=64 的 tile。R6 已将归约和 Sinkhorn 融合。直接用一个 CTA 串行遍历全部 K 会损失切片并行度，也可能改变求和顺序。

**原型 H** 在 `mhc.py:2221,2464,2552` 保留两次 launch、原 dot 精度、FP32 累加顺序、RMS、epsilon 和 20 轮迭代。原先部分结果按 [80,M,24] 或 [80,24,M] 存放，另有 [80,M] 的平方和。新布局 [80,M,32] 将平方和写入第 24 列（从零计），前 25 列有效。每片从 pre、post、comb、sq 四个源码 load 收敛为一次连续 masked load，按片顺序累加后用 `tl.gather` 拆回寄存器向量。实际指令数与访存事务需 MACA 确认。代价为 scratch 每次多分配 80 × M × 7 × 4 字节，M=128 增加 280 KiB，需核对 graph pool 高水位。门控限定 MetaX、BF16、`0 < M ≤ 256`、K=20480、HC=4、20 轮。

## 调度气泡的时间归属

按首个设备事件起点至末个设备事件终点，用所有流的 `kernel` 与 `gpu_memcpy` 时间区间求并集后扣除。下表为各窗口内的空闲时间总和除以 10，单位 ms/step。头尾列包含首轮 D 前和末轮 T 后截断的非图工作，不把头尾拼成完整周期。

| bs | D 图内 | T 图内 | D→T，10 段 | T→下一 D，9 段 | 头尾 | 总计 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.151 | 1.375 | 0.172 | 2.356 | 0.329 | 4.383 |
| 4 | 0.160 | 1.520 | 0.134 | 2.454 | 0.313 | 4.581 |
| 8 | 0.162 | 1.479 | 0.103 | 2.409 | 0.327 | 4.481 |
| 16 | 0.149 | 1.487 | 0.046 | 2.403 | 0.335 | 4.420 |

- 图内合计 1.53–1.68 ms，覆盖同一 replay 的设备 kernel 间隙。D 结束至 T 开始的墙钟间距中位数为 72 / 69 / 70 / 67 µs。T 结束至下一 D 的中位数为 2.56 / 2.57 / 2.64 / 2.64 ms，值得优先验证。
- 每档 10 次 `mcStreamSynchronize`。trace 栈由 `scheduler.py:event_loop_overlap → run_batch → dspark_worker_v2.py:814 _forward_decode → dspark_draft.py:242 propose → :377 _run_forward → torch.tensor` 指向 R6 第 447 行的设备标量构造。bs16 这类等待的 CPU 时长合计折算 84.82 ms/step，大部分与前一图执行重叠，不能计作 GPU 空闲。
- 同步返回至 D 首核平均 2.58 / 2.66 / 2.63 / 2.67 ms。该窗口可见 `dspark_draft_sampler.py:94 stage_sampling_params` 约 0.38–0.43 ms 与 `model_executor/runner/decode_cuda_graph_runner.py:1358 load_batch` 约 1.68–1.76 ms。其中 `deepseek_v4_backend.py:2284 init_forward_metadata_out_graph` 约 1.14–1.23 ms，包含元数据生成与拷贝。嵌套时间不可相加。仅凭此 trace 无法把空档全部分配给 post-verify、Python 或某个驱动调用。
- **原型 D（异步标量）** 在 `srt/speculative/dspark_components/dspark_draft.py:55,455` 将本地 0 维 int32 的 `torch.tensor` 切换为同流 `torch.full((), ...)`，尝试把下一轮准备工作前移。保留原来的非 padding 计数覆盖逻辑、事件与采样流程。需要观测是否出现新的阻塞点、图首 rank 偏斜或隐含跨流依赖。先单测，不把 AR 长尾归为此开关收益。

## 收益预算

以下为**待验证场景**。每格为节省的 ms/step 与按线上每步有效输出 3.8 token 折算的 ms/tok，后者等于前者除以 3.8。给定稳态 step 与 TPOT 的比值并非 3.8，不能直接从给定 TPOT 扣减这些值。各项可相互覆盖，实际结果也可能为负。

| 单项 | bs1 | bs4 | bs8 | bs16 |
|---|---|---|---|---|
| AR 协议调优，未更改 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| A 词表 AG | 0 / 0 | 0 / 0 | 0 / 0 | 4.70–5.10 / 1.24–1.34 |
| K 复用 KV | 0.14–0.39 / 0.04–0.10 | 0.38–1.07 / 0.10–0.28 | 0.66–1.88 / 0.17–0.50 | 1.20–3.48 / 0.31–0.92 |
| H 打包 MHC | 0.28–0.69 / 0.07–0.18 | 0.28–0.69 / 0.07–0.18 | 0.33–0.82 / 0.09–0.22 | 0.36–0.90 / 0.09–0.24 |
| D 异步标量 | 0–1.20 / 0–0.32 | 0–1.20 / 0–0.32 | 0–1.20 / 0–0.32 | 0–1.20 / 0–0.32 |

估算假设为 A 的四次小包参考 bs8 两次 AG 合计的两倍 0.398 ms，再为额外调度和转置预留 0.05–0.45 ms。K 假设 T 的 SWA 净省 30%–55%、额外缓存净省 5%–25%，draft 图不变。H 假设 reducer 净省 10%–25%，partial 耗时持平。D 仅预算 T→D 空闲的 0–50%。这些区间用于选实验次序，未拟合真实命中率或做置信区间估计。

## 变更与本地验证

| 文件，相对仓库根目录 | 用途 |
|---|---|
| `python/sglang/srt/environ.py` | 四个 EnvBool 默认 False |
| `python/sglang/srt/distributed/parallel_state.py` | A，TP8 分块收集与行序恢复 |
| `python/sglang/kernels/ops/attention/dsv4/maca_fp8_sparse_decode.py` | K，584 B KV 同请求首行复用 |
| `python/sglang/kernels/ops/layernorm/mhc.py` | H，partial 与 reducer 布局同步切换 |
| `python/sglang/srt/speculative/dspark_components/dspark_draft.py` | D，同流标量填充 |
| `test/srt/test_c550_decode_r7_opt.py` | CPU 定向回归与 Triton 解释执行 |
| `docs/c550_decode_round7_plan.md` | 本报告 |

使用本地 Python 3.12、PyTorch 2.14.1+cu130、Triton 3.8.0。以下命令的 6 个文件均通过语法检查，最终定向 pytest 为 **12 passed in 56.85s**。新测试文件 Ruff 和 `git diff --check` 通过。五个生产文件默认 Ruff 仍有与基线同数量的存量告警。

```bash
export PATH=/mnt/data5/agent-scratch/kv-l3-cpu-venv-20261127/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m py_compile python/sglang/srt/{environ,distributed/parallel_state,speculative/dspark_components/dspark_draft}.py \
  python/sglang/kernels/ops/{attention/dsv4/maca_fp8_sparse_decode,layernorm/mhc}.py \
  test/srt/test_c550_decode_r7_opt.py
python -m pytest -q test/srt/test_c550_decode_r7_opt.py --tb=short
```

测试从生产文件提取函数，模拟 8 rank 输入并按 BF16 位模式检查 64/65/112/128/192/193 行，包含 NaN 与尾块。验证 128/512 两种宽度下首行裁剪、非法 ID、跨请求隔离、offset、映射后 KV 和回退。验证标量形状与类型。MHC 使用实际 K、80 片、20 轮、两种基线布局和零行，pre/post/comb 与旧路径逐位一致。解释器使用 IEEE dot，无法验证 MACA 的 tf32x3 的实际指令和舍入。另以 Triton CUDA SM90 离线编译三个内核的新旧特化，修复了 packed 分支对空平方和指针的解析问题。没有在 C550 上验证生成代码、MCCL、图捕获、端到端精度或性能。

## 隔离 C550 A/B 验收清单

**固定条件**　只在隔离环境复用同一个模型、权重、MACA/MCCL 版本、8 卡拓扑、R6 stage 其余设置、采样参数和请求回放。确认每个 rank 导入待测 worktree 版本，避免参考 stage 覆盖 PYTHONPATH 指回旧包。保留 `--tp-size 8 --dp-size 1 --ep-size 1 --kv-cache-dtype fp8_e4m3 --attention-backend dsv4 --speculative-algorithm DSPARK --speculative-dspark-block-size 7 --speculative-num-draft-tokens 8` 和 1–24 静态桶。R6 原包与本分支全关各做一次基线，排除基线差异。

```bash
# 保留 R6 相关条件，其他 R6 变量不变
export SGLANG_DSV4_KV_LAYOUT=v4 SGLANG_DSV4_COMPRESSED_KV_LAYOUT=auto
export SGLANG_METAX_FP8_KV_BF16_WORKSPACE=1 SGLANG_C550_SMALL_DEDUP=shared_all
export SGLANG_C550_HC_SINKHORN=1 SGLANG_C550_ATTN_OUT=1
export SGLANG_DSPARK_FOLDED_SAMPLING=2 ELASTIC_DSPARK_SHARDED_SAMPLING=1
export ELASTIC_DECODE_FUSED_ACCEPT_SAMPLING=1 ELASTIC_DECODE_COALESCED_ACCEPT_SYNC=1
export SGLANG_SPEC_TP_SYNC=rng
# 按下表在所有 TP rank 启动前同时设定四列，切换实验时重建隔离图
export SGLANG_C550_ENABLE_CHUNKED_VOCAB_GATHER=0
export SGLANG_C550_ENABLE_V4_KV_REUSE=0
export SGLANG_C550_ENABLE_PACKED_MHC=0
export SGLANG_C550_ENABLE_ASYNC_DRAFT_COUNT=0
```

| 组 | A | K | H | D | 必查信号 |
|---|---:|---:|---:|---:|---|
| 本分支基线 | 0 | 0 | 0 | 0 | 复现 90 AR、7 小 AG、2 大 AG、81 gather、86 对 MHC |
| A | 1 | 0 | 0 | 0 | bs16 大 AG 变为 4 次 FC8，RING_SIMPLE 为零，摘要仍为 7 次 |
| K | 0 | 1 | 0 | 0 | T 两个宽度分别核算耗时与四行全命中率，D 不变 |
| H | 0 | 0 | 1 | 0 | 86 对，检查 spill、scratch 与 partial 时间 |
| D | 0 | 0 | 0 | 1 | 该标量处同步消失，复核后续同步、T→D 及首个 AR |
| 组合 | 1 | 1 | 1 | 0 | 仅合并通过的项，先隔离 D 的影响 |
| 组合加 D | 1 | 1 | 1 | 1 | D 单项通过后再测，复查所有 rank 时序 |

**验收建议**

- [ ] 先校验数值。复用冻结输入、相同随机数和采样状态，在隔离侧比较每层可见 KV、整词表 logits、MHC pre/post/comb、draft/verify token、accept mask 和输出序列。要求有效值逐位相等、无新增 NaN/Inf，允许 mapped 物理编号变化。覆盖零长度、掩码、尾页、混合长度、greedy 和随机采样。任何偏差先停该项。
- [ ] 捕获 1–24 全桶并反复 replay，确认无 graph break、eager 回退、越界、死锁或跨 rank collective 次序差异。主档 bs1/4/8/16 的十步仍为 20 次 replay，记录 graph pool 峰值与可用 KV 容量，不能降低并发上限。
- [ ] 分开采样与计时。在相同 TP8 communicator 和图模式下扫 AG 每 rank 56、64、65、72、80、96、112、128 行，并在 2 MiB 附近补充整字节对齐探针。AR 单测 7B/8B 行宽 5120 和实测 Engram 宽度，B 取 1、2、3、4、8、16。所有 rank 对齐 step 和图内序号，分别统计首个 embedding AR、其余 AR、最晚到达偏差和 p50/p95/p99/max。保留长尾原始样本，单列剔除最大值的敏感性分析。
- [ ] 每档至少三轮交错 A/B，同一请求集、上下文长度和种子，先预热 50 步，再各计时至少 300 个无 profiler 纯 Decode 步。报告实际 accept_len、step、按真实输出 token 计的 TPOT、agg tok/s 及 p50/p95/p99。另取短 trace 验证归因，禁止把 profiler 的收益直接作为线上改进。
- [ ] 单项建议门槛为 A 的 bs16 四次词表 AG 合计 ≤0.85 ms/step、无 profiler TPOT 中位数下降 ≥2%。K 的 bs8/16 gather 总时长下降 ≥15%，H 的 bs1/4 MHC 两核合计下降 ≥8%，各自在目标档 TPOT 中位数下降 ≥0.5%。D 要求 T→D 空档减少 ≥0.30 ms/step，且主档至少两档 TPOT 下降 ≥0.5%。若改善小于重复实验噪声，延长回放再判断。
- [ ] 组合建议门槛为 bs16 TPOT 中位数下降 ≥5%、agg tok/s 提升 ≥5%，bs1/4/8 TPOT 中位数回退均 ≤1%，所有档 p95 回退 ≤2%、p99 回退 ≤5%，固定请求回放的平均 accept_len 差值 ≤0.02。单独报告 bs16 是否恢复至 bs8 吞吐，不能用单项预算推断已消除倒退。失败项保持关闭。
