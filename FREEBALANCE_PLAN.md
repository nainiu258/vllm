# FreeBalance 在 vLLM 中的实现计划

## 进度摘要（2026-12-09 核对）

**结论：主要模块已实现；当前版本已加入pinned提前入队、后台统计/提交、稀疏prefill返回和微小decode归约。** 历史版本已有3次真实自动swap，但重复不稳定；当前完整版本5项真实入口、123项相关单卡回归通过，64K仍0swap。带监测形状重复与最新服务正在运行，净收益/EP8未通过，不标为全部完成。

本摘要中的性能记录主要来自 2026-11-30，不代表今天重新运行。用户于 2026-12-09 恢复继续执行，本轮改动与回归结果见下面“本轮继续执行”小节；经过资源等待及空闲检测修正，GPU5/7空闲时已完成本轮矩阵与服务验收，任务不再运行。下方历次记录保留为历史证据，其中“最终版本”指各轮当时版本，以本摘要区分当前修订与历史结果。

### 1. 实现与验收状态

| 内容 | 当前状态 | 已有证据 / 尚缺内容 |
|---|---|---|
| Step 1–3：配置、完整 residual 预测、全局统计与一致性 | 已实现并有回归 | 默认 off；observe 不迁移；idle rank 参与协调 |
| Step 4：预算内确定性 swap planner | 已实现 | rank/link 预算、槽位不重复、热点边界；新增并发成本下限与单 swap 限制 |
| Step 5：attention / 通信 / 写回成本 | 已实现，继续验收 | 隔离估计低估已改为同形状、同链路并发探测；通用可靠性未证明 |
| Step 6：安全暂存、权重 / 映射提交 | 双卡、四卡固定计划已验证 | 多 swap、逆交换、空计划版本不变、过期计划拒绝 |
| Step 7：模型层重叠调度 | 已实现，最新修订部分验证 | idle、chunked、多请求 / mixed 回归；旧版 64K 实际迁移，新版探测后拒绝 |
| Step 8：模型输出与性能矩阵 | 双卡最新矩阵/服务已执行，完整验收未通过 | 54次模型试验、288请求；生成差分通过；迁移净收益/EP8仍未验证 |
| OEWF 融合方向 | 独立可运行原型 | 真实预取、接管与输出校验已执行，但无净收益，不替代纯 swap 路径 |

实现入口：`vllm/distributed/eplb/freebalance.py`、`freebalance_planner.py`、`freebalance_migration.py`；OEWF 在 `vllm/distributed/eplb/oewf.py`。复现入口在 `benchmarks/benchmark_freebalance_migration.py`、`benchmark_freebalance_serving.py` 和 `benchmark_oewf.py`。

### 2. 正确性进展

- 双卡真实 LLM：idle、重复批次、chunked、多请求 / mixed 与 decode 回退 **3 passed**。
- 双卡 / 四卡固定迁移边界 **2 passed**，包含真实专家权重逐槽核对、逆交换、空计划和过期计划。
- 真实 Qwen3 层 0、层 24 固定交换后，每输入生成 8 tokens，token IDs 和完整 top-5 logprobs 精确一致，最大误差 **0.0**；旧版实际 64K 迁移的输出差分也为 **0.0**。
- 原先交换改变 BF16 跨 rank 归约分组，导致模型漂移；已保留原始分组归约修复，没有放宽容差，但增加了 activation 通信成本。
- 成本修订前的完整单卡回归为 **105 passed / 1 既有 skip**；worker **5 passed**。最新修订有 planner **11 passed**、真实入口及固定交换 **3 passed**。这些测试互有重叠，不相加，也不把历史完整回归当作新版本全量覆盖。

### 3. 已测性能：未取得净收益

以下是**并发成本修订前**的完整双卡对照：Qwen3-30B BF16，DP=EP=2。8K 与 batch2/chunk1K 使用真实 LongBench 输入；64K 明确为合成输入。各模式独立进程、串行执行，未随机化硬件顺序，不声称小幅差值具有统计显著性。

| 场景 / 模式 | Prefill decoder GPU 中位数 | Decode 每步 GPU 均值 | 7 步 decode 累计 GPU 中位数 |
|---|---:|---:|---:|
| 8K off | 158.46 ms | 54.35 ms | 373.36 ms |
| 8K migrate | 158.61 ms | 55.79 ms | 389.92 ms |
| batch2 / chunk1K off | 862.36 ms | 61.39 ms | 434.50 ms |
| batch2 / chunk1K migrate | 903.92 ms | 64.00 ms | 451.91 ms |
| 合成 64K off | 3918.57 ms | 52.46 ms | 366.91 ms |
| 合成 64K migrate | 3938.43 ms | 54.27 ms | 378.93 ms |

计时范围：decoder-stack GPU event 区间包含层内预测、统计、规划、迁移、提交及 host gaps；decode 排除 prefill、padding / dummy、embedding、LM head 和 sampling。初始批次资格协议与最终报告不在 decoder 区间内，另有完整生成 GPU envelope 记录；以上不是纯 kernel 忙碌时间，也不是 serving TTFT。

旧版 64K 执行 **11 对真实 swap**，约 **208 MB** 双向传输，负载偏斜有所改善；但 prefill 和整体生成均未加速。8K / batch-chunk 测量期未发生交换，不能用其耗时接近 off 证明迁移有效。

真实 OpenAI 服务对照（同样早于最新成本修订）：四模式各 3 轮 × 24 请求，共 **288 请求、0 失败**；并发 2，每 rank 最多 1 请求，输出 8 tokens，无 prefix cache。

| 模式 | TTFT p95 | ITL p95 | 总 token 吞吐 |
|---|---:|---:|---:|
| off | 267.27 ms | 65.78 ms | 18036.88 /s |
| observe | 284.23 ms | 67.60 ms | 15766.70 /s |
| migrate | 885.71 ms | 68.60 ms | 11665.49 /s |
| async EPLB | 290.82 ms | 85.73 ms | 14826.00 /s |

百分位按每轮百分位取中位数，吞吐按轮取算术均值；模式顺序与空闲 GPU 对不同，含冷标定影响。migrate 明显退化，不能声称净收益。既有 async EPLB 的输出差异保留在原始分析中，未修改其逻辑迎合对照。

OEWF 融合六模式、4 组真实输入 × 5 次，共 120 次测量：native GPU envelope **230.98 ms**，本地重建 OEWF **394.59 ms**，hybrid **430.37 ms**；hybrid 比 native 慢 **86.33%**，比本地 OEWF 慢 **9.07%**。该 envelope 含首 token sampling，不能直接与上表 decoder 区间比较，也不是论文 serving claim 的复现。

### 4. 最新变化：并发成本低估已被实测约束

原问题：隔离估计约 **8.6 ms**，与 attention 并发传输约 **52 ms**，预算不能保证迁移隐藏。当前已调整为：

1. 同一精确 attention 形状、同一链路先测两次真实暂存传输，不覆盖模型权重和映射。
2. 未取得两次样本的链路不授权迁移；自动计划每层最多 **1 对 swap**，不向多 swap 体积外推。
3. 成本下限使用观测传输与 attention 争用的最大值，再留 25% 和 0.1 ms 余量；这是经验约束，不是任意负载下的保证。
4. 全组最大实际 chunk 小于 **16384 tokens** 的纯 prefill，在一致性协调后直接回退，不预测、不标定、不交换。代码、配套文档与最新双卡性能复测已完成；回退恢复性能不能记作迁移收益。

最新 64K、显存利用率 **0.70** 的验证：两次探测各 **18874368 bytes（18 MiB）**，未改变 placement/version；传输 **52.11 / 54.00 ms**，记录的 attention 额外开销 **0 / 0.69 ms**。经验成本下限更新为 **68.46 ms**，超过 **41.23 ms** 可用预算，后续 3 次测量均 **0 swap**。

这验证了“不再用低估成本授权交换”，没有证明迁移加速。现在已补同显存预算0.70的off对照（见本轮结果），不与此前0.65配置混合。该次新运行没有probe或swap，不能直接与此前探测样本拼成收益结论。

### 本轮继续执行及已完成验收（2026-12-09）

**最新同配置矩阵和真实服务对照已完成，不再处于资源等待。** 矩阵/服务托管任务先前返回 completed，完整 runner 日志以 `all_gpu_and_serving_runs_completed` 结束；网络恢复后再次校验所有原始 JSON 的 SHA256。该阶段已结束；后续trace和修订版验收状态见“继续阶段”小节。

#### 代码与回归

- 修复双向成本下限漏算：取 `max(floor[a,b], floor[b,a])`。新增两例先复现失败，再在算法 / worker 全量回归中通过，结果 **33 passed / 2 既有 skip**。最新 FreeBalance 算法 **13 passed**。
- 最新成本版相关完整回归 **113 passed / 1 既有 skip**，先于上述两个新增测试，不累加测试数、不声称 115 passed。最初隐藏 CUDA 时误选了 GPU 用例，改为在空闲 GPU7 上运行后通过，未放宽断言。
- 服务对照固定同一 GPU 对，并核验 24/24 请求成功、0 failed；每份结果保存 GPU 对及 server / benchmark 命令。已更新单 swap、16384-token 下限、并发暂存探测及冷/暖开销文档。
- 原 <=8 MiB 空闲门槛把无进程但驱动保留 132 MiB 的 GPU5 排除。查明后仅允许 <=256 MiB 的少量保留显存，仍同时要求 compute-apps 与 pmon 没有 compute/graphics 进程、utilization=0。GPU0 有 graphics/python 进程，未借用。最终启动时确认 GPU5/7 空闲，同卡串行执行，峰值两卡，不突破四卡上限。

#### 最新同 GPU 对、同配置形状矩阵

Qwen3-30B BF16，DP=EP=2，GPU5/7，off/migrate 均使用显存预算0.70；每组 warmup4、测量3。真实8K为4组，batch2/chunk1K为2组，真实23K与合成32K/64K各1组，共 **27个配对记录、54次模型试验**。模式串行执行，未做随机化/隔离环境控制，不把数值差异宣称为因果收益。

| 场景 | off prefill GPU中位数 | migrate prefill GPU中位数 | off 7步decode累计 | migrate 7步decode累计 |
|---|---:|---:|---:|---:|
| 真实8K | 180.89 ms | 362.72 ms | 375.84 ms | 376.80 ms |
| batch2/chunk1K | 1097.53 ms | 1131.57 ms | 471.45 ms | 489.16 ms |
| 真实23K | 3379.70 ms | 2805.21 ms | 380.51 ms | 382.08 ms |
| 合成32K | 4980.24 ms | 5019.31 ms | 385.22 ms | 388.89 ms |
| 合成64K | 14882.10 ms | 15789.11 ms | 368.94 ms | 380.97 ms |

计时仍是 decoder-stack GPU event 区间，包含host gaps与层内开销，排除embedding、LM head、sampling和初始批次资格协议；完整 generation envelope 另列。decode每步均值/累计均保存在 `resume_20261209/gpu_analysis.json`。

- 五场景全部输入的8个tokens与每步完整top-5 logprobs精确一致，max error=0.0；每rank decode步数为7，padding/dummy未混入。
- **warmup及测量期均0 swap、0并发probe。** 8K/batch-chunk按小窗口限制回退；23K/32K/64K两轮baseline之后，窗口被实测pipeline/控制协议成本耗尽，随后跳过。64K baseline样本的校准汇总CPU协议耗时达到78.86ms（纯attention约58.18ms），该观测使预算关闭。
- 真实23K数值快于off，但没有权重迁移，不能作为迁移收益；本轮没有新的并发probe样本，不能把五场景正确回退当成成本下限通用可靠性证明。以前52–54ms并发探测证据继续独立保留。
- 同卡运行仍表现出明显时序变化：64K off已约14.9s，远大于历史约3.9s；没有足够profiling将变化归因到某一组件，不能跨日期/配置混合统计。原始结果全保留，不挑较好数字。

#### 已记录的控制阶段耗时分解

从真实warmup记录单独分析，排除每形状第一轮冷样本。各长形状均有96个rank/layer暖样本；这是已有event/CPU时间的后处理，不是CUPTI profiler。

| 形状 | attention GPU中位数 | pipeline event区间中位数 | planner CPU中位数 | 校准汇总CPU中位数 / 最大 |
|---|---:|---:|---:|---:|
| 真实23K | 9.07 ms | 34.90 ms | 0.28 ms | 0.53 / 30.24 ms |
| 合成32K | 20.80 ms | 39.20 ms | 0.40 ms | 0.44 / 58.46 ms |
| 合成64K | 97.89 ms | 263.17 ms | 0.37 ms | 1.81 / 213.42 ms |

CPU planner本身约0.3ms，不足以解释数十/数百ms的pipeline或等待；校准汇总CPU区间包含host调度和对端等待，不能将其全部归因为Gloo网络耗时。当前预算使用跨rank最大观测值，长尾会关闭后续层/形状迁移；该行为保守但不证明估计合理或性能达标。下一步需针对控制组等待、预测流/attention争用和冷启动成本做受控profile，不通过删除安全同步绕过问题。结果保存为 `resume_20261209/control_timing_analysis.json`。

#### 最新真实OpenAI服务对照

GPU5/7固定同卡，每模式独立server；显存预算0.60、chunk8192、max_num_seqs1/rank、并发2、输出8tokens、无prefix cache。4模式×3轮×24请求，**288请求全部成功、0失败**。每轮百分位取中位数，吞吐取均值。

| 模式 | TTFT p95 | ITL p95 | 请求吞吐 | 总token吞吐 |
|---|---:|---:|---:|---:|
| off | 741.65 ms | 66.25 ms | 2.432 /s | 13514.78 /s |
| observe | 709.64 ms | 70.19 ms | 2.229 /s | 12385.80 /s |
| migrate | 625.74 ms | 67.31 ms | 2.648 /s | 14714.31 /s |
| async EPLB | 629.19 ms | 76.47 ms | 2.404 /s | 13360.29 /s |

数值上migrate的p95 speedup约1.185×，总token吞吐比约1.089×；但是chunk8192低于16384门槛，**服务迁移不启动**，且off三轮p95为646.28/741.65/770.36ms、migrate为606.53/625.74/717.52ms，时序变化明显。该差值只能作为本轮实测，不能证明专家迁移加速，更不满足可比论文引擎收益或有条件发布门槛。

#### 原始证据

所有本轮文件位于 `/data/workspace/chenpengfei/datasets/LongBench-v1/resume_20261209/`：

- `{8k,batchchunk,real23k,synthetic32k,synthetic64k}_{off,migrate}.json/.log`：10个模型运行、54次测量及全部warmup。
- `gpu_analysis.json`：同配置核验、完整输出差分、每步/累计decode、显存与原始结果SHA256；`control_timing_analysis.json` 为真实暖机控制阶段耗时分解。
- `serving/freebalance_serving_final_{mode}_{repeat}.json/.log`：12轮服务原始结果；`serving/analysis.json`为指标与SHA256汇总。
- `acceptance.json`：54次模型试验、288请求、0交换/0probe、EP8未验收与 `publish_eligible=false` 的独立审计。
- `regression.log` / `planner_final.log`、`runner.log`：回归与完整模型/服务任务的终止证据。

### 继续阶段：真实trace、稀疏返回与peer-copy（2026-12-09）

1. **真实CPU/CUDA trace已采集。** `resume_20261209/profile/` 下有off/migrate的两rank trace。pageable 1024-byte D2H对应GPU memcpy仅2–3us，但CPU `cudaMemcpyAsync`最长rank0 127.60ms、rank1 301.81ms；其间有前置MoE和NCCL工作，不能把该CPU时长当1KiB复制带宽。trace也显示两rank attention kernel总时长明显不同，不能凭此单次trace归因为某个硬件/进程。
2. **预测固定pinned staging与显式完成事件已实现并有真实回归。** 16K/16385-token双卡LLM测试验证固定host指针复用、每rank专家计数、版本不变和重复输入完整logprobs，1 passed。首次等待双卡10min超时未启动模型；后来在空闲5/7实际运行通过，不放宽测试。
3. **pinned真实trace验证了等待转移，而非整体加速。** 预测1024-byte pinned D2H最长CPU API为0.020/0.025ms；但事件等待仍可到129/322ms，实际attention kernel没有相应改善。每rank剩余48次pageable D2H为actual-count诊断，最长0.286/0.330ms。`profile/pinned/trace_comparison.json` 保存相关事件和kernel汇总。另有无profiler3次64K运行，prefill median13352.35ms、1步decode median21.00ms；仅生成2tokens，前2步token和完整top5 logprobs与8token参考一致。因步数和运行时段不同，不声称相对旧8token结果加速。该轮无交换/无probe。
4. **移动专家输出改为稀疏P2P返回原owner。** 不再all-reduce全部route rows。第一版P2P实现双卡固定交换/逆交换和pinned回归2 passed，真实Qwen层0/24交换后的8token及完整top5 logprobs误差0.0。层0累计实际发送7204864bytes、层24为9383936bytes；相应dense route tensor总体积均678952960bytes，这是张量体积参照，不是对旧NCCL网络流量的直接测量。结果在 `profile/sparse_model_parity.json`。随后依据native moe_sum在读取前屏蔽非owner rows的契约，进一步复用GEMM workspace、去掉全route清零复制；这一最新小修仍在新回归中验收，不把先前结果冒充新修全部覆盖。
5. **复用现有symm_mem communicator作权重暂存。** 不安装NIXL（当前不可用）；沿用已有 `EPLBConfig.communicator`，只允许torch_nccl/default或symm_mem，其他显式拒绝。symm_mem需NVLink域，用peer-copy与CPU完成屏障；隔离标定用一对/两对真实专家swap，只写staging。不新增kernel或更改共享GPU配置。双卡两类communicator固定交换加pinned回归3 passed；同卡64K symm/off/NCCL各3次已运行，全部输出差分0.0，但仍均0交换/0probe。prefill median分别12972.38/14165.09/14588.34ms，仅是串行同卡实测，不能作为迁移加速证明。原始数据在 `resume_20261209/symm/`。
6. **争用成本修复了rank基线误用。** 旧公式对55ms/220ms的两个不变rank误报165ms争用。现在只比较传输两端各自baseline的增量，忽略非参与rank固有耗时。3个确定性数学回归先失败再通过，baseline按rank保存并与shape缓存同步淘汰。最小窗口和margin不放宽。
7. **CPU collective服务与等待慢attention分离。** 单节点共享monotonic clock交换各rank进入时刻，服务时长从最后rank进入后算起；raw wait、service、peer wait均保留。旧公式500ms的intrinsic等待被错算为通信服务，测试先1 failed/1 passed，修复后算法/worker38 passed、2既有skip。只改可重复协议服务估计，不删除同步、不扩大最小attention窗口，pre-transfer elapsed check仍保留。
8. **最新修订的真实验收尚在进行。** 首轮 `service_clock/tests.log` 有1 failed/2 passed，失败根因是No available KV memory；启动后的GPU5出现约57GB其他进程，未终止其他任务或放宽测试显存预算。独立新目录 `service_clock_verified/` 重新在空闲卡运行相同回归、symm真实模型固定交换及64K对照，当前托管任务 `aQ4u1C`。未取得完整结果前不标为通过。四rank最新稀疏返回及EP8仍未验收，净收益门槛仍未触发，未commit/push/PR。

### 最新真实自动交换与控制成本修订（2026-12-09）

- 前次三类传输64K均无交换，不能证明迁移收益。随后修复逐rank争用baseline和共享时钟服务估计后，`service_clock_verified/migrate_symm_mem.json` 出现 **2次真实并发probe、3次自动swap**，与off同GPU5/7、同显存预算0.70。
- Probe传输2.113/2.180ms，自动swap传输2.191/2.160/2.156ms（全rank最大event耗时）；每次迁移18874368bytes，placement版本0→1→2→3，GPU暴露尾部均0。rank成本估计7.364/13.291/26.350ms均在43.195ms预算内。这个成本估计仍是有限样本经验，不是通用保证。
- 首次probe的raw校准等待110.885ms，实际collective service0.457ms、late-peer等待110.428ms；二次raw71.171ms、service0.297ms。共享时钟修订不是把等待删掉：raw与总decode/prefill仍完整记录；重复协议成本不再把慢attention rank等待全部当Gloo服务时间。
- 同卡对照prefill中位off14511.07ms、migrate14163.03ms，speedup仅1.0246×；7步decode累计off379.90ms、migrate452.74ms。每输入8token与完整top5 logprobs精确一致。前两个swap改善实际负载，第三次max/mean从1.09558升至1.11877，证明预测不能保证收益。不将该串行三trial结果声称为可复现净加速。
- `service_clock_verified/symm_analysis.json` 为独立完整性、版本/预算/原始SHA256与输出审计；`symm_model_parity.json`验证真实Qwen层0/24固定交换精确一致。复用GEMMworkspace、两类communicator固定交换和pinned真实回归3 passed，日志`service_clock_verified/tests.log`。
- 两次NCCL同配置对照都被启动后其他进程占用实验卡打断，日志明确CUDA OOM及外部进程31.92/56.67GiB。第二次每2秒监测并保存8个外部进程快照，首个在启动13.25s。失败不参与收益统计；未降低显存预算以掩盖错误、未停止其他任务。
- 为减少decode退化，最新返回策略在所有rank的route token数不超过world size时用微小dense collective，避免动态nonzero/P2P索引D2H同步；prefill仍只返回移动专家rows。初始化全rank预热返回通信器，避免四卡中只有部分rank首先P2P初始化。该修订的固定交换/pinned测试3 passed（`decode_return/tests.log`），真实模型层0/24与64K性能尚在托管`bApN0s`验收；正确性测试卡对和性能同卡对分开，不混换性能卡。
- 最新算法/worker38 passed、2既有skip，未验证communicator配置3 passed；Ruff check/format、diff检查通过。未commit/push/PR，EP8仍按用户四卡上限保持未验收。

### 小decode返回修订验收与交错重复（2026-12-09）

- 新增小decode dense返回与全rank返回通信器预初始化，避免每步动态nonzero索引带来的CPU同步。双卡两类transfer固定交换+pinned测试3 passed；真实Qwen层0/24固定交换生成8token与完整top5 logprobs均误差0.0。两rank各记录小decode dense payload524288bytes（该评测的8步累计），prefill仍使用稀疏P2P返回。
- `decode_return/model_parity_final.json`、`migrate_final.json`、`off_final.json` 已运行完成。GPU5/7、同0.70显存预算、同64K合成prompt、warmup4/测量3，off prefill14512.90ms、migrate13589.30ms；7步decode累计off380.74ms、migrate384.10ms。没有把上轮452.74ms直接当作新旧因果对照：本轮仅2次probe、**0自动swap**，因此decode接近off不是交换后优化净收益的证据。每个输入完整8token/logprobs差分0.0。
- 本轮probe两次GPU传输2.694/2.503ms，attention争用增量19.60/99.68ms，经验下限更新到127.83ms，高于39.49ms窗口，因此后续全部拒绝。该增量记录实际同rank基线差，仍受其他运行时波动影响；不能挑上一轮3次swap作为唯一成功结果。
- 旧NCCL最后对照两次在空闲卡启动后被其他进程进入实验卡造成OOM，monitor保留8个外部进程快照；不能使用这两次失败证明NCCL固有性能或调内存预算来掩盖干扰。当前所有共享进程均未被终止。
- 正在同GPU5/7执行migrate/off/off/migrate的独立进程交错重复（`bLP2k4`），每组均warmup4/测量3，并每2秒记录外部GPU进程；该任务运行时不修改源码。结果路径`resume_20261209/repeated_swap/`。此项检验真swap样本是否复现、CPU成本是否稳定与两轮是否均有净收益，未完成前不宣称通过。

### 交错重复与后台提交新阶段（2026-12-09）

- `repeated_swap/` 的migrate/off/off/migrate四个独立进程、每进程3次测量已完成。migrate两轮prefill中位13610.55/15034.17ms，off14325.98/13856.53ms，收益方向不一致；两轮migrate均0swap。每轮都监测到启动后其他GPU进程，样本数59/52/53/43，不能拿来宣称受控可复现净收益。原始监测和SHA256汇总见 `repeated_swap/analysis.json`。

- 为减少attention之后暴露的CPU提交等待，权重writeback、expert_map更新、版本一致提交已移至背景stream。准备阶段的producer snapshot事件确保旧使用结束；主线程仍等待后台完成和GPU事件后才能正式routing，未移除全rank一致性或单inflight约束。新增commit_gpu_ms、commit_ready_gpu_ms及exposed_commit_gpu_ms。

- 后台提交第一轮小模型测试有1失败/2通过，独立重跑symm测试也因No available KV cache失败；前一轮监测到25个外部进程显存快照。测试容差、显存预算和断言未改。随后独立真实大模型验证已完整运行：`background_commit_models/parity.json` 的层0/24固定交换8token/top5 logprobs精确一致；同GPU5/7的64K off13517.30ms、migrate11685.99ms，7步decode372.28/373.32ms，输出完全一致。但仍2次probe、0自动swap，不能将约1.157×数字当迁移收益。

- 原owner归约直接使用GEMMworkspace，不必填零非owner行：已有native归约在读取前屏蔽它们。扩展现有 `test_moe_sum_pad_aware` 给未owned行填NaN，同时验证全padding输出为0和所有输出有限；16 passed（`pad_aware_poison.log`），不是新增kernel benchmark。

- 进一步验证更长attention窗口：明确合成128K在0.85预算下初始化失败，实际可用KV11.71GiB小于需要12.01GiB，保留失败日志，不标为128K通过。按容量另测明确标记的合成112K（114688tokens），off/migrate保持相同0.85内存预算，当前托管 `sit91P`；这是不同shape，不用来掩盖128K容量失败。

- 当前后台提交自动swap的真正重叠、最新四卡稀疏返回/小decode路径与通用成本可靠性仍需验证；历史3次真实swap属于前一版本，未冒充后台提交版。EP8继续受四卡上限约束，净收益发布条件未触发。

### 当前完整异步统计版本与冻结验收（2026-12-09）

- 预测计数的pinned D2H现由producer在预测stream提前入队，`ready_event`覆盖计数复制；worker只等完成并作精确CPU SUM，避免attention开始后才入队复制。source快照依赖不变。

- 实际路由计数改为背景队列CPU SUM，使用独立pinned actual buffer；formal FFN可以继续运行，下一层预测前和批次完成前drain；所有rank的阶段/层/版本校验及单inflight约束不删。最后统计错误会传播至主线程，关闭时亦drain。observe路径仍保持原有同步观察行为。

- 单层16K回归明确固定16MiB KV，足以覆盖2个KV heads×32维×BF16×K/V×16400token所需约4MiB，不再为单层小测试自动申请约11GiB KV。64token固定交换测试固定1MiB KV，减少测试setup而非提高显存上限。此前自动KV规划在共享环境里出现No available cache blocks，即使初始11GiB可用，因此失败记录保留，未删除测试或放宽输出断言。

- 最新完整双卡入口（两类transfer固定交换、pinned统计、idle/chunked/mixed/decode回退）**5 passed**；当前相关完整单卡回归 **123 passed / 1既有skip**，分别见 `async_verified/entry_tests.log`、`regression.log`。native归约未owner NaN覆盖 **16 passed**，CPU算法/worker **38 passed / 2既有skip**，不累加重叠测试。

- 当前完整版本实际64K同GPU5/7、同0.80内存预算、warmup4/测量3：off prefill14084.40ms、migrate12515.97ms；7步decode累计376.82/373.41ms、每步均值53.94/53.55ms；完整生成GPU envelope14546.95/12978.13ms，tokens及完整top5 logprobs误差0.0。**2次并发probe、0自动swap**，不能将prefill约1.125×数字当迁移收益；2.195/2.222ms probe因attention争用估计更新成本下限26.54/46.33ms，后者超43.11ms窗口后拒绝。数据与SHA256在 `async_verified/analysis.json`。

- 最新真实模型固定交换8token精确差分已在 `async_statistics_models/parity.json` 验证。该轮64K在0.70预算初始化因KV需要6.01GiB/可用4.65GiB失败；后来off/migrate同改0.80、独立目录测量，不将不同预算拼统计或把失败标为通过。

- 后台commit版另外验证112K合成形状（0.85预算）已完成，输出精确一致，off35347.50ms/migrate37876.88ms；无probe/无swap。此前128K在同0.85预算下容量不足未通过。两种不同shape保留独立结果，不混称128K验收成功。汇总 `latest_stages_analysis.json`。

- 正在冻结当前源码执行 `GpISZF`：真实23K、合成32K、64K、64K反序重复，全部同GPU5/7和0.80，运行中每2秒记录外部进程；之后串行执行当前源码真实服务四模式。尚未完成时不声称新矩阵/服务通过；EP8仍受用户四卡限制，当前真实迁移净收益条件未通过。


### 实测写回下限与最新验证（2026-12-09）

- 当前完整后台统计/提交版本已有入口5 passed、相关单卡123 passed/1既有skip和同卡64K输出差分通过；新增实测writeback floor修改之后，不能把这些旧结果冒充新floor全部验收。

- 带资源监测冻结矩阵只完成真实23K off/migrate各3trial，两轮均有外部GPU进程，输出精确一致、0swap；其后固定GPU5/7无空闲窗口，32K等待30分钟超时，服务和剩余形状未运行。`final_async_matrix/partial_analysis.json`为已完成部分，不再记录该旧任务running。

- 另选首个真正空闲卡对后，同GPU0/5的32K off/migrate均完成，输出精确一致；当前版本确实执行2次probe和3次自动swap，placement0→1→2→3，每次18874368bytes。传输2.04–2.23ms无GPU尾部；**writeback GPU9.98–10.72ms**、提交GPU完成16.07–16.28ms，有0.026–0.111ms暴露尾部。原rank估计3.42–3.50ms低估实际写回，此证据用于继续修成本，不当作预算保证通过。后续64K初始化被外部GPU进程进入导致OOM，监测保留9个外部进程快照，未改预算或停止其他进程。

- 新增每shape/rank实测writeback GPU下限，取观测×1.25+0.1ms再与原隔离cost求max；与所有rank共享相同观测，避免本地时钟/等待差异产生不同计划。规划和skip判断均计入两端writeback成本，缓存同步淘汰，benchmark导出writeback_profiles。新双方预算回归2项通过，算法/worker40 passed/2既有skip。

- 新验收首次资源脚本在未选卡时错误len(None)，实际没有启动GPU；已修并先compile预检，再托管为F99xG1。当前仍在等待真正空闲双卡执行入口和32K/64K同卡对照，不能标floor已完成实测。

- 服务基准新增长形状参数，保持原默认不变：max_model_len、chunk_tokens、communicator、gpu_memory_utilization、num_prompts。准备真实23K官方模板文本 `freebalance_serving_long23k.jsonl`，原始token与重新tokenize精确往返（23060/22823）；可用于chunk32768跨过16384门槛的服务测试，不再只测8K回退。当前真实长服务尚未运行，模型迁移净收益仍未验收。

### 当前交付状态与长服务配对重跑（2026-12-10）

- 当前源码（pinned 映射 H2D、后台提交/统计、实测写回 floor）真实双卡入口 **5 passed**，相关完整回归 **125 passed / 1 skipped**；Qwen3 层0/24 固定交换 tokens 与完整 top-5 logprobs 误差 0.0。`current_validation/parity.json` 为证据。
- `writeback_floor_verified` 同 GPU0/5 的 32K/64K 各执行 1 次 layer0 自动 swap，学习到并发写回远高于隔离估计后拒绝后续 swap；每层版本独立、中性层保持 version0。该批无资源监测，只作正确性与成本证据，不作净收益结论。
- `current_validation` 的 32K 对照中 migrate 观察到外部 GPU 进程、off 未观察到，计时差不可归因；不据以判断收益。
- 23K 真实长提示服务首轮在 GPU0/5 完成 migrate 三轮（各 12/12 成功、0 失败），但 off 模式在等待空闲双卡 600 秒后超时失败；随后 GPU0 被其他进程占满 100%、61GiB，无法在原卡对复现同卡对照。服务脚本新增 `--gpu-indices` 与 `--idle-wait-seconds`，显式固定卡对而不借用忙卡。
- 当前在 GPU5/7 上重跑完整 `migrate` + `off` 各三轮配对服务（`long_service_paired_57/`，托管任务 `kQguvw`）。结果未齐前不声称长服务净收益；EP8 仍受四卡上限约束。

### 23K 真实服务配对结果（2026-12-10）

- GPU5/7 同卡对、`migrate`+`off` 各三轮、每轮 12 个真实 LongBench 提示（原 token 23060/22823、输出 8），`long_service_paired_57/` 六轮均 `completed=12, failed=0`。
- 服务器日志中 `swap=0 / probe=0`；migrate 模式实际**未发生专家迁移**。`EPLBConfig` 默认 `step_interval=3000` 对短服务负载过大，且 `freebalance.py:440` 对 `max(tokens)<16384` 的 batch 直接拒绝迁移；真实 23K 文本负载比合成重复 token 更均衡，规划器无足够收益空间。
- migrate 三轮 p95 TTFT 1874.4/2292.0/2541.0 ms、请求吞吐 0.974/0.840/0.731；off 三轮 2295.2/2771.5/3011.3 ms、0.797/0.674/0.614。因两模式均为零交换、且模式按顺序串行运行，该差值不可归因为迁移收益，不作为净收益证据。服务级 TTFT/ITL/吞吐不是 decode 开销归因测量。
- 结论：真实服务负载下当前版本不触发迁移（安全回退），这是正确性证据而非性能收益证据；要证明服务净收益仍需能触发真实 swap 且不违反四卡/空闲卡约束的负载。

### 全部 21 子集迁移配对验证（2026-12-10）

- 按官方 `dataset2prompt.json` 全部 21 子集各固定抽样 20 条（seed 0、8192 截断），生成 `freebalance_prompts_all21.jsonl`（420 样本、2736889 tokens）与 `freebalance_manifest_all21.json`；子集拆分在 `all21_subsets/`。archive/template/prepared SHA256 均在 manifest。
- 冻结源码在 GPU5/7、DP2、BF16、memory0.80、chunk8192、symm_mem 下对每个子集跑 `off` 与 `migrate`（21×2=42 次），**每次启动前均重新确认双卡空闲**，被占用则等待；运行中每 2 秒监测外部进程。原始结果 `all21_migration/`，runner `all21_runner.log`。
- **42/42 次成功、无错误、无输出差分**：21 子集 off/migrate 的 tokens 与完整生成结果逐 token 精确一致。总 swap=0、probe=0，即所有子集都未触发真实迁移；9 个子集观察到外部进程。
- prefill 与 decode 中位耗时每子集列出于 `all21_migration/analysis.json`。因 swap=0，off/migrate 的耗时差（prefill 多在 ±2ms 内，decode 波动至 ±20ms）**不可归因为迁移收益**；这是全覆盖正确性与安全回退证据，不是性能收益证据。
- 结论：全部 21 个 LongBench v1 子集上当前版本输出保持性成立；真实负载未触发迁移，迁移净收益仍未验证。CascadeEP 未被使用或复现，仅作论文对照。

### 未截断原始长样本与 16384 门槛核查（2026-12-10）

- 用户追问 21 子集为何 0 swap，查明原因：先前 `freebalance_prompts_all21.jsonl` 把官方模板文本统一截断到 8192（超长取前 4096+后 4096），而 `freebalance.py:440` 对 `max(tokens)<16384` 的 batch 直接回退。全量测试 84 次迁移尝试全部记为 `small_window_support_limit`，样本 `tokens_across_ranks=[8192,8192]` 甚至 `[4680,4396]`。
- 该门槛是实测退化后的 fail-closed 保护：迁移开销需被 attention 窗口吸收；8K 窗口下 GPU 计数 collective 与每层 D2H 曾使预算耗尽，64K 探测传输 52–54ms、保守下限 68.46ms > 可用窗口 41.23ms 也被拒。**16384 是必要门槛而非充分条件**，跨过后仍由成本模型决定；32K 合成曾真实 swap 3 次，23K 真实服务跨过门槛仍 0 swap。
- 统计原始 `data.zip`（未截断）4750 条样本：**810 条 ≥16384 tokens**，分布 16 个子集（musique 155、narrativeqa 139、passage_count 93、repobench-p 93 条最多，最长 narrativeqa 65400）。此前是数据准备口径把长样本截短了，不是数据集本身没有长输入。
- 新准备 `freebalance_prompts_raw_long.jsonl`：21 子集各 4 条**不截断**原始样本，优先选择 ≥16k 者，共 84 条 1472992 tokens；5 个无 ≥16k 样本的子集（multi_news、multifieldqa_zh、passage_retrieval_en、passage_retrieval_zh、trec）用其最长原始样本作诚实覆盖。manifest 记录 archive/template/prepared SHA256。
- 配对测试 chunk 32768（容纳最长 32634 token 样本），仅空闲双卡启动。首轮 `2wikimqa_off` 已完成且输入长度 17050/16443 确实跨过门槛，但运行中有 11 个外部进程快照；其后因所有卡被外部任务占满而等待超时，任务终止。已改为可恢复脚本（跳过已完成、每次启动前重新确认双卡空闲、每 2 秒监测外部进程），托管 `lb1AH9`，只在空闲窗口续跑。结果未齐前不判断迁移是否触发或净收益。

### 未截短样本的第二层预算关闭（2026-12-10）

- 首批 `all21_raw` 结果确认未截短样本确实跨过 16384 硬门槛：`2wikimqa` lengths `[17050,16443]`、`lcc` `[22823,18028]` 等，不再出现 `small_window_support_limit`。
- 但已完成的 5 个 migrate 仍 0 swap / 0 probe，诊断显示 `window_ms=0.0`、`budget_ms=0.0`，96 层记录均非 skipped。根因是 `freebalance_migration.py:570-573`：`profile = window_profiles.get(t.key)`，若该 shape 无基线或 `profile[2] < 2`（少于两次无传输观测）则 `profile=None`、`remaining=0`，预算为零，连 probe 都不会发起。key 由 `(moe_layer_idx, migration_shapes_across_ranks, tokens_across_ranks)` 组成，含每 rank 精确 token 数。
- 本轮配置每子集仅 4 条不同长度未截短样本、groups2、warmups1、repeats1，每次 token 组合都不同，无法为同一 key 累积 ≥2 次基线；加上运行期外部进程污染使 attention 时长剧烈波动（prefill 中位 468–3372ms），更难建立可靠基线。历史 32K 合成之所以能 3 次真实 swap，是因为长度完全相同、warmups4/repeats3 重复同 shape。
- 结论：跨过硬门槛只是第一层；要触发迁移还需**重复同 shape 以建立成本基线**，再由 probe 实测并发成本，最后才由预算决定是否 swap。未截短真实样本的 shape 高度离散，正是成本模型保守拒迁的场景，不是实现 bug。当前 `lb1AH9` 仍在空闲窗口续跑，结果未齐不判净收益。

### 未截短长样本最终结果（2026-12-10）

- `all21_raw` 全量完成：41/42 次运行成功，20 个子集 off/migrate 配对，**输出差分全部精确一致（0 mismatch）**；总 **0 swap、0 probe**。`vcsum_migrate` 是唯一失败：重选到 GPU0/7 后 8.3 秒有外部进程进入 GPU0 导致 CUDA OOM，保留 11 个外部进程快照，未改显存预算或停止他人。
- **2806 条迁移诊断记录的 `window_ms` 全为 0.0**，证实前面的第二层预算关闭：输入跨过 16384 硬门槛（如 `2wikimqa` `[17050,16443]`、`lcc` `[22823,18028]`），但 `window_profiles` 需要同 key ≥2 次基线观测才给预算；未截短真实样本 shape 高度离散，永远无法建立基线。这是保守拒迁，不是迁移收益。
- 12 个子集标记外部进程污染；多轮耗时剧烈波动（prefill 143–5232ms、decode 出现 2560–2759ms 异常值），因此 off/migrate 的耗时差完全不可用于性能归因。汇总与每子集明细在 `all21_raw/analysis.json`。
- 资源约束执行：全程仅启动前确认空闲的双卡，卡被占用则等待；脚本增加 300s 卡对死锁后重选空闲双卡（仍逐次确认空闲），未借用忙卡、未停止外部进程、未突破四卡上限。

### 同 shape 重复能否建立基线的验证（2026-12-10，进行中）

- 结论指出未截短真实样本因 shape 离散无法累积 `window_profiles` 基线（`:852-868` 需同 key ≥2 次无传输观测；key 含 `tokens_across_ranks`，`:285-290`）。据此构造 `freebalance_repeat_shape.jsonl`：**一条未截短的 17050-token 2wikimqa 真实文本复制 20 份**，不截断、不改源码、不放宽门槛/预算。
- 参数 groups8 / warmups4 / repeats3 / chunk32768 / DP2 / memory0.80 / symm_mem，让同一 shape 多次出现以建立基线，再观察是否发起 probe 或 swap。托管 `sV20ED`，仅空闲双卡启动并监测外部进程；结果未出前不判断。
- 该实验只回答"基线能否建立、成本模型是否放行"，不回答服务净收益；即使触发 swap 也需另证可复现净收益。

### 同 shape 重复验证结果（2026-12-12）

- 修正了实验脚本的空闲判定：此前误要求"无 compute 进程且显存≤256MiB"，比用户规则（**util=0 即空闲，常驻进程占显存可接受，据此设定 gpu_util 避免 OOM**）更严格，导致等待 30 分钟超时。改为 util=0 即空闲、按常驻显存升序选卡、排除常驻过高使 gpu_util<0.70 的卡，启动时记录 PID 基线只把新进入进程算污染。
- 同 shape 实验在 GPU6/4（常驻 1227/8890 MiB、util=0）、gpu_util 0.80 下两模式完成，无外部进程干扰、输出精确一致（24 records + 32 warmups）。一条未截短的 17050-token 真实文本复制 20 份，groups8/warmups4/repeats3。
- **基线确实建立**：`window_ms≈5.05–5.09ms`，`concurrent_probe_pair` 触发 2 次，实测并发传输 2.236/2.128ms、attention 争用仅 0.0053/0.0129ms，`concurrent_cost_floor_ms=2.902ms`。`concurrent_profiles` 与 `writeback_profiles` 已导出。
- 但 **仍 0 swap**：窗口 5.06ms 扣除预测/协调开销、exchange cost 与 20%（至少 0.2ms）裕度后 `budget_ms` 仅 1.434ms；probe 成本下限 2.902ms 超出，`should_skip`（`:306-312`）判定所有 pair 超预算，后续 2590 条记录走 `calibrated_window_or_concurrent_cost_exhausted` 回退。
- 结论：真实 17050-token 文本下**窗口太短**（约 5ms），传输下限约 2.9ms 已吃掉预算；这是成本模型按实测正确拒迁，不是基线或门槛 bug。off/migrate prefill 482.38/482.21ms、decode 380.03/386.67ms，0 swap 时差值不可归因收益。要触发 swap 需要更长 attention 窗口（更长输入）或更低传输成本，不能靠放宽预算。

### 5. 尚未完成与后续顺序

1. **最新双卡同配置形状矩阵、服务复测与已有回归已执行。** 仍需对baseline控制协议的冷/暖耗时、无交换情况下的性能波动做可归因profiling与随机化对照；不能把本轮零交换差值作为性能达标。
2. 23K/32K未见形状和batch/chunk回退正确性已有本轮证据；多链路/后续 contention 对经验下限的可靠性仍未证明，需要真实probe及真实swap样本，不用零预算回退替代。
3. 继续优化预测/控制/归约成本并寻找有真实交换的可复现净收益；当前条件仍未通过，保持默认off，不触发远程提交。
4. **EP8目标部署验收仍阻塞**：用户确认空闲卡、会话最多四卡，不能越限、擅自改目标或用EP4/模拟替代。
5. 全计划验收不等于所有主要模块已实现；所有尚未通过的性能、一般化并发模型与目标部署条件继续保留。

### 6. 证据位置与交付状态

数据根目录：`/data/workspace/chenpengfei/datasets/LongBench-v1/`。

| 证据 | 文件 |
|---|---|
| 完整双卡 GPU 矩阵与输出差分 | `freebalance_final_gpu_analysis.json` 及原始 `freebalance_matrix_*` / `freebalance_batchchunk_*` / `freebalance_long64_*` JSON |
| 真实模型固定交换差分 | `freebalance_correct_model.json` |
| 固定迁移边界 / 历史全量回归 | `freebalance_fixed_boundary_final.log` / `freebalance_matrix_regression.log` |
| 最新并发探测、warmup 与成本样本 | `freebalance_concurrent64k_verified.json` / `.log` |
| 最新真实入口回归 | `freebalance_concurrent_regression.log` |
| 服务原始结果与汇总 | `serving-final-fTyFbo/`，汇总 `freebalance_serving_analysis_final.json` |
| OEWF 六模式原始结果 | `oewf_runtime_final_2gpu.json` |

代码和文档仍是本地未提交修改；本次核对 HEAD 为 `8ca7663266`。此前条件发布的性能门槛未满足，没有据此 commit / push / PR。**当前状态是“主要模块已实现、受限正确性通过、成本模型继续验收、性能未达标、EP8 阻塞”，不是“全部计划完成”。**

---

## 目标与依据

- 论文：<https://arxiv.org/abs/2608.14205>，FreeBalance。
- 代码核对基线：`8ca7663266`；后续执行各 step 前重新核对接口和工作区状态。
- 目标：在目标 MoE 层 attention 前预测当前 batch 的专家需求，通过预算内的专家交换降低 EP rank 偏斜，并尽量隐藏迁移开销。
- 预测只影响物理专家放置；正式 router、逻辑专家选择和聚合权重保持原有计算路径。
- 主要模块已实现；双卡/四卡固定迁移与历史性能矩阵已有证据。当前修订版已完成双卡同配置五场景矩阵与真实服务复测；本轮没有实际交换，净收益与并发模型一般化仍未通过。Step 8 的 EP8 和净收益仍未通过；最新总览见本文首页“进度摘要（2026-12-09 核对）”。
- 论文的 13.1% 平均 prefill 改善不是当前 vLLM 异步 EPLB 的对照结果，不作为预期收益或验收阈值。

## 首版范围

- 模型：Qwen3-30B-A3B-Instruct-2507 对应的 Qwen3-MoE 路径。
- 硬件/并行：单机 CUDA/NVLink，TP=1、PP=1，目标 EP=8；小规模 EP 用于正确性测试。
- 权重：先验证 BF16、无专家量化、无 LoRA、无冗余专家的纯 swap。
- 调度：只在经全局协调的纯 prefill forward 上执行；decode 和混合 prefill/decode forward 不启动 FreeBalance。
- 执行：eager，无 DBO、无 speculative decoding、无 elastic EP；CUDA Graph 后续单独适配。
- FreeBalance 与现有周期 EPLB 先作为互斥运行模式，避免两个迁移器同时修改同一层。
- 功能默认关闭；关闭时不增加预测、collective、迁移或显存缓冲开销。
- 首版不增加 C++/CUDA kernel；若性能数据证明需要，再单独设计优化。
- 支持配置须明确校验并写入渲染文档，不静默承诺尚未验证的组合。

## 全程必须保持的约束

1. 提前调用的是目标层 router，而不是上一层 router；不训练新预测器。
2. 完整残差流不是进入层时单独的 hidden_states 或 residual；处理 fused residual-add 的真实语义。
3. 提前预测不执行真实 dispatch，不更新正式 EPLB 负载，不触发正式路由捕获的副作用。
4. 预测输入的跨流读取必须防止后续原地 residual 更新覆盖，使用有界快照或明确的读取完成依赖。
5. 每个 rank 的专家槽位数不变，逻辑专家覆盖不丢失；首版不复制专家。
6. 所有 rank 对层、批次、旧映射版本、计划及提交状态达成一致。
7. 空闲 rank 参与必要协调；不得按本地 token 数擅自跳过 collective。
8. 权重先进入暂存区，发送和旧使用结束后再覆盖真实槽位；真实 router 映射和 dispatch 前完成全组一致提交。
9. 已启动迁移超预算时安全等待并记录尾部；不能某些 rank 切换新映射、另一些使用旧映射。
10. 单个超级热点专家不能靠交换拆分负载；这是纯 swap 的能力边界。

## Step 总览

| Step | 独立交付物 | 依赖 | 状态 |
| --- | --- | --- | --- |
| 1 | 配置、支持矩阵与运行时数据契约 | 无 | 已完成 |
| 2 | 无副作用的残差 pre-routing 预测 | 1 | 已完成 |
| 3 | 全局专家统计与 rank 一致性协议 | 1；联调需要 2 | 已完成 |
| 4 | 确定性的预算内专家 swap planner | 1；可用固定输入独立验收 | 已完成 |
| 5 | attention 窗口及通信成本标定 | 1；可独立于 2–4 实现 | 已加入实测并发成本下限；更多形状与性能待验收 |
| 6 | 单层安全迁移与权重/映射提交 | 1、3；可用固定计划独立验收 | 双卡/四卡固定计划与真实模型验收通过 |
| 7 | Qwen3-MoE 层内重叠调度与端到端联调 | 2、3、4、5、6 | 旧版实际重叠已测；新成本版探测和入口回归通过，性能待补 |
| 8 | correctness/model eval 与净收益基准 | 7 | 双卡矩阵已执行；EP8 未验收，净收益未通过 |

独立指接口清晰、交付可单独审查、测试可单独验收，不代表全部没有先后依赖。
可以独立推进的工作包括预测器、固定输入 planner 和离线标定；本计划不自动授权启动子代理。

## Step 1 — 配置、支持矩阵与数据契约

**目的**：明确功能边界与各模块 I/O，不提前接入迁移。

**实现内容**：

- 阅读现有 EPLBConfig、EPLBController 和模型注册流程，确定 FreeBalance 在现有配置中的最小表达方式。
- 区分观察模式与实际迁移模式；观察模式只预测和记录，不改变放置。
- 定义最小数据契约：本层预测计数、当前映射及版本、预算、swap 计划、迁移完成结果。
- 明确逻辑 layer index 与 MoE layer index 的对应关系，避免稀疏 MoE 层编号错位。
- 校验首版不支持的配置组合；FreeBalance 与周期 EPLB 的互斥必须由配置/控制器保证。
- 所有可见配置随实现同步更新 docs/serving/expert_parallel_deployment.md。
- 只实现后续步骤需要的字段；不设计通用插件框架或尚未使用的扩展点。

**主要入口**：

- vllm/config/parallel.py:171
- vllm/v1/worker/gpu/eplb_utils.py
- vllm/distributed/eplb/policy/abstract.py:11

**验收**：

- 默认关闭的原有 EPLB 行为不变。
- 使用真实配置对象验证支持/拒绝矩阵。
- 固定形状的小样例可以表达一次完整的预测→计划→提交数据流，但不执行模型或通信。

## Step 2 — 无副作用的残差 pre-routing 预测

**目的**：先证明提前预测信号有效，不做实际迁移。

**实现内容**：

- 在 Qwen3MoeDecoderLayer 的 input_layernorm 残差相加后、attention 前取得完整残差表示。
- 使用当前层 gate 的参数和精度路径计算提前 logits，复用对应 top-k 语义，统计逻辑专家计数。
- 增加最小的无副作用逻辑路由入口；不能直接复用会映射物理 ID、记录负载的完整 router 调用。
- 预测输入使用受保护快照或显式流依赖，处理残差原地更新。
- 预测计数只覆盖真实 token，排除 padding；为后续全局统计提供本地 token 所有权信息。
- 观察模式记录预测计数与正式逻辑路由计数，输出计数误差、top-k overlap 和额外 GPU 开销。

**主要入口**：

- vllm/model_executor/models/qwen3_moe.py:403
- vllm/model_executor/models/qwen3_moe.py:176
- vllm/model_executor/layers/fused_moe/router/base_router.py:191
- vllm/model_executor/layers/fused_moe/router/base_router.py:223
- vllm/model_executor/layers/layernorm.py:79

**验收**：

- 输入相同 logits 时，无副作用逻辑路由结果与正式路由映射前结果一致。
- 开启观察模式不改变真实逻辑路由、负载统计或模型输出。
- event 控制的竞争测试证明预测读取不被后续原地写覆盖，不使用固定 sleep。
- 报告实际预测成本和负载预测误差；不以 hidden cosine 高作为唯一有效性证据。

## Step 3 — 全局统计与 rank 一致性协议

**目的**：为每个层级计划提供同一份全局需求和运行上下文。

**实现内容**：

- 根据实际 token 分布汇总 E 维整数计数，首版 TP=1 不引入重复计数。
- 排除 padding/dummy token，并让空闲 rank 正确贡献零计数、参与必要 collective。
- 全组协调是否允许本 forward 执行 FreeBalance，混合或不符合条件时一致禁用。
- 规范层/批次/映射版本和通信顺序，防止 collectives 交错或跨批次结果误用。
- 标定预算共享并采用一致的保守预算，不能每个 rank 根据本地测量独立作出不同计划。
- 明确缓冲生命周期，统计不能被下一批次覆盖；不强制把全部 hidden states 传回 CPU。

**主要入口**：

- vllm/distributed/eplb/eplb_state.py:626
- vllm/distributed/parallel_state.py
- vllm/v1/worker/gpu/eplb_utils.py

**验收**：

- 已知本地计数分布汇总后，各 rank 获得相同且正确的全局计数。
- 包含零 token rank、非等长批次和 padding 的分布式测试不挂起、不重复计数。
- 所有 rank 获得相同的启用决定、上下文与预算。

## Step 4 — 确定性的预算内 swap planner

**目的**：把放置决策做成可用固定输入独立验证的算法。

**输入/输出**：

- 输入：预测逻辑专家计数、旧放置、各 rank/链路预算、专家大小及通信成本。
- 输出：不冲突的成对 swap、新放置、预测收益和预计通信开销。

**实现内容**：

- 按旧放置聚合 rank 负载，优先枚举过载与欠载 rank 上的专家对。
- 使用论文目标 Φ(L)=max(L)+γ·Σ(Lr−mean(L))²，或显式记录经验证的简化目标；目标及参数需固定且可复现。
- 仅接受收益为正、预算可容纳且专家未被重复选中的 swap。
- 接受后更新负载，重新评估后续候选的收益，避免使用失效的初始收益排序。
- 使用确定性 tie-break，并限制每个 rank/链路累计成本，不只限制全局总和。
- 均衡输入、零预算或无有益交换时返回空计划。
- 首版可使用 CPU planner；测量计数 D2H 和规划成本后再决定是否值得 GPU 化。

**可复用入口**：

- vllm/distributed/eplb/policy/abstract.py:39
- vllm/distributed/eplb/migration_scheduler.py:20

**验收**：

- 纯算法测试覆盖均衡、偏斜、预算边界、多次交换和 tie-break。
- 槽位数、专家覆盖、确定性和预算约束全部满足。
- 用真实路由计数离线重放计划，报告实现收益；预测收益不能替代实际收益。
- 用已知专家权重字节数核对估计的传输量。

## Step 5 — attention 窗口与通信成本标定

**目的**：用当前 vLLM 执行形状估计可以隐藏多少迁移，而不是沿用论文固定数值。

**实现内容**：

- 用 CUDA events 测量实际 attention 类型、chunk token 数、上下文长度及并行配置下的可用窗口。
- 用实际 expert tensor 字节数和 rank 链路测量 launch/protocol 开销及有效带宽。
- 基础成本：C(s)=α(a,b)+(S(ea)+S(eb))/β(a,b)。
- 保守预算扣除预测、全局汇总、规划、buffer 写回、映射提交及安全裕量。
- 同时测量 attention 与预测/迁移并发时的资源竞争，不能把两条 stream 当成免费的重叠。
- 按实际执行 chunk 标定，区分请求总长度与当前层处理的 token 数。
- 校准不写入请求 KV 状态或真实 EPLB 负载；跨 rank 共享一致的标定结果。
- 标定或 kernel 性能脚本放 benchmarks/，不在 tests/ 放一过性性能实验。

**验收**：

- 输出窗口、预测/规划成本、传输和提交成本的实测分解。
- 对零窗口和小 chunk 返回零预算。
- 对未参加标定的形状验证保守估计是否成立；不足时先限制支持形状，不伪造通用预算。
- 在并发测量中报告 attention 被拉长的时间及实际迁移尾部。

## Step 6 — 单层安全迁移与提交

**目的**：在不接入预测和模型层调度的情况下，用固定计划验证权重迁移正确性。

**实现内容**：

- 复用 transfer_layer 把新权重传到独立暂存区，保留旧权重/映射直到安全提交。
- 复用 move_from_buffer 和逐层映射提交能力，建立明确的传输完成→全组一致→权重写回→映射生效依赖。
- 提交前等待相关发送及旧权重使用结束；暂存 buffer 消费结束前不能被下一层复用。
- event 或受控协调协议确保所有 rank 使用同一版放置，不依赖 Python 标志代替 GPU 完成。
- 明确一个 in-flight 事务的 buffer 和状态生命周期，首版不引入多层并发迁移。
- 已启动传输超预算时等待完成并计时，不做未经协调的局部回退。
- 检查现有 migration batching 与 communicator 的生命周期，避免直接复用跨 forward worker 循环。

**可复用入口**：

- vllm/distributed/eplb/rebalance_execute.py:608
- vllm/distributed/eplb/rebalance_execute.py:503
- vllm/distributed/eplb/eplb_state.py:219
- vllm/distributed/eplb/async_worker.py:141

**验收**：

- 用可辨识的真实 expert tensors 验证交换后每个槽位权重与映射精确对应。
- 空计划、多个互不冲突交换、连续多轮迁移均保持专家覆盖与固定槽位数。
- 用 events 强制快慢 rank 和暂存消费时序，证明没有半提交、提前覆盖和 buffer 复用竞争。
- 通过真实 MoE 层验证迁移前后相同逻辑路由的输出符合既有数值要求。

## Step 7 — 层内重叠调度与端到端联调

**目的**：组装完整 FreeBalance 路径，先保证正确再测收益。

**执行时序**：

~~~text
主流：完整残差准备 → attention → 等待安全提交 → 正式 router / MoE
后台：受保护残差 → 预测 → 全局计数 → planner → 暂存传输 → 提交完成
~~~

**实现内容**：

- 在 Qwen3-MoE 层内触发预测和后台工作，attention 不等待完整计划生成。
- 在正式物理映射/dispatch 之前设置明确提交屏障。
- 路由不替换，预测错误只影响放置收益；空计划走原有 MoE 路径。
- 根据实际调度信息和 Step 3 协议禁用 decode/混合 forward；不能只凭本地序列长度判断。
- 兼容模型中的 dense 层，不把非 MoE 层当成迁移目标。
- 维护当前映射版本；没有迁移时不额外回传完整模型映射。
- 增加必要的阶段计时和计数，避免每层同步日志干扰正常推理。
- 更新支持范围、配置示例及限制的渲染文档。

**验收**：

- 使用 LLM 或 OpenAI serving 的真实入口和真实权重验证开启/关闭的行为。
- 纯 prefill 工作正常；decode 和混合 forward 不发起 FreeBalance 权重迁移。
- 多轮 batch、chunked prefill、空闲 rank 的行为符合支持矩阵，不挂起。
- 无预算或无收益时正确保留当前放置。
- timeline 证明预测/迁移确实与 attention 重叠，尾部和资源竞争可观测。

## Step 8 — 模型正确性与净收益验收

**目的**：判断是否值得保留该功能，并形成可复现的结果。

**对照组**：

1. 固定放置，关闭 EPLB/FreeBalance。
2. 当前仓库的异步 EPLB，明确窗口、周期和冗余专家数。
3. FreeBalance，纯 swap、无冗余专家。
4. 观察模式，用于分离预测开销和迁移带来的净收益。

双时间尺度 EPLB+FreeBalance 不属于首版；组合机制完成后才加入正式对照。

**实验矩阵**：

- 不同 prefill 长度、batch 和实际 chunk 大小。
- 同任务、step 间任务切换，以及单 batch 内混合任务；不只复用论文逐 step 单任务设置。
- 偏斜明显、近似均衡、小窗口三个场景。
- 至少验证目标 EP=8；小规模 EP 结果不能代替目标部署性能。

**必须报告**：

- 每层真实 max/mean rank 负载比，以及预测和实际计划收益。
- 预测、统计、规划、迁移、写回/提交、暴露尾部的 GPU/CPU 时间；明确哪些属于关键路径。
- prefill GPU 时间及累计时间、TTFT p50/p95 和服务吞吐。
- decode 的每步/累计 GPU 时间和 ITL；明确计时范围、排除 prefill，不用 wall/step 代替 decode GPU 时间。
- 暂存显存与 KV cache 容量变化。
- 真实路由、输出/logprobs 与模型评测结果；按 tests/AGENTS.md 控制批次不变性和合理数值比较。
- 固定初始放置、请求序列、预热、重复次数和缓存设置，避免各对照组继承上一组交换后的放置。

**通过条件**：

- 正确性、全组一致性及原有 EPLB 回归测试通过。
- 目标长 prefill 负载取得可复现的净改善，改善包含预测、提交和资源竞争成本。
- 相对当前异步 EPLB 的收益或劣势如实报告，不只比较较弱的固定放置基线。
- 小窗口/均衡场景能因预算或无收益关闭迁移；若出现明显退化，先调整或收窄支持范围。
- decode 不迁移，残留后台工作不造成未解释的 ITL 退化。
- 若无净收益，保留诊断数据并说明原因，不宣称论文加速已复现。

## 测试与交付约定

- 每个 step 可单独提交和审查，不要求拆成多个 PR；不自动执行 commit、push 或 PR 操作。
- 修改前读取相关源码、子目录规则及现有测试。按模块用途、I/O 契约、目标失败和最低有效测试层级先设计再写测试。
- 优先扩展现有套件：tests/distributed/test_eplb_algo.py、test_eplb_execute.py、test_eplb_events.py、test_eplb_migration_scheduler.py、test_eplb_fused_moe_layer.py，以及 tests/v1/worker/test_gpu_model_runner_v2_eplb.py。
- 套件路径已确认存在，但具体测试/fixture 须在实现前读取，不根据文件名臆测覆盖范围。
- public behavior 通过真实入口验证；只对必要的外部服务 mock，不伪造内部对象。
- Python 命令使用 .venv/bin/python；环境和依赖管理使用 uv，不使用系统 python3 或 bare pip。
- 每步运行对应最小测试和 changed-file lint；性能工作使用 benchmarks/ 和 vllm bench，模型评测参考 tests/evals/。
- 检查既有 CI 是否选择新增测试；需要改 CI/CD 时先完成可审查改动方案，再按授权规则确认，不擅自修改流水线。
- 用户可见配置与限制在同一功能提交中更新渲染文档；本计划不能代替用户文档。
- 每步完成后记录实际命令、结果、未覆盖项并更新本文件状态，不把未运行标为通过。

## 后续扩展，不阻塞首版

- CUDA Graph/torch.compile：固定地址 buffer、可捕获算子、图外规划与层内提交边界。
- DBO：多个 ubatch 对同层权重的并发使用与提交安全。
- 更多模型/量化：grouped top-k、router bias、量化 scales 与专家权重共同迁移。
- TP/序列并行：去重 token 统计、shard 布局及专家迁移语义。
- 跨节点：拓扑约束、链路竞争和更保守的预算。
- 双时间尺度 EPLB：共用迁移所有权、映射版本和副本分派负载模型；不能同时修改同层。
- decode：先证明真实窗口和净收益，不直接按层迁移整个专家。

只有 Step 8 数据支持且另行确定范围后才推进这些扩展，不把兼容性一次性塞入首版。

## 前两步实现验收（2026-11-24）

### 已交付

- EPLBConfig.freebalance_mode：默认 off；observe 仅诊断；migrate 明确拒绝。
- ParallelConfig/VllmConfig 校验周期 EPLB 互斥、单节点、TP/PP/PCP/DCP=1、无冗余专家、BF16 CUDA native Qwen3-MoE/eager，以及不支持的 LoRA/量化/投机/DBO/elastic/FT 组合。
- 观察模式允许单 rank；多 rank 仅支持本地 DP+EP 和 allgather_reducescatter。全组 prefill 协调与专家计数 collective 属于 Step 3，尚未实现。
- freebalance.py 提供预测、放置版本、预算、swap、计划、迁移结果的数据契约和本地观察器；契约不代表已实现迁移。
- BaseRouter.select_logical_experts 不映射物理 ID、不更新 EPLB 负载、不触发捕获/重放缓冲写入。
- Qwen3-MoE 在 fused residual-add 后、attention 前使用完整残差的受保护快照；真实逻辑路由生成后记录本地 token slice 的计数和 overlap。
- 通过 producer/consumer CUDA events 强制原残差先被覆盖再预测，验证 snapshot 不受原地更新影响；测试中使用真实 GateLinear 和真实 router。
- 启动门槛排除包括 KV sizing 在内的 warmup；观察只记录本地 pure-prefill，排除 dummy/decode/本地混合批次。
- GPU timing 覆盖 snapshot、stream handoff、gate、逻辑 top-k 和 histogram；不包含 attention、专家计算、比较/日志或迁移，不是服务净开销。
- 渲染部署文档和 benchmarks/benchmark_freebalance_prediction.py 已更新/新增。

### 正确性与回归

最终命令：

~~~bash
CUDA_VISIBLE_DEVICES=4 .venv/bin/python -m pytest \
  tests/distributed/test_eplb_extension_hooks.py \
  tests/distributed/test_eplb_algo.py \
  tests/distributed/test_eplb_migration_scheduler.py \
  -q --tb=short --show-capture=no
~~~

结果：92 passed、1 skipped。跳过项是已有算法套件的 XPU 设备兼容测试（本机是 CUDA）；新增 FreeBalance 测试没有失败。

- 覆盖真实配置拒绝矩阵、固定输入计划契约、路由无副作用、padding/token slice、受控跨流覆盖，以及真实小 Qwen3-MoE checkpoint 的 LLM 入口。
- 小模型包含 dense/MoE 混合层；验证 model layer index=3 对应 MoE layer index=0。
- observe/off 的生成 token 和 logprobs 精确一致；decode 和 warmup 不产生观察记录。
- 9 个变更 Python 文件的 ruff check 与 ruff format --check 均通过；git diff --check 通过。
- 最终加强了固定输入的完整预测→计划→提交契约和非恒等物理映射断言，并单独运行 `CUDA_VISIBLE_DEVICES=4 .venv/bin/python -m pytest tests/distributed/test_eplb_extension_hooks.py -k 'freebalance_planning_contract or freebalance_logical_routing' -q --tb=short --show-capture=no`：2 passed。
- 新测试扩展了已有 CI 选取的 test_eplb_extension_hooks.py；该任务的 source_file_dependencies 已覆盖变更的 EPLB 目录，无需修改 CI/CD。
- 初轮发现 warmup 被观察的问题，已通过启动门槛修复并回归；未通过放宽断言隐藏失败。

### 本地预训练模型测量

模型：本地 Qwen3-30B-A3B-Instruct-2507 BF16 checkpoint；单 H100 80GB、TP=EP=1、eager/Triton，无迁移。两个数学/编程合成提示分别为 256 和 1024 tokens，组成一个 1280-token prefill batch；一次 warmup 后重复两次，共 96 条层级记录。

~~~bash
CUDA_VISIBLE_DEVICES=4 .venv/bin/python \
  benchmarks/benchmark_freebalance_prediction.py \
  --model /data/hf_models/Qwen3-30B-A3B-Instruct-2507 \
  --mode observe --tokens 256 1024 --repeats 2 \
  --output-json /tmp/freebalance_observe.json

CUDA_VISIBLE_DEVICES=4 .venv/bin/python \
  benchmarks/benchmark_freebalance_prediction.py \
  --model /data/hf_models/Qwen3-30B-A3B-Instruct-2507 \
  --mode off --tokens 256 1024 --repeats 2 \
  --output-json /tmp/freebalance_off.json
~~~

实测结果：

| 指标 | 结果 |
| --- | --- |
| observe/off 输出 token 与 logprobs | 全部精确一致 |
| observe 层级记录 | 96；off 为 0 |
| 单层预测 GPU elapsed 平均 | 0.082597 ms |
| 单层预测 GPU elapsed p95 | 0.125840 ms |
| 96 次预测 GPU elapsed 累加 | 7.929312 ms；不是端到端额外耗时 |
| 归一化计数 L1 误差均值 | 0.772567 |
| top-k 命中率均值 | 57.6064% |

所有记录仅计入 1280 个真实 prefill tokens；真实模型两组 JSON 的 generations 字段经断言精确一致。原始记录在上述 /tmp JSON，可能随临时目录清理消失；可用基准脚本重新生成。

**结论与限制**：预测明显优于均匀独立选择的 top-8/128=6.25% 命中基线，但当前合成样例的 57.61% 低于论文的 74.19%–84.94%，计数误差也不可忽略。这验证了可观测预测信号和无损执行，不证明专家交换的实际收益；不能用它代替 Step 4 的真实负载重放或 Step 8 的服务性能实验。未做 EP=8、LongBench 或迁移性能测试。

### GPU 使用约束

- 每次启动 GPU 命令前检查 NVML 占用与 compute process，只有无进程、低显存、零利用率的卡才被选用。
- 早期测试使用空闲 GPU 2；它被其他任务占用后，不再用于后续测试。
- 后续回归和真实模型测量串行使用确认空闲的 GPU 4。
- 本次最多同时使用 1 张 GPU，未超过用户的 4 张上限，也未终止其他用户进程。

## LongBench v1 top-k hit 实验（2026-11-24）

已运行真实 LongBench v1 test 样本，不是 LongBench-v2，也不是重复扩展的合成提示。

- 官方 data.zip 经镜像获取，SHA-256 已验证；官方 dataset2prompt.json 模板共21个子集。
- Qasper、PassageRetrieval-EN、TriviaQA、LCC、RepoBench-P 各20条，分别用 seed=0 随机抽样后按原始索引排序，共100个不同样本。
- 输入采用官方 prompt 模板，模型 tokenizer 编码，add_special_tokens=False，不加 chat wrapper。
- 上限8192 tokens，过长时保留前4096和后4096 tokens；47/100条发生截断，未补齐短样本。
- 模型 Qwen3-30B-A3B-Instruct-2507 BF16，单H100 80GB（启动前确认空闲的GPU4），TP=EP=1、eager、Triton，batch=1，prefill后只生成1 token。
- 首个样本预热一次后丢弃预热记录；100条各测一次，不把重复执行当新样本。
- 总计601336个真实输入 tokens、4800条层级记录；逐样本断言完整覆盖48层，无padding/decode混入。
- top-k hit 仍为逐token预测/正式top-8集合交集的比例；下表按token加权并汇总全部48层，不是回答正确率。

| 子集 | 样本数 | 截断样本数 | Top-k hit | 归一化计数L1误差 |
| --- | --- | --- | --- | --- |
| Qasper | 20 | 1 | 71.0388% | 0.468421 |
| PassageRetrieval-EN | 20 | 20 | 74.2868% | 0.400677 |
| TriviaQA | 20 | 16 | 74.6507% | 0.387125 |
| LCC | 20 | 1 | 72.6104% | 0.438156 |
| RepoBench-P | 20 | 9 | 72.9316% | 0.432841 |
| 全体token加权 | 100 | 47 | 73.3784% | 0.419240 |

- 样本等权平均73.2104%；先对子集token加权、再对子集等权平均73.1036%。
- 平均单层预测GPU elapsed为0.971230ms，p95为1.617349ms，4800条累加4661.904768ms；它包含snapshot/stream handoff，不能当服务净开销或无重叠的额外延迟。
- 明显高于此前合成提示的57.6064%，但这只是5个子集的小规模诊断；不能宣称全LongBench结果或负载均衡加速。
- 本轮没有做专家迁移、EP=8、模型QA准确率或服务吞吐测量；batch=1、截断方式、无chat包装与论文可能不同，不能当严格论文复现。

复现命令：

~~~bash
CUDA_VISIBLE_DEVICES=<idle-gpu> .venv/bin/python \
  benchmarks/benchmark_freebalance_prediction.py \
  --model /data/hf_models/Qwen3-30B-A3B-Instruct-2507 --mode observe \
  --input-jsonl /data/workspace/chenpengfei/datasets/LongBench-v1/freebalance_prompts_8k.jsonl \
  --batch-size 1 --repeats 1 \
  --output-json /data/workspace/chenpengfei/datasets/LongBench-v1/freebalance_observe_8k.json
~~~

数据和结果目录：/data/workspace/chenpengfei/datasets/LongBench-v1/。

- freebalance_prompts_8k.jsonl：固定token输入、原始sample index/source ID、截断长度及prompt hash。
- freebalance_manifest_8k.json：数据/模板/输入hash、抽样和截断规则。
- freebalance_observe_8k.json：4800条逐样本逐层原始观测。
- freebalance_summary_8k.json：总体、子集和逐层汇总；已校验记录完整性和加权计算。

诊断脚本新增input-jsonl/batch-size支持，保留原合成输入路径；相关用法已写入渲染文档。实际GPU测试最多同时占用1张空闲卡，结束后已释放。

## Step 3 实现验收（2026-11-24）

### 实现与运行语义

- 新增 FreeBalanceContext/FreeBalanceWorkload/FreeBalanceCoordinator，包含批次ID、真实token分布、model/MoE layer编号、放置版本、全局专家计数与共享预算。
- 初始全局放置由真实模型的各rank专家map构建，不猜测placement strategy；校验所有rank层拓扑相同、每个逻辑专家恰好覆盖一次。
- 复用与EP同成员但独立的EPLB通信组，不启用周期EPLB；默认off不创建FreeBalance组、流或预测buffer。
- 固定宽度host headers验证phase/batch/layer/rank/token/placement上下文，错阶段、错层、过期batch或不同放置版本在device collective前全组报错。
- 各rank贡献本地E维int64计数，GPU SUM聚合预测及真实计数；global top-k hit按实际专家assignment数量加权，不能平均rank hit rate。
- 任一活跃rank为decode/混合批次或不ready时，全组一致禁用；全空batch也禁用。空闲serving rank贡献0 tokens/0 counts、跳过gate，但仍参与全部协议与统计collective。
- 修正真实token切片：legacy在路由前gather logits时取来源rank切片；modular路由后dispatch时直接使用本地IDs。真实双卡LLM复现了旧offset误用的断言失败，并在修复后通过。
- 所有统计collective在一个有序CUDA stream上执行，使用producer events保证输入读取，和MoE forward组隔离；结果包含完成event。
- 每batch的mapping/count snapshot独立，finish校验所有MoE层完成并等待统计event；后续batch不会覆盖旧结果。
- budget contract逐元素取各rank提案的MIN，拒绝shape不一致、负数和非有限值。生产观察路径当前传零预算；真实attention/链路标定仍属于Step 5，不能宣称已校准迁移预算。
- 日志保留local指标，新增batch/placement/global token、全局预测/真实assignment总数及global hit/error。
- 部署文档已更新。elapsed预测计时包含stream handoff/排队等待，不是隔离gate kernel或服务净开销。

### 最终验证

双卡协议与真实权重LLM入口：

~~~bash
CUDA_VISIBLE_DEVICES=5,6 timeout 180s .venv/bin/python -m pytest \
  tests/distributed/test_eplb_execute.py -k freebalance \
  -q --tb=short --show-capture=no
~~~

结果：2 passed。

- 协议测试覆盖真实DP+EP组、(3,0)/(2,5)/(0,4)真实token分布、dummy/tail padding、全组disable votes、不同rank预算取MIN、无效预算、映射版本不一致、过期batch以及phase错序。
- 验证SUM全局计数等于精确已知参考值，原本地计数未被all-reduce原地覆盖；跨batch保存的buffer保持独立。
- 真实LLM测试使用本地生成并加载的Qwen3-MoE checkpoint，TP=1、DP=EP=2、eager/Triton。
- (8,3)输入全组11 tokens/22 assignments；(8,0)全组8 tokens/16 assignments；(0,5)全组5 tokens/10 assignments。
- 三个场景的两rank batch/version/global counts/global hit/global error完全一致；空闲rank local tokens为0。每个场景只产生prefill记录，不产生warmup/decode记录。
- 新双卡测试针对首版CUDA支持矩阵限定平台，未通过跳过CUDA失败或放宽断言获取通过。

独立EPLB/单卡模型回归：

~~~bash
CUDA_VISIBLE_DEVICES=4 .venv/bin/python -m pytest \
  tests/distributed/test_eplb_extension_hooks.py \
  tests/distributed/test_eplb_algo.py \
  tests/distributed/test_eplb_migration_scheduler.py \
  -q --tb=short --show-capture=no
~~~

结果：94 passed、1 skipped（已有XPU兼容性测试）。包含观察off/on生成tokens/logprobs精确一致、全局assignment数、本地计数、layer与batch错误检测、受控跨流残差覆盖测试。

worker控制器回归：

~~~bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest \
  tests/v1/worker/test_gpu_model_runner_v2_eplb.py \
  -q --tb=short --show-capture=no
~~~

结果：5 passed。周期EPLB注册/异步worker行为保持不变。

静态验证：7个Step 3变更Python文件的ruff check/ruff format --check、git diff --check通过。新测试扩展既有CI选择的extension/execute套件，EPLB目录变更会触发这些任务；未修改CI/CD。

### 诊断过程与范围

- 首次双卡测试的两个调用参数错误已修正；真实LLM进一步发现modular token offset问题，保留失败堆栈后修复根因。未放宽比较阈值或取消idle rank场景。
- 一次将CUDA EPLB测试和worker测试合并运行遇到KV cache初始化内存错误（98 passed、1 failed、1 skipped）；单独打印启动日志的LLM测试通过（1 passed），随后按既有独立套件方式最终回归通过。未修改memory阈值、模型长度或增加rerun机制；该跨套件资源失败不能声称已完全归因。
- 将依赖CUDA event的EPLB测试误选到CUDA_VISIBLE_DEVICES为空的命令中出现预期设备不可用错误；最终CUDA套件使用空闲卡运行，真正CPU worker套件独立通过。
- 每次GPU启动前核对无compute process、低显存和零利用率；被占用的卡不复用，必要时由managed task等待并重新检查。
- 最终双卡与单卡回归曾同时运行，峰值3张GPU，未超过用户4张上限；未终止其他用户进程。失败测试仅清理本会话自己的managed task。
- 当前没有planner、专家迁移、EP=8或净性能收益验证。后续Step 4可直接消费全组一致的预测计数/放置/预算。

## CascadeEP OEWF 与 FreeBalance 驱动 OEWF 的对照（2026-11-24）

### 对照范围与原始算法

核对 CascadeEP 论文 https://arxiv.org/html/2609.33252 的 §3.3、Algorithm 1、Appendix C–E。原文及本次搜索未找到可用的 CascadeEP 专用源码；没有复现其异步执行引擎。

- 原始 OEWF 从第二个 MoE 层起，在 helper 完成本地 dispatch 后每层作一次 fetch 决策。
- donor 必须仍在 attention。完成时间模型为 `A_d + D_d + F(N_d)`，其中 `N_d` 用上一 MoE 层该 rank 收到的 expert-token 总数估计。
- 专家排序不是上一层专家排名：它使用当前 helper 已真实 dispatch 给 donor 专家的 assignment 数除以完整专家权重字节数。
- 权重进入临时 buffer，不是 FreeBalance 的原地 swap。fetch 不暂停 donor，不立即转移 token 所有权。
- 权重 ready 后，只认领固定 donor batch 中尚未提交 FFN 的 helper-originated assignments；保留成本模型、资源预留、版本校验和原子所有权提交。
- 论文独立消融：在 DeepSeek-V4-Flash / AgentX 配置中，OEWF 相对 Async+streamFFN 进一步降低平均 TTFT 7.8%、p95 TTFT 6.2%。这不是本地结果，更不是融合方案收益。

区分两种融合改动：

1. **只替换负载估计器**：保持 post-dispatch fetch 和真实 helper 专家排序，只将上一层 rank 负载换为当前层预测全局需求按真实 placement 汇总的 rank 负载。它可能改善 donor 选择，不扩大 fetch 窗口。
2. **提前预测并预取**：在当前层 attention 前预测，提前为预计能当 helper 的 rank 预留资源并预取权重。专家排序使用该 helper 自己的预测需求，不能用全局需求代替其可本地接管的工作。真实路由后重新校验，仍只提交未启动的真实 assignments。这改变了原始 helper 的触发时机，是新的投机预取策略，不能称为原算法的无改动复现。

设预测和协调完成时刻为 `t_pred`，原 helper dispatch 完成时刻为 `t_dispatch`，传输时间相同，则理论启动提前量为 `t_dispatch - t_pred`（若为正）。权重 ready 更早不代表必定可接管：必须同时满足真实输入 ready、donor batch 固定、FFN 尚未提交、helper invocation 可容纳，以及不增大当前联合计划完成时间。通信/attention/FFN 资源争用和预测失误可抵消收益。当前 Step 3 的阻塞式全组 headers 协议不能直接用于这个异步快路径。

### 实际数据与离线方法

使用与前次诊断完全相同的 Qwen3-30B-A3B-Instruct-2507 BF16、100 个 LongBench-v1 固定输入、601336 tokens、48 MoE 层。真实模型执行为单 H100、TP=DP=EP=1、eager/Triton，使用启动前空闲的 GPU5；本次本会话同时最多一张 GPU，没有干预其他进程。

基准脚本新增 `--workload-trace`，记录逐样本逐层 128 维真实计数、完整 residual 预测计数、纯上一层 MoE block 返回值预测计数。纯 block 输入取 decoder 入口 `hidden_states`，在 fused residual-add 之前读取；生产预测入口仍使用完整 residual，没有改变生产输入定义。

- 验证 4800 条唯一 trace、每个计数总和为 `tokens * 8`、输入完全相同；100 个生成 token 及 logprobs 与原 observe run 精确一致。
- 排除首 MoE 层，使用 4700 条记录。
- 按同一子集相邻样本离线重组为 50 个两分片组或 25 个四分片组；每组最短 prompt 作为 helper0。全局需求由各样本计数相加构造。
- 固定 linear / round_robin placement；上一层基线按同一 placement 汇总上一层真实计数，代表原 OEWF 的 rank 负载估计而非其专家排序。
- 候选负载最大 rank 命中仅比较 ranks 1..DP-1 的最大计数，**未包括 attention/dispatch 时间，不是真实 OEWF donor 决策准确率**。两分片只有一个候选，100% 无区分意义。
- 提前专家选择比较固定的真实负载最大 donor，按 helper 预测计数选专家；权重等大、预算以专家个数表示。参考是原 OEWF post-dispatch 阶段的真实 helper 路由计数排序。统计的是所选专家覆盖的真实 helper assignments，不是最终成功接管量，没有权重 ready 或 FFN launch trace。

### 离线 rank 负载 MAPE（越低越好）

`MAPE = mean(abs(predicted_rank_load - actual_rank_load) / actual_rank_load)`，按组/层/rank 平均。

| 离线分片数 / placement | 上一层计数 | FreeBalance 完整 residual | 纯 MoE block 返回 |
|---|---:|---:|---:|
| 2 / linear | 15.90% | 5.69% | 11.78% |
| 2 / round_robin | 15.33% | 6.23% | 11.72% |
| 4 / linear | 26.65% | 9.92% | 20.29% |
| 4 / round_robin | 29.01% | 9.48% | 20.21% |

四分片最大候选负载 rank 命中：linear 为 33.11% / 77.87% / 45.19%，round_robin 为 27.40% / 82.30% / 44.26%，列顺序同上。它只是计数决策代理指标。

单样本逐专家 normalized L1（排除首层）为：完整 residual 0.416123，纯 block 返回 0.954895。不能与论文的 rank MAPE 或 top-k hit 直接对比。

### 提前选 4 个专家：覆盖真实 helper 工作 / 原始 post-dispatch 排序参考

| 离线分片数 / placement | FreeBalance 完整 residual | 纯 MoE block 返回 |
|---|---:|---:|
| 2 / linear | 86.83% | 32.69% |
| 2 / round_robin | 86.42% | 34.76% |
| 4 / linear | 89.19% | 39.64% |
| 4 / round_robin | 90.35% | 41.15% |

原始真实路由排序在这个固定 donor、等权重、同预算计数指标下作为 100% 参考。完整 residual 预测能提前覆盖大部分高需求专家，但本指标不优于原始真实路由排序；其可能收益来自更早权重 ready 和/或更好的 donor 估计。纯 block 返回预测在此次数据上明显更差，不建议将其等同于论文 residual 输入。

### 文件、复现与验证

数据目录 `/data/workspace/chenpengfei/datasets/LongBench-v1/`：

- `freebalance_oewf_trace_8k_verified.json`：最终真实计数及输入/输出记录。
- `freebalance_oewf_trace_8k_verified.log`：最终 GPU 执行日志。
- `freebalance_oewf_comparison_8k_verified.json`：四组离线对照、预算 1/4/8/16 的选择统计及范围声明。
- 首轮 `freebalance_oewf_trace_8k.json` 的 trace 为空，不可使用；已通过逐层 decoder hook 修正。`support_torch_compile` 重写模型 `__call__`，模型级 forward hook 未触发；后续采集增加 warmup 非空检查和输入向量校验。中间 `validated` 文件不作为最终交付引用。

~~~bash
# 先检查目标卡无其他计算进程、显存和利用率空闲。
CUDA_VISIBLE_DEVICES=5 .venv/bin/python \
  benchmarks/benchmark_freebalance_prediction.py \
  --model /data/hf_models/Qwen3-30B-A3B-Instruct-2507 \
  --input-jsonl /data/workspace/chenpengfei/datasets/LongBench-v1/freebalance_prompts_8k.jsonl \
  --batch-size 1 --repeats 1 --workload-trace \
  --output-json /data/workspace/chenpengfei/datasets/LongBench-v1/freebalance_oewf_trace_8k_verified.json

CUDA_VISIBLE_DEVICES='' .venv/bin/python \
  benchmarks/benchmark_freebalance_prediction.py \
  --analyze-workload-trace /data/workspace/chenpengfei/datasets/LongBench-v1/freebalance_oewf_trace_8k_verified.json \
  --output-json /data/workspace/chenpengfei/datasets/LongBench-v1/freebalance_oewf_comparison_8k_verified.json
~~~

静态检查通过；分析器在 exact-current routing oracle 下 rank error=0、覆盖工作=100%，空 trace 被拒绝。新增 block 预测会改变 stream 排队，因此本次 trace 内 prediction elapsed 不用于性能推断。未实现 OEWF 权重预取、异步专家队列、工作接管或真实 DP2/4 性能；未得到两方案层延迟、TTFT、吞吐、有效迁移比例或净收益。

结论：优先试验完整 residual 驱动的 **预测预取 + 真实路由确认 + OEWF 安全接管**，保留原始 post-dispatch 路径作基线；只替换负载估计器作为独立消融。当前数据支持预测和选专家质量，不证明融合方案运行时更快，Step 4–8 状态不变。

## 预测辅助 OEWF 可运行原型与条件提交验收（2026-11-24）

### 实现与范围

已按融合方案实现真实执行原型，通过 native vLLM `LLM` 加载真实 Qwen3-MoE BF16 权重，在 eager prefill 中替换稀疏 MoE 执行模块。不是 trace 模拟，也不是公开 CascadeEP 引擎复现；没有新增 serving 启用参数。

- `vllm/distributed/eplb/oewf.py`：后台 coordinator、完整 residual 预测、独立 Gloo 控制组、ready-source NCCL dispatch、两个 primary compute streams 与 helper stream、实际权重临时副本、版本化 ownership 提交、一次真实路由补取。
- helper 在 weight-ready/input-ready 后才能认领固定 source/expert 单元中未提交的工作；donor 不等待预取，旧 placement 不改写。全组提交状态同步后 combine，保留共同层边界。
- 早取与补取共用临时 buffer，跨层安全复用；首层不 fetch。通信器在 timed forward 前预热，传输/返回使用 batch P2P。
- 保留 weighted BF16 route-major 输出；helper 返回接管输出到原始 owner，再执行 native top-k 归约与 BF16 combine，避免先分别舍入 partial sums 的输出漂移。
- `benchmarks/benchmark_oewf.py`：真实 GEMM/传输标定、90% 吞吐 launch threshold、逐模式 warmup、随机配对顺序、输出 token 与完整 top-5 logprobs 检查、复制字节/接管量/GPU intervals、独立多 token parity 验证。
- 六模式：native、async（无 fetch）、original（本地重建 post-dispatch 策略）、estimate（替换 donor 估计）、early（预测早取）、hybrid（早取+真实校正）。original 不是论文软件或其性能复现。
- 限制：单节点 CUDA BF16，TP=PP=1，DP=EP，全 sparse Qwen3，无共享专家/量化/冗余/LoRA/投机解码；非空 unchunked prefill。双卡已验收；四卡入口尚未验收。Decode 自动返回 native，close 恢复原始模块。

本节是融合方向的新实验实现，不表示原 FreeBalance 纯 swap 的 Step 4–8 已完成；生产 observe 与默认 off 路径不变。

### 真实模型性能实验

Qwen3-30B-A3B-Instruct-2507，2×H100，BF16，TP=1 / DP=EP=2，eager/Triton。4 组前次固定 LongBench-v1 真实输入：

| 组 | 子集 | 两 rank prompt tokens | 场景 |
|---|---|---:|---|
| 0 | Qasper | 2152 / 8192 | 不均衡 |
| 1 | LCC | 1575 / 8192 | 不均衡 |
| 2 | RepoBench-P | 3217 / 8192 | 不均衡 |
| 3 | PassageRetrieval-EN | 8192 / 8192 | 均衡对照 |

每组/模式 warmup 2 次、测量 5 次；共 120 个唯一配对 trials / 240 个 rank trials，每 rank 48 层，每次生成 1 token。

**计时是 prefill GPU envelope**：GPU event 跨离线首 token 调用，包含 host scheduling gaps、预测/协调/dispatch/FFN/权重复制/返回/sampling，不是隔离 kernel 忙碌时间；离线首 token latency 不是 serving p95 TTFT，未测 serving throughput。

| 模式 | GPU envelope median | 接管 assignments（20 trials 累计） | fetched bytes（20 trials 累计） |
|---|---:|---:|---:|
| native | 230.98 ms | 0 | 0 |
| async | 357.63 ms | 0 | 0 |
| original | 394.59 ms | 307145 | 29821501440 |
| estimate | 378.53 ms | 0 | 37748736 |
| early | 415.73 ms | 848580 | 15476981760 |
| hybrid | 430.37 ms | 848580 | 30953963520 |

hybrid 相对 native median 慢 **86.33%**，相对本地 original median 慢 **9.07%**；20 个 matched trials 和四组 median 对两个 baseline 都更慢。配对几何平均 speedup：native/hybrid=0.53967，original/hybrid=0.91681。

estimate 相对本地 original median 约快 4.07%，但相对 native 仍慢；这是估计器消融，不是完整融合的净收益，不能当作超过论文 claim 的证据。

hybrid 接管全局 91975680 assignments 中的 848580（约 0.92%），传输了约 28.83 GiB 权重。每个匹配 trial 的 early/hybrid 接管量相同，而 hybrid 复制量更高：此次补取没有带来额外已认领工作。Gloo 控制、张量复制、dense route 返回和 GEMM 碎片化均有成本；未做足以精确分摊所有额外耗时的 profiling。

### 正确性、模型评测与回归

- 120 trials 的 greedy tokens 与完整 top-5 logprobs 和 native 一致，max error=0.0；逐层 global assignments 总数精确检查。
- 独立 8 个真实 prompt、每输入 16 token 的 native/hybrid 差分：所有 token IDs 与每步完整 top-5 logprobs 精确一致，max error=0.0。这是输出保持性模型评测，不是 LongBench QA 分数。
- ownership 单测覆盖 donor-first/helper-first、过期版本、重复提交和源 placement 不变：3 passed。
- 真实双卡 LLM 回归验证 prefill 正确与后续 native decode：1 passed。
- extension/algo/migration_scheduler 回归：97 passed，1 既有 XPU skip（包含新单测）；worker 控制器回归：5 passed。
- Ruff check、Ruff format --check、git diff --check 通过。运行时位于既有 CI source dependency 的 EPLB 目录，扩展已选取测试；未改 CI/CD。
- 每次启动前检查空闲；本会话峰值 4 卡，最终性能和 parity 使用空闲 GPU4/6。未终止其他用户进程。

### 失败过程与修复

1. 最初非批量 P2P / timed dispatch 懒初始化 NCCL 时出现 CUDA calloc/NCCL 错误，部分对端等待。保留日志并只停止本会话失败任务；预热通信器并改 batch P2P 后最终完整运行通过。失败运行不参加性能统计。
2. 最初分别归约 helper/donor 并以 FP32 跨 owner 相加，真实 Qwen3 logprobs 偏差 0.372623，超过预先固定的 0.05 检查。未放宽阈值；改为返回 weighted route rows、保持原 owner BF16 归约后，真实差分变为 0.0。
3. 小模型输出一致不能替代真实模型的数值或性能验收；真实 8K 测试发现并修复以上问题。

### 产物、复现与远程门槛

数据目录 `/data/workspace/chenpengfei/datasets/LongBench-v1/`：

- `oewf_pairs_8k.jsonl` / `oewf_pairs_manifest.json`：8 个真实 token 输入及分组 metadata。
- `oewf_runtime_final_2gpu.json` / `.log`：最终 120 次原始记录与日志。
- `oewf_runtime_analysis.json`：独立完整性检查、逐组/配对统计、input/result SHA256 和发布 gate。
- `oewf_model_parity_16tokens.json` / `.log`：独立 16-token 模型差分。
- `smoke` 及首次 `oewf_runtime_2gpu.log` 为中间诊断，不作为最终性能交付。

~~~bash
# 启动前重新检查 GPU4/6 空闲，固定编号不代表空闲保证。
CUDA_VISIBLE_DEVICES=4,6 .venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 benchmarks/benchmark_oewf.py \
  --model /data/hf_models/Qwen3-30B-A3B-Instruct-2507 \
  --input-jsonl /data/workspace/chenpengfei/datasets/LongBench-v1/oewf_pairs_8k.jsonl \
  --groups 4 --repeats 5 --warmups 2 \
  --output-json /data/workspace/chenpengfei/datasets/LongBench-v1/oewf_runtime_final_2gpu.json

# 独立 parity run，不把多 token generation 当成 prefill 性能。
CUDA_VISIBLE_DEVICES=4,6 .venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 benchmarks/benchmark_oewf.py \
  --model /data/hf_models/Qwen3-30B-A3B-Instruct-2507 \
  --input-jsonl /data/workspace/chenpengfei/datasets/LongBench-v1/oewf_pairs_8k.jsonl \
  --groups 4 --repeats 1 --warmups 1 --modes native hybrid \
  --verify-decode-tokens 16 \
  --output-json /data/workspace/chenpengfei/datasets/LongBench-v1/oewf_model_parity_16tokens.json
~~~

**条件提交未触发：本版 hybrid 无净收益，不 commit/push/PR。** 论文整体引擎最大 p95 TTFT speedup=1.48×、最大 throughput speedup=1.17×；OEWF 独立增益是平均 TTFT 降低 7.8%、p95 降低 6.2%。本地 GPU intervals 与这些 serving 指标不直接可比，不通过混换 baseline、指标或模拟数据声称超过 claim。只有 upstream origin，保留全部既有工作区修改。

## 全计划后续实现与验收进展（2026-11-30）

- 用户已明确确认继续只用空闲 GPU、会话同时最多四卡；EP8 仍是原目标，保持未验收，未擅自改成 EP4。
- Step4 确定性纯swap planner 已实现：固定归一化方差目标、逐rank/双向link预算、槽位不重复参与、确定性tie-break；8项算法测试通过。
- Step5 实测完整 BF16 expert bytes、两点P2P传输与writeback成本；精确query/context/chunk形状标定、冷暖样本分离、20%且至少0.2ms安全裕量；小/零窗口统一跳过预测和逐层协议。
- Step6/7 已接入 native LLM migrate模式、后台统计与规划、暂存transfer_layer/move_from_buffer、全组版本提交和native专家映射。observe仍不迁移，decode/mixed禁用。
- 8K窗口中GPU计数collective及每层D2H形状读取开销曾使预算耗尽；后改成每batch精确形状缓存、CPU E-vector SUM，保留全局计数正确性。已校准零窗口快路径的decoder prefill median约161.89ms，off参考158.51ms；这个近似对比不能作为净收益证明。
- 小模型固定交换/逆交换通过后，真实Qwen3交换的logprobs仍出现最大1.625偏差：原因是BF16跨rank归约分组改变，而非逻辑router变更。没有放宽0.05检查；新增native TritonExperts子类保留weighted route rows、在原始归约组归约，额外activation collective计入执行成本。
- 修复后的真实Qwen3层0与层24固定交换/逆交换评测：每rank8个greedy tokens与完整top5 logprobs全部精确一致，max error=0.0。结果为freebalance_correct_model.json。最终双卡observe/migrate idle+chunked/mixed/固定swap测试：3 passed（freebalance_correct_tests2.log）。
- 早先单卡完整回归104 passed/1既有XPU skip；随后又补了支持矩阵及稳定归约代码，需要最终版本回归，不将旧回归冒充新版本全部覆盖。
- 已用真实OpenAI server完成off/observe/migrate/async-EPLB四模式，每模式3轮×24请求，全部成功。中位TTFT p50/p95与均值total-token吞吐：off244.82/363.20ms、17253.99tokens/s；observe294.26/569.40ms、13775.24；migrate243.61/353.65ms、15670.83；EPLB240.60/278.13ms、15921.86。
- 这些服务记录来自稳定归约代码加入之前，且首轮migrate有限warmup未覆盖全部精确形状、不同rank调度会出现不同混合批次。不能据小幅p95变化宣称净改善，更不能宣称超过CascadeEP。分析保存freebalance_serving_analysis.json。
- 首次服务与GPU长窗口脚本曾同时挑选同一空闲卡，出现本会话启动竞态和native OOM；该轮无结果，未纳入性能统计。后串行调度。custom bench缺pandas，按uv dry-run确认只新增依赖后安装pandas，未移除/降级现有依赖。
- 64K首次在gpu_memory_utilization=0.60因KV容量5.99GiB不足6.01GiB失败；随后off/migrate都用0.65复测，保留失败记录，未把调内存后的结果混入原配置对照。
- 尚在运行最终稳定归约版本23K真实长窗口以及四rank固定提交验收；此前四rankOEWF测试通过，纯swap四rank失败的根因正在最终新版本验证。
- Step8需继续明确不同batch/chunk/任务切换矩阵、计时范围、临时buffer/KV容量、实际负载改善与退化；EP8和可复现净收益均不能标为通过。未commit/push/PR。

## 最终实现与验收结论（2026-11-30）

### 当前完成与未通过项

- 配置/预测/全局协调、确定性swap planner、真实成本标定、安全暂存迁移、native权重映射提交和层内背景调度均已实现，默认off不改原路径。融合OEWF原型也已保留，但不能当作纯swap的实现替代。
- 双卡idle/重复批次/chunked/多请求mixed及native decode回退：3 passed。双卡+四卡固定空计划、过期计划拒绝、多swap、逆swap与真实权重逐槽验证：2 passed。四rankOEWF原型此前1 passed。
- 最终单卡extension/algo/migration_scheduler回归：105 passed，1既有XPU skip；CPU worker回归5 passed；planner独立8 passed。未新增rerun/xfail或放宽数值容差。
- 真实Qwen3层0与层24固定交换差分，两个真实输入每输入8token，与native token IDs和完整top5 logprobs精确一致，max error=0.0（freebalance_correct_model.json）。此前大模型max error1.625及四rank失败已通过保留原始BF16归约组修复，不以小模型成功代替大模型验证。
- Step8原目标EP8没有验证：用户明确选择继续最多四张GPU，不能用四卡结果代替八卡结果，亦未擅自修改原目标。目标净收益、EP8部署及所有形状的保守预算保证均不能标为通过。

### 最终版本双卡GPU矩阵

每模式独立进程从相同checkpoint placement启动；8K矩阵4组×3次，batch/chunk矩阵2组×3次，64K合成矩阵1组×3次。GPU时间均为decoder-stack events，含层内预测/协议/规划/迁移/提交及host gaps；不含embedding、LM head、sampling、初始batch资格协议与最终报告。额外保存generation_gpu_envelope_ms覆盖完整生成调用。Decode逐步与累计单列且排除padding/dummy。不同模式串行，未随机化硬件顺序；不得把小幅差值视为统计显著收益。

| 场景/模式 | Prefill decoder GPU median | 7步decode累计GPU median | 完整8token生成GPU envelope median |
|---|---:|---:|---:|
| 8K off | 158.46 ms | 373.36 ms | 624.55 ms |
| 8K observe | 162.90 ms | 428.77 ms | 688.47 ms |
| 8K migrate | 158.61 ms | 389.92 ms | 642.67 ms |
| 8K async EPLB | 159.22 ms | 414.48 ms | 688.98 ms |
| batch2/chunk1024 off | 862.36 ms | 434.50 ms | 1402.44 ms |
| batch2/chunk1024 migrate | 903.92 ms | 451.91 ms | 1492.58 ms |
| 合成64K off | 3918.57 ms | 366.91 ms | 4365.39 ms |
| 合成64K migrate | 3938.43 ms | 378.93 ms | 4406.59 ms |

8K与batch/chunk迁移因已校准窗口不足跳过，未发生交换，不作为真实swap加速证明。64K实际进行了11对swap（跨rank统计只计一次），传输207618048bytes。实例窗口55.89ms，传输GPU区间6.25→58.29ms，证明与attention重叠；传输自身52.04ms、最大暴露GPU尾部0.97ms。预测rank成本约8.60ms显著小于实际并发传输52.04ms，说明隔离链路标定不能保证并发成本；已启动事务安全等待，下一轮以观测尾部收窄/关闭窗口，未局部回退。

64K同一实例实际max/mean rank load从1.11563降到1.10423，模型输出仍精确一致；但是整体prefill与生成envelope均更慢，不能用负载改善替代净收益。无迁移情况下decode差值仍存在，额外activation归约在placement变化后会影响decode成本；未做CUPTI级分摊，不把所有差值归因为单一因素。

全部off/observe/migrate最终GPU矩阵的每个输入、8个greedy tokens及完整top5 logprobs差分max error=0.0。既有async EPLB comparator可改变BF16归约分组，出现不同tokens/max error1.75；此差异如实保留，未修改既有EPLB逻辑以迎合基准。

### 最终真实OpenAI服务复测

最终目录serving-final-fTyFbo，四模式各3轮×24请求=288请求，全部24/24成功，0失败。8个真实LongBench文本由custom dataset重复采样；并发2、max_num_seqs1/rank、输出8tokens、无prefix cache。每模式新server，按空闲资源选卡，结果为各轮百分位的中位数/吞吐算术均值，非EP8或论文环境复现。有限warmup和真实调度shape变化会触发冷标定，全部成本留在结果内。

| 模式 | TTFT p50 | TTFT p95 | ITL p95 | 请求吞吐 | 总token吞吐 |
|---|---:|---:|---:|---:|---:|
| off | 229.30 ms | 267.27 ms | 65.78 ms | 3.246 req/s | 18036.88 token/s |
| observe | 245.10 ms | 284.23 ms | 67.60 ms | 2.837 req/s | 15766.70 token/s |
| migrate | 486.57 ms | 885.71 ms | 68.60 ms | 2.099 req/s | 11665.49 token/s |
| async EPLB | 251.75 ms | 290.82 ms | 85.73 ms | 2.668 req/s | 14826.00 token/s |

完整migrate服务性能明显退化，净收益条件不成立。不从旧版本较好p95挑结果，不将serving p95与GPU envelope混换，不触发此前有条件的远程提交。未commit/push/PR。

### 数据与复现

- 最终GPU矩阵：freebalance_matrix_{off,observe,migrate,eplb}.json、freebalance_batchchunk_{off,migrate}.json、freebalance_long64_{off,migrate}.json；独立完整性/模型差分/显存分析freebalance_final_gpu_analysis.json。
- 实际交换差分：freebalance_correct_model.json；稳定归约23K真实样本评测：freebalance_correct23k.json。23K预算不足无交换、输出精确一致，不能用该结果替代64K真实交换重叠证据。
- 边界回归日志freebalance_fixed_boundary_final.log；最终单卡日志freebalance_matrix_regression.log。
- 最终服务数据与analysis：serving-final-fTyFbo/freebalance_serving_final_{mode}_{repeat}.json、freebalance_serving_analysis_final.json与runner.log。旧freebalance_serving_analysis.json为中间版本，不能冒充最终测量。
- planner真实计数回放freebalance_swap_planner_replay.json：50组×47层2350 records，0/1/5ms为显式预算扫参，不是可用attention实测窗口。1ms/5ms平均actual max/mean由1.10818降至1.06235/1.05084，但有521/538层变差，说明预测不保证实际收益。
- 暂存buffer双卡每rank603979776bytes（576MiB），最终8Kallocated显存peak off约33.25GB/migrate33.90GB；64Koff约40.77GB/migrate41.41GB、torch reserved约43.95GB/48.94GB。reserve并非全部常驻需求；实际KV容量见对应初始化日志。首次64K在0.60显存预算不足，off/migrate同改0.65后完成，对照条件明确。

~~~bash
# 每次重新检查空闲卡；最多同时四卡，勿与同会话其他GPU启动脚本并行抢卡。
CUDA_VISIBLE_DEVICES=<idle-a>,<idle-b> .venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 benchmarks/benchmark_freebalance_migration.py \
  --model <local-qwen3-moe-checkpoint> --mode migrate \
  --input-jsonl <prepared-token-prompts.jsonl> --groups 4 --chunk-tokens 8192 \
  --decode-tokens 8 --warmups 2 --repeats 3 --output-json <result.json>
# batch2/chunk1024：同脚本加 --batch-size 2 --groups 2 --chunk-tokens 1024。
# 合成64K：不传input-jsonl，加 --lengths 65536 65536 --groups 1 --chunk-tokens 65536 --gpu-memory-utilization 0.65。
.venv/bin/python benchmarks/benchmark_freebalance_serving.py \
  --model <local-qwen3-moe-checkpoint> --dataset-path <custom-text-prompts.jsonl> \
  --result-dir <existing-result-directory>
~~~

### 未完成/未通过的原计划验收

1. EP8目标实测与部署验收，受用户确认的四卡上限阻塞。
2. 可复现净prefill/服务改善，本地最终结果不满足；小窗口快速回退已减少原型开销但服务仍退化。
3. 更多目标EP8下的batch/chunk/任务切换、buffer/KV容量与预算保守性；已有双卡同子集/跨任务/混合batch、1K/8K/23K/64K不能覆盖全部目标形状。
4. 并发迁移成本的通用可靠模型，当前实际52ms与隔离估计8.6ms存在明显误差，仅有安全等待与关闭预算，不声称估计保证成立。

因此当前交付是计划全部主要模块的可运行实现及已执行的受限验收，不是整个原plan的所有通过条件均满足。未通过项保留开放状态，不将资源限制或负收益伪装成完成。

## Stop hook 后继续完善（2026-11-30，进行中）

- 保持用户确认最多四卡；不重复申请八卡、不模拟EP8验收。
- 根据真实小窗口退化，将自动迁移范围收窄为全组至少一个rank实际chunk>=16384 tokens；较小纯prefill在batch一致性投票后直接记录small_window_support_limit并回退，不预测、不标定、不交换。
- 已新增same-shape/per-link单swap并发暂存探测：先观察两次未传输attention窗口，再探测两次真实权重到暂存区，不写模型权重/映射。探测体积18874368bytes，作为独立成本记录，自动计划最多一次swap，不对未测大体积外推。
- 已验证64K探测传输52.1102/53.9952ms，attention额外开销0/0.6911ms，经验保守下限68.4579ms>可用窗口41.2302ms，后续3次全部拒绝交换。探测是实测成本，不算有效迁移收益；该下限只覆盖已测精确shape/link，不是通用保证。
- 实际新结果freebalance_concurrent64k_verified.json/.log，包含全部warmup_records和concurrent_profiles。单独配置memory utilization0.70，首次0.65出现1.03GiB可用KV不足6.01GiB，保留失败记录，不能混用不同内存预算比较。
- 新算法回归11 passed；真实入口idle/mixed与固定交换3 passed（freebalance_concurrent_regression.log）。
- 尚需同配置off/migrate对照、32K/23K holdout形状验证、服务复测及新版本回归；净收益仍未验收。新任务只推进这些可执行内容，不把前次全实现误认作整个plan已通过。