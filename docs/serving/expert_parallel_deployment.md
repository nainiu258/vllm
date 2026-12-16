# Expert Parallel Deployment

vLLM supports Expert Parallelism (EP), which allows experts in Mixture-of-Experts (MoE) models to be deployed on separate GPUs, increasing locality, efficiency, and throughput overall.

EP is typically coupled with Data Parallelism (DP). While DP can be used independently of EP, EP is more efficient when used in conjunction with DP. You can read more about data parallelism [here](data_parallel_deployment.md).

## Prerequisites

Before using EP, you need to install the necessary dependencies. We are actively working on making this easier in the future:

1. **Install DeepEP**: Set up host environment following vLLM's guide for EP kernels [here](../../tools/ep_kernels).
2. **Install DeepGEMM library**: Follow the [official instructions](https://github.com/deepseek-ai/DeepGEMM#installation).
3. **For disaggregated serving**: Install `gdrcopy` by running the [`install_gdrcopy.sh`](../../tools/install_gdrcopy.sh) script (e.g., `install_gdrcopy.sh "${GDRCOPY_OS_VERSION}" "12.8" "x64"`). You can find available OS versions [here](https://developer.download.nvidia.com/compute/redist/gdrcopy/CUDA%2012.8/).

!!! note "NCCL version (CUDA 13+)"
    The `deepep_v2` backend requires NCCL >= 2.30.4. PyTorch ships an older
    NCCL, so you must upgrade it before building or running DeepEP. See the
    [EP kernels guide](../../tools/ep_kernels) for instructions.

Builds using NCCL < 2.31 require the same NCCL version at runtime. Rebuild
DeepEP after changing that version.

### DeepEP GIN barrier patch diagnostics

`tools/ep_kernels/install_python_libraries.sh` automatically applies the GIN
barrier visibility patch to pinned DeepEP 2.1 (`a56d6156`). It reports when the patch
is already applied, warns when another DeepEP revision causes it to skip the
patch, and aborts the build if application fails. A skip warning means this
vendored fix was not applied; check that your chosen DeepEP revision contains
the equivalent ordering fixes. Use a fresh build workspace before retrying a
failed application.

### Backend Selection Guide

vLLM provides multiple communication backends for EP. Use `--all2all-backend` to select one:

| Backend | Use Case | Features | Best For |
| ------- | -------- | -------- | -------- |
| `auto` | Default | Picks `flashinfer_nvlink_one_sided` for EP without elastic EP, on any GB200/GB300/VR200 topology or on a single HGX B200/B300 node launched by vLLM (serving fits on that one node, any parallel layout), for BF16/FP16, ModelOpt NVFP4 or 128x128 block FP8 models without LoRA or a MoE-EP backend; `allgather_reducescatter` otherwise | Most deployments |
| `allgather_reducescatter` | General purpose | Standard all2all using allgather/reducescatter primitives | Works with any EP+DP configuration |
| `deepep_high_throughput` | Multi-node prefill | Grouped GEMM with continuous layout, optimized for prefill | Prefill-dominated workloads, high-throughput scenarios |
| `deepep_low_latency` | Multi-node decode | CUDA graph support, masked layout, optimized for decode | Decode-dominated workloads, low-latency scenarios |
| `flashinfer_nvlink_one_sided` | MNNVL systems, single-node NVSwitch | FlashInfer's one-sided A2A strategy over NVLink | High-throughput workloads |
| `passthrough` | Any | Internal, not accepted on the CLI: bound automatically for MoE backends that dispatch and combine themselves, so no all-to-all runs in the framework | `--moe-backend flashinfer_moe_ep_*` (FlashInfer MoE-EP megakernels) |
| `flashinfer_nvlink_two_sided` | MNNVL systems | FlashInfer's two-sided A2A strategy for multi-node NVLink | Systems with NVLink across nodes |
| `mori` | ROCm | MoRI EP: EPv2 (dispatch/combine over a CCO symmetric-memory window) where supported, otherwise EPv1 | AMD Instinct; see [MoRI EP](#mori-ep-rocm) |

## Single Node Deployment

### Configuration

Enable EP by setting the `--enable-expert-parallel` flag. The EP size is automatically calculated as:

```text
EP_SIZE = TP_SIZE × DP_SIZE
```

Where:

- `TP_SIZE`: Tensor parallel size
- `DP_SIZE`: Data parallel size
- `EP_SIZE`: Expert parallel size (computed automatically)

### Layer Behavior with EP Enabled

When EP is enabled, different layers in MoE models behave differently:

| Layer Type | Behavior | Parallelism Used |
| ---------- | -------- | ---------------- |
| **Expert (MoE) Layers** | Sharded across all EP ranks | Expert Parallel (EP) of size `TP × DP` |
| **Attention Layers** | Behavior depends on TP size | See below |

**Attention layer parallelism:**

- **When `TP = 1`**: Attention weights are **replicated** across all DP ranks (data parallelism)
- **When `TP > 1`**: Attention weights are **sharded** using tensor parallelism across TP ranks within each DP group

For example, with `TP=2, DP=4` (8 GPUs total):

- Expert layers form an EP group of size 8, with experts distributed across all GPUs
- Attention layers use TP=2 within each of the 4 DP groups

!!! note "Key Difference from Data Parallel Deployment"
    Without `--enable-expert-parallel`, MoE layers would use tensor parallelism (forming a TP group of size `TP × DP`), similar to dense models. With EP enabled, expert layers switch to expert parallelism, which can provide better efficiency and locality for MoE models.

### Example Command

The following command serves a `DeepSeek-V3-0324` model with 1-way tensor parallel, 8-way (attention) data parallel, and 8-way expert parallel. The attention weights are replicated across all GPUs, while the expert weights are split across GPUs. It will work on a H200 (or H20) node with 8 GPUs. For H100, you can try to serve a smaller model or refer to the multi-node deployment section.

```bash
# Single node EP deployment
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --tensor-parallel-size 1 \       # Tensor parallelism across 1 GPU
    --data-parallel-size 8 \         # Data parallelism across 8 processes
    --enable-expert-parallel         # Enable expert parallelism
```

### MoRI EP (ROCm)

`--all2all-backend mori` moves MoE tokens with MoRI. It runs MoRI EPv2 (`mori.ops.dispatch_combine_v2`, which reads and writes peer GPU memory directly through a MoRI CCO symmetric-memory window) where EPv2 is supported, and MoRI EPv1 otherwise.

```bash
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 \
VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0 \
vllm serve deepseek-ai/DeepSeek-V4-Pro \
    --tensor-parallel-size 1 \
    --data-parallel-size 8 \
    --enable-expert-parallel \
    --all2all-backend mori
```

`VLLM_MORI_EP_V2` selects the MoRI version:

| `VLLM_MORI_EP_V2` | Behavior |
| ----------------- | -------- |
| unset | EPv2, falling back to EPv1 with a warning when MoRI is older than 1.2.4, the GPU is not gfx950 or gfx1250, EP spans hosts (except on gfx1250, whose UALink team can span hosts), `MORI_ENABLE_SDMA=1`, `--moe-backend aiter_mega_moe`, the model is not BF16, or MoE activations use per-tensor FP8 |
| `1` | Always EPv2. The checks above only log a warning; startup fails if the EP ranks are not in one CCO-LSA team |
| `0` | EPv1 |

On EPv1, `mori` uses the IntraNode kernel within one node. Across nodes it uses InterNodeV1LL when the per-rank token budget (`--max-num-batched-tokens`) is at most `VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD` (default 256), and InterNodeV1 otherwise. `mori_high_throughput` and `mori_low_latency` always run EPv1 and pin the inter-node kernel to InterNodeV1 and InterNodeV1LL respectively.

Choosing a MoRI backend: use EPv2 wherever it applies, and EPv1 for deployments EPv2 does not support. EPv2 cuts its receive buffers to the rows a step can actually receive and lets AITER fused MoE write its output straight into the combine buffer, so it does less work per step than EPv1.

| Deployment | Backend |
| ---------- | ------- |
| EP within one node (or one gfx1250 UALink fabric), BF16 model, AITER fused MoE | `mori` (runs EPv2) |
| EP within one node, with experts that take activations quantized before dispatch (e.g. FP8 or INT8 Triton experts) | EPv2 rejects these experts at startup. Enable AITER fused MoE (`VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1`) so `mori` runs EPv2 with AITER experts; MoRI EPv1 (`VLLM_MORI_EP_V2=0`) also needs AITER fused MoE. To keep Triton experts without AITER, use a non-MoRI backend such as `allgather_reducescatter` |
| EP across nodes | `mori` (falls back to EPv1; picks InterNodeV1LL when the per-rank token budget is at most `VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD`, else InterNodeV1) |

Within one node, all EPv1 options run the same IntraNode kernel. To pin the inter-node kernel, set the threshold: `0` always picks InterNodeV1, and a value at least the per-rank token budget always picks InterNodeV1LL. `mori_high_throughput` and `mori_low_latency` do the same pinning but are deprecated and will be removed in a future release; use `mori` instead.

EPv2 limitations:

- All EP ranks must be in one MoRI CCO-LSA team, i.e. GPUs that can load and store each other's memory: one node, or one UALink fabric. Startup fails otherwise; there is no multi-node RDMA path yet.
- Activations are dispatched in BF16, so the model dtype must be BF16 and the experts must take unquantized inputs (AITER fused MoE, which quantizes after the all-to-all, or BF16 experts). Experts that expect activations quantized before dispatch, such as FP8 or INT8 Triton experts, are rejected at startup. Block FP8 and MXFP4 weights work; per-tensor FP8 activations (`--quantization fp8` without blocks, ModelOpt FP8) do not, since AITER cannot quantize the received rows per tensor.
- AITER shared-expert fusion is not supported: set `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0`.
- Install a MoRI build that ships `mori.ops.dispatch_combine_v2`. On NICs that limit a registered memory region to 2 GiB, the window registration fails once the dispatch arena outgrows that limit (DeepSeek-V4-Pro at EP8 already does at the default 16k batched tokens).
- Older MoRI builds leave a stale HIP error behind when the fabric-handle probe fails (e.g. on a single MI355X node), and the next PyTorch allocation raises `operation not supported`.

### FlashInfer MegaMoE on SM107

`--moe-backend flashinfer_moe_ep_cutedsl --enable-expert-parallel` runs FlashInfer's CuTeDSL MegaMoE on SM107 (compute capability 10.7, NVIDIA Rubin) GPUs for NVFP4 expert checkpoints. ModelOpt NVFP4 is the validated format; compressed-tensors NVFP4 checkpoints have not yet been tested on SM107. It is never selected automatically.

Requirements:

- The `nvshmem4py-cu13` package (`uv pip install nvshmem4py-cu13`).
- `CUTE_DSL_ARCH=sm_107a` exported before vLLM starts.
- `NVSHMEM_SYMMETRIC_SIZE`: `(2 * top_k + 1) * hidden_size * max_num_batched_tokens` bytes is enough; set it only if that exceeds NVSHMEM's default heap size.

Behavior:

- The checkpoint's activation input scales (the layer maximum over the EP group) set the activation and FC1-output quantization. A non-finite scale, or a layer whose scales are all zero, fails at load.
- For DeepSeek-V4 routing (DeepSeek-V4 and V4.1 checkpoints), vLLM sets `FLASHINFER_SM107_MEGA_CHECK_ROUTES=0` unless it is already set, because that router can return non-finite scores on valid routes and a failed check stops the worker. This disables all of FlashInfer's SM107 route checks in the process (non-finite scores, expert ids out of range, duplicate ids), so a router bug is not caught on the device. Export `FLASHINFER_SM107_MEGA_CHECK_ROUTES=1` to enable them. Other models keep FlashInfer's default.
- Not supported on SM107 with this backend: MXFP4 expert layers, including MXFP4 draft or MTP experts under speculative decoding; EPLB; and reloading weights (`reload_weights`). The `flashinfer_moe_ep_mega_deep_gemm` backend does not support SM107.

## Multi-Node Deployment

For multi-node deployment, use the DeepEP communication kernel with one of two modes (see [Backend Selection Guide](#backend-selection-guide) above).

### Deployment Steps

1. **Run one command per node** - Each node requires its own launch command
2. **Configure networking** - Ensure proper IP addresses and port configurations
3. **Set node roles** - First node handles requests, additional nodes run in headless mode

### Example: 2-Node Deployment

The following example deploys `DeepSeek-V3-0324` across 2 nodes using `deepep_low_latency` mode:

```bash
# Node 1 (Primary - handles incoming requests)
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --all2all-backend deepep_low_latency \
    --tensor-parallel-size 1 \               # TP size per node
    --enable-expert-parallel \               # Enable EP
    --data-parallel-size 16 \                # Total DP size across all nodes
    --data-parallel-size-local 8 \           # Local DP size on this node (8 GPUs per node)
    --data-parallel-address 192.168.1.100 \  # Replace with actual IP of Node 1
    --data-parallel-rpc-port 13345 \         # RPC communication port, can be any port as long as reachable by all nodes
    --api-server-count=8                     # Number of API servers for load handling (scaling this out to # local ranks is recommended)

# Node 2 (Secondary - headless mode, no API server)
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --all2all-backend deepep_low_latency \
    --tensor-parallel-size 1 \               # TP size per node
    --enable-expert-parallel \               # Enable EP
    --data-parallel-size 16 \                # Total DP size across all nodes
    --data-parallel-size-local 8 \           # Local DP size on this node
    --data-parallel-start-rank 8 \           # Starting rank offset for this node
    --data-parallel-address 192.168.1.100 \  # IP of primary node (Node 1)
    --data-parallel-rpc-port 13345 \         # Same RPC port as primary
    --headless                               # No API server, worker only
```

### Key Configuration Notes

- **Headless mode**: Secondary nodes run with `--headless` flag, meaning all client requests are handled by the primary node
- **Rank calculation**: `--data-parallel-start-rank` should equal the cumulative local DP size of previous nodes
- **Load scaling**: Adjust `--api-server-count` on the primary node to handle higher request loads

### Network Configuration

!!! important "InfiniBand Clusters"
    On InfiniBand networked clusters, set this environment variable to prevent initialization hangs:
    ```bash
    export GLOO_SOCKET_IFNAME=eth0
    ```
    This ensures torch distributed group discovery uses Ethernet instead of InfiniBand for initial setup.

## Expert Parallel Load Balancer (EPLB)

While MoE models are typically trained so that each expert receives a similar number of tokens, in practice the distribution of tokens across experts can be highly skewed. vLLM provides an Expert Parallel Load Balancer (EPLB) to redistribute expert mappings across EP ranks, evening the load across experts.

### Configuration

Enable EPLB with the `--enable-eplb` flag.

When enabled, vLLM collects load statistics with every forward pass and periodically rebalances expert distribution.

### FreeBalance pre-routing observation

`--eplb-config '{"freebalance_mode":"observe"}'` enables experimental
residual workload prediction without migrating or replicating experts. The
default is `"off"`; `"migrate"` enables the calibrated pure-swap path described
below. Neither mode can be combined with `--enable-eplb`.

Supported configuration: CUDA, BF16 Qwen3-MoE without quantization or LoRA,
`--enforce-eager`, TP=PP=PCP=DCP=1, and a modular MoE backend such as Triton.
DBO, speculative decoding, elastic EP, fault tolerance, simulated routing
and cross-node DP are not supported. Single-rank observation works without
EP. For multiple local DP ranks, enable EP and explicitly select
`--all2all-backend allgather_reducescatter`. FreeBalance uses an isolated EPLB
process group for global prediction statistics and host agreement; it does
not enable periodic EPLB or move expert weights.

On each local pure-prefill forward, the target layer gate runs on a protected
copy of its pre-attention residual stream in a separate CUDA stream. Dense
layers, padding and warmup are not observed. Every participating rank votes
on the batch: an active decode/mixed rank or an unready rank disables
observation for the whole group. A serving rank with no real tokens votes
as an empty participant, skips the gate, and contributes zero counts while
participating in all statistics collectives. All-empty batches are disabled.

Each `FreeBalance observation` log reports the model layer and MoE-layer
indices, local rank, real token count, normalized count error
(`sum(abs(predicted - actual)) / sum(actual)`), top-k hit rate (fraction of
actual assignments recovered by the prediction), and `prediction_gpu_ms`.
The GPU timer includes the residual copy, stream handoff, gate, logical
top-k and histogram; it excludes attention, expert execution, comparison
metrics, host reporting and any migration. The elapsed window includes
stream handoff and queued work on the shared statistics stream; it is not
an isolated gate-kernel timer. Actual counts come from the
normal router before physical mapping. The token slice follows the actual
MoE dispatch order: legacy pre-routing all-gather uses the originating
rank's slice; modular post-routing dispatch uses local IDs directly. Global
predicted/actual counts are int64 SUM reductions, so replicated all-gather
rows are not counted again.

Logs additionally report `batch_id`, `placement_version`, `global_tokens`,
`global_predicted_assignments`, `global_actual_assignments`,
`global_count_error` and `global_topk_hit`. Local hit/error remain local
metrics (zero for an empty rank); global hit is weighted by actual expert
assignments, not an average of rank means.

Fixed-width host headers validate the collective phase, batch, model layer,
MoE layer and placement version before device statistics are exchanged.
Initial placement is read from the model's real local expert maps. Each
batch owns independent mapping/count snapshots and completion events.
All statistics collectives share one ordered stream and a group separate
from the MoE forward collectives.

Rank/link migration budgets are shared using elementwise MIN, rejecting
negative/non-finite or inconsistent shapes. Observation supplies zero budgets
and never performs calibration or migration. The migration path separately
calibrates rank/link costs and exact attention shapes.

Observation performs host agreement and statistics collectives, synchronizes
to report metrics after the model forward, and adds copy, prediction and
comparison work. It is a diagnostic mode, not an
acceleration claim or a serving-performance benchmark. Prediction does not
write routing-capture buffers, change formal routing or record EPLB load.
Turning the mode off allocates no observation streams or GPU buffers.

To collect reproducible local prediction diagnostics, select an idle GPU
with `CUDA_VISIBLE_DEVICES` and run:

```bash
CUDA_VISIBLE_DEVICES=<idle-gpu> .venv/bin/python \
  benchmarks/benchmark_freebalance_prediction.py \
  --model <local-qwen3-moe-checkpoint> --mode observe \
  --tokens 256 1024 --repeats 3 --output-json /tmp/freebalance-observe.json
```

Repeat with `--mode off` and a different output file to compare the generated
tokens and logprobs. This benchmark warms up once, resets diagnostic records,
and then measures the specified repetitions. Its JSON contains per-layer
observations and aggregate prediction metrics, not serving speedup.

For dataset inputs, use `--input-jsonl <prepared-prompts.jsonl>` instead of
`--tokens`. Each row must contain `prompt_token_ids` encoded with the same
model tokenizer. Other fields (for example `dataset` and `source_id`) are
retained in each observation. `--batch-size` controls how many samples are
submitted together and defaults to one. Dataset runs generate one output
token per request and measure prefill routing only; no dataset answer score
is computed. Record prompt formatting and truncation when comparing results.

### FreeBalance calibrated pure swaps

`--eplb-config '{"freebalance_mode":"migrate"}'` enables eager, pure-prefill
expert swaps with no redundant expert slots. It uses the observation support
matrix above and additionally requires at least two DP+EP ranks, linear
initial placement and the native TritonExperts backend. The existing EPLB
`communicator` field selects `torch_nccl` (the default) or `symm_mem` for weight
transfers. `symm_mem` reuses the existing symmetric-memory peer-copy backend
and requires all ranks in one NVLink domain; its CPU completion barriers and
staging allocation are included in measured costs. Other communicators are
rejected for this migration mode rather than silently ignored. Formal
routing still selects logical experts using the target layer's real router;
only the local expert map and its corresponding weights change.

A persistent worker performs global prediction aggregation and deterministic
CPU planning while attention proceeds. Migration reduces only the small
expert-count vector on the CPU group; hidden states stay on the GPU. A single
pinned CPU buffer stages prediction counts. The producer queues this copy on
the prediction stream before launching attention; the worker only waits for
the completion event and performs the exact CPU SUM. It does not enqueue a
late D2H behind attention. This retains the source-snapshot dependency and
does not remove upstream GPU waits. The
objective is max rank load plus variance divided by total assignment count.
Automatic migration is limited to one expert swap per layer. Every rank and
directed link must fit its budget; fixed-plan correctness tests may exercise
multiple swaps independently of this automatic policy.

After the global pure-prefill vote, batches whose maximum actual chunk across
ranks is less than 16384 tokens return to native execution without prediction,
calibration or transfers. This is an experimental support limit based on the
measured short-window overhead, not a guarantee of speedup for longer chunks.
The migration buffer is still allocated when the mode is enabled.

The first eligible forward calibrates BF16 weight transfers into staging
buffers. NCCL calibration uses two payload sizes; push transports use
one- and two-expert swaps into staging with no model writeback. Exact attention shapes include model layer, query/context lengths
and actual chunk-token distribution across ranks. The first two baseline
samples have zero migration budget; the cold sample is not used to authorize
migration or permanently disable a warmed shape.

For each exact shape and rank pair, two additional single-swap staging probes
measure transfers concurrent with real attention. Probes do not write model
weights or change placement versions. Unmeasured links cannot authorize swaps.
The per-link cost floor is the maximum observed transfer plus estimated
attention interference, multiplied by 1.25 with a further 0.1 ms allowance.
Interference compares each endpoint with its own baseline; another rank's
intrinsic attention duration or nonparticipant delays do not count as copy
interference. The shared budget still uses the smallest baseline window.
Actual committed writeback GPU durations update a separate per-rank cost floor
for the same shape, with a 25% margin and 0.1 ms allowance. All ranks use the
same gathered observations; the original isolated writeback cost is a floor,
not a replacement for measured concurrent writeback.
Probe time and bytes are reported separately and do not enlarge the baseline
attention window. This empirical floor is not a bound under arbitrary future
contention, and it is not extrapolated to multiple-swap transfer volumes.

Budgets use the minimum warmed baseline window and maximum observed pipeline
and commit overhead, with an additional 20% window margin and 0.2 ms floor.
The calibration collective records each rank's host entry time. In the
single-node deployment, the shared monotonic clock separates waiting for a
late attention rank from service after the last rank enters. Raw CPU wait,
service and peer wait are all retained in diagnostics and total timing; only
the service component estimates repeatable collective overhead. This does not
remove synchronization, enlarge the smallest baseline window or override the
pre-transfer elapsed-time check.
Known shapes with exhausted windows or calibrated transfer costs exceeding
the budget skip prediction and per-layer statistics. Actual max/mean load is
not reported for skipped layers. Plans are also discarded before copying if
measured preparation time leaves insufficient window.

Transfers enter a single layer-sized staging buffer. Before formal routing,
the background worker finishes the transfer, writes back changed slots, updates
the native expert map and agrees on the next version on all ranks. Prediction
waits for the producer snapshot event, which is ordered after prior uses of the
weights; the current layer does not read experts until after attention. The
main thread waits for the published commit and its GPU event before formal
routing. Thus writeback can overlap attention without locally bypassing the
layer boundary. Diagnostics include commit completion and exposed GPU tail. When placement
changes, only the weighted BF16 route rows belonging to displaced experts are
returned by P2P to their original reduction owners. This retains the original
checkpoint's rank grouping without an all-reduce over every route row. Index
selection, synchronization and P2P costs are part of migration execution. For
one-token-per-rank decode, all ranks instead reduce the tiny dense route tensor,
avoiding dynamic-index CPU synchronization. The return communicator is warmed
collectively at initialization so neutral ranks can safely join this path. Isolated link calibration may
underestimate transfers concurrent with attention; the margin is not a timing
guarantee. An already-started transfer that exceeds its window is safely
awaited; it is never locally
abandoned after some ranks have changed maps. Empty ranks participate in the
protocol, while decode and mixed forwards do not initiate migration.

Migration does not emit synchronous per-layer INFO logs. Bounded diagnostic
records include attention/transfer intervals, planner and commit time, exposed
tail, old/new placement versions, bytes, swaps and realized max/mean load. Actual
routing counts are copied through a separate pinned buffer and summed on the
CPU group by the background worker. Formal FFN execution can proceed while
these diagnostics complete. The next layer drains the previous statistics
job before prediction, and batch completion drains the final job; this keeps
collective ordering and the one-in-flight-layer contract intact.
The predictor, statistics, CPU planner and commit still have overhead; the
mode is experimental and does not guarantee a speedup.

Use `benchmarks/benchmark_freebalance_migration.py` through torchrun on idle
GPUs to compare `--mode off`, `observe`, `migrate`, and `eplb` in separate
processes with identical checkpoints and prompt order. `--communicator symm_mem`
selects peer-copy staging for that experiment. It reports prefill
decoder-stack GPU intervals and decode intervals per step and cumulatively,
excluding dummy/padding forwards. Decode timing excludes embedding, LM head
and sampling. Warmup records and per-link concurrent profiles retain probe
costs even when later trials skip migration. `--profile-dir` can export CPU/CUDA
traces from warmup index 1 into an existing directory. This is an intrusive
diagnostic run: profiler timings and its affected calibration must not be used
as normal performance measurements. Run the unprofiled benchmark separately. Offline generation time is not
serving TTFT or ITL, and a no-swap fallback is not evidence of migration gain.

### Experimental prediction-assisted OEWF benchmark

`benchmarks/benchmark_oewf.py` installs an experimental runtime into a native
Qwen3-MoE `LLM` for a controlled offline experiment. This is not a server
feature, a replacement for DeepEP, or a reproduction of the published
CascadeEP engine. Periodic EPLB and FreeBalance observation must remain off.

The prototype supports single-node CUDA, BF16, eager execution, TP=PP=1,
DP=EP=2 or 4, nonempty unchunked prefills, all-sparse Qwen3-MoE layers, and
no quantization, shared experts, redundancy, LoRA or speculative decoding.
Decode uses native vLLM. Use only idle GPUs and keep the visible GPU count
within the experiment's resource limit.

It compares native vLLM, ready-token execution without fetching (`async`),
a post-dispatch OEWF policy (`original`), current-layer donor estimation
(`estimate`), early weight fetching (`early`), and early fetching with one
real-routing correction (`hybrid`). The original policy here is a
PyTorch/Gloo/NCCL/Triton baseline, not the authors' implementation.

All experimental modes use the same fixed placement, real expert weights,
streamFFN threshold and temporary buffer. A versioned coordinator transfers
ownership only before submission; donors never wait for weight readiness.
The helper returns weighted route rows to the original owner before native
BF16 top-k reduction, avoiding extra rounding from split partial sums.

```bash
CUDA_VISIBLE_DEVICES=<idle-gpu-a>,<idle-gpu-b> .venv/bin/python \
  -m torch.distributed.run --standalone --nproc_per_node=2 \
  benchmarks/benchmark_oewf.py --model <local-qwen3-moe-checkpoint> \
  --input-jsonl <prepared-prompts.jsonl> --groups 4 --repeats 5 \
  --buffer-experts 4 --early-experts 2 --output-json /tmp/oewf.json
```

JSONL rows contain `prompt_token_ids`; consecutive rows form one DP group.
`--lengths` can instead generate explicitly labeled synthetic prompts.
The script calibrates actual expert GEMMs and weight-transfer latency, warms
each mode, randomizes paired measurements, and rejects output mismatches.
Output includes per-layer GPU intervals, fetched bytes and accepted work.
The GPU envelope includes host scheduling gaps and first-token sampling.
Offline one-token generation latency is not serving p95 TTFT or throughput;
these measurements alone cannot substantiate exceeding CascadeEP's claims.

### Multimodel EPLB with speculative decoding

When speculative decoding uses a draft model that implements `MixtureOfExperts`
(for example Qwen3-Next MTP, EAGLE, or DeepSeek DSpark), vLLM registers the
draft and target in the same `EplbState`. Each model keeps its own expert load
windows, communicators, and rearrangement maps, but shares the same rearrangement
step counter across EP ranks.

Target and draft models may have different expert topologies. This is required
for DeepSeek V4.1 DSpark, where draft layers use `dspark_n_routed_experts`
while the target backbone uses the full routed-expert count. Each model is
load-balanced independently.

For supported MoE drafts, target EPLB also enables draft EPLB by default. Set
`draft_enable_eplb` to `false` in the speculative config to disable EPLB for
the draft while keeping it enabled for the target. In that case,
`eplb_config.draft_num_redundant_experts` cannot be set.

For every registered model, `(num_routed_experts + num_redundant_experts)` must
be divisible by the EP world size.

Set `draft_num_redundant_experts` in `--eplb-config` to select the redundant
expert count for a speculative MoE draft. This setting is ignored unless a
speculative MoE draft is configured. When unset, vLLM inherits the target's
count if the target and draft have the same routed-expert counts and that count
is valid for the draft. Otherwise, vLLM computes the minimum valid count from
the draft's routed expert counts and the shared EP size. An explicit value is
used as given and rejected if it is invalid; validation suggests the minimum
valid count when one value works for all draft layers. This applies to Eagle,
Eagle3, MTP, DFlash, and supported DSpark drafts. A single redundant-expert
count must make every draft layer's total expert count divisible by the EP
size; configuration fails when the draft's layers require different padding
counts.
For DSpark drafts, divisibility is checked against the target EP group. If EPLB
is enabled and `draft_tensor_parallel_size` is `1`, prefill context parallelism
or data parallelism must also be greater than `1`.
Draft EPLB for DSpark is not supported with Elastic EP; set
`speculative_config.draft_enable_eplb=false` to disable EPLB for the draft.

### EPLB Parameters

Configure EPLB with the `--eplb-config` argument, which accepts a JSON string. The available keys and their descriptions are:

| Parameter | Description | Default |
| --------- | ----------- | ------- |
| `freebalance_mode` | Residual pre-routing: `"off"`, `"observe"` diagnostics, or `"migrate"` calibrated pure swaps. Mutually exclusive with `--enable-eplb`. | `"off"` |
| `window_size` | Number of engine steps to track for rebalancing decisions | 1000 |
| `step_interval` | Frequency of rebalancing (every N engine steps) | 3000 |
| `log_balancedness` | Log balancedness metrics (avg tokens per expert ÷ max tokens per expert) | `false` |
| `num_redundant_experts` | Additional experts needed to make the total divisible by EP size; computed when unset | `auto` |
| `draft_num_redundant_experts` | Redundant expert count for a speculative MoE draft; inherits a valid target count for matching routed expert counts, otherwise computed when unset. Invalid explicit values fail validation with a suggested minimum when possible. Ignored without a speculative MoE draft. | `auto` |
| `use_async` | Use non-blocking EPLB for reduced latency overhead | `true` |
| `policy` | The policy type for expert parallel load balancing | `"default"` |
| `communicator` | Backend for expert weight transfers: `"torch_nccl"`, `"torch_gloo"`, `"pynccl"`, `"nixl"`, `"symm_mem"`, or `null` (auto) | `null` |

For example:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
  --enable-eplb \
  --eplb-config '{"window_size":1000,"step_interval":3000,"num_redundant_experts":2,"log_balancedness":true}'
```

??? tip "Prefer individual arguments instead of JSON?"

    ```bash
    vllm serve Qwen/Qwen3-30B-A3B \
            --enable-eplb \
            --eplb-config.window_size 1000 \
            --eplb-config.step_interval 3000 \
            --eplb-config.num_redundant_experts 2 \
            --eplb-config.log_balancedness true
    ```

For speculative decoding with a MoE draft, configure both speculative decoding
and the draft-specific EPLB count:

```bash
vllm serve <target-moe-model> \
  --enable-eplb \
  --eplb-config '{"num_redundant_experts":2,"draft_num_redundant_experts":2}' \
  --speculative-config '{"method":"draft_model","model":"<draft-moe-model>","num_speculative_tokens":5}'
```

### Expert Distribution Formula

- **Default**: Each EP rank has `NUM_TOTAL_EXPERTS ÷ NUM_EP_RANKS` experts
- **With redundancy**: Each EP rank has `(NUM_TOTAL_EXPERTS + NUM_REDUNDANT_EXPERTS) ÷ NUM_EP_RANKS` experts

### Memory Footprint Overhead

EPLB uses redundant experts that need to fit in GPU memory. This means that EPLB may not be a good fit for memory constrained environments or when KV cache space is at a premium.

This overhead equals `NUM_MOE_LAYERS * BYTES_PER_EXPERT * (NUM_TOTAL_EXPERTS + NUM_REDUNDANT_EXPERTS) ÷ NUM_EP_RANKS`.
For DeepSeekV3, this is approximately `2.4 GB` for one redundant expert per EP rank.

The `symm_mem` communicator requires all EP ranks in one NVLink domain (MNNVL across nodes). It allocates its one-layer receive buffer in symmetric memory instead of regular memory, and senders write into it directly, so it uses no more memory than the other backends.

### Example Command

Single node deployment with EPLB enabled:

```bash
# Single node with EPLB load balancing
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --tensor-parallel-size 1 \       # Tensor parallelism
    --data-parallel-size 8 \         # Data parallelism
    --enable-expert-parallel \       # Enable EP
    --enable-eplb \                  # Enable load balancer
    --eplb-config '{"window_size":1000,"step_interval":3000,"num_redundant_experts":2,"log_balancedness":true}'
```

For multi-node deployment, add these EPLB flags to each node's command. We recommend setting `--eplb-config '{"num_redundant_experts":32}'` to 32 in large scale use cases so the most popular experts are always available.

## Advanced Configuration

### Performance Optimization

- **DeepEP kernels**: The `high_throughput` and `low_latency` kernels are optimized for disaggregated serving and may show poor performance for mixed workloads
- **Dual Batch Overlap**: Use `--enable-dbo` to overlap all-to-all communication with compute. See [Dual Batch Overlap](../design/dbo.md) for more details.
- **Async scheduling (experimental)**: Try `--async-scheduling` to overlap scheduling with model execution.

### Troubleshooting

- **`non-zero status: 7 cannot register cq buf`**: When using Infiniband/RoCE, make sure host VM and pods show `ulimit -l` "unlimited".
- **`init failed for transport: IBGDA`**: The InfiniBand GDA kernel modules are missing. Run `tools/ep_kernels/configure_system_drivers.sh` on each GPU node and reboot. Also fixes error `NVSHMEM API called before NVSHMEM initialization has completed`.
- **NVSHMEM peer disconnect**: Usually a networking misconfiguration. If deploying via Kubernetes, verify that every pod runs with `hostNetwork: true`, `securityContext.privileged: true` to access Infiniband.

### Benchmarking

- Use simulator flags `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random` and `VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1` so token routing is balanced across EP ranks.

## Disaggregated Serving (Prefill/Decode Split)

For production deployments requiring strict SLA guarantees for time-to-first-token and inter-token latency, disaggregated serving allows independent scaling of prefill and decode operations.

### Architecture Overview

- **Prefill Instance**: Uses `deepep_high_throughput` backend for optimal prefill performance
- **Decode Instance**: Uses `deepep_low_latency` backend for minimal decode latency  
- **KV Cache Transfer**: Connects instances via NIXL or other KV connectors

### Setup Steps

1. **Install gdrcopy/ucx/nixl**: For maximum performance, run the [install_gdrcopy.sh](../../tools/install_gdrcopy.sh) script to install `gdrcopy` (e.g., `install_gdrcopy.sh "${GDRCOPY_OS_VERSION}" "12.8" "x64"`). You can find available OS versions [here](https://developer.download.nvidia.com/compute/redist/gdrcopy/CUDA%2012.8/). If `gdrcopy` is not installed, things will still work with a plain `pip install nixl`, just with lower performance. `nixl` and `ucx` are installed as dependencies via pip. For non-cuda platform to install nixl with non-cuda UCX build, run the [install_nixl_from_source_ubuntu.py](../../tools/install_nixl_from_source_ubuntu.py) script.

2. **Configure Both Instances**: Add this flag to both prefill and decode instances `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both"}`. Noted, you may also specify one or multiple NIXL_Backend. Such as: `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both", "kv_connector_extra_config":{"backends":["UCX", "GDS"]}}'`

3. **Client Orchestration**: Use the client-side script below to coordinate prefill/decode operations. We are actively working on routing solutions.

### Client Orchestration Example

```python
from openai import OpenAI
import uuid

try:
    # 1: Set up clients for prefill and decode instances
    openai_api_key = "EMPTY"  # vLLM doesn't require a real API key
    
    # Replace these IP addresses with your actual instance addresses
    prefill_client = OpenAI(
        api_key=openai_api_key,
        base_url="http://192.168.1.100:8000/v1",  # Prefill instance URL
    )
    decode_client = OpenAI(
        api_key=openai_api_key,
        base_url="http://192.168.1.101:8001/v1",  # Decode instance URL  
    )
    
    # Get model name from prefill instance
    models = prefill_client.models.list()
    model = models.data[0].id
    print(f"Using model: {model}")

    # 2: Prefill Phase
    # Generate unique request ID to link prefill and decode operations
    request_id = str(uuid.uuid4())
    print(f"Request ID: {request_id}")
    
    prefill_response = prefill_client.completions.create(
        model=model,
        # Prompt must exceed vLLM's block size (16 tokens) for PD to work
        prompt="Write a detailed explanation of Paged Attention for Transformers works including the management of KV cache for multi-turn conversations",
        max_tokens=1,  # Force prefill-only operation
        extra_body={
            "kv_transfer_params": {
                "do_remote_decode": True,     # Enable remote decode
                "do_remote_prefill": False,   # This is the prefill instance
                "remote_engine_id": None,     # Will be populated by vLLM
                "remote_block_ids": None,     # Will be populated by vLLM
                "remote_host": None,          # Will be populated by vLLM
                "remote_port": None,          # Will be populated by vLLM
            }
        },
        extra_headers={"X-Request-Id": request_id},
    )
    
    print("-" * 50)
    print("✓ Prefill completed successfully")
    print(f"Prefill response: {prefill_response.choices[0].text}")
    
    # 3: Decode Phase
    # Transfer KV cache parameters from prefill to decode instance
    decode_response = decode_client.completions.create(
        model=model,
        prompt="This prompt is ignored during decode",  # Original prompt not needed
        max_tokens=150,  # Generate up to 150 tokens
        extra_body={
            "kv_transfer_params": prefill_response.kv_transfer_params  # Pass KV cache info
        },
        extra_headers={"X-Request-Id": request_id},  # Same request ID
    )
    
    print("-" * 50)
    print("✓ Decode completed successfully")
    print(f"Final response: {decode_response.choices[0].text}")

except Exception as e:
    print(f"❌ Error during disaggregated serving: {e}")
    print("Check that both prefill and decode instances are running and accessible")
```

### Benchmarking

- To simulate the decode deployment of disaggregated serving, pass `--kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both"}'` to the `vllm serve` invocation. The connector populates KV cache with random values so decode can be profiled in isolation. Add `"kv_connector_extra_config":{"startup_fill":true}` to fill the whole KV cache once at startup instead of in the decode steps that admit new requests (see the connector docstring for its limitations).

- **CUDAGraph capture**: Use `--compilation_config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'` to enable CUDA graph capture for decode only and save KV cache.

## Fault tolerance and scale-down recovery

Scale-down reloads every surviving physical replica using the recovered EPLB
placement. The fused GPT-OSS MXFP4 checkpoint loader is not supported for this
reload path; recovery rejects it rather than loading weights into the wrong slots.

Fault tolerance lets vLLM recover from certain distributed engine failures without
restarting the entire deployment. An external orchestrator detects failures and
coordinates recovery across the engines.

### Configuring recovery

Both retry and scale-down require `--enable-fault-tolerance`,
`--enable-expert-parallel`, and an FT-capable `--all2all-backend` (`nixl_ep` or
`deepep_low_latency`).
Retry can recover from a fault when all workers remain alive.

For scale-down recovery, also enable `--enable-eplb` and configure enough
redundant expert slots with `--eplb-config.num_redundant_experts` to fit all
logical experts on the surviving ranks. The original checkpoint must remain
accessible to survivors so they can reload expert weights.
The orchestrator selects the recovery mode when it sends the recovery request.

The `FaultToleranceConfig.request_failure_policy` setting controls how faults
affect unfinished requests. The default, `"fail"`, aborts them immediately.
To keep them queued for resumption after successful retry or scale-down recovery,
set `--fault-tolerance-config '{"request_failure_policy": "recompute"}'`.
The engine recomputes their KV cache from the prompt and already generated
tokens, then continues generation. Streams on surviving engines stall during
recovery and continue afterward; requests on a dead engine cannot be resumed
this way.
To discard queued requests for a particular retry, include `"abort": true` in
the retry request's `params`. This parameter must be a JSON boolean and defaults
to `false`; resumption still requires `request_failure_policy="recompute"`.

### Coordinating recovery

Send recovery instructions to `POST /v1/fault_tolerance/apply`, then poll
`GET /v1/fault_tolerance/status` on each participating engine. Use a new,
nonempty `request_id` for each recovery round and send the same ID to every
engine in that round. An HTTP 202 response means the instruction was accepted;
wait until all participating engines report `healthy` before resuming traffic.

Use `retry` when all workers are still alive. To remove a failed DP rank, stop
routing traffic to it and send `scale_down` to every surviving engine once they
report `unhealthy`. Include the original rank IDs in `removed_dp_ranks`. If the
removed rank hosted the DP store, also provide a reachable surviving
`dp_master_ip` and a free `dp_store_port`.

Scale-down restores service with fewer ranks; it does not restart the removed
engines or restore their capacity. The previous `/fault_tolerance/apply`
endpoint is no longer registered.