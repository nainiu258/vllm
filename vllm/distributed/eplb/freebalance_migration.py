# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One in-flight, attention-overlapped FreeBalance swap transaction."""

import hashlib
import json
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.distributed as dist

from vllm import _custom_ops as ops
from vllm.distributed.eplb.eplb_communicator import create_eplb_communicator
from vllm.distributed.eplb.freebalance import (
    FreeBalanceBudget,
    FreeBalancePlacement,
    FreeBalancePlan,
)
from vllm.distributed.eplb.freebalance_planner import (
    FreeBalanceCost,
    attention_interference_ms,
    collective_service_ms,
    plan_swaps,
    rank_loads,
)
from vllm.distributed.eplb.rebalance_execute import (
    copy_rows,
    move_from_buffer,
    transfer_layer,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.utils.gpu_sync_debug import gpu_sync_allowed


class FreeBalanceExperts(TritonExperts):
    """Return only moved expert rows to the original BF16 reduction owners."""

    def __init__(self, moe_config, quant_config, group, original_map, placement):
        super().__init__(moe_config, quant_config)
        self.group = group
        self.rank = group.rank()
        self.original_map = original_map.clone()
        slots = len(placement) // group.size()
        owners = torch.empty_like(placement)
        owners[placement] = torch.arange(len(placement), device="cpu") // slots
        self.original_owners = owners
        self.peer_experts = ()
        self.placement_changed = False
        self.small_dense_payload_bytes = 0
        self.returned_bytes = 0
        self.dense_return_reference_bytes = 0

    def set_placement(self, placement):
        slots = len(placement) // self.group.size()
        owners = torch.empty_like(placement)
        owners[placement] = torch.arange(len(placement), device="cpu") // slots
        peers = []
        for peer in range(self.group.size()):
            if peer == self.rank:
                continue
            send = torch.where((owners == self.rank) & (self.original_owners == peer))[
                0
            ]
            recv = torch.where((owners == peer) & (self.original_owners == self.rank))[
                0
            ]
            if send.numel() or recv.numel():
                peers.append(
                    (
                        peer,
                        send.pin_memory().to(
                            self.original_map.device, non_blocking=True
                        ),
                        recv.pin_memory().to(
                            self.original_map.device, non_blocking=True
                        ),
                    )
                )
        self.peer_experts = tuple(peers)
        self.placement_changed = not torch.equal(owners, self.original_owners)

    def _finalize_expert_output(self, expert_output, output, topk_ids, expert_map):
        # One-token-per-rank decode uses a tiny dense collective, avoiding
        # dynamic-index D2H synchronization. Every rank takes this same branch.
        if self.placement_changed and topk_ids.shape[0] <= self.group.size():
            valid = (topk_ids >= 0) & (expert_map[topk_ids.clamp_min(0)] >= 0)
            routes = torch.where(valid.unsqueeze(-1), expert_output, 0)
            self.small_dense_payload_bytes += routes.numel() * routes.element_size()
            self.dense_return_reference_bytes += routes.numel() * routes.element_size()
            dist.all_reduce(routes, group=self.group)
            ops.moe_sum(routes, output, topk_ids, self.original_map)
            return
        if not self.peer_experts:
            return super()._finalize_expert_output(
                expert_output, output, topk_ids, expert_map
            )
        self.dense_return_reference_bytes += (
            expert_output.numel() * expert_output.element_size()
        )
        # The original map masks unowned rows; receive every moved owned row
        # before reduction, without cloning the full GEMM workspace.
        routes = expert_output
        flat = routes.reshape(-1, routes.shape[-1])
        operations = []
        sends = []
        receives = []
        # Native dispatch provides the same logical route rows on all ranks.
        for peer, send_ids, recv_ids in self.peer_experts:
            send_indices = torch.isin(topk_ids, send_ids).flatten().nonzero().flatten()
            recv_indices = torch.isin(topk_ids, recv_ids).flatten().nonzero().flatten()
            if send_indices.numel():
                values = flat.index_select(0, send_indices)
                sends.append(values)
                self.returned_bytes += values.numel() * values.element_size()
                operations.append(
                    dist.P2POp(dist.isend, values, group=self.group, group_peer=peer)
                )
            if recv_indices.numel():
                values = torch.empty(
                    (recv_indices.numel(), flat.shape[-1]),
                    dtype=flat.dtype,
                    device=flat.device,
                )
                receives.append((recv_indices, values))
                operations.append(
                    dist.P2POp(dist.irecv, values, group=self.group, group_peer=peer)
                )
        if operations:
            for request in dist.batch_isend_irecv(operations):
                request.wait()
        for indices, values in receives:
            flat.index_copy_(0, indices, values)
        # No partial-sum rounding: the original owner reduces the BF16 rows.
        ops.moe_sum(routes, output, topk_ids, self.original_map)


@dataclass
class SwapTransaction:
    prediction: object
    batch: object
    shape: int
    completed: threading.Event = field(default_factory=threading.Event)
    workload: object = None
    plan: object = None
    transfer: object = None
    ready: object = None
    transfer_start: object = None
    transfer_end: object = None
    attention_end: object = None
    error: str | None = None
    key: tuple = ()
    metrics: dict = field(default_factory=dict)
    probe_plan: object = None
    probe_pair: tuple | None = None


@dataclass
class ActualStatistics:
    workload: object
    counts: torch.Tensor
    hits: torch.Tensor
    ready: torch.cuda.Event
    completed: threading.Event = field(default_factory=threading.Event)
    error: str | None = None


class FreeBalanceMigrator:
    def __init__(self, coordinator, layers, *, communicator="torch_nccl"):
        self.coordinator = coordinator
        self.layers = layers
        self.rank = coordinator.rank
        self.world = coordinator.world_size
        self.device = coordinator.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.coordinator.stream = self.stream
        if communicator not in ("torch_nccl", "symm_mem"):
            raise ValueError("FreeBalance requires torch_nccl or symm_mem transfers")
        self.original_placements = [
            p.physical_to_logical.clone() for p in coordinator.placements
        ]
        self.backends = []
        for index, layer in enumerate(layers):
            kernel = layer.quant_method.moe_kernel
            if kernel is None or type(kernel.fused_experts) is not TritonExperts:
                raise ValueError("FreeBalance migration requires native TritonExperts")
            backend = FreeBalanceExperts(
                layer.moe_config,
                kernel.fused_experts.quant_config,
                coordinator.group.device_group,
                layer.expert_map,
                self.original_placements[index],
            )
            from vllm.model_executor.layers.fused_moe.modular_kernel import (
                FusedMoEKernel,
            )

            layer.quant_method.moe_kernel = FusedMoEKernel(
                kernel.prepare_finalize, backend
            )
            self.backends.append(backend)
        self.buffers = (
            []
            if communicator == "symm_mem"
            else [torch.empty_like(t) for t in self.weights(layers[0])]
        )
        self.communicator = create_eplb_communicator(
            coordinator.group,
            communicator,
            [self.weights(layer) for layer in layers],
            self.buffers,
        )
        if self.communicator.owned_expert_buffer is not None:
            self.buffers = list(self.communicator.owned_expert_buffer)
        self.communicator.set_stream(self.stream)
        # Initialize the return communicator collectively before P2P may only
        # involve a subset of ranks in the first migrated layer.
        with torch.cuda.stream(self.stream):
            probe = torch.zeros(1, device=self.device)
            dist.all_reduce(probe, group=coordinator.group.device_group)
        self.stream.synchronize()
        self.prediction_cpu = torch.empty(
            layers[0].global_num_experts, dtype=torch.int64, pin_memory=True
        )
        self.actual_cpu = torch.empty(
            layers[0].global_num_experts + 1, dtype=torch.int64, pin_memory=True
        )
        self.cost = None
        self.exchange_cost_ms = 0.0
        self.last_exchange_us = 0
        self.window_profiles = {}
        self.baseline_attention = {}
        self.concurrent_profiles = {}
        self.commit_profiles = {}
        self.records = []
        self.pending = None
        self.actual_pending = None
        self.jobs = queue.Queue()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    @staticmethod
    def weights(layer):
        return [layer.w13_weight, layer.w2_weight]

    @staticmethod
    def shape_signature():
        metadata = get_forward_context().attn_metadata
        values = []
        with gpu_sync_allowed():
            for name, item in sorted((metadata or {}).items()):
                # Include actual query/context lengths, not just total chunk tokens.
                signature = [name, type(item).__name__]
                for field_name in (
                    "query_start_loc",
                    "seq_lens",
                    "max_query_len",
                    "max_seq_len",
                ):
                    value = getattr(item, field_name, None)
                    if isinstance(value, torch.Tensor):
                        value = value.detach().cpu().tolist()
                    signature.append(value)
                values.append(signature)
        return int.from_bytes(
            hashlib.sha256(json.dumps(values).encode()).digest()[:8], "big"
        ) & ((1 << 63) - 1)

    def begin_batch(self, batch):
        batch.migration_shape = self.shape_signature()
        headers = self.coordinator._agree(
            11, [batch.context.batch_id, batch.migration_shape, self.last_exchange_us]
        )
        if not torch.all(headers[:, 0] == headers[0, 0]):
            raise RuntimeError("FreeBalance calibration batch mismatch")
        batch.migration_shapes_across_ranks = tuple(headers[:, 1].tolist())
        self.exchange_cost_ms = float(headers[:, 2].max()) / 1000

    @staticmethod
    def profile_key(index, batch):
        return (
            index,
            *batch.migration_shapes_across_ranks,
            *batch.context.tokens_across_ranks,
        )

    def should_skip(self, index, batch):
        key = self.profile_key(index, batch)
        profile = self.window_profiles.get(key)
        if profile is None or profile[2] < 2:
            return False
        remaining = (
            profile[0] - profile[1] - self.exchange_cost_ms - max(0.2, profile[0] * 0.2)
        )
        if remaining <= 0:
            return True
        profiles = self.concurrent_profiles.get(key, {})
        pairs = [(a, b) for a in range(self.world) for b in range(a + 1, self.world)]
        if any(len(profiles.get(pair, [])) < 2 for pair in pairs):
            return False
        writeback = self.concurrent_cost(key).writeback_ms
        return all(
            max(s[0] + s[1] for s in profiles[pair]) * 1.25
            + 0.1
            + max(writeback[pair[0]], writeback[pair[1]])
            > remaining
            for pair in pairs
        )

    def record_batch_rejected(self, batch_id, tokens):
        self.records.append(
            dict(
                batch_id=batch_id,
                layer=-1,
                placement_versions=[p.version for p in self.coordinator.placements],
                swaps=0,
                bytes_transferred=0,
                budget_ms=0.0,
                skipped_reason="small_window_support_limit",
                tokens_across_ranks=list(tokens),
            )
        )
        if len(self.records) > 4096:
            del self.records[: len(self.records) - 4096]

    def concurrent_cost(self, key):
        """Measured same-shape single-swap service, not isolated extrapolation."""
        latency = np.array(self.cost.latency_ms)
        bandwidth = np.array(self.cost.bytes_per_ms)
        floors = np.zeros_like(bandwidth)
        for a in range(self.world):
            for b in range(a + 1, self.world):
                samples = self.concurrent_profiles.get(key, {}).get((a, b), [])
                if len(samples) < 2:
                    bandwidth[a, b] = bandwidth[b, a] = 0
                else:
                    floors[a, b] = floors[b, a] = (
                        max(s[0] + s[1] for s in samples) * 1.25 + 0.1
                    )
        return FreeBalanceCost(
            tuple(map(tuple, latency)),
            tuple(map(tuple, bandwidth)),
            tuple(
                np.maximum(
                    self.cost.writeback_ms,
                    self.commit_profiles.get(key, np.zeros(self.world)),
                )
            ),
            tuple(map(tuple, floors)),
        )

    def record_skipped(self, observer, batch):
        profile = self.window_profiles[self.profile_key(observer.moe_layer_idx, batch)]
        self.records.append(
            dict(
                batch_id=batch.context.batch_id,
                layer=observer.layer_idx,
                old_version=self.coordinator.placements[observer.moe_layer_idx].version,
                new_version=self.coordinator.placements[observer.moe_layer_idx].version,
                swaps=0,
                bytes_transferred=0,
                budget_ms=0.0,
                window_ms=profile[0],
                skipped_reason="calibrated_window_or_concurrent_cost_exhausted",
                planner_cpu_ms=0.0,
                pipeline_ready_ms=0.0,
                attention_gpu_ms=None,
                transfer_gpu_ms=0.0,
                commit_cpu_ms=0.0,
                exposed_wait_cpu_ms=0.0,
                exposed_transfer_gpu_ms=0.0,
                actual_max_mean_before=None,
                actual_max_mean_after=None,
            )
        )
        if len(self.records) > 4096:
            del self.records[: len(self.records) - 4096]

    def schedule(self, prediction, batch):
        if self.pending is not None:
            raise RuntimeError("FreeBalance permits only one in-flight layer")
        if batch.migration_shape is None:
            batch.migration_shape = self.shape_signature()
        transaction = SwapTransaction(prediction, batch, batch.migration_shape)
        self.pending = transaction
        self.jobs.put(transaction)

    def _share(self, values):
        tensor = torch.tensor(values, dtype=torch.float64, device="cpu")
        gathered = [torch.empty_like(tensor) for _ in range(self.world)]
        if self.world > 1:
            dist.all_gather(gathered, tensor, group=self.coordinator.group.cpu_group)
        else:
            gathered[0] = tensor
        return np.stack([t.numpy() for t in gathered])

    def calibrate(self):
        """Measure actual tensor transfers into staging; never change model weights."""
        w = self.weights(self.layers[0])
        byte_size = sum(t[0].numel() * t.element_size() for t in w)
        latency = np.zeros((self.world, self.world))
        bandwidth = np.zeros_like(latency)
        writeback = []
        with torch.cuda.stream(self.stream):
            marker = torch.ones(1, device=self.device)
            if self.world > 1:
                dist.all_reduce(marker, group=self.coordinator.group.device_group)
            # Warm the existing writeback kernel without writing real weights.
            copy_rows(self.buffers, [0], self.buffers, [0])
            self.stream.synchronize()
            for a in range(self.world):
                for b in range(a + 1, self.world):
                    sizes = []
                    for fraction in (0.5, 1.0):
                        samples = []
                        for repeat in range(4):
                            start, end = (
                                torch.cuda.Event(enable_timing=True) for _ in range(2)
                            )
                            start.record()
                            if self.communicator.needs_recv_rows:
                                # Push-backends derive destination rows from full swaps.
                                old = self.coordinator.placements[0].physical_to_logical
                                new = old.clone()
                                slots = len(old) // self.world
                                count = 1 if fraction == 0.5 else min(2, slots)
                                for slot in range(count):
                                    i, j = a * slots + slot, b * slots + slot
                                    new[i], new[j] = new[j].clone(), new[i].clone()
                                transfer_layer(
                                    old,
                                    new,
                                    w,
                                    self.buffers,
                                    self.coordinator.group.device_group,
                                    self.communicator,
                                    stream=self.stream,
                                )
                            elif self.rank in (a, b):
                                peer = b if self.rank == a else a
                                for real, buffer in zip(w, self.buffers):
                                    n = max(1, int(real[0].numel() * fraction))
                                    self.communicator.add_send(
                                        [real[0].flatten()[:n]], peer, 0
                                    )
                                    self.communicator.add_recv(
                                        [buffer[0].flatten()[:n]], peer, 0
                                    )
                                self.communicator.execute()
                            end.record()
                            end.synchronize()
                            measured = self._share([start.elapsed_time(end)])[
                                :, 0
                            ].max()
                            if repeat:
                                samples.append(measured)
                        sizes.append(float(max(samples)))
                    base_bytes = byte_size * (
                        2 if self.communicator.needs_recv_rows else 1
                    )
                    slope = max(
                        (sizes[1] - sizes[0]) / base_bytes,
                        sizes[1] / (2 * base_bytes),
                        1e-12,
                    )
                    alpha = max(
                        0,
                        sizes[0] - slope * base_bytes,
                        sizes[1] - slope * 2 * base_bytes,
                    )
                    latency[a, b] = latency[b, a] = alpha
                    bandwidth[a, b] = bandwidth[b, a] = 1 / slope
            for _ in range(3):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                copy_rows(self.buffers, [0], self.buffers, [0])
                local_map = self.layers[0].expert_map
                if local_map is not None:
                    staging = local_map.clone()
                    staging.copy_(local_map)
                end.record()
                end.synchronize()
                writeback.append(start.elapsed_time(end))
        costs = self._share([max(writeback)]).flatten()
        self.cost = FreeBalanceCost(
            tuple(tuple(r) for r in latency),
            tuple(tuple(r) for r in bandwidth),
            tuple(costs.tolist()),
        )
        self.calibration = dict(
            transfer_backend=type(self.communicator).__name__,
            expert_bytes=byte_size,
            latency_ms=latency.tolist(),
            bytes_per_ms=bandwidth.tolist(),
            writeback_ms=costs.tolist(),
            buffer_bytes=sum(t.numel() * t.element_size() for t in self.buffers),
        )

    def schedule_actual(self, workload, counts, hits):
        if self.actual_pending is not None:
            raise RuntimeError("FreeBalance actual statistics still pending")
        ready = torch.cuda.Event()
        ready.record(self.stream)
        job = ActualStatistics(workload, counts, hits, ready)
        self.actual_pending = job
        self.jobs.put(job)

    def drain_actual(self):
        job = self.actual_pending
        if job is None:
            return
        if not job.completed.wait(120):
            raise TimeoutError("FreeBalance actual statistics did not complete")
        self.actual_pending = None
        if job.error:
            raise RuntimeError(job.error)

    def _worker(self):
        torch.cuda.set_device(self.device)
        while True:
            transaction = self.jobs.get()
            if transaction is None:
                return
            try:
                with torch.inference_mode(), gpu_sync_allowed():
                    if isinstance(transaction, ActualStatistics):
                        with torch.cuda.stream(self.stream):
                            self.stream.wait_event(transaction.ready)
                            self.coordinator.aggregate_actual(
                                transaction.workload,
                                transaction.counts,
                                transaction.hits,
                            )
                    else:
                        self._prepare(transaction)
            except Exception:
                transaction.error = traceback.format_exc()
            finally:
                transaction.completed.set()

    def _prepare(self, t):
        if self.cost is None:
            self.calibrate()
        c = self.coordinator
        t.workload = c._aggregate_prediction_sync(t.prediction, t.batch)
        if t.batch.migration_shapes_across_ranks is None:
            shape = torch.tensor([t.shape], dtype=torch.int64, device="cpu")
            gathered = [torch.empty_like(shape) for _ in range(self.world)]
            if self.world > 1:
                dist.all_gather(gathered, shape, group=c.group.cpu_group)
            else:
                gathered[0] = shape
            t.batch.migration_shapes_across_ranks = tuple(
                int(s.item()) for s in gathered
            )
        t.key = (
            t.prediction.moe_layer_idx,
            *t.batch.migration_shapes_across_ranks,
            *t.batch.context.tokens_across_ranks,
        )
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(t.workload.ready_event)
            counts = t.workload.cpu_counts.numpy()
        phase_start = time.perf_counter()
        profile = self.window_profiles.get(t.key)
        if profile is not None and profile[2] < 2:
            profile = None
        remaining = 0.0
        if profile is not None:
            # Reserve measured prediction/coordinator/planner/commit cost plus margin.
            remaining = max(
                0,
                profile[0]
                - profile[1]
                - self.exchange_cost_ms
                - max(0.2, profile[0] * 0.2),
            )
        rank_budget = (remaining,) * self.world
        budget = FreeBalanceBudget(
            rank_budget,
            tuple(
                tuple(remaining if a != b else 0.0 for b in range(self.world))
                for a in range(self.world)
            ),
        )
        weights = self.weights(self.layers[t.prediction.moe_layer_idx])
        sizes = [sum(w[0].numel() * w.element_size() for w in weights)] * len(counts)
        profiles = self.concurrent_profiles.get(t.key, {})
        probe_pair = None
        if profile is not None and remaining > 0:
            pairs = [
                (a, b) for a in range(self.world) for b in range(a + 1, self.world)
            ]
            probe_pair = next(
                (pair for pair in pairs if len(profiles.get(pair, [])) < 2), None
            )
        effective = self.concurrent_cost(t.key)
        t.plan = plan_swaps(
            counts, t.workload.placement, budget, sizes, effective, max_swaps=1
        )
        if probe_pair is not None:
            from vllm.distributed.eplb.freebalance import FreeBalanceSwap

            a, b = probe_pair
            changed = t.workload.placement.physical_to_logical.clone()
            slots = len(changed) // self.world
            changed[a * slots], changed[b * slots] = (
                changed[b * slots].clone(),
                changed[a * slots].clone(),
            )
            t.probe_plan = FreeBalancePlan(
                t.workload.placement, budget, (FreeBalanceSwap(a, 0, b, 0),), changed
            )
            t.probe_pair = probe_pair
            t.plan = FreeBalancePlan(
                t.workload.placement,
                budget,
                (),
                t.workload.placement.physical_to_logical.clone(),
            )
        cpu_ms = (time.perf_counter() - phase_start) * 1000
        # Charge actual elapsed pipeline time before starting irreversible copies.
        with torch.cuda.stream(self.stream):
            ready = torch.cuda.Event(enable_timing=True)
            ready.record()
            ready.synchronize()
        elapsed = t.prediction.start_event.elapsed_time(ready)
        pipeline = float(self._share([elapsed])[:, 0].max())
        if profile is not None and t.plan.swaps:
            required = max(t.plan.rank_cost_ms, default=0)
            if pipeline + required + max(0.2, profile[0] * 0.2) >= profile[0]:
                t.plan = FreeBalancePlan(
                    t.workload.placement,
                    budget,
                    (),
                    t.workload.placement.physical_to_logical.clone(),
                )
        descriptor = (
            t.plan.new_physical_to_logical.tolist(),
            [(s.src_rank, s.src_slot, s.dst_rank, s.dst_slot) for s in t.plan.swaps],
            t.probe_pair,
        )
        signature = int.from_bytes(
            hashlib.sha256(json.dumps(descriptor).encode()).digest()[:8], "big"
        ) & ((1 << 63) - 1)
        headers = c._agree(
            5,
            [
                t.batch.context.batch_id,
                t.prediction.layer_idx,
                t.workload.placement.version,
                signature,
            ],
        )
        if not torch.all(headers == headers[0]):
            raise RuntimeError("FreeBalance ranks disagree on a swap plan")
        t.metrics = dict(
            batch_id=t.batch.context.batch_id,
            layer=t.prediction.layer_idx,
            old_version=t.workload.placement.version,
            concurrent_probe_pair=t.probe_pair,
            concurrent_probe_bytes=2 * sizes[0] if t.probe_plan is not None else 0,
            swaps=len(t.plan.swaps),
            planner_cpu_ms=cpu_ms,
            pipeline_ready_ms=pipeline,
            window_ms=profile[0] if profile else 0.0,
            budget_ms=remaining,
            predicted_gain=t.plan.predicted_gain,
            estimated_rank_ms=list(t.plan.rank_cost_ms),
            bytes_transferred=sum(
                sizes[
                    t.workload.placement.physical_to_logical[
                        s.src_rank * (len(counts) // self.world) + s.src_slot
                    ]
                ]
                + sizes[
                    t.workload.placement.physical_to_logical[
                        s.dst_rank * (len(counts) // self.world) + s.dst_slot
                    ]
                ]
                for s in t.plan.swaps
            ),
        )
        with torch.cuda.stream(self.stream):
            t.transfer_start = torch.cuda.Event(enable_timing=True)
            t.transfer_start.record()
            transfer_plan = t.probe_plan if t.probe_plan is not None else t.plan
            if transfer_plan.swaps:
                t.transfer = transfer_layer(
                    t.workload.placement.physical_to_logical,
                    transfer_plan.new_physical_to_logical,
                    weights,
                    self.buffers,
                    c.group.device_group,
                    self.communicator,
                    stream=self.stream,
                    layer_idx=t.prediction.moe_layer_idx,
                )
            t.transfer_end = torch.cuda.Event(enable_timing=True)
            t.transfer_end.record()
            t.ready = t.transfer_end
        # Stage and commit under the same background stream before any rank
        # enters formal routing. The main thread still awaits completion.
        with torch.cuda.stream(self.stream):
            t.ready.synchronize()
            self._commit(t)

    def _commit(self, t):
        c = self.coordinator
        stage = time.perf_counter()
        if t.plan.swaps:
            headers = c._agree(
                6,
                [
                    t.batch.context.batch_id,
                    t.prediction.layer_idx,
                    t.workload.placement.version,
                ],
            )
            if not torch.all(headers == headers[0]):
                raise RuntimeError("FreeBalance commit version mismatch")
            # Prediction waited for the producer snapshot event: previous layer
            # uses finished, and this layer cannot route until its commit barrier.
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            layer = self.layers[t.prediction.moe_layer_idx]
            move_from_buffer(
                self.weights(layer),
                self.buffers,
                t.transfer,
                t.plan.new_physical_to_logical.numpy(),
                self.rank,
            )
            if layer.expert_map is not None:
                mapping = torch.full_like(layer.expert_map, -1)
                slots = len(t.plan.new_physical_to_logical) // self.world
                ids = (
                    t.plan.new_physical_to_logical[
                        self.rank * slots : (self.rank + 1) * slots
                    ]
                    .pin_memory()
                    .to(self.device, non_blocking=True)
                )
                mapping[ids] = torch.arange(
                    slots, dtype=mapping.dtype, device=self.device
                )
                layer.expert_map.copy_(mapping)
                self.backends[t.prediction.moe_layer_idx].set_placement(
                    t.plan.new_physical_to_logical
                )
            end.record()
            with gpu_sync_allowed():
                end.synchronize()
            headers = c._agree(
                7,
                [
                    t.batch.context.batch_id,
                    t.prediction.layer_idx,
                    t.workload.placement.version + 1,
                ],
            )
            if not torch.all(headers == headers[0]):
                raise RuntimeError("FreeBalance committed version mismatch")
            updated = FreeBalancePlacement(
                t.prediction.layer_idx,
                t.prediction.moe_layer_idx,
                t.workload.placement.version + 1,
                t.plan.new_physical_to_logical.clone(),
            )
            placements = list(c.placements)
            placements[t.prediction.moe_layer_idx] = updated
            c.placements = tuple(placements)
        t.metrics["commit_cpu_ms"] = (time.perf_counter() - stage) * 1000
        if t.plan.swaps:
            t.metrics["commit_gpu_ms"] = start.elapsed_time(end)
            t.ready = end
        else:
            t.metrics["commit_gpu_ms"] = 0.0

    def attention_complete(self, layer_idx, attention_start):
        t = self.pending
        if t is None or t.prediction.layer_idx != layer_idx:
            raise RuntimeError("Missing FreeBalance attention transaction")
        t.attention_end = torch.cuda.Event(enable_timing=True)
        t.attention_end.record()
        host_start = time.perf_counter()
        if not t.completed.wait(120):
            raise TimeoutError("FreeBalance background transaction did not finish")
        if t.error:
            self.pending = None
            raise RuntimeError(t.error)
        c = self.coordinator
        with gpu_sync_allowed():
            t.ready.synchronize()
            t.attention_end.synchronize()
            attention_ms = attention_start.elapsed_time(t.attention_end)
            window_end = t.prediction.start_event.elapsed_time(t.attention_end)
            transfer_start_ms = t.prediction.start_event.elapsed_time(t.transfer_start)
            transfer_end_ms = t.prediction.start_event.elapsed_time(t.transfer_end)
            transfer_ms = t.transfer_start.elapsed_time(t.transfer_end)
            commit_ready_ms = t.prediction.start_event.elapsed_time(t.ready)
        commit_ms = t.metrics["commit_cpu_ms"]
        wait_ms = (time.perf_counter() - host_start) * 1000
        exchange_start = time.perf_counter()
        measured = self._share(
            [
                attention_ms,
                t.metrics["pipeline_ready_ms"] + commit_ms,
                transfer_ms,
                max(0.0, transfer_end_ms - window_end),
                exchange_start,
                t.metrics["commit_gpu_ms"],
            ]
        )
        completed_at = time.perf_counter()
        exchange_ms = (completed_at - exchange_start) * 1000
        # All ranks are on this node and share the monotonic host clock.
        service_ms = collective_service_ms(measured[:, 4], completed_at)
        self.last_exchange_us = max(self.last_exchange_us, int(service_ms * 1000))
        wait_ms += exchange_ms
        old = self.window_profiles.get(t.key)
        if t.plan.swaps:
            observed_commit = measured[:, 5] * 1.25 + 0.1
            self.commit_profiles[t.key] = np.maximum(
                self.commit_profiles.get(t.key, np.zeros(self.world)), observed_commit
            )
            t.metrics["observed_rank_writeback_ms"] = measured[:, 5].tolist()
            t.metrics["writeback_floor_ms"] = self.commit_profiles[t.key].tolist()
        smallest = float(measured[:, 0].min())
        overhead = float(measured[:, 1].max())
        if t.probe_plan is not None or t.plan.swaps:
            pair = t.probe_pair or (t.plan.swaps[0].src_rank, t.plan.swaps[0].dst_rank)
            profiles = self.concurrent_profiles.setdefault(t.key, {})
            samples = profiles.setdefault(tuple(sorted(pair)), [])
            interference = attention_interference_ms(
                self.baseline_attention[t.key], measured[:, 0], pair
            )
            samples.append((float(measured[:, 2].max()), interference))
            if len(samples) > 8:
                del samples[:-8]
            t.metrics.update(
                concurrent_transfer_gpu_ms=float(measured[:, 2].max()),
                attention_interference_gpu_ms=interference,
                concurrent_cost_floor_ms=max(s[0] + s[1] for s in samples) * 1.25 + 0.1,
            )
        # Probe time is not baseline attention or permanent prediction overhead.
        if t.probe_plan is None and not t.plan.swaps:
            if old is None or old[2] == 1:
                self.baseline_attention[t.key] = measured[:, 0].copy()
            else:
                self.baseline_attention[t.key] = np.minimum(
                    self.baseline_attention[t.key], measured[:, 0]
                )
            if old is None:
                self.window_profiles[t.key] = (smallest, overhead, 1)
            elif old[2] == 1:
                self.window_profiles[t.key] = (smallest, overhead, 2)
            else:
                self.window_profiles[t.key] = (
                    min(old[0], smallest),
                    max(old[1], overhead),
                    old[2] + 1,
                )
        if len(self.window_profiles) > 4096:
            victim = next(iter(self.window_profiles))
            self.window_profiles.pop(victim)
            self.concurrent_profiles.pop(victim, None)
            self.baseline_attention.pop(victim, None)
            self.commit_profiles.pop(victim, None)
        t.metrics.update(
            attention_gpu_ms=attention_ms,
            transfer_start_gpu_ms=transfer_start_ms,
            transfer_end_gpu_ms=transfer_end_ms,
            exposed_transfer_gpu_ms=(
                max(0.0, transfer_end_ms - window_end)
                if t.plan.swaps or t.probe_plan is not None
                else 0.0
            ),
            transfer_gpu_ms=transfer_ms
            if t.plan.swaps or t.probe_plan is not None
            else 0.0,
            commit_cpu_ms=commit_ms,
            commit_ready_gpu_ms=commit_ready_ms,
            exposed_commit_gpu_ms=max(0.0, commit_ready_ms - window_end)
            if t.plan.swaps
            else 0.0,
            calibration_exchange_cpu_ms=exchange_ms,
            calibration_service_cpu_ms=service_ms,
            calibration_peer_wait_cpu_ms=exchange_ms - service_ms,
            exposed_wait_cpu_ms=wait_ms,
            new_version=c.placements[t.prediction.moe_layer_idx].version,
            actual_max_mean_before=0.0,
            actual_max_mean_after=0.0,
        )
        self.records.append(t.metrics)
        if len(self.records) > 4096:
            del self.records[: len(self.records) - 4096]
        self.pending = None

    def record_actual(self, counts, cpu_counts=None):
        if cpu_counts is None:
            with gpu_sync_allowed():
                actual = counts.cpu().numpy()
        else:
            actual = cpu_counts.numpy()
        placement = self.coordinator.active_batch.context.placements[
            self.coordinator.completed_layers - 1
        ]
        old = rank_loads(actual, placement.physical_to_logical.numpy(), self.world)
        new = rank_loads(
            actual,
            self.coordinator.placements[
                placement.moe_layer_idx
            ].physical_to_logical.numpy(),
            self.world,
        )
        self.records[-1].update(
            actual_max_mean_before=float(old.max() / max(old.mean(), 1e-12)),
            actual_max_mean_after=float(new.max() / max(new.mean(), 1e-12)),
        )

    def apply_fixed_plan(self, plan, previous_use_done):
        """Stage and commit an explicit plan through the same native transfer path.

        This entry point validates migration correctness independently of the
        predictor and attention-window policy; callers supply an old-use event.
        """
        from vllm.distributed.eplb.freebalance import FreeBalanceMigrationResult

        if self.pending is not None or self.coordinator.active_batch is not None:
            raise RuntimeError("Cannot apply a fixed plan during model execution")
        c = self.coordinator
        idx = plan.placement.moe_layer_idx
        current = c.placements[idx]
        actual = plan.new_physical_to_logical
        valid = (
            current.version == plan.placement.version
            and current.layer_idx == plan.placement.layer_idx
            and torch.equal(
                current.physical_to_logical, plan.placement.physical_to_logical
            )
            and sorted(actual.tolist()) == list(range(len(actual)))
        )
        expected = current.physical_to_logical.clone()
        slots = len(actual) // self.world
        used = set()
        for swap in plan.swaps:
            a = swap.src_rank * slots + swap.src_slot
            b = swap.dst_rank * slots + swap.dst_slot
            valid = (
                valid
                and 0 <= swap.src_rank < self.world
                and 0 <= swap.dst_rank < self.world
            )
            valid = valid and 0 <= swap.src_slot < slots and 0 <= swap.dst_slot < slots
            valid = (
                valid
                and a not in used
                and b not in used
                and swap.src_rank != swap.dst_rank
            )
            if not valid:
                break
            expected[a], expected[b] = expected[b].clone(), expected[a].clone()
            used.update((a, b))
        valid = valid and torch.equal(expected, actual)
        signature = int.from_bytes(
            hashlib.sha256(json.dumps(actual.tolist()).encode()).digest()[:8], "big"
        ) & ((1 << 63) - 1)
        headers = c._agree(8, [idx, current.version, int(valid), signature])
        if not bool(headers[:, 2].all()) or not torch.all(headers == headers[0]):
            raise RuntimeError("Invalid, stale or inconsistent fixed swap plan")
        if not plan.swaps:
            with torch.cuda.stream(self.stream):
                self.stream.wait_event(previous_use_done)
                ready = torch.cuda.Event()
                ready.record()
            return FreeBalanceMigrationResult(plan, ready)
        layer = self.layers[idx]
        with gpu_sync_allowed(), torch.cuda.stream(self.stream):
            self.stream.wait_event(previous_use_done)
            metadata = transfer_layer(
                current.physical_to_logical,
                actual,
                self.weights(layer),
                self.buffers,
                c.group.device_group,
                self.communicator,
                stream=self.stream,
                layer_idx=idx,
            )
            ready = torch.cuda.Event()
            ready.record()
            ready.synchronize()
        c._agree(9, [idx, current.version])
        with gpu_sync_allowed():
            move_from_buffer(
                self.weights(layer), self.buffers, metadata, actual.numpy(), self.rank
            )
            if layer.expert_map is not None:
                mapping = torch.full_like(layer.expert_map, -1)
                ids = (
                    actual[self.rank * slots : (self.rank + 1) * slots]
                    .pin_memory()
                    .to(self.device, non_blocking=True)
                )
                mapping[ids] = torch.arange(
                    slots, dtype=mapping.dtype, device=self.device
                )
                layer.expert_map.copy_(mapping)
                self.backends[idx].set_placement(actual)
            committed = torch.cuda.Event()
            committed.record()
            committed.synchronize()
        c._agree(10, [idx, current.version + 1])
        placements = list(c.placements)
        placements[idx] = FreeBalancePlacement(
            current.layer_idx, idx, current.version + 1, actual.clone()
        )
        c.placements = tuple(placements)
        return FreeBalanceMigrationResult(plan, committed)

    def close(self):
        self.drain_actual()
        if self.pending is not None:
            raise RuntimeError("Cannot close a pending migration")
        self.jobs.put(None)
        self.thread.join(timeout=120)
        if self.thread.is_alive():
            raise TimeoutError("Migration thread did not stop")
        self.layers.clear()
        self.buffers.clear()
        self.backends.clear()
