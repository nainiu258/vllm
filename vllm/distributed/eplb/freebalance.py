# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local, observation-only residual workload prediction for FreeBalance."""

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm.utils.gpu_sync_debug import gpu_sync_allowed

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter


@dataclass(frozen=True, slots=True)
class FreeBalancePlacement:
    layer_idx: int
    moe_layer_idx: int
    version: int
    physical_to_logical: torch.Tensor


@dataclass(frozen=True, slots=True)
class FreeBalanceBudget:
    rank_ms: tuple[float, ...]
    link_ms: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class FreeBalanceSwap:
    src_rank: int
    src_slot: int
    dst_rank: int
    dst_slot: int


@dataclass(frozen=True, slots=True)
class FreeBalancePlan:
    placement: FreeBalancePlacement
    budget: FreeBalanceBudget
    swaps: tuple[FreeBalanceSwap, ...]
    new_physical_to_logical: torch.Tensor
    predicted_gain: float = 0.0
    rank_cost_ms: tuple[float, ...] = ()
    link_cost_ms: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class FreeBalanceMigrationResult:
    plan: FreeBalancePlan
    ready_event: torch.cuda.Event


@dataclass(slots=True)
class FreeBalancePrediction:
    layer_idx: int
    moe_layer_idx: int
    rank: int
    num_tokens: int
    expert_counts: torch.Tensor
    topk_ids: torch.Tensor
    start_event: torch.cuda.Event
    ready_event: torch.cuda.Event
    cpu_counts: torch.Tensor | None = None


@dataclass(slots=True)
class FreeBalanceObservation:
    prediction: FreeBalancePrediction
    actual_counts: torch.Tensor
    errors: torch.Tensor
    ready_event: torch.cuda.Event
    workload: "FreeBalanceWorkload | None" = None

    def metrics(self) -> dict[str, int | float]:
        with gpu_sync_allowed():
            self.ready_event.synchronize()
            count_error, topk_hit = self.errors.tolist()
        p = self.prediction
        metrics = {
            "layer": p.layer_idx,
            "moe_layer": p.moe_layer_idx,
            "rank": p.rank,
            "tokens": p.num_tokens,
            "count_error": count_error,
            "topk_hit": topk_hit,
            "prediction_gpu_ms": p.start_event.elapsed_time(p.ready_event),
        }
        if self.workload is not None:
            w = self.workload
            with gpu_sync_allowed():
                w.ready_event.synchronize()
                global_error, global_hit = w.errors.tolist()
                predicted = int(w.expert_counts.sum())
                actual = int(w.actual_counts.sum())
            metrics.update(
                batch_id=w.context.batch_id,
                placement_version=w.placement.version,
                global_tokens=sum(w.context.tokens_across_ranks),
                global_predicted_assignments=predicted,
                global_actual_assignments=actual,
                global_count_error=global_error,
                global_topk_hit=global_hit,
            )
        return metrics


@dataclass(slots=True)
class FreeBalanceBatch:
    num_tokens: int
    rank: int = 0
    actual_start: int = 0
    observations: list[FreeBalanceObservation] = field(default_factory=list)
    context: "FreeBalanceContext | None" = None
    coordinator: "FreeBalanceCoordinator | None" = None
    workloads: list["FreeBalanceWorkload"] = field(default_factory=list)
    migration_shape: int | None = None
    migration_shapes_across_ranks: tuple[int, ...] | None = None
    skipped_layers: int = 0


def count_expert_tokens(ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    counts = torch.zeros(num_experts, dtype=torch.int64, device=ids.device)
    counts.scatter_add_(
        0, ids.clamp_min(0).flatten().long(), (ids >= 0).flatten().long()
    )
    return counts


class FreeBalanceObserver:
    def __init__(
        self,
        layer_idx: int,
        moe_layer_idx: int,
        gate: torch.nn.Module,
        router: "BaseRouter",
    ) -> None:
        self.layer_idx = layer_idx
        self.moe_layer_idx = moe_layer_idx
        self.gate = gate
        self.router = router
        self.stream: torch.cuda.Stream | None = None
        self.pending: FreeBalancePrediction | None = None
        self.batch: FreeBalanceBatch | None = None
        self.actual_start = 0

    def predict(
        self,
        residual: torch.Tensor,
        batch: FreeBalanceBatch,
        *,
        actual_start: int | None = None,
    ) -> FreeBalancePrediction | None:
        assert self.pending is None
        if batch.coordinator is not None and batch.coordinator.migrator is not None:
            batch.coordinator.migrator.drain_actual()
        if (
            batch.coordinator is not None
            and batch.coordinator.migrator is not None
            and batch.coordinator.migrator.should_skip(self.moe_layer_idx, batch)
        ):
            batch.coordinator.skip_layer(self, batch)
            return None
        assert 0 <= batch.num_tokens <= residual.shape[0]
        if batch.coordinator is not None:
            self.stream = batch.coordinator.stream
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=residual.device)
        start = torch.cuda.Event(enable_timing=True)
        snapshot_ready = torch.cuda.Event()
        start.record()
        # Clone on the producer stream before post-attention fused residual-add.
        snapshot = residual[: batch.num_tokens].detach().clone()
        snapshot_ready.record()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(snapshot_ready)
            snapshot.record_stream(self.stream)
            with torch.no_grad():
                if batch.num_tokens:
                    logits, _ = self.gate(snapshot)
                    _, ids = self.router.select_logical_experts(snapshot, logits)
                else:
                    ids = torch.empty(
                        (0, self.router.top_k),
                        dtype=torch.int32,
                        device=residual.device,
                    )
                counts = count_expert_tokens(ids, self.router.global_num_experts)
            cpu_counts = None
            if batch.coordinator is not None and batch.coordinator.migrator is not None:
                cpu_counts = batch.coordinator.migrator.prediction_cpu
                cpu_counts.copy_(counts, non_blocking=True)
            ready = torch.cuda.Event(enable_timing=True)
            ready.record()
        self.pending = FreeBalancePrediction(
            self.layer_idx,
            self.moe_layer_idx,
            batch.rank,
            batch.num_tokens,
            counts,
            ids,
            start,
            ready,
            cpu_counts,
        )
        self.batch = batch
        self.actual_start = batch.actual_start if actual_start is None else actual_start
        if batch.coordinator is not None:
            batch.coordinator.aggregate_prediction(self.pending, batch)
        return self.pending

    def record_actual(self, topk_ids: torch.Tensor) -> None:
        if self.pending is None:
            return
        assert self.batch is not None and self.stream is not None
        p, batch = self.pending, self.batch
        stop = self.actual_start + p.num_tokens
        assert stop <= topk_ids.shape[0]
        actual = topk_ids[self.actual_start : stop].clone()
        actual_ready = torch.cuda.Event()
        actual_ready.record()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(actual_ready)
            actual.record_stream(self.stream)
            counts = count_expert_tokens(actual, self.router.global_num_experts)
            total = counts.sum().clamp_min(1)
            count_error = (p.expert_counts - counts).abs().sum().float() / total
            hits = (p.topk_ids.unsqueeze(2) == actual.unsqueeze(1)).any(dim=2)
            topk_hit = hits.sum().float() / total
            errors = torch.stack((count_error, topk_hit))
            workload = None
            if batch.coordinator is not None:
                workload = batch.workloads[-1]
                if batch.coordinator.migrator is not None:
                    batch.coordinator.migrator.schedule_actual(
                        workload, counts, hits.sum()
                    )
                else:
                    batch.coordinator.aggregate_actual(workload, counts, hits.sum())
            ready = torch.cuda.Event()
            ready.record()
        batch.observations.append(
            FreeBalanceObservation(p, counts, errors, ready, workload)
        )
        self.pending = None
        self.batch = None


@dataclass(frozen=True, slots=True)
class FreeBalanceContext:
    batch_id: int
    tokens_across_ranks: tuple[int, ...]
    placements: tuple[FreeBalancePlacement, ...]
    budget: FreeBalanceBudget


@dataclass(slots=True)
class FreeBalanceWorkload:
    context: FreeBalanceContext
    placement: FreeBalancePlacement
    expert_counts: torch.Tensor
    ready_event: torch.cuda.Event
    actual_counts: torch.Tensor | None = None
    errors: torch.Tensor | None = None
    cpu_counts: torch.Tensor | None = None


class FreeBalanceCoordinator:
    """Ordered host agreement and GPU statistics on an isolated EPLB group."""

    def __init__(
        self,
        placements: tuple[FreeBalancePlacement, ...],
        device: torch.device,
        group: "GroupCoordinator | None" = None,
    ) -> None:
        self.group = group
        self.device = device
        self.rank = group.rank_in_group if group is not None else 0
        self.world_size = group.world_size if group is not None else 1
        self.placements = tuple(
            FreeBalancePlacement(
                p.layer_idx,
                p.moe_layer_idx,
                p.version,
                p.physical_to_logical.detach().cpu().clone(),
            )
            for p in placements
        )
        self.batch_id = 0
        self.active_batch: FreeBalanceBatch | None = None
        self.next_layer = 0
        self.completed_layers = 0
        self.stream: torch.cuda.Stream | None = None
        self.migrator = None

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        device: torch.device,
        *,
        migrate: bool = False,
        communicator: str = "torch_nccl",
    ) -> "FreeBalanceCoordinator":
        from vllm.distributed.parallel_state import get_eplb_group

        group = get_eplb_group()
        local_layers = []
        routed_layers = []
        for module in model.modules():
            observer = getattr(module, "freebalance_observer", None)
            if not isinstance(observer, FreeBalanceObserver):
                continue
            # Routers also reference the observer; only decoder layers own mlp.
            if not hasattr(module, "mlp"):
                continue
            experts = module.mlp.experts.routed_experts
            routed_layers.append(experts)
            expert_map = experts.expert_map
            if expert_map is None:
                ids = list(range(experts.global_num_experts))
            else:
                mapping = expert_map.cpu()
                ids = torch.where(mapping >= 0)[0]
                ids = ids[torch.argsort(mapping[ids])].tolist()
            local_layers.append(
                (
                    observer.layer_idx,
                    observer.moe_layer_idx,
                    experts.global_num_experts,
                    ids,
                )
            )
        gathered = [None] * group.world_size
        if group.world_size > 1:
            dist.all_gather_object(gathered, local_layers, group=group.cpu_group)
        else:
            gathered[0] = local_layers
        signatures = [
            [(layer, moe, count) for layer, moe, count, _ in layers]
            for layers in gathered
        ]
        if not local_layers or any(s != signatures[0] for s in signatures):
            raise ValueError("FreeBalance ranks disagree on the MoE layer topology.")
        placements = tuple(
            FreeBalancePlacement(
                layer,
                moe,
                0,
                torch.tensor(
                    [expert for layers in gathered for expert in layers[i][3]],
                    dtype=torch.int64,
                    device="cpu",
                ),
            )
            for i, (layer, moe, _, _) in enumerate(local_layers)
        )
        if any(
            sorted(p.physical_to_logical.tolist()) != list(range(local_layers[i][2]))
            for i, p in enumerate(placements)
        ):
            raise ValueError(
                "FreeBalance expert placement must cover every logical expert once."
            )
        coordinator = cls(placements, device, group)
        if migrate:
            from vllm.distributed.eplb.freebalance_migration import FreeBalanceMigrator

            coordinator.migrator = FreeBalanceMigrator(
                coordinator, routed_layers, communicator=communicator
            )
            model.freebalance_coordinator = coordinator
        return coordinator

    def _agree(self, phase: int, values: list[int]) -> torch.Tensor:
        # Fixed-width headers detect differing phases before any GPU collective.
        local = torch.tensor(
            [phase, *values, *([-1] * (7 - len(values)))],
            dtype=torch.int64,
            device="cpu",
        )
        if self.world_size == 1:
            headers = local.unsqueeze(0)
        else:
            gathered = [torch.empty_like(local) for _ in range(self.world_size)]
            dist.all_gather(gathered, local, group=self.group.cpu_group)
            headers = torch.stack(gathered)
        if not torch.all(headers[:, 0] == headers[0, 0]):
            raise RuntimeError("FreeBalance collective phase mismatch.")
        return headers[:, 1 : 1 + len(values)]

    def begin_batch(
        self,
        num_tokens: int,
        pure_prefill: bool,
        *,
        ready: bool = True,
        actual_start: int = 0,
        budget: FreeBalanceBudget | None = None,
    ) -> FreeBalanceBatch | None:
        descriptor = [
            (p.layer_idx, p.moe_layer_idx, p.version, p.physical_to_logical.tolist())
            for p in self.placements
        ]
        signature = int.from_bytes(
            hashlib.sha256(json.dumps(descriptor).encode()).digest()[:8], "big"
        ) & ((1 << 63) - 1)
        headers = self._agree(
            0,
            [
                self.batch_id,
                num_tokens,
                int(pure_prefill or num_tokens == 0),
                int(ready),
                signature,
                int(self.active_batch is None),
            ],
        )
        if (
            not torch.all(headers[:, 0] == headers[0, 0])
            or not torch.all(headers[:, 4] == headers[0, 4])
            or not bool(headers[:, 5].all())
        ):
            raise RuntimeError("FreeBalance batch or placement version mismatch.")
        self.batch_id += 1
        tokens = tuple(headers[:, 1].tolist())
        if (
            not all(headers[:, 2].tolist())
            or not all(headers[:, 3].tolist())
            or not sum(tokens)
        ):
            return None
        if self.migrator is not None and max(tokens) < 16384:
            # Measured small-window overhead exceeds the available attention slack.
            self.migrator.record_batch_rejected(self.batch_id - 1, tokens)
            return None
        if budget is None:
            budget = FreeBalanceBudget(
                (0.0,) * self.world_size,
                tuple((0.0,) * self.world_size for _ in range(self.world_size)),
            )
        valid = (
            len(budget.rank_ms) == self.world_size
            and len(budget.link_ms) == self.world_size
            and all(len(row) == self.world_size for row in budget.link_ms)
            and all(
                math.isfinite(v) and v >= 0
                for v in (*budget.rank_ms, *(v for row in budget.link_ms for v in row))
            )
        )
        if not bool(self._agree(1, [int(valid)])[:, 0].all()):
            raise ValueError(
                "FreeBalance budgets must be finite nonnegative rank/link tables."
            )
        values = torch.tensor(
            [*budget.rank_ms, *(v for row in budget.link_ms for v in row)],
            dtype=torch.float64,
            device="cpu",
        )
        if self.world_size > 1:
            dist.all_reduce(values, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        n = self.world_size
        shared_budget = FreeBalanceBudget(
            tuple(values[:n].tolist()),
            tuple(tuple(row) for row in values[n:].reshape(n, n).tolist()),
        )
        context = FreeBalanceContext(
            headers[0, 0].item(),
            tokens,
            tuple(
                FreeBalancePlacement(
                    p.layer_idx,
                    p.moe_layer_idx,
                    p.version,
                    p.physical_to_logical.clone(),
                )
                for p in self.placements
            ),
            shared_budget,
        )
        batch = FreeBalanceBatch(
            num_tokens, self.rank, actual_start, context=context, coordinator=self
        )
        self.active_batch = batch
        self.next_layer = 0
        self.completed_layers = 0
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=self.device)
        if self.migrator is not None:
            self.migrator.begin_batch(batch)
        return batch

    def skip_layer(self, observer, batch):
        if (
            self.active_batch is not batch
            or self.next_layer != observer.moe_layer_idx
            or self.next_layer != self.completed_layers
        ):
            raise RuntimeError("FreeBalance skipped layer order mismatch")
        self.next_layer += 1
        self.completed_layers += 1
        batch.skipped_layers += 1
        self.migrator.record_skipped(observer, batch)

    def aggregate_prediction(self, prediction, batch):
        if self.migrator is not None:
            self.migrator.schedule(prediction, batch)
            return None
        return self._aggregate_prediction_sync(prediction, batch)

    def _aggregate_prediction_sync(
        self, prediction: FreeBalancePrediction, batch: FreeBalanceBatch
    ) -> FreeBalanceWorkload:
        context = batch.context
        assert context is not None
        expected = (
            self.placements[self.next_layer]
            if self.next_layer < len(self.placements)
            else None
        )
        valid = (
            self.active_batch is batch
            and self.next_layer == self.completed_layers
            and expected is not None
            and prediction.layer_idx == expected.layer_idx
            and prediction.moe_layer_idx == expected.moe_layer_idx
            and prediction.rank == self.rank
            and prediction.num_tokens == context.tokens_across_ranks[self.rank]
            and prediction.expert_counts.ndim == 1
            and prediction.expert_counts.numel() == expected.physical_to_logical.numel()
            and prediction.expert_counts.dtype == torch.int64
        )
        headers = self._agree(
            2,
            [
                context.batch_id,
                self.next_layer,
                prediction.layer_idx,
                prediction.moe_layer_idx,
                int(valid),
            ],
        )
        if not bool(headers[:, -1].all()) or not torch.all(headers == headers[0]):
            raise RuntimeError("FreeBalance layer or batch order mismatch.")
        assert self.stream is not None and expected is not None
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(prediction.ready_event)
            cpu_counts = None
            if self.migrator is not None:
                # Small E-vector SUM on the host avoids competing for attention SMs.
                # The producer queued the pinned copy before attention. Waiting
                # here must not enqueue a late copy behind attention work.
                assert prediction.cpu_counts is not None
                with gpu_sync_allowed():
                    prediction.ready_event.synchronize()
                cpu_counts = prediction.cpu_counts.clone()
                if self.world_size > 1:
                    dist.all_reduce(cpu_counts, group=self.group.cpu_group)
                counts = cpu_counts.to(self.device)
            else:
                counts = prediction.expert_counts.clone()
                if self.world_size > 1:
                    dist.all_reduce(counts, group=self.group.device_group)
            ready = torch.cuda.Event()
            ready.record()
        workload = FreeBalanceWorkload(
            context, context.placements[self.next_layer], counts, ready
        )
        workload.cpu_counts = cpu_counts
        batch.workloads.append(workload)
        self.next_layer += 1
        return workload

    def aggregate_actual(
        self, workload: FreeBalanceWorkload, counts: torch.Tensor, hits: torch.Tensor
    ) -> None:
        assert self.stream is not None
        batch = self.active_batch
        valid = (
            batch is not None
            and batch.context is workload.context
            and batch.workloads[-1] is workload
            and self.completed_layers + 1 == self.next_layer
            and counts.numel() == workload.expert_counts.numel()
            and workload.actual_counts is None
        )
        headers = self._agree(
            3,
            [
                workload.context.batch_id,
                workload.placement.layer_idx,
                self.completed_layers,
                int(valid),
            ],
        )
        if not bool(headers[:, -1].all()) or not torch.all(headers == headers[0]):
            raise RuntimeError("FreeBalance actual statistics order mismatch.")
        # Called on the same statistics stream, after the prediction reduction.
        packed = torch.cat((counts, hits.reshape(1).to(torch.int64)))
        cpu_counts = None
        if self.migrator is not None:
            staging = self.migrator.actual_cpu
            staging.copy_(packed, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record()
            with gpu_sync_allowed():
                copied.synchronize()
            cpu_packed = staging.clone()
            if self.world_size > 1:
                dist.all_reduce(cpu_packed, group=self.group.cpu_group)
            packed = cpu_packed.to(self.device)
            cpu_counts = cpu_packed[:-1]
        elif self.world_size > 1:
            dist.all_reduce(packed, group=self.group.device_group)
        workload.actual_counts = packed[:-1]
        total = packed[:-1].sum().clamp_min(1)
        count_error = (workload.expert_counts - packed[:-1]).abs().sum().float() / total
        workload.errors = torch.stack((count_error, packed[-1].float() / total))
        workload.ready_event = torch.cuda.Event()
        workload.ready_event.record()
        self.completed_layers += 1
        if self.migrator is not None:
            self.migrator.record_actual(workload.actual_counts, cpu_counts)

    def finish_batch(self, batch: FreeBalanceBatch) -> None:
        if self.migrator is not None:
            self.migrator.drain_actual()
        valid = (
            self.active_batch is batch
            and self.next_layer == len(self.placements)
            and self.completed_layers == len(self.placements)
            and len(batch.observations) + batch.skipped_layers == len(self.placements)
            and all(w.actual_counts is not None for w in batch.workloads)
        )
        if not bool(self._agree(4, [int(valid)])[:, 0].all()):
            raise RuntimeError("FreeBalance forward did not complete all MoE layers.")
        # Keep results independent of the next forward's storage and stream use.
        with gpu_sync_allowed():
            for workload in batch.workloads:
                workload.ready_event.synchronize()
        self.active_batch = None
