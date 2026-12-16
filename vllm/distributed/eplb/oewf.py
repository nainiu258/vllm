# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental eager BF16 OEWF runtime, not a CascadeEP reproduction.

A background coordinator dispatches ready sources, batches FFNs, fetches real
weights and commits ownership before submission. Native vLLM remains the decode
path. No CUDA kernels, permanent expert maps or model checkpoints are changed.
"""

import bisect
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from vllm import _custom_ops as ops
from vllm.distributed import get_ep_group
from vllm.distributed.eplb.freebalance import count_expert_tokens
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.models.qwen3_moe import Qwen3MoeSparseMoeBlock
from vllm.utils.gpu_sync_debug import gpu_sync_allowed


class RouteExperts(TritonExperts):
    """Keep weighted BF16 route rows until the original-owner reduction."""

    def _finalize_expert_output(self, expert_output, output, topk_ids, expert_map):
        valid = (topk_ids >= 0) & (expert_map[topk_ids.clamp_min(0)] >= 0)
        output.copy_(torch.where(valid.unsqueeze(-1), expert_output, 0))

    def routes(self, hidden, w1, w2, weights, ids, expert_map, global_experts):
        m, k = ids.shape
        d = hidden.shape[1]
        workspace1, workspace2, _ = self.workspace_shapes(
            m, w1.shape[1], d, k, global_experts, len(w1), None, MoEActivation.SILU
        )
        a = torch.empty(workspace1, dtype=hidden.dtype, device=hidden.device)
        b = torch.empty(workspace2, dtype=hidden.dtype, device=hidden.device)
        out = torch.empty((m, k, d), dtype=hidden.dtype, device=hidden.device)
        self.apply(
            out,
            hidden,
            w1,
            w2,
            weights,
            ids,
            MoEActivation.SILU,
            global_experts,
            expert_map,
            None,
            None,
            a,
            b,
            None,
            False,
        )
        return out


@dataclass
class Ownership:
    """One coordinator owns all pending source/expert units at a layer boundary."""

    placement: np.ndarray
    sources: int
    version: int = 0
    owner: np.ndarray = field(init=False)
    submitted: np.ndarray = field(init=False)

    def __post_init__(self):
        self.owner = np.tile(self.placement, (self.sources, 1))
        self.submitted = np.zeros_like(self.owner, dtype=bool)

    def claim(self, source, donor, helper, experts, version):
        if version != self.version:
            return False
        if any(
            self.submitted[source, e] or self.owner[source, e] != donor for e in experts
        ):
            return False
        self.owner[source, experts] = helper
        self.version += 1
        return True

    def submit(self, source, rank, experts):
        if any(
            self.submitted[source, e] or self.owner[source, e] != rank for e in experts
        ):
            raise RuntimeError("Duplicate submission or wrong assignment owner")
        self.submitted[source, experts] = True
        self.version += 1


@dataclass
class LayerJob:
    block: nn.Module
    index: int
    snapshot: torch.Tensor
    start: torch.cuda.Event
    snapshot_ready: torch.cuda.Event
    host_start: float
    inputs: tuple | None = None
    input_ready: torch.cuda.Event | None = None
    done: threading.Event = field(default_factory=threading.Event)
    result: torch.Tensor | None = None
    error: str | None = None


class OewfRuntime:
    MODES = ("native", "async", "original", "estimate", "early", "hybrid")

    def __init__(self, model, buffer_experts=4, early_experts=2, timeout=120):
        group = get_ep_group()
        self.rank = group.rank_in_group
        self.world = group.world_size
        if self.world not in (2, 4) or group.ranks != list(range(self.world)):
            raise ValueError("Prototype requires a single DP=EP group of 2 or 4 ranks")
        self.model = model
        self.device = next(model.parameters()).device
        self.buffer_experts = buffer_experts
        self.early_experts = early_experts
        if not 0 < early_experts <= buffer_experts:
            raise ValueError("Require 0 < early_experts <= buffer_experts")
        self.timeout = timeout
        self.mode = "native"
        self.active = False
        self.lengths = ()
        self.jobs = queue.Queue()
        self.pending = None
        self.records = []
        self.native_attention = []
        self.native_layer_events = []
        self.attention_profile = None
        self.ffn_profile = [(0, 0.0), (1, 1.0)]
        self.transfer_ms = float("inf")
        self.threshold = 1
        self.previous = None
        self.epoch = 0
        self.blocks = []
        self.route_backends = []
        self.hooks = []
        self.timing = {}
        timeout_delta = timedelta(seconds=timeout)
        self.control = dist.new_group(backend="gloo", timeout=timeout_delta)
        self.dispatch = dist.new_group(backend="nccl", timeout=timeout_delta)
        self.combine = dist.new_group(backend="nccl", timeout=timeout_delta)
        self.links = {}
        for a in range(self.world):
            for b in range(a + 1, self.world):
                self.links[a, b] = dist.new_group(
                    ranks=[a, b], backend="nccl", timeout=timeout_delta
                )
        self.predict_stream = torch.cuda.Stream(device=self.device)
        self.comm_stream = torch.cuda.Stream(device=self.device)
        self.compute_streams = [torch.cuda.Stream(device=self.device) for _ in range(2)]
        self.helper_stream = torch.cuda.Stream(device=self.device)
        self.transfer_stream = torch.cuda.Stream(device=self.device)
        self.buffers = None
        self.buffer_map = None
        for index, layer in enumerate(model.model.layers):
            if not isinstance(layer.mlp, Qwen3MoeSparseMoeBlock):
                raise ValueError("Prototype requires every decoder layer to be sparse")
            block = layer.mlp
            weights = block.experts.routed_experts
            if (
                block.tp_size != 1
                or block.is_sequence_parallel
                or block.shared_expert is not None
                or weights.w13_weight.dtype != torch.bfloat16
            ):
                raise ValueError("Only TP=1 BF16 Qwen3 routed experts are supported")
            wrapper = OewfBlock(block, self, index)
            layer.mlp = wrapper
            self.blocks.append(wrapper)
            self.route_backends.append(
                RouteExperts(weights.moe_config, FUSED_MOE_UNQUANTIZED_CONFIG)
            )
            self.hooks.append(
                layer.input_layernorm.register_forward_hook(self._start_hook(wrapper))
            )
        self._allocate_buffers(self.blocks[0])
        # Initialize communicators before timed forwards, not inside attention.
        with torch.cuda.device(self.device), torch.cuda.stream(self.comm_stream):
            probe = torch.zeros(1, device=self.device)
            dist.all_reduce(probe, group=self.dispatch)
            dist.all_reduce(probe, group=self.combine)
        self.comm_stream.synchronize()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _allocate_buffers(self, wrapper):
        w = wrapper.original.experts.routed_experts
        self.buffers = [
            torch.empty(
                (self.buffer_experts, *t.shape[1:]), dtype=t.dtype, device=t.device
            )
            for t in (w.w13_weight, w.w2_weight)
        ]
        self.buffer_map = torch.full(
            (w.global_num_experts,), -1, dtype=torch.int32, device=self.device
        )

    def _start_hook(self, wrapper):
        def hook(module, inputs, output):
            if not self.active:
                return
            residual = output[1] if isinstance(output, tuple) else inputs[0]
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self.timing[wrapper.index] = start
            if self.mode == "native":
                return
            if wrapper.index == 0:
                self.previous = None
            snapshot = residual[: self.lengths[self.rank]].detach().clone()
            ready = torch.cuda.Event()
            ready.record()
            job = LayerJob(
                wrapper.original,
                wrapper.index,
                snapshot,
                start,
                ready,
                time.perf_counter(),
            )
            self.pending = job
            self.jobs.put(job)

        return hook

    def configure(self, mode, lengths, attention_profile=None):
        if mode not in self.MODES or len(lengths) != self.world or min(lengths) < 1:
            raise ValueError("Unknown mode or incomplete/nonpositive prefill lengths")
        if self.pending is not None:
            raise RuntimeError("Cannot change configuration during a layer")
        self.mode = mode
        self.lengths = tuple(lengths)
        self.attention_profile = attention_profile
        self.records.clear()
        self.native_attention.clear()
        self.native_layer_events.clear()
        self.epoch += 1
        self.active = True

    def finish_layer(self, index):
        if index == len(self.blocks) - 1:
            self.active = False

    def exchange(self, values):
        t = torch.tensor(values, dtype=torch.float64, device="cpu")
        gathered = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(gathered, t, group=self.control)
        return np.stack([x.numpy() for x in gathered])

    def ffn_ms(self, assignments):
        if assignments <= 0:
            return 0.0
        xs, ys = zip(*self.ffn_profile)
        i = bisect.bisect_left(xs, assignments)
        if i == len(xs):
            return ys[-1] * assignments / xs[-1]
        if i == 0:
            return ys[0]
        return ys[i - 1] + (ys[i] - ys[i - 1]) * (assignments - xs[i - 1]) / (
            xs[i] - xs[i - 1]
        )

    def _worker(self):
        torch.cuda.set_device(self.device)
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                with torch.inference_mode(), gpu_sync_allowed():
                    self._execute(job)
            except Exception:
                job.error = traceback.format_exc()
            finally:
                job.done.set()

    def _execute(self, job):
        block = job.block
        with torch.cuda.stream(self.transfer_stream):
            self.buffer_map.fill_(-1)
        weights = block.experts.routed_experts
        experts = weights.global_num_experts
        local_map = weights.expert_map.detach().cpu().numpy()
        metadata = self.exchange([self.epoch, job.index, *self.lengths, *local_map])
        if not np.all(metadata[:, : self.world + 2] == metadata[0, : self.world + 2]):
            raise RuntimeError("OEWF layer/epoch/token mismatch")
        maps = metadata[:, self.world + 2 :].astype(np.int64)
        if not np.all((maps >= 0).sum(axis=0) == 1):
            raise RuntimeError("Placement must own every logical expert exactly once")
        placement = (maps >= 0).argmax(axis=0)
        ledger = Ownership(placement, self.world)
        predicted = None
        need_prediction = self.mode in ("estimate", "early", "hybrid")
        if need_prediction:
            with torch.cuda.stream(self.predict_stream):
                self.predict_stream.wait_event(job.snapshot_ready)
                job.snapshot.record_stream(self.predict_stream)
                logits, _ = block.gate(job.snapshot)
                _, ids = block.experts.router.select_logical_experts(
                    job.snapshot, logits
                )
                counts = count_expert_tokens(ids, experts)
                counts_cpu = counts.cpu()
            predicted = self.exchange(counts_cpu.tolist()).astype(np.int64)
        attn = np.array(self.attention_profile or [0.0] * self.world)
        expected = predicted.sum(axis=0) if predicted is not None else None
        if self.mode == "original" and self.previous is not None:
            expected_rank = self.previous
        elif expected is not None:
            expected_rank = np.bincount(
                placement, weights=expected, minlength=self.world
            )
        else:
            expected_rank = np.zeros(self.world)
        payloads = {}
        counts_by_source = np.zeros((self.world, experts), dtype=np.int64)
        seen = set()
        outputs = {}
        submitted = np.zeros((self.world, self.world), dtype=bool)
        launched_events = []
        helper_events = []
        local_busy_ms = 0.0
        launch_round = 0
        transfer = None
        pair = None
        fetched = []
        fetch_rounds = 0
        corrected = False
        transferred = 0
        bytes_fetched = 0
        byte_per_expert = sum(t[0].numel() * t.element_size() for t in self.buffers)
        fetch_start_ms = None
        fetch_ready_ms = None
        early = self.mode in ("early", "hybrid")

        # One protected link at a time; early prefix shares the same total buffer.
        def fetch(helper, donor, chosen):
            nonlocal transfer, fetched, fetch_rounds, bytes_fetched, fetch_start_ms
            if not chosen:
                return
            slot_start = len(fetched)
            chosen = chosen[: self.buffer_experts - slot_start]
            if not chosen:
                return
            if fetch_start_ms is None:
                fetch_start_ms = (time.perf_counter() - job.host_start) * 1000
            fetch_rounds += 1
            fetched.extend(chosen)
            bytes_fetched += len(chosen) * byte_per_expert
            link = self.links[tuple(sorted((helper, donor)))]
            with torch.cuda.stream(self.transfer_stream):
                for slot, expert in enumerate(chosen, start=slot_start):
                    if self.rank == donor:
                        for tensor in (weights.w13_weight, weights.w2_weight):
                            work = dist.batch_isend_irecv(
                                [
                                    dist.P2POp(
                                        dist.isend,
                                        tensor[int(maps[donor, expert])],
                                        helper,
                                        group=link,
                                    )
                                ]
                            )[0]
                            work.wait()
                    elif self.rank == helper:
                        for tensor in self.buffers:
                            work = dist.batch_isend_irecv(
                                [
                                    dist.P2POp(
                                        dist.irecv, tensor[slot], donor, group=link
                                    )
                                ]
                            )[0]
                            work.wait()
                        self.buffer_map[expert] = slot
                transfer = torch.cuda.Event()
                transfer.record()

        def select(helper, donor, counts, budget):
            candidates = np.flatnonzero((placement == donor) & (counts > 0))
            order = sorted(candidates.tolist(), key=lambda e: (-int(counts[e]), e))
            return [e for e in order if e not in fetched][:budget]

        if early and predicted is not None and job.index > 0:
            helper = int(np.argmin(attn))
            completion = attn + np.array([self.ffn_ms(n) for n in expected_rank])
            donor = max(
                (r for r in range(self.world) if r != helper),
                key=lambda r: completion[r],
            )
            budget = self.early_experts
            # No artificial delays or assumed instantaneous copies.
            if completion[donor] > completion[
                helper
            ] and self.transfer_ms * budget < max(attn[donor], attn[helper]):
                pair = (helper, donor)
                fetch(helper, donor, select(helper, donor, predicted[helper], budget))
        last_progress = time.perf_counter()
        while True:
            ready = bool(job.input_ready is not None and job.input_ready.query())
            weight_ready = bool(transfer is not None and transfer.query())
            status = self.exchange(
                [
                    int(ready),
                    int(weight_ready),
                    local_busy_ms,
                    *submitted[:, self.rank].astype(int),
                ]
            )
            # Submission and ownership commits occur only at these joint epochs.
            for rank in range(self.world):
                for source in range(self.world):
                    if status[rank, source + 3] and not submitted[source, rank]:
                        owned = np.flatnonzero(
                            (ledger.owner[source] == rank)
                            & (counts_by_source[source] > 0)
                            & (~ledger.submitted[source])
                        )
                        ledger.submit(source, rank, owned.tolist())
                        submitted[source, rank] = True
            globally_submitted = bool(status[:, 3:].all())
            new_sources = [
                s for s in range(self.world) if status[s, 0] and s not in seen
            ]
            for source in new_sources:
                n = self.lengths[source]
                with torch.cuda.stream(self.comm_stream):
                    if source == self.rank:
                        self.comm_stream.wait_event(job.input_ready)
                        tensors = [t[:n].contiguous() for t in job.inputs]
                    else:
                        tensors = [
                            torch.empty(
                                (n, weights.w13_weight.shape[-1]),
                                dtype=torch.bfloat16,
                                device=self.device,
                            ),
                            torch.empty(
                                (n, block.experts.router.top_k),
                                dtype=torch.float32,
                                device=self.device,
                            ),
                            torch.empty(
                                (n, block.experts.router.top_k),
                                dtype=torch.int32,
                                device=self.device,
                            ),
                        ]
                    for tensor in tensors:
                        dist.broadcast(tensor, src=source, group=self.dispatch)
                    event = torch.cuda.Event()
                    event.record()
                    # Coordinator needs exact counts, not predicted ownership.
                    actual_counts = (
                        count_expert_tokens(tensors[2], experts).cpu().numpy()
                    )
                payloads[source] = (*tensors, event)
                counts_by_source[source] = actual_counts
                seen.add(source)
            if new_sources:
                last_progress = time.perf_counter()
            if (
                pair is None
                and (not early or self.mode == "hybrid")
                and job.index > 0
                and self.mode != "async"
            ):
                helpers = sorted(seen, key=lambda r: attn[r])
                donors = [r for r in range(self.world) if r not in seen]
                if helpers and donors:
                    helper = helpers[0]
                    elapsed = (time.perf_counter() - job.host_start) * 1000
                    donor = max(
                        donors,
                        key=lambda r: (
                            max(0, attn[r] - elapsed) + self.ffn_ms(expected_rank[r])
                        ),
                    )
                    pair = (helper, donor)
                    # Original OEWF uses real helper routing for expert ranking.
                    fetch(
                        helper,
                        donor,
                        select(
                            helper, donor, counts_by_source[helper], self.buffer_experts
                        ),
                    )
            if pair is not None:
                helper, donor = pair
                weight_ready = bool(status[helper, 1])
                if weight_ready and fetch_ready_ms is None:
                    fetch_ready_ms = (time.perf_counter() - job.host_start) * 1000
                if weight_ready and helper in seen and not submitted[helper, donor]:
                    eligible = [
                        e
                        for e in fetched
                        if counts_by_source[helper, e] > 0
                        and ledger.owner[helper, e] == donor
                        and not ledger.submitted[helper, e]
                    ]
                    amount = int(counts_by_source[helper, eligible].sum())
                    pending = counts_by_source * (~ledger.submitted)
                    residual_rank = np.array(
                        [pending[ledger.owner == r].sum() for r in range(self.world)]
                    )
                    elapsed = (time.perf_counter() - job.host_start) * 1000
                    remaining = np.maximum(attn - elapsed, 0)
                    received_rank = np.bincount(
                        placement,
                        weights=counts_by_source.sum(axis=0),
                        minlength=self.world,
                    )
                    residual_rank += np.maximum(
                        expected_rank - received_rank, 0
                    ).astype(int)
                    busy = np.maximum(status[:, 2] - elapsed, 0)
                    old = np.maximum(remaining, busy) + np.array(
                        [self.ffn_ms(n) for n in residual_rank]
                    )
                    new = old.copy()
                    new[donor] = max(remaining[donor], busy[donor]) + self.ffn_ms(
                        residual_rank[donor] - amount
                    )
                    # Conservative serial helper invocation (alpha=1).
                    new[helper] += self.ffn_ms(amount)
                    if (
                        amount
                        and max(new[donor], new[helper]) + 0.01
                        < max(old[donor], old[helper])
                        and ledger.claim(
                            helper, donor, helper, eligible, ledger.version
                        )
                    ):
                        transferred += amount
                if (
                    self.mode == "hybrid"
                    and not corrected
                    and helper in seen
                    and (not fetched or weight_ready)
                ):
                    corrected = True
                    if (
                        not submitted[helper, donor]
                        and len(fetched) < self.buffer_experts
                    ):
                        fetch(
                            helper,
                            donor,
                            select(
                                helper,
                                donor,
                                counts_by_source[helper],
                                self.buffer_experts - len(fetched),
                            ),
                        )
            # Everybody computes the same ownership mutations before any launch.
            queue_count = sum(
                int(counts_by_source[s, ledger.owner[s] == self.rank].sum())
                for s in seen
                if not submitted[s, self.rank]
            )
            if queue_count >= self.threshold or len(seen) == self.world:
                sources = [s for s in sorted(seen) if not submitted[s, self.rank]]
                primary = []
                assisted = []
                for source in sources:
                    owned = np.flatnonzero(
                        (ledger.owner[source] == self.rank)
                        & (counts_by_source[source] > 0)
                        & (~ledger.submitted[source])
                    )
                    ledger.submit(source, self.rank, owned.tolist())
                    # Mark the whole fixed source/rank batch submitted, including empty.
                    submitted[source, self.rank] = True
                    if len(owned):
                        primary_ids = [e for e in owned if placement[e] == self.rank]
                        helper_ids = [e for e in owned if placement[e] != self.rank]
                        if primary_ids:
                            primary.append((source, primary_ids))
                        if helper_ids:
                            assisted.append((source, helper_ids))
                self._launch(
                    job,
                    payloads,
                    primary,
                    weights.w13_weight,
                    weights.w2_weight,
                    weights.expert_map,
                    self.compute_streams[launch_round % len(self.compute_streams)],
                    outputs,
                    launched_events,
                )
                self._launch(
                    job,
                    payloads,
                    assisted,
                    *self.buffers,
                    self.buffer_map,
                    self.helper_stream,
                    outputs,
                    helper_events,
                    transfer,
                )
                local_busy_ms = max(
                    local_busy_ms, (time.perf_counter() - job.host_start) * 1000
                ) + self.ffn_ms(queue_count)
                launch_round += 1
            if globally_submitted:
                break
            if time.perf_counter() - last_progress > self.timeout:
                raise TimeoutError("No progress in asynchronous OEWF layer")
        # Verify one and only one owner for every real token/expert unit.
        if not np.all(ledger.submitted[counts_by_source > 0]):
            raise RuntimeError("Missing expert assignments")
        self.previous = np.bincount(
            placement, weights=counts_by_source.sum(axis=0), minlength=self.world
        )
        with torch.cuda.stream(self.comm_stream):
            if transfer is not None:
                self.comm_stream.wait_event(transfer)
            for event in (*launched_events, *helper_events):
                self.comm_stream.wait_event(event)
            for source in range(self.world):
                n = self.lengths[source]
                k = block.experts.router.top_k
                d = weights.w13_weight.shape[-1]
                routes = torch.zeros(
                    (n, k, d), dtype=torch.bfloat16, device=self.device
                )
                assisted = (
                    torch.zeros_like(routes) if pair and source == pair[0] else None
                )
                for value, is_helper in outputs.get(source, []):
                    if is_helper:
                        assisted.add_(value)
                    else:
                        routes.add_(value)
                if pair is not None and source == pair[0] and transferred:
                    helper, donor = pair
                    link = self.links[tuple(sorted(pair))]
                    if self.rank == helper:
                        dist.batch_isend_irecv(
                            [dist.P2POp(dist.isend, assisted, donor, group=link)]
                        )[0].wait()
                    elif self.rank == donor:
                        returned = torch.empty_like(routes)
                        dist.batch_isend_irecv(
                            [dist.P2POp(dist.irecv, returned, helper, group=link)]
                        )[0].wait()
                        # Disjoint top-k slots: no additional rounding of partial sums.
                        routes.add_(returned)
                out = torch.empty((n, d), dtype=torch.bfloat16, device=self.device)
                ops.moe_sum(routes, out, payloads[source][2], weights.expert_map)
                dist.reduce(out, dst=source, group=self.combine)
                if source == self.rank:
                    result = out
            end = torch.cuda.Event(enable_timing=True)
            end.record()
        end.synchronize()
        job.result = result
        self.records.append(
            dict(
                layer=job.index,
                mode=self.mode,
                gpu_layer_ms=job.start.elapsed_time(end),
                assignments=int(counts_by_source.sum()),
                claimed_assignments=transferred,
                bytes_fetched=bytes_fetched,
                fetch_rounds=fetch_rounds,
                fetched_experts=len(fetched),
                fetch_start_ms=fetch_start_ms,
                fetch_ready_ms=fetch_ready_ms,
                ownership_version=ledger.version,
            )
        )

    def _launch(
        self,
        job,
        payloads,
        batches,
        w1,
        w2,
        expert_map,
        stream,
        outputs,
        events,
        weights_ready=None,
    ):
        if not batches:
            return
        with torch.cuda.stream(stream):
            if weights_ready is not None:
                stream.wait_event(weights_ready)
            inputs, weights, ids = [], [], []
            sizes = []
            for source, experts in batches:
                hidden, topw, topids, ready = payloads[source]
                stream.wait_event(ready)
                selected = torch.zeros(
                    job.block.n_routed_experts, dtype=torch.bool, device=self.device
                )
                selected[experts] = True
                masked = torch.where(selected[topids.long()], topids, -1)
                inputs.append(hidden)
                weights.append(topw)
                ids.append(masked)
                sizes.append(hidden.shape[0])
            out = self.route_backends[job.index].routes(
                torch.cat(inputs),
                w1,
                w2,
                torch.cat(weights),
                torch.cat(ids),
                expert_map,
                job.block.n_routed_experts,
            )
            for (source, _), part in zip(batches, out.split(sizes)):
                outputs.setdefault(source, []).append((part, weights_ready is not None))
            event = torch.cuda.Event()
            event.record()
            events.append(event)

    def close(self):
        if self.pending is not None:
            raise RuntimeError("Cannot close an active runtime")
        self.jobs.put(None)
        self.thread.join(timeout=self.timeout)
        if self.thread.is_alive():
            raise RuntimeError("Runtime thread did not stop")
        self.active = False
        for hook in self.hooks:
            hook.remove()
        for layer, wrapper in zip(self.model.model.layers, self.blocks):
            layer.mlp = wrapper.original
        self.model = None
        for group in (*self.links.values(), self.combine, self.dispatch, self.control):
            if group != dist.GroupMember.NON_GROUP_MEMBER:
                dist.destroy_process_group(group)


class OewfBlock(nn.Module):
    def __init__(self, original, runtime, index):
        super().__init__()
        self.original = original
        self.runtime = runtime
        self.index = index

    def forward(self, hidden_states):
        runtime = self.runtime
        if not runtime.active:
            return self.original(hidden_states)
        if runtime.mode == "native":
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            runtime.native_attention.append((runtime.timing[self.index], end))
            output = self.original(hidden_states)
            layer_end = torch.cuda.Event(enable_timing=True)
            layer_end.record()
            runtime.native_layer_events.append(
                (self.index, runtime.timing[self.index], layer_end)
            )
        else:
            job = runtime.pending
            if job is None or job.index != self.index:
                raise RuntimeError("Missing attention-before-MoE job")
            logits, _ = self.original.gate(hidden_states)
            topw, topids = self.original.experts.router.select_logical_experts(
                hidden_states, logits, topk_indices_dtype=torch.int32
            )
            job.inputs = (hidden_states.detach(), topw.detach(), topids.detach())
            ready = torch.cuda.Event()
            ready.record()
            job.input_ready = ready
            if not job.done.wait(runtime.timeout):
                raise TimeoutError("OEWF background worker did not complete")
            if job.error:
                runtime.pending = None
                raise RuntimeError(job.error)
            output = torch.zeros_like(hidden_states)
            output[: runtime.lengths[runtime.rank]].copy_(job.result)
            runtime.pending = None
        runtime.finish_layer(self.index)
        return output
