# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic, budget-constrained pure swaps of logical experts."""

from dataclasses import dataclass

import numpy as np
import torch

from vllm.distributed.eplb.freebalance import (
    FreeBalanceBudget,
    FreeBalancePlacement,
    FreeBalancePlan,
    FreeBalanceSwap,
)


@dataclass(frozen=True, slots=True)
class FreeBalanceCost:
    latency_ms: tuple[tuple[float, ...], ...]
    bytes_per_ms: tuple[tuple[float, ...], ...]
    writeback_ms: tuple[float, ...]
    transfer_floor_ms: tuple[tuple[float, ...], ...] | None = None


def collective_service_ms(entered_at, completed_at):
    return (completed_at - max(entered_at)) * 1000


def attention_interference_ms(baseline, observed, pair):
    indices = list(pair)
    delta = np.asarray(observed)[indices] - np.asarray(baseline)[indices]
    return max(0.0, float(delta.max()))


def rank_loads(counts, placement, ranks):
    slots = len(placement) // ranks
    return np.asarray(counts, dtype=np.int64)[placement].reshape(ranks, slots).sum(1)


def objective(loads, total):
    # Fixed scale-normalized variance: gamma = 1/max(total, 1).
    loads = np.asarray(loads, dtype=np.float64)
    return float(loads.max() + ((loads - loads.mean()) ** 2).sum() / max(total, 1))


def plan_swaps(
    counts,
    placement: FreeBalancePlacement,
    budget: FreeBalanceBudget,
    expert_bytes,
    cost: FreeBalanceCost,
    *,
    max_swaps: int | None = None,
) -> FreeBalancePlan:
    counts = np.asarray(counts, dtype=np.int64)
    old = placement.physical_to_logical.cpu().numpy()
    ranks = len(budget.rank_ms)
    if ranks < 1 or len(old) % ranks or sorted(old.tolist()) != list(range(len(old))):
        raise ValueError("Placement must be a permutation with equal rank slots")
    if counts.shape != old.shape or (counts < 0).any():
        raise ValueError("Counts must be nonnegative and cover every logical expert")
    sizes = np.asarray(expert_bytes)
    if sizes.shape != old.shape or (sizes <= 0).any():
        raise ValueError("Expert byte sizes must be positive")
    latency, bandwidth = np.asarray(cost.latency_ms), np.asarray(cost.bytes_per_ms)
    links = np.asarray(budget.link_ms)
    floor = (
        np.zeros_like(links)
        if cost.transfer_floor_ms is None
        else np.asarray(cost.transfer_floor_ms)
    )
    writeback = np.asarray(cost.writeback_ms)
    if any(t.shape != (ranks, ranks) for t in (latency, bandwidth, links, floor)):
        raise ValueError("Link costs and budgets must be square rank tables")
    if writeback.shape != (ranks,):
        raise ValueError("Writeback costs must have one value per rank")
    if any(
        not np.isfinite(t).all() or (t < 0).any()
        for t in (latency, bandwidth, links, floor, writeback, np.array(budget.rank_ms))
    ):
        raise ValueError("Costs and budgets must be finite nonnegative values")
    new = old.copy()
    loads = rank_loads(counts, new, ranks)
    slots = len(old) // ranks
    used = set()
    spent_rank = np.zeros(ranks)
    spent_link = np.zeros((ranks, ranks))
    swaps = []
    total = int(counts.sum())
    before = objective(loads, total)
    while max_swaps is None or len(swaps) < max_swaps:
        best = None
        current = objective(loads, total)
        for a in range(ranks):
            for b in range(a + 1, ranks):
                if bandwidth[a, b] <= 0 or bandwidth[b, a] <= 0:
                    continue
                aa = [i for i in range(a * slots, (a + 1) * slots) if i not in used]
                bb = [i for i in range(b * slots, (b + 1) * slots) if i not in used]
                if not aa or not bb:
                    continue
                i, j = np.meshgrid(aa, bb, indexing="ij")
                delta = counts[new[j]] - counts[new[i]]
                la, lb = loads[a] + delta, loads[b] - delta
                rest = np.delete(loads, [a, b]).max(initial=0)
                variance = ((loads - loads.mean()) ** 2).sum()
                variance = (
                    variance
                    - (loads[a] - loads.mean()) ** 2
                    - (loads[b] - loads.mean()) ** 2
                )
                after = np.maximum(np.maximum(la, lb), rest) + (
                    variance + (la - loads.mean()) ** 2 + (lb - loads.mean()) ** 2
                ) / max(total, 1)
                gain = current - after
                # Both direction budgets charge the full, conservative swap volume.
                duration = max(latency[a, b], latency[b, a]) + (
                    sizes[new[i]] + sizes[new[j]]
                ) / min(bandwidth[a, b], bandwidth[b, a])
                duration = np.maximum(duration, max(floor[a, b], floor[b, a]))
                valid = (
                    (gain > 1e-12)
                    & (spent_link[a, b] + duration <= links[a, b])
                    & (spent_link[b, a] + duration <= links[b, a])
                    & (spent_rank[a] + duration + writeback[a] <= budget.rank_ms[a])
                    & (spent_rank[b] + duration + writeback[b] <= budget.rank_ms[b])
                )
                if valid.any():
                    ix = int(np.argmax(np.where(valid, gain, -np.inf)))
                    candidate = (
                        -float(gain.flat[ix]),
                        a,
                        b,
                        int(i.flat[ix]),
                        int(j.flat[ix]),
                        float(duration.flat[ix]),
                    )
                    if best is None or candidate[:5] < best[:5]:
                        best = candidate
        if best is None:
            break
        _, a, b, i, j, duration = best
        left, right = new[i], new[j]
        new[i], new[j] = right, left
        loads[a] += counts[right] - counts[left]
        loads[b] += counts[left] - counts[right]
        used.update((i, j))
        spent_rank[a] += duration + writeback[a]
        spent_rank[b] += duration + writeback[b]
        spent_link[a, b] += duration
        spent_link[b, a] += duration
        swaps.append(FreeBalanceSwap(a, i % slots, b, j % slots))
    return FreeBalancePlan(
        placement,
        budget,
        tuple(swaps),
        torch.tensor(new, dtype=torch.int64, device="cpu"),
        before - objective(loads, total),
        tuple(spent_rank.tolist()),
        tuple(tuple(row) for row in spent_link.tolist()),
    )
