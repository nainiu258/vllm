# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native LLM FreeBalance/EPLB prefill and decode comparison on idle GPUs.

Each mode must run in a fresh process so it starts from identical checkpoint
placement. GPU events bracket the actual decoder stack; decode excludes prefill,
embedding, LM head and sampling. Offline generate time is not serving TTFT/ITL.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from vllm import LLM, SamplingParams
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context
from vllm.utils.gpu_sync_debug import gpu_sync_allowed


def instrument(model):
    records = []
    state = {}

    def begin(module, inputs):
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        state["start"] = start
        state["tokens"] = inputs[1].shape[0]
        padding = get_forward_context().is_padding
        state["padding"] = padding.clone() if padding is not None else None
        metadata = get_forward_context().attn_metadata or {}
        item = next(iter(metadata.values()), None)
        query = getattr(item, "query_start_loc", None)
        state["queries"] = query.clone() if query is not None else None

    def end(module, inputs, output):
        stop = torch.cuda.Event(enable_timing=True)
        stop.record()
        records.append(
            (state["tokens"], state["padding"], state["queries"], state["start"], stop)
        )

    model.model.layers[0].register_forward_pre_hook(begin)
    model.model.layers[-1].register_forward_hook(end)
    model.freebalance_measurements = records


def collect(model):
    with gpu_sync_allowed():
        measured = []
        for tokens, padding, queries, start, end in model.freebalance_measurements:
            end.synchronize()
            if padding is not None:
                tokens = int((~padding).sum().item())
            query_lengths = (
                (queries[1:] - queries[:-1]).cpu().tolist()
                if queries is not None
                else [tokens]
            )
            phase = (
                "padding"
                if not tokens
                else "prefill_or_mixed"
                if max(query_lengths, default=0) > 1
                else "decode"
            )
            measured.append(
                dict(
                    tokens=tokens,
                    phase=phase,
                    query_lengths=query_lengths,
                    decoder_gpu_ms=start.elapsed_time(end),
                )
            )
    model.freebalance_measurements.clear()
    coordinator = getattr(model, "freebalance_coordinator", None)
    migrator = coordinator.migrator if coordinator else None
    migration = []
    calibration = None
    if migrator is not None:
        migration = migrator.records.copy()
        migrator.records.clear()
        calibration = getattr(migrator, "calibration", None)
        if calibration is not None:
            calibration = {
                **calibration,
                "writeback_profiles": [
                    {"key": list(key), "rank_cost_floor_ms": values.tolist()}
                    for key, values in migrator.commit_profiles.items()
                ],
                "concurrent_profiles": [
                    {
                        "key": list(key),
                        "links": [
                            {"ranks": list(pair), "samples": samples}
                            for pair, samples in profiles.items()
                        ],
                    }
                    for key, profiles in migrator.concurrent_profiles.items()
                ],
            }
    return dict(decoder=measured, migration=migration, calibration=calibration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--mode", choices=("off", "observe", "migrate", "eplb"), required=True
    )
    parser.add_argument(
        "--communicator", choices=("torch_nccl", "symm_mem"), default="torch_nccl"
    )
    parser.add_argument("--input-jsonl", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 8192])
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--chunk-tokens", type=int, default=8192)
    parser.add_argument("--decode-tokens", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--verify-fixed-swaps", action="store_true")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.60)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if args.profile_dir is not None and not args.profile_dir.is_dir():
        parser.error("profile-dir must already exist")
    if args.verify_fixed_swaps and (args.mode != "migrate" or args.batch_size != 1):
        parser.error("Fixed swap parity requires migrate mode")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if (
        min(
            args.groups,
            args.batch_size,
            args.chunk_tokens,
            args.decode_tokens,
            args.repeats,
            args.warmups,
        )
        < 1
    ):
        parser.error("All sizes and repetition counts must be positive")
    if args.input_jsonl:
        rows = [json.loads(line) for line in args.input_jsonl.read_text().splitlines()]
        if len(rows) < args.groups * world * args.batch_size:
            parser.error("Not enough JSONL rows for the requested DP groups")
        groups = [
            rows[i * world * args.batch_size : (i + 1) * world * args.batch_size]
            for i in range(args.groups)
        ]
    else:
        if len(args.lengths) != world * args.batch_size or min(args.lengths) < 2:
            parser.error("Require one prefill token length >=2 per rank")
        groups = [
            [
                dict(prompt_token_ids=[1 + i % 100 for i in range(n)])
                for n in args.lengths
            ]
            for _ in range(args.groups)
        ]
    max_len = max(len(r["prompt_token_ids"]) for g in groups for r in g)
    eplb = dict(
        freebalance_mode=args.mode if args.mode != "eplb" else "off",
        communicator=args.communicator,
    )
    if args.mode == "eplb":
        eplb.update(
            window_size=1, step_interval=1, use_async=True, num_redundant_experts=0
        )
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        enforce_eager=True,
        skip_tokenizer_init=True,
        seed=0,
        distributed_executor_backend="external_launcher",
        data_parallel_size=world,
        data_parallel_size_local=world,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        enable_eplb=args.mode == "eplb",
        eplb_config=eplb,
        max_model_len=max_len + args.decode_tokens + 8,
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=args.chunk_tokens,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kernel_config={"moe_backend": "triton", "enable_jit_warmup": False},
    )
    llm.apply_model(instrument)
    control = get_ep_group().cpu_group
    params = SamplingParams(
        temperature=0, max_tokens=args.decode_tokens, ignore_eos=True, logprobs=5
    )
    records = []
    warmup_records = []
    for index, group in enumerate(groups):
        prompts = [
            {"prompt_token_ids": row["prompt_token_ids"]}
            for row in group[rank * args.batch_size : (rank + 1) * args.batch_size]
        ]
        for warmup in range(args.warmups):
            if args.profile_dir is not None and warmup == 1:
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                ) as profiler:
                    llm.generate(prompts, params, use_tqdm=False)
                    torch.cuda.synchronize()
                profiler.export_chrome_trace(
                    str(args.profile_dir / f"{args.mode}_group{index}_rank{rank}.json")
                )
            else:
                llm.generate(prompts, params, use_tqdm=False)
                torch.cuda.synchronize()
            stats = llm.apply_model(collect)[0]
            gathered = [None] * world
            dist.all_gather_object(gathered, stats, group=control)
            if rank == 0:
                warmup_records.append(dict(group=index, warmup=warmup, ranks=gathered))
        for repeat in range(args.repeats):
            dist.barrier(group=control)
            gpu_start, gpu_end = (
                torch.cuda.Event(enable_timing=True) for _ in range(2)
            )
            gpu_start.record()
            start = time.perf_counter()
            outputs = llm.generate(prompts, params, use_tqdm=False)
            output = outputs[0].outputs[0]
            gpu_end.record()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            stats = llm.apply_model(collect)[0]
            prefill = [
                s["decoder_gpu_ms"]
                for s in stats["decoder"]
                if s["phase"] == "prefill_or_mixed"
            ]
            decode = [
                s["decoder_gpu_ms"] for s in stats["decoder"] if s["phase"] == "decode"
            ]
            local = dict(
                rank=rank,
                stats=stats,
                prefill_decoder_gpu_ms=sum(prefill),
                decode_decoder_gpu_ms=sum(decode),
                decode_steps=len(decode),
                decode_per_step_gpu_ms=decode,
                offline_generation_ms=elapsed,
                generation_gpu_envelope_ms=gpu_start.elapsed_time(gpu_end),
                batch_outputs=[
                    dict(
                        token_ids=list(o.outputs[0].token_ids),
                        logprobs=[
                            {str(token): v.logprob for token, v in step.items()}
                            for step in o.outputs[0].logprobs
                        ],
                    )
                    for o in outputs
                ],
                token_ids=list(output.token_ids),
                logprobs=[
                    {str(t): v.logprob for t, v in step.items()}
                    for step in output.logprobs
                ],
                allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(),
            )
            gathered = [None] * world
            dist.all_gather_object(gathered, local, group=control)
            if rank == 0:
                records.append(
                    dict(
                        group=index,
                        repeat=repeat,
                        mode=args.mode,
                        lengths=[len(r["prompt_token_ids"]) for r in group],
                        ranks=gathered,
                    )
                )
                print(
                    json.dumps(
                        dict(
                            group=index,
                            repeat=repeat,
                            mode=args.mode,
                            prefill_gpu_ms=max(
                                r["prefill_decoder_gpu_ms"] for r in gathered
                            ),
                            decode_gpu_ms=max(
                                r["decode_decoder_gpu_ms"] for r in gathered
                            ),
                        )
                    ),
                    flush=True,
                )
    fixed_swap_parity = []
    if args.verify_fixed_swaps:
        prompt = {"prompt_token_ids": groups[0][rank]["prompt_token_ids"]}
        for index in (
            0,
            llm.llm_engine.vllm_config.model_config.hf_text_config.num_hidden_layers
            // 2,
        ):
            reference = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]

            def swap(model, index=index):
                from vllm.distributed.eplb.freebalance import (
                    FreeBalanceBudget,
                    FreeBalancePlan,
                    FreeBalanceSwap,
                )

                c = model.freebalance_coordinator
                position = next(
                    i for i, p in enumerate(c.placements) if p.layer_idx == index
                )
                old = c.placements[position]
                slots = len(old.physical_to_logical) // world
                new = old.physical_to_logical.clone()
                new[0], new[slots] = new[slots].clone(), new[0].clone()
                budget = FreeBalanceBudget(
                    (100,) * world,
                    tuple(
                        tuple(100 if a != b else 0 for b in range(world))
                        for a in range(world)
                    ),
                )
                plan = FreeBalancePlan(old, budget, (FreeBalanceSwap(0, 0, 1, 0),), new)
                event = torch.cuda.Event()
                event.record()
                c.migrator.apply_fixed_plan(plan, event)
                return old.physical_to_logical.tolist(), new.tolist()

            maps = llm.apply_model(swap)[0]
            try:
                candidate = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
            finally:
                restored = llm.apply_model(swap)[0]
                assert restored[1] == maps[0]

            def communication(model):
                migrator = model.freebalance_coordinator.migrator
                sent = sum(b.returned_bytes for b in migrator.backends)
                dense = sum(b.dense_return_reference_bytes for b in migrator.backends)
                small_dense = sum(
                    b.small_dense_payload_bytes for b in migrator.backends
                )
                for backend in migrator.backends:
                    backend.returned_bytes = 0
                    backend.dense_return_reference_bytes = 0
                    backend.small_dense_payload_bytes = 0
                return sent, dense, small_dense

            returned_bytes, dense_return_reference_bytes, small_dense_payload_bytes = (
                llm.apply_model(communication)[0]
            )
            errors = [
                abs(a[k].logprob - b[k].logprob)
                for a, b in zip(reference.logprobs, candidate.logprobs)
                for k in a.keys() & b.keys()
            ]
            local = dict(
                rank=rank,
                layer=index,
                token_ids_equal=reference.token_ids == candidate.token_ids,
                top5_sets_equal=all(
                    a.keys() == b.keys()
                    for a, b in zip(reference.logprobs, candidate.logprobs)
                ),
                max_logprob_error=max(errors, default=0),
                returned_bytes=returned_bytes,
                dense_return_reference_bytes=dense_return_reference_bytes,
                small_dense_payload_bytes=small_dense_payload_bytes,
                tokens=list(candidate.token_ids),
            )
            checks = [None] * world
            dist.all_gather_object(checks, local, group=control)
            if rank == 0:
                fixed_swap_parity.append(dict(layer=index, ranks=checks))
    if rank == 0:
        prefill = [
            max(r["prefill_decoder_gpu_ms"] for r in row["ranks"]) for row in records
        ]
        decode = [
            max(r["decode_decoder_gpu_ms"] for r in row["ranks"]) for row in records
        ]
        result = dict(
            mode=args.mode,
            communicator=args.communicator,
            model=args.model,
            chunk_tokens=args.chunk_tokens,
            batch_size=args.batch_size,
            summary=dict(
                prefill_decoder_gpu_ms_median=float(np.median(prefill)),
                decode_decoder_gpu_ms_median=float(np.median(decode)),
            ),
            records=records,
            warmup_records=warmup_records,
            profiler_warmup=1 if args.profile_dir is not None else None,
            fixed_swap_parity=fixed_swap_parity,
            scope="Fresh checkpoint placement per mode; decoder GPU intervals include "
            "Layer prediction, statistics, planner, migration, commit and host gaps. "
            "Initial batch qualification and final reporting are outside the decoder "
            "interval; full generation GPU envelope includes those and sampling. "
            "Decode reported per step and cumulatively, excluding prefill, embedding, "
            "LM head and sampling. Offline generation is not serving TTFT or ITL. "
            "EPLB comparator uses window=1, interval=1, async=True, zero redundancy.",
        )
        args.output_json.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
