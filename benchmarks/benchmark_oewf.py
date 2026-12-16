# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real eager Qwen3 DP+EP experiment, not published CascadeEP engine results.

Run through torchrun on 2 or 4 idle CUDA GPUs. Each input JSONL row is one DP
source prompt; consecutive rows form a group. All modes share model, placement,
streams, buffer and launch threshold. Prediction/coordination/copy costs are
included. Only an unchunked prefill is optimized; decode stays native vLLM.
"""

import argparse
import json
import os
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from vllm import LLM, SamplingParams
from vllm.distributed import get_ep_group
from vllm.distributed.eplb.oewf import OewfRuntime
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.utils.gpu_sync_debug import gpu_sync_allowed


def install(model, buffer_experts, early_experts):
    model.oewf_runtime = OewfRuntime(model, buffer_experts, early_experts)
    return len(model.oewf_runtime.blocks)


def configure(model, mode, lengths, attention):
    model.oewf_runtime.configure(mode, lengths, attention)


def collect(model):
    runtime = model.oewf_runtime
    with gpu_sync_allowed():
        attention = [start.elapsed_time(end) for start, end in runtime.native_attention]
    layers = runtime.records.copy()
    with gpu_sync_allowed():
        for index, start, end in runtime.native_layer_events:
            layers.append(
                dict(
                    layer=index,
                    mode="native",
                    gpu_layer_ms=start.elapsed_time(end),
                    claimed_assignments=0,
                    bytes_fetched=0,
                )
            )
    return dict(layers=layers, attention=attention)


def profile(model):
    runtime = model.oewf_runtime
    block = runtime.blocks[0].original
    weights = block.experts.routed_experts
    device = weights.w13_weight.device
    generator = torch.Generator(device=device).manual_seed(19)
    local_experts = torch.where(weights.expert_map >= 0)[0]
    points = [(0, 0.0)]
    for tokens in (128, 512, 2048):
        hidden = torch.randn(
            (tokens, weights.w13_weight.shape[-1]),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        ids = local_experts[
            torch.randint(
                len(local_experts),
                (tokens, block.experts.router.top_k),
                device=device,
                generator=generator,
            )
        ].to(torch.int32)
        topw = torch.full_like(ids, 1 / ids.shape[1], dtype=torch.float32)
        times = []
        for repeat in range(4):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            fused_experts(
                hidden,
                weights.w13_weight,
                weights.w2_weight,
                topw,
                ids,
                global_num_experts=block.n_routed_experts,
                expert_map=weights.expert_map,
            )
            end.record()
            with gpu_sync_allowed():
                end.synchronize()
            if repeat:
                times.append(start.elapsed_time(end))
        points.append((tokens * ids.shape[1], float(np.median(times))))
    runtime.ffn_profile = points
    throughput = [n / ms for n, ms in points[1:]]
    peak = max(throughput)
    runtime.threshold = next(
        n for (n, _), eta in zip(points[1:], throughput) if eta >= 0.90 * peak
    )
    # All ranks participate in every pair's first NCCL call.
    transfer_samples = []
    with torch.cuda.stream(runtime.transfer_stream):
        for (a, b), group in runtime.links.items():
            if runtime.rank not in (a, b):
                continue
            values = torch.ones(1, device=device)
            dist.all_reduce(values, group=group)
            for repeat in range(4):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for src, dst in zip(
                    (weights.w13_weight, weights.w2_weight), runtime.buffers
                ):
                    op = (
                        dist.P2POp(dist.isend, src[0], b, group=group)
                        if runtime.rank == a
                        else dist.P2POp(dist.irecv, dst[0], a, group=group)
                    )
                    work = dist.batch_isend_irecv([op])[0]
                    work.wait()
                end.record()
                with gpu_sync_allowed():
                    end.synchronize()
                if repeat:
                    transfer_samples.append(start.elapsed_time(end))
    local_ms = max(transfer_samples)
    all_ms = runtime.exchange([local_ms])
    runtime.transfer_ms = float(all_ms.max())
    # A shared conservative throughput table prevents inconsistent admission.
    table = runtime.exchange([ms for _, ms in points])
    runtime.ffn_profile = [
        (n, float(np.maximum.accumulate(table.max(axis=0))[i]))
        for i, (n, _) in enumerate(points)
    ]
    thresholds = runtime.exchange([runtime.threshold])
    runtime.threshold = int(thresholds.max())
    return dict(
        ffn_profile=runtime.ffn_profile,
        launch_threshold=runtime.threshold,
        transfer_one_expert_ms=runtime.transfer_ms,
        bytes_per_expert=sum(t[0].numel() * t.element_size() for t in runtime.buffers),
    )


def output_values(outputs):
    return [
        dict(
            token_ids=list(o.outputs[0].token_ids),
            logprobs=[
                {str(k): v.logprob for k, v in step.items()}
                for step in o.outputs[0].logprobs
            ],
        )
        for o in outputs
    ]


def compare(reference, candidate):
    if len(reference) != len(candidate):
        return False, float("inf")
    worst = 0.0
    for a, b in zip(reference, candidate):
        if a["token_ids"] != b["token_ids"]:
            return False, float("inf")
        for x, y in zip(a["logprobs"], b["logprobs"]):
            if x.keys() != y.keys():
                return False, float("inf")
            for token in x:
                worst = max(worst, abs(x[token] - y[token]))
    # Fixed before measurement, not widened on failure.
    return worst <= 0.05, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-jsonl", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[256, 2048])
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--verify-decode-tokens", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument(
        "--modes", nargs="+", choices=OewfRuntime.MODES, default=list(OewfRuntime.MODES)
    )
    parser.add_argument("--buffer-experts", type=int, default=4)
    parser.add_argument("--early-experts", type=int, default=2)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if world not in (2, 4) or args.repeats < 1 or args.warmups < 1:
        parser.error("Require 2/4 ranks, positive repeats and warmups")
    if args.input_jsonl:
        rows = [json.loads(line) for line in args.input_jsonl.read_text().splitlines()]
        if len(rows) < world * args.groups:
            parser.error("Not enough input rows")
        groups = [rows[i * world : (i + 1) * world] for i in range(args.groups)]
    else:
        if len(args.lengths) != world or min(args.lengths) < 1:
            parser.error("--lengths requires one positive token length per rank")
        groups = [
            [
                dict(prompt_token_ids=[1 + (j % 100) for j in range(n)])
                for n in args.lengths
            ]
            for _ in range(args.groups)
        ]
    for group in groups:
        for row in group:
            if not row.get("prompt_token_ids") or any(
                type(t) is not int or t < 0 for t in row["prompt_token_ids"]
            ):
                parser.error("Input rows require nonnegative integer token IDs")
    max_length = max(len(row["prompt_token_ids"]) for g in groups for row in g)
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
        max_model_len=max_length + max(16, args.verify_decode_tokens),
        max_num_seqs=1,
        max_num_batched_tokens=max_length,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kernel_config={"moe_backend": "triton", "enable_jit_warmup": False},
    )
    control = get_ep_group().cpu_group
    llm.apply_model(
        lambda model: install(model, args.buffer_experts, args.early_experts)
    )
    calibration = llm.apply_model(profile)[0]
    records = []
    decode_verification = []
    params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, logprobs=5)
    try:
        for group_id, group in enumerate(groups):
            lengths = [len(row["prompt_token_ids"]) for row in group]
            prompt = {"prompt_token_ids": group[rank]["prompt_token_ids"]}
            reference = None
            attention = []
            for _ in range(args.warmups):
                llm.apply_model(
                    partial(configure, mode="native", lengths=lengths, attention=None)
                )
                reference = output_values(
                    llm.generate([prompt], params, use_tqdm=False)
                )
                torch.cuda.synchronize()
                timing = llm.apply_model(collect)[0]
                attention.append(float(np.median(timing["attention"])))
            local_attn = float(np.median(attention))
            attn_profile = [None] * world
            dist.all_gather_object(attn_profile, local_attn, group=control)
            for mode in args.modes:
                for _ in range(args.warmups):
                    llm.apply_model(
                        partial(
                            configure,
                            mode=mode,
                            lengths=lengths,
                            attention=attn_profile,
                        )
                    )
                    llm.generate([prompt], params, use_tqdm=False)
            schedule = [
                (repeat, mode) for repeat in range(args.repeats) for mode in args.modes
            ]
            random.Random(0).shuffle(schedule)
            for repeat, mode in schedule:
                llm.apply_model(
                    partial(
                        configure, mode=mode, lengths=lengths, attention=attn_profile
                    )
                )
                torch.cuda.synchronize()
                dist.barrier(group=control)
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                host_start = time.perf_counter()
                outputs = llm.generate([prompt], params, use_tqdm=False)
                end.record()
                torch.cuda.synchronize()
                host_ms = (time.perf_counter() - host_start) * 1000
                gpu_ms = start.elapsed_time(end)
                values = output_values(outputs)
                okay, error = compare(reference, values)
                timing = llm.apply_model(collect)[0]
                local = dict(
                    rank=rank,
                    output_match=okay,
                    max_logprob_error=error,
                    prefill_gpu_envelope_ms=gpu_ms,
                    offline_generate_one_token_ms=host_ms,
                    layers=timing["layers"],
                )
                gathered = [None] * world
                dist.all_gather_object(gathered, local, group=control)
                if not all(r["output_match"] for r in gathered):
                    raise AssertionError(f"Output differs from native vLLM: {gathered}")
                if mode != "native":
                    config = llm.llm_engine.vllm_config.model_config.hf_text_config
                    expected_assignments = sum(lengths) * config.num_experts_per_tok
                    if not all(
                        r["layers"]
                        and all(
                            layer["assignments"] == expected_assignments
                            for layer in r["layers"]
                        )
                        for r in gathered
                    ):
                        raise AssertionError("Incorrect global assignment counts")
                if rank == 0:
                    records.append(
                        dict(
                            group=group_id,
                            repeat=repeat,
                            mode=mode,
                            lengths=lengths,
                            ranks=gathered,
                            gpu_ms=max(r["prefill_gpu_envelope_ms"] for r in gathered),
                            offline_ms=max(
                                r["offline_generate_one_token_ms"] for r in gathered
                            ),
                        )
                    )
                    print(
                        json.dumps(
                            dict(
                                group=group_id,
                                repeat=repeat,
                                mode=mode,
                                gpu_ms=records[-1]["gpu_ms"],
                            )
                        ),
                        flush=True,
                    )
            if args.verify_decode_tokens > 1:
                verification_params = SamplingParams(
                    temperature=0,
                    max_tokens=args.verify_decode_tokens,
                    ignore_eos=True,
                    logprobs=5,
                )
                verified = []
                for verification_mode in ("native", "hybrid"):
                    llm.apply_model(
                        partial(
                            configure,
                            mode=verification_mode,
                            lengths=lengths,
                            attention=attn_profile,
                        )
                    )
                    verified.append(
                        output_values(
                            llm.generate([prompt], verification_params, use_tqdm=False)
                        )
                    )
                okay, error = compare(*verified)
                local = dict(
                    rank=rank,
                    output_match=okay,
                    max_logprob_error=error,
                    generated_tokens=args.verify_decode_tokens,
                )
                checks = [None] * world
                dist.all_gather_object(checks, local, group=control)
                if not all(check["output_match"] for check in checks):
                    raise AssertionError(f"Native decode verification failed: {checks}")
                if rank == 0:
                    decode_verification.append(dict(group=group_id, ranks=checks))
    finally:
        llm.apply_model(lambda model: model.oewf_runtime.close())
    if rank == 0:
        summary = {}
        for mode in args.modes:
            selected = [r for r in records if r["mode"] == mode]
            summary[mode] = dict(
                gpu_ms_median=float(np.median([r["gpu_ms"] for r in selected])),
                offline_ms_median=float(np.median([r["offline_ms"] for r in selected])),
                claimed_assignments=sum(
                    r["ranks"][0]["layers"][i]["claimed_assignments"]
                    for r in selected
                    for i in range(len(r["ranks"][0]["layers"]))
                ),
                bytes_fetched=sum(
                    r["ranks"][0]["layers"][i]["bytes_fetched"]
                    for r in selected
                    for i in range(len(r["ranks"][0]["layers"]))
                ),
            )
        result = dict(
            scope="Real native vLLM LLM integration; eager BF16 prototype using "
            "PyTorch/Gloo/NCCL/Triton, NOT published CascadeEP implementation. "
            "GPU envelope includes scheduler host gaps, prediction, dispatch, FFN, "
            "copy, ownership coordination and first-token sampling. "
            "Offline one-token generate latency is NOT serving p95 TTFT or throughput. "
            "No network/server arrival workload or original B200/FP4/DP8 reproduction.",
            model=args.model,
            calibration=calibration,
            summary=summary,
            records=records,
            decode_verification=decode_verification,
            publish_gate=dict(
                eligible=False,
                reason="No comparable published-engine serving measurement",
            ),
        )
        args.output_json.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
