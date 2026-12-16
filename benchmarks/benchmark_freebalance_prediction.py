# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure local FreeBalance prediction quality, not serving speedup.

Run on one idle GPU selected with CUDA_VISIBLE_DEVICES. Compare off/observe
with identical model, token lengths, seeds and batching. The JSON captures
prediction GPU time and error, not end-to-end latency or migration savings.
"""

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from vllm import LLM, SamplingParams


def install_workload_trace(model):
    """Capture counts for offline OEWF analysis, not execution timing."""
    import torch

    from vllm.distributed.eplb.freebalance import count_expert_tokens
    from vllm.forward_context import get_forward_context

    layers = model.model.layers
    traces = []
    branch_counts = {}

    def predict_branch(layer, inputs):
        batch = get_forward_context().additional_kwargs.get("freebalance_batch")
        observer = layer.freebalance_observer
        if batch is None or observer is None or observer.moe_layer_idx == 0:
            return
        # Decoder input is the previous block return, before fused residual-add.
        snapshot = inputs[1][: batch.num_tokens].detach().clone()
        ready = torch.cuda.Event()
        ready.record()
        stream = batch.coordinator.stream
        with torch.cuda.stream(stream), torch.no_grad():
            stream.wait_event(ready)
            snapshot.record_stream(stream)
            logits, _ = observer.gate(snapshot)
            _, ids = observer.router.select_logical_experts(snapshot, logits)
            branch_counts[observer.layer_idx] = count_expert_tokens(
                ids, observer.router.global_num_experts
            )

    def capture_counts(module, inputs, output):
        batch = get_forward_context().additional_kwargs.get("freebalance_batch")
        if batch is None:
            return
        observation = batch.observations[-1]
        prediction = observation.prediction
        assert prediction.layer_idx == module.freebalance_observer.layer_idx
        traces.append(
            {
                "layer": prediction.layer_idx,
                "tokens": prediction.num_tokens,
                "actual": observation.actual_counts,
                "residual_prediction": prediction.expert_counts,
                "block_prediction": branch_counts.pop(prediction.layer_idx, None),
            }
        )

    for layer in layers:
        if layer.freebalance_observer is not None:
            layer.register_forward_pre_hook(predict_branch)
            layer.register_forward_hook(capture_counts)
    model._freebalance_workload_traces = traces


def collect_workload_trace(model):
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    with gpu_sync_allowed():
        traces = [
            {
                key: value.tolist() if hasattr(value, "tolist") else value
                for key, value in row.items()
            }
            for row in model._freebalance_workload_traces
        ]
    model._freebalance_workload_traces.clear()
    return traces


def analyze_workload_trace(data):
    """Compare rank-load and early-selection proxies, without latency simulation."""
    if not data["workload_traces"]:
        raise ValueError("No workload traces were captured")
    by_batch = {}
    for row in data["workload_traces"]:
        key = (row["repeat"], row["batch"])
        layers = by_batch.setdefault(key, {})
        if row["layer"] in layers:
            raise ValueError("Expected one unchunked prefill record per sample/layer")
        layers[row["layer"]] = row
    batches = [by_batch[key] for key in sorted(by_batch)]
    if not batches:
        raise ValueError("No workload traces captured")
    for layers in batches:
        if set(layers) != set(range(len(layers))) or len(layers) < 2:
            raise ValueError("Expected complete consecutive MoE layers")
        for layer, row in layers.items():
            counts = [row["actual"], row["residual_prediction"]]
            if layer:
                counts.append(row["block_prediction"])
            if any(
                not isinstance(values, list)
                or len(values) != len(row["actual"])
                or any(type(value) is not int or value < 0 for value in values)
                or sum(values) != sum(row["actual"])
                for values in counts
            ):
                raise ValueError("Invalid or incomplete expert-count vectors")
    results = []
    names = ("previous_layer", "residual_prediction", "block_prediction")
    for dp in (2, 4):
        for placement in ("linear", "round_robin"):
            metrics = {name: [] for name in names}
            selections = {
                name: {budget: [] for budget in (1, 4, 8, 16)} for name in names[1:]
            }
            groups = 0
            for start in range(0, len(batches) - dp + 1, dp):
                group = batches[start : start + dp]
                if len({g[0]["samples"][0]["dataset"] for g in group}) != 1:
                    continue
                group = sorted(group, key=lambda g: g[0]["tokens"])
                groups += 1
                for layer in sorted(set.intersection(*(set(g) for g in group))):
                    if layer == 0:
                        continue
                    actual_local = np.array([g[layer]["actual"] for g in group])
                    actual = actual_local.sum(axis=0)
                    experts = len(actual)
                    if experts % dp:
                        raise ValueError("Expert count must be divisible by DP")
                    ids = np.arange(experts)
                    owners = (
                        ids // (experts // dp) if placement == "linear" else ids % dp
                    )

                    loads = np.bincount(owners, weights=actual, minlength=dp)
                    donor = 1 + int(np.argmax(loads[1:]))
                    candidates = ids[owners == donor]
                    helper_actual = actual_local[0]
                    actual_order = candidates[
                        np.lexsort((candidates, -helper_actual[candidates]))
                    ]
                    actual_order = actual_order[helper_actual[actual_order] > 0]
                    for name in names:
                        estimate = (
                            np.array([g[layer - 1]["actual"] for g in group]).sum(
                                axis=0
                            )
                            if name == "previous_layer"
                            else np.array([g[layer][name] for g in group]).sum(axis=0)
                        )
                        estimated_loads = np.bincount(
                            owners, weights=estimate, minlength=dp
                        )
                        metrics[name].append(
                            {
                                "assignments": int(actual.sum()),
                                "expert_l1": int(np.abs(estimate - actual).sum()),
                                "rank_l1": int(np.abs(estimated_loads - loads).sum()),
                                "rank_mape": float(
                                    np.mean(np.abs(estimated_loads - loads) / loads)
                                ),
                                "candidate_load_max_match": int(
                                    1 + int(np.argmax(estimated_loads[1:])) == donor
                                ),
                            }
                        )
                        if name == "previous_layer":
                            continue
                        helper_estimate = np.array(group[0][layer][name])
                        order = candidates[
                            np.lexsort((candidates, -helper_estimate[candidates]))
                        ]
                        order = order[helper_estimate[order] > 0]
                        for budget, rows in selections[name].items():
                            chosen = order[:budget]
                            oracle = actual_order[:budget]
                            rows.append(
                                {
                                    "captured": int(helper_actual[chosen].sum()),
                                    "oracle": int(helper_actual[oracle].sum()),
                                    "selected": len(chosen),
                                    "unused": int((helper_actual[chosen] == 0).sum()),
                                    "overlap": len(set(chosen) & set(oracle)),
                                }
                            )
            if not groups:
                raise ValueError(f"No complete same-subset groups for DP={dp}")
            summary = {}
            for name, rows in metrics.items():
                total = sum(r["assignments"] for r in rows)
                summary[name] = {
                    "records": len(rows),
                    "expert_l1_normalized": sum(r["expert_l1"] for r in rows) / total,
                    "rank_l1_normalized": sum(r["rank_l1"] for r in rows) / total,
                    "rank_mape_mean": float(np.mean([r["rank_mape"] for r in rows])),
                    "candidate_load_max_match": float(
                        np.mean([r["candidate_load_max_match"] for r in rows])
                    ),
                }
            for name, budgets in selections.items():
                summary[name]["early_selection"] = {
                    str(budget): {
                        "captured_helper_work_vs_dispatch_oracle": sum(
                            r["captured"] for r in rows
                        )
                        / sum(r["oracle"] for r in rows),
                        "unused_expert_fraction": sum(r["unused"] for r in rows)
                        / max(1, sum(r["selected"] for r in rows)),
                        "expert_set_overlap": sum(r["overlap"] for r in rows)
                        / (len(rows) * budget),
                    }
                    for budget, rows in budgets.items()
                }
            results.append(
                {"dp": dp, "placement": placement, "groups": groups, "summary": summary}
            )
    return {
        "scope": (
            "Offline count proxies from independent real single-rank prefills. "
            "Fixed sample groups, rank 0 shortest prompt, candidate donors 1..DP-1. "
            "No measured attention/dispatch/FFN timeline or ownership queues. "
            "Candidate load maximum is NOT the original OEWF completion-time donor. "
            "Early selections fix the actual load-max donor, use equal-size experts, "
            "and compare with exact current helper routing at original dispatch. "
            "Global demand sums all sample counts; previous-layer baseline only "
            "represents OEWF rank workload estimation, not its expert ranking."
        ),
        "predictor_input": data["trace_scope"],
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--analyze-workload-trace", type=Path)
    parser.add_argument("--mode", choices=("off", "observe"), default="observe")
    parser.add_argument("--tokens", type=int, nargs="+", default=[256, 1024])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--input-jsonl", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workload-trace", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    if args.analyze_workload_trace:
        result = analyze_workload_trace(
            json.loads(args.analyze_workload_trace.read_text())
        )
        args.output_json.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return
    if args.model is None:
        parser.error("--model is required for GPU collection")
    if (
        args.repeats < 1
        or args.batch_size < 1
        or not args.tokens
        or min(args.tokens) < 1
    ):
        parser.error("repeats, batch size and token lengths must be positive")
    if args.workload_trace and (args.mode != "observe" or args.batch_size != 1):
        parser.error("workload-trace requires observe mode and batch-size=1")

    # In-process workers let the handler collect diagnostic records directly.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    sample_metadata = []
    prompts = []
    if args.input_jsonl is not None:
        for line in args.input_jsonl.read_text().splitlines():
            row = json.loads(line)
            ids = row["prompt_token_ids"]
            if (
                not isinstance(ids, list)
                or not ids
                or any(type(token) is not int or token < 0 for token in ids)
            ):
                parser.error(
                    "input-jsonl requires nonempty lists of nonnegative token IDs"
                )
            prompts.append({"prompt_token_ids": ids})
            sample_metadata.append(
                {k: v for k, v in row.items() if k != "prompt_token_ids"}
            )
        if not prompts:
            parser.error("input-jsonl contains no prompts")
        prompt_batches = [
            prompts[i : i + args.batch_size]
            for i in range(0, len(prompts), args.batch_size)
        ]
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        texts = [
            "Explain how to multiply two matrices and verify the result. ",
            "Write a Python function to merge two sorted lists and test edge cases. ",
        ]
        for i, length in enumerate(args.tokens):
            ids = tokenizer.encode(texts[i % len(texts)] * length)[:length]
            prompts.append({"prompt_token_ids": ids})
        prompt_batches = [prompts]
    token_lengths = [len(prompt["prompt_token_ids"]) for prompt in prompts]

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        enforce_eager=True,
        skip_tokenizer_init=True,
        seed=0,
        max_model_len=max(token_lengths) + 8,
        max_num_seqs=max(len(batch) for batch in prompt_batches),
        max_num_batched_tokens=max(
            sum(len(prompt["prompt_token_ids"]) for prompt in batch)
            for batch in prompt_batches
        ),
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kernel_config={"moe_backend": "triton", "enable_jit_warmup": False},
        eplb_config={"freebalance_mode": args.mode},
    )
    if args.workload_trace:
        llm.apply_model(install_workload_trace)
    workload_traces = []
    records = []
    batch_metadata = {}

    class ObservationHandler(logging.Handler):
        def emit(self, record):
            if record.msg == "FreeBalance observation: %s":
                records.append({**dict(record.args), **batch_metadata})

    logger = logging.getLogger("vllm.v1.worker.gpu.model_runner")
    handler = ObservationHandler()
    logger.addHandler(handler)
    params = SamplingParams(
        temperature=0,
        max_tokens=1 if args.input_jsonl else 2,
        ignore_eos=True,
        logprobs=5,
    )
    try:
        llm.generate(prompt_batches[0], params, use_tqdm=False)
        records.clear()
        if args.workload_trace and not llm.apply_model(collect_workload_trace)[0]:
            raise RuntimeError("Workload hooks did not capture the warmup prefill")
        generations = []
        for repeat in range(args.repeats):
            repeat_outputs = []
            sample_start = 0
            for batch_idx, batch in enumerate(prompt_batches):
                batch_metadata = {"repeat": repeat, "batch": batch_idx}
                if sample_metadata:
                    batch_metadata["samples"] = sample_metadata[
                        sample_start : sample_start + len(batch)
                    ]
                outputs = llm.generate(batch, params, use_tqdm=False)
                if args.workload_trace:
                    for row in llm.apply_model(collect_workload_trace)[0]:
                        workload_traces.append({**row, **batch_metadata})
                repeat_outputs.extend(
                    {
                        "token_ids": list(output.outputs[0].token_ids),
                        "logprobs": [
                            {str(token): value.logprob for token, value in step.items()}
                            for step in output.outputs[0].logprobs
                        ],
                    }
                    for output in outputs
                )
                sample_start += len(batch)
            generations.append(repeat_outputs)
    finally:
        logger.removeHandler(handler)

    summary = {"observed_layers": len(records)}
    if records:
        times = [r["prediction_gpu_ms"] for r in records]
        weights = [r["tokens"] for r in records]
        summary.update(
            prediction_gpu_ms_mean=float(np.mean(times)),
            prediction_gpu_ms_p95=float(np.percentile(times, 95)),
            prediction_gpu_ms_total=float(sum(times)),
            count_error_mean=float(
                np.average([r["count_error"] for r in records], weights=weights)
            ),
            topk_hit_mean=float(
                np.average([r["topk_hit"] for r in records], weights=weights)
            ),
        )
    result = {
        "mode": args.mode,
        "model": args.model,
        "input_jsonl": str(args.input_jsonl) if args.input_jsonl else None,
        "tokens": token_lengths,
        "batch_size": max(len(batch) for batch in prompt_batches),
        "repeats": args.repeats,
        "summary": summary,
        "observations": records,
        "generations": generations,
    }
    if args.workload_trace:
        result["workload_traces"] = workload_traces
        result["trace_scope"] = (
            "Single-rank real routing counts; no OEWF execution. "
            "Extra block prediction perturbs GPU timing. "
            "Block input is previous Qwen3MoeSparseMoeBlock return; "
            "residual input is full fused-add decoder output."
        )
    args.output_json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"mode": args.mode, **summary}, indent=2))


if __name__ == "__main__":
    main()
