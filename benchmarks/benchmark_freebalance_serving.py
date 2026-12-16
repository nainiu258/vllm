# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serial, local-only service comparison using the standard vLLM benchmark CLI.

Do not run another GPU experiment in parallel with this process: startup has a
window between selecting idle cards and allocating CUDA memory. Each server is
fresh, uses the same two idle GPUs and is terminated before the next mode starts.
"""

import argparse
import csv
import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("off", "observe", "migrate", "eplb"),
        default=["off", "observe", "migrate", "eplb"],
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=8208)
    parser.add_argument("--chunk-tokens", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument(
        "--communicator", choices=("torch_nccl", "symm_mem"), default="torch_nccl"
    )
    parser.add_argument("--num-prompts", type=int, default=24)
    parser.add_argument("--gpu-indices", type=int, nargs=2)
    parser.add_argument("--idle-wait-seconds", type=int, default=600)
    args = parser.parse_args()
    if (
        min(
            args.repeats,
            args.max_model_len,
            args.chunk_tokens,
            args.num_prompts,
            args.idle_wait_seconds,
        )
        < 1
    ):
        parser.error("sizes and repeats must be positive")
    if not args.result_dir.is_dir():
        parser.error("result-dir must already exist")
    if args.gpu_indices is not None and (
        min(args.gpu_indices) < 0 or len(set(args.gpu_indices)) != 2
    ):
        parser.error("gpu-indices must be two distinct nonnegative indices")
    selected = (
        ",".join(map(str, args.gpu_indices)) if args.gpu_indices is not None else None
    )
    for mode in args.modes:
        deadline = time.monotonic() + args.idle_wait_seconds
        while True:
            gpu = list(
                csv.reader(
                    io.StringIO(
                        subprocess.check_output(
                            [
                                "nvidia-smi",
                                "--query-gpu=index,uuid,memory.used,utilization.gpu",
                                "--format=csv,noheader,nounits",
                            ],
                            text=True,
                        )
                    )
                )
            )
            occupied = {
                r[0].strip()
                for r in csv.reader(
                    io.StringIO(
                        subprocess.check_output(
                            [
                                "nvidia-smi",
                                "--query-compute-apps=gpu_uuid",
                                "--format=csv,noheader",
                            ],
                            text=True,
                        )
                    )
                )
                if r
            }
            pmon = subprocess.check_output(["nvidia-smi", "pmon", "-c", "1"], text=True)
            active = {
                fields[0]
                for line in pmon.splitlines()
                if not line.lstrip().startswith("#")
                and len(fields := line.split()) > 1
                and fields[1].isdigit()
            }
            available = [
                r[0].strip()
                for r in gpu
                if r[1].strip() not in occupied
                and r[0].strip() not in active
                and int(r[2]) <= 256
                and int(r[3]) == 0
            ]
            if selected is None and len(available) >= 2:
                selected = ",".join(available[:2])
            if selected is not None and all(
                index in available for index in selected.split(",")
            ):
                break
            if time.monotonic() > deadline:
                raise TimeoutError("No two idle GPUs for serving")
            print(
                json.dumps(dict(status="waiting_for_idle_gpus", mode=mode)), flush=True
            )
            time.sleep(15)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = selected
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
        config = {
            "freebalance_mode": mode if mode != "eplb" else "off",
            "communicator": args.communicator,
        }
        if mode == "eplb":
            config.update(
                window_size=1, step_interval=1, use_async=True, num_redundant_experts=0
            )
        command = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            args.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            "bfloat16",
            "--enforce-eager",
            "--data-parallel-size",
            "2",
            "--data-parallel-size-local",
            "2",
            "--enable-expert-parallel",
            "--all2all-backend",
            "allgather_reducescatter",
            "--max-model-len",
            str(args.max_model_len),
            "--max-num-seqs",
            "1",
            "--max-num-batched-tokens",
            str(args.chunk_tokens),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--no-enable-prefix-caching",
            "--eplb-config",
            json.dumps(config),
        ]
        if mode == "eplb":
            command.append("--enable-eplb")
        print(
            json.dumps(
                dict(status="launch_server", mode=mode, gpus=selected, port=port)
            ),
            flush=True,
        )
        with (args.result_dir / f"freebalance_serving_server_{mode}.log").open(
            "w"
        ) as log:
            server = subprocess.Popen(
                command, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            try:
                deadline = time.monotonic() + 300
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(f"Server {mode} exited; inspect its log")
                    try:
                        with urllib.request.urlopen(
                            f"http://127.0.0.1:{port}/health", timeout=2
                        ) as r:
                            if r.status == 200:
                                break
                    except (urllib.error.URLError, TimeoutError):
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError("Server startup timeout")
                    time.sleep(2)
                for repeat in range(args.repeats):
                    bench = [
                        sys.executable,
                        "-m",
                        "vllm.entrypoints.cli.main",
                        "bench",
                        "serve",
                        "--backend",
                        "vllm",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--model",
                        args.model,
                        "--dataset-name",
                        "custom",
                        "--dataset-path",
                        str(args.dataset_path),
                        "--skip-chat-template",
                        "--disable-shuffle",
                        "--num-prompts",
                        str(args.num_prompts),
                        "--num-warmups",
                        "4",
                        "--custom-output-len",
                        "8",
                        "--ignore-eos",
                        "--max-concurrency",
                        "2",
                        "--request-rate",
                        "inf",
                        "--seed",
                        "0",
                        "--percentile-metrics",
                        "ttft,itl,tpot,e2el",
                        "--metric-percentiles",
                        "50,95",
                        "--save-result",
                        "--save-detailed",
                        "--result-dir",
                        str(args.result_dir),
                        "--result-filename",
                        f"freebalance_serving_final_{mode}_{repeat}.json",
                        "--disable-tqdm",
                    ]
                    with (
                        args.result_dir
                        / f"freebalance_serving_final_{mode}_{repeat}.log"
                    ).open("w") as output:
                        result = subprocess.run(
                            bench,
                            env=env,
                            stdout=output,
                            stderr=subprocess.STDOUT,
                            timeout=300,
                        )
                    if result.returncode:
                        raise RuntimeError(
                            f"Service benchmark {mode} failed; inspect log"
                        )
                    result_path = args.result_dir / (
                        f"freebalance_serving_final_{mode}_{repeat}.json"
                    )
                    measured = json.loads(result_path.read_text())
                    if (
                        measured["completed"] != args.num_prompts
                        or measured["failed"] != 0
                        or any(measured.get("errors", []))
                    ):
                        raise RuntimeError(
                            f"Service benchmark {mode} has failed requests"
                        )
                    measured["experiment"] = dict(
                        mode=mode,
                        gpu_indices=selected.split(","),
                        server_command=command,
                        benchmark_command=bench,
                    )
                    result_path.write_text(json.dumps(measured, indent=2) + "\n")
                    print(
                        json.dumps(dict(status="completed", mode=mode, repeat=repeat)),
                        flush=True,
                    )
            finally:
                server.terminate()
                try:
                    server.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=30)


if __name__ == "__main__":
    main()
