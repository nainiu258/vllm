# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import pytest
import torch
from transformers import LlamaConfig

import vllm.config.parallel as parallel_config_module
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.config.parallel import EPLBConfig
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.distributed.eplb.async_worker import run_rebalance_experts
from vllm.distributed.eplb.eplb_communicator import TorchDistGlooStagedEplbCommunicator
from vllm.distributed.eplb.eplb_state import (
    EplbModelState,
    EplbState,
    EplbStats,
    compute_logical_maps,
)
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent
from vllm.distributed.eplb.policy import DefaultEplbPolicy
from vllm.distributed.eplb.rebalance_execute import AsyncEplbLayerResult, transfer_layer
from vllm.distributed.parallel_state import get_ep_group
from vllm.platforms import current_platform
from vllm.platforms.interface import Platform, PlatformEnum


class _Platform(Platform):
    _enum = PlatformEnum.OOT

    @classmethod
    def supports_eplb(cls):
        return True

    @classmethod
    def check_and_update_eplb_config(cls, parallel_config):
        config = parallel_config.eplb_config
        if config.policy is None:
            config.policy = "custom"
        if config.policy != "custom" or config.communicator not in (
            None,
            "custom_comm",
        ):
            raise ValueError("unsupported custom EPLB configuration")
        config.communicator = "custom_comm"


@pytest.mark.parametrize(
    "policy, communicator", [(None, None), ("custom", None), ("custom", "custom_comm")]
)
def test_platform_can_validate_out_of_tree_names(monkeypatch, policy, communicator):
    monkeypatch.setattr(parallel_config_module, "current_platform", _Platform())
    config = ParallelConfig(
        enable_eplb=True,
        enable_expert_parallel=True,
        tensor_parallel_size=2,
        distributed_executor_backend="uni",
        eplb_config=EPLBConfig(policy=policy, communicator=communicator),
    )
    assert config.eplb_config.policy == "custom"
    assert config.eplb_config.communicator == "custom_comm"


@pytest.mark.parametrize("field_name", ["policy", "communicator"])
def test_builtin_platform_rejects_unknown_names(field_name):
    config = ParallelConfig(eplb_config=EPLBConfig(**{field_name: "unknown"}))
    with pytest.raises(ValueError, match=f"Unknown EPLB {field_name}"):
        Platform.check_and_update_eplb_config(config)


def test_platform_can_reject_eplb_even_on_cuda(monkeypatch):
    class UnsupportedCuda(Platform):
        _enum = PlatformEnum.CUDA

        @classmethod
        def supports_eplb(cls):
            return False

    monkeypatch.setattr(parallel_config_module, "current_platform", UnsupportedCuda())
    with pytest.raises(ValueError, match="not supported on this platform"):
        ParallelConfig(
            enable_eplb=True,
            tensor_parallel_size=2,
            distributed_executor_backend="uni",
        )


def test_xpu_preserves_eplb_and_xccl_auto_selection():
    class XpuPlatform(Platform):
        _enum = PlatformEnum.XPU

    config = ParallelConfig()
    assert XpuPlatform.supports_eplb()
    XpuPlatform.check_and_update_eplb_config(config)
    assert config.eplb_config.communicator == "torch_xccl"
    assert config.eplb_config.policy == "default"


@pytest.mark.parametrize(
    "communicator, use_async",
    [
        ("torch_gloo", True),
        ("torch_xccl", True),
        ("nixl", True),
        ("torch_nccl", False),
        ("pynccl", False),
    ],
)
def test_explicit_builtin_communicator_is_preserved(communicator, use_async):
    config = ParallelConfig(
        eplb_config=EPLBConfig(communicator=communicator, use_async=use_async)
    )
    Platform.check_and_update_eplb_config(config)
    assert config.eplb_config.communicator == communicator


@pytest.mark.parametrize("communicator", ["torch_nccl", "pynccl"])
def test_async_nccl_restrictions_remain(communicator):
    config = ParallelConfig(eplb_config=EPLBConfig(communicator=communicator))
    with pytest.raises(ValueError, match="incompatible with async EPLB"):
        Platform.check_and_update_eplb_config(config)


def test_llm_rejects_async_nccl_communicator(vllm_runner, monkeypatch, tmp_path):
    """Reject an invalid async communicator before loading model weights."""

    class BuiltinPlatform(Platform):
        _enum = PlatformEnum.CUDA

    monkeypatch.setattr(parallel_config_module, "current_platform", BuiltinPlatform())
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
    ).save_pretrained(tmp_path)
    eplb_config = EPLBConfig(communicator="torch_nccl")
    with pytest.raises(ValueError, match="incompatible with async EPLB"):
        vllm_runner(
            str(tmp_path),
            max_model_len=32,
            skip_tokenizer_init=True,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            enable_eplb=True,
            distributed_executor_backend="uni",
            eplb_config=eplb_config,
        )


@pytest.mark.parametrize("interval", [0, -1])
def test_balancedness_interval_must_be_positive(interval):
    with pytest.raises(ValueError, match="log_balancedness_interval"):
        EPLBConfig(log_balancedness_interval=interval)


@pytest.fixture
def cpu_group(tmp_path):
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"file://{tmp_path}/store",
            backend="gloo",
        )
        initialize_model_parallel(backend="gloo")
        try:
            yield get_ep_group().cpu_group
        finally:
            cleanup_dist_env_and_memory()


class _ExpertModel(torch.nn.Module):
    """Small real expert weight owner for control-plane and transfer checks."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.arange(16).reshape(4, 2, 2).float(), False
        )
        self.expert_weights = [[self.weight]]
        self.num_moe_layers = 1


class _ModelState(EplbModelState):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fail_commit = False
        self.committed_layers = []
        self.committed_maps = []

    def _commit_eplb_maps_for_layer(self, target, layer):
        super()._commit_eplb_maps_for_layer(target, layer)
        assert not self.pending_result.consumed_event._recorded.is_set()
        if self.fail_commit:
            raise RuntimeError("device commit failed")
        self.committed_layers.append(layer)
        self.committed_maps.append(self.physical_to_logical_map.clone())

    def _commit_eplb_maps(self, target):
        super()._commit_eplb_maps(target)
        self.committed_layers.extend(range(self.model.num_moe_layers))
        self.committed_maps.append(self.physical_to_logical_map.clone())


class _State(EplbState):
    model_state_cls = _ModelState

    def __init__(self, policy=None):
        self.selected_policy = policy or DefaultEplbPolicy()
        super().__init__(ParallelConfig(), torch.device("cpu"))

    def create_policy(self):
        return self.selected_policy


@pytest.fixture
def model_state(cpu_group):
    model = _ExpertModel()
    mapping = torch.arange(4).reshape(1, 4)
    logical, replicas = compute_logical_maps(mapping, 4)
    loads = torch.zeros(1, 4, dtype=torch.int64)
    return _State.model_state_cls(
        physical_to_logical_map=mapping,
        physical_to_logical_map_buffer=mapping,
        logical_to_physical_map=logical,
        logical_replica_count=replicas,
        expert_load_pass=loads,
        expert_load_pass_buffer=loads,
        expert_load_window=torch.zeros(4, 1, 4, dtype=torch.int64),
        last_expert_load=torch.ones(1, 4, dtype=torch.int64),
        model_name="expert-test",
        model=model,
        expert_buffer=[torch.empty_like(model.weight)],
        rebalanced=False,
        eplb_stats=None,
        device_index=None,
        communicator=TorchDistGlooStagedEplbCommunicator(cpu_group),
    )


@pytest.mark.parametrize("use_async", [False, True])
def test_policy_receives_extended_stats_without_losing_inputs(model_state, use_async):
    @dataclass
    class Stats(EplbStats):
        metadata: tuple[int, ...] = ()

    class Policy(DefaultEplbPolicy):
        def rebalance_experts(self, stats, old_global_expert_indices=None):
            assert stats is published_stats
            assert isinstance(stats, Stats)
            assert stats.metadata == (3, 7)
            assert stats.global_expert_load_window.device.type == "cpu"
            torch.testing.assert_close(stats.global_expert_load_window, loads)
            return super().rebalance_experts(stats, old_global_expert_indices)

    loads = torch.tensor([[13, 3, 4, 3]])
    current = torch.tensor([[0, 1, 2, 3, 0, 1]])
    device = "cpu"
    if use_async and (current_platform.is_cuda_alike() or current_platform.is_xpu()):
        device = current_platform.device_type
    published_stats = Stats(loads.to(device), 6, 1, 1, 2, metadata=(3, 7))
    state = _State(Policy())
    if use_async:
        model_state.eplb_stats = published_stats
        result = run_rebalance_experts(model_state, state, current, None)
    else:
        result = state.policy.rebalance_experts(published_stats, current)
    default_state = EplbState(ParallelConfig(), torch.device("cpu"))
    assert isinstance(default_state.policy, DefaultEplbPolicy)
    expected = default_state.policy.rebalance_experts(published_stats, current)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fail_commit", [False, True])
def test_async_commit_updates_maps_before_buffer_acknowledgement(
    model_state, fail_commit
):
    model_state.fail_commit = fail_commit
    target = torch.tensor([[1, 0, 3, 2]])
    original = model_state.model.weight.detach().clone()
    metadata = transfer_layer(
        old_layer_indices=model_state.physical_to_logical_map[0],
        new_layer_indices=target[0],
        expert_weights=model_state.model.expert_weights[0],
        expert_weights_buffer=model_state.expert_buffer,
        communicator=model_state.communicator,
        ep_group=get_ep_group().device_group,
        stream=None,
        is_profile=False,
    )
    result = AsyncEplbLayerResult(0, target[0], metadata, CpuGpuEvent())
    model_state.pending_result = result
    model_state.rebalanced = True
    if fail_commit:
        with pytest.raises(RuntimeError, match="commit failed"):
            model_state._move_to_workspace(0)
    else:
        model_state._move_to_workspace(0)
    torch.testing.assert_close(model_state.model.weight, original[[1, 0, 3, 2]])
    torch.testing.assert_close(model_state.physical_to_logical_map, target)
    if fail_commit:
        assert model_state.committed_layers == []
        assert model_state.pending_result is result
        assert not result.consumed_event._recorded.is_set()
    else:
        assert model_state.committed_layers == [0]
        torch.testing.assert_close(model_state.committed_maps[0], target)
        assert model_state.pending_result is None
        assert result.consumed_event._recorded.is_set()


def test_sync_commit_updates_maps_before_device_work(model_state):
    target = torch.tensor([[1, 0, 3, 2]])
    model_state._commit_eplb_maps(target)
    assert model_state.committed_layers == [0]
    torch.testing.assert_close(model_state.committed_maps[0], target)
    torch.testing.assert_close(
        model_state.logical_to_physical_map[0, :, 0], torch.tensor([1, 0, 3, 2])
    )


@pytest.mark.parametrize("mode", ["unknown"])
def test_freebalance_rejects_unavailable_modes(mode):
    with pytest.raises(ValueError):
        EPLBConfig(freebalance_mode=mode)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"enable_eplb": True}, "mutually exclusive"),
        ({"tensor_parallel_size": 2}, "TP=PP=PCP=DCP=1"),
        ({"pipeline_parallel_size": 2}, "TP=PP=PCP=DCP=1"),
        ({"prefill_context_parallel_size": 2}, "TP=PP=PCP=DCP=1"),
        ({"enable_dbo": True}, "does not support DBO"),
        ({"enable_elastic_ep": True}, "Elastic EP"),
        ({"nnodes": 2}, "one node"),
        (
            {
                "enable_expert_parallel": True,
                "eplb_config": EPLBConfig(
                    freebalance_mode="observe", num_redundant_experts=1
                ),
            },
            "zero redundant",
        ),
    ],
)
def test_freebalance_parallel_support_matrix(kwargs, error):
    kwargs.setdefault("eplb_config", EPLBConfig(freebalance_mode="observe"))
    kwargs.setdefault("distributed_executor_backend", "uni")
    with pytest.raises(ValueError, match=error):
        ParallelConfig(**kwargs)


def test_freebalance_defaults_and_local_observation():
    assert EPLBConfig().freebalance_mode == "off"
    config = ParallelConfig(eplb_config=EPLBConfig(freebalance_mode="observe"))
    assert not config.enable_eplb
    assert config.eplb_config.num_redundant_experts == 0
    config = ParallelConfig(
        data_parallel_size=2,
        data_parallel_size_local=2,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        eplb_config=EPLBConfig(freebalance_mode="observe"),
    )
    assert config.data_parallel_size == 2


def test_freebalance_planning_contract_requires_no_model_or_transfer():
    from vllm.distributed.eplb.freebalance import (
        FreeBalanceBudget,
        FreeBalanceMigrationResult,
        FreeBalancePlacement,
        FreeBalancePlan,
        FreeBalancePrediction,
        FreeBalanceSwap,
    )

    prediction = FreeBalancePrediction(
        3,
        1,
        0,
        2,
        torch.tensor([2, 2, 0, 0]),
        torch.tensor([[0, 1], [0, 1]]),
        torch.cuda.Event(),
        torch.cuda.Event(),
    )
    old_map = torch.tensor([0, 1, 2, 3])
    placement = FreeBalancePlacement(
        prediction.layer_idx, prediction.moe_layer_idx, 0, old_map
    )
    budget = FreeBalanceBudget((1.0, 1.0), ((0.0, 1.0), (1.0, 0.0)))
    plan = FreeBalancePlan(
        placement,
        budget,
        (FreeBalanceSwap(0, 0, 1, 1),),
        torch.tensor([3, 1, 2, 0]),
    )
    result = FreeBalanceMigrationResult(plan, torch.cuda.Event())
    assert result.plan.placement.moe_layer_idx == 1
    assert result.plan.placement.version == 0
    torch.testing.assert_close(result.plan.placement.physical_to_logical, old_map)
    assert sorted(plan.new_physical_to_logical.tolist()) == old_map.tolist()
    old_load = prediction.expert_counts[old_map].reshape(2, 2).sum(1)
    new_load = (
        prediction.expert_counts[plan.new_physical_to_logical].reshape(2, 2).sum(1)
    )
    assert old_load.tolist() == [4, 0]
    assert new_load.tolist() == [2, 2]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA observation only")
def test_freebalance_logical_routing_does_not_record_or_capture():
    from vllm.distributed.eplb.eplb_state import EplbLayerState
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        FusedTopKRouter,
    )

    load = torch.zeros(4, dtype=torch.int64, device="cuda")
    state = EplbLayerState(
        expert_load_view=load,
        logical_to_physical_map=torch.tensor([3, 2, 1, 0], device="cuda").reshape(4, 1),
        logical_replica_count=torch.ones(4, dtype=torch.int32, device="cuda"),
        should_record_tensor=torch.tensor(True, device="cuda"),
        num_unpadded_tokens_tensors=[torch.tensor(3, device="cuda")],
    )
    router = FusedTopKRouter(2, 4, eplb_state=state)
    captures = []
    router.set_capture_fn(lambda ids: captures.append(ids.clone()))
    x = torch.ones(3, 8, dtype=torch.bfloat16, device="cuda")
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]] * 3, device="cuda")
    weights, ids = router.select_logical_experts(x, logits)
    assert not captures
    assert load.tolist() == [0, 0, 0, 0]
    actual_weights, actual_ids = router.select_experts(x, logits)
    torch.testing.assert_close(actual_weights, weights, rtol=0, atol=0)
    assert ids.tolist() == [[0, 1]] * 3
    torch.testing.assert_close(actual_ids, 3 - ids, rtol=0, atol=0)
    assert len(captures) == 1
    assert load.tolist() == [0, 0, 3, 3]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA observation only")
def test_freebalance_snapshot_survives_producer_overwrite(cpu_group):
    from vllm.distributed.eplb.freebalance import (
        FreeBalanceBatch,
        FreeBalanceObserver,
        count_expert_tokens,
    )
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe import GateLinear
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        FusedTopKRouter,
    )

    gate = GateLinear(8, 4, params_dtype=torch.bfloat16).to("cuda")
    with torch.no_grad():
        gate.weight.copy_(torch.arange(32).reshape(4, 8).to(gate.weight) / 32)
    router = FusedTopKRouter(2, 4)
    source = torch.arange(40, dtype=torch.bfloat16, device="cuda").reshape(5, 8)
    producer = torch.cuda.current_stream()

    class OverwritingGate(torch.nn.Module):
        """Force the producer overwrite to finish before the gate reads its input."""

        def forward(self, x):
            overwritten = torch.cuda.Event()
            with torch.cuda.stream(producer):
                source.fill_(-100)
                overwritten.record()
            torch.cuda.current_stream().wait_event(overwritten)
            return gate(x)

    with set_current_vllm_config(VllmConfig()), set_forward_context(None, VllmConfig()):
        logits, _ = gate(source[:3])
        _, expected = router.select_logical_experts(source[:3], logits)
        observer = FreeBalanceObserver(3, 1, OverwritingGate(), router)
        batch = FreeBalanceBatch(3, rank=1, actual_start=2)
        prediction = observer.predict(source, batch)
        actual = torch.cat(
            (torch.zeros(2, 2, device="cuda", dtype=expected.dtype), expected)
        )
        observer.record_actual(actual)
        observation = batch.observations[0]
        metrics = observation.metrics()
    torch.testing.assert_close(prediction.topk_ids, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        prediction.expert_counts, count_expert_tokens(expected, 4), rtol=0, atol=0
    )
    assert source.unique().tolist() == [-100]
    assert metrics["tokens"] == 3
    assert metrics["rank"] == 1
    assert metrics["count_error"] == 0
    assert metrics["topk_hit"] == 1
    assert metrics["prediction_gpu_ms"] > 0


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA observation only")
def test_freebalance_llm_observation_preserves_output(
    tmp_path,
    vllm_runner,
    monkeypatch,
    caplog_vllm,
):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from vllm import SamplingParams

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=2,
        mlp_only_layers=[1],
        max_position_embeddings=64,
    )
    Qwen3MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    params = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True, logprobs=5)
    prompts = [{"prompt_token_ids": [1, 2, 3, 4, 5, 6, 7, 8]}]
    outputs = []
    for mode in ("off", "observe"):
        caplog_vllm.clear()
        with vllm_runner(
            str(tmp_path),
            dtype="bfloat16",
            enforce_eager=True,
            max_model_len=64,
            max_num_seqs=2,
            max_num_batched_tokens=16,
            gpu_memory_utilization=0.15,
            skip_tokenizer_init=True,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            kernel_config={"moe_backend": "triton", "enable_jit_warmup": False},
            eplb_config={"freebalance_mode": mode},
        ) as runner:
            output = runner.llm.generate(prompts, params, use_tqdm=False)[0].outputs[0]
            outputs.append(output)
        records = [
            r.args
            for r in caplog_vllm.records
            if r.msg == "FreeBalance observation: %s"
        ]
        if mode == "off":
            assert not records
        else:
            assert len(records) == 1  # Prefill only; no decode observations.
            assert records[0]["layer"] == 3
            assert records[0]["moe_layer"] == 0
            assert records[0]["tokens"] == 8
            assert records[0]["global_tokens"] == 8
            assert records[0]["global_predicted_assignments"] == 16
            assert records[0]["global_actual_assignments"] == 16
            assert records[0]["global_topk_hit"] == records[0]["topk_hit"]
            assert records[0]["placement_version"] == 0
            assert 0 <= records[0]["topk_hit"] <= 1
    assert outputs[0].token_ids == outputs[1].token_ids
    assert outputs[0].logprobs == outputs[1].logprobs


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA observation only")
@pytest.mark.parametrize(
    "case, error",
    [
        ("dtype", "BF16"),
        ("eager", "enforce_eager"),
        ("architecture", "Qwen3MoeForCausalLM"),
        ("lora", "LoRA"),
        ("speculative", "speculative decoding"),
        ("quantization", "BF16"),
        ("implementation", "native vLLM"),
    ],
)
def test_freebalance_model_support_matrix(tmp_path, case, error):
    from transformers import Qwen3MoeConfig

    from vllm.config import LoRAConfig, ModelConfig, SpeculativeConfig

    hf = Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )
    if case == "architecture":
        hf = LlamaConfig(
            architectures=["LlamaForCausalLM"],
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
    hf.save_pretrained(tmp_path)
    model = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=64,
        dtype="float32" if case == "dtype" else "bfloat16",
        enforce_eager=case != "eager",
        quantization="fp8" if case == "quantization" else None,
        model_impl="transformers" if case == "implementation" else "auto",
    )
    with pytest.raises(ValueError, match=error):
        VllmConfig(
            model_config=model,
            parallel_config=ParallelConfig(
                eplb_config=EPLBConfig(freebalance_mode="observe")
            ),
            lora_config=LoRAConfig() if case == "lora" else None,
            speculative_config=(
                SpeculativeConfig(method="ngram", num_speculative_tokens=2)
                if case == "speculative"
                else None
            ),
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA observation only")
def test_freebalance_batch_lifetime_and_disabled_votes(cpu_group):
    from vllm.distributed.eplb.freebalance import (
        FreeBalanceBudget,
        FreeBalanceCoordinator,
        FreeBalanceObserver,
        FreeBalancePlacement,
    )
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe import GateLinear
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        FusedTopKRouter,
    )

    device = torch.device("cuda")
    mapping = torch.arange(4)
    coordinator = FreeBalanceCoordinator(
        (FreeBalancePlacement(3, 0, 0, mapping),), device
    )
    mapping.fill_(0)  # Registration owns its mapping; caller writes cannot alter it.
    assert coordinator.begin_batch(0, False) is None
    assert coordinator.begin_batch(3, False) is None
    assert coordinator.begin_batch(3, True, ready=False) is None
    assert coordinator.stream is None
    with pytest.raises(ValueError, match="budgets"):
        coordinator.begin_batch(3, True, budget=FreeBalanceBudget((-1.0,), ((0.0,),)))
    gate = GateLinear(8, 4, params_dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        gate.weight.copy_(torch.eye(4, 8, device=device))
    observer = FreeBalanceObserver(3, 0, gate, FusedTopKRouter(2, 4))
    saved = []
    with set_forward_context(None, VllmConfig()):
        for num_tokens in (3, 2):
            batch = coordinator.begin_batch(num_tokens, True)
            assert batch.context.tokens_across_ranks == (num_tokens,)
            assert batch.context.budget.rank_ms == (0.0,)
            assert batch.context.placements[0].physical_to_logical.tolist() == [
                0,
                1,
                2,
                3,
            ]
            x = torch.ones(num_tokens, 8, dtype=torch.bfloat16, device=device)
            p = observer.predict(x, batch)
            torch.cuda.current_stream().wait_event(p.ready_event)
            observer.record_actual(p.topk_ids)
            with pytest.raises(RuntimeError, match="batch or placement"):
                coordinator.begin_batch(1, True)
            coordinator.finish_batch(batch)
            saved.append(batch.workloads[0])
    assert saved[0].expert_counts.data_ptr() != saved[1].expert_counts.data_ptr()
    assert saved[0].expert_counts.sum().item() == 6
    assert saved[1].expert_counts.sum().item() == 4
    assert saved[1].context.batch_id == saved[0].context.batch_id + 1


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA observation only")
def test_freebalance_rejects_wrong_layer_before_reduction(cpu_group):
    from vllm.distributed.eplb.freebalance import (
        FreeBalanceCoordinator,
        FreeBalanceObserver,
        FreeBalancePlacement,
    )
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe import GateLinear
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        FusedTopKRouter,
    )

    coordinator = FreeBalanceCoordinator(
        (FreeBalancePlacement(3, 0, 0, torch.arange(4)),), torch.device("cuda")
    )
    batch = coordinator.begin_batch(1, True)
    gate = GateLinear(8, 4, params_dtype=torch.bfloat16).to("cuda")
    with torch.no_grad():
        gate.weight.fill_(1)
    observer = FreeBalanceObserver(4, 0, gate, FusedTopKRouter(2, 4))
    with (
        set_forward_context(None, VllmConfig()),
        pytest.raises(RuntimeError, match="layer or batch"),
    ):
        observer.predict(torch.ones(1, 8, device="cuda", dtype=torch.bfloat16), batch)
    assert not batch.workloads


@pytest.mark.parametrize("submit_first", [False, True])
def test_oewf_claim_and_submission_have_one_owner(submit_first):
    """A helper never takes an assignment that the donor already submitted."""
    import numpy as np

    from vllm.distributed.eplb.oewf import Ownership

    ledger = Ownership(np.array([0, 0, 1, 1]), 2)
    original = ledger.placement.copy()
    if submit_first:
        ledger.submit(0, 1, [2, 3])
        assert not ledger.claim(0, 1, 0, [2], ledger.version)
        assert ledger.owner[0, 2] == 1
    else:
        version = ledger.version
        assert ledger.claim(0, 1, 0, [2], version)
        assert not ledger.claim(0, 1, 0, [3], version)
        with pytest.raises(RuntimeError, match="wrong assignment owner"):
            ledger.submit(0, 1, [2])
        ledger.submit(0, 0, [2])
        assert not ledger.claim(0, 0, 1, [2], ledger.version)
        assert ledger.owner[1, 2] == 1
    assert np.array_equal(ledger.placement, original)


def test_oewf_duplicate_submission_is_rejected():
    """Submitting a fixed source/expert unit twice cannot duplicate its output."""
    import numpy as np

    from vllm.distributed.eplb.oewf import Ownership

    ledger = Ownership(np.array([0, 1]), 2)
    ledger.submit(0, 1, [1])
    with pytest.raises(RuntimeError, match="Duplicate submission"):
        ledger.submit(0, 1, [1])
    assert ledger.submitted.tolist() == [[False, True], [False, False]]


def test_freebalance_migration_requires_multiple_ranks_and_linear_placement():
    """Reject ineffective or unsupported physical placement before loading weights."""
    with pytest.raises(ValueError, match="at least two DP\\+EP ranks"):
        ParallelConfig(
            distributed_executor_backend="uni",
            eplb_config=EPLBConfig(freebalance_mode="migrate"),
        )
    with pytest.raises(ValueError, match="linear initial placement"):
        ParallelConfig(
            distributed_executor_backend="uni",
            data_parallel_size=2,
            data_parallel_size_local=2,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            expert_placement_strategy="round_robin",
            eplb_config=EPLBConfig(freebalance_mode="migrate"),
        )


@pytest.mark.parametrize("communicator", ["torch_gloo", "nixl", "unknown"])
def test_freebalance_migration_rejects_unvalidated_transfer_backends(communicator):
    """Do not silently ignore the requested migration transport."""
    with pytest.raises(ValueError, match="torch_nccl or symm_mem"):
        ParallelConfig(
            distributed_executor_backend="uni",
            data_parallel_size=2,
            data_parallel_size_local=2,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            eplb_config=EPLBConfig(
                freebalance_mode="migrate", communicator=communicator
            ),
        )
