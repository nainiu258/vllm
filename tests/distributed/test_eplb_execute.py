# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random
from types import SimpleNamespace

import pytest
import torch
import torch.distributed

import vllm.distributed.eplb.eplb_communicator as eplb_comm
import vllm.utils.gpu_sync_debug as gsd
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.eplb.eplb_communicator import (
    create_eplb_communicator,
    has_nixl,
)
from vllm.distributed.eplb.rebalance_execute import (
    move_from_buffer,
    rearrange_expert_weights_inplace,
    transfer_layer,
)
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    get_tp_group,
)
from vllm.model_executor.models.interfaces import MixtureOfExperts
from vllm.platforms import current_platform

from .eplb_utils import distributed_run, set_env_vars_and_device


@pytest.mark.parametrize("dtype", [torch.float8_e8m0fnu, torch.float4_e2m1fn_x2])
def test_set_eplb_state_registers_byte_dtypes_as_uint8_views(dtype):
    """NCCL lacks these dtypes, so EPLB must see their bytes as uint8 views
    sharing storage with the parameter the kernel reads."""
    weight = torch.zeros(2, 8, dtype=torch.int32)
    scale = torch.zeros(2, 4, dtype=torch.uint8).view(dtype)
    layer = SimpleNamespace(
        get_expert_weights=lambda: [weight, scale],
        set_eplb_state=lambda **_: None,
    )
    model = SimpleNamespace(moe_layers=[layer])
    empty = torch.empty(0)
    MixtureOfExperts.set_eplb_state(model, empty, empty, empty)

    registered_weight, registered_scale = model.expert_weights[0]
    assert registered_weight is weight
    assert registered_scale.dtype == torch.uint8
    registered_scale.fill_(127)
    assert torch.equal(scale.view(torch.uint8), registered_scale)


def _skip_unless_symm_mem(world_size: int) -> None:
    if not current_platform.is_cuda() or not current_platform.is_fully_connected(
        [
            current_platform.visible_device_id_to_physical_device_id(i)
            for i in range(world_size)
        ]
    ):
        pytest.skip("symm_mem requires NVLink-connected CUDA GPUs")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gloo_receive_staging_does_not_force_gpu_sync(monkeypatch):
    """Gloo receives must reach the GPU without an implicit pageable copy."""
    monkeypatch.setattr(gsd, "_SYNC_CHECK_MODE", "error")
    monkeypatch.setattr(gsd, "_sync_check_enabled", True)
    gsd._install_copy_checkers()
    monkeypatch.setattr(eplb_comm, "is_local_first_rank", lambda: False)

    monkeypatch.setattr(
        eplb_comm,
        "P2POp",
        lambda op, tensor, peer=None, group=None, tag=0, group_peer=None: tensor,
    )

    def receive(tensors):
        for tensor in tensors:
            tensor.fill_(7)
        return []

    monkeypatch.setattr(eplb_comm, "batch_isend_irecv", receive)
    communicator = eplb_comm.TorchDistGlooStagedEplbCommunicator(cpu_group=None)
    dst = torch.empty(32, device="cuda")
    communicator.add_recv([dst], src_rank=1, expert_id=0)
    gsd.with_gpu_sync_check(communicator.execute)()
    torch.testing.assert_close(dst.cpu(), torch.full((32,), 7.0))


def create_expert_indices_with_redundancy(
    num_layers: int,
    num_logical_experts: int,
    total_physical_experts: int,
    redundancy_config: list[int],  # redundancy for each logical expert
) -> torch.Tensor:
    """Create expert indices with redundancy.

    Args:
        num_layers: number of layers
        num_logical_experts: number of logical experts
        total_physical_experts: total number of physical experts
        redundancy_config: redundancy for each logical expert

    Returns:
        indices: Shape (num_layers, total_physical_experts)

    """
    assert sum(redundancy_config) == total_physical_experts
    assert len(redundancy_config) == num_logical_experts

    indices = torch.zeros(num_layers, total_physical_experts, dtype=torch.long)

    for layer in range(num_layers):
        physical_pos = 0
        for logical_expert_id, redundancy in enumerate(redundancy_config):
            for _ in range(redundancy):
                indices[layer, physical_pos] = logical_expert_id
                physical_pos += 1

    # Shuffle the indices at dim 1
    for layer in range(num_layers):
        indices[layer] = indices[layer][torch.randperm(indices.shape[1])]

    return indices


def create_expert_weights(
    num_layers: int,
    num_local_experts: int,
    hidden_sizes: list[int],
    rank: int,
    device: torch.device,
    physical_to_logical_mapping: torch.Tensor,
) -> list[list[torch.Tensor]]:
    """Create fake expert weights tensor for testing.

    Use `arange` to generate predictable weights values, based on logical
    expert ID.
    All replicas of the same logical expert should have the same weights.

    Args:
        physical_to_logical_mapping: Shape (num_layers, num_local_experts)
            mapping[layer, physical_pos] = logical_expert_id

    """
    expert_weights = []

    for layer in range(num_layers):
        layer_weights = []
        for weight_idx, hidden_size in enumerate(hidden_sizes):
            weight_tensor = torch.zeros(
                num_local_experts, hidden_size, device=device, dtype=torch.float32
            )

            for local_expert in range(num_local_experts):
                # Get the logical expert ID for this physical expert
                global_pos = rank * num_local_experts + local_expert
                logical_expert_id = physical_to_logical_mapping[
                    layer, global_pos
                ].item()

                # Generate weights based on logical expert ID
                # (so that all replicas of the same logical expert have the
                # same weights)
                base_value = logical_expert_id * 1000 + layer * 100 + weight_idx * 10
                weight_tensor[local_expert] = torch.arange(
                    base_value,
                    base_value + hidden_size,
                    device=device,
                    dtype=torch.float32,
                )

            layer_weights.append(weight_tensor)
        expert_weights.append(layer_weights)

    return expert_weights


def create_redundancy_config(
    num_logical_experts: int,
    num_physical_experts: int,
) -> list[int]:
    """Create a redundancy configuration."""
    redundancy_config = [1] * num_logical_experts
    remaining = num_physical_experts - num_logical_experts
    # Randomly assign the remaining physical experts to the logical experts
    for _ in range(remaining):
        redundancy_config[random.choice(range(num_logical_experts))] += 1
    return redundancy_config


def verify_expert_weights_after_shuffle(
    expert_weights: list[list[torch.Tensor]],
    new_indices: torch.Tensor,
    hidden_sizes: list[int],
    ep_rank: int,
    num_local_experts: int,
) -> bool:
    """Verify the weights after shuffling are correct."""
    num_layers = len(expert_weights)
    ok = True

    for layer in range(num_layers):
        for weight_idx, hidden_size in enumerate(hidden_sizes):
            weight_tensor = expert_weights[layer][weight_idx]

            for local_expert in range(num_local_experts):
                # Calculate the global expert ID for this local expert
                global_pos = ep_rank * num_local_experts + local_expert
                expected_logical_expert = new_indices[layer, global_pos].item()

                # Check if the weights are correct
                actual_weights = weight_tensor[local_expert]
                expected_base = (
                    expected_logical_expert * 1000 + layer * 100 + weight_idx * 10
                )
                expected_weights = torch.arange(
                    expected_base,
                    expected_base + hidden_size,
                    device=actual_weights.device,
                    dtype=actual_weights.dtype,
                )

                if not torch.equal(actual_weights, expected_weights):
                    ok = False
                    actual_head = actual_weights[:8].detach().cpu().tolist()
                    expected_head = expected_weights[:8].detach().cpu().tolist()
                    print(
                        "verify_expert_weights_after_shuffle failed: "
                        f"rank={ep_rank}, "
                        f"layer={layer}, weight_idx={weight_idx}, "
                        f"local_expert={local_expert}, "
                        f"expected_logical_expert={expected_logical_expert}, "
                        f"actual_head={actual_head}, expected_head={expected_head}",
                        flush=True,
                    )

    return ok


def verify_redundant_experts_have_same_weights(
    expert_weights: list[list[torch.Tensor]],
    indices: torch.Tensor,
    hidden_sizes: list[int],
    ep_rank: int,
    world_size: int,
    num_local_experts: int,
    cpu_group,
) -> bool:
    """Verify that all replicas of the same logical expert have the same weights."""
    num_layers = len(expert_weights)
    total_physical_experts = world_size * num_local_experts
    # XPU: gloo does not support XPU tensors, so gather on CPU then move back.
    # CUDA: gloo supports CUDA tensors directly, keep original device.
    use_cpu_gather = current_platform.is_xpu()

    ok = True
    for layer in range(num_layers):
        # Collect weights for all physical experts for each weight matrix
        all_weights: list[torch.Tensor] = []

        for weight_idx, hidden_size in enumerate(hidden_sizes):
            orig_device = expert_weights[layer][weight_idx].device

            if use_cpu_gather:
                local_weights = expert_weights[layer][weight_idx].cpu()
                gather_device = "cpu"
            else:
                local_weights = expert_weights[layer][weight_idx]
                gather_device = orig_device

            # Create tensor to store all expert weights
            # Shape: [total_physical_experts, hidden_size]
            gathered_weights = torch.zeros(
                total_physical_experts,
                hidden_size,
                device=gather_device,
                dtype=local_weights.dtype,
            )

            # Split tensor along dim 0 into a list for all_gather
            gathered_weights_list = torch.chunk(gathered_weights, world_size, dim=0)

            torch.distributed.all_gather(
                list(gathered_weights_list),
                local_weights,
                group=cpu_group,
            )

            if use_cpu_gather:
                gathered_weights = gathered_weights.to(orig_device)
            all_weights.append(gathered_weights)

        # Verify that all replicas of the same logical expert have the same
        # weights
        logical_expert_weights: dict[int, dict[int, torch.Tensor]] = {}

        for physical_pos in range(total_physical_experts):
            logical_expert_id = int(indices[layer, physical_pos].item())

            if logical_expert_id not in logical_expert_weights:
                # First time encountering this logical expert, save its weights
                logical_expert_weights[logical_expert_id] = {
                    weight_idx: all_weights[weight_idx][physical_pos]
                    for weight_idx in range(len(hidden_sizes))
                }
            else:
                # Verify that current physical expert's weights match the
                # previously saved logical expert weights
                for weight_idx in range(len(hidden_sizes)):
                    if not torch.equal(
                        all_weights[weight_idx][physical_pos],
                        logical_expert_weights[logical_expert_id][weight_idx],
                    ):
                        ok = False
                        actual_head = (
                            all_weights[weight_idx][physical_pos][:8]
                            .detach()
                            .cpu()
                            .tolist()
                        )
                        reference_head = (
                            logical_expert_weights[logical_expert_id][weight_idx][:8]
                            .detach()
                            .cpu()
                            .tolist()
                        )
                        print(
                            "verify_redundant_experts_have_same_weights failed: "
                            f"rank={ep_rank}, "
                            f"layer={layer}, weight_idx={weight_idx}, "
                            f"logical_expert={logical_expert_id}, "
                            f"physical_pos={physical_pos}, "
                            f"actual_head={actual_head}, "
                            f"reference_head={reference_head}",
                            flush=True,
                        )

    return ok


def assert_verification_synced(local_ok: bool, msg: str, cpu_group) -> None:
    if current_platform.is_xpu():
        # XPU: default group backend (gloo) does not support XPU tensors;
        # use CPU tensor with cpu_group instead.
        ok_tensor = torch.tensor(
            [1 if local_ok else 0], device="cpu", dtype=torch.int32
        )
        torch.distributed.all_reduce(
            ok_tensor, op=torch.distributed.ReduceOp.MIN, group=cpu_group
        )
    else:
        # CUDA: nccl (default group) supports device tensors directly.
        device = torch.accelerator.current_accelerator()
        ok_tensor = torch.tensor(
            [1 if local_ok else 0], device=device, dtype=torch.int32
        )
        torch.distributed.all_reduce(ok_tensor, op=torch.distributed.ReduceOp.MIN)
    assert bool(ok_tensor.item()), msg


def create_eplb_communicator_or_raise(
    *, group_coordinator, backend, expert_weights, expert_buffer
):
    try:
        return create_eplb_communicator(
            group_coordinator=group_coordinator,
            backend=backend,
            expert_weights=expert_weights,
            expert_buffer=expert_buffer,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to create EPLB communicator for backend={backend}: {exc}"
        ) from exc


def _test_async_transfer_layer_without_mtp_worker(
    env,
    world_size: int,
    num_layers: int,
    num_local_experts: int,
    num_logical_experts: int,
    eplb_communicator: str,
) -> None:
    set_env_vars_and_device(env)

    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size

    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )

        ep_group_coordinator = get_tp_group()
        ep_group = ep_group_coordinator.device_group
        cpu_group = ep_group_coordinator.cpu_group
        ep_rank = torch.distributed.get_rank()
        accelerator_type = torch.accelerator.current_accelerator().type
        device = torch.device(f"{accelerator_type}:{ep_rank}")

        total_physical_experts = world_size * num_local_experts
        hidden_sizes = [16, 32]

        redundancy_config = create_redundancy_config(
            num_logical_experts,
            total_physical_experts,
        )
        old_indices = create_expert_indices_with_redundancy(
            num_layers,
            num_logical_experts,
            total_physical_experts,
            redundancy_config,
        )

        new_redundancy_config = create_redundancy_config(
            num_logical_experts,
            total_physical_experts,
        )
        new_indices = create_expert_indices_with_redundancy(
            num_layers,
            num_logical_experts,
            total_physical_experts,
            new_redundancy_config,
        )

        expert_weights = create_expert_weights(
            num_layers,
            num_local_experts,
            hidden_sizes,
            ep_rank,
            device,
            old_indices,
        )
        old_indices_cpu = old_indices.cpu()
        new_indices_cpu = new_indices.cpu()

        expert_buffer = [torch.empty_like(w) for w in expert_weights[0]]
        stream = torch.Stream(device=device)

        communicator = create_eplb_communicator_or_raise(
            group_coordinator=ep_group_coordinator,
            backend=eplb_communicator,
            expert_weights=expert_weights,
            expert_buffer=expert_buffer,
        )
        expert_buffer = communicator.owned_expert_buffer or expert_buffer
        communicator.set_stream(stream)

        for layer_idx in range(num_layers):
            transfer_metadata = transfer_layer(
                old_layer_indices=old_indices_cpu[layer_idx],
                new_layer_indices=new_indices_cpu[layer_idx],
                expert_weights=expert_weights[layer_idx],
                expert_weights_buffer=expert_buffer,
                ep_group=ep_group,
                communicator=communicator,
                stream=stream,
                layer_idx=layer_idx,
            )
            stream.synchronize()
            move_from_buffer(
                expert_weights=expert_weights[layer_idx],
                expert_weights_buffers=expert_buffer,
                transfer_metadata=transfer_metadata,
                new_indices=new_indices_cpu[layer_idx].numpy(),
                ep_rank=ep_rank,
            )
            # As in the async worker: expert_buffer writes are not stream-ordered.
            torch.accelerator.current_stream().synchronize()

    local_ok = verify_expert_weights_after_shuffle(
        expert_weights,
        new_indices,
        hidden_sizes,
        ep_rank,
        num_local_experts,
    )
    local_ok = (
        verify_redundant_experts_have_same_weights(
            expert_weights,
            new_indices,
            hidden_sizes,
            ep_rank,
            world_size,
            num_local_experts,
            cpu_group=cpu_group,
        )
        and local_ok
    )
    assert_verification_synced(
        local_ok,
        "Async transfer verification failed on at least one rank. "
        "See logs for details.",
        cpu_group=cpu_group,
    )


def _test_rearrange_expert_weights_with_redundancy(
    env,
    world_size,
    num_layers,
    num_local_experts,
    num_logical_experts,
    eplb_communicator: str,
) -> None:
    # Initialize model parallel (using tensor parallel as an entrypoint
    # to expert parallel)
    set_env_vars_and_device(env)

    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size

    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )

        ep_group_coordinator = get_tp_group()
        ep_group = ep_group_coordinator.device_group
        cpu_group = ep_group_coordinator.cpu_group
        ep_rank = torch.distributed.get_rank()
        accelerator_type = torch.accelerator.current_accelerator().type
        device = torch.device(f"{accelerator_type}:{ep_rank}")

        # Test parameters
        total_physical_experts = world_size * num_local_experts
        hidden_sizes = [32, 64]  # Two different weight matrices

        # Create old expert indices (with redundancy)
        redundancy_config = create_redundancy_config(
            num_logical_experts, total_physical_experts
        )

        old_indices = create_expert_indices_with_redundancy(
            num_layers,
            num_logical_experts,
            total_physical_experts,
            redundancy_config,
        )

        # Create new expert indices (with redundancy)
        new_redundancy_config = create_redundancy_config(
            num_logical_experts, total_physical_experts
        )
        new_indices = create_expert_indices_with_redundancy(
            num_layers,
            num_logical_experts,
            total_physical_experts,
            new_redundancy_config,
        )

        # Create expert weights
        expert_weights = create_expert_weights(
            num_layers, num_local_experts, hidden_sizes, ep_rank, device, old_indices
        )

        expert_buffer = [torch.empty_like(w) for w in expert_weights[0]]
        communicator = create_eplb_communicator_or_raise(
            group_coordinator=ep_group_coordinator,
            backend=eplb_communicator,
            expert_weights=expert_weights,
            expert_buffer=expert_buffer,
        )
        expert_buffer = communicator.owned_expert_buffer or expert_buffer

        # Execute weight rearrangement
        rearrange_expert_weights_inplace(
            old_indices,
            new_indices,
            expert_weights,
            expert_buffer,
            ep_group,
            communicator,
        )

    # Verify the rearrangement result
    local_ok = verify_expert_weights_after_shuffle(
        expert_weights,
        new_indices,
        hidden_sizes,
        ep_rank,
        num_local_experts,
    )

    local_ok = (
        verify_redundant_experts_have_same_weights(
            expert_weights,
            new_indices,
            hidden_sizes,
            ep_rank,
            world_size,
            num_local_experts,
            cpu_group=cpu_group,
        )
        and local_ok
    )
    assert_verification_synced(
        local_ok,
        "Rearrange verification failed on at least one rank. See logs for details.",
        cpu_group=cpu_group,
    )


@pytest.mark.parametrize(
    "world_size,num_layers,num_local_experts,num_logical_experts",
    [
        # 2 GPU, 2 experts per GPU
        # 3 logical experts, 4 physical experts, 1 redundant experts
        (2, 1, 2, 3),
        # 2 GPU, 3 experts per GPU
        # 4 logical experts, 6 physical experts, 2 redundant experts
        (2, 2, 3, 4),
        # 2 GPU, 8 experts per GPU
        # 16 logical experts, 16 physical experts, 0 redundant experts
        (2, 4, 8, 16),
        # 4 GPU, 2 experts per GPU
        # 6 logical experts, 8 physical experts, 2 redundant experts
        (4, 1, 2, 6),
        # 4 GPU, 2 experts per GPU
        # 5 logical experts, 8 physical experts, 3 redundant experts
        (4, 2, 2, 5),
        # 4 GPU, 8 experts per GPU
        # 16 logical experts, 32 physical experts, 16 redundant experts
        (4, 8, 8, 16),
    ],
)
@pytest.mark.parametrize(
    "eplb_communicator",
    ["torch_nccl", "torch_gloo", "torch_xccl", "pynccl", "nixl", "symm_mem"],
)
def test_rearrange_expert_weights_with_redundancy(
    world_size,
    num_layers,
    num_local_experts,
    num_logical_experts,
    eplb_communicator,
):
    """Test the functionality of rearranging expert weights with redundancy."""
    if eplb_communicator == "nixl" and not has_nixl():
        pytest.skip("NIXL is not available")
    if eplb_communicator == "nixl" and current_platform.is_xpu():
        pytest.skip("NIXL does not support XPU")
    if eplb_communicator in ("torch_nccl", "pynccl") and not torch.cuda.is_available():
        pytest.skip(f"{eplb_communicator} requires CUDA")
    if eplb_communicator == "torch_xccl" and not current_platform.is_xpu():
        pytest.skip("torch_xccl requires XPU")
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    if eplb_communicator == "symm_mem":
        _skip_unless_symm_mem(world_size)
    distributed_run(
        _test_rearrange_expert_weights_with_redundancy,
        world_size,
        num_layers,
        num_local_experts,
        num_logical_experts,
        eplb_communicator,
    )


def _test_rearrange_expert_weights_no_change(env, world_size) -> None:
    set_env_vars_and_device(env)

    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size

    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )

        ep_group_coordinator = get_tp_group()
        ep_group = ep_group_coordinator.device_group
        cpu_group = ep_group_coordinator.cpu_group
        ep_rank = torch.distributed.get_rank()
        accelerator_type = torch.accelerator.current_accelerator().type
        device = torch.device(f"{accelerator_type}:{ep_rank}")

        num_layers = 2
        num_local_experts = 2
        total_physical_experts = world_size * num_local_experts
        num_logical_experts = total_physical_experts // 2  # Some redundancy
        hidden_sizes = [32, 64]

        # Create redundancy configuration
        redundancy_config = [2] * num_logical_experts

        # Same indices - no change
        indices = create_expert_indices_with_redundancy(
            num_layers, num_logical_experts, total_physical_experts, redundancy_config
        )

        expert_weights = create_expert_weights(
            num_layers, num_local_experts, hidden_sizes, ep_rank, device, indices
        )

        # Save original weights
        original_weights = []
        for layer_weights in expert_weights:
            layer_copy = []
            for weight in layer_weights:
                layer_copy.append(weight.clone())
            original_weights.append(layer_copy)

        expert_buffer = [torch.empty_like(w) for w in expert_weights[0]]
        default_backend = "torch_xccl" if current_platform.is_xpu() else "torch_nccl"
        communicator = create_eplb_communicator_or_raise(
            group_coordinator=ep_group_coordinator,
            backend=default_backend,
            expert_weights=expert_weights,
            expert_buffer=expert_buffer,
        )

        # Execute rearrangement (should be no change)
        rearrange_expert_weights_inplace(
            indices,
            indices,  # Same indices
            expert_weights,
            expert_buffer,
            ep_group,
            communicator,
        )

    # Verify that the weights have not changed
    local_ok = True
    for layer in range(num_layers):
        for weight_idx in range(len(hidden_sizes)):
            if not torch.equal(
                expert_weights[layer][weight_idx],
                original_weights[layer][weight_idx],
            ):
                local_ok = False
                print(
                    "test_rearrange_expert_weights_no_change failed: "
                    f"layer={layer}, weight_idx={weight_idx}",
                    flush=True,
                )
    assert_verification_synced(
        local_ok,
        "No-change EPLB verification failed on at least one rank.",
        cpu_group=cpu_group,
    )


@pytest.mark.parametrize(
    "world_size,num_layers,num_local_experts,num_logical_experts",
    [
        (2, 2, 2, 3),
    ],
)
@pytest.mark.parametrize(
    "eplb_communicator", ["torch_gloo", "torch_xccl", "nixl", "symm_mem"]
)
def test_async_transfer_layer_without_mtp(
    world_size: int,
    num_layers: int,
    num_local_experts: int,
    num_logical_experts: int,
    eplb_communicator: str,
):
    """Exercise async EPLB transfer path without MTP/spec decode."""
    if eplb_communicator == "nixl" and not has_nixl():
        pytest.skip("NIXL is not available")
    if eplb_communicator == "nixl" and current_platform.is_xpu():
        pytest.skip("NIXL does not support XPU")
    if eplb_communicator == "torch_xccl" and not current_platform.is_xpu():
        pytest.skip("torch_xccl requires XPU")
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    if eplb_communicator == "symm_mem":
        _skip_unless_symm_mem(world_size)

    distributed_run(
        _test_async_transfer_layer_without_mtp_worker,
        world_size,
        num_layers,
        num_local_experts,
        num_logical_experts,
        eplb_communicator,
    )


@pytest.mark.parametrize("world_size", [2, 4])
def test_rearrange_expert_weights_no_change(world_size):
    """Test that when the indices do not change, the weights should remain
    unchanged.
    """
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    distributed_run(
        _test_rearrange_expert_weights_no_change,
        world_size,
    )


def _test_rearrange_expert_weights_profile_mode(env, world_size) -> None:
    set_env_vars_and_device(env)

    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size

    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )

        ep_group_coordinator = get_tp_group()
        ep_group = ep_group_coordinator.device_group
        cpu_group = ep_group_coordinator.cpu_group
        ep_rank = torch.distributed.get_rank()
        accelerator_type = torch.accelerator.current_accelerator().type
        device = torch.device(f"{accelerator_type}:{ep_rank}")

        num_layers = 1
        num_local_experts = 2
        total_physical_experts = world_size * num_local_experts
        num_logical_experts = total_physical_experts // 2
        hidden_sizes = [32]

        # Create different index distributions
        old_redundancy = create_redundancy_config(
            num_logical_experts, total_physical_experts
        )
        new_redundancy = create_redundancy_config(
            num_logical_experts, total_physical_experts
        )

        old_indices = create_expert_indices_with_redundancy(
            num_layers, num_logical_experts, total_physical_experts, old_redundancy
        )
        new_indices = create_expert_indices_with_redundancy(
            num_layers, num_logical_experts, total_physical_experts, new_redundancy
        )

        expert_weights = create_expert_weights(
            num_layers, num_local_experts, hidden_sizes, ep_rank, device, old_indices
        )

        # Save original weights
        original_weights = []
        for layer_weights in expert_weights:
            layer_copy = []
            for weight in layer_weights:
                layer_copy.append(weight.clone())
            original_weights.append(layer_copy)

        expert_buffer = [torch.empty_like(w) for w in expert_weights[0]]
        default_backend = "torch_xccl" if current_platform.is_xpu() else "torch_nccl"
        communicator = create_eplb_communicator_or_raise(
            group_coordinator=ep_group_coordinator,
            backend=default_backend,
            expert_weights=expert_weights,
            expert_buffer=expert_buffer,
        )

        # Execute profile mode rearrangement
        rearrange_expert_weights_inplace(
            old_indices,
            new_indices,
            expert_weights,
            expert_buffer,
            ep_group,
            communicator,
            is_profile=True,
        )

    # In profile mode, the weights should remain unchanged
    local_ok = True
    for layer in range(num_layers):
        for weight_idx in range(len(hidden_sizes)):
            if not torch.equal(
                expert_weights[layer][weight_idx],
                original_weights[layer][weight_idx],
            ):
                local_ok = False
                print(
                    "test_rearrange_expert_weights_profile_mode failed: "
                    f"layer={layer}, weight_idx={weight_idx}",
                    flush=True,
                )
    assert_verification_synced(
        local_ok,
        "Profile-mode EPLB verification failed on at least one rank.",
        cpu_group=cpu_group,
    )


@pytest.mark.parametrize("world_size", [2, 4])
def test_rearrange_expert_weights_profile_mode(world_size):
    """Test profile mode (should not copy actual weights)"""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    distributed_run(
        _test_rearrange_expert_weights_profile_mode,
        world_size,
    )


def _test_eplb_communicator_pipeline_parallel(env, world_size, backend):
    set_env_vars_and_device(env)
    config = VllmConfig()
    config.parallel_config.tensor_parallel_size = 2
    config.parallel_config.pipeline_parallel_size = world_size // 2

    with set_current_vllm_config(config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=world_size // 2,
        )
        ep_group = get_tp_group()
        peer_rank = 1 - ep_group.rank_in_group
        rank = torch.distributed.get_rank()
        send_tensor = torch.full((16,), rank, device="cuda", dtype=torch.int32)
        recv_tensor = torch.empty_like(send_tensor)
        communicator = create_eplb_communicator_or_raise(
            group_coordinator=ep_group,
            backend=backend,
            expert_weights=[[send_tensor]],
            expert_buffer=[recv_tensor],
        )
        communicator.add_send([send_tensor], peer_rank, expert_id=0)
        communicator.add_recv([recv_tensor], peer_rank, expert_id=0)
        communicator.execute()

        expected = torch.full_like(recv_tensor, ep_group.ranks[peer_rank])
        torch.testing.assert_close(recv_tensor, expected)


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("backend", ["torch_nccl", "torch_gloo"])
def test_eplb_communicator_pipeline_parallel(world_size, backend):
    """Transfer weights within each PP stage, including nonzero global ranks."""
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs to run the test")
    distributed_run(_test_eplb_communicator_pipeline_parallel, world_size, backend)


def _test_freebalance_global_statistics_worker(env, world_size, model_path):
    from vllm.config import ModelConfig, ParallelConfig
    from vllm.config.parallel import EPLBConfig
    from vllm.distributed.eplb.freebalance import (
        FreeBalanceBudget,
        FreeBalanceCoordinator,
        FreeBalancePlacement,
    )
    from vllm.distributed.parallel_state import get_ep_group, get_eplb_group
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer
    from vllm.utils.torch_utils import set_default_torch_dtype

    set_env_vars_and_device(env)
    rank = int(env["RANK"])
    config = VllmConfig(
        model_config=ModelConfig(
            model=model_path,
            dtype="bfloat16",
            enforce_eager=True,
            skip_tokenizer_init=True,
            max_model_len=64,
        ),
        parallel_config=ParallelConfig(
            data_parallel_size=world_size,
            data_parallel_size_local=world_size,
            data_parallel_rank=rank,
            data_parallel_rank_local=rank,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            distributed_executor_backend="uni",
            eplb_config=EPLBConfig(freebalance_mode="observe"),
        ),
        kernel_config={"moe_backend": "triton", "enable_jit_warmup": False},
    )
    device = torch.device(f"cuda:{rank}")
    with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16):
        ensure_model_parallel_initialized(1, 1)
        layer = Qwen3MoeDecoderLayer(config, prefix="model.layers.3").to(device)
        coordinator = FreeBalanceCoordinator.from_model(
            torch.nn.Sequential(layer), device
        )
        assert get_eplb_group().device_group is not get_ep_group().device_group
        observer = layer.freebalance_observer
        with torch.no_grad():
            observer.gate.weight.copy_(torch.eye(4, 128, device=device))
        assert coordinator.begin_batch(0, False) is None
        assert (
            coordinator.begin_batch(1, rank == 0) is None
        )  # One decode/mixed rank vetoes.
        assert coordinator.begin_batch(1, True, ready=rank == 0) is None
        bad_budget = FreeBalanceBudget(
            (float("nan"), 2.0) if rank else (2.0, 2.0), ((0.0, 2.0), (2.0, 0.0))
        )
        with pytest.raises(ValueError, match="budgets"):
            coordinator.begin_batch(1, True, budget=bad_budget)
        saved = []
        for n0, n1 in ((3, 0), (2, 5), (0, 4)):
            local_tokens = (n0, n1)[rank]
            sizes = (max(1, n0) + 2, max(1, n1) + 2)  # dummy rows and tail padding
            budget = FreeBalanceBudget(
                (2.0 + rank, 2.0 + rank), ((0.0, 4.0 + rank), (4.0 + rank, 0.0))
            )
            batch = coordinator.begin_batch(
                local_tokens,
                local_tokens > 0,
                actual_start=sum(sizes[:rank]),
                budget=budget,
            )
            assert batch.context.tokens_across_ranks == (n0, n1)
            assert batch.context.budget == FreeBalanceBudget(
                (2.0, 2.0), ((0.0, 4.0), (4.0, 0.0))
            )
            assert batch.context.placements[0].physical_to_logical.tolist() == [
                0,
                1,
                2,
                3,
            ]
            x = torch.zeros(sizes[rank], 128, dtype=torch.bfloat16, device=device)
            x[:, :4] = torch.tensor(
                [4.0, 3.0, 2.0, 1.0] if rank == 0 else [1.0, 2.0, 3.0, 4.0],
                device=device,
            )
            actual = torch.tensor(
                [[0, 1]] * sizes[0] + [[3, 2]] * sizes[1],
                dtype=torch.int32,
                device=device,
            )
            with set_forward_context(None, config):
                p = observer.predict(x, batch)
                observer.record_actual(actual)
            coordinator.finish_batch(batch)
            w = batch.workloads[0]
            torch.testing.assert_close(
                w.expert_counts,
                torch.tensor([n0, n0, n1, n1], device=device),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(w.actual_counts, w.expert_counts, rtol=0, atol=0)
            assert p.expert_counts.sum().item() == 2 * local_tokens
            metrics = batch.observations[0].metrics()
            assert metrics["global_tokens"] == n0 + n1
            assert metrics["global_actual_assignments"] == 2 * (n0 + n1)
            assert metrics["global_topk_hit"] == 1.0
            assert metrics["global_count_error"] == 0.0
            saved.append((batch, p, w))
        assert saved[0][2].expert_counts.tolist() == [3, 3, 0, 0]
        assert (
            saved[0][2].expert_counts.data_ptr() != saved[1][2].expert_counts.data_ptr()
        )
        assert saved[1][0].context.batch_id == saved[0][0].context.batch_id + 1
        mismatched = FreeBalanceCoordinator(
            (FreeBalancePlacement(3, 0, rank, torch.arange(4)),),
            device,
            get_eplb_group(),
        )
        with pytest.raises(RuntimeError, match="placement version mismatch"):
            mismatched.begin_batch(1, True)
        # A late result from an earlier batch must fail on every rank, before NCCL.
        batch = coordinator.begin_batch(1, True)
        with (
            set_forward_context(None, config),
            pytest.raises(RuntimeError, match="layer or batch"),
        ):
            if rank == 0:
                observer.predict(
                    torch.ones(1, 128, dtype=torch.bfloat16, device=device), batch
                )
            else:
                coordinator.aggregate_prediction(saved[0][1], saved[0][0])
        phases = FreeBalanceCoordinator(
            (FreeBalancePlacement(3, 0, 0, torch.arange(4)),), device, get_eplb_group()
        )
        batch = phases.begin_batch(1, True)
        with pytest.raises(RuntimeError, match="phase mismatch"):
            if rank == 0:
                phases.finish_batch(batch)
            else:
                phases.aggregate_prediction(saved[0][1], batch)
        torch.cuda.synchronize()


@pytest.mark.distributed
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA observation only")
def test_freebalance_global_statistics_with_idle_ranks(tmp_path):
    """Real DP+EP groups agree on counts, eligibility and budget with padding."""
    from transformers import Qwen3MoeConfig

    Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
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
    ).save_pretrained(tmp_path)
    distributed_run(_test_freebalance_global_statistics_worker, 2, str(tmp_path))


def _test_freebalance_dp_llm_worker(env, world_size, model_path, mode="observe"):
    import logging

    from tests.conftest import VllmRunner
    from vllm import SamplingParams
    from vllm.distributed.parallel_state import get_eplb_group

    set_env_vars_and_device(env)
    rank = int(env["RANK"])
    with VllmRunner(
        model_path,
        dtype="bfloat16",
        enforce_eager=True,
        skip_tokenizer_init=True,
        distributed_executor_backend="external_launcher",
        data_parallel_size=world_size,
        data_parallel_size_local=world_size,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        eplb_config={"freebalance_mode": mode},
        max_model_len=64,
        max_num_seqs=2,
        max_num_batched_tokens=16,
        gpu_memory_utilization=0.15,
        kv_cache_memory_bytes=4 * 1024 * 1024,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        default_torch_num_threads=1,
        kernel_config={"moe_backend": "triton", "enable_jit_warmup": False},
    ) as runner:
        records = []

        class Handler(logging.Handler):
            def emit(self, record):
                if record.msg == "FreeBalance observation: %s":
                    records.append(dict(record.args))

        logger = logging.getLogger("vllm.v1.worker.gpu.model_runner")
        handler = Handler()
        logger.addHandler(handler)
        params = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True)
        try:
            for lengths in ((8, 3), (8, 0), (0, 5), (0, 5)):
                records.clear()
                length = lengths[rank]
                prompts = (
                    [{"prompt_token_ids": list(range(1, length + 1))}] if length else []
                )
                outputs = runner.llm.generate(prompts, params, use_tqdm=False)
                assert len(outputs) == int(length > 0)
                if outputs:
                    assert len(outputs[0].outputs[0].token_ids) == 2
                if mode == "migrate":

                    def migration_records(model):
                        return model.freebalance_coordinator.migrator.records.copy()

                    migrated = runner.llm.apply_model(migration_records)[0]
                    assert len(migrated) == 1
                    assert migrated[0]["swaps"] == 0
                    assert migrated[0]["placement_versions"] == [0]
                    assert migrated[0]["skipped_reason"] == "small_window_support_limit"
                    assert migrated[0]["tokens_across_ranks"] == list(lengths)
                    assert not records
                    runner.llm.apply_model(
                        lambda model: (
                            model.freebalance_coordinator.migrator.records.clear()
                        )
                    )
                    continue
                assert len(records) == 1  # No decode or warmup observations.
                record = records[0]
                assert record["tokens"] == length
                assert record["global_tokens"] == sum(lengths)
                assert record["global_predicted_assignments"] == 2 * sum(lengths)
                assert record["global_actual_assignments"] == 2 * sum(lengths)
                assert record["layer"] == 3 and record["moe_layer"] == 0
                gathered = [None] * world_size
                torch.distributed.all_gather_object(
                    gathered, record, group=get_eplb_group().cpu_group
                )
                for key in (
                    "batch_id",
                    "placement_version",
                    "global_tokens",
                    "global_topk_hit",
                    "global_count_error",
                ):
                    assert gathered[0][key] == gathered[1][key], key
                assert [r["tokens"] for r in gathered] == list(lengths)
            if mode == "migrate":
                # Unequal requests with a 16-token scheduler budget exercise
                # chunked prefill, batch>1 and prefill/decode overlap.
                runner.llm.apply_model(
                    lambda model: model.freebalance_coordinator.migrator.records.clear()
                )
                batch_prompts = [
                    {"prompt_token_ids": list(range(1, n + 1))} for n in (8, 32)
                ]
                outputs = runner.llm.generate(batch_prompts, params, use_tqdm=False)
                assert len(outputs) == 2
                assert all(len(out.outputs[0].token_ids) == 2 for out in outputs)
                rows = runner.llm.apply_model(migration_records)[0]
                assert rows
                assert all(row["swaps"] == 0 for row in rows)
                assert len(rows) < 5  # Decode/mixed forwards do not schedule swaps.
        except Exception:
            import traceback

            traceback.print_exc()
            raise
        finally:
            logger.removeHandler(handler)


@pytest.mark.distributed
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA observation only")
@pytest.mark.parametrize("mode", ["observe", "migrate"])
def test_freebalance_dp_llm_includes_idle_rank(tmp_path, mode):
    """LLM entry point counts only originating tokens, including zero-work peers."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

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
    distributed_run(_test_freebalance_dp_llm_worker, 2, str(tmp_path), mode)


def _test_oewf_qwen_entrypoint_worker(env, world_size, model_path):
    from tests.conftest import VllmRunner
    from vllm import SamplingParams
    from vllm.distributed.eplb.oewf import OewfRuntime

    set_env_vars_and_device(env)
    rank = int(env["RANK"])
    lengths = (32, 256) if world_size == 2 else (32, 64, 128, 256)
    with VllmRunner(
        model_path,
        dtype="bfloat16",
        enforce_eager=True,
        skip_tokenizer_init=True,
        distributed_executor_backend="external_launcher",
        data_parallel_size=world_size,
        data_parallel_size_local=world_size,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        max_model_len=272,
        max_num_seqs=1,
        max_num_batched_tokens=256,
        gpu_memory_utilization=0.15,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        default_torch_num_threads=1,
        kernel_config={"moe_backend": "triton", "enable_jit_warmup": False},
    ) as runner:

        def install(model):
            model.oewf_runtime = OewfRuntime(model, buffer_experts=2, early_experts=1)

        runner.llm.apply_model(install)
        prompt = {"prompt_token_ids": [1 + i % 100 for i in range(lengths[rank])]}
        params = SamplingParams(
            temperature=0, max_tokens=3, ignore_eos=True, logprobs=5
        )
        reference = runner.llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
        try:
            for mode in ("async", "original", "estimate", "early", "hybrid"):

                def activate(model, mode=mode):
                    model.oewf_runtime.configure(mode, lengths)

                runner.llm.apply_model(activate)
                output = runner.llm.generate([prompt], params, use_tqdm=False)[
                    0
                ].outputs[0]
                assert output.token_ids == reference.token_ids
                for a, b, token in zip(
                    reference.logprobs, output.logprobs, output.token_ids
                ):
                    assert abs(a[token].logprob - b[token].logprob) <= 0.05

                def results(model):
                    r = model.oewf_runtime
                    return r.records, r.active

                records, active = runner.llm.apply_model(results)[0]
                assert not active  # Decode returned to the native path.
                assert len(records) == 3
                assert [r["layer"] for r in records] == [0, 1, 2]
                assert all(r["assignments"] == sum(lengths) * 2 for r in records)
        finally:
            runner.llm.apply_model(lambda model: model.oewf_runtime.close())


@pytest.mark.distributed
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA BF16 prototype")
@pytest.mark.parametrize("world_size", [2, 4])
def test_oewf_qwen_prefill_preserves_outputs_and_native_decode(tmp_path, world_size):
    """Real DP LLM routing executes every assignment once and keeps decode native."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=512,
    )
    Qwen3MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    distributed_run(_test_oewf_qwen_entrypoint_worker, world_size, str(tmp_path))


def _test_freebalance_fixed_swaps_worker(env, world_size, model_path, communicator):
    from tests.conftest import VllmRunner
    from vllm import SamplingParams
    from vllm.distributed.eplb.freebalance import (
        FreeBalanceBudget,
        FreeBalancePlan,
        FreeBalanceSwap,
    )
    from vllm.distributed.parallel_state import get_eplb_group

    set_env_vars_and_device(env)
    rank = int(env["RANK"])
    with VllmRunner(
        model_path,
        dtype="bfloat16",
        enforce_eager=True,
        skip_tokenizer_init=True,
        distributed_executor_backend="external_launcher",
        data_parallel_size=world_size,
        data_parallel_size_local=world_size,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        eplb_config={"freebalance_mode": "migrate", "communicator": communicator},
        max_model_len=64,
        max_num_seqs=1,
        max_num_batched_tokens=32,
        gpu_memory_utilization=0.15,
        kv_cache_memory_bytes=1024 * 1024,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        kernel_config={"moe_backend": "triton", "enable_jit_warmup": False},
    ) as runner:

        def snapshot(model):
            c = model.freebalance_coordinator
            layer = c.migrator.layers[0]
            return [t.detach().cpu().clone() for t in c.migrator.weights(layer)]

        before = runner.llm.apply_model(snapshot)[0]
        originals = [None] * world_size
        torch.distributed.all_gather_object(
            originals, before, group=get_eplb_group().cpu_group
        )
        prompt = {"prompt_token_ids": list(range(1, 17))}
        params = SamplingParams(
            temperature=0, max_tokens=3, ignore_eos=True, logprobs=5
        )
        reference = runner.llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
        for round_id in range(2):

            def swap(model):
                c = model.freebalance_coordinator
                old = c.placements[0]
                slots = len(old.physical_to_logical) // world_size
                changed = old.physical_to_logical.clone()
                swaps = (FreeBalanceSwap(0, 0, 1, 0), FreeBalanceSwap(0, 1, 1, 1))
                for s in swaps:
                    a, b = (
                        s.src_rank * slots + s.src_slot,
                        s.dst_rank * slots + s.dst_slot,
                    )
                    changed[a], changed[b] = changed[b].clone(), changed[a].clone()
                budget = FreeBalanceBudget(
                    (10,) * world_size,
                    tuple(
                        tuple(10 if a != b else 0 for b in range(world_size))
                        for a in range(world_size)
                    ),
                )
                event = torch.cuda.Event()
                event.record()
                empty = FreeBalancePlan(
                    old, budget, (), old.physical_to_logical.clone()
                )
                c.migrator.apply_fixed_plan(empty, event)
                assert c.placements[0].version == old.version
                plan = FreeBalancePlan(old, budget, swaps, changed)
                c.migrator.apply_fixed_plan(plan, event)
                with pytest.raises(RuntimeError, match="stale or inconsistent"):
                    c.migrator.apply_fixed_plan(plan, event)
                return changed.tolist(), c.placements[0].version

            mapping, version = runner.llm.apply_model(swap)[0]
            assert version == round_id + 1
            after = runner.llm.apply_model(snapshot)[0]
            slots = 8 // world_size
            for slot, expert in enumerate(mapping[rank * slots : (rank + 1) * slots]):
                src_rank, src_slot = divmod(expert, slots)
                for actual, expected in zip(after, originals[src_rank]):
                    assert torch.equal(actual[slot], expected[src_slot])
            output = runner.llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
            assert output.token_ids == reference.token_ids
            for a, b in zip(output.logprobs, reference.logprobs):
                assert a.keys() == b.keys()
                assert max(abs(a[t].logprob - b[t].logprob) for t in a) <= 0.05
        assert runner.llm.apply_model(snapshot)[0][0].equal(before[0])


@pytest.mark.distributed
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA BF16 migration")
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("communicator", ["torch_nccl", "symm_mem"])
def test_freebalance_fixed_swaps_keep_real_weights_and_logical_outputs(
    tmp_path, world_size, communicator
):
    """Multiple staged swaps and reverse swaps preserve each logical expert tensor."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )
    Qwen3MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    distributed_run(
        _test_freebalance_fixed_swaps_worker, world_size, str(tmp_path), communicator
    )


def _test_freebalance_pinned_prediction_worker(env, world_size, model_path):
    from tests.conftest import VllmRunner
    from vllm import SamplingParams

    set_env_vars_and_device(env)
    rank = int(env["RANK"])
    with VllmRunner(
        model_path,
        dtype="bfloat16",
        enforce_eager=True,
        skip_tokenizer_init=True,
        distributed_executor_backend="external_launcher",
        data_parallel_size=world_size,
        data_parallel_size_local=world_size,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        eplb_config={"freebalance_mode": "migrate"},
        max_model_len=16400,
        max_num_seqs=1,
        max_num_batched_tokens=16385,
        gpu_memory_utilization=0.15,
        kv_cache_memory_bytes=16 * 1024 * 1024,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        default_torch_num_threads=1,
        kernel_config={"moe_backend": "triton", "enable_jit_warmup": False},
    ) as runner:

        def staged(model):
            migrator = model.freebalance_coordinator.migrator
            host = migrator.prediction_cpu
            records = migrator.records.copy()
            migrator.records.clear()
            return host.is_pinned(), host.data_ptr(), host.clone(), records

        params = SamplingParams(
            temperature=0, max_tokens=2, ignore_eos=True, logprobs=5
        )
        pointer = None
        reference = None
        for lengths in ((16384, 16384), (16385, 16384), (16384, 16384)):
            prompt = {"prompt_token_ids": [1 + i % 100 for i in range(lengths[rank])]}
            result = runner.llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
            pinned, current, counts, records = runner.llm.apply_model(staged)[0]
            assert pinned
            assert counts.dtype == torch.int64 and counts.shape == (8,)
            assert int(counts.sum()) == lengths[rank] * 2
            assert len(records) == 1 and records[0]["swaps"] == 0
            assert records[0]["new_version"] == 0
            assert records[0]["actual_max_mean_before"] > 0
            if pointer is None:
                pointer = current
            assert pointer == current
            if lengths == (16384, 16384):
                if reference is None:
                    reference = result
                else:
                    assert result.token_ids == reference.token_ids
                    for a, b in zip(result.logprobs, reference.logprobs):
                        assert a.keys() == b.keys()
                        assert all(a[token].logprob == b[token].logprob for token in a)


@pytest.mark.distributed
@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="CUDA pinned migration staging"
)
def test_freebalance_pinned_prediction_staging_preserves_counts_across_batches(
    tmp_path,
):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=16400,
    )
    Qwen3MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    distributed_run(_test_freebalance_pinned_prediction_worker, 2, str(tmp_path))
