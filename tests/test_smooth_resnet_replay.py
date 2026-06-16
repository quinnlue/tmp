"""GATE: the meta-smooth Bottleneck ResNet (``metasmooth.SmoothResNet``) must be
safe for the functional / REPLAY metagradient engine.

These CPU/float64 tests mirror ``test_replay.py`` but swap the tiny ViT oracle for
a tiny ``SmoothResNet`` so we verify, before spending GPU hours, that:

  * the default ResNet-101-style build lands in the 12-18M parameter target;
  * REPLAY reproduces store-all training and its metagradient bit-for-bit; and
  * that metagradient matches an independent finite-difference oracle.

If any of these fail, the depth sweep must not run -- the model is not
metagradient-safe (e.g. an in-place op or a running-stat buffer slipped in).
"""

from __future__ import annotations

from typing import Callable

import pytest
import torch
from torch import Tensor

import metasmooth as ms
from functional_train import SmoothAdamWConfig, initialize_train_state
from metagrad import InnerBatch, ObjectiveBatch, train_unrolled, unrolled_objective
from replay import recursive_replay_state, replay_objective

STEPS = 4
BRANCHING_FACTORS = [2, 3, STEPS + 2]


def _tiny_smooth_resnet(*, smooth_act: bool = False) -> ms.SmoothResNet:
    torch.manual_seed(123)
    # Bypass the parameter-bound assertion (this is a deliberately tiny model)
    # but keep the real topology (one Bottleneck per stage) so the residual
    # downsample paths and GroupNorm placement are exercised end to end.
    from dataclasses import replace

    routine = replace(ms.SMOOTH_RESNET_GN_ROUTINE, smooth_act=smooth_act)
    model = ms.SmoothResNet(routine, num_classes=2, layers=(1, 1, 1, 1), base_width=8)
    return model.double()


def _fixture(
    *, smooth_act: bool = False
) -> tuple[ms.SmoothResNet, object, tuple[InnerBatch, ...], ObjectiveBatch]:
    model = _tiny_smooth_resnet(smooth_act=smooth_act)
    initial_state = initialize_train_state(model)
    # GroupNorm carries no running-stat buffers; the functional engine relies on
    # this, so assert it here rather than discovering it during a 5-hour run.
    assert not initial_state.buffers, "SmoothResNet must have no buffers for REPLAY"

    image_size = 16
    images = torch.randn(
        4, 3, image_size, image_size, dtype=torch.float64,
        generator=torch.Generator().manual_seed(100),
    )
    labels = torch.tensor([0, 0, 1, 1])
    group_ids = torch.tensor([0, 0, 1, 1])
    trajectory = tuple(InnerBatch(images, labels, group_ids) for _ in range(STEPS))
    objective_images = torch.randn(
        2, 3, image_size, image_size, dtype=torch.float64,
        generator=torch.Generator().manual_seed(999),
    )
    objective_batch = ObjectiveBatch(objective_images, torch.tensor([0, 0]))
    return model, initial_state, trajectory, objective_batch


_OPTIMIZER = SmoothAdamWConfig(learning_rate=2e-3, betas=(0.8, 0.9), eps=1e-4, weight_decay=0.03)
_TEMPERATURE = 0.7
_BASE = torch.tensor([0.5, 0.5], dtype=torch.float64)
_LOGITS = torch.tensor([-0.25, 0.35], dtype=torch.float64)


@pytest.mark.cpu
def test_default_build_is_in_param_target() -> None:
    model = ms.build_smooth_resnet(num_classes=100)
    total = ms.count_parameters(model)
    assert 12_000_000 <= total <= 18_000_000
    with pytest.raises(ValueError):
        ms.build_smooth_resnet(num_classes=100, base_width=80)  # far too large


@pytest.mark.cpu
@pytest.mark.parametrize("branching_factor", BRANCHING_FACTORS)
def test_replay_state_matches_store_all(branching_factor: int) -> None:
    model, initial_state, trajectory, _ = _fixture()
    logits = _LOGITS.clone().requires_grad_(True)
    unrolled = train_unrolled(
        model, initial_state, trajectory, logits, _BASE, _OPTIMIZER, _TEMPERATURE, True
    )
    replayed = recursive_replay_state(
        model, initial_state, trajectory, logits, _BASE, _OPTIMIZER, _TEMPERATURE,
        branching_factor=branching_factor,
    )
    assert unrolled.step == replayed.step
    for name in unrolled.parameters:
        torch.testing.assert_close(
            replayed.parameters[name], unrolled.parameters[name], rtol=1e-9, atol=1e-11
        )


@pytest.mark.cpu
@pytest.mark.parametrize("branching_factor", BRANCHING_FACTORS)
def test_replay_metagradient_matches_store_all(branching_factor: int) -> None:
    model, initial_state, trajectory, objective_batch = _fixture()

    logits_unrolled = _LOGITS.clone().requires_grad_(True)
    objective_unrolled = unrolled_objective(
        model, initial_state, trajectory, objective_batch,
        logits_unrolled, _BASE, _OPTIMIZER, _TEMPERATURE, True,
    )
    (gradient_unrolled,) = torch.autograd.grad(objective_unrolled, logits_unrolled)

    logits_replay = _LOGITS.clone().requires_grad_(True)
    objective_replay = replay_objective(
        model, initial_state, trajectory, objective_batch,
        logits_replay, _BASE, _OPTIMIZER, _TEMPERATURE,
        branching_factor=branching_factor,
    )
    (gradient_replay,) = torch.autograd.grad(objective_replay, logits_replay)

    torch.testing.assert_close(objective_replay, objective_unrolled, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(gradient_replay, gradient_unrolled, rtol=1e-9, atol=1e-11)


def _richardson_coordinate_gradient(
    objective: Callable[[Tensor], Tensor], logits: Tensor, step_size: float = 1e-4
) -> Tensor:
    estimates = []
    detached = logits.detach()
    for coordinate in range(logits.numel()):
        offset = torch.zeros_like(detached)
        offset[coordinate] = step_size
        coarse = (
            objective((detached + offset).requires_grad_(True))
            - objective((detached - offset).requires_grad_(True))
        ) / (2.0 * step_size)
        half = offset / 2.0
        fine = (
            objective((detached + half).requires_grad_(True))
            - objective((detached - half).requires_grad_(True))
        ) / step_size
        estimates.append((4.0 * fine - coarse) / 3.0)
    return torch.stack(estimates)


@pytest.mark.cpu
def test_replay_metagradient_matches_finite_differences() -> None:
    # Finite differences need a C-infinity objective, so this independent oracle
    # uses the GELU (smooth_act=True) instantiation of the same architecture.
    # The ReLU production routine's exactness is covered bit-for-bit against
    # store-all training in the test above.
    model, initial_state, trajectory, objective_batch = _fixture(smooth_act=True)

    def store_all_objective(logits: Tensor) -> Tensor:
        return unrolled_objective(
            model, initial_state, trajectory, objective_batch,
            logits, _BASE, _OPTIMIZER, _TEMPERATURE, True,
        )

    logits_replay = _LOGITS.clone().requires_grad_(True)
    objective_replay = replay_objective(
        model, initial_state, trajectory, objective_batch,
        logits_replay, _BASE, _OPTIMIZER, _TEMPERATURE, branching_factor=3,
    )
    (gradient_replay,) = torch.autograd.grad(objective_replay, logits_replay)
    finite_difference = _richardson_coordinate_gradient(store_all_objective, _LOGITS)
    torch.testing.assert_close(gradient_replay, finite_difference, rtol=1e-5, atol=1e-7)
