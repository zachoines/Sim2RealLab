# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The depth policy with a memory of past camera views: that it drives as one without a memory while the door is at
zero, that an update gives the commands of the drive, what it teaches, what a reset empties, and where a view lies.

Small networks, random observations and a stand-in for the frozen encoder. No Kit, no GPU needed."""

import numpy as np
import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage

from strafer_lab.tasks.navigation.agents.store_policy import StorePolicy
from strafer_lab.tasks.navigation.agents.view_store import TAG, moved, tag
from strafer_shared.constants import (
    PICTURE_AGE_STEPS, POLICY_PERIOD_S, WHEEL_TRAVEL_AHEAD, WHEEL_TRAVEL_SIDEWAYS,
)
from strafer_shared.policy_interface import PolicyVariant, assemble_observation

from ..navigation.test_depth_rnn_valid_steps import _model, _obs, stand_in_defm  # noqa: F401

STEPS, ROBOTS = 48, 4
RESETS = {1: (3,), 2: (1, 30), 3: (0, 2, 47)}  # the steps after which a robot starts anew


@pytest.fixture(autouse=True)
def _encoder(stand_in_defm):  # noqa: F811
    torch.manual_seed(0)


@pytest.fixture
def steps():
    generator = torch.Generator().manual_seed(0)
    return [_obs(generator) for _ in range(STEPS + 1)]


def _policy(obs, *cls):
    """Its last layer starts at zero, which would hide everything before it."""
    policy = _model(obs, "actor", *cls)
    torch.nn.init.normal_(policy.mlp[-2].weight, std=0.3)
    return policy


def _with_an_open_door(obs, places):
    """A full memory of few ``places``, in which every new view takes another's. The normalizer stands still: else an
    update sees another one than the drive."""
    policy = _policy(obs, StorePolicy)
    torch.nn.init.normal_(policy.mlp[0].door.weight, std=0.3)
    policy.store.entries, policy.obs_normalization = places, False
    return policy


def _drive(policy, steps, windows=2):
    """Drives ``windows`` times through the same steps, as rsl_rl's training does, and returns the last one as a whole
    mini-batch of an update."""
    torch.manual_seed(1)
    storage = RolloutStorage("rl", ROBOTS, STEPS, steps[0], [3], "cpu")
    alg = PPO(policy, _model(steps[0], "critic"), storage)
    for _ in range(windows):
        storage.clear()
        with torch.inference_mode():
            for t in range(STEPS):
                alg.act(steps[t])
                dones = torch.tensor([float(t in RESETS.get(robot, ())) for robot in range(ROBOTS)])
                alg.process_env_step(steps[t + 1], torch.zeros(ROBOTS), dones, {})
            alg.compute_returns(steps[STEPS])
    if isinstance(policy, StorePolicy):
        memory = storage.saved_hidden_state_a[1]
        storage.observations["view_tags"] = memory[..., policy.store.size :].transpose(1, 2)
    return next(storage.recurrent_mini_batch_generator(1, 1))


def _latent(policy, batch):
    return policy.get_latent(batch.observations, batch.masks, batch.hidden_states[0])


def test_with_the_door_at_zero_it_drives_as_the_policy_without_a_memory(steps):
    """Bit for bit in a drive, which ends with a full memory, and in an update. With an open door it does not."""
    plain, policy = _policy(steps[0]), _policy(steps[0], StorePolicy)
    weights = {name.replace("mlp.0.", "mlp.0.layer."): value for name, value in plain.state_dict().items()}
    new, unknown = policy.load_state_dict(weights, strict=False)
    assert {name for name in new if not name.startswith("store.")} == {"mlp.0.door.weight"} and not unknown

    plain_batch, batch = _drive(plain, steps), _drive(policy, steps)
    assert policy.get_hidden_state()[1][..., -1].sum(0).max() == policy.store.entries
    assert torch.equal(batch.actions, plain_batch.actions) and batch.actions.std() > 0.1
    plain_latent, latent = _latent(plain, plain_batch), _latent(policy, batch)
    assert torch.equal(policy.rnn_output, plain.rnn_output)
    assert torch.equal(policy.mlp(latent), plain.mlp(plain_latent))
    torch.nn.init.normal_(policy.mlp[0].door.weight)
    assert not torch.equal(policy.mlp(latent), plain.mlp(plain_latent))


def test_an_update_gives_the_commands_of_the_drive(steps):
    policy = _with_an_open_door(steps[0], places=5)
    batch = _drive(policy, steps)
    assert batch.hidden_states[0][1][..., -1].all(0).sum() == ROBOTS - 1  # one starts these steps with an empty memory
    policy(batch.observations, batch.masks, batch.hidden_states[0], stochastic_output=True)
    for updated, driven in zip(policy.output_distribution_params, batch.old_distribution_params, strict=True):
        torch.testing.assert_close(updated, driven, atol=1e-4, rtol=0.0)


def test_what_is_taught_through_the_answer_teaches_the_memory_alone(steps):
    policy = _with_an_open_door(steps[0], places=5)
    latent = _latent(policy, _drive(policy, steps))
    latent[..., policy.latent_dim :].square().sum().backward(retain_graph=True)
    taught = {name for name, p in policy.named_parameters() if p.grad is not None and p.grad.any()}
    assert taught == {f"store.{name}" for name, _ in policy.store.named_parameters()}
    policy.zero_grad()
    latent[..., : policy.latent_dim].square().sum().backward()
    taught = {name for name, p in policy.named_parameters() if p.grad is not None and p.grad.any()}
    assert taught == {name for name, _ in policy.named_parameters() if name.startswith(("rnn.", "depth_encoder.proj"))}


def test_a_reset_empties_both_states_of_that_robot_alone(steps):
    policy = _policy(steps[0], StorePolicy)
    with torch.inference_mode():
        for obs in steps[:10]:
            policy(obs)
        before = [state.clone() for state in policy.get_hidden_state()]
        policy.reset(torch.tensor([0, 1, 0, 0]))
    for state, old in zip(policy.get_hidden_state(), before, strict=True):
        assert old[:, 1].any() and not state[:, 1].any()
        assert torch.equal(state[:, [0, 2, 3]], old[:, [0, 2, 3]])


@pytest.mark.parametrize("speed, turn", [((0.6, 0.0), 0.0), ((0.0, -0.4), 0.0), ((0.0, 0.0), 0.8)])
def test_a_view_lies_where_its_picture_was_taken(steps, speed, turn):
    """A robot moves evenly for ten steps, and the first view is from before them: pictures come late. ``speed`` is
    what the wheels read."""
    sensed = {field.key: np.full(field.dims, 0.3) for field in PolicyVariant.DEPTH_SUBGOAL.fields}
    sensed |= {"body_velocity_xy": speed, "imu_gyro": (0.1, -0.2, turn)}
    inputs = torch.from_numpy(assemble_observation(sensed, PolicyVariant.DEPTH_SUBGOAL))[None]
    policy = _policy(steps[0], StorePolicy)
    for _ in range(10):
        policy({"policy": inputs})

    motion = torch.tensor([speed[0] * WHEEL_TRAVEL_AHEAD, speed[1] * WHEEL_TRAVEL_SIDEWAYS, turn]) * POLICY_PERIOD_S
    want = tag(torch.tensor([[0.0, 0.0, 0.0, 1.0]]))
    for _ in range(9 + PICTURE_AGE_STEPS):
        want = moved(want, motion)
    want[0, 4] = 9.0  # its age counts from its arrival
    torch.testing.assert_close(policy.get_hidden_state()[1][0, :, -TAG:], want)
