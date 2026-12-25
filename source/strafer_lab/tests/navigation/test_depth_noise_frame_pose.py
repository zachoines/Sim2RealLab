# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The camera's pose rides with its depth frame through the noise model.

What the policy is given may be an earlier frame: dropped, held, late, or repeated in an outage. A training term that
asks what this frame showed needs the pose it was rendered from. Here the pose is the frame's own first seven pixels,
so a pose that comes out with another frame cannot match.

No Kit / GPU. Run with the pure-Python lab tests.
"""

from __future__ import annotations

import pytest
import torch

from strafer_lab.tasks.navigation.mdp.noise_models import DepthNoiseModel
from strafer_lab.tasks.navigation.mdp.sensor_outage import OutageProcess
from strafer_lab.tasks.navigation.sim_real_cfg import REAL_ROBOT_CONTRACT, ROBUST_TRAINING_CONTRACT, get_depth_noise
from strafer_shared.constants import POLICY_PERIOD_S

NUM_ENVS, STEPS = 16, 400


def _stream(contract, with_pose: bool):
    """A tier's shipped depth noise with outages and resets: the frames in, the frames out, the poses out, which rows an
    outage held, and the RNG state after."""
    torch.manual_seed(5)
    cfg = get_depth_noise(contract)
    cfg.height, cfg.width = 4, 16
    model = DepthNoiseModel(cfg, NUM_ENVS, "cpu")
    outages = OutageProcess(NUM_ENVS, "cpu", POLICY_PERIOD_S, {"depth": 0.3}, 0.0, (0.1, 1.0),
                            {"imu": 0.2, "driver": 0.2, "depth": 0.5})
    model.bind_outage(outages)
    frames = torch.rand(STEPS, NUM_ENVS, 64, generator=torch.Generator().manual_seed(6)) * 5.0 + 0.5
    out, poses, stale = [], [], []
    for step, frame in enumerate(frames):
        if step % 25 == 24:
            envs = torch.tensor([step % NUM_ENVS, (step + 5) % NUM_ENVS])
            model.reset(envs)
            outages.reset(envs)
        outages.step()
        if with_pose:
            model.rendered_from = lambda: frame[:, :7]
        delivered = model(frame.clone())
        out.append(delivered.clone())
        delivered.mul_(0.5)  # the observation manager scales what it is given in place
        poses.append(model.delivered_from)
        stale.append(outages.stale("depth").clone())
    return frames, torch.stack(out), poses, torch.stack(stale), torch.get_rng_state()


@pytest.mark.parametrize("contract", [REAL_ROBOT_CONTRACT, ROBUST_TRAINING_CONTRACT], ids=["realistic", "robust"])
def test_a_frame_brings_the_pose_it_was_rendered_from_and_stays_the_same(contract):
    _, plain, _, _, plain_state = _stream(contract, with_pose=False)
    frames, out, poses, stale, state = _stream(contract, with_pose=True)
    assert torch.equal(torch.stack(poses), out[..., :7])
    assert torch.equal(out, plain) and torch.equal(state, plain_state), "the pose moves the frames or a draw"
    earlier = (out != frames).any(dim=-1)
    assert 0.05 < stale.float().mean() < 0.5 and earlier[~stale].float().mean() > 0.5, "the stream repeats and delays"
