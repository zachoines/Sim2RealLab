# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The D555 cameras' pictures late in a bridge session, read from the renderer.

The simulator bridge resets once, so the cameras' float32 clocks grow with the session and hold each physics step more
coarsely. The pure tests run such a clock through a whole session. Here the clock is put where a long session has it,
and the bridge's own environment steps on with a robot that turns: every read at the frame period has to hand out a
picture with a new frame number that shows the turn.

Isaac Sim is launched by the root ``test_sim/conftest.py``.
"""

# --- Imports (Isaac Sim launched by root conftest.py) ---

import sys
from pathlib import Path

import pytest
import torch

from isaaclab.envs import ManagerBasedRLEnv

from strafer_shared.constants import POLICY_DECIMATION

from strafer_lab.tasks.navigation.composed_env_cfg import StraferNavCfg_BridgeAutonomy_ProcRoom

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import run_sim_in_the_loop as bridge

CLOCK_S = 100.0  # where a session has the clock after so many seconds
SETTLE_STEPS = 60  # half a second: the robot lands and comes up to its turn
READS = 12
TURN = 0.6  # of the full yaw rate, on the spot


@pytest.fixture(scope="module")
def env():
    cfg = StraferNavCfg_BridgeAutonomy_ProcRoom()
    cfg.scene.num_envs = 1
    bridge._apply_sim_in_the_loop_overrides(
        cfg, pin_yaw=0.0, disable_terminations=True, decimation=1, render_interval=1
    )
    instance = ManagerBasedRLEnv(cfg)
    instance.reset(seed=20260101)
    yield instance
    instance.close()


def _read(camera):
    """The picture a read of ``camera`` hands out: its frame number and its depth."""
    depth = camera.data.output["distance_to_image_plane"].torch
    return camera.frame.torch.item(), torch.nan_to_num(depth, nan=-1.0, posinf=-2.0)


@pytest.mark.parametrize("name", ["d555_camera_perception", "d555_camera"])
def test_every_read_late_in_a_session_gets_a_new_picture(env, name):
    """This test reads the perception camera once per frame period, as the bridge's publisher does. The policy camera
    is also read by the depth observation, in every physics step."""
    camera = env.scene.sensors[name]
    turn = torch.tensor([[0.0, 0.0, TURN]], device=env.device)
    for _ in range(SETTLE_STEPS):
        env.step(turn)

    frame, depth = _read(camera)
    camera._timestamp.fill_(CLOCK_S)
    camera._timestamp_last_update.fill_(CLOCK_S)

    frames, moved = [frame], []
    for _ in range(READS):
        for _ in range(POLICY_DECIMATION):
            env.step(turn)
        last = depth
        frame, depth = _read(camera)
        frames.append(frame)
        moved.append(((depth - last).abs() > 0.01).float().mean().item())

    assert frames == list(range(frames[0], frames[0] + READS + 1)), f"not one picture per read: frame numbers {frames}"
    assert min(moved) > 0.0, f"a picture that does not show the turn: shares of pixels changed {moved}"
