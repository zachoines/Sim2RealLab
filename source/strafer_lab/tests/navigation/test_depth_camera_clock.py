# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The D555 cameras give one new picture per frame period, for as long as a session runs.

A sensor makes a new picture when it is read and its update period has passed since the last one, on a float32 clock
that runs from the last reset. The simulator bridge resets once, at its start, so its clock grows with the session and
holds each physics step more coarsely. Isaac Lab's own clock kernels run here on the processor, with the numbers of
the built configurations, through one long session without a reset.

No Kit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from isaaclab.sensors import kernels  # noqa: E402

from strafer_shared.constants import POLICY_DECIMATION  # noqa: E402

from strafer_lab.tasks.navigation.composed_env_cfg import (  # noqa: E402
    StraferNavCfg_BridgeAutonomy_ProcRoom,
    StraferNavCfg_RLDepthSubgoal_Real,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import run_sim_in_the_loop as bridge  # noqa: E402

SESSION_S = 40 * 60


def _bridge_cfg():
    """The bridge's environment as its script runs it by default: one physics step per environment step."""
    cfg = StraferNavCfg_BridgeAutonomy_ProcRoom()
    bridge._apply_sim_in_the_loop_overrides(
        cfg, pin_yaw=0.0, disable_terminations=True, decimation=1, render_interval=1
    )
    return cfg


def _picture_steps(dt, update_period, read_every, steps):
    """The physics steps at which a read made a new picture, on a clock updated in every step and never reset."""
    due = wp.ones(1, dtype=wp.bool, device="cpu")
    clock, last_picture = (wp.zeros(1, dtype=wp.float32, device="cpu") for _ in range(2))
    update = wp.launch(kernels.update_timestamp_kernel, dim=1, inputs=[due, clock, last_picture, dt, update_period],
                       device="cpu", record_cmd=True)
    read = wp.launch(kernels.update_outdated_envs_kernel, dim=1, inputs=[due, clock, last_picture],
                     device="cpu", record_cmd=True)
    read.launch()  # the picture of the reset
    is_due = due.numpy()  # a view of the flag, not a copy
    made = []
    for step in range(1, steps + 1):
        update.launch()
        if step % read_every == 0 and is_due[0]:
            read.launch()
            made.append(step)
    return np.array(made)


@pytest.mark.parametrize("build, camera, published", [
    pytest.param(_bridge_cfg, "d555_camera_perception", True, id="bridge-published"),
    pytest.param(_bridge_cfg, "d555_camera", False, id="bridge-read-every-physics-step"),
    pytest.param(StraferNavCfg_RLDepthSubgoal_Real, "d555_camera", False, id="training-step"),
])
def test_a_long_session_gets_a_new_picture_every_frame_period(build, camera, published):
    cfg = build()
    dt, read_every = cfg.sim.dt, cfg.decimation
    if published:
        read_every *= bridge._derive_camera_frame_skip(dt, cfg.decimation) + 1
    steps = round(SESSION_S / dt)

    made = _picture_steps(dt, getattr(cfg.scene, camera).update_period, read_every, steps)

    wanted = np.arange(POLICY_DECIMATION, steps + 1, POLICY_DECIMATION)
    assert np.array_equal(made, wanted), (
        f"{made.size} new pictures where {wanted.size} are due, the first difference at "
        f"{np.setxor1d(made, wanted)[0] * dt:.2f} s"
    )
