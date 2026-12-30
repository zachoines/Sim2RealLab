# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The rendered-camera arm of the D555 mount DR, measured in the renderer.

The pure tests pin the composition sense and which variants carry the term.
What they cannot see is whether writing the camera prim's local transform
actually reaches RTX: the render consumes the scene graph, and a write that
only lands in USD could leave the image untouched. These drive the term
against a live depth render and assert the image moved, moved only on the
environments asked for, stayed moved while the robot drove, and that a reset
of one robot leaves the others with a picture of the step they are in.

Every write turns every camera by a hair (see the term), so a camera that was
not asked to move is held to a share of its pixels, not to the last bit.

Isaac Sim is launched by the root ``test_sim/conftest.py``.
"""

# --- Imports (Isaac Sim launched by root conftest.py) ---

import math

import pytest
import torch
import warp as wp

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_from_euler_xyz

from strafer_lab.tasks.navigation.composed_env_cfg import (
    StraferNavCfg_RLDepth_Real,
)
from strafer_lab.tasks.navigation.mdp.events import jitter_d555_camera_prim_pose

NUM_ENVS = 8
SUBSET = (1, 3, 7)
JITTER_DEG = 15.0  # far above the shipped band, so a null result is unambiguous
SETTLE_STEPS = 8
DRIVE_STEPS = 20
# Shares of pixels that change by over a centimetre: the jitter above moves
# most of them, the hair of a write next to none.
MOVED_SHARE = 0.1
STILL_SHARE = 0.01
TURN = 0.6  # of the full yaw rate, on the spot: a new view in every step
RESETS = 4


@pytest.fixture(scope="module")
def env():
    cfg = StraferNavCfg_RLDepth_Real()
    cfg.scene.num_envs = NUM_ENVS
    instance = ManagerBasedRLEnv(cfg)
    instance.reset(seed=20260101)
    zero = torch.zeros(NUM_ENVS, instance.action_space.shape[-1], device=instance.device)
    for _ in range(SETTLE_STEPS):
        instance.step(zero)
    yield instance
    instance.close()


def _camera_local_quats(env):
    view = env.scene.sensors["d555_camera"]._view
    indices = wp.from_torch(
        torch.arange(env.num_envs, dtype=torch.int32, device=env.device)
    )
    return wp.to_torch(view.get_local_poses(indices)[1]).clone().float()


def _picture(env):
    """The raw depth planes (N, H, W) the camera holds."""
    plane = env.scene.sensors["d555_camera"].data.output["distance_to_image_plane"]
    return torch.nan_to_num(plane.detach().clone().float(), nan=-1.0, posinf=-2.0)


def _depth(env):
    """Force a fresh render and return its raw depth planes."""
    camera = env.scene.sensors["d555_camera"]
    env.sim.render()
    camera.update(dt=camera.cfg.update_period, force_recompute=True)
    return _picture(env)


def _per_env_max_delta(a, b):
    return (a - b).abs().flatten(1).max(dim=1).values


def _changed_share(a, b):
    """Share of each environment's pixels that differ by over a centimetre."""
    return ((a - b).abs() > 0.01).float().flatten(1).mean(dim=1)


def _point(env, env_ids, angle_deg):
    """Put a known mount offset on ``env_ids`` and push it to the prim."""
    n = len(env_ids)
    if angle_deg == 0.0:
        offset = torch.tensor([0.0, 0.0, 0.0, 1.0], device=env.device).expand(n, 4)
    else:
        angle = torch.full((n,), math.radians(angle_deg), device=env.device)
        offset = quat_from_euler_xyz(torch.zeros(n, device=env.device), angle, angle)
    env._d555_mount_quat[env_ids] = offset
    jitter_d555_camera_prim_pose(env, env_ids)


def test_reset_points_every_camera_through_its_own_offset(env):
    """End-to-end: the term is wired into ProcRoom's events, so a plain reset
    leaves each environment's camera on its own sampled misalignment."""
    quats = _camera_local_quats(env)
    # Signs are free (q and -q are one rotation), so compare on |components|.
    magnitudes = quats.abs()
    spread = magnitudes.max(dim=0).values - magnitudes.min(dim=0).values
    assert spread.max().item() > 1e-4, "every camera sits on the same orientation"
    nominal = 0.5  # |components| of the optical axes; the measured mount moves them by under 0.01
    assert (magnitudes - nominal).abs().max().item() < 0.05, (
        "an offset far outside the mount band reached the prim"
    )


def test_pointing_the_prim_moves_the_render_only_where_asked(env):
    everything = torch.arange(NUM_ENVS, device=env.device)
    _point(env, everything, 0.0)
    baseline = _depth(env)
    assert _per_env_max_delta(baseline, _depth(env)).max().item() == 0.0, (
        "an untouched scene re-rendered differently — the comparison is not sound"
    )

    subset = torch.tensor(SUBSET, device=env.device)
    _point(env, subset, JITTER_DEG)
    changed = _changed_share(baseline, _depth(env))

    for i in SUBSET:
        assert changed[i].item() > MOVED_SHARE, (
            f"env {i}: the render did not follow the camera prim ({changed[i].item():.1%} of its pixels)"
        )
    others = [i for i in range(NUM_ENVS) if i not in SUBSET]
    assert changed[others].max().item() < STILL_SHARE, (
        "a per-env offset reached environments it was not given"
    )

    # The second write from the baseline: every camera is back on the
    # baseline's side of its angle, so the image is the same to the last bit.
    _point(env, subset, 0.0)
    assert _per_env_max_delta(baseline, _depth(env)).max().item() == 0.0, (
        "restoring the nominal mount did not restore the image"
    )


def test_the_offset_holds_while_the_robot_drives(env):
    """A mount offset rides the chassis; a one-frame teleport would not."""
    subset = torch.tensor(SUBSET, device=env.device)
    _point(env, torch.arange(NUM_ENVS, device=env.device), 0.0)

    action = torch.zeros(NUM_ENVS, env.action_space.shape[-1], device=env.device)
    action[:, 0] = 0.4
    for _ in range(DRIVE_STEPS):
        env.step(action)

    _point(env, subset, JITTER_DEG)
    pointed = _camera_local_quats(env)[list(SUBSET)]
    for _ in range(DRIVE_STEPS):
        env.step(action)
    # Another environment's reset turns these cameras by a hair, their own by degrees
    assert torch.allclose(
        _camera_local_quats(env)[list(SUBSET)].abs(), pointed.abs(), atol=1e-4
    ), "an episode ended mid-drive and resampled the offset — rerun"

    jittered = _depth(env)
    _point(env, subset, 0.0)
    restored = _depth(env)

    changed = _changed_share(jittered, restored)
    for i in SUBSET:
        assert changed[i].item() > MOVED_SHARE, (
            f"env {i}: the offset was gone after {DRIVE_STEPS} steps of driving"
        )
    others = [i for i in range(NUM_ENVS) if i not in SUBSET]
    assert changed[others].max().item() < STILL_SHARE


def test_a_reset_leaves_the_other_robots_a_new_picture(env):
    """A camera pose left behind at another robot's reset repeats the last
    picture. The robots turn, so a current one differs from it about as much as
    in the quiet step before. Several resets, since each needs a new value: USD
    drops a write of the one it holds."""
    env.reset()
    action = torch.zeros(NUM_ENVS, env.action_space.shape[-1], device=env.device)
    action[:, 2] = TURN
    for _ in range(DRIVE_STEPS):
        env.step(action)

    last = _picture(env)
    for _ in range(RESETS):
        shares = []
        for due in ([], [0]):  # a quiet step, then one in which env 0 times out
            env.episode_length_buf[due] = env.max_episode_length
            _, _, terminated, truncated, _ = env.step(action)
            ended = (terminated | truncated).nonzero().flatten().tolist()
            assert ended == due, f"the episodes of envs {ended} ended, not of {due} — rerun"
            picture = _picture(env)
            shares.append(_changed_share(last, picture)[1:])
            last = picture
        quiet, at_reset = shares
        turning = quiet > 0.1  # close to a wall a turn changes little
        assert turning.sum().item() >= NUM_ENVS // 2, f"the robots do not turn: {quiet.tolist()}"
        assert (at_reset > 0.25 * quiet)[turning].all(), (
            f"a repeated picture: pixels changed at the reset {at_reset.tolist()}, in the quiet step before {quiet.tolist()}"
        )
