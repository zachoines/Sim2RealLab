# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Kit-free checks for the rendered-camera arm of the D555 mount DR.

The mount offset is sampled once per episode and consumed twice: the IMU
observation rotates its readings through it, and the depth variants also
point the rendered camera prim through it. These pin the composition sense
that makes those two the same misalignment, pin which variants carry the
term (the camera-free ones have no camera prim to point), pin that each
reset gives every camera a new value without moving it off its own angle,
and pin that the picture, the truth of what it has shown and the IMU's
sensor point move by one draw of the housing's place.

Config construction and pure quaternion math only — no Kit / GPU.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import (
    convert_camera_frame_orientation_convention, quat_apply, quat_apply_inverse, quat_error_magnitude,
    quat_from_euler_xyz, quat_inv, quat_mul, random_orientation,
)

import strafer_lab.tasks.navigation.composed_env_cfg as composed
from strafer_lab.tasks.navigation.d555_cfg import (
    D555_CAMERA_OFFSET, D555_CAMERA_ROT_ROS, D555_IMU_OFFSET, D555_MOUNT_ROT, D555_OPTICAL_AXES, make_d555_camera_cfg,
)
from strafer_lab.tasks.navigation.mdp.events import (
    d555_camera_mount_local_quat,
    jitter_d555_camera_prim_pose,
    randomize_d555_mount_offset,
)
from strafer_lab.tasks.navigation.mdp.observations import imu_linear_acceleration
from strafer_lab.tasks.navigation.mdp.surroundings import camera_pose
from strafer_shared.constants import D555_MEASURED_FX_PX, DEPTH_WIDTH, PERCEPTION_WIDTH

_TERM = "jitter_d555_camera_prim"

_DEPTH = (
    "RLDepth_Real",
    "RLDepth_Robust",
    "RLDepth_Real_PLAY",
    "RLDepth_Robust_PLAY",
    "RLDepthSubgoal_Real",
    "RLDepthSubgoal_Robust",
    "RLDepthSubgoal_Real_PLAY",
    "RLDepthSubgoal_Robust_PLAY",
)
_NOCAM = (
    "RLNoCam",
    "RLNoCam_PLAY",
    "RLNoCamSubgoal_Real",
    "RLNoCamSubgoal_Robust",
)


def _events(name):
    return getattr(composed, f"StraferNavCfg_{name}")().events


def _quat_close(a, b, atol=1e-6):
    """Quaternions up to sign — ``q`` and ``-q`` are one rotation."""
    return torch.allclose(a, b, atol=atol) or torch.allclose(a, -b, atol=atol)


# ---------------------------------------------------------------------------
# Which variants carry the term
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", _DEPTH)
def test_depth_variants_point_the_rendered_camera(name):
    assert getattr(_events(name), _TERM) is not None


@pytest.mark.parametrize("name", _NOCAM)
def test_camera_free_variants_leave_the_rendered_camera_alone(name):
    assert getattr(_events(name), _TERM) is None


@pytest.mark.parametrize("name", _DEPTH)
def test_the_term_runs_after_the_offset_is_sampled(name):
    """It consumes the sampled offset, so it must not run before the draw."""
    fields = [k for k in _events(name).__dict__ if not k.startswith("_")]
    assert fields.index(_TERM) > fields.index("randomize_d555_mount")


def test_both_arms_read_one_band_per_realism_tier():
    """The IMU and the render must not be able to drift onto different bands."""
    for realism, angle, place in (("Real", 1.0, 0.0), ("Robust", 3.0, 0.01)):
        events = _events(f"RLDepth_{realism}")
        assert events.randomize_d555_mount.params == {"max_angle_deg": angle, "max_translation_m": (place,) * 3}
        # The rendered arm takes no band of its own — it consumes the draw.
        assert set(getattr(events, _TERM).params) == {"sensor_name"}


# ---------------------------------------------------------------------------
# Composition sense
# ---------------------------------------------------------------------------


def test_camera_prim_takes_the_inverse_of_the_observation_rotation():
    """``_d555_mount_quat`` maps a vector in the measured mount's axes to its
    components in the misaligned sensor frame, so the housing's own rotation —
    what the prim's frame orientation carries — is the inverse. Getting this
    backwards doubles the misalignment between the two sensors instead of
    matching them."""
    mount = quat_from_euler_xyz(
        torch.tensor([math.radians(1.0)]),
        torch.tensor([math.radians(-2.0)]),
        torch.tensor([math.radians(3.0)]),
    )
    local = d555_camera_mount_local_quat(mount, torch.tensor([D555_CAMERA_ROT_ROS]))
    housing = quat_mul(local, quat_inv(torch.tensor([D555_OPTICAL_AXES])))

    # The reading the IMU reports, the sensor's at the measured mount turned by
    # the draw, is the body vector resolved on the rotated housing's axes.
    v = torch.tensor([[0.3, -0.7, 0.2]])
    at_the_measured_mount = quat_apply_inverse(torch.tensor([D555_MOUNT_ROT]), v)
    seen_from_the_housing = quat_apply_inverse(housing, v)
    assert torch.allclose(quat_apply(mount, at_the_measured_mount), seen_from_the_housing, atol=1e-6)
    assert not torch.allclose(quat_apply_inverse(mount, at_the_measured_mount), seen_from_the_housing, atol=1e-2)


def test_the_draws_lie_around_the_measured_mount():
    env = _Env()
    env.num_envs, env.device = 4096, "cpu"
    torch.manual_seed(0)
    randomize_d555_mount_offset(env, torch.arange(4096), max_angle_deg=3.0)
    camera = d555_camera_mount_local_quat(env._d555_mount_quat, torch.tensor([D555_CAMERA_ROT_ROS]))
    housing = quat_mul(camera, quat_inv(torch.tensor([D555_OPTICAL_AXES])).expand_as(camera))
    off = 2.0 * torch.rad2deg(quat_mul(quat_inv(torch.tensor([D555_MOUNT_ROT])).expand_as(housing), housing)[:, :3])
    assert off.mean(dim=0).abs().max() < 0.1
    assert (off.amax(dim=0) > 2.9).all() and (off.amin(dim=0) < -2.9).all() and off.abs().max() < 3.2


def test_zero_offset_leaves_the_camera_at_its_nominal_mount():
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    nominal = torch.tensor([[-0.5, 0.5, -0.5, 0.5]])
    assert _quat_close(d555_camera_mount_local_quat(identity, nominal), nominal)


def test_offsets_are_per_env():
    mount = quat_from_euler_xyz(
        torch.tensor([0.0, 0.02]), torch.tensor([0.0, -0.01]), torch.tensor([0.0, 0.03])
    )
    nominal = torch.tensor([[-0.5, 0.5, -0.5, 0.5]])
    local = d555_camera_mount_local_quat(mount, nominal)
    assert _quat_close(local[0:1], nominal)
    assert not _quat_close(local[1:2], nominal)


# ---------------------------------------------------------------------------
# The no-op guards — the term is shared by variants that lack the camera
# ---------------------------------------------------------------------------


class _Scene:
    def __init__(self, sensors):
        self.sensors = sensors


class _Env:
    def __init__(self, sensors=None, mount_quat=None):
        self.scene = _Scene(sensors or {})
        if mount_quat is not None:
            self._d555_mount_quat = mount_quat


class _ExplodingCamera:
    cfg = None

    @property
    def _view(self):
        raise AssertionError("the camera must not be touched")


def test_no_op_without_env_ids():
    env = _Env({"d555_camera": _ExplodingCamera()}, torch.zeros(2, 4))
    jitter_d555_camera_prim_pose(env, torch.empty(0, dtype=torch.long))


def test_no_op_when_the_offset_was_never_sampled():
    env = _Env({"d555_camera": _ExplodingCamera()})
    jitter_d555_camera_prim_pose(env, torch.arange(2))


def test_no_op_when_the_scene_has_no_such_camera():
    env = _Env({}, torch.zeros(2, 4))
    jitter_d555_camera_prim_pose(env, torch.arange(2))


# ---------------------------------------------------------------------------
# What a reset writes: a USD write to some of the cameras leaves the others
# with an old picture, and USD drops a write of the value a prim holds
# ---------------------------------------------------------------------------

_NUM_ENVS = 8
_NOMINAL = convert_camera_frame_orientation_convention(torch.tensor([D555_CAMERA_ROT_ROS]), origin="ros", target="opengl")


class _HeldPoses:
    """A camera view that keeps the local pose each prim holds."""

    held = _NOMINAL.repeat(_NUM_ENVS, 1)
    held_at = torch.tensor([D555_CAMERA_OFFSET]).repeat(_NUM_ENVS, 1)

    def set_local_poses(self, translations=None, orientations=None, indices=None):
        rows = slice(None) if indices is None else wp.to_torch(indices).long()
        self.held = self.held.clone()
        self.held[rows] = wp.to_torch(orientations)
        if translations is not None:
            self.held_at = self.held_at.clone()
            self.held_at[rows] = wp.to_torch(translations)


def _reset(env, env_ids):
    """What a reset does to the mount and the cameras; returns the cameras' orientations."""
    randomize_d555_mount_offset(env, env_ids, max_angle_deg=3.0)
    drawn = env._d555_mount_quat.clone()
    jitter_d555_camera_prim_pose(env, env_ids)
    assert torch.equal(env._d555_mount_quat, drawn)  # the IMU observation reads it too
    return env.scene.sensors["d555_camera"]._view.held


@pytest.fixture
def running_env():
    """Environments under way: every offset sampled, every camera pointed."""
    cfg = make_d555_camera_cfg(data_types=("distance_to_image_plane",))
    env = _Env({"d555_camera": SimpleNamespace(cfg=cfg, _view=_HeldPoses())})
    env.num_envs, env.device = _NUM_ENVS, "cpu"
    torch.manual_seed(0)
    _reset(env, torch.arange(_NUM_ENVS))
    return env


def _unchanged(before, after):
    return (before == after).all(dim=1).nonzero().flatten().tolist()


def test_a_reset_points_each_camera_where_the_truth_has_it(running_env):
    """The write replaces the cfg's orientation, so it alone decides where the policy's camera looks."""
    held = running_env.scene.sensors["d555_camera"]._view.held
    written = convert_camera_frame_orientation_convention(held, origin="opengl", target="ros")
    truth = d555_camera_mount_local_quat(running_env._d555_mount_quat, torch.tensor([D555_CAMERA_ROT_ROS]))
    assert quat_error_magnitude(written, truth).max() < 1e-3


def test_one_reset_writes_every_camera(running_env):
    before = running_env.scene.sensors["d555_camera"]._view.held
    assert _unchanged(before, _reset(running_env, torch.tensor([2]))) == []


def test_resets_in_a_row_never_repeat_a_value_nor_turn_a_camera_away(running_env):
    """What makes each value new must not add up over the resets."""
    depth_cell_rad = PERCEPTION_WIDTH / DEPTH_WIDTH / D555_MEASURED_FX_PX
    before = running_env.scene.sensors["d555_camera"]._view.held
    for reset in range(200):
        after = _reset(running_env, torch.tensor([0]))
        assert _unchanged(before, after) == [], f"reset {reset} repeated a value"
        before = after
    sampled = d555_camera_mount_local_quat(running_env._d555_mount_quat, _NOMINAL)
    off = 2.0 * quat_mul(quat_inv(sampled.double()), after.double())[:, :3].norm(dim=1)
    assert off.max().item() < 0.01 * depth_cell_rad


# ---------------------------------------------------------------------------
# The housing's place: one draw for the picture, the truth of what it has
# shown and the point the accelerometer sits at
# ---------------------------------------------------------------------------


class _RobotScene(dict):
    """A robot at a random pose with the scene's IMU and cameras; the perception camera must not be touched."""

    def __init__(self, imu_cfg):
        self.env_origins = 8.0 * torch.rand(_NUM_ENVS, 3)
        body = torch.cat([self.env_origins + torch.rand(_NUM_ENVS, 3), random_orientation(_NUM_ENVS, "cpu")], dim=-1)
        super().__init__(robot=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=wp.from_torch(body))))
        camera = make_d555_camera_cfg(data_types=("distance_to_image_plane",))
        points = torch.tensor([D555_IMU_OFFSET]).repeat(_NUM_ENVS, 1)
        self.reading = torch.randn(_NUM_ENVS, 3)
        self.sensors = {
            "d555_camera": SimpleNamespace(cfg=camera, _view=_HeldPoses()),
            "d555_camera_perception": _ExplodingCamera(),
            "d555_imu": SimpleNamespace(cfg=imu_cfg, _offset_pos_b=wp.from_torch(points, dtype=wp.vec3f),
                                        data=SimpleNamespace(lin_acc_b=wp.from_torch(self.reading))),
        }


@pytest.mark.parametrize("name", [n for n in _DEPTH if "PLAY" not in n] + ["BridgeAutonomy_ProcRoom"])
def test_the_picture_the_truth_and_the_imu_move_by_one_draw(name):
    """What the composition's own terms do at a reset of all robots, then of two."""
    cfg = getattr(composed, f"StraferNavCfg_{name}")()
    torch.manual_seed(0)
    scene = _RobotScene(cfg.scene.d555_imu)
    env = SimpleNamespace(scene=scene, num_envs=_NUM_ENVS, device="cpu")
    body = wp.to_torch(scene["robot"].data.root_link_pose_w)

    def moved_at_a_reset(env_ids):
        for term in (cfg.events.randomize_d555_mount, getattr(cfg.events, _TERM)):
            term.func(env, env_ids, **term.params)
        picture = scene.sensors["d555_camera"]._view.held_at - torch.tensor(D555_CAMERA_OFFSET)
        lens = camera_pose(env)[:, :3]
        lens[:, 2] += scene.env_origins[:, 2]
        truth = quat_apply_inverse(body[:, 3:], lens - body[:, :3]) - torch.tensor(D555_CAMERA_OFFSET)
        imu = wp.to_torch(scene.sensors["d555_imu"]._offset_pos_b) - torch.tensor(D555_IMU_OFFSET)
        assert torch.allclose(truth, picture, atol=3e-6) and torch.allclose(imu, picture, atol=1e-6)
        return picture

    first = moved_at_a_reset(torch.arange(_NUM_ENVS))
    band = 0.01 if "Robust" in name else 0.0
    assert first.abs().max() <= band + 1e-6 and (first.abs().amax(dim=0) >= 0.5 * band).all()
    second = moved_at_a_reset(torch.tensor([2, 5]))
    stayed = [0, 1, 3, 4, 6, 7]
    assert torch.equal(second[stayed], first[stayed])
    assert bool((second != first)[[2, 5]].all()) is (band > 0.0)

    # The moved point is the sensor's own, so the observation only turns the reading
    seen = imu_linear_acceleration(env, SceneEntityCfg("d555_imu"))
    assert torch.allclose(seen, quat_apply(env._d555_mount_quat, scene.reading), atol=1e-6)
