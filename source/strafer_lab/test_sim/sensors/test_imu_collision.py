# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Tests that collision events produce statistically detectable signals
in IMU observations, and that the encoder-derived body-velocity
observation correctly reflects wheel-slip behaviour on collision.

Below the deploy node's 0.4 m near-fill threshold the depth cell reads
the near fill, so once an obstacle is that close, the policy must rely on
proprioceptive signals to detect and react to contact.  IMU acceleration is the load-bearing
signal: gravity (9.81 m/s²) plus the motor forces and vibrations. Its mean
magnitude reads about 10.1 m/s² under free driving and about 10.3 m/s²
with the body stuck against an obstacle, a small shift the test's Welch
test does not detect on every run.

``body_velocity_xy`` is NOT a collision signal.  It reads encoder-
derived forward kinematics (the same chain ``/strafer/odom`` produces
on the real robot via the chassis driver), so when the body is stuck
against an obstacle but the wheels keep spinning, FK over-reports
motion rather than dropping to zero.  The test for this field pins
that behaviour so a future change that silently reverts to a ground-
truth body-velocity source is caught.

The critic reads the same encoder kinematics, without noise; no group
composes ``mdp.privileged_ground_truth``.

Usage:
    cd source/strafer_lab
    isaaclab -p -m pytest test_sim/sensors/test_imu_collision.py -v
"""

import torch
import numpy as np
import pytest

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import RigidObjectCfg
import isaaclab.sim as sim_utils

from test_sim.common import NUM_ENVS, CONFIDENCE_LEVEL, IMU_ACCEL_MAX, BODY_VEL_MAX
from test_sim.common.stats import one_sample_t_test, welch_t_test
from test_sim.common.robot import get_env_origins

import warp as wp

# XYZW quaternion component indices (Isaac Lab 3.0 convention)
QX, QY, QZ, QW = 0, 1, 2, 3

from strafer_lab.tasks.navigation.composed_env_cfg import StraferNavCfg_NoCam_Ideal
from strafer_lab.tasks.navigation.strafer_env_cfg import (
    ActionsCfg_Ideal,
    ObsCfg_NoCam_Ideal,
)

# Obs layout (NoCam, 19 dims):
# [0:3]   IMU accel (normalized by IMU_ACCEL_MAX)
# [3:6]   IMU gyro
# [6:10]  Encoder velocities
# [10:12] Goal relative
# [12:13] Goal distance
# [13:14] Goal heading
# [14:16] Body velocity XY (normalized by BODY_VEL_MAX)
# [16:19] Last action
IMU_ACCEL_SLICE = slice(0, 3)
BODY_VEL_SLICE = slice(14, 16)


# =====================================================================
# Constants
# =====================================================================

GRAVITY = 9.81  # m/s²
GRAVITY_TOLERANCE = 0.3  # Acceptable deviation from expected gravity


# =====================================================================
# Module-Scoped Environment
# =====================================================================

_module_env = None


def _get_or_create_env():
    """Create a NoCam env with a test obstacle for collision tests."""
    global _module_env

    if _module_env is not None:
        return _module_env

    cfg = StraferNavCfg_NoCam_Ideal()
    cfg.scene.num_envs = NUM_ENVS
    cfg.actions = ActionsCfg_Ideal()
    cfg.observations = ObsCfg_NoCam_Ideal()
    cfg.commands.goal_command.debug_vis = False

    # Add a single kinematic test obstacle
    cfg.scene.test_obstacle = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TestObstacle",
        spawn=sim_utils.CuboidCfg(
            size=(0.3, 0.3, 0.3),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(50.0, 50.0, 0.15)),
    )

    # Disable resets that would interfere
    if hasattr(cfg.events, "reset_robot"):
        cfg.events.reset_robot = None
    cfg.terminations.robot_flipped = None
    cfg.terminations.sustained_collision = None
    cfg.episode_length_s = 300.0

    _module_env = ManagerBasedRLEnv(cfg)
    _module_env.reset()

    return _module_env


@pytest.fixture(scope="module")
def collision_env():
    """Provide environment configured for collision testing."""
    env = _get_or_create_env()
    yield env


def pytest_sessionfinish(session, exitstatus):
    global _module_env
    if _module_env is not None:
        _module_env.close()
        _module_env = None


# =====================================================================
# Helpers
# =====================================================================


def _place_obstacle_in_front(env, distance: float = 0.4):
    """Place the test obstacle directly ahead of each robot."""
    robot = env.scene["robot"]
    obstacle = env.scene["test_obstacle"]
    device = env.device
    num_envs = env.num_envs

    robot_pos = wp.to_torch(robot.data.root_pos_w)[:, :3].clone()
    robot_quat = wp.to_torch(robot.data.root_quat_w)
    env_origins = get_env_origins(env)

    x, y, z, w = robot_quat[:, QX], robot_quat[:, QY], robot_quat[:, QZ], robot_quat[:, QW]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    root_pose = wp.to_torch(obstacle.data.default_root_pose).clone()[:num_envs]
    root_pose[:, 0] = robot_pos[:, 0] + distance * torch.cos(yaw)
    root_pose[:, 1] = robot_pos[:, 1] + distance * torch.sin(yaw)
    root_pose[:, 2] = env_origins[:, 2] + 0.15
    root_pose[:, 3:6] = 0.0
    root_pose[:, 6] = 1.0

    all_ids = torch.arange(num_envs, device=device)
    obstacle.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=all_ids)
    obstacle.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(num_envs, 6, device=device), env_ids=all_ids
    )


def _move_obstacle_far_away(env):
    """Move the test obstacle far from all robots."""
    obstacle = env.scene["test_obstacle"]
    device = env.device
    num_envs = env.num_envs
    env_origins = get_env_origins(env)

    root_pose = wp.to_torch(obstacle.data.default_root_pose).clone()[:num_envs]
    root_pose[:, 0] = env_origins[:, 0] + 50.0
    root_pose[:, 1] = env_origins[:, 1] + 50.0
    root_pose[:, 2] = env_origins[:, 2] + 0.15
    root_pose[:, 3:6] = 0.0  # quat x, y, z = 0
    root_pose[:, 6] = 1.0    # quat w = 1 (XYZW identity)

    all_ids = torch.arange(num_envs, device=device)
    obstacle.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=all_ids)
    obstacle.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(num_envs, 6, device=device), env_ids=all_ids
    )


def _collect_obs_per_step(
    env, action: torch.Tensor, n_steps: int
) -> list[torch.Tensor]:
    """Step environment and collect raw policy obs each step.

    Returns:
        List of tensors, each (num_envs, obs_dim). Length = n_steps.
    """
    obs_list = []
    for _ in range(n_steps):
        obs_dict, _, _, _, _ = env.step(action)
        obs_list.append(obs_dict["policy"].clone())
    return obs_list


def _imu_magnitudes_from_obs(obs_list: list[torch.Tensor]) -> np.ndarray:
    """Extract IMU acceleration magnitudes from obs list.

    Returns:
        2D array of shape (n_steps, num_envs).
    """
    mags = []
    for obs in obs_list:
        imu_norm = obs[:, IMU_ACCEL_SLICE]  # (num_envs, 3)
        imu_raw = imu_norm * IMU_ACCEL_MAX
        mag = torch.norm(imu_raw, dim=-1)  # (num_envs,)
        mags.append(mag.cpu().numpy())
    return np.stack(mags, axis=0)  # (n_steps, num_envs)


# =====================================================================
# Tests
# =====================================================================


class TestCollisionProprioception:
    """Verify proprioceptive collision signals are statistically
    detectable via observations the policy has access to."""

    def test_baseline_imu_consistent_with_gravity(self, collision_env):
        """Stationary IMU acceleration CI must be consistent with gravity.

        Uses a one-sample t-test to verify the mean IMU magnitude is within
        a physics-motivated tolerance of 9.81 m/s².
        """
        env = collision_env
        env.reset()

        _move_obstacle_far_away(env)
        zero_action = torch.zeros(env.num_envs, 3, device=env.device)

        # Settle
        for _ in range(20):
            env.step(zero_action)

        obs_list = _collect_obs_per_step(env, zero_action, n_steps=50)
        mags = _imu_magnitudes_from_obs(obs_list)
        samples = mags.flatten()

        result = one_sample_t_test(samples, null_value=GRAVITY)
        gravity_error = abs(result.mean - GRAVITY)

        print(f"\n  IMU baseline (stationary):")
        print(f"    N samples: {result.n_samples:,}")
        print(f"    Mean magnitude: {result.mean:.3f} m/s²")
        print(f"    {CONFIDENCE_LEVEL*100:.0f}% CI: [{result.ci_low:.3f}, {result.ci_high:.3f}] m/s²")
        print(f"    Deviation from {GRAVITY}: {gravity_error:.4f} m/s²")

        assert gravity_error < GRAVITY_TOLERANCE, (
            f"Stationary IMU mean ({result.mean:.3f} m/s²) deviates from "
            f"expected gravity ({GRAVITY} m/s²) by {gravity_error:.3f} m/s², "
            f"exceeding tolerance ±{GRAVITY_TOLERANCE}. "
            f"CI: [{result.ci_low:.3f}, {result.ci_high:.3f}]"
        )

    def test_collision_imu_mean_differs_from_free(self, collision_env):
        """IMU acceleration distribution during collision must be statistically
        different from free driving (Welch's t-test, two-sided).

        During free driving, gravity plus the motor forces and vibrations give a
        mean IMU magnitude of about 10.1 m/s².  During collision, the body is
        stuck against the obstacle and the wheels grind against the surface: about
        10.3 m/s², a shift small against the spread (about 2 m/s² in both).

        This test verifies the IMU distribution shift is detectable, confirming
        the policy has a proprioceptive signal that changes during collision.
        """
        env = collision_env
        env.reset()

        drive_action = torch.zeros(env.num_envs, 3, device=env.device)
        drive_action[:, 0] = 1.0

        # --- Free driving: reach cruising speed, then collect steady state ---
        _move_obstacle_far_away(env)
        for _ in range(40):
            env.step(drive_action)  # Reach cruising speed

        free_obs = _collect_obs_per_step(env, drive_action, n_steps=30)
        free_mags = _imu_magnitudes_from_obs(free_obs).flatten()

        # --- Collision: place obstacle, drive into it, collect stuck phase ---
        env.reset()
        _place_obstacle_in_front(env, distance=0.4)
        zero_action = torch.zeros(env.num_envs, 3, device=env.device)
        for _ in range(5):
            env.step(zero_action)  # Let obstacle settle

        # First 15 steps: approach + impact. Last 25 steps: stuck against wall.
        for _ in range(15):
            env.step(drive_action)

        collision_obs = _collect_obs_per_step(env, drive_action, n_steps=25)
        collision_mags = _imu_magnitudes_from_obs(collision_obs).flatten()

        # --- Welch's t-test: two-sided (distributions differ) ---
        result = welch_t_test(free_mags, collision_mags, alternative="two-sided")

        print(f"\n  IMU mean shift on collision (Welch's t-test, two-sided):")
        print(f"    Free driving:  mean={result['mean_a']:.2f}, std={result['std_a']:.2f} m/s² "
              f"(n={result['n_a']})")
        print(f"    Collision:     mean={result['mean_b']:.2f}, std={result['std_b']:.2f} m/s² "
              f"(n={result['n_b']})")
        print(f"    t-statistic: {result['t_statistic']:.2f}")
        print(f"    p-value: {result['p_value']:.2e}")
        print(f"    Cohen's d: {result['cohens_d']:.2f}")
        print(f"    Reject null (distributions equal): {result['reject_null']}")

        assert result["reject_null"], (
            f"IMU distribution not significantly different during collision. "
            f"Free mean: {result['mean_a']:.2f} m/s², "
            f"Collision mean: {result['mean_b']:.2f} m/s², "
            f"p={result['p_value']:.4f} (need < {1 - CONFIDENCE_LEVEL})"
        )

    def test_body_velocity_xy_reads_the_commanded_wheel_speed_when_stuck(self, collision_env):
        """``body_velocity_xy`` is the wheels' kinematics, so stuck against an obstacle it still reads the commanded
        wheel speed: forward, near r·ω of the command, not the chassis's near-zero speed.

        Under a full forward action the wheels turn at or below their target, free or stuck. The D-only drive holds
        them there against the floor's friction. So in both phases the mean forward body velocity lies between half
        the commanded r·ω and just above it, with little sideways component. A body velocity read from the chassis
        drops to about 0 when stuck; one read with the wrong wheel signs reads about 0 forward in both phases.

        The stuck phase must be stuck: each robot's chassis moves forward at under 0.2 of the commanded speed over
        it, or the test fails saying which robots got past the obstacle.
        """
        env = collision_env
        env.reset()
        drive_action = torch.zeros(env.num_envs, 3, device=env.device)
        drive_action[:, 0] = 1.0
        commanded = float(env.action_manager.get_term("wheel_velocities")._max_linear_vel)  # r·ω at a full action

        _move_obstacle_far_away(env)
        for _ in range(40):
            env.step(drive_action)
        free_obs = _collect_obs_per_step(env, drive_action, n_steps=30)

        env.reset()
        _place_obstacle_in_front(env, distance=0.4)
        zero_action = torch.zeros(env.num_envs, 3, device=env.device)
        for _ in range(5):
            env.step(zero_action)
        for _ in range(15):
            env.step(drive_action)
        robot = env.scene["robot"]
        stuck_obs, chassis_vx = [], []
        for _ in range(25):
            obs_dict, _, _, _, _ = env.step(drive_action)
            stuck_obs.append(obs_dict["policy"].clone())
            chassis_vx.append(wp.to_torch(robot.data.root_lin_vel_b)[:, 0].clone())
        chassis_vx = torch.stack(chassis_vx).mean(dim=0)  # (envs,) m/s
        loose = [(e, round(float(v), 4)) for e, v in enumerate(chassis_vx) if not float(v) < 0.2 * commanded]
        assert not loose, (
            f"robots (env, mean chassis vx m/s) {loose} were not held by the obstacle, against a bound of "
            f"{0.2 * commanded:.4f} m/s: the stuck phase does not test the wheels' kinematics there")

        for phase, obs in (("free", free_obs), ("stuck", stuck_obs)):
            bv = torch.stack([o[:, BODY_VEL_SLICE] for o in obs]) * BODY_VEL_MAX  # (steps, envs, 2) m/s
            vx, vy = float(bv[..., 0].mean()), float(bv[..., 1].abs().mean())
            print(f"\n  {phase}: body_velocity_xy vx {vx:+.4f} m/s, |vy| {vy:.4f} m/s; "
                  f"commanded r*omega {commanded:.4f}")
            assert 0.5 * commanded <= vx <= 1.05 * commanded, (
                f"{phase}: the forward body velocity {vx:+.4f} m/s is not the wheels' kinematics of the commanded "
                f"{commanded:.4f} m/s")
            assert vy < 0.1 * commanded, f"{phase}: a sideways body velocity of {vy:.4f} m/s under a forward drive"

