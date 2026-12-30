"""Custom observation functions for Strafer navigation task.

Includes realistic sensor models for:
- Intel RealSense D555 IMU (BMI055)
- GoBilda 5203 motor encoders (537.7 PPR)
- D555 RGB/Depth camera
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.sensors import TiledCamera, Camera, Imu
import warp as wp

from strafer_shared.constants import (
    DEPTH_HEIGHT,
    DEPTH_MAX,
    DEPTH_MIN,
    DEPTH_NEARFIELD_FILL,
    DEPTH_WIDTH,
    PERCEPTION_HEIGHT,
    PERCEPTION_WIDTH,
    WHEEL_AXIS_SIGNS,
)
from strafer_shared.mecanum_kinematics import INVERSE_KINEMATIC_MATRIX

from ..d555_cfg import D555_MOUNT_ROT
from .d555_sensor import at_the_units_centre, sensor_frame
from .subgoal_drift import drift_referent

# XYZW quaternion component indices (Isaac Lab 3.0 convention)
QX, QY, QZ, QW = 0, 1, 2, 3

# Exact integer block ratio between the rendered depth field and the
# policy grid. The deploy node reduces by the same ratio.
_DEPTH_BLOCK_H = PERCEPTION_HEIGHT // DEPTH_HEIGHT
_DEPTH_BLOCK_W = PERCEPTION_WIDTH // DEPTH_WIDTH


def reduce_depth_to_policy_grid(depth: torch.Tensor) -> torch.Tensor:
    """Reduce a deploy-resolution depth field to the policy grid, or pass it on.

    The deploy node's block median, as ``obs_pipeline.downsample_depth`` has
    it. The mean of the two middle values is numpy's even-count median, which
    ``torch.median`` (lower-middle) is not, and on a block straddling a depth
    discontinuity the two differ by the size of the discontinuity.

    Takes and returns ``(N, H, W, C)``. A field already on the policy grid is
    returned unchanged, which is what keeps a camera cfg built at the policy
    dimensions usable without a cfg field selecting it. Any other resolution
    raises: passing one through would put an unreduced field in the
    observation, where it reads as a silently wider tensor rather than a fault.

    Non-finite values sort to one end, so a block reduces to one only when
    most of it is non-finite. The observation term resolves them first, to
    match the deploy node; the capture path does not, so a fully culled block
    still records as culled.
    """
    shape = tuple(depth.shape[1:3])
    if shape == (DEPTH_HEIGHT, DEPTH_WIDTH):
        return depth
    if shape != (PERCEPTION_HEIGHT, PERCEPTION_WIDTH):
        raise ValueError(
            f"depth field is {shape[0]}x{shape[1]}; only "
            f"{PERCEPTION_HEIGHT}x{PERCEPTION_WIDTH} (reduced here) and "
            f"{DEPTH_HEIGHT}x{DEPTH_WIDTH} (already the policy grid) are "
            f"accepted"
        )
    blocks = depth.reshape(
        depth.shape[0], DEPTH_HEIGHT, _DEPTH_BLOCK_H,
        DEPTH_WIDTH, _DEPTH_BLOCK_W, -1,
    ).permute(0, 1, 3, 5, 2, 4).reshape(
        depth.shape[0], DEPTH_HEIGHT, DEPTH_WIDTH, -1,
        _DEPTH_BLOCK_H * _DEPTH_BLOCK_W,
    )
    half = _DEPTH_BLOCK_H * _DEPTH_BLOCK_W // 2
    return blocks.sort(dim=-1).values[..., half - 1:half + 1].mean(dim=-1)


# Cache the torch-tensor form of the inverse mecanum kinematic matrix
# keyed by (device, dtype). The matrix maps wheel angular velocities
# [FL, FR, RL, RR] (rad/s) -> body twist [vx, vy, omega] (m/s, m/s, rad/s).
_INVERSE_KINEMATIC_TORCH_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _get_inverse_kinematic_matrix_torch(
    device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    key = (str(device), dtype)
    cached = _INVERSE_KINEMATIC_TORCH_CACHE.get(key)
    if cached is None:
        cached = torch.from_numpy(INVERSE_KINEMATIC_MATRIX).to(
            device=device, dtype=dtype
        )
        _INVERSE_KINEMATIC_TORCH_CACHE[key] = cached
    return cached


def _to_torch(x: object) -> torch.Tensor:
    """Convert *x* to a ``torch.Tensor``.

    Camera sensor data may be a ``wp.array`` (TiledCamera) or already a
    ``torch.Tensor`` (Camera).  ``wp.to_torch()`` only accepts warp arrays,
    so guard against the torch-tensor case.
    """
    if isinstance(x, torch.Tensor):
        return x
    return wp.to_torch(x)


# =============================================================================
# GoBilda 5203 Motor Encoder Constants
# =============================================================================

# Encoder resolution formula: ((((1+(46/17))) * (1+(46/11))) * 28)
# = (63/17) * (57/11) * 28 = 537.6897... ≈ 537.7 PPR
ENCODER_PPR_OUTPUT_SHAFT = 537.7  # Pulses per revolution at output shaft
ENCODER_PPR_ENCODER_SHAFT = 28    # Pulses per revolution at encoder shaft

# Conversion factors
RADIANS_TO_ENCODER_TICKS = ENCODER_PPR_OUTPUT_SHAFT / (2.0 * math.pi)  # ~85.57 ticks/rad
ENCODER_TICKS_TO_RADIANS = (2.0 * math.pi) / ENCODER_PPR_OUTPUT_SHAFT  # ~0.01169 rad/tick


# =============================================================================
# Motor Encoder Observations
# =============================================================================

# Wheel drive joint names (must match USD joint names)
# Order: [wheel_1, wheel_2, wheel_3, wheel_4] = [FL, FR, RL, RR]
WHEEL_JOINT_NAMES = ["wheel_1_drive", "wheel_2_drive", "wheel_3_drive", "wheel_4_drive"]


def _get_wheel_joint_indices(robot) -> list[int]:
    """Get indices of wheel drive joints from robot articulation.
    
    Caches the indices after first lookup for efficiency.
    """
    if not hasattr(robot, "_wheel_joint_indices"):
        indices = []
        for name in WHEEL_JOINT_NAMES:
            try:
                idx = robot.joint_names.index(name)
                indices.append(idx)
            except ValueError:
                # Joint not found - this is an error
                raise ValueError(f"Wheel joint '{name}' not found in robot. Available: {robot.joint_names}")
        robot._wheel_joint_indices = indices
    return robot._wheel_joint_indices


_WHEEL_AXIS_SIGNS_TORCH_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _wheel_values(robot, values) -> torch.Tensor:
    """The wheel joints' columns of a per-joint array, ``[FL, FR, RL, RR]``, in the motor frame.

    Positive rolls a wheel forward, on every wheel, as the robot's encoders count. The USD's left drive axes point
    -Y of ``body_link``, so a forward roll is a negative left joint value; ``WHEEL_AXIS_SIGNS`` turns it back, as the
    action term does for its targets.
    """
    columns = wp.to_torch(values)[:, _get_wheel_joint_indices(robot)]
    key = (str(columns.device), columns.dtype)
    signs = _WHEEL_AXIS_SIGNS_TORCH_CACHE.get(key)
    if signs is None:
        signs = torch.tensor(WHEEL_AXIS_SIGNS, device=columns.device, dtype=columns.dtype)
        _WHEEL_AXIS_SIGNS_TORCH_CACHE[key] = signs
    return columns * signs


def wheel_encoder_positions(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg | None = None,
    normalize: bool = False,
    max_ticks: float = 10000.0,
) -> torch.Tensor:
    """Get wheel encoder positions in ticks (537.7 PPR at output shaft).
    
    Models the GoBilda 5203 series motor encoders which provide:
    - Quadrature encoding (A/B channels)
    - Hall effect (magnetic) sensors
    - 28 PPR at encoder shaft, 537.7 PPR at gearbox output
    
    The encoder counts are cumulative and can be positive or negative
    depending on rotation direction. In practice, these would wrap at
    16-bit or 32-bit limits, but we keep them as continuous floats.
    
    Args:
        env: The environment instance.
        asset_cfg: Asset configuration for the robot. Defaults to "robot".
        normalize: Whether to normalize ticks to [-1, 1] range.
        max_ticks: Max ticks for normalization (default 10000 = ~18.6 revs).
    
    Returns:
        Encoder positions in ticks. Shape: (num_envs, 4)
        Order: [wheel_1, wheel_2, wheel_3, wheel_4] = [FL, FR, RL, RR]
    """
    asset_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[asset_name]
    
    # The wheel joints' positions in the motor frame
    joint_pos = _wheel_values(robot, robot.data.joint_pos)  # Shape: (num_envs, 4)
    
    # Convert radians to encoder ticks
    encoder_ticks = joint_pos * RADIANS_TO_ENCODER_TICKS
    
    if normalize:
        encoder_ticks = torch.clamp(encoder_ticks / max_ticks, -1.0, 1.0)
    
    return encoder_ticks


def wheel_encoder_velocities(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Get wheel encoder velocities in ticks per second (RAW), in the motor frame.

    Positive rolls a wheel forward, on every wheel, as the robot's ``joint_states`` reports it.

    This represents what you'd compute from encoder tick deltas:
    velocity = (current_ticks - previous_ticks) / dt
    
    At 312 RPM (max motor speed): 312/60 * 537.7 = 2796 ticks/sec
    
    Note: Returns RAW values. Normalization should be handled via the
    ObservationTermCfg.scale parameter so that noise is applied to
    raw sensor values (physically correct).
    
    Args:
        env: The environment instance.
        asset_cfg: Asset configuration for the robot. Defaults to "robot".
    
    Returns:
        Encoder velocities in ticks/sec. Shape: (num_envs, 4)
    """
    asset_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[asset_name]
    
    # The wheel joints' velocities in the motor frame
    joint_vel = _wheel_values(robot, robot.data.joint_vel)  # Shape: (num_envs, 4)
    
    # Convert rad/s to ticks/s (RAW - no normalization)
    encoder_vel = joint_vel * RADIANS_TO_ENCODER_TICKS
    
    return encoder_vel


def wheel_encoder_deltas(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg | None = None,
    normalize: bool = True,
    max_delta: float = 200.0,
) -> torch.Tensor:
    """Get wheel encoder tick deltas (change since last step).
    
    This is what you'd directly measure from a quadrature encoder
    between consecutive readings. At 30 Hz control and 312 RPM:
    max_delta ≈ 2796 / 30 ≈ 93 ticks/step
    
    Args:
        env: The environment instance.
        asset_cfg: Asset configuration for the robot. Defaults to "robot".
        normalize: Whether to normalize to [-1, 1] range.
        max_delta: Max delta for normalization (default 200 ticks).
    
    Returns:
        Encoder tick deltas. Shape: (num_envs, 4)
    """
    asset_name = asset_cfg.name if asset_cfg is not None else "robot"
    robot = env.scene[asset_name]
    
    # The wheel joints' velocities in the motor frame, times dt below
    joint_vel = _wheel_values(robot, robot.data.joint_vel)
    dt = env.step_dt  # Environment step dt
    
    # Delta ticks = velocity * dt * conversion
    delta_ticks = joint_vel * dt * RADIANS_TO_ENCODER_TICKS
    
    if normalize:
        delta_ticks = torch.clamp(delta_ticks / max_delta, -1.0, 1.0)
    
    return delta_ticks


# =============================================================================
# IMU Observations (D555 BMI055)
# =============================================================================


def imu_angular_velocity(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Get angular velocity from D555 IMU (gyroscope) in rad/s (RAW).

    Models the BMI055 gyroscope in the Intel RealSense D555:
    - Range: ±125/±250/±500/±1000/±2000 °/s (we use ±2000 °/s = 34.9 rad/s)
    - Output: 3-axis angular velocity in sensor frame

    If ``env._d555_mount_quat`` exists (set by :func:`randomize_d555_mount_offset`),
    the reading is rotated into the slightly-misaligned mount frame, simulating
    imperfect physical mounting of the D555 housing.

    Note: Returns RAW values in rad/s. Normalization should be handled via
    the ObservationTermCfg.scale parameter so that noise is applied to
    raw sensor values (physically correct).

    Args:
        env: The environment instance.
        sensor_cfg: Scene entity configuration for the IMU sensor.

    Returns:
        Angular velocity (roll, pitch, yaw rate) in rad/s. Shape: (num_envs, 3)
    """
    sensor: Imu = env.scene.sensors[sensor_cfg.name]
    ang_vel = wp.to_torch(sensor.data.ang_vel_b).clone()

    # Apply D555 mount offset (if randomized)
    if hasattr(env, "_d555_mount_quat"):
        ang_vel = quat_apply(env._d555_mount_quat, ang_vel)

    return ang_vel


def _mount_lever_arm(env: ManagerBasedEnv, omega: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    """alpha x dr + omega x (omega x dr): the acceleration a housing moved by dr, given in the body frame, adds in the
    IMU's axes, the measured mount's; alpha the chassis body's angular acceleration and omega the IMU's rate."""
    robot = env.scene["robot"]
    index = getattr(env, "_d555_body_index", None)
    if index is None:
        index = robot.find_bodies("body_link")[0][0]
        env._d555_body_index = index
    mount = omega.new_tensor(D555_MOUNT_ROT).expand(len(omega), 4)
    quat = quat_mul(wp.to_torch(robot.data.body_quat_w)[:, index], mount)
    alpha = quat_apply_inverse(quat, wp.to_torch(robot.data.body_ang_acc_w)[:, index])
    translation = quat_apply_inverse(mount, translation)
    return torch.linalg.cross(alpha, translation) + torch.linalg.cross(omega, torch.linalg.cross(omega, translation))


def imu_linear_acceleration(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Get linear acceleration from D555 IMU (accelerometer) in m/s² (RAW).

    Models the BMI055 accelerometer in the Intel RealSense D555:
    - Range: ±2g/±4g/±8g/±16g (we use ±16g = 156.96 m/s²)
    - Output: 3-axis linear acceleration including gravity
    - When stationary: reads +9.81 m/s² upwards, in the mount's axes

    If ``env._d555_mount_quat`` exists (set by :func:`randomize_d555_mount_offset`),
    the reading is rotated into the slightly-misaligned mount frame, simulating
    imperfect physical mounting of the D555 housing. If the offset also drew a
    translation dr of the housing (``env._d555_mount_translation``), the reading
    gains its lever arm, alpha x dr + omega x (omega x dr), with the chassis
    body's angular acceleration and the sensor's rate, before that rotation.

    Note: Returns RAW values in m/s². Normalization should be handled via
    the ObservationTermCfg.scale parameter so that noise is applied to
    raw sensor values (physically correct).

    Args:
        env: The environment instance.
        sensor_cfg: Scene entity configuration for the IMU sensor.

    Returns:
        Linear acceleration (ax, ay, az) in m/s². Shape: (num_envs, 3)
    """
    sensor: Imu = env.scene.sensors[sensor_cfg.name]
    lin_acc = wp.to_torch(sensor.data.lin_acc_b).clone()

    # The housing's drawn translation from its nominal position adds its lever arm
    translation = getattr(env, "_d555_mount_translation", None)
    if translation is not None:
        lin_acc = lin_acc + _mount_lever_arm(env, wp.to_torch(sensor.data.ang_vel_b), translation)

    # Apply D555 mount offset (if randomized)
    if hasattr(env, "_d555_mount_quat"):
        lin_acc = quat_apply(env._d555_mount_quat, lin_acc)

    return lin_acc


def imu_orientation(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Get orientation quaternion from IMU.
    
    Note: Raw IMUs don't directly output orientation - this would typically
    come from sensor fusion (complementary filter, Kalman filter, etc.).
    The D555 can provide this through its built-in IMU fusion.
    
    Args:
        env: The environment instance.
        sensor_cfg: Scene entity configuration for the IMU sensor.
    
    Returns:
        Orientation quaternion (x, y, z, w) — XYZW. Shape: (num_envs, 4)
    """
    sensor: Imu = env.scene.sensors[sensor_cfg.name]
    return wp.to_torch(sensor.data.quat_w).clone()


def imu_projected_gravity(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Get gravity vector projected into IMU frame.
    
    Derived from accelerometer when stationary or from sensor fusion.
    Useful for tilt detection.
    
    Args:
        env: The environment instance.
        sensor_cfg: Scene entity configuration for the IMU sensor.
    
    Returns:
        Projected gravity unit vector. Shape: (num_envs, 3)
    """
    sensor: Imu = env.scene.sensors[sensor_cfg.name]
    return wp.to_torch(sensor.data.projected_gravity_b).clone()





def _drift_offsets(env: ManagerBasedEnv) -> torch.Tensor | None:
    """This control step's referent-frame offsets, or None when undrifted.

    The three goal-shaped terms below all consult this, so they see one
    realization of one moving frame; the process advances once per control
    step no matter how many of them read it.
    """
    process = getattr(env, "_subgoal_drift", None)
    if process is None or not process.enabled:
        return None
    return process.advance_to(env.common_step_counter)


def _robot_pose(env: ManagerBasedEnv, perceived: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The base pose (position, XYZW quaternion) a goal-shaped term projects the goal with: the live pose, or, for a
    perceived term with the TF-age process on (``env._tf_age``), the pose its age in control steps old."""
    robot = env.scene["robot"]
    pos_w = wp.to_torch(robot.data.root_pos_w)
    quat_w = wp.to_torch(robot.data.root_quat_w)  # (x, y, z, w) — XYZW (Isaac Lab 3.0)
    process = getattr(env, "_tf_age", None)
    if perceived and process is not None and process.enabled:
        return process.observe(env.common_step_counter, pos_w, quat_w)
    return pos_w, quat_w


def _referent_body_xy(env: ManagerBasedEnv, command_name: str, perceived: bool = False) -> torch.Tensor:
    """Referent offset (x, y) in the robot's local frame, in metres; perceived, through the aged base pose.

    Uses a full quaternion inverse rotation (matching TF2 on the real robot)
    rather than a yaw-only 2D rotation.  The world-frame displacement vector
    is lifted to 3-D (z=0), rotated by the conjugate of the robot quaternion,
    and the resulting local x/y are returned.
    """
    command = env.command_manager.get_command(command_name)
    goal_pos_w = command[:, :2]

    robot_pos_w, robot_quat_w = _robot_pose(env, perceived)
    robot_pos_w = robot_pos_w[:, :2]

    # World-frame displacement lifted to 3-D (z=0)
    rel_w = torch.zeros(robot_pos_w.shape[0], 3, device=robot_pos_w.device)
    rel_w[:, 0] = goal_pos_w[:, 0] - robot_pos_w[:, 0]
    rel_w[:, 1] = goal_pos_w[:, 1] - robot_pos_w[:, 1]

    # Full quaternion inverse rotation (matches TF2 on real robot)
    rel_local = quat_apply_inverse(robot_quat_w, rel_w)

    # Return local x, y (discard z component)
    return rel_local[:, :2]


def goal_position_relative(
    env: ManagerBasedEnv, command_name: str, perceived: bool = True
) -> torch.Tensor:
    """Get goal position relative to robot in local frame.

    Args:
        env: The environment instance.
        command_name: Name of the command manager providing goal positions.
        perceived: Read the referent through the drifting SLAM frame the
            deployed policy sees. False reads the true referent — what the
            privileged critic gets, and what an env with no drift configured
            returns either way.

    Returns:
        Relative goal position (x, y) in robot's local frame. Shape: (num_envs, 2)
    """
    rel_local = _referent_body_xy(env, command_name, perceived)
    offsets = _drift_offsets(env) if perceived else None
    if offsets is None:
        return rel_local
    return drift_referent(rel_local, offsets)


def goal_distance(
    env: ManagerBasedEnv, command_name: str, perceived: bool = True
) -> torch.Tensor:
    """Get scalar Euclidean distance to goal.

    Args:
        env: The environment instance.
        command_name: Name of the command manager providing goal positions.
        perceived: See :func:`goal_position_relative`.

    Returns:
        Distance to goal. Shape: (num_envs, 1)
    """
    offsets = _drift_offsets(env) if perceived else None
    if offsets is not None:
        # Planar in the body frame, where the undrifted branch below is the
        # full 3-D world norm: equal on a flat floor, differing by the tilt
        # projection otherwise. Taking the drifted range off the same vector
        # the offset and bearing come from matters more than that residual,
        # which is why the branch is skipped entirely at zero drift.
        drifted = drift_referent(_referent_body_xy(env, command_name, perceived), offsets)
        return torch.norm(drifted, dim=-1, keepdim=True)

    command = env.command_manager.get_command(command_name)
    goal_pos_w = command[:, :2]

    robot_pos_w = _robot_pose(env, perceived)[0][:, :2]

    distance = torch.norm(goal_pos_w - robot_pos_w, dim=-1, keepdim=True)
    return distance


def goal_heading_relative(
    env: ManagerBasedEnv, command_name: str, perceived: bool = True
) -> torch.Tensor:
    """Angular error between robot heading and desired arrival heading.

    The arrival heading (``command[:, 2]``) is a randomly sampled target
    orientation.  This observation tells the policy how far it is from
    matching that heading, enabling strafing and backwards-driving
    behaviors instead of always facing the goal.

    Use alongside :func:`goal_heading_to_goal` (bearing to goal) so the
    policy has both navigation direction and heading target.

    Args:
        env: The environment instance.
        command_name: Name of the command manager providing goal commands.
        perceived: See :func:`goal_position_relative`.

    Returns:
        Heading error in radians, shape (num_envs, 1).
    """
    command = env.command_manager.get_command(command_name)
    desired_heading = command[:, 2]

    robot_quat = _robot_pose(env, perceived)[1]
    x, y, z, w = robot_quat[:, QX], robot_quat[:, QY], robot_quat[:, QZ], robot_quat[:, QW]
    robot_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    # Shortest signed angle
    diff = desired_heading - robot_yaw
    offsets = _drift_offsets(env) if perceived else None
    if offsets is not None:
        # A drifted frame is the robot believing its heading is dtheta off, so
        # an arrival-heading error reads dtheta high. Same realization, and the
        # same rotation the referent vector carries.
        diff = diff + offsets[:, 2]
    heading_err = torch.atan2(torch.sin(diff), torch.cos(diff))
    return heading_err.unsqueeze(-1)


def goal_heading_to_goal(
    env: ManagerBasedEnv, command_name: str, perceived: bool = True
) -> torch.Tensor:
    """Angular error between robot heading and direction TO the goal.

    Computes the signed angle from the robot's current yaw to the bearing
    of the goal position.  This tells the policy which way to turn to face
    the goal.  Normalized to [-pi, pi].

    Args:
        env: The environment instance.
        command_name: Name of the command manager providing goal commands.
        perceived: See :func:`goal_position_relative`.

    Returns:
        Heading-to-goal error in radians, shape (num_envs, 1).
        Positive = goal is CCW from robot heading.
    """
    offsets = _drift_offsets(env) if perceived else None
    if offsets is not None:
        drifted = drift_referent(_referent_body_xy(env, command_name, perceived), offsets)
        return torch.atan2(drifted[:, 1], drifted[:, 0]).unsqueeze(-1)

    command = env.command_manager.get_command(command_name)
    goal_pos_w = command[:, :2]

    robot_pos_w, robot_quat = _robot_pose(env, perceived)
    robot_pos_w = robot_pos_w[:, :2]
    x, y, z, w = robot_quat[:, QX], robot_quat[:, QY], robot_quat[:, QZ], robot_quat[:, QW]
    robot_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    # Bearing to goal
    to_goal = goal_pos_w - robot_pos_w
    goal_angle = torch.atan2(to_goal[:, 1], to_goal[:, 0])

    # Shortest signed angle
    diff = goal_angle - robot_yaw
    heading_err = torch.atan2(torch.sin(diff), torch.cos(diff))
    return heading_err.unsqueeze(-1)


def body_velocity_xy(env: ManagerBasedEnv) -> torch.Tensor:
    """Get body-frame (vx, vy) from encoder-derived forward kinematics.

    Mirrors the real-robot signal chain: the wheel rates in the motor frame
    (the encoder term) -> mecanum inverse kinematics -> body twist. On
    the Jetson, ``/strafer/odom`` is produced by the chassis driver from
    ``/strafer/joint_states.velocity`` via the same inverse-FK math; using
    that chain here keeps the policy's training-time signal distribution
    aligned with the deployment-time signal distribution rather than
    biased toward sim ground truth.

    Encoder noise: this function returns the clean FK of the encoder term's
    clean reading, which the critic reads. On the policy side its
    ``noise=`` is a ``BodyVelocityNoiseModel``, which replaces it with the
    FK of the encoder term's noised reading of the same control step, so
    the two terms carry one noise chain, as on the robot.

    Args:
        env: The environment instance.

    Returns:
        Body velocity (vx, vy) in m/s. Shape: (num_envs, 2)
    """
    raw_ticks = wheel_encoder_velocities(env)  # (num_envs, 4) ticks/s
    wheel_rad_s = raw_ticks * ENCODER_TICKS_TO_RADIANS  # (num_envs, 4) rad/s
    inverse_k = _get_inverse_kinematic_matrix_torch(
        raw_ticks.device, raw_ticks.dtype
    )  # (3, 4) maps wheel rad/s -> [vx, vy, omega]
    body_twist = wheel_rad_s @ inverse_k.T  # (num_envs, 3)
    return body_twist[:, :2]


def privileged_ground_truth(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Legacy privileged observations for optional asymmetric actor-critic runs.

    Provides clean ground truth state for the critic:
    - body_velocity_xy (2): ground truth body velocity
    - goal_distance (1): scalar distance to goal
    - heading_error (1): angular error to goal in [-pi, pi]

    Args:
        env: The environment instance.
        command_name: Name of the command manager providing goal positions.

    Returns:
        Privileged state vector. Shape: (num_envs, 4)
    """
    robot = env.scene["robot"]

    # Ground truth body velocity
    vel_xy = wp.to_torch(robot.data.root_lin_vel_b)[:, :2]

    # Goal distance
    command = env.command_manager.get_command(command_name)
    goal_pos_w = command[:, :2]
    robot_pos_w = wp.to_torch(robot.data.root_pos_w)[:, :2]
    distance = torch.norm(goal_pos_w - robot_pos_w, dim=-1, keepdim=True)

    # Heading error
    to_goal = goal_pos_w - robot_pos_w
    goal_angle = torch.atan2(to_goal[:, 1], to_goal[:, 0])
    robot_quat = wp.to_torch(robot.data.root_quat_w)
    x, y, z, w = robot_quat[:, QX], robot_quat[:, QY], robot_quat[:, QZ], robot_quat[:, QW]
    robot_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    heading_err = torch.atan2(
        torch.sin(goal_angle - robot_yaw),
        torch.cos(goal_angle - robot_yaw),
    ).unsqueeze(-1)

    return torch.cat([vel_xy, distance, heading_err], dim=-1)


def last_action(env: ManagerBasedEnv) -> torch.Tensor:
    """Get the previous action taken.
    
    Useful for learning smooth policies.
    
    Returns:
        Previous action tensor. Shape: (num_envs, action_dim)
    """
    return env.action_manager.action


def depth_image(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    max_depth: float = DEPTH_MAX,
    nearfield_clip: float = DEPTH_MIN,
    nearfield_fill: float = DEPTH_NEARFIELD_FILL,
    perceived: bool = True,
) -> torch.Tensor:
    """Get flattened depth image from D555 camera in RAW meters.

    Returns RAW depth in meters so that:
    1. Noise is applied to physical depth values (enables depth-dependent noise)
    2. Normalization happens via ObsTermCfg.scale parameter (Isaac Lab standard)

    Pipeline: RAW meters → the unit's picture centre → block median →
    nearfield fill → noise → scale (1/max_depth) → [0, 1]

    The camera renders at the deploy stream's resolution and this term
    reduces it to the policy grid with the deploy node's block median, so
    the clean training field is the deploy field by construction. The noise
    term downstream sees the policy grid either way.

    Nearfield handling:
        The deploy node fills every block whose median is under 0.4 m
        (``nearfield_clip``) with ``nearfield_fill``, a small constant that
        signals "something very close"; this term does the same after the
        same reduction. In sim the near clip is 0.01 m, so close objects still
        render and the camera cannot "see through" their clipped faces. The
        sensor itself returns depth nearer than 0.4 m down to its minimum
        (0.244 m on the bench); nearer than that it returns none, which the
        node reads far. Where the env has the stereo validity, the perceived
        term writes those pixels far too, before the reduction.

    Args:
        env: The environment instance.
        sensor_cfg: Scene entity configuration for the camera sensor.
        max_depth: Maximum depth value for inf replacement and clamping.
        nearfield_clip: Block median (m) under which a cell reads ``nearfield_fill``: the deploy node's near-fill
            threshold, not the sensor's minimum depth.
        nearfield_fill: Replacement value (m) for nearfield pixels. Should be small
            but nonzero so the policy distinguishes "close object" from "nothing".
        perceived: Read the frame through the D555's stereo validity where the env
            has a sensor process (``mdp.d555_sensor``): its invalid pixels are
            written as the far clamp before the block median, as the deploy node
            writes them. The privileged critic passes False and reads the clean
            render.

    Returns:
        Flattened depth image in meters. Shape: (num_envs, height * width)
    """
    # Get the camera sensor
    sensor: TiledCamera | Camera = env.scene.sensors[sensor_cfg.name]

    # Get depth image: shape (num_envs, height, width, 1)
    depth = at_the_units_centre(_to_torch(sensor.data.output["distance_to_image_plane"]))

    # Replace inf/nan values with max_depth (nothing in range)
    depth = torch.where(
        torch.isinf(depth) | torch.isnan(depth),
        torch.full_like(depth, max_depth),
        depth
    )

    # The sensor's invalid pixels, at render resolution, before the reduction
    process = getattr(env, "_d555_sensor", None)
    if perceived and process is not None:
        if tuple(depth.shape[1:3]) != (PERCEPTION_HEIGHT, PERCEPTION_WIDTH):
            raise ValueError(
                f"the stereo validity is computed at {PERCEPTION_HEIGHT}x{PERCEPTION_WIDTH}; "
                f"the camera renders {depth.shape[1]}x{depth.shape[2]}"
            )
        depth, _ = sensor_frame(depth, process, env.common_step_counter)

    # Ordered as obs_pipeline.downsample_depth has it: after the non-finite
    # rescue, before the nearfield fill.
    depth = reduce_depth_to_policy_grid(depth)

    # Nearfield fill: a cell whose block median is under nearfield_clip (the
    # deploy node's near-fill threshold) gets a saturated low value.  This prevents the policy
    # from seeing through clipped geometry and provides a "something very
    # close" signal that transfers to the real sensor.
    depth = torch.where(
        depth < nearfield_clip,
        torch.full_like(depth, nearfield_fill),
        depth
    )

    # Clamp to valid range (in meters)
    depth = torch.clamp(depth, 0.0, max_depth)

    # Flatten: (num_envs, height, width, 1) -> (num_envs, height * width)
    num_envs = depth.shape[0]
    depth_flat = depth.view(num_envs, -1)

    return depth_flat


def rgb_image(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Get flattened RGB image from D555 camera in [0, 1] range.
    
    Returns RGB as float [0, 1] so that:
    1. Noise is applied to normalized pixel values
    2. Output is already bounded, no additional scale needed
    
    WARNING: RGB observations are very high dimensional: the camera's render,
    unreduced (640*360*3 = 691,200 dims for the policy camera).
    Consider using a CNN encoder or feature extractor for RGB-based policies.
    
    Preprocesses the RGB image by:
    1. Converting uint8 [0, 255] to float [0, 1]
    2. Flattening to 1D
    
    Note: Mean-centering is NOT done here. If needed for your network,
    apply it as a separate preprocessing step or modifier.
    
    Args:
        env: The environment instance.
        sensor_cfg: Scene entity configuration for the camera sensor.
    
    Returns:
        Flattened RGB image in [0, 1]. Shape: (num_envs, height * width * 3)
    """
    # Get the camera sensor
    sensor: TiledCamera | Camera = env.scene.sensors[sensor_cfg.name]
    
    # Get RGB image: shape (num_envs, height, width, 3)
    rgb = _to_torch(sensor.data.output["rgb"]).clone()
    
    # Convert uint8 [0, 255] to float [0, 1]
    rgb = rgb.float() / 255.0
    
    # Flatten: (num_envs, height, width, 3) -> (num_envs, height * width * 3)
    num_envs = rgb.shape[0]
    rgb_flat = rgb.view(num_envs, -1)
    
    return rgb_flat
