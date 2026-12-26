"""Custom reward functions for Strafer navigation task."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from strafer_shared.constants import PERCEPTION_HEIGHT, PERCEPTION_WIDTH

from .observations import reduce_depth_to_policy_grid
from .proc_room import (
    OUTLINE_IS_ROUND,
    OUTLINE_PIECE,
    OUTLINE_SIZES,
    OUTLINE_SLOT,
    PIECES,
    ROBOT_FRAME_RADIUS,
    outline_poses,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import SceneEntityCfg
import warp as wp

# XYZW quaternion component indices (Isaac Lab 3.0 convention)
QX, QY, QZ, QW = 0, 1, 2, 3


def goal_reached_reward(
    env: ManagerBasedEnv,
    threshold: float,
    command_name: str,
) -> torch.Tensor:
    """Reward for reaching the goal position.
    
    Args:
        env: The environment instance.
        threshold: Distance threshold for considering goal reached.
        command_name: Name of the command manager providing goal positions.
    
    Returns:
        Binary reward: 1.0 if goal reached, 0.0 otherwise.
    """
    robot = env.scene["robot"]
    robot_pos = wp.to_torch(robot.data.root_pos_w)[:, :2]
    
    command = env.command_manager.get_command(command_name)
    goal_pos = command[:, :2]
    
    distance = torch.norm(goal_pos - robot_pos, dim=-1)
    return (distance < threshold).float()


def goal_progress_reward(
    env: ManagerBasedEnv,
    command_name: str,
) -> torch.Tensor:
    """Reward for making progress toward the goal.

    This is a dense reward based on the change in distance to goal.

    Handles two discontinuities that would produce false spikes:
    - Episode reset: ``episode_length_buf == 0``
    - Mid-episode goal resample: ``GoalCommand.goal_resampled`` flag

    In both cases the previous distance is re-seeded to the current distance
    so that the delta is zero on that step.

    Args:
        env: The environment instance.
        command_name: Name of the command manager providing goal positions.

    Returns:
        Progress reward (positive if moving toward goal).
    """
    robot = env.scene["robot"]
    robot_pos = wp.to_torch(robot.data.root_pos_w)[:, :2]

    command = env.command_manager.get_command(command_name)
    goal_pos = command[:, :2]

    # Current distance
    current_distance = torch.norm(goal_pos - robot_pos, dim=-1)

    # Initialize previous distance if not present
    if not hasattr(env, "_prev_goal_distance"):
        env._prev_goal_distance = current_distance.clone()

    # Reset previous distance for environments that just reset
    reset_mask = env.episode_length_buf == 0
    if reset_mask.any():
        env._prev_goal_distance[reset_mask] = current_distance[reset_mask]

    # Reset previous distance for mid-episode goal resamples
    command_term = env.command_manager.get_term(command_name)
    if hasattr(command_term, "goal_resampled") and command_term.goal_resampled.any():
        resample_mask = command_term.goal_resampled
        env._prev_goal_distance[resample_mask] = current_distance[resample_mask]

    # Progress = reduction in distance
    progress = env._prev_goal_distance - current_distance

    # Update previous distance
    env._prev_goal_distance = current_distance.clone()

    return progress


def heading_to_goal_reward(
    env: ManagerBasedEnv,
    command_name: str,
) -> torch.Tensor:
    """Reward for facing toward the goal.

    Args:
        env: The environment instance.
        command_name: Name of the command manager providing goal positions.

    Returns:
        Heading alignment reward (1.0 when facing goal, -1.0 when facing away).
    """
    robot = env.scene["robot"]
    robot_pos = wp.to_torch(robot.data.root_pos_w)[:, :2]
    robot_quat = wp.to_torch(robot.data.root_quat_w)

    command = env.command_manager.get_command(command_name)
    goal_pos = command[:, :2]

    # Direction to goal
    to_goal = goal_pos - robot_pos
    goal_angle = torch.atan2(to_goal[:, 1], to_goal[:, 0])

    # Robot heading (yaw from quaternion, XYZW — Isaac Lab 3.0)
    x, y, z, w = robot_quat[:, QX], robot_quat[:, QY], robot_quat[:, QZ], robot_quat[:, QW]
    robot_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    # Angular difference
    angle_diff = goal_angle - robot_yaw
    # Normalize to [-pi, pi]
    angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))

    return torch.cos(angle_diff)


def heading_progress_reward(
    env: ManagerBasedEnv,
    command_name: str,
) -> torch.Tensor:
    """Potential-based heading shaping — rewards *change* in goal alignment.

    Uses potential ``phi(s) = cos(heading_error)`` and returns the one-step
    difference ``phi(s_t) - phi(s_{t-1})``.  This gives a transient reward
    burst when the robot turns toward the goal but zero reward for maintaining
    alignment, eliminating any loitering incentive.

    Handles two discontinuities that would produce false spikes:
    - Episode reset: ``episode_length_buf == 0``
    - Mid-episode goal resample: ``GoalCommand.goal_resampled`` flag

    In both cases the previous potential is re-seeded to the current potential
    so that the delta is zero on that step (same pattern as
    ``goal_progress_reward``).

    Args:
        env: The environment instance.
        command_name: Name of the command manager providing goal positions.

    Returns:
        Heading progress in [-2, 2]. Positive when turning toward goal.
    """
    robot = env.scene["robot"]
    robot_pos = wp.to_torch(robot.data.root_pos_w)[:, :2]
    robot_quat = wp.to_torch(robot.data.root_quat_w)

    command = env.command_manager.get_command(command_name)
    goal_pos = command[:, :2]

    # Direction to goal
    to_goal = goal_pos - robot_pos
    goal_angle = torch.atan2(to_goal[:, 1], to_goal[:, 0])

    # Robot heading (XYZW — Isaac Lab 3.0)
    x, y, z, w = robot_quat[:, QX], robot_quat[:, QY], robot_quat[:, QZ], robot_quat[:, QW]
    robot_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    # Current potential: cos(heading_error)
    angle_diff = goal_angle - robot_yaw
    angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
    phi = torch.cos(angle_diff)

    # Initialize previous potential if not present
    if not hasattr(env, "_prev_heading_phi"):
        env._prev_heading_phi = phi.clone()

    # Reset previous potential on episode reset
    reset_mask = env.episode_length_buf == 0
    if reset_mask.any():
        env._prev_heading_phi[reset_mask] = phi[reset_mask]

    # Reset previous potential on mid-episode goal resample
    command_term = env.command_manager.get_term(command_name)
    if hasattr(command_term, "goal_resampled") and command_term.goal_resampled.any():
        resample_mask = command_term.goal_resampled
        env._prev_heading_phi[resample_mask] = phi[resample_mask]

    # Potential difference: positive when improving alignment
    reward = phi - env._prev_heading_phi

    # Update previous potential
    env._prev_heading_phi = phi.clone()

    return reward


def backward_motion_penalty(
    env: ManagerBasedEnv,
) -> torch.Tensor:
    """Penalty for moving backward (negative body-frame vx).

    The robot has a forward-facing depth camera, so driving backward means
    moving into space the camera cannot see. This penalty discourages blind
    reverse driving while leaving forward motion and lateral strafing
    completely unconstrained.

    Returns ``max(0, -body_vx)`` — zero when stationary or moving forward,
    linearly increasing with backward speed. Designed to be used with a
    negative weight (e.g., ``-5.0``).

    Args:
        env: The environment instance.

    Returns:
        Backward speed magnitude (>=0). Shape: (num_envs,)
    """
    robot = env.scene["robot"]
    # root_lin_vel_b is velocity in the body frame: [vx, vy, vz]
    body_vx = wp.to_torch(robot.data.root_lin_vel_b)[:, 0]
    return torch.clamp(-body_vx, min=0.0)


def arrival_heading_reward(
    env: ManagerBasedEnv,
    command_name: str,
) -> torch.Tensor:
    """Reward for matching the desired arrival heading.

    The arrival heading is a randomly sampled direction stored in
    ``command[:, 2]``.  Unlike :func:`heading_to_goal_reward` (which
    rewards always facing the goal), this rewards maintaining an
    arbitrary heading — forcing the mecanum robot to use strafing and
    backwards driving instead of always b-lining forward.

    Args:
        env: The environment instance.
        command_name: Name of the command manager providing goal commands.

    Returns:
        Cosine similarity between robot yaw and desired heading.
        Range: [-1, 1] where 1.0 = perfect alignment.
    """
    command = env.command_manager.get_command(command_name)
    desired_heading = command[:, 2]

    robot = env.scene["robot"]
    robot_quat = wp.to_torch(robot.data.root_quat_w)
    x, y, z, w = robot_quat[:, QX], robot_quat[:, QY], robot_quat[:, QZ], robot_quat[:, QW]
    robot_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    angle_diff = desired_heading - robot_yaw
    angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
    return torch.cos(angle_diff)


def energy_penalty(env: ManagerBasedEnv) -> torch.Tensor:
    """Penalty for energy consumption (motor effort).
    
    Encourages efficient motion by penalizing high motor torques.
    
    Returns:
        Negative reward proportional to total motor effort.
    """
    robot = env.scene["robot"]
    
    # Sum of squared joint efforts
    efforts = wp.to_torch(robot.data.applied_torque)
    energy = torch.sum(efforts ** 2, dim=-1)
    
    return energy


def action_smoothness_penalty(env: ManagerBasedEnv) -> torch.Tensor:
    """Penalty for jerky/non-smooth actions.

    Encourages smooth motion by penalizing large action changes.

    Returns:
        Negative reward proportional to action rate of change.
    """
    current_action = env.action_manager.action
    prev_action = env.action_manager.prev_action

    # Ignore the first control command after reset so the episode does not
    # start with an artificial spike from the action history being zeroed.
    first_step_mask = env.episode_length_buf <= 1
    if first_step_mask.any():
        prev_action = prev_action.clone()
        prev_action[first_step_mask] = current_action[first_step_mask]

    # Rate of change (L1 norm — penalizes large and small changes
    # proportionally, unlike L2 which quadratically amplifies large jumps
    # and creates a "don't move at all" gradient)
    action_diff = current_action - prev_action
    smoothness_cost = torch.sum(torch.abs(action_diff), dim=-1)

    return smoothness_cost


def goal_proximity_potential(
    env: ManagerBasedEnv,
    command_name: str,
    sigma: float = 0.3,
) -> torch.Tensor:
    """Potential-based proximity shaping — rewards change in closeness, not closeness itself.

    Uses an exponential potential ``phi(s) = exp(-distance / sigma)`` and returns
    the one-step difference ``phi(s_t) - phi(s_{t-1})``.  This gives strong
    gradient near the goal (where the exponential curve is steep) without the
    loitering incentive of a per-step proximity reward — once the robot stops
    moving, the potential delta is zero and no reward accrues.

    Handles two discontinuities that would produce false spikes:
    - Episode reset: ``episode_length_buf == 0``
    - Mid-episode goal resample: ``GoalCommand.goal_resampled`` flag

    In both cases the previous potential is re-seeded to the current potential
    so that the delta is zero on that step (same pattern as ``goal_progress_reward``).

    Complements ``goal_progress_reward`` (linear potential ``phi = -distance``):
    linear shaping gives uniform gradient at all distances, while exponential
    shaping amplifies gradient in the final approach where linear flattens out.

    Args:
        env: The environment instance.
        command_name: Name of the command manager providing goal positions.
        sigma: Temperature parameter. Smaller = sharper gradient near goal.

    Returns:
        Potential difference in [-1, 1]. Shape: (num_envs,)
    """
    robot = env.scene["robot"]
    robot_pos = wp.to_torch(robot.data.root_pos_w)[:, :2]

    command = env.command_manager.get_command(command_name)
    goal_pos = command[:, :2]

    distance = torch.norm(goal_pos - robot_pos, dim=-1)
    phi = torch.exp(-distance / sigma)

    # Initialize previous potential if not present
    if not hasattr(env, "_prev_proximity_phi"):
        env._prev_proximity_phi = phi.clone()

    # Reset previous potential for environments that just reset
    reset_mask = env.episode_length_buf == 0
    if reset_mask.any():
        env._prev_proximity_phi[reset_mask] = phi[reset_mask]

    # Reset previous potential for mid-episode goal resamples
    command_term = env.command_manager.get_term(command_name)
    if hasattr(command_term, "goal_resampled") and command_term.goal_resampled.any():
        resample_mask = command_term.goal_resampled
        env._prev_proximity_phi[resample_mask] = phi[resample_mask]

    # Potential difference: positive when getting closer
    reward = phi - env._prev_proximity_phi

    # Update previous potential
    env._prev_proximity_phi = phi.clone()

    return reward


def collision_penalty(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalty for colliding with obstacles.

    Uses the contact sensor's ``force_matrix_w`` to detect obstacle-specific
    contact forces. Requires ``filter_prim_paths_expr`` on the sensor config
    so that ``force_matrix_w`` is populated with per-obstacle forces.

    Args:
        env: The environment instance.
        sensor_cfg: Scene entity config for the contact sensor.
        threshold: Force magnitude threshold for counting a collision.

    Returns:
        Binary collision indicator: 1.0 if any obstacle contact force > threshold.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    # force_matrix_w shape: (num_envs, num_bodies, num_filter_prims, 3)
    # Only populated when filter_prim_paths_expr is set on the sensor.
    force_matrix = wp.to_torch(contact_sensor.data.force_matrix_w)
    # Magnitude per (body, obstacle) pair → (num_envs, num_bodies, num_obstacles)
    force_mag = torch.norm(force_matrix, dim=-1)
    # Collapse body and obstacle dims: any obstacle contact on any body counts
    has_collision = (force_mag > threshold).any(dim=-1).any(dim=-1).float()
    return has_collision


def speed_near_goal_penalty(
    env: ManagerBasedEnv,
    command_name: str,
    distance_threshold: float = 1.0,
    min_speed: float = 0.15,
) -> torch.Tensor:
    """Graduated penalty for excessive speed near the goal.

    Encourages smooth deceleration on approach rather than crashing into the
    goal at full speed, while always allowing a low creep speed for the final
    approach.

    The penalty has two factors that multiply together:
    - **Excess speed**: ``max(0, speed - min_speed)``.  Speed at or below
      ``min_speed`` is never penalized, so the robot can always creep in.
    - **Proximity ramp**: ``max(0, 1 - distance / distance_threshold)``.
      Linearly increases from 0 at ``distance_threshold`` to 1 at distance 0.
      At the boundary there is no penalty; it strengthens smoothly as the
      robot gets closer.

    Args:
        env: The environment instance.
        command_name: Name of the command manager providing goal positions.
        distance_threshold: Distance at which the penalty begins to ramp up.
        min_speed: Speed (m/s) below which no penalty is applied.  Should be
            fast enough for the robot to comfortably reach the goal.

    Returns:
        Speed penalty when near goal. Shape: (num_envs,)
    """
    robot = env.scene["robot"]
    robot_pos = wp.to_torch(robot.data.root_pos_w)[:, :2]
    robot_vel = wp.to_torch(robot.data.root_lin_vel_b)[:, :2]

    command = env.command_manager.get_command(command_name)
    goal_pos = command[:, :2]

    distance = torch.norm(goal_pos - robot_pos, dim=-1)
    speed = torch.norm(robot_vel, dim=-1)

    # Only penalize speed above the minimum creep threshold
    excess_speed = (speed - min_speed).clamp(min=0.0)

    # Linear ramp: 0 at distance_threshold, 1 at distance 0
    proximity_ramp = (1.0 - distance / distance_threshold).clamp(min=0.0)

    return excess_speed * proximity_ramp


def alive_bonus(env: ManagerBasedEnv) -> torch.Tensor:
    """Small positive reward per step for staying alive (not flipped/terminated).

    Note: With continuous multi-goal episodes where only timeout/flip terminate,
    this is a constant that provides no gradient. Consider removing from RewardsCfg.

    Returns:
        Constant 1.0 for all environments. Shape: (num_envs,)
    """
    return torch.ones(env.num_envs, device=env.device)


def collision_sustained_penalty(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Escalating penalty for sustained obstacle contact.

    Returns the total obstacle contact force magnitude, clipped to [0, 1].
    Unlike the binary ``collision_penalty``, this grows with contact intensity,
    penalizing the robot more for pushing hard into an obstacle than for
    a brief bump.

    Args:
        env: The environment instance.
        sensor_cfg: Scene entity config for the contact sensor.
        threshold: Force below which contact is ignored.

    Returns:
        Normalized contact intensity in [0, 1]. Shape: (num_envs,)
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    force_matrix = wp.to_torch(contact_sensor.data.force_matrix_w)
    # Sum force magnitudes across all bodies and obstacles
    force_mag = torch.norm(force_matrix, dim=-1)  # (N, B, M)
    total_force = force_mag.sum(dim=-1).sum(dim=-1)  # (N,)
    # Zero out below threshold, normalize to [0, 1] (cap at 50N)
    total_force = torch.clamp(total_force - threshold, min=0.0) / 50.0
    return torch.clamp(total_force, max=1.0)


# ---------------------------------------------------------------------------
# Scene-geometry collision rewards
# ---------------------------------------------------------------------------
# Intended for Infinigen configs where scene geometry has variable/unknown mesh prims.


def collision_penalty_net(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Binary collision penalty using net contact forces.

    Uses ``net_forces_w`` which reports total contact force on the sensor
    body from ALL contacts.  Since body_link is wheel-suspended (~10 cm
    above ground), any significant force on body_link indicates collision
    with scene geometry (walls, furniture, clutter).

    Args:
        env: The environment instance.
        sensor_cfg: Scene entity config for the contact sensor.
        threshold: Force magnitude threshold (N) for counting a collision.

    Returns:
        Binary collision indicator: 1.0 if net contact force > threshold.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    # net_forces_w shape: (num_envs, num_bodies, 3)
    net_forces = wp.to_torch(contact_sensor.data.net_forces_w)
    # Magnitude per body -> (num_envs, num_bodies)
    force_mag = torch.norm(net_forces, dim=-1)
    # Any body with force above threshold -> (num_envs,)
    has_collision = (force_mag > threshold).any(dim=-1).float()
    return has_collision


def collision_sustained_penalty_net(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Escalating collision penalty using net contact forces.

    Returns normalized total contact force magnitude, clipped to [0, 1].

    Args:
        env: The environment instance.
        sensor_cfg: Scene entity config for the contact sensor.
        threshold: Force below which contact is ignored (N).

    Returns:
        Normalized contact intensity in [0, 1]. Shape: (num_envs,)
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    # net_forces_w shape: (num_envs, num_bodies, 3)
    net_forces = wp.to_torch(contact_sensor.data.net_forces_w)
    # Magnitude per body -> (num_envs, num_bodies)
    force_mag = torch.norm(net_forces, dim=-1)
    # Sum across bodies -> (num_envs,)
    total_force = force_mag.sum(dim=-1)
    # Zero out below threshold, normalize to [0, 1] (cap at 50N)
    total_force = torch.clamp(total_force - threshold, min=0.0) / 50.0
    return torch.clamp(total_force, max=1.0)


def _point_to_oriented_box_distance_xy(
    points_xy: torch.Tensor,
    box_centers_xy: torch.Tensor,
    box_yaw: torch.Tensor,
    box_half_extents_xy: torch.Tensor,
) -> torch.Tensor:
    """Unsigned distance from 2D points to oriented boxes.

    Args:
        points_xy: Point positions. Shape (..., 2)
        box_centers_xy: Box centers. Shape (..., 2)
        box_yaw: Box yaw in radians. Shape (...)
        box_half_extents_xy: Half extents (hx, hy). Shape (..., 2)

    Returns:
        Euclidean distance from each point to the corresponding box boundary.
        Points inside the box return 0. Shape (...)
    """
    rel = points_xy - box_centers_xy
    cos_yaw = torch.cos(box_yaw)
    sin_yaw = torch.sin(box_yaw)

    # Rotate the point into the box local frame via inverse yaw.
    local_x = cos_yaw * rel[..., 0] + sin_yaw * rel[..., 1]
    local_y = -sin_yaw * rel[..., 0] + cos_yaw * rel[..., 1]
    local = torch.stack([local_x, local_y], dim=-1)

    q = torch.abs(local) - box_half_extents_xy
    outside = torch.clamp(q, min=0.0)
    return torch.linalg.norm(outside, dim=-1)


def _sum_exponential_clearance_penalty(
    surface_clearance: torch.Tensor,
    sigma: float,
    distance_threshold: float,
) -> torch.Tensor:
    """Aggregate local obstacle penalties from all objects in personal space."""
    within_threshold = surface_clearance < distance_threshold
    object_penalty = torch.exp(-surface_clearance / sigma)
    object_penalty = torch.where(within_threshold, object_penalty, torch.zeros_like(object_penalty))
    return object_penalty.sum(dim=1)


def procroom_obstacle_proximity_penalty(
    env: ManagerBasedEnv,
    sigma: float = 0.12,
    distance_threshold: float = 0.35,
) -> torch.Tensor:
    """Dense ProcRoom penalty for getting too close to the room's pieces.

    Uses the distance between the robot's footprint disc and the outlines
    that the occupancy grid marks. A piece counts once, at its nearest
    outline: summed over its parts, a table on four legs would cost more than
    a solid box of the same size.

    Every piece inside the robot's personal-space threshold contributes
    ``exp(-d / sigma)`` to the penalty. Pieces beyond
    ``distance_threshold`` contribute zero, so only local clutter is penalized.

    Args:
        env: The environment instance.
        sigma: Exponential falloff distance in meters.
        distance_threshold: Clearance threshold where the penalty becomes zero.

    Returns:
        Aggregated proximity penalty from nearby pieces. Shape: (num_envs,)
    """
    robot = env.scene["robot"]
    robot_xy = wp.to_torch(robot.data.root_pos_w)[:, :2]

    collection = env.scene["room_primitives"]
    poses = outline_poses(wp.to_torch(collection.data.body_link_pose_w))
    object_xy, object_quat = poses[..., :2], poses[..., 3:]

    sizes_xy = OUTLINE_SIZES.to(env.device)
    half_extents_xy = 0.5 * sizes_xy.unsqueeze(0).expand(env.num_envs, -1, -1)

    # ProcRoom objects are yaw-only; extract yaw from (x, y, z, w) — XYZW.
    x = object_quat[..., 0]
    y = object_quat[..., 1]
    z = object_quat[..., 2]
    w = object_quat[..., 3]
    object_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    robot_xy_expanded = robot_xy.unsqueeze(1).expand_as(object_xy)
    point_to_box = _point_to_oriented_box_distance_xy(
        robot_xy_expanded,
        object_xy,
        object_yaw,
        half_extents_xy,
    )
    point_to_disc = torch.linalg.norm(robot_xy_expanded - object_xy, dim=-1) - half_extents_xy[..., 0]
    distance = torch.where(OUTLINE_IS_ROUND.to(env.device), point_to_disc, point_to_box)
    distance[~env._proc_room_active_mask[:, OUTLINE_SLOT.to(env.device)]] = torch.inf
    # Each piece's nearest outline; a piece that does not stand stays infinitely far.
    nearest = distance.new_full((env.num_envs, len(PIECES)), torch.inf)
    nearest.scatter_reduce_(1, OUTLINE_PIECE.to(env.device).expand_as(distance), distance, "amin")
    surface_clearance = torch.clamp(nearest - ROBOT_FRAME_RADIUS, min=0.0)

    return _sum_exponential_clearance_penalty(
        surface_clearance,
        sigma=sigma,
        distance_threshold=distance_threshold,
    )


def _pixel_rays_unit_zdepth(
    height: int,
    width: int,
    tan_half_hfov: float,
    tan_half_vfov: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Pixel-center view rays in the ROS optical frame, scaled to unit z-depth.

    ROS optical convention: x right, y down, z forward — image rows increase
    toward +y, so the bottom row looks maximally downward. Each ray is scaled
    so its optical-axis (z) component is 1; the ray parameter ``t`` of any hit
    point then equals that point's ``distance_to_image_plane``.

    Returns:
        Ray directions, flattened row-major to match the camera output's
        ``reshape(N, -1)`` pixel order. Shape: (height * width, 3).
    """
    rows = torch.arange(height, device=device, dtype=dtype)
    cols = torch.arange(width, device=device, dtype=dtype)
    y_ndc = (2.0 * rows + 1.0 - height) / height  # -1 top edge .. +1 bottom
    x_ndc = (2.0 * cols + 1.0 - width) / width
    yy, xx = torch.meshgrid(y_ndc, x_ndc, indexing="ij")
    rays = torch.stack(
        [xx * tan_half_hfov, yy * tan_half_vfov, torch.ones_like(xx)], dim=-1
    )
    return rays.reshape(-1, 3)


def _rotate_rays_by_quat_xyzw(q: torch.Tensor, rays: torch.Tensor) -> torch.Tensor:
    """Rotate shared rays by per-env quaternions (XYZW — Isaac Lab 3.0).

    Args:
        q: Quaternions, components (x, y, z, w). Shape: (num_envs, 4).
        rays: Direction vectors. Shape: (num_rays, 3).

    Returns:
        Rotated directions. Shape: (num_envs, num_rays, 3).
    """
    qv = q[:, None, :3]
    qw = q[:, None, 3:]
    v = rays[None, :, :]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * t + torch.linalg.cross(qv, t, dim=-1)


def depth_obstacle_proximity_penalty(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    distance_threshold: float = 1.0,
    saturation_depth: float = 0.3,
    epsilon: float = 0.1,
    max_depth: float = 6.0,
    floor_margin: float = 0.07,
) -> torch.Tensor:
    """Dense depth-*sensed* penalty for the nearest non-floor obstacle in view.

    The DEPTH_SUBGOAL counterpart to the geometric
    :func:`procroom_obstacle_proximity_penalty`. The two coexist deliberately
    and measure different things: the geometric term reads ground-truth
    primitive geometry to *shape* behavior; this term reads the depth camera
    the policy actually *sees*, so the policy learns to react to sensed
    obstacles — including late-arriving ones a planner's path drives straight
    through. Ground-truth shaping and the sensed channel, side by side.

    Floor-plane exclusion
    ---------------------
    A forward camera mounted low on the chassis always sees the floor in its
    lower FOV at well under ``distance_threshold``. Left in the minimum, the
    floor both saturates the term into an unavoidable per-step tax (which
    rewards early episode termination over task completion) and min-clips the
    signal so obstacles farther than the floor reading are invisible. Each
    step this term therefore predicts, per pixel, the depth at which that
    pixel's ray meets the floor plane — using the camera's *ground-truth*
    world pose (``sensor.data.pos_w`` / ``quat_w_ros``) and the env-origin
    floor height, so chassis pitch/roll from acceleration is absorbed exactly
    instead of padded into the margin — and excludes pixels reading within
    ``floor_margin`` of (or beyond) that prediction. Reading privileged pose
    is deliberate: rewards are train-time-only shaping, and the policy still
    observes the raw, unmasked depth image. Anything protruding above the
    floor occludes it with a depth deficit of roughly ``d * H / (h - H)``
    (object height H at distance d, camera height h) — about 0.2 m for a
    10 cm object at 0.5 m — so small floor clutter stays visible while a bare
    floor reads as no obstacle. The thin sliver of an object within
    ``floor_margin`` of its floor-contact line is absorbed into the floor;
    detection comes from the object's body above it. Assumes a flat floor at
    the env-origin height (true for the plane and procedural-room scene
    sources this term trains in).

    Penalty on the closest non-floor pixel, of the saturating reciprocal form
    ``1 / (min_depth + epsilon)`` with two clips that make it well-behaved as
    a reward:

    - ``min_depth`` is floored at ``saturation_depth`` so the term saturates
      rather than exploding as the robot approaches contact.
    - the term is offset by its own value at ``distance_threshold`` and clamped
      at zero, so an unobstructed view (nearest non-floor surface at or beyond
      the threshold) accrues exactly zero — only closer clutter is penalized.

    ``inf`` / ``nan`` pixels (nothing in range) become ``max_depth`` before the
    per-env minimum, mirroring the observation's sanitization. The observation's
    near-field fill is intentionally *not* applied: this term wants the true
    nearest sensed distance, floored by ``saturation_depth`` for numerical
    safety rather than by a sensor-emulation constant. Use with a negative
    weight; the coefficient is a training-time tuning artifact.

    Args:
        env: The environment instance.
        sensor_cfg: Scene entity config for the depth camera sensor. Its spawn
            cfg must expose pinhole ``focal_length`` / ``horizontal_aperture``
            (square pixels assumed for the vertical FOV).
        distance_threshold: Nearest-depth (m) at/beyond which the penalty is
            zero — only clutter closer than this contributes.
        saturation_depth: Floor (m) on the nearest depth; the penalty is
            constant at/below it, so near-contact does not blow up the reward.
        epsilon: Small constant (m) guarding the reciprocal.
        max_depth: Value (m) substituted for inf/nan and floor-classified
            pixels, and the clamp ceiling.
        floor_margin: Tolerance (m): pixels reading within this of (or beyond)
            their predicted floor depth count as floor. Covers render
            tolerance only — pose variation is handled by the true pose.

    Returns:
        Non-negative proximity penalty. Shape: (num_envs,)
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    # Camera output is a wp.array (TiledCamera) or a torch.Tensor (Camera);
    # mirror observations._to_torch without importing across the mdp modules.
    raw = sensor.data.output["distance_to_image_plane"]
    depth = raw if isinstance(raw, torch.Tensor) else wp.to_torch(raw)

    # Nothing-in-range pixels read inf/nan; treat them as the far clip so they
    # never dominate the per-env minimum.
    depth = torch.where(
        torch.isinf(depth) | torch.isnan(depth),
        torch.full_like(depth, max_depth),
        depth,
    )
    # The camera renders the deploy resolution; this term is about what the
    # policy senses, so it reduces to the policy grid as the observation does.
    # Guarded here rather than inside the reduction, whose contract is the
    # observation's: this term's geometry is resolution-general and is
    # exercised on grids of any size.
    if depth.shape[1:3] == (PERCEPTION_HEIGHT, PERCEPTION_WIDTH):
        depth = reduce_depth_to_policy_grid(depth)
    depth = torch.clamp(depth, 0.0, max_depth)

    num_envs, height, width = depth.shape[0], depth.shape[1], depth.shape[2]
    depth_flat = depth.reshape(num_envs, -1)

    # --- Per-pixel expected floor depth from the true camera pose ---
    spawn = sensor.cfg.spawn
    tan_half_hfov = spawn.horizontal_aperture / (2.0 * spawn.focal_length)
    tan_half_vfov = tan_half_hfov * height / width  # square pixels

    cache_key = (height, width, round(tan_half_hfov, 9), str(depth.device))
    cache = getattr(env, "_depth_floor_penalty_rays", None)
    if cache is None or cache[0] != cache_key:
        rays = _pixel_rays_unit_zdepth(
            height, width, tan_half_hfov, tan_half_vfov, depth.device, depth.dtype
        )
        env._depth_floor_penalty_rays = (cache_key, rays)
    rays = env._depth_floor_penalty_rays[1]

    ray_z_w = _rotate_rays_by_quat_xyzw(sensor.data.quat_w_ros, rays)[..., 2]
    cam_height = (
        (sensor.data.pos_w[:, 2] - env.scene.env_origins[:, 2])
        .clamp(min=1e-3)
        .unsqueeze(1)
    )
    # Descending rays meet the floor at z-depth h / (-D_z); level or ascending
    # rays never do — no exclusion there, so a wall pixel above the horizon
    # still counts as an obstacle.
    descending = ray_z_w < -1e-6
    expected_floor = torch.where(
        descending,
        cam_height / (-ray_z_w).clamp(min=1e-6),
        torch.full_like(ray_z_w, torch.finfo(depth.dtype).max),
    )
    is_floor = depth_flat >= (expected_floor - floor_margin)
    masked = torch.where(
        is_floor, torch.full_like(depth_flat, max_depth), depth_flat
    )

    # Closest non-floor surface each env sees.
    min_depth = masked.min(dim=1).values

    # Saturating reciprocal, offset so an at-or-beyond-threshold view reads zero.
    floored = torch.clamp(min_depth, min=saturation_depth)
    penalty = 1.0 / (floored + epsilon)
    baseline = 1.0 / (distance_threshold + epsilon)
    return torch.clamp(penalty - baseline, min=0.0)


# ---------------------------------------------------------------------------
# Path-tracking rewards (rolling-subgoal command)
# ---------------------------------------------------------------------------
#
# These read the per-tick tracking state the subgoal command term maintains
# (cross-track / along-track projection onto its planned path), so the
# command term stays the single owner of the path geometry.


def path_along_track_progress(
    env: ManagerBasedEnv,
    command_name: str,
) -> torch.Tensor:
    """Reward arc-length progress along the planned path.

    The command term's cursor is monotonic and rewound when a new path is
    installed, so this signal is non-negative and free of reset/resample
    spikes by construction.

    Args:
        env: The environment instance.
        command_name: Name of the subgoal command term.

    Returns:
        Arc-length advance (meters) this step. Shape: (num_envs,)
    """
    return env.command_manager.get_term(command_name).along_track_progress


def path_cross_track_error(
    env: ManagerBasedEnv,
    command_name: str,
) -> torch.Tensor:
    """Penalize lateral deviation from the planned path.

    Use with a negative weight.

    Args:
        env: The environment instance.
        command_name: Name of the subgoal command term.

    Returns:
        Distance (meters) to the closest path point. Shape: (num_envs,)
    """
    return env.command_manager.get_term(command_name).cross_track_error


def path_complete_reward(
    env: ManagerBasedEnv,
    command_name: str,
) -> torch.Tensor:
    """Sparse bonus for *parking* at the end of the planned path.

    Pays on the same dwell-gated completion flag the ``path_complete``
    termination reads (the subgoal command term's ``path_complete``), so the
    bonus rewards holding still at the goal, not touching it at speed.

    Args:
        env: The environment instance.
        command_name: Name of the subgoal command term.

    Returns:
        Binary reward: 1.0 when the path is complete. Shape: (num_envs,)
    """
    return env.command_manager.get_term(command_name).path_complete.float()


def off_path_divergence_penalty(
    env: ManagerBasedEnv,
    command_name: str,
    max_off_path_m: float = 0.5,
) -> torch.Tensor:
    """One-shot penalty for straying beyond the off-path divergence bound.

    Pairs with the ``off_path_divergence`` termination (same threshold), so
    the episode that ends by leaving the path corridor also pays a penalty.
    Use with a negative weight.

    Args:
        env: The environment instance.
        command_name: Name of the subgoal command term.
        max_off_path_m: Cross-track distance (meters) beyond which the
            penalty fires.

    Returns:
        Binary penalty signal. Shape: (num_envs,)
    """
    term = env.command_manager.get_term(command_name)
    return (term.cross_track_error > max_off_path_m).float()
