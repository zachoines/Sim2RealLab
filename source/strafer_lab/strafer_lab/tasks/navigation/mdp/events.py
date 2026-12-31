"""Custom event functions for Strafer navigation task.

Events are used for:
- Resetting robot state at episode start
- Domain randomization during training
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import math

import torch
import warp as wp

from isaaclab.utils.math import (
    convert_camera_frame_orientation_convention,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from isaaclab.managers import ManagerTermBase

from strafer_shared.constants import MECANUM_ROLLERS_PER_WHEEL, POLICY_PERIOD_S, WHEEL_JOINT_NAMES

from ..d555_cfg import D555_MOUNT_ROT
from .subgoal_drift import SubgoalDriftProcess
from .tf_age import TfAgeProcess
from .sensor_outage import SOURCES as OUTAGE_SOURCES, OutageAware, OutageProcess
from .d555_sensor import D555SensorCfg, D555SensorProcess
from .d555_noise import D555NoiseCfg

# The robot's roller covers: one per roller on each wheel
_ROBOT_COVERS = MECANUM_ROLLERS_PER_WHEEL * len(WHEEL_JOINT_NAMES)

logger = logging.getLogger(__name__)

# XYZW quaternion component indices (Isaac Lab 3.0 convention)
QX, QY, QZ, QW = 0, 1, 2, 3

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import SceneEntityCfg


def reset_robot_state(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_range: dict,
) -> None:
    """Reset robot to random initial pose.
    
    Args:
        env: The environment instance.
        env_ids: Indices of environments to reset.
        pose_range: Dictionary with keys 'x', 'y', 'yaw' specifying
                   (min, max) ranges for each component.
    """
    robot = env.scene["robot"]
    num_resets = len(env_ids)
    device = env.device
    
    # Sample random positions
    x_range = pose_range.get("x", (0.0, 0.0))
    y_range = pose_range.get("y", (0.0, 0.0))
    yaw_range = pose_range.get("yaw", (0.0, 0.0))
    
    x = torch.rand(num_resets, device=device) * (x_range[1] - x_range[0]) + x_range[0]
    y = torch.rand(num_resets, device=device) * (y_range[1] - y_range[0]) + y_range[0]
    z = torch.full((num_resets,), 0.1, device=device)  # Fixed height above ground
    
    yaw = torch.rand(num_resets, device=device) * (yaw_range[1] - yaw_range[0]) + yaw_range[0]
    
    # Convert yaw to quaternion (x, y, z, w) — XYZW (Isaac Lab 3.0)
    quat = torch.zeros(num_resets, 4, device=device)
    quat[:, QZ] = torch.sin(yaw / 2)  # z
    quat[:, QW] = torch.cos(yaw / 2)  # w

    # Set robot state (positions are relative to each env's origin)
    root_pose = wp.to_torch(robot.data.default_root_pose)[env_ids].clone()
    env_origins = env.scene.env_origins[env_ids]
    root_pose[:, 0] = env_origins[:, 0] + x  # pos_x
    root_pose[:, 1] = env_origins[:, 1] + y  # pos_y
    root_pose[:, 2] = env_origins[:, 2] + z  # pos_z
    root_pose[:, 3:7] = quat  # orientation

    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(num_resets, 6, device=device), env_ids=env_ids
    )

    # Zero joint state to prevent stale wheel velocities from flipping the robot
    joint_pos = wp.to_torch(robot.data.default_joint_pos)[env_ids].clone()
    joint_vel = torch.zeros_like(wp.to_torch(robot.data.default_joint_vel)[env_ids])
    robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)


# Cache for spawn points tensor (loaded once, reused across resets)
_spawn_points_cache: dict[str, torch.Tensor] = {}


def reset_robot_state_on_floor(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    spawn_points_xy: list[list[float]],
    yaw_range: tuple[float, float] = (-3.14159, 3.14159),
    spawn_z: float = 0.1,
) -> None:
    """Reset robot to a random interior floor position.

    Samples from precomputed interior spawn points (from scenes_metadata.json)
    generated via area-weighted barycentric sampling of floor mesh triangles.
    Points are uniformly distributed across all walkable floor surfaces,
    including multi-room scenes with multiple floor meshes.

    Args:
        env: The environment instance.
        env_ids: Indices of environments to reset.
        spawn_points_xy: List of [x, y] interior floor positions (env-local frame).
        yaw_range: (min, max) yaw range in radians.
        spawn_z: Height above the env origin at which the robot root is
            placed. Defaults to 0.1 m, which assumes the floor surface is
            at world Z≈0. For Infinigen scenes where the floor sits
            several cm above world origin, pass floor_top_z + wheel
            clearance (typically floor_top_z + 0.1) so the robot spawns
            above the floor instead of inside it.
    """
    robot = env.scene["robot"]
    num_resets = len(env_ids)
    device = env.device

    # Fallback: scenes that have not been through extract_scene_metadata yet
    # (smoke tests, fresh Infinigen output before metadata extraction, sim-
    # in-the-loop bridge mode) arrive here with an empty list. Treat that as
    # "spawn at the env origin" so the env still resets cleanly instead of
    # tripping torch.randint's from<to assertion.
    if not spawn_points_xy:
        spawn_points_xy = [[0.0, 0.0]]

    # Lazy-build and cache the points tensor
    cache_key = str(id(spawn_points_xy))
    if cache_key not in _spawn_points_cache or _spawn_points_cache[cache_key].device != device:
        _spawn_points_cache[cache_key] = torch.tensor(spawn_points_xy, device=device, dtype=torch.float32)
    pts = _spawn_points_cache[cache_key]

    # Sample random point indices
    indices = torch.randint(0, len(pts), (num_resets,), device=device)
    xy = pts[indices]  # (num_resets, 2)

    z = torch.full((num_resets,), spawn_z, device=device)
    yaw = torch.rand(num_resets, device=device) * (yaw_range[1] - yaw_range[0]) + yaw_range[0]

    # Convert yaw to quaternion (x, y, z, w) — XYZW (Isaac Lab 3.0)
    quat = torch.zeros(num_resets, 4, device=device)
    quat[:, QZ] = torch.sin(yaw / 2)
    quat[:, QW] = torch.cos(yaw / 2)

    root_pose = wp.to_torch(robot.data.default_root_pose)[env_ids].clone()
    env_origins = env.scene.env_origins[env_ids]
    root_pose[:, 0] = env_origins[:, 0] + xy[:, 0]
    root_pose[:, 1] = env_origins[:, 1] + xy[:, 1]
    root_pose[:, 2] = env_origins[:, 2] + z
    root_pose[:, 3:7] = quat

    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(num_resets, 6, device=device), env_ids=env_ids
    )

    # Zero joint state to prevent stale wheel velocities from flipping the robot
    joint_pos = wp.to_torch(robot.data.default_joint_pos)[env_ids].clone()
    joint_vel = torch.zeros_like(wp.to_torch(robot.data.default_joint_vel)[env_ids])
    robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)


GRIP_CHASSIS_MODES = ("same", "fixed", "band")


class randomize_wheel_grip(ManagerTermBase):
    """Randomize the wheel-floor grip on the roller covers, from an effective-grip band.

    One draw per reset env sets the effective static grip between the roller covers and the floor, mu_eff, uniform in
    ``grip_range``. Under PhysX's default ``average`` combine the contact's static friction is the mean of the two
    materials', so the covers take 2 mu_eff - ``floor_friction`` (the floor's own static friction) and their dynamic
    friction ``dynamic_ratio`` times that; restitution is left as it is. The roller covers are the only floor contact
    on a level floor.

    The chassis's shapes set its friction against walls and furniture:
    - ``chassis_mode="same"``: every robot shape takes the covers' value, one write per env;
    - ``"fixed"``: the chassis shapes take ``chassis_friction``;
    - ``"band"``: they take their own draw in ``chassis_friction_range``, after the covers' draw.
    Outside "same" the covers are the shapes of the links whose name holds ``cover_pattern``, resolved at the first
    call from the view's per-link shape counts and required to number ``expected_covers``.

    The average combine can represent mu_eff only from ``floor_friction / 2`` up (a cover coefficient below 0 is not
    valid), so a band reaching lower fails when the term is built; another combine mode on the covers' material, or a
    floor value set per scene, is then the fallback. A band at a point draws nothing.
    """

    def __init__(self, cfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self._floor = float(p.get("floor_friction", 0.5))
        lo, hi = sorted(float(x) for x in p["grip_range"])
        if lo < self._floor / 2.0:
            raise ValueError(
                f"grip_range {p['grip_range']} reaches below floor_friction / 2 = {self._floor / 2.0}, which PhysX's "
                "average combine cannot represent against this floor; use another combine mode on the roller covers' "
                "material ('min' or 'multiply'), or a floor value set per scene")
        # The covers' static band, rounded to 12 places so 2 mu - floor gives the band's decimal ends exactly
        # (2 × 0.55 − 0.5 is 0.6000000000000001 unrounded)
        self._cover_range = (round(2.0 * lo - self._floor, 12), round(2.0 * hi - self._floor, 12))
        self._ratio = float(p.get("dynamic_ratio", 0.9))
        self._mode = p.get("chassis_mode", "same")
        if self._mode not in GRIP_CHASSIS_MODES:
            raise ValueError(f"chassis_mode {self._mode!r} is not one of {GRIP_CHASSIS_MODES}")
        self._chassis_friction = float(p.get("chassis_friction", 0.5))
        self._chassis_range = p.get("chassis_friction_range")
        if self._mode == "band" and self._chassis_range is None:
            raise ValueError("chassis_mode 'band' needs chassis_friction_range")
        self._cover_pattern = p.get("cover_pattern", "roller_cover")
        self._expected_covers = int(p.get("expected_covers", _ROBOT_COVERS))
        self._cover_rows = None

    def _resolve_covers(self, robot, num_shapes: int, device) -> torch.Tensor:
        """The covers' rows in the material table: the shapes of the links whose name holds the pattern, the per-link
        shape counts read as Isaac Lab's material term reads them."""
        view = robot.root_view
        counts = [robot._physics_sim_view.create_rigid_body_view(path).max_shapes for path in view.link_paths[0]]
        if sum(counts) != num_shapes:
            raise RuntimeError(f"the links hold {sum(counts)} shapes, the material table {num_shapes}")
        rows, start = [], 0
        for path, count in zip(view.link_paths[0], counts):
            if self._cover_pattern in path.rsplit("/", 1)[-1]:
                rows.extend(range(start, start + count))
            start += count
        if len(rows) != self._expected_covers:
            raise RuntimeError(f"{len(rows)} roller-cover shapes resolved, {self._expected_covers} expected")
        return torch.tensor(rows, dtype=torch.long, device=device)

    @staticmethod
    def _draw(n: int, band, device) -> torch.Tensor | float:
        lo, hi = band
        if lo == hi:
            return lo
        return torch.rand(n, device=device) * (hi - lo) + lo

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor, grip_range, floor_friction: float = 0.5,
                 dynamic_ratio: float = 0.9, chassis_mode: str = "same", chassis_friction: float = 0.5,
                 chassis_friction_range=None, cover_pattern: str = "roller_cover",
                 expected_covers: int = _ROBOT_COVERS) -> None:
        if len(env_ids) == 0:
            return
        robot = env.scene["robot"]
        materials = robot.root_view.get_material_properties()
        # materials may be a warp array — convert to torch for slicing
        if not isinstance(materials, torch.Tensor):
            materials = wp.to_torch(materials)
        device = materials.device
        ids = env_ids.to(device)
        num_shapes = materials.shape[1]
        n = len(env_ids)
        cover = self._draw(n, self._cover_range, device)
        cover = cover if isinstance(cover, torch.Tensor) else torch.full((n,), cover, device=device)
        if self._mode == "same":
            static = cover.unsqueeze(1).expand(-1, num_shapes)
            materials[ids, :, 0] = static
            materials[ids, :, 1] = static * self._ratio
        else:
            if self._cover_rows is None:
                self._cover_rows = self._resolve_covers(robot, num_shapes, device)
            if self._mode == "fixed":
                chassis = torch.full((n,), self._chassis_friction, device=device)
            else:
                chassis = self._draw(n, self._chassis_range, device)
                chassis = chassis if isinstance(chassis, torch.Tensor) else torch.full((n,), chassis, device=device)
            is_cover = torch.zeros(num_shapes, dtype=torch.bool, device=device)
            is_cover[self._cover_rows] = True
            static = torch.where(is_cover.unsqueeze(0), cover.unsqueeze(1), chassis.unsqueeze(1))
            materials[ids, :, 0] = static
            materials[ids, :, 1] = static * self._ratio
        # Index tensor must be on CPU (device -1)
        robot.root_view.set_material_properties(wp.from_torch(materials), wp.from_torch(env_ids.cpu().int()))


def randomize_obstacles(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    obstacle_names: list[str],
    position_range: dict,
    min_robot_dist: float = 0.6,
) -> None:
    """Randomize obstacle positions at episode reset.

    Places obstacles at random positions within the specified range, ensuring
    they don't overlap the robot spawn area.

    Args:
        env: The environment instance.
        env_ids: Indices of environments to reset.
        obstacle_names: Scene entity names for each obstacle.
        position_range: Dict with 'x' and 'y' as (min, max) tuples.
        min_robot_dist: Minimum distance from origin (robot spawn area).
    """
    num_resets = len(env_ids)
    if num_resets == 0:
        return

    device = env.device
    x_range = position_range.get("x", (-4.0, 4.0))
    y_range = position_range.get("y", (-4.0, 4.0))
    z_height = 0.15  # half-height of 0.3m box

    for obs_name in obstacle_names:
        try:
            obstacle = env.scene[obs_name]
        except KeyError:
            continue

        # Sample positions with rejection for robot proximity
        accepted = torch.zeros(num_resets, dtype=torch.bool, device=device)
        ox = torch.zeros(num_resets, device=device)
        oy = torch.zeros(num_resets, device=device)

        for _ in range(20):
            remaining = ~accepted
            n = remaining.sum().item()
            if n == 0:
                break
            cx = torch.rand(n, device=device) * (x_range[1] - x_range[0]) + x_range[0]
            cy = torch.rand(n, device=device) * (y_range[1] - y_range[0]) + y_range[0]
            dist_from_origin = torch.sqrt(cx ** 2 + cy ** 2)
            far_enough = dist_from_origin >= min_robot_dist

            idx = torch.where(remaining)[0]
            newly_accepted = idx[far_enough]
            ox[newly_accepted] = cx[far_enough]
            oy[newly_accepted] = cy[far_enough]
            accepted[newly_accepted] = True

        # Fallback: place remaining at min_robot_dist in random direction
        remaining = ~accepted
        if remaining.any():
            n = remaining.sum().item()
            angle = torch.rand(n, device=device) * (2.0 * math.pi)
            ox[remaining] = min_robot_dist * torch.cos(angle)
            oy[remaining] = min_robot_dist * torch.sin(angle)

        # Build root pose (positions are relative to each env's origin)
        root_pose = wp.to_torch(obstacle.data.default_root_pose)[env_ids].clone()
        env_origins = env.scene.env_origins[env_ids]
        root_pose[:, 0] = env_origins[:, 0] + ox
        root_pose[:, 1] = env_origins[:, 1] + oy
        root_pose[:, 2] = env_origins[:, 2] + z_height
        root_pose[:, 3:6] = 0.0  # x, y, z
        root_pose[:, 6] = 1.0    # w (identity quaternion, XYZW)

        obstacle.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        obstacle.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(len(env_ids), 6, device=device), env_ids=env_ids
        )


def randomize_mass(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    mass_range: tuple[float, float],
) -> None:
    """Randomize robot base mass for domain randomization.

    A design spread on the robot's mass; not measured. One factor per reset env
    scales every body's mass and its inertia tensor together (a uniform-density
    body's inertia scales with its mass), from the masses and inertias the first
    call reads, so a payload added at startup is in both.

    Args:
        env: The environment instance.
        env_ids: Indices of environments to randomize.
        mass_range: (min_scale, max_scale) multiplier for default mass.
    """
    if len(env_ids) == 0:
        return

    robot = env.scene["robot"]
    device = env.device
    num_resets = len(env_ids)

    # Get current body masses from simulation
    body_masses = robot.root_view.get_masses()
    if not isinstance(body_masses, torch.Tensor):
        body_masses = wp.to_torch(body_masses)
    body_device = body_masses.device
    env_ids_dev = env_ids.to(body_device)

    # Initialize default masses on first call
    if not hasattr(env, "_default_body_masses"):
        env._default_body_masses = body_masses.clone()

    # Sample random scale per environment
    scales = (
        torch.rand(num_resets, device=body_device)
        * (mass_range[1] - mass_range[0])
        + mass_range[0]
    )

    # Apply scale to all bodies in the reset environments
    num_bodies = body_masses.shape[1]
    scales_expanded = scales.unsqueeze(1).expand(-1, num_bodies)
    body_masses[env_ids_dev] = env._default_body_masses[env_ids_dev] * scales_expanded

    masses_wp = wp.from_torch(body_masses)
    env_ids_cpu = env_ids_dev.cpu().int()
    robot.root_view.set_masses(masses_wp, wp.from_torch(env_ids_cpu))

    # The inertia tensors scale with the same factor
    inertias = robot.root_view.get_inertias()
    if not isinstance(inertias, torch.Tensor):
        inertias = wp.to_torch(inertias)
    inertias_dev = env_ids.to(inertias.device)
    if not hasattr(env, "_default_body_inertias"):
        env._default_body_inertias = inertias.clone()
    inertias[inertias_dev] = env._default_body_inertias[inertias_dev] * scales.to(inertias.device)[:, None, None]
    robot.root_view.set_inertias(wp.from_torch(inertias), wp.from_torch(env_ids_cpu))


def randomize_subgoal_drift(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    position_rms_m: float,
    heading_sigma_deg: float,
    gain_range: tuple[float, float],
    tau_s: float,
    jump_rate_hz: float = 0.0,
    jump_position_range_m: tuple[float, float] = (0.0, 0.0),
    jump_heading_range_deg: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Re-anchor the referent-frame drift and redraw its per-env magnitude.

    The process is created on the first call, when the env's control period is
    known, and lives on the env because the three goal-shaped observation terms
    all read the same realization: the drift is one moving frame, not three
    independent corruptions.

    Args:
        env: The environment instance.
        env_ids: Indices of environments to re-anchor.
        position_rms_m: RMS displacement of the 2-D offset at gain 1, in metres.
        heading_sigma_deg: Stationary heading sigma at gain 1, in degrees.
        gain_range: Per-env multiplier band on the wander's two magnitudes.
        tau_s: Correlation time of the wander, in seconds.
        jump_rate_hz: Poisson rate of loop-closure snaps.
        jump_position_range_m: Snap displacement band, in metres.
        jump_heading_range_deg: Snap heading band, in degrees.
    """
    process = getattr(env, "_subgoal_drift", None)
    if process is None:
        process = SubgoalDriftProcess(
            env.num_envs,
            env.device,
            step_dt=env.step_dt,
            position_rms_m=position_rms_m,
            heading_sigma_deg=heading_sigma_deg,
            gain_range=gain_range,
            tau_s=tau_s,
            jump_rate_hz=jump_rate_hz,
            jump_position_range_m=jump_position_range_m,
            jump_heading_range_deg=jump_heading_range_deg,
        )
        env._subgoal_drift = process
    process.reset(env_ids)



def randomize_tf_age(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    age_steps_range: tuple[int, int],
    interval_steps: int,
) -> None:
    """Forget the reset envs' base-pose history and redraw the age of the pose the goal is projected with.

    The process is created on the first call and lives on the env, as the referent's drift does, so the goal-shaped
    observation terms read one aged pose. Its draws come after the other reset events' draws (the term sits after the
    drift's).

    Args:
        env: The environment instance.
        env_ids: Indices of environments to reset.
        age_steps_range: Per-env age band [min, max] in control steps.
        interval_steps: Control steps between redraws of every env's age.
    """
    process = getattr(env, "_tf_age", None)
    if process is None:
        process = TfAgeProcess(env.num_envs, env.device, age_steps_range, interval_steps)
        env._tf_age = process
    process.reset(env_ids)



def randomize_sensor_outages(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    start_rate_hz: dict,
    usb_stall_rate_hz: float,
    length_s_range: tuple[float, float],
    timeout_s: dict,
    watched_sources: tuple[str, ...] = OUTAGE_SOURCES,
) -> None:
    """End the reset envs' sensor outages and their stale-source stop.

    The process is made on the first call and lives on the env, which owns it. On that call the env's outage-aware
    noise models are bound to it (each repeats its source while stale; the held ``last_action`` reads the stop), so
    no other env's process can reach them. The action term steps the process once per control step.

    Args:
        env: The environment instance.
        env_ids: Indices of environments to reset.
        start_rate_hz: Outage start rate per source ("imu", "driver", "depth"), in Hz.
        usb_stall_rate_hz: Rate of a shared stall of the IMU and the depth, in Hz.
        length_s_range: Outage length band [min, max], in seconds.
        timeout_s: The node's staleness timeout per source, in seconds.
        watched_sources: The sources the composition's node stops on (one without the policy camera does not watch the
            depth).
    """
    process = getattr(env, "_sensor_outages", None)
    if process is None:
        process = OutageProcess(env.num_envs, env.device, env.step_dt, start_rate_hz, usb_stall_rate_hz,
                                length_s_range, timeout_s, watched_sources)
        env._sensor_outages = process
        # Isaac Lab keeps every noise model the observation manager built in this list
        for model in env.observation_manager._group_obs_class_instances:
            if isinstance(model, OutageAware):
                model.bind_outage(process)
    process.reset(env_ids)



def randomize_d555_sensor(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    fb_px_m: float,
    fb_scale_range: tuple[float, float],
    margin_px: float,
    core_px: float,
    min_depth_m: float,
    occlusion_tol_px: float,
    invalid_depth_m: float,
    max_return_m: float,
    noise: dict | None = None,
    band: dict | None = None,
) -> None:
    """Redraw the reset envs' stereo-validity state: the ``f·B`` scale, the band jitter's draws and the sensor
    noise's per-env state where they are on.

    The process is created on the first call and lives on the env, where the perceived depth term reads it
    (``mdp.d555_sensor``). Its draws come from its own generator, seeded from the env's seed, so no other term's
    stream moves.

    Args:
        env: The environment instance.
        env_ids: Indices of environments to reset.
        fb_px_m: Focal length at the render resolution (px) times the stereo baseline (m).
        fb_scale_range: Per-env scale band on ``fb_px_m``.
        margin_px: Width of the left band beyond the disparity, in px.
        core_px: A fixed width the left band never falls below, in px.
        min_depth_m: Depth below which the sensor returns none, in m.
        occlusion_tol_px: Right-image overlap beyond which a pixel is occluded, in px.
        invalid_depth_m: Depth written at an invalid pixel.
        max_return_m: Depth beyond which nothing returns.
        noise: The sensor noise's per-env spread (``D555NoiseCfg`` fields over its fitted centres), or None for none.
        band: The band jitter's ranges as ``D555SensorCfg``'s ``band_*`` fields (its defaults where absent), or None
            for none.
    """
    process = getattr(env, "_d555_sensor", None)
    if process is None:
        band_fields = {k: tuple(v) if isinstance(v, list) else v for k, v in (band or {}).items()}
        cfg = D555SensorCfg(fb_px_m=fb_px_m, fb_scale_range=tuple(fb_scale_range), margin_px=margin_px,
                            core_px=core_px, min_depth_m=min_depth_m, occlusion_tol_px=occlusion_tol_px,
                            invalid_depth_m=invalid_depth_m, max_return_m=max_return_m, **band_fields)
        seed = getattr(getattr(env, "cfg", None), "seed", None)
        noise_cfg = None if noise is None else D555NoiseCfg(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in noise.items()})
        process = D555SensorProcess(env.num_envs, env.device, cfg, seed=0 if seed is None else int(seed),
                                    noise=noise_cfg, step_dt=getattr(env, "step_dt", POLICY_PERIOD_S))
        env._d555_sensor = process
    process.reset(env_ids)


def randomize_motor_strength(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    strength_range: tuple[float, float],
) -> None:
    """Randomize per-wheel motor strength for domain randomization.

    Scales the joint effort limit for each wheel independently, simulating
    motor-to-motor variation, a design spread (the controllers run from a regulated 12 V supply). The scale is
    sampled independently per wheel so one motor can be weaker than others.

    Args:
        env: The environment instance.
        env_ids: Indices of environments to randomize.
        strength_range: (min_scale, max_scale) multiplier for default effort limits.
            Example: (0.85, 1.15) = ±15% variation.
    """
    if len(env_ids) == 0:
        return

    robot = env.scene["robot"]

    # Get current effort limits from PhysX view
    # Shape: (num_envs, num_joints)
    effort_limits = robot.root_view.get_dof_max_forces()
    if not isinstance(effort_limits, torch.Tensor):
        effort_limits = wp.to_torch(effort_limits)
    effort_device = effort_limits.device
    env_ids_dev = env_ids.to(effort_device)

    # Store defaults on first call
    if not hasattr(env, "_default_effort_limits"):
        env._default_effort_limits = effort_limits.clone()

    num_resets = len(env_ids)
    num_joints = effort_limits.shape[1]

    # Sample independent scale per joint per environment
    scales = (
        torch.rand(num_resets, num_joints, device=effort_device)
        * (strength_range[1] - strength_range[0])
        + strength_range[0]
    )

    effort_limits[env_ids_dev] = env._default_effort_limits[env_ids_dev] * scales

    effort_wp = wp.from_torch(effort_limits)
    env_ids_cpu = env_ids_dev.cpu().int()
    robot.root_view.set_dof_max_forces(effort_wp, wp.from_torch(env_ids_cpu))


def randomize_d555_mount_offset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    max_angle_deg: float = 2.0,
    max_translation_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    """Randomize D555 camera/IMU mounting orientation offset, and optionally its position.

    The Intel RealSense D555 is bolted to a bracket on the chassis. Small
    mounting imprecision means the sensor frame differs slightly from the
    measured mount (``D555_MOUNT_ROT``). The IMU and the cameras share one
    housing, so one random rotation is drawn for it, about the housing's own
    axes; the perception camera does not take it.

    This event samples a small random rotation (roll, pitch, yaw each
    within ±max_angle_deg) per environment and stores it as a quaternion
    on ``env._d555_mount_quat``. IMU observation functions apply this
    rotation to sensor readings; :func:`jitter_d555_camera_prim_pose`
    applies the same realization to the rendered camera prim on the
    variants that carry it, so both sensors share one misalignment.

    With a nonzero ``max_translation_m`` it also draws, after the angles, a
    per-env translation of the housing in the body frame, uniform within
    ±max_translation_m per axis, stored on ``env._d555_mount_translation``;
    the IMU's sensor point moves by it here, and the camera prim on the
    variants that carry it. At (0, 0, 0) nothing is drawn, stored or moved.

    Args:
        env: The environment instance.
        env_ids: Indices of environments to randomize.
        max_angle_deg: Maximum offset per axis in degrees.
        max_translation_m: Maximum translation per body axis (x, y, z) in metres.
    """
    if len(env_ids) == 0:
        return

    device = env.device
    num_resets = len(env_ids)
    max_rad = math.radians(max_angle_deg)

    # Initialize storage on first call (identity = no offset)
    if not hasattr(env, "_d555_mount_quat"):
        env._d555_mount_quat = torch.zeros(env.num_envs, 4, device=device)
        env._d555_mount_quat[:, QW] = 1.0  # w = 1 (identity)

    # Sample small random Euler angles in [-max_rad, max_rad]
    roll = (torch.rand(num_resets, device=device) * 2.0 - 1.0) * max_rad
    pitch = (torch.rand(num_resets, device=device) * 2.0 - 1.0) * max_rad
    yaw = (torch.rand(num_resets, device=device) * 2.0 - 1.0) * max_rad

    mount_quat = quat_from_euler_xyz(roll, pitch, yaw)
    env._d555_mount_quat[env_ids] = mount_quat

    # The housing's translation, drawn after the angles, only where a band is set
    if any(m > 0.0 for m in max_translation_m):
        if not hasattr(env, "_d555_mount_translation"):
            env._d555_mount_translation = torch.zeros(env.num_envs, 3, device=device)
        span = torch.tensor(max_translation_m, dtype=torch.float32, device=device)
        translation = (torch.rand(num_resets, 3, device=device) * 2.0 - 1.0) * span
        env._d555_mount_translation[env_ids] = translation
        # An accelerometer feels a turn by the place it sits at, so the sensor itself moves: its reading stays the mean
        # over the control step, where the body's angular acceleration would give the last physics step's alone.
        imu = env.scene.sensors["d555_imu"]
        wp.to_torch(imu._offset_pos_b)[env_ids] = translation.new_tensor(imu.cfg.offset.pos) + translation


def d555_camera_mount_local_quat(
    mount_quat: torch.Tensor, nominal_quat: torch.Tensor
) -> torch.Tensor:
    """Camera-prim local orientation under a sampled mount misalignment.

    ``randomize_d555_mount_offset`` stores the rotation that takes a vector in
    the measured mount's axes to its components in the misaligned sensor frame,
    so the housing's own rotation — what the prim's frame orientation needs —
    is its inverse, about those axes and not the body's.

    Args:
        mount_quat: (N, 4) sampled mount offset, XYZW.
        nominal_quat: (N, 4) or (1, 4) camera-prim local orientation at the
            measured mount, in the prim's own convention, XYZW.

    Returns:
        (N, 4) local orientation to author on the camera prim, XYZW.
    """
    measured = mount_quat.new_tensor(D555_MOUNT_ROT).expand_as(mount_quat)
    housing = quat_mul(measured, quat_inv(mount_quat))
    return quat_mul(housing, quat_mul(quat_inv(measured), nominal_quat.expand_as(mount_quat)))


# Only there to make each camera write a new value. A reset has to write every camera, or the pictures of the robots
# that drive on go stale, and USD ignores a write of the value it already holds. So each camera stands this many radians
# to one side of its sampled angle, and changes sides at every write; nothing adds up. It models nothing of the real
# camera: it is far under the mount band and one depth cell, and far over what float32 resolves in a quaternion.
_D555_CAMERA_SWAY_RAD = 5.0e-5


def jitter_d555_camera_prim_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    sensor_name: str = "d555_camera",
) -> None:
    """Point each environment's camera through its sampled D555 mount offset, at each reset.

    Consumes the realization ``randomize_d555_mount_offset`` left on
    ``env._d555_mount_quat`` instead of drawing its own, so the IMU observation
    and the rendered image carry the same per-episode misalignment and the
    band cannot drift between them. Where the offset also drew a translation
    (``env._d555_mount_translation``), the prim's local position moves by it
    from the camera's nominal offset; otherwise only the orientation is written.

    The prim's local transform is relative to the chassis body, so it holds
    as the robot moves. No-op where the mount offset was never sampled or the
    scene carries no such camera, so the term is safe on any variant that
    shares these event classes.

    Args:
        env: The environment instance.
        env_ids: Indices of the environments being reset. The cameras of all
            environments are written, unless this is empty.
        sensor_name: Scene sensor name of the camera to point.
    """
    if len(env_ids) == 0:
        return
    mount_quat = getattr(env, "_d555_mount_quat", None)
    camera = env.scene.sensors.get(sensor_name)
    if mount_quat is None or camera is None:
        return

    offset = camera.cfg.offset
    nominal = torch.tensor(
        offset.rot, dtype=mount_quat.dtype, device=mount_quat.device
    ).unsqueeze(0)
    # The prim carries the OpenGL (USD camera) orientation whatever convention
    # the offset was authored in.
    nominal = convert_camera_frame_orientation_convention(
        nominal, origin=offset.convention, target="opengl"
    )
    # A USD write to some of the cameras leaves the others, in that step's
    # picture, where they were in the last step without one: the robots that
    # drive on would see an old view. So the cameras of all environments are
    # written, and the change of side makes each value new to USD.
    camera._mount_sway_rad = -getattr(camera, "_mount_sway_rad", _D555_CAMERA_SWAY_RAD)
    sway = quat_from_euler_xyz(*mount_quat.new_tensor([[0.0], [0.0], [camera._mount_sway_rad]]))
    local_quat = d555_camera_mount_local_quat(mount_quat, quat_mul(sway, nominal))

    # The sensor exposes only world-pose setters, and a world write would need
    # the parent body's pose and be recomposed from the local transform on the
    # next hierarchy update anyway. The view's local-pose write is the mount
    # offset itself, and its order is environment order.
    translation = getattr(env, "_d555_mount_translation", None)
    translations = None
    if translation is not None:
        nominal_pos = torch.tensor(offset.pos, dtype=translation.dtype, device=translation.device).unsqueeze(0)
        translations = wp.from_torch((nominal_pos + translation).contiguous())
    camera._view.set_local_poses(
        translations=translations,
        orientations=wp.from_torch(local_quat.contiguous()),
    )


def reset_robot_proc_room(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    yaw_range: tuple[float, float] = (-3.14159, 3.14159),
) -> None:
    """Reset robot to a random reachable position in a procedural room.

    Args:
        env: The environment instance.
        env_ids: Indices of environments to reset.
        yaw_range: (min, max) yaw range in radians.
    """
    robot = env.scene["robot"]
    num_resets = len(env_ids)
    device = env.device

    # The robot starts at any yaw, so its own pool keeps more than the planner's clearance.
    spawn_pts = env._proc_room_robot_spawn_pts[env_ids]       # (B, K, 2)
    spawn_count = env._proc_room_robot_spawn_count[env_ids]    # (B,)

    # Sample random index per env (bounded by actual count)
    indices = (torch.rand(num_resets, device=device) * spawn_count).long()
    indices = indices.clamp(max=spawn_pts.shape[1] - 1)

    # Gather selected XY positions
    xy = spawn_pts[torch.arange(num_resets, device=device), indices]  # (B, 2)

    z = torch.full((num_resets,), 0.1, device=device)
    yaw = torch.rand(num_resets, device=device) * (yaw_range[1] - yaw_range[0]) + yaw_range[0]

    # Convert yaw to quaternion (x, y, z, w) — XYZW (Isaac Lab 3.0)
    quat = torch.zeros(num_resets, 4, device=device)
    quat[:, QZ] = torch.sin(yaw / 2)
    quat[:, QW] = torch.cos(yaw / 2)

    root_pose = wp.to_torch(robot.data.default_root_pose)[env_ids].clone()
    env_origins = env.scene.env_origins[env_ids]
    root_pose[:, 0] = env_origins[:, 0] + xy[:, 0]
    root_pose[:, 1] = env_origins[:, 1] + xy[:, 1]
    root_pose[:, 2] = env_origins[:, 2] + z
    root_pose[:, 3:7] = quat

    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(num_resets, 6, device=device), env_ids=env_ids
    )

    # Zero joint positions and velocities — without this, wheels carry
    # angular velocity from the previous episode.  The mismatch between
    # zero body velocity and spinning wheels causes PhysX to resolve an
    # impulse that can flip the robot, especially at high env counts where
    # the GPU solver has less budget per constraint.
    joint_pos = wp.to_torch(robot.data.default_joint_pos)[env_ids].clone()
    joint_vel = torch.zeros_like(wp.to_torch(robot.data.default_joint_vel)[env_ids])
    robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)


def randomize_proc_room_difficulty(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    min_level: int,
    max_level: int,
) -> None:
    """Sample uniform random room difficulty per env on episode reset.

    Sets ``env._proc_room_difficulty`` which is read by ``generate_proc_room``
    to control how much furniture and clutter it places.

    Args:
        env: The environment instance.
        env_ids: Indices of environments being reset.
        min_level: Minimum difficulty level (inclusive).
        max_level: Maximum difficulty level (inclusive).
    """
    if not hasattr(env, "_proc_room_difficulty"):
        env._proc_room_difficulty = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
    env._proc_room_difficulty[env_ids] = torch.randint(
        min_level, max_level + 1, (len(env_ids),), device=env.device
    )


def stamp_d555_perception_opencv_pinhole(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    camera_attr: str = "d555_camera_perception",
    width: int | None = None,
    height: int | None = None,
    focal_length_mm: float | None = None,
    horizontal_aperture_mm: float | None = None,
) -> None:
    """Stamp the ``opencvPinhole`` lens-distortion attributes on the perception camera prim.

    Without this, ``isaacsim.ros2.bridge``'s ``read_camera_info`` falls into
    its deprecated ``physicalDistortionModel`` branch and emits two warning
    lines per camera at startup. Setting ``omni:lensdistortion:model`` plus
    the ``opencvPinhole`` parameters directly steers it onto the supported
    code path. The resulting ``CameraInfo`` is identical to what the
    fallback produces today (plumb_bob with zeroed ``d``); the goal is to
    remove the deprecation, not to model real lens distortion.

    Authors the attributes as *custom* attributes rather than going through
    ``prim.ApplyAPI("OmniLensDistortionOpenCvPinholeAPI")``. The schema
    plugin (``omni.usd.schema.omni_lens_distortion``) is registered as a
    Kit extension but the Tf-type registration that ``ApplyAPI`` needs
    isn't available at this point in startup — and the bridge's
    ``read_camera_info`` only inspects attribute *values* via
    ``GetAttribute(name).Get()``, so authoring the same values as custom
    attributes is functionally equivalent.

    No-op if the env's scene does not include the perception camera (the
    NoCam and depth-only Infinigen variants reuse the same EventsCfg).

    Args:
        env: The environment instance.
        env_ids: Unused (mode="startup"); accepted to match the event signature.
        camera_attr: The scene-config attribute name of the camera. Used as
            both the SceneCfg attribute lookup and the leaf name of the USD
            prim. Defaults to ``d555_camera_perception``.
        width / height / focal_length_mm / horizontal_aperture_mm: Optional
            overrides; the defaults are the camera cfg's own resolution and
            lens, so the stamped intrinsics are the ones it renders at.
    """
    del env_ids  # event signature only; the prim list is global per stage

    cam_cfg = getattr(env.scene.cfg, camera_attr, None)
    if cam_cfg is None:
        logger.debug(
            "[stamp_d555_perception_opencv_pinhole] scene has no '%s'; skipping",
            camera_attr,
        )
        return

    from pxr import Gf, Sdf  # type: ignore

    width = int(width if width is not None else cam_cfg.width)
    height = int(height if height is not None else cam_cfg.height)
    f_mm = float(focal_length_mm if focal_length_mm is not None else cam_cfg.spawn.focal_length)
    h_aperture_mm = float(
        horizontal_aperture_mm if horizontal_aperture_mm is not None else cam_cfg.spawn.horizontal_aperture
    )
    fx = fy = width * f_mm / h_aperture_mm
    cx = width / 2.0
    cy = height / 2.0

    stage = env.sim.stage
    if stage is None:
        logger.warning("[stamp_d555_perception_opencv_pinhole] sim.stage is None; skipping")
        return

    import isaaclab.sim as sim_utils

    # Resolve the per-env prim paths via the SceneCfg. ``prim_path`` carries
    # ``{ENV_REGEX_NS}`` which Isaac Lab swaps for ``env_<i>`` per env; the
    # regex form ``env_.*`` is what ``find_matching_prims`` expects.
    prim_path_pattern = getattr(env.scene.cfg, camera_attr).prim_path.replace(
        "{ENV_REGEX_NS}", "/World/envs/env_.*"
    )
    prims = sim_utils.find_matching_prims(prim_path_pattern, stage=stage)
    if not prims:
        logger.warning(
            "[stamp_d555_perception_opencv_pinhole] no prims matched %s; skipping",
            prim_path_pattern,
        )
        return

    image_size = Gf.Vec2i(width, height)
    float_attrs: dict[str, float] = {
        "omni:lensdistortion:opencvPinhole:cx": float(cx),
        "omni:lensdistortion:opencvPinhole:cy": float(cy),
        "omni:lensdistortion:opencvPinhole:fx": float(fx),
        "omni:lensdistortion:opencvPinhole:fy": float(fy),
    }
    for coefficient in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4"):
        float_attrs[f"omni:lensdistortion:opencvPinhole:{coefficient}"] = 0.0

    def _author(prim, name: str, type_name, value) -> None:
        """Set or create-then-set ``name`` on ``prim`` with ``type_name``."""
        attr = prim.GetAttribute(name)
        if not attr or not attr.IsDefined():
            attr = prim.CreateAttribute(name, type_name, custom=True)
        attr.Set(value)

    for prim in prims:
        _author(prim, "omni:lensdistortion:model", Sdf.ValueTypeNames.Token, "opencvPinhole")
        _author(
            prim,
            "omni:lensdistortion:opencvPinhole:imageSize",
            Sdf.ValueTypeNames.Int2,
            image_size,
        )
        for name, value in float_attrs.items():
            _author(prim, name, Sdf.ValueTypeNames.Float, value)
    logger.info(
        "[stamp_d555_perception_opencv_pinhole] stamped opencvPinhole on %d prim(s) "
        "(fx=%.4f cx=%.1f cy=%.1f size=%dx%d)",
        len(prims), fx, cx, cy, width, height,
    )


def lift_ground_plane_to_floor(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    target_z: float,
    ground_prim_path: str = "/World/ground/terrain",
) -> None:
    """Translate the world ground plane up so its top face matches a target z.

    Used by Infinigen scenes whose floor meshes sit above world z=0. Robot
    collision is delegated to ``/World/ground`` (the floor meshes have their
    colliders stripped at scene-bake time), so the ground plane needs to ride
    just below the visible floor to be coincident in physics. A small negative
    z offset (e.g. ``floor_top_z - 0.002``) avoids z-fighting against the
    Infinigen floor mesh while keeping the wheel-contact surface effectively
    at floor height.

    The default target is ``/World/ground/terrain`` — the Xform that
    ``TerrainImporter.import_ground_plane`` actually creates via
    ``spawn_ground_plane``. The ``TerrainImporterCfg.prim_path`` parent
    (``/World/ground``) is only an implicit untyped USD ancestor and
    authoring ``xformOp:translate`` on it does not compose into the world
    transform.

    Idempotent — sets ``xformOp:translate`` directly so repeated calls just
    overwrite the value.

    Args:
        env: The environment instance.
        env_ids: Unused (mode="prestartup"); accepted to match the event signature.
        target_z: World-space z to set on ``ground_prim_path``'s translate op.
        ground_prim_path: USD path to the ground Xform created by
            ``TerrainImporter``. Defaults to ``/World/ground/terrain``.
    """
    del env_ids  # event signature only; ground prim is global

    from pxr import Gf, UsdGeom  # type: ignore

    stage = env.sim.stage
    if stage is None:
        logger.warning("[lift_ground_plane_to_floor] sim.stage is None; skipping")
        return
    prim = stage.GetPrimAtPath(ground_prim_path)
    if not prim.IsValid():
        logger.warning(
            "[lift_ground_plane_to_floor] prim not found at %s; ground stays at z=0",
            ground_prim_path,
        )
        return

    xformable = UsdGeom.Xformable(prim)
    translate_op = None
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            translate_op = op
            break
    if translate_op is None:
        translate_op = xformable.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(0.0, 0.0, float(target_z)))
    logger.info(
        "[lift_ground_plane_to_floor] %s translate -> (0, 0, %.4f)",
        ground_prim_path, float(target_z),
    )
