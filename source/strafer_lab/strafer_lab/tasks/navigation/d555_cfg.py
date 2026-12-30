"""Shared Intel RealSense D555 sensor configuration.

This keeps the camera mount, orientation, and intrinsics aligned across
the training environments and the dedicated depth-noise integration
scene.

Two camera configurations coexist:

- **Policy camera** (`make_d555_camera_cfg`, prim path ``d555_camera``):
  640x360 RGB + depth. Consumed by the RL policy's observation pipeline,
  which reduces it to the 80x45 policy grid with the deploy node's block
  median. Used by every ``StraferSceneCfg*`` scene class that feeds the
  navigation policy.

- **Perception camera** (`make_d555_perception_camera_cfg`, prim path
  ``d555_camera_perception``): 640x360 RGB + depth. Used by perception data
  collection, Replicator bbox extraction, and the Isaac Sim ROS2 bridge.

Both render at the deploy stream's resolution, which is 16:9 like the
80x45 policy grid, so RTX derives the same vertical FOV for either and the
8x block ratio is exact.

Source of truth for real hardware specs: :mod:`strafer_shared.constants`.
Every value that mirrors a real-world D555 property — native capture
resolution (``PERCEPTION_WIDTH`` / ``PERCEPTION_HEIGHT``), lens specs
(``D555_MEASURED_FOCAL_LENGTH_MM`` / ``D555_HORIZONTAL_APERTURE_MM``), frame rate
(``CAMERA_HZ`` / ``CAMERA_UPDATE_PERIOD_S``), IMU rate (``IMU_HZ`` /
``IMU_UPDATE_PERIOD_S``), depth-sensor saturation limits
(``DEPTH_CLIP_NEAR``, ``DEPTH_CLIP_FAR`` — applied in software in
``observations.depth_image``), and mount (``CAMERA_OFFSET_X/Y/Z``,
``CAMERA_ROLL/PITCH/YAW``) — lives in ``strafer_shared`` so the Jetson
real-robot stack and the Isaac Sim cameras share one specification. Both
factories build from the real unit's measured focal length
(``D555_MEASURED_FOCAL_LENGTH_MM``: fx = fy = 321.522 px at 640x360) over the
datasheet aperture; the datasheet focal length
(``D555_FOCAL_LENGTH_MM``, 335.652 px) stays beside it. The renderer
frustum clip (``D555_RENDER_FAR_CLIP_M``) is sim-only and intentionally
decoupled from the depth-sensor limit so RGB and other render-product
channels extend through the full scene.
What stays local to this module is sim-only: Isaac Sim USD prim-path
strings, the Isaac Sim → ROS camera-frame quaternion, the cameras' update
period, and the Isaac Sim ``data_types`` channel names.

Both factories build the same physical parameters at the same resolution;
they differ only in prim path and channel set.
"""

from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors import ImuCfg, TiledCameraCfg
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul

from strafer_shared.constants import (
    CAMERA_OFFSET_X,
    CAMERA_OFFSET_Y,
    CAMERA_OFFSET_Z,
    CAMERA_PITCH,
    CAMERA_ROLL,
    CAMERA_UPDATE_PERIOD_S,
    CAMERA_YAW,
    D555_HORIZONTAL_APERTURE_MM,
    D555_IMU_FROM_LENS_M,
    D555_MEASURED_FOCAL_LENGTH_MM,
    D555_RENDER_FAR_CLIP_M,
    DEPTH_SIM_CLIP_NEAR,
    IMU_UPDATE_PERIOD_S,
    PERCEPTION_HEIGHT,
    PERCEPTION_WIDTH,
    POLICY_SIM_DT,
)

# ---------------------------------------------------------------------------
# Sim-only constants — these are Isaac Sim / USD naming conventions or
# Isaac-Sim-specific coordinate-frame transforms and do NOT correspond to
# any real-world hardware property. Everything that IS a real hardware
# spec (focal length, aperture, frame rate, native capture resolution,
# mount offset, IMU rate) lives in ``strafer_shared.constants`` so the
# Jetson real-robot code and the Isaac Sim envs share one source of truth.
# ---------------------------------------------------------------------------

D555_CAMERA_PRIM_PATH = "{ENV_REGEX_NS}/Robot/strafer/body_link/d555_camera"
D555_PERCEPTION_CAMERA_PRIM_PATH = (
    "{ENV_REGEX_NS}/Robot/strafer/body_link/d555_camera_perception"
)
D555_IMU_PRIM_PATH = "{ENV_REGEX_NS}/Robot/strafer/body_link"

# Mount offset tuple — assembled from the three shared hardware constants
# so strafer_lab scene configs can pass it directly to OffsetCfg(pos=...).
D555_CAMERA_OFFSET = (CAMERA_OFFSET_X, CAMERA_OFFSET_Y, CAMERA_OFFSET_Z)

# The housing's orientation in body_link, the URDF's d555_mount, which the IMU
# reports in. Quaternions are XYZW, as Isaac Lab 3.0 has them.
_MOUNT = quat_from_euler_xyz(*torch.tensor([CAMERA_ROLL, CAMERA_PITCH, CAMERA_YAW], dtype=torch.float64))
D555_MOUNT_ROT = tuple(_MOUNT.tolist())

# The IMU's chip in body_link. An accelerometer feels a turn by the place it
# sits at, so it takes the chip's and not the lens's.
D555_IMU_OFFSET = tuple(
    (_MOUNT.new_tensor(D555_CAMERA_OFFSET) + quat_apply(_MOUNT, _MOUNT.new_tensor(D555_IMU_FROM_LENS_M))).tolist()
)

# The ROS REP-103 optical frame (X-right, Y-down, Z-forward) in the housing's
# axes (X-forward, Y-left, Z-up): the URDF's d555_depth_optical_joint.
D555_OPTICAL_AXES = (-0.5, 0.5, -0.5, 0.5)
D555_CAMERA_ROT_ROS = tuple(quat_mul(_MOUNT, _MOUNT.new_tensor(D555_OPTICAL_AXES)).tolist())

# The cameras' update period: half a physics step short of the frame period, at which they are read. A read gives a new
# picture only once the update period has passed on the sensor's float32 clock, which runs from the last reset. Were
# the two equal, the clock's rounding would decide: past 64 s, up to every second read would get the last picture again.
D555_CAMERA_UPDATE_PERIOD_S = CAMERA_UPDATE_PERIOD_S - 0.5 * POLICY_SIM_DT

# The D555 IMU's sensor class, by import string so the cfg builds without Kit: the step-mean IMU reads the sensor
# point's mean acceleration since its previous fill (one control step under the scene's lazy sensor update), as the
# robot's D555 reports it at 1x. Isaac Lab's own sensor, ``ImuCfg``'s default, reads it at ``decimation`` times that.
D555_IMU_CLASS = "strafer_lab.tasks.navigation.step_mean_imu:StepMeanImu"

# Renderer frustum clip applied to the camera prim. Both ends are
# sim-only and decoupled from the real D555's depth saturation limit.
#
# Near (DEPTH_SIM_CLIP_NEAR = 0.01 m): sim renders below the D555's minimum depth (about 0.244 m), so objects
# don't pop out of view next to the robot. observations.depth_image models the near range: a block median under
# 0.4 m, the deploy node's near-fill threshold, takes DEPTH_NEARFIELD_FILL, and on the realistic and robust tiers
# the stereo validity writes a pixel nearer than the minimum as the far clamp.
#
# Far (D555_RENDER_FAR_CLIP_M = 50 m): sim renders the entire room.
# Using DEPTH_CLIP_FAR (6 m) here is wrong — the renderer's frustum cull
# affects EVERY channel the camera emits (RGB, depth, semantic, bbox),
# so a 6 m cap blackens RGB beyond 6 m even though the depth-saturation
# model already enforces the 6 m sensor limit at observation post-
# processing. The bridge's /d555/depth/... stream comes straight off the
# rendered camera with no software hook, so beyond-6 m depth values
# DO reach the bridge — Jetson-side consumers (RTAB-Map, Nav2 costmap,
# goal projection) should cap depth on their end if they want sim/real
# parity at the sensor's ~6 m saturation.
D555_CAMERA_CLIPPING_RANGE = (DEPTH_SIM_CLIP_NEAR, D555_RENDER_FAR_CLIP_M)

# Data types for the perception camera spawn. These are Isaac Sim sensor
# output channel names — NOT D555 hardware config. RGB is mandatory (the
# Replicator ``bounding_box_2d_tight`` annotator reads it); depth is
# needed by ``project_detection_to_goal_pose`` and by the ROS2 bridge.
D555_PERCEPTION_DATA_TYPES: tuple[str, ...] = ("rgb", "distance_to_image_plane")


def make_d555_camera_cfg(*, data_types: tuple[str, ...]) -> TiledCameraCfg:
    """Create the standard Strafer D555 camera config (640x360, policy input).

    Renders at the deploy stream's resolution;
    ``mdp.observations.depth_image`` reduces it to the 80x45 policy grid with
    the deploy node's 8x8 block median, so the observation the policy consumes
    is the deploy field rather than a separately rendered one.

    640x360 and 80x45 are both 16:9, so Isaac Sim's resolution-derived
    (square-pixel) vertical FOV is the same either way: 58.5 deg at this
    focal length, the real unit's measured fx = fy = 321.522 px at 640x360
    (the datasheet's 1.93 mm gives 335.652 px, 56.4 deg). The render keeps the
    principal point at the image centre; its readers move the picture to the
    unit's (``mdp.d555_sensor.at_the_units_centre``). (RTX ignores the authored
    ``vertical_aperture``; the aspect comes from the resolution — see
    ``strafer_shared.constants.DEPTH_HEIGHT``.)
    """

    return TiledCameraCfg(
        prim_path=D555_CAMERA_PRIM_PATH,
        update_period=D555_CAMERA_UPDATE_PERIOD_S,
        height=PERCEPTION_HEIGHT,
        width=PERCEPTION_WIDTH,
        data_types=list(data_types),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=D555_MEASURED_FOCAL_LENGTH_MM,
            horizontal_aperture=D555_HORIZONTAL_APERTURE_MM,
            clipping_range=D555_CAMERA_CLIPPING_RANGE,
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=D555_CAMERA_OFFSET,
            rot=D555_CAMERA_ROT_ROS,
            convention="ros",
        ),
    )


def make_d555_perception_camera_cfg() -> TiledCameraCfg:
    """Create the Strafer D555 perception camera config (640x360, RGB + depth).

    Used for Replicator bbox extraction, perception data collection, and the
    Isaac Sim ROS2 bridge. Distinct from the policy camera only in prim path
    and channel set — both render at this resolution.

    All physical parameters (focal length, aperture, clipping range, mount
    offset) are imported from :mod:`strafer_shared.constants` and therefore
    identical to the policy camera factory's spec, as is the update period.
    """

    return TiledCameraCfg(
        prim_path=D555_PERCEPTION_CAMERA_PRIM_PATH,
        update_period=D555_CAMERA_UPDATE_PERIOD_S,
        height=PERCEPTION_HEIGHT,
        width=PERCEPTION_WIDTH,
        data_types=list(D555_PERCEPTION_DATA_TYPES),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=D555_MEASURED_FOCAL_LENGTH_MM,
            horizontal_aperture=D555_HORIZONTAL_APERTURE_MM,
            clipping_range=D555_CAMERA_CLIPPING_RANGE,
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=D555_CAMERA_OFFSET,
            rot=D555_CAMERA_ROT_ROS,
            convention="ros",
        ),
    )


def make_d555_imu_cfg(*, stock: bool = False) -> ImuCfg:
    """Create the standard Strafer D555 IMU config.

    The sensor is the step-mean IMU (``D555_IMU_CLASS``). ``stock=True`` builds Isaac Lab's own sensor instead, whose
    dynamic acceleration under the lazy sensor update reads ``decimation`` times the sensor point's. Select it this
    way, not by assigning a string to ``class_type`` after the cfg is built: only a string given to the constructor
    becomes resolvable.
    """

    sensor_class = {} if stock else {"class_type": D555_IMU_CLASS}
    return ImuCfg(
        **sensor_class,
        prim_path=D555_IMU_PRIM_PATH,
        update_period=IMU_UPDATE_PERIOD_S,
        offset=ImuCfg.OffsetCfg(
            pos=D555_IMU_OFFSET,
            rot=D555_MOUNT_ROT,
        ),
    )
