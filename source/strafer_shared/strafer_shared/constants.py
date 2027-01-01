"""Strafer robot constants -- single source of truth for sim and real.

These values are duplicated in the Isaac Lab simulation configs. Any change here
must be reflected in the corresponding simulation files:
  - source/strafer_lab/strafer_lab/tasks/navigation/mdp/actions.py
  - source/strafer_lab/strafer_lab/tasks/navigation/mdp/observations.py
  - source/strafer_lab/strafer_lab/tasks/navigation/strafer_env_cfg.py
"""

import math

# =============================================================================
# GoBilda Strafer Chassis Geometry
# =============================================================================

# Axles protrude 15.2mm from frame; wheels are 38mm wide (96mm diameter)
WHEEL_RADIUS = 0.048  # meters (96mm diameter mecanum wheel)
WHEEL_WIDTH = 0.038  # meters (38mm mecanum wheel width)
# Rollers on each mecanum wheel, one roller-cover link each in the robot USD; a chassis with another wheel changes it.
MECANUM_ROLLERS_PER_WHEEL = 10
WHEEL_BASE = 0.336  # front-to-rear axle distance (meters, center-to-center)
TRACK_WIDTH = 0.4132  # left-to-right axle distance (meters, center-to-center)

# Chassis frame dimensions
CHASSIS_LENGTH = 0.432  # meters (432mm frame length)
CHASSIS_WIDTH = 0.360  # meters (360mm frame width)
CHASSIS_HEIGHT = 0.040  # meters (~40mm tall aluminum channel)
CHASSIS_GROUND_CLEARANCE = 0.024  # meters (24mm, bottom of frame to floor)
CHASSIS_COLLIDER_TOP = 0.240  # meters (floor to the top of the support rails: the robot asset's collision_box)

# Camera housing dimensions (Intel RealSense D555)
CAMERA_LENGTH = 0.025  # meters (depth)
CAMERA_WIDTH = 0.090  # meters (width)
CAMERA_HEIGHT = 0.025  # meters (height)

# =============================================================================
# Mass Budget (kilograms)
# =============================================================================

# Measured / spec-sheet values
MASS_KIT = 4.149  # GoBilda Strafer kit (frame + 4 motors + 4 wheels)
MASS_CAMERA = 0.337  # Intel RealSense D555
MASS_ROBOCLAW = 0.061  # RoboClaw ST 2x45A (per unit, ×2 on robot)
MASS_MISC = 0.500  # Estimate: LiPo + wires + buck converter + mounting hw

MASS_TOTAL = MASS_KIT + MASS_CAMERA + 2 * MASS_ROBOCLAW + MASS_MISC  # ~5.108 kg

# Per-component estimates for URDF mass distribution
# GoBilda doesn't break down kit mass; these are approximate
MASS_WHEEL_ASSEMBLY = 0.320  # Per corner: ~200g motor + ~120g mecanum wheel
MASS_FRAME = MASS_KIT - 4 * MASS_WHEEL_ASSEMBLY  # ~2.869 kg (bare frame + hardware)

# Chassis link gets frame + electronics (everything bolted to frame)
MASS_CHASSIS = MASS_FRAME + 2 * MASS_ROBOCLAW + MASS_MISC  # ~3.491 kg

# =============================================================================
# GoBilda 5203 Yellow Jacket Motor (19.2:1 ratio)
# =============================================================================

MOTOR_MAX_RPM = 312.0  # RPM at output shaft
MAX_WHEEL_ANGULAR_VEL = MOTOR_MAX_RPM * 2.0 * math.pi / 60.0  # ~32.67 rad/s

# Encoder: hall-effect quadrature
ENCODER_PPR_OUTPUT_SHAFT = 537.7  # Pulses per revolution at output shaft
ENCODER_PPR_ENCODER_SHAFT = 28  # Pulses per revolution at encoder shaft

# Conversion factors
RADIANS_TO_ENCODER_TICKS = ENCODER_PPR_OUTPUT_SHAFT / (
    2.0 * math.pi
)  # ~85.57 ticks/rad
ENCODER_TICKS_TO_RADIANS = (
    2.0 * math.pi
) / ENCODER_PPR_OUTPUT_SHAFT  # ~0.01169 rad/tick

# =============================================================================
# Derived Velocity Limits
# =============================================================================

MAX_LINEAR_VEL = WHEEL_RADIUS * MAX_WHEEL_ANGULAR_VEL  # ~1.568 m/s
K = (WHEEL_BASE / 2.0) + (TRACK_WIDTH / 2.0)  # ~0.375 m (lever arm)
MAX_ANGULAR_VEL = MAX_LINEAR_VEL / K  # ~4.19 rad/s

# =============================================================================
# Per-Wheel Sign Correction, [FL, FR, RL, RR]
# The sim's USD drive axes point -Y of body_link on the left wheels, so a forward
# roll is a negative left joint value. The sim multiplies its wheel targets and
# its wheel readings by these signs, so both are in the motor frame, positive
# forward on every wheel, as on the robot. The robot needs no sign correction.
# =============================================================================

WHEEL_AXIS_SIGNS = (-1.0, 1.0, -1.0, 1.0)

# How far the robot goes for each metre that its wheels read: mecanum rollers
# slip, most of all sideways. Fitted to the simulated robot; the real robot's are
# not measured.
WHEEL_TRAVEL_AHEAD = 0.868
WHEEL_TRAVEL_SIDEWAYS = 0.545

# The frame a policy's wheel observations are in, recorded in the training run's
# manifest as "wheel_frame" (where every leg of its resume chain trained in it)
# and copied from it into the export sidecar. "motor": positive forward on every
# wheel, as the robot's driver publishes them. A policy whose sidecar records
# another frame, or none, was trained in a convention the robot does not use, or
# in one that was not recorded, on at least one leg.
POLICY_WHEEL_FRAME = "motor"

# Wheel ordering: index 0=FL, 1=FR, 2=RL, 3=RR
WHEEL_NAMES = ("front_left", "front_right", "rear_left", "rear_right")
WHEEL_JOINT_NAMES = ("wheel_1_drive", "wheel_2_drive", "wheel_3_drive", "wheel_4_drive")

# =============================================================================
# Observation Normalization Scales
# Must match strafer_env_cfg.py lines 225-234
# =============================================================================

IMU_ACCEL_MAX = 156.96  # ±16g in m/s²
IMU_GYRO_MAX = 34.9  # ±2000°/s in rad/s
ENCODER_VEL_MAX = 3000.0  # Max ticks/sec (312 RPM ≈ 2796 ticks/s + margin)
DEPTH_MIN = 0.4  # meters; a block median nearer than this takes DEPTH_NEARFIELD_FILL (the node's near fill;
# the D555 returns depth below it down to its minimum, about 0.244 m, and none nearer)
DEPTH_MAX = 6.0  # Max depth in meters

BODY_VEL_MAX = 2.0  # Max body velocity in m/s (robot tops ~1.57 m/s, with margin)
GOAL_DIST_MAX = 10.0  # Max goal distance in meters (goals sampled ±5m)

IMU_ACCEL_SCALE = 1.0 / IMU_ACCEL_MAX
IMU_GYRO_SCALE = 1.0 / IMU_GYRO_MAX
ENCODER_VEL_SCALE = 1.0 / ENCODER_VEL_MAX
DEPTH_SCALE = 1.0 / DEPTH_MAX
BODY_VEL_SCALE = 1.0 / BODY_VEL_MAX
GOAL_DIST_SCALE = 1.0 / GOAL_DIST_MAX
HEADING_SCALE = 1.0 / 3.141592653589793  # Heading error [-pi, pi] -> [-1, 1]

# =============================================================================
# Camera (Intel RealSense D555)
# =============================================================================

# Where the lens sits and looks, measured on the robot: the left imager, whose view the depth picture is, from
# body_link, which lies between the four wheels at the height of their axles. The simulated cameras, the simulated
# IMU and the robot's URDF all take it from here.
CAMERA_OFFSET_X = 0.216  # meters forward, to the depth's zero, 5 mm behind the front glass
CAMERA_OFFSET_Y = 0.045  # meters left
CAMERA_OFFSET_Z = 0.2295  # meters up: the lens is 0.2775 m over the floor
# Its turn as a URDF's rpy, radians about body_link's x, y and z axes.
CAMERA_ROLL = math.radians(0.18)  # leaning to its right
CAMERA_PITCH = math.radians(-1.01)  # looking up
CAMERA_YAW = math.radians(0.65)  # looking to the left, known to about 0.2 degrees

# Policy depth input resolution (downsampled from the 640x360 perception
# stream). 80x45 is 16:9, matching the real D555 / perception camera aspect.
# Isaac Sim derives a camera's vertical FOV from its resolution aspect ratio
# (square pixels), not from vertical_aperture, so 16:9 keeps the policy grid's
# VFOV the stream's; the value follows from the focal length (58.5 deg at
# D555_MEASURED_FOCAL_LENGTH_MM, which the camera factories build from; 56.4 deg
# at the datasheet's D555_FOCAL_LENGTH_MM). Both are 16:9, so deployment downsamples 640x360 -> 80x45 on
# an exact 8x integer block grid, which preserves the vertical FOV. The
# reduction within each block is a median, not a mean -- see
# obs_pipeline.downsample_depth.
DEPTH_WIDTH = 80
DEPTH_HEIGHT = 45
DEPTH_CLIP_NEAR = 0.4  # meters — the near end of the usable range, the node's near-fill threshold
DEPTH_CLIP_FAR = 6.0  # meters
DEPTH_SIM_CLIP_NEAR = 0.01  # meters — sim renders below D555 min range
DEPTH_NEARFIELD_FILL = 0.2  # meters — replacement value for sub-0.4m pixels

# Sim-only renderer frustum far clip. Distinct from DEPTH_CLIP_FAR — the
# depth-sensor 6 m limit is enforced in software in observations.depth_image
# (and is irrelevant for RGB), whereas the frustum clip is a renderer-level
# cull that affects EVERY channel the camera emits (RGB, depth, semantic,
# bbox). Using DEPTH_CLIP_FAR for the frustum cuts RGB at 6 m too, leaving
# the policy / VLM blind to anything in the room beyond that. 50 m is well
# beyond any indoor scene we run; pinhole-camera frustum culling is cheap
# so making this generous costs nothing.
D555_RENDER_FAR_CLIP_M = 50.0

# The D555's Z16 depth format (``16UC1``): unsigned 16-bit millimetres, 0 for a pixel with no return. The camera's
# driver and the sim bridge both publish /d555/depth/image_rect_raw in it.
D555_Z16_M_PER_UNIT = 0.001

# D555 native capture resolution — used by the Jetson perception pipeline
# (/d555/color/image_sync, /d555/aligned_depth_to_color/image_sync, VLM
# grounding client) and mirrored by the Isaac Sim perception camera
# (strafer_lab.tasks.navigation.d555_cfg). Distinct from DEPTH_WIDTH /
# DEPTH_HEIGHT above, which is the 80×45 DOWNSAMPLED policy input only.
# Both are 16:9, so the downsample is a clean 8x integer block grid (640/80,
# 360/45) that preserves the sensor's vertical FOV into the policy grid.
PERCEPTION_WIDTH = 640
PERCEPTION_HEIGHT = 360

# D555 lens / sensor specs, from Intel's datasheet. Values are in
# millimeters, which matches both the real-world spec and the unit
# convention Isaac Sim's PinholeCameraCfg expects for focal_length /
# horizontal_aperture.
D555_FOCAL_LENGTH_MM = 1.93
D555_HORIZONTAL_APERTURE_MM = 3.68

# The real unit's measured focal length: fx = fy = 321.522 px at 640x360, as a
# focal length over the datasheet aperture above (321.522 * 3.68 / 640 mm). Both
# camera factories build from it; the datasheet focal length gives fx =
# 335.652 px.
D555_MEASURED_FX_PX = 321.522
D555_MEASURED_FOCAL_LENGTH_MM = D555_MEASURED_FX_PX * D555_HORIZONTAL_APERTURE_MM / PERCEPTION_WIDTH

# The real unit's principal point at 640x360, (column, row) in px with a pixel's
# middle at its index, from the same factory calibration as fx.
D555_MEASURED_CENTRE_PX = (318.441, 180.322)

# The D555's stereo baseline: 95 mm.
D555_BASELINE_M = 0.095

# The IMU's chip in the D555's housing, from the left imager's lens: meters
# forward, left and up, as the camera's own driver gives it.
D555_IMU_FROM_LENS_M = (-0.0223, -0.0374, 0.00719)

# The nearest depth the D555 returns: the bench sensor's nearest finite
# return, near where a 126-disparity search ends at 640x360 (f·B / 126,
# 0.242 m). Measured on the bench, not at the robot's mount height.
D555_MIN_DEPTH_M = 0.244

# D555 native frame rate. Both the color and the aligned depth streams
# run at this rate on real hardware; the sim cameras are read at the derived
# period, and their own update period sits just under it (d555_cfg).
CAMERA_HZ = 30
CAMERA_UPDATE_PERIOD_S = 1.0 / CAMERA_HZ

# Bosch BMI055 IMU (integrated into the D555) native rate.
IMU_HZ = 200
IMU_UPDATE_PERIOD_S = 1.0 / IMU_HZ

# =============================================================================
# Mapping / Navigation
# =============================================================================

MAP_RESOLUTION = 0.05  # meters per cell — shared by RTAB-Map grid and Nav2 costmap

# Rolling-subgoal lookahead distance (meters). The single source of truth for
# the pure-pursuit lookahead used on BOTH sides of the planner-follows seam:
# the subgoal-tracking training env advances its subgoal this far along the
# planned path's arc length, and the hybrid backend that follows Nav2's path
# at deployment must select its subgoal at the same distance. The policy
# observes only the resulting subgoal pose (relative position / distance /
# bearing), so this distance — not the path's waypoint spacing — is what must
# match across train and deploy. Pin both references here so the value cannot
# drift between the two lanes.
SUBGOAL_LOOKAHEAD_M = 1.0

# The subgoal generator node's replan period (replan_period_s): how often it requests a fresh path while the
# inference node's goal telemetry is fresh. The sim's replanning, when enabled, re-roots its path on the same
# period, so both read it here.
SUBGOAL_REPLAN_PERIOD_S = 0.5

# Goal-arrival radius shared across the same planner-follows seam: the
# subgoal-tracking training env counts the path complete once the robot dwells
# (parks) within this radius of the goal, and the deployed navigate_to_pose
# gate declares success at the same radius. The policy is only ever rewarded to
# stop inside this disc — nothing pulls it closer — so a deploy gate tighter
# than this rejects an already-arrived robot. Pin both references here so the
# two lanes cannot drift on what counts as "reached".
GOAL_ARRIVAL_RADIUS_M = 0.30

# Completion bound of a navigate_to_pose goal on the trained-policy backends:
# strafer_inference aborts the goal once it has run this long on its node clock.
# It is one flat bound per goal: it does not scale with distance and is not
# derived from the training episode length or a closing rate.
# The executor sizes its own deadline for a policy-backend goal from the same
# value plus a margin, so the node — not a Nav2-sized executor budget — decides
# when the policy has run out of time. Pin both references here so the two
# cannot drift.
POLICY_MISSION_TIMEOUT_S = 60.0

# The inference node's staleness timeouts, in seconds: past them a source counts as stale and the node stops the
# robot. OBS_TIMEOUT_S is the IMU's, the joint states' and odom's (obs_timeout_s), DEPTH_TIMEOUT_S the depth's
# (depth_timeout_s). The sim's stale-source stop reads the same values.
OBS_TIMEOUT_S = 0.2
DEPTH_TIMEOUT_S = 0.5

# Autonomous navigation velocity scaling (fraction of hardware max).
# Hardware max is ~1.57 m/s / ~4.10 rad/s — too fast for indoor autonomy.
NAV_VEL_SCALE = 0.5  # forward/strafe: 50% of MAX_LINEAR_VEL (~0.78 m/s)
NAV_REVERSE_SCALE = 0.7  # reverse: 70% of nav forward (D555 is front-facing, no rear sensing)

NAV_LINEAR_VEL = round(MAX_LINEAR_VEL * NAV_VEL_SCALE, 4)
NAV_ANGULAR_VEL = round(MAX_ANGULAR_VEL * NAV_VEL_SCALE, 4)
NAV_REVERSE_VEL = round(NAV_LINEAR_VEL * NAV_REVERSE_SCALE, 4)

# =============================================================================
# Policy step rate
# =============================================================================
# Single source of truth for the trained-policy step period. The Isaac Lab
# task config (strafer_env_cfg.py: cfg.sim.dt, cfg.decimation) and the
# Jetson inference node both consume these so sim and real cannot drift.

POLICY_SIM_DT = 1.0 / 120.0
POLICY_DECIMATION = 4
POLICY_PERIOD_S = POLICY_SIM_DT * POLICY_DECIMATION  # 1/30 s = 30 Hz

# How old a depth picture is, in policy steps, when it reaches the policy. Design,
# not measured on the robot. The simulator's robust tier delays the pictures by
# it, give or take one step, and a policy that remembers past views works out
# with it where a picture was taken from.
PICTURE_AGE_STEPS = 2

# =============================================================================
# Command watchdog
# =============================================================================
# The stop-on-silence window of the sim bridge's /cmd_vel watchdog. It mirrors the
# robot's RoboClaw driver, whose own window is WATCHDOG_TIMEOUT_SEC in strafer_driver's
# roboclaw_node.py. It is a stream-relative silence budget, counted in each side's own
# clock: wall seconds on the robot, sim seconds in the bridge, where the policy tick
# and the physics both run. So on both paths the watchdog trips after the same 15
# missed policy ticks at 30 Hz, and the robot coasts the same distance in the world on
# a stale command before it halts. It is not one wall-clock duration on both: a wall
# window in the bridge would trip between healthy commands whenever the simulation
# runs slower than real time.

CMD_WATCHDOG_TIMEOUT_S = 0.5

# =============================================================================
# RoboClaw Motor Controllers
# =============================================================================

ROBOCLAW_FRONT_ADDRESS = 0x80  # 128 decimal (factory default)
ROBOCLAW_REAR_ADDRESS = 0x81  # 129 decimal (DIP switch 1)
ROBOCLAW_BAUD_RATE = 115200
ROBOCLAW_FRONT_PORT = "/dev/roboclaw0"  # used only with auto_detect false
ROBOCLAW_REAR_PORT = "/dev/roboclaw1"  # used only with auto_detect false

# Velocity PID gains (written to RAM on every startup by driver and test scripts).
ROBOCLAW_PID_P = 15000
ROBOCLAW_PID_I = 750
ROBOCLAW_PID_D = 0
ROBOCLAW_QPPS = 2657  # measured full speed, ticks/s: the four motors' mean

# Packet-serial timeout the bring-up sets on each controller (command 14; 0 disables it).
ROBOCLAW_SERIAL_TIMEOUT_S = 0.5

# =============================================================================
# ROS2 Topic + Frame ID Conventions
# =============================================================================
# Canonical topic and frame names for the Strafer ROS2 graph. Both the real
# Jetson stack (strafer_ros/*) and the Isaac Sim bridge (strafer_lab.bridge)
# must agree on these strings so sim-in-the-loop consumers (Nav2, RTAB-Map,
# VLM grounding clients) see the same wire format regardless of source.

TOPIC_COLOR_IMAGE = "/d555/color/image_raw"
TOPIC_COLOR_CAMERA_INFO = "/d555/color/camera_info"
TOPIC_DEPTH_IMAGE = "/d555/depth/image_rect_raw"
TOPIC_DEPTH_CAMERA_INFO = "/d555/depth/camera_info"
TOPIC_ODOM = "/strafer/odom"
TOPIC_CMD_VEL = "/cmd_vel"
# Wheel encoder velocities/positions. The real robot's driver publishes this
# from RoboClaw encoder reads; the sim bridge publishes the sim articulation's
# wheel-joint state on the same topic so the inference obs pipeline reconstructs
# the same wheel-FK body velocity from either source.
TOPIC_JOINT_STATES = "/strafer/joint_states"
# Fused IMU. On the real robot this is imu_filter_madgwick's output; the sim
# bridge publishes the D555 IMU sensor's body-frame accel/gyro on the same
# topic so the policy sees IMU on the same contract in sim and on hardware.
TOPIC_IMU_FILTERED = "/d555/imu/filtered"
# Sim-time clock published by the Isaac Sim bridge. The Jetson side sets
# `use_sim_time:=True` on every ROS 2 node launched by
# `bringup_sim_in_the_loop.launch.py` so the whole cross-host stack shares
# the bridge's monotonic sim clock and TF chains compose without stamp
# conflicts between wall-time and sim-time publishers.
TOPIC_CLOCK = "/clock"

FRAME_ODOM = "odom"
FRAME_BASE_LINK = "base_link"
FRAME_D555_LINK = "d555_link"
# The left imager's optical axes, which the raw depth names. The URDF carries this frame and not the colour lens's,
# whose place only the camera's driver has.
FRAME_D555_DEPTH_OPTICAL = "d555_depth_optical_frame"
