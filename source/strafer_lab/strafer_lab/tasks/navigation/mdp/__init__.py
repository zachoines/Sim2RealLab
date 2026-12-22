"""MDP components for Strafer navigation task.

This module provides custom observation, action, reward, and event functions
for the Strafer mecanum wheel robot navigation environment.

Sensor Models:
- GoBilda 5203 motor encoders (537.7 PPR at output shaft)
- Intel RealSense D555 IMU (BMI055 accelerometer/gyroscope)
- Intel RealSense D555 RGB-D camera

Sim-to-Real Features:
- Realistic sensor noise models (IMU bias drift, encoder quantization, depth holes)
- Motor dynamics (first-order response, command delay)
- Configurable latency and failure modes
"""

# Import standard MDP functions from Isaac Lab
from isaaclab.envs.mdp import *  # noqa: F401, F403

# Custom observations - Encoders
from .observations import (
    wheel_encoder_positions,
    wheel_encoder_velocities,
    wheel_encoder_deltas,
    ENCODER_PPR_OUTPUT_SHAFT,
    RADIANS_TO_ENCODER_TICKS,
)

# Custom observations - IMU (D555 BMI055)
from .observations import (
    imu_angular_velocity,
    imu_linear_acceleration,
    imu_orientation,
    imu_projected_gravity,
)

# Custom observations - Camera (D555)
from .observations import (
    depth_image,
    rgb_image,
)

# Custom observations - Other
from .observations import (
    goal_position_relative,
    goal_distance,
    goal_heading_relative,
    goal_heading_to_goal,
    body_velocity_xy,
    privileged_ground_truth,
    last_action,
)

# Custom noise models for sim-to-real
from .noise_models import (
    # Delay buffer for observation latency
    DelayBuffer,
    # Noise model classes
    IMUNoiseModel,
    IMUNoiseModelCfg,
    EncoderNoiseModel,
    EncoderNoiseModelCfg,
    BodyVelocityNoiseModel,
    BodyVelocityNoiseModelCfg,
    pair_wheel_reading,
    HeldLastActionNoiseModel,
    HeldLastActionNoiseModelCfg,
    ReportedSpeedLag,
    DepthNoiseModel,
    DepthNoiseModelCfg,
    RGBNoiseModel,
    RGBNoiseModelCfg,
)

# Referent-frame drift (goal-shaped observations)
from .subgoal_drift import SubgoalDriftProcess, drift_referent
from .tf_age import TfAgeProcess
from .sensor_outage import SOURCES as OUTAGE_SOURCES, OutageAware, OutageProcess
from .d555_sensor import D555SensorCfg, D555SensorProcess, sensor_frame, stereo_validity
from .d555_noise import D555NoiseCfg, D555NoiseProcess

# Custom actions
from .actions import MecanumWheelActionCfg

# Custom rewards
from .rewards import (
    goal_reached_reward,
    goal_progress_reward,
    goal_proximity_potential,
    heading_to_goal_reward,
    heading_progress_reward,
    backward_motion_penalty,
    arrival_heading_reward,
    energy_penalty,
    action_smoothness_penalty,
    collision_penalty,
    collision_sustained_penalty,
    collision_penalty_net,
    collision_sustained_penalty_net,
    procroom_obstacle_proximity_penalty,
    depth_obstacle_proximity_penalty,
    speed_near_goal_penalty,
    alive_bonus,
    path_along_track_progress,
    path_cross_track_error,
    path_complete_reward,
    off_path_divergence_penalty,
)

# Custom terminations
from .terminations import (
    robot_flipped,
    goal_reached,
    sustained_collision,
    path_complete,
    off_path_divergence,
    path_time_out,
    path_time_out_limit,
)

# Custom events
from .events import (
    reset_robot_state,
    reset_robot_state_on_floor,
    reset_robot_proc_room,
    randomize_wheel_grip,
    randomize_tf_age,
    randomize_sensor_outages,
    randomize_d555_sensor,
    randomize_obstacles,
    randomize_mass,
    randomize_subgoal_drift,
    randomize_motor_strength,
    randomize_d555_mount_offset,
    jitter_d555_camera_prim_pose,
    randomize_proc_room_difficulty,
    lift_ground_plane_to_floor,
    stamp_d555_perception_opencv_pinhole,
)

# Custom commands
from .capture_commands import CaptureSubgoalCommandCfg
from .commands import GoalCommandCfg, GoalCommandProcRoomCfg, SubgoalCommandCfg, TurningGoalSubgoalCommandCfg

# Curriculum learning
from .curriculums import GoalDistanceCurriculum, ObstacleCurriculum, RoomComplexityCurriculum

# Procedural room generation
from .proc_room import generate_proc_room, build_proc_room_collection_cfg
