"""Sim-to-Real Configuration Contract for Strafer Robot.

This module defines configurable abstraction layers that model real-world
imperfections for robust sim-to-real transfer:

1. TIMING & LATENCY
   - Sensor observation delays (buffering), fixed and per-env sampled
   - Action command delays (network/driver lag)
   - Stream holds: a frame or command that does not advance, in runs

2. ACTUATION MODEL
   - Motor response dynamics (first-order lag)
   - Command delay buffers
   - Velocity/torque limits and slew rates

3. SENSOR NOISE & FAILURES
   - IMU: bias drift, gaussian noise
   - Encoders: the reported speed's lag, quantization, noise
   - Depth camera: holes, noise, range limits, dropped frames, bursty holds
   - RGB camera: motion blur, exposure variation

Usage:
    from strafer_lab.tasks.navigation.sim_real_cfg import (
        SimRealContractCfg,
        REAL_ROBOT_CONTRACT,
        IDEAL_SIM_CONTRACT,
    )
"""

from __future__ import annotations

from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import GaussianNoiseCfg

from strafer_shared.constants import (
    D555_MEASURED_FX_PX,
    D555_MIN_DEPTH_M,
    D555_RENDER_FAR_CLIP_M,
    DEPTH_NEARFIELD_FILL,
    DEPTH_TIMEOUT_S,
    MAX_WHEEL_ANGULAR_VEL,
    OBS_TIMEOUT_S,
    POLICY_PERIOD_S,
    SUBGOAL_REPLAN_PERIOD_S,
)

from strafer_lab.tasks.navigation.mdp.d555_sensor import STEREO_MARGIN_PX, STEREO_OCCLUSION_TOL_PX, D555SensorCfg

# Import custom noise models that generate independent per-environment noise
from strafer_lab.tasks.navigation.mdp.noise_models import (
    IMUNoiseModelCfg,
    BodyVelocityNoiseModelCfg,
    HeldLastActionNoiseModelCfg,
    EncoderNoiseModelCfg,
    DepthNoiseModelCfg,
    RGBNoiseModelCfg,
)


# =============================================================================
# Timing & Latency Configuration
# =============================================================================

@configclass
class TimingCfg:
    """Timing and latency configuration for sim-to-real transfer.

    Models real-world timing imperfections:
    - Sensor data latency (observation delay) - per-sensor
    - Command latency (action delay) and command holds

    Latency and holds are separate axes: a latency shifts a modality in time,
    a hold repeats it. A fixed-per-episode latency is a constant offset a
    recurrent policy recalibrates away, which is why the depth latency is also
    sampled per environment.
    """

    # Control frequency
    control_frequency_hz: float = 30.0
    """Nominal control loop frequency in Hz, used to scale IMU noise density
    and bias random-walk steps. The env's tick period is structural
    (``sim.dt`` x ``decimation``); this field does not set it."""

    # Per-sensor observation latency (steps)
    # Different sensors have different processing pipelines and latencies
    imu_latency_steps: int = 0
    """IMU observation latency in control steps. IMU is typically fastest (~1-2ms)."""

    imu_latency_steps_range: tuple[int, int] | None = None
    """Absolute per-env IMU latency band [min, max] in control steps, drawn at every
    reset after the IMU's bias. None keeps ``imu_latency_steps`` for every env. The
    observation latencies count control steps: the policy reads its observation once
    per env step, and the sim-in-the-loop bridge publishes its sensors directly, so no
    other decimation reads them."""

    encoder_latency_steps: int = 0
    """Encoder observation latency in control steps. Encoders are fast (~5ms)."""

    depth_latency_steps: int = 1
    """Depth camera latency in control steps; design, not measured on the robot."""

    depth_latency_steps_range: tuple[int, int] | None = None
    """Absolute per-env depth latency band [min, max] in control steps, drawn
    at every reset. None keeps ``depth_latency_steps`` for every env. Design."""

    rgb_latency_steps: int = 1
    """RGB camera latency in control steps. Image processing adds delay (~33-66ms)."""

    # Action latency (policy → actuator), in seconds: the same at a decimation whose env step divides the band's ends
    action_latency_s: float = 0.0
    """Fixed command latency in seconds, added to the band below."""

    action_latency_range_s: tuple[float, float] = (0.0, 0.0)
    """Command latency band [min, max] in seconds, added to the fixed latency. Drawn per
    env over the whole env steps it spans when the action term is built, and at each
    reset with ``action_latency_redraw_on_reset``."""

    action_latency_redraw_on_reset: bool = False
    """Redraw each env's command latency at its resets."""

    action_substep_latency_range_s: tuple[float, float] = (0.0, 0.0)
    """The command latency's part under one control step, a band [min, max] in seconds of
    whole physics ticks, drawn per env at build and at each reset: the chassis keeps the
    previous wheel target for that part of each step."""

    # Command holds (policy → actuator): no new command this control step
    action_hold_fraction_range: tuple[float, float] = (0.0, 0.0)
    """Per-env stationary share of control steps that carry no new command, so
    the chassis re-executes the previous one. Sampled at reset."""

    action_hold_run_range_s: tuple[float, float] = (0.0, 0.0)
    """Per-env mean command-hold run length [min, max] in seconds; a run shorter than one
    env step is one."""


# =============================================================================
# Actuator Model Configuration
# =============================================================================

@configclass
class ActuatorModelCfg:
    """Actuator dynamics configuration for GoBilda 5203 motors.
    
    Models real motor behavior:
    - First-order response dynamics (motor inertia + driver response)
    - Velocity and acceleration limits
    """
    
    # Motor response dynamics (first-order system)
    enable_motor_dynamics: bool = False
    """Enable first-order motor response model (exponential smoothing)."""
    
    motor_time_constant_s: float = 0.21623864
    """Time constant in seconds of the first-order wheel lag: a step reaches 63.2 % of its
    target after it, at any control step. The real wheel's lag is not measured."""

    motor_time_constant_range: tuple[float, float] | None = None
    """Per-env band [min, max] for the time constant, drawn at each reset. None, or
    min == max, fixes it at ``motor_time_constant_s``."""
    
    # Velocity limits
    max_velocity_rad_s: float = MAX_WHEEL_ANGULAR_VEL
    """Maximum motor velocity in rad/s: the GoBilda 5203's rated 312 RPM, ``MAX_WHEEL_ANGULAR_VEL``. It sets the
    action's scale, so an action of 1.0 commands the same wheel speed as the deploy node's."""

    wheel_speed_limit_rad_s: float | None = None
    """Per-wheel limit in rad/s on the wheel targets. None uses ``max_velocity_rad_s``,
    which also sets the action scale and the twist caps."""
    
    # Acceleration limits (slew rate)
    max_acceleration_rad_s2: float = 225.0
    """Maximum wheel acceleration in rad/s², applied once per control step.
    At 225 rad/s² a wheel goes from 0 to its 32.67 rad/s limit in 0.145 s. The
    real wheel's acceleration is not measured."""

    max_acceleration_range: tuple[float, float] = (225.0, 225.0)
    """Range for randomized max acceleration [min, max] rad/s², drawn per env at each reset.
    A design spread: the motor controllers run from a regulated 12 V supply, so it stands for no battery state."""

    accel_falloff_speed_rad_s: float = float("inf")
    """Wheel speed in rad/s at which the acceleration limit falls to zero, linearly in the
    wheel's speed. Default: inf (no fall-off)."""

    # Command envelope
    speed_scale_range: tuple[float, float] | None = None
    """Per-env scale on both command caps, drawn at every reset and unobserved
    (``MecanumWheelActionCfg.speed_scale_range``). None leaves the caps at the
    full envelope; the deploy node's cap is s = 0.5."""


# =============================================================================
# Sensor Noise Configuration
# =============================================================================

@configclass
class IMUNoiseCfg:
    """IMU sensor noise configuration for D555 (BMI055).
    
    Based on BMI055 datasheet specifications:
    - Accelerometer: ±16g range, 0.98 mg/√Hz noise density
    - Gyroscope: ±2000°/s range, 0.014 °/s/√Hz noise density
    """
    
    enable_noise: bool = True
    """Enable IMU noise injection."""
    
    # Accelerometer noise
    accel_noise_density: float = 0.0098  # m/s² per √Hz (0.98 mg/√Hz)
    """Accelerometer white noise density. BMI055 typical: 0.98 mg/√Hz."""
    
    accel_bias_stability: float = 0.04  # m/s² (about 4.1 mg)
    """Accelerometer bias instability (drift over time)."""
    
    accel_random_walk: float = 0.001
    """Accelerometer random walk (bias drift rate)."""
    
    # Gyroscope noise
    gyro_noise_density: float = 0.00024  # rad/s per √Hz (0.014 °/s/√Hz)
    """Gyroscope white noise density. BMI055 typical: 0.014 °/s/√Hz."""
    
    gyro_bias_stability: float = 0.0017  # rad/s (0.1 °/s)
    """Gyroscope bias instability."""
    
    gyro_random_walk: float = 0.0001
    """Gyroscope random walk (bias drift rate)."""

    # Per-sample white noise, as the policy reads it: one sample of the filtered stream per control tick
    accel_noise_std_sample: float | None = None
    """Accelerometer white noise per sample in m/s², the standard deviation of one reading at the policy. None
    derives it from the density as density x sqrt(control rate)."""

    gyro_noise_std_sample: float | None = None
    """Gyroscope white noise per sample in rad/s. None derives it from the density as density x sqrt(control rate)."""


@configclass
class EncoderNoiseCfg:
    """Encoder noise configuration for GoBilda 5203 (Hall effect).

    Models real encoder imperfections:
    - Quantization (discrete tick counts)
    - Velocity estimation noise
    - The reported speed's lag behind the wheel's (the RoboClaw's speed reading)
    """
    
    enable_noise: bool = True
    """Enable encoder noise injection."""
    
    # Quantization (inherent in tick counting)
    enable_quantization: bool = True
    """Quantize positions to discrete encoder ticks."""
    
    # Velocity estimation noise
    velocity_noise_std: float = 0.02
    """Gaussian noise on velocity as fraction of max velocity."""
    
    # The reported speed's lag (the policy's encoder and body-velocity terms share one reading)
    reported_speed_form: str = "first_order"
    """The lag's form: "first_order", "delay" or "window" (``EncoderNoiseModelCfg.reported_speed_form``)."""

    reported_speed_lag_s: float = 0.0
    """The lag's parameter in seconds; 0 = no lag. Not measured."""


@configclass
class DepthCameraNoiseCfg:
    """Depth camera noise configuration for Intel RealSense D555.

    Uses the Intel RealSense stereo depth error propagation model:
        σ_z = (z² / (f · B)) · σ_d

    Where:
        z = depth in meters
        f = focal length in pixels (at native resolution)
        B = stereo baseline in meters
        σ_d = subpixel disparity noise in pixels

    This quadratic z² relationship matches real RealSense behavior.

    Reference: Intel RealSense documentation on depth quality and error propagation
    https://openaccess.thecvf.com/content_cvpr_2017_workshops/w15/papers/Keselman_Intel_RealSense_Stereoscopic_CVPR_2017_paper.pdf
    """

    enable_noise: bool = True
    """Enable depth camera noise injection."""

    # Intel RealSense D555 stereo parameters
    baseline_m: float = 0.095
    """Stereo baseline in meters (95mm for D555)."""

    focal_length_px: float = 673.0
    """Focal length in px at 1280 wide, the 80×45 disparity noise's constant; the unit's measured lens reads 643 px
    there (321.522 at 640 wide). It enters nothing where the sensor noise is on."""

    disparity_noise_px: float = 0.08
    """Subpixel disparity noise (typical: 0.05-0.1 pixels)."""

    disparity_noise_px_range: tuple[float, float] | None = None
    """Per-env subpixel disparity noise band [min, max], drawn log-uniformly at
    reset; both ends must be positive. None keeps the fixed
    ``disparity_noise_px`` for every env. A band whose low end is well under the
    tier's value puts near-featureless depth in the training distribution, which
    the deploy path's block median produces and a fixed σ_d never does."""

    # Invalid pixels (holes from stereo matching failures)
    hole_probability: float = 0.01
    """Probability of a pixel the stereo match could not resolve."""

    # The stereo validity at render resolution (off by default)
    stereo_mask_enable: bool = False
    """Compute the sensor's invalid pixels on the rendered frame (the left band, the occlusion shadows, the near limit)
    and write them as the far clamp before the block median, as the deploy node does. The mask replaces the cell holes,
    so ``hole_probability`` must be 0 with it on, and cells at the clamp take no disparity noise."""

    stereo_fb_scale_range: tuple[float, float] = (1.0, 1.0)
    """Per-env scale on the mask's f·B (the policy camera's fx times ``baseline_m``), drawn at each reset."""

    stereo_margin_px: float = STEREO_MARGIN_PX
    """Width of the left band beyond the disparity, in px at the render resolution."""

    stereo_core_px: float = 0.0
    """A fixed width the left band never falls below, in px."""

    stereo_min_depth_m: float = D555_MIN_DEPTH_M
    """Depth below which the sensor returns none, in m."""

    stereo_occlusion_tol_px: float = STEREO_OCCLUSION_TOL_PX
    """Right-image overlap beyond which a pixel is occluded, in px."""

    # The left band's jitter, read only with the stereo mask on: the sds are measured, the length and the spread design
    stereo_band_static_sd_range_px: tuple[float, float] | None = (1.1, 1.6)
    """The left band's jitter, its static part: the sd, in px, of a per-row offset on the band's margin, drawn per env
    at each reset from this range. None leaves it off."""

    stereo_band_static_length_range_rows: tuple[float, float] | None = (3.0, 3.0)
    """The static part's row length, the 1/e parameter of its row field's synthesis, drawn per env at each reset from
    this range, both ends above 0; needed with the static part on."""

    stereo_band_flicker_sd_range_px: tuple[float, float] | None = (0.5, 1.2)
    """The left band's jitter, its flicker: the median, in px, of the per-row sd of an offset drawn each policy step,
    drawn per env at each reset from this range. None leaves it off."""

    stereo_band_flicker_spread_range: tuple[float, float] | None = (0.5, 0.5)
    """The sd of the log of the flicker's per-row sd across rows, drawn per env at each reset from this range; needed
    with the flicker on."""

    # The sensor's correlated depth noise in the same function (off by default; needs the stereo mask)
    stereo_noise_enable: bool = False
    """Add the D555's depth noise on the rendered frame, in disparity before the block median: a temporal field
    correlated in space, a static field held per episode, the 1/32 px disparity lattice with millimetre rounding, and
    invalid pixels: the floor's fine flicker and rims at depth edges. Its centres are fitted to one unit; this tier
    draws its spread around them. The 80×45 disparity noise must be off with it on."""

    stereo_noise_amp_range: tuple[float, float] = (1.0, 1.0)
    """Per-env scales on the temporal and the static field, each drawn log-uniformly at each reset."""

    stereo_noise_geometry_scale_range: tuple[float, float] = (1.0, 1.0)
    """Per-env exponent on the temporal field's geometry factor (its growth with incidence, range, the ray's angle off
    the optical axis and the vertical disparity gradient), drawn log-uniformly at each reset."""

    stereo_noise_clean_fraction: float = 0.0
    """Share of envs drawn with both fields at zero."""

    stereo_noise_s_static_probability: float = 1.0
    """Share of envs whose static field is held in the image for the episode; the rest decay."""

    stereo_noise_s_tau_range_s: tuple[float, float] = (1.0, 10.0)
    """The decaying static field's time constant, in s, drawn uniformly per env."""

    # Range limits
    min_range_m: float = DEPTH_NEARFIELD_FILL
    """Depth in meters below which a reading is treated as unresolvable, and the
    value written there. It sits below the deploy node's 0.4 m near-fill threshold on purpose:
    it is the near fill the observation term has already written at those
    pixels, so the comparison cannot reclassify them."""

    max_range_m: float = 6.0
    """Maximum valid depth range in meters. Further = invalid."""

    # Dropped frames
    frame_drop_probability: float = 0.001
    """Probability of dropping a frame (return previous frame)."""

    # Stream holds — bursty repeats layered on the memoryless drop above.
    # The drop models the sensor's own dropout; the hold models a transport or
    # consumption stall, whose repeats arrive in runs rather than singly.
    hold_fraction_range: tuple[float, float] = (0.0, 0.0)
    """Per-env stationary share of steps on which the depth frame has not
    advanced. Sampled at reset; a max of 0 leaves the hold inert."""

    hold_run_range: tuple[float, float] = (1.0, 1.0)
    """Per-env mean base hold-run length [min, max] in control steps. In control steps,
    as the observation latencies are: the policy reads its observation once per env step,
    and the sim-in-the-loop bridge publishes its depth directly, so no other decimation
    reads it."""

    hold_burst_weight: float = 0.0
    """Share of hold runs drawn from the long burst component."""

    hold_burst_run_steps: float = 1.0
    """Mean length of a burst hold run, in control steps."""


@configclass
class RGBCameraNoiseCfg:
    """RGB camera noise configuration for D555.
    
    Models real RGB camera imperfections:
    - Sensor noise
    - Motion blur
    - Exposure variations
    - Dropped frames
    """
    
    enable_noise: bool = True
    """Enable RGB camera noise injection."""
    
    # Sensor noise
    pixel_noise_std: float = 0.02
    """Per-pixel Gaussian noise as fraction of [0,1] range."""
    
    # Motion blur (simplified as Gaussian blur based on velocity)
    enable_motion_blur: bool = False
    """Enable velocity-dependent motion blur."""
    
    motion_blur_strength: float = 0.1
    """Motion blur kernel size factor."""
    
    # Exposure variations
    enable_exposure_variation: bool = False
    """Enable random exposure/brightness variations."""
    
    exposure_variation_range: tuple[float, float] = (0.9, 1.1)
    """Brightness multiplier range [min, max]."""
    
    # Dropped frames
    frame_drop_probability: float = 0.001
    """Probability of dropping a frame."""


@configclass 
class SensorFailureCfg:
    """Sensor failure modes for robustness training: a sensor that stops reporting for a step."""
    
    enable_failures: bool = False
    """Enable random sensor failures."""
    
    # A held source shows its previous reading, as the deployed node's cache does. Each IMU term is drawn on its own,
    # where the robot's one IMU message holds both; the encoders hold with the body velocity, one reading, as the
    # robot's odom does with them.
    imu_stuck_probability: float = 0.0001
    """Probability per step that an IMU term repeats its previous reading."""

    encoder_stuck_probability: float = 0.0001
    """Probability per step that the encoders repeat their previous reading."""

    camera_failure_probability: float = 0.001
    """Probability per step of an RGB camera failure (a black frame). No registered ID observes RGB. A failed depth
    frame is a dropped one instead (the depth camera's frame_drop_probability), which repeats the previous frame."""

    # Per-source outages and the node's stale-source stop (off by default). The rates and lengths are design values,
    # not measured.
    outage_enable: bool = False
    """Draw per-source outages (the source repeats) and stop the chassis, as the node does, past each timeout. Takes
    effect only with ``enable_failures``."""

    imu_outage_rate_hz: float = 0.0
    """Rate of an IMU-only outage, in Hz. Design."""

    driver_outage_rate_hz: float = 1.0 / 1800.0
    """Rate of a driver outage (the encoders and the body velocity together), in Hz. Design."""

    depth_outage_rate_hz: float = 0.0
    """Rate of a depth-only outage, in Hz. Design."""

    usb_stall_rate_hz: float = 1.0 / 600.0
    """Rate of a D555 USB stall, which stalls the IMU and the depth together, in Hz. Design."""

    outage_length_s_range: tuple[float, float] = (0.1, 1.0)
    """Outage length band [min, max], in seconds. Design."""

    imu_timeout_s: float = OBS_TIMEOUT_S
    """The node's staleness timeout for the IMU, in seconds: the inference node's ``obs_timeout_s``, which reads the
    same constant."""

    driver_timeout_s: float = OBS_TIMEOUT_S
    """The node's staleness timeout for the joint states and odom, in seconds: the inference node's ``obs_timeout_s``,
    which reads the same constant."""

    depth_timeout_s: float = DEPTH_TIMEOUT_S
    """The node's staleness timeout for the depth, in seconds: the inference node's ``depth_timeout_s``, which reads
    the same constant."""


# =============================================================================
# Localization Configuration
# =============================================================================

# The measured 1x drift class: the map->odom movement recorded on the rig,
# stated as the RMS displacement of the 2-D offset and the heading sigma. The
# tier bands below are multiples of this pair, which keeps them anchored to a
# measurement rather than to a shape someone liked.
MEASURED_DRIFT_POSITION_RMS_M = 0.166
MEASURED_DRIFT_HEADING_DEG = 6.7


@configclass
class LocalizationDriftCfg:
    """Drift of the SLAM frame the policy reads its referent through.

    Two error classes on one axis. The wander is a correlated random walk on
    the SE(2) offset — localization error is integrated, not resampled. The
    jump is a loop closure landing: ``map->odom`` moves in a single step, which
    no random walk produces.

    The wander's two magnitudes scale with one per-environment gain because
    they were measured together and their effects do not separate: the offset
    component perpendicular to the bearing is what produces bearing error, and
    at the nominal subgoal lookahead its contribution is the same size as the
    heading sigma. Sweeping them apart would measure nearly the same thing
    twice. The gain does not scale the jump: a closure is the SLAM
    configuration's, so a still frame still snaps.
    """

    enable_drift: bool = False
    """Enable referent-frame drift on the goal-shaped observations."""

    position_rms_m: float = MEASURED_DRIFT_POSITION_RMS_M
    """RMS displacement of the 2-D offset at gain 1, in metres."""

    heading_sigma_deg: float = MEASURED_DRIFT_HEADING_DEG
    """Stationary heading sigma at gain 1, in degrees."""

    gain_range: tuple[float, float] = (0.0, 0.0)
    """Per-env multiplier band [min, max] on the wander's two magnitudes, drawn
    at reset. A max of 0 leaves the wander inert; the jump bands are not scaled."""

    tau_s: float = 2.0
    """Correlation time of the wander, in seconds. An assumption rather than a
    measurement, bounded by RTAB-Map's 1-10 Hz map->odom refresh."""

    jump_rate_hz: float = 0.0
    """Poisson rate of loop-closure snaps. Zero is off, and off is the default;
    a tier that sets it sets a design value, not one measured on the robot."""

    jump_position_range_m: tuple[float, float] = (0.0, 0.0)
    """Snap displacement band [min, max] in metres, in a random direction. Zero
    is off; a tier's band is a design value, not one measured on the robot."""

    jump_heading_range_deg: tuple[float, float] = (0.0, 0.0)
    """Snap heading band [min, max] in degrees, with a random sign. Zero is off;
    a tier's band is a design value, not one measured on the robot."""

    tf_age_enable: bool = False
    """Project the goal-shaped observations through a base pose some control
    steps old, as the robot's TF lookup can be. Off by default."""

    tf_age_steps_range: tuple[int, int] = (0, 0)
    """Per-env age band [min, max] of that pose, in control steps (the
    observation latencies count control steps). Drawn at reset and on the
    interval below."""

    tf_age_interval_steps: int = 15
    """Control steps between redraws of every env's age (0.5 s at 30 Hz)."""

    replan_enable: bool = False
    """Re-plan each subgoal episode's path from the robot's pose on the period below, re-rooting it under the robot as
    the subgoal generator's legacy ``rolling`` anchoring does (selectable at deploy; the shipped ``mission`` anchoring
    keeps one path per goal and replaces it only on admission). Off by default: the path is planned once at reset."""

    replan_period_s: float = SUBGOAL_REPLAN_PERIOD_S
    """The replan period in seconds: the subgoal generator node's, which reads the same constant."""


# =============================================================================
# Combined Sensor Noise Configuration
# =============================================================================

@configclass
class SensorNoiseCfg:
    """Combined sensor noise configuration."""
    
    imu: IMUNoiseCfg = IMUNoiseCfg()
    """IMU noise configuration."""
    
    encoders: EncoderNoiseCfg = EncoderNoiseCfg()
    """Encoder noise configuration."""
    
    depth_camera: DepthCameraNoiseCfg = DepthCameraNoiseCfg()
    """Depth camera noise configuration."""
    
    rgb_camera: RGBCameraNoiseCfg = RGBCameraNoiseCfg()
    """RGB camera noise configuration."""
    
    failures: SensorFailureCfg = SensorFailureCfg()
    """Sensor failure modes configuration."""


# =============================================================================
# Complete Sim-Real Contract
# =============================================================================

@configclass
class SimRealContractCfg:
    """Complete sim-to-real contract configuration.
    
    Bundles all abstraction layers into a single configuration
    that defines the "reality gap" to be bridged.
    
    Example:
        # Use realistic settings for training
        contract = REAL_ROBOT_CONTRACT
        
        # Or customize specific aspects
        contract = SimRealContractCfg(
            timing=TimingCfg(depth_latency_steps=1),
            sensors=SensorNoiseCfg(imu=IMUNoiseCfg(enable_noise=True)),
        )
    """
    
    timing: TimingCfg = TimingCfg()
    """Timing and latency configuration."""
    
    actuator: ActuatorModelCfg = ActuatorModelCfg()
    """Actuator dynamics configuration."""
    
    sensors: SensorNoiseCfg = SensorNoiseCfg()
    """Sensor noise configuration."""

    localization: LocalizationDriftCfg = LocalizationDriftCfg()
    """Referent-frame drift configuration. Not a sensor: the depth image and
    the encoders are unaffected by where the map frame thinks the robot is."""


# =============================================================================
# Preset Configurations
# =============================================================================

def create_ideal_contract() -> SimRealContractCfg:
    """Create ideal simulation contract with no noise or delays.

    Use for debugging, visualization, and baseline comparisons.
    """
    return SimRealContractCfg(
        timing=TimingCfg(
            action_latency_s=0.0,
            # No per-sensor latency in ideal mode
            imu_latency_steps=0,
            encoder_latency_steps=0,
            depth_latency_steps=0,
            rgb_latency_steps=0,
        ),
        actuator=ActuatorModelCfg(
            enable_motor_dynamics=False,
            max_acceleration_rad_s2=float("inf"),
        ),
        sensors=SensorNoiseCfg(
            imu=IMUNoiseCfg(enable_noise=False),
            encoders=EncoderNoiseCfg(enable_noise=False),
            depth_camera=DepthCameraNoiseCfg(enable_noise=False),
            rgb_camera=RGBCameraNoiseCfg(enable_noise=False),
            failures=SensorFailureCfg(enable_failures=False),
        ),
        localization=LocalizationDriftCfg(enable_drift=False),
    )


def create_real_robot_contract() -> SimRealContractCfg:
    """Create realistic contract matching real Strafer robot.

    Use for training policies intended for real-world deployment.
    Includes realistic noise, delays, and failure modes.
    """
    return SimRealContractCfg(
        timing=TimingCfg(
            control_frequency_hz=30.0,
            action_latency_s=POLICY_PERIOD_S,  # one control step
            action_latency_range_s=(0.0, 2 * POLICY_PERIOD_S),  # 0-2 control steps more
            # Per-sensor latency (realistic values)
            imu_latency_steps=0,  # IMU is very fast (~1-2ms)
            encoder_latency_steps=0,  # Encoders are fast (~5ms)
            depth_latency_steps=1,  # Stereo matching adds delay (~33ms)
            depth_latency_steps_range=(0, 2),  # mean-preserving spread of the above
            rgb_latency_steps=1,  # Image processing adds delay (~33ms)
            # A held command stands for a node tick lost to its timer, or a driver
            # stall; not measured.
            action_hold_fraction_range=(0.0, 0.05),
            action_hold_run_range_s=(POLICY_PERIOD_S, 1.2 * POLICY_PERIOD_S),
        ),
        actuator=ActuatorModelCfg(
            enable_motor_dynamics=True,
            motor_time_constant_s=0.21623864,  # alpha = 1/7 at the 1/30 s control step
            motor_time_constant_range=(0.21623864, 0.21623864),
            wheel_speed_limit_rad_s=MAX_WHEEL_ANGULAR_VEL,
            max_velocity_rad_s=MAX_WHEEL_ANGULAR_VEL,
            max_acceleration_rad_s2=225.0,
            max_acceleration_range=(175.0, 275.0),  # a design spread
        ),
        sensors=SensorNoiseCfg(
            imu=IMUNoiseCfg(
                enable_noise=True,
                accel_noise_density=0.0098,
                accel_bias_stability=0.04,
                gyro_noise_density=0.00024,
                gyro_bias_stability=0.0017,
            ),
            encoders=EncoderNoiseCfg(
                enable_noise=True,
                enable_quantization=True,
                velocity_noise_std=0.02,
            ),
            depth_camera=DepthCameraNoiseCfg(
                enable_noise=True,
                # Intel D555 stereo parameters (default values)
                baseline_m=0.095,
                focal_length_px=673.0,
                disparity_noise_px=0.0,  # 0: the sensor noise below models the disparity error
                # The sensor's stereo validity on the rendered frame, fitted on the robot's frames at mount height:
                # the left band f·B/z + 6.5 px with no core, the occlusion shadows at 0.5 px. It replaces the cell
                # holes. The 0.244 m minimum is the bench sensor's nearest finite return, near where a 126-disparity
                # search ends at 640x360 (f·B / 126, 0.242 m), not measured at mount height.
                stereo_mask_enable=True,
                stereo_margin_px=STEREO_MARGIN_PX,  # jittered per row and per step by the stereo_band_* defaults
                stereo_core_px=0.0,
                stereo_min_depth_m=D555_MIN_DEPTH_M,
                # The sensor's depth noise on the rendered frame, at its centres: fitted to one unit, one glossy
                # floor and static poses (the temporal and static fields, the lattice, the invalid pixels)
                stereo_noise_enable=True,
                hole_probability=0.0,
                frame_drop_probability=0.001,
                # Design: a band around the sim-in-the-loop bridge's depth
                # arrival rate, from clean to somewhat worse, not a robot-side
                # statistic; the run length is not measured.
                hold_fraction_range=(0.0, 0.35),
                hold_run_range=(1.0, 1.6),
            ),
            rgb_camera=RGBCameraNoiseCfg(
                enable_noise=True,
                pixel_noise_std=0.02,
                frame_drop_probability=0.001,
            ),
            failures=SensorFailureCfg(enable_failures=False),
        ),
        localization=LocalizationDriftCfg(
            enable_drift=True,
            # The wander, up to half the measured class: from a still frame to a
            # fraction of what the rig recorded.
            gain_range=(0.0, 0.5),
            # The loop-closure snap, a design value: about the closures the SLAM
            # configuration accepted on the sim-in-the-loop rig (neighbour-link
            # refining off, 40 inliers), one snap per cluster of accepted closures,
            # at their average rate. The gain does not scale it, so a still frame
            # still snaps.
            jump_rate_hz=0.04,
            jump_position_range_m=(0.0, 0.04),
            jump_heading_range_deg=(0.0, 1.2),
        ),
    )


def create_robust_training_contract() -> SimRealContractCfg:
    """Create aggressive contract for training robust policies.

    Includes higher noise levels and occasional sensor failures
    to train policies that handle worst-case scenarios.
    """
    return SimRealContractCfg(
        timing=TimingCfg(
            control_frequency_hz=30.0,
            action_latency_s=POLICY_PERIOD_S,
            action_latency_range_s=(0.0, 4 * POLICY_PERIOD_S),  # up to 4 control steps more
            # Per-sensor latency (aggressive values for robustness)
            imu_latency_steps=1,  # Add slight delay to IMU
            encoder_latency_steps=1,  # Add slight delay to encoders
            depth_latency_steps=2,  # Higher camera delay (~66ms)
            depth_latency_steps_range=(1, 3),  # mean-preserving spread of the above
            rgb_latency_steps=2,  # Higher camera delay (~66ms)
            # Held to the realistic tier alongside the depth-stream hold: the
            # two compose on the same episode, so widening one is widening the
            # share of steps whose outcome the policy did not choose.
            action_hold_fraction_range=(0.0, 0.05),
            action_hold_run_range_s=(POLICY_PERIOD_S, 1.2 * POLICY_PERIOD_S),
        ),
        actuator=ActuatorModelCfg(
            enable_motor_dynamics=True,
            motor_time_constant_s=0.25630551,  # alpha = 1/8.2 at the 1/30 s control step
            motor_time_constant_range=(0.25630551, 0.25630551),
            wheel_speed_limit_rad_s=MAX_WHEEL_ANGULAR_VEL,
            max_acceleration_rad_s2=225.0,
            max_acceleration_range=(125.0, 300.0),  # a wider design spread
            # 0.40 to 1.57 m/s on |vx| + |vy|, the deploy cap (s = 0.5) inside it.
            speed_scale_range=(0.255, 1.0),
        ),
        sensors=SensorNoiseCfg(
            imu=IMUNoiseCfg(
                enable_noise=True,
                accel_noise_density=0.015,  # 1.5x typical
                accel_bias_stability=0.06,
                gyro_noise_density=0.00036,  # 1.5x typical
                gyro_bias_stability=0.0025,
            ),
            encoders=EncoderNoiseCfg(
                enable_noise=True,
                enable_quantization=True,
                velocity_noise_std=0.05,  # 2.5x typical
            ),
            depth_camera=DepthCameraNoiseCfg(
                enable_noise=True,
                # Intel D555 stereo parameters with increased disparity noise
                baseline_m=0.095,
                focal_length_px=673.0,
                disparity_noise_px=0.0,  # 0, no band: the sensor noise below models the disparity error
                # The sensor's stereo validity on the rendered frame, fitted on the robot's frames at mount height:
                # the left band f·B/z + 6.5 px with no core, the occlusion shadows at 0.5 px. It replaces the cell
                # holes. The 0.244 m minimum is the bench sensor's nearest finite return, near where a 126-disparity
                # search ends at 640x360 (f·B / 126, 0.242 m), not measured at mount height.
                stereo_mask_enable=True,
                stereo_margin_px=STEREO_MARGIN_PX,  # jittered per row and per step by the stereo_band_* defaults
                stereo_core_px=0.0,
                stereo_min_depth_m=D555_MIN_DEPTH_M,
                # Design: f·B scaled per env around the nominal 30.545 px m, bracketing the band's fitted slope
                # (about 31.8) and the depth lattice's estimate (31.2-32.2)
                stereo_fb_scale_range=(0.98, 1.06),
                # The sensor's depth noise on the rendered frame, at its centres: fitted to one unit, one glossy
                # floor and static poses (the temporal and static fields, the lattice, the invalid pixels)
                stereo_noise_enable=True,
                # Design, not measured: the two fields scaled per env over [0.5, 2] each, a tenth of envs at zero;
                # the temporal field's geometry factor raised to a per-env exponent over [0.65, 1.3]; the static
                # field held in the image for half the envs and decaying over 1-10 s for the rest
                stereo_noise_amp_range=(0.5, 2.0),
                stereo_noise_geometry_scale_range=(0.65, 1.3),
                stereo_noise_clean_fraction=0.1,
                stereo_noise_s_static_probability=0.5,
                stereo_noise_s_tau_range_s=(1.0, 10.0),
                hole_probability=0.0,
                # 10x typical, plus the 0.001 of a failed frame, which repeats the previous one as a drop does
                frame_drop_probability=0.011,
                # Held to the realistic tier's law entirely, burst included.
                # The fraction is drawn per env at reset, so the top of the
                # band is the worst arrival rate a training episode can draw:
                # 0.35 leaves ~19 Hz against a 30 Hz tick. A ceiling near 0.6
                # reaches the ~12 Hz regime where a converged policy loses
                # about a third of its completions, and past there an episode's
                # outcome turns more on its draw than on its actions -- a
                # return that weakly rewards control cannot outpull a fixed
                # entropy bonus.
                hold_fraction_range=(0.0, 0.35),
                hold_run_range=(1.0, 1.6),
                hold_burst_weight=0.0,
                hold_burst_run_steps=1.0,
            ),
            rgb_camera=RGBCameraNoiseCfg(
                enable_noise=True,
                pixel_noise_std=0.05,  # 2.5x typical
                frame_drop_probability=0.01,
            ),
            failures=SensorFailureCfg(
                enable_failures=True,
                # Two causes of a held IMU reading, 1e-4 each
                imu_stuck_probability=0.0002,
                encoder_stuck_probability=0.0001,
                camera_failure_probability=0.001,
            ),
        ),
        localization=LocalizationDriftCfg(
            enable_drift=True,
            # The one term where this tier does not reach past the realistic
            # one. Off-path termination reads TRUE cross-track against a fixed
            # 0.30 m corridor while the policy steers by the drifted referent,
            # so gains much past half the measured class end episodes on a
            # displacement no observation carries -- noise in the return, not
            # a harder distribution to learn. Re-derive both bands when the
            # rig measures the steady-state sigma and tau directly.
            gain_range=(0.0, 0.5),
            # The loop-closure snap is held to the realistic tier's, as the wander is.
            jump_rate_hz=0.04,
            jump_position_range_m=(0.0, 0.04),
            jump_heading_range_deg=(0.0, 1.2),
        ),
    )


# Convenient preset instances
IDEAL_SIM_CONTRACT = create_ideal_contract()
REAL_ROBOT_CONTRACT = create_real_robot_contract()
ROBUST_TRAINING_CONTRACT = create_robust_training_contract()


# =============================================================================
# Contract-to-Config Helpers
# =============================================================================

def get_imu_accel_noise(contract: SimRealContractCfg) -> IMUNoiseModelCfg | None:
    """Get accelerometer noise config from contract.

    Returns IMUNoiseModelCfg which generates independent noise per environment.
    Noise is in RAW units (m/s²) - normalization happens via ObsTerm.scale.

    Noise density conversion:
        noise_density [unit/√Hz] → std [unit/sample] = density * √(sample_rate_hz)
    """
    if not contract.sensors.imu.enable_noise:
        return None
    # Convert noise density to std using actual control frequency
    # noise_density [m/s²/√Hz] → std [m/s²/sample] = density * √(sample_rate_hz)
    import math
    sample_rate = contract.timing.control_frequency_hz
    std = contract.sensors.imu.accel_noise_std_sample
    if std is None:
        std = contract.sensors.imu.accel_noise_density * math.sqrt(sample_rate)

    # Get the stuck probability from SensorFailureCfg
    failures = contract.sensors.failures
    stuck_prob = failures.imu_stuck_probability if failures.enable_failures else 0.0

    return IMUNoiseModelCfg(
        noise_cfg=GaussianNoiseCfg(std=std),
        sensor_type='accel',
        control_frequency_hz=sample_rate,
        accel_noise_std=std,
        accel_bias_range=(-contract.sensors.imu.accel_bias_stability,
                          contract.sensors.imu.accel_bias_stability),
        accel_bias_drift_rate=contract.sensors.imu.accel_random_walk,
        output_size=3,
        stuck_probability=stuck_prob,
        latency_steps=contract.timing.imu_latency_steps,
        latency_steps_range=contract.timing.imu_latency_steps_range,
    )


def get_imu_gyro_noise(contract: SimRealContractCfg) -> IMUNoiseModelCfg | None:
    """Get gyroscope noise config from contract.

    Returns IMUNoiseModelCfg which generates independent noise per environment.
    Noise is in RAW units (rad/s) - normalization happens via ObsTerm.scale.

    Noise density conversion:
        noise_density [unit/√Hz] → std [unit/sample] = density * √(sample_rate_hz)
    """
    if not contract.sensors.imu.enable_noise:
        return None
    # Convert noise density to std using actual control frequency
    # noise_density [rad/s/√Hz] → std [rad/s/sample] = density * √(sample_rate_hz)
    import math
    sample_rate = contract.timing.control_frequency_hz
    std = contract.sensors.imu.gyro_noise_std_sample
    if std is None:
        std = contract.sensors.imu.gyro_noise_density * math.sqrt(sample_rate)

    # Get the stuck probability from SensorFailureCfg
    failures = contract.sensors.failures
    stuck_prob = failures.imu_stuck_probability if failures.enable_failures else 0.0

    return IMUNoiseModelCfg(
        noise_cfg=GaussianNoiseCfg(std=std),
        sensor_type='gyro',
        control_frequency_hz=sample_rate,
        gyro_noise_std=std,
        gyro_bias_range=(-contract.sensors.imu.gyro_bias_stability,
                         contract.sensors.imu.gyro_bias_stability),
        gyro_bias_drift_rate=contract.sensors.imu.gyro_random_walk,
        output_size=3,
        stuck_probability=stuck_prob,
        latency_steps=contract.timing.imu_latency_steps,
        latency_steps_range=contract.timing.imu_latency_steps_range,
    )


def get_encoder_noise(contract: SimRealContractCfg) -> EncoderNoiseModelCfg | None:
    """Get encoder velocity noise config from contract.

    Returns EncoderNoiseModelCfg, which applies the reported speed's lag and then independent noise per environment,
    with quantization; the policy's body velocity takes the same reading (``get_body_velocity_noise``).
    """
    if not contract.sensors.encoders.enable_noise:
        return None

    # Get the stuck probability from SensorFailureCfg
    failures = contract.sensors.failures
    stuck_prob = failures.encoder_stuck_probability if failures.enable_failures else 0.0

    return EncoderNoiseModelCfg(
        noise_cfg=GaussianNoiseCfg(std=contract.sensors.encoders.velocity_noise_std),
        enable_quantization=contract.sensors.encoders.enable_quantization,
        velocity_noise_std=contract.sensors.encoders.velocity_noise_std,
        reported_speed_form=contract.sensors.encoders.reported_speed_form,
        reported_speed_lag_s=contract.sensors.encoders.reported_speed_lag_s,
        control_frequency_hz=contract.timing.control_frequency_hz,
        stuck_probability=stuck_prob,
        latency_steps=contract.timing.encoder_latency_steps,
    )


def get_body_velocity_noise(contract: SimRealContractCfg) -> BodyVelocityNoiseModelCfg | None:
    """The policy's body velocity as the kinematics of the encoders' reading (one chain), where the encoders are
    noised; None where they are not."""
    return BodyVelocityNoiseModelCfg() if contract.sensors.encoders.enable_noise else None


def get_depth_noise(contract: SimRealContractCfg) -> DepthNoiseModelCfg | None:
    """Get depth camera noise config from contract.

    Returns DepthNoiseModelCfg using Intel RealSense stereo error propagation:
        σ_z = (z² / (f · B)) · σ_d

    Includes depth-dependent noise, holes, and frame drops.
    """
    if not contract.sensors.depth_camera.enable_noise:
        return None

    # Compute noise at 1m for informational GaussianNoiseCfg
    cfg = contract.sensors.depth_camera
    if cfg.stereo_mask_enable and cfg.hole_probability > 0:
        raise ValueError("the stereo mask replaces the cell holes; set hole_probability to 0 with it on")
    if cfg.stereo_noise_enable and (cfg.disparity_noise_px > 0 or cfg.disparity_noise_px_range is not None):
        raise ValueError("the sensor noise replaces the 80x45 disparity noise; set it to 0 with no band")
    noise_at_1m = cfg.disparity_noise_px / (cfg.focal_length_px * cfg.baseline_m)

    return DepthNoiseModelCfg(
        noise_cfg=GaussianNoiseCfg(std=noise_at_1m),
        baseline_m=cfg.baseline_m,
        focal_length_px=cfg.focal_length_px,
        disparity_noise_px=cfg.disparity_noise_px,
        disparity_noise_px_range=cfg.disparity_noise_px_range,
        hole_probability=cfg.hole_probability,
        noise_free_at_max_range=cfg.stereo_mask_enable,
        min_range=cfg.min_range_m,
        max_range=cfg.max_range_m,
        frame_drop_prob=cfg.frame_drop_probability,
        hold_fraction_range=cfg.hold_fraction_range,
        hold_run_range=cfg.hold_run_range,
        hold_burst_weight=cfg.hold_burst_weight,
        hold_burst_run_steps=cfg.hold_burst_run_steps,
        latency_steps=contract.timing.depth_latency_steps,
        latency_steps_range=contract.timing.depth_latency_steps_range,
    )


def get_rgb_noise(contract: SimRealContractCfg) -> RGBNoiseModelCfg | None:
    """Get RGB camera noise config from contract.

    Returns RGBNoiseModelCfg which generates independent noise per environment.
    """
    if not contract.sensors.rgb_camera.enable_noise:
        return None

    # Get failure probability from SensorFailureCfg
    failures = contract.sensors.failures
    failure_prob = failures.camera_failure_probability if failures.enable_failures else 0.0

    return RGBNoiseModelCfg(
        noise_cfg=GaussianNoiseCfg(std=contract.sensors.rgb_camera.pixel_noise_std),
        pixel_noise_std=contract.sensors.rgb_camera.pixel_noise_std,
        brightness_range=contract.sensors.rgb_camera.exposure_variation_range,
        frame_drop_prob=contract.sensors.rgb_camera.frame_drop_probability,
        failure_probability=failure_prob,
        latency_steps=contract.timing.rgb_latency_steps,
    )


def get_action_config_params(contract: SimRealContractCfg) -> dict:
    """Get action config parameters from contract.
    
    Returns dict to spread into MecanumWheelActionCfg.
    """
    import math
    base_delay = max(contract.timing.action_latency_s, 0.0)
    range_min, range_max = contract.timing.action_latency_range_s
    min_delay = max(0.0, base_delay + min(range_min, range_max))
    max_delay = max(0.0, base_delay + max(range_min, range_max))
    motor_rpm = contract.actuator.max_velocity_rad_s * 60.0 / (2.0 * math.pi)
    return {
        "motor_rpm": motor_rpm,
        "max_wheel_angular_vel": contract.actuator.max_velocity_rad_s,
        "enable_motor_dynamics": contract.actuator.enable_motor_dynamics,
        "motor_time_constant": contract.actuator.motor_time_constant_s,
        "motor_time_constant_range": contract.actuator.motor_time_constant_range,
        "wheel_speed_limit": contract.actuator.wheel_speed_limit_rad_s,
        "accel_falloff_speed": contract.actuator.accel_falloff_speed_rad_s,
        "delay_range_s": (min_delay, max_delay),
        "delay_redraw_on_reset": contract.timing.action_latency_redraw_on_reset,
        "substep_delay_range_s": contract.timing.action_substep_latency_range_s,
        "hold_fraction_range": contract.timing.action_hold_fraction_range,
        "hold_run_range_s": contract.timing.action_hold_run_range_s,
        "max_acceleration_rad_s2": contract.actuator.max_acceleration_rad_s2,
        "max_acceleration_range": contract.actuator.max_acceleration_range,
        "speed_scale_range": contract.actuator.speed_scale_range,
    }


def get_d555_sensor_params(contract: SimRealContractCfg) -> dict | None:
    """The ``randomize_d555_sensor`` event's params, or None where the stereo mask is off (the caller omits the term)."""
    d = contract.sensors.depth_camera
    if not d.stereo_mask_enable:
        if d.stereo_noise_enable:
            raise ValueError("the sensor noise is computed in the stereo validity's function; enable the mask with it")
        return None
    params = {
        "fb_px_m": D555_MEASURED_FX_PX * d.baseline_m,
        "fb_scale_range": d.stereo_fb_scale_range,
        "margin_px": d.stereo_margin_px,
        "core_px": d.stereo_core_px,
        "min_depth_m": d.stereo_min_depth_m,
        "occlusion_tol_px": d.stereo_occlusion_tol_px,
        "invalid_depth_m": d.max_range_m,
        "max_return_m": D555_RENDER_FAR_CLIP_M,
    }
    # The band jitter's set ranges, under one key where any is set; with the jitter off the params carry no band key.
    # Checked on their own here, so an incomplete or invalid set fails at composition, not at the first reset
    band = {key: value for key, value in (
        ("band_static_sd_range_px", d.stereo_band_static_sd_range_px),
        ("band_static_length_range_rows", d.stereo_band_static_length_range_rows),
        ("band_flicker_sd_range_px", d.stereo_band_flicker_sd_range_px),
        ("band_flicker_spread_range", d.stereo_band_flicker_spread_range),
    ) if value is not None}
    if band:
        D555SensorCfg(**band)
        params["band"] = band
    if d.stereo_noise_enable:
        params["noise"] = {
            "amp_t_range": d.stereo_noise_amp_range,
            "amp_s_range": d.stereo_noise_amp_range,
            "t_geometry_scale_range": d.stereo_noise_geometry_scale_range,
            "clean_fraction": d.stereo_noise_clean_fraction,
            "s_static_probability": d.stereo_noise_s_static_probability,
            "s_tau_range_s": d.stereo_noise_s_tau_range_s,
        }
    return params


def get_outage_params(contract: SimRealContractCfg) -> dict | None:
    """The ``randomize_sensor_outages`` event's params, or None where outages are off (the caller omits the term)."""
    f = contract.sensors.failures
    if not (f.enable_failures and f.outage_enable):
        return None
    return {
        "start_rate_hz": {"imu": f.imu_outage_rate_hz, "driver": f.driver_outage_rate_hz, "depth": f.depth_outage_rate_hz},
        "usb_stall_rate_hz": f.usb_stall_rate_hz,
        "length_s_range": f.outage_length_s_range,
        "timeout_s": {"imu": f.imu_timeout_s, "driver": f.driver_timeout_s, "depth": f.depth_timeout_s},
    }


def get_last_action_hold(contract: SimRealContractCfg) -> HeldLastActionNoiseModelCfg | None:
    """The policy's held ``last_action`` where outages are on; None (the term's default) where they are off."""
    f = contract.sensors.failures
    return HeldLastActionNoiseModelCfg() if f.enable_failures and f.outage_enable else None


def get_tf_age_params(contract: SimRealContractCfg) -> dict | None:
    """The ``randomize_tf_age`` event's params, or None where the TF-age delay is off (the caller omits the term)."""
    loc = contract.localization
    if not loc.tf_age_enable:
        return None
    return {"age_steps_range": loc.tf_age_steps_range, "interval_steps": loc.tf_age_interval_steps}


def get_replan_period(contract: SimRealContractCfg) -> float | None:
    """The subgoal command's replan period in seconds, or None where the replan is off (planned once at reset)."""
    loc = contract.localization
    return loc.replan_period_s if loc.replan_enable else None


def get_subgoal_drift_params(contract: SimRealContractCfg) -> dict | None:
    """Get referent-frame drift parameters from contract.

    Returns the params dict for the ``randomize_subgoal_drift`` event term, or
    ``None`` on a tier that carries no drift — the caller omits the term
    entirely rather than installing an inert one, so an ideal-tier env is
    structurally identical to a tree without this mechanism.
    """
    drift = contract.localization
    if not drift.enable_drift:
        return None
    return {
        "position_rms_m": drift.position_rms_m,
        "heading_sigma_deg": drift.heading_sigma_deg,
        "gain_range": drift.gain_range,
        "tau_s": drift.tau_s,
        "jump_rate_hz": drift.jump_rate_hz,
        "jump_position_range_m": drift.jump_position_range_m,
        "jump_heading_range_deg": drift.jump_heading_range_deg,
    }
