"""Trained-policy execution backend for strafer_direct missions.

End-to-end runtime: model load at startup (fatal on failure — the
action server is only advertised when a valid policy is in hand and
the autonomy-side dispatcher falls back to nav2 otherwise), DEPTH
observation pipeline, six-source watchdog (goal / IMU /
joint_states / odom / depth / TF), recurrent ``policy.reset()``
triggers on every action-server goal accept — goal updates arrive as
newest-goal-wins preempting goals, each its own mission boundary —
L1 velocity clamp before ``/strafer/cmd_vel`` publish, and a
``ready`` parameter that flips to ``True`` only after the first
successful inference so operator health checks distinguish "warming
up" (TRT engine cold-start) from "wedged".

Depth encoding is detected per frame: ``16UC1``/``mono16`` (Z16
millimetres, from the RealSense driver and the Isaac bridge alike) and
``32FC1`` (metres) are decoded, anything else counts ``depth_bad_encoding``. Z16's
"no return" is 0, which is finite, so the decode carries an explicit
validity mask with the cached frame and ``downsample_depth`` maps masked
pixels to ``DEPTH_MAX`` before the block median — the training observation
term's non-finite rescue, where an unmasked 0 would have become the 0.2 m
nearfield fill.

Depth tick semantics (``depth_tick_semantics``): under ``timer_reuse``
an inferring tick consumes the newest cached frame whether or not its
seq advanced, so the recurrent state advances at the trained cadence
whatever the arrival rate is, and the depth watchdog's
``depth_timeout_s`` is what bounds the reuse. Under ``gated`` a tick
whose depth-frame counter has not advanced is skipped instead, holding
the channel and advancing no hidden state.

Tick scheduling: the timer is the sole scheduler under ``timer_reuse``,
so an arrival cannot add an inference above the trained cadence. Under
``gated`` a depth variant also ticks on depth arrival
(``tick_on_depth``), so a tick cannot run before the frame it needs and
the gate is what caps the rate. The timer remains the watchdog
heartbeat and the scheduler for camera-free variants either way.

Tick period: the step period the loaded artifact was trained at, when
its sidecar records one, and the shared training constant otherwise —
a recurrent policy's dynamics are indexed by step count, so the rate
belongs to the artifact rather than to the deployment. The two
disagreeing is logged, never resolved silently.

Cadence counters: every skip is counted by cause and reported
periodically, and an inferring tick is counted fresh or reuse.
``depth_rx`` against the fresh count separates a transport loss from a
loss inside this node. Consumed-frame age — publisher stamp to
inference — is reported alongside, so an inference rate can be read
against the staleness it cost.

Thread safety: the action server lives in a ``ReentrantCallbackGroup``
so ``execute_callback`` can block on the mission while the timer keeps
ticking; the policy mutex serializes ``policy(obs)`` and
``policy.reset()`` per the recurrent hidden-state contract's
thread-safety point. Depth runs in its own callback group, so
``_on_depth`` and the tick execute on separate executor threads: a lock
guards the depth ``(array, mask, stamp, rx_t, seq)`` tuple, and each tick snapshots
it once so the watchdog, the freshness gate, and obs assembly all read
one coherent frame — a bumped seq paired with the previous array would
silently infer on the wrong frame. Goal state is written under the goal
lock by the accept and execute callbacks; the tick reads goal presence
and the stop epoch together under it, and compares the epoch under it
again at its publish, so a tick that read goal state before a
mission-end stop publishes no action after it. The last action is
written by the tick under the goal lock, with its publish, and zeroed by
the execute preamble with the hidden-state reset; assembly reads it
unlocked, so every write replaces the array rather than mutating it.
Every other cached source is written by a callback in the default mutex
group, serialized against the tick.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import (
    MutuallyExclusiveCallbackGroup,
    ReentrantCallbackGroup,
)
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu, JointState

from strafer_shared.constants import (
    DEPTH_HEIGHT,
    DEPTH_TIMEOUT_S,
    DEPTH_WIDTH,
    GOAL_ARRIVAL_RADIUS_M,
    NAV_ANGULAR_VEL,
    NAV_LINEAR_VEL,
    OBS_TIMEOUT_S,
    PERCEPTION_HEIGHT,
    PERCEPTION_WIDTH,
    POLICY_MISSION_TIMEOUT_S,
)
from strafer_shared.policy_interface import (
    LoadedPolicy,
    PolicyVariant,
    assemble_observation,
    interpret_action,
    load_policy,
)

from .obs_pipeline import (
    DepthDecodeError,
    body_frame_goal,
    build_raw_obs_dict,
    count_majority_invalid_cells,
    decode_depth_image,
    downsample_depth,
    joint_state_to_wheel_vels,
    l1_clamp_velocity,
)
from .watchdog import WatchdogTimeouts, stale_sources


def _default_infer_period() -> float:
    """Read the policy step period from strafer_shared at call time.

    Indirected through a function (instead of a module-level import)
    so mock-patching ``strafer_shared.constants.POLICY_SIM_DT`` /
    ``POLICY_DECIMATION`` in tests changes the value the node picks up.
    """
    from strafer_shared.constants import POLICY_DECIMATION, POLICY_SIM_DT

    return POLICY_SIM_DT * POLICY_DECIMATION


def _hz(period_s: float) -> str:
    return f"{1.0 / period_s:.2f} Hz" if period_s > 0.0 else "n/a"


# Relative tolerance for calling a recorded and a configured step period the
# same cadence. Any real setpoint move is tens of percent, so this only
# absorbs serialization noise between the two.
_PERIOD_MATCH_REL_TOL = 1e-6


# The L1 velocity clamp defaults to the indoor-safety Nav2 cap (a
# NAV_VEL_SCALE fraction of the chassis maximum) on every lane, matching
# strafer_navigation. Override per-node via the vel_cap_* parameters.
_DEFAULT_VEL_CAP_LINEAR = NAV_LINEAR_VEL
_DEFAULT_VEL_CAP_ANGULAR = NAV_ANGULAR_VEL

# KEEP_LAST depth 1: the reader holds only the newest frame, which is all the
# freshness gate ever wants. It also bounds what reliability can cost — a
# recovered fragment cannot accumulate into a backlog of stale frames, so the
# two settings are independent.
_DEPTH_HISTORY_DEPTH = 1

# A RELIABLE subscriber receives nothing from a BEST_EFFORT publisher, so
# best_effort is the safe default for a lane whose publisher QoS is unverified.
# Both publishers in use resolve RELIABLE: the sim bridge's async camera
# publisher, and realsense2_camera's SYSTEM_DEFAULT image streams (only its
# IMU/HID streams default to SENSOR_DATA).
_DEPTH_RELIABILITY = {
    "best_effort": ReliabilityPolicy.BEST_EFFORT,
    "reliable": ReliabilityPolicy.RELIABLE,
}

# Consumed-frame ages kept for the cadence line's percentiles. Covers a default
# log period at the target rate with headroom, so the reported spread describes
# the window just logged rather than the whole run.
_DEPTH_AGE_WINDOW = 512

# Depth tick semantics for the ``depth_tick_semantics`` parameter.
_TICK_TIMER_REUSE = "timer_reuse"
_TICK_GATED = "gated"
_TICK_SEMANTICS = (_TICK_TIMER_REUSE, _TICK_GATED)

_ACTION_NAME = "navigate_to_pose"
_ACTION_FEEDBACK_TOPIC = f"{_ACTION_NAME}/_action/feedback"


class InferenceNode(Node):
    """DEPTH-variant trained-policy execution node for strafer_direct."""

    def __init__(self, *, parameter_overrides: Optional[list] = None) -> None:
        super().__init__(
            "strafer_inference",
            parameter_overrides=parameter_overrides or [],
        )

        self.declare_parameter("model_path", "")
        self.declare_parameter("policy_variant", "DEPTH")
        self.declare_parameter("infer_period_s", _default_infer_period())
        self.declare_parameter("cmd_vel_topic", "/strafer/cmd_vel")
        self.declare_parameter(
            "active_goal_topic", "/strafer_inference/active_goal"
        )
        self.declare_parameter("active_goal_keepalive_period_s", 1.0)
        self.declare_parameter("depth_topic", "/d555/depth/image_rect_raw")
        self.declare_parameter("subgoal_topic", "/strafer/subgoal")
        self.declare_parameter("imu_topic", "/d555/imu/filtered")
        self.declare_parameter("joint_states_topic", "/strafer/joint_states")
        self.declare_parameter("odom_topic", "/strafer/odom")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("tf_max_age_s", 0.5)
        self.declare_parameter("obs_timeout_s", OBS_TIMEOUT_S)
        self.declare_parameter("depth_timeout_s", DEPTH_TIMEOUT_S)
        self.declare_parameter("path_timeout_s", 1.0)
        self.declare_parameter("vel_cap_linear_m_s", _DEFAULT_VEL_CAP_LINEAR)
        self.declare_parameter("vel_cap_angular_rad_s", _DEFAULT_VEL_CAP_ANGULAR)
        self.declare_parameter("goal_reached_distance_m", GOAL_ARRIVAL_RADIUS_M)
        # The executor budgets policy goals from POLICY_MISSION_TIMEOUT_S, so it
        # does not see an override of this parameter.
        self.declare_parameter("mission_timeout_s", POLICY_MISSION_TIMEOUT_S)
        self.declare_parameter(
            "onnx_providers", [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ],
        )
        self.declare_parameter("onnx_intra_op_threads", 1)
        # "timer_reuse": an inferring tick consumes the newest cached frame
        # whether or not it advanced. "gated": a tick whose frame has not
        # advanced is skipped.
        self.declare_parameter("depth_tick_semantics", _TICK_TIMER_REUSE)
        # Read under "gated" only; "timer_reuse" ticks on the timer alone, so
        # an arrival cannot add an inference above the trained cadence.
        self.declare_parameter("tick_on_depth", True)
        # Periodic cadence/skip summary. 0 disables.
        self.declare_parameter("cadence_log_period_s", 10.0)
        # Read by main(). One per callback group that can block: tick, depth,
        # action server, rclpy's implicit node group (/clock under use_sim_time
        # plus the parameter services), tf2_ros's /tf group. rcl re-anchors a
        # missed ROS_TIME deadline forward instead of catching up, so a /clock
        # callback queued behind the depth take costs the tick a whole step.
        self.declare_parameter("executor_threads", 5)
        self.declare_parameter("depth_reliability", "best_effort")
        # TRT engine-cache knobs (see _resolve_onnx_providers); the path + its
        # default live in inference.yaml, not code.
        self.declare_parameter("trt_engine_cache_enable", False)
        self.declare_parameter("trt_engine_cache_path", "")
        # Operator health check: stays False until the first successful
        # inference. Distinguishes "TRT engine still building" from
        # "wedged" — paired with the cold-start log line in _load_policy_from_param.
        self.declare_parameter("ready", False)
        # Diagnostic obs dump: when set to a path, each assembled obs is written
        # as one JSONL line for offline train↔deploy parity checks. Empty
        # (default) disables it with zero per-tick overhead. The write happens
        # after the cmd_vel publish so it can never delay the control path; a
        # DEPTH variant still writes a full depth vector per line, so it is not
        # for normal missions.
        self.declare_parameter(
            "obs_dump_path",
            "",
            ParameterDescriptor(
                description=(
                    "Diagnostic only. File for assembled-obs JSONL consumed by "
                    "the parity tooling (scripts/obs_parity.py); empty disables. "
                    "Truncated per launch. Do not enable for normal missions."
                )
            ),
        )

        variant_str = self.get_parameter("policy_variant").value
        try:
            self._variant = PolicyVariant[variant_str]
        except KeyError as exc:
            raise ValueError(
                f"policy_variant={variant_str!r} is not a PolicyVariant; "
                f"expected one of {[v.name for v in PolicyVariant]}"
            ) from exc

        # Variant-agnostic feature gating: the depth subscriber, the depth
        # watchdog source, and the goal-shaped obs keys key off what the
        # loaded variant's fields contain rather than a hardcoded DEPTH
        # assumption, so a no-camera / subgoal variant composes without a
        # per-variant branch.
        self._has_depth = any(
            f.key == "depth_image" for f in self._variant.fields
        )
        self._uses_subgoal = any(
            f.key.startswith("subgoal_") for f in self._variant.fields
        )

        self._map_frame: str = self.get_parameter("map_frame").value
        self._base_frame: str = self.get_parameter("base_frame").value

        # Diagnostic obs dump (opened once; line-buffered so each tick's line
        # is durable). Disabled leaves _obs_dump_enabled False so _on_tick and
        # obs assembly do no extra work.
        self._obs_dump_fh = None
        self._obs_dump_enabled = False
        self._last_obs_referent_xy: Optional[tuple[float, float]] = None
        obs_dump_path = str(self.get_parameter("obs_dump_path").value).strip()
        if obs_dump_path:
            try:
                # Truncate per launch (not append): under use_sim_time a relaunch
                # resets t_sim, and concatenating two runs into one file would
                # silently contaminate the sim-time join in the parity gate.
                self._obs_dump_fh = open(obs_dump_path, "w", buffering=1)
                self._obs_dump_enabled = True
                self.get_logger().info(
                    f"Diagnostic obs dump ENABLED → {obs_dump_path} (one JSONL "
                    "line per assembled obs, truncated per launch; do NOT enable "
                    "for normal missions)."
                )
            except OSError as exc:
                self.get_logger().error(
                    f"obs_dump_path={obs_dump_path!r} not writable ({exc}); "
                    "obs dump disabled."
                )

        obs_timeout_s = float(self.get_parameter("obs_timeout_s").value)
        # Env override for slow sim sensor feeds; the yaml default is the
        # real-robot value.
        env_obs_timeout = os.environ.get("STRAFER_OBS_TIMEOUT_S", "")
        if env_obs_timeout:
            obs_timeout_s = float(env_obs_timeout)
            self.get_logger().info(
                f"obs_timeout_s overridden to {obs_timeout_s} via "
                "STRAFER_OBS_TIMEOUT_S"
            )
        depth_timeout_s = float(self.get_parameter("depth_timeout_s").value)
        # Depth gets its own override: the sim bridge publishes depth much
        # slower (~3 Hz) than the other feeds, so the 0.5 s default false-trips.
        # Real-robot bringup leaves it unset.
        env_depth_timeout = os.environ.get("STRAFER_DEPTH_TIMEOUT_S", "")
        if env_depth_timeout:
            depth_timeout_s = float(env_depth_timeout)
            self.get_logger().info(
                f"depth_timeout_s overridden to {depth_timeout_s} via "
                "STRAFER_DEPTH_TIMEOUT_S"
            )
        self._timeouts = WatchdogTimeouts(
            imu=obs_timeout_s,
            joint_states=obs_timeout_s,
            odom=obs_timeout_s,
            depth=depth_timeout_s,
            tf=float(self.get_parameter("tf_max_age_s").value),
            path=float(self.get_parameter("path_timeout_s").value),
        )
        self._vel_cap_linear = float(
            self.get_parameter("vel_cap_linear_m_s").value
        )
        self._vel_cap_angular = float(
            self.get_parameter("vel_cap_angular_rad_s").value
        )
        self._goal_reached_distance_m = float(
            self.get_parameter("goal_reached_distance_m").value
        )
        self._mission_timeout_s = float(
            self.get_parameter("mission_timeout_s").value
        )

        self._last_imu: Optional[Imu] = None
        self._last_imu_rx_t: Optional[float] = None
        self._last_joint_states: Optional[JointState] = None
        self._last_joint_states_rx_t: Optional[float] = None
        self._last_odom: Optional[Odometry] = None
        self._last_odom_rx_t: Optional[float] = None
        self._last_depth_meters: Optional[np.ndarray] = None
        # Validity mask of the cached frame (Z16 only; None for 32FC1), part
        # of the same locked tuple so a reused frame keeps its own mask.
        self._last_depth_valid: Optional[np.ndarray] = None
        self._last_depth_rx_t: Optional[float] = None
        # Publisher stamp of the cached frame, carried alongside it so the age
        # reported at consume time spans the whole path — render to inference —
        # rather than the receive-to-tick leg alone.
        self._last_depth_stamp_s: Optional[float] = None
        # Depth-frame counter (bumped in _on_depth). _last_inferred_depth_seq
        # holds the value consumed by the last policy call, so the two
        # disagreeing is what makes a tick's frame fresh rather than reused;
        # -1 lets the first through. It is written and read only by the tick,
        # so it needs no lock.
        self._depth_seq = 0
        self._last_inferred_depth_seq = -1
        # _on_depth runs in its own callback group, concurrent with the tick.
        # This lock guards the (array, mask, stamp, rx_t, seq) tuple so the tick reads a
        # consistent snapshot; a fresh seq paired with a stale array would
        # silently infer on the wrong frame. Writes replace the array ref
        # (never mutate it), so a snapshotted ref stays valid without a copy.
        self._depth_lock = threading.Lock()
        # Snapshot of _last_depth_meters taken under _depth_lock at the top of
        # each tick; obs assembly reads this, not the live field.
        self._tick_depth_meters: Optional[np.ndarray] = None
        self._tick_depth_valid: Optional[np.ndarray] = None
        # Whether that snapshot carries a frame no policy call has consumed.
        self._tick_depth_fresh = True
        self._last_goal_map: Optional[PoseStamped] = None
        # Count, not a bool: a preempted or cancel-draining goal briefly
        # overlaps its successor, and the exiting goal must not clear
        # goal-source freshness under the newer mission.
        self._active_goal_count = 0
        # Newest accepted goal; a superseded execute aborts. Never
        # cleared, only replaced — a finished successor still supersedes.
        self._current_goal_handle = None
        # Counts mission-end stops; a tick that read an older value
        # publishes nothing in place of its action.
        self._stop_epoch = 0
        self._goal_count_lock = threading.Lock()
        self._last_subgoal_map: Optional[PoseStamped] = None
        self._last_subgoal_rx_t: Optional[float] = None
        self._last_action: np.ndarray = np.zeros(3, dtype=np.float32)

        self._policy_lock = threading.Lock()
        self._policy: Optional[LoadedPolicy] = None
        self._policy_load_error: Optional[str] = None
        self._ready_flag = False

        # Written only by the tick (a MutuallyExclusive group, so serialized)
        # except the _on_depth ones, which are bumped under the depth lock.
        self._counts: dict[str, int] = {
            "ticks_timer": 0,
            "ticks_depth": 0,
            "inferences": 0,
            "infer_fresh": 0,
            "infer_reuse": 0,
            "skip_watchdog": 0,
            "skip_gate": 0,
            "skip_no_policy": 0,
            "skip_obs_none": 0,
            "skip_action_shape": 0,
            "skip_goal_ended": 0,
            "depth_rx": 0,
            "depth_bad_encoding": 0,
            "depth_bad_shape": 0,
            "depth_repeat_content": 0,
            # Z16 frames decoded, and over the full-resolution ones the policy
            # cells scored and those whose block was majority-invalid (forced
            # to the far clamp by the validity mask).
            "depth_z16_rx": 0,
            "depth_z16_cells": 0,
            "depth_z16_cells_majority_invalid": 0,
            "timer_deadline_missed": 0,
        }
        # Z16 cell counts at the previous cadence line, so the logged share
        # describes the window just logged. Read and written by the tick only.
        self._z16_cells_logged = (0, 0)
        self._stale_counts: dict[str, int] = {}
        # The cadence line's window, credited per tick. A tick that sees an
        # active goal adds the sim time since the previous tick to the
        # window's mission time, and its outcome to the window's in-mission
        # counts (keyed as _counts, plus "stale_depth"); an idle tick adds
        # neither, since between missions the node holds at the watchdog by
        # design. A tick that credits no time (before /clock, the first tick
        # with a clock, or a clock gone back) adds no outcome either, so the
        # counts and the time cover the same ticks. Reset at each line.
        # Tick-owned, so unlocked.
        self._cadence_window: Counter[str] = Counter()
        self._cadence_window_mission_s = 0.0
        self._cadence_prev_tick_sim: Optional[float] = None
        # Sim time and depth arrivals at the previous line: depth publishes
        # whether or not a mission runs, so its arrivals are judged over the
        # whole window.
        self._cadence_line_t_sim: Optional[float] = None
        self._cadence_depth_rx_at_line = 0
        self._last_timer_fire_sim: Optional[float] = None
        self._last_depth_digest: Optional[bytes] = None
        # Appended only by the tick, which is serialized, so it needs no lock.
        self._depth_age_s: deque[float] = deque(maxlen=_DEPTH_AGE_WINDOW)
        self._cadence_log_period_s = float(
            self.get_parameter("cadence_log_period_s").value
        )
        self._last_cadence_log_t = time.monotonic()
        self._tick_on_depth = bool(self.get_parameter("tick_on_depth").value)

        semantics = str(
            self.get_parameter("depth_tick_semantics").value
        ).strip().lower()
        if semantics not in _TICK_SEMANTICS:
            raise ValueError(
                f"depth_tick_semantics={semantics!r} is not one of "
                f"{_TICK_SEMANTICS}"
            )
        self._reuse_stale_depth = semantics == _TICK_TIMER_REUSE

        # Small subs + tick share the default mutex group. Depth gets its own
        # group so its ~921 KB deserialize/take runs on a separate executor
        # thread instead of contending for the tick's single serialized slot;
        # the action server lives in its own ReentrantCallbackGroup so a
        # blocking execute_callback does not starve the tick.
        self._default_cb_group = MutuallyExclusiveCallbackGroup()
        self._depth_cb_group = MutuallyExclusiveCallbackGroup()
        self._action_cb_group = ReentrantCallbackGroup()

        cmd_vel_topic = self.get_parameter("cmd_vel_topic").value
        active_goal_topic = self.get_parameter("active_goal_topic").value
        self._active_goal_keepalive_period_s = float(
            self.get_parameter("active_goal_keepalive_period_s").value
        )
        depth_topic = self.get_parameter("depth_topic").value
        imu_topic = self.get_parameter("imu_topic").value
        joint_states_topic = self.get_parameter("joint_states_topic").value
        odom_topic = self.get_parameter("odom_topic").value

        self._cmd_vel_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        # Status telemetry (accepted goal + keep-alive) for the subgoal
        # generator's replan ownership. navigate_to_pose remains the only
        # command channel into this node — nothing subscribes goals here.
        self._active_goal_pub = self.create_publisher(
            PoseStamped, active_goal_topic, 10
        )

        self._imu_sub = self.create_subscription(
            Imu, imu_topic, self._on_imu, 10,
            callback_group=self._default_cb_group,
        )
        self._joint_states_sub = self.create_subscription(
            JointState, joint_states_topic, self._on_joint_states, 10,
            callback_group=self._default_cb_group,
        )
        self._odom_sub = self.create_subscription(
            Odometry, odom_topic, self._on_odom, 10,
            callback_group=self._default_cb_group,
        )
        # Depth is subscribed only when the variant consumes it; a no-camera
        # variant skips the subscriber (and its decode cost) entirely rather
        # than caching frames it never reads.
        self._depth_sub = None
        # Created BEFORE the subscription so a frame arriving during
        # construction can never find a half-built wake handle.
        self._depth_wake = None
        if self._has_depth and self._tick_on_depth and not self._reuse_stale_depth:
            # Default group, not the depth group: the deserialize keeps its
            # own executor slot while the inference stays serialized against
            # the other cached sources.
            self._depth_wake = self.create_guard_condition(
                self._on_depth_tick, callback_group=self._default_cb_group
            )
        if self._has_depth:
            reliability = str(
                self.get_parameter("depth_reliability").value
            ).strip().lower()
            # Env override for the sim lane, whose publisher is known reliable;
            # the yaml default is the real-robot value.
            env_reliability = os.environ.get("STRAFER_DEPTH_RELIABILITY", "")
            if env_reliability:
                reliability = env_reliability.strip().lower()
                self.get_logger().info(
                    f"depth_reliability overridden to {reliability!r} via "
                    "STRAFER_DEPTH_RELIABILITY"
                )
            if reliability not in _DEPTH_RELIABILITY:
                raise ValueError(
                    f"depth_reliability={reliability!r} is not one of "
                    f"{sorted(_DEPTH_RELIABILITY)}"
                )
            depth_qos = QoSProfile(
                reliability=_DEPTH_RELIABILITY[reliability],
                history=HistoryPolicy.KEEP_LAST,
                depth=_DEPTH_HISTORY_DEPTH,
            )
            self._depth_sub = self.create_subscription(
                Image, depth_topic, self._on_depth, depth_qos,
                callback_group=self._depth_cb_group,
            )
        # Subgoal variants follow a rolling subgoal pose that advances
        # every tick. The final goal is not a topic — it arrives through
        # the navigate_to_pose action only.
        self._subgoal_sub = None
        if self._uses_subgoal:
            subgoal_topic = self.get_parameter("subgoal_topic").value
            self._subgoal_sub = self.create_subscription(
                PoseStamped, subgoal_topic, self._on_subgoal, 10,
                callback_group=self._default_cb_group,
            )

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self._load_policy_from_param()

        # Action server is advertised only when a policy is loaded;
        # under strafer_direct selection the autonomy client's
        # wait_for_server then times out and the dispatcher falls back
        # to nav2 for the mission.
        self._action_server: Optional[ActionServer] = None
        if self._policy is not None:
            self._action_server = ActionServer(
                self,
                NavigateToPose,
                _ACTION_NAME,
                execute_callback=self._execute_callback,
                goal_callback=self._goal_callback,
                handle_accepted_callback=self._handle_accepted,
                cancel_callback=self._cancel_callback,
                callback_group=self._action_cb_group,
            )

        infer_period = self._resolve_infer_period()
        self._infer_period_s = infer_period
        self._timer = self.create_timer(
            infer_period, self._on_timer_tick,
            callback_group=self._default_cb_group,
        )

        self.get_logger().info(
            f"strafer_inference node up: variant={self._variant.name} "
            f"tick={infer_period:.4f}s "
            f"vel_cap=({self._vel_cap_linear:.4f} m/s, "
            f"{self._vel_cap_angular:.4f} rad/s) "
            f"policy_loaded={self._policy is not None}"
        )
        self.get_logger().info(
            "cadence: scheduler="
            + (
                "depth-arrival + timer"
                if self._depth_wake is not None
                else ("timer only" if self._has_depth else "timer")
            )
            + f" target={_hz(infer_period)} sim, counters every "
            f"{self._cadence_log_period_s:.0f} s"
        )
        if self._has_depth:
            self.get_logger().info(
                f"depth tick semantics={semantics}: "
                + (
                    "an inferring tick consumes the newest cached frame "
                    "whether or not it advanced, so the reuse is bounded by "
                    f"the depth watchdog at {self._timeouts.depth:.2f} s."
                    if self._reuse_stale_depth
                    else "a tick whose depth frame has not advanced is "
                    "skipped, so the policy steps once per fresh frame."
                )
            )
            if self._reuse_stale_depth and self._tick_on_depth:
                self.get_logger().info(
                    "tick_on_depth is inert under "
                    f"{_TICK_TIMER_REUSE}: the timer is the sole scheduler, "
                    "so an arrival cannot add an inference above the "
                    "trained cadence."
                )

    def _resolve_onnx_providers(self) -> Optional[list]:
        """Build the ORT provider list from ``onnx_providers`` + TRT cache config.

        The ``onnx_providers`` param stays a plain preference list of strings
        (the pre-existing contract). When ``trt_engine_cache_enable`` is set and
        ``trt_engine_cache_path`` is non-empty, the ``TensorrtExecutionProvider``
        entry is upgraded to a ``(name, options)`` tuple carrying
        ``trt_engine_cache_enable`` / ``trt_engine_cache_path`` so the TRT EP
        persists its first engine build across relaunches. ORT accepts the mixed
        string/tuple list; ``load_policy`` forwards it verbatim. Returns ``None``
        when no providers are configured (ORT's session-wide default).
        """
        providers_param = self.get_parameter("onnx_providers").value
        if isinstance(providers_param, str):
            providers = [providers_param]
        else:
            providers = list(providers_param) if providers_param else None
        if not providers:
            return None

        if not bool(self.get_parameter("trt_engine_cache_enable").value):
            return providers
        cache_path = str(self.get_parameter("trt_engine_cache_path").value).strip()
        if not cache_path:
            return providers
        cache_path = os.path.expanduser(cache_path)
        try:
            os.makedirs(cache_path, exist_ok=True)
        except OSError as exc:
            self.get_logger().warning(
                f"trt_engine_cache_path {cache_path!r} not creatable ({exc}); "
                "TRT will rebuild the engine on every launch."
            )
            return providers

        return [
            (
                p,
                {
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": cache_path,
                },
            )
            if p == "TensorrtExecutionProvider"
            else p
            for p in providers
        ]

    def _load_policy_from_param(self) -> None:
        """Load the model artifact pointed at by ``model_path``.

        Empty path or load failure leaves ``self._policy = None`` with
        a recorded error string; the action server is not advertised
        in that state.
        """
        model_path_raw = self.get_parameter("model_path").value
        if not model_path_raw:
            self._policy_load_error = "model_path is empty"
            self.get_logger().error(
                "model_path is empty; refusing to advertise the "
                "navigate_to_pose action server. JetsonRosClient will "
                "see the server as unavailable and must fall back to nav2."
            )
            return

        model_path = Path(model_path_raw)
        if not model_path.is_file():
            self._policy_load_error = f"model_path not found: {model_path}"
            self.get_logger().error(
                f"model_path={model_path} does not exist; refusing to "
                "advertise the navigate_to_pose action server."
            )
            return

        dims_error = self._sidecar_obs_dim_mismatch(model_path)
        if dims_error is not None:
            self._policy_load_error = dims_error
            self.get_logger().error(
                f"{dims_error}; refusing to advertise the navigate_to_pose "
                "action server."
            )
            return

        onnx_providers = self._resolve_onnx_providers()
        # A cache-augmented TRT entry is a (name, options) tuple; unwrap for
        # membership checks / logging.
        provider_names = [
            p[0] if isinstance(p, tuple) else p for p in (onnx_providers or [])
        ]

        # Cold-start surfacing: ONNX Runtime's TRT EP builds the engine
        # on first inference if the engine cache is cold. On Jetson Orin
        # Nano that takes ~90 s for DEPTH_SUBGOAL and looks identical to a
        # wedged node from the outside; log so the operator knows what
        # to expect, then flip the ready param to True after the first
        # successful inference in _on_tick.
        if (
            self._has_depth
            and model_path.suffix == ".onnx"
            and "TensorrtExecutionProvider" in provider_names
        ):
            self.get_logger().info(
                f"TensorRT engine for {model_path} builds on first inference "
                "(~90 s for DEPTH_SUBGOAL on Jetson Orin Nano) when the engine "
                "cache is cold; a warm trt_engine_cache_path skips it. The "
                "`ready` parameter flips to True after the first successful "
                "inference."
            )

        try:
            self._policy = load_policy(
                model_path, self._variant,
                onnx_providers=(
                    onnx_providers if model_path.suffix == ".onnx" else None
                ),
                onnx_intra_op_threads=int(
                    self.get_parameter("onnx_intra_op_threads").value
                ),
            )
            self.get_logger().info(
                f"Loaded policy from {model_path} "
                f"(recurrent={self._policy.is_recurrent})"
            )
            # Active-provider surfacing: ORT silently drops a requested
            # TRT/CUDA EP to CPU when its libs are missing. Log what actually
            # bound so an operator can tell GPU-engaged from CPU-fallback.
            active = getattr(self._policy, "active_providers", None)
            if active is not None:
                self.get_logger().info(
                    f"ONNX Runtime active providers (priority order): {active}"
                )
        except Exception as exc:
            self._policy_load_error = repr(exc)
            self.get_logger().error(
                f"load_policy({model_path}, {self._variant.name}) failed: "
                f"{exc}. Refusing to advertise the navigate_to_pose "
                "action server."
            )

    def _sidecar_obs_dim_mismatch(self, model_path: Path) -> Optional[str]:
        """Error string if the model's ``<stem>.json`` sidecar records an
        obs_dim disagreeing with the loaded variant's, else ``None``.

        A stale-resolution artifact keeps its variant name, so load_policy's
        name check passes and the dim mismatch would otherwise surface only at
        the first inference. No sidecar / no recorded obs_dim is not an error;
        a malformed sidecar degrades to an ``unreadable`` string, never a raise
        (this runs during node construction — a raise would kill the process).
        """
        sidecar = model_path.with_suffix(".json")
        if not sidecar.is_file():
            return None
        try:
            payload = json.loads(sidecar.read_text())
            if not isinstance(payload, dict):
                raise ValueError("expected a JSON object")
            recorded = payload.get("obs_dim")
            recorded = None if recorded is None else int(recorded)
        except (OSError, ValueError, TypeError) as exc:
            return f"sidecar {sidecar} is unreadable: {exc}"
        if recorded is not None and recorded != self._variant.obs_dim:
            return (
                f"sidecar {sidecar} records obs_dim={recorded} but variant "
                f"{self._variant.name} expects {self._variant.obs_dim} — stale "
                "artifact; re-export for the current depth resolution"
            )
        return None

    def _resolve_infer_period(self) -> float:
        """Step period to tick at: the loaded artifact's, else the parameter's.

        ``infer_period_s`` defaults to the cadence the repo trains at *now*,
        which is not necessarily the one the artifact in hand was trained
        against — the artifact's own record wins whenever it carries one. A
        disagreement is a behaviour change no other signal would surface, so it
        is logged rather than resolved quietly. An artifact recording no period
        leaves the parameter untouched, which is every export predating the
        field.
        """
        configured = float(self.get_parameter("infer_period_s").value)
        trained = getattr(self._policy, "trained_period_s", None)
        if trained is None:
            return configured

        trained = float(trained)
        if not math.isclose(
            trained, configured, rel_tol=_PERIOD_MATCH_REL_TOL
        ):
            self.get_logger().warning(
                f"Cadence disagreement: artifact trained at {trained:.6f} s "
                f"({_hz(trained)}), node configured for {configured:.6f} s "
                f"({_hz(configured)}). Ticking at the artifact's period — a "
                "recurrent policy stepped off its trained cadence changes "
                "behaviour with nothing else to log."
            )
        return trained

    # ------------------------------------------------------------------
    # Subscription callbacks
    # ------------------------------------------------------------------

    def _on_imu(self, msg: Imu) -> None:
        self._last_imu = msg
        self._last_imu_rx_t = time.monotonic()

    def _on_joint_states(self, msg: JointState) -> None:
        self._last_joint_states = msg
        self._last_joint_states_rx_t = time.monotonic()

    def _on_odom(self, msg: Odometry) -> None:
        self._last_odom = msg
        self._last_odom_rx_t = time.monotonic()

    def _on_depth(self, msg: Image) -> None:
        # Encoding is detected per frame: 16UC1/mono16 (Z16), from
        # realsense2_camera and the Isaac bridge alike, or 32FC1 (metres).
        try:
            arr, valid = decode_depth_image(
                encoding=msg.encoding,
                data=msg.data,
                height=msg.height,
                width=msg.width,
                step=msg.step,
                is_bigendian=bool(msg.is_bigendian),
            )
        except DepthDecodeError as exc:
            self._counts[
                "depth_bad_encoding"
                if exc.reason == "encoding"
                else "depth_bad_shape"
            ] += 1
            self.get_logger().warning(str(exc))
            return
        # Dropped here, not cached: downsample_depth raises on any other
        # shape, and that raise on the tick would reach the executor. The
        # driver serves its default profile when the pinned one is rejected.
        if arr.shape != (PERCEPTION_HEIGHT, PERCEPTION_WIDTH):
            self._counts["depth_bad_shape"] += 1
            self.get_logger().warning(
                f"Dropping {msg.encoding} depth frame at "
                f"{arr.shape[1]}x{arr.shape[0]}; the policy needs "
                f"{PERCEPTION_WIDTH}x{PERCEPTION_HEIGHT}",
                throttle_duration_sec=5.0,
            )
            return
        # Scored here on the depth thread, not the tick.
        z16_cells = z16_majority_invalid = 0
        if valid is not None:
            z16_cells = DEPTH_HEIGHT * DEPTH_WIDTH
            z16_majority_invalid = count_majority_invalid_cells(valid)
        rx_t = time.monotonic()
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        # Publish the frame as one atomic (array, mask, stamp, rx_t, seq) update so the
        # concurrent tick never pairs a bumped seq with the previous array.
        # Validation/decode above stays outside the lock — only the tuple
        # write is contended.
        with self._depth_lock:
            self._last_depth_meters = arr
            self._last_depth_valid = valid
            self._last_depth_stamp_s = stamp_s
            self._last_depth_rx_t = rx_t
            self._depth_seq += 1
            self._counts["depth_rx"] += 1
            if valid is not None:
                self._counts["depth_z16_rx"] += 1
                self._counts["depth_z16_cells"] += z16_cells
                self._counts[
                    "depth_z16_cells_majority_invalid"
                ] += z16_majority_invalid
        # rclpy re-triggers a guard condition signalled but not handled, so a
        # wake landing mid-inference is not lost.
        if self._depth_wake is not None:
            self._depth_wake.trigger()

    def _on_depth_tick(self) -> None:
        self._on_tick(source="depth")

    def _on_timer_tick(self) -> None:
        self._on_tick(source="timer")

    def _on_subgoal(self, msg: PoseStamped) -> None:
        # Cache only; the rolling subgoal advances every tick and must not
        # drive a hidden-state reset (mission boundaries — new or
        # preempting action goals — own that). The rx time is recorded
        # for the subgoal staleness watchdog source.
        self._last_subgoal_map = msg
        self._last_subgoal_rx_t = time.monotonic()

    # ------------------------------------------------------------------
    # Action server
    # ------------------------------------------------------------------

    @property
    def _goal_active(self) -> bool:
        return self._active_goal_count > 0

    def _goal_callback(self, goal_request):
        del goal_request
        return GoalResponse.ACCEPT

    def _handle_accepted(self, goal_handle) -> None:
        # Newest goal wins: taking ownership makes a superseded execute
        # loop abort, so a goal update is just a new action goal.
        with self._goal_count_lock:
            self._current_goal_handle = goal_handle
        goal_handle.execute()

    def _cancel_callback(self, goal_handle):
        del goal_handle
        return CancelResponse.ACCEPT

    def _superseded(self, goal_handle) -> bool:
        current = self._current_goal_handle
        return current is not None and current is not goal_handle

    def _execute_callback(self, goal_handle):
        if self._policy is None:
            goal_handle.abort()
            return NavigateToPose.Result()

        goal_pose: PoseStamped = goal_handle.request.pose

        # Gate, obs-referent write, and counter bump share one lock (also
        # held by _handle_accepted): otherwise a gated goal could write
        # _last_goal_map after a newer goal's, steering it at the wrong
        # pose.
        with self._goal_count_lock:
            superseded = (
                self._current_goal_handle is not None
                and self._current_goal_handle is not goal_handle
            )
            if not superseded:
                self._last_goal_map = goal_pose
                self._active_goal_count += 1
        if superseded:
            # A newer goal was accepted while this execute task was still
            # queued: abort without touching the live mission's goal pose
            # or hidden state.
            goal_handle.abort()
            return NavigateToPose.Result()

        try:
            # New mission boundary → reset hidden state per recurrent
            # contract trigger 4.1, and zero the last-action term with it:
            # training's action manager zeroes the action at every episode
            # reset.
            with self._policy_lock:
                self._policy.reset()
                self._last_action = np.zeros(3, dtype=np.float32)

            self._active_goal_pub.publish(goal_pose)
            last_keepalive_t = time.monotonic()

            # Deadline on the node clock (sim time under use_sim_time) so
            # a low RTF does not shrink the mission budget; the client's
            # /clock-stall detector handles a frozen clock.
            mission_started = self.get_clock().now()
            feedback = NavigateToPose.Feedback()
            client_seen = False

            while rclpy.ok():
                if goal_handle.is_cancel_requested:
                    self.get_logger().info(
                        "navigate_to_pose canceled by client."
                    )
                    goal_handle.canceled()
                    return NavigateToPose.Result()

                if self._superseded(goal_handle):
                    self.get_logger().info(
                        "navigate_to_pose goal preempted by a newer goal."
                    )
                    goal_handle.abort()
                    return NavigateToPose.Result()

                if self.count_subscribers(_ACTION_FEEDBACK_TOPIC):
                    client_seen = True
                elif client_seen:
                    self.get_logger().warning(
                        "navigate_to_pose client gone; aborting the goal."
                    )
                    goal_handle.abort()
                    return NavigateToPose.Result()

                distance = self._current_goal_distance(goal_pose)
                if distance is not None:
                    feedback.distance_remaining = float(distance)
                    goal_handle.publish_feedback(feedback)
                    if distance <= self._goal_reached_distance_m:
                        goal_handle.succeed()
                        return NavigateToPose.Result()

                now_monotonic = time.monotonic()
                if (
                    now_monotonic - last_keepalive_t
                    >= self._active_goal_keepalive_period_s
                    # Re-checked at publish time: a keep-alive landing
                    # after a preempting goal's accept-publish would
                    # briefly retarget the generator at the old goal.
                    and not self._superseded(goal_handle)
                ):
                    self._active_goal_pub.publish(goal_pose)
                    last_keepalive_t = now_monotonic

                elapsed_s = (
                    self.get_clock().now() - mission_started
                ).nanoseconds * 1e-9
                if elapsed_s > self._mission_timeout_s:
                    self.get_logger().warning(
                        f"navigate_to_pose mission timed out after "
                        f"{self._mission_timeout_s:.1f} s (node clock)"
                    )
                    goal_handle.abort()
                    return NavigateToPose.Result()

                time.sleep(0.05)

            goal_handle.abort()
            return NavigateToPose.Result()
        finally:
            # A tick that read goal state before this stop publishes no
            # action after it.
            with self._goal_count_lock:
                self._active_goal_count -= 1
                # Explicit stop on mission end: consumers hold the last
                # /cmd_vel, so without this the robot keeps the last policy
                # velocity. Skipped on preemption — the successor owns
                # /cmd_vel and a stop would fight its commands.
                if not self._superseded(goal_handle):
                    self._stop_epoch += 1
                    self._cmd_vel_pub.publish(Twist())

    def _current_goal_distance(self, goal_pose: PoseStamped) -> Optional[float]:
        # Distance to the caller's own captured goal, not the shared
        # _last_goal_map: a superseded loop draining for <=50 ms must not
        # evaluate its succeed check against the successor's pose.
        try:
            tf = self._tf_buffer.lookup_transform(
                self._map_frame, self._base_frame, rclpy.time.Time()
            )
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ):
            return None
        dx = goal_pose.pose.position.x - tf.transform.translation.x
        dy = goal_pose.pose.position.y - tf.transform.translation.y
        return float(math.hypot(dx, dy))

    # ------------------------------------------------------------------
    # Inference tick
    # ------------------------------------------------------------------

    def _on_tick(self, *, source: str = "timer") -> None:
        # One clock read serves the deadline count and the mission-time credit.
        now_sim = self.get_clock().now().nanoseconds * 1e-9
        missed = 0
        if source == "timer":
            self._counts["ticks_timer"] += 1
            missed = self._note_timer_deadline(now_sim)
        else:
            self._counts["ticks_depth"] += 1
        self._maybe_log_cadence()

        # Consistent snapshot of the depth tuple (array, mask, stamp, rx_t, seq) under the
        # lock: _on_depth may replace all five concurrently from its own
        # callback group. The rest of the tick reads only these locals plus
        # the tick-owned _last_inferred_depth_seq, so the frame the watchdog,
        # the freshness test, and obs assembly all see is one coherent frame.
        if self._has_depth:
            with self._depth_lock:
                self._tick_depth_meters = self._last_depth_meters
                self._tick_depth_valid = self._last_depth_valid
                depth_stamp_s = self._last_depth_stamp_s
                depth_rx_t = self._last_depth_rx_t
                depth_seq = self._depth_seq
        else:
            self._tick_depth_meters = None
            self._tick_depth_valid = None
            depth_stamp_s = None
            depth_rx_t = None
            depth_seq = self._depth_seq  # 0; unread for a camera-free variant
        self._tick_depth_fresh = depth_seq != self._last_inferred_depth_seq

        # One read, so goal presence and the epoch describe the same moment:
        # otherwise a goal ending between them frees this tick to publish
        # after its stop.
        with self._goal_count_lock:
            goal_active = self._goal_active
            stop_epoch = self._stop_epoch
        # The window takes this tick's outcome only if it took its time.
        in_window = self._credit_mission_time(now_sim, goal_active)
        if missed:
            self._count("timer_deadline_missed", in_window, missed)
        tf_age = self._tf_age_s()
        stale = stale_sources(
            now_monotonic_s=time.monotonic(),
            last_imu_rx_t=self._last_imu_rx_t,
            last_joint_states_rx_t=self._last_joint_states_rx_t,
            last_odom_rx_t=self._last_odom_rx_t,
            last_depth_rx_t=depth_rx_t,
            tf_age_s=tf_age,
            timeouts=self._timeouts,
            depth_enabled=self._has_depth,
            last_subgoal_rx_t=self._last_subgoal_rx_t,
            subgoal_enabled=self._uses_subgoal,
            goal_active=goal_active,
        )
        if stale:
            self._count("skip_watchdog", in_window)
            for src in stale:
                self._stale_counts[src] = self._stale_counts.get(src, 0) + 1
            if in_window and "depth" in stale:
                self._cadence_window["stale_depth"] += 1
            # Live, not the snapshot: if no goal is executing now, the tick
            # takes the idle branch.
            if self._goal_active:
                # A mission is executing but a source is stale — a real
                # fault (e.g. the subgoal stream stopped). Throttled so a
                # persistent stall does not spam at the tick rate.
                self.get_logger().warning(
                    f"Watchdog tripped mid-mission, publishing zero twist: "
                    f"stale={stale}",
                    throttle_duration_sec=1.0,
                )
                self._cmd_vel_pub.publish(Twist())
            else:
                # Idle: publish nothing — /cmd_vel is shared, so between
                # missions it belongs to Nav2 / rotate / teleop.
                self.get_logger().debug(
                    f"Idle, holding cmd_vel; absent sources: {stale}"
                )
            return

        if self._policy is None:
            # Watchdog clean but no model loaded: hold the channel idle
            # (no publish). Action server is unadvertised so no missions
            # arrive here.
            self._count("skip_no_policy", in_window)
            return

        # After the watchdog, so a stale-source zero-twist still preempts and
        # the watchdog's depth timeout is what bounds how long a frame may be
        # reused. Under `gated` an unadvanced frame skips instead, holding the
        # channel with no publish.
        if (
            self._has_depth
            and not self._tick_depth_fresh
            and not self._reuse_stale_depth
        ):
            self._count("skip_gate", in_window)
            return

        obs = self._assemble_observation_or_none()
        if obs is None:
            self._count("skip_obs_none", in_window)
            self._cmd_vel_pub.publish(Twist())
            return

        # Stamp the dump at assembly time, not post-publish: the obs describes
        # the state now, and TRT cold-start can put ~90 ms between here and the
        # publish. Captured only when dumping.
        dump_t_sim = (
            self.get_clock().now().nanoseconds * 1e-9
            if self._obs_dump_enabled
            else 0.0
        )

        t0 = time.monotonic_ns()
        with self._policy_lock:
            action = self._policy(obs)
        t_inference_ns = time.monotonic_ns() - t0
        self._note_inference(t_inference_ns, in_window)

        # The policy call advanced the recurrent hidden state — consume the
        # snapshotted depth frame so a later tick reading the same seq counts
        # as reuse. Records the snapshot seq (the frame obs was built from),
        # not the live counter which a mid-tick _on_depth may have advanced.
        # Recorded even on the shape-error path below (the state advanced
        # regardless); depth variants only, others never read it.
        if self._has_depth:
            self._counts[
                "infer_fresh" if self._tick_depth_fresh else "infer_reuse"
            ] += 1
            self._last_inferred_depth_seq = depth_seq
            self._note_depth_age(depth_stamp_s)

        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] != 3:
            self._count("skip_action_shape", in_window)
            self.get_logger().error(
                f"policy output shape {action.shape} != (3,); "
                "publishing zero twist."
            )
            self._cmd_vel_pub.publish(Twist())
            return

        vx, vy, omega = interpret_action(action)
        vx, vy, omega = l1_clamp_velocity(
            vx, vy, omega,
            vel_cap_linear_m_s=self._vel_cap_linear,
            vel_cap_angular_rad_s=self._vel_cap_angular,
        )
        twist = Twist()
        twist.linear.x = vx
        twist.linear.y = vy
        twist.angular.z = omega
        with self._goal_count_lock:
            goal_ended = self._stop_epoch != stop_epoch
            if not goal_ended:
                self._last_action = action
                self._cmd_vel_pub.publish(twist)
        if goal_ended:
            # The goal this action was for has ended and published its stop;
            # this tick leaves that stop as the last command.
            self._count("skip_goal_ended", in_window)

        # Diagnostic dump strictly after the publish so it cannot delay control.
        if self._obs_dump_enabled:
            self._dump_obs(obs, dump_t_sim)

        if not self._ready_flag:
            self._ready_flag = True
            self.set_parameters(
                [Parameter("ready", Parameter.Type.BOOL, True)]
            )
            self.get_logger().info(
                f"strafer_inference ready (first inference complete, "
                f"t={t_inference_ns / 1e6:.2f} ms)."
            )

        if self.get_logger().get_effective_level() <= 10:  # DEBUG
            self._log_obs_summary(obs, action, t_inference_ns)

    # ------------------------------------------------------------------
    # Cadence accounting
    # ------------------------------------------------------------------

    def _count(self, key: str, in_window: bool, n: int = 1) -> None:
        """Bump a tick-owned total, and the cadence window's in-mission count
        with it when the tick's time was credited to the window."""
        self._counts[key] += n
        if in_window:
            self._cadence_window[key] += n

    def _credit_mission_time(self, now_sim: float, in_mission: bool) -> bool:
        """Add the sim time since the previous tick to the window's mission
        time when this tick saw an active goal, and return whether it did.

        A tick before /clock (sim time 0) neither credits nor becomes the
        previous tick. The first tick with a clock, and a tick whose clock
        went back, have no interval to credit.
        """
        if now_sim <= 0.0:
            return False
        prev = self._cadence_prev_tick_sim
        self._cadence_prev_tick_sim = now_sim
        if in_mission and prev is not None and now_sim >= prev:
            self._cadence_window_mission_s += now_sim - prev
            return True
        return False

    def _note_timer_deadline(self, now_sim: float) -> int:
        """Return the sim-time periods the timer skipped between two fires.

        rcl re-anchors a ROS_TIME timer forward past `now` rather than
        catching up, so a delayed callback loses those ticks outright. A fire
        before /clock (sim time 0) neither counts nor becomes the previous
        fire, so the first fire with a clock misses nothing.
        """
        if now_sim <= 0.0:
            return 0
        prev = self._last_timer_fire_sim
        self._last_timer_fire_sim = now_sim
        if prev is None or self._infer_period_s <= 0.0:
            return 0
        periods = round((now_sim - prev) / self._infer_period_s)
        return periods - 1 if periods > 1 else 0

    def _note_inference(self, t_inference_ns: int, in_window: bool) -> None:
        """Count one inference, into the window too when its tick's time
        was credited."""
        self._count("inferences", in_window)
        self._t_inference_ns_last = t_inference_ns

    def _note_depth_content(self, depth_flat_meters: np.ndarray) -> None:
        """Count consecutive *fresh* frames carrying a bit-identical depth block.

        Freshness keys on the message counter, so a publisher that stamps
        faster than it renders advances it with duplicate pixels. Reused
        frames are excluded by the caller: they repeat by construction, and
        counting them would read as publisher duplication.
        """
        digest = hashlib.blake2b(
            depth_flat_meters.tobytes(), digest_size=16
        ).digest()
        if digest == self._last_depth_digest:
            self._counts["depth_repeat_content"] += 1
        self._last_depth_digest = digest

    def _note_depth_age(self, stamp_s: Optional[float]) -> None:
        """Record how old the just-consumed frame was, publisher stamp to now.

        Under ``use_sim_time`` both ends are sim seconds, so the figure is
        comparable across the rig's varying RTF. A zero stamp (unstamped
        publisher) or a clock still at zero (no ``/clock`` yet) has no age to
        report.
        """
        if not stamp_s:
            return
        now_sim = self.get_clock().now().nanoseconds * 1e-9
        if now_sim <= 0.0:
            return
        self._depth_age_s.append(now_sim - stamp_s)

    def _depth_age_summary(self) -> str:
        if not self._depth_age_s:
            return "n/a"
        ages = np.fromiter(self._depth_age_s, dtype=np.float64)
        p50, p95 = np.percentile(ages, (50.0, 95.0))
        return (
            f"p50={p50:.3f} p95={p95:.3f} max={ages.max():.3f} s sim "
            f"n={ages.size}"
        )

    def _z16_window_share(self, counts: dict[str, int]) -> str:
        """Share of Z16 policy cells forced to the far clamp by the validity
        mask since the previous cadence line. Appended last on that line so
        existing readers of it are undisturbed. *counts* is the line's one
        snapshot of _counts, taken under the depth lock: _on_depth bumps both
        cell counts together under it."""
        cells = counts["depth_z16_cells"]
        invalid = counts["depth_z16_cells_majority_invalid"]
        prev_cells, prev_invalid = self._z16_cells_logged
        self._z16_cells_logged = (cells, invalid)
        window = cells - prev_cells
        if window <= 0:
            return "n/a"
        frames = window // (DEPTH_HEIGHT * DEPTH_WIDTH)
        return (
            f"{100.0 * (invalid - prev_invalid) / window:.1f}% over "
            f"{frames} frames since the last line"
        )

    def _maybe_log_cadence(self) -> None:
        if self._cadence_log_period_s <= 0.0:
            return
        if self._cadence_line_t_sim is None:
            # The first window opens at the first tick with a clock: a gated
            # tick_on_depth node can tick before /clock reaches it.
            now_sim = self.get_clock().now().nanoseconds * 1e-9
            if now_sim > 0.0:
                self._cadence_line_t_sim = now_sim
                with self._depth_lock:
                    self._cadence_depth_rx_at_line = self._counts["depth_rx"]
            return
        now = time.monotonic()
        if now - self._last_cadence_log_t < self._cadence_log_period_s:
            return
        self._last_cadence_log_t = now
        now_sim = self.get_clock().now().nanoseconds * 1e-9

        # One snapshot, so the printed totals, the window's depth arrivals and
        # the next line's baseline agree with each other.
        with self._depth_lock:
            c = dict(self._counts)
        w = self._cadence_window
        mission_s = self._cadence_window_mission_s
        # The rate is this line's window: its in-mission inferences over its
        # mission time. The counters below it stay totals since start, which
        # readers difference between consecutive lines.
        rate = w["inferences"] / mission_s if mission_s > 0.0 else float("nan")
        window_sim = max(0.0, now_sim - self._cadence_line_t_sim)
        depth_rx_since = c["depth_rx"] - self._cadence_depth_rx_at_line
        self._cadence_window = Counter()
        self._cadence_window_mission_s = 0.0
        self._cadence_line_t_sim = now_sim
        self._cadence_depth_rx_at_line = c["depth_rx"]
        target = 1.0 / self._infer_period_s if self._infer_period_s > 0.0 else 0.0
        stale = " ".join(
            f"{k}={v}" for k, v in sorted(self._stale_counts.items())
        ) or "none"
        # Against the fresh count, not every inference: a reused frame was
        # already counted when it first arrived, and reuse can put the
        # inference count above depth_rx entirely.
        unconsumed = c["depth_rx"] - c["infer_fresh"] if self._has_depth else 0
        split = (
            f" (fresh={c['infer_fresh']} reuse={c['infer_reuse']})"
            if self._has_depth
            else ""
        )
        self.get_logger().info(
            f"cadence: {rate:.2f} Hz sim (target {target:.2f}) over "
            f"{mission_s:.1f} s sim in missions since the last line | "
            f"totals since start: ticks timer={c['ticks_timer']} "
            f"depth={c['ticks_depth']} | inferences={c['inferences']}{split} | "
            f"skips watchdog={c['skip_watchdog']} gate={c['skip_gate']} "
            f"obs_none={c['skip_obs_none']} no_policy={c['skip_no_policy']} "
            f"action_shape={c['skip_action_shape']} "
            f"goal_ended={c['skip_goal_ended']} | "
            f"depth rx={c['depth_rx']} unconsumed={unconsumed} "
            f"repeat_content={c['depth_repeat_content']} "
            f"bad_encoding={c['depth_bad_encoding']} "
            f"bad_shape={c['depth_bad_shape']} | "
            f"latest depth_age {self._depth_age_summary()} | "
            f"timer_deadline_missed={c['timer_deadline_missed']} | "
            f"stale_sources[{stale}] | "
            f"z16 frames={c['depth_z16_rx']} "
            f"majority_invalid_cells={self._z16_window_share(c)}"
        )

        # Judged, and attributed, on this line's window alone, so one idle gap
        # cannot hold it on for the rest of the session; the attribution reads
        # only the window's in-mission counts.
        if mission_s >= 2.0 and target > 0.0 and rate < 0.9 * target:
            # Depth publishes whether or not a mission runs, so arrivals are
            # judged over the whole window, not only its time in missions.
            expected = window_sim * target
            # Under reuse the inference rate follows the timer, so a low
            # arrival count is not itself a shortfall: depth owns one only
            # when it went missing long enough to hold mission ticks at the
            # watchdog.
            depth_owns = (
                w["stale_depth"] > 0
                if self._reuse_stale_depth
                else depth_rx_since < 0.9 * expected
            )
            if self._has_depth and depth_owns:
                owner = (
                    f"the depth transport: {depth_rx_since} of "
                    f"~{expected:.0f} published frames reached this node "
                    f"since the last line (depth_reliability="
                    f"{self.get_parameter('depth_reliability').value!r}, "
                    f"history depth=1), stale_depth_ticks="
                    f"{w['stale_depth']} in missions"
                )
            else:
                owner = (
                    "this node: ticks did not reach the policy at the target "
                    f"rate (gate={w['skip_gate']} "
                    f"watchdog={w['skip_watchdog']} "
                    f"obs_none={w['skip_obs_none']} "
                    f"timer_deadline_missed={w['timer_deadline_missed']}, "
                    "counted in missions since the last line)"
                )
            self.get_logger().warning(
                f"CADENCE SHORTFALL: {rate:.2f} Hz sim against a "
                f"{target:.2f} Hz training cadence "
                f"({100.0 * rate / target:.0f}%) over {mission_s:.1f} s sim in "
                f"missions since the last line. Attributable to {owner}.",
                throttle_duration_sec=30.0,
            )

    def _assemble_observation_or_none(self) -> Optional[np.ndarray]:
        # The obs referent is the rolling subgoal for subgoal variants, the
        # final goal otherwise. Depth is required only when the variant has
        # a depth field.
        referent = (
            self._last_subgoal_map if self._uses_subgoal else self._last_goal_map
        )
        if (
            self._last_imu is None
            or self._last_joint_states is None
            or self._last_odom is None
            or referent is None
            or (self._has_depth and self._tick_depth_meters is None)
        ):
            return None

        try:
            tf = self._tf_buffer.lookup_transform(
                self._map_frame, self._base_frame, rclpy.time.Time()
            )
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ) as exc:
            self.get_logger().debug(f"TF lookup failed: {exc}")
            return None

        base_in_map_xy = (
            tf.transform.translation.x,
            tf.transform.translation.y,
        )
        rot = tf.transform.rotation

        ref_pos = referent.pose.position
        if self._obs_dump_enabled:
            self._last_obs_referent_xy = (float(ref_pos.x), float(ref_pos.y))
        ref_rel, ref_dist, ref_head = body_frame_goal(
            goal_map_xy=(ref_pos.x, ref_pos.y),
            base_in_map_xy=base_in_map_xy,
            base_in_map_quat=(rot.x, rot.y, rot.z, rot.w),
        )

        try:
            wheel_vels = joint_state_to_wheel_vels(
                list(self._last_joint_states.name),
                list(self._last_joint_states.velocity),
            )
        except (KeyError, ValueError) as exc:
            self.get_logger().warning(f"JointState parse failed: {exc}")
            return None

        # The tick's coherent snapshot, not the live field a concurrent
        # _on_depth may be replacing.
        depth_flat_meters = (
            downsample_depth(
                self._tick_depth_meters, valid_mask=self._tick_depth_valid
            )
            if self._has_depth
            else None
        )
        if depth_flat_meters is not None and self._tick_depth_fresh:
            self._note_depth_content(depth_flat_meters)

        imu = self._last_imu
        odom = self._last_odom

        raw = build_raw_obs_dict(
            variant=self._variant,
            imu_accel=(
                imu.linear_acceleration.x,
                imu.linear_acceleration.y,
                imu.linear_acceleration.z,
            ),
            imu_gyro=(
                imu.angular_velocity.x,
                imu.angular_velocity.y,
                imu.angular_velocity.z,
            ),
            wheel_vels_rad_s=wheel_vels,
            goal_relative_xy=ref_rel,
            goal_distance=ref_dist,
            goal_heading_to_goal=ref_head,
            body_velocity_xy=(
                odom.twist.twist.linear.x,
                odom.twist.twist.linear.y,
            ),
            last_action=self._last_action,
            depth_flat_meters=depth_flat_meters,
        )
        return assemble_observation(raw, self._variant)

    def _tf_age_s(self) -> Optional[float]:
        try:
            tf = self._tf_buffer.lookup_transform(
                self._map_frame, self._base_frame, rclpy.time.Time()
            )
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ):
            return None
        stamp = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
        now = self.get_clock().now().nanoseconds * 1e-9
        return max(0.0, now - stamp)

    def _dump_obs(self, obs: np.ndarray, t_sim: float) -> None:
        # One JSONL line per assembled obs (t_sim = node clock = sim time under
        # use_sim_time, captured at assembly). Full variant vector, never
        # truncated. A write failure is logged (throttled) but never propagates
        # into the control path.
        if self._obs_dump_fh is None:
            return
        ref = self._last_obs_referent_xy
        record = {
            "t_sim": t_sim,
            "variant": self._variant.name,
            "obs": np.asarray(obs, dtype=np.float32).tolist(),
            "referent": (
                {"x": ref[0], "y": ref[1], "frame": self._map_frame}
                if ref is not None
                else None
            ),
        }
        try:
            self._obs_dump_fh.write(json.dumps(record) + "\n")
        except (OSError, ValueError) as exc:
            self.get_logger().warning(
                f"obs dump write failed: {exc}", throttle_duration_sec=5.0
            )

    def _log_obs_summary(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        t_inference_ns: int,
    ) -> None:
        digest = hashlib.sha1(obs.tobytes()).hexdigest()[:12]
        depth_stats = ""
        if self._has_depth:
            offset = sum(
                f.dims for f in self._variant.fields if f.key != "depth_image"
            )
            depth_slice = obs[offset:]
            depth_stats = (
                f"depth_mean={float(depth_slice.mean()):.4f} "
                f"depth_min={float(depth_slice.min()):.4f} "
            )
        self.get_logger().debug(
            f"obs_summary hash={digest} dim={obs.shape[0]} "
            f"{depth_stats}"
            f"action={np.array2string(action, precision=4)} "
            f"t_inference_ns={t_inference_ns}"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    # CLI / launch parameter overrides come through rclpy.init's argv
    # parser and are picked up automatically by the Node constructor.
    node = InferenceNode()
    executor = MultiThreadedExecutor(
        num_threads=max(1, int(node.get_parameter("executor_threads").value))
    )
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
