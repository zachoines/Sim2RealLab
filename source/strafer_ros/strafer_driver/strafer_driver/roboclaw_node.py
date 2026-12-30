"""RoboClaw driver node for the Strafer mecanum robot.

Bridges ROS2 and hardware:
  - Subscribes to ``/strafer/cmd_vel`` (Twist) and converts to per-wheel
    motor commands via ``strafer_shared.mecanum_kinematics``.
  - Publishes ``/strafer/joint_states`` (JointState) at 50 Hz from encoders.
  - Publishes ``/strafer/odom`` (Odometry) at 50 Hz from wheel odometry.
  - Broadcasts ``odom`` -> ``base_link`` TF at 50 Hz.
  - Publishes ``/diagnostics`` with connection state and error counts.

Threading model: single-threaded executor.  The 50 Hz timer callback handles
ALL serial I/O.  The ``cmd_vel`` subscription callback only stores the latest
Twist -- no serial I/O in the callback.

Port fence: the node drives only ports that answered a RoboClaw address probe,
at startup and on every reconnect, and detects controllers on
``/dev/roboclaw*`` only, at startup and again when a reconnect fails.  If at
startup either controller is not found, or both resolve to one device, it logs
why and exits non-zero; the address probe is all it has sent.
``driver.launch.py`` shuts its launch down when the node exits.

ALL constants from ``strafer_shared.constants``.
ALL kinematics from ``strafer_shared.mecanum_kinematics``.
Do NOT apply ``WHEEL_AXIS_SIGNS`` in this node -- the kinematics functions
handle sign correction internally.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import Twist, TransformStamped, Quaternion
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from diagnostic_msgs.msg import DiagnosticStatus, KeyValue
from tf2_ros import TransformBroadcaster

from strafer_shared.constants import (
    ROBOCLAW_FRONT_ADDRESS,
    ROBOCLAW_REAR_ADDRESS,
    ROBOCLAW_BAUD_RATE,
    ROBOCLAW_FRONT_PORT,
    ROBOCLAW_REAR_PORT,
    ROBOCLAW_PID_P,
    ROBOCLAW_PID_I,
    ROBOCLAW_PID_D,
    ROBOCLAW_QPPS,
    ENCODER_TICKS_TO_RADIANS,
    MAX_ANGULAR_VEL,
    MAX_LINEAR_VEL,
    WHEEL_JOINT_NAMES,
)
from strafer_shared.mecanum_kinematics import (
    l1_clamp_twist,
    twist_to_wheel_velocities,
    wheel_vels_to_ticks_per_sec,
    encoder_ticks_to_body_velocity,
)

from strafer_driver.roboclaw_interface import (
    RoboClawInterface,
    RoboClawError,
    detect_roboclaws,
    is_udev_roboclaw_port,
    probe_address,
    same_device,
)

# Watchdog timeout: stop motors if no cmd_vel received within this period.
WATCHDOG_TIMEOUT_SEC = 0.5

# Velocity watchdog: reject cmd_vel exceeding this factor of the max.
# Guards against a runaway planner/controller commanding dangerous speeds.
VELOCITY_WATCHDOG_MULTIPLIER = 1.2
VELOCITY_WATCHDOG_LINEAR_MAX = MAX_LINEAR_VEL * VELOCITY_WATCHDOG_MULTIPLIER
VELOCITY_WATCHDOG_ANGULAR_MAX = MAX_ANGULAR_VEL * VELOCITY_WATCHDOG_MULTIPLIER

# After this many consecutive serial failures, go into error state.
MAX_CONSECUTIVE_FAILURES = 10

# Reconnect interval when in error state.
RECONNECT_INTERVAL_SEC = 2.0


class PortFenceError(RuntimeError):
    """The node refused to start: a port it would write to is not a verified RoboClaw."""


class RoboClawNode(Node):
    """ROS2 driver node for two RoboClaw motor controllers."""

    def __init__(self) -> None:
        super().__init__("roboclaw_node")

        # ------------------------------------------------------------------
        # Parameters
        # ------------------------------------------------------------------
        self.declare_parameter("front_port", ROBOCLAW_FRONT_PORT)
        self.declare_parameter("rear_port", ROBOCLAW_REAR_PORT)
        self.declare_parameter("baud_rate", ROBOCLAW_BAUD_RATE)
        self.declare_parameter("publish_rate", 50.0)
        self.declare_parameter("auto_detect", True)
        # Bench-only: admit configured ports that are not /dev/roboclaw* names.
        # A port must still answer the address probe before anything else is
        # written to it.
        self.declare_parameter("allow_unverified_ports", False)

        front_port = self.get_parameter("front_port").get_parameter_value().string_value
        rear_port = self.get_parameter("rear_port").get_parameter_value().string_value
        baud_rate = self.get_parameter("baud_rate").get_parameter_value().integer_value
        publish_rate = (
            self.get_parameter("publish_rate").get_parameter_value().double_value
        )
        auto_detect = self.get_parameter("auto_detect").get_parameter_value().bool_value
        allow_unverified = (
            self.get_parameter("allow_unverified_ports").get_parameter_value().bool_value
        )

        # ------------------------------------------------------------------
        # Port fence: every port opened below has answered an address probe
        # ------------------------------------------------------------------
        if auto_detect:
            self.get_logger().info("Auto-detecting RoboClaw ports on /dev/roboclaw*...")
            detected = detect_roboclaws(
                ROBOCLAW_FRONT_ADDRESS,
                ROBOCLAW_REAR_ADDRESS,
                baud_rate=baud_rate,
            )
            missing = [
                addr
                for addr in (ROBOCLAW_FRONT_ADDRESS, ROBOCLAW_REAR_ADDRESS)
                if addr not in detected
            ]
            if missing:
                self._refuse(
                    f"Auto-detect: found {len(detected)}/2 controllers on "
                    f"/dev/roboclaw* ({_describe(detected.items())}). Missing "
                    f"addresses: {', '.join(f'0x{a:02X}' for a in missing)}. "
                    "Refusing to start; only the address probe was sent."
                )
            front_port = detected[ROBOCLAW_FRONT_ADDRESS]
            rear_port = detected[ROBOCLAW_REAR_ADDRESS]
            if same_device(front_port, rear_port):
                self._refuse(
                    f"Auto-detect: both addresses answered on one device "
                    f"({_describe(detected.items())}); each controller needs its own "
                    "port. Refusing to start; only the address probe was sent."
                )
            self.get_logger().info(
                f"Auto-detect: front (0x{ROBOCLAW_FRONT_ADDRESS:02X}) -> {front_port}, "
                f"rear (0x{ROBOCLAW_REAR_ADDRESS:02X}) -> {rear_port}"
            )
        else:
            configured = [
                (ROBOCLAW_FRONT_ADDRESS, front_port),
                (ROBOCLAW_REAR_ADDRESS, rear_port),
            ]
            if same_device(front_port, rear_port):
                self._refuse(
                    f"front_port and rear_port name one device ({front_port}, "
                    f"{rear_port}); each controller needs its own port. Refusing to "
                    "start; no port was opened."
                )
            unverified = [p for _, p in configured if not is_udev_roboclaw_port(p)]
            if unverified and not allow_unverified:
                self._refuse(
                    f"Not /dev/roboclaw* names (99-strafer.rules): {', '.join(unverified)}; "
                    "allow_unverified_ports is false. Refusing to start; no port was opened."
                )
            if unverified:
                self.get_logger().warn(
                    f"allow_unverified_ports: probing {', '.join(unverified)}, "
                    "which are not /dev/roboclaw* names."
                )
            silent = [
                (addr, port)
                for addr, port in configured
                if not probe_address(port, addr, baud_rate)
            ]
            if silent:
                self._refuse(
                    f"No RoboClaw answered the address probe at {_describe(silent)}. "
                    "Refusing to start; nothing beyond the probe was written."
                )

        self.get_logger().info(
            f"RoboClawNode starting: front={front_port} rear={rear_port} "
            f"baud={baud_rate} rate={publish_rate}Hz"
        )

        # ------------------------------------------------------------------
        # RoboClaw interfaces
        # ------------------------------------------------------------------
        self._front = RoboClawInterface(front_port, ROBOCLAW_FRONT_ADDRESS, baud_rate)
        self._rear = RoboClawInterface(rear_port, ROBOCLAW_REAR_ADDRESS, baud_rate)
        self._auto_detect = auto_detect

        try:
            self._front.open()
            self.get_logger().info(f"Front RoboClaw opened on {front_port}")
            self._configure_pid(self._front, "Front")
        except Exception as e:
            self.get_logger().error(f"Failed to open front RoboClaw: {e}")

        try:
            self._rear.open()
            self.get_logger().info(f"Rear RoboClaw opened on {rear_port}")
            self._configure_pid(self._rear, "Rear")
        except Exception as e:
            self.get_logger().error(f"Failed to open rear RoboClaw: {e}")

        # ------------------------------------------------------------------
        # State
        # ------------------------------------------------------------------
        self._latest_twist = Twist()  # zero velocity
        self._last_cmd_vel_time = self.get_clock().now()
        self._watchdog_active = False
        # The start of a tick that came more than the watchdog window after the one before
        # it. The first cmd_vel taken after such a stall waited through it and is dropped.
        self._last_tick_start: float | None = None
        self._stall_end: float | None = None

        # Odometry integration (in odom frame)
        self._odom_x = 0.0
        self._odom_y = 0.0
        self._odom_theta = 0.0
        self._last_odom_time: float | None = None

        # Error tracking
        self._consecutive_failures = 0
        self._total_errors = 0
        self._last_success_time = time.monotonic()
        self._in_error_state = False
        self._last_reconnect_time = 0.0

        # The gains written above are read back, as after a reconnect. Until both controllers
        # hold them the driver stays in its error state, whose reconnect re-applies and reads
        # them back every 2 s, so nothing drives on a controller's saved gains.
        if not (self._gains_hold(self._front, "Front") and self._gains_hold(self._rear, "Rear")):
            self.get_logger().error("Gains not confirmed at startup -- holding in error state.")
            self._in_error_state = True

        # ------------------------------------------------------------------
        # Publishers
        # ------------------------------------------------------------------
        self._joint_pub = self.create_publisher(JointState, "/strafer/joint_states", 10)
        self._odom_pub = self.create_publisher(Odometry, "/strafer/odom", 10)
        self._diag_pub = self.create_publisher(DiagnosticStatus, "/diagnostics", 10)

        # TF broadcaster
        self._tf_broadcaster = TransformBroadcaster(self)

        # ------------------------------------------------------------------
        # Subscriber
        # ------------------------------------------------------------------
        self._cmd_vel_sub = self.create_subscription(
            Twist,
            "/strafer/cmd_vel",
            self._cmd_vel_callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE),
        )

        # ------------------------------------------------------------------
        # Timer (main control loop)
        # ------------------------------------------------------------------
        timer_period = 1.0 / publish_rate
        self._timer = self.create_timer(timer_period, self._timer_callback)

        self.get_logger().info("RoboClawNode ready.")

    # ==================================================================
    # Subscription callback (lightweight -- no serial I/O)
    # ==================================================================

    def _cmd_vel_callback(self, msg: Twist) -> None:
        """Store the latest Twist. Serial I/O happens in the timer.

        A Twist carries no stamp, so its age is counted from this take. After a stall of
        the executor the overdue tick runs first, and the message taken next waited
        through the stall: it is dropped, so it cannot re-arm a stopped drive.
        """
        if self._stall_end is not None:
            self._stall_end = None
            return
        self._latest_twist = msg
        self._last_cmd_vel_time = self.get_clock().now()
        self._watchdog_active = False

    def _refuse(self, reason: str) -> None:
        """Log *reason* and raise PortFenceError, before any port is opened to drive."""
        self.get_logger().error(reason)
        # Node's own teardown: this class's destroy_node stops motors on
        # interfaces that do not exist yet.
        super().destroy_node()
        raise PortFenceError(reason)

    def _configure_pid(self, rc: RoboClawInterface, label: str) -> None:
        """Set velocity PID on both motors of a controller.

        Called at startup and after a reconnect, so the values are in RAM.
        """
        p, i, d, qpps = ROBOCLAW_PID_P, ROBOCLAW_PID_I, ROBOCLAW_PID_D, ROBOCLAW_QPPS
        try:
            rc.set_velocity_pid_m1(p, i, d, qpps)
            rc.set_velocity_pid_m2(p, i, d, qpps)
            self.get_logger().info(
                f"{label} PID set: P={p} I={i} D={d} QPPS={qpps}"
            )
        except Exception as e:
            self.get_logger().error(f"{label} PID config failed: {e}")

    # ==================================================================
    # Timer callback (all serial I/O)
    # ==================================================================

    def _timer_callback(self) -> None:
        """50 Hz control loop: send commands, read encoders, publish."""
        now = self.get_clock().now()
        tick_start = time.monotonic()
        if (
            self._last_tick_start is not None
            and tick_start - self._last_tick_start > WATCHDOG_TIMEOUT_SEC
        ):
            self._stall_end = tick_start
        elif (
            self._stall_end is not None
            and tick_start - self._stall_end > WATCHDOG_TIMEOUT_SEC
        ):
            # Nothing waited through the stall. The mark is kept until then, not reset by
            # the next tick: rcl schedules ticks on the period grid, so a catch-up tick can
            # run milliseconds after the overdue one and before the waiting message is taken.
            self._stall_end = None
        self._last_tick_start = tick_start

        # ------------------------------------------------------------------
        # Error state: attempt reconnect periodically
        # ------------------------------------------------------------------
        if self._in_error_state:
            mono_now = time.monotonic()
            if mono_now - self._last_reconnect_time >= RECONNECT_INTERVAL_SEC:
                self._last_reconnect_time = mono_now
                self.get_logger().warn("Attempting RoboClaw reconnect...")
                front_ok = self._front.reconnect()
                rear_ok = self._rear.reconnect()
                if not (front_ok and rear_ok) and self._auto_detect:
                    front_ok = rear_ok = self._redetect()
                if front_ok and rear_ok:
                    # A power cycle reloads each controller's saved gains, so the
                    # driver's gains go back on, and are read back, before it drives again.
                    self._configure_pid(self._front, "Front")
                    self._configure_pid(self._rear, "Rear")
                    if self._gains_hold(self._front, "Front") and self._gains_hold(
                        self._rear, "Rear"
                    ):
                        self.get_logger().info("RoboClaw reconnected successfully.")
                        self._in_error_state = False
                        self._consecutive_failures = 0
                        self._last_success_time = time.monotonic()
                else:
                    self.get_logger().error("Reconnect failed.")
            self._publish_diagnostics()
            return

        # ------------------------------------------------------------------
        # Watchdog: stop motors if no cmd_vel within timeout
        # ------------------------------------------------------------------
        time_since_cmd = (now - self._last_cmd_vel_time).nanoseconds / 1e9
        if time_since_cmd > WATCHDOG_TIMEOUT_SEC:
            if not self._watchdog_active:
                self.get_logger().warn(
                    f"No cmd_vel for {time_since_cmd:.2f}s -- stopping motors."
                )
                self._watchdog_active = True
            twist = Twist()  # zero velocity
        else:
            twist = self._latest_twist

        # Velocity magnitude check: if the commanded velocity exceeds safe
        # limits (e.g. runaway controller), zero motors and log.
        linear_mag = math.sqrt(twist.linear.x ** 2 + twist.linear.y ** 2)
        if (
            linear_mag > VELOCITY_WATCHDOG_LINEAR_MAX
            or abs(twist.angular.z) > VELOCITY_WATCHDOG_ANGULAR_MAX
        ):
            self.get_logger().error(
                f"Velocity watchdog tripped: |v|={linear_mag:.2f} m/s "
                f"|w|={twist.angular.z:.2f} rad/s exceeds safe limit -- "
                "zeroing motors."
            )
            twist = Twist()

        # ------------------------------------------------------------------
        # Convert Twist -> per-wheel ticks/sec
        # ------------------------------------------------------------------
        # A twist that asks a wheel for more than its rated speed is slowed as a
        # whole, as in the simulator: cutting that wheel alone bends the curve.
        vx, vy, omega = l1_clamp_twist(
            twist.linear.x, twist.linear.y, twist.angular.z,
            vel_cap_linear_m_s=MAX_LINEAR_VEL,
            vel_cap_angular_rad_s=MAX_ANGULAR_VEL,
        )
        wheel_vels_rad = twist_to_wheel_velocities(vx, vy, omega)
        wheel_ticks = wheel_vels_to_ticks_per_sec(wheel_vels_rad)
        # wheel_ticks: [FL, FR, RL, RR]

        # ------------------------------------------------------------------
        # Send motor commands
        # ------------------------------------------------------------------
        try:
            self._front.drive_m1m2_speed(
                int(round(wheel_ticks[0])),  # FL = M1
                int(round(wheel_ticks[1])),  # FR = M2
            )
            self._rear.drive_m1m2_speed(
                int(round(wheel_ticks[2])),  # RL = M1
                int(round(wheel_ticks[3])),  # RR = M2
            )
        except (RoboClawError, Exception) as e:
            self._handle_serial_failure(f"Motor command failed: {e}")
            return

        # ------------------------------------------------------------------
        # Read encoders
        # ------------------------------------------------------------------
        try:
            fl_speed, _ = self._front.read_speed_m1()
            fr_speed, _ = self._front.read_speed_m2()
            rl_speed, _ = self._rear.read_speed_m1()
            rr_speed, _ = self._rear.read_speed_m2()

            fl_enc, _ = self._front.read_encoder_m1()
            fr_enc, _ = self._front.read_encoder_m2()
            rl_enc, _ = self._rear.read_encoder_m1()
            rr_enc, _ = self._rear.read_encoder_m2()
        except (RoboClawError, Exception) as e:
            self._handle_serial_failure(f"Encoder read failed: {e}")
            return

        # Serial I/O succeeded
        self._consecutive_failures = 0
        self._last_success_time = time.monotonic()

        # Speed in ticks/sec -> rad/s (for JointState)
        speeds_ticks = np.array(
            [fl_speed, fr_speed, rl_speed, rr_speed], dtype=np.float64
        )
        speeds_rad = speeds_ticks * ENCODER_TICKS_TO_RADIANS

        # Signed encoder counts since each controller's power-up -> radians (JointState position)
        positions_rad = [
            fl_enc * ENCODER_TICKS_TO_RADIANS,
            fr_enc * ENCODER_TICKS_TO_RADIANS,
            rl_enc * ENCODER_TICKS_TO_RADIANS,
            rr_enc * ENCODER_TICKS_TO_RADIANS,
        ]

        # ------------------------------------------------------------------
        # Publish JointState
        # ------------------------------------------------------------------
        stamp = now.to_msg()

        js = JointState()
        js.header.stamp = stamp
        js.header.frame_id = ""
        js.name = list(WHEEL_JOINT_NAMES)
        js.velocity = speeds_rad.tolist()
        js.position = positions_rad
        js.effort = []
        self._joint_pub.publish(js)

        # ------------------------------------------------------------------
        # Compute and publish odometry
        # ------------------------------------------------------------------
        vx_body, vy_body, omega_body = encoder_ticks_to_body_velocity(speeds_ticks)

        mono_now = time.monotonic()
        if self._last_odom_time is not None:
            dt = mono_now - self._last_odom_time

            # Integrate in the odom frame
            cos_theta = math.cos(self._odom_theta)
            sin_theta = math.sin(self._odom_theta)
            self._odom_x += (vx_body * cos_theta - vy_body * sin_theta) * dt
            self._odom_y += (vx_body * sin_theta + vy_body * cos_theta) * dt
            self._odom_theta += omega_body * dt
        self._last_odom_time = mono_now

        # Odometry message
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = self._odom_x
        odom.pose.pose.position.y = self._odom_y
        odom.pose.pose.position.z = 0.0
        odom.pose.pose.orientation = _yaw_to_quaternion(self._odom_theta)
        odom.twist.twist.linear.x = vx_body
        odom.twist.twist.linear.y = vy_body
        odom.twist.twist.angular.z = omega_body
        self._odom_pub.publish(odom)

        # ------------------------------------------------------------------
        # Broadcast odom -> base_link TF
        # ------------------------------------------------------------------
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = "odom"
        tf.child_frame_id = "base_link"
        tf.transform.translation.x = self._odom_x
        tf.transform.translation.y = self._odom_y
        tf.transform.translation.z = 0.0
        tf.transform.rotation = _yaw_to_quaternion(self._odom_theta)
        self._tf_broadcaster.sendTransform(tf)

        # ------------------------------------------------------------------
        # Diagnostics
        # ------------------------------------------------------------------
        self._publish_diagnostics()

    # ==================================================================
    # Helpers
    # ==================================================================

    def _gains_hold(self, rc: RoboClawInterface, label: str) -> bool:
        """Read both motors' velocity gains back; True only if they are the driver's."""
        want = {
            "P": ROBOCLAW_PID_P,
            "I": ROBOCLAW_PID_I,
            "D": ROBOCLAW_PID_D,
            "QPPS": ROBOCLAW_QPPS,
        }
        try:
            got = [rc.read_velocity_pid_m1(), rc.read_velocity_pid_m2()]
        except Exception as e:
            self.get_logger().error(
                f"{label} gains could not be read back: {e} -- staying in error state."
            )
            return False
        if got != [want, want]:
            self.get_logger().error(
                f"{label} gains read back {got}, not {want} -- staying in error state."
            )
            return False
        self.get_logger().info(f"{label} gains read back {got}")
        return True

    def _redetect(self) -> bool:
        """Find each controller by its address again, and reopen it on the path it answers on.

        The names follow the enumeration order, which a power cut can swap. As at startup, a
        missing address or both on one device adopts nothing, and both ports stay closed.
        """
        self._front.close()
        self._rear.close()
        detected = detect_roboclaws(
            ROBOCLAW_FRONT_ADDRESS, ROBOCLAW_REAR_ADDRESS, baud_rate=self._front.baud_rate
        )
        front_port = detected.get(ROBOCLAW_FRONT_ADDRESS)
        rear_port = detected.get(ROBOCLAW_REAR_ADDRESS)
        if front_port is None or rear_port is None:
            self.get_logger().error(
                f"Re-detect: found {len(detected)}/2 controllers on /dev/roboclaw* "
                f"({_describe(detected.items())})."
            )
            return False
        if same_device(front_port, rear_port):
            self.get_logger().error(
                f"Re-detect: both addresses answered on one device "
                f"({_describe(detected.items())})."
            )
            return False
        self.get_logger().info(
            f"Re-detect: front (0x{ROBOCLAW_FRONT_ADDRESS:02X}) -> {front_port}, "
            f"rear (0x{ROBOCLAW_REAR_ADDRESS:02X}) -> {rear_port}"
        )
        self._front.port = front_port
        self._rear.port = rear_port
        return self._front.reconnect() and self._rear.reconnect()

    def _handle_serial_failure(self, msg: str) -> None:
        """Track consecutive failures and escalate to error state."""
        self._consecutive_failures += 1
        self._total_errors += 1
        self.get_logger().warn(
            f"{msg} (consecutive failures: {self._consecutive_failures})"
        )

        # A controller that stays on USB but does not answer costs each tick its read
        # timeouts, so the count alone would take seconds; time bounds it too.
        since_success = time.monotonic() - self._last_success_time
        if (
            self._consecutive_failures >= MAX_CONSECUTIVE_FAILURES
            or since_success > WATCHDOG_TIMEOUT_SEC
        ):
            self.get_logger().error(
                f"{self._consecutive_failures} consecutive failures over "
                f"{since_success:.2f}s -- stopping motors and entering error state."
            )
            try:
                self._front.stop_motors()
            except Exception:
                pass
            try:
                self._rear.stop_motors()
            except Exception:
                pass
            self._in_error_state = True
            self._last_reconnect_time = time.monotonic()

    def _publish_diagnostics(self) -> None:
        """Publish a DiagnosticStatus message."""
        diag = DiagnosticStatus()
        diag.name = "roboclaw_driver"
        diag.hardware_id = "roboclaw_front_rear"

        if self._in_error_state:
            diag.level = DiagnosticStatus.ERROR
            diag.message = "Serial communication failure -- reconnecting"
        elif self._consecutive_failures > 0:
            diag.level = DiagnosticStatus.WARN
            diag.message = f"Intermittent failures ({self._consecutive_failures})"
        else:
            diag.level = DiagnosticStatus.OK
            diag.message = "OK"

        diag.values = [
            KeyValue(key="front_port", value=self._front.port),
            KeyValue(key="rear_port", value=self._rear.port),
            KeyValue(key="front_connected", value=str(self._front.is_open)),
            KeyValue(key="rear_connected", value=str(self._rear.is_open)),
            KeyValue(key="consecutive_failures", value=str(self._consecutive_failures)),
            KeyValue(key="total_errors", value=str(self._total_errors)),
            KeyValue(
                key="last_success_age_sec",
                value=f"{time.monotonic() - self._last_success_time:.1f}",
            ),
            KeyValue(key="watchdog_active", value=str(self._watchdog_active)),
        ]

        self._diag_pub.publish(diag)

    def destroy_node(self) -> None:
        """Ensure motors are stopped on shutdown."""
        self.get_logger().info("Shutting down -- stopping motors.")
        try:
            self._front.stop_motors()
        except Exception:
            pass
        try:
            self._rear.stop_motors()
        except Exception:
            pass
        self._front.close()
        self._rear.close()
        super().destroy_node()


def _describe(addr_ports) -> str:
    """``0x80 on /dev/roboclaw0, ...`` for (address, port) pairs, or ``none``."""
    return ", ".join(f"0x{a:02X} on {p}" for a, p in addr_ports) or "none"


def _yaw_to_quaternion(yaw: float) -> Quaternion:
    """Convert a yaw angle (radians) to a Quaternion message."""
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


def main(args=None):
    rclpy.init(args=args)
    try:
        node = RoboClawNode()
    except PortFenceError:
        # Already logged by the node. The console script exits with this code.
        rclpy.try_shutdown()
        return 1
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
