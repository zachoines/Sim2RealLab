"""Republish the D555's united IMU with its gyro at its true rate.

perception.launch.py remaps the wrapper's united IMU to /d555/imu/unscaled. This node
multiplies its angular_velocity by the factor that strafer_shared.d555_gyro_scale lists for
the installed librealsense, the camera's firmware and its connection, and republishes the
message on /d555/imu with every other field unchanged. The IMU filter reads /d555/imu.

On a combination the list does not hold, it logs an error naming what it found and what is
listed, and publishes nothing on /d555/imu. The wrapper keeps publishing on
/d555/imu/unscaled.

Subscriptions:
    /d555/imu/unscaled
Publications:
    /d555/imu
Service clients:
    /d555/device_info   (the camera's firmware and USB type descriptor)
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import Optional

import rclpy
from geometry_msgs.msg import Vector3
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from realsense2_camera_msgs.srv import DeviceInfo
from sensor_msgs.msg import Imu

from strafer_shared.d555_gyro_scale import (
    D555_GYRO_SCALE_COMBINATIONS,
    GyroScaleCombination,
    gyro_scale_for,
)

UNSCALED_TOPIC = "/d555/imu/unscaled"
SCALED_TOPIC = "/d555/imu"
DEVICE_INFO_SERVICE = "/d555/device_info"

_WAIT_WARN_S = 30.0
# rclpy never completes a request whose reply is lost, as when the wrapper rebuilds its
# node and the service with it, so a request is dropped and sent again after this long.
_REPLY_TIMEOUT_S = 5.0


def scale_gyro(msg: Imu, factor: float) -> Imu:
    """A copy of ``msg`` with its angular_velocity multiplied by ``factor``."""
    out = Imu()
    out.header = msg.header
    out.orientation = msg.orientation
    out.orientation_covariance = msg.orientation_covariance
    out.angular_velocity = Vector3(
        x=msg.angular_velocity.x * factor,
        y=msg.angular_velocity.y * factor,
        z=msg.angular_velocity.z * factor,
    )
    out.angular_velocity_covariance = msg.angular_velocity_covariance
    out.linear_acceleration = msg.linear_acceleration
    out.linear_acceleration_covariance = msg.linear_acceleration_covariance
    return out


def connection_of(usb_type_descriptor: str) -> str:
    """The connection as the list names it: the wrapper reports a USB type descriptor only on USB."""
    return "USB" if usb_type_descriptor.strip() else "not USB"


def parse_librealsense_version(dpkg_version: str) -> str:
    """The upstream part of a Debian package version, without its epoch or Debian revision.

    ``2.58.4-1jammy.20250101.000000`` reads ``2.58.4``. ``2.58.4.1-1`` reads ``2.58.4.1``,
    which the list does not hold, so the relay refuses it and names it.
    """
    lines = dpkg_version.strip().splitlines()
    version = re.sub(r"^\d+:", "", lines[0].strip()) if lines else ""
    upstream = version.rpartition("-")[0] if "-" in version else version
    return upstream or "unknown"


def installed_librealsense_version() -> str:
    """The version of the librealsense package that rosdep installed for this ROS distro."""
    distro = os.environ.get("ROS_DISTRO", "")
    if not distro:
        return "unknown"
    try:
        result = subprocess.run(
            ["dpkg-query", "-W", "-f=${Version}\\n", f"ros-{distro}-librealsense2"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    return parse_librealsense_version(result.stdout)


def describe(librealsense: str, firmware: str, connection: str) -> str:
    return f"librealsense {librealsense}, firmware {firmware or 'unknown'}, {connection}"


def refusal_message(
    found: tuple[str, str, str],
    combinations: tuple[GyroScaleCombination, ...] = D555_GYRO_SCALE_COMBINATIONS,
) -> str:
    listed = "; ".join(
        describe(c.librealsense, c.firmware, c.connection) for c in combinations
    ) or "none"
    return (
        f"D555 gyro scale: {describe(*found)} is not listed (listed: {listed}). "
        f"Publishing nothing on {SCALED_TOPIC}; the wrapper's gyro stays on "
        f"{UNSCALED_TOPIC}."
    )


class GyroScaleRelay(Node):

    def __init__(self):
        super().__init__("gyro_scale_relay")

        self._factor: Optional[float] = None
        self._decided = False
        self._pending = None
        self._pending_s = 0.0
        self._waited_s = 0.0
        self._warned = False

        self._pub = self.create_publisher(Imu, SCALED_TOPIC, qos_profile_sensor_data)
        self.create_subscription(
            Imu, UNSCALED_TOPIC, self._on_imu, qos_profile_sensor_data
        )
        self._device_info = self.create_client(DeviceInfo, DEVICE_INFO_SERVICE)
        self._timer = self.create_timer(1.0, self._request_device_info)

        self.get_logger().info(
            f"Waiting for {DEVICE_INFO_SERVICE}; publishing nothing on {SCALED_TOPIC} until "
            "the gyro scale's combination is checked"
        )

    def _request_device_info(self) -> None:
        if self._decided:
            return
        tick_s = self._timer.timer_period_ns / 1e9
        self._waited_s += tick_s
        if self._waited_s >= _WAIT_WARN_S and not self._warned:
            self._warned = True
            self.get_logger().warning(
                f"No reply from {DEVICE_INFO_SERVICE} after {_WAIT_WARN_S:.0f} s; "
                f"still publishing nothing on {SCALED_TOPIC}"
            )
        if self._pending is not None:
            self._pending_s += tick_s
            if self._pending_s < _REPLY_TIMEOUT_S:
                return
            self._device_info.remove_pending_request(self._pending)
            self._pending = None
        if not self._device_info.service_is_ready():
            return
        self._pending_s = 0.0
        self._pending = self._device_info.call_async(DeviceInfo.Request())
        self._pending.add_done_callback(self._on_device_info)

    def _on_device_info(self, future) -> None:
        if future is not self._pending:
            return  # a request already dropped as lost
        self._pending = None
        response = future.result()
        if response is None:
            return
        self.decide(
            installed_librealsense_version(),
            response.firmware_version,
            connection_of(response.usb_type_descriptor),
        )

    def decide(self, librealsense: str, firmware: str, connection: str) -> None:
        """Take the listed factor for the combination, or refuse it."""
        self._decided = True
        self._timer.cancel()
        found = (librealsense, firmware, connection)
        factor = gyro_scale_for(*found)
        if factor is None:
            self.get_logger().error(refusal_message(found))
            return
        self._factor = factor
        self.get_logger().info(
            f"D555 gyro scale {factor:.6f} for {describe(*found)}: "
            f"{UNSCALED_TOPIC} -> {SCALED_TOPIC}"
        )

    def _on_imu(self, msg: Imu) -> None:
        if self._factor is None:
            return
        self._pub.publish(scale_gyro(msg, self._factor))


def main(args=None):
    rclpy.init(args=args)
    node = GyroScaleRelay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
