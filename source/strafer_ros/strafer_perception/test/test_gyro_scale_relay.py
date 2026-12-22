"""Tests for the D555 gyro scale relay and the factor it takes from strafer_shared.

No camera needed: the relay's scaling and its guard are tested on messages built here.
"""

import inspect
import re
import subprocess
from unittest.mock import MagicMock

import pytest
import rclpy
from sensor_msgs.msg import Imu

import strafer_shared.d555_gyro_scale as gyro_scale_module
from strafer_shared.d555_gyro_scale import (
    D555_GYRO_SCALE,
    D555_GYRO_SCALE_COMBINATIONS,
    GYRO_COUNT_DEG_S,
    HID_GYRO_COUNT_DEG_S,
    GyroScaleCombination,
    gyro_scale_for,
)
from strafer_perception import gyro_scale_relay
from strafer_perception.gyro_scale_relay import (
    GyroScaleRelay,
    connection_of,
    installed_librealsense_version,
    parse_librealsense_version,
    refusal_message,
    scale_gyro,
)

LISTED = D555_GYRO_SCALE_COMBINATIONS[0]


def _imu(gx=0.0123, gy=-0.0456, gz=0.0789):
    msg = Imu()
    msg.header.stamp.sec = 1234
    msg.header.stamp.nanosec = 567_000_000
    msg.header.frame_id = "d555_imu_optical_frame"
    msg.orientation.x = 0.1
    msg.orientation.y = -0.2
    msg.orientation.z = 0.3
    msg.orientation.w = 0.9
    msg.orientation_covariance = [-1.0] + [0.0] * 8
    msg.angular_velocity.x = gx
    msg.angular_velocity.y = gy
    msg.angular_velocity.z = gz
    msg.angular_velocity_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
    msg.linear_acceleration.x = 0.05
    msg.linear_acceleration.y = -9.79
    msg.linear_acceleration.z = 0.2
    msg.linear_acceleration_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
    return msg


class TestFactor:

    def test_factor_is_the_ratio_of_the_two_librealsense_constants(self):
        assert GYRO_COUNT_DEG_S == 250.0 / 65536.0
        assert HID_GYRO_COUNT_DEG_S == 1e-4
        assert D555_GYRO_SCALE == GYRO_COUNT_DEG_S / HID_GYRO_COUNT_DEG_S

    def test_module_has_no_literal_factor(self):
        source = inspect.getsource(gyro_scale_module)
        assert not re.search(r"(?<![\d.])38(\.\d+)?(?![\d.])", source)

    def test_listed_combination(self):
        assert gyro_scale_for(LISTED.librealsense, LISTED.firmware, LISTED.connection) == (
            D555_GYRO_SCALE
        )

    def test_listed_combination_with_factor_one(self):
        combos = (GyroScaleCombination("9.9.9", "1.2.3.4", "USB", 1.0),)
        assert gyro_scale_for("9.9.9", "1.2.3.4", "USB", combos) == 1.0

    @pytest.mark.parametrize(
        "found",
        [
            ("2.99.0", LISTED.firmware, LISTED.connection),
            (LISTED.librealsense, "7.99.0.0", LISTED.connection),
            (LISTED.librealsense, LISTED.firmware, "not USB"),
        ],
        ids=["librealsense", "firmware", "connection"],
    )
    def test_unlisted_combination(self, found):
        assert gyro_scale_for(*found) is None


class TestScaleGyro:

    def test_angular_velocity_times_factor(self):
        msg = _imu()
        out = scale_gyro(msg, 2.5)
        assert out.angular_velocity.x == pytest.approx(0.0123 * 2.5, rel=1e-12)
        assert out.angular_velocity.y == pytest.approx(-0.0456 * 2.5, rel=1e-12)
        assert out.angular_velocity.z == pytest.approx(0.0789 * 2.5, rel=1e-12)

    def test_every_other_field_unchanged(self):
        msg = _imu()
        out = scale_gyro(msg, D555_GYRO_SCALE)
        assert out.header.stamp.sec == 1234
        assert out.header.stamp.nanosec == 567_000_000
        assert out.header.frame_id == "d555_imu_optical_frame"
        assert (out.orientation.x, out.orientation.y, out.orientation.z, out.orientation.w) == (
            0.1, -0.2, 0.3, 0.9)
        assert (
            out.linear_acceleration.x,
            out.linear_acceleration.y,
            out.linear_acceleration.z,
        ) == (0.05, -9.79, 0.2)
        assert list(out.orientation_covariance) == list(msg.orientation_covariance)
        assert list(out.angular_velocity_covariance) == list(msg.angular_velocity_covariance)
        assert list(out.linear_acceleration_covariance) == list(
            msg.linear_acceleration_covariance)

    def test_input_message_is_left_unscaled(self):
        msg = _imu()
        scale_gyro(msg, D555_GYRO_SCALE)
        assert msg.angular_velocity.x == 0.0123

    @pytest.mark.parametrize(
        "gyro",
        [(1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (-0.3, 0.2, -0.1)],
    )
    def test_signs_and_axes_unchanged(self, gyro):
        out = scale_gyro(_imu(*gyro), D555_GYRO_SCALE)
        scaled = (out.angular_velocity.x, out.angular_velocity.y, out.angular_velocity.z)
        for axis_in, axis_out in zip(gyro, scaled):
            assert axis_out == pytest.approx(axis_in * D555_GYRO_SCALE, rel=1e-12)


class TestGuardInputs:

    @pytest.mark.parametrize(
        "descriptor,connection", [("3.2", "USB"), ("2.1", "USB"), ("", "not USB"), (" ", "not USB")]
    )
    def test_connection_from_usb_type_descriptor(self, descriptor, connection):
        assert connection_of(descriptor) == connection

    @pytest.mark.parametrize(
        "dpkg,version",
        [
            ("2.58.4-1jammy.20250101.000000", "2.58.4"),
            ("1:2.58.4-1jammy", "2.58.4"),
            ("2.58.4", "2.58.4"),
            ("2.58.4.1-1", "2.58.4.1"),
            ("2.58.4~rc1-1", "2.58.4~rc1"),
            ("2.58.4+dfsg-1", "2.58.4+dfsg"),
            ("2.58.4-1jammy.1\n2.58.4-1jammy.1\n", "2.58.4"),
            ("", "unknown"),
            ("garbage", "garbage"),
        ],
    )
    def test_parse_librealsense_version(self, dpkg, version):
        assert parse_librealsense_version(dpkg) == version

    def test_other_upstream_version_is_refused_and_named(self):
        found = (parse_librealsense_version("2.58.4.1-1"), LISTED.firmware, LISTED.connection)
        assert gyro_scale_for(*found) is None
        assert "librealsense 2.58.4.1," in refusal_message(found)

    def test_installed_version_read_from_dpkg_query(self, monkeypatch):
        monkeypatch.setenv("ROS_DISTRO", "humble")
        calls = []

        def _run(argv, **kwargs):
            calls.append((argv, kwargs))
            captured = kwargs.get("capture_output") is True
            return subprocess.CompletedProcess(
                argv, 0,
                stdout="2.58.4-1jammy.20260831.021400\n" if captured else None,
                stderr="" if captured else None)

        monkeypatch.setattr(gyro_scale_relay.subprocess, "run", _run)
        assert installed_librealsense_version() == "2.58.4"
        (argv, kwargs), = calls
        assert argv == ["dpkg-query", "-W", "-f=${Version}\\n", "ros-humble-librealsense2"]
        assert kwargs["text"] is True
        assert kwargs["capture_output"] is True

    def test_version_unknown_without_ros_distro(self, monkeypatch):
        monkeypatch.delenv("ROS_DISTRO", raising=False)
        assert installed_librealsense_version() == "unknown"

    def test_version_unknown_when_dpkg_query_fails(self, monkeypatch):
        monkeypatch.setenv("ROS_DISTRO", "humble")

        def _fail(*args, **kwargs):
            return subprocess.CompletedProcess(args[0], 1, stdout="", stderr="not installed")

        monkeypatch.setattr(gyro_scale_relay.subprocess, "run", _fail)
        assert installed_librealsense_version() == "unknown"

    def test_refusal_names_what_was_found_and_what_is_listed(self):
        message = refusal_message(("2.99.0", "7.99.0.0", "USB"))
        assert "librealsense 2.99.0, firmware 7.99.0.0, USB" in message
        assert (
            f"librealsense {LISTED.librealsense}, firmware {LISTED.firmware}, "
            f"{LISTED.connection}"
        ) in message
        assert "/d555/imu" in message


@pytest.fixture(scope="module")
def _rclpy_session():
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def relay(_rclpy_session):
    node = GyroScaleRelay()
    node._pub = MagicMock()
    logger = MagicMock()
    node.get_logger = lambda: logger
    yield node, logger
    node.destroy_node()


class TestRelayNode:

    def test_publishes_nothing_before_the_check(self, relay):
        node, _ = relay
        node._on_imu(_imu())
        node._pub.publish.assert_not_called()

    def test_listed_combination_publishes_the_scaled_message(self, relay):
        node, _ = relay
        node.decide(LISTED.librealsense, LISTED.firmware, LISTED.connection)
        node._on_imu(_imu())
        node._pub.publish.assert_called_once()
        out = node._pub.publish.call_args[0][0]
        assert out.angular_velocity.x == pytest.approx(0.0123 * D555_GYRO_SCALE, rel=1e-12)

    @pytest.mark.parametrize(
        "found",
        [
            ("2.99.0", LISTED.firmware, LISTED.connection),
            (LISTED.librealsense, "7.99.0.0", LISTED.connection),
            (LISTED.librealsense, LISTED.firmware, "not USB"),
        ],
        ids=["librealsense", "firmware", "connection"],
    )
    def test_unlisted_combination_logs_an_error_and_publishes_nothing(self, relay, found):
        node, logger = relay
        node.decide(*found)
        node._on_imu(_imu())
        node._pub.publish.assert_not_called()
        logger.error.assert_called_once()
        assert "not listed" in logger.error.call_args[0][0]

    def test_device_info_response_is_read_without_its_serial(self, relay, monkeypatch):
        from realsense2_camera_msgs.srv import DeviceInfo

        node, logger = relay
        monkeypatch.setattr(
            gyro_scale_relay, "installed_librealsense_version", lambda: LISTED.librealsense)
        response = DeviceInfo.Response()
        response.firmware_version = LISTED.firmware
        response.usb_type_descriptor = "3.2"
        response.serial_number = "SERIAL-0123456789"
        future = MagicMock()
        future.result.return_value = response
        node._pending = future
        node._on_device_info(future)
        assert node._factor == D555_GYRO_SCALE
        logged = " ".join(
            str(call[0][0])
            for method in (logger.info, logger.warning, logger.error)
            for call in method.call_args_list
        )
        assert "SERIAL-0123456789" not in logged


def _listed_response():
    from realsense2_camera_msgs.srv import DeviceInfo

    response = DeviceInfo.Response()
    response.firmware_version = LISTED.firmware
    response.usb_type_descriptor = "3.2"
    return response


@pytest.fixture
def relay_with_silent_service(relay):
    """A relay whose device_info service is up but whose replies never arrive."""
    node, logger = relay
    client = MagicMock()
    client.service_is_ready.return_value = True
    client.call_async.side_effect = lambda request: MagicMock(name="future")
    node._device_info = client
    return node, logger, client


class TestRelayLostReply:
    """A request whose reply never comes is dropped and sent again, and the wait is reported."""

    def test_lost_reply_is_dropped_and_requested_again(self, relay_with_silent_service):
        node, _, client = relay_with_silent_service
        node._request_device_info()
        first = node._pending
        assert client.call_async.call_count == 1
        for _ in range(int(gyro_scale_relay._REPLY_TIMEOUT_S) - 1):
            node._request_device_info()
        assert client.call_async.call_count == 1
        node._request_device_info()
        client.remove_pending_request.assert_called_once_with(first)
        assert client.call_async.call_count == 2
        assert node._pending is not first

    def test_late_reply_to_a_dropped_request_is_ignored(
            self, relay_with_silent_service, monkeypatch):
        node, _, _ = relay_with_silent_service
        monkeypatch.setattr(
            gyro_scale_relay, "installed_librealsense_version", lambda: LISTED.librealsense)
        node._request_device_info()
        first = node._pending
        for _ in range(int(gyro_scale_relay._REPLY_TIMEOUT_S)):
            node._request_device_info()
        first.result.return_value = _listed_response()
        node._on_device_info(first)
        assert node._factor is None
        assert not node._decided

    def test_reply_to_the_current_request_decides(self, relay_with_silent_service, monkeypatch):
        node, _, _ = relay_with_silent_service
        monkeypatch.setattr(
            gyro_scale_relay, "installed_librealsense_version", lambda: LISTED.librealsense)
        node._request_device_info()
        current = node._pending
        current.result.return_value = _listed_response()
        node._on_device_info(current)
        assert node._factor == D555_GYRO_SCALE

    def test_warns_once_after_the_wait_bound_while_a_request_is_pending(
            self, relay_with_silent_service):
        node, logger, _ = relay_with_silent_service
        ticks = int(gyro_scale_relay._WAIT_WARN_S)
        for _ in range(ticks - 1):
            node._request_device_info()
        logger.warning.assert_not_called()
        node._request_device_info()
        logger.warning.assert_called_once()
        assert "/d555/device_info" in logger.warning.call_args[0][0]
        for _ in range(ticks):
            node._request_device_info()
        logger.warning.assert_called_once()
