# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The robot's description and the simulator put the D555's lens and axes in the same place.

The robot's way runs through the URDF's two camera joints, their expressions filled in from the arguments the launch
file passes; the simulator's through the offsets of the camera and IMU cfgs. Both are compared as 4x4 matrices: the
housing's and the optical frame's pose in ``body_link``, the robot's ``base_link``.

No Kit, and neither ROS nor xacro is needed.
"""

import importlib.util
import math
import runpy
import sys
import threading
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import warp as wp

from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz

import strafer_lab.bridge
from strafer_lab.tasks.navigation.d555_cfg import (
    make_d555_camera_cfg, make_d555_imu_cfg, make_d555_perception_camera_cfg,
)
from strafer_shared.constants import D555_IMU_FROM_LENS_M, WHEEL_JOINT_NAMES, WHEEL_RADIUS

DESCRIPTION = Path(__file__).resolve().parents[3] / "strafer_ros" / "strafer_description"


def _turn(axis, angle):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    turn = np.eye(3)
    turn[i, i] = turn[j, j] = math.cos(angle)
    turn[i, j], turn[j, i] = -math.sin(angle), math.sin(angle)
    return turn


def _pose(rotation, position):
    return np.block([[rotation, np.reshape(position, (3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])


@pytest.fixture
def frames(monkeypatch):
    """(d555_link, d555_depth_optical_frame) in base_link, from the URDF's joints."""
    if importlib.util.find_spec("xacro") is None:  # the arguments' module imports it only to fill in the whole file
        monkeypatch.setitem(sys.modules, "xacro", types.ModuleType("xacro"))
    mappings = runpy.run_path(str(DESCRIPTION / "strafer_description" / "xacro_args.py"))["xacro_mappings"]()
    values = {name: float(value) for name, value in mappings.items()} | {"pi": math.pi}
    urdf = ET.parse(DESCRIPTION / "urdf" / "strafer.urdf.xacro")

    def joint(name):
        origin = urdf.find(f".//joint[@name='{name}']/origin")
        x, y, z, roll, pitch, yaw = (
            eval(entry.strip("${}"), values) for entry in f"{origin.get('xyz')} {origin.get('rpy')}".split())
        return _pose(_turn(2, yaw) @ _turn(1, pitch) @ _turn(0, roll), (x, y, z))

    housing = joint("d555_mount")
    return housing, housing @ joint("d555_depth_optical_joint")


def test_the_simulated_sensors_are_where_the_urdf_puts_the_camera(frames):
    housing, optical = frames
    imu = housing @ _pose(np.eye(3), D555_IMU_FROM_LENS_M)
    for cfg, want in ((make_d555_camera_cfg(data_types=("distance_to_image_plane",)), optical),
                      (make_d555_perception_camera_cfg(), optical), (make_d555_imu_cfg(), imu)):
        rotation = matrix_from_quat(torch.tensor(cfg.offset.rot, dtype=torch.float64)).numpy()
        np.testing.assert_allclose(_pose(rotation, cfg.offset.pos), want, atol=1e-12, err_msg=cfg.prim_path)


def test_the_lens_sits_and_looks_as_it_was_measured(frames):
    """Read off the optical frame as the measurement read it off the floor in the depth picture: the floor's normal in
    the lens's own axes gives how far it looks up and leans, so no sign convention of an rpy enters."""
    _, optical = frames
    ahead, left, up = optical[:3, 3]
    assert (WHEEL_RADIUS + up, ahead, left) == pytest.approx((0.2775, 0.216, 0.045))
    to_the_floor = -optical[2, :3]  # along the lens's right, down and forward
    assert math.degrees(math.asin(-to_the_floor[2])) == pytest.approx(1.01), "it looks up"
    assert math.degrees(math.atan2(to_the_floor[0], to_the_floor[1])) == pytest.approx(0.18), "its right side is lower"
    assert math.degrees(math.atan2(optical[1, 2], optical[0, 2])) == pytest.approx(0.65), "it looks to the left"


def test_the_bridges_imu_message_has_the_orientation_of_its_frame(frames, monkeypatch):
    """The message names d555_link, so its orientation is that link's in the world, the base's turned by the mount."""
    for name in ("rclpy", "rclpy.executors", "rclpy.node", "rclpy.time", "geometry_msgs.msg", "nav_msgs.msg",
                 "rosgraph_msgs.msg", "sensor_msgs.msg", "tf2_ros"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    path = Path(strafer_lab.bridge.__file__).with_name("async_publisher.py")
    spec = importlib.util.spec_from_file_location("strafer_lab.bridge.async_publisher_over_stand_ins", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    roll, pitch, yaw = 0.1, -0.2, 2.5
    base = quat_from_euler_xyz(*torch.tensor([[roll], [pitch], [yaw]]))
    vector, wheels = (wp.array(np.ones((1, n), np.float32)) for n in (3, 4))
    publisher = MagicMock(
        _sim_time_lock=threading.Lock(), _cmd_lock=threading.Lock(), _wheel_indices=None, _odom_origin_xy=None,
        _imu_sensor=SimpleNamespace(data=SimpleNamespace(lin_acc_b=vector, ang_vel_b=vector)),
        _robot=SimpleNamespace(joint_names=WHEEL_JOINT_NAMES, data=SimpleNamespace(
            root_link_pos_w=vector, root_link_quat_w=wp.array(base.numpy()), joint_vel=wheels, joint_pos=wheels)))
    module.StraferAsyncPublisher.publish_state(publisher, 0.0)

    said = module.Imu.return_value.orientation
    got = matrix_from_quat(torch.tensor([said.x, said.y, said.z, said.w])).numpy()
    want = _turn(2, yaw) @ _turn(1, pitch) @ _turn(0, roll) @ frames[0][:3, :3]
    np.testing.assert_allclose(got, want, atol=1e-6)
