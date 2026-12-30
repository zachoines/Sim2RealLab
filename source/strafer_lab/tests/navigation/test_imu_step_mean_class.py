# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The shipped ``StepMeanImu`` and Isaac Lab's PhysX ``Imu``, driven without Kit in ``ManagerBasedRLEnv.step``'s order.

Only ``isaaclab_physx.physics`` is replaced (it imports ``omni.physics.tensors``; the sensors use it only to build their
view at initialization, which these tests do not run). ``SensorBase``, the PhysX ``Imu``, its kernels and data, and
``StepMeanImu`` are the real modules, imported for this module's tests and dropped afterwards. Each sensor is built
as ``SensorBase.__init__`` and ``_initialize_impl`` leave it (Isaac Lab v3.0.0-beta2.patch1's attributes), over a
stand-in rigid-body view that returns warp arrays of a scripted body. Per control step: ``decimation`` updates of
``POLICY_SIM_DT`` (eager: each a fill), then a reset of chosen envs where the step resets them, then the observation
terms' read of ``data``.

No Kit; warp on its CPU device.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

wp = pytest.importorskip("warp")
torch = pytest.importorskip("torch")

from isaaclab.utils.math import matrix_from_quat  # noqa: E402

from strafer_shared.constants import POLICY_DECIMATION, POLICY_SIM_DT  # noqa: E402

from strafer_lab.tasks.navigation.d555_cfg import D555_MOUNT_ROT, make_d555_imu_cfg  # noqa: E402

DEV = "cpu"
DT = POLICY_SIM_DT
G = np.array([0.0, 0.0, 9.81])
ACC = np.array([1.0, -0.5, 0.25])  # the body's constant world acceleration, m/s^2
COM_B = (0.0, 0.0, 0.084)
MOUNT = matrix_from_quat(torch.tensor(D555_MOUNT_ROT, dtype=torch.float64)).numpy()  # the sensor's axes in the body's


@pytest.fixture(scope="module")
def classes():
    """(Isaac Lab's PhysX Imu, its ImuData, StepMeanImu), imported over a stand-in physics module."""
    before = set(sys.modules)
    stub = types.ModuleType("isaaclab_physx.physics")
    stub.PhysxManager = type("PhysxManager", (), {})
    sys.modules["isaaclab_physx.physics"] = stub
    try:
        from isaaclab_physx.sensors.imu.imu import Imu
        from isaaclab_physx.sensors.imu.imu_data import ImuData

        from strafer_lab.tasks.navigation.step_mean_imu import StepMeanImu

        yield Imu, ImuData, StepMeanImu
    finally:
        for name in set(sys.modules) - before:
            if name.startswith("isaaclab_physx") or name == "strafer_lab.tasks.navigation.step_mean_imu":
                del sys.modules[name]


class _View:
    """A rigid-body view of a body at a fixed orientation: per env, the center of mass's world velocity and the body's
    world angular velocity."""

    def __init__(self, n):
        self.count = n
        self.v = np.zeros((n, 3))
        self.w = np.zeros((n, 3))

    def get_transforms(self):
        tf = np.tile([0, 0, 0, 0, 0, 0, 1.0], (self.count, 1)).astype(np.float32)
        return wp.array(tf, dtype=wp.transformf, device=DEV)

    def get_velocities(self):
        vel = np.concatenate([self.v, self.w], axis=1).astype(np.float32)
        return wp.array(vel, dtype=wp.spatial_vectorf, device=DEV)

    def get_coms(self):
        com = np.tile([*COM_B, 0, 0, 0, 1.0], (self.count, 1)).astype(np.float32)
        return wp.array(com, dtype=wp.transformf, device=DEV)


def _sensor(cls, data_cls, n, update_period=None, initialized=True):
    s = cls.__new__(cls)
    cfg = make_d555_imu_cfg()
    if update_period is not None:
        cfg.update_period = update_period
    s.cfg = cfg
    s._initialize_handle = s._invalidate_initialize_handle = s._prim_deletion_handle = s._debug_vis_handle = None
    s._is_initialized = False
    s._is_visualizing = False
    s._device = DEV
    s._num_envs = n
    s._ALL_ENV_MASK = wp.ones(n, dtype=wp.bool, device=DEV)
    s._reset_mask = wp.zeros(n, dtype=wp.bool, device=DEV)
    s._reset_mask_torch = wp.to_torch(s._reset_mask)
    s._is_outdated = wp.ones(n, dtype=wp.bool, device=DEV)
    s._timestamp = wp.zeros(n, dtype=wp.float32, device=DEV)
    s._timestamp_last_update = wp.zeros(n, dtype=wp.float32, device=DEV)
    s._data = data_cls()
    s._view = _View(n)
    s._gravity_bias_w = wp.array(np.tile(G, (n, 1)).astype(np.float32), dtype=wp.vec3f, device=DEV)
    if initialized:
        s._initialize_buffers_impl()
        s._is_initialized = True
    return s


def _physics(s, decimation, lazy):
    for _ in range(decimation):
        s._view.v = s._view.v + ACC * DT
        s.update(DT, force_recompute=not lazy)


def _read(s):
    s.data  # noqa: B018  (the observation terms' read: the lazy fill)
    return s._data._lin_acc_b.numpy().astype(float) @ MOUNT.T - G  # in the body's axes, without gravity


@pytest.mark.parametrize("decimation", [1, 2, POLICY_DECIMATION])
@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
def test_the_shipped_sensor_reads_1x_where_isaac_labs_reads_the_decimation_lazily(classes, decimation, lazy):
    imu_cls, data_cls, step_mean_cls = classes
    for cls, factor in ((step_mean_cls, 1), (imu_cls, decimation if lazy else 1)):
        s = _sensor(cls, data_cls, 2)
        s.reset()
        for step in range(5):
            _physics(s, decimation, lazy)
            acc = _read(s)
            if step:  # the first fill differences against the reset's zero; the body starts at rest, so it reads alike
                np.testing.assert_allclose(acc, np.tile(factor * ACC, (2, 1)), rtol=0, atol=2e-4 * factor,
                                           err_msg=f"{cls.__name__}, step {step}")


@pytest.mark.parametrize("ids", ["tensor", "list", "mask"])
@pytest.mark.parametrize("read_before_reset", [False, True])
def test_a_reset_after_the_physics_loop_starts_a_new_span(classes, ids, read_before_reset):
    """The env's order: the physics loop, the reset of env 1 (its body put at rest), the observation read. At that read
    env 1 reads the reading at rest, zero angular velocity and the gravity bias, while the view still reports its
    pre-reset velocities, and it has no stored orientation. Then it reads the body's acceleration from rest; env 0
    reads on, unaffected. Without the reset's clear, env 1's next span would count the reset step's sub-steps too and
    read 0.5x."""
    _, data_cls, step_mean_cls = classes
    s = _sensor(step_mean_cls, data_cls, 2)
    s.reset()
    for step in range(5):
        _physics(s, POLICY_DECIMATION, lazy=True)
        if step == 2:
            if read_before_reset:
                _read(s)
            if ids == "tensor":
                s.reset(torch.tensor([1], dtype=torch.int32))
            elif ids == "list":
                s.reset([1])
            else:
                s.reset(env_mask=wp.array([False, True], dtype=wp.bool, device=DEV))
            s._view.w[1] = (0.0, 0.0, 0.3)  # the view's pre-reset velocities, which the reading at rest does not read
        acc = _read(s)
        if step == 2:
            s._view.v[1], s._view.w[1] = 0.0, 0.0  # the reset's zero velocity, from the next physics step
        if step == 0:
            continue
        np.testing.assert_allclose(acc[0], ACC, rtol=0, atol=2e-4, err_msg=f"env 0, step {step}")
        if step == 2:
            np.testing.assert_allclose(s._data._lin_acc_b.numpy()[1], G @ MOUNT, rtol=0, atol=2e-6)
            np.testing.assert_array_equal(s._data._ang_vel_b.numpy()[1], np.zeros(3, dtype=np.float32))
            np.testing.assert_array_equal(s._prev_quat_s.numpy()[1], np.zeros(4, dtype=np.float32))
        else:
            np.testing.assert_allclose(acc[1], ACC, rtol=0, atol=2e-4, err_msg=f"env 1, step {step}")


@pytest.mark.parametrize("update_period", [1.0 / 45.0, 1.0 / 20.0])
def test_an_update_period_longer_than_the_physics_step_divides_by_the_time_between_fills(classes, update_period):
    _, data_cls, step_mean_cls = classes
    s = _sensor(step_mean_cls, data_cls, 1, update_period=update_period)
    s.reset()
    fills = 0
    for step in range(12):
        _physics(s, POLICY_DECIMATION, lazy=True)
        before = float(s._timestamp_last_update.numpy()[0])
        acc = _read(s)
        if float(s._timestamp_last_update.numpy()[0]) != before:
            fills += 1
            if fills > 1:
                np.testing.assert_allclose(acc[0], ACC, rtol=0, atol=2e-4, err_msg=f"step {step}")
    assert fills >= 3


def test_a_masked_env_keeps_its_span_until_its_next_fill(classes):
    _, data_cls, step_mean_cls = classes
    s = _sensor(step_mean_cls, data_cls, 2)
    s.reset()
    _physics(s, POLICY_DECIMATION, lazy=True)
    _read(s)
    _physics(s, POLICY_DECIMATION, lazy=True)
    s._update_buffers_impl(wp.array([True, False], dtype=wp.bool, device=DEV))
    np.testing.assert_allclose(s._elapsed.numpy(), [0.0, POLICY_DECIMATION * DT], rtol=1e-6)
    _physics(s, POLICY_DECIMATION, lazy=True)
    np.testing.assert_allclose(_read(s), np.tile(ACC, (2, 1)), rtol=0, atol=2e-4)


def test_an_update_before_initialization_does_nothing(classes):
    _, data_cls, step_mean_cls = classes
    s = _sensor(step_mean_cls, data_cls, 2, initialized=False)
    s.update(DT)
    assert not hasattr(s, "_elapsed")
