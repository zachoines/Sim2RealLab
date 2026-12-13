# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The D555 IMU reads the sensor point's mean acceleration since its previous fill, at the robot's scale.

Isaac Lab's PhysX IMU divides the velocity change since its previous fill by the last update's dt. Under the scene's
lazy sensor update it fills once per control step, so its dynamic part reads ``decimation`` times the acceleration.
Every composed scene's ``d555_imu`` is the step-mean sensor (``D555_IMU_CLASS``) on the shared IMU constants, every
scene keeps the lazy update, and ``make_d555_imu_cfg(stock=True)`` still builds Isaac Lab's own sensor.

The arithmetic runs on warp's CPU device, in the order ``ManagerBasedRLEnv.step`` drives a sensor: after each physics
step, ``SensorBase.update`` (Isaac Lab's own timestamp kernel) after ``StepMeanImu.update``'s elapsed time; a fill when
the observation terms read ``data`` (lazy) or at every update (eager), launched as ``StepMeanImu`` launches it. Isaac
Lab's own IMU kernel, loaded from its file, is the reference for the stock reading and the angular velocity.

No Kit.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from isaaclab.sensors import ImuCfg  # noqa: E402
from isaaclab.sensors import kernels as sensor_kernels  # noqa: E402

from strafer_shared.constants import IMU_UPDATE_PERIOD_S, POLICY_DECIMATION, POLICY_SIM_DT  # noqa: E402

from strafer_lab.tasks.navigation import step_mean_imu_kernels as step_mean  # noqa: E402
from strafer_lab.tasks.navigation.d555_cfg import (  # noqa: E402
    D555_CAMERA_OFFSET,
    D555_IMU_CLASS,
    D555_IMU_PRIM_PATH,
    D555_IMU_ROT,
    make_d555_imu_cfg,
)

DEV = "cpu"
GRAVITY_BIAS = np.array([0.0, 0.0, 9.81], dtype=np.float32)
ACC_W = np.array([1.0, -0.5, 0.25], dtype=np.float32)  # the body's constant world acceleration, m/s^2
ANG_VEL_W = np.array([0.0, 0.0, 0.3], dtype=np.float32)  # a constant yaw rate, rad/s
COM_B = (0.0, 0.0, 0.084)


def _stock_imu_kernels():
    """Isaac Lab's PhysX IMU kernels, loaded from their file: the package itself imports Kit."""
    root = importlib.util.find_spec("isaaclab_physx").submodule_search_locations[0]
    spec = importlib.util.spec_from_file_location(
        "_stock_physx_imu_kernels", os.path.join(root, "sensors", "imu", "kernels.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STOCK = _stock_imu_kernels()


def _vec3(rows):
    return wp.array(np.asarray(rows, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3f, device=DEV)


class _Imu:
    """The sensor's state and call sequence: ``SensorBase``'s timestamps and outdated flags, the IMU's buffers, and
    either ``StepMeanImu``'s fill (``stock=False``) or Isaac Lab's (``stock=True``, its divisor the last dt)."""

    def __init__(self, n, stock=False, offset=D555_CAMERA_OFFSET):
        self.n, self.stock, self._dt = n, stock, None
        self.is_outdated = wp.ones(n, dtype=wp.bool, device=DEV)
        self.timestamp = wp.zeros(n, dtype=wp.float32, device=DEV)
        self.timestamp_last_update = wp.zeros(n, dtype=wp.float32, device=DEV)
        self.prev_lin_vel_w = wp.zeros(n, dtype=wp.vec3f, device=DEV)
        self.elapsed = wp.zeros(n, dtype=wp.float32, device=DEV)
        self.ang_vel_b = wp.zeros(n, dtype=wp.vec3f, device=DEV)
        self.lin_acc_b = wp.zeros(n, dtype=wp.vec3f, device=DEV)
        self.offset_pos_b = _vec3([offset] * n)
        self.offset_quat_b = wp.array(np.tile(D555_IMU_ROT, (n, 1)).astype(np.float32), dtype=wp.quatf, device=DEV)
        self.gravity_bias_w = _vec3([GRAVITY_BIAS] * n)
        self.coms = wp.array(
            np.tile([*COM_B, 0, 0, 0, 1], (n, 1)).astype(np.float32), dtype=wp.transformf, device=DEV
        )
        self.vel = np.zeros((n, 3), dtype=np.float32)  # the center of mass's world velocity

    def update(self, dt, force_recompute):
        if not self.stock:
            step_mean.add_elapsed(self.elapsed, dt, self.n, DEV)
        self._dt = dt
        wp.launch(
            sensor_kernels.update_timestamp_kernel,
            dim=self.n,
            inputs=[self.is_outdated, self.timestamp, self.timestamp_last_update, dt, IMU_UPDATE_PERIOD_S],
            device=DEV,
        )
        if force_recompute:
            self._fill_outdated()

    def reset(self, mask):
        env_mask = wp.array(mask, dtype=wp.bool, device=DEV)
        wp.launch(
            sensor_kernels.reset_envs_kernel,
            dim=self.n,
            inputs=[env_mask, self.is_outdated, self.timestamp, self.timestamp_last_update],
            device=DEV,
        )
        wp.launch(
            STOCK.imu_reset_kernel,
            dim=self.n,
            inputs=[env_mask, self.ang_vel_b, self.lin_acc_b, self.prev_lin_vel_w],
            device=DEV,
        )
        if not self.stock:
            step_mean.clear_elapsed(env_mask, self.elapsed, self.n, DEV)

    def _fill_outdated(self):
        transforms = wp.array(np.tile([0, 0, 0, 0, 0, 0, 1], (self.n, 1)).astype(np.float32), dtype=wp.transformf,
                              device=DEV)
        vel6 = np.concatenate([self.vel, np.tile(ANG_VEL_W, (self.n, 1))], axis=1).astype(np.float32)
        velocities = wp.array(vel6, dtype=wp.spatial_vectorf, device=DEV)
        common = [transforms, velocities, self.coms, self.offset_pos_b, self.offset_quat_b, self.gravity_bias_w,
                  self.prev_lin_vel_w]
        if self.stock:
            wp.launch(STOCK.imu_update_kernel, dim=self.n,
                      inputs=[self.is_outdated, *common, 1.0 / self._dt, self.timestamp, self.ang_vel_b,
                              self.lin_acc_b], device=DEV)
        else:
            step_mean.fill_step_mean(self.is_outdated, *common, self.elapsed, self.timestamp, self.ang_vel_b,
                                     self.lin_acc_b, self.n, DEV)
        wp.launch(
            sensor_kernels.update_outdated_envs_kernel,
            dim=self.n,
            inputs=[self.is_outdated, self.timestamp, self.timestamp_last_update],
            device=DEV,
        )

    def data(self):
        self._fill_outdated()
        return self.lin_acc_b.numpy() - GRAVITY_BIAS, self.ang_vel_b.numpy()


def _run(decimation, lazy, stock=False, steps=6, n=2):
    """Control steps of a body at constant world acceleration; the dynamic reading after each."""
    imu = _Imu(n, stock=stock)
    out = []
    for _ in range(steps):
        for _ in range(decimation):
            imu.vel = imu.vel + ACC_W * np.float32(POLICY_SIM_DT)
            imu.update(POLICY_SIM_DT, force_recompute=not lazy)
        out.append(imu.data())
    return out


# -- the configuration ------------------------------------------------------------------------------------------


def _composed_scenes():
    """Every composed class's scene but the Infinigen-source variants, which read the scene corpus at construction."""
    from strafer_lab.tasks.navigation import composed_env_cfg as composed

    for name in sorted(n for n in dir(composed) if n.startswith("StraferNavCfg_")):
        cls = getattr(composed, name)
        kind = next(
            (f.default_factory().kind for f in dataclasses.fields(cls) if f.name == "scene_source"), None
        )
        if kind == "infinigen":
            continue
        yield name, cls().scene


def _scene_classes():
    from strafer_lab.tasks.navigation import strafer_env_cfg as envs

    for name in sorted(n for n in dir(envs) if n.startswith("StraferSceneCfg")):
        yield name, getattr(envs, name)()


def _assert_step_mean_imu(where, imu):
    assert str(imu.class_type) == D555_IMU_CLASS, f"{where} builds {imu.class_type}"
    assert imu.prim_path == D555_IMU_PRIM_PATH, where
    assert imu.update_period == IMU_UPDATE_PERIOD_S, where
    assert tuple(imu.offset.pos) == tuple(D555_CAMERA_OFFSET), where
    assert tuple(imu.offset.rot) == tuple(D555_IMU_ROT), where


def test_every_composed_scene_builds_the_step_mean_imu_and_keeps_the_lazy_update():
    seen = 0
    for name, scene in _composed_scenes():
        _assert_step_mean_imu(name, scene.d555_imu)
        assert scene.lazy_sensor_update is True, f"{name} changes the scene's sensor update"
        seen += 1
    assert seen > 10, "the composed sweep collapsed"


def test_every_scene_class_with_an_imu_builds_the_step_mean_imu():
    seen = 0
    for name, scene in _scene_classes():
        if getattr(scene, "d555_imu", None) is None:
            continue
        _assert_step_mean_imu(name, scene.d555_imu)
        seen += 1
    assert seen >= 9, "the scene-class sweep collapsed"


def test_the_stock_sensor_stays_selectable():
    """``stock=True`` builds Isaac Lab's own sensor, ``ImuCfg``'s default class, on the same placement."""
    stock, step = make_d555_imu_cfg(stock=True), make_d555_imu_cfg()
    assert str(stock.class_type) == str(ImuCfg(prim_path=D555_IMU_PRIM_PATH).class_type)
    assert str(stock.class_type) != D555_IMU_CLASS
    for field in ("prim_path", "update_period"):
        assert getattr(stock, field) == getattr(step, field)
    assert tuple(stock.offset.pos) == tuple(step.offset.pos) and tuple(stock.offset.rot) == tuple(step.offset.rot)


# -- the arithmetic ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decimation", [1, 2, POLICY_DECIMATION])
@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
def test_a_constant_acceleration_reads_at_1x(decimation, lazy):
    """From the second control step on, the dynamic part is the body's acceleration, and the gyroscope reads the yaw
    rate. The first fill differences against the reset's zero, so it also carries the yaw rate's omega x r."""
    for acc, ang in _run(decimation, lazy)[1:]:
        np.testing.assert_allclose(acc, np.tile(ACC_W, (2, 1)), rtol=0, atol=2e-4)
        np.testing.assert_array_equal(ang, np.tile(ANG_VEL_W, (2, 1)))


@pytest.mark.parametrize("decimation", [1, 2, POLICY_DECIMATION])
def test_the_stock_sensor_reads_the_decimation_times_the_acceleration_lazily(decimation):
    """The defect the step-mean sensor removes, on Isaac Lab's own kernel: lazily, decimation x; eagerly, 1x."""
    for acc, _ in _run(decimation, lazy=True, stock=True)[1:]:
        np.testing.assert_allclose(acc, np.tile(decimation * ACC_W, (2, 1)), rtol=0, atol=2e-4 * decimation)
    for acc, _ in _run(decimation, lazy=False, stock=True)[1:]:
        np.testing.assert_allclose(acc, np.tile(ACC_W, (2, 1)), rtol=0, atol=2e-4)


def test_the_fill_is_isaac_labs_but_its_divisor():
    """On random states, with the elapsed time equal to the stock divisor's dt: the angular velocity and the stored
    velocity are Isaac Lab's bit for bit, and the acceleration is Isaac Lab's to float32 rounding."""
    rng = np.random.default_rng(7)
    n = 64
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    offset_quats = rng.normal(size=(n, 4)).astype(np.float32)
    offset_quats /= np.linalg.norm(offset_quats, axis=1, keepdims=True)
    transforms = np.concatenate([rng.normal(size=(n, 3)), quats], axis=1).astype(np.float32)
    coms = np.concatenate([rng.normal(scale=0.1, size=(n, 3)), np.tile([0, 0, 0, 1], (n, 1))], axis=1)
    inputs = dict(
        env_mask=np.ones(n, dtype=bool),
        transforms=(transforms, wp.transformf),
        velocities=(rng.normal(size=(n, 6)).astype(np.float32), wp.spatial_vectorf),
        coms=(coms.astype(np.float32), wp.transformf),
        offset_pos_b=(rng.normal(scale=0.3, size=(n, 3)).astype(np.float32), wp.vec3f),
        offset_quat_b=(offset_quats, wp.quatf),
        gravity_bias_w=(np.tile(GRAVITY_BIAS, (n, 1)), wp.vec3f),
        prev_lin_vel_w=(rng.normal(size=(n, 3)).astype(np.float32), wp.vec3f),
    )
    dt = POLICY_SIM_DT

    def arrays():
        out = {"env_mask": wp.array(inputs["env_mask"], dtype=wp.bool, device=DEV)}
        for key, (value, dtype) in ((k, v) for k, v in inputs.items() if k != "env_mask"):
            out[key] = wp.array(value, dtype=dtype, device=DEV)
        return out

    timestamp = wp.array(np.full(n, 1.0, dtype=np.float32), dtype=wp.float32, device=DEV)
    a, b = arrays(), arrays()
    outs_a = [wp.zeros(n, dtype=wp.vec3f, device=DEV) for _ in range(2)]
    outs_b = [wp.zeros(n, dtype=wp.vec3f, device=DEV) for _ in range(2)]
    wp.launch(STOCK.imu_update_kernel, dim=n, inputs=[*a.values(), 1.0 / dt, timestamp, *outs_a], device=DEV)
    elapsed = wp.array(np.full(n, dt, dtype=np.float32), dtype=wp.float32, device=DEV)
    step_mean.fill_step_mean(*b.values(), elapsed, timestamp, *outs_b, n, DEV)
    np.testing.assert_array_equal(outs_b[0].numpy(), outs_a[0].numpy())
    np.testing.assert_array_equal(b["prev_lin_vel_w"].numpy(), a["prev_lin_vel_w"].numpy())
    np.testing.assert_allclose(outs_b[1].numpy(), outs_a[1].numpy(), rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(elapsed.numpy(), np.zeros(n, dtype=np.float32))


def test_a_reset_env_starts_a_new_span():
    """In the env's order (the physics loop, then the reset, then the observation read), a reset env reads the reset's
    zeros at that read (Isaac Lab's not-stepped-since-reset guard), and the read after spans one control step from
    the reset's zero velocity, so it carries omega x r once, as the first read after construction does; the other env
    reads on, unaffected. Without the reset's clear its span would also count the reset step's sub-steps."""
    imu = _Imu(2)
    for step in range(5):
        for _ in range(POLICY_DECIMATION):
            imu.vel = imu.vel + ACC_W * np.float32(POLICY_SIM_DT)
            imu.update(POLICY_SIM_DT, force_recompute=False)
        if step == 2:
            imu.reset([False, True])
            imu.vel[1] = 0.0
        acc, _ = imu.data()
        if step == 0:
            acc_first = acc.copy()
            continue
        np.testing.assert_allclose(acc[0], ACC_W, rtol=0, atol=2e-4, err_msg=f"step {step}, env 0")
        if step == 2:
            np.testing.assert_array_equal(acc[1], -GRAVITY_BIAS)  # the reset's zeros, not filled
        elif step == 3:
            np.testing.assert_allclose(acc[1], acc_first[1], rtol=0, atol=2e-4)  # the same span as the first read
        else:
            np.testing.assert_allclose(acc[1], ACC_W, rtol=0, atol=2e-4, err_msg=f"step {step}, env 1")


def test_a_masked_env_keeps_its_span():
    """An env outside the fill's mask keeps its outputs and goes on accumulating its time since its previous fill."""
    imu = _Imu(2)
    for _ in range(POLICY_DECIMATION):
        imu.vel = imu.vel + ACC_W * np.float32(POLICY_SIM_DT)
        imu.update(POLICY_SIM_DT, force_recompute=False)
    imu.is_outdated = wp.array([True, False], dtype=wp.bool, device=DEV)
    imu._fill_outdated()
    np.testing.assert_allclose(imu.elapsed.numpy(), [0.0, POLICY_DECIMATION * POLICY_SIM_DT], rtol=1e-6)
    np.testing.assert_array_equal(imu.lin_acc_b.numpy()[1], np.zeros(3, dtype=np.float32))
