# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The D555 IMU reads the sensor point's mean acceleration since its previous fill, at the robot's scale, in the span's
mid-point axes, and an episode's first reading is the reading at rest.

Isaac Lab's PhysX IMU divides the velocity change since its previous fill by the last update's dt. Under the scene's
lazy sensor update it fills once per control step, so its dynamic part reads ``decimation`` times the acceleration.
Every composed scene's ``d555_imu`` is the step-mean sensor (``D555_IMU_CLASS``) on the shared IMU constants, every
scene keeps the lazy update, and ``make_d555_imu_cfg(stock=True)`` still builds Isaac Lab's own sensor.

The step-mean fill expresses the span's mean in the slerp midpoint of the previous fill's orientation and this one's,
and gravity in the read's axes. A steady turn then reads sinc(wT/2) (w x v_p), with v_p the sensor point's velocity in
body axes and sinc(x) = sin(x)/x, where the read's axes would turn it by half the span's rotation. An env not stepped
since its reset reads zero angular velocity and the gravity bias, where Isaac Lab's kernel leaves the reset's zeros.

The arithmetic runs on warp's CPU device, in the order ``ManagerBasedRLEnv.step`` drives a sensor: after each physics
step, ``SensorBase.update`` (Isaac Lab's own timestamp kernel) after ``StepMeanImu.update``'s elapsed time; a fill when
the observation terms read ``data`` (lazy) or at every update (eager), launched as ``StepMeanImu`` launches it. Isaac
Lab's own IMU kernel, loaded from its file, is the reference for the stock reading and the angular velocity; a float64
evaluation of the mid-point formula is the reference for the rest.

No Kit.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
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
    D555_MOUNT_ROT,
    make_d555_imu_cfg,
)

DEV = "cpu"
GRAVITY_BIAS = np.array([0.0, 0.0, 9.81], dtype=np.float32)
ACC_W = np.array([1.0, -0.5, 0.25], dtype=np.float32)  # the body's constant world acceleration, m/s^2
ANG_VEL_W = np.array([0.0, 0.0, 0.3], dtype=np.float32)  # a constant yaw rate, rad/s
COM_B = (0.0, 0.0, 0.084)
TURN_SPEED, TURN_RATE = 1.0, 2.0  # a steady turn: m/s along the body's forward axis, rad/s of yaw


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


def _qmul(a, b):
    """The Hamilton product of xyzw quaternions, in float64."""
    (ax, ay, az, aw), (bx, by, bz, bw) = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def _rot(q):
    """The rotation matrix of an xyzw quaternion, body to world, in float64."""
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _axis_quat(axis, angle):
    return np.array([*(math.sin(angle / 2) * np.asarray(axis, dtype=float)), math.cos(angle / 2)])


def _sinc(x):
    """sin(x)/x, the unnormalised sinc (numpy's ``sinc`` is the normalised one)."""
    return 1.0 if x == 0 else math.sin(x) / x


class _Imu:
    """The sensor's state and call sequence: ``SensorBase``'s timestamps and outdated flags, the IMU's buffers, and
    either ``StepMeanImu``'s fill (``stock=False``) or Isaac Lab's (``stock=True``, its divisor the last dt)."""

    def __init__(self, n, stock=False, offset=D555_CAMERA_OFFSET):
        self.n, self.stock, self._dt = n, stock, None
        self.is_outdated = wp.ones(n, dtype=wp.bool, device=DEV)
        self.timestamp = wp.zeros(n, dtype=wp.float32, device=DEV)
        self.timestamp_last_update = wp.zeros(n, dtype=wp.float32, device=DEV)
        self.prev_lin_vel_w = wp.zeros(n, dtype=wp.vec3f, device=DEV)
        self.prev_quat_s = wp.zeros(n, dtype=wp.quatf, device=DEV)
        self.elapsed = wp.zeros(n, dtype=wp.float32, device=DEV)
        self.ang_vel_b = wp.zeros(n, dtype=wp.vec3f, device=DEV)
        self.lin_acc_b = wp.zeros(n, dtype=wp.vec3f, device=DEV)
        self.offset_pos_b = _vec3([offset] * n)
        self.offset_quat_b = wp.array(np.tile([0, 0, 0, 1.0], (n, 1)).astype(np.float32), dtype=wp.quatf, device=DEV)  # level
        self.gravity_bias_w = _vec3([GRAVITY_BIAS] * n)
        self.coms = wp.array(
            np.tile([*COM_B, 0, 0, 0, 1], (n, 1)).astype(np.float32), dtype=wp.transformf, device=DEV
        )
        self.vel = np.zeros((n, 3), dtype=np.float32)  # the center of mass's world velocity
        self.ang = np.tile(ANG_VEL_W, (n, 1)).astype(np.float32)  # the body's world angular velocity
        self.quat = np.tile([0, 0, 0, 1.0], (n, 1)).astype(np.float32)  # the body's orientation, xyzw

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
            step_mean.clear_span(env_mask, self.elapsed, self.prev_quat_s, self.n, DEV)

    def _fill_outdated(self):
        pose = np.concatenate([np.zeros((self.n, 3)), self.quat], axis=1).astype(np.float32)
        transforms = wp.array(pose, dtype=wp.transformf, device=DEV)
        vel6 = np.concatenate([self.vel, self.ang], axis=1).astype(np.float32)
        velocities = wp.array(vel6, dtype=wp.spatial_vectorf, device=DEV)
        common = [transforms, velocities, self.coms, self.offset_pos_b, self.offset_quat_b, self.gravity_bias_w,
                  self.prev_lin_vel_w]
        if self.stock:
            wp.launch(STOCK.imu_update_kernel, dim=self.n,
                      inputs=[self.is_outdated, *common, 1.0 / self._dt, self.timestamp, self.ang_vel_b,
                              self.lin_acc_b], device=DEV)
        else:
            step_mean.fill_step_mean(self.is_outdated, *common, self.prev_quat_s, self.elapsed, self.timestamp,
                                     self.ang_vel_b, self.lin_acc_b, self.n, DEV)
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


def _turn(decimation, lazy, offset, steps=6, flip_stored=False):
    """A steady turn from rest: each physics step the yaw advances by TURN_RATE dt, and the center of mass's world
    velocity is TURN_SPEED along the body's forward axis. The dynamic reading after each control step. With
    ``flip_stored``, the stored orientation is negated before each read: the same rotation."""
    imu = _Imu(1, offset=offset)
    imu.ang[0] = (0.0, 0.0, TURN_RATE)
    yaw, out = 0.0, []
    for _ in range(steps):
        for _ in range(decimation):
            yaw += TURN_RATE * POLICY_SIM_DT
            imu.quat[0] = _axis_quat((0, 0, 1), yaw)
            imu.vel[0] = TURN_SPEED * np.array([math.cos(yaw), math.sin(yaw), 0.0])
            imu.update(POLICY_SIM_DT, force_recompute=not lazy)
        if flip_stored:
            imu.prev_quat_s = wp.array(-imu.prev_quat_s.numpy(), dtype=wp.quatf, device=DEV)
        out.append(imu.data()[0][0])
    return out


def _turn_expected(offset, span):
    """sinc(wT/2) (w x v_p): the sensor point's mean acceleration over the span, in the span's mid-point axes."""
    w = np.array([0.0, 0.0, TURN_RATE])
    v_p = np.array([TURN_SPEED, 0.0, 0.0]) + np.cross(w, np.asarray(offset, dtype=float) - np.asarray(COM_B))
    return _sinc(TURN_RATE * span / 2) * np.cross(w, v_p)


_FILL_DTYPES = dict(
    transforms=wp.transformf,
    velocities=wp.spatial_vectorf,
    coms=wp.transformf,
    offset_pos_b=wp.vec3f,
    offset_quat_b=wp.quatf,
    gravity_bias_w=wp.vec3f,
    prev_lin_vel_w=wp.vec3f,
)


def _random_states(n, seed, stored, span=None):
    """Random fill inputs, in float32. ``stored`` is the stored orientation: "none", "now" (the current sensor
    orientation, from a float64 product) or "random". ``span``: the elapsed time, or random over one physics step to
    one control step."""
    rng = np.random.default_rng(seed)

    def unit(k):
        q = rng.normal(size=(k, 4))
        return q / np.linalg.norm(q, axis=1, keepdims=True)

    body, offset_quat = unit(n), unit(n)
    sensor = np.array([_qmul(b, o) for b, o in zip(body, offset_quat)])
    state = dict(
        transforms=np.concatenate([rng.normal(size=(n, 3)), body], axis=1),
        velocities=rng.normal(size=(n, 6)),
        coms=np.concatenate([rng.normal(scale=0.1, size=(n, 3)), np.tile([0, 0, 0, 1.0], (n, 1))], axis=1),
        offset_pos_b=rng.normal(scale=0.3, size=(n, 3)),
        offset_quat_b=offset_quat,
        gravity_bias_w=np.tile(GRAVITY_BIAS, (n, 1)),
        prev_lin_vel_w=rng.normal(size=(n, 3)),
        prev_quat_s={"none": np.zeros((n, 4)), "now": sensor, "random": unit(n)}[stored],
        span=(np.full(n, span) if span is not None
              else rng.uniform(POLICY_SIM_DT, POLICY_DECIMATION * POLICY_SIM_DT, n)),
    )
    return {k: np.asarray(v, dtype=np.float32) for k, v in state.items()}


def _fill(state, stock=False, timestamp=1.0):
    """One fill of every env, by the step-mean launch or Isaac Lab's kernel (its divisor the one span); the outputs and
    the stored state."""
    n = len(state["span"])
    arrays = {k: wp.array(state[k], dtype=t, device=DEV) for k, t in _FILL_DTYPES.items()}
    mask = wp.ones(n, dtype=wp.bool, device=DEV)
    stamp = wp.array(np.full(n, timestamp, dtype=np.float32), dtype=wp.float32, device=DEV)
    ang, acc = wp.zeros(n, dtype=wp.vec3f, device=DEV), wp.zeros(n, dtype=wp.vec3f, device=DEV)
    out = {}
    if stock:
        (span,) = set(state["span"].tolist())
        wp.launch(STOCK.imu_update_kernel, dim=n, inputs=[mask, *arrays.values(), 1.0 / span, stamp, ang, acc],
                  device=DEV)
    else:
        prev_quat = wp.array(state["prev_quat_s"], dtype=wp.quatf, device=DEV)
        elapsed = wp.array(state["span"], dtype=wp.float32, device=DEV)
        step_mean.fill_step_mean(mask, *arrays.values(), prev_quat, elapsed, stamp, ang, acc, n, DEV)
        out.update(prev_quat_s=prev_quat.numpy(), elapsed=elapsed.numpy())
    return dict(out, ang=ang.numpy(), acc=acc.numpy(), prev_lin_vel_w=arrays["prev_lin_vel_w"].numpy())


def _sensor_quats(state):
    return np.array([_qmul(t[3:], o) for t, o in zip(state["transforms"], state["offset_quat_b"])])


def _conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _geodesic_midpoint(q0, q1):
    """The rotation halfway from q0 to q1 along their shortest arc, by axis and angle: q0 (q0^-1 q1)^(1/2)."""
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    rel = _qmul(_conj(q0), q1)
    if rel[3] < 0:  # -q is the same rotation: take the shorter arc
        rel = -rel
    angle = 2.0 * math.acos(min(1.0, rel[3]))
    sin_half = np.linalg.norm(rel[:3])
    axis = rel[:3] / sin_half if sin_half > 0 else np.zeros(3)
    return _qmul(q0, np.array([*(math.sin(angle / 4) * axis), math.cos(angle / 4)]))


def _mid_point_reference(state):
    """The fill's linear acceleration in float64, from the same float32 inputs: the mean in the geodesic midpoint of
    the stored and current orientations (the current alone when none is stored), gravity in the current."""
    s = {k: v.astype(float) for k, v in state.items()}
    out = []
    for i, sensor in enumerate(_sensor_quats(state)):
        body = s["transforms"][i, 3:]
        lever = _rot(body) @ (s["offset_pos_b"][i] - s["coms"][i, :3])
        v_p = s["velocities"][i, :3] + np.cross(s["velocities"][i, 3:], lever)
        stored, mid = s["prev_quat_s"][i], sensor
        if stored @ stored > 0:
            mid = _geodesic_midpoint(stored, sensor)
        mean = (v_p - s["prev_lin_vel_w"][i]) / s["span"][i]
        out.append(_rot(mid).T @ mean + _rot(sensor).T @ s["gravity_bias_w"][i])
    return np.array(out)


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
    assert tuple(imu.offset.rot) == tuple(D555_MOUNT_ROT), where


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
    assert seen >= 7, "the scene-class sweep collapsed"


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


def test_the_angular_velocity_and_the_stored_velocity_are_isaac_labs_bit_for_bit():
    """On random states with a stored orientation: the angular velocity is the rate at the read, in the read's axes."""
    state = _random_states(64, seed=7, stored="random", span=POLICY_SIM_DT)
    ours, stock = _fill(state), _fill(state, stock=True)
    np.testing.assert_array_equal(ours["ang"], stock["ang"])
    np.testing.assert_array_equal(ours["prev_lin_vel_w"], stock["prev_lin_vel_w"])


@pytest.mark.parametrize("stored", ["none", "now"])
def test_without_rotation_between_fills_the_acceleration_is_isaac_labs_but_its_divisor(stored):
    """With no stored orientation, or the current one, the mid-point axes are the read's, to float32 rounding
    (normalize(q + q) is not always bit-equal to q), and the elapsed time equal to the stock divisor's dt gives Isaac
    Lab's acceleration. Rounding scales with each reading's norm, which reaches hundreds of m/s^2 on these states, so
    each env is bounded by its own norm."""
    state = _random_states(64, seed=7, stored=stored, span=POLICY_SIM_DT)
    ours, stock = _fill(state), _fill(state, stock=True)
    err = np.linalg.norm(ours["acc"] - stock["acc"], axis=1)
    bound = 4e-6 * np.linalg.norm(stock["acc"], axis=1) + 1e-5
    assert (err <= bound).all(), (err / bound).max()


def test_with_rotation_between_fills_the_acceleration_is_the_mid_point_formula():
    """On random states with a random stored orientation (either sign) and span, against float64; the fill stores the
    current orientation and clears the span."""
    state = _random_states(64, seed=11, stored="random")
    ours = _fill(state)
    np.testing.assert_allclose(ours["acc"], _mid_point_reference(state), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(ours["prev_quat_s"], _sensor_quats(state), rtol=0, atol=1e-6)
    np.testing.assert_array_equal(ours["elapsed"], np.zeros(64, dtype=np.float32))


def test_an_env_with_no_elapsed_time_keeps_its_outputs_and_stored_state():
    """A fill with no time since the previous one changes nothing: its outputs, its stored velocity and orientation."""
    state = _random_states(8, seed=17, stored="random", span=0.0)
    ours = _fill(state)
    for key in ("ang", "acc"):
        np.testing.assert_array_equal(ours[key], np.zeros((8, 3), dtype=np.float32))
    for key in ("prev_lin_vel_w", "prev_quat_s"):
        np.testing.assert_array_equal(ours[key], state[key])


def test_an_env_not_stepped_since_its_reset_reads_the_reading_at_rest():
    """Where Isaac Lab's kernel leaves the reset's zeros, the step-mean fill writes zero angular velocity and the
    gravity bias in the read's axes, without reading the velocities, and keeps its stored velocity, orientation and
    span."""
    state = _random_states(64, seed=13, stored="random", span=POLICY_SIM_DT)
    ours, stock = _fill(state, timestamp=0.0), _fill(state, stock=True, timestamp=0.0)
    np.testing.assert_array_equal(stock["acc"], np.zeros((64, 3), dtype=np.float32))
    np.testing.assert_array_equal(ours["ang"], np.zeros((64, 3), dtype=np.float32))
    at_rest = np.array([_rot(q).T @ GRAVITY_BIAS.astype(float) for q in _sensor_quats(state)])
    np.testing.assert_allclose(ours["acc"], at_rest, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(ours["prev_lin_vel_w"], state["prev_lin_vel_w"])
    np.testing.assert_array_equal(ours["prev_quat_s"], state["prev_quat_s"])
    np.testing.assert_array_equal(ours["elapsed"], state["span"])


@pytest.mark.parametrize("offset", [COM_B, D555_CAMERA_OFFSET], ids=["center_of_mass", "d555"])
@pytest.mark.parametrize("decimation", [1, 2, POLICY_DECIMATION])
@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
def test_a_steady_turn_reads_the_mean_in_the_mid_point_axes(offset, decimation, lazy):
    """A steady turn reads sinc(wT/2) (w x v_p), T the span between fills. At the center of mass that is
    (0, V w sinc(wT/2), 0): no forward part, where the read's axes give one of about V w^2 T / 2, 0.0167 m/s^2 at one
    physics step. At the D555's offset it includes the point's true centripetal -w^2 r_x."""
    want = _turn_expected(offset, (decimation if lazy else 1) * POLICY_SIM_DT)
    for acc in _turn(decimation, lazy, offset)[1:]:
        np.testing.assert_allclose(acc, want, rtol=0, atol=1e-4)


def test_a_sign_flipped_stored_orientation_reads_the_same():
    """-q is the same rotation as q. The fill aligns the stored quaternion's sign before the midpoint; without that,
    q_prev + q_now nearly cancels."""
    plain = _turn(POLICY_DECIMATION, True, D555_CAMERA_OFFSET)
    flipped = _turn(POLICY_DECIMATION, True, D555_CAMERA_OFFSET, flip_stored=True)
    np.testing.assert_allclose(flipped, plain, rtol=0, atol=1e-6)


@pytest.mark.parametrize("pitch", [0.0, 0.3])
def test_at_rest_the_reading_is_the_gravity_bias_in_the_reads_axes(pitch):
    imu = _Imu(1)
    imu.ang[0] = 0.0
    imu.quat[0] = _axis_quat((0, 1, 0), pitch)
    for _ in range(3):
        for _ in range(POLICY_DECIMATION):
            imu.update(POLICY_SIM_DT, force_recompute=False)
        imu.data()
        np.testing.assert_allclose(imu.lin_acc_b.numpy()[0], _rot(imu.quat[0]).T @ GRAVITY_BIAS, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(imu.ang_vel_b.numpy()[0], np.zeros(3, dtype=np.float32))


def test_pitching_during_a_span_reads_gravity_in_the_reads_axes_and_the_motion_in_the_mid_point_axes():
    """The body pitches about its center of mass at a steady rate, so the D555's point, ahead of and above it, moves.
    The reading is sinc(wT/2) (w x v_p) plus the gravity bias in the read's axes; gravity in the mid-point axes would
    be off by about g w T / 2."""
    rate, span = 1.0, POLICY_DECIMATION * POLICY_SIM_DT
    w = np.array([0.0, rate, 0.0])
    motion = _sinc(rate * span / 2) * np.cross(w, np.cross(w, np.asarray(D555_CAMERA_OFFSET) - np.asarray(COM_B)))
    imu = _Imu(1)
    imu.ang[0] = w
    pitch = 0.0
    for step in range(6):
        for _ in range(POLICY_DECIMATION):
            pitch += rate * POLICY_SIM_DT
            imu.quat[0] = _axis_quat((0, 1, 0), pitch)
            imu.update(POLICY_SIM_DT, force_recompute=False)
        imu.data()
        if step:  # the first fill differences against the reset's zero
            want = motion + _rot(imu.quat[0]).T @ GRAVITY_BIAS
            np.testing.assert_allclose(imu.lin_acc_b.numpy()[0], want, rtol=0, atol=1e-4, err_msg=f"step {step}")


def test_a_reset_env_starts_a_new_span():
    """In the env's order (the physics loop, then the reset, then the observation read), a reset env reads the reading
    at rest at that read: zero angular velocity and the gravity bias, while the velocities still hold the pre-reset
    yaw rate. The read after spans one control step from the reset's zero velocity, so it carries omega x r once, as
    the first read after construction does; the other env reads on, unaffected. Without the reset's clear its span
    would also count the reset step's sub-steps."""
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
            np.testing.assert_array_equal(imu.lin_acc_b.numpy()[1], GRAVITY_BIAS)
            np.testing.assert_array_equal(imu.ang_vel_b.numpy()[1], np.zeros(3, dtype=np.float32))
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


def test_a_reset_in_a_turn_starts_the_next_span_in_the_reads_axes():
    """Env 1 turns, then resets to a heading 1 rad on, at rest, and accelerates straight ahead. At the reset step's
    read it reads the reading at rest; its first fill after reads the acceleration along its forward axis. The reset
    clears the stored orientation, so the pre-reset pose does not enter that span's mid-point axes, which would turn
    the reading by about half a radian. Env 0 turns on, unaffected."""
    imu = _Imu(2, offset=COM_B)
    imu.ang[:] = (0.0, 0.0, TURN_RATE)
    yaw, heading, accel, t = 0.0, None, 1.0, 0.0
    for step in range(6):
        for _ in range(POLICY_DECIMATION):
            yaw += TURN_RATE * POLICY_SIM_DT
            imu.quat[0] = _axis_quat((0, 0, 1), yaw)
            imu.vel[0] = TURN_SPEED * np.array([math.cos(yaw), math.sin(yaw), 0.0])
            if heading is None:
                imu.quat[1], imu.vel[1] = imu.quat[0], imu.vel[0]
            else:
                t += POLICY_SIM_DT
                imu.vel[1] = accel * t * np.array([math.cos(heading), math.sin(heading), 0.0])
            imu.update(POLICY_SIM_DT, force_recompute=False)
        if step == 3:
            heading = yaw + 1.0
            imu.reset([False, True])
            imu.quat[1] = _axis_quat((0, 0, 1), heading)
            imu.ang[1] = 0.0
        acc, ang = imu.data()
        if step == 0:
            continue
        want_turn = _turn_expected(COM_B, POLICY_DECIMATION * POLICY_SIM_DT)
        np.testing.assert_allclose(acc[0], want_turn, rtol=0, atol=1e-4, err_msg=f"step {step}, env 0")
        if step == 3:
            np.testing.assert_allclose(acc[1], np.zeros(3), rtol=0, atol=1e-5)
            np.testing.assert_array_equal(ang[1], np.zeros(3, dtype=np.float32))
        elif step > 3:
            np.testing.assert_allclose(acc[1], [accel, 0.0, 0.0], rtol=0, atol=1e-4, err_msg=f"step {step}, env 1")
