"""The step-mean IMU's arithmetic: the mean acceleration since the sensor's previous fill, in the span's mid-point axes.

Isaac Lab's PhysX IMU (``isaaclab_physx/sensors/imu``) differences the sensor point's world velocity against the one
stored at its previous fill and divides by the dt of the last ``update()``. Under the scene's lazy sensor update the
fill runs once per control step, when the observation terms read ``data``, so the velocity change spans
``decimation`` physics steps while the divisor is one: the dynamic acceleration reads ``decimation`` times the
sensor point's mean acceleration over the step. Here each env accumulates the time since its previous fill, and the
fill divides by it, so the reading is the mean acceleration since the previous fill under either update mode: one
control step lazily, one physics step eagerly.

The mean is expressed in the span's mid-point axes: the slerp midpoint of the sensor's orientation at the previous
fill and at this one (normalize(q_prev + s q_now), s the sign of their dot product). Gravity is expressed in the axes
at the read. When the body-frame acceleration is steady over the span, this is its mean to first order in the span's
turn: a steady turn reads sinc(wT/2) (w x v_p), with v_p the sensor point's velocity in body axes and
sinc(x) = sin(x)/x, where the axes at the read would turn it by half the span's rotation. The angular velocity is the
instantaneous rate at the read, as the robot's node reads its newest sample.

An env not stepped since its reset reads the reading at rest: zero angular velocity, and the gravity bias in the
read's axes. Isaac Lab's kernel skips that env, since PhysX's velocities may still hold the pre-reset values there;
the reading at rest reads none of them, and rests on the resets writing zero velocities. Its stored velocity stays the
reset's zero and its stored orientation stays cleared, so the first fill after a reset uses its own read's axes.

``step_mean_imu_update_kernel`` follows Isaac Lab's ``imu_update_kernel`` (v3.0.0-beta2.patch1; BSD-3-Clause,
Copyright (c) 2022-2026, The Isaac Lab Project Developers). It replaces the scalar ``inv_dt`` with the per-env elapsed
time, which it clears after a fill, rotates the mean by the mid-point axes, and writes the reading at rest where
Isaac Lab's returns. An env with no elapsed time keeps its outputs, its stored velocity and its stored orientation,
so a velocity written between two fills lands in the next span; Isaac Lab's sensor reaches that case only with no
``update()`` between fills, which ``SensorBase`` never does. The launch helpers take warp arrays only, so the
arithmetic runs without Kit; like Isaac Lab's launches, they run over the sensor's ``num_envs``.
"""

from __future__ import annotations

import warp as wp


@wp.kernel
def step_mean_imu_update_kernel(
    env_mask: wp.array(dtype=wp.bool),
    transforms: wp.array(dtype=wp.transformf),
    velocities: wp.array(dtype=wp.spatial_vectorf),
    coms: wp.array(dtype=wp.transformf),
    offset_pos_b: wp.array(dtype=wp.vec3f),
    offset_quat_b: wp.array(dtype=wp.quatf),
    gravity_bias_w: wp.array(dtype=wp.vec3f),
    prev_lin_vel_w: wp.array(dtype=wp.vec3f),
    prev_quat_s: wp.array(dtype=wp.quatf),
    elapsed: wp.array(dtype=wp.float32),
    timestamp: wp.array(dtype=wp.float32),
    out_ang_vel_b: wp.array(dtype=wp.vec3f),
    out_lin_acc_b: wp.array(dtype=wp.vec3f),
):
    idx = wp.tid()
    if not env_mask[idx]:
        return

    body_quat = wp.transform_get_rotation(transforms[idx])
    sensor_quat = body_quat * offset_quat_b[idx]

    # Not stepped since its reset: the reading at rest, which reads no velocity (PhysX's may be the pre-reset ones)
    if timestamp[idx] == 0.0:
        out_ang_vel_b[idx] = wp.vec3f(0.0, 0.0, 0.0)
        out_lin_acc_b[idx] = wp.quat_rotate_inv(sensor_quat, gravity_bias_w[idx])
        return
    span = elapsed[idx]
    if span <= 0.0:
        return

    lin_vel_w = wp.spatial_top(velocities[idx])
    ang_vel_w = wp.spatial_bottom(velocities[idx])

    # The sensor point's velocity: the center of mass's, plus omega x the offset from it
    com_pos_b = wp.transform_get_translation(coms[idx])
    lever_arm = wp.quat_rotate(body_quat, offset_pos_b[idx] - com_pos_b)
    lin_vel_w = lin_vel_w + wp.cross(ang_vel_w, lever_arm)

    # The span's mid-point axes: the slerp midpoint of the previous fill's orientation and this one, or this one's
    # where none is stored (the first fill, or the first after a reset)
    q_prev = prev_quat_s[idx]
    q_mid = sensor_quat
    if wp.dot(q_prev, q_prev) > 0.0:
        sign = 1.0
        if wp.dot(q_prev, sensor_quat) < 0.0:
            sign = -1.0
        q_mid = wp.normalize(q_prev + sign * sensor_quat)

    # The mean acceleration since the previous fill, in the mid-point axes; gravity in the read's
    mean_acc_w = (lin_vel_w - prev_lin_vel_w[idx]) * (1.0 / span)

    out_ang_vel_b[idx] = wp.quat_rotate_inv(sensor_quat, ang_vel_w)
    out_lin_acc_b[idx] = wp.quat_rotate_inv(q_mid, mean_acc_w) + wp.quat_rotate_inv(sensor_quat, gravity_bias_w[idx])

    prev_lin_vel_w[idx] = lin_vel_w
    prev_quat_s[idx] = sensor_quat
    elapsed[idx] = 0.0


@wp.kernel
def add_elapsed_kernel(elapsed: wp.array(dtype=wp.float32), dt: wp.float32):
    idx = wp.tid()
    elapsed[idx] = elapsed[idx] + dt


@wp.kernel
def clear_span_kernel(
    env_mask: wp.array(dtype=wp.bool), elapsed: wp.array(dtype=wp.float32), prev_quat_s: wp.array(dtype=wp.quatf)
):
    idx = wp.tid()
    if env_mask[idx]:
        elapsed[idx] = 0.0
        prev_quat_s[idx] = wp.quatf(0.0, 0.0, 0.0, 0.0)


def add_elapsed(elapsed: wp.array, dt: float, num_envs: int, device: str) -> None:
    """Every env's time since its previous fill grows by one update's dt."""
    wp.launch(add_elapsed_kernel, dim=num_envs, inputs=[elapsed, float(dt)], device=device)


def clear_span(env_mask: wp.array, elapsed: wp.array, prev_quat_s: wp.array, num_envs: int, device: str) -> None:
    """The masked envs start a new span (at their reset): no elapsed time and no stored orientation."""
    wp.launch(clear_span_kernel, dim=num_envs, inputs=[env_mask, elapsed, prev_quat_s], device=device)


def fill_step_mean(
    env_mask: wp.array,
    transforms: wp.array,
    velocities: wp.array,
    coms: wp.array,
    offset_pos_b: wp.array,
    offset_quat_b: wp.array,
    gravity_bias_w: wp.array,
    prev_lin_vel_w: wp.array,
    prev_quat_s: wp.array,
    elapsed: wp.array,
    timestamp: wp.array,
    out_ang_vel_b: wp.array,
    out_lin_acc_b: wp.array,
    num_envs: int,
    device: str,
) -> None:
    """Fill the masked envs' angular velocity and linear acceleration, in the sensor frame."""
    wp.launch(
        step_mean_imu_update_kernel,
        dim=num_envs,
        inputs=[
            env_mask,
            transforms,
            velocities,
            coms,
            offset_pos_b,
            offset_quat_b,
            gravity_bias_w,
            prev_lin_vel_w,
            prev_quat_s,
            elapsed,
            timestamp,
            out_ang_vel_b,
            out_lin_acc_b,
        ],
        device=device,
    )
