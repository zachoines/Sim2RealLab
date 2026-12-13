"""The step-mean IMU's arithmetic: Isaac Lab's PhysX IMU fill, divided by the time since the sensor's previous fill.

Isaac Lab's PhysX IMU (``isaaclab_physx/sensors/imu``) differences the sensor point's world velocity against the one
stored at its previous fill and divides by the dt of the last ``update()``. Under the scene's lazy sensor update the
fill runs once per control step, when the observation terms read ``data``, so the velocity change spans
``decimation`` physics steps while the divisor is one: the dynamic acceleration reads ``decimation`` times the
sensor point's mean acceleration over the step. Here each env accumulates the time since its previous fill, and the
fill divides by it, so the reading is the mean acceleration since the previous fill under either update mode: one
control step lazily, one physics step eagerly. The angular velocity and the gravity bias take Isaac Lab's path
unchanged.

``step_mean_imu_update_kernel`` is Isaac Lab's ``imu_update_kernel`` (v3.0.0-beta2.patch1; BSD-3-Clause, Copyright
(c) 2022-2026, The Isaac Lab Project Developers) with its scalar ``inv_dt`` replaced by the per-env elapsed time,
which it clears after a fill. An env with no elapsed time keeps its outputs and its stored velocity, so a velocity
written between two fills lands in the next span; Isaac Lab's sensor reaches that case only with no ``update()``
between fills, which ``SensorBase`` never does. The launch helpers take warp arrays only, so the arithmetic runs
without Kit; like Isaac Lab's launches, they run over the sensor's ``num_envs``.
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
    elapsed: wp.array(dtype=wp.float32),
    timestamp: wp.array(dtype=wp.float32),
    out_ang_vel_b: wp.array(dtype=wp.vec3f),
    out_lin_acc_b: wp.array(dtype=wp.vec3f),
):
    idx = wp.tid()
    if not env_mask[idx]:
        return

    # Not stepped since its reset: PhysX's velocities still hold the pre-reset values (as Isaac Lab's kernel).
    if timestamp[idx] == 0.0:
        return
    span = elapsed[idx]
    if span <= 0.0:
        return

    body_quat = wp.transform_get_rotation(transforms[idx])
    sensor_quat = body_quat * offset_quat_b[idx]

    lin_vel_w = wp.spatial_top(velocities[idx])
    ang_vel_w = wp.spatial_bottom(velocities[idx])

    # The sensor point's velocity: the center of mass's, plus omega x the offset from it
    com_pos_b = wp.transform_get_translation(coms[idx])
    lever_arm = wp.quat_rotate(body_quat, offset_pos_b[idx] - com_pos_b)
    lin_vel_w = lin_vel_w + wp.cross(ang_vel_w, lever_arm)

    # The mean acceleration since the previous fill
    lin_acc_w = (lin_vel_w - prev_lin_vel_w[idx]) * (1.0 / span) + gravity_bias_w[idx]

    out_ang_vel_b[idx] = wp.quat_rotate_inv(sensor_quat, ang_vel_w)
    out_lin_acc_b[idx] = wp.quat_rotate_inv(sensor_quat, lin_acc_w)

    prev_lin_vel_w[idx] = lin_vel_w
    elapsed[idx] = 0.0


@wp.kernel
def add_elapsed_kernel(elapsed: wp.array(dtype=wp.float32), dt: wp.float32):
    idx = wp.tid()
    elapsed[idx] = elapsed[idx] + dt


@wp.kernel
def clear_elapsed_kernel(env_mask: wp.array(dtype=wp.bool), elapsed: wp.array(dtype=wp.float32)):
    idx = wp.tid()
    if env_mask[idx]:
        elapsed[idx] = 0.0


def add_elapsed(elapsed: wp.array, dt: float, num_envs: int, device: str) -> None:
    """Every env's time since its previous fill grows by one update's dt."""
    wp.launch(add_elapsed_kernel, dim=num_envs, inputs=[elapsed, float(dt)], device=device)


def clear_elapsed(env_mask: wp.array, elapsed: wp.array, num_envs: int, device: str) -> None:
    """The masked envs start a new span (at their reset)."""
    wp.launch(clear_elapsed_kernel, dim=num_envs, inputs=[env_mask, elapsed], device=device)


def fill_step_mean(
    env_mask: wp.array,
    transforms: wp.array,
    velocities: wp.array,
    coms: wp.array,
    offset_pos_b: wp.array,
    offset_quat_b: wp.array,
    gravity_bias_w: wp.array,
    prev_lin_vel_w: wp.array,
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
            elapsed,
            timestamp,
            out_ang_vel_b,
            out_lin_acc_b,
        ],
        device=device,
    )
