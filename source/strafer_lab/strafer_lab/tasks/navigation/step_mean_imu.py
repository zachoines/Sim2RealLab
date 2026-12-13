"""The D555 IMU: Isaac Lab's PhysX IMU whose linear acceleration is the mean since its previous fill.

Isaac Lab's IMU divides the velocity change since its previous fill by the last update's dt. The scene updates its
sensors after every physics step and, under its default lazy sensor update, fills the IMU only when the observation
terms read it, once per control step, so the stock reading is ``decimation`` times the sensor point's acceleration.
This sensor divides by the time since the previous fill instead (``step_mean_imu_kernels``): the control step's mean
acceleration under the lazy update, at the robot's scale, expressed in the span's mid-point axes, with gravity in the
read's axes. An env not stepped since its reset reads the reading at rest. The scene keeps ``lazy_sensor_update``
True, so no other sensor changes how often it fills; the angular velocity is the stock sensor's.

The reading at rest uses the view's pose at the reset read. The D555 IMU's body is the articulation's root link, whose
pose the reset writes directly; an IMU on a non-root link could read the pre-reset pose until forward kinematics run.

Importing this module needs Kit; ``d555_cfg`` names the class by its import string.
"""

from __future__ import annotations

from collections.abc import Sequence

import warp as wp
from isaaclab_physx.sensors.imu import Imu

from .step_mean_imu_kernels import add_elapsed, clear_span, fill_step_mean


class StepMeanImu(Imu):
    """An IMU whose dynamic acceleration is the sensor point's mean acceleration since its previous fill."""

    def update(self, dt: float, force_recompute: bool = False):
        if self._is_initialized:
            add_elapsed(self._elapsed, dt, self._num_envs, self._device)
        super().update(dt, force_recompute)

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None):
        env_mask = self._resolve_indices_and_mask(env_ids, env_mask)
        super().reset(None, env_mask)
        clear_span(env_mask, self._elapsed, self._prev_quat_s, self._num_envs, self._device)

    def _initialize_buffers_impl(self):
        super()._initialize_buffers_impl()
        self._elapsed = wp.zeros(self._view.count, dtype=wp.float32, device=self._device)
        self._prev_quat_s = wp.zeros(self._view.count, dtype=wp.quatf, device=self._device)  # none stored

    def _update_buffers_impl(self, env_mask: wp.array | None = None):
        env_mask = self._resolve_indices_and_mask(None, env_mask)
        wp.copy(self._coms_buffer, self._view.get_coms().view(wp.transformf))
        fill_step_mean(
            env_mask,
            self._view.get_transforms().view(wp.transformf),
            self._view.get_velocities().view(wp.spatial_vectorf),
            self._coms_buffer,
            self._offset_pos_b,
            self._offset_quat_b,
            self._gravity_bias_w,
            self._prev_lin_vel_w,
            self._prev_quat_s,
            self._elapsed,
            self._timestamp,
            self._data._ang_vel_b,
            self._data._lin_acc_b,
            self._num_envs,
            self._device,
        )
