"""Pure helpers for the bridge's proprioceptive telemetry.

The parity-critical logic here is the wheels' order and frame. The node
takes its encoder field from the wheel velocities and its body velocity
from odom, whose twist the robot's driver computes from them. So the bridge
must emit the wheels in the canonical
:data:`~strafer_shared.constants.WHEEL_JOINT_NAMES` order and the motor
frame, and odom's twist as their kinematics. Those mappings are worth
unit-testing without a simulator, so they live here
(pure — no ``warp`` / Isaac Sim / ``sensor_msgs`` imports) while the actual
message construction stays in :mod:`strafer_lab.bridge.async_publisher`
(Kit-only). Importable in the pxr-free autonomy test suite.
"""

from __future__ import annotations

import numpy as np

from strafer_shared.constants import WHEEL_AXIS_SIGNS, WHEEL_JOINT_NAMES
from strafer_shared.mecanum_kinematics import INVERSE_KINEMATIC_MATRIX


def resolve_wheel_indices(joint_names) -> list[int]:
    """Indices of the wheel drive joints within an articulation's DOF order.

    Mirrors the training-side ``_get_wheel_joint_indices`` lookup so the sim
    bridge and the gym env pull the same four columns from ``joint_vel`` /
    ``joint_pos``. Returns the indices in canonical
    ``WHEEL_JOINT_NAMES`` order (``[FL, FR, RL, RR]``).
    """
    names = list(joint_names)
    indices: list[int] = []
    for name in WHEEL_JOINT_NAMES:
        try:
            indices.append(names.index(name))
        except ValueError:
            raise ValueError(
                f"Wheel joint {name!r} not found in articulation joints {names}"
            )
    return indices


def ordered_wheel_values(indices, values) -> list[float]:
    """Select per-wheel scalars in canonical ``WHEEL_JOINT_NAMES`` order.

    ``indices`` comes from :func:`resolve_wheel_indices`; ``values`` is the
    full per-joint array (any indexable of floats). Returns a plain
    ``float`` list aligned element-for-element with ``WHEEL_JOINT_NAMES``.
    """
    return [float(values[i]) for i in indices]


def motor_frame_wheel_values(indices, values) -> list[float]:
    """Per-wheel scalars in canonical order and in the motor frame: positive rolls a wheel forward, on every wheel.

    The sim's USD drive axes point -Y of ``body_link`` on the left wheels, so their joint values are negated against
    the robot's. ``WHEEL_AXIS_SIGNS`` turns them back, as training's encoder terms do, so the bridge publishes what
    the robot's driver publishes.
    """
    return [sign * value for sign, value in zip(WHEEL_AXIS_SIGNS, ordered_wheel_values(indices, values))]


def odom_twist_from_wheel_rates(rates) -> tuple[float, float, float]:
    """``(vx, vy, omega)`` from motor-frame wheel rates in rad/s: their inverse kinematics, the driver's odom twist."""
    vx, vy, omega = INVERSE_KINEMATIC_MATRIX @ np.asarray(rates, dtype=np.float64)
    return float(vx), float(vy), float(omega)
