"""Mecanum wheel kinematics — single source of truth for sim and real.

The KINEMATIC_MATRIX defined here is imported by both the ROS2 hardware
nodes and the Isaac Lab action term (actions.py converts it to a PyTorch
tensor).  This eliminates any risk of sim-real kinematic drift.

Note: WHEEL_AXIS_SIGNS are NOT baked into this matrix.  The matrix
works in the motor frame, positive forward on every wheel.  The signs
compensate for USD revolute-joint axis orientation in Isaac Sim: the
action term applies them to its targets and the encoder observations to
their joint readings, so the sim's commands and readings are in the
motor frame too.  The real motors don't need that correction.
"""

import numpy as np

from strafer_shared.constants import (
    K,
    WHEEL_RADIUS,
    WHEEL_BASE,
    TRACK_WIDTH,
    MAX_LINEAR_VEL,
    MAX_ANGULAR_VEL,
    MAX_WHEEL_ANGULAR_VEL,
    RADIANS_TO_ENCODER_TICKS,
    ENCODER_TICKS_TO_RADIANS,
)

# Combined lever arm for rotation
_K = K
_r = WHEEL_RADIUS

# Forward kinematic matrix: body velocities [vx, vy, omega] -> wheel angular velocities
# Rows: [FL, FR, RL, RR]
KINEMATIC_MATRIX = np.array(
    [
        [1.0 / _r, -1.0 / _r, -_K / _r],  # wheel_1 = Front-Left
        [1.0 / _r, 1.0 / _r, _K / _r],  # wheel_2 = Front-Right
        [1.0 / _r, 1.0 / _r, -_K / _r],  # wheel_3 = Rear-Left
        [1.0 / _r, -1.0 / _r, _K / _r],  # wheel_4 = Rear-Right
    ],
    dtype=np.float64,
)

# Inverse kinematic matrix: wheel angular velocities -> body velocities [vx, vy, omega]
INVERSE_KINEMATIC_MATRIX = np.array(
    [
        [_r / 4.0, _r / 4.0, _r / 4.0, _r / 4.0],  # vx
        [-_r / 4.0, _r / 4.0, _r / 4.0, -_r / 4.0],  # vy
        [-_r / (4.0 * _K), _r / (4.0 * _K), -_r / (4.0 * _K), _r / (4.0 * _K)],  # omega
    ],
    dtype=np.float64,
)

def normalized_to_wheel_velocities(
    vx_norm: float, vy_norm: float, omega_norm: float
) -> np.ndarray:
    """Convert normalized [-1,1] commands to wheel angular velocities in rad/s.

    Only the single wheels are limited here. MecanumWheelAction.process_actions()
    first slows the whole twist (``l1_clamp_twist``), and adds motor dynamics,
    delay and slew rate, which are sim-only.

    Args:
        vx_norm: Forward velocity, normalized [-1, 1].
        vy_norm: Strafe left velocity, normalized [-1, 1].
        omega_norm: CCW rotation, normalized [-1, 1].

    Returns:
        Array of shape (4,): wheel angular velocities [FL, FR, RL, RR] in rad/s.
    """
    vx_norm = np.clip(vx_norm, -1.0, 1.0)
    vy_norm = np.clip(vy_norm, -1.0, 1.0)
    omega_norm = np.clip(omega_norm, -1.0, 1.0)

    body_vel = np.array(
        [
            vx_norm * MAX_LINEAR_VEL,
            vy_norm * MAX_LINEAR_VEL,
            omega_norm * MAX_ANGULAR_VEL,
        ],
        dtype=np.float64,
    )

    wheel_vels = KINEMATIC_MATRIX @ body_vel
    wheel_vels = np.clip(wheel_vels, -MAX_WHEEL_ANGULAR_VEL, MAX_WHEEL_ANGULAR_VEL)
    return wheel_vels


def twist_to_wheel_velocities(vx: float, vy: float, omega: float) -> np.ndarray:
    """Convert physical body velocities (m/s, rad/s) to wheel angular velocities.

    Args:
        vx: Forward velocity in m/s.
        vy: Strafe left velocity in m/s.
        omega: CCW rotation in rad/s.

    Returns:
        Array of shape (4,): wheel angular velocities [FL, FR, RL, RR] in rad/s.
    """
    body_vel = np.array([vx, vy, omega], dtype=np.float64)
    wheel_vels = KINEMATIC_MATRIX @ body_vel
    wheel_vels = np.clip(wheel_vels, -MAX_WHEEL_ANGULAR_VEL, MAX_WHEEL_ANGULAR_VEL)
    return wheel_vels


def l1_clamp_twist(
    vx: float, vy: float, omega: float,
    *,
    vel_cap_linear_m_s: float,
    vel_cap_angular_rad_s: float,
) -> tuple[float, float, float]:
    """Slow a twist to within both caps and the wheels' top speed by one
    factor on vx, vy and omega.

    One factor keeps the curve the command asks for. With a limit on the
    driving alone the robot would turn tighter than asked, and with a
    limit per axis or per wheel it would also head elsewhere.

    The linear cap bounds ``|vx| + |vy|``. The fastest wheel's rim runs at
    ``|vx| + |vy| + K |omega|`` (for any signs of the three, one row of
    ``KINEMATIC_MATRIX`` adds them all up, forward or backward), and
    ``MAX_WHEEL_ANGULAR_VEL`` allows it ``MAX_LINEAR_VEL``. With both caps at
    half of the full ones or less the wheels never ask for more than the
    caps do.

    Scalar form for single-tick callers (the robot's inference node and
    motor driver, unit tests). Sim's num_envs-parallel path uses
    ``l1_clamp_twist_batched`` below; the two forms must produce
    identical outputs for identical inputs (asserted in
    strafer_lab/tests/contracts/test_action_clamp.py).
    """
    l1, turn = abs(vx) + abs(vy), abs(omega)
    limits = (
        (l1, vel_cap_linear_m_s),
        (turn, vel_cap_angular_rad_s),
        (l1 + K * turn, MAX_LINEAR_VEL),
    )
    scale = min([1.0] + [limit / asked for asked, limit in limits if asked > limit])
    return float(vx * scale), float(vy * scale), float(omega * scale)


def l1_clamp_twist_batched(
    body_velocities,
    *,
    vel_cap_linear_m_s,
    vel_cap_angular_rad_s,
):
    """Torch-vectorized form of :func:`l1_clamp_twist` for sim training.

    Args:
        body_velocities: Tensor of shape ``(..., 3)`` whose last axis is
            ``(vx, vy, omega)`` in (m/s, m/s, rad/s).
        vel_cap_linear_m_s: Cap on ``|vx| + |vy|``: a float, or a tensor of
            the leading axes' shape (one cap per env).
        vel_cap_angular_rad_s: Cap on ``|omega|``, in the same forms.

    Returns:
        New tensor with the same shape and dtype as ``body_velocities``.
    """
    import torch  # local import keeps torch optional at module load

    l1, turn = body_velocities[..., :2].abs().sum(-1), body_velocities[..., 2].abs()
    scale = torch.ones_like(l1)
    limits = (
        (l1, vel_cap_linear_m_s),
        (turn, vel_cap_angular_rad_s),
        (l1 + K * turn, MAX_LINEAR_VEL),
    )
    for asked, limit in limits:
        scale = torch.where(asked > limit, torch.minimum(scale, limit / asked), scale)
    return body_velocities * scale.unsqueeze(-1)


def wheel_vels_to_ticks_per_sec(wheel_vels_rad_s: np.ndarray) -> np.ndarray:
    """Convert wheel angular velocities (rad/s) to encoder ticks per second.

    Args:
        wheel_vels_rad_s: Array of shape (4,) in rad/s.

    Returns:
        Array of shape (4,) in ticks/sec (for RoboClaw SpeedM1/M2).
    """
    return wheel_vels_rad_s * RADIANS_TO_ENCODER_TICKS


def encoder_ticks_to_body_velocity(
    ticks_per_sec: np.ndarray,
) -> tuple[float, float, float]:
    """Convert encoder tick rates to body velocity using inverse kinematics.

    Args:
        ticks_per_sec: Array of shape (4,) [FL, FR, RL, RR] in ticks/sec.

    Returns:
        Tuple of (vx, vy, omega) in (m/s, m/s, rad/s).
    """
    wheel_vels = ticks_per_sec * ENCODER_TICKS_TO_RADIANS
    body_vel = INVERSE_KINEMATIC_MATRIX @ wheel_vels
    return float(body_vel[0]), float(body_vel[1]), float(body_vel[2])
