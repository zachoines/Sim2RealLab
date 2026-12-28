"""Parity + correctness tests for the body-frame twist clamp.

The chassis cannot deliver max-forward + max-strafe simultaneously
because each mecanum wheel has a single motor capped at
``MAX_WHEEL_ANGULAR_VEL``. The Jetson inference node slows the
body-frame twist by one factor to within an L1 budget on ``(vx, vy)``,
a cap on ``omega`` and that wheel limit before publishing ``/cmd_vel``,
so the commanded heading and curve are preserved. Sim's
``MecanumWheelAction.process_actions`` applies the same clamp at the
same point in the action pipeline.

These tests pin three properties:

1. **Cross-lane parity.** The scalar form
   (``strafer_shared.mecanum_kinematics.l1_clamp_twist`` — the Jetson
   call site) and the torch-batched form
   (``l1_clamp_twist_batched`` — the sim call site) produce identical
   outputs to within float roundoff for the same ``(vx, vy, omega)``
   input. This anchors the one-source-of-truth claim.
2. **Heading and curve preservation.** Above-cap commands scale
   ``(vx, vy, omega)`` jointly; ``atan2(vy, vx)`` and the ratio of
   turning to driving are unchanged. Per-wheel clipping (which
   sim's ``torch.clamp`` would do downstream without the L1 stage in
   front) would skew the heading; this test would catch a regression
   to that behavior.
3. **Downstream wheel cap.** After the clamp + inverse kinematics every
   wheel velocity is within ``MAX_WHEEL_ANGULAR_VEL``, so the per-wheel
   ``torch.clamp`` after the kinematics bends no curve.

The tests do not launch Isaac Sim. The batched helper is exercised
directly on CPU tensors; the action-term integration is verified at
the helper boundary, since the helper is the entire delta between
the pre- and post-brief sim behavior.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from strafer_shared.constants import (
    MAX_ANGULAR_VEL,
    MAX_LINEAR_VEL,
    MAX_WHEEL_ANGULAR_VEL,
    NAV_VEL_SCALE,
)
from strafer_shared.mecanum_kinematics import (
    KINEMATIC_MATRIX,
    l1_clamp_twist,
    l1_clamp_twist_batched,
)


# Sim caps: the training action term's _velocity_scale resolves normalized
# [-1, 1]^3 to (MAX_LINEAR_VEL, MAX_LINEAR_VEL, MAX_ANGULAR_VEL), so the L1
# budget is the full hardware envelope.
_SIM_LIN_CAP = MAX_LINEAR_VEL
_SIM_ANG_CAP = MAX_ANGULAR_VEL

# Jetson caps under default NAV_VEL_SCALE=0.5; used for the cross-lane
# parity sweep so the test covers a realistic deployment configuration
# in addition to the sim configuration.
_JETSON_LIN_CAP = NAV_VEL_SCALE * MAX_LINEAR_VEL
_JETSON_ANG_CAP = NAV_VEL_SCALE * MAX_ANGULAR_VEL


# -----------------------------------------------------------------------------
# Cross-lane parity (helper level)
# -----------------------------------------------------------------------------


class TestCrossLaneParity:
    """The scalar form (Jetson) and the batched form (sim) must be
    numerically identical for the same input + caps. This is the
    one-source-of-truth anchor.
    """

    @pytest.mark.parametrize(
        "vx,vy,omega",
        [
            (0.0, 0.0, 0.0),
            (0.3, 0.4, 1.5),                              # within budget
            (0.99 * _SIM_LIN_CAP, 0.99 * _SIM_LIN_CAP, 0.0),   # over budget
            (1.55, 1.55, 4.15),                           # brief's worst case
            (-0.9, 0.3, -3.0),                            # mixed signs
            (0.0, 0.0, 10.0),                             # omega only, over cap
            (-1.0, -1.0, -10.0),                          # all over, negative
        ],
    )
    @pytest.mark.parametrize(
        "lin_cap,ang_cap",
        [
            (_SIM_LIN_CAP, _SIM_ANG_CAP),     # sim configuration
            (_JETSON_LIN_CAP, _JETSON_ANG_CAP),  # default Jetson configuration
        ],
    )
    def test_scalar_and_batched_agree(
        self, vx, vy, omega, lin_cap, ang_cap
    ):
        scalar_out = l1_clamp_twist(
            vx, vy, omega,
            vel_cap_linear_m_s=lin_cap,
            vel_cap_angular_rad_s=ang_cap,
        )
        body = torch.tensor(
            [[vx, vy, omega]], dtype=torch.float64
        )
        batched_out = l1_clamp_twist_batched(
            body,
            vel_cap_linear_m_s=lin_cap,
            vel_cap_angular_rad_s=ang_cap,
        )
        np.testing.assert_allclose(
            batched_out.squeeze(0).numpy(),
            np.asarray(scalar_out, dtype=np.float64),
            atol=1e-12,
            rtol=0,
        )

    def test_jetson_alias_is_the_shared_helper(self):
        """``strafer_inference.obs_pipeline.l1_clamp_velocity`` must be
        the same callable as ``strafer_shared.mecanum_kinematics.l1_clamp_twist``
        — the alias migration path. A future refactor that breaks this
        identity should also remove the alias (and update the inference
        node call site).

        Skips where no ROS 2 workspace is sourced, as on the sim host
        (``strafer_inference`` is not on ``sys.path``); the Jetson-side ``colcon test --packages-select
        strafer_inference`` covers the alias by exercising the
        ``l1_clamp_velocity`` import directly.
        """
        obs_pipeline = pytest.importorskip("strafer_inference.obs_pipeline")
        assert obs_pipeline.l1_clamp_velocity is l1_clamp_twist


# -----------------------------------------------------------------------------
# Within-budget no-op
# -----------------------------------------------------------------------------


class TestWithinBudgetPassthrough:
    """Below-cap commands must pass through unchanged. The L1 clamp is
    not a smoothing filter — it intervenes only when the chassis can't
    deliver the command.
    """

    BELOW = [
        (0.3, 0.4, 1.0),
        (-0.2, 0.1, -0.5),
        (0.57 * _SIM_LIN_CAP, -0.4 * _SIM_LIN_CAP, 0.0),  # 0.97 of the linear cap
        (0.0, 0.0, -0.97 * _SIM_ANG_CAP),  # of the angular one
        (0.37 * _SIM_LIN_CAP, 0.2 * _SIM_LIN_CAP, -0.4 * _SIM_ANG_CAP),  # of the outer wheel's limit
    ]

    @pytest.mark.parametrize("twist", BELOW)
    def test_scalar_below_cap_unchanged(self, twist):
        out = l1_clamp_twist(
            *twist,
            vel_cap_linear_m_s=_SIM_LIN_CAP,
            vel_cap_angular_rad_s=_SIM_ANG_CAP,
        )
        assert out == twist

    def test_batched_below_cap_unchanged(self):
        body = torch.tensor(self.BELOW, dtype=torch.float32)
        out = l1_clamp_twist_batched(
            body,
            vel_cap_linear_m_s=_SIM_LIN_CAP,
            vel_cap_angular_rad_s=_SIM_ANG_CAP,
        )
        assert torch.equal(out, body)

    def test_at_cap_exactly_unchanged(self):
        """``|vx| + |vy| == cap`` is the boundary; the clamp must not
        engage (no off-by-one rounding at the threshold).
        """
        vx_in = 0.6 * _SIM_LIN_CAP
        vy_in = 0.4 * _SIM_LIN_CAP
        vx, vy, _ = l1_clamp_twist(
            vx_in, vy_in, 0.0,
            vel_cap_linear_m_s=_SIM_LIN_CAP,
            vel_cap_angular_rad_s=_SIM_ANG_CAP,
        )
        assert vx == pytest.approx(vx_in)
        assert vy == pytest.approx(vy_in)


# -----------------------------------------------------------------------------
# Above-cap heading preservation
# -----------------------------------------------------------------------------


class TestHeadingPreservation:
    """The core correctness anchor: scaling ``(vx, vy)`` jointly keeps
    the commanded heading. Clipping per-axis (the pre-brief behavior
    sim exhibited) would skew it.
    """

    @pytest.mark.parametrize(
        "vx_in,vy_in",
        [
            (0.9 * _SIM_LIN_CAP, 0.7 * _SIM_LIN_CAP),
            (-1.2, 0.4),
            (0.5, -0.8),
            (_SIM_LIN_CAP, _SIM_LIN_CAP),
        ],
    )
    def test_scalar_heading_preserved(self, vx_in, vy_in):
        original_heading = math.atan2(vy_in, vx_in)
        vx, vy, _ = l1_clamp_twist(
            vx_in, vy_in, 0.0,
            vel_cap_linear_m_s=_SIM_LIN_CAP,
            vel_cap_angular_rad_s=_SIM_ANG_CAP,
        )
        clamped_heading = math.atan2(vy, vx)
        assert clamped_heading == pytest.approx(original_heading)
        # And L1 budget is honoured.
        assert abs(vx) + abs(vy) <= _SIM_LIN_CAP + 1e-9

    def test_batched_heading_preserved_vectorized(self):
        body = torch.tensor(
            [
                [0.9 * _SIM_LIN_CAP, 0.7 * _SIM_LIN_CAP, 0.0],
                [-1.2, 0.4, 0.0],
                [0.5, -0.8, 0.0],
                [_SIM_LIN_CAP, _SIM_LIN_CAP, 0.0],
            ],
            dtype=torch.float64,
        )
        out = l1_clamp_twist_batched(
            body,
            vel_cap_linear_m_s=_SIM_LIN_CAP,
            vel_cap_angular_rad_s=_SIM_ANG_CAP,
        )
        original_headings = torch.atan2(body[:, 1], body[:, 0])
        clamped_headings = torch.atan2(out[:, 1], out[:, 0])
        torch.testing.assert_close(
            clamped_headings, original_headings, atol=1e-12, rtol=0
        )


# -----------------------------------------------------------------------------
# Above-cap curve preservation
# -----------------------------------------------------------------------------


def _assert_slowed_whole(out, twist, lin_cap, ang_cap):
    """``out`` is ``twist`` times one positive factor, and the limit that binds is reached exactly: a cap or the wheels'."""
    out, twist = np.asarray(out, dtype=np.float64), np.asarray(twist, dtype=np.float64)
    factor = np.linalg.norm(out) / np.linalg.norm(twist)
    np.testing.assert_allclose(out, factor * twist, rtol=1e-12)
    wheels = np.abs(KINEMATIC_MATRIX @ out).max() / MAX_WHEEL_ANGULAR_VEL
    assert max(np.abs(out[:2]).sum() / lin_cap, abs(out[2]) / ang_cap, wheels) == pytest.approx(1.0, abs=1e-12)


class TestCurvePreservation:
    """The ratio ``omega : vx : vy`` is the curve the policy asked for.
    It survives whichever limit binds, for every combination of signs.
    """

    TWISTS = [
        (1.2, 0.4, 1.5),  # only the linear cap is exceeded
        (0.3, 0.2, 3.5),  # only the angular cap
        (1.4, 1.0, 4.0),  # both, the linear one by more
        (0.9, 0.1, 4.1),  # both, the angular one by more
    ]  # at the full caps the wheels' limit is the one that binds on all four
    SIGNS = [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]

    @pytest.mark.parametrize("lin_cap,ang_cap", [(_JETSON_LIN_CAP, _JETSON_ANG_CAP), (_SIM_LIN_CAP, _SIM_ANG_CAP)])
    @pytest.mark.parametrize("twist", TWISTS)
    def test_scalar_keeps_the_curve(self, twist, lin_cap, ang_cap):
        for signs in self.SIGNS:
            asked = [v * s for v, s in zip(twist, signs)]
            out = l1_clamp_twist(*asked, vel_cap_linear_m_s=lin_cap, vel_cap_angular_rad_s=ang_cap)
            _assert_slowed_whole(out, asked, lin_cap, ang_cap)

    def test_batched_keeps_the_curve_under_one_cap_per_env(self):
        asked = torch.tensor(self.TWISTS, dtype=torch.float64)[:, None] * torch.tensor(self.SIGNS)
        asked = asked.flatten(0, 1)
        scale = torch.linspace(0.255, 1.0, len(asked), dtype=torch.float64)
        lin_caps, ang_caps = scale * _SIM_LIN_CAP, scale * _SIM_ANG_CAP
        out = l1_clamp_twist_batched(
            asked, vel_cap_linear_m_s=lin_caps, vel_cap_angular_rad_s=ang_caps
        )
        for row in zip(out, asked, lin_caps, ang_caps):
            _assert_slowed_whole(*row)


# -----------------------------------------------------------------------------
# Downstream wheel cap
# -----------------------------------------------------------------------------


class TestPostClampWheelCap:
    """After the clamp no wheel is asked for more than
    ``MAX_WHEEL_ANGULAR_VEL``, so the per-wheel ``torch.clamp`` downstream
    in ``MecanumWheelAction.process_actions`` saturates no wheel on its own
    and distorts neither heading nor curve. Without turning, the L1 budget
    alone does it. With turning, both caps can hold and a wheel still be
    asked for twice its limit; the factor's third limit is for that.
    """

    @pytest.mark.parametrize(
        "vx_in,vy_in",
        [
            (_SIM_LIN_CAP, _SIM_LIN_CAP),                # at-budget diagonal
            (-_SIM_LIN_CAP, _SIM_LIN_CAP),                # negative quadrant
            (2.0 * _SIM_LIN_CAP, 2.0 * _SIM_LIN_CAP),    # 2× over budget
            (0.5 * _SIM_LIN_CAP, 1.5 * _SIM_LIN_CAP),    # asymmetric over budget
        ],
    )
    def test_translation_only_within_wheel_cap(self, vx_in, vy_in):
        """Pure-translation commands (omega=0) post-clamp must satisfy
        the per-wheel cap, since ``|vx| + |vy| <= MAX_LINEAR_VEL =
        WHEEL_RADIUS * MAX_WHEEL_ANGULAR_VEL`` and the wheel rows
        depend only on ``(vx ± vy) / WHEEL_RADIUS``.
        """
        vx, vy, _ = l1_clamp_twist(
            vx_in, vy_in, 0.0,
            vel_cap_linear_m_s=_SIM_LIN_CAP,
            vel_cap_angular_rad_s=_SIM_ANG_CAP,
        )
        wheel_vels = KINEMATIC_MATRIX @ np.array(
            [vx, vy, 0.0], dtype=np.float64
        )
        assert np.all(np.abs(wheel_vels) <= MAX_WHEEL_ANGULAR_VEL + 1e-9), (
            f"wheel velocities exceed cap on pure-translation clamp: "
            f"{wheel_vels}"
        )

    def test_brief_worst_case_diagonal(self):
        """The brief's literal example: ``(0.99, 0.99, 0)`` normalized
        denormalizes to ``(0.99 * MAX_LINEAR_VEL, 0.99 * MAX_LINEAR_VEL,
        0)`` which would otherwise demand FL = (vx + vy) / WHEEL_RADIUS
        ≈ 64.6 rad/s — roughly 2× the motor cap. The L1 clamp scales
        both axes to halve the demand, restoring the per-wheel cap as
        an upper bound.
        """
        vx_in = 0.99 * _SIM_LIN_CAP
        vy_in = 0.99 * _SIM_LIN_CAP
        vx, vy, _ = l1_clamp_twist(
            vx_in, vy_in, 0.0,
            vel_cap_linear_m_s=_SIM_LIN_CAP,
            vel_cap_angular_rad_s=_SIM_ANG_CAP,
        )
        assert vx == pytest.approx(vy)  # 45° heading preserved
        assert abs(vx) + abs(vy) == pytest.approx(_SIM_LIN_CAP)
        wheel_vels = KINEMATIC_MATRIX @ np.array(
            [vx, vy, 0.0], dtype=np.float64
        )
        assert np.all(np.abs(wheel_vels) <= MAX_WHEEL_ANGULAR_VEL + 1e-9)

    @pytest.mark.parametrize("lin_cap,ang_cap", [(_SIM_LIN_CAP, _SIM_ANG_CAP), (_JETSON_LIN_CAP, _JETSON_ANG_CAP)])
    def test_no_wheel_exceeds_its_limit(self, lin_cap, ang_cap):
        twists = torch.from_numpy(np.random.default_rng(0).uniform(-1.5, 1.5, (2000, 3)))
        twists *= torch.tensor([_SIM_LIN_CAP, _SIM_LIN_CAP, _SIM_ANG_CAP], dtype=torch.float64)
        out = l1_clamp_twist_batched(twists, vel_cap_linear_m_s=lin_cap, vel_cap_angular_rad_s=ang_cap)
        wheels = np.abs(out.numpy() @ KINEMATIC_MATRIX.T).max(axis=1)
        assert wheels.max() <= MAX_WHEEL_ANGULAR_VEL * (1 + 1e-12)

    def test_a_twist_at_both_full_caps_is_halved(self):
        """Within both caps, and yet twice what the wheel on the outside of the turn can do."""
        out = l1_clamp_twist(
            _SIM_LIN_CAP, 0.0, _SIM_ANG_CAP,
            vel_cap_linear_m_s=_SIM_LIN_CAP,
            vel_cap_angular_rad_s=_SIM_ANG_CAP,
        )
        assert out == pytest.approx((_SIM_LIN_CAP / 2, 0.0, _SIM_ANG_CAP / 2))

    def test_at_the_deployment_caps_the_wheels_never_bind(self):
        """Half of each full cap adds up to one wheel's limit at most: there the factor is that of the two caps."""
        for twist in np.random.default_rng(1).uniform(-1.0, 1.0, (500, 3)) * (_SIM_LIN_CAP, _SIM_LIN_CAP, _SIM_ANG_CAP):
            vx, vy, omega = np.abs(twist)
            factor = min(1.0, _JETSON_LIN_CAP / (vx + vy), _JETSON_ANG_CAP / omega)
            out = l1_clamp_twist(*twist, vel_cap_linear_m_s=_JETSON_LIN_CAP, vel_cap_angular_rad_s=_JETSON_ANG_CAP)
            np.testing.assert_allclose(out, factor * twist, rtol=1e-12)


# -----------------------------------------------------------------------------
# Batched form: shape + dtype invariants
# -----------------------------------------------------------------------------


class TestBatchedShapeAndDtype:
    """Sim runs the action term over ``(num_envs, 3)`` tensors; the
    helper must preserve shape and dtype regardless of leading axes.
    """

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_dtype_round_trip(self, dtype):
        body = torch.tensor(
            [[0.3, 0.4, 1.0], [2.0, 2.0, 5.0]], dtype=dtype
        )
        out = l1_clamp_twist_batched(
            body,
            vel_cap_linear_m_s=_SIM_LIN_CAP,
            vel_cap_angular_rad_s=_SIM_ANG_CAP,
        )
        assert out.dtype == dtype
        assert out.shape == body.shape

    def test_supports_extra_leading_axes(self):
        body = torch.zeros((2, 5, 3), dtype=torch.float32)
        body[..., 0] = 2.0
        body[..., 1] = 2.0
        out = l1_clamp_twist_batched(
            body,
            vel_cap_linear_m_s=_SIM_LIN_CAP,
            vel_cap_angular_rad_s=_SIM_ANG_CAP,
        )
        assert out.shape == body.shape
        # Every element saw the same input, so the L1-sum equals cap
        # for every element after clamp.
        l1 = out[..., 0].abs() + out[..., 1].abs()
        torch.testing.assert_close(
            l1, torch.full_like(l1, _SIM_LIN_CAP), atol=1e-5, rtol=0
        )

    def test_zero_input_zero_output_no_nan(self):
        """The batched form divides by zero where the twist is zero; that
        must not reach the output.
        """
        body = torch.zeros((4, 3), dtype=torch.float32)
        out = l1_clamp_twist_batched(
            body,
            vel_cap_linear_m_s=_SIM_LIN_CAP,
            vel_cap_angular_rad_s=_SIM_ANG_CAP,
        )
        torch.testing.assert_close(out, body)
        assert not torch.isnan(out).any()

    @pytest.mark.parametrize("twist,lin_cap,ang_cap,moves", [
        ((0.0, 0.0, 0.0), 0.0, 0.0, False),
        ((0.5, -0.2, 1.0), 0.0, 1.0, False),
        ((0.5, -0.2, 1.0), 1.0, 0.0, False),
        ((0.5, -0.2, 0.0), 1.0, 0.0, True),
        ((0.0, 0.0, 1.0), 0.0, 1.0, True),
    ])
    def test_a_zero_cap_stops_what_uses_its_axis(self, twist, lin_cap, ang_cap, moves):
        """The deployment node's caps are parameters, so one may be zero:
        a stop for every twist that uses its axis, no division by zero, and
        no effect on the others.
        """
        caps = dict(vel_cap_linear_m_s=lin_cap, vel_cap_angular_rad_s=ang_cap)
        want = twist if moves else (0.0, 0.0, 0.0)
        assert l1_clamp_twist(*twist, **caps) == want
        assert torch.equal(l1_clamp_twist_batched(torch.tensor([twist]), **caps), torch.tensor([want]))
