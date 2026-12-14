"""Sim-in-the-loop carries the wheel plant, and no modelled command transport.

The bridge's wheel action term keeps its tier's motor lag, acceleration limit and wheel clamp, and drops the command
delay and hold: the deployed node's twist arrives over the rig's real transport, whose own delay and gaps stand for
them. The boot log names what it carries.

Hermetic: no Kit boot. The procroom bridge variant's cfg constructs without the scene corpus, and
``run_sim_in_the_loop`` is imported inside each test, as the sibling harness tests do.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

DROPPED = ("delay_range_s", "substep_delay_range_s", "hold_fraction_range")


def _import_rsil():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import run_sim_in_the_loop as rsil

    return rsil


@pytest.mark.parametrize("decimation,disable_terminations", [(1, True), (4, False)])
def test_the_bridge_variant_keeps_its_plant_and_drops_the_delay_and_hold(capsys, decimation, disable_terminations):
    from strafer_lab.tasks.navigation.composed_env_cfg import StraferNavCfg_BridgeAutonomy_ProcRoom

    rsil = _import_rsil()
    fresh = StraferNavCfg_BridgeAutonomy_ProcRoom().actions.wheel_velocities
    assert fresh.delay_range_s[1] > 0 and fresh.hold_fraction_range[1] > 0  # the tier models both
    cfg = StraferNavCfg_BridgeAutonomy_ProcRoom()
    rsil._apply_sim_in_the_loop_overrides(cfg, pin_yaw=0.0, disable_terminations=disable_terminations,
                                          decimation=decimation, render_interval=None)
    term = cfg.actions.wheel_velocities
    assert [getattr(term, k) for k in DROPPED] == [(0.0, 0.0)] * 3
    kept = {k: v for k, v in vars(term).items() if k not in DROPPED}
    assert kept == {k: v for k, v in vars(fresh).items() if k not in DROPPED}  # the plant, and all else, unchanged

    lines = [ln for ln in capsys.readouterr().out.splitlines() if "the bridge carries the plant:" in ln]
    assert len(lines) == 1
    line = lines[0]
    assert fresh.motor_time_constant_range[0] == fresh.motor_time_constant_range[1]  # one value: the nominal runs
    assert f"motor lag {fresh.motor_time_constant:g} s" in line
    assert f"acceleration limit drawn per env at each reset from {tuple(fresh.max_acceleration_range)} rad/s^2" in line
    assert f"wheel clamp {fresh.wheel_speed_limit:.3f} rad/s" in line and "flat in speed" in line
    assert "no modelled command delay or hold" in line and line.endswith(f"decimation {decimation}")


def _stub(**plant):
    fields = dict(delay_range_s=(0.1, 0.2), substep_delay_range_s=(0.0, 0.004), hold_fraction_range=(0.0, 0.1),
                  enable_motor_dynamics=True, motor_time_constant=0.2, motor_time_constant_range=(0.2, 0.2),
                  max_acceleration_rad_s2=200.0, max_acceleration_range=(150.0, 150.0),
                  accel_falloff_speed=float("inf"), wheel_speed_limit=30.0, speed_scale_range=None)
    fields.update(plant)
    return SimpleNamespace(**fields)


def test_a_tier_without_lag_or_limit_says_so():
    rsil = _import_rsil()
    term = _stub(enable_motor_dynamics=False, max_acceleration_rad_s2=float("inf"), wheel_speed_limit=None)
    line = rsil._carry_the_plant_only(SimpleNamespace(actions=SimpleNamespace(wheel_velocities=term), decimation=4))
    assert [getattr(term, k) for k in DROPPED] == [(0.0, 0.0)] * 3
    assert "no motor lag" in line and "no acceleration limit" in line and "no wheel clamp" in line
    assert line.endswith("decimation 4")


def test_a_drawn_lag_a_fall_off_and_a_command_envelope_are_named():
    rsil = _import_rsil()
    term = _stub(motor_time_constant_range=(0.15, 0.25), accel_falloff_speed=40.0, speed_scale_range=(0.255, 1.0))
    line = rsil._carry_the_plant_only(SimpleNamespace(actions=SimpleNamespace(wheel_velocities=term), decimation=1))
    assert "motor lag drawn per env at each reset from (0.15, 0.25) s" in line
    assert "acceleration limit 200 rad/s^2, falling off to 0 at 40 rad/s" in line  # a one-value band: the nominal runs
    assert "wheel clamp 30.000 rad/s" in line
    assert "command envelope drawn per env at each reset from (0.255, 1.0) of the caps" in line
    assert (term.motor_time_constant_range, term.accel_falloff_speed, term.speed_scale_range) == ((0.15, 0.25), 40.0,
                                                                                                    (0.255, 1.0))


def test_a_cfg_without_a_wheel_term_is_left_alone():
    rsil = _import_rsil()
    assert rsil._carry_the_plant_only(SimpleNamespace(actions=SimpleNamespace())) is None
    assert rsil._carry_the_plant_only(SimpleNamespace()) is None
