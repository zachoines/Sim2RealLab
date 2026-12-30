# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Per-source sensor outages and the node's stale-source stop, built and off by default.

During an outage a source delivers nothing new and the node repeats its last delivered reading. Once the observation
the policy acts on has carried a watched source stale for its bound (the node's timeout in control steps: 6 for the
IMU's and the driver's ``OBS_TIMEOUT_S``, 15 for the depth's ``DEPTH_TIMEOUT_S`` at 30 Hz), the env is stopped: the
commanded twist is zero and the policy's last_action holds its value from before the stop, until the source returns.
The IMU and the depth stall together on the shared USB draw, for one length; the encoders and the body velocity are one
driver reading. Each env owns its process, and binds its own noise models to it.

No Kit / GPU. Run with the pure-Python lab tests.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from types import SimpleNamespace

import pytest
import torch

from strafer_lab.tasks.navigation.sim_real_cfg import SensorFailureCfg
from strafer_shared.constants import POLICY_PERIOD_S

N = 8
STEP = POLICY_PERIOD_S
_FAILURES = SensorFailureCfg()
TIMEOUTS = {"imu": _FAILURES.imu_timeout_s, "driver": _FAILURES.driver_timeout_s, "depth": _FAILURES.depth_timeout_s}
OFF = dict(start_rate_hz={"imu": 0.0, "driver": 0.0, "depth": 0.0}, usb_stall_rate_hz=0.0, length_s_range=(1.0, 1.0),
           timeout_s=TIMEOUTS)


def _process(rates=None, usb=0.0, lengths=(0.5, 0.5), n=N, watched=None):
    from strafer_lab.tasks.navigation.mdp.sensor_outage import SOURCES, OutageProcess

    return OutageProcess(n, "cpu", STEP, rates or {}, usb, lengths, TIMEOUTS, watched or SOURCES)


def _tier(tier="Real"):
    from strafer_lab.tasks.navigation import composed_env_cfg as composed

    return getattr(composed, f"StraferNavCfg_RLDepthSubgoal_{tier}")()


def _env(models, n=N):
    """A stand-in env: what the reset event and the action term read."""
    return SimpleNamespace(num_envs=n, device="cpu", step_dt=STEP,
                           observation_manager=SimpleNamespace(_group_obs_class_instances=list(models)))


def _held(n=N):
    from strafer_lab.tasks.navigation.mdp.noise_models import HeldLastActionNoiseModelCfg

    cfg = HeldLastActionNoiseModelCfg()
    return cfg.class_type(cfg, n, "cpu")


def _imu_model(latency=0, n=N):
    cfg = copy.deepcopy(_tier().observations.policy.imu_linear_acceleration.noise)
    cfg.latency_steps, cfg.latency_steps_range, cfg.stuck_probability = latency, None, 0.0
    return cfg.class_type(cfg, n, "cpu")


# -- the process -----------------------------------------------------------------------------------------------------

def test_the_bounds_are_the_nodes_timeouts_in_control_steps():
    p = _process()
    assert p.bound_steps == {"imu": 6, "driver": 6, "depth": 15}


def test_the_stop_reads_the_ages_the_policys_observation_carried():
    """The action of a step is stopped when the observation it was built on held the source stale for its bound: the
    first five stale observations drive, the sixth stops, and the stop ends with the first fresh observation."""
    p = _process(rates={"driver": 30.0}, lengths=(10 * STEP, 10 * STEP), n=1)  # starts on the first step, 10 long
    stopped, stale = [], []
    for _ in range(14):
        stopped.append(bool(p.step()[0]))
        stale.append(bool(p.stale("driver")[0]))
        p._p_start["driver"] = 0.0  # one outage only
    assert stale == [True] * 10 + [False] * 4
    assert stopped == [False] * 6 + [True] * 5 + [False] * 3


def test_the_imu_and_the_depth_stall_together_on_the_shared_draw_and_the_driver_alone():
    torch.manual_seed(4)
    p = _process(usb=30.0, n=256)  # every idle env starts a shared stall
    p.step()
    assert torch.equal(p.stale("imu"), p.stale("depth")) and bool(p.stale("imu").all())
    assert not bool(p.stale("driver").any())
    q = _process(rates={"driver": 30.0}, n=256)
    q.step()
    assert bool(q.stale("driver").all()) and not bool(q.stale("imu").any()) and not bool(q.stale("depth").any())


def test_one_usb_stall_has_one_length_for_the_imu_and_the_depth():
    torch.manual_seed(3)
    p = _process(usb=30.0, lengths=(2 * STEP, 20 * STEP), n=256)
    p.step()
    assert torch.equal(p._remaining["imu"], p._remaining["depth"])
    assert len(set(p._remaining["imu"].tolist())) > 1  # the band is drawn, per stall


def test_a_reset_ends_the_envs_outage_and_stop():
    p = _process(rates={"imu": 30.0}, lengths=(1.0, 1.0))
    for _ in range(8):
        p.step()
    assert bool(p.stopped.all())
    p.reset(torch.tensor([1, 5]))
    assert not bool(p.stopped[[1, 5]].any()) and bool(p.stopped[[0, 2]].all())
    assert int(p.age("imu")[1]) == 0 and int(p._remaining["imu"][1]) == 0


def test_the_rates_are_converted_from_hz_to_a_per_step_probability():
    p = _process(rates={"imu": 0.3, "driver": 0.6, "depth": 0.9}, usb=1.5)  # every rate below 1 / step
    assert p._p_start == pytest.approx({"imu": 0.3 * STEP, "driver": 0.6 * STEP, "depth": 0.9 * STEP})
    assert p._p_usb == pytest.approx(1.5 * STEP)


def test_a_depth_only_outage_stops_from_its_own_bound():
    p = _process(rates={"depth": 30.0}, lengths=(20 * STEP, 20 * STEP), n=1)  # starts on the first step, 20 long
    stopped = []
    for _ in range(20):
        stopped.append(bool(p.step()[0]))
        p._p_start["depth"] = 0.0  # one outage only
    assert stopped == [False] * 15 + [True] * 5  # the 16th action is built on the 15th stale observation


def test_an_unwatched_source_never_stops():
    p = _process(rates={"depth": 30.0}, lengths=(30 * STEP, 30 * STEP), n=1, watched=("imu", "driver"))
    stopped = [bool(p.step()[0]) for _ in range(25)]
    assert not any(stopped) and int(p.age("depth")[0]) == 25  # still stale, still repeated, never a stop


def test_an_unknown_watched_source_is_refused():
    with pytest.raises(ValueError, match="unknown watched sources"):
        _process(watched=("imu", "odom"))


def test_both_ends_of_the_length_band_are_drawn():
    with torch.random.fork_rng():
        torch.manual_seed(0)
        p = _process(rates={"imu": 30.0}, lengths=(3 * STEP, 4 * STEP), n=512)
        p.step()
    assert set((p._remaining["imu"] + 1).tolist()) == {3, 4}


def test_a_back_to_back_outage_keeps_the_source_stale_and_stopped():
    p = _process(rates={"driver": 30.0}, lengths=(6 * STEP, 6 * STEP), n=1)
    stopped = []
    for k in range(10):
        stopped.append(bool(p.step()[0]))
        if k == 0:
            p._p_start["driver"] = 0.0
        if k == 4:
            p._p_start["driver"] = 1.0  # a second outage starts on the step after the first ends
        if k == 6:
            p._p_start["driver"] = 0.0
    assert int(p.age("driver")[0]) == 10 and stopped == [False] * 6 + [True] * 4


# -- the env owns its process and binds its own models ---------------------------------------------------------------

def test_each_env_binds_only_its_own_models_and_an_outages_off_env_reads_none():
    """Two envs of one size and an outages-off env in one process: each model reads its own env's process."""
    from strafer_lab.tasks.navigation.mdp import events

    held_a, imu_a, held_b, held_c = _held(), _imu_model(), _held(), _held()
    env_a, env_b, env_c = _env([held_a, imu_a]), _env([held_b]), _env([held_c])
    events.randomize_sensor_outages(env_a, torch.arange(N), **OFF)
    events.randomize_sensor_outages(env_c, torch.arange(N), **OFF)  # env_b has outages off: no event
    assert held_a._outage is env_a._sensor_outages and imu_a._outage is env_a._sensor_outages
    assert held_c._outage is env_c._sensor_outages and env_c._sensor_outages is not env_a._sensor_outages
    assert held_b._outage is None
    env_a._sensor_outages._stopped[:] = True  # env a is stopped; env c and env b are not
    x = torch.rand(N, 3)
    assert torch.equal(held_c(x.clone()), x) and torch.equal(held_b(x.clone()), x)


def test_a_model_refuses_another_envs_process():
    with pytest.raises(RuntimeError, match="another env"):
        _held(n=N).bind_outage(_process(n=N + 1))


# -- the repeat, on the delivered reading ----------------------------------------------------------------------------

def _reading(gen, source):
    width = {"imu": 3, "driver": 4, "depth": 3600}[source]
    x = torch.rand(N, width, generator=gen)
    return x * 5.8 + 0.2 if source == "depth" else x * 100.0


@pytest.mark.parametrize("name,source", [("imu_linear_acceleration", "imu"), ("wheel_encoder_velocities", "driver"),
                                         ("depth_image", "depth")])
def test_a_stale_source_repeats_its_last_delivered_reading_bit_for_bit(name, source):
    cfg = getattr(_tier().observations.policy, name).noise
    model = cfg.class_type(cfg, N, "cpu")
    p = _process(rates={source: 0.0}, lengths=(4 * STEP, 4 * STEP))
    model.bind_outage(p)
    gen = torch.Generator().manual_seed(1)
    first = model(_reading(gen, source)).clone()
    p._p_start[source] = 1.0
    p.step()  # every env's source goes stale
    second = model(_reading(gen, source))
    assert torch.equal(second, first)  # the last delivered reading, bit for bit
    for _ in range(4):
        p._p_start[source] = 0.0
        p.step()
    third = model(_reading(gen, source))
    assert not torch.equal(third, first)  # the source has returned


def _model_at_latency(name, latency):
    """The tier's noise model for a policy term, at a fixed latency, with its own repeats (stuck, frame drops) off."""
    cfg = copy.deepcopy(getattr(_tier().observations.policy, name).noise)
    cfg.latency_steps = latency
    if hasattr(cfg, "latency_steps_range"):
        cfg.latency_steps_range = None
    if hasattr(cfg, "stuck_probability"):
        cfg.stuck_probability = 0.0
    if hasattr(cfg, "frame_drop_prob"):
        cfg.frame_drop_prob = 0.0
    return cfg.class_type(cfg, N, "cpu")


@pytest.mark.parametrize("name,source", [("imu_linear_acceleration", "imu"), ("wheel_encoder_velocities", "driver"),
                                         ("depth_image", "depth")])
def test_the_repeat_starts_on_the_first_stale_step_whatever_the_latency(name, source):
    """The repeat is applied after the latency, so a source at latency L repeats from its first stale step, as the node
    sees it, not L steps later."""
    model = _model_at_latency(name, latency=2)
    p = _process()
    model.bind_outage(p)
    gen = torch.Generator().manual_seed(2)
    delivered = [model(_reading(gen, source)).clone() for _ in range(4)]
    p._remaining[source][:] = 3
    p.step()
    assert torch.equal(model(_reading(gen, source)), delivered[-1])


def test_the_body_velocity_repeats_with_the_driver():
    """The body velocity is the kinematics of the encoder model's delivered reading, so it repeats with the driver."""
    group = copy.deepcopy(_tier().observations.policy)  # the group copied whole keeps its encoder pairing
    enc_cfg, body_cfg = group.wheel_encoder_velocities.noise, group.body_velocity_xy.noise
    enc_cfg.func = enc_cfg.class_type(enc_cfg, N, "cpu")  # as the observation manager sets each built model
    body = body_cfg.class_type(body_cfg, N, "cpu")
    p = _process()
    enc_cfg.func.bind_outage(p)
    gen = torch.Generator().manual_seed(8)
    enc_cfg.func(_reading(gen, "driver"))
    before = body(torch.zeros(N, 2)).clone()
    p._remaining["driver"][:] = 3
    p.step()
    enc_cfg.func(_reading(gen, "driver"))
    assert torch.equal(body(torch.zeros(N, 2)), before)


def test_the_repeat_holds_its_own_copy_of_what_the_manager_scales_in_place():
    model = _imu_model()
    p = _process()
    model.bind_outage(p)
    gen = torch.Generator().manual_seed(5)
    out = model(_reading(gen, "imu"))
    expected = out.clone()
    out.mul_(0.5)  # the observation manager scales the returned tensor in place
    p._remaining["imu"][:] = 2
    p.step()
    assert torch.equal(model(_reading(gen, "imu")), expected)


def test_a_reset_forgets_the_last_delivered_reading():
    """After a reset an env has delivered nothing yet, so a stale first step passes its reading rather than repeat one
    from before the reset."""
    model = _imu_model()
    p = _process()
    model.bind_outage(p)
    gen = torch.Generator().manual_seed(7)
    before = model(_reading(gen, "imu")).clone()
    model.reset(None)
    p._remaining["imu"][:] = 2
    p.step()
    after = model(_reading(gen, "imu"))
    assert not torch.equal(after, before)


def test_an_unbound_model_never_repeats():
    model = _imu_model()
    gen = torch.Generator().manual_seed(6)
    outs = [model(_reading(gen, "imu")).clone() for _ in range(3)]
    assert not torch.equal(outs[1], outs[0]) and not torch.equal(outs[2], outs[1])


# -- the stop in the action term, and the held last_action -----------------------------------------------------------

class _Asset:
    def find_joints(self, names, preserve_order=False):
        return [0, 1, 2, 3], ["wheel_1_drive", "wheel_2_drive", "wheel_3_drive", "wheel_4_drive"]

    def set_joint_velocity_target(self, *a, **k):
        pass


def _term(n, models=()):
    cfg = _tier()
    t = cfg.actions.wheel_velocities.copy()
    t.delay_range_s, t.hold_fraction_range, t.speed_scale_range = (0.0, 0.0), (0.0, 0.0), None
    t.enable_motor_dynamics, t.max_acceleration_rad_s2, t.max_acceleration_range = False, math.inf, (math.inf, math.inf)
    env = _env(models, n)
    env.scene, env.physics_dt = {t.asset_name: _Asset()}, cfg.sim.dt
    return t.class_type(t, env), env


def test_while_stopped_the_commanded_twist_is_zero_and_last_action_holds_the_last_executed_action():
    from strafer_lab.tasks.navigation.mdp import events

    held = _held(n=2)
    term, env = _term(2, [held])
    events.randomize_sensor_outages(env, torch.arange(2), **OFF)
    env._sensor_outages._remaining["imu"][0] = 30  # env 0's IMU goes stale on the next step
    actions = [torch.tensor([[0.1 * k, 0.05 * k, 0.02 * k], [0.3, -0.2, 0.0]]) for k in range(1, 10)]
    executed = None
    for k, a in enumerate(actions):
        term.process_actions(a)
        out = held(a.clone())
        if k < 6:  # five stale observations, then the sixth: the actions built on them drive
            assert float(term.processed_actions[0].abs().max()) > 0, k
            executed = a[0].clone()
        else:  # the action built on the sixth stale observation, and every one after, is stopped
            assert torch.equal(term.processed_actions[0], torch.zeros(4)), k
            assert torch.equal(out[0], executed), k  # last_action is the last executed action, not the policy's
        assert float(term.processed_actions[1].abs().max()) > 0  # env 1 drives on
    assert term._raw_actions.tolist() == actions[-1].tolist()  # the policy's own action is kept


def test_the_twist_that_is_kept_is_the_one_after_the_caps():
    term, _ = _term(1)
    term.process_actions(torch.tensor([[1.0, 1.0, 0.0]]))
    assert float(term.commanded_twist.abs().sum()) == pytest.approx(term._max_linear_vel)


def test_a_partial_reset_ends_one_envs_stop_and_its_hold():
    from strafer_lab.tasks.navigation.mdp import events

    held = _held(n=2)
    term, env = _term(2, [held])
    events.randomize_sensor_outages(env, torch.arange(2), **OFF)
    env._sensor_outages._remaining["imu"][:] = 30
    a = torch.tensor([[0.4, 0.1, 0.0], [0.2, 0.3, 0.1]])
    for _ in range(8):
        term.process_actions(a)
        held(a.clone())
    events.randomize_sensor_outages(env, torch.tensor([1]), **OFF)
    held.reset([1])
    b = torch.tensor([[0.9, 0.9, 0.9], [0.5, 0.5, 0.5]])
    term.process_actions(b)
    out = held(b.clone())
    assert torch.equal(term.processed_actions[0], torch.zeros(4))  # env 0 is still stopped
    assert float(term.processed_actions[1].abs().max()) > 0 and torch.equal(out[1], b[1])  # env 1 drives again


def test_the_action_term_steps_the_process_once_per_step():
    from strafer_lab.tasks.navigation.mdp import events

    term, env = _term(1)
    events.randomize_sensor_outages(env, torch.arange(1), **OFF)
    env._sensor_outages._remaining["driver"][0] = 30  # the driver goes stale on the next step
    moving = []
    for _ in range(7):
        term.process_actions(torch.tensor([[0.5, 0.0, 0.0]]))
        moving.append(float(term.processed_actions.abs().max()) > 0)
    assert moving == [True] * 6 + [False]
    assert int(env._sensor_outages.age("driver")[0]) == 7  # one step per control step


# -- the composition and the flag ------------------------------------------------------------------------------------

def test_the_event_is_last_in_its_class_and_off_installs_nothing():
    for tier in ("Real", "Robust"):
        cfg = _tier(tier)
        names = list(vars(cfg.events))
        at = names.index("randomize_sensor_outages")
        assert all(n.startswith("jitter_") for n in names[at + 1:]), (tier, names[at:])  # only draw-free terms after
        assert cfg.events.randomize_sensor_outages is None, tier
        assert cfg.observations.policy.last_action.noise is None, tier


def test_outage_enable_takes_effect_only_with_enable_failures():
    from strafer_lab.tasks.navigation.sim_real_cfg import get_last_action_hold, get_outage_params

    def contract(enable_failures, outage_enable):
        failures = SensorFailureCfg(enable_failures=enable_failures, outage_enable=outage_enable)
        return SimpleNamespace(sensors=SimpleNamespace(failures=failures))

    for flags in ((False, True), (True, False), (False, False)):
        assert get_outage_params(contract(*flags)) is None and get_last_action_hold(contract(*flags)) is None, flags
    params = get_outage_params(contract(True, True))
    assert set(params) == {"start_rate_hz", "usb_stall_rate_hz", "length_s_range", "timeout_s"}
    assert params["timeout_s"] == TIMEOUTS and get_last_action_hold(contract(True, True)) is not None


def _outage_events():
    from isaaclab.managers import EventTermCfg

    from strafer_lab.tasks.navigation import mdp

    return SimpleNamespace(randomize_sensor_outages=EventTermCfg(func=mdp.randomize_sensor_outages, mode="reset",
                                                                params=dict(OFF)))


def test_a_camera_free_composition_watches_the_imu_and_the_driver_and_a_camera_one_every_source():
    from strafer_lab.tasks.navigation.composed_env_cfg import RealismCfg, fit_sensor_outages

    nocam, depth = _outage_events(), _outage_events()
    fit_sensor_outages(nocam, RealismCfg(), "nocam")
    fit_sensor_outages(depth, RealismCfg(), "depth")
    assert nocam.randomize_sensor_outages.params["watched_sources"] == ("imu", "driver")
    assert "watched_sources" not in depth.randomize_sensor_outages.params  # the event's default: every source


def _flag_on_robust(monkeypatch):
    """The robust tier's event classes with the outage term on, from the robust contract with its flags set, so a real
    composition builds through its own __post_init__."""
    from isaaclab.managers import EventTermCfg

    from strafer_lab.tasks.navigation import composed_env_cfg as composed
    from strafer_lab.tasks.navigation import mdp
    from strafer_lab.tasks.navigation.sim_real_cfg import ROBUST_TRAINING_CONTRACT, get_outage_params

    contract = copy.deepcopy(ROBUST_TRAINING_CONTRACT)
    contract.sensors.failures.enable_failures = True
    contract.sensors.failures.outage_enable = True
    params = get_outage_params(contract)

    def with_outages(events_cls):
        def build():
            events = events_cls()
            events.randomize_sensor_outages = EventTermCfg(func=mdp.randomize_sensor_outages, mode="reset",
                                                           params=copy.deepcopy(params))
            return events
        return build

    key = ("procroom", "robust")
    monkeypatch.setitem(composed._EVENTS_BY_SOURCE_REALISM, key, with_outages(composed._EVENTS_BY_SOURCE_REALISM[key]))
    return contract.sensors.failures


def test_the_flag_on_wiring_reads_the_robust_rates_and_watches_by_profile(monkeypatch):
    from strafer_lab.tasks.navigation import composed_env_cfg as composed
    from strafer_lab.tasks.navigation.mdp import events as mdp_events

    f = _flag_on_robust(monkeypatch)
    nocam = composed.StraferNavCfg_RLNoCamSubgoal_Robust().events.randomize_sensor_outages
    depth = composed.StraferNavCfg_RLDepth_Robust().events.randomize_sensor_outages
    for term in (nocam, depth):
        assert term.params["start_rate_hz"] == {"imu": f.imu_outage_rate_hz, "driver": f.driver_outage_rate_hz,
                                                "depth": f.depth_outage_rate_hz}
        assert term.params["usb_stall_rate_hz"] == f.usb_stall_rate_hz
        assert term.params["length_s_range"] == f.outage_length_s_range and term.params["timeout_s"] == TIMEOUTS
    assert nocam.params["watched_sources"] == ("imu", "driver") and "watched_sources" not in depth.params
    for term, watched in ((nocam, ("imu", "driver")), (depth, ("imu", "driver", "depth"))):
        env = _env([])
        mdp_events.randomize_sensor_outages(env, torch.arange(N), **term.params)
        assert env._sensor_outages.watched_sources == watched


def test_the_bridges_opt_out_of_the_outages():
    from strafer_lab.tasks.navigation import composed_env_cfg as composed

    events = _outage_events()
    composed.fit_sensor_outages(events, composed.RealismCfg(sensor_outages=False), "depth")
    assert events.randomize_sensor_outages is None
    for name in ("StraferNavCfg_BridgeAutonomy", "StraferNavCfg_BridgeAutonomy_ProcRoom"):  # read, not built
        realism = next(f for f in dataclasses.fields(getattr(composed, name)) if f.name == "realism")
        assert realism.default_factory().sensor_outages is False, name
    assert _tier().realism.sensor_outages is True
