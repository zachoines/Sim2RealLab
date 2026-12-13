# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The policy's encoder and body-velocity terms carry one wheel-speed reading per control step.

On the robot ``joint_states`` and odom carry the same reported wheel speeds, so their noise is one chain. In training
the policy's ``wheel_encoder_velocities`` term keeps its ``EncoderNoiseModel``, which applies the reported speed's lag
and then the noise and keeps its output; the ``body_velocity_xy`` term's ``BodyVelocityNoiseModel``, built after it in
the same group, returns the mecanum kinematics of that output. The terms' functions and the critic stay clean, so the
shared reading adds no term to the policy tensor. The lag's three forms (a first-order filter, a pure delay, a moving
average) take their parameter in seconds; 0 is the identity.

No Kit / GPU. Run with the pure-Python lab tests.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import math

import pytest
import torch

N = 64
ENC, BODY = "wheel_encoder_velocities", "body_velocity_xy"


CLASSES = [f"StraferNavCfg_{obj}_{tier}{play}" for obj in ("RLDepthSubgoal", "RLNoCamSubgoal", "RLDepth")
           for tier in ("Real", "Robust") for play in ("", "_PLAY")]


@functools.lru_cache(maxsize=None)
def _composed():
    from strafer_lab.tasks.navigation import composed_env_cfg as composed

    return {n: getattr(composed, n)() for n in CLASSES}


def _cfg(tier):
    return _composed()[f"StraferNavCfg_RLDepthSubgoal_{tier}"]


def _pair(tier="Real", num_envs=N, **overrides):
    """The tier's encoder model and the body-velocity model built after it, as the observation manager builds them:
    from its deep copy of the group, each model set on its cfg's func in term order."""
    policy = copy.deepcopy(_cfg(tier).observations.policy)
    enc_cfg, body_cfg = getattr(policy, ENC).noise, getattr(policy, BODY).noise
    for k, v in overrides.items():
        setattr(enc_cfg, k, v)
    enc_cfg.func = enc_cfg.class_type(enc_cfg, num_envs, "cpu")
    body_cfg.func = body_cfg.class_type(body_cfg, num_envs, "cpu")
    return enc_cfg.func, body_cfg.func


def _fk(ticks):
    from strafer_lab.tasks.navigation.mdp import observations as o

    return o._get_inverse_kinematic_matrix_torch(ticks.device, ticks.dtype), o.ENCODER_TICKS_TO_RADIANS


@pytest.mark.parametrize("tier", ["Real", "Robust"])
def test_the_body_velocity_is_the_kinematics_of_the_same_encoder_reading(tier):
    from strafer_lab.tasks.navigation.mdp import observations as o

    enc, body = _pair(tier)
    gen = torch.Generator().manual_seed(1)
    for k in range(25):
        rad = 30.0 * torch.rand(N, 4, generator=gen) - 15.0
        ticks = rad * o.RADIANS_TO_ENCODER_TICKS
        noisy = enc(ticks)
        clean_body = (rad @ o._get_inverse_kinematic_matrix_torch(rad.device, rad.dtype).T)[:, :2]
        out = body(clean_body)
        inv, k_rad = _fk(noisy)
        assert torch.allclose(out, ((noisy * k_rad) @ inv.T)[:, :2], atol=1e-6), (tier, k)  # one chain, not two
        if k == 12:
            enc.reset(torch.tensor([3, 9]))
            body.reset(torch.tensor([3, 9]))


def test_a_body_velocity_model_needs_its_groups_encoder_model_built_before_it():
    from strafer_lab.tasks.navigation.mdp import noise_models as nm

    cfg = nm.BodyVelocityNoiseModelCfg()
    with pytest.raises(RuntimeError, match="pair_wheel_reading"):  # no pairing
        cfg.class_type(cfg, N, "cpu")
    policy = copy.deepcopy(_cfg("Real").observations.policy)
    body_cfg = getattr(policy, BODY).noise
    with pytest.raises(RuntimeError, match="pair_wheel_reading"):  # paired, its encoder model not built yet
        body_cfg.class_type(body_cfg, N, "cpu")
    _pair()  # the encoder model, then the body model: builds


def test_the_noise_is_applied_once_at_the_tiers_sigma():
    with torch.random.fork_rng():
        torch.manual_seed(2)
        for tier, sigma in (("Real", 60.0), ("Robust", 150.0)):
            enc, _ = _pair(tier, num_envs=512, latency_steps=0, stuck_probability=0.0)
            clean = torch.full((512, 4), 800.0)
            residuals = torch.cat([enc(clean) - clean for _ in range(20)])
            assert float(residuals.std()) == pytest.approx(math.sqrt(sigma ** 2 + 1.0 / 12.0), rel=0.03), tier


def test_a_stuck_encoder_holds_the_body_velocity_with_it():
    """A held encoder reading is the reading the body velocity takes: one reading, held together."""
    from strafer_lab.tasks.navigation.mdp import observations as o

    with torch.random.fork_rng():
        torch.manual_seed(0)
        enc, body = _pair("Robust", stuck_probability=0.5)
        gen = torch.Generator().manual_seed(1)
        inv, k_rad = _fk(torch.zeros(1))
        held = 0
        previous = None
        for k in range(25):
            ticks = (30.0 * torch.rand(N, 4, generator=gen) - 15.0) * o.RADIANS_TO_ENCODER_TICKS
            noisy = enc(ticks)
            out = body(torch.zeros(N, 2))
            assert torch.allclose(out, ((noisy * k_rad) @ inv.T)[:, :2], atol=1e-6), k
            if previous is not None:
                held += int((noisy == previous).all(dim=1).sum())
            previous = noisy.clone()
        assert held > 0  # the hold fired, so the case saw held readings


# The policy group as the observation manager composes it: the encoder and body-velocity terms keep their real
# functions over a stand-in robot; every other term returns a constant of its width.
_STUBBED_WIDTHS = {"imu_linear_acceleration": 3, "imu_angular_velocity": 3, "goal_position": 2, "goal_distance": 1,
                   "goal_heading_to_goal": 1, "last_action": 3, "depth_image": 3600}


def _manager_over(name, zero_noise):
    import types

    import warp as wp
    from isaaclab.managers import ObservationManager
    from strafer_lab.tasks.navigation import composed_env_cfg as composed

    cfg = getattr(composed, name)()
    if zero_noise:
        enc = cfg.observations.policy.wheel_encoder_velocities.noise
        enc.velocity_noise_std, enc.enable_quantization, enc.latency_steps, enc.stuck_probability = 0.0, False, 0, 0.0
    for group in ("policy", "critic"):
        for term_name, term in list(vars(getattr(cfg.observations, group)).items()):
            if hasattr(term, "func") and term_name in _STUBBED_WIDTHS:
                width = _STUBBED_WIDTHS[term_name]
                term.func = (lambda w: (lambda env: torch.full((env.num_envs, w), 0.1)))(width)
                term.params = {}
    for group in list(vars(cfg.observations)):
        if group not in ("policy", "critic"):
            setattr(cfg.observations, group, None)
    robot = types.SimpleNamespace(joint_names=["wheel_1_drive", "wheel_2_drive", "wheel_3_drive", "wheel_4_drive",
                                               "other"], data=types.SimpleNamespace(joint_vel=None))
    env = types.SimpleNamespace(num_envs=16, device="cpu", scene={"robot": robot},
                                sim=types.SimpleNamespace(is_playing=lambda: True))
    gen = torch.Generator().manual_seed(3)

    def drive():
        joint_vel = torch.zeros(16, 5)
        joint_vel[:, :4] = 20.0 * torch.rand(16, 4, generator=gen) - 10.0
        robot.data.joint_vel = wp.from_torch(joint_vel.contiguous())

    drive()
    manager = ObservationManager(cfg.observations, env)
    names = manager._group_obs_term_names["policy"]
    widths = [d[-1] for d in manager._group_obs_term_dim["policy"]]
    starts = dict(zip(names, [sum(widths[:i]) for i in range(len(widths))]))
    span = {n: slice(starts[n], starts[n] + w) for n, w in zip(names, widths)}
    return manager, drive, span, cfg.observations.policy


@pytest.mark.parametrize("name", ["StraferNavCfg_RLDepthSubgoal_Real", "StraferNavCfg_RLDepthSubgoal_Robust",
                                  "StraferNavCfg_RLNoCamSubgoal_Real", "StraferNavCfg_RLDepth_Robust"])
def test_through_the_observation_manager_the_body_velocity_is_the_encoder_reading(name):
    """The manager scales each term's tensor in place after its noise model; the body velocity must not see the
    encoder term's scale. At zero noise it equals the critic's clean term; at the tier's noise it is the kinematics
    of the policy's own encoder reading."""
    from strafer_lab.tasks.navigation.mdp import observations as o

    inv, k_rad = _fk(torch.zeros(1))
    for zero_noise in (True, False):
        with torch.random.fork_rng():
            torch.manual_seed(11)
            manager, drive, span, policy = _manager_over(name, zero_noise)
            enc_scale, body_scale = getattr(policy, ENC).scale, getattr(policy, BODY).scale
            manager.reset()
            for step in range(6):
                drive()
                if step == 3:
                    manager.reset(torch.tensor([0, 5]))
                out = manager.compute()
                body = out["policy"][:, span[BODY]]
                if zero_noise:
                    assert torch.equal(body, out["critic"][:, span[BODY]]), (name, step)
                else:
                    reading = out["policy"][:, span[ENC]] / enc_scale
                    expected = ((reading * k_rad) @ inv.T)[:, :2] * body_scale
                    assert torch.allclose(body, expected, rtol=1e-4, atol=1e-6), (name, step)


def test_the_composed_groups_pair_the_two_models_and_leave_the_critic_clean():
    from strafer_lab.tasks.navigation.mdp import noise_models as nm

    for name, cfg in _composed().items():
        policy = getattr(cfg.observations, "policy", None)
        if policy is None or not hasattr(policy, BODY):
            continue
        enc, body = getattr(policy, ENC).noise, getattr(policy, BODY).noise
        assert (enc is None) == (body is None), name  # paired, or both off
        if body is not None:
            assert isinstance(enc, nm.EncoderNoiseModelCfg) and isinstance(body, nm.BodyVelocityNoiseModelCfg), name
            terms = list(vars(policy))
            assert terms.index(ENC) < terms.index(BODY), name
        critic = getattr(cfg.observations, "critic", None)
        for term in (ENC, BODY):
            if critic is not None and hasattr(critic, term):
                assert getattr(critic, term).noise is None, (name, term)


def _lagged(form, lag_s, steps=40, hz=30.0):
    from strafer_lab.tasks.navigation.mdp.noise_models import ReportedSpeedLag

    lag = ReportedSpeedLag(form, lag_s, 2, 4, 1.0 / hz, "cpu")
    out = [float(lag(torch.zeros(2, 4))[0, 0])]  # seeds at rest
    for _ in range(steps):
        out.append(float(lag(torch.ones(2, 4))[0, 0]))
    return out


def test_the_first_order_form_rises_63_percent_at_its_parameter():
    dt, tau = 1.0 / 30.0, 0.12
    y = _lagged("first_order", tau)
    for n in range(1, 30):
        assert y[n] == pytest.approx(1.0 - math.exp(-n * dt / tau), abs=1e-6)


def test_the_delay_form_shifts_the_step_by_its_parameter():
    y = _lagged("delay", 0.1)  # 3 steps at 30 Hz
    assert y[1:4] == [0.0, 0.0, 0.0] and y[4] == 1.0


def test_the_window_form_ramps_over_its_span():
    y = _lagged("window", 0.1)  # a 3-step average
    assert y[1] == pytest.approx(1 / 3) and y[2] == pytest.approx(2 / 3) and y[3] == 1.0


def test_the_lag_means_the_same_at_another_rate():
    y30, y120 = _lagged("delay", 0.1, hz=30.0), _lagged("delay", 0.1, steps=160, hz=120.0)
    # y[0] is the seed at rest and the step enters at y[1]: the delay is the index of the first 1 less one
    assert (y30.index(1.0) - 1) * (1 / 30) == pytest.approx(0.1)
    assert (y120.index(1.0) - 1) * (1 / 120) == pytest.approx(0.1)  # the same 0.1 s at four times the rate


@pytest.mark.parametrize("form", ["first_order", "delay", "window"])
def test_every_form_at_zero_is_the_identity(form):
    from strafer_lab.tasks.navigation.mdp.noise_models import ReportedSpeedLag

    lag = ReportedSpeedLag(form, 0.0, 3, 4, 1.0 / 30.0, "cpu")
    x = torch.randn(3, 4)
    assert lag(x) is x


def test_a_reset_seeds_the_lag_from_the_wheels_speed():
    enc, _ = _pair(velocity_noise_std=0.0, enable_quantization=False, latency_steps=0, stuck_probability=0.0,
                   reported_speed_lag_s=0.5)
    first = enc(torch.full((N, 4), 900.0))
    assert torch.allclose(first, torch.full((N, 4), 900.0))  # seeded at the first reading, not rising from zero
    enc.reset(torch.tensor([7]))
    after = enc(torch.zeros(N, 4))
    assert torch.allclose(after[7], torch.zeros(4))  # env 7 starts its new episode at its own speed
    assert bool((after[0] > 0).all())  # the others lag toward zero


@pytest.mark.parametrize("form", ["delay", "window"])
def test_a_reset_seeds_the_delay_and_window_forms_from_the_wheels_speed(form):
    """From a non-zero reading: without the reset's seeding, the delay form at 0.15 s would read the previous
    episode's speeds for its 4 steps, and the window form would average them in."""
    enc, _ = _pair(velocity_noise_std=0.0, enable_quantization=False, latency_steps=0, stuck_probability=0.0,
                   reported_speed_form=form, reported_speed_lag_s=0.15)
    for _ in range(10):
        enc(torch.full((N, 4), 900.0))
    enc.reset(torch.tensor([7]))
    for step in range(6):
        out = enc(torch.full((N, 4), -300.0))
        assert torch.allclose(out[7], torch.full((4,), -300.0)), (form, step)  # env 7: its new episode's speed
        if step == 0:
            assert bool((out[0] > 0.0).all()), form  # the others still lag the change


def test_the_lag_comes_before_the_noise_and_the_rounding():
    """The lag and the noise on together: at a constant speed the first-order lag at 0.1 s passes the speed through,
    so the reading's spread is the noise's sigma itself. Noise first would leave it filtered, sqrt(alpha / (2 - alpha))
    of sigma, about 2.5 times lower at this lag. The rounding comes last, so the reading is whole ticks."""
    with torch.random.fork_rng():
        torch.manual_seed(5)
        enc, _ = _pair("Real", num_envs=512, latency_steps=0, stuck_probability=0.0,
                       reported_speed_form="first_order", reported_speed_lag_s=0.1)
        sigma = enc.cfg.velocity_noise_std * enc.cfg.max_velocity
        clean = torch.full((512, 4), 800.0)
        readings = torch.cat([enc(clean) for _ in range(20)])
        assert torch.equal(readings, readings.round())
        alpha = -math.expm1(-(1.0 / enc.cfg.control_frequency_hz) / 0.1)
        filtered = sigma * math.sqrt(alpha / (2.0 - alpha))
        assert sigma / filtered > 2.3
        assert float((readings - clean.repeat(20, 1)).std()) == pytest.approx(math.sqrt(sigma ** 2 + 1.0 / 12.0),
                                                                             rel=0.03)


@pytest.mark.parametrize("tier", ["Real", "Robust"])
def test_the_lag_is_off_on_the_composed_tiers(tier):
    cfg = getattr(_cfg(tier).observations.policy, ENC).noise
    assert cfg.reported_speed_lag_s == 0.0 and cfg.reported_speed_form == "first_order"
    assert cfg.control_frequency_hz == pytest.approx(1.0 / (_cfg(tier).sim.dt * _cfg(tier).decimation))


# --- The pairing: each body-velocity model reads its own group's encoder model ----------------------------------------


def _paired_groups(observations):
    """(group name, group) for every group whose body-velocity term carries the paired noise model."""
    from strafer_lab.tasks.navigation.mdp import noise_models as nm

    for name, group in vars(observations).items():
        body = getattr(group, BODY, None)
        if body is not None and isinstance(getattr(body, "noise", None), nm.BodyVelocityNoiseModelCfg):
            yield name, group


def _assert_paired(observations, where):
    """Every paired group's body-velocity noise cfg holds that same group's encoder noise cfg, by identity."""
    from strafer_lab.tasks.navigation.mdp import noise_models as nm

    seen = 0
    for name, group in _paired_groups(observations):
        source = getattr(getattr(group, BODY).noise, nm.WHEEL_READING_SOURCE, None)
        assert source is getattr(group, ENC).noise, f"{where}: {name}'s body velocity is not paired with its encoder"
        seen += 1
    return seen


def _registered_ids():
    """The registered Strafer IDs whose cfg builds without the scene corpus (the Infinigen sources read it)."""
    import gymnasium as gym

    import strafer_lab.tasks  # noqa: F401  (registers the IDs)
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: F401  (the train script's loader)

    out = []
    for task in sorted(t for t in gym.registry if t.startswith("Isaac-Strafer-Nav-")):
        entry = gym.spec(task).kwargs["env_cfg_entry_point"]
        cls = entry if isinstance(entry, type) else None
        if cls is None:
            module, _, name = str(entry).partition(":")
            cls = getattr(__import__(module, fromlist=[name]), name)
        kinds = [f.default_factory().kind for f in dataclasses.fields(cls) if f.name == "scene_source"]
        if kinds != ["infinigen"]:
            out.append(task)
    return out


def test_every_registered_compositions_body_velocity_stays_paired_with_its_own_groups_encoder():
    """The paths an env cfg takes before its observation manager builds the noise models: parse_env_cfg (the train
    script's and the bridge's), the bridge's recomposition (__post_init__ again), the configclass copy and replace,
    a to_dict / from_dict round trip (Hydra's override path), a pickle round trip, and the manager's deepcopy of the
    observation cfg. __post_init__, copy and replace rebuild the observation cfg, which pairs anew; the round trips
    and the deepcopy carry the link itself."""
    import pickle

    from isaaclab_tasks.utils import parse_env_cfg

    tasks, paired = _registered_ids(), 0
    assert len(tasks) > 10, tasks
    for task in tasks:
        cfg = parse_env_cfg(task, device="cpu", num_envs=4)
        n = _assert_paired(cfg.observations, f"{task}: parse_env_cfg")
        paired += n
        cfg.__post_init__()
        assert _assert_paired(cfg.observations, f"{task}: __post_init__ again") == n
        assert _assert_paired(cfg.copy().observations, f"{task}: copy()") == n
        assert _assert_paired(dataclasses.replace(cfg).observations, f"{task}: replace()") == n
        cfg.from_dict(cfg.to_dict())
        assert _assert_paired(cfg.observations, f"{task}: to_dict / from_dict") == n
        assert _assert_paired(pickle.loads(pickle.dumps(cfg.observations)), f"{task}: pickle") == n
        assert _assert_paired(copy.deepcopy(cfg.observations), f"{task}: the manager's deepcopy") == n
    assert paired >= 12, paired  # each realistic and robust composition's policy group


def test_two_managers_in_one_process_each_read_their_own_encoder():
    """Two envs' observation managers, built one after the other and computed interleaved: each body velocity is the
    kinematics of its own manager's encoder reading."""
    inv, k_rad = _fk(torch.zeros(1))
    managers = [_manager_over(name, zero_noise=False)
                for name in ("StraferNavCfg_RLNoCamSubgoal_Real", "StraferNavCfg_RLNoCamSubgoal_Robust")]
    for manager, _, _, _ in managers:
        manager.reset()
    for step in range(5):
        outs = []
        for manager, drive, span, policy in managers:
            drive()
            outs.append(manager.compute())
        for (manager, _, span, policy), out in zip(managers, outs):
            reading = out["policy"][:, span[ENC]] / getattr(policy, ENC).scale
            expected = ((reading * k_rad) @ inv.T)[:, :2] * getattr(policy, BODY).scale
            assert torch.allclose(out["policy"][:, span[BODY]], expected, rtol=1e-4, atol=1e-6), step


def test_a_group_without_its_encoder_term_fails_to_build_even_after_another_env_built_one():
    """An env whose group builds an encoder model its body term never reads, then an env whose group drops its encoder
    term: the second group's body-velocity model fails to build, and binds no encoder model of the first env."""
    first = _composed()["StraferNavCfg_RLNoCamSubgoal_Real"].copy()
    setattr(first.observations.policy, BODY, None)
    _manager_over_cfg(first)  # builds: an encoder model with no body model to read it
    second = _composed()["StraferNavCfg_RLNoCamSubgoal_Real"].copy()
    setattr(second.observations.policy, ENC, None)
    with pytest.raises(RuntimeError, match="pair_wheel_reading"):
        _manager_over_cfg(second)


_OBS_CFGS = [f"ObsCfg_{profile}_{tier}" for profile in ("Full", "Depth", "NoCam") for tier in ("Realistic", "Robust")]


@pytest.mark.parametrize("name", _OBS_CFGS)
def test_each_observation_cfg_pairs_its_policy_groups_body_velocity_with_its_encoder(name):
    """Built directly, as the Kit suites' conftests build them: the observation cfg pairs its policy group, and the
    two models built from the manager's deep copy, in term order, are the pair."""
    from strafer_lab.tasks.navigation import strafer_env_cfg as envs

    obs = getattr(envs, name)()
    assert _assert_paired(obs, name) == 1
    policy = copy.deepcopy(obs).policy
    enc_cfg, body_cfg = getattr(policy, ENC).noise, getattr(policy, BODY).noise
    enc_cfg.func = enc_cfg.class_type(enc_cfg, N, "cpu")
    body_cfg.func = body_cfg.class_type(body_cfg, N, "cpu")
    assert body_cfg.func._source is enc_cfg.func


def test_the_pairings_guards():
    """A body-velocity cfg paired with a cfg whose func is not an encoder model, or with another env's encoder model,
    fails to build; the link stays out of the cfg's to_dict (its name starts with "__", which class_to_dict skips)."""
    from strafer_lab.tasks.navigation.mdp import noise_models as nm

    policy = copy.deepcopy(_cfg("Real").observations.policy)
    enc_cfg, body_cfg = getattr(policy, ENC).noise, getattr(policy, BODY).noise
    enc_cfg.func = lambda data: data  # a plain function, as a NoiseCfg's
    with pytest.raises(RuntimeError, match="pair_wheel_reading"):
        body_cfg.class_type(body_cfg, N, "cpu")
    enc_cfg.func = enc_cfg.class_type(enc_cfg, N, "cpu")
    with pytest.raises(RuntimeError, match="another env"):
        body_cfg.class_type(body_cfg, N + 1, "cpu")
    assert nm.WHEEL_READING_SOURCE.startswith("__")
    assert "wheel_reading_source" not in repr(_cfg("Real").observations.policy.to_dict())


def _manager_over_cfg(cfg):
    """An observation manager over a stand-in env for a composed cfg, its stubbed terms as _manager_over stubs them."""
    import types

    import warp as wp
    from isaaclab.managers import ObservationManager

    for group in ("policy", "critic"):
        for term_name, term in list(vars(getattr(cfg.observations, group)).items()):
            if hasattr(term, "func") and term_name in _STUBBED_WIDTHS:
                width = _STUBBED_WIDTHS[term_name]
                term.func = (lambda w: (lambda env: torch.full((env.num_envs, w), 0.1)))(width)
                term.params = {}
    for group in list(vars(cfg.observations)):
        if group not in ("policy", "critic"):
            setattr(cfg.observations, group, None)
    robot = types.SimpleNamespace(joint_names=["wheel_1_drive", "wheel_2_drive", "wheel_3_drive", "wheel_4_drive",
                                               "other"],
                                  data=types.SimpleNamespace(joint_vel=wp.from_torch(torch.zeros(16, 5).contiguous())))
    env = types.SimpleNamespace(num_envs=16, device="cpu", scene={"robot": robot},
                                sim=types.SimpleNamespace(is_playing=lambda: True))
    return ObservationManager(cfg.observations, env)
