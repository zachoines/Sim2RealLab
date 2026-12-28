# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The stereo validity's band jitter: a per-env, per-row offset on the left band's margin, made of a static part drawn
at each reset and a flicker drawn once per policy step. ``D555SensorCfg`` leaves it off; the realistic and the robust
contract carry it.

Off, the mask is the scalar-margin rule and the process draws nothing beyond the ``f·B`` scale. On, the band's first
valid column on synthetic floor rows reproduces, through the band fit's estimator, the statistics the term was fitted
to: the static part's sd across rows, the share of steps off each row's mode (by 1 px, by 4 px or more), and the
flicker's correlation between rows; and each row field's correlation is its synthesis's. The state is per env through
partial resets, the depth term reads it once per policy step, and every draw comes from the process's own generators.
With the sensor noise on as well, the frame is the band's mask less the noise's invalid pixels, on the noise's depth,
bit for bit, and the event builds both from its two dicts.

No Kit / GPU. Run with the pure-Python lab tests.
"""

from __future__ import annotations

import copy
import math
import types

import numpy as np
import pytest
import torch

from strafer_lab.tasks.navigation.mdp.d555_noise import D555NoiseCfg, D555NoiseProcess
from strafer_lab.tasks.navigation.mdp.d555_sensor import (
    D555SensorCfg,
    D555SensorProcess,
    sensor_frame,
    stereo_masks,
    stereo_validity,
)
from strafer_lab.tasks.navigation.mdp.observations import depth_image
from strafer_shared.constants import DEPTH_MAX, PERCEPTION_HEIGHT, PERCEPTION_WIDTH, POLICY_PERIOD_S

H, W = PERCEPTION_HEIGHT, PERCEPTION_WIDTH
# The ranges the statistics below are calibrated at; a tier's own are its contract's
JITTER = dict(band_static_sd_range_px=(1.4, 1.9), band_static_length_range_rows=(4.0, 7.0),
              band_flicker_sd_range_px=(0.65, 1.0), band_flicker_spread_range=(0.5, 0.6))
# The sensor noise's per-env spread, so each env's noise state is a draw of its own
SPREAD = dict(amp_t_range=(0.5, 2.0), amp_s_range=(0.5, 2.0), t_geometry_scale_range=(0.65, 1.3), clean_fraction=0.1,
              s_static_probability=0.5, s_tau_range_s=(1.0, 10.0))


def _scene(seed: int, n: int = 2) -> torch.Tensor:
    """Walls with nearer boxes, a near patch and culled (inf) pixels, at the deploy resolution."""
    g = torch.Generator().manual_seed(seed)
    z = torch.empty(n, H, W)
    for e in range(n):
        z[e] = 1.0 + 4.0 * float(torch.rand(1, generator=g))
        for _ in range(4):
            u0 = int(torch.randint(0, W - 40, (1,), generator=g))
            v0 = int(torch.randint(0, H - 40, (1,), generator=g))
            z[e, v0:v0 + 60, u0:u0 + 80] = 0.3 + 1.5 * float(torch.rand(1, generator=g))
        z[e, 300:, 100:180] = 0.2
        z[e, :20, 500:] = float("inf")
    return z


def test_off_the_mask_is_the_scalar_rule_and_only_the_scale_is_drawn():
    cfg = D555SensorCfg(fb_scale_range=(0.98, 1.06))
    assert not cfg.band_jitter
    z = _scene(1)
    process = D555SensorProcess(2, "cpu", cfg, seed=4)
    process.reset(None)
    reference = torch.Generator().manual_seed(4)
    torch.rand(2, generator=reference)  # the scale's draw, the only one
    for step in range(3):
        assert process.band_margin(step) is None
        frame, valid = sensor_frame(z, process, step)
        assert torch.equal(valid, stereo_validity(z, process.fb, cfg))
    assert torch.equal(process._generator.get_state(), reference.get_state())


@pytest.mark.parametrize("seed", range(3))
def test_the_margin_of_margin_px_on_every_row_is_the_scalar_rule_bit_for_bit(seed):
    cfg = D555SensorCfg()
    z = _scene(seed)
    margin = torch.full((2, H), cfg.margin_px)
    assert torch.equal(stereo_validity(z, cfg.fb_px_m, cfg, margin), stereo_validity(z, cfg.fb_px_m, cfg))
    # the jitter on at zero amplitude is the same mask
    zero = D555SensorCfg(band_static_sd_range_px=(0.0, 0.0), band_static_length_range_rows=(4.0, 7.0),
                         band_flicker_sd_range_px=(0.0, 0.0), band_flicker_spread_range=(0.5, 0.6))
    process = D555SensorProcess(2, "cpu", zero, seed=seed)
    process.reset(None)
    assert torch.equal(sensor_frame(z, process, 0)[1], stereo_validity(z, cfg.fb_px_m, cfg))


def test_the_flicker_is_drawn_once_per_step():
    process = D555SensorProcess(4, "cpu", D555SensorCfg(**JITTER), seed=2)
    process.reset(None)
    a = process.band_margin(7)
    assert torch.equal(process.band_margin(7), a)  # a second read in the same step
    b = process.band_margin(8)
    assert (b != a).any(dim=-1).all()  # every env's flicker moves at the next step
    assert not torch.equal(process.band_margin(None), process.band_margin(None))  # no step: each read draws


def test_a_partial_reset_redraws_only_its_envs():
    cfg = D555SensorCfg(fb_scale_range=(0.98, 1.06), **JITTER)
    process = D555SensorProcess(16, "cpu", cfg, seed=5)
    process.reset(None)
    process.band_margin(0)
    fb, static, sd = process.fb.clone(), process.band_static.clone(), process.band_flicker_sd.clone()
    flicker = process.band_flicker.clone()
    process.reset(torch.tensor([3, 9]))
    for before, after in ((fb, process.fb), (static, process.band_static), (sd, process.band_flicker_sd)):
        changed = (before != after).reshape(16, -1).any(dim=-1).nonzero().flatten().tolist()
        assert changed == [3, 9]
    # A read at the same step redraws only the reset envs' flicker, with their new sd; the others keep this step's
    process.band_margin(0)
    changed = (process.band_flicker != flicker).any(dim=-1).nonzero().flatten().tolist()
    assert changed == [3, 9]
    again = process.band_flicker.clone()
    process.band_margin(0)
    assert torch.equal(process.band_flicker, again)  # and once only
    # each env's static part is a row field with its own sd, drawn from the range
    sds = process.band_static.std(dim=-1, correction=0)
    assert float(sds.min()) >= 1.4 - 1e-4 and float(sds.max()) <= 1.9 + 1e-4
    assert process.band_static.mean(dim=-1).abs().max() < 1e-4
    assert float(process.band_flicker_sd.min()) > 0  # the per-row flicker sd


def test_each_envs_flicker_is_its_own_draw():
    cfg = D555SensorCfg(band_flicker_sd_range_px=(0.65, 1.0), band_flicker_spread_range=(0.5, 0.6))
    process = D555SensorProcess(32, "cpu", cfg, seed=6)
    process.reset(None)
    for step in range(3):
        process.band_margin(step)
        unit = process.band_flicker / process.band_flicker_sd
        same = (unit[:, None, :] == unit[None, :, :]).all(dim=-1)
        assert torch.equal(same, torch.eye(32, dtype=torch.bool)), step  # no two envs share a draw


def test_the_band_draws_on_its_own_seed():
    process = D555SensorProcess(4, "cpu", D555SensorCfg(**JITTER), seed=7)
    # the band's stream is seed + 2, apart from the scale's (seed) and from seed + 1, the sensor's other stream
    assert process._band_generator.initial_seed() == 9 and process._generator.initial_seed() == 7


def test_the_scale_draws_are_the_same_with_the_jitter_on_or_off():
    off = D555SensorProcess(16, "cpu", D555SensorCfg(fb_scale_range=(0.98, 1.06)), seed=3)
    on = D555SensorProcess(16, "cpu", D555SensorCfg(fb_scale_range=(0.98, 1.06), **JITTER), seed=3)
    for ids in (None, torch.tensor([2, 5]), torch.tensor([0, 7, 11])):
        off.reset(ids)
        on.reset(ids)
        on.band_margin(0)
        assert torch.equal(off.fb, on.fb)


def test_the_draws_come_from_the_process_generators_seeded_from_the_env():
    cfg = D555SensorCfg(**JITTER)
    with torch.random.fork_rng():
        torch.manual_seed(11)
        before = torch.get_rng_state()
        a = D555SensorProcess(8, "cpu", cfg, seed=7)
        a.reset(None)
        ma = [a.band_margin(k) for k in range(3)]
        assert torch.equal(torch.get_rng_state(), before)  # no other term's stream moves
    b = D555SensorProcess(8, "cpu", cfg, seed=7)
    b.reset(None)
    assert all(torch.equal(x, b.band_margin(k)) for k, x in enumerate(ma))
    c = D555SensorProcess(8, "cpu", cfg, seed=8)
    c.reset(None)
    assert not torch.equal(c.band_margin(0), ma[0])


def test_the_margin_never_falls_below_zero():
    cfg = D555SensorCfg(margin_px=0.5, band_static_sd_range_px=(3.0, 3.0), band_static_length_range_rows=(4.0, 4.0))
    process = D555SensorProcess(8, "cpu", cfg, seed=1)
    process.reset(None)
    m = process.band_margin(0)
    assert float(m.min()) == 0.0 and float((cfg.margin_px + process.band_static).min()) < 0


def test_an_incomplete_or_invalid_jitter_raises_at_composition():
    from strafer_lab.tasks.navigation import sim_real_cfg as src

    with pytest.raises(ValueError, match="band_static_length_range_rows"):
        D555SensorCfg(band_static_sd_range_px=(1.4, 1.9))
    with pytest.raises(ValueError, match="above 0"):
        D555SensorCfg(band_static_sd_range_px=(1.4, 1.9), band_static_length_range_rows=(0.0, 7.0))
    with pytest.raises(ValueError, match="band_flicker_spread_range"):
        D555SensorCfg(band_flicker_sd_range_px=(0.65, 1.0))
    contract = copy.deepcopy(src.REAL_ROBOT_CONTRACT)
    contract.sensors.depth_camera.stereo_band_flicker_spread_range = None
    with pytest.raises(ValueError, match="band_flicker_spread_range"):
        src.get_d555_sensor_params(contract)
    contract.sensors.depth_camera.stereo_band_flicker_spread_range = (0.5, 0.6)
    contract.sensors.depth_camera.stereo_band_static_length_range_rows = (0.0, 7.0)
    with pytest.raises(ValueError, match="above 0"):
        src.get_d555_sensor_params(contract)


def test_the_contract_passes_the_jitter_only_where_set_and_the_event_builds_it():
    from strafer_lab.tasks.navigation import sim_real_cfg as src
    from strafer_lab.tasks.navigation.mdp import events

    contract = copy.deepcopy(src.REAL_ROBOT_CONTRACT)
    d = contract.sensors.depth_camera
    for key in JITTER:
        setattr(d, "stereo_" + key, None)
    mask = src.get_d555_sensor_params(contract)
    assert mask is not None and "band" not in mask
    d.stereo_band_flicker_sd_range_px, d.stereo_band_flicker_spread_range = (0.6, 0.9), (0.4, 0.7)
    # only the set fields: the others keep D555SensorCfg's defaults
    assert src.get_d555_sensor_params(contract)["band"] == {
        "band_flicker_sd_range_px": (0.6, 0.9), "band_flicker_spread_range": (0.4, 0.7)}
    d.stereo_band_static_sd_range_px, d.stereo_band_static_length_range_rows = (1.1, 1.3), (3.0, 5.0)
    params = src.get_d555_sensor_params(contract)
    band = {"band_static_sd_range_px": (1.1, 1.3), "band_static_length_range_rows": (3.0, 5.0),
            "band_flicker_sd_range_px": (0.6, 0.9), "band_flicker_spread_range": (0.4, 0.7)}
    assert params == {**mask, "band": band}  # one key beside the mask's, which do not change
    env, listed = (types.SimpleNamespace(num_envs=4, device="cpu", cfg=types.SimpleNamespace(seed=3)) for _ in range(2))
    events.randomize_d555_sensor(env, torch.arange(4), **params)
    assert {k: getattr(env._d555_sensor.cfg, k) for k in band} == band
    assert float(env._d555_sensor.band_static.std()) > 0 and float(env._d555_sensor.band_flicker_sd.min()) > 0
    # given as lists, the ranges build the same cfg
    as_lists = {k: list(v) for k, v in band.items()}
    events.randomize_d555_sensor(listed, torch.arange(4), **{**params, "band": as_lists})
    assert listed._d555_sensor.cfg == env._d555_sensor.cfg


@pytest.mark.parametrize("name", ["REAL_ROBOT_CONTRACT", "ROBUST_TRAINING_CONTRACT"])
def test_on_both_tiers_the_bands_edge_moves_from_picture_to_picture(name):
    """Before a still wall, with the sensor noise left out, the first valid column of a row changes between two pictures
    in about half of the rows or more, and its mean over the pictures differs from row to row by about 1.2 px or more:
    neither happens with the margin alone.

    Read per env, the least of 8 over 20 steps. Measured over 40 seeds, the share of rows that change reads 0.51 (sd
    0.028) and the sd across rows 1.18 px (sd 0.060), so each bound lies 6 sd or more below."""
    from strafer_lab.tasks.navigation import sim_real_cfg as src
    from strafer_lab.tasks.navigation.mdp import events

    env = types.SimpleNamespace(num_envs=8, device="cpu", cfg=types.SimpleNamespace(seed=0))
    events.randomize_d555_sensor(env, torch.arange(8),
                                 **{**src.get_d555_sensor_params(getattr(src, name)), "noise": None})
    wall = torch.full((8, H, 64), 2.0)
    first = torch.stack([sensor_frame(wall, env._d555_sensor, step)[1].to(torch.uint8).argmax(dim=-1)
                         for step in range(20)])  # (steps, envs, rows)
    assert float((first[1:] != first[:-1]).float().mean(dim=(0, 2)).min()) > 0.3
    assert float(first.float().mean(dim=0).std(dim=-1).min()) > 0.8


def test_the_depth_term_reads_one_margin_per_policy_step():
    raw = _scene(2)[..., None]
    sensor = types.SimpleNamespace(data=types.SimpleNamespace(output={"distance_to_image_plane": raw}))
    env = types.SimpleNamespace(num_envs=2, device="cpu", scene=types.SimpleNamespace(sensors={"cam": sensor}),
                                common_step_counter=4)
    env._d555_sensor = D555SensorProcess(2, "cpu", D555SensorCfg(**JITTER), seed=1)
    env._d555_sensor.reset(None)

    def read():
        from isaaclab.managers import SceneEntityCfg

        return depth_image(env, SceneEntityCfg("cam"), max_depth=DEPTH_MAX, perceived=True)

    first = read()
    margin = env._d555_sensor.band_margin(4)
    assert torch.equal(read(), first)  # a second read in the step, as a recorder or a runner's first read makes
    assert env._d555_sensor._flicker_step == 4  # the term passes the env's counter
    env.common_step_counter = 5
    read()
    assert env._d555_sensor._flicker_step == 5 and not torch.equal(env._d555_sensor.band_margin(5), margin)


def test_with_the_noise_on_the_frame_is_the_band_mask_and_the_noise_composed():
    """Both on, the frame and mask equal bit for bit a band-only process's mask (the same seed: the same f·B and band
    draws) less the invalid pixels of a noise process seeded one above, stepped on the clean frame's occlusion shadow,
    with the noisy depth where valid and the far clamp elsewhere; through a partial reset and two reads in one step."""
    cfg, noise_cfg = D555SensorCfg(fb_scale_range=(0.98, 1.06), **JITTER), D555NoiseCfg(**SPREAD)
    both = D555SensorProcess(3, "cpu", cfg, seed=13, noise=noise_cfg)
    band = D555SensorProcess(3, "cpu", cfg, seed=13)
    noise = D555NoiseProcess(3, "cpu", noise_cfg, POLICY_PERIOD_S, seed=14)
    before = torch.get_rng_state()
    moved = holes = shifted = 0
    plan = (("reset", None), ("read", 0), ("read", 1), ("reset", [1]), ("read", 1), ("read", 2), ("reset", [0, 2]),
            ("read", 3))
    for k, (act, arg) in enumerate(plan):
        if act == "reset":
            ids = None if arg is None else torch.tensor(arg)
            for p in (both, band, noise):
                p.reset(ids)
            continue
        depth = _scene(10 + k, 3)[..., None]  # (N, H, W, 1), as the depth term passes it
        frame, valid = sensor_frame(depth, both, arg)
        z = depth[..., 0]
        mask, occluded = stereo_masks(z, band.fb, cfg, band.band_margin(arg))
        noisy, blobs = noise.step(z, band.fb, cfg.invalid_depth_m, occluded)
        want = mask & ~blobs
        assert torch.equal(valid[..., 0], want), k
        assert torch.equal(frame[..., 0], torch.where(want, noisy, torch.full_like(noisy, cfg.invalid_depth_m))), k
        moved += int((mask != stereo_masks(z, band.fb, cfg)[0]).sum())
        holes += int((blobs & mask).sum())
        shifted += int((noisy != z)[want].sum())
    assert moved > 0 and holes > 0 and shifted > 0  # the band moved the mask; the noise removed pixels, moved depth
    assert torch.equal(torch.get_rng_state(), before)  # no other term's stream moves


def test_the_event_with_both_dicts_builds_what_a_direct_construction_does():
    from strafer_lab.tasks.navigation import sim_real_cfg as src
    from strafer_lab.tasks.navigation.mdp import events

    contract = copy.deepcopy(src.ROBUST_TRAINING_CONTRACT)
    for key, value in JITTER.items():
        setattr(contract.sensors.depth_camera, "stereo_" + key, value)
    params = src.get_d555_sensor_params(contract)
    assert params["band"] == JITTER and "noise" in params
    env = types.SimpleNamespace(num_envs=3, device="cpu", cfg=types.SimpleNamespace(seed=13))
    events.randomize_d555_sensor(env, torch.arange(3), **params)
    process = env._d555_sensor
    assert process.cfg.band_jitter and process.noise is not None
    mask = {k: v for k, v in params.items() if k not in ("band", "noise")}
    direct = D555SensorProcess(3, "cpu", D555SensorCfg(**mask, **JITTER), seed=13,
                               noise=D555NoiseCfg(**params["noise"]))
    direct.reset(torch.arange(3))
    assert process.cfg == direct.cfg and process.noise.cfg == direct.noise.cfg
    for k, (step, ids) in enumerate(((0, None), (1, [2]), (2, None))):
        if ids is not None:  # a reset of some envs: the event resets the process it built
            events.randomize_d555_sensor(env, torch.tensor(ids), **params)
            direct.reset(torch.tensor(ids))
        depth = _scene(20 + k, 3)[..., None]
        (frame, valid), (want_frame, want_valid) = sensor_frame(depth, process, step), sensor_frame(depth, direct, step)
        assert torch.equal(frame, want_frame) and torch.equal(valid, want_valid), k
    assert env._d555_sensor is process


def test_a_partial_reset_with_the_noise_on_redraws_only_its_envs():
    process = D555SensorProcess(4, "cpu", D555SensorCfg(fb_scale_range=(0.98, 1.06), **JITTER), seed=5,
                                noise=D555NoiseCfg(**SPREAD))
    process.reset(None)
    depth = _scene(4, 4)
    sensor_frame(depth, process, 0)

    def state():
        p, n = process, process.noise
        return {"fb": p.fb, "band_static": p.band_static, "band_flicker_sd": p.band_flicker_sd, "amp_t": n.amp_t,
                "amp_s": n.amp_s, "s_rho": n.s_rho, "t_geometry_scale": n.t_geometry_scale, "s_unit": n.s_unit,
                "s_facing": n.s_facing, "hole_static": n.hole_static}

    before, flicker = {k: v.clone() for k, v in state().items()}, process.band_flicker.clone()
    process.reset(torch.tensor([1, 2]))
    redrawn = {k: (before[k] != v).reshape(4, -1).any(dim=-1).nonzero().flatten().tolist() for k, v in state().items()}
    for k in ("fb", "band_static", "band_flicker_sd", "t_geometry_scale", "s_unit", "s_facing", "hole_static"):
        assert redrawn[k] == [1, 2], (k, redrawn[k])
    for k in ("amp_t", "amp_s", "s_rho"):  # a clean env, or one whose S is held, can draw its old value again
        assert set(redrawn[k]) <= {1, 2}, (k, redrawn[k])
    sensor_frame(depth, process, 0)  # a read in the same step redraws only the reset envs' flicker
    assert (process.band_flicker != flicker).any(dim=-1).nonzero().flatten().tolist() == [1, 2]


def _lag1(fields: torch.Tensor) -> float:
    """The lag-1 row correlation of unit fields (mean 0, sd 1 along rows), pooled over fields."""
    return float((fields[:, 1:] * fields[:, :-1]).double().mean())


# Each row field's lag-1 correlation against its synthesis's: the reference is a second, numpy implementation of the
# same spectral synthesis over 20000 fields, and a bound is the calibrated distance plus five seed-to-seed sd (40
# seeds of 256 envs). The test's false-fail rate is 9.5e-7, 2.0e-4 if each sd sits at its 95 % upper limit. A length
# x3 or x0.5 lies 0.067-0.22 from its reference, and a static length of 4 drawn as 3.5 or 4.5, 0.022 and 0.017.
ROW_FIELDS = {4.0: (0.8190, 0.0095), 7.0: (0.8879, 0.0074)}
SD_FIELD = (0.6028, 0.012)


def test_each_row_field_has_its_synthesis_correlation():
    for length, (reference, bound) in ROW_FIELDS.items():
        cfg = D555SensorCfg(band_static_sd_range_px=(1.5, 1.5), band_static_length_range_rows=(length, length))
        process = D555SensorProcess(256, "cpu", cfg, seed=3)
        process.reset(None)
        got = _lag1(process.band_static / 1.5)
        assert abs(got - reference) <= bound, (length, got)
    cfg = D555SensorCfg(band_flicker_sd_range_px=(0.8, 0.8), band_flicker_spread_range=(0.5, 0.5))
    process = D555SensorProcess(256, "cpu", cfg, seed=3)
    process.reset(None)
    got = _lag1((torch.log(process.band_flicker_sd) - math.log(0.8)) / 0.5)
    assert abs(got - SD_FIELD[0]) <= SD_FIELD[1], got


# The floor rows: depth constant along each row, 1/z linear from 1.0 m at row 275 to 0.52 m at row 359, as the robot's
# floor reads at mount height. The first valid column of each row is read over the steps, per env, and each statistic
# is the median over envs of its per-env value.
FLOOR = slice(275, 360)
COLS = 128

# Each statistic is (target, bound). The target is the fitted term's value on the robot's floor rows in its render.
# The bound is this test's calibrated distance from the target plus five of its seed-to-seed sd at the test's size
# (40 seeds). Per test, the false-fail rate whatever the seed is 1.9e-6 for the flicker's seven statistics and 3.4e-8
# for the static sd; 3.8e-4 and 1.3e-5 if each sd sits at its 95 % upper limit. The static part is read on more envs
# over fewer steps, since its spread comes from the per-env draw.
# Power, as the distance beyond the bound in the alternative's own sd: a Gaussian per-step marginal, 5.6 on the
# off-mode share and 15 on the off-by-1 share; a flicker with no row field, 220 or more on the row correlations; the
# flicker's sd range x1.25, 4.5 on the off-mode share, 3.3 on the >= 4 px share and 2.3 on the >= 8 px share; the
# static sd range (1.4, 2.4), 4.8 on the static sd.
FLICKER = {
    "off_mode": (0.4749, 0.031),
    "off_by_1": (0.3562, 0.013),
    "off_ge_4": (0.017, 0.0052),
    "off_ge_8": (0.0006, 0.00055),
    "row_corr_1": (0.367, 0.014),
    "row_corr_2": (0.235, 0.0089),
    "row_corr_3": (0.156, 0.0054),
}
STATIC = {"static_sd": (1.5453, 0.12)}


def _floor_statistics(seed: int, envs: int, steps: int) -> dict[str, float]:
    cfg = D555SensorCfg(**JITTER)
    process = D555SensorProcess(envs, "cpu", cfg, seed=seed)
    process.reset(None)
    rows = torch.arange(H, dtype=torch.float64)[FLOOR]
    z = (1.0 / (1.0 + (1.0 / 0.52 - 1.0) * (rows - 275) / 84.0)).float()
    depth = z[None, :, None].expand(envs, z.numel(), COLS).contiguous()
    b = torch.empty(steps, envs, z.numel(), dtype=torch.int64)
    for step in range(steps):
        valid = stereo_validity(depth, process.fb, cfg, process.band_margin(step)[:, FLOOR])
        b[step] = valid.to(torch.uint8).argmax(dim=-1)
    b = b.numpy()
    pred = np.ceil(cfg.fb_px_m / z.double().numpy() + cfg.margin_px)
    per_env = []
    for e in range(envs):
        be = b[:, e].astype(float)
        t = be - be.mean(axis=0)
        mode = np.array([np.bincount(b[:, e, j]).argmax() for j in range(be.shape[1])])
        off = np.abs(b[:, e] - mode)
        stats = {"static_sd": float((be.mean(axis=0) - pred).std(ddof=1)), "off_mode": float((off != 0).mean()),
                 "off_by_1": float((off == 1).mean()), "off_ge_4": float((off >= 4).mean()),
                 "off_ge_8": float((off >= 8).mean())}
        sd = t.std(axis=0)
        for lag in (1, 2, 3):
            j = np.arange(be.shape[1] - lag)
            j = j[(sd[j] > 0) & (sd[j + lag] > 0)]
            stats[f"row_corr_{lag}"] = float(np.mean((t[:, j] * t[:, j + lag]).mean(axis=0) / (sd[j] * sd[j + lag])))
        per_env.append(stats)
    return {k: float(np.median([s[k] for s in per_env])) for k in per_env[0]}


def test_the_floor_rows_read_the_fitted_flicker():
    got = _floor_statistics(seed=0, envs=64, steps=600)
    for name, (target, bound) in FLICKER.items():
        assert abs(got[name] - target) <= bound, (name, got[name], target, bound)


def test_the_floor_rows_read_the_fitted_static_part():
    got = _floor_statistics(seed=1, envs=256, steps=100)
    for name, (target, bound) in STATIC.items():
        assert abs(got[name] - target) <= bound, (name, got[name], target, bound)
