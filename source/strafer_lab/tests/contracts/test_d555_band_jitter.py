# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The stereo validity's band jitter: a per-env, per-row offset on the left band's margin, made of a static part drawn
at each reset and a flicker drawn once per policy step. It is off by default.

Off, the mask is the scalar-margin rule and the process draws nothing beyond the ``f·B`` scale. On, the band's first
valid column on synthetic floor rows reproduces, through the band fit's estimator, the statistics the term was fitted
to: the static part's sd across rows, the share of steps off each row's mode (by 1 px, by 4 px or more), and the
flicker's correlation between rows. The state is per env through partial resets, and every draw comes from the
process's own generator.

No Kit / GPU. Run with the pure-Python lab tests.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from strafer_lab.tasks.navigation.mdp.d555_sensor import (
    D555SensorCfg,
    D555SensorProcess,
    sensor_frame,
    stereo_validity,
)
from strafer_shared.constants import PERCEPTION_HEIGHT, PERCEPTION_WIDTH

H, W = PERCEPTION_HEIGHT, PERCEPTION_WIDTH
JITTER = dict(band_static_sd_range_px=(1.4, 1.9), band_static_length_range_rows=(4.0, 7.0),
              band_flicker_sd_range_px=(0.65, 1.0), band_flicker_spread_range=(0.5, 0.6))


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
    assert torch.equal(process.band_flicker, flicker)  # the flicker moves with the step, not the reset
    # each env's static part is a row field with its own sd, drawn from the range
    sds = process.band_static.std(dim=-1, correction=0)
    assert float(sds.min()) >= 1.4 - 1e-4 and float(sds.max()) <= 1.9 + 1e-4
    assert process.band_static.mean(dim=-1).abs().max() < 1e-4
    assert float(process.band_flicker_sd.min()) > 0  # the per-row flicker sd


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


def test_an_incomplete_jitter_raises_at_composition():
    from strafer_lab.tasks.navigation import sim_real_cfg as src

    with pytest.raises(ValueError, match="band_static_length_range_rows"):
        D555SensorCfg(band_static_sd_range_px=(1.4, 1.9))
    with pytest.raises(ValueError, match="band_flicker_spread_range"):
        D555SensorCfg(band_flicker_sd_range_px=(0.65, 1.0))
    contract = copy.deepcopy(src.REAL_ROBOT_CONTRACT)
    contract.sensors.depth_camera.stereo_band_flicker_sd_range_px = (0.65, 1.0)
    with pytest.raises(ValueError, match="band_flicker_spread_range"):
        src.get_d555_sensor_params(contract)


def test_the_contract_passes_the_jitter_only_where_set_and_the_event_builds_it():
    from strafer_lab.tasks.navigation import sim_real_cfg as src
    from strafer_lab.tasks.navigation.mdp import events

    for name in ("REAL_ROBOT_CONTRACT", "ROBUST_TRAINING_CONTRACT"):
        params = src.get_d555_sensor_params(getattr(src, name))
        assert params is not None and not [k for k in params if k.startswith("band_")], name  # off in both tiers
    contract = copy.deepcopy(src.REAL_ROBOT_CONTRACT)
    d = contract.sensors.depth_camera
    d.stereo_band_static_sd_range_px, d.stereo_band_static_length_range_rows = (1.1, 1.3), (3.0, 5.0)
    d.stereo_band_flicker_sd_range_px, d.stereo_band_flicker_spread_range = (0.6, 0.9), (0.4, 0.7)
    params = src.get_d555_sensor_params(contract)
    assert {k: params[k] for k in params if k.startswith("band_")} == {
        "band_static_sd_range_px": (1.1, 1.3), "band_static_length_range_rows": (3.0, 5.0),
        "band_flicker_sd_range_px": (0.6, 0.9), "band_flicker_spread_range": (0.4, 0.7)}
    env = type("Env", (), {"num_envs": 4, "device": "cpu", "cfg": type("Cfg", (), {"seed": 3})()})()
    events.randomize_d555_sensor(env, torch.arange(4), **params)
    assert env._d555_sensor.cfg == D555SensorCfg(**params)
    assert float(env._d555_sensor.band_static.std()) > 0 and float(env._d555_sensor.band_flicker_sd.min()) > 0


# The floor rows: depth constant along each row, 1/z linear from 1.0 m at row 275 to 0.52 m at row 359, as the robot's
# floor reads at mount height. The first valid column of each row is read over the steps, per env, and each statistic
# is the median over envs of its per-env value.
FLOOR = slice(275, 360)
COLS = 128

# Each statistic is (target, bound). The target is the fitted term's value on the robot's floor rows in its render.
# The bound is this test's calibrated distance from the target plus five of its seed-to-seed sd at the test's size
# (40 seeds), so a correct term fails it with probability below 1e-6 whatever the seed. The static part is read on more
# envs over fewer steps, since its spread comes from the per-env draw.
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
