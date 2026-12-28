# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The D555's depth noise in the stereo validity's function: the temporal and static fields, the lattice, the invalid
pixels.

On the clean render, in disparity of the 640-wide stream: a temporal field T fresh each step, a static field S held for
the episode, the disparity cut down to the 1/32 px lattice through the measured sub-pixel occupancy, the depth on
whole millimetres, and invalid pixels: the floor's fine flicker at fixed pixels with no memory between steps, and a rim
at depth edges by side. Off, the function is the stereo validity alone. The noise draws from its own generator, so
neither the global stream nor the ``f·B`` draws move.

No Kit / GPU. Run with the pure-Python lab tests.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import types

import pytest
import torch

from strafer_lab.tasks.navigation.mdp.d555_noise import (
    LATTICE_OCCUPANCY_LUT,
    D555NoiseCfg,
    D555NoiseProcess,
    surface_geometry,
)
from strafer_lab.tasks.navigation.mdp.d555_sensor import D555SensorCfg, D555SensorProcess, sensor_frame, stereo_masks
from strafer_shared.constants import D555_MEASURED_FX_PX, PERCEPTION_HEIGHT, PERCEPTION_WIDTH, POLICY_PERIOD_S

H, W = PERCEPTION_HEIGHT, PERCEPTION_WIDTH
FB = D555SensorCfg().fb_px_m
LENS_H = 0.279


def _wall(z=2.0, n=1):
    return torch.full((n, H, W), z)


def _floor(n=1, wall=5.0):
    rows = torch.arange(H, dtype=torch.float32)[:, None]
    floor = torch.where(rows > 185, LENS_H * D555_MEASURED_FX_PX / (rows - 180.0).clamp(min=1.0),
                        torch.full_like(rows, 1e9))
    return torch.minimum(torch.full((H, W), wall), floor.expand(H, W)).repeat(n, 1, 1)


def _process(n=1, seed=0, **noise):
    p = D555SensorProcess(n, "cpu", D555SensorCfg(), seed=seed, noise=D555NoiseCfg(**noise))
    p.reset(None)
    return p


def test_the_geometry_reads_the_rays_incidence_on_a_wall_and_the_floors_grazing_cosine():
    _, cos_wall, grad_wall, grad_v_wall = surface_geometry(_wall(), torch.tensor([FB]), D555NoiseCfg())
    u = (torch.arange(W) - 320.0) / D555_MEASURED_FX_PX
    v = (torch.arange(H) - 180.0) / D555_MEASURED_FX_PX
    ray = 1.0 / torch.sqrt(1.0 + u[None, :] ** 2 + v[:, None] ** 2)  # a fronto-parallel wall: the ray's own angle
    assert float((cos_wall[0, 5:-5, 5:-5] - ray[5:-5, 5:-5]).abs().max()) < 1e-4
    assert float(cos_wall[0, 180, 320]) == pytest.approx(1.0, abs=1e-6) and float(grad_wall[0, 5:-5, 5:-5].max()) < 1e-4
    assert float(grad_v_wall[0, 5:-5, 5:-5].abs().max()) < 1e-4
    z = _floor()
    _, cos_floor, grad_floor, grad_v_floor = surface_geometry(z, torch.tensor([FB]), D555NoiseCfg())
    for v in (220, 260, 320):
        zf = float(z[0, v, 320])
        assert float(cos_floor[0, v, 320]) == pytest.approx(LENS_H / math.sqrt(LENS_H ** 2 + zf ** 2), rel=0.02)
        # B / h per row
        assert float(grad_floor[0, v, 320]) == pytest.approx(FB / (D555_MEASURED_FX_PX * LENS_H), rel=0.02)
        assert float(grad_v_floor[0, v, 320]) == pytest.approx(float(grad_floor[0, v, 320]), rel=1e-3)  # all of it down


def test_off_the_function_is_the_stereo_validity_and_on_neither_the_global_stream_nor_fb_moves():
    before = torch.get_rng_state()  # whatever it is: the test seeds nothing global
    sensor = D555SensorCfg(fb_scale_range=(0.98, 1.06))
    plain = D555SensorProcess(4, "cpu", sensor, seed=9)
    noisy = D555SensorProcess(4, "cpu", sensor, seed=9, noise=D555NoiseCfg())
    for p in (plain, noisy):
        p.reset(None)
    z = _floor(4)[..., None]
    sensor_frame(z, noisy)
    for p in (plain, noisy):
        p.reset(torch.tensor([1, 3]))
    assert torch.equal(plain.fb, noisy.fb)  # the f·B draws are the same with the noise on
    assert torch.equal(torch.get_rng_state(), before)


def _disparity(frame):
    return FB / frame


def test_the_static_field_is_held_within_an_episode_and_redrawn_at_a_reset():
    p = _process(t_sigma0_px=0.0, hole_p_base=0.0, hole_p_floor=0.0)  # S and the lattice only
    z = _wall(2.0)[..., None]
    a, va = sensor_frame(z, p)
    b, vb = sensor_frame(z, p)
    both = (va & vb)[..., 0]
    assert torch.equal(a[..., 0][both], b[..., 0][both])
    p.reset(None)
    c, _ = sensor_frame(z, p)
    assert not torch.equal(a[..., 0][both], c[..., 0][both])


def test_the_temporal_field_is_fresh_each_step_and_white_in_time():
    p = _process(s_sigma0_px=0.0, s_slope_gain=0.0, hole_p_base=0.0, hole_p_floor=0.0, lattice_lut=(),
                 round_to_mm=False)
    z = _wall(2.0)[..., None]
    frames = torch.stack([_disparity(sensor_frame(z, p)[0][0, 40:320, 60:600, 0]) for _ in range(12)])
    resid = frames - frames.mean(0)
    lag1 = (resid[1:] * resid[:-1]).mean() / resid.var()
    # 12 frames: the mean removes 1/12 of each, so white reads -1/11, with an sd of 0.008: the band is 7 sd on a
    # side. T that keeps 0.2 of the last step's field reads +0.06, 12 sd outside it.
    assert abs(float(lag1) + 1.0 / 11.0) < 0.06
    assert float(resid.std()) > 0.02  # T's amplitude on a wall at 2 m, 0.04 px on the axis


_NO_RIM = {f"hole_rim_{side}": (0.0, 1.0) for side in ("near_left", "near_right", "far_right", "far_left", "cols")}
_ERROR_ONLY = dict(hole_p_base=0.0, hole_p_floor=0.0, lattice_lut=(), lattice_steps_per_px=4096, round_to_mm=False,
                   **_NO_RIM)  # no invalid pixels; the disparity error to 1/4096 px
_INSIDE = (slice(None), slice(120, 600))  # columns clear of the left band


def _t_readings(seed, exponent=None):
    """The rms of T over its law, which is 1 where the step follows it, on a wall at 1 m near the axis, a wall at
    4 m near the axis, the wall at 1 m off the axis, and the floor. S is off. With ``exponent``, it is every env's
    exponent on the geometry factor."""
    band = (1.0, 1.0) if exponent is None else (0.65, 1.3)
    cfg = D555NoiseCfg(s_sigma0_px=0.0, s_slope_gain=0.0, t_geometry_scale_range=band, **_ERROR_ONLY)
    p = D555SensorProcess(3, "cpu", D555SensorCfg(), seed=seed, noise=cfg)
    p.reset(None)
    if exponent is not None:
        p.noise.t_geometry_scale.fill_(exponent)
    z = torch.cat([_wall(1.0), _wall(4.0), _floor()])
    err = torch.stack([_disparity(sensor_frame(z[..., None], p)[0][..., 0]) - FB / z for _ in range(32)])
    _, cos_phi, _, grad_v = surface_geometry(z, p.fb, cfg)
    u = (torch.arange(W) - W / 2.0) / D555_MEASURED_FX_PX
    v = (torch.arange(H) - H / 2.0) / D555_MEASURED_FX_PX
    tan2 = (u[None, :] ** 2 + v[:, None] ** 2)
    law = (cfg.t_sigma0_px * cos_phi.clamp(cfg.cos_min, 1.0) ** (-cfg.t_angle_exponent) * z ** cfg.t_range_exponent
           * (1.0 + tan2) ** cfg.t_offaxis_exponent * (1.0 + cfg.t_slant_gain * grad_v.abs().clamp(max=cfg.grad_max)))
    if exponent is not None:
        law = cfg.t_sigma0_px * (law / cfg.t_sigma0_px) ** exponent
    ratio = (err / law)[(slice(None), slice(None)) + _INSIDE]
    near_axis, off_axis = tan2[_INSIDE] < 0.15, tan2[_INSIDE] > 0.5
    floor = torch.zeros(H, W, dtype=torch.bool)[_INSIDE]
    floor[230:356] = True

    def rms(env, where):
        return float(ratio[:, env][:, where].pow(2).mean().sqrt())

    return rms(0, near_axis), rms(1, near_axis), rms(0, off_axis), rms(2, floor)


def test_the_temporal_amplitude_follows_range_the_rays_angle_and_the_slant():
    """T's amplitude is ``σ_T0 · cos φ^(−γ) · z^β · (1 + tan²θ)^η · (1 + k_T · |G_v|)``, read where T is the whole
    disparity error, over 32 steps.

    Measured over 40 seeds, the four readings' sd is 0.6 %, 0.6 %, 0.7 % and 0.4 % of the law, so each band is 7 sd
    or more on a side: a false failure under 1e-12. A step whose range exponent is off by 0.1 reads the wall at 4 m
    14 % off, one whose off-axis exponent is off by 0.2 reads the wall off the axis 11 % off, one whose slant gain is
    off by 0.5 reads the floor 9 % off, and one whose level is off by 10 % reads the wall on the axis 10 % off: each
    8 sd or more past its band, a miss under 1e-15. An off-axis exponent off by 0.1 moves its reading by 5 % and is
    not seen.
    """
    near, far, off_axis, floor = _t_readings(0)
    assert near == pytest.approx(1.0, abs=0.05)  # the level
    assert far == pytest.approx(1.0, abs=0.05)  # the range exponent
    assert off_axis == pytest.approx(1.0, abs=0.05)  # the off-axis exponent
    assert floor == pytest.approx(1.0, abs=0.05)  # the slant gain


def test_the_per_env_exponent_raises_the_geometry_factor():
    """At an env's exponent s on the geometry factor, T's amplitude is ``σ_T0 · g^s``; here s is the robust band's
    0.65. Measured over 40 seeds, the three readings' sd is under 0.8 %: each band is 6.5 sd or more on a side. An
    exponent never applied reads the wall at 4 m 32 % high."""
    _, far, off_axis, floor = _t_readings(0, exponent=0.65)
    assert far == pytest.approx(1.0, abs=0.05) and off_axis == pytest.approx(1.0, abs=0.05)
    assert floor == pytest.approx(1.0, abs=0.05)


def _unit_field_readings(seed, weight, draws=6):
    """T's unit field at one constant weight: its variance, and its autocorrelation down the columns at the first
    box's width."""
    c = D555NoiseCfg()
    p = D555NoiseProcess(16, "cpu", c, step_dt=POLICY_PERIOD_S, seed=seed, shape=(96, 128))
    lag = c.t_width_y_px
    x = torch.cat([p._box_field(16, torch.full((16, 96, 128), float(weight))) for _ in range(draws)])
    var = float(x.pow(2).mean())
    return var, float((x[:, lag:] * x[:, :-lag]).mean()) / var


def test_the_temporal_fields_shape_follows_the_vertical_gradient():
    """T's unit field keeps unit variance at every weight. On a floor (weight 1) it is one box down the columns, so
    its column autocorrelation at that box's width is 0; on a surface with no vertical gradient (weight 0) it is
    summed again, and reads the two boxes' own value there.

    Measured over 40 seeds, the variance's sd is 0.009 to 0.013 and the autocorrelation's 0.006 to 0.007, so the
    bands are 6 sd or more on a side: a false failure under 1e-9. A field never summed again reads 0 at weight 0,
    and one that ignores the weight reads the two boxes' value at weight 1: each 55 sd or more outside its band. Two
    parts mixed without their correlation read a variance of 1.87 at weight 0.5.
    """
    c = D555NoiseCfg()
    taps = torch.zeros(c.t_width_y_px + c.t_facing_box_y_px - 1)
    for k in range(c.t_facing_box_y_px):
        taps[k:k + c.t_width_y_px] += 1.0  # the two boxes, one after the other
    facing = float((taps[c.t_width_y_px:] * taps[:-c.t_width_y_px]).sum() / taps.pow(2).sum())
    for weight, acf in ((0.0, facing), (0.5, None), (1.0, 0.0)):
        var, got = _unit_field_readings(0, weight)
        assert var == pytest.approx(1.0, abs=0.08), weight
        if acf is not None:
            assert got == pytest.approx(acf, abs=0.045), weight


def test_the_static_field_takes_the_temporal_fields_shape_where_the_disparity_does_not_change_down_the_image():
    """With T off, the disparity error is S: the facing field on a wall, the floor's field on a
    floor, each at its own amplitude, to the lattice's 1/4096 px."""
    p = _process(n=2, t_sigma0_px=0.0, shape_grad_px=0.3, **_ERROR_ONLY)
    c = p.noise.cfg
    z = torch.cat([_wall(2.0), _floor()])
    err = _disparity(sensor_frame(z[..., None], p)[0][..., 0]) - FB / z
    _, _, grad, _ = surface_geometry(z, p.fb, c)
    sigma = (c.s_sigma0_px + c.s_slope_gain * grad.clamp(0.0, c.grad_max)).clamp(max=c.s_sigma_max_px)
    wall, floor = (0, slice(40, 320), slice(120, 600)), (1, slice(230, 356), slice(120, 600))
    assert torch.allclose(err[wall], (sigma * p.noise.s_facing)[wall], atol=3e-4)
    assert torch.allclose(err[floor], (sigma * p.noise.s_unit)[floor], atol=3e-4)
    assert not torch.allclose(err[wall], (sigma * p.noise.s_unit)[wall], atol=3e-3)


def test_the_static_fields_held_draw_on_a_facing_surface_is_the_temporal_fields_facing_field():
    """S's held draw for a facing surface is T's field at weight 0: unit variance, and down the columns at the first
    box's width the two boxes' value. Measured over 40 seeds, the variance's sd is 0.012 and the autocorrelation's
    0.008: the bands are 6.7 and 5.9 sd from the means. A draw at 1.5 times the amplitude reads a variance of 2.25;
    one shuffled to white, or drawn from the exponential field, reads an autocorrelation near 0."""
    c = D555NoiseCfg()
    p = D555NoiseProcess(96, "cpu", c, step_dt=POLICY_PERIOD_S, seed=0, shape=(96, 128))
    p.reset(None)
    taps = torch.zeros(c.t_width_y_px + c.t_facing_box_y_px - 1)
    for k in range(c.t_facing_box_y_px):
        taps[k:k + c.t_width_y_px] += 1.0
    facing = float((taps[c.t_width_y_px:] * taps[:-c.t_width_y_px]).sum() / taps.pow(2).sum())
    x, lag = p.s_facing, c.t_width_y_px
    var = float(x.pow(2).mean())
    assert var == pytest.approx(1.0, abs=0.08)
    assert float((x[:, lag:] * x[:, :-lag]).mean()) / var == pytest.approx(facing, abs=0.045)


def test_the_disparity_sits_on_the_lattice_and_the_depth_on_whole_millimetres():
    p = _process(hole_p_base=0.0, hole_p_floor=0.0, round_to_mm=False)
    frame, valid = sensor_frame(_floor()[..., None], p)
    d = _disparity(frame[0, ..., 0][valid[0, ..., 0]].double())
    codes = torch.round((d - torch.floor(d + 1e-9)) * 32.0).long() % 32
    assert set(codes.unique().tolist()) <= set(LATTICE_OCCUPANCY_LUT)
    assert not ({0, 3, 6, 25, 28} & set(codes.unique().tolist()))  # the codes the unit never emits
    q = _process(hole_p_base=0.0, hole_p_floor=0.0)
    mm, v = sensor_frame(_floor()[..., None], q)
    zmm = mm[0, ..., 0][v[0, ..., 0] & (mm[0, ..., 0] < 6.0)].double() * 1000.0
    assert float((zmm - torch.round(zmm)).abs().max()) < 1e-3


def test_the_doubled_codes_come_twice_as_often_as_the_others_and_five_never():
    """Each sub-pixel code's share, in units of 1/32, over one noisy floor, whose slope covers every sub-pixel place.

    Measured over 40 seeds, the least of the five doubled codes reads 1.84 (sd 0.038) and the greatest of the single
    ones 1.20 (sd 0.035), so 1.5 lies 8 sd or more from both; the least single one reads 0.91 (sd 0.018).
    """
    frame, valid = sensor_frame(_floor()[..., None], _process(round_to_mm=False))
    d = _disparity(frame[0, 190:, :, 0][valid[0, 190:, :, 0]].double())  # the floor's rows
    codes = torch.round((d - torch.floor(d + 1e-9)) * 32.0).long() % 32
    share = 32.0 * torch.bincount(codes, minlength=32) / len(codes)
    assert (share == 0).nonzero().flatten().tolist() == [0, 3, 6, 25, 28]
    assert (share > 1.5).nonzero().flatten().tolist() == [13, 14, 16, 17, 18]
    assert float(share[share > 0].min()) > 0.7


def test_a_disparity_is_cut_down_to_its_step_and_never_up():
    """Wherever a disparity lies within its 1/32 px step, it reads that step: the step's own code on the plain lattice,
    the table's entry for the step with the table."""
    steps = torch.arange(32, 64 * 32)[:, None]
    d = (steps + torch.tensor([0.02, 0.5, 0.98])) / 32.0
    whole, code = steps // 32, steps % 32
    for lut, entry in (((), code), (LATTICE_OCCUPANCY_LUT, torch.tensor(LATTICE_OCCUPANCY_LUT)[code])):
        p = D555NoiseProcess(1, "cpu", D555NoiseCfg(lattice_lut=lut), step_dt=POLICY_PERIOD_S, seed=0, shape=(4, 4))
        assert torch.equal(p._quantise(d), (whole + entry / 32.0).expand_as(d))


def test_the_lattice_adds_no_bias():
    p = D555NoiseProcess(1, "cpu", D555NoiseCfg(), step_dt=POLICY_PERIOD_S, seed=0, shape=(4, 4))
    d = 1.0 + 63.0 * (torch.arange(2 ** 18, dtype=torch.float64) + 0.5) / 2 ** 18
    err = p._quantise(d.float()).double() - d
    # the table read at the nearest step would read +1/64 px; an even table, cut down, -1/64 px
    assert abs(float(err.mean())) < 1.0 / 512
    assert float(err.abs().max()) < 3.0 / 32 + 1e-5  # the table moves a disparity by three codes at most


_BLOB_OFF = dict(t_sigma0_px=0.0, s_sigma0_px=0.0, s_slope_gain=0.0)
# the floor's rows at 0.5-1.8 m, the wall's rows above it, and columns clear of the left band
_FLOOR_ROWS, _WALL_ROWS, _COLS = slice(230, 360), slice(40, 150), slice(120, 600)


def test_the_blobs_take_the_floors_share_and_none_on_a_wall():
    """The floor's invalid share is the configured one, read over 32 episodes.

    One episode's held field draws spots of a pixel or two, so its share spreads by about 4 % (sd 0.0009 around
    0.0214). The mean of 32 episodes has an sd of 0.00016 from the field's correlation (two runs of 60 seeds read
    0.00014 and 0.00018), so the band (the floor's share +- 5 %) lies 6 sd or more from it on each side: a false failure
    under 2e-9. A share realised at 0.9 of the configured one reads 10 % low, 6 sd or more past the band.
    """
    p = _process(n=32, **_BLOB_OFF)
    z = _floor(n=32, wall=5.0)[..., None]  # the floor, and above it a fronto-parallel wall at 5 m
    masks = torch.stack([~sensor_frame(z, p)[1][..., 0] for _ in range(2)]).float()  # (steps, envs, H, W)
    share = float(masks[:, :, _FLOOR_ROWS, _COLS].mean())
    assert share == pytest.approx(D555NoiseCfg().hole_p_floor, rel=0.05)
    assert float(masks[:, :, _WALL_ROWS, _COLS].mean()) == 0.0  # the wall: no vertical disparity gradient, no blobs


def test_a_pixels_blob_rate_is_set_per_episode_with_no_memory():
    """A pixel is invalid again one step later as often as twenty steps later, both well above the share, which
    independent draws would give.

    One episode over 80 steps. Measured over 100 seeds, the first ratio is at least 23 against the rule's 5, and the
    two rates' signed difference has a mean of 0.000 and an sd of 0.0017: the rule's 0.02 is 11.9 sd from it on each
    side. A field that keeps 0.2 of the last step's draw reads a difference of 0.046, 11 sd past the rule.
    """
    p = _process(**_BLOB_OFF)
    z = _floor(wall=5.0)[..., None]
    floor = torch.stack([~sensor_frame(z, p)[1][0, _FLOOR_ROWS, _COLS, 0] for _ in range(80)]).float()
    share = float(floor.mean())
    nxt = [float((floor[k:] * floor[:-k]).sum() / floor[:-k].sum()) for k in (1, 20)]
    assert nxt[0] > 5 * share and nxt[0] == pytest.approx(nxt[1], abs=0.02)


def _smoothed_neighbour_correlation(sigma):
    """Between neighbours, the correlation of white noise smoothed by Gaussian taps of ``sigma`` px out to 4 sigma."""
    r = int(4.0 * sigma + 0.5)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float64) / sigma) ** 2)
    return float((k[1:] * k[:-1]).sum() / (k * k).sum())


def test_the_invalid_fields_spots_take_their_size_and_shape():
    """The reset's held invalid field and the step's are white noise smoothed by Gaussian taps of
    ``hole_sigma_short_px`` times the square root of ``hole_aniso`` along the rows and over it down the columns: between
    neighbours they read 0.77 along a row and 0.52 down a column. The step's is read with a memory of 0.3, so that the
    process holds it; a mix of two such draws, it has the same law.

    Measured over 300 seeds at memory 0 and 100 at 0.3, the four readings' sd is under 0.002, so the band (+- 0.02) is
    10 sd or more on a side: a false failure under 1e-20. A sigma 10 % off moves the column reading by 0.077 or more and
    round spots the row reading by 0.099, each 30 sd or more past the band; a field at twice the sigma, drawn white or
    taller than wide lies 0.15 or more past it.
    """
    c = D555NoiseCfg(hole_rho=0.3)
    p = D555NoiseProcess(32, "cpu", c, step_dt=POLICY_PERIOD_S, seed=0, shape=(96, 128))
    p.reset(None)
    p.step(torch.full((32, 96, 128), 2.0), torch.full((32,), FB), 6.0, torch.zeros(32, 96, 128, dtype=torch.bool))
    a = math.sqrt(c.hole_aniso)
    law = (_smoothed_neighbour_correlation(c.hole_sigma_short_px * a),
           _smoothed_neighbour_correlation(c.hole_sigma_short_px / a))
    for name in ("hole_static", "hole_short"):  # the reset's held draw, the step's field
        x = getattr(p, name)
        var = float(x.pow(2).mean())
        got = (float((x[..., 1:] * x[..., :-1]).mean()) / var, float((x[:, 1:] * x[:, :-1]).mean()) / var)
        assert got == pytest.approx(law, abs=0.02), name


def _box_on_a_wall(n=1, box=1.5, wall=5.0):
    z = torch.full((n, H, W), wall)
    z[:, 100:250, 250:450] = box
    return z


# The rim on a box at 1.5 m in front of a wall at 5 m, with T and S off, so every invalid pixel beside the stereo
# validity's is the rim's: (target, bound) per reading, each the invalid share over 32 episodes of 4 steps on rows clear
# of the box's top and bottom. The targets are the side law at the reading's distance. Each bound is 5.5 seed-to-seed
# sd or more, the sd computed from the field's correlation and checked against seeds, so the test fails a correct law
# with probability under 2e-7. The sides swapped put six readings past their bounds, five by 21 sd or more; one law for
# every side (0.66, 1.8) five, by 14 sd or more. A share 0.07 off at the near surface's left boundary, or 0.05 down the
# columns, fails on all but 1e-4 of streams; 0.07 off on its right or on the background right of it, on about nine in
# ten. A far-left decay of 3.0 for 2.3 passes on about two streams in three.
RIM = {"near_left_0": (0.8700, 0.036), "near_left_2": (0.4148, 0.056), "near_right_0": (0.4500, 0.057),
       "far_right_0": (0.6900, 0.056), "far_left_0": (0.4200, 0.056), "far_left_2": (0.1760, 0.043),
       "cols_0": (0.8000, 0.029)}


def test_the_rim_follows_its_law_by_side_and_adds_nothing_beyond_its_reach():
    c = D555NoiseCfg()
    p = _process(n=32, t_sigma0_px=0.0, s_sigma0_px=0.0, s_slope_gain=0.0)
    z = _box_on_a_wall(32)
    masks = torch.stack([~sensor_frame(z[..., None], p)[1][..., 0] for _ in range(4)]).float()
    valid, shadow = stereo_masks(z[:1], torch.tensor([FB]), D555SensorCfg())
    rows = slice(120, 230)  # 20 px clear of the box's top and bottom
    s0 = int(shadow[0, 175].nonzero().min())  # the shadow's first column, left of the box
    assert bool(shadow[0, rows, s0:250].all()) and not bool(shadow[0, rows, :s0].any())
    columns = {"near_left_0": 250, "near_left_2": 252, "near_right_0": 449, "far_right_0": 450, "far_left_0": s0 - 1,
               "far_left_2": s0 - 3}
    got = {name: float(masks[:, :, rows, col].mean()) for name, col in columns.items()}
    got["cols_0"] = float(masks[:, :, [99, 100, 249, 250], 270:430].mean())
    assert RIM["near_left_0"][0] == c.hole_rim_near_left[0] and RIM["cols_0"][0] == c.hole_rim_cols[0]
    for name, (target, bound) in RIM.items():
        assert abs(got[name] - target) <= bound, (name, got[name], target, bound)
    # beyond the reach the rim adds nothing, and a wall takes no floor share: valid pixels there never fail
    reach = c.hole_rim_reach_px
    far = torch.zeros_like(valid[0])
    far[rows, 250 + reach + 1:449 - reach] = True  # on the box, beyond the reach of its left and right edges
    far[rows, 450 + reach + 1:600] = True  # the wall right of the box
    far[rows, 40:s0 - 1 - reach] = True  # the wall left of the shadow, beyond the reach from its end
    assert bool(valid[0][far].all()) and float(masks[:, :, far].sum()) == 0.0


def test_the_far_clamp_gets_no_noise():
    p = _process()
    frame, valid = sensor_frame(_wall(6.0)[..., None], p)
    assert bool((frame == 6.0).all())


@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_a_pixel_with_no_return_reads_the_far_clamp_and_the_frame_stays_finite(bad):
    p = _process()
    z = _wall(2.0)
    z[0, 100, 100] = bad
    frame, valid = sensor_frame(z[..., None], p)
    assert not bool(valid[0, 100, 100, 0])
    assert float(frame[0, 100, 100, 0]) == D555SensorCfg().invalid_depth_m
    assert bool(torch.isfinite(frame).all())


def test_the_per_env_spread_draws_inside_its_bands():
    cfg = D555NoiseCfg(amp_t_range=(0.5, 2.0), amp_s_range=(0.5, 2.0), clean_fraction=0.1, s_static_probability=0.5,
                       s_tau_range_s=(1.0, 10.0), t_geometry_scale_range=(0.65, 1.3))
    n = 2000
    p = D555NoiseProcess(n, "cpu", cfg, step_dt=POLICY_PERIOD_S, seed=4, shape=(16, 32))
    p.reset(None)
    clean = (p.amp_t == 0) & (p.amp_s == 0)
    # binomial over 2000 envs at 0.1: sd 0.0067, so the band is 5.2 sd on a side, an exact false failure of 3.8e-7
    assert 0.065 < float(clean.float().mean()) < 0.135
    live = ~clean
    for amp in (p.amp_t[live], p.amp_s[live]):
        assert float(amp.min()) >= 0.5 - 1e-6 and float(amp.max()) <= 2.0 + 1e-6
        assert float(torch.log(amp).mean()) == pytest.approx(0.0, abs=0.05)  # log-uniform about 1
    scale, (lo, hi) = p.t_geometry_scale, cfg.t_geometry_scale_range
    assert float(scale.min()) >= lo - 1e-6 and float(scale.max()) <= hi + 1e-6
    # log-uniform: the mean log is the band's middle; its sd over 2000 envs is under 0.009. A uniform draw on this
    # band reads only 0.040 from it and passes on 99 % of streams, so the check is the band's range, not its law
    assert float(torch.log(scale).mean()) == pytest.approx(0.5 * (math.log(lo) + math.log(hi)), abs=0.05)
    decaying = p.s_rho < 1
    # binomial over 2000 envs at 0.5: sd 0.0112, so the band is 5.4 sd on a side, an exact false failure of 8.8e-8
    assert 0.44 < float(decaying.float().mean()) < 0.56
    taus = -p.step_dt / torch.log(p.s_rho[decaying])
    assert float(taus.min()) >= 1.0 - 1e-3 and float(taus.max()) <= 10.0 + 1e-3
    kept = {k: getattr(p, k).clone() for k in ("t_geometry_scale", "s_facing", "s_unit", "s_rho")}
    p.reset(torch.tensor([0]))
    for k, before in kept.items():
        assert torch.equal(getattr(p, k)[1:], before[1:]), k  # a reset redraws its own envs only
        assert k == "s_rho" or not torch.equal(getattr(p, k)[0], before[0]), k


def test_the_realistic_centres_draw_no_spread_and_an_env_reset_touches_only_its_state():
    p = _process(n=3)
    assert torch.equal(p.noise.amp_t, torch.ones(3)) and torch.equal(p.noise.s_rho, torch.ones(3))
    assert torch.equal(p.noise.t_geometry_scale, torch.ones(3))
    s0 = p.noise.s_unit.clone()
    p.reset(torch.tensor([1]))
    assert torch.equal(p.noise.s_unit[[0, 2]], s0[[0, 2]]) and not torch.equal(p.noise.s_unit[1], s0[1])


def test_the_same_seed_gives_the_same_frames():
    z = _floor(2)[..., None]
    a, b = _process(n=2, seed=5), _process(n=2, seed=5)
    for _ in range(3):
        fa, va = sensor_frame(z, a)
        fb, vb = sensor_frame(z, b)
        assert torch.equal(fa, fb) and torch.equal(va, vb)


def test_the_critic_reads_the_clean_render_with_the_noise_on():
    from isaaclab.managers import SceneEntityCfg

    from strafer_lab.tasks.navigation.mdp.observations import depth_image

    raw = _floor(2)[..., None]
    sensor = types.SimpleNamespace(data=types.SimpleNamespace(output={"distance_to_image_plane": raw}))
    env = types.SimpleNamespace(num_envs=2, device="cpu", scene=types.SimpleNamespace(sensors={"cam": sensor}),
                                common_step_counter=0)
    clean = depth_image(env, SceneEntityCfg("cam"), perceived=False)
    env._d555_sensor = _process(n=2)
    assert torch.equal(depth_image(env, SceneEntityCfg("cam"), perceived=False), clean)
    assert not torch.equal(depth_image(env, SceneEntityCfg("cam")), clean)


def test_the_contract_refuses_a_second_disparity_noise_and_the_noise_without_the_mask():
    from strafer_lab.tasks.navigation import sim_real_cfg as src

    contract = copy.deepcopy(src.ROBUST_TRAINING_CONTRACT)
    d = contract.sensors.depth_camera
    params = src.get_d555_sensor_params(contract)
    assert set(params["noise"]) <= {f.name for f in dataclasses.fields(D555NoiseCfg)}
    assert src.get_depth_noise(contract).disparity_noise_px == 0.0
    d.disparity_noise_px = 0.08
    with pytest.raises(ValueError, match="replaces the 80x45 disparity noise"):
        src.get_depth_noise(contract)
    d.stereo_mask_enable = False
    with pytest.raises(ValueError, match="enable the mask"):
        src.get_d555_sensor_params(contract)


def test_on_at_the_centres_on_the_realistic_tier_and_with_the_spread_on_the_robust_one():
    from strafer_lab.tasks.navigation import composed_env_cfg as composed

    real = composed.StraferNavCfg_RLDepthSubgoal_Real().events.randomize_d555_sensor.params["noise"]
    assert real["amp_t_range"] == real["amp_s_range"] == (1.0, 1.0) and real["clean_fraction"] == 0.0
    assert real["s_static_probability"] == 1.0 and real["t_geometry_scale_range"] == (1.0, 1.0)
    robust = composed.StraferNavCfg_RLDepthSubgoal_Robust().events.randomize_d555_sensor.params["noise"]
    assert robust["amp_t_range"] == robust["amp_s_range"] == (0.5, 2.0) and robust["clean_fraction"] == 0.1
    assert robust["s_static_probability"] == 0.5 and robust["s_tau_range_s"] == (1.0, 10.0)
    assert robust["t_geometry_scale_range"] == (0.65, 1.3)
    for name in ("StraferNavCfg_RLDepthSubgoal_Real", "StraferNavCfg_RLDepthSubgoal_Robust"):
        cfg = getattr(composed, name)()
        noise = cfg.observations.policy.depth_image.noise
        # no 80x45 disparity noise
        assert noise.disparity_noise_px == 0.0 and noise.disparity_noise_px_range is None, name
        assert cfg.observations.critic.depth_image.params["perceived"] is False, name
    assert getattr(composed.StraferNavCfg_Depth_Ideal().events, "randomize_d555_sensor", None) is None
