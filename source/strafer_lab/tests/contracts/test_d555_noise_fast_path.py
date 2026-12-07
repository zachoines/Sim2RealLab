# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The D555 noise step's fast forms equal the plain ones bit for bit, and with the geometry terms off the step is the
step without them.

Three forms are fast:
- the rim's edge scans carry each edge's index and side in one key, and its shadow count in a running minimum;
- the filter taps are cached;
- the envs whose S decays are indexed at a reset, not each step.

The plain forms live here: the step as it was before the fast forms, with the rim's nearest edges found by index and
gathered, as the rim's law was first written, and uncached taps. So an edit at any of the step's call sites shows
too. Each case runs both in one process on the same seeded frames, each with its stereo occlusion shadow. The compared
outputs are the depth as int32 bits, the invalid mask, the held fields and the generator's state, at both training
tiers' noise cfgs and at two with a held hole field (``hole_rho`` 0.3), one of them with a decaying S on the
realistic tier. The frames carry pixels with no return, pixels at the far clamp and a moving depth edge with its
shadow. Resets of a few envs at a time come mid-episode, each env three times or more.

A deliberate change to ``D555NoiseProcess.step`` is mirrored in ``_PlainProcess.step``, which otherwise holds the step
as it was before the fast forms.

``_WithoutGeometry`` holds the reset and the step without the geometry terms: T's amplitude by range, the ray's angle
and the slant, the fields' shape by the vertical gradient and the per-env exponent on T's geometry factor. It keeps the
rest of the module's model as it is: T's exponential-box field and its incidence law, S's floor field, and the
short-scale invalid field with the rim. At ``GEOMETRY_OFF`` the process equals it bit for bit, so the geometry terms
add to the reset and the step and change nothing else in them.

No Kit / GPU. A CUDA device, when present, runs each case as well; without one those cases report as skipped.
Run with the pure-Python lab tests.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch

from strafer_lab.tasks.navigation import sim_real_cfg as src
from strafer_lab.tasks.navigation.mdp import d555_noise
from strafer_lab.tasks.navigation.mdp.d555_noise import D555NoiseCfg, D555NoiseProcess, side_rim, surface_geometry
from strafer_lab.tasks.navigation.mdp.d555_sensor import D555SensorCfg, stereo_masks
from strafer_shared.constants import POLICY_PERIOD_S

SHAPE = (48, 64)
N_ENVS = 8
STEPS = 30
# A few envs at a time, mid-episode, each env three times or more. That no reset moves an env into or out of decay
# has the chance (p^(k+1) + (1 - p)^(k+1)) multiplied over the envs, p the share held and k the env's resets: 1.9e-7
# at p 0.4 and 3.0e-8 at 0.5, 2.5e-7 over the three cases that decay.
RESETS = {4: [0, 2, 4, 6], 7: [1, 3], 10: [4, 5, 7], 14: [0], 17: [0, 1, 4, 7], 21: [2, 5, 6], 24: [1, 2, 3, 6, 7],
          27: [0, 3, 5]}
MAX_DEPTH = 6.0
SENSOR = D555SensorCfg()
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                                 reason="no CUDA device"))]


def _plain_nearest(d: torch.Tensor, jump_px: float):
    """Along the rows of ``(N, H, W)`` disparity: the distance to the nearest edge after each pixel and its index, and
    the same before it; -1 for the index where there is none."""
    n, h, w = d.shape
    big = 10 ** 6
    edge = (d[..., 1:] - d[..., :-1]).abs() > jump_px
    idx = torch.arange(w - 1, device=d.device).expand(n, h, w - 1)
    after = torch.flip(torch.cummin(torch.flip(torch.where(edge, idx, big), [2]), dim=2).values, [2])
    j_after = torch.full((n, h, w), -1, dtype=torch.long, device=d.device)
    j_after[..., :w - 1] = torch.where(after < big, after, -1)
    before = torch.cummax(torch.where(edge, idx, -1), dim=2).values
    j_before = torch.full((n, h, w), -1, dtype=torch.long, device=d.device)
    j_before[..., 1:] = before
    u = torch.arange(w, device=d.device)
    return (torch.where(j_after >= 0, j_after - u, big), j_after,
            torch.where(j_before >= 0, u - j_before - 1, big), j_before)


def _plain_side_rim(d: torch.Tensor, shadow: torch.Tensor, cfg: D555NoiseCfg) -> torch.Tensor:
    """The rim by side, with the nearest edges' sides and shadow counts gathered at their indices."""
    reach, w = cfg.hole_rim_reach_px, d.shape[2]

    def law(side, dist, inside):
        share, length = side
        dist = dist.to(d.dtype)
        return torch.where(inside & (dist <= reach), share * torch.exp(-dist.clamp(min=0.0) / length), 0.0)

    d_after, j_after, d_before, j_before = _plain_nearest(d, cfg.hole_edge_jump_px)
    ja, jb = j_after.clamp(0, w - 2), j_before.clamp(0, w - 2)
    near_right = d.gather(2, ja) > d.gather(2, ja + 1)
    near_left = d.gather(2, jb + 1) > d.gather(2, jb)
    out = law(cfg.hole_rim_near_right, d_after, (j_after >= 0) & near_right)
    out = torch.maximum(out, law(cfg.hole_rim_near_left, d_before, (j_before >= 0) & near_left))
    out = torch.maximum(out, law(cfg.hole_rim_far_right, d_before, (j_before >= 0) & ~near_left))
    count = torch.cumsum(shadow.long(), dim=2)
    beyond = d_after - (count.gather(2, ja) - count)
    out = torch.maximum(out, law(cfg.hole_rim_far_left, beyond,
                                 (j_after >= 0) & ~near_right & ~shadow & (beyond >= 0)))
    d_down, j_down, d_up, j_up = (x.transpose(1, 2) for x in _plain_nearest(d.transpose(1, 2), cfg.hole_edge_jump_px))
    cols = torch.minimum(torch.where(j_down >= 0, d_down, 10 ** 6), torch.where(j_up >= 0, d_up, 10 ** 6))
    return torch.maximum(out, law(cfg.hole_rim_cols, cols, torch.ones_like(shadow)))


class _PlainProcess(D555NoiseProcess):
    """The step as it was before the fast forms: the decaying envs indexed each step, the hole field's AR(1) inline,
    the rim's edges gathered."""

    def step(self, depth: torch.Tensor, fb: torch.Tensor, max_depth: float,
             occluded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        n = self.num_envs
        # no return (non-finite, not positive) reads the far clamp, which takes no noise
        depth = torch.where(torch.isfinite(depth) & (depth > 0), depth, max_depth)
        disparity, cos_phi, grad, grad_v = surface_geometry(depth, fb, c)
        cos_c = cos_phi.clamp(c.cos_min, 1.0)
        grad_c = grad.clamp(0.0, c.grad_max)
        phase = 2.0 * math.pi * (disparity - torch.floor(disparity))
        amp_t, amp_s = self.amp_t.reshape(-1, 1, 1), self.amp_s.reshape(-1, 1, 1)

        # T, fresh each step; its amplitude and its shape follow the geometry
        slope = grad_v.abs()  # the vertical disparity gradient: about B / h on a floor, 0 on a facing surface
        gain = cos_c ** (-c.t_angle_exponent)
        if c.t_range_exponent != 0:
            gain *= depth ** c.t_range_exponent
        if self._t_offaxis is not None:
            gain *= self._t_offaxis
        if c.t_slant_gain != 0:
            gain.addcmul_(gain, slope.clamp(max=c.grad_max), value=c.t_slant_gain)  # gain · (1 + k_T · |G_v|)
        if self._t_geometry_scaled:
            gain.pow_(self.t_geometry_scale.reshape(-1, 1, 1))
        sigma_t = amp_t * c.t_sigma0_px * gain * (1.0 + c.t_phase_ripple * torch.cos(phase))
        del gain
        floor_w = None  # 1 on a floor, 0 on a surface with no vertical disparity gradient
        if c.t_facing_box_y_px > 1 or self.s_facing is not None:
            floor_w = (slope / c.shape_grad_px).clamp(max=1.0)
        del slope
        t_unit = self._t_field(n, floor_w)

        # S, held; a decaying env's S moves on by its AR(1)
        decaying = (self.s_rho < 1.0).nonzero().flatten()
        if len(decaying):
            rho = self.s_rho[decaying].reshape(-1, 1, 1)
            fresh = self._exp_field(len(decaying), c.s_length_x_px, c.s_length_y_px)
            self.s_unit[decaying] = rho * self.s_unit[decaying] + torch.sqrt(1 - rho * rho) * fresh
            if self.s_facing is not None:
                fresh = self._t_field(len(decaying), None)
                self.s_facing[decaying] = rho * self.s_facing[decaying] + torch.sqrt(1 - rho * rho) * fresh
        sigma_s = amp_s * torch.clamp(c.s_sigma0_px + c.s_slope_gain * grad_c, max=c.s_sigma_max_px)
        s_unit = self.s_unit
        if self.s_facing is not None:
            s_unit = torch.sqrt(floor_w) * s_unit + torch.sqrt(1.0 - floor_w) * self.s_facing
        static = sigma_s * s_unit + amp_s * c.s_phase_bias_px * torch.sin(phase)
        del floor_w, s_unit

        noisy = self._quantise(disparity + static + sigma_t * t_unit).clamp(min=1.0 / self._steps)
        z = fb.reshape(-1, 1, 1) / noisy
        if c.round_to_mm:
            z = torch.round(z * 1000.0) / 1000.0
        z = torch.where(depth >= max_depth, depth, z)  # at or beyond the far clamp the frame reads the clamp

        # invalid pixels: the floor's flicker and the rim, from one short-scale field around its held share
        floor = (grad_v / c.hole_floor_grad_px).clamp(0.0, 1.0)
        jump = torch.diff(disparity, dim=1).abs() > c.hole_edge_jump_px
        floor[:, 1:][jump], floor[:, :-1][jump] = 0.0, 0.0
        share = c.hole_p_base + (c.hole_p_floor - c.hole_p_base) * floor + _plain_side_rim(disparity, occluded, c)
        threshold = torch.where(share > 1e-6, torch.special.ndtri(1.0 - share.clamp(1e-6, 1 - 1e-6)), float("inf"))
        r = c.hole_rho
        field = self._hole_short(n)
        if r != 0:
            self.hole_short = field = r * self.hole_short + math.sqrt(1 - r * r) * field
        if c.hole_m_static > 0:
            field = math.sqrt(1 - c.hole_m_static) * field + math.sqrt(c.hole_m_static) * self.hole_static
        return z, field > threshold


GEOMETRY_OFF = dict(t_range_exponent=0.0, t_offaxis_exponent=0.0, t_slant_gain=0.0, t_box_x_px=(0, 0),
                    t_facing_box_y_px=0, s_facing_like_t=False, t_geometry_scale_range=(1.0, 1.0))
"""The values at which the geometry terms do nothing."""


class _WithoutGeometry(D555NoiseProcess):
    """The reset and the step without the geometry terms."""

    def reset(self, env_ids=None) -> None:
        c = self.cfg
        ids = (torch.arange(self.num_envs, device=self.device) if env_ids is None
               else torch.as_tensor(env_ids, dtype=torch.long, device=self.device))
        n = len(ids)
        if n == 0:
            return

        def log_uniform(band):
            lo, hi = (float(x) for x in band)
            if lo == hi:
                return torch.full((n,), lo, device=self.device)
            return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * self._rand(n))

        amp_t, amp_s = log_uniform(c.amp_t_range), log_uniform(c.amp_s_range)
        if c.clean_fraction > 0:
            clean = self._rand(n) < c.clean_fraction
            amp_t, amp_s = amp_t.masked_fill(clean, 0.0), amp_s.masked_fill(clean, 0.0)
        self.amp_t[ids], self.amp_s[ids] = amp_t, amp_s
        if c.s_static_probability < 1.0:
            lo, hi = c.s_tau_range_s
            tau = lo + (hi - lo) * self._rand(n)
            decaying = self._rand(n) >= c.s_static_probability
            self.s_rho[ids] = torch.where(decaying, torch.exp(-self.step_dt / tau), torch.ones_like(tau))
            self._decaying = (self.s_rho < 1.0).nonzero().flatten()
        self.s_unit[ids] = self._exp_field(n, c.s_length_x_px, c.s_length_y_px)
        if self.hole_short is not None:
            self.hole_short[ids] = self._hole_short(n)
        if c.hole_m_static > 0:
            self.hole_static[ids] = self._hole_short(n)

    def step(self, depth: torch.Tensor, fb: torch.Tensor, max_depth: float,
             occluded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        n = self.num_envs
        depth = torch.where(torch.isfinite(depth) & (depth > 0), depth, max_depth)
        disparity, cos_phi, grad, grad_v = surface_geometry(depth, fb, c)
        cos_c = cos_phi.clamp(c.cos_min, 1.0)
        grad_c = grad.clamp(0.0, c.grad_max)
        phase = 2.0 * math.pi * (disparity - torch.floor(disparity))
        amp_t, amp_s = self.amp_t.reshape(-1, 1, 1), self.amp_s.reshape(-1, 1, 1)

        sigma_t = amp_t * c.t_sigma0_px * cos_c ** (-c.t_angle_exponent) * (1.0 + c.t_phase_ripple * torch.cos(phase))
        t_unit = self._expbox_field(n)

        decaying = self._decaying
        if len(decaying):
            rho = self.s_rho[decaying].reshape(-1, 1, 1)
            fresh = self._exp_field(len(decaying), c.s_length_x_px, c.s_length_y_px)
            self.s_unit[decaying] = d555_noise._ar1(self.s_unit[decaying], fresh, rho)
        sigma_s = amp_s * torch.clamp(c.s_sigma0_px + c.s_slope_gain * grad_c, max=c.s_sigma_max_px)
        static = sigma_s * self.s_unit + amp_s * c.s_phase_bias_px * torch.sin(phase)

        noisy = self._quantise(disparity + static + sigma_t * t_unit).clamp(min=1.0 / self._steps)
        z = fb.reshape(-1, 1, 1) / noisy
        if c.round_to_mm:
            z = torch.round(z * 1000.0) / 1000.0
        z = torch.where(depth >= max_depth, depth, z)

        floor = (grad_v / c.hole_floor_grad_px).clamp(0.0, 1.0)
        jump = torch.diff(disparity, dim=1).abs() > c.hole_edge_jump_px
        floor[:, 1:][jump], floor[:, :-1][jump] = 0.0, 0.0
        share = c.hole_p_base + (c.hole_p_floor - c.hole_p_base) * floor + side_rim(disparity, occluded, c)
        threshold = torch.where(share > 1e-6, torch.special.ndtri(1.0 - share.clamp(1e-6, 1 - 1e-6)), float("inf"))
        field = self._hole_short(n)
        if self.hole_short is not None:
            self.hole_short = field = d555_noise._ar1(self.hole_short, field, c.hole_rho)
        if c.hole_m_static > 0:
            field = math.sqrt(1 - c.hole_m_static) * field + math.sqrt(c.hole_m_static) * self.hole_static
        return z, field > threshold


def _plain(monkeypatch):
    monkeypatch.setattr(d555_noise, "_exp_kernel", d555_noise._exp_kernel.__wrapped__)
    monkeypatch.setattr(d555_noise, "_gauss_kernel", d555_noise._gauss_kernel.__wrapped__)


def _frames(device):
    """Per step: a floor running into a wall, a box whose edge moves, pixels with no return and pixels at the clamp."""
    gen = torch.Generator().manual_seed(11)
    h, w = SHAPE
    rows = torch.arange(h, dtype=torch.float32)[:, None].expand(h, w)
    out = []
    for k in range(STEPS):
        depth = torch.minimum(torch.full((h, w), 4.5), 0.279 * 60.0 / (rows - 20.0).clamp(min=0.5))
        depth = depth.repeat(N_ENVS, 1, 1)
        x0 = 10 + k % 20
        depth[:, 8:30, x0:x0 + 14] = 1.3  # a box: a depth edge that moves each step
        depth[:, :4, 40:] = MAX_DEPTH + 0.5  # beyond the far clamp
        depth[:, 4:6, 40:] = MAX_DEPTH  # at the far clamp
        bad = torch.rand(N_ENVS, h, w, generator=gen) < 0.01
        kinds = torch.randint(0, 3, (N_ENVS, h, w), generator=gen)
        depth = torch.where(bad & (kinds == 0), 0.0, depth)
        depth = torch.where(bad & (kinds == 1), float("nan"), depth)
        depth = torch.where(bad & (kinds == 2), float("inf"), depth)
        out.append(depth.to(device))
    fb = (30.545 * (0.98 + 0.08 * torch.rand(N_ENVS, generator=gen))).to(device)
    return out, fb


def _run(cls, cfg, device):
    frames, fb = _frames(device)
    p = cls(N_ENVS, device, cfg, step_dt=POLICY_PERIOD_S, seed=5, shape=SHAPE)
    p.reset(None)
    outs, decaying_sets = [], [p._decaying.tolist()]
    for k, depth in enumerate(frames):
        if k in RESETS:
            p.reset(torch.tensor(RESETS[k], device=device))
            decaying_sets.append((p.s_rho < 1.0).nonzero().flatten().tolist())
        _, occluded = stereo_masks(depth, fb, SENSOR)
        z, blobs = p.step(depth, fb, MAX_DEPTH, occluded)
        outs.append((z.view(torch.int32).clone(), blobs.clone()))
    return p, outs, decaying_sets


def _tier_noise(contract, **overrides):
    return D555NoiseCfg(**{**src.get_d555_sensor_params(contract)["noise"], **overrides})


CFGS = {
    "realistic": lambda: _tier_noise(src.REAL_ROBOT_CONTRACT),
    "robust": lambda: _tier_noise(src.ROBUST_TRAINING_CONTRACT),
    "robust, held holes": lambda: _tier_noise(src.ROBUST_TRAINING_CONTRACT, hole_rho=0.3),
    "realistic, held holes, decaying S": lambda: _tier_noise(
        src.REAL_ROBOT_CONTRACT, hole_rho=0.3, s_static_probability=0.4),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", sorted(CFGS))
def test_the_fast_step_equals_the_plain_step_bit_for_bit(variant, device, monkeypatch):
    cfg = CFGS[variant]()
    if variant in ("realistic", "robust"):
        assert cfg.hole_rho == 0  # the tiers draw the hole field fresh each step and hold none of it

    fast, fast_outs, fast_sets = _run(D555NoiseProcess, cfg, device)
    taps = (d555_noise._exp_kernel.cache_info().currsize, d555_noise._gauss_kernel.cache_info().currsize)

    with monkeypatch.context() as m:
        _plain(m)
        plain, plain_outs, plain_sets = _run(_PlainProcess, cfg, device)

    for k, ((zf, bf), (zp, bp)) in enumerate(zip(fast_outs, plain_outs)):
        assert torch.equal(zf, zp), f"step {k}: the depth differs in its bits"
        assert torch.equal(bf, bp), f"step {k}: the invalid mask differs"
    for name in ("s_unit", "s_facing", "s_rho", "hole_short", "hole_static", "amp_t", "amp_s", "t_geometry_scale"):
        a, b = getattr(fast, name), getattr(plain, name)
        assert (a is None and b is None) or torch.equal(a, b), name
    assert (fast.hole_short is None) == (cfg.hole_rho == 0)  # no held hole field without its memory
    assert torch.equal(fast._g.get_state(), plain._g.get_state())
    assert fast_sets == plain_sets
    # a cache entry is keyed only by cfg values, so the steps and resets above add none
    _run(D555NoiseProcess, cfg, device)
    assert (d555_noise._exp_kernel.cache_info().currsize, d555_noise._gauss_kernel.cache_info().currsize) == taps

    # what the case exercised
    z0 = fast_outs[0][0].view(torch.float32)
    assert bool(torch.isfinite(z0).all())
    assert bool((z0 == MAX_DEPTH).any()), "no pixel at the far clamp"
    assert any(bool(b.any()) for _, b in fast_outs), "no invalid pixel"
    if cfg.s_static_probability < 1.0:
        # a false failure under 1e-6: see RESETS
        assert any(fast_sets) and len({tuple(s) for s in fast_sets}) > 1, "the resets moved no env into or out of decay"
    if variant.startswith("robust"):
        assert len(fast.t_geometry_scale.unique()) > 1  # the per-env exponent


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", sorted(CFGS))
def test_with_the_geometry_terms_off_the_step_is_the_step_without_them(variant, device):
    cfg = dataclasses.replace(CFGS[variant](), **GEOMETRY_OFF)
    new, new_outs, new_sets = _run(D555NoiseProcess, cfg, device)
    old, old_outs, old_sets = _run(_WithoutGeometry, cfg, device)
    for k, ((zn, bn), (zo, bo)) in enumerate(zip(new_outs, old_outs)):
        assert torch.equal(zn, zo), f"step {k}: the depth differs in its bits"
        assert torch.equal(bn, bo), f"step {k}: the invalid mask differs"
    for name in ("s_unit", "s_rho", "hole_short", "hole_static", "amp_t", "amp_s"):
        a, b = getattr(new, name), getattr(old, name)
        assert (a is None and b is None) or torch.equal(a, b), name
    assert torch.equal(new._g.get_state(), old._g.get_state()) and new_sets == old_sets
    # the comparison can fail: any one term on moves the depth
    for term in (dict(t_range_exponent=0.5), dict(t_box_x_px=(11, 11)), dict(s_facing_like_t=True)):
        _, on_outs, _ = _run(D555NoiseProcess, dataclasses.replace(cfg, **term), device)
        assert not all(torch.equal(a[0], b[0]) for a, b in zip(on_outs, old_outs)), term


@pytest.mark.parametrize("device", DEVICES)
def test_the_scanned_side_rim_equals_the_plain_one(device):
    cfg = D555NoiseCfg()
    gen = torch.Generator().manual_seed(3)
    cases = []
    for _ in range(6):  # walls with near boxes of random depth, size and place, a floor below some
        depth = torch.full((2, 60, 90), 2.0 + 3.0 * float(torch.rand(1, generator=gen)))
        for _ in range(4):
            u0, v0 = int(torch.randint(0, 80, (1,), generator=gen)), int(torch.randint(0, 50, (1,), generator=gen))
            w, h = int(torch.randint(2, 40, (1,), generator=gen)), int(torch.randint(2, 40, (1,), generator=gen))
            depth[:, v0:v0 + h, u0:u0 + w] = 0.4 + 2.0 * float(torch.rand(1, generator=gen))
        cases.append(depth)
    cases.append(0.3 + 5.0 * torch.rand(2, 40, 50, generator=gen))  # edges nearly everywhere
    cases.append(torch.full((1, 30, 40), 3.0))  # no edge
    shadow_pixels = 0
    for depth in cases:
        depth = depth.to(device)
        fb = torch.full((depth.shape[0],), SENSOR.fb_px_m, device=device)
        _, occluded = stereo_masks(depth, fb, SENSOR)
        shadow_pixels += int(occluded.sum())
        disparity = fb.reshape(-1, 1, 1) / depth
        fast, plain = side_rim(disparity, occluded, cfg), _plain_side_rim(disparity, occluded, cfg)
        assert fast.dtype == plain.dtype == disparity.dtype
        assert torch.equal(fast, plain)
    assert shadow_pixels > 0  # the background left of a near surface counts from a shadow
    assert float(side_rim(disparity, occluded, cfg).max()) == 0.0  # the last case: no edge, no rim
