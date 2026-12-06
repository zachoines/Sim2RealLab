# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The D555 noise step's fast forms equal the plain ones bit for bit, and with the geometry terms off the step is the
step without them.

Four forms are fast:
- the edge distance counts the dilations that cover a pixel, on half-precision masks;
- the filter taps are cached;
- the envs whose S decays are indexed at a reset, not each step;
- the hole fields' AR(1) returns the fresh field at ``hole_rho`` 0.

The plain forms live here: the step as it was before the fast forms, verbatim but for its edge distance's name, with
the plain edge distance and uncached taps. So an edit at any of the step's call sites shows too. Each case runs both
in one process on the same seeded frames. The compared outputs are the depth as int32 bits, the invalid mask, the
held fields and the generator's state, at both training tiers' noise cfgs and at two with a held hole field
(``hole_rho`` 0.3): one on the realistic tier with grazing memory and a decaying S, the other on the robust tier with
the held blobs' decay on (``hole_static_decay``). The frames carry pixels with no return, pixels at the far clamp and
a moving depth edge. Resets of a few envs at a time come mid-episode, each env three times or more.

A deliberate change to ``D555NoiseProcess.step`` is mirrored in ``_PlainProcess.step``, which otherwise holds the step
as it was before the fast forms.

``_WithoutGeometry`` holds the reset and the step without the geometry terms: T's amplitude by range, the ray's
angle and the slant, the fields' shape by the vertical gradient, the per-env scales on both and the held blobs'
decay. At ``GEOMETRY_OFF`` the process equals it bit for bit, so those terms add to the reset and the step and
change nothing else in them.

No Kit / GPU. A CUDA device, when present, runs each case as well; without one those cases report as skipped.
Run with the pure-Python lab tests.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch
import torch.nn.functional as F

from strafer_lab.tasks.navigation import sim_real_cfg as src
from strafer_lab.tasks.navigation.mdp import d555_noise
from strafer_lab.tasks.navigation.mdp.d555_noise import D555NoiseCfg, D555NoiseProcess, edge_distance, surface_geometry
from strafer_shared.constants import POLICY_PERIOD_S

SHAPE = (48, 64)  # the coarse grid (4 px) divides it
N_ENVS = 8
STEPS = 30
# A few envs at a time, mid-episode, each env three times or more. That no reset moves an env into or out of decay
# has the chance (p^(k+1) + (1 - p)^(k+1)) multiplied over the envs, p the share held and k the env's resets: 1.9e-7
# at p 0.4 and 3.0e-8 at 0.5, 2.5e-7 over the three cases that decay.
RESETS = {4: [0, 2, 4, 6], 7: [1, 3], 10: [4, 5, 7], 14: [0], 17: [0, 1, 4, 7], 21: [2, 5, 6], 24: [1, 2, 3, 6, 7],
          27: [0, 3, 5]}
MAX_DEPTH = 6.0
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                                 reason="no CUDA device"))]


def _plain_edge_distance(disparity: torch.Tensor, jump_px: float, reach: int) -> torch.Tensor:
    edge = torch.zeros_like(disparity, dtype=torch.bool)
    jh = (disparity[..., :, 1:] - disparity[..., :, :-1]).abs() > jump_px
    jv = (disparity[..., 1:, :] - disparity[..., :-1, :]).abs() > jump_px
    edge[..., :, 1:] |= jh
    edge[..., :, :-1] |= jh
    edge[..., 1:, :] |= jv
    edge[..., :-1, :] |= jv
    dist = torch.where(edge, 0.0, float(reach + 1)).to(disparity.dtype)
    grown = edge[:, None].to(disparity.dtype)
    for k in range(1, reach + 1):
        grown = F.max_pool2d(grown, 3, stride=1, padding=1)
        dist = torch.where((grown[:, 0] > 0) & (dist > k), float(k), dist)
    return dist


class _PlainProcess(D555NoiseProcess):
    """The step as it was before the fast forms: the decaying envs indexed each step, the hole fields' AR(1) inline,
    the plain edge distance."""

    def step(self, depth: torch.Tensor, fb: torch.Tensor, max_depth: float) -> tuple[torch.Tensor, torch.Tensor]:
        """The noisy depth and the invalid blobs of one ``(N, H, W)`` clean frame; a pixel with no return reads
        ``max_depth``."""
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
            floor_w = (slope / (c.shape_grad_px * self.shape_scale.reshape(-1, 1, 1))).clamp(max=1.0)
        del slope
        t_unit = self._t_field(n, floor_w)
        if c.t_white_share > 0:
            t_unit = math.sqrt(1 - c.t_white_share) * t_unit + math.sqrt(c.t_white_share) * self._randn(n, *self.shape)
        if c.t_tail_alpha > 0:
            al = c.t_tail_alpha
            t_unit = t_unit * torch.exp(al * self._smooth_unit(n, c.t_tail_sigma_px) - al * al)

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

        # invalid blobs: flickering speckle, static grazing dropout, the patch field
        floor = (grad_v / c.hole_floor_grad_px).clamp(0.0, 1.0)
        base = c.hole_p_base + (c.hole_p_floor - c.hole_p_base) * floor
        if c.hole_rim_p0 > 0:
            e = _plain_edge_distance(disparity, c.hole_edge_jump_px, c.hole_rim_reach_px)
            base = base + torch.where(e <= c.hole_rim_reach_px,
                                      c.hole_rim_p0 * torch.exp(-e / c.hole_rim_length_px), 0.0)
        prob = (base + c.hole_p_ref * (c.hole_c_ref / cos_c) ** c.hole_k_graze).clamp(1e-6, c.hole_p_max)
        # the base share (the surface's, the rim's) flickers in full; the ceiling holds the grazing excess's part
        p_speckle = torch.minimum(base + c.hole_f_speckle * (prob - base), base.clamp(min=c.hole_p_speckle_max))
        p_static = (prob - p_speckle).clamp(0.0, 1.0)
        inf = torch.full_like(prob, float("inf"))
        thr_speckle = torch.where(p_speckle > 1e-6, torch.special.ndtri(1.0 - p_speckle.clamp(1e-6, 1 - 1e-6)), inf)
        thr_static = torch.where(p_static > 1e-6, torch.special.ndtri(1.0 - p_static.clamp(1e-6, 1 - 1e-6)), inf)
        r = c.hole_rho
        self.hole_long = r * self.hole_long + math.sqrt(1 - r * r) * self._hole_long(n)
        self.hole_short = r * self.hole_short + math.sqrt(1 - r * r) * self._hole_short(n)
        field = math.sqrt(1 - c.hole_m_short) * self.hole_long + math.sqrt(c.hole_m_short) * self.hole_short
        if c.hole_m_static > 0:
            if c.hole_static_decay and len(decaying):
                rho = self.s_rho[decaying].reshape(-1, 1, 1)
                fresh = self._hole_static(len(decaying))
                self.hole_static[decaying] = rho * self.hole_static[decaying] + torch.sqrt(1 - rho * rho) * fresh
            field = math.sqrt(1 - c.hole_m_static) * field + math.sqrt(c.hole_m_static) * self.hole_static
        if c.graze_rho < 1.0:
            g = c.graze_rho
            self.graze = g * self.graze + math.sqrt(1 - g * g) * self._smooth_unit(n, c.graze_sigma_px)
        blobs = (field > thr_speckle) | (self.graze > thr_static) | self.patch
        return z, blobs


GEOMETRY_OFF = dict(t_range_exponent=0.0, t_offaxis_exponent=0.0, t_slant_gain=0.0, t_box_x_px=(0, 0),
                    t_facing_box_y_px=0, s_facing_like_t=False, t_geometry_scale_range=(1.0, 1.0),
                    shape_grad_scale_range=(1.0, 1.0), hole_static_decay=False)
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
        self.hole_long[ids] = self._hole_long(n)
        self.hole_short[ids] = self._hole_short(n)
        if c.hole_m_static > 0:
            self.hole_static[ids] = (math.sqrt(1 - c.hole_m_short) * self._hole_long(n)
                                     + math.sqrt(c.hole_m_short) * self._hole_short(n))
        self.graze[ids] = self._smooth_unit(n, c.graze_sigma_px)
        lo, hi = c.patch_share_range
        if hi > 0:
            share = lo + (hi - lo) * self._rand(n)
            share = torch.where(self._rand(n) < c.patch_zero_probability, torch.zeros_like(share), share)
            field = self._smooth_unit(n, c.patch_sigma_px)
            ordered = field.flatten(1).sort(dim=1).values
            rank = ((1.0 - share) * (ordered.shape[1] - 1)).long().clamp(0, ordered.shape[1] - 1)
            cut = ordered.gather(1, rank[:, None])
            self.patch[ids] = (field > cut.reshape(-1, 1, 1)) & (share > 0).reshape(-1, 1, 1)

    def step(self, depth: torch.Tensor, fb: torch.Tensor, max_depth: float) -> tuple[torch.Tensor, torch.Tensor]:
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
        if c.t_white_share > 0:
            t_unit = math.sqrt(1 - c.t_white_share) * t_unit + math.sqrt(c.t_white_share) * self._randn(n, *self.shape)
        if c.t_tail_alpha > 0:
            al = c.t_tail_alpha
            t_unit = t_unit * torch.exp(al * self._smooth_unit(n, c.t_tail_sigma_px) - al * al)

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
        base = c.hole_p_base + (c.hole_p_floor - c.hole_p_base) * floor
        if c.hole_rim_p0 > 0:
            e = edge_distance(disparity, c.hole_edge_jump_px, c.hole_rim_reach_px)
            in_reach = e <= c.hole_rim_reach_px
            base = base + torch.where(in_reach, c.hole_rim_p0 * torch.exp(-e / c.hole_rim_length_px), 0.0)
        prob = (base + c.hole_p_ref * (c.hole_c_ref / cos_c) ** c.hole_k_graze).clamp(1e-6, c.hole_p_max)
        p_speckle = torch.minimum(base + c.hole_f_speckle * (prob - base), base.clamp(min=c.hole_p_speckle_max))
        p_static = (prob - p_speckle).clamp(0.0, 1.0)
        inf = torch.full_like(prob, float("inf"))
        thr_speckle = torch.where(p_speckle > 1e-6, torch.special.ndtri(1.0 - p_speckle.clamp(1e-6, 1 - 1e-6)), inf)
        thr_static = torch.where(p_static > 1e-6, torch.special.ndtri(1.0 - p_static.clamp(1e-6, 1 - 1e-6)), inf)
        r = c.hole_rho
        self.hole_long = d555_noise._ar1(self.hole_long, self._hole_long(n), r)
        self.hole_short = d555_noise._ar1(self.hole_short, self._hole_short(n), r)
        field = math.sqrt(1 - c.hole_m_short) * self.hole_long + math.sqrt(c.hole_m_short) * self.hole_short
        if c.hole_m_static > 0:
            field = math.sqrt(1 - c.hole_m_static) * field + math.sqrt(c.hole_m_static) * self.hole_static
        if c.graze_rho < 1.0:
            self.graze = d555_noise._ar1(self.graze, self._smooth_unit(n, c.graze_sigma_px), c.graze_rho)
        blobs = (field > thr_speckle) | (self.graze > thr_static) | self.patch
        return z, blobs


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
        z, blobs = p.step(depth, fb, MAX_DEPTH)
        outs.append((z.view(torch.int32).clone(), blobs.clone()))
    return p, outs, decaying_sets


def _tier_noise(contract, **overrides):
    return D555NoiseCfg(**{**src.get_d555_sensor_params(contract)["noise"], **overrides})


CFGS = {
    "realistic": lambda: _tier_noise(src.REAL_ROBOT_CONTRACT),
    "robust": lambda: _tier_noise(src.ROBUST_TRAINING_CONTRACT),
    "robust, held holes": lambda: _tier_noise(src.ROBUST_TRAINING_CONTRACT, hole_rho=0.3, hole_static_decay=True),
    "realistic, held holes and grazing, decaying S": lambda: _tier_noise(
        src.REAL_ROBOT_CONTRACT, hole_rho=0.3, graze_rho=0.9, s_static_probability=0.4),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", sorted(CFGS))
def test_the_fast_step_equals_the_plain_step_bit_for_bit(variant, device, monkeypatch):
    cfg = CFGS[variant]()
    if variant in ("realistic", "robust"):
        assert cfg.hole_rho == 0  # the AR(1)'s fast form is the one the tiers run

    fast, fast_outs, fast_sets = _run(D555NoiseProcess, cfg, device)
    taps = (d555_noise._exp_kernel.cache_info().currsize, d555_noise._gauss_kernel.cache_info().currsize)

    with monkeypatch.context() as m:
        _plain(m)
        plain, plain_outs, plain_sets = _run(_PlainProcess, cfg, device)

    for k, ((zf, bf), (zp, bp)) in enumerate(zip(fast_outs, plain_outs)):
        assert torch.equal(zf, zp), f"step {k}: the depth differs in its bits"
        assert torch.equal(bf, bp), f"step {k}: the invalid mask differs"
    for name in ("s_unit", "s_facing", "s_rho", "hole_long", "hole_short", "hole_static", "graze", "patch", "amp_t",
                 "amp_s", "t_geometry_scale", "shape_scale"):
        assert torch.equal(getattr(fast, name), getattr(plain, name)), name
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
        assert len(fast.t_geometry_scale.unique()) > 1 and len(fast.shape_scale.unique()) > 1  # the per-env scales
    if cfg.hole_static_decay:
        assert any(fast_sets)  # the held blobs decay through the indexed envs too


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", sorted(CFGS))
def test_with_the_geometry_terms_off_the_step_is_the_step_without_them(variant, device):
    cfg = dataclasses.replace(CFGS[variant](), t_white_share=0.14, **GEOMETRY_OFF)  # a white share, so its line runs
    new, new_outs, new_sets = _run(D555NoiseProcess, cfg, device)
    old, old_outs, old_sets = _run(_WithoutGeometry, cfg, device)
    for k, ((zn, bn), (zo, bo)) in enumerate(zip(new_outs, old_outs)):
        assert torch.equal(zn, zo), f"step {k}: the depth differs in its bits"
        assert torch.equal(bn, bo), f"step {k}: the invalid mask differs"
    for name in ("s_unit", "s_rho", "hole_long", "hole_short", "hole_static", "graze", "patch", "amp_t", "amp_s"):
        assert torch.equal(getattr(new, name), getattr(old, name)), name
    assert torch.equal(new._g.get_state(), old._g.get_state()) and new_sets == old_sets
    # the comparison can fail: any one term on moves the depth
    for term in (dict(t_range_exponent=0.5), dict(t_box_x_px=(11, 11)), dict(s_facing_like_t=True)):
        _, on_outs, _ = _run(D555NoiseProcess, dataclasses.replace(cfg, **term), device)
        assert not all(torch.equal(a[0], b[0]) for a, b in zip(on_outs, old_outs)), term


@pytest.mark.parametrize("device", DEVICES)
def test_the_counted_edge_distance_equals_the_grown_one(device):
    reach = D555NoiseCfg().hole_rim_reach_px
    gen = torch.Generator().manual_seed(3)
    frames = [
        torch.full((2, 20, 30), 10.0),  # no edge
        30.0 * torch.rand(2, 20, 30, generator=gen),  # edges nearly everywhere
        torch.where(torch.rand(3, 50, 70, generator=gen) < 0.002, 40.0, 10.0),  # a few isolated jumps
    ]
    step = torch.full((1, 40, 60), 10.0)
    step[:, :, 30:] = 20.0  # one straight edge, distances out past the reach
    frames.append(step)
    for disparity in frames:
        d = disparity.to(device)
        fast, plain = edge_distance(d, 2.0, reach), _plain_edge_distance(d, 2.0, reach)
        assert fast.dtype == plain.dtype == d.dtype
        assert torch.equal(fast, plain)
    assert int(edge_distance(step.to(device), 2.0, reach).max()) == reach + 1
