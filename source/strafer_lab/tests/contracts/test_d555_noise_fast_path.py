# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The D555 noise step's fast forms equal the plain ones bit for bit.

Four forms are fast:
- the edge distance counts the dilations that cover a pixel, on half-precision masks;
- the filter taps are cached;
- the envs whose S decays are indexed at a reset, not each step;
- the hole fields' AR(1) returns the fresh field at ``hole_rho`` 0.

The plain forms live here, and each case runs both in one process on the same seeded frames. The compared outputs
are the depth as int32 bits, the invalid mask, the held fields and the generator's state, at both training tiers'
noise cfgs. The frames carry pixels with no return, pixels at the far clamp and a moving depth edge. Resets of a few
envs come mid-episode.

No Kit / GPU (a CUDA device, when present, runs the case as well). Run with the pure-Python lab tests.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from strafer_lab.tasks.navigation import sim_real_cfg as src
from strafer_lab.tasks.navigation.mdp import d555_noise
from strafer_lab.tasks.navigation.mdp.d555_noise import D555NoiseCfg, D555NoiseProcess, edge_distance
from strafer_shared.constants import POLICY_PERIOD_S

SHAPE = (48, 64)  # the coarse grid (4 px) divides it
N_ENVS = 8
STEPS = 30
RESETS = {7: [1, 3], 14: [0], 21: [2, 5, 6]}  # a few envs, mid-episode
MAX_DEPTH = 6.0
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _plain_edge_distance(disparity: torch.Tensor, jump_px: float) -> torch.Tensor:
    edge = torch.zeros_like(disparity, dtype=torch.bool)
    jh = (disparity[..., :, 1:] - disparity[..., :, :-1]).abs() > jump_px
    jv = (disparity[..., 1:, :] - disparity[..., :-1, :]).abs() > jump_px
    edge[..., :, 1:] |= jh
    edge[..., :, :-1] |= jh
    edge[..., 1:, :] |= jv
    edge[..., :-1, :] |= jv
    reach = d555_noise._RIM_REACH_PX
    dist = torch.where(edge, 0.0, float(reach + 1)).to(disparity.dtype)
    grown = edge[:, None].to(disparity.dtype)
    for k in range(1, reach + 1):
        grown = F.max_pool2d(grown, 3, stride=1, padding=1)
        dist = torch.where((grown[:, 0] > 0) & (dist > k), float(k), dist)
    return dist


def _plain_ar1(prev: torch.Tensor, fresh: torch.Tensor, rho: float) -> torch.Tensor:
    return rho * prev + math.sqrt(1 - rho * rho) * fresh


class _PlainProcess(D555NoiseProcess):
    """Takes the decaying envs' index each step, as the plain form did."""

    def step(self, depth, fb, max_depth):
        self._decaying = (self.s_rho < 1.0).nonzero().flatten()
        return super().step(depth, fb, max_depth)


def _plain(monkeypatch):
    monkeypatch.setattr(d555_noise, "edge_distance", _plain_edge_distance)
    monkeypatch.setattr(d555_noise, "_ar1", _plain_ar1)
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


TIERS = {
    "realistic": src.REAL_ROBOT_CONTRACT,
    "robust": src.ROBUST_TRAINING_CONTRACT,
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tier", sorted(TIERS))
def test_the_fast_step_equals_the_plain_step_bit_for_bit(tier, device, monkeypatch):
    cfg = D555NoiseCfg(**src.get_d555_sensor_params(TIERS[tier])["noise"])
    assert cfg.hole_rho == 0  # the AR(1)'s fast form is the one the tiers run

    fast, fast_outs, fast_sets = _run(D555NoiseProcess, cfg, device)
    taps = (d555_noise._exp_kernel.cache_info().currsize, d555_noise._gauss_kernel.cache_info().currsize)

    with monkeypatch.context() as m:
        _plain(m)
        plain, plain_outs, plain_sets = _run(_PlainProcess, cfg, device)

    for k, ((zf, bf), (zp, bp)) in enumerate(zip(fast_outs, plain_outs)):
        assert torch.equal(zf, zp), f"step {k}: the depth differs in its bits"
        assert torch.equal(bf, bp), f"step {k}: the invalid mask differs"
    for name in ("s_unit", "s_rho", "hole_long", "hole_short", "hole_static", "graze", "patch", "amp_t", "amp_s"):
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
    if tier == "robust":
        assert any(fast_sets) and len({tuple(s) for s in fast_sets}) > 1, "the resets moved no env into or out of decay"


@pytest.mark.parametrize("device", DEVICES)
def test_the_counted_edge_distance_equals_the_grown_one(device):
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
        fast, plain = edge_distance(d, 2.0), _plain_edge_distance(d, 2.0)
        assert fast.dtype == plain.dtype == d.dtype
        assert torch.equal(fast, plain)
    assert int(edge_distance(step.to(device), 2.0).max()) == d555_noise._RIM_REACH_PX + 1
