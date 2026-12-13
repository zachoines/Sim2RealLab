# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The D555's depth noise, in disparity pixels of the 640-wide stream, on the clean rendered frame.

The real sensor's depth error is not independent per pixel. Four terms make it up, each driven by the clean render's
geometry:

- **A temporal field T**, fresh at each step and white in time, but correlated in space: white noise summed over two
  boxes ``b_1`` and ``b_2`` along the rows and a box ``w_T`` tall down the columns. Its amplitude is
  ``σ_T = a_T · σ_T0 · g^s · (1 + r · cos 2π frac(d))``, with the geometry factor
  ``g = cos φ^(−γ) · z^β · (1 + tan²θ)^η · (1 + k_T · |G_v|)``: it grows with incidence, with range, off the optical
  axis and with the vertical disparity gradient.
- **A static field S**, drawn at each reset and held for the episode in the image (or, per env, an AR(1) with a time
  constant), exponential over ``L_Sx`` along the rows and ``L_Sy`` down the columns. Its amplitude is
  ``σ_S = a_S · min(σ_S0 + k · G, σ_Smax)``, plus a sub-pixel locking ripple ``a_S · b · sin 2π frac(d)``.
- **Their shape follows the surface.** The weight ``w = min(|G_v| / G_shape, 1)`` is 1 on a floor and 0 on a
  surface whose disparity does not change down the image. Where it is 0, T is summed again over a box ``w_F`` down
  the columns, and S is a held draw of that field; between, each takes a share of the variance that is linear in
  ``w``, at unit variance throughout.
- **The disparity lattice.** ``d + S + T`` goes to its nearest code ``n`` on the 1/N px lattice and reads
  ``⌊n / N⌋ + LUT[n mod N] / N``: each bin centred on its code and mapped through the measured sub-pixel occupancy,
  so some codes never occur and the rounding adds no bias. The depth ``f·B`` over it is rounded to the millimetre, as
  Z16 carries it.
- **Invalid pixels** on the share ``p = p_base + (p_floor − p_base) · clip(G_v / G_floor, 0, 1) + p_rim``: the floor's
  fine flicker (none on the two rows beside a depth edge down the column, which is no slope), and a rim at depth
  edges that differs by side, as the stereo match's edge failures do. From the nearest depth edge on each side,
  ``p_rim`` is the largest of ``a_nl · exp(−e / L_nl)`` on a near surface's left boundary, ``a_nr · exp(−e / L_nr)``
  on its right boundary, ``a_fr · exp(−e / L_fr)`` on the background right of it, ``a_fl · exp(−e_b / L_fl)`` on the
  background left of it beyond the stereo validity's occlusion shadow, and ``a_c · exp(−e_c / L_c)`` at an edge down
  the columns, each 0 beyond ``e_max``. A short-scale Gaussian field with an AR(1) memory per step and a share held
  for the episode is thresholded at the share. At the centres it is drawn fresh at every step around its held share:
  each pixel's rate is set per episode, and its draws have no memory.

Where, per pixel (``u`` along the row, ``v`` down the column), with the ``D555NoiseCfg`` field in brackets:

- ``z`` the clean depth, m; ``d = f·B / z`` its disparity, px, ``f·B`` the focal length (px) times the stereo
  baseline (m), per env; ``frac(d) = d − ⌊d⌋``, its sub-pixel phase; ``cos φ`` the cosine between the camera ray and
  the surface normal, from the back-projected depth [floored at ``cos_min``]; ``G = |∇d|`` the disparity gradient, px
  per px [capped at ``grad_max``]; ``G_v = ∂d/∂v`` its signed vertical part, positive where the disparity grows down
  the image, as on a floor; ``e`` the distance, px, along the row to the nearest depth edge on the law's side, a
  disparity jump between neighbours above [``hole_edge_jump_px``], the near surface its larger-disparity side;
  ``e_b`` the same distance less the occlusion shadow's pixels between, so counted from the shadow's end; ``e_c`` the
  distance down the column.
- T: ``a_T`` the env's scale, drawn at each reset [``amp_t_range``]; ``σ_T0`` the amplitude where ``g`` is 1: normal
  incidence, 1 m, on the optical axis, no vertical disparity gradient [``t_sigma0_px``]; ``γ`` the growth with
  incidence [``t_angle_exponent``]; ``β`` the growth with range, ``z`` in m [``t_range_exponent``]; ``θ`` the angle
  between the pixel's ray and the optical axis, ``η`` the growth with it [``t_offaxis_exponent``]; ``k_T`` the growth
  with ``|G_v|`` [``t_slant_gain``]; ``s`` the env's exponent on ``g``, drawn at each reset
  [``t_geometry_scale_range``]; ``r`` the swing with the sub-pixel phase [``t_phase_ripple``]; ``b_1``, ``b_2``
  [``t_box_x_px``]; ``w_T`` [``t_width_y_px``]; ``w_F`` [``t_facing_box_y_px``].
- The shape: ``G_shape`` the ``|G_v|``, px per row, at which a surface takes the floor's shapes in full
  [``shape_grad_px``].
- S: ``a_S`` the env's scale, drawn at each reset [``amp_s_range``]; ``σ_S0`` the amplitude where ``G`` is 0
  [``s_sigma0_px``]; ``k`` the growth, px per px/px of ``G`` [``s_slope_gain``]; ``σ_Smax`` the ceiling
  [``s_sigma_max_px``]; ``b`` the ripple's amplitude [``s_phase_bias_px``]; ``L_Sx``, ``L_Sy`` [``s_length_x_px``,
  ``s_length_y_px``].
- The lattice: ``N`` the codes per px [``lattice_steps_per_px``]; ``LUT`` [``lattice_lut``].
- The invalid pixels: ``p_base`` the share on a surface facing the camera, or a wall [``hole_p_base``]; ``p_floor``
  the floor's [``hole_p_floor``]; ``G_floor`` the ``G_v``, px per row, from which a surface takes ``p_floor`` in full
  [``hole_floor_grad_px``]; ``(a, L)`` each side's share at the edge and decay length, px [``hole_rim_near_left``,
  ``hole_rim_near_right``, ``hole_rim_far_right``, ``hole_rim_far_left``, ``hole_rim_cols``]; ``e_max`` the rim's
  reach, px [``hole_rim_reach_px``].

A pixel at or beyond the far clamp gets no noise. The invalid pixels are added to the stereo validity's mask, and every
draw comes from the process's own generator.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from strafer_shared.constants import D555_MEASURED_FX_PX, PERCEPTION_HEIGHT, PERCEPTION_WIDTH

LATTICE_OCCUPANCY_LUT = (1, 2, 2, 4, 5, 7, 8, 9, 9, 10, 11, 12, 13, 13, 14, 14,
                         16, 16, 17, 17, 18, 19, 20, 21, 23, 24, 26, 27, 29, 29, 30, 31)
"""Sub-pixel code (of 32) a disparity's 1/32 px bin maps to, the bin centred on its own code. Entry ``i`` is the inverse
CDF, at the quantile ``(i + ½) / 32``, of the share of each sub-pixel code one unit emitted on static scenes at
1.25-2.4 m, where each lattice point has a Z16 code of its own (two further poses give the same table but for one or
two entries, each one code off). So the five codes the unit never emits (0, 3, 6, 25, 28) never occur, and every
other code takes 0, 1 or 2 bins, within one bin of its share: seven take two, and 15 and 22 take none."""


@dataclass(frozen=True)
class D555NoiseCfg:
    """The noise's parameters: the model's centres, fitted to one unit, one glossy floor and static poses, and the
    per-env spread a tier draws around them."""

    focal_px: float = D555_MEASURED_FX_PX
    """Focal length of the 640-wide stream, in px (the back-projection for the normals)."""

    principal_point_px: tuple[float, float] = (PERCEPTION_WIDTH / 2.0, PERCEPTION_HEIGHT / 2.0)
    """The render's principal point (u, v), in px."""

    cos_min: float = 0.05
    """Floor on the incidence cosine."""

    grad_max: float = 1.0
    """Ceiling on the disparity gradient, px per px."""

    t_sigma0_px: float = 0.028
    """T's amplitude at normal incidence, at 1 m, on the optical axis, with no vertical disparity gradient, in px."""

    t_angle_exponent: float = 0.07
    """T's growth with incidence: σ_T ∝ cos φ^(−γ)."""

    t_range_exponent: float = 0.53
    """T's growth with range: σ_T ∝ z^β, ``z`` the depth in m (0: none)."""

    t_offaxis_exponent: float = 0.97
    """T's growth off the optical axis: σ_T ∝ (1 + tan²θ)^η, ``θ`` the angle between the pixel's ray and the axis
    (0: none)."""

    t_slant_gain: float = 2.7
    """T's growth with the vertical disparity gradient: σ_T ∝ 1 + k_T · |G_v|, per (px per row) of ``G_v``, capped at
    ``grad_max`` (0: none)."""

    t_phase_ripple: float = 0.40
    """T's relative swing with the disparity's sub-pixel phase."""

    t_length_x_px: float = 10.0
    """T's exponential correlation length along the rows, in px, where ``t_box_x_px`` is (0, 0)."""

    t_width_y_px: int = 7
    """T's box width down the columns on a floor, in px."""

    t_box_x_px: tuple[int, int] = (11, 11)
    """T's two box widths along the rows, in px: T is then white noise summed over one box and the other along each
    row and over ``t_width_y_px`` down the columns. (0, 0): the exponential of ``t_length_x_px``."""

    t_facing_box_y_px: int = 10
    """The second box down the columns, in px, that T's box sums are summed over on a surface with no vertical
    disparity gradient; its share falls to none as the gradient grows to ``shape_grad_px`` (0: none)."""

    shape_grad_px: float = 0.3
    """The vertical disparity gradient, in px per row, at which T and S take their floor shapes in full: under the
    floor's on the robot (B / h: 0.095 m over the camera's measured 0.279 m, 0.34) and the floor's in the render (the
    lens 0.298 m up, 0.32)."""

    s_sigma0_px: float = 0.022
    """S's amplitude on a surface with no disparity gradient, in px."""

    s_slope_gain: float = 0.58
    """S's growth with the disparity gradient, px per (px per px)."""

    s_sigma_max_px: float = 0.60
    """S's amplitude ceiling, in px."""

    s_length_x_px: float = 42.0
    """S's exponential correlation length along the rows, in px."""

    s_length_y_px: float = 4.25
    """S's exponential correlation length down the columns, in px."""

    s_phase_bias_px: float = 0.030
    """S's sub-pixel locking ripple, in px, beyond the part the occupancy LUT already locks: with it the floor's
    disparity error reads a ripple of 0.040 px by its sub-pixel phase, as the unit's floor did (0.039-0.040 px), fitted
    in-sample."""

    s_facing_like_t: bool = True
    """On a surface with no vertical disparity gradient S is a held draw of T's own field there, going over to the
    floor's field as the gradient grows to ``shape_grad_px``: round on a face, as the full-resolution frame shows it.
    The policy's 8 x 8 median does not resolve the difference."""

    lattice_steps_per_px: int = 32
    """Codes per disparity px: the unit's depths sit on a lattice of 1/32 px at an f·B 0.1 % under the nominal. A
    non-empty ``lattice_lut`` has one entry per code."""

    lattice_lut: tuple[int, ...] = LATTICE_OCCUPANCY_LUT
    """Sub-pixel code per fractional bin; an empty tuple rounds plainly to the lattice."""

    round_to_mm: bool = True
    """Round the depth to the millimetre, as Z16 does."""

    hole_p_base: float = 0.0
    """The invalid share off the floor: a surface facing the camera, a wall."""

    hole_p_floor: float = 0.0214
    """The invalid share on the floor, away from its edges."""

    hole_floor_grad_px: float = 0.17
    """The vertical disparity gradient, in px per row, from which a surface takes ``hole_p_floor`` in full; the share
    rises linearly from ``hole_p_base`` at 0. Half the floor's gradient on the robot (B / h: 0.095 m over the camera's
    measured 0.279 m), so a floor seen from up to twice that height takes it in full."""

    # Sides are named by where the pixel lies beside the near surface, not by where the edge lies from the pixel.
    # The rim, from the nearest depth edge on each side: each the share at the edge and its decay length, in px. Fitted
    # in-sample on the robot's still recordings at mount height, one room's doorway and box, where the real reads
    # 0.86-0.89 at a near surface's left boundary, 0.33-0.59 at its right, 0.61-0.77 on the background right of it
    # and 0.39-0.72 beyond the occlusion shadow on its left
    hole_rim_near_left: tuple[float, float] = (0.87, 2.7)
    """The rim on a near surface's left boundary, the side the right imager cannot see beside it."""

    hole_rim_near_right: tuple[float, float] = (0.45, 0.8)
    """The rim on a near surface's right boundary."""

    hole_rim_far_right: tuple[float, float] = (0.69, 1.8)
    """The rim on the background right of a near surface."""

    hole_rim_far_left: tuple[float, float] = (0.42, 2.3)
    """The rim on the background left of a near surface, counted from the end of the stereo validity's occlusion
    shadow: the real strip is wider than the geometric shadow, and this is its excess."""

    hole_rim_cols: tuple[float, float] = (0.80, 1.8)
    """The rim at a depth edge down the columns."""

    hole_rim_reach_px: int = 16
    """The rim's reach, in px: beyond it the rim adds nothing. The span the rim was fitted over; at the fitted decays
    the share there is under 3e-3."""

    hole_edge_jump_px: float = 2.0
    """The disparity jump between neighbouring pixels, in px, that makes a depth edge."""

    hole_sigma_short_px: float = 0.8
    """Speckle field: its Gaussian sigma, in px."""

    hole_aniso: float = 1.5
    """Speckle field: the blobs' horizontal over vertical extent."""

    hole_rho: float = 0.0
    """Speckle field: the per-step AR(1) memory."""

    hole_m_static: float = 0.876
    """Speckle field: the share held for the episode, the spread of the pixels' rates."""

    amp_t_range: tuple[float, float] = (1.0, 1.0)
    """Per-env scale on T, drawn log-uniformly at each reset."""

    amp_s_range: tuple[float, float] = (1.0, 1.0)
    """Per-env scale on S, drawn log-uniformly at each reset."""

    t_geometry_scale_range: tuple[float, float] = (1.0, 1.0)
    """Per-env exponent on T's geometry factor (incidence, range, off-axis, slant), drawn log-uniformly at each
    reset."""

    clean_fraction: float = 0.0
    """Share of envs drawn with T and S at zero."""

    s_static_probability: float = 1.0
    """Share of envs whose S is held in the image for the episode; the rest decay with a time constant."""

    s_tau_range_s: tuple[float, float] = (1.0, 10.0)
    """The time constant of a decaying S, in s, drawn uniformly per env."""

    def __post_init__(self):
        if self.lattice_lut and len(self.lattice_lut) != self.lattice_steps_per_px:
            raise ValueError("lattice_lut needs one entry per lattice code")
        if (self.t_box_x_px[0] > 0) != (self.t_box_x_px[1] > 0):
            raise ValueError("t_box_x_px needs both widths, or (0, 0)")
        if self.shape_grad_px <= 0:
            raise ValueError("shape_grad_px must be positive")


def surface_geometry(depth: torch.Tensor, fb: torch.Tensor, cfg: D555NoiseCfg):
    """Disparity, incidence cosine, disparity gradient and its signed vertical part (positive where the disparity grows
    down the image, as on a floor) of ``(N, H, W)`` clean depth; ``fb`` per env (``(N,)``)."""
    height, width = depth.shape[-2:]
    cx, cy = cfg.principal_point_px
    u = (torch.arange(width, dtype=depth.dtype, device=depth.device) - cx) / cfg.focal_px
    v = (torch.arange(height, dtype=depth.dtype, device=depth.device) - cy) / cfg.focal_px
    x = depth * u
    y = depth * v[:, None]
    dx_v, dx_u = torch.gradient(x, dim=(-2, -1))
    dy_v, dy_u = torch.gradient(y, dim=(-2, -1))
    dz_v, dz_u = torch.gradient(depth, dim=(-2, -1))
    nx = dy_u * dz_v - dz_u * dy_v
    ny = dz_u * dx_v - dx_u * dz_v
    nz = dx_u * dy_v - dy_u * dx_v
    norm = torch.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    ray = torch.sqrt(x * x + y * y + depth * depth)
    cos_phi = (nx * x + ny * y + nz * depth).abs() / (norm * ray)
    disparity = fb.reshape(-1, 1, 1) / depth.clamp(min=1e-3)
    gd_v, gd_u = torch.gradient(disparity, dim=(-2, -1))
    return disparity, cos_phi, torch.sqrt(gd_u * gd_u + gd_v * gd_v), gd_v


def _conv_rows(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Valid 1-D convolution of ``(N, H, W)`` along W with ``kernel``."""
    n, h, w = x.shape
    out = F.conv1d(x.reshape(n * h, 1, w), kernel.flip(0).reshape(1, 1, -1))
    return out.reshape(n, h, -1)


def _conv_cols(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Valid 1-D convolution of ``(N, H, W)`` along H with ``kernel``."""
    return _conv_rows(x.transpose(1, 2), kernel).transpose(1, 2)


@functools.lru_cache(maxsize=None)
def _exp_kernel(length: float, device, dtype) -> torch.Tensor:
    """Taps of a one-sided AR(1) of correlation length ``length`` (exponential correlation), unit output variance.

    Cached: every length is a cfg value, so the taps are built once per process."""
    r = math.exp(-1.0 / length)
    taps = torch.arange(int(math.ceil(5.0 * length)) + 1, device=device, dtype=dtype)
    return math.sqrt(1.0 - r * r) * r ** taps


@functools.lru_cache(maxsize=None)
def _gauss_kernel(sigma: float, device, dtype) -> torch.Tensor:
    """Normalised Gaussian taps out to 4 ``sigma``. Cached, as ``_exp_kernel``."""
    radius = int(4.0 * sigma + 0.5)
    taps = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (taps / sigma) ** 2)
    return k / k.sum()


_NO_JUMP = 1e6  # a distance beyond any frame


def _jump_scan(disparity: torch.Tensor, jump_px: float, dim: int):
    """Along ``dim`` of ``(N, H, W)`` disparity, with a depth edge a jump above ``jump_px`` between neighbours k and
    k + 1, per pixel:

    - the distance to the nearest edge after it (the pixel just before the edge reads 0), and whether its side of that
      edge is the nearer surface (the larger disparity);
    - the same for the nearest edge before it (the pixel just after the edge reads 0).

    With no edge on a side the distance reads ``_NO_JUMP``. The scans carry the edge's index and side in one key,
    2k + side, so a running minimum or maximum keeps the nearest edge's side with it."""
    n = disparity.shape[dim]
    lo, hi = disparity.narrow(dim, 0, n - 1), disparity.narrow(dim, 1, n - 1)
    edge = (hi - lo).abs() > jump_px
    shape = [1, 1, 1]
    shape[dim] = n
    pos = torch.arange(n, dtype=disparity.dtype, device=disparity.device).reshape(shape)
    k = pos.narrow(dim, 0, n - 1)
    after = torch.where(edge, 2.0 * k + (lo > hi), _NO_JUMP)
    after = torch.flip(torch.cummin(torch.flip(after, dims=[dim]), dim=dim).values, dims=[dim])
    after = torch.cat([after, torch.full_like(after.narrow(dim, 0, 1), _NO_JUMP)], dim=dim)
    before = torch.where(edge, 2.0 * k + (hi > lo), -1.0)
    before = torch.cummax(before, dim=dim).values
    before = torch.cat([torch.full_like(before.narrow(dim, 0, 1), -1.0), before], dim=dim)
    j_after, j_before = torch.floor(after / 2.0), torch.floor(before / 2.0)
    dist_after = torch.where(after < _NO_JUMP, j_after - pos, _NO_JUMP)
    dist_before = torch.where(before >= 0, pos - j_before - 1.0, _NO_JUMP)
    return dist_after, after - 2.0 * j_after > 0.5, dist_before, before - 2.0 * j_before > 0.5


def side_rim(disparity: torch.Tensor, occluded: torch.Tensor, cfg: D555NoiseCfg) -> torch.Tensor:
    """The rim's invalid share on ``(N, H, W)`` disparity: the largest of the laws (``D555NoiseCfg``'s ``hole_rim_*``)
    of a pixel's nearest depth edge on each side along the row and of its nearest down the column; ``occluded`` is the
    stereo validity's occlusion shadow, from whose end the background left of a near surface counts its distance."""
    reach = float(cfg.hole_rim_reach_px)

    def law(side, dist, where=None):
        share, length = side
        inside = dist <= reach if where is None else where & (dist <= reach)
        return torch.where(inside, share * torch.exp(-dist.clamp(min=0.0) / length), 0.0)

    d_right, near_right, d_left, near_left = _jump_scan(disparity, cfg.hole_edge_jump_px, 2)
    out = law(cfg.hole_rim_near_right, d_right, near_right)
    out = torch.maximum(out, law(cfg.hole_rim_near_left, d_left, near_left))
    out = torch.maximum(out, law(cfg.hole_rim_far_right, d_left, ~near_left))
    # the background left of a near surface: its distance less the shadow's pixels between, so counted from the
    # shadow's end. The shadow count is nondecreasing along the row, so the edge's own is the least to its right
    shadow = torch.cumsum(occluded.to(disparity.dtype), dim=2)
    at_edge = torch.where((disparity[..., 1:] - disparity[..., :-1]).abs() > cfg.hole_edge_jump_px,
                          shadow[..., :-1], _NO_JUMP)
    at_edge = torch.flip(torch.cummin(torch.flip(at_edge, dims=[2]), dim=2).values, dims=[2])
    at_edge = torch.cat([at_edge, torch.full_like(at_edge[..., :1], _NO_JUMP)], dim=2)
    beyond = d_right - (at_edge - shadow)
    out = torch.maximum(out, law(cfg.hole_rim_far_left, beyond,
                                 (d_right < _NO_JUMP) & ~near_right & ~occluded & (beyond >= 0)))
    del shadow, at_edge, beyond, d_right, near_right, d_left, near_left
    d_down, _, d_up, _ = _jump_scan(disparity, cfg.hole_edge_jump_px, 1)
    return torch.maximum(out, law(cfg.hole_rim_cols, torch.minimum(d_down, d_up)))


def _ar1(prev: torch.Tensor, fresh: torch.Tensor, rho: float | torch.Tensor) -> torch.Tensor:
    """One AR(1) step at unit variance: ``rho`` · prev + √(1 − rho²) · fresh. ``rho`` is a number, which at 0 gives
    ``fresh``, or a tensor that broadcasts over ``prev`` (one per env)."""
    if isinstance(rho, torch.Tensor):
        return rho * prev + torch.sqrt(1 - rho * rho) * fresh
    if rho == 0:
        return fresh
    return rho * prev + math.sqrt(1 - rho * rho) * fresh


def _box_sum(x: torch.Tensor, size: int, dim: int) -> torch.Tensor:
    """The sums of ``x`` over the ``size`` entries after each one along ``dim``, ``size`` entries shorter."""
    s = torch.cumsum(x, dim=dim)
    return s.narrow(dim, size, s.shape[dim] - size) - s.narrow(dim, 0, s.shape[dim] - size)


def _box_moments(second: int, first: int) -> tuple[float, float]:
    """Along one axis, for unit white noise summed over ``first`` taps and those sums summed over ``second``: the
    double sum's variance, and its covariance with the single sum at its centre."""
    def cov(k: int) -> int:
        return max(0, first - abs(k))

    var = sum((second - abs(k)) * cov(k) for k in range(-(second - 1), second))
    return float(var), float(sum(cov(i - (second - 1) // 2) for i in range(second)))


def _unit(x: torch.Tensor) -> torch.Tensor:
    sd = x.flatten(1).std(dim=1).clamp(min=1e-12)
    return x / sd.reshape(-1, 1, 1)


class D555NoiseProcess:
    """Per-env noise state: the per-env draws, S and the invalid field, all from the process's own generator."""

    def __init__(self, num_envs: int, device, cfg: D555NoiseCfg, step_dt: float, seed: int, shape=None):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device
        self.step_dt = float(step_dt)
        self.shape = tuple(shape or (PERCEPTION_HEIGHT, PERCEPTION_WIDTH))
        self._g = torch.Generator(device=device)
        self._g.manual_seed(int(seed))
        h, w = self.shape
        z = lambda: torch.zeros(num_envs, h, w, device=device)  # noqa: E731
        self.amp_t = torch.ones(num_envs, device=device)
        self.amp_s = torch.ones(num_envs, device=device)
        self.s_rho = torch.ones(num_envs, device=device)
        self._decaying = torch.zeros(0, dtype=torch.long, device=device)  # the envs whose S decays, set at a reset
        self.s_unit = z()
        self.s_facing = z() if cfg.s_facing_like_t else None
        self.hole_short = z() if cfg.hole_rho != 0 else None  # the field's memory; at 0 each step's draw is fresh
        self.hole_static = z()
        self._steps = float(cfg.lattice_steps_per_px)
        self._lut = (torch.tensor(cfg.lattice_lut, dtype=torch.float32, device=device) / self._steps
                     if cfg.lattice_lut else None)
        self.t_geometry_scale = torch.ones(num_envs, device=device)
        self._t_geometry_scaled = tuple(float(x) for x in cfg.t_geometry_scale_range) != (1.0, 1.0)
        self._t_offaxis = None  # (1 + tan²θ)^η of each pixel's ray
        if cfg.t_offaxis_exponent != 0:
            cx, cy = cfg.principal_point_px
            u = (torch.arange(w, dtype=torch.float32, device=device) - cx) / cfg.focal_px
            v = (torch.arange(h, dtype=torch.float32, device=device) - cy) / cfg.focal_px
            self._t_offaxis = (1.0 + u * u + (v * v)[:, None]) ** cfg.t_offaxis_exponent

    # --- unit fields -------------------------------------------------------------------------------------------------
    def _randn(self, *shape) -> torch.Tensor:
        return torch.randn(*shape, generator=self._g, device=self.device)

    def _rand(self, n: int) -> torch.Tensor:
        return torch.rand(n, generator=self._g, device=self.device)

    def _exp_field(self, n: int, length_x: float, length_y: float) -> torch.Tensor:
        h, w = self.shape
        kx = _exp_kernel(length_x, self.device, torch.float32)
        ky = _exp_kernel(length_y, self.device, torch.float32)
        noise = self._randn(n, h + len(ky) - 1, w + len(kx) - 1)
        return _conv_cols(_conv_rows(noise, kx), ky)

    def _expbox_field(self, n: int) -> torch.Tensor:
        h, w = self.shape
        c = self.cfg
        kx = _exp_kernel(c.t_length_x_px, self.device, torch.float32)
        wy = int(c.t_width_y_px)
        box = torch.full((wy,), 1.0 / math.sqrt(wy), device=self.device)
        noise = self._randn(n, h + wy - 1, w + len(kx) - 1)
        return _conv_cols(_conv_rows(noise, kx), box)

    def _box_field(self, n: int, floor_w: torch.Tensor | None) -> torch.Tensor:
        """T's unit field from box sums of white noise: the two boxes of ``t_box_x_px`` along each row and
        ``t_width_y_px`` down the columns on a floor (``floor_w`` 1), and that field summed again down the columns
        over ``t_facing_box_y_px`` on a surface with no vertical disparity gradient (``floor_w`` 0; None: that field
        everywhere). The part of the second sum that the first does not hold takes a share of the variance that falls
        linearly to 0 on a floor, so the variance is 1 at every weight."""
        h, w = self.shape
        c = self.cfg
        bx, sx = (int(v) for v in c.t_box_x_px)
        by, ay = int(c.t_width_y_px), int(c.t_facing_box_y_px)
        first = _box_sum(_box_sum(self._randn(n, h + by + ay, w + bx + sx), bx, 2), sx, 2)
        var_x = _box_moments(sx, bx)[0]
        first = _box_sum(first, by, 1)
        if ay <= 1:
            return first[:, :h] / math.sqrt(var_x * by)
        second = _box_sum(first, ay, 1)
        var_y, cov_y = _box_moments(ay, by)
        if floor_w is None:
            return second / math.sqrt(var_x * var_y)
        # per pixel, the floor field where floor_w is 1 and the facing field where it is 0: a tilted or curved surface
        # takes each pixel's own share by its |G_v|, at unit variance
        first = first[:, (ay + 1) // 2:(ay + 1) // 2 + h]
        rho = cov_y / math.sqrt(by * var_y)  # the two fields' correlation
        q = (1.0 - rho * rho) * (1.0 - floor_w)  # the share of the part only the second sum holds
        g2 = torch.sqrt(q / ((1.0 - rho * rho) * var_x * var_y))
        g1 = (torch.sqrt(1.0 - q) - rho * math.sqrt(var_x * var_y) * g2) / math.sqrt(var_x * by)
        return g1 * first + g2 * second

    def _t_field(self, n: int, floor_w: torch.Tensor | None) -> torch.Tensor:
        return self._box_field(n, floor_w) if self.cfg.t_box_x_px[0] > 0 else self._expbox_field(n)

    def _hole_short(self, n: int) -> torch.Tensor:
        c, (h, w) = self.cfg, self.shape
        if c.hole_sigma_short_px <= 0:
            return self._randn(n, h, w)
        a = math.sqrt(c.hole_aniso)
        ky = _gauss_kernel(c.hole_sigma_short_px / a, self.device, torch.float32)
        kx = _gauss_kernel(c.hole_sigma_short_px * a, self.device, torch.float32)
        noise = self._randn(n, h + len(ky) - 1, w + len(kx) - 1)
        return _unit(_conv_cols(_conv_rows(noise, kx), ky))

    # --- per-env state -----------------------------------------------------------------------------------------------
    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Redraw the reset envs' amplitudes, S's memory, S and the invalid field."""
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
        self.t_geometry_scale[ids] = log_uniform(c.t_geometry_scale_range)
        if c.s_static_probability < 1.0:
            lo, hi = c.s_tau_range_s
            tau = lo + (hi - lo) * self._rand(n)
            decaying = self._rand(n) >= c.s_static_probability
            self.s_rho[ids] = torch.where(decaying, torch.exp(-self.step_dt / tau), torch.ones_like(tau))
            self._decaying = (self.s_rho < 1.0).nonzero().flatten()
        self.s_unit[ids] = self._exp_field(n, c.s_length_x_px, c.s_length_y_px)
        if self.s_facing is not None:
            self.s_facing[ids] = self._t_field(n, None)
        if self.hole_short is not None:
            self.hole_short[ids] = self._hole_short(n)
        if c.hole_m_static > 0:
            self.hole_static[ids] = self._hole_short(n)

    # --- one frame ---------------------------------------------------------------------------------------------------
    def _quantise(self, disparity: torch.Tensor) -> torch.Tensor:
        s = self._steps
        if self._lut is None:
            return torch.round(disparity * s) / s
        nearest = torch.floor(disparity * s + 0.5)  # the bin centred on each code
        whole = torch.floor(nearest / s)
        return whole + self._lut[(nearest - s * whole).long()]

    def step(self, depth: torch.Tensor, fb: torch.Tensor, max_depth: float,
             occluded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The noisy depth and the invalid pixels of one ``(N, H, W)`` clean frame; a pixel with no return reads
        ``max_depth``. ``occluded`` is the stereo validity's occlusion shadow on the same frame, which the rim counts
        from."""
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
        # the shape weight, by |G_v|: 1 from shape_grad_px (a floor), 0 where the disparity does not change down the
        # image (a facing surface), linear between; T and S streak along the rows at 1 and are rounder at 0
        floor_w = None
        if c.t_facing_box_y_px > 1 or self.s_facing is not None:
            floor_w = (slope / c.shape_grad_px).clamp(max=1.0)
        del slope
        t_unit = self._t_field(n, floor_w)

        # S, held; a decaying env's S moves on by its AR(1)
        decaying = self._decaying
        if len(decaying):
            rho = self.s_rho[decaying].reshape(-1, 1, 1)
            fresh = self._exp_field(len(decaying), c.s_length_x_px, c.s_length_y_px)
            self.s_unit[decaying] = _ar1(self.s_unit[decaying], fresh, rho)
            if self.s_facing is not None:
                self.s_facing[decaying] = _ar1(self.s_facing[decaying], self._t_field(len(decaying), None), rho)
        sigma_s = amp_s * torch.clamp(c.s_sigma0_px + c.s_slope_gain * grad_c, max=c.s_sigma_max_px)
        s_unit = self.s_unit
        if self.s_facing is not None:  # by the same weight: the floor's row streaks at 1, T's facing shape at 0
            s_unit = torch.sqrt(floor_w) * s_unit + torch.sqrt(1.0 - floor_w) * self.s_facing
        static = sigma_s * s_unit + amp_s * c.s_phase_bias_px * torch.sin(phase)
        del floor_w, s_unit

        noisy = self._quantise(disparity + static + sigma_t * t_unit).clamp(min=1.0 / self._steps)
        z = fb.reshape(-1, 1, 1) / noisy
        if c.round_to_mm:
            z = torch.round(z * 1000.0) / 1000.0
        z = torch.where(depth >= max_depth, depth, z)  # at or beyond the far clamp the frame reads the clamp

        # invalid pixels: the floor's flicker and the rim, from one short-scale field around its held share. A depth
        # edge down the column is no slope: the two rows beside it take no floor share
        jump = (disparity[:, 1:] - disparity[:, :-1]).abs() > c.hole_edge_jump_px
        none = torch.zeros_like(jump[:, :1])
        beside = torch.cat([none, jump], dim=1) | torch.cat([jump, none], dim=1)
        floor = (grad_v / c.hole_floor_grad_px).clamp(0.0, 1.0).masked_fill(beside, 0.0)
        del jump, beside
        share = c.hole_p_base + (c.hole_p_floor - c.hole_p_base) * floor + side_rim(disparity, occluded, c)
        threshold = torch.where(share > 1e-6, torch.special.ndtri(1.0 - share.clamp(1e-6, 1 - 1e-6)), float("inf"))
        field = self._hole_short(n)
        if self.hole_short is not None:
            self.hole_short = field = _ar1(self.hole_short, field, c.hole_rho)
        if c.hole_m_static > 0:
            field = math.sqrt(1 - c.hole_m_static) * field + math.sqrt(c.hole_m_static) * self.hole_static
        blobs = field > threshold
        return z, blobs
