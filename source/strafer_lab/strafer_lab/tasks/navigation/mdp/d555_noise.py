# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The D555's depth noise, in disparity pixels of the 640-wide stream, on the clean rendered frame.

The real sensor's depth error is not independent per pixel. Four terms make it up, each driven by the clean render's
geometry:

- **A temporal field T**, fresh at each step and white in time, but correlated in space: white noise summed over two
  boxes ``b_1`` and ``b_2`` along the rows and a box ``w_T`` tall down the columns, with a white share where one is
  set and a lognormal scale field for its heavy tail. Its amplitude is
  ``σ_T = a_T · σ_T0 · g^s · (1 + r · cos 2π frac(d))``, with the geometry factor
  ``g = cos φ^(−γ) · z^β · (1 + tan²θ)^η · (1 + k_T · |G_v|)``: it grows with incidence, with range, off the optical
  axis and with the vertical disparity gradient.
- **A static field S**, drawn at each reset and held for the episode in the image (or, per env, an AR(1) with a time
  constant), exponential over ``L_Sx`` along the rows and ``L_Sy`` down the columns. Its amplitude is
  ``σ_S = a_S · min(σ_S0 + k · G, σ_Smax)``, plus a sub-pixel locking ripple ``a_S · b · sin 2π frac(d)``.
- **Their shape follows the surface.** The weight ``w = min(|G_v| / (c · G_shape), 1)`` is 1 on a floor and 0 on a
  surface whose disparity does not change down the image. Where it is 0, T is summed again over a box ``w_F`` down
  the columns, and S is a held draw of that field; between, each takes a share of the variance that is linear in
  ``w``, at unit variance throughout.
- **The disparity lattice.** ``d + S + T`` goes to its nearest code ``n`` on the 1/N px lattice and reads
  ``⌊n / N⌋ + LUT[n mod N] / N``: each bin centred on its code and mapped through the measured sub-pixel occupancy,
  so some codes never occur and the rounding adds no bias. The depth ``f·B`` over it is rounded to the millimetre, as
  Z16 carries it.
- **Invalid blobs**, with probability ``p = p_b + p_ref · (c_ref / cos φ)^k_g`` clipped at ``p_max``, on the base share
  ``p_b = p_base + (p_floor − p_base) · clip(G_v / G_floor, 0, 1) + p_rim · exp(−e / λ)``, the rim 0 beyond ``e_max``.
  The base share and a share ``f_s`` of the grazing excess flicker as speckle: a two-scale Gaussian field with an
  AR(1) memory per step and a share held for the episode. The rest is static grazing dropout, a coarse field held for
  the episode. Each field is thresholded at its own share. At the centres the speckle field is drawn fresh at every
  step around its held share: each pixel's rate is set per episode, and its draws have no memory.

Where, per pixel (``u`` along the row, ``v`` down the column), with the ``D555NoiseCfg`` field in brackets:

- ``z`` the clean depth, m; ``d = f·B / z`` its disparity, px, ``f·B`` the focal length (px) times the stereo
  baseline (m), per env; ``frac(d) = d − ⌊d⌋``, its sub-pixel phase; ``cos φ`` the cosine between the camera ray and
  the surface normal, from the back-projected depth [floored at ``cos_min``]; ``G = |∇d|`` the disparity gradient, px
  per px [capped at ``grad_max``]; ``G_v = ∂d/∂v`` its signed vertical part, positive where the disparity grows down
  the image, as on a floor; ``e`` the chessboard distance, px, to the nearest depth edge, a disparity jump between
  4-neighbours above [``hole_edge_jump_px``].
- T: ``a_T`` the env's scale, drawn at each reset [``amp_t_range``]; ``σ_T0`` the amplitude where ``g`` is 1: normal
  incidence, 1 m, on the optical axis, no vertical disparity gradient [``t_sigma0_px``]; ``γ`` the growth with
  incidence [``t_angle_exponent``]; ``β`` the growth with range, ``z`` in m [``t_range_exponent``]; ``θ`` the angle
  between the pixel's ray and the optical axis, ``η`` the growth with it [``t_offaxis_exponent``]; ``k_T`` the growth
  with ``|G_v|`` [``t_slant_gain``]; ``s`` the env's exponent on ``g``, drawn at each reset
  [``t_geometry_scale_range``]; ``r`` the swing with the sub-pixel phase [``t_phase_ripple``]; ``b_1``, ``b_2``
  [``t_box_x_px``]; ``w_T`` [``t_width_y_px``]; ``w_F`` [``t_facing_box_y_px``].
- The shape: ``G_shape`` the ``|G_v|``, px per row, at which a surface takes the floor's shapes in full
  [``shape_grad_px``]; ``c`` the env's scale on it, drawn at each reset [``shape_grad_scale_range``].
- S: ``a_S`` the env's scale, drawn at each reset [``amp_s_range``]; ``σ_S0`` the amplitude where ``G`` is 0
  [``s_sigma0_px``]; ``k`` the growth, px per px/px of ``G`` [``s_slope_gain``]; ``σ_Smax`` the ceiling
  [``s_sigma_max_px``]; ``b`` the ripple's amplitude [``s_phase_bias_px``]; ``L_Sx``, ``L_Sy`` [``s_length_x_px``,
  ``s_length_y_px``].
- The lattice: ``N`` the codes per px [``lattice_steps_per_px``]; ``LUT`` [``lattice_lut``].
- The blobs: ``p_base`` the share on a surface facing the camera, or a wall [``hole_p_base``]; ``p_floor`` the floor's
  [``hole_p_floor``]; ``G_floor`` the ``G_v``, px per row, from which a surface takes ``p_floor`` in full
  [``hole_floor_grad_px``]; ``p_rim`` the share at a depth edge's own pixels [``hole_rim_p0``]; ``λ`` the rim's decay
  length, px [``hole_rim_length_px``]; ``e_max`` its reach, px [``hole_rim_reach_px``]; ``p_ref`` the grazing excess at
  the incidence cosine ``c_ref`` [``hole_p_ref``, ``hole_c_ref``]; ``k_g`` its exponent [``hole_k_graze``]; ``p_max``
  the ceiling [``hole_p_max``]; ``f_s`` [``hole_f_speckle``].

A pixel at or beyond the far clamp gets no noise. The invalid blobs are added to the stereo validity's mask, and every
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

    shape_grad_scale_range: tuple[float, float] = (1.0, 1.0)
    """Per-env scale on ``shape_grad_px``, drawn log-uniformly at each reset."""

    t_white_share: float = 0.0
    """T's share of variance that is white in space."""

    t_tail_alpha: float = 0.30
    """T's lognormal scale field's log-sigma (0 for a Gaussian T)."""

    t_tail_sigma_px: float = 16.0
    """The scale field's correlation (Gaussian sigma), in px."""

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

    s_phase_bias_px: float = 0.056
    """S's sub-pixel locking ripple, in px."""

    s_facing_like_t: bool = True
    """On a surface with no vertical disparity gradient S is a held draw of T's own field there, going over to the
    floor's field as the gradient grows to ``shape_grad_px``."""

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

    hole_p_ref: float = 0.0
    """The grazing excess at ``hole_c_ref``: none on the open floor out to 2 m."""

    hole_rim_p0: float = 0.66
    """The invalid share a depth edge adds at its own pixels, beside the occlusion shadow the stereo validity makes."""

    hole_rim_length_px: float = 1.8
    """The rim's decay: the share falls as ``exp(−e / length)`` with the chessboard distance ``e`` to the edge, in px."""

    hole_rim_reach_px: int = 16
    """The rim's reach, in px: beyond it the rim adds nothing. The span the rim was fitted over; at the fitted decay
    the share there is under 1e-4."""

    hole_edge_jump_px: float = 2.0
    """The disparity jump between neighbouring pixels, in px, that makes a depth edge."""

    hole_k_graze: float = 3.70
    """The grazing law's exponent."""

    hole_c_ref: float = 0.125
    """The incidence cosine the grazing excess is referred to."""

    hole_p_max: float = 0.97
    """The invalid share's ceiling."""

    hole_f_speckle: float = 0.3
    """Share of the grazing excess that flickers as speckle; the rest is static dropout."""

    hole_p_speckle_max: float = 0.08
    """Ceiling on the speckle share the grazing excess adds; a base share above it (a rim's) flickers in full."""

    hole_m_short: float = 0.5
    """Speckle field: the short scale's share of variance."""

    hole_sigma_long_px: float = 12.0
    """Speckle field: the long scale's Gaussian sigma, in px."""

    hole_sigma_short_px: float = 0.8
    """Speckle field: the short scale's Gaussian sigma, in px."""

    hole_aniso: float = 1.5
    """Speckle field: the blobs' horizontal over vertical extent."""

    hole_rho: float = 0.0
    """Speckle field: the per-step AR(1) memory."""

    hole_m_static: float = 0.876
    """Speckle field: the share held for the episode, the spread of the pixels' rates."""

    hole_coarse_px: int = 4
    """The grid the long-scale fields are drawn on, in px."""

    hole_static_decay: bool = False
    """The speckle field's held share decays with S's memory in the envs whose S decays."""

    graze_sigma_px: float = 20.0
    """Grazing dropout field's Gaussian sigma, in px."""

    graze_rho: float = 1.0
    """Grazing dropout field's per-step memory (1: held for the episode)."""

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

    patch_share_range: tuple[float, float] = (0.0, 0.0)
    """Share of pixels in a per-episode invalid patch field, drawn uniformly per env."""

    patch_zero_probability: float = 0.0
    """Probability an env draws no patch field."""

    patch_sigma_px: float = 20.0
    """The patch field's Gaussian sigma, in px."""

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


def edge_distance(disparity: torch.Tensor, jump_px: float, reach_px: int) -> torch.Tensor:
    """Chessboard distance, in px, from each pixel of ``(N, H, W)`` disparity to the nearest depth edge: both pixels of
    a jump above ``jump_px`` between 4-neighbours. Beyond ``reach_px`` it reads ``reach_px + 1``.

    Each dilation of the edges contains the one before it, so the distance is the reach plus one, less the number of
    dilations (the 0th to the reach-th) that cover the pixel. The 0/1 masks are exact in half precision."""
    edge = torch.zeros_like(disparity, dtype=torch.bool)
    jh = (disparity[..., :, 1:] - disparity[..., :, :-1]).abs() > jump_px
    jv = (disparity[..., 1:, :] - disparity[..., :-1, :]).abs() > jump_px
    edge[..., :, 1:] |= jh
    edge[..., :, :-1] |= jh
    edge[..., 1:, :] |= jv
    edge[..., :-1, :] |= jv
    grown = edge[:, None].to(torch.float16)
    covered = grown[:, 0].clone()
    for _ in range(reach_px):
        grown = F.max_pool2d(grown, 3, stride=1, padding=1)
        covered += grown[:, 0]
    return (float(reach_px + 1) - covered).to(disparity.dtype)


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


_MIN_SIGMA_CELLS = 0.3
"""Floor on a coarse field's Gaussian sigma, in coarse cells: a zero sigma would divide by zero, and at 0.3 the kernel
is a single tap to within 1 %."""


def _unit(x: torch.Tensor) -> torch.Tensor:
    sd = x.flatten(1).std(dim=1).clamp(min=1e-12)
    return x / sd.reshape(-1, 1, 1)


class D555NoiseProcess:
    """Per-env noise state: the per-env draws, S and the invalid fields, all from the process's own generator."""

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
        self.shape_scale = torch.ones(num_envs, device=device)
        self.s_facing = z() if cfg.s_facing_like_t else None
        self.hole_long, self.hole_short, self.hole_static, self.graze = z(), z(), z(), z()
        self.patch = torch.zeros(num_envs, h, w, dtype=torch.bool, device=device)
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
        first = first[:, (ay + 1) // 2:(ay + 1) // 2 + h]
        rho = cov_y / math.sqrt(by * var_y)  # the two fields' correlation
        q = (1.0 - rho * rho) * (1.0 - floor_w)  # the share of the part only the second sum holds
        g2 = torch.sqrt(q / ((1.0 - rho * rho) * var_x * var_y))
        g1 = (torch.sqrt(1.0 - q) - rho * math.sqrt(var_x * var_y) * g2) / math.sqrt(var_x * by)
        return g1 * first + g2 * second

    def _t_field(self, n: int, floor_w: torch.Tensor | None) -> torch.Tensor:
        return self._box_field(n, floor_w) if self.cfg.t_box_x_px[0] > 0 else self._expbox_field(n)

    def _hole_static(self, n: int) -> torch.Tensor:
        c = self.cfg
        return math.sqrt(1 - c.hole_m_short) * self._hole_long(n) + math.sqrt(c.hole_m_short) * self._hole_short(n)

    def _coarse(self, n: int, sigma_y: float, sigma_x: float, grid_shape) -> torch.Tensor:
        """A smooth field on the coarse grid, Gaussian-smoothed (sigmas in coarse cells), bilinearly up to the frame."""
        gh, gw = grid_shape
        ky = _gauss_kernel(max(sigma_y, _MIN_SIGMA_CELLS), self.device, torch.float32)
        kx = _gauss_kernel(max(sigma_x, _MIN_SIGMA_CELLS), self.device, torch.float32)
        noise = self._randn(n, gh + len(ky) - 1, gw + len(kx) - 1)
        return _conv_cols(_conv_rows(noise, kx), ky)

    def _up(self, coarse: torch.Tensor) -> torch.Tensor:
        h, w = self.shape
        cs = int(self.cfg.hole_coarse_px)
        up = F.interpolate(coarse[:, None], size=(coarse.shape[1] * cs, coarse.shape[2] * cs), mode="bilinear",
                           align_corners=True)[:, 0]
        return up[:, :h, :w]

    def _hole_long(self, n: int) -> torch.Tensor:
        c, (h, w) = self.cfg, self.shape
        cs, a = int(c.hole_coarse_px), math.sqrt(c.hole_aniso)
        coarse = self._coarse(n, c.hole_sigma_long_px / cs / a, c.hole_sigma_long_px / cs * a, (h // cs, w // cs))
        return _unit(self._up(coarse))

    def _hole_short(self, n: int) -> torch.Tensor:
        c, (h, w) = self.cfg, self.shape
        if c.hole_sigma_short_px <= 0:
            return self._randn(n, h, w)
        a = math.sqrt(c.hole_aniso)
        ky = _gauss_kernel(c.hole_sigma_short_px / a, self.device, torch.float32)
        kx = _gauss_kernel(c.hole_sigma_short_px * a, self.device, torch.float32)
        noise = self._randn(n, h + len(ky) - 1, w + len(kx) - 1)
        return _unit(_conv_cols(_conv_rows(noise, kx), ky))

    def _smooth_unit(self, n: int, sigma_px: float) -> torch.Tensor:
        """A unit field at ``sigma_px`` px, drawn on the coarse grid and normalised there."""
        h, w = self.shape
        cs = int(self.cfg.hole_coarse_px)
        coarse = self._coarse(n, sigma_px / cs, sigma_px / cs, (h // cs + 1, w // cs + 1))
        return self._up(_unit(coarse))

    # --- per-env state -----------------------------------------------------------------------------------------------
    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Redraw the reset envs' amplitudes, S's memory, S, the invalid fields and the patch field."""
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
        self.shape_scale[ids] = log_uniform(c.shape_grad_scale_range)
        if c.s_static_probability < 1.0:
            lo, hi = c.s_tau_range_s
            tau = lo + (hi - lo) * self._rand(n)
            decaying = self._rand(n) >= c.s_static_probability
            self.s_rho[ids] = torch.where(decaying, torch.exp(-self.step_dt / tau), torch.ones_like(tau))
            self._decaying = (self.s_rho < 1.0).nonzero().flatten()
        self.s_unit[ids] = self._exp_field(n, c.s_length_x_px, c.s_length_y_px)
        if self.s_facing is not None:
            self.s_facing[ids] = self._t_field(n, None)
        self.hole_long[ids] = self._hole_long(n)
        self.hole_short[ids] = self._hole_short(n)
        if c.hole_m_static > 0:
            self.hole_static[ids] = self._hole_static(n)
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

    # --- one frame ---------------------------------------------------------------------------------------------------
    def _quantise(self, disparity: torch.Tensor) -> torch.Tensor:
        s = self._steps
        if self._lut is None:
            return torch.round(disparity * s) / s
        nearest = torch.floor(disparity * s + 0.5)  # the bin centred on each code
        whole = torch.floor(nearest / s)
        return whole + self._lut[(nearest - s * whole).long()]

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
        decaying = self._decaying
        if len(decaying):
            rho = self.s_rho[decaying].reshape(-1, 1, 1)
            fresh = self._exp_field(len(decaying), c.s_length_x_px, c.s_length_y_px)
            self.s_unit[decaying] = _ar1(self.s_unit[decaying], fresh, rho)
            if self.s_facing is not None:
                self.s_facing[decaying] = _ar1(self.s_facing[decaying], self._t_field(len(decaying), None), rho)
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
            e = edge_distance(disparity, c.hole_edge_jump_px, c.hole_rim_reach_px)
            in_reach = e <= c.hole_rim_reach_px
            base = base + torch.where(in_reach, c.hole_rim_p0 * torch.exp(-e / c.hole_rim_length_px), 0.0)
        prob = (base + c.hole_p_ref * (c.hole_c_ref / cos_c) ** c.hole_k_graze).clamp(1e-6, c.hole_p_max)
        # the base share (the surface's, the rim's) flickers in full; the ceiling holds the grazing excess's part
        p_speckle = torch.minimum(base + c.hole_f_speckle * (prob - base), base.clamp(min=c.hole_p_speckle_max))
        p_static = (prob - p_speckle).clamp(0.0, 1.0)
        inf = torch.full_like(prob, float("inf"))
        thr_speckle = torch.where(p_speckle > 1e-6, torch.special.ndtri(1.0 - p_speckle.clamp(1e-6, 1 - 1e-6)), inf)
        thr_static = torch.where(p_static > 1e-6, torch.special.ndtri(1.0 - p_static.clamp(1e-6, 1 - 1e-6)), inf)
        r = c.hole_rho
        self.hole_long = _ar1(self.hole_long, self._hole_long(n), r)
        self.hole_short = _ar1(self.hole_short, self._hole_short(n), r)
        field = math.sqrt(1 - c.hole_m_short) * self.hole_long + math.sqrt(c.hole_m_short) * self.hole_short
        if c.hole_m_static > 0:
            if c.hole_static_decay and len(decaying):
                rho = self.s_rho[decaying].reshape(-1, 1, 1)
                self.hole_static[decaying] = _ar1(self.hole_static[decaying], self._hole_static(len(decaying)), rho)
            field = math.sqrt(1 - c.hole_m_static) * field + math.sqrt(c.hole_m_static) * self.hole_static
        if c.graze_rho < 1.0:
            self.graze = _ar1(self.graze, self._smooth_unit(n, c.graze_sigma_px), c.graze_rho)
        blobs = (field > thr_speckle) | (self.graze > thr_static) | self.patch
        return z, blobs
