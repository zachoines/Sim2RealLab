# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The D555's stereo validity at render resolution: which pixels the sensor returns no depth for.

The D555 matches its left imager against the right one, and the depth image is the left imager's view. A pixel has no
depth where its match would fall outside the right image, the left band ``u < f·B / z(u) + m``, and where the right
imager cannot see it, behind a nearer surface to its right. The mask marks the second by the ordering rule: a pixel
whose right-image column ``r = u - f·B / z`` lies more than a tolerance right of that of a pixel to its right (a
shadow sits left of the surface casting it). Beside a surface narrower than its disparity step the rule marks about
the whole step, wider than the true shadow. It also returns none for a surface nearer than its matcher's disparity
range reaches, nor where nothing returns at all.

The deploy node writes every invalid pixel as the far clamp before the 8×8 block median, so a block with 33 or more of
64 invalid pixels reads far. :func:`sensor_frame` does the same to a rendered frame, ahead of the shared reduction
(``observations.reduce_depth_to_policy_grid``), so the training field reads what the node's would.

The per-env state is a scale on ``f·B`` drawn at each reset from the process's own generator, seeded from the env's
seed, so no other term's random stream moves. With a noise cfg (``mdp.d555_noise``) the frame also carries the sensor's
correlated depth noise, its lattice and its invalid pixels, drawn from a second generator, and with the band jitter on
the left band's per-row margin adds a static row field drawn at each reset and a flicker drawn once per policy step,
from a third, so the ``f·B`` draws are the same with either on or off.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from strafer_shared.constants import (
    D555_BASELINE_M, D555_MEASURED_CENTRE_PX, D555_MEASURED_FX_PX, D555_MIN_DEPTH_M, D555_RENDER_FAR_CLIP_M, DEPTH_MAX,
    PERCEPTION_HEIGHT, PERCEPTION_WIDTH, POLICY_PERIOD_S,
)

from .d555_noise import D555NoiseCfg, D555NoiseProcess

# The mask's band margin and occlusion tolerance, fitted on the robot's frames at mount height
STEREO_MARGIN_PX = 6.5
STEREO_OCCLUSION_TOL_PX = 0.5

# The band jitter's shape, fitted to the robot's recorded floor rows: the flicker's white share and the length of its
# row-correlated part, picked on a grid to match the flicker's correlation between rows, and the length of its per-row
# sd's field. A length is the row-field synthesis's 1/e parameter, not the field's realized 1/e: the realized lag-1
# correlation is 0.604 at 1.5 rows (exp(-1/1.5) = 0.513) and 0.732 at 2.5 rows (exp(-1/2.5) = 0.670)
BAND_FLICKER_WHITE_SHARE = 0.25
BAND_FLICKER_LENGTH_ROWS = 2.5
BAND_FLICKER_SD_LENGTH_ROWS = 1.5


def at_the_units_centre(picture: torch.Tensor) -> torch.Tensor:
    """Rendered ``(N, H, W, C)`` pictures moved by whole pixels to where the real unit has its principal point.

    The renderer keeps the principal point in the picture's middle and takes no other. The top row and the right column,
    which the move leaves without a value, repeat their neighbours. Returns a new tensor.
    """
    height, width = picture.shape[1:3]
    left = round(width * (0.5 - (D555_MEASURED_CENTRE_PX[0] + 0.5) / PERCEPTION_WIDTH))
    down = round(height * ((D555_MEASURED_CENTRE_PX[1] + 0.5) / PERCEPTION_HEIGHT - 0.5))
    rows = (torch.arange(height, device=picture.device) - down).clamp(min=0)
    columns = (torch.arange(width, device=picture.device) + left).clamp(max=width - 1)
    return picture[:, rows][:, :, columns]


@dataclass(frozen=True)
class D555SensorCfg:
    """The stereo-validity mask's parameters."""

    fb_px_m: float = D555_MEASURED_FX_PX * D555_BASELINE_M
    """Focal length (px, at the render resolution) times the stereo baseline (m)."""

    fb_scale_range: tuple[float, float] = (1.0, 1.0)
    """Per-env scale on ``fb_px_m``, drawn uniformly at each reset."""

    margin_px: float = STEREO_MARGIN_PX
    """Width of the left band beyond the disparity, in px."""

    core_px: float = 0.0
    """A fixed width the left band never falls below, in px."""

    min_depth_m: float = D555_MIN_DEPTH_M
    """Depth below which the sensor returns none, in m."""

    occlusion_tol_px: float = STEREO_OCCLUSION_TOL_PX
    """Right-image overlap, in px, beyond which a pixel is occluded."""

    invalid_depth_m: float = DEPTH_MAX
    """Depth written at an invalid pixel, the deploy node's far clamp."""

    max_return_m: float = D555_RENDER_FAR_CLIP_M
    """Depth beyond which nothing returns, the render's far clip."""

    band_static_sd_range_px: tuple[float, float] | None = None
    """The band jitter's static part: the sd, in px, of a per-row offset on ``margin_px`` drawn per env at each reset,
    a range to draw the sd from. None leaves it off."""

    band_static_length_range_rows: tuple[float, float] | None = None
    """The static part's row length, the 1/e parameter of its row field's synthesis, a range drawn per env at each
    reset, both ends above 0; needed with the static part on."""

    band_flicker_sd_range_px: tuple[float, float] | None = None
    """The band jitter's flicker: the median, in px, of the per-row sd of an offset drawn each policy step, a range
    drawn per env at each reset. None leaves it off."""

    band_flicker_spread_range: tuple[float, float] | None = None
    """The flicker's per-row sd spread: the sd of its log across rows, a range drawn per env at each reset; needed with
    the flicker on."""

    def __post_init__(self):
        if self.band_static_sd_range_px is not None and self.band_static_length_range_rows is None:
            raise ValueError("the band jitter's static part needs band_static_length_range_rows")
        if self.band_static_length_range_rows is not None and min(self.band_static_length_range_rows) <= 0:
            raise ValueError("band_static_length_range_rows must lie above 0 rows")
        if self.band_flicker_sd_range_px is not None and self.band_flicker_spread_range is None:
            raise ValueError("the band jitter's flicker needs band_flicker_spread_range")

    @property
    def band_jitter(self) -> bool:
        """Whether either part of the band jitter is on."""
        return self.band_static_sd_range_px is not None or self.band_flicker_sd_range_px is not None


def stereo_validity(depth: torch.Tensor, fb: torch.Tensor | float, cfg: D555SensorCfg,
                    margin: torch.Tensor | None = None) -> torch.Tensor:
    """Pixels the sensor returns depth for, on ``(N, H, W)`` depth in metres, ``fb`` per env (``(N,)``) or one value.

    Invalid: the left band, the occlusion shadows, depth below ``min_depth_m``, and no return (non-finite, not positive,
    or beyond ``max_return_m``). A pixel with no return has zero disparity, so it casts no shadow.

    Occlusion is approximated by ordering: a pixel is shadowed if some pixel to its right lands more than
    ``occlusion_tol_px`` left of it in the right image, at its match column ``r = u - d`` (u the column, d = f·B/z the
    disparity). Along a row r rises across any surface both imagers see, so a smaller r further right means a nearer
    surface covers this pixel's match. The rule marks the whole disparity step ``d_f - d_b`` beside a near surface
    (z_f) in front of a far one (z_b). That is the true shadow unless the near surface is narrower in the image than
    its step, which happens only for an object of width ``W < B·(1 - z_f/z_b)``, B the baseline: never for an object
    wider than B, whatever the depths. Below that, for an object seen face-on, the rule over-marks by
    ``(f / z_f)·(B·(1 - z_f/z_b) - W)`` px.

    The band's margin is ``cfg.margin_px``, or with the band jitter on a per-env, per-row ``margin`` (``(N, H)``) that
    moves the band's edge from row to row and from step to step, as the sensor's own edge does.
    """
    return stereo_masks(depth, fb, cfg, margin)[0]


def stereo_masks(depth: torch.Tensor, fb: torch.Tensor | float, cfg: D555SensorCfg,
                 margin: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`stereo_validity`'s mask, and the occlusion shadows it holds."""
    width = depth.shape[-1]
    fb = torch.as_tensor(fb, dtype=depth.dtype, device=depth.device).reshape(-1, 1, 1)
    returned = torch.isfinite(depth) & (depth > 0) & (depth <= cfg.max_return_m)
    disparity = torch.where(returned, fb / depth.clamp(min=1e-3), torch.zeros_like(depth))
    u = torch.arange(width, dtype=depth.dtype, device=depth.device)
    band = (u < cfg.core_px) | (u < disparity + (cfg.margin_px if margin is None else margin[..., None]))
    r = u - disparity
    # The minimum of r over the pixels strictly right of each pixel. Along a row r rises across a surface both imagers
    # see; a smaller r further right means a nearer surface covers this pixel's match
    right_min = torch.flip(torch.cummin(torch.flip(r, dims=[-1]), dim=-1).values, dims=[-1])
    beyond = torch.cat([right_min[..., 1:], torch.full_like(r[..., :1], float("inf"))], dim=-1)
    occluded = beyond < r - cfg.occlusion_tol_px
    return returned & ~band & ~occluded & (depth >= cfg.min_depth_m), occluded


def _unit_row_field(n: int, rows: int, length: torch.Tensor | float, generator: torch.Generator,
                    device) -> torch.Tensor:
    """``(n, rows)`` fields synthesised from an exponential row autocorrelation of 1/e ``length`` rows (one value or
    ``(n,)``) on ``2 * rows`` points, each shifted and scaled to mean 0 and sd 1 along its rows."""
    k = torch.fft.rfftfreq(2 * rows, device=device)
    lam = 1.0 / torch.as_tensor(length, dtype=torch.float32, device=device).reshape(-1, 1)
    psd = 2.0 * lam / (lam ** 2 + (2.0 * math.pi * k) ** 2)
    re = torch.randn(n, k.numel(), generator=generator, device=device)
    im = torch.randn(n, k.numel(), generator=generator, device=device)
    f = torch.fft.irfft(torch.complex(re, im) * torch.sqrt(psd / 2.0), 2 * rows, dim=-1)[:, :rows]
    f = f - f.mean(dim=-1, keepdim=True)
    return f / f.std(dim=-1, keepdim=True, correction=0)


class D555SensorProcess:
    """Per-env stereo-validity state: the ``f·B`` each env's mask is computed with, with a noise cfg the sensor noise's
    state (``noise``, a ``D555NoiseProcess``), and with the band jitter on the left band's per-row margin (``rows`` the
    frame's rows)."""

    def __init__(self, num_envs: int, device, cfg: D555SensorCfg, seed: int = 0, noise: D555NoiseCfg | None = None,
                 step_dt: float = POLICY_PERIOD_S, rows: int = PERCEPTION_HEIGHT):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device
        self.rows = rows
        self._generator = torch.Generator(device=device)
        self._generator.manual_seed(int(seed))
        self.fb = torch.full((num_envs,), float(cfg.fb_px_m), device=device)
        self.noise = None if noise is None else D555NoiseProcess(num_envs, device, noise, step_dt, seed=int(seed) + 1)
        if cfg.band_jitter:
            self._band_generator = torch.Generator(device=device)
            self._band_generator.manual_seed(int(seed) + 2)
            self.band_static = torch.zeros(num_envs, rows, device=device)
            self.band_flicker_sd = torch.zeros(num_envs, rows, device=device)
            self.band_flicker = torch.zeros(num_envs, rows, device=device)
            self._flicker_step = None
            self._flicker_stale = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Redraw the reset envs' ``f·B`` scale (a range of one value draws nothing), then, with the band jitter on,
        their band's static part and flicker sd, and with the noise on, their noise state (``noise.reset``)."""
        ids = (torch.arange(self.num_envs, device=self.device) if env_ids is None
               else torch.as_tensor(env_ids, dtype=torch.long, device=self.device))
        lo, hi = (float(x) for x in self.cfg.fb_scale_range)
        if lo == hi:
            self.fb.fill_(self.cfg.fb_px_m * lo)
        else:
            draw = torch.rand(len(ids), generator=self._generator, device=self.device)
            self.fb[ids] = self.cfg.fb_px_m * (lo + (hi - lo) * draw)
        if self.cfg.band_jitter and len(ids) > 0:
            self._reset_band(ids)
        if self.noise is not None:
            self.noise.reset(env_ids)

    def _uniform(self, band: tuple[float, float], n: int) -> torch.Tensor:
        lo, hi = (float(x) for x in band)
        return lo + (hi - lo) * torch.rand(n, generator=self._band_generator, device=self.device)

    def _reset_band(self, ids: torch.Tensor) -> None:
        c, n, g = self.cfg, len(ids), self._band_generator
        if c.band_static_sd_range_px is not None:
            sd = self._uniform(c.band_static_sd_range_px, n)
            length = self._uniform(c.band_static_length_range_rows, n)
            self.band_static[ids] = sd[:, None] * _unit_row_field(n, self.rows, length, g, self.device)
        if c.band_flicker_sd_range_px is not None:
            med = self._uniform(c.band_flicker_sd_range_px, n)
            spread = self._uniform(c.band_flicker_spread_range, n)
            field = _unit_row_field(n, self.rows, BAND_FLICKER_SD_LENGTH_ROWS, g, self.device)
            self.band_flicker_sd[ids] = med[:, None] * torch.exp(spread[:, None] * field)
            # Their flicker was drawn with the old sd: a read at the same step redraws it
            self._flicker_stale[ids] = True

    def _draw_flicker(self, ids: torch.Tensor | None = None) -> None:
        """The flicker of every env, or of ``ids``, for one step: ``sd · λ · (√w·ε + √(1-w)·f)``, ε white, f a row
        field of length ``BAND_FLICKER_LENGTH_ROWS`` and λ = sqrt(Exp(1)), which makes the marginal a unit-variance
        Laplace."""
        n = self.num_envs if ids is None else len(ids)
        rows, g, w = self.rows, self._band_generator, BAND_FLICKER_WHITE_SHARE
        white = torch.randn(n, rows, generator=g, device=self.device)
        field = _unit_row_field(n, rows, BAND_FLICKER_LENGTH_ROWS, g, self.device)
        scale = torch.empty(n, rows, device=self.device).exponential_(generator=g).sqrt()
        draw = scale * (math.sqrt(w) * white + math.sqrt(1.0 - w) * field)
        if ids is None:
            self.band_flicker = self.band_flicker_sd * draw
        else:
            self.band_flicker[ids] = self.band_flicker_sd[ids] * draw

    def band_margin(self, step=None) -> torch.Tensor | None:
        """The left band's ``(N, rows)`` margin, ``max(margin_px + static + flicker, 0)``, or None with the jitter off.

        The flicker is drawn once per ``step`` (the env's policy-step counter): a second read in the same step sees the
        same margin, except for envs reset since the first read, whose flicker is redrawn with their new sd. With
        ``step`` None every read draws anew.
        """
        if not self.cfg.band_jitter:
            return None
        if self.cfg.band_flicker_sd_range_px is not None:
            if step is None or step != self._flicker_step:
                self._draw_flicker()
                self._flicker_step = step
            elif bool(self._flicker_stale.any()):
                self._draw_flicker(self._flicker_stale.nonzero().flatten())
            self._flicker_stale.zero_()
        return torch.clamp(self.cfg.margin_px + self.band_static + self.band_flicker, min=0.0)


def sensor_frame(depth: torch.Tensor, process: D555SensorProcess, step=None) -> tuple[torch.Tensor, torch.Tensor]:
    """The frame the sensor returns: invalid pixels written ``invalid_depth_m``, and the validity mask.

    Takes ``(N, H, W)`` or ``(N, H, W, 1)`` depth in metres and returns both in that shape. ``step`` is the env's
    policy-step counter, which the band jitter's flicker advances on. Any depth is accepted: a non-finite or
    non-positive pixel is invalid, and the noise reads it as the far clamp, ``invalid_depth_m``, at or beyond which a
    pixel takes no noise.
    """
    squeeze = depth.dim() == 4
    z = depth[..., 0] if squeeze else depth
    valid, occluded = stereo_masks(z, process.fb, process.cfg, process.band_margin(step))
    if process.noise is not None:
        z, blobs = process.noise.step(z, process.fb, process.cfg.invalid_depth_m, occluded)
        valid = valid & ~blobs
    out = torch.where(valid, z, torch.full_like(z, process.cfg.invalid_depth_m))
    if squeeze:
        return out.unsqueeze(-1), valid.unsqueeze(-1)
    return out, valid
