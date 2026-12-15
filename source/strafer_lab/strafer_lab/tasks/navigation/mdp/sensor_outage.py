# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Per-source sensor outages and the deployed node's stale-source stop.

The node caches the newest message per source, and a late source repeats bit for bit until it is stale past its
timeout (the IMU and the driver's joint states and odom at ``OBS_TIMEOUT_S``, the depth at ``DEPTH_TIMEOUT_S``). It
then publishes a zero twist without stepping the policy, keeping ``last_action``, and resumes when the source returns.
The IMU and the depth share the D555's USB link and stall together; the encoders and the body velocity are one driver
reading.

``OutageProcess`` models that per env with three sources: an outage start rate per source, plus a shared USB-stall rate
that starts the IMU and the depth together for one shared length (on the same control step: any latency of the depth's
own beyond the USB link is not modelled), and outage lengths drawn in a band. The env owns its
process. The action term calls ``step`` once per control step, which decides the stop from the stale ages the
policy's observation carried (a watched source stale for at least its bound, ``round(timeout / step_dt)`` control
steps) and then runs the outages on for the step's own observation. The noise models that repeat a stale source, and
the held ``last_action``, are bound to their env's process when it is made (``OutageAware.bind_outage``); a model never
bound sees no outage.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

SOURCES = ("imu", "driver", "depth")


class OutageAware:
    """A noise model that reads its env's outage process: none until the env binds one."""

    _outage: OutageProcess | None = None

    def bind_outage(self, process: OutageProcess) -> None:
        if process.num_envs != self._num_envs or str(process.device) != str(self._device):
            raise RuntimeError(f"{type(self).__name__} was bound to another env's outage process")
        self._outage = process


class OutageProcess:
    """Per-env outage state for the three sources and the stop it drives."""

    def __init__(self, num_envs: int, device, step_dt: float, start_rate_hz: dict, usb_stall_rate_hz: float,
                 length_s_range: tuple[float, float], timeout_s: dict, watched_sources: Sequence[str] = SOURCES):
        self.num_envs = num_envs
        self.device = device
        unknown = set(watched_sources) - set(SOURCES)
        if unknown:
            raise ValueError(f"unknown watched sources {sorted(unknown)}; the sources are {SOURCES}")
        self.watched_sources = tuple(watched_sources)
        self._p_start = {s: min(1.0, float(start_rate_hz.get(s, 0.0)) * step_dt) for s in SOURCES}
        self._p_usb = min(1.0, float(usb_stall_rate_hz) * step_dt)
        lo, hi = sorted(float(x) for x in length_s_range)
        self._length_steps = (max(1, int(round(lo / step_dt))), max(1, int(round(hi / step_dt))))
        self.bound_steps = {s: max(1, int(round(float(timeout_s[s]) / step_dt))) for s in SOURCES}
        self._remaining = {s: torch.zeros(num_envs, dtype=torch.long, device=device) for s in SOURCES}
        self._age = {s: torch.zeros(num_envs, dtype=torch.long, device=device) for s in SOURCES}
        self._stopped = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def stale(self, source: str) -> torch.Tensor:
        """Envs whose source is in an outage for this control step's observation."""
        return self._age[source] > 0

    def age(self, source: str) -> torch.Tensor:
        """Consecutive stale control steps of the source, per env."""
        return self._age[source]

    @property
    def stopped(self) -> torch.Tensor:
        """Envs the node stops this control step: a watched source the policy's observation saw stale for at least
        its bound."""
        return self._stopped

    def _lengths(self, n: int) -> torch.Tensor:
        lo, hi = self._length_steps
        return torch.randint(lo, hi + 1, (n,), device=self.device)

    def step(self) -> torch.Tensor:
        """One control step: decide the stop from the ages the policy's observation carried, then start this step's
        outages by their rates and run the rest down. Returns the stop."""
        stopped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for s in self.watched_sources:
            stopped |= self._age[s] >= self.bound_steps[s]
        self._stopped = stopped

        usb = torch.rand(self.num_envs, device=self.device) < self._p_usb
        usb_length = self._lengths(self.num_envs)  # one length per stall, shared by the IMU and the depth
        for s in SOURCES:
            idle = self._remaining[s] == 0
            own = idle & (torch.rand(self.num_envs, device=self.device) < self._p_start[s])
            self._remaining[s] = torch.where(own, self._lengths(self.num_envs), self._remaining[s])
            if s in ("imu", "depth"):
                shared = idle & usb
                self._remaining[s] = torch.where(shared, usb_length, self._remaining[s])
            out = self._remaining[s] > 0
            self._age[s] = torch.where(out, self._age[s] + 1, torch.zeros_like(self._age[s]))
            self._remaining[s] = torch.clamp(self._remaining[s] - 1, min=0)
        return stopped

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """End the reset envs' outages and their stop."""
        idx = slice(None) if env_ids is None else torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        for s in SOURCES:
            self._remaining[s][idx] = 0
            self._age[s][idx] = 0
        self._stopped[idx] = False
