# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""``MECANUM_ROLLERS_PER_WHEEL`` is the robot USD's: each wheel carries that many roller-cover rigid bodies.

The wheel-grip term resolves the covers by name and checks their count against this constant, so a chassis with
another wheel fails here, in the pure tests, rather than at a training run's first reset.

Pure ``pxr``, no Kit. Run with the pure-Python lab tests.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from strafer_shared.constants import MECANUM_ROLLERS_PER_WHEEL, WHEEL_JOINT_NAMES

pxr = pytest.importorskip("pxr")
from pxr import Usd, UsdPhysics  # noqa: E402


def test_each_wheel_carries_the_constants_roller_count_in_the_robot_usd():
    from strafer_lab.assets.strafer import STRAFER_CFG

    usd = Path(STRAFER_CFG.spawn.usd_path)
    assert usd.is_file(), f"the robot USD {usd} is not in this checkout"
    stage = Usd.Stage.Open(str(usd))
    covers = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and "roller_cover" in p.GetName()]
    wheel_of = {}
    for p in covers:  # the cover's wheel: its ancestor named wheel_<n>
        wheels = [a.name for a in p.GetPath().GetAncestorsRange() if a.name.startswith("wheel_")]
        assert len(wheels) == 1, str(p.GetPath())
        wheel_of[str(p.GetPath())] = wheels[0]
    per_wheel = Counter(wheel_of.values())
    assert len(per_wheel) == len(WHEEL_JOINT_NAMES), dict(per_wheel)
    assert set(per_wheel.values()) == {MECANUM_ROLLERS_PER_WHEEL}, dict(per_wheel)
