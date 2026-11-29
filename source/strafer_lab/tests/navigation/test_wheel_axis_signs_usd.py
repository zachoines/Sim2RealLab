# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""``WHEEL_AXIS_SIGNS`` is the robot USD's: each sign is the direction of a drive joint's axis against ``body_link``'s +Y.

A wheel rolling forward (+X of the chassis) spins about the chassis's +Y. A revolute joint's rate is body1's rotation
relative to body0 about the joint axis in body0's frame. So with the wheel as body1, a forward roll is a positive
joint rate where the axis points +Y and a negative one where it points -Y. The action term's targets and the encoder
terms' readings both go through the constant, so a constant flipped on both sides would pass every observation test;
this reads the asset instead.

Pure ``pxr``, no Kit. Run with the pure-Python lab tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from strafer_shared.constants import WHEEL_AXIS_SIGNS, WHEEL_JOINT_NAMES

pxr = pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

USD = Path(__file__).resolve().parents[4] / "Assets" / "strafer" / "3209-0001-0006-physics.usd"
_AXES = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}


def _drive_axis_signs():
    stage = Usd.Stage.Open(str(USD))
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    chassis = [p for p in stage.Traverse() if p.GetName() == "body_link"]
    assert len(chassis) == 1, [str(p.GetPath()) for p in chassis]
    chassis_y = cache.GetLocalToWorldTransform(chassis[0]).TransformDir(Gf.Vec3d(0, 1, 0)).GetNormalized()
    signs = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint) or prim.GetName() not in WHEEL_JOINT_NAMES:
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets()[0], joint.GetBody1Rel().GetTargets()[0]
        # body0 a frame rail on the chassis, body1 the wheel: the joint rate is the wheel's spin
        assert "frame" in str(body0) and "wheel" in str(body1), (prim.GetName(), body0, body1)
        local = Gf.Rotation(Gf.Quatd(joint.GetLocalRot0Attr().Get())).TransformDir(_AXES[joint.GetAxisAttr().Get()])
        axis = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body0)).TransformDir(local).GetNormalized()
        along = axis * chassis_y
        assert abs(along) > 0.99, (prim.GetName(), along)  # the drive axes lie along the chassis's Y
        signs[prim.GetName()] = 1.0 if along > 0 else -1.0
    return signs


@pytest.mark.skipif(not USD.is_file(), reason="the robot USD is not in this checkout")
def test_the_axis_signs_are_the_drive_joints_axes_in_the_robot_usd():
    signs = _drive_axis_signs()
    assert sorted(signs) == sorted(WHEEL_JOINT_NAMES)
    assert tuple(signs[name] for name in WHEEL_JOINT_NAMES) == tuple(WHEEL_AXIS_SIGNS)
