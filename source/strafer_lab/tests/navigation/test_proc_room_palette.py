# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The generator's palette: the order, the shape and the size of its bodies; and one raster per call on rooms that need
no repair.

No Kit, no GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import isaaclab.sim as sim_utils
import pytest
import torch
from isaaclab.sim.utils import create_prim
from pxr import Usd, UsdGeom, UsdPhysics

from strafer_lab.tasks.navigation import strafer_env_cfg as _env_cfg
from strafer_lab.tasks.navigation.mdp import proc_room as _proc_room


# ---------------------------------------------------------------------------
# Stub scene
# ---------------------------------------------------------------------------


class _Entity:
    def write_body_link_pose_to_sim_index(self, body_poses, env_ids, body_ids):
        pass

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        pass


class _Scene(dict):
    env_origins = torch.zeros(8, 3)


# ---------------------------------------------------------------------------
# The palette
# ---------------------------------------------------------------------------

def test_the_scenes_bodies_come_in_the_order_the_slots_say():
    """Insertion order is the collection's body index, which every slot range is written against."""
    names = list(_proc_room.build_proc_room_collection_cfg())
    assert len(names) == _proc_room.NUM_OBJECTS
    for piece in _proc_room.PIECES:
        mine = names[_proc_room.SLOTS[piece.name]]
        assert mine == [piece.name] or mine == [f"{piece.name}_{k}" for k in range(len(mine))]


def test_every_body_is_one_kinematic_collider_of_the_size_its_slot_declares():
    """The grid, the poses and the reward read the declared sizes, the simulator the shape that the spawner makes."""
    stage = sim_utils.create_new_stage()
    create_prim("/World", "Xform", stage=stage)
    for slot, (name, cfg) in enumerate(_proc_room.build_proc_room_collection_cfg().items()):
        prim = cfg.spawn.func(f"/World/{name}", cfg.spawn, translation=(0, 0, 0), orientation=(0, 0, 0, 1))
        prims = list(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
        assert [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)] == [prim], name
        assert UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get(), name
        assert any(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims), name
        body = _proc_room.BODIES[slot]
        rounds = [outline.is_round for outline in body.footprint]
        assert rounds == [hasattr(cfg.spawn, "radius")] or not isinstance(cfg.spawn, sim_utils.ShapeCfg), name
        assert all(outline.size[0] == outline.size[1] for outline in body.footprint if outline.is_round), name
        drawn = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(prim).ComputeAlignedRange()
        half = [side / 2.0 for side in body.size]
        assert list(drawn.GetMax()) == pytest.approx(half, abs=1e-3), name
        assert list(drawn.GetMin()) == pytest.approx([-side for side in half], abs=1e-3), name
        # Its outlines reach each side of that box, and stay in it.
        spans = [[(seat * (whole - own) - own) / 2.0, (seat * (whole - own) + own) / 2.0]
                 for outline in body.footprint for seat, whole, own in zip(outline.at, body.size, outline.size)]
        for axis in (0, 1):
            assert min(low for low, _ in spans[axis::2]) == pytest.approx(-half[axis], abs=1e-3), name
            assert max(high for _, high in spans[axis::2]) == pytest.approx(half[axis], abs=1e-3), name


@pytest.fixture(autouse=True)
def _outline_sizes_immutable():
    """``OUTLINE_SIZES.to(device)`` returns the module tensor itself on CPU, and
    the proximity reward imports it, so an in-place write would reach training."""
    before = hashlib.sha256(_proc_room.OUTLINE_SIZES.numpy().tobytes()).hexdigest()
    yield
    after = hashlib.sha256(_proc_room.OUTLINE_SIZES.numpy().tobytes()).hexdigest()
    assert after == before, "OUTLINE_SIZES was mutated during the test"


# ---------------------------------------------------------------------------
# Ladder fast-out
# ---------------------------------------------------------------------------


def test_solvable_rooms_rasterize_occupancy_once(monkeypatch):
    """With no failing env the ladder must not run — losing the fast-out is a
    silent per-reset cost at 256 envs."""
    calls = []
    real = _proc_room._build_occupancy_grid

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_proc_room, "_build_occupancy_grid", counting)

    torch.manual_seed(20260101)
    env = SimpleNamespace(num_envs=8, device="cpu", scene=_Scene(room_primitives=_Entity(), ceiling=_Entity()))
    env._proc_room_difficulty = torch.full((8,), 4, dtype=torch.long)  # sparse rooms: the first check succeeds
    _proc_room.generate_proc_room(env, torch.arange(8), **_env_cfg._GENERATE_PROC_ROOM.params)
    assert len(calls) == 1, f"ladder ran on solvable rooms ({len(calls)} rasters)"
