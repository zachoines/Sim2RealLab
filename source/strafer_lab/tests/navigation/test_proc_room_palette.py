# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Pins on the generator's palette: its order, slot ranges and sizes; and one raster per call on rooms that need no
repair.

No Kit, no GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import isaaclab.sim as sim_utils
import pytest
import torch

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

_PALETTE_ORDER_GOLDEN = "ee2da00d4215a20f65179a78473eda7a7b3a74b38cc1d9dd357f58b153d2e5fd"


def test_palette_insertion_order_pinned():
    """Insertion order is the collection body index that every slot range and
    ``OBJECT_SIZES`` row is written against; the contract's palette signature
    sorts by name and cannot see a reordering."""
    names = list(_proc_room.build_proc_room_collection_cfg().keys())
    digest = hashlib.sha256("\n".join(names).encode()).hexdigest()
    assert digest == _PALETTE_ORDER_GOLDEN, (
        "palette insertion order changed — slot ranges and OBJECT_SIZES rows "
        "are indexed by it"
    )


def test_slot_ranges_match_palette_prefixes():
    """The slot-range constants track the palette's rows by hand."""
    names = list(_proc_room.build_proc_room_collection_cfg())
    for slots, prefix in (
        (_proc_room.WALL_LONG_SLOTS, "wall_long_"),
        (_proc_room.WALL_MED_SLOTS, "wall_med_"),
        (_proc_room.WALL_SHORT_SLOTS, "wall_short_"),
        (_proc_room.WALL_SLOTS, "wall_"),
        (_proc_room.FURNITURE_SLOTS, "furn_"),
        (_proc_room.CLUTTER_SLOTS, "clutter_"),
        (_proc_room.CLUTTER_TALL_CYL_SLOTS, "clutter_tall_cyl_"),
    ):
        assert [i for i, name in enumerate(names) if name.startswith(prefix)] == list(slots), prefix


def test_every_spawner_fills_the_size_its_slot_declares():
    """The occupancy raster and the pose heights read the declared sizes, the simulator the spawners."""
    for slot, (name, cfg) in enumerate(_proc_room.build_proc_room_collection_cfg().items()):
        spawn = cfg.spawn
        box = getattr(spawn, "size", None)
        assert bool(_proc_room.OBJECT_IS_ROUND[slot]) is (box is None), name
        if box is None:
            diameter = 2.0 * spawn.radius
            half_spheres = diameter if isinstance(spawn, (sim_utils.SphereCfg, sim_utils.CapsuleCfg)) else 0.0
            box = (diameter, diameter, getattr(spawn, "height", 0.0) + half_spheres)
        assert _proc_room.OBJECT_SIZES[slot].tolist() == pytest.approx(box, abs=1e-6), name


@pytest.fixture(autouse=True)
def _object_sizes_immutable():
    """``OBJECT_SIZES.to(device)`` returns the module tensor itself on CPU, and
    the proximity reward imports it, so an in-place write would reach training."""
    before = hashlib.sha256(_proc_room.OBJECT_SIZES.numpy().tobytes()).hexdigest()
    yield
    after = hashlib.sha256(_proc_room.OBJECT_SIZES.numpy().tobytes()).hexdigest()
    assert after == before, "OBJECT_SIZES was mutated during the test"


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
    env._proc_room_difficulty = torch.full((8,), 4, dtype=torch.long)  # sparse rooms: BFS succeeds first try
    _proc_room.generate_proc_room(env, torch.arange(8), **_env_cfg._GENERATE_PROC_ROOM.params)
    assert len(calls) == 1, f"ladder ran on solvable rooms ({len(calls)} rasters)"
