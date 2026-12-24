# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Pins on the generator's module: its argument defaults, the palette's order and slot ranges, and one raster per call
on rooms that need no repair.

No Kit, no GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import hashlib
import inspect
from types import SimpleNamespace

import pytest
import torch

from strafer_lab.tasks.navigation.mdp import proc_room as _proc_room


# ---------------------------------------------------------------------------
# Stub scene
# ---------------------------------------------------------------------------


class _Entity:
    def write_body_link_pose_to_sim_index(self, body_poses, env_ids, body_ids):
        pass


class _Scene(dict):
    env_origins = torch.zeros(8, 3)


# ---------------------------------------------------------------------------
# Signature + module-constant pins
# ---------------------------------------------------------------------------

# The composition-contract hash renders a callable as its qualified name, so a
# changed default moves no frozen manager hash but silently re-points every
# caller that relies on omission.
_SIGNATURE_GOLDEN = {
    "collection_name": "'room_primitives'",
    "max_internal_walls": '0',
    "max_furniture": '0',
    "max_clutter": '0',
    "wall_height": '1.0',
    "door_width_max": '1.2',
    "span_max": '7.0',
    "max_span_sum": 'None',
    "clutter_wall_bias_prob": '0.0',
    "robot_spawn_inflation_cells": '1',
    "ceiling_entity_name": 'None',
    "p_ceil": '0.0',
    "ceiling_height_range": '(2.2, 2.9)',
    "tall_object_heights": 'None',
    "placement": 'None',
    "health_sink": 'None',
}


def test_generate_proc_room_defaults_pinned():
    params = inspect.signature(_proc_room.generate_proc_room).parameters
    got = {
        name: repr(p.default)
        for name, p in params.items()
        if p.default is not inspect.Parameter.empty
    }
    assert got == _SIGNATURE_GOLDEN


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
    """The slot-range constants track the palette build order by hand."""
    names = list(_proc_room.build_proc_room_collection_cfg().keys())
    for slots, prefix in (
        (_proc_room.WALL_LONG_SLOTS, "wall_long_"),
        (_proc_room.WALL_MED_SLOTS, "wall_med_"),
        (_proc_room.WALL_SHORT_SLOTS, "wall_short_"),
        (_proc_room.FURNITURE_SHELF_SLOTS, "furn_shelf_"),
        (_proc_room.FURNITURE_CABINET_SLOTS, "furn_cabinet_"),
        (_proc_room.CLUTTER_TALL_CYL_SLOTS, "clutter_tall_cyl_"),
    ):
        for slot in slots:
            assert names[slot].startswith(prefix), (
                f"slot {slot} is {names[slot]!r}, expected a {prefix!r} entry"
            )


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
    env = SimpleNamespace(num_envs=8, device="cpu", scene=_Scene(room_primitives=_Entity()))
    env._proc_room_difficulty = torch.full((8,), 4, dtype=torch.long)  # sparse rooms: BFS succeeds first try
    _proc_room.generate_proc_room(env, torch.arange(8))
    assert len(calls) == 1, f"ladder ran on solvable rooms ({len(calls)} rasters)"
