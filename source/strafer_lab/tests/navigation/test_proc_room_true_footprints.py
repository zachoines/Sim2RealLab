"""The generator's true-footprint raster and the clearance its grid is inflated by.

With ``PlacementCfg.true_footprints`` a cell is occupied when its closed square touches an object's own footprint, and
with ``PlacementCfg.clearance_m`` a cell is free when its centre is at least that far from every occupied cell's square.
The raster is checked against an independent one (each cell's square clipped to the footprint's polygon), and the
blocked cells against the offsets written out here.

No Kit, no GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from strafer_lab.tasks.navigation import composed_env_cfg as _composed
from strafer_lab.tasks.navigation import strafer_env_cfg as _env_cfg
from strafer_lab.tasks.navigation.mdp import proc_room as _proc_room
from strafer_lab.tasks.navigation.mdp.proc_room import GRID_RES, GRID_SIZE, NUM_OBJECTS, PlacementCfg

_ORIGIN = -GRID_SIZE * GRID_RES / 2.0
_CPU = torch.device("cpu")

# The offsets, in cells, a cell is blocked at under a 0.25 m clearance. The cell three straight steps away is not among
# them: its centre is at exactly 0.25 m, and it has to stay free on every machine.
_BLOCKED_AT_025 = {
    (-2, -2), (-2, -1), (-2, 0), (-2, 1), (-2, 2),
    (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
    (0, -2), (0, -1), (0, 0), (0, 1), (0, 2),
    (1, -2), (1, -1), (1, 0), (1, 1), (1, 2),
    (2, -2), (2, -1), (2, 0), (2, 1), (2, 2),
}


def _blocked_offsets(clearance_m, device=_CPU):
    """Which cells one occupied cell blocks, read through ``_inflate_obstacles``."""
    occupancy = torch.zeros(1, GRID_SIZE, GRID_SIZE, device=device)
    occupancy[0, 40, 40] = 1.0
    free = _proc_room._inflate_obstacles(occupancy, clearance_m)[0].cpu().numpy()
    return {(int(r) - 40, int(c) - 40) for r, c in np.argwhere(~free)}


def _gap_to_square(offset, point=(0.0, 0.0)):
    """Metres from a point, in cells from a cell's centre, to the square of the cell at ``offset``."""
    return GRID_RES * math.hypot(*(max(abs(o - p) - 0.5, 0.0) for o, p in zip(offset, point)))


def test_the_enclosed_clearance_blocks_exactly_these_cells():
    clearance = _env_cfg._ENCLOSED_PLACEMENT.clearance_m
    assert clearance == 0.25
    assert _blocked_offsets(clearance) == _BLOCKED_AT_025
    assert _gap_to_square((3, 0)) == pytest.approx(clearance, abs=1e-12)
    if torch.cuda.is_available():
        kernel = _proc_room._clearance_kernel(torch.device("cuda:0"), clearance).cpu()
        assert torch.equal(kernel, _proc_room._clearance_kernel(_CPU, clearance))


def test_unset_the_clearance_keeps_the_disc():
    disc = {(r, c) for r in range(-3, 4) for c in range(-3, 4) if r * r + c * c <= 9}
    assert _blocked_offsets(None) == disc and len(disc) == 29


def test_a_step_between_free_centres_keeps_the_clearance():
    """The planner takes a step to a neighbouring cell untested, because the free grid already answers for it: over
    every occupied offset that leaves both ends free, the nearest point of the step is at least 0.25 m away."""
    least = math.inf
    for end in ((1, 0), (0, 1), (1, 1), (1, -1)):
        for r in range(-6, 7):
            for c in range(-6, 7):
                if (r, c) in _BLOCKED_AT_025 or (r - end[0], c - end[1]) in _BLOCKED_AT_025:
                    continue
                least = min(least, min(_gap_to_square((r, c), (t * end[0], t * end[1]))
                                       for t in np.linspace(0.0, 1.0, 201)))
    assert least == pytest.approx(0.25, abs=1e-9)


# --- the raster ------------------------------------------------------------------------------------------------------


def _clip(polygon, axis, limit, keep_below):
    """A convex polygon cut by an axis-aligned half-plane."""
    out = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        inside_a, inside_b = ((p[axis] <= limit) == keep_below or p[axis] == limit for p in (a, b))
        if inside_a:
            out.append(a)
        if inside_a != inside_b:
            t = (limit - a[axis]) / (b[axis] - a[axis])
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def _independent_raster(x, y, yaw, size, is_round):
    """The cells a footprint touches: its polygon clipped to each cell's square, or for a disc the distance from its
    centre to the nearest point of the square."""
    marked = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    reach = math.hypot(size[0], size[1]) / 2.0
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(x + u * c - v * s, y + u * s + v * c)
               for u, v in ((-size[0] / 2, -size[1] / 2), (size[0] / 2, -size[1] / 2),
                            (size[0] / 2, size[1] / 2), (-size[0] / 2, size[1] / 2))]
    lo_r, hi_r = (int(math.floor((x + d - _ORIGIN) / GRID_RES)) for d in (-reach - GRID_RES, reach + GRID_RES))
    lo_c, hi_c = (int(math.floor((y + d - _ORIGIN) / GRID_RES)) for d in (-reach - GRID_RES, reach + GRID_RES))
    for r in range(max(lo_r, 0), min(hi_r, GRID_SIZE - 1) + 1):
        for col in range(max(lo_c, 0), min(hi_c, GRID_SIZE - 1) + 1):
            x0, y0 = _ORIGIN + r * GRID_RES, _ORIGIN + col * GRID_RES
            if is_round:
                nearest = (min(max(x, x0), x0 + GRID_RES), min(max(y, y0), y0 + GRID_RES))
                marked[r, col] = math.hypot(nearest[0] - x, nearest[1] - y) <= size[0] / 2.0
                continue
            polygon = corners
            for axis, limit, below in ((0, x0, False), (0, x0 + GRID_RES, True), (1, y0, False),
                                       (1, y0 + GRID_RES, True)):
                polygon = _clip(polygon, axis, limit, below) if polygon else polygon
            marked[r, col] = bool(polygon)
    return marked


def _poses(xy_yaw):
    """(1, N, 7) poses from (x, y, yaw) rows, XYZW."""
    poses = torch.zeros(1, len(xy_yaw), 7)
    for j, (x, y, yaw) in enumerate(xy_yaw):
        poses[0, j, 0], poses[0, j, 1] = x, y
        poses[0, j, 5], poses[0, j, 6] = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
    return poses


def _raster(poses, active, sizes, is_round):
    """The tree's raster without a room around it."""
    n = poses.shape[0]
    span = torch.full((n,), 6.0)
    return _proc_room._build_occupancy_grid(poses, active, sizes, span, span, _CPU, torch.zeros(n, dtype=torch.long),
                                            is_round)


def test_the_raster_marks_the_true_footprint_of_every_palette_slot():
    """Every slot, at random positions and yaws, against the independent raster; and it is tighter than the box."""
    rng = np.random.default_rng(20261223)
    sizes = _proc_room.OBJECT_SIZES
    cells = {"true": 0, "box": 0}
    for slot in range(NUM_OBJECTS):
        for _ in range(4):
            x, y = rng.uniform(-2.5, 2.5, 2)
            poses = _poses([(x, y, rng.uniform(-math.pi, math.pi))])
            size, is_round = sizes[slot:slot + 1], _proc_room.OBJECT_IS_ROUND[slot:slot + 1]
            active = torch.ones(1, 1, dtype=torch.bool)
            got = _raster(poses, active, size, is_round)[0].numpy() > 0.5
            yaw = 2.0 * math.atan2(float(poses[0, 0, 5]), float(poses[0, 0, 6]))
            want = _independent_raster(float(poses[0, 0, 0]), float(poses[0, 0, 1]), yaw, size[0].double().tolist(),
                                       bool(is_round[0]))
            np.testing.assert_array_equal(got, want, err_msg=f"slot {slot} at yaw {yaw}")
            box = _raster(poses, active, size, None)[0].numpy() > 0.5
            assert (box | ~got).all(), f"slot {slot}: the footprint leaves its own box"
            cells["true"] += int(got.sum())
            cells["box"] += int(box.sum())
    assert cells["true"] < 0.8 * cells["box"]


def test_a_disc_that_only_touches_a_cell_marks_it():
    """A cell's square is closed: a disc of no radius on the corner four cells share touches all four."""
    got = _raster(_poses([(0.0, 0.0, 0.0)]), torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 3),
                  torch.tensor([True]))
    assert {(int(r), int(c)) for r, c in np.argwhere(got[0].numpy() > 0.5)} == {(39, 39), (39, 40), (40, 39), (40, 40)}


def test_the_raster_unions_active_objects_and_skips_parked_ones():
    rows = [(0.03, 0.02, 0.4), (0.33, 0.12, 1.1), (-1.5, 1.2, 0.0)]
    slots = [_proc_room.FURNITURE_SLOTS[6], _proc_room.CLUTTER_SLOTS[4], _proc_room.FURNITURE_SLOTS[0]]
    sizes, is_round = _proc_room.OBJECT_SIZES[slots], _proc_room.OBJECT_IS_ROUND[slots]
    poses = _poses(rows)
    alone = [_raster(poses, torch.tensor([[i == j for i in range(3)]]), sizes, is_round) for j in range(3)]
    both = _raster(poses, torch.tensor([[True, True, False]]), sizes, is_round)
    assert torch.equal(both, torch.maximum(alone[0], alone[1]))
    assert float(torch.minimum(alone[0], alone[1]).sum()) > 0.0  # the two overlap, so the union is a real one


def test_sizes_and_shapes_can_differ_per_env():
    """One slot, a box in one env and a disc of another size in the next: each env's grid is its own object's."""
    poses = _poses([(0.21, -0.13, 0.7)]).repeat(2, 1, 1)
    sizes = torch.tensor([[[0.8, 0.6, 0.4]], [[0.3, 0.3, 0.4]]])
    is_round = torch.tensor([[False], [True]])
    active = torch.ones(2, 1, dtype=torch.bool)
    got = _raster(poses, active, sizes, is_round)
    for b in range(2):
        assert torch.equal(got[b], _raster(poses[b:b + 1], active[b:b + 1], sizes[b], is_round[b])[0])
    assert not torch.equal(got[0], got[1])


def test_the_shape_table_matches_the_palette():
    """``OBJECT_IS_ROUND`` and the radius rule against the spawners the palette builds, open-top and enclosed."""
    for variant in (_composed.StraferNavCfg_RLNoCamSubgoal_Robust, _composed.StraferNavCfg_RLDepthSubgoal_Robust):
        spawns = [obj.spawn for obj in variant().scene.room_primitives.rigid_objects.values()]
        assert len(spawns) == NUM_OBJECTS
        for slot, spawn in enumerate(spawns):
            size = _proc_room.OBJECT_SIZES[slot]
            if bool(_proc_room.OBJECT_IS_ROUND[slot]):
                assert spawn.radius == pytest.approx(size[0].item() / 2.0) and size[0] == size[1], slot
            else:
                assert type(spawn).__name__ == "CuboidCfg", slot
                assert spawn.size[:2] == pytest.approx(size[:2].tolist()), slot
    assert int(_proc_room.OBJECT_IS_ROUND.sum()) == 10


# --- the generator ---------------------------------------------------------------------------------------------------


class _Entity:
    def write_body_link_pose_to_sim_index(self, body_poses, env_ids, body_ids):
        self.poses = body_poses.clone()

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        pass


class _Scene(dict):
    env_origins = torch.zeros(16, 3)


def _rooms(seed, **placement):
    """Sixteen rooms with the enclosed arguments, the placement's fields replaced by ``placement``."""
    params = dict(_env_cfg._GENERATE_PROC_ROOM_ENCLOSED.params)
    params["placement"] = dataclasses.replace(params["placement"], **placement)
    torch.manual_seed(seed)
    env = SimpleNamespace(num_envs=16, device="cpu", scene=_Scene(room_primitives=_Entity(), ceiling=_Entity()))
    env._proc_room_difficulty = torch.randint(4, 8, (16,))
    _proc_room.generate_proc_room(env, torch.arange(16), **params)
    env.regenerate = lambda ids: _proc_room.generate_proc_room(env, torch.tensor(ids), **params)
    return env


@pytest.mark.parametrize("placement", ({}, {"true_footprints": False, "clearance_m": None}))
def test_the_env_keeps_the_grid_its_free_space_came_from(placement):
    """After a reset of every env, and after one of a few, in any order, which leaves the others' grids alone."""
    env = _rooms(20261223, **placement)
    clearance = env._proc_room_clearance_m
    assert clearance == ({"clearance_m": 0.25} | placement)["clearance_m"]
    first = env._proc_room_occupancy.clone()
    assert first.dtype == torch.bool and first.any()
    assert torch.equal(_proc_room._inflate_obstacles(first.float(), clearance), env._proc_room_free_space)
    env.regenerate([11, 3, 7])
    occupancy = env._proc_room_occupancy
    assert torch.equal(_proc_room._inflate_obstacles(occupancy.float(), clearance), env._proc_room_free_space)
    assert torch.nonzero((occupancy != first).flatten(1).any(dim=1)).flatten().tolist() == [3, 7, 11]


def test_the_two_fields_change_the_grid_and_not_the_placement():
    """With no room failing its solvability check, the same seed poses the same objects, and the true footprints leave
    more floor free."""
    shipped, unset = _rooms(20261225), _rooms(20261225, true_footprints=False, clearance_m=None)
    same = (shipped._proc_room_active_mask == unset._proc_room_active_mask).all(dim=1)
    assert same.sum() >= 8
    poses, before = shipped.scene["room_primitives"].poses, unset.scene["room_primitives"].poses
    assert torch.equal(poses[same], before[same])
    free, free_before = shipped._proc_room_free_space, unset._proc_room_free_space
    assert not (free_before & ~free)[same].any()
    assert int(free[same].sum()) > 1.05 * int(free_before[same].sum())


@pytest.mark.parametrize("value", (0.0, -0.1, 0.31, float("nan"), True, "0.25"))
def test_a_bad_clearance_is_refused(value):
    with pytest.raises(ValueError, match="clearance_m"):
        PlacementCfg(clearance_m=value)


def test_both_fields_default_off():
    assert PlacementCfg().true_footprints is False and PlacementCfg().clearance_m is None
