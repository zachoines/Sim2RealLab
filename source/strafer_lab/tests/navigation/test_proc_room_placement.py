# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""CPU tests of how many pieces a level brings, what the retry ladder takes back, and which part of the free floor the
spawn points come from.

Every room is built with the arguments of the tasks' ``generate_room`` term, but for the ones a test names.

No Kit / GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import hashlib
from itertools import chain, product, repeat
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from strafer_lab.tasks.navigation import strafer_env_cfg as _env_cfg
from strafer_lab.tasks.navigation.mdp import proc_room as _proc_room
from strafer_lab.tasks.navigation.mdp.commands import _PROC_ROOM_GRID_ORIGIN
from strafer_lab.tasks.navigation.mdp.events import randomize_proc_room_difficulty
from strafer_lab.tasks.navigation.mdp.proc_room import (
    CLUTTER,
    COLUMNS,
    FURNITURE,
    GRID_RES,
    GRID_SIZE,
    SLOTS,
    WALLS,
    _corner_rule_dilate,
    _corner_rule_vias,
    _largest_free_part,
    generate_proc_room,
)
from strafer_lab.tasks.navigation.path_planner import PathPlanningError, plan_path


class _CaptureEntity:
    def write_body_link_pose_to_sim_index(self, body_poses, env_ids, body_ids):
        self.body_poses = body_poses.clone()

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        self.root_pose = root_pose.clone()


class _StubScene(dict):
    env_origins = torch.zeros(96, 3)


def _run(seed=20260101, num_envs=8, difficulty=7, **overrides):
    torch.manual_seed(seed)
    scene = _StubScene(room_primitives=_CaptureEntity(), ceiling=_CaptureEntity())
    env = SimpleNamespace(num_envs=num_envs, device="cpu", scene=scene)
    env._proc_room_difficulty = torch.full((num_envs,), difficulty, dtype=torch.long)
    generate_proc_room(env, torch.arange(num_envs), **{**_env_cfg._GENERATE_PROC_ROOM.params, **overrides})
    return env


def _standing(env, pieces):
    """(B,) how many of ``pieces`` stand in each room."""
    return sum(env._proc_room_active_mask[:, SLOTS[piece.name]].any(dim=1).long() for piece in pieces)


# ---------------------------------------------------------------------------
# The levels
# ---------------------------------------------------------------------------


def test_a_reset_draws_the_levels_of_the_table_and_leaves_the_other_envs():
    torch.manual_seed(20261224)
    env = SimpleNamespace(num_envs=256, device="cpu", _proc_room_difficulty=torch.full((256,), -1))
    params = _env_cfg._RANDOMIZE_PROC_ROOM_DIFFICULTY.params
    randomize_proc_room_difficulty(env, torch.arange(0, 256, 2), **params)  # misses a level with p < 1e-15
    assert set(env._proc_room_difficulty[::2].tolist()) == set(_proc_room.LEVEL_OBJECTS)
    assert (env._proc_room_difficulty[1::2] == -1).all()


@pytest.mark.parametrize("level", (-1, 0, 3, 8))
def test_a_level_outside_the_table_builds_no_room(level):
    with pytest.raises(KeyError):
        _run(num_envs=1, difficulty=level)


@pytest.mark.parametrize(("level", "furniture", "clutter"), ((4, 4, 4), (5, 4, 8), (6, 6, 12), (7, 8, 14)))
def test_a_level_brings_its_pieces_and_one_column(level, furniture, clutter):
    env = _run(num_envs=64, difficulty=level)
    assert _standing(env, COLUMNS).max() == 1
    assert _standing(env, FURNITURE).max() == furniture
    assert _standing(env, CLUTTER).max() == clutter


def test_a_side_that_no_wall_can_close_builds_no_room():
    """Of the walls that can be 2.5 m long there are two, for the two stretches beside a door."""
    with pytest.raises(ValueError, match=r"no wall left .* 2\.500 m"):
        _run(num_envs=1, span_max=4.0, max_span_sum=5.0)


class _Door:
    """A room's random stream where no piece is drawn: the door's side, place and width, the last two as shares."""

    def __init__(self, side, place, width):
        self.side, self.place, self.width = side, place, width

    def randrange(self, sides):
        return self.side

    def random(self):
        return self.place

    def uniform(self, low, high):
        return low + self.width * (high - low)


def test_a_wall_is_left_for_every_stretch(monkeypatch):
    """Doors on every side, at every place and of every width, the ends included, in rooms of the least, the largest and
    the capped spans. With one wall less of any length some stretch would have none."""
    params = _env_cfg._GENERATE_PROC_ROOM.params
    least, most, cap = 4.0, params["span_max"], params["max_span_sum"]
    spans = [(least, least), (least, most), (most, least), (most, cap - most), (cap - most, most), (cap / 2, cap / 2)]
    cases = list(product(spans, range(4), [k / 20 for k in range(21)], [k / 4 for k in range(5)]))
    for pieces in ("FURNITURE", "COLUMNS", "CLUTTER"):
        monkeypatch.setattr(_proc_room, pieces, [])
    for start in range(0, len(cases), 96):
        batch = cases[start:start + 96]
        asked = torch.tensor([span for span, *_ in batch])
        shares = chain(((asked - least) / (most - least)).unbind(1), repeat(torch.zeros(len(batch))))
        doors = iter([_Door(*door) for _, *door in batch])
        monkeypatch.setattr(torch, "rand", lambda *_, shares=shares, **__: next(shares))
        monkeypatch.setattr(_proc_room, "random", SimpleNamespace(Random=lambda _, doors=doors: next(doors)))
        env = _run(num_envs=len(batch))
        assert (_standing(env, WALLS) == 5).all()
        centers = env.scene["room_primitives"].body_poses[..., :2].abs() * env._proc_room_active_mask[..., None]
        assert torch.allclose(2.0 * centers.amax(1), asked, atol=1e-5), "the rooms are not of the spans asked for"


# ---------------------------------------------------------------------------
# The retry ladder
# ---------------------------------------------------------------------------


def test_the_ladder_parks_past_the_clutter_and_leaves_the_walls(monkeypatch):
    """Rooms of 4 m a side that have to keep 4 m2 drive it through the clutter to the columns and the furniture."""
    monkeypatch.setattr(_proc_room, "MIN_REACHABLE_CELLS", 400)
    sink = {}
    env = _run(num_envs=16, span_max=4.0, health_sink=sink)
    assert sink["parked_clutter"] > 0 and sink["parked_columns"] > 0 and sink["parked_furniture"] > 0
    assert sink["bfs_failed"] == 0
    assert (_standing(env, WALLS) > 0).all()


def test_a_room_that_stays_blocked_loses_every_piece_and_is_counted(monkeypatch):
    """No room has this many reachable cells, so the ladder runs to its end."""
    monkeypatch.setattr(_proc_room, "MIN_REACHABLE_CELLS", GRID_SIZE**2 + 1)
    sink = {}
    env = _run(num_envs=4, health_sink=sink)
    assert sink["bfs_failed"] == 4
    assert (_standing(env, FURNITURE + CLUTTER + COLUMNS) == 0).all()
    assert (_standing(env, WALLS) > 0).all()


# ---------------------------------------------------------------------------
# Health sink
# ---------------------------------------------------------------------------


def _digest(env):
    """Output plus stream position."""
    h = hashlib.sha256()
    for t in (
        env.scene["room_primitives"].body_poses,
        env._proc_room_active_mask,
        env._proc_room_free_space,
        env._proc_room_spawn_pts,
        env._proc_room_spawn_count,
        env._proc_room_robot_spawn_pts,
        env._proc_room_robot_spawn_count,
        torch.rand(4),
    ):
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def test_health_sink_does_not_perturb_generation():
    """The instrument observes; it must not move a pose or a draw."""
    assert _digest(_run()) == _digest(_run(health_sink={}))


def test_health_sink_counts_each_piece_once(monkeypatch):
    """What was placed is what stands without the ladder, and what was parked is what the ladder took of it. In tight
    rooms that have to keep 4 m2, so that it takes some."""
    sink = {}
    monkeypatch.setattr(_proc_room, "MIN_REACHABLE_CELLS", 400)
    env = _run(num_envs=32, span_max=4.0, health_sink=sink)
    monkeypatch.setattr(_proc_room, "MIN_REACHABLE_CELLS", 0)
    before = _run(num_envs=32, span_max=4.0)
    assert sink["envs"] == 32 and sink["ladder_passes"] > 0 and sink["spawn_count_min"] > 0
    for name, pieces in (("furniture", FURNITURE), ("clutter", CLUTTER), ("columns", COLUMNS)):
        placed, left = int(_standing(before, pieces).sum()), int(_standing(env, pieces).sum())
        assert (sink[f"placed_{name}"], sink[f"parked_{name}"]) == (placed, placed - left)


def test_health_sink_reports_free_space_fragmentation():
    """The counters read the shipped room, batch-summed.

    Tight rooms so the retry ladder fires: the grid the counters must read is
    the one left after the ladder parks pieces, not the first pass."""
    sink = {}
    env = _run(num_envs=64, health_sink=sink, span_max=4.0)
    assert sink["ladder_passes"] > 0, "tight rooms did not exercise the ladder"
    _, count, share = _largest_free_part(env._proc_room_free_space)
    assert sink["free_components"] == int(count.sum())
    assert sink["free_multi_component_envs"] == int((count > 1).sum())
    assert sink["free_largest_share_sum"] == pytest.approx(float(share.sum()))
    assert sink["free_largest_share_min"] == pytest.approx(float(share.min()))
    assert sink["free_multi_component_envs"] > 0, "no fragmented room in this batch: the test shows nothing"


# ---------------------------------------------------------------------------
# The free floor: connected by A*'s moves, its corner rule among them
# ---------------------------------------------------------------------------


def _four_connected_parts(free):
    """The 4-connected components of one grid's free cells, by repeated orthogonal floods."""
    left, parts = free.clone(), []
    while left.any():
        part = torch.zeros_like(free)
        frontier = [tuple(left.nonzero()[0].tolist())]
        while frontier:
            r, c = frontier.pop()
            if 0 <= r < free.shape[0] and 0 <= c < free.shape[1] and left[r, c]:
                left[r, c], part[r, c] = False, True
                frontier += [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        parts.append(part)
    return parts


def test_the_free_parts_of_hand_built_grids():
    """Sizes, count and share on grids whose components are countable by eye."""
    grids = torch.zeros(4, GRID_SIZE, GRID_SIZE, dtype=torch.bool)
    # 0: a 3x3 block and a disjoint 2x2 block.
    grids[0, 1:4, 1:4] = True
    grids[0, 10:12, 10:12] = True
    # 1: everything free. 2: nothing free. 3: one cell.
    grids[1] = True
    grids[3, 5, 5] = True

    largest, count, share = _largest_free_part(grids)
    assert largest.sum(dim=(1, 2)).tolist() == [9, GRID_SIZE**2, 0, 1]
    assert largest[0, 1:4, 1:4].all()
    assert count.tolist() == [2, 1, 0, 1]
    assert share.tolist() == pytest.approx([9 / 13, 1.0, 0.0, 1.0])  # nothing free: 0, never NaN


def test_the_largest_free_part_is_four_connected():
    """With A*'s corner rule a diagonal step adds nothing an orthogonal path does not reach, so the parts are the
    4-connected components: the sets within which A* plans between any two cells."""
    gen = torch.Generator().manual_seed(20261220)
    grids = torch.cat([torch.rand(2, GRID_SIZE, GRID_SIZE, generator=gen) > t for t in (0.3, 0.45, 0.55)])
    largest, count, share = _largest_free_part(grids)
    for b, grid in enumerate(grids):
        parts = _four_connected_parts(grid)
        most = max(int(part.sum()) for part in parts)
        assert int(count[b]) == len(parts) > 1
        assert any(torch.equal(largest[b], part) for part in parts if part.sum() == most), f"grid {b}"
        assert float(share[b]) == pytest.approx(most / int(grid.sum()))


def test_the_largest_free_part_follows_a_winding_floor_to_its_end():
    grid = torch.zeros(1, GRID_SIZE, GRID_SIZE, dtype=torch.bool)
    grid[0, ::2] = True  # every other row, joined at alternate ends: one path of 3,239 cells
    grid[0, 1:-1:4, -1] = grid[0, 3:-1:4, 0] = True
    largest, count, _ = _largest_free_part(grid)
    assert torch.equal(largest, grid) and count.tolist() == [1]


def test_a_label_steps_diagonally_only_past_a_free_orthogonal_cell():
    """Two free cells meeting at a corner belong together only where a cell beside the step is free, as A* steps."""
    free = torch.zeros(2, 1, GRID_SIZE, GRID_SIZE)
    free[:, 0, 2, 2] = free[:, 0, 3, 3] = 1.0
    free[1, 0, 2, 3] = 1.0  # env 1: one orthogonal cell beside the step is free
    label = torch.zeros_like(free)
    label[:, 0, 3, 3] = 1.0
    # In one step: a 4-neighbour kernel, or a rule that wants both orthogonal cells free, does not reach (2, 2).
    assert _corner_rule_dilate(label, _corner_rule_vias(free))[:, 0, 2, 2].tolist() == [0.0, 1.0]


def _unplannable_pool_pairs():
    """Pairs (the pool's first point, up to ``targets`` others) A* cannot plan, over 96 rooms."""
    num_envs, targets, sink = 96, 16, {}
    env = _run(seed=20261220, num_envs=num_envs, health_sink=sink)
    assert sink["ladder_passes"] > 0, "the ladder did not run: its last pass does not make the pool here"
    failures = 0
    for b in range(num_envs):
        pool = env._proc_room_spawn_pts[b, : int(env._proc_room_spawn_count[b])].numpy()
        step = max(1, (len(pool) - 1) // targets)
        for goal in pool[1:][::step][:targets]:
            try:
                plan_path(pool[0], goal, env._proc_room_free_space[b].numpy(), grid_res=GRID_RES,
                          grid_origin_xy=_PROC_ROOM_GRID_ORIGIN, discretization_m=0.05)
            except PathPlanningError:
                failures += 1
    return failures


def test_every_pair_of_the_pool_plans(monkeypatch):
    """A 3x3 dilation would put cells A* cannot reach into the pool."""
    assert _unplannable_pool_pairs() == 0
    monkeypatch.setattr(_proc_room, "_corner_rule_dilate", lambda values, vias: F.max_pool2d(values, 3, 1, 1))
    assert _unplannable_pool_pairs() > 0, "no unplannable pair under the 3x3 dilation: the batch shows nothing"
