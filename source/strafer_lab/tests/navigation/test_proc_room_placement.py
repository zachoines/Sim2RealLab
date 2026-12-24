# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""CPU tests for the generator's placement levers.

That the park rank protects the columns within their own category, that the
mid-room column phase is additive and bounded away from the solvability seed,
and that the seed correction (``relocate_blocked_bfs_seed``) removes blocked
cells from the spawn pool.

No Kit / GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from types import SimpleNamespace

import pytest
import torch

from strafer_lab.tasks.navigation import strafer_env_cfg as _env_cfg
from strafer_lab.tasks.navigation.mdp import proc_room as _proc_room
from strafer_lab.tasks.navigation.mdp.commands import _PROC_ROOM_GRID_ORIGIN
from strafer_lab.tasks.navigation.mdp.proc_room import (
    BFS_SEED_CLEARANCE,
    CLUTTER_ORDINARY_SLOTS,
    CLUTTER_SLOTS,
    CLUTTER_TALL_CYL_SLOTS,
    FURNITURE_SLOTS,
    GRID_RES,
    GRID_SIZE,
    MID_ROOM_FURNITURE_WALL_CLEARANCE,
    OBJECT_SIZES,
    WALL_SLOTS,
    PlacementCfg,
    _free_space_components,
    _relocate_blocked_seeds,
    _rotated_aabb_half_extents,
    _xy_to_grid,
    column_protected_park_rank,
    generate_proc_room,
)
from strafer_lab.tasks.navigation.path_planner import PathPlanningError, plan_path


class _CaptureEntity:
    def __init__(self):
        self.body_poses = None
        self.root_pose = None

    def write_body_link_pose_to_sim_index(self, body_poses, env_ids, body_ids):
        self.body_poses = body_poses.clone()

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        self.root_pose = root_pose.clone()


class _StubScene:
    def __init__(self, entities, env_origins):
        self._entities = entities
        self.env_origins = env_origins

    def __getitem__(self, key):
        return self._entities[key]


def _make_env(num_envs, difficulty):
    entities = {"room_primitives": _CaptureEntity(), "ceiling": _CaptureEntity()}
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene=_StubScene(entities, torch.zeros(num_envs, 3)),
    )
    env._proc_room_difficulty = torch.full((num_envs,), difficulty, dtype=torch.long)
    return env, entities


def _run(seed=20260101, num_envs=8, difficulty=7, **kwargs):
    torch.manual_seed(seed)
    env, entities = _make_env(num_envs, difficulty)
    generate_proc_room(env, torch.arange(num_envs), **kwargs)
    return env, entities


def _digest(env, entities):
    """Output plus stream position."""
    h = hashlib.sha256()
    for t in (
        entities["room_primitives"].body_poses,
        env._proc_room_active_mask,
        env._proc_room_free_space,
        env._proc_room_spawn_pts,
        env._proc_room_spawn_count,
        env._proc_room_robot_spawn_pts,
        env._proc_room_robot_spawn_count,
        torch.rand(4),
    ):
        c = t.detach().cpu().contiguous()
        h.update(str(tuple(c.shape)).encode())
        h.update(str(c.dtype).encode())
        h.update(c.numpy().tobytes())
    return h.hexdigest()


def test_health_sink_does_not_perturb_generation():
    """The instrument observes; it must not move a pose or a draw."""
    without = _digest(*_run())
    sink = {}
    with_sink = _digest(*_run(health_sink=sink))
    assert without == with_sink
    assert sink["envs"] == 8
    assert sink["free_components"] >= 8


# ---------------------------------------------------------------------------
# Park rank
# ---------------------------------------------------------------------------


def test_column_protected_rank_reorders_within_clutter_only():
    rank = column_protected_park_rank()
    assert sorted(rank) == sorted(CLUTTER_SLOTS + FURNITURE_SLOTS)
    # Every ordinary clutter slot is parked before either column, and every
    # furniture slot after both — protection bounded by its own category.
    assert max(rank.index(s) for s in CLUTTER_ORDINARY_SLOTS) < min(rank.index(s) for s in CLUTTER_TALL_CYL_SLOTS)
    assert max(rank.index(s) for s in CLUTTER_TALL_CYL_SLOTS) < min(rank.index(s) for s in FURNITURE_SLOTS)


def test_unsolvable_rooms_strip_to_the_perimeter_and_stay_solvable():
    """Drive the ladder to exhaustion under the protected rank and confirm both
    the termination bound and that walls survive it."""
    env, _ = _run(
        num_envs=4,
        difficulty=7,
        span_max=4.0,
        placement=PlacementCfg(park_rank=column_protected_park_rank()),
    )
    assert env._proc_room_spawn_count.min() > 0
    assert env._proc_room_active_mask[:, WALL_SLOTS].any(dim=1).all()


# ---------------------------------------------------------------------------
# Mid-room columns
# ---------------------------------------------------------------------------

_COLUMNS = PlacementCfg(
    park_rank=column_protected_park_rank(),
    column_prob=1.0,
    column_count=2,
    relocate_blocked_bfs_seed=True,
)


def _column_presence(env):
    return env._proc_room_active_mask[:, list(CLUTTER_TALL_CYL_SLOTS)].any(dim=1)


@pytest.mark.parametrize("difficulty", (4, 5, 6, 7))
def test_column_phase_raises_mid_room_presence(difficulty):
    """The two tall cylinders are the last clutter slots, so without the phase
    only level 7 reaches them at all. The phase makes them a per-episode draw."""
    off, _ = _run(num_envs=32, difficulty=difficulty)
    on, _ = _run(num_envs=32, difficulty=difficulty, placement=_COLUMNS)
    assert _column_presence(on).float().mean() > _column_presence(off).float().mean()
    assert _column_presence(on).all()


def test_column_phase_is_a_probability_not_a_reorder():
    sink = {}
    _run(num_envs=256, difficulty=6, health_sink=sink,
         placement=PlacementCfg(column_prob=0.5, column_count=2))
    # 256 Bernoulli(0.5) draws: a five-sigma band is ~40 wide.
    assert 88 < sink["column_phase_fired"] < 168


def test_columns_clear_the_bfs_seed_and_stay_inside_the_room():
    """The radial law is bounded below by the seed clearance and above by the
    room inset, so no draw can enclose the solvability seed or leave the room."""
    env, entities = _run(num_envs=64, difficulty=7, placement=_COLUMNS)
    slots = list(CLUTTER_TALL_CYL_SLOTS)
    mask = env._proc_room_active_mask[:, slots]
    xy = entities["room_primitives"].body_poses[:, slots, :2]
    assert mask.any()
    half_diag = max(
        (OBJECT_SIZES[s, 0].item() ** 2 + OBJECT_SIZES[s, 1].item() ** 2) ** 0.5 / 2.0
        for s in slots
    )
    radius = xy[mask].norm(dim=-1)
    assert (radius - half_diag >= BFS_SEED_CLEARANCE - 1e-6).all()
    # Inside the room: the walls the generator built bound every column.
    wall_xy = entities["room_primitives"].body_poses[:, WALL_SLOTS, :2].abs()
    wall_mask = env._proc_room_active_mask[:, WALL_SLOTS]
    half_span = torch.where(wall_mask.unsqueeze(-1), wall_xy, torch.zeros_like(wall_xy))
    half_span = half_span.amax(dim=1)  # (B, 2)
    inside = (xy.abs() <= half_span.unsqueeze(1) + 1e-6) | ~mask.unsqueeze(-1)
    assert inside.all()


@pytest.mark.parametrize(("side", "seats"), ((2.2, False), (2.4, True)))
def test_column_phase_needs_a_band_between_the_seed_and_the_walls(side, seats):
    """A column's centre keeps 0.64 m from the room's (the seed clearance and its half-diagonal) and 0.5 m from the
    wall line, so a square room narrower than 2.28 m has no seat for one."""
    sink = {}
    _run(num_envs=16, health_sink=sink, placement=_COLUMNS, span_max=4.0, max_span_sum=2 * side)
    assert sink["column_phase_fired"] == 16
    assert (sink["placed_columns"] > 0) == seats


def test_column_phase_is_additive_not_a_displacement():
    """The phase gives the ordinary scatter its own budget back: at level 4 the
    same four leading clutter slots are still the ones attempted, and the
    columns arrive on top of them rather than in place of two."""
    env, _ = _run(num_envs=32, difficulty=4, placement=_COLUMNS)
    active = env._proc_room_active_mask
    assert active[:, CLUTTER_TALL_CYL_SLOTS].all()
    assert not active[:, CLUTTER_ORDINARY_SLOTS[4:]].any()
    assert active[:, CLUTTER_ORDINARY_SLOTS[:4]].sum(dim=1).max() == 4


def test_column_phase_off_draws_nothing():
    """``column_prob`` at zero draws nothing: a placement carrying the park
    rank and a zero-probability column knob is byte-identical to one carrying
    the park rank alone."""
    rank_only = _digest(*_run(placement=PlacementCfg(park_rank=column_protected_park_rank())))
    knob_off = _digest(
        *_run(placement=PlacementCfg(park_rank=column_protected_park_rank(),
                                     column_prob=0.0, column_count=2))
    )
    assert rank_only == knob_off


def test_column_phase_off_places_no_mid_room_column():
    """The off arm (`prob=0.0`) never runs the phase, so it is the clean
    no-mid-room-column baseline the D4 A/B differences against. The two tall
    cylinders may still reach the room by ordinary scatter at level 7, but the
    phase's own promotion counter must read zero."""
    sink = {}
    _run(num_envs=32, difficulty=7, health_sink=sink,
         placement=PlacementCfg(column_prob=0.0, column_count=2))
    assert sink["column_phase_fired"] == 0


# ---------------------------------------------------------------------------
# BFS seed correction
# ---------------------------------------------------------------------------


def test_relocate_blocked_seeds_finds_the_nearest_free_cell():
    free = torch.zeros(1, 9, 9, dtype=torch.bool)
    free[0, 4, 7] = True   # distance 3
    free[0, 6, 4] = True   # distance 2 — the nearest
    cells, moved = _relocate_blocked_seeds(free, torch.tensor([[4, 4]]))
    assert moved.tolist() == [True]
    assert cells.tolist() == [[6, 4]]


def test_relocate_blocked_seeds_leaves_a_free_seed_alone():
    free = torch.ones(2, 9, 9, dtype=torch.bool)
    start = torch.tensor([[4, 4], [1, 2]])
    cells, moved = _relocate_blocked_seeds(free, start)
    assert not moved.any()
    assert torch.equal(cells, start)


def test_relocate_blocked_seeds_keeps_a_sealed_env_seeded():
    """With no free cell anywhere the seed must stay put — the unconditional
    seed write is what keeps the reachable count non-zero."""
    free = torch.zeros(1, 9, 9, dtype=torch.bool)
    cells, moved = _relocate_blocked_seeds(free, torch.tensor([[4, 4]]))
    assert not moved.any()
    assert cells.tolist() == [[4, 4]]


def test_relocate_blocked_seeds_breaks_ties_row_major():
    """Equidistant free cells resolve on flattened cell order (argmin), so the
    correction is deterministic and draw-free. (4,6) and (6,4) are both
    distance 2 from (4,4); the lower flat index 4·9+6 < 6·9+4 wins."""
    free = torch.zeros(1, 9, 9, dtype=torch.bool)
    free[0, 4, 6] = True
    free[0, 6, 4] = True
    cells, moved = _relocate_blocked_seeds(free, torch.tensor([[4, 4]]))
    assert moved.tolist() == [True]
    assert cells.tolist() == [[4, 6]]


def _blocked_spawn_cells(env):
    """Spawn points whose own grid cell is not free — the hazard the seed
    correction closes."""
    pts = env._proc_room_spawn_pts
    counts = env._proc_room_spawn_count
    origin = -GRID_SIZE * GRID_RES / 2.0
    idx = ((pts - origin) / GRID_RES).long().clamp(0, GRID_SIZE - 1)
    valid = torch.arange(pts.shape[1]).unsqueeze(0) < counts.unsqueeze(1)
    free = env._proc_room_free_space
    b = torch.arange(pts.shape[0]).unsqueeze(1).expand_as(idx[..., 0])
    return int((~free[b, idx[..., 0], idx[..., 1]] & valid).sum())


def test_seed_correction_clears_blocked_cells_from_the_spawn_pool():
    """``_gpu_bfs`` marks its seed reachable free or not, so a grid-blocked room
    centre puts a cell inside an obstacle into the pool the robot, the goal and
    the planner endpoints all draw from."""
    enclosed = dict(
        wall_height=2.7, door_width_max=2.0, span_max=7.5, max_span_sum=13.4,
        clutter_wall_bias_prob=0.3, robot_spawn_inflation_cells=1,
    )
    sink = {}
    off, _ = _run(num_envs=64, difficulty=7, **enclosed)
    on, _ = _run(num_envs=64, difficulty=7, health_sink=sink, **enclosed,
                 placement=PlacementCfg(relocate_blocked_bfs_seed=True))
    assert _blocked_spawn_cells(off) > 0, "no blocked seed in this batch — test is vacuous"
    assert _blocked_spawn_cells(on) == 0
    assert sink["bfs_seed_relocated"] > 0


# ---------------------------------------------------------------------------
# Health sink
# ---------------------------------------------------------------------------


def test_health_sink_reports_placement_and_park_counts():
    sink = {}
    env, _ = _run(num_envs=32, difficulty=7, span_max=4.0, health_sink=sink,
                  placement=_COLUMNS)
    active = env._proc_room_active_mask
    assert sink["envs"] == 32
    assert sink["column_phase_fired"] == 32
    assert sink["placed_columns"] == 64
    # Parks are what the ladder took back off the pre-ladder placement.
    assert sink["parked_clutter"] == sink["placed_clutter"] - int(active[:, CLUTTER_ORDINARY_SLOTS].sum())
    assert sink["parked_furniture"] == (
        sink["placed_furniture"] - int(active[:, FURNITURE_SLOTS].sum())
    )
    assert sink["ladder_passes"] > 0, "tight rooms did not exercise the ladder"
    assert sink["spawn_count_min"] > 0


def test_free_space_components_label_hand_built_grids():
    """Sizes, count and share on grids whose components are countable by eye."""
    grids = torch.zeros(4, GRID_SIZE, GRID_SIZE, dtype=torch.bool)
    # 0: a 3x3 block and a disjoint 2x2 block.
    grids[0, 1:4, 1:4] = True
    grids[0, 10:12, 10:12] = True
    # 1: everything free. 2: nothing free. 3: one cell.
    grids[1] = True
    grids[3, 5, 5] = True

    count, share = _free_space_components(grids)
    assert count.tolist() == [2, 1, 0, 1]
    assert share[0].item() == pytest.approx(9 / 13)
    assert share[1].item() == pytest.approx(1.0)
    assert share[2].item() == 0.0  # no free cells: reported, never NaN
    assert share[3].item() == pytest.approx(1.0)


def test_free_space_components_are_eight_connected_like_the_bfs():
    """Corner-touching blocks are one component — the BFS floods through the
    diagonal, so a 4-neighbour count would report reachable space as split."""
    grid = torch.zeros(1, GRID_SIZE, GRID_SIZE, dtype=torch.bool)
    grid[0, 1:3, 1:3] = True
    grid[0, 3:5, 3:5] = True  # touches the first block only at (2,2)-(3,3)
    count, share = _free_space_components(grid)
    assert count.tolist() == [1]
    assert share[0].item() == pytest.approx(1.0)


def test_free_space_components_partition_the_bfs_reachable_set():
    """The BFS floods exactly one whole component: subtract its reachable set
    and the component count drops by exactly one.

    Needs the seed correction — ``_gpu_bfs`` marks its seed reachable free or
    not, so an uncorrected blocked centre floods out of a cell no component
    owns and the subtraction splits a component instead of removing it."""
    env, _ = _run(num_envs=64, difficulty=7, **_ENCLOSED_KW,
                  placement=PlacementCfg(relocate_blocked_bfs_seed=True))
    free = env._proc_room_free_space
    zeros = torch.zeros(free.shape[0])
    seeds = torch.stack(_xy_to_grid(zeros, zeros), dim=-1)
    seeds, _ = _relocate_blocked_seeds(free, seeds)
    reachable = _proc_room._gpu_bfs(free, seeds)

    count_all, _ = _free_space_components(free)
    count_rest, _ = _free_space_components(free & ~reachable)
    assert torch.equal(count_rest, count_all - 1)


def test_health_sink_reports_free_space_fragmentation():
    """The counters read the shipped room, batch-summed.

    Tight rooms so the retry ladder fires: the grid the counters must read is
    the one left after the ladder parks objects, not the first pass."""
    sink = {}
    enclosed = {**_ENCLOSED_KW, "span_max": 4.0}
    env, _ = _run(num_envs=64, difficulty=7, health_sink=sink, **enclosed,
                  placement=_COLUMNS)
    assert sink["ladder_passes"] > 0, "tight rooms did not exercise the ladder"
    count, share = _free_space_components(env._proc_room_free_space)
    assert sink["envs"] == 64
    assert sink["free_components"] == int(count.sum())
    assert sink["free_multi_component_envs"] == int((count > 1).sum())
    assert sink["free_largest_share_sum"] == pytest.approx(float(share.sum()))
    assert sink["free_largest_share_min"] == pytest.approx(float(share.min()))
    assert sink["free_multi_component_envs"] > 0, (
        "no fragmented room in this batch — test is vacuous"
    )
    assert 0.0 < sink["free_largest_share_min"] <= 1.0
    assert sink["free_largest_share_sum"] <= sink["envs"]


# ---------------------------------------------------------------------------
# The corner-rule flood (PlacementCfg.corner_rule_flood)
# ---------------------------------------------------------------------------

_CORNER_RULE = PlacementCfg(relocate_blocked_bfs_seed=True, corner_rule_flood=True)
_FOUR_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _four_connected_from(free, seed):
    """The cells orthogonal steps reach from ``seed`` on one grid, the seed counted free as the flood counts it."""
    grid = free.clone()
    grid[seed] = True
    reached = torch.zeros_like(grid)
    reached[seed] = True
    frontier = [seed]
    while frontier:
        r, c = frontier.pop()
        for dr, dc in _FOUR_STEPS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < grid.shape[0] and 0 <= cc < grid.shape[1] and grid[rr, cc] and not reached[rr, cc]:
                reached[rr, cc] = True
                frontier.append((rr, cc))
    return reached


def _four_connected_count(free):
    """The 4-connected components of one grid's free cells, by repeated orthogonal floods."""
    left, count = free.clone(), 0
    while left.any():
        seed = tuple(int(v) for v in left.nonzero()[0])
        left &= ~_four_connected_from(left, seed)
        count += 1
    return count


def _random_grids(seed, num_envs=8):
    gen = torch.Generator().manual_seed(seed)
    grids = torch.cat([torch.rand(num_envs, GRID_SIZE, GRID_SIZE, generator=gen) > t for t in (0.3, 0.45, 0.55)])
    seeds = torch.randint(0, GRID_SIZE, (grids.shape[0], 2), generator=gen)
    return grids, seeds


def test_corner_rule_flood_is_the_seeds_four_connected_component():
    """With A*'s corner rule a diagonal step adds nothing an orthogonal path does not reach, so the flood is the seed's
    4-connected component: the set within which A* plans between any two cells. Random seeds, some blocked."""
    grids, seeds = _random_grids(20261220)
    reached = _proc_room._gpu_bfs(grids, seeds, corner_rule=True)
    for b in range(grids.shape[0]):
        seed = (int(seeds[b, 0]), int(seeds[b, 1]))
        assert torch.equal(reached[b], _four_connected_from(grids[b], seed)), f"grid {b}"


def test_corner_rule_flood_steps_diagonally_only_past_a_free_orthogonal_cell():
    """Two free cells meeting at a corner: the 3x3 flood crosses whether or not a cell beside the step is free, the
    corner-rule flood only where one is, as A* steps."""
    grid = torch.zeros(2, GRID_SIZE, GRID_SIZE, dtype=torch.bool)
    grid[:, 2, 2] = True
    grid[:, 3, 3] = True
    grid[1, 2, 3] = True  # env 1: one orthogonal cell beside the step is free
    seeds = torch.tensor([[2, 2], [2, 2]])
    flood_3x3 = _proc_room._gpu_bfs(grid, seeds)
    corner = _proc_room._gpu_bfs(grid, seeds, corner_rule=True)
    assert flood_3x3[:, 3, 3].tolist() == [True, True]
    assert corner[:, 3, 3].tolist() == [False, True]
    # In one pass, so the step is the diagonal one, not the orthogonal path through (2, 3): a 4-neighbour kernel, or a
    # rule that wants both orthogonal cells free, reaches the same set in more passes and fails here.
    one_pass = _proc_room._gpu_bfs(grid, seeds, max_iterations=1, corner_rule=True)
    assert one_pass[:, 3, 3].tolist() == [False, True]


def test_corner_rule_components_are_four_connected():
    """With the corner rule the labeller counts 4-connected components, the sets the corner-rule flood fills."""
    grid = torch.zeros(1, GRID_SIZE, GRID_SIZE, dtype=torch.bool)
    grid[0, 1:3, 1:3] = True
    grid[0, 3:5, 3:5] = True  # touches the first block only at (2,2)-(3,3)
    assert _free_space_components(grid, corner_rule=True)[0].tolist() == [2]
    grids, _ = _random_grids(20261221, num_envs=2)
    count, _ = _free_space_components(grids, corner_rule=True)
    assert count.tolist() == [_four_connected_count(grids[b]) for b in range(grids.shape[0])]


def test_corner_rule_flood_partitions_the_corner_rule_components():
    """The corner-rule flood fills exactly one corner-rule component: subtract it and the count drops by one."""
    env, _ = _run(num_envs=64, difficulty=7, **_ENCLOSED_KW, placement=_CORNER_RULE)
    free = env._proc_room_free_space
    zeros = torch.zeros(free.shape[0])
    seeds, _ = _relocate_blocked_seeds(free, torch.stack(_xy_to_grid(zeros, zeros), dim=-1))
    reachable = _proc_room._gpu_bfs(free, seeds, corner_rule=True)
    count_all, _ = _free_space_components(free, corner_rule=True)
    count_rest, _ = _free_space_components(free & ~reachable, corner_rule=True)
    assert torch.equal(count_rest, count_all - 1)


def _unplannable_pool_pairs(placement, seed=20261220, num_envs=32, targets=16):
    """Pairs (the pool's first point, up to ``targets`` others) A* cannot plan, over one batch of enclosed rooms."""
    env, _ = _run(seed=seed, num_envs=num_envs, difficulty=7, **_ENCLOSED_KW, placement=placement)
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


def test_every_pair_the_corner_rule_flood_joins_plans():
    """The 3x3 flood puts cells A* cannot reach into the spawn pool, so some pool pairs have no plan; the corner-rule
    flood's pool plans between every pair. On a batch whose ladder runs, so the ladder's flood makes the pool."""
    flood_3x3 = PlacementCfg(relocate_blocked_bfs_seed=True)
    assert _unplannable_pool_pairs(flood_3x3) > 0, "no unplannable pair under the 3x3 flood: the batch shows nothing"
    assert _unplannable_pool_pairs(_CORNER_RULE) == 0


@pytest.mark.parametrize("seed", (7, 86))
def test_a_room_with_no_ladder_pass_plans_every_pool_pair(seed):
    """One room, no ladder pass, so the generator's first flood makes the pool: it follows the field too."""
    sink = {}
    _run(seed=seed, num_envs=1, difficulty=7, health_sink=sink, **_ENCLOSED_KW, placement=_CORNER_RULE)
    assert sink["ladder_passes"] == 0
    flood_3x3 = PlacementCfg(relocate_blocked_bfs_seed=True)
    assert _unplannable_pool_pairs(flood_3x3, seed=seed, num_envs=1, targets=64) > 0, "the room shows nothing"
    assert _unplannable_pool_pairs(_CORNER_RULE, seed=seed, num_envs=1, targets=64) == 0


def test_only_the_enclosed_placement_floods_by_the_corner_rule():
    """Off by default; on in the enclosed room's placement; the open-top room's term passes no placement."""
    assert PlacementCfg().corner_rule_flood is False
    assert _env_cfg._ENCLOSED_PLACEMENT.corner_rule_flood is True
    assert _env_cfg._GENERATE_PROC_ROOM_ENCLOSED.params["placement"] == _env_cfg._ENCLOSED_PLACEMENT
    assert "placement" not in _env_cfg._GENERATE_PROC_ROOM.params


def test_health_sink_counts_corner_rule_components_under_the_corner_rule():
    sink = {}
    env, _ = _run(num_envs=64, difficulty=7, health_sink=sink, **{**_ENCLOSED_KW, "span_max": 4.0},
                  placement=PlacementCfg(relocate_blocked_bfs_seed=True, corner_rule_flood=True,
                                         column_prob=1.0, column_count=2))
    count, share = _free_space_components(env._proc_room_free_space, corner_rule=True)
    assert sink["free_components"] == int(count.sum())
    assert sink["free_multi_component_envs"] == int((count > 1).sum())
    assert sink["free_largest_share_sum"] == pytest.approx(float(share.sum()))


# ---------------------------------------------------------------------------
# Mid-room furniture
# ---------------------------------------------------------------------------

_ENCLOSED_KW = dict(
    wall_height=2.7, door_width_max=2.0, span_max=7.5, max_span_sum=13.4,
    clutter_wall_bias_prob=0.3, robot_spawn_inflation_cells=1,
    tall_object_heights={"shelf": 2.0, "cabinet": 2.1, "tall_cyl": 1.8},
)


def _yaw_of(poses, b, slot):
    return 2.0 * math.atan2(poses[b, slot, 5].item(), poses[b, slot, 6].item())

def _mid_room(q):
    return dataclasses.replace(_env_cfg._ENCLOSED_PLACEMENT, mid_room_furniture_prob=q)


def _room_half_extents(poses, active, b):
    """The room's half spans from its perimeter walls: the vertical walls stand at x = ±w/2, the horizontal at
    y = ±h/2."""
    half_w = half_h = 0.0
    for slot in WALL_SLOTS:
        if active[b, slot]:
            if abs(math.sin(_yaw_of(poses, b, slot))) > 0.5:
                half_w = max(half_w, abs(poses[b, slot, 0].item()))
            else:
                half_h = max(half_h, abs(poses[b, slot, 1].item()))
    return half_w, half_h


def _clearances_by_room(env, entities):
    """Per room, each placed furniture piece's rotated footprint's distance to the nearest wall's inner face, with its
    yaw."""
    poses, active = entities["room_primitives"].body_poses, env._proc_room_active_mask
    rooms = []
    for b in range(poses.shape[0]):
        half_w, half_h = _room_half_extents(poses, active, b)
        room = []
        for slot in FURNITURE_SLOTS:
            if active[b, slot]:
                yaw = _yaw_of(poses, b, slot)
                hx, hy = _rotated_aabb_half_extents(OBJECT_SIZES[slot, 0].item(), OBJECT_SIZES[slot, 1].item(), yaw)
                face = min(half_w - 0.075 - abs(poses[b, slot, 0].item()) - hx,
                           half_h - 0.075 - abs(poses[b, slot, 1].item()) - hy)
                room.append((face, yaw))
        rooms.append(room)
    return rooms


def _furniture_wall_clearances(env, entities):
    """Each placed furniture piece's rotated footprint's distance to the nearest wall's inner face, with its yaw."""
    return [piece for room in _clearances_by_room(env, entities) for piece in room]


@pytest.mark.parametrize("difficulty", (1, 4, 7))
def test_mid_room_furniture_unset_or_at_zero_draws_nothing(difficulty):
    """Unset or at 0 the lever draws no coin, so the room and the stream are those of the enclosed placement with the
    lever unset."""
    base = _digest(*_run(num_envs=16, difficulty=difficulty, placement=_mid_room(None), **_ENCLOSED_KW))
    assert _digest(*_run(num_envs=16, difficulty=difficulty, placement=_mid_room(0.0), **_ENCLOSED_KW)) == base


def test_mid_room_furniture_draws_no_coin_on_the_open_field():
    """Open-field levels already scatter furniture at a random yaw; the lever leaves them, and their stream, alone."""
    base = _digest(*_run(num_envs=16, difficulty=1, placement=_mid_room(None), **_ENCLOSED_KW))
    assert _digest(*_run(num_envs=16, difficulty=1, placement=_mid_room(0.5), **_ENCLOSED_KW)) == base


@pytest.mark.parametrize("max_span_sum", (13.4, 7.0))
def test_mid_room_furniture_keeps_its_footprint_off_every_wall_at_any_yaw(max_span_sum):
    """At 1 every placed piece stands mid-room: its rotated footprint at least the clearance off every wall face,
    at yaws other than the four wall-flush ones. The smaller rooms are too narrow for a long piece at some yaws."""
    clearances = _furniture_wall_clearances(*_run(num_envs=64, difficulty=7, placement=_mid_room(1.0),
                                                  **{**_ENCLOSED_KW, "max_span_sum": max_span_sum}))
    assert len(clearances) > 64
    assert min(face for face, _ in clearances) >= MID_ROOM_FURNITURE_WALL_CLEARANCE - 1e-5
    off_axis = [yaw for _, yaw in clearances if abs(math.sin(2.0 * yaw)) > 0.1]
    assert len(off_axis) > len(clearances) // 2


def test_without_the_lever_furniture_stands_flush_against_a_wall():
    clearances = _furniture_wall_clearances(*_run(num_envs=64, difficulty=7, placement=_mid_room(None),
                                                  **_ENCLOSED_KW))
    assert clearances and max(abs(face) for face, _ in clearances) < 1e-5


def test_mid_room_furniture_is_a_coin_per_piece():
    """One coin per piece. At level 3 each walled room attempts two pieces with no clutter, and a wall-flush piece
    always seats, so the coins that chose mid-room are the pieces placed mid-room plus the pieces left unplaced (the
    ladder parks none, checked).
    - Over 2,048 pieces their share lies within an alpha = 1e-6 band of q (half-width 0.050); a true share 0.1 away
      from q falls inside it with probability below 1e-5.
    - The rooms with exactly one coin heads are Binomial(1024, 2q(1 - q)), within an alpha = 1e-6 band (half-width
      77 rooms around 430). A coin shared by a room's two pieces gives no such room."""
    q, num_envs = 0.3, 1024
    sink = {}
    env, entities = _run(seed=20261222, num_envs=num_envs, difficulty=3, placement=_mid_room(q), health_sink=sink,
                         **_ENCLOSED_KW)
    rooms = _clearances_by_room(env, entities)
    clearances = [piece for room in rooms for piece in room]
    n = 2 * num_envs
    mid = sum(face >= MID_ROOM_FURNITURE_WALL_CLEARANCE - 1e-5 for face, _ in clearances)
    flush = sum(abs(face) < 1e-5 for face, _ in clearances)
    assert mid + flush == len(clearances) == sink["placed_furniture"] and sink["parked_furniture"] == 0
    heads = mid + (n - len(clearances))
    assert abs(heads / n - q) <= 4.891638 * math.sqrt(q * (1 - q) / n), (heads, mid, n)
    one_heads = sum(
        sum(face >= MID_ROOM_FURNITURE_WALL_CLEARANCE - 1e-5 for face, _ in room) + (2 - len(room)) == 1
        for room in rooms
    )
    p_one = 2 * q * (1 - q)
    assert abs(one_heads - num_envs * p_one) <= 4.891638 * math.sqrt(num_envs * p_one * (1 - p_one)), one_heads


def test_mid_room_furniture_does_not_interpenetrate_placed_furniture():
    """The overlap reject applies to mid-room pieces: no two placed pieces' rotated footprints overlap."""
    env, entities = _run(num_envs=64, difficulty=7, placement=_mid_room(1.0), **_ENCLOSED_KW)
    poses, active = entities["room_primitives"].body_poses, env._proc_room_active_mask
    for b in range(poses.shape[0]):
        boxes = []
        for slot in FURNITURE_SLOTS:
            if active[b, slot]:
                hx, hy = _rotated_aabb_half_extents(OBJECT_SIZES[slot, 0].item(), OBJECT_SIZES[slot, 1].item(),
                                                    _yaw_of(poses, b, slot))
                boxes.append((poses[b, slot, 0].item(), poses[b, slot, 1].item(), hx, hy))
        for i, (x1, y1, hx1, hy1) in enumerate(boxes):
            for x2, y2, hx2, hy2 in boxes[i + 1:]:
                assert not (abs(x1 - x2) < hx1 + hx2 - 2e-3 and abs(y1 - y2) < hy1 + hy2 - 2e-3), (b, x1, y1)


def test_mid_room_furniture_clears_the_bfs_seed():
    """No mid-room footprint comes within the seed clearance of the room centre, where the flood starts."""
    env, entities = _run(num_envs=64, difficulty=7, placement=_mid_room(1.0), **_ENCLOSED_KW)
    poses, active = entities["room_primitives"].body_poses, env._proc_room_active_mask
    gaps = []
    for b in range(poses.shape[0]):
        for slot in FURNITURE_SLOTS:
            if active[b, slot]:
                hx, hy = _rotated_aabb_half_extents(OBJECT_SIZES[slot, 0].item(), OBJECT_SIZES[slot, 1].item(),
                                                    _yaw_of(poses, b, slot))
                gaps.append(math.hypot(poses[b, slot, 0].item(), poses[b, slot, 1].item()) - math.hypot(hx, hy))
    assert gaps and min(gaps) >= BFS_SEED_CLEARANCE - 1e-5


def test_mid_room_furniture_leaves_the_ladder_little_to_park():
    """With every piece mid-room in dense rooms the retry ladder parks no furniture and under a fifth of the clutter:
    the seed keep-out leaves the flood its room."""
    sink = {}
    _run(num_envs=64, difficulty=7, placement=_mid_room(1.0), health_sink=sink, **_ENCLOSED_KW)
    assert sink["placed_furniture"] > 64 and sink["parked_furniture"] == 0
    assert sink["parked_clutter"] <= 0.2 * sink["placed_clutter"], (sink["parked_clutter"], sink["placed_clutter"])


def test_only_the_enclosed_placement_places_furniture_mid_room():
    """Off by default; on in the enclosed room's placement (whose term passes it, and the open-top room's none, as the
    corner-rule test checks)."""
    assert PlacementCfg().mid_room_furniture_prob is None
    assert _env_cfg._ENCLOSED_PLACEMENT.mid_room_furniture_prob > 0.0


@pytest.fixture(autouse=True)
def _object_sizes_immutable():
    before = hashlib.sha256(_proc_room.OBJECT_SIZES.numpy().tobytes()).hexdigest()
    yield
    after = hashlib.sha256(_proc_room.OBJECT_SIZES.numpy().tobytes()).hexdigest()
    assert after == before, "OBJECT_SIZES was mutated during the test"
