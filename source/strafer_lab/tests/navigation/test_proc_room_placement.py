# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""CPU tests of where the generator places things, what the retry ladder parks, and which cells its flood reaches.

Every room is built with the arguments of the tasks' ``generate_room`` term, but for the ones a test names.

No Kit / GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from strafer_lab.tasks.navigation import strafer_env_cfg as _env_cfg
from strafer_lab.tasks.navigation.mdp import proc_room as _proc_room
from strafer_lab.tasks.navigation.mdp.commands import _PROC_ROOM_GRID_ORIGIN
from strafer_lab.tasks.navigation.mdp.events import randomize_proc_room_difficulty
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
    PARK_ORDER,
    WALL_SLOTS,
    _free_space_components,
    _relocate_blocked_seeds,
    _rotated_aabb_half_extents,
    _xy_to_grid,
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


def _run(seed=20260101, num_envs=8, difficulty=7, **overrides):
    torch.manual_seed(seed)
    env, entities = _make_env(num_envs, difficulty)
    generate_proc_room(env, torch.arange(num_envs), **{**_env_cfg._GENERATE_PROC_ROOM.params, **overrides})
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


def test_health_sink_does_not_perturb_generation():
    """The instrument observes; it must not move a pose or a draw."""
    without = _digest(*_run())
    sink = {}
    with_sink = _digest(*_run(health_sink=sink))
    assert without == with_sink
    assert sink["envs"] == 8
    assert sink["free_components"] >= 8


# ---------------------------------------------------------------------------
# Park order
# ---------------------------------------------------------------------------


def test_the_park_order_protects_the_columns_within_clutter_only():
    assert sorted(PARK_ORDER) == sorted(CLUTTER_SLOTS + FURNITURE_SLOTS)
    # Every ordinary clutter slot is parked before either column, and every
    # furniture slot after both — protection bounded by its own category.
    order = PARK_ORDER.index
    assert max(map(order, CLUTTER_ORDINARY_SLOTS)) < min(map(order, CLUTTER_TALL_CYL_SLOTS))
    assert max(map(order, CLUTTER_TALL_CYL_SLOTS)) < min(map(order, FURNITURE_SLOTS))


def test_the_ladder_parks_past_the_clutter_and_leaves_the_walls():
    """Rooms of 2.5 m a side drive the ladder through the clutter to the columns and the furniture."""
    sink = {}
    env, _ = _run(num_envs=4, span_max=4.0, max_span_sum=5.0, health_sink=sink)
    assert sink["parked_clutter"] > 0 and sink["parked_columns"] > 0 and sink["parked_furniture"] > 0
    assert sink["bfs_failed"] == 0
    assert env._proc_room_active_mask[:, WALL_SLOTS].any(dim=1).all()


def test_a_room_that_stays_blocked_loses_every_object_and_is_counted(monkeypatch):
    """No room has this many reachable cells, so the ladder runs to its end."""
    monkeypatch.setattr(_proc_room, "MIN_REACHABLE_CELLS", GRID_SIZE**2 + 1)
    sink = {}
    env, _ = _run(num_envs=4, health_sink=sink)
    assert sink["bfs_failed"] == 4
    assert not env._proc_room_active_mask[:, FURNITURE_SLOTS + CLUTTER_SLOTS].any()
    assert env._proc_room_active_mask[:, WALL_SLOTS].any(dim=1).all()


# ---------------------------------------------------------------------------
# Mid-room columns
# ---------------------------------------------------------------------------


def _column_presence(env):
    return env._proc_room_active_mask[:, list(CLUTTER_TALL_CYL_SLOTS)].any(dim=1)


@pytest.mark.parametrize("difficulty", (4, 5, 6, 7))
def test_column_phase_puts_a_column_in_every_level(difficulty):
    """The two tall cylinders are the last clutter slots, so without the phase only level 7 reaches them at all."""
    off, _ = _run(num_envs=32, difficulty=difficulty, column_prob=0.0)
    on, _ = _run(num_envs=32, difficulty=difficulty, column_prob=1.0)
    assert bool(_column_presence(off).any()) == (difficulty == 7)
    assert _column_presence(on).all()


def test_the_column_phase_runs_by_its_probability():
    sink = {}
    _run(num_envs=256, difficulty=6, health_sink=sink, column_prob=0.5)
    # 256 Bernoulli(0.5) draws: a five-sigma band is ~40 wide.
    assert 88 < sink["column_phase_fired"] < 168


def test_columns_clear_the_bfs_seed_and_stay_inside_the_room():
    """The radial law is bounded below by the seed clearance and above by the
    room inset, so no draw can enclose the solvability seed or leave the room."""
    env, entities = _run(num_envs=64, column_prob=1.0)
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
    _run(num_envs=16, health_sink=sink, column_prob=1.0, span_max=4.0, max_span_sum=2 * side)
    assert sink["column_phase_fired"] == 16
    assert (sink["placed_columns"] > 0) == seats


def test_column_phase_is_additive_not_a_displacement():
    """The phase gives the ordinary scatter its own budget back: at level 4 the
    same four leading clutter slots are still the ones attempted, and the
    columns arrive on top of them rather than in place of two."""
    env, _ = _run(num_envs=32, difficulty=4, column_prob=1.0)
    active = env._proc_room_active_mask
    assert active[:, CLUTTER_TALL_CYL_SLOTS].all()
    assert not active[:, CLUTTER_ORDINARY_SLOTS[4:]].any()
    assert active[:, CLUTTER_ORDINARY_SLOTS[:4]].sum(dim=1).max() == 4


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
    """``_gpu_bfs`` marks its seed reachable free or not, so without the
    correction a grid-blocked room centre puts a cell inside an obstacle into the
    pool the robot, the goal and the planner endpoints all draw from."""
    sink = {}
    env, _ = _run(num_envs=64, health_sink=sink)
    assert sink["bfs_seed_relocated"] > 0, "no blocked seed in this batch — test is vacuous"
    assert _blocked_spawn_cells(env) == 0


# ---------------------------------------------------------------------------
# Health sink
# ---------------------------------------------------------------------------


def test_health_sink_reports_placement_and_park_counts():
    sink = {}
    env, _ = _run(num_envs=32, span_max=4.0, health_sink=sink, column_prob=1.0)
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


def test_health_sink_reports_free_space_fragmentation():
    """The counters read the shipped room, batch-summed.

    Tight rooms so the retry ladder fires: the grid the counters must read is
    the one left after the ladder parks objects, not the first pass."""
    sink = {}
    env, _ = _run(num_envs=64, health_sink=sink, span_max=4.0)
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
# The flood: A*'s moves, its corner rule among them
# ---------------------------------------------------------------------------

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
    reached = _proc_room._gpu_bfs(grids, seeds)
    for b in range(grids.shape[0]):
        seed = (int(seeds[b, 0]), int(seeds[b, 1]))
        assert torch.equal(reached[b], _four_connected_from(grids[b], seed)), f"grid {b}"


def test_corner_rule_flood_steps_diagonally_only_past_a_free_orthogonal_cell():
    """Two free cells meeting at a corner: the flood crosses only where a cell beside the step is free, as A* steps."""
    grid = torch.zeros(2, GRID_SIZE, GRID_SIZE, dtype=torch.bool)
    grid[:, 2, 2] = True
    grid[:, 3, 3] = True
    grid[1, 2, 3] = True  # env 1: one orthogonal cell beside the step is free
    seeds = torch.tensor([[2, 2], [2, 2]])
    assert _proc_room._gpu_bfs(grid, seeds)[:, 3, 3].tolist() == [False, True]
    # In one pass, so the step is the diagonal one, not the orthogonal path through (2, 3): a 4-neighbour kernel, or a
    # rule that wants both orthogonal cells free, reaches the same set in more passes and fails here.
    one_pass = _proc_room._gpu_bfs(grid, seeds, max_iterations=1)
    assert one_pass[:, 3, 3].tolist() == [False, True]


def test_free_space_components_are_four_connected():
    """The labeller counts 4-connected components, the sets the flood fills."""
    grid = torch.zeros(1, GRID_SIZE, GRID_SIZE, dtype=torch.bool)
    grid[0, 1:3, 1:3] = True
    grid[0, 3:5, 3:5] = True  # touches the first block only at (2,2)-(3,3)
    assert _free_space_components(grid)[0].tolist() == [2]
    grids, _ = _random_grids(20261221, num_envs=2)
    count, _ = _free_space_components(grids)
    assert count.tolist() == [_four_connected_count(grids[b]) for b in range(grids.shape[0])]


def test_the_flood_fills_exactly_one_component():
    """Subtract the flood's reachable set and the component count drops by one."""
    env, _ = _run(num_envs=64)
    free = env._proc_room_free_space
    zeros = torch.zeros(free.shape[0])
    seeds, _ = _relocate_blocked_seeds(free, torch.stack(_xy_to_grid(zeros, zeros), dim=-1))
    reachable = _proc_room._gpu_bfs(free, seeds)
    count_all, _ = _free_space_components(free)
    count_rest, _ = _free_space_components(free & ~reachable)
    assert torch.equal(count_rest, count_all - 1)


def _unplannable_pool_pairs():
    """Pairs (the pool's first point, up to ``targets`` others) A* cannot plan, over one batch of rooms."""
    num_envs, targets = 32, 16
    env, _ = _run(seed=20261220, num_envs=num_envs)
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


def test_every_pair_the_flood_joins_plans(monkeypatch):
    """The flood's pool plans between every pair, where a 3x3 dilation would put cells A* cannot reach into it. On a
    batch whose ladder runs, so the ladder's flood makes the pool."""
    assert _unplannable_pool_pairs() == 0
    monkeypatch.setattr(_proc_room, "_corner_rule_dilate", lambda values, vias: F.max_pool2d(values, 3, 1, 1))
    assert _unplannable_pool_pairs() > 0, "no unplannable pair under the 3x3 flood: the batch shows nothing"


# ---------------------------------------------------------------------------
# Mid-room furniture
# ---------------------------------------------------------------------------


def _yaw_of(poses, b, slot):
    return 2.0 * math.atan2(poses[b, slot, 5].item(), poses[b, slot, 6].item())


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


@pytest.mark.parametrize("max_span_sum", (13.4, 7.0))
def test_mid_room_furniture_keeps_its_footprint_off_every_wall_at_any_yaw(max_span_sum):
    """At 1 every placed piece stands mid-room: its rotated footprint at least the clearance off every wall face,
    at yaws other than the four wall-flush ones. The smaller rooms are too narrow for a long piece at some yaws."""
    clearances = _furniture_wall_clearances(*_run(num_envs=64, mid_room_furniture_prob=1.0,
                                                  max_span_sum=max_span_sum))
    assert len(clearances) > 64
    assert min(face for face, _ in clearances) >= MID_ROOM_FURNITURE_WALL_CLEARANCE - 1e-5
    off_axis = [yaw for _, yaw in clearances if abs(math.sin(2.0 * yaw)) > 0.1]
    assert len(off_axis) > len(clearances) // 2


def test_furniture_not_placed_mid_room_stands_flush_against_a_wall():
    clearances = _furniture_wall_clearances(*_run(num_envs=64, mid_room_furniture_prob=0.0))
    assert clearances and max(abs(face) for face, _ in clearances) < 1e-5


def test_mid_room_furniture_is_a_coin_per_piece(monkeypatch):
    """One coin per piece. Each room here attempts two pieces with no clutter, and a wall-flush piece always seats, so
    the coins that chose mid-room are the pieces placed mid-room plus the pieces left unplaced (the ladder parks none,
    checked).
    - Over 2,048 pieces their share lies within an alpha = 1e-6 band of q (half-width 0.050); a true share 0.1 away
      from q falls inside it with probability below 1e-5.
    - The rooms with exactly one coin heads are Binomial(1024, 2q(1 - q)), within an alpha = 1e-6 band (half-width
      77 rooms around 430). A coin shared by a room's two pieces gives no such room."""
    q, num_envs = 0.3, 1024
    sink = {}
    monkeypatch.setitem(_proc_room.LEVEL_OBJECTS, 4, (2, 0))
    env, entities = _run(seed=20261222, num_envs=num_envs, difficulty=4, mid_room_furniture_prob=q, health_sink=sink)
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
    env, entities = _run(num_envs=64, mid_room_furniture_prob=1.0)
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
    env, entities = _run(num_envs=64, mid_room_furniture_prob=1.0)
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
    _run(num_envs=64, mid_room_furniture_prob=1.0, health_sink=sink)
    assert sink["placed_furniture"] > 64 and sink["parked_furniture"] == 0
    assert sink["parked_clutter"] <= 0.2 * sink["placed_clutter"], (sink["parked_clutter"], sink["placed_clutter"])


@pytest.fixture(autouse=True)
def _object_sizes_immutable():
    before = hashlib.sha256(_proc_room.OBJECT_SIZES.numpy().tobytes()).hexdigest()
    yield
    after = hashlib.sha256(_proc_room.OBJECT_SIZES.numpy().tobytes()).hexdigest()
    assert after == before, "OBJECT_SIZES was mutated during the test"
