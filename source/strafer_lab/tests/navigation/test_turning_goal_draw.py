"""The subgoal command's goal draw.

With probability ``turning_goal_prob`` the goal is the most-turning of ``turning_goal_candidates`` planned candidates;
otherwise it is the first of the spawn pool's shuffled points, far enough from the robot, that plans. These tests run
the command against an env stand-in holding real rooms (the depth stacks' generator arguments) and a robot on its spawn
pool.

A frozen digest pins the depth stacks' draw and both random streams on those rooms. It hashes only what is exact on
every CPU kernel family (the paths, goals, turning, lookahead and stream positions, not the float32 arc or command), and
it also pins the rooms themselves and the planner: a diff is a change to the draw, the room or the planner, not a test
to update.

No Kit, no GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import copy
import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from strafer_lab.tasks.navigation import composed_env_cfg as _composed
from strafer_lab.tasks.navigation import strafer_env_cfg as _env_cfg
from strafer_lab.tasks.navigation.mdp import commands as _commands
from strafer_lab.tasks.navigation.mdp import proc_room as _proc_room
from strafer_lab.tasks.navigation.mdp.commands import (
    _PROC_ROOM_GRID_ORIGIN,
    GRID_RES,
    SubgoalCommand,
    SubgoalCommandCfg,
)
from strafer_lab.tasks.navigation.mdp.proc_room import PLANNER_CLEARANCE_M
from strafer_lab.tasks.navigation.path_planner import PathPlanningError, plan_path, total_turning

_NUM_ENVS = 16
_RESETS = 3


class _Entity:
    def write_body_link_pose_to_sim_index(self, body_poses, env_ids, body_ids):
        pass

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        pass


class _Scene(dict):
    def __init__(self, entities, env_origins):
        super().__init__(entities)
        self.env_origins = env_origins


def _env(seed, num_envs=_NUM_ENVS):
    """An env stand-in: the robot's root pose as the command reads it, spread env origins, and the levels 4-7."""
    torch.manual_seed(seed)
    root = torch.zeros(num_envs, 3)
    robot = SimpleNamespace(
        is_initialized=True,
        data=SimpleNamespace(root_pos_w=wp.from_torch(root), root_lin_vel_b=wp.from_torch(torch.zeros(num_envs, 3))),
    )
    i = torch.arange(num_envs, dtype=torch.float32)
    origins = torch.stack([i * 10.0 - 35.0, i * -7.5 + 12.0, torch.zeros(num_envs)], dim=-1)
    scene = _Scene({"robot": robot, "room_primitives": _Entity(), "ceiling": _Entity()}, origins)
    env = SimpleNamespace(num_envs=num_envs, device="cpu", scene=scene)
    env._proc_room_difficulty = torch.randint(4, 8, (num_envs,))
    return env, root


def _new_rooms(env, root, ids=None):
    """Generate the envs' rooms (every env's by default) with the tasks' arguments and put each robot on a point of
    its robot pool."""
    ids = torch.arange(env.num_envs) if ids is None else torch.tensor(ids)
    _proc_room.generate_proc_room(env, ids, **dict(_env_cfg._GENERATE_PROC_ROOM.params))
    pick = (torch.rand(len(ids)) * env._proc_room_robot_spawn_count[ids].clamp(min=1).float()).long()
    root[ids, :2] = env._proc_room_robot_spawn_pts[ids, pick] + env.scene.env_origins[ids, :2]


def _cfg(**kwargs):
    return SubgoalCommandCfg(asset_name="robot", min_goal_distance=2.0, debug_vis=False, **kwargs)


def _feed(h, t):
    c = torch.as_tensor(t).detach().cpu().contiguous()
    h.update(str(tuple(c.shape)).encode())
    h.update(str(c.dtype).encode())
    h.update(c.numpy().tobytes())


def _draw_digest(cfg, seed):
    """The command's reset output over ``_RESETS`` resets of fresh rooms, and both random streams' positions after."""
    env, root = _env(seed)
    term = cfg.class_type(cfg, env)
    h = hashlib.sha256()
    for _ in range(_RESETS):
        _new_rooms(env, root)
        term.reset(env_ids=list(range(env.num_envs)))
        cursor = term.path_cursor
        for t in (cursor.paths, cursor.path_len, term._goal_local, term._path_fallback, term._path_turning,
                  term._lookahead):
            _feed(h, t)
    _feed(h, torch.rand(4))
    _feed(h, term._np_rng.random(4))
    return h.hexdigest()


@pytest.mark.parametrize("pool", (12, 4))
def test_the_plain_draw_tries_at_most_its_attempts_in_order_and_falls_back_to_the_last(monkeypatch, pool):
    """A planner that never plans: the draw tries the shuffled candidates in order, at most ``max_goal_attempts`` of
    them, and returns no path with the last candidate it tried as the goal."""
    calls = []

    def no_plan(start, goal, **kwargs):
        calls.append(tuple(goal))
        raise _commands.PathPlanningError("no path")

    monkeypatch.setattr(_commands, "plan_path", no_plan)
    env, _ = _env(20261226, num_envs=2)
    term = SubgoalCommand(_cfg(), env)
    candidates = np.arange(2.0 * pool).reshape(pool, 2)
    shuffled = np.arange(pool)[::-1].copy()
    path, goal = term._plan_goal(np.zeros(2), candidates, shuffled, room={})
    tried = shuffled[: term.cfg.max_goal_attempts]
    assert calls == [tuple(candidates[i]) for i in tried]
    assert path is None and np.array_equal(goal, candidates[tried[-1]])


# ---------------------------------------------------------------------------
# The turning goal draw
# ---------------------------------------------------------------------------


class _Spy(SubgoalCommand):
    """Records each goal draw's inputs and result, and the numpy stream's state before and after it."""

    def _plan_goal(self, start, candidates, shuffled, room):
        before = copy.deepcopy(self._np_rng.bit_generator.state)
        path, goal = super()._plan_goal(start, candidates, shuffled, room)
        self.draws.append((start.copy(), candidates.copy(), shuffled.copy(), room, path, goal.copy()))
        self.states.append((before, copy.deepcopy(self._np_rng.bit_generator.state)))
        return path, goal


def _spied(prob, candidates, seed=20261223, resets=2):
    env, root = _env(seed)
    term = _Spy(_cfg(turning_goal_prob=prob, turning_goal_candidates=candidates), env)
    term.draws, term.states = [], []
    for _ in range(resets):
        _new_rooms(env, root)
        term.reset(env_ids=list(range(env.num_envs)))
    return term


def _independent_turning(start, goal, room, max_points):
    """The planned path's turning, planned here rather than by the command; None when it does not plan."""
    try:
        path = plan_path(start, goal, discretization_m=0.05, **room)
    except PathPlanningError:
        return None, None
    return total_turning(path[:max_points]), path


@pytest.mark.parametrize("prob", (0.0, 0.5, 1.0))
def test_each_goal_is_the_draw_its_coin_says(prob):
    """Every draw takes one number from the stream. Below the probability the goal is the most-turning of the first k
    candidates, the first on a tie; otherwise it is the first candidate that plans."""
    k = 6
    term = _spied(prob, k)
    assert len(term.draws) == 2 * _NUM_ENVS
    differ = {True: 0, False: 0}
    for (start, candidates, shuffled, room, path, goal), (before, after) in zip(term.draws, term.states):
        coin = np.random.default_rng()
        coin.bit_generator.state = before
        turning = coin.random() < prob
        assert coin.bit_generator.state == after
        planned = [_independent_turning(start, candidates[i], room, term.cfg.max_path_points) + (i,)
                   for i in shuffled[:k]]
        planned = [p for p in planned if p[0] is not None]
        assert planned, "a draw with no plannable candidate: the test shows nothing"
        best = max(range(len(planned)), key=lambda j: (planned[j][0], -j))
        _, expected_path, index = planned[best if turning else 0]
        assert np.array_equal(goal, candidates[index])
        assert np.array_equal(path, expected_path)
        differ[turning] += best != 0
    assert (differ[True] > 0, differ[False] > 0) == (prob > 0.0, prob < 1.0)


def test_with_no_plannable_candidate_the_turning_draw_falls_back_to_the_plain_draw():
    """A grid split into quadrants: the first k candidates sit across a wall from the robot, the next ones beside it.
    The turning draw plans none of its k, so the goal is the plain draw's: the first candidate that plans."""
    env, _ = _env(20261225, num_envs=2)
    term = SubgoalCommand(_cfg(turning_goal_prob=1.0, turning_goal_candidates=2), env)
    free = np.ones((_proc_room.GRID_SIZE, _proc_room.GRID_SIZE), dtype=bool)
    free[38:42, :] = False
    free[:, 38:42] = False
    room = {"free_space": free, "grid_res": GRID_RES, "grid_origin_xy": _PROC_ROOM_GRID_ORIGIN}
    start = np.array([-2.0, -2.0])
    candidates = np.array([[2.0, 2.0], [2.5, 2.5], [-2.0, -3.0], [-3.0, -2.0]])
    shuffled = np.array([0, 1, 2, 3])
    path, goal = term._plan_goal(start, candidates, shuffled, room)
    assert path is not None and np.array_equal(goal, candidates[2])
    # The fallback is the plain draw over the whole shuffle, not over what the turning draw left: with the plain draw
    # capped at the same two candidates, nothing plans.
    capped = SubgoalCommand(_cfg(turning_goal_prob=1.0, turning_goal_candidates=2, max_goal_attempts=2), env)
    path, goal = capped._plan_goal(start, candidates, shuffled, room)
    assert path is None and np.array_equal(goal, candidates[1])


# ---------------------------------------------------------------------------
# The clearance on the followed path
# ---------------------------------------------------------------------------


def _shipped_cfg():
    shipped = _composed.StraferNavCfg_RLDepthSubgoal_Robust().commands.goal_command
    return _cfg(turning_goal_prob=shipped.turning_goal_prob, turning_goal_candidates=shipped.turning_goal_candidates)


_DRAW_GOLDEN = {
    20261221: "d22a8c07b9a63b858b582bad9c754c5cb3e9293de5e664db5e1dc32a550234f0",
    20261222: "5697e3ab0f97cc242d7f63786996cc99019620b8f4304492f82184350b4726ba",
}


@pytest.mark.parametrize("seed", sorted(_DRAW_GOLDEN))
def test_the_depth_stacks_draw_matches_its_golden(seed):
    assert _draw_digest(_shipped_cfg(), seed) == _DRAW_GOLDEN[seed]


def _distance_to_occupied(points, occupancy):
    """Each point's distance to the nearest occupied cell's square, by direct search over all of them."""
    centres = (np.argwhere(occupancy) + 0.5) * GRID_RES + np.array(_PROC_ROOM_GRID_ORIGIN)
    gap = np.maximum(np.abs(points[:, None] - centres[None]) - GRID_RES / 2.0, 0.0)
    return np.hypot(gap[..., 0], gap[..., 1]).min(axis=1)


def _followed(env, term, env_idx, samples_per_step):
    """The path the policy follows, in the env's frame: its waypoints and points between them."""
    n = int(term.path_cursor.path_len[env_idx])
    path = term.path_cursor.paths[env_idx, :n].double().numpy() - env.scene.env_origins[env_idx, :2].double().numpy()
    t = np.arange(samples_per_step)[:, None, None] / samples_per_step
    return np.concatenate([(path[None, :-1] * (1 - t) + path[None, 1:] * t).reshape(-1, 2), path[-1:]])


def _least_distance(env, term, ids, away_from_start_m=0.0):
    """The nearest any of the envs' followed paths comes to an occupied cell of its own room, beyond a distance from
    the path's start."""
    least = math.inf
    for b in ids:
        points = _followed(env, term, b, samples_per_step=5)
        points = points[np.hypot(*(points - points[0]).T) >= away_from_start_m]
        least = min(least, float(_distance_to_occupied(points, env._proc_room_occupancy[b].numpy()).min()))
    return least


# What a followed path may lose between two samples of a straight stretch, or between two waypoints the noise moved.
_BETWEEN_WAYPOINTS_M = 0.0075


def test_followed_paths_keep_the_clearance_after_the_noise(monkeypatch):
    """On the tasks' own rooms no point of a followed path is nearer to an occupied cell than the clearance,
    less the few millimetres it can lose between waypoints. The same command on the same rooms does come nearer when it
    asks only for what every point of a free cell has: the bound is the distance test's doing."""
    cfg = _shipped_cfg()
    least = {}
    for clearance_m in (PLANNER_CLEARANCE_M, 0.1):
        monkeypatch.setitem(_commands._PROC_ROOM_GRID, "clearance_m", clearance_m)
        env, root = _env(20261228)
        term = cfg.class_type(cfg, env)
        least[clearance_m] = math.inf
        for _ in range(_RESETS):
            _new_rooms(env, root)
            term.reset(env_ids=list(range(env.num_envs)))
            assert float(term._path_fallback.sum()) == 0.0
            least[clearance_m] = min(least[clearance_m], _least_distance(env, term, range(env.num_envs)))
    assert least[PLANNER_CLEARANCE_M] >= PLANNER_CLEARANCE_M - _BETWEEN_WAYPOINTS_M
    assert least[0.1] < PLANNER_CLEARANCE_M - 0.02


def test_a_reset_of_some_envs_plans_each_on_its_own_grid():
    env, root = _env(20261230)
    cfg = _shipped_cfg()
    term = cfg.class_type(cfg, env)
    _new_rooms(env, root)
    term.reset(env_ids=list(range(env.num_envs)))
    for ids in ([6, 1, 4], [7, 3], [5, 2, 6]):
        _new_rooms(env, root, ids)
        term.reset(env_ids=ids)
        assert float(term._path_fallback[ids].sum()) == 0.0
        assert _least_distance(env, term, ids) >= PLANNER_CLEARANCE_M - _BETWEEN_WAYPOINTS_M


def test_a_replan_from_inside_the_clearance_plans_and_keeps_the_clearance_after_its_first_step():
    """A robot that has drifted nearer to an obstacle than the clearance gets a path out: the first step of its replan
    is not tested. The path it installs starts at the robot, and past that step it keeps the clearance as a reset's
    path does, its noise included."""
    env, root = _env(20261229)
    cfg = _shipped_cfg()
    term = cfg.class_type(cfg, env)
    _new_rooms(env, root)
    term.reset(env_ids=list(range(env.num_envs)))
    for b in range(env.num_envs):
        free, occupancy = env._proc_room_free_space[b].numpy(), env._proc_room_occupancy[b].numpy()
        # A blocked cell whose only free side is a cell of the goal's own pool, so that the way out reaches the goal. It
        # lies 1 m from the goal or more, so that a path is left past the first step.
        pool = env._proc_room_spawn_pts[b, : int(env._proc_room_spawn_count[b])].numpy()
        cells = np.floor((pool - np.array(_PROC_ROOM_GRID_ORIGIN)) / GRID_RES).astype(int)
        beside = [(r + dr, c) for r, c in cells for dr in (-1, 1) if not free[r + dr, c] and not occupancy[r + dr, c]]
        beside = [(r, c) for r, c in beside if free[[r - 1, r + 1, r, r], [c, c, c - 1, c + 1]].sum() == 1]
        starts = (np.array(beside) + 0.5) * GRID_RES + np.array(_PROC_ROOM_GRID_ORIGIN)
        start = starts[np.hypot(*(starts - term._goal_local[b]).T) >= 1.0][0]
        assert _distance_to_occupied(start[None], occupancy)[0] < PLANNER_CLEARANCE_M
        root[b, :2] = torch.from_numpy(start).float() + env.scene.env_origins[b, :2]
    # Every other env is due at a time, so that a replan has to pick each one's own grids.
    term._replan_steps = 2
    term._steps_since_plan[:] = torch.arange(env.num_envs) % 2
    for step in range(4):
        term.path_cursor.paths.zero_()  # a replan can give the same path again, so the old one shows nothing
        term._replan(root[:, :2])
        due = [b for b in range(env.num_envs) if b % 2 != step % 2]
        for b in range(env.num_envs):
            assert bool(term.path_cursor.paths[b].any()) == (b in due)
        assert torch.allclose(term.path_cursor.paths[due, 0], root[due, :2], atol=1e-5)
        # The first step is not tested. It ends one cell past the free cell beside the robot, up to 0.224 m away, so
        # two cells leave out all of it but its end.
        least = _least_distance(env, term, due, away_from_start_m=2 * GRID_RES)
        assert least >= PLANNER_CLEARANCE_M - _BETWEEN_WAYPOINTS_M
