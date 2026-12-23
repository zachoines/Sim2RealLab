"""The subgoal command's goal draw, and the enclosed room's turning goal draw.

The base command draws its goal uniformly among the spawn pool's points far enough from the robot and plans to the first
that plans. ``TurningGoalSubgoalCommand``, the enclosed room's, draws instead, with probability
``turning_goal_prob``, the most-turning of ``turning_goal_candidates`` planned candidates. These tests run both against
an env stand-in holding real enclosed rooms (the depth stacks' generator arguments) and a robot on its spawn pool.

A frozen digest pins the base draw's output and both random streams on those rooms. It hashes only what is exact on
every CPU kernel family (the paths, goals, turning, lookahead and stream positions, not the float32 arc or command), and
it also pins the rooms themselves and the planner: a diff is a change to the draw, the enclosed room or the planner,
not a test to update.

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
    TurningGoalSubgoalCommand,
    TurningGoalSubgoalCommandCfg,
)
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


def _new_rooms(env, root):
    """Generate every env's room with the enclosed arguments and put the robot on a point of its robot pool."""
    ids = torch.arange(env.num_envs)
    _proc_room.generate_proc_room(env, ids, **dict(_env_cfg._GENERATE_PROC_ROOM_ENCLOSED.params))
    pick = (torch.rand(env.num_envs) * env._proc_room_robot_spawn_count.clamp(min=1).float()).long()
    root[:, :2] = env._proc_room_robot_spawn_pts[ids, pick] + env.scene.env_origins[:, :2]


def _cfg(cls=SubgoalCommandCfg, **kwargs):
    return cls(asset_name="robot", min_goal_distance=2.0, debug_vis=False, **kwargs)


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


_DRAW_GOLDEN = {
    20261221: "9a182bc3601d46a9e55338c8550322a0280a8706cb8cce73982c736d25a3c2ee",
    20261222: "0e060e4baa0f364758a372d70472501ec6853c434c91090022d0c77d1e70aee9",
}


@pytest.mark.parametrize("seed", sorted(_DRAW_GOLDEN))
def test_the_base_draw_matches_its_golden(seed):
    assert _draw_digest(_cfg(), seed) == _DRAW_GOLDEN[seed]


@pytest.mark.parametrize("pool", (12, 4))
def test_the_base_draw_tries_at_most_its_attempts_in_order_and_falls_back_to_the_last(monkeypatch, pool):
    """A planner that never plans: the draw tries the shuffled candidates in order, at most ``max_goal_attempts`` of
    them, and returns no path with the last candidate it tried as the goal."""
    calls = []

    def no_plan(start, goal, free_grid, **kwargs):
        calls.append(tuple(goal))
        raise _commands.PathPlanningError("no path")

    monkeypatch.setattr(_commands, "plan_path", no_plan)
    env, _ = _env(20261226, num_envs=2)
    term = SubgoalCommand(_cfg(), env)
    candidates = np.arange(2.0 * pool).reshape(pool, 2)
    shuffled = np.arange(pool)[::-1].copy()
    path, goal = term._plan_goal(np.zeros(2), candidates, shuffled, np.ones((80, 80), dtype=bool))
    tried = shuffled[: term.cfg.max_goal_attempts]
    assert calls == [tuple(candidates[i]) for i in tried]
    assert path is None and np.array_equal(goal, candidates[tried[-1]])


# ---------------------------------------------------------------------------
# The turning goal draw
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", sorted(_DRAW_GOLDEN))
@pytest.mark.parametrize("fields", ({}, {"turning_goal_prob": 0.0, "turning_goal_candidates": 8}))
def test_the_turning_draw_unset_or_at_zero_is_the_base_draw(seed, fields):
    """No coin and no extra plan: the draw and both random streams are the base command's, to the byte."""
    assert _draw_digest(_cfg(TurningGoalSubgoalCommandCfg, **fields), seed) == _DRAW_GOLDEN[seed]


class _Spy(TurningGoalSubgoalCommand):
    """Records each goal draw's inputs and result, and the numpy stream's state before and after it."""

    def _plan_goal(self, start, candidates, shuffled, free_grid):
        before = copy.deepcopy(self._np_rng.bit_generator.state)
        path, goal = super()._plan_goal(start, candidates, shuffled, free_grid)
        self.draws.append((start.copy(), candidates.copy(), shuffled.copy(), free_grid.copy(), path, goal.copy()))
        self.states.append((before, copy.deepcopy(self._np_rng.bit_generator.state)))
        return path, goal


def _spied(prob, candidates, seed=20261223, resets=2):
    env, root = _env(seed)
    term = _Spy(_cfg(TurningGoalSubgoalCommandCfg, class_type=_Spy, turning_goal_prob=prob,
                     turning_goal_candidates=candidates), env)
    term.draws, term.states = [], []
    for _ in range(resets):
        _new_rooms(env, root)
        term.reset(env_ids=list(range(env.num_envs)))
    return term


def _independent_turning(start, goal, free_grid, max_points):
    """The planned path's turning, planned here rather than by the command; None when it does not plan."""
    try:
        path = plan_path(start, goal, free_grid, grid_res=GRID_RES, grid_origin_xy=_PROC_ROOM_GRID_ORIGIN,
                         discretization_m=0.05)
    except PathPlanningError:
        return None, None
    return total_turning(path[:max_points]), path


def test_at_one_the_goal_is_the_most_turning_of_the_first_k_candidates():
    k = 6
    term = _spied(1.0, k)
    assert len(term.draws) == 2 * _NUM_ENVS
    for start, candidates, shuffled, free_grid, path, goal in term.draws:
        planned = [_independent_turning(start, candidates[i], free_grid, term.cfg.max_path_points) + (i,)
                   for i in shuffled[:k]]
        planned = [p for p in planned if p[0] is not None]
        assert planned, "a draw with no plannable candidate: the test shows nothing"
        best = max(range(len(planned)), key=lambda j: (planned[j][0], -j))  # first on a tie
        turning, best_path, index = planned[best]
        assert np.array_equal(goal, candidates[index])
        assert np.array_equal(path, best_path)
    # The coin is not drawn at p = 1: no draw moves the numpy stream.
    assert all(before == after for before, after in term.states)


def test_the_coin_draws_the_turning_goal_at_its_probability(monkeypatch):
    """At p = 0.3 over 320 draws, the base draw's share is a binomial's: alpha 1e-6, two-sided. A coin that drew the
    base draw at p, or never drew, falls far outside the band."""
    base_calls = []
    base = SubgoalCommand._plan_goal

    def counting(self, *args):
        base_calls.append(1)
        return base(self, *args)

    monkeypatch.setattr(SubgoalCommand, "_plan_goal", counting)
    term = _spied(0.3, 2, resets=20)
    n = len(term.draws)
    assert n == 20 * _NUM_ENVS
    # Every draw's first two candidates include one that plans, so no coin's heads fell back to the base draw (which
    # would count it as tails).
    for start, candidates, shuffled, free_grid, _, _ in term.draws:
        assert any(_independent_turning(start, candidates[i], free_grid, term.cfg.max_path_points)[0] is not None
                   for i in shuffled[:2])
    # Each draw takes exactly one number from the stream: the coin.
    for before, after in term.states:
        replica = np.random.default_rng()
        replica.bit_generator.state = before
        replica.random()
        assert replica.bit_generator.state == after
    half_width = 4.89 * math.sqrt(n * 0.3 * 0.7)  # z for alpha 1e-6, two-sided
    turning = n - len(base_calls)
    assert abs(turning - 0.3 * n) <= half_width, (turning, n)


@pytest.mark.parametrize("fields", (
    {"turning_goal_prob": 0.5},
    {"turning_goal_candidates": 4},
    {"turning_goal_prob": 1.5, "turning_goal_candidates": 4},
    {"turning_goal_prob": -0.1, "turning_goal_candidates": 4},
    {"turning_goal_prob": 0.5, "turning_goal_candidates": 0},
    {"turning_goal_prob": 0.5, "turning_goal_candidates": True},
    {"turning_goal_prob": 0.5, "turning_goal_candidates": 2.0},
    {"turning_goal_prob": True, "turning_goal_candidates": 4},
    {"turning_goal_prob": float("nan"), "turning_goal_candidates": 4},
    {"turning_goal_prob": "0.5", "turning_goal_candidates": 4},
))
def test_an_unsound_turning_draw_is_refused(fields):
    env, _ = _env(20261224, num_envs=2)
    with pytest.raises(ValueError, match="turning_goal"):
        TurningGoalSubgoalCommand(_cfg(TurningGoalSubgoalCommandCfg, **fields), env)


def test_a_numpy_integer_candidate_count_draws_as_the_int():
    def digest(k):
        return _draw_digest(_cfg(TurningGoalSubgoalCommandCfg, turning_goal_prob=1.0, turning_goal_candidates=k),
                            20261224)

    assert digest(np.int64(8)) == digest(8) != digest(4)


def test_with_no_plannable_candidate_the_turning_draw_falls_back_to_the_base_draw():
    """A grid split into quadrants: the first k candidates sit across a wall from the robot, the next ones beside it.
    The turning branch plans none of its k, so the draw is the base draw's: the first candidate that plans."""
    env, _ = _env(20261225, num_envs=2)
    term = TurningGoalSubgoalCommand(_cfg(TurningGoalSubgoalCommandCfg, turning_goal_prob=1.0,
                                          turning_goal_candidates=2), env)
    free = np.ones((_proc_room.GRID_SIZE, _proc_room.GRID_SIZE), dtype=bool)
    free[38:42, :] = False
    free[:, 38:42] = False
    start = np.array([-2.0, -2.0])
    candidates = np.array([[2.0, 2.0], [2.5, 2.5], [-2.0, -3.0], [-3.0, -2.0]])
    shuffled = np.array([0, 1, 2, 3])
    path, goal = term._plan_goal(start, candidates, shuffled, free)
    base_path, base_goal = SubgoalCommand._plan_goal(term, start, candidates, shuffled, free)
    assert path is not None and np.array_equal(goal, candidates[2])
    assert np.array_equal(goal, base_goal) and np.array_equal(path, base_path)
    # The fallback is the base draw over the whole shuffle, not over what the turning branch left: with the base draw
    # capped at the same two candidates, nothing plans.
    capped = TurningGoalSubgoalCommand(_cfg(TurningGoalSubgoalCommandCfg, turning_goal_prob=1.0,
                                            turning_goal_candidates=2, max_goal_attempts=2), env)
    path, goal = capped._plan_goal(start, candidates, shuffled, free)
    assert path is None and np.array_equal(goal, candidates[1])


def test_the_enclosed_room_composes_the_turning_draw_and_the_open_top_room_does_not():
    depth = _composed.StraferNavCfg_RLDepthSubgoal_Robust().commands.goal_command
    nocam = _composed.StraferNavCfg_RLNoCamSubgoal_Robust().commands.goal_command
    assert type(depth) is TurningGoalSubgoalCommandCfg and depth.class_type is TurningGoalSubgoalCommand
    assert depth.turning_goal_prob is not None and depth.turning_goal_candidates is not None
    assert type(nocam) is SubgoalCommandCfg and nocam.class_type is SubgoalCommand
    shared = {k: v for k, v in vars(nocam).items() if k != "class_type"}
    assert {k: v for k, v in vars(depth).items() if k in shared} == shared
