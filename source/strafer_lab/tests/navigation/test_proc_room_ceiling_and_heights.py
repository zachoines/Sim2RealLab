# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""CPU tests of the generated room's heights: walls and objects on the floor, a ceiling per episode, a capped span.

``generate_proc_room`` normally runs inside a live Kit env, but its geometry is
Python and torch (placement, occupancy raster, inflation, free parts), so it
runs on CPU against a stub scene that captures the batched pose writes.

No Kit / GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from strafer_lab.tasks.navigation import strafer_env_cfg as _env_cfg
from strafer_lab.tasks.navigation.mdp.proc_room import (
    BODIES,
    PARK_POSES,
    SLOTS,
    WALLS,
    _erode_reachable,
    generate_proc_room,
)


class _CaptureEntity:
    """Stub scene entity that records the pose tensors written to it."""

    def __init__(self):
        self.body_poses = None
        self.root_pose = None

    def write_body_link_pose_to_sim_index(self, body_poses, env_ids, body_ids):
        self.body_poses = body_poses.clone()

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        self.root_pose = root_pose.clone()


class _StubScene:
    def __init__(self, entities: dict, env_origins: torch.Tensor):
        self._entities = entities
        self.env_origins = env_origins

    def __getitem__(self, key):
        return self._entities[key]


def _make_env(num_envs: int, difficulty: int):
    entities = {"room_primitives": _CaptureEntity(), "ceiling": _CaptureEntity()}
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene=_StubScene(entities, torch.zeros(num_envs, 3)),
    )
    env._proc_room_difficulty = torch.full((num_envs,), difficulty, dtype=torch.long)
    return env, entities


def _generate(num_envs=8, difficulty=7, seed=1234, **overrides):
    """One generator call with the tasks' arguments, some replaced; the env, the object poses and the ceiling's."""
    torch.manual_seed(seed)
    env, entities = _make_env(num_envs, difficulty)
    generate_proc_room(env, torch.arange(num_envs), **{**_env_cfg._GENERATE_PROC_ROOM.params, **overrides})
    return env, entities["room_primitives"].body_poses, entities["ceiling"].root_pose


def test_every_placed_object_stands_on_the_floor():
    """A wall at half its own height, so that its geometry and its pose agree; the env origins are zero here."""
    env, poses, _ = _generate(num_envs=256)
    active = env._proc_room_active_mask
    assert active.any(dim=0).all(), "a slot was placed in no room: the test does not cover it"
    walls = slice(SLOTS[WALLS[-1].name].stop)
    assert torch.allclose(poses[:, walls, 2][active[:, walls]], torch.tensor(WALLS[0].forms[0].parts[0].size[2] / 2.0))
    parked = torch.tensor(PARK_POSES)
    assert torch.equal(poses[~active], parked.expand_as(poses)[~active])
    tallest = max(body.size[2] for body in BODIES)
    assert (parked[:-1, 2] - parked[1:, 2]).min() > tallest, "two parked bodies would meet"


def test_the_ceiling_is_drawn_per_episode_in_its_height_range():
    env, _, ceiling = _generate(p_ceil=1.0)
    assert ceiling.shape == (env.num_envs, 7)
    lo, hi = _env_cfg._GENERATE_PROC_ROOM.params["ceiling_height_range"]
    assert torch.all((ceiling[:, 2] >= lo - 1e-4) & (ceiling[:, 2] <= hi + 1e-4))
    assert len(ceiling[:, 2].unique()) == env.num_envs
    assert torch.all(_generate(p_ceil=0.0)[2][:, 2] < -5.0)  # parked


def _room_dims_from_walls(env, body_poses):
    """Recover per-env (room_w, room_h) from the standing walls' centers.

    E/W walls sit at x=±w/2, N/S walls at y=±h/2, so the max abs coordinate over
    active wall slots is the half-span. Inactive (parked) wall slots are masked
    out. Walls are never parked by the retry ladder, so a room keeps all of
    them.
    """
    walls = slice(SLOTS[WALLS[-1].name].stop)
    am = env._proc_room_active_mask[:, walls]  # (B, 20)
    wx = torch.where(am, body_poses[:, walls, 0].abs(), torch.zeros_like(am, dtype=body_poses.dtype))
    wy = torch.where(am, body_poses[:, walls, 1].abs(), torch.zeros_like(am, dtype=body_poses.dtype))
    return 2.0 * wx.max(dim=1).values, 2.0 * wy.max(dim=1).values


def test_the_span_cap_bounds_the_perimeter():
    env, poses, _ = _generate(num_envs=32, seed=7)
    w, h = _room_dims_from_walls(env, poses)
    # The cap holds for every room (tol: wall thickness half-extent 0.075 m).
    assert torch.all(w + h <= 13.4 + 0.2)

    # Non-vacuous: the SAME seed with the cap off exceeds the cap on some env,
    # so the cap actively shrank those rooms rather than never engaging.
    env2, poses2, _ = _generate(num_envs=32, seed=7, max_span_sum=15.0)
    w2, h2 = _room_dims_from_walls(env2, poses2)
    assert torch.any(w2 + h2 > 13.4 + 0.2)


# ---------------------------------------------------------------------------
# Erosion helper
# ---------------------------------------------------------------------------


def test_erode_reachable_shrinks_interior():
    reachable = torch.zeros(1, 20, 20, dtype=torch.bool)
    reachable[0, 5:15, 5:15] = True  # a 10x10 free block
    expected = torch.zeros_like(reachable)
    expected[0, 6:14, 6:14] = True
    assert torch.equal(_erode_reachable(reachable), expected)
