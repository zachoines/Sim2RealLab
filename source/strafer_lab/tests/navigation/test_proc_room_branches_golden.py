# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Frozen-output guard for the generator's branches that the enclosed-room sweep does not execute.

The enclosed-room sweep runs the enclosed room's arguments, on full resets of envs at the origin. It does not reach:
the enclosed room's arguments at levels 0-3, non-zero env origins with partial resets, and the robot pool's fallback to
the shared pool. Each case below drives one of them, but for the ``mid-room`` case: the enclosed sweep reaches the
lever's coin at its shipped share, and that case pins it at another. Each case pins one digest per seed of the
generator's output and its RNG stream position. The partial resets' health counters are pinned by value.

A diff is a change to the generator, not a test to update.

No Kit, no GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from types import SimpleNamespace

import torch

from strafer_lab.tasks.navigation import strafer_env_cfg as _env_cfg
from strafer_lab.tasks.navigation.mdp import proc_room as _proc_room

_ATTRS = (
    "_proc_room_spawn_pts",
    "_proc_room_spawn_count",
    "_proc_room_active_mask",
    "_proc_room_free_space",
    "_proc_room_robot_spawn_pts",
    "_proc_room_robot_spawn_count",
)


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


def _zero_origins(num_envs):
    return torch.zeros(num_envs, 3)


def _spread_origins(num_envs):
    i = torch.arange(num_envs, dtype=torch.float32)
    return torch.stack([i * 10.0 - 35.0, i * -7.5 + 12.0, torch.full((num_envs,), 0.25)], dim=-1)


def _enclosed(**overrides):
    return lambda: {**dict(_env_cfg._GENERATE_PROC_ROOM_ENCLOSED.params), **overrides}


def _mid_room(q):
    return dataclasses.replace(_env_cfg._ENCLOSED_PLACEMENT, mid_room_furniture_prob=q)


_ALL8 = (tuple(range(8)),)

# name: (seeds, num_envs, calls (env ids per call, in order on one env), difficulty, origins, params)
CASES = {
    "enclosed-args-levels-0-1": (
        (20331372, 20339291, 20347210), 8, _ALL8, (0, 1, 0, 1, 1, 0, 1, 0), _zero_origins, _enclosed(),
    ),
    "enclosed-args-levels-2-3": (
        (20260101, 20268020, 20275939), 8, _ALL8, (2, 3, 2, 3, 3, 2, 3, 2), _zero_origins, _enclosed(),
    ),
    "origins-partial-resets": (
        (20283858, 20291777), 8, (tuple(range(8)), (1, 4, 6), (0, 7, 3, 2, 5)), (4, 5, 6, 7, 7, 6, 5, 4),
        _spread_origins, _enclosed(),
    ),
    "robot-pool-fallback": (
        (20315534, 20323453, 20331372), 8, _ALL8, 7, _zero_origins, _enclosed(robot_spawn_inflation_cells=40),
    ),
    # An erosion that empties some envs' robot pool and not others: the fallback is per env. The furniture stays
    # against the walls, so these seeds keep both kinds of env.
    "robot-pool-fallback-mixed": (
        (20315534, 20323453, 20331372), 8, _ALL8, 7, _zero_origins,
        _enclosed(robot_spawn_inflation_cells=8, placement=_mid_room(None)),
    ),
    "mid-room": (
        (20386805, 20394724), 8, _ALL8, 7, _zero_origins, lambda: {**_enclosed()(), "placement": _mid_room(0.3)},
    ),
}


def _feed(h, tensor):
    t = tensor.detach().cpu().contiguous()
    h.update(str(tuple(t.shape)).encode())
    h.update(str(t.dtype).encode())
    h.update(t.numpy().tobytes())


def _run_case(module, seed, num_envs, calls, difficulty, origins, make_params):
    """Run one case's calls on one env; returns (env, entities, sinks, tail)."""
    torch.manual_seed(seed)
    entities = {"room_primitives": _CaptureEntity(), "ceiling": _CaptureEntity()}
    env = SimpleNamespace(num_envs=num_envs, device="cpu", scene=_StubScene(entities, origins(num_envs)))
    env._proc_room_difficulty = torch.as_tensor(difficulty, dtype=torch.long).expand(num_envs).clone()
    sinks, outputs = [], []
    for ids in calls:
        sinks.append({})
        module.generate_proc_room(env, torch.tensor(ids), **make_params(), health_sink=sinks[-1])
        outputs.append((entities["room_primitives"].body_poses, entities["ceiling"].root_pose))
    return env, outputs, sinks, torch.rand(4)


def _case_digest(module, seed, *case):
    env, outputs, _, tail = _run_case(module, seed, *case)
    h = hashlib.sha256()
    for poses, ceiling in outputs:
        _feed(h, poses)
        h.update(b"ceiling" if ceiling is not None else b"no-ceiling")
        if ceiling is not None:
            _feed(h, ceiling)
    for name in _ATTRS:
        h.update(name.encode())
        if hasattr(env, name):
            _feed(h, getattr(env, name))
    _feed(h, tail)
    return h.hexdigest()


def sweep_digests(module=_proc_room):
    """{case-key: digest} over every case and seed."""
    return {
        f"{name}-s{seed}": _case_digest(module, seed, *case)
        for name, (seeds, *case) in CASES.items()
        for seed in seeds
    }


_SWEEP_GOLDEN = {
    "enclosed-args-levels-0-1-s20331372": "e4a9bfe4a39f2495000fa4fdeb378aacdc0affaee1557b3aa66001c0be0442d5",
    "enclosed-args-levels-0-1-s20339291": "81fee6caf8c9561c1699db44e6b9db639127c7f54952efb3d4489ddda3b28950",
    "enclosed-args-levels-0-1-s20347210": "cde5211985cdd43e19670ce48ceee581510f718b84f9b835ffbb1c9a24642c84",
    "enclosed-args-levels-2-3-s20260101": "5e8cf0f9f5431ad3d2114d1ab4099c513334a7504ceda6e9c2e6c9a3549aeb8b",
    "enclosed-args-levels-2-3-s20268020": "5a3e93bc28c91fcbd5e4614a7effeeecfa81c6bdbe99a0c453161730f9570c36",
    "enclosed-args-levels-2-3-s20275939": "06c17b159e9922a0fc59cc034cc5915b953616b4577f7286c74c38ba38cc34b4",
    "origins-partial-resets-s20283858": "b602505cfad88d3e310abe804668f48eba278947010a2694a1b028acdff13bd7",
    "origins-partial-resets-s20291777": "ade4116438e2d65c2f2b7ffafe78ae5bd4db109c606606ebd35478d64d7ecd62",
    "robot-pool-fallback-s20315534": "ab7bc7d0333bee6cb42462a3b8bba5c154c08cb3c4852f1b70779473d92fe1c3",
    "robot-pool-fallback-s20323453": "81a6288784c804431be483690709f52dfa81b507c2b2fad9de4c2f6a4c859868",
    "robot-pool-fallback-s20331372": "e260d6b7e8bde7afc11d870569fd43da2144e25df57486c098d26ba444d1913c",
    "robot-pool-fallback-mixed-s20315534": "9fc430059f13e924ff3e019104e8a62af5629e5bcaf86e6e7b8c1bcee97865a0",
    "robot-pool-fallback-mixed-s20323453": "3e23a9c8cff177e0d97a8a423f3358299e434e3122f3588ab80148b887fa07d0",
    "robot-pool-fallback-mixed-s20331372": "39e3ac15f9b3d4e88b5418d9229fa6ebf9cee35f10d9a56616bebcafd081d314",
    "mid-room-s20386805": "30e1409ac8137a60094f179d19986c398df426af696fad7a89ffb0b20fad58ae",
    "mid-room-s20394724": "2fe5ecc462b82457961c6072e92d552b51b4f34dd17d5867aaf5fb9d0c568838",
}

# The health counters of the ``origins-partial-resets`` case, a row per call.
_HEALTH_COUNTERS = (
    "bfs_failed", "bfs_seed_relocated", "column_phase_fired", "envs", "free_components",
    "free_largest_share_min", "free_largest_share_sum", "free_multi_component_envs", "ladder_passes", "parked_clutter",
    "parked_columns", "parked_furniture", "placed_clutter", "placed_columns",
    "placed_furniture", "spawn_count_min",
)
_HEALTH_GOLDEN = {
    20283858: (
        (0, 19, 3, 8, 21, 0.6774942278862, 7.560014188289642, 7, 9, 14, 0, 0, 76, 6, 43, 102),
        (0, 10, 0, 3, 6, 0.9512711763381958, 2.892613410949707, 3, 10, 10, 0, 0, 30, 2, 15, 200),
        (0, 14, 3, 5, 16, 0.6994773745536804, 4.344079852104187, 4, 4, 4, 0, 0, 46, 8, 26, 200),
    ),
    20291777: (
        (0, 0, 4, 8, 16, 0.7546468377113342, 7.48407119512558, 5, 0, 0, 0, 0, 76, 10, 43, 200),
        (0, 2, 1, 3, 5, 0.8495145440101624, 2.8495145440101624, 1, 2, 2, 0, 0, 30, 2, 16, 200),
        (0, 1, 3, 5, 11, 0.7950617074966431, 4.660458087921143, 3, 0, 0, 0, 0, 46, 8, 27, 200),
    ),
}


def _sinks(name):
    seeds, *case = CASES[name]
    return [sink for seed in seeds for sink in _run_case(_proc_room, seed, *case)[2]]


def test_each_case_reaches_its_branch():
    """Each case drives the branch it is named for, read from the health sink, so a golden cannot pass on a case
    that silently stopped reaching its path."""
    assert all(s["envs"] == 8 for s in _sinks("enclosed-args-levels-0-1"))

    def fallbacks(name):
        seeds, *case = CASES[name]
        out = []
        for seed in seeds:
            env = _run_case(_proc_room, seed, *case)[0]
            same = (env._proc_room_robot_spawn_count == env._proc_room_spawn_count) & torch.all(
                (env._proc_room_robot_spawn_pts == env._proc_room_spawn_pts).flatten(1), dim=1
            )
            out.append(same)
        return out

    assert sum(int(f.sum()) for f in fallbacks("robot-pool-fallback")) > 0
    for same in fallbacks("robot-pool-fallback-mixed"):  # each seed's batch holds both kinds of env
        assert bool(same.any()) and not bool(same.all())

    # furniture at yaws no wall-flush piece takes
    (seed, *_), *case = CASES["mid-room"]
    env, outputs = _run_case(_proc_room, seed, *case)[:2]
    poses, active = outputs[-1][0], env._proc_room_active_mask[:, _proc_room.FURNITURE_SLOTS]
    yaw = 2.0 * torch.atan2(poses[:, _proc_room.FURNITURE_SLOTS, 5], poses[:, _proc_room.FURNITURE_SLOTS, 6])
    assert bool((active & (torch.sin(2.0 * yaw).abs() > 0.1)).any())

    _, n, calls, _, origins, _ = CASES["origins-partial-resets"]
    assert len(calls) > 1 and any(len(c) < n for c in calls)
    assert bool((origins(n)[:, :2] != 0).all())


def test_branch_outputs_match_goldens():
    got = sweep_digests()
    assert set(got) == set(_SWEEP_GOLDEN), "sweep shape changed — goldens are stale"
    diverged = sorted(k for k in got if got[k] != _SWEEP_GOLDEN[k])
    assert not diverged, (
        f"{len(diverged)} of {len(got)} branch cases diverged from the frozen output; first: {diverged[:5]}"
    )


def test_the_health_counters_match_their_values():
    seeds, *case = CASES["origins-partial-resets"]
    for seed in seeds:
        sinks = _run_case(_proc_room, seed, *case)[2]
        assert sinks == [dict(zip(_HEALTH_COUNTERS, row)) for row in _HEALTH_GOLDEN[seed]]
