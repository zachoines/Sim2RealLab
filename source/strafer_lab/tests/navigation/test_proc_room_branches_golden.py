# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Frozen-output guard for the generator's branches that the enclosed-room sweep does not execute.

The enclosed-room sweep runs the enclosed room's arguments, on full resets of envs at the origin, with no health
sink. It does not reach: the compound catalogue (the seat and the phase), a
call on an env without curriculum difficulty, the enclosed room's arguments at levels 0-3, non-zero env origins
with partial resets, the health sink, custom furniture and clutter sequences, the column phase's early exit, the
robot pool's fallback to the shared pool, and the mid-room furniture lever at 1 (where it draws no coin) and in rooms
too small to seat a piece mid-room. Each case below drives one of them, but for the ``mid-room`` case: the enclosed
sweep reaches the lever's coin at its shipped share, and that case pins it at another. Each case pins one digest per
seed of the generator's output, its health sink where one is passed, and its RNG stream position. The partial resets'
health counters are pinned by value instead.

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


def _compound_placement():
    m = _proc_room
    rank = tuple(
        [(s,) for s in reversed(m.CLUTTER_SLOTS)]
        + [(f,) for f in reversed(m.FURNITURE_SLOTS) if f not in (22, 23, 24, 25)]
        + [(22, 23), (24, 25)]
    )
    return m.PlacementCfg(
        park_rank=rank,
        furniture_aabb_reject=True,
        compound_prob=1.0,
        relocate_blocked_bfs_seed=True,
        compounds=(
            m.CompoundCfg(members=(22, 23), offsets=((-0.4, 0.15), (0.4, 0.15))),
            m.CompoundCfg(members=(24, 25), offsets=((-0.35, 0.25), (0.35, 0.25))),
        ),
    )


def _unseatable_compound_placement():
    """One compound wider than any wall of a room at ``span_max`` 4 m: every attempt skips its wall."""
    m = _proc_room
    rank = tuple(
        [(s,) for s in reversed(m.CLUTTER_SLOTS)]
        + [(f,) for f in reversed(m.FURNITURE_SLOTS) if f not in (22, 23)]
        + [(22, 23)]
    )
    return m.PlacementCfg(
        park_rank=rank,
        compound_prob=1.0,
        compounds=(m.CompoundCfg(members=(22, 23), offsets=((-2.2, 0.15), (2.2, 0.15))),),
    )


def _mid_room(q):
    return dataclasses.replace(_env_cfg._ENCLOSED_PLACEMENT, mid_room_furniture_prob=q)


def _custom_sequences(**columns):
    m = _proc_room
    return m.PlacementCfg(
        furniture_sequence=tuple(reversed(m.FURNITURE_SLOTS)),
        clutter_sequence=tuple(reversed(m.CLUTTER_SLOTS)),
        park_rank=tuple(reversed(m._VANILLA_PARK_RANK)),
        column_prob=1.0,
        column_count=1,
        **columns,
    )


def _column_r_min():
    """The column phase's least radius for the default column slots, as the generator resolves it."""
    m, p = _proc_room, _proc_room.PlacementCfg()
    return p.column_seed_clearance + max(
        math.hypot(m.OBJECT_SIZES[s, 0].item(), m.OBJECT_SIZES[s, 1].item()) / 2.0 for s in p.column_slots
    )


def _no_difficulty():
    return dict(max_internal_walls=1, max_furniture=6, max_clutter=10)


def _no_difficulty_negative_budgets():
    return dict(max_internal_walls=1, max_furniture=-1, max_clutter=-3)


_ALL8 = (tuple(range(8)),)

# name: (seeds, num_envs, calls (env ids per call, in order on one env), difficulty, origins, params, health sink)
CASES = {
    "compound": (
        (20260101, 20268020, 20275939), 8, _ALL8, 7, _zero_origins,
        lambda: {**_enclosed()(), "placement": _compound_placement()}, False,
    ),
    "compound-tight": (
        (20283858, 20291777, 20299696), 8, _ALL8, 7, _zero_origins,
        lambda: {**_enclosed()(), "placement": _compound_placement(), "span_max": 4.0, "max_span_sum": 8.0}, False,
    ),
    "compound-unseatable-sink": (
        (20347210, 20260101), 8, _ALL8, 7, _zero_origins,
        lambda: {**_enclosed()(), "placement": _unseatable_compound_placement(), "span_max": 4.0,
                 "max_span_sum": 8.0}, True,
    ),
    "no-difficulty": (
        (20307615, 20315534, 20323453), 8, _ALL8, None, _zero_origins, _no_difficulty, False,
    ),
    "enclosed-args-levels-0-1": (
        (20331372, 20339291, 20347210), 8, _ALL8, (0, 1, 0, 1, 1, 0, 1, 0), _zero_origins, _enclosed(), False,
    ),
    "enclosed-args-levels-2-3": (
        (20260101, 20268020, 20275939), 8, _ALL8, (2, 3, 2, 3, 3, 2, 3, 2), _zero_origins, _enclosed(), False,
    ),
    "origins-partial-resets": (
        (20283858, 20291777), 8, (tuple(range(8)), (1, 4, 6), (0, 7, 3, 2, 5)), (4, 5, 6, 7, 7, 6, 5, 4),
        _spread_origins, _enclosed(), False,
    ),
    "custom-sequences": (
        (20291777, 20299696, 20307615), 8, _ALL8, 7, _zero_origins,
        lambda: {**_enclosed()(), "placement": _custom_sequences(column_radius_max=0.9)}, False,
    ),
    "column-early-exit-sink": (
        (20315534, 20323453), 8, _ALL8, 7, _zero_origins,
        lambda: {**_enclosed()(), "placement": _custom_sequences(
            column_radius_max=_proc_room.BFS_SEED_CLEARANCE + 0.05)}, True,
    ),
    # Either side of the column phase's exit, by 0.01 m: just below it the phase exits before any column; just above
    # it places columns in a 0.01 m band.
    "column-exit-just-below-sink": (
        (20355129, 20363048), 8, _ALL8, 7, _zero_origins,
        lambda: {**_enclosed()(), "placement": _custom_sequences(column_radius_max=_column_r_min() - 0.01)}, True,
    ),
    "column-exit-just-above-sink": (
        (20370967, 20378886), 8, _ALL8, 7, _zero_origins,
        lambda: {**_enclosed()(), "placement": _custom_sequences(column_radius_max=_column_r_min() + 0.01)}, True,
    ),
    "robot-pool-fallback": (
        (20315534, 20323453, 20331372), 8, _ALL8, 7, _zero_origins, _enclosed(robot_spawn_inflation_cells=40),
        False,
    ),
    # An erosion that empties some envs' robot pool and not others: the fallback is per env. The furniture stays
    # against the walls, so these seeds keep both kinds of env.
    "robot-pool-fallback-mixed": (
        (20315534, 20323453, 20331372), 8, _ALL8, 7, _zero_origins,
        _enclosed(robot_spawn_inflation_cells=8, placement=_mid_room(None)), False,
    ),
    # Negative budgets on an env without curriculum difficulty take no prefix of the sequences.
    "no-difficulty-negative-budgets": (
        (20307615,), 8, _ALL8, None, _zero_origins, _no_difficulty_negative_budgets, False,
    ),
    "sink-enclosed-compound": (
        (20339291,), 8, _ALL8, 7, _zero_origins,
        lambda: {**_enclosed()(), "placement": _compound_placement(), "span_max": 4.0, "max_span_sum": 8.0}, True,
    ),
    "mid-room": (
        (20386805, 20394724), 8, _ALL8, 7, _zero_origins, lambda: {**_enclosed()(), "placement": _mid_room(0.3)},
        False,
    ),
    "mid-room-all-sink": (
        (20402643,), 8, _ALL8, (4, 5, 6, 7, 7, 6, 5, 4), _zero_origins,
        lambda: {**_enclosed()(), "placement": _mid_room(1.0)}, True,
    ),
    # 2.5 m square rooms: a long piece's centre bound goes non-positive at some yaws, and no piece finds a mid-room
    # seat.
    "mid-room-small-rooms-sink": (
        (20410562,), 8, _ALL8, 7, _zero_origins,
        lambda: {**_enclosed()(), "placement": _mid_room(1.0), "span_max": 4.0, "max_span_sum": 5.0}, True,
    ),
}


def _feed(h, tensor):
    t = tensor.detach().cpu().contiguous()
    h.update(str(tuple(t.shape)).encode())
    h.update(str(t.dtype).encode())
    h.update(t.numpy().tobytes())


def _run_case(module, seed, num_envs, calls, difficulty, origins, make_params, with_sink):
    """Run one case's calls on one env; returns (env, entities, sinks, tail)."""
    torch.manual_seed(seed)
    entities = {"room_primitives": _CaptureEntity(), "ceiling": _CaptureEntity()}
    env = SimpleNamespace(num_envs=num_envs, device="cpu", scene=_StubScene(entities, origins(num_envs)))
    if difficulty is not None:
        env._proc_room_difficulty = torch.as_tensor(difficulty, dtype=torch.long).expand(num_envs).clone()
    sinks, outputs = [], []
    for ids in calls:
        params = make_params()
        if with_sink:
            params["health_sink"] = {}
        module.generate_proc_room(env, torch.tensor(ids), **params)
        if with_sink:
            sinks.append(params["health_sink"])
        outputs.append((entities["room_primitives"].body_poses, entities["ceiling"].root_pose))
    return env, outputs, sinks, torch.rand(4)


def _case_digest(module, seed, num_envs, calls, difficulty, origins, make_params, with_sink):
    env, outputs, sinks, tail = _run_case(
        module, seed, num_envs, calls, difficulty, origins, make_params, with_sink
    )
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
    for sink in sinks:
        h.update(repr(sorted(sink.items())).encode())
    _feed(h, tail)
    return h.hexdigest()


def sweep_digests(module=_proc_room):
    """{case-key: digest} over every case and seed."""
    return {
        f"{name}-s{seed}": _case_digest(module, seed, n, calls, difficulty, origins, make_params, with_sink)
        for name, (seeds, n, calls, difficulty, origins, make_params, with_sink) in CASES.items()
        for seed in seeds
    }


_SWEEP_GOLDEN = {
    "compound-s20260101": "d0c00a3a4961c2775fe42d70b407266b11296d3b85fa730fde256d3721a34bbf",
    "compound-s20268020": "01b28fb1f7ffe710a96e2b3111237f50d494bcc2411ea903f43e0a89e8bb7c82",
    "compound-s20275939": "87d5a2289ee5927971f59b30efc058ee0589238739d4452f49141a5dcf97cdf6",
    "compound-tight-s20283858": "731a3a6f75a30310c309d5e661f6d208cad9fd34ce333e9a6007d9dbef5153b9",
    "compound-tight-s20291777": "ddad6f4cf07ce6c28d2e7bc1bffe775641e15ac42485d540fc6e36dd49b159b8",
    "compound-tight-s20299696": "b6d1f5e27883980cdcc2e77f41caa459ee0fe516445748233a6c437fd6323f09",
    "compound-unseatable-sink-s20347210": "0079adf168909e75e35702e3840d83ccf6b877d09638e9bf0cddbf732acd33be",
    "compound-unseatable-sink-s20260101": "bee29ce37273fb0e2996b5c290bdf2228c87a813cd9af36b8e07a2ee18ba6f57",
    "no-difficulty-s20307615": "be345c9bc5e81a5495bbf86bf730b6e026d275aa6bcbe6fc228ab2db89e797a3",
    "no-difficulty-s20315534": "bfbb8097583aa7b815945c5576e7c2ddfbebd352a25a477671b77c413112be7a",
    "no-difficulty-s20323453": "f2bcfefa966bc3c04e6d1a46ddf0dca9add622a5567bd361b63d8163b2771f93",
    "enclosed-args-levels-0-1-s20331372": "e4a9bfe4a39f2495000fa4fdeb378aacdc0affaee1557b3aa66001c0be0442d5",
    "enclosed-args-levels-0-1-s20339291": "81fee6caf8c9561c1699db44e6b9db639127c7f54952efb3d4489ddda3b28950",
    "enclosed-args-levels-0-1-s20347210": "cde5211985cdd43e19670ce48ceee581510f718b84f9b835ffbb1c9a24642c84",
    "enclosed-args-levels-2-3-s20260101": "5e8cf0f9f5431ad3d2114d1ab4099c513334a7504ceda6e9c2e6c9a3549aeb8b",
    "enclosed-args-levels-2-3-s20268020": "5a3e93bc28c91fcbd5e4614a7effeeecfa81c6bdbe99a0c453161730f9570c36",
    "enclosed-args-levels-2-3-s20275939": "06c17b159e9922a0fc59cc034cc5915b953616b4577f7286c74c38ba38cc34b4",
    "origins-partial-resets-s20283858": "b602505cfad88d3e310abe804668f48eba278947010a2694a1b028acdff13bd7",
    "origins-partial-resets-s20291777": "ade4116438e2d65c2f2b7ffafe78ae5bd4db109c606606ebd35478d64d7ecd62",
    "custom-sequences-s20291777": "cc7fe0d25f92031c4724f0eac3c8f29ebe0fb9238f2d7a4e60966fee3b6e80c0",
    "custom-sequences-s20299696": "0fc134c9b75f91ca9d10bde5c7ee70d4abb6d3a320d82de4c2135aa6ff0a53e6",
    "custom-sequences-s20307615": "0e54124425d2378b72396a1006db4162918d09c15df7436df8c9e52c49346733",
    "column-early-exit-sink-s20315534": "2ec4f299f80aced5245e7c90afff3666e6ec2fa75b2f362421cbb8bea109bae2",
    "column-early-exit-sink-s20323453": "362a3bd2b558e902f4d1a3d2082511c3e17d1bf5ac99c371e0b5a40d8d7b246d",
    "column-exit-just-below-sink-s20355129": "db4d87983dc3492d1d589af8ce202dd24a4232dd7ea1662cea73fb83e92cbe65",
    "column-exit-just-below-sink-s20363048": "7bfe7aacc434ffcfe5ff670a3c2a1be8e3aa69bdea70488ac7ab153022b3986e",
    "column-exit-just-above-sink-s20370967": "420cc5cfa4a6deb1e6a34535ba4118dd7c3455a9e735e1a3c78f6966922f217d",
    "column-exit-just-above-sink-s20378886": "f19c564bb1ee8b13dbcd84c7544c495cb886a9c3769e035383b251f247d898f6",
    "robot-pool-fallback-s20315534": "ab7bc7d0333bee6cb42462a3b8bba5c154c08cb3c4852f1b70779473d92fe1c3",
    "robot-pool-fallback-s20323453": "81a6288784c804431be483690709f52dfa81b507c2b2fad9de4c2f6a4c859868",
    "robot-pool-fallback-s20331372": "e260d6b7e8bde7afc11d870569fd43da2144e25df57486c098d26ba444d1913c",
    "robot-pool-fallback-mixed-s20315534": "9fc430059f13e924ff3e019104e8a62af5629e5bcaf86e6e7b8c1bcee97865a0",
    "robot-pool-fallback-mixed-s20323453": "3e23a9c8cff177e0d97a8a423f3358299e434e3122f3588ab80148b887fa07d0",
    "robot-pool-fallback-mixed-s20331372": "39e3ac15f9b3d4e88b5418d9229fa6ebf9cee35f10d9a56616bebcafd081d314",
    "no-difficulty-negative-budgets-s20307615": "bd3b5564653a5388db5089c3647e7d5e63c639f02e2c677c54ba48c3bb4e964f",
    "sink-enclosed-compound-s20339291": "64fc2f00040ab48d3607434605c8af272b8a2bb2c1e1a94802b2105f7983c6be",
    "mid-room-s20386805": "30e1409ac8137a60094f179d19986c398df426af696fad7a89ffb0b20fad58ae",
    "mid-room-s20394724": "2fe5ecc462b82457961c6072e92d552b51b4f34dd17d5867aaf5fb9d0c568838",
    "mid-room-all-sink-s20402643": "858e3d31ce4d43b3c0e8421d16c5657b4ebfb48a6c3b5f4c8899dc213ffc8e1f",
    "mid-room-small-rooms-sink-s20410562": "897e5d9d2761f54712625ca832cf550ee65961cf7b2f1439cf646aaaa5380fc6",
}

# The health counters of the ``origins-partial-resets`` case, a row per call. Apart from its digest, so that a counter
# can come or go while the frozen room stays the same.
_HEALTH_COUNTERS = (
    "bfs_failed", "bfs_seed_relocated", "column_phase_fired", "compound_phase_fired", "envs", "free_components",
    "free_largest_share_min", "free_largest_share_sum", "free_multi_component_envs", "ladder_passes", "parked_clutter",
    "parked_columns", "parked_furniture", "placed_clutter", "placed_columns", "placed_compound_members",
    "placed_furniture", "spawn_count_min",
)
_HEALTH_GOLDEN = {
    20283858: (
        (0, 19, 3, 0, 8, 21, 0.6774942278862, 7.560014188289642, 7, 9, 14, 0, 0, 76, 6, 0, 43, 102),
        (0, 10, 0, 0, 3, 6, 0.9512711763381958, 2.892613410949707, 3, 10, 10, 0, 0, 30, 2, 0, 15, 200),
        (0, 14, 3, 0, 5, 16, 0.6994773745536804, 4.344079852104187, 4, 4, 4, 0, 0, 46, 8, 0, 26, 200),
    ),
    20291777: (
        (0, 0, 4, 0, 8, 16, 0.7546468377113342, 7.48407119512558, 5, 0, 0, 0, 0, 76, 10, 0, 43, 200),
        (0, 2, 1, 0, 3, 5, 0.8495145440101624, 2.8495145440101624, 1, 2, 2, 0, 0, 30, 2, 0, 16, 200),
        (0, 1, 3, 0, 5, 11, 0.7950617074966431, 4.660458087921143, 3, 0, 0, 0, 0, 46, 8, 0, 27, 200),
    ),
}


def _sinks(name):
    seeds, n, calls, difficulty, origins, make_params, _ = CASES[name]
    out = []
    for seed in seeds:
        out.extend(_run_case(_proc_room, seed, n, calls, difficulty, origins, make_params, True)[2])
    return out


def test_each_case_reaches_its_branch(monkeypatch):
    """Each case drives the branch it is named for, read from the health sink, so a golden cannot pass on a case
    that silently stopped reaching its path."""
    assert sum(s["compound_phase_fired"] for s in _sinks("compound")) > 0
    assert sum(s["placed_compound_members"] for s in _sinks("compound")) > 0
    unseatable = _sinks("compound-unseatable-sink")
    assert sum(s["compound_phase_fired"] for s in unseatable) > 0
    (wide,) = _unseatable_compound_placement().compounds
    assert _proc_room._try_place_compound(wide, 4.0, 4.0, [], "cpu") is None
    tight = _sinks("compound-tight")
    assert sum(s["ladder_passes"] for s in tight) > 0
    levels_open = _sinks("enclosed-args-levels-0-1")
    assert all(s["envs"] == 8 for s in levels_open)
    early = _sinks("column-early-exit-sink")
    assert sum(s["column_phase_fired"] for s in early) > 0
    assert sum(s["placed_columns"] for s in early) == 0
    below = _sinks("column-exit-just-below-sink")
    assert sum(s["column_phase_fired"] for s in below) > 0 and sum(s["placed_columns"] for s in below) == 0
    above = _sinks("column-exit-just-above-sink")
    assert sum(s["column_phase_fired"] for s in above) > 0 and sum(s["placed_columns"] for s in above) > 0
    assert sum(s["column_phase_fired"] for s in _sinks("custom-sequences")) > 0
    assert sum(s["placed_columns"] for s in _sinks("custom-sequences")) > 0

    seeds, n, calls, difficulty, origins, make_params, _ = CASES["no-difficulty"]
    env = _run_case(_proc_room, seeds[0], n, calls, difficulty, origins, make_params, False)[0]
    assert not hasattr(env, "_proc_room_difficulty")

    def fallbacks(name):
        seeds, n, calls, difficulty, origins, make_params, _ = CASES[name]
        out = []
        for seed in seeds:
            env = _run_case(_proc_room, seed, n, calls, difficulty, origins, make_params, False)[0]
            same = (env._proc_room_robot_spawn_count == env._proc_room_spawn_count) & torch.all(
                (env._proc_room_robot_spawn_pts == env._proc_room_spawn_pts).flatten(1), dim=1
            )
            out.append(same)
        return out

    assert sum(int(f.sum()) for f in fallbacks("robot-pool-fallback")) > 0
    for same in fallbacks("robot-pool-fallback-mixed"):  # each seed's batch holds both kinds of env
        assert bool(same.any()) and not bool(same.all())

    seeds, n, calls, difficulty, origins, make_params, _ = CASES["no-difficulty-negative-budgets"]
    env = _run_case(_proc_room, seeds[0], n, calls, difficulty, origins, make_params, False)[0]
    placed = env._proc_room_active_mask
    assert not bool(placed[:, _proc_room.FURNITURE_SLOTS].any()) and not bool(placed[:, _proc_room.CLUTTER_SLOTS].any())

    for name in ("mid-room", "mid-room-all-sink"):  # furniture at yaws no wall-flush piece takes
        seeds, n, calls, difficulty, origins, make_params, _ = CASES[name]
        env, outputs = _run_case(_proc_room, seeds[0], n, calls, difficulty, origins, make_params, False)[:2]
        poses, active = outputs[-1][0], env._proc_room_active_mask[:, _proc_room.FURNITURE_SLOTS]
        yaw = 2.0 * torch.atan2(poses[:, _proc_room.FURNITURE_SLOTS, 5], poses[:, _proc_room.FURNITURE_SLOTS, 6])
        assert bool((active & (torch.sin(2.0 * yaw).abs() > 0.1)).any()), name

    # In the small rooms the mid-room law's centre bound goes non-positive for some piece at some yaw (its guard), and
    # no piece seats.
    half_extents = []
    rotated = _proc_room._rotated_aabb_half_extents
    monkeypatch.setattr(_proc_room, "_rotated_aabb_half_extents",
                        lambda sx, sy, yaw: half_extents.append(rotated(sx, sy, yaw)) or half_extents[-1])
    small = _sinks("mid-room-small-rooms-sink")
    monkeypatch.undo()
    bound = 2.5 / 2 - 0.075 - _proc_room.MID_ROOM_FURNITURE_WALL_CLEARANCE
    assert any(min(bound - hx, bound - hy) <= 0.0 for hx, hy in half_extents)
    assert sum(s["placed_furniture"] for s in small) == 0

    seeds, n, calls, difficulty, origins, make_params, _ = CASES["origins-partial-resets"]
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
    seeds, n, calls, difficulty, origins, make_params, _ = CASES["origins-partial-resets"]
    for seed in seeds:
        sinks = _run_case(_proc_room, seed, n, calls, difficulty, origins, make_params, True)[2]
        assert sinks == [dict(zip(_HEALTH_COUNTERS, row)) for row in _HEALTH_GOLDEN[seed]]
