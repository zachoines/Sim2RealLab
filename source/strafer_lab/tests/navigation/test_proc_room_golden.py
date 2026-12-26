# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Frozen-output guard for the room every ProcRoom task builds: the generator with the arguments of its event term.

Pins absolute values: one digest per case of the generator's output and its RNG stream position, over full resets of
envs at the origin and over partial resets away from it. The partial resets' health counters are pinned by value. The
frozen manager hashes see the arguments but not the code that consumes them.

A diff is a change to the room, not a test to update.

No Kit, no GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch

from strafer_lab.tasks.navigation import strafer_env_cfg as _env_cfg
from strafer_lab.tasks.navigation.mdp import proc_room as _proc_room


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


def _make_env(num_envs, difficulty, env_origins=None):
    entities = {"room_primitives": _CaptureEntity(), "ceiling": _CaptureEntity()}
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene=_StubScene(entities, torch.zeros(num_envs, 3) if env_origins is None else env_origins),
    )
    env._proc_room_difficulty = torch.as_tensor(difficulty, dtype=torch.long).expand(num_envs).clone()
    return env, entities


def _room_params():
    return dict(_env_cfg._GENERATE_PROC_ROOM.params)


SEEDS = (20260101, 20268020, 20275939, 20283858, 20291777, 20299696,
         20307615, 20315534, 20323453, 20331372, 20339291, 20347210)
# The room's events draw the difficulty from this range at each reset.
DIFFICULTIES = (4, 5, 6, 7)

# The envs of a call share the stream: the spans and a seed for each room's pieces are drawn for all of them at once,
# the spawn points env by env. So a room depends on its batch, whose size is swept; batch 64 spot-checks the range's
# ends.
CASES = tuple(
    (seed, difficulty, num_envs)
    for num_envs in (1, 8)
    for seed in SEEDS
    for difficulty in DIFFICULTIES
) + tuple(
    (seed, difficulty, 64)
    for seed in SEEDS[:3]
    for difficulty in (4, 7)
)


def _feed(h, tensor):
    t = tensor.detach().cpu().contiguous()
    h.update(str(tuple(t.shape)).encode())
    h.update(str(t.dtype).encode())
    h.update(t.numpy().tobytes())


def _case_digest(module, params, seed, difficulty, num_envs):
    """Digest one call's observable output plus its stream position (the trailing draw)."""
    torch.manual_seed(seed)
    env, entities = _make_env(num_envs, difficulty)
    module.generate_proc_room(env, torch.arange(num_envs), **params)
    tail = torch.rand(4)

    h = hashlib.sha256()
    _feed(h, entities["room_primitives"].body_poses)
    _feed(h, entities["ceiling"].root_pose)
    _feed(h, env._proc_room_active_mask)
    _feed(h, env._proc_room_free_space)
    _feed(h, env._proc_room_spawn_pts)
    _feed(h, env._proc_room_spawn_count)
    _feed(h, env._proc_room_robot_spawn_pts)
    _feed(h, env._proc_room_robot_spawn_count)
    _feed(h, tail)
    return h.hexdigest()


def sweep_digests(module=_proc_room, params=None):
    """{case-key: digest} over the sweep, with the room's arguments unless ``params`` is given."""
    params = _room_params() if params is None else params
    return {
        f"s{seed}-d{difficulty}-b{num_envs}": _case_digest(module, params, seed, difficulty, num_envs)
        for seed, difficulty, num_envs in CASES
    }


_SWEEP_GOLDEN = {
    "s20260101-d4-b1": "49ec7e7e165df04966d88b68a974acb441d4e4d70891f07c77ee6c089b8792c9",
    "s20260101-d5-b1": "0da0a64ba1e7302db12ac2a853315bd0cc330aed9351dffeb236e8d481cb5b06",
    "s20260101-d6-b1": "887e50bdf28f53e6157c2dd86df6d46ddf0d7d7bdd18c7f7885c7e3a0b23e51d",
    "s20260101-d7-b1": "e03921c45a75b6aa43e79d3bb7d22fc2cdbbf8f3b2e1c7307f73c84b11c5f2ab",
    "s20268020-d4-b1": "c966a459276621b4af23eb743de0a13c1c32d75158accf784456f063428039e6",
    "s20268020-d5-b1": "90eac7cbddb25e28d7d5bb141a1414f9c485b589dccc9e7883c6412e2a289256",
    "s20268020-d6-b1": "784e60c1966187927802aeddeb3ee259cac0d422a16c14cf1346cd0ba4cb8141",
    "s20268020-d7-b1": "12fa3091242622c3ef8466fd38101f0772430a8321d16ca8aaa97c1a41cd353a",
    "s20275939-d4-b1": "18b6f1750e5b16fd6c1fa1c9863dfb49be9970e5d34457cad85e0f8c825270de",
    "s20275939-d5-b1": "3bd0ceab68074ddfb8085f8e62a02874055aaaaefa628f29fb99be5d145e0ba5",
    "s20275939-d6-b1": "103a32853fec33707b46a9fddedcc5513fc02e65502dd1164d041ee82898bd1c",
    "s20275939-d7-b1": "048c8e007e51594ae45c26f8d8d0790de1ad1213de4dbb2276bfe0950c135d00",
    "s20283858-d4-b1": "40cd07986408b44272a3b5efb3981c76a64b470672c37371e7ab74d76bdcaa4a",
    "s20283858-d5-b1": "7a68b1132c53902832fb7b29d2d85a44de0ebcdc1c171e8ec0e8f6f397040f63",
    "s20283858-d6-b1": "d45781cbc1a6279fe3db61e9e9e74a1d82a08c05d2644061eb6c27a00f90315a",
    "s20283858-d7-b1": "171613f67156562f7145b1cdde3a1a85e4c65806fddfaf0eb9f1fd197924a532",
    "s20291777-d4-b1": "4c404c1b6c92e7ca2af559751b117623012cbca28dcf43f45f1112db4a6135da",
    "s20291777-d5-b1": "b90c9faa08dd47f2089b71aaf60f2788d749cec0b0edb300d5cd25e733207a0a",
    "s20291777-d6-b1": "3a526081ce1714276910ee79022fd56b2f324dc51eeb4821ad8aed396448b173",
    "s20291777-d7-b1": "857bc40ce6ba1ebadeb8f06949d3d319fadd42e36265ac6ff70c79edf5a32221",
    "s20299696-d4-b1": "cff82242ff3c0607297286a081e875c5eb74f11d94e9b2c4a93542582285a0c8",
    "s20299696-d5-b1": "cd512c293e0389743693c01d9fcd9c733d5c231c2d22582e9d32ee115241ac3b",
    "s20299696-d6-b1": "617071a41e6db5440cc903f9b4819d75a7a098548ea0cb6f5dde8c0f954b04e1",
    "s20299696-d7-b1": "1b4a5ff71295a0a51a8061f73838e5fe7e05965dec85aa571ff04eccf3676d3d",
    "s20307615-d4-b1": "00426e890239a79c1c5154772f9abb8047224def1adf7fd1bdca740b112920f8",
    "s20307615-d5-b1": "ec09f310fd53bdd90f100d858e677eb415833a145295a3a888d6dd264cbba846",
    "s20307615-d6-b1": "1abe35f0cbe5046b0310af3740046f6df2f38024e6135e4a316c939ad403c364",
    "s20307615-d7-b1": "0bb67edb7345ea7a5d5e571e2bd947b68d4377eda0a3e2b89d76de62ceabe2ab",
    "s20315534-d4-b1": "5e6bb4e94d9f08956043fa4bba3ad5d4252c2daf2528d467ecb8d8e1236468ef",
    "s20315534-d5-b1": "56b5497bcee2d343fbd52be6751682893025c828938ae765e9f6f927dfd8fc3b",
    "s20315534-d6-b1": "ca73c9ce2dffa1332b6858cac2ebb4989bd11ba1aba9ee294334323bce19a89f",
    "s20315534-d7-b1": "93d0dd1164fd34a290f3a7fea930b644eaa97c41161f408ad96a413fa422a77c",
    "s20323453-d4-b1": "e0dcf9fa91ba3b835859ce1a16ac7f0c7197458827271b2a45b2969fff636e4d",
    "s20323453-d5-b1": "ac14e4279a5dfbc7c85e876729b81d471d90ebd15473ba64af2ad1db26a6d9b1",
    "s20323453-d6-b1": "fdda732b903e25db4bf719c1688db51782cdc9984d30bc89c051974e3ddc3568",
    "s20323453-d7-b1": "681860ae684d6841f1d5cf46c06a69348c74b0828e324aeff68ff47d07c13f4f",
    "s20331372-d4-b1": "30de568bc9524c7d62050db14c166be0b9dc51a822d23bce87b01ed69590b873",
    "s20331372-d5-b1": "0abe755bd2af8229f744b12066b97f966946b512dbe254b785ecabaf107f5887",
    "s20331372-d6-b1": "5b2a77a51377961372e258dc1d0b92b4f4ad2f7f19297828b85f450c395d5ac2",
    "s20331372-d7-b1": "01777016ec61c23a7f85e1464aee99a34312c6f291b367a1d8932f838c639872",
    "s20339291-d4-b1": "760cfe3347702081dba3c8cf8cf4cdcea5c60b5287f0f566681e1c78c88ac575",
    "s20339291-d5-b1": "20b9a5a44afb9c7a6d82b48edc2964ea120e23d0504e307b44c8ba735ed668ed",
    "s20339291-d6-b1": "38e80559fa30162c482ee9439f99b67050144c852de693b9ad54dd7a893b9166",
    "s20339291-d7-b1": "95ffaca30e189745a3cf8dbe0e77334fd6380cccce20d8eb5d6db3db71b5b5fb",
    "s20347210-d4-b1": "dfa1f68ba30d45cf9f331e4399881a03a6cf4a843111f050e9bec4fe9ccef827",
    "s20347210-d5-b1": "b816695eb0a2eed3cf346c3bfc6947f169fca49596787cefa8623eaf9e77f7a0",
    "s20347210-d6-b1": "c836d199c15b24bfca2e2bbae63595ac4b6fdffbb2303e69189b1df2e64483df",
    "s20347210-d7-b1": "141662c24b6d19cfdf23cd6d65118a1f8d36b33d3953b12092c198c2d0851394",
    "s20260101-d4-b8": "62fa27b058d9bf7d10ea945c2a117dc60b4de1304fc0a4af1282102c5c88caec",
    "s20260101-d5-b8": "1605e3700f5f85311a5bbef6c3300b8f3fa62bf3e127a6ec82ce80123fa03532",
    "s20260101-d6-b8": "bd7a458f20a93ffaf1ff87e4be4332e4fc9db42897ed5fd7e1c2876492f2f59b",
    "s20260101-d7-b8": "45f0ec2c441b4fddb4658967be25ee6a0155b180e05f5849b59d59d22ade57ff",
    "s20268020-d4-b8": "315573d3f10db83e258dd3cc7271485595456124ce08ad355909b82776a84552",
    "s20268020-d5-b8": "daea0f22ebbec8eae8e969f439f3c277f45081bd21d06c7b481a8968c1f69fb3",
    "s20268020-d6-b8": "4bf08855872fae4ac9e823b438f7823c32024147c58b05233a62a9ad9bf9fa86",
    "s20268020-d7-b8": "eb98746183d0b2d33ce2d84adc6c5977ad801f7e99a2b2fdc9d9fba427b91a32",
    "s20275939-d4-b8": "8824fa277ac1a92dada4bc56eb1685be3d89e17d4f54ab6c1e6e4b54494eaed6",
    "s20275939-d5-b8": "e7c50511fec3f9d229e606cbc7bbe31a6708dffcb643b396dc0c18a4011f7b83",
    "s20275939-d6-b8": "b688120fcd393cb1fdbadd536a08c239892a017e24b4fbc6631c6ca3191e4b46",
    "s20275939-d7-b8": "b608a2addda52ec94eaa1296ff1d02a33ac30592a002418f08fb6b20123cf9d5",
    "s20283858-d4-b8": "d3c5e80c0df8e8a5781bc355837948de3b8cadca40984b079184a8f8ba7de317",
    "s20283858-d5-b8": "48f6c800306e6d4cb9724ebeca03c768b732d55fc0980c44acf97d5a03bd32ae",
    "s20283858-d6-b8": "831c598ec7337611d88b496fd7764053a0aefaedd077f67d0fc31bc05c4b515f",
    "s20283858-d7-b8": "9d00036db66f31dcb5344f5fb95cfefd1b086fd4fb3184c13406ea7f4d99dcca",
    "s20291777-d4-b8": "4b2aec1bf6e79d7c2c1519615979ea90b289304d04f15fbc3a1683eaa97d241d",
    "s20291777-d5-b8": "1264b87e677ea61cc753322bb010de5465ec37ec3e33e478684bd61c6f9119d9",
    "s20291777-d6-b8": "165239cd5c7147b1bb8f47518830dc1c64d96f9bda29f751ca07c7f2272eaf41",
    "s20291777-d7-b8": "6cacf1602bebc50ebb88aefba210e165fc75baf96f5cdc7a1fe41781b1fa3ab8",
    "s20299696-d4-b8": "09ce859295e60e4ab32e512987727705324af9667007cb2a80ca0eb6e2306a13",
    "s20299696-d5-b8": "d1bf30f22230d1701ccb7d63b14db6b618ffae8ae313033daeacc3d2e65eb9bb",
    "s20299696-d6-b8": "6416d26a09b7b1be435ff55ca0039ed176f8a512935a6d465b19a9492e5d1a85",
    "s20299696-d7-b8": "24aa502600c0fe48dcfdeceae978c8c6e428b19619a14b622508c6763be2a566",
    "s20307615-d4-b8": "da2790a139f40a608643f9102e389c465d3c75beb988e5bea4bc3572d5cb01eb",
    "s20307615-d5-b8": "383a0cbb0bb90a2a32068e9b9e504d7fb3aaf7e92a16d8a9c996161a366d7f21",
    "s20307615-d6-b8": "4ebe92f1a1f5954b5383146f45666bb76de4a00f98e77948e904a08585519b4e",
    "s20307615-d7-b8": "8b88472161c66335c2faab4cab7b1d68baae91a87311e51efb8fecc92381c5b4",
    "s20315534-d4-b8": "58fe5faf638a21b60dd072bc8d99d816e808650d1a78feb301d39d05745f68af",
    "s20315534-d5-b8": "09f05565e56dcd4ba93bdcba4b616f0223fafe4d8fba87323e7b8282d152095b",
    "s20315534-d6-b8": "a99d29039993d4f93c2290233efea6b80b2a67e62b2b13eeb59340218360fd0b",
    "s20315534-d7-b8": "8265738147bad6fcf2534111643d06bf1c07fdde0850816c44b4281cca5bfce7",
    "s20323453-d4-b8": "587f183eefcfe4a3fe71ef2b7af59fef303376900cbb6cc7effd3a8afce2ab49",
    "s20323453-d5-b8": "aac75c961725c39050f96ececaa512e3fae63c793ff90512febd16833a19593e",
    "s20323453-d6-b8": "6c8c009b92edfe8beb73019d1a1a0610c5019f04adf36b692febaf6cf9974922",
    "s20323453-d7-b8": "2f9276c536faa6c091f83e3dbb201a417d4cf485f2b02e51960bf3a7df652eec",
    "s20331372-d4-b8": "310394e82dc6b5b266a2445440c3f64678376337585167c2b680c282c9beb1fe",
    "s20331372-d5-b8": "caa006b95dd8301f5cb21e62296b3d23cac51378aff8daa351eb277fd135a965",
    "s20331372-d6-b8": "d8dd1c1f4096eac6646f0c0eca4b24e57d748d190cb23f61221691e8740df8b0",
    "s20331372-d7-b8": "68e1a65948d06885aded94024c68ddc5687a50fc7b1d15c3b7f846b9f10dcfe1",
    "s20339291-d4-b8": "f2b55acd53595b319e24f865d5322c8b487199ca08924bd7c5e15a2515b9e290",
    "s20339291-d5-b8": "7d453220cc1f1d8cff662fa16213a02bd521a2c0f87c738877b1f55d4f385576",
    "s20339291-d6-b8": "c56ed285a6adf369071379fe5dd9685c4e4dfcd38c3a46cc880157fce6628192",
    "s20339291-d7-b8": "5d3c86037964043955935e50a7be664946281e99e62e01911c7da694b05a746c",
    "s20347210-d4-b8": "9914687c2390c9fbd8c8d762ff78a562aa20b3f65be09b62d973843a31479ad6",
    "s20347210-d5-b8": "df3f1d1cc3d3839420f0e7a3a3b969afc01c7883ebf4004c78b7b54e7c49acee",
    "s20347210-d6-b8": "a327c33bcf8400bfa8f18bcaa9dc77f1459559a4c648543984f9959d8cea86c0",
    "s20347210-d7-b8": "be9d29d498aa1cbbf955712bccc128645c1c040bb2edcd11a6a575c0728024d2",
    "s20260101-d4-b64": "4c9f78711ae937cca5a3f76c718180c2b95fa313d3d3023461e03699737ed9f1",
    "s20260101-d7-b64": "51166ee8d12d1639627763a70a4077d1353a74d3599575009c77fe0847e6e5bf",
    "s20268020-d4-b64": "63c06f19f9f80c6532159d2e98be29e645d61af157f37d5bed864e049045604b",
    "s20268020-d7-b64": "c567352a3e299e3e90f3b4dbd8267caf486701737f9885dce05e0f0e253e3d6b",
    "s20275939-d4-b64": "63f40c2e3f05c6ebd62cc113af02bbfa156ce4e4d6db45ac456230d5c0e4385d",
    "s20275939-d7-b64": "f1d39f15ca599a0dcfdba2ab5386df64d7515faacb32bbd5520428142bb19ba1",
}


def test_the_sweep_covers_the_rooms_events():
    """The sweep's difficulties are the range the room's events draw, and its term poses the
    ceiling, so every phase those arguments reach runs under the guard."""
    difficulty = _env_cfg._RANDOMIZE_PROC_ROOM_DIFFICULTY.params
    assert (difficulty["min_level"], difficulty["max_level"]) == (DIFFICULTIES[0], DIFFICULTIES[-1])
    params = _room_params()
    assert params["p_ceil"] > 0.0


def test_the_sweep_matches_its_goldens():
    got = sweep_digests()
    assert set(got) == set(_SWEEP_GOLDEN), "sweep shape changed — goldens are stale"
    diverged = sorted(k for k in got if got[k] != _SWEEP_GOLDEN[k])
    assert not diverged, (
        f"{len(diverged)} of {len(got)} cases diverged from the frozen output; first: {diverged[:5]}"
    )


# ---------------------------------------------------------------------------
# Partial resets of envs away from the origin
# ---------------------------------------------------------------------------

_CALLS = (tuple(range(8)), (1, 4, 6), (0, 7, 3, 2, 5))  # each call's env ids, in order on one env
_ATTRS = (
    "_proc_room_spawn_pts",
    "_proc_room_spawn_count",
    "_proc_room_active_mask",
    "_proc_room_free_space",
    "_proc_room_robot_spawn_pts",
    "_proc_room_robot_spawn_count",
)
_PARTIAL_RESETS_GOLDEN = {
    20283858: "8a3393a1263c49a4ab53bfed5679c7641fa477ca16fa57394aed65990ce05dde",
    20291777: "9c00d37fd4c8861226f83df3a482041a19260a7a8046559ca0194b1c94c923ea",
}

# The health counters, a row per call.
_HEALTH_COUNTERS = (
    "bfs_failed", "envs", "free_components", "free_largest_share_min", "free_largest_share_sum",
    "free_multi_component_envs", "ladder_passes", "parked_clutter", "parked_columns", "parked_furniture",
    "placed_clutter", "placed_columns", "placed_furniture", "spawn_count_min",
)
_HEALTH_GOLDEN = {
    20283858: (
        (0, 8, 28, 0.3273703157901764, 6.066758781671524, 7, 0, 0, 0, 0, 76, 8, 44, 158),
        (0, 3, 8, 0.7682926654815674, 2.7678484320640564, 2, 4, 4, 0, 0, 30, 3, 16, 189),
        (0, 5, 11, 0.9158333539962769, 4.8351715207099915, 5, 0, 0, 0, 0, 46, 5, 28, 200),
    ),
    20291777: (
        (0, 8, 20, 0.5249597430229187, 7.3747952580451965, 5, 0, 0, 0, 0, 76, 8, 44, 200),
        (0, 3, 9, 0.6890156865119934, 2.491503655910492, 3, 0, 0, 0, 0, 30, 3, 16, 200),
        (0, 5, 19, 0.3361344635486603, 3.6852275729179382, 3, 0, 0, 0, 0, 46, 5, 28, 170),
    ),
}


@pytest.mark.parametrize("seed", sorted(_PARTIAL_RESETS_GOLDEN))
def test_partial_resets_match_their_golden_and_counters(seed):
    torch.manual_seed(seed)
    i = torch.arange(8, dtype=torch.float32)
    origins = torch.stack([i * 10.0 - 35.0, i * -7.5 + 12.0, torch.full((8,), 0.25)], dim=-1)
    env, entities = _make_env(8, (4, 5, 6, 7, 7, 6, 5, 4), origins)
    h = hashlib.sha256()
    sinks = []
    for ids in _CALLS:
        sinks.append({})
        _proc_room.generate_proc_room(env, torch.tensor(ids), **_room_params(), health_sink=sinks[-1])
        _feed(h, entities["room_primitives"].body_poses)
        h.update(b"ceiling")
        _feed(h, entities["ceiling"].root_pose)
    for name in _ATTRS:
        h.update(name.encode())
        _feed(h, getattr(env, name))
    _feed(h, torch.rand(4))
    assert h.hexdigest() == _PARTIAL_RESETS_GOLDEN[seed]
    assert sinks == [dict(zip(_HEALTH_COUNTERS, row)) for row in _HEALTH_GOLDEN[seed]]
