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

# Every scalar draw is issued inside the per-env loop, so the stream is positionally coupled across envs and the
# batch size is swept; batch 64 spot-checks the range's ends.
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
    "s20260101-d4-b1": "c14d4e8802aab494844e32b53d6ebd17d562d23804fb9aef79a4b3c827b872ed",
    "s20260101-d5-b1": "ab0bc9fdf39f9d96892422cdc3d98ac0338f3d45cb1d2d876994565d0570a779",
    "s20260101-d6-b1": "0381521c32738394d393957543529e42e3767fa06b2bc3e37f3891005d87ba0c",
    "s20260101-d7-b1": "865f516907e343e7dfe492b102aa85f3a1bfb2c22f8ddcb30acee5d6769b7988",
    "s20268020-d4-b1": "eac0378fac98fec1d433178eb140ee4c4a35e4013ac23d7040c513f395461a62",
    "s20268020-d5-b1": "a3f912b6ce8a060ab1f06e7fa0fcad47633d7e893bb2c78e96aed072de487897",
    "s20268020-d6-b1": "958f15da7bd38c721965f90ca1f5dfd9a61da2912462d0ebb1f274d2b97e160c",
    "s20268020-d7-b1": "d9973d344fb348fb904056dc56dd867a76ef49ef889f74800a18aa00b9844d3c",
    "s20275939-d4-b1": "a1b283125eb7a3057665b95eff651d01d367271956875e5459b673df5bf97888",
    "s20275939-d5-b1": "c010f5978f24a0c55e7c833656f08416c06b368b2229938f3be3bdb6b181d8c4",
    "s20275939-d6-b1": "d886214e346bbf5aa061ad473961b0646f6c2c9c7c15434fc58f524123cf4638",
    "s20275939-d7-b1": "c93045a6c803b5e5ab1917c40d99d78d10d827021f9e53a8341e9355ed65103f",
    "s20283858-d4-b1": "e9dc969e4ca7a5d5cb6ecd5107bfdba1b1df59613636537bec2b162367c6e223",
    "s20283858-d5-b1": "461f6fbe147e4ff77b9dabf1d80543c6a5a06ac2f4d725dda7dd76c718f105da",
    "s20283858-d6-b1": "2c81dacc615e59bd26351df772b3fe65358427822caa2baeec63bc8d40e280ca",
    "s20283858-d7-b1": "6a84207f52bcd04ba921693dc73ee8233212e8d9a654f3434cc2c92acf078489",
    "s20291777-d4-b1": "cbb314fe28c2e5d2af8c26f608cef529598636731488de07c2bd284957c19039",
    "s20291777-d5-b1": "02dece51fb1d2bbb6e554b1661ebe1f068175b5cbe53cfb4c7bfc004d90459c3",
    "s20291777-d6-b1": "dc95165733b22a2d1ffc69e2ce999624e0fdb45973dd7c69a8d292fe762997fd",
    "s20291777-d7-b1": "461c1ec7925e1afb083d95117d330fd08d3873475f5d673a93a03b59573f3e72",
    "s20299696-d4-b1": "68cf052c04c2bab20f09497727696bef247dd35215af329ae1de1dbe7e34a6fc",
    "s20299696-d5-b1": "17afc77b2697a594f25bafd67b0c7d907e82209cab42482c735b8e4045a7eb6c",
    "s20299696-d6-b1": "6c3843e901a883896bff3370828ae428916f82bc507fd5799046b2fdbb14f948",
    "s20299696-d7-b1": "ef1e8a6cbdc8443ba66b960d8587c01f699b1df2af42c8a1e03e1eea0d75787b",
    "s20307615-d4-b1": "3a8c12ef5ab40d809866d76d4e9b9696f5c6a8168c144384e5c86077db36d3da",
    "s20307615-d5-b1": "d4523bda11505b3b3e7ef156e89ed2991af2f877520e990fbf305f589ee0d4e8",
    "s20307615-d6-b1": "6e17e48417613943f937dfb619c4df6df23f3e7850f6716a11e58dd52f7be013",
    "s20307615-d7-b1": "81d502033f2635ca5e1ab09d5dea884dfee1274507e56b4e4e22b304aa89024a",
    "s20315534-d4-b1": "6f953733d60017dbc18acf31113c07451a48f7f2eff3e914eff7afa2efe540f9",
    "s20315534-d5-b1": "2b2e6d7b84770a46e661fc0c14b3ce5650e70c7d2adbb3e095f3e1ebb976e549",
    "s20315534-d6-b1": "79b95bbdcb737492e15daa4eb8c1b1acdb38231f5d27b9b1a69b594a19526d3f",
    "s20315534-d7-b1": "b7214ec1d00342298ae33052203b2589efc13392e6dbf59773dbe790b83c2aca",
    "s20323453-d4-b1": "1f95212ee412c3d1c380a852e01a45da8c509d77eb412cd6d645c38a8e38261b",
    "s20323453-d5-b1": "207bc8c600d17865fe81751743080560de566b3c6ab06f33955cd5f893852b23",
    "s20323453-d6-b1": "6c07fdb26ebd9f7b5d88f4c022c739cd84dc9de08b6e3e885aa121af4b7763e3",
    "s20323453-d7-b1": "8e980fe100552b073013b0d87642428f13f16e6975f373189847c16948883eb1",
    "s20331372-d4-b1": "7e49ac40b4fe6544f2bdc568a96df3ea63b987f3d71536abc0333bb0fcb0b215",
    "s20331372-d5-b1": "fc4ee7b510792cef2c8e1d01d466524dd132baf9e3d4059e71ea849060c44693",
    "s20331372-d6-b1": "d06cf9b45f8de8be3ff9dd566a930018269ecefa4032581aa955b6c8ee2bc6bf",
    "s20331372-d7-b1": "3c363156c99a9797433a42d5c7e85b23c690162983b2c1c993baef46a9ceeac9",
    "s20339291-d4-b1": "3a2b670597b466a74a4f2b9b3d1b8811d140fc16ff68c99474d6106733d9f239",
    "s20339291-d5-b1": "7a08e66e12411207ecc231d3a55dc9f25a55b4b094ae65f0cd0c5144e69d5bed",
    "s20339291-d6-b1": "83ab92fae9eae52178e689c55aac823652e691e326dabdfe6473d7e2c6ff6ae4",
    "s20339291-d7-b1": "e2450d4e18db11074245188552dd9571bd3ff2b8a40e101eee608f24d7a6be64",
    "s20347210-d4-b1": "399af6b953f66cd809c058ec5f960ccc180cfedb5a95a1e8d60eceb3d14290f0",
    "s20347210-d5-b1": "e7fd99b463a3dc8cb95f568a207a9fc9e7d1e4fd56f9ba3ae61c853c587bf2a5",
    "s20347210-d6-b1": "8babcafc5c561c5606703a901a198ab7d28bf812ddebc1c1aa0f2a08e6abe6d0",
    "s20347210-d7-b1": "e0f33438ba34a8b790cc2b777fcfb8d7a60fc46c8ca27ff741f1b68784db2f5c",
    "s20260101-d4-b8": "37cba900bf66c139786ba4eb6fccf05d2733bd38648b5d49972338ac861304d8",
    "s20260101-d5-b8": "7fd54dd329173d30c96b43a1ce964c02e61db7a285ffaba9219a67f8f468604f",
    "s20260101-d6-b8": "e6a438b2396af5d1d65a66bee52a6ba17a6921cc434e79439132a6a82a23d89a",
    "s20260101-d7-b8": "c2eadf6f2b75df7639442ee118ea2b3cc48ca5c5279db823546c785ee859074f",
    "s20268020-d4-b8": "5794754451f33ba0764ec9546911e21a50cc942f0692772f74cb75fce390edb2",
    "s20268020-d5-b8": "bb1914ee2eda943e5c62f5c2eca987a2a7473e475256f96912a409a58e4b018a",
    "s20268020-d6-b8": "e1c1d3455dee621594465755364a2551da66916bb429a35f9129c9b2feb4efb8",
    "s20268020-d7-b8": "f749437e9318a3eb96b894e63b48654e698c521ae7d4f7b9255fe58d4ef737a1",
    "s20275939-d4-b8": "442dc282456966b1929e51fbe005ef56db44157e8e1a3f5756d6cee21944922b",
    "s20275939-d5-b8": "3c4a01ba6153bc464b5086c5e27d8a648a584fea2ee6f163ad6f8b5c09a13bbc",
    "s20275939-d6-b8": "3f3f7068005e09b0abb7f2bb94ffd6fcac5067c7c9a30f093f309f18e7fc3a60",
    "s20275939-d7-b8": "5a623061c4091baa12d57b038cc0ba0f7705d71ab319540b4d36db6f375b387e",
    "s20283858-d4-b8": "940e9b635f8a18c8e443ceddbcd34c18597690a9a129c62d27391cfa88dc6681",
    "s20283858-d5-b8": "ae4f97708caf2a1876feb30094e8c24180b9131f1f478bdbb41b528ed5c16a06",
    "s20283858-d6-b8": "6e41af2ee6aa91572ffaf0a39e4f6c077cb4e6104e59d9007b9ceea382dd64d3",
    "s20283858-d7-b8": "9714e76dcc86a42e32b7cdd574888469aa0cbe10c2046216fe55866f756a9372",
    "s20291777-d4-b8": "5f5677c03cf9ac0f599da90125df8953cef83252e6ee5c3ca0149e13f3e3dda1",
    "s20291777-d5-b8": "ab2b58623310bf53f6b975f94d0a9fd2b1095b94777910f05bd0c63b64b9f703",
    "s20291777-d6-b8": "b0dcb543f9330d0d559960866ed73f16b75ce00165fe3fe25c0b4f079918ddd4",
    "s20291777-d7-b8": "2081df3c65c6ffc0e12a09c813232864c199da4d845169df27436c8e8f970cf5",
    "s20299696-d4-b8": "c195180ffc07ccc00a022b423f7ee156d7a08c551a60f90ac70b242026e00536",
    "s20299696-d5-b8": "eb245f740fa50dfe5e1b5b0026cc8a70e7dd0c39157055692f624ecf73994362",
    "s20299696-d6-b8": "066de8354be32ee438ddbe47720854a584f764e8c5bbb51c75513bb340e80d11",
    "s20299696-d7-b8": "241e6f0e00540edf7e460bfb09eff61125dd4f5e8a1c511aa35eba5ef6d359c2",
    "s20307615-d4-b8": "6d18acc189f7e909a9e26b8c48db855c014fbe5379ddd30ca4161ef7c5d03ebb",
    "s20307615-d5-b8": "90cda070b0395b67d7fe0718ccf4fa6fbabf1e1a81b8b89b173a4fd26502e070",
    "s20307615-d6-b8": "db49f3eddb4534c98cc89ee07cecbf73906bb119756b0151601e54317efbf2e0",
    "s20307615-d7-b8": "ba2a563398800f596a7354d140af71f18412679985e944c6a9ebfdfad7448250",
    "s20315534-d4-b8": "5cd5928657cf1e062b8b8624480655631b7b3451863a5025c6a4c91b8a83847f",
    "s20315534-d5-b8": "f95419617b3645f3c2207b8cc099e6c64e18287a2c16284f0a15156a0dcfc30c",
    "s20315534-d6-b8": "d996f69befb9e5a1051a411da4b9c78a51bdfe0958eace44ca13db937464e3a2",
    "s20315534-d7-b8": "ee1dcc262c62c86bfb6aa2b6bb7dc24ad4496fc452d9a7672328cc0cac9ba729",
    "s20323453-d4-b8": "234c33530144e0407d15d54f769dcc0a18b14d1f8b779ccdfc0c613d3de82d2e",
    "s20323453-d5-b8": "d97c8053130409718b878124c8e82e7eb38349660324e6a485531baec5e8142f",
    "s20323453-d6-b8": "73a511719fe643283750289c544bfd57cc366e4ac3419da5a99f768e7301a40e",
    "s20323453-d7-b8": "f4e808405521d63651891873bcbaa30e914f6611e2ccfd819042b3183ebaf788",
    "s20331372-d4-b8": "16e544034c6b209671d247295d92e38d6189d14b3280833ac0984819405d7cf9",
    "s20331372-d5-b8": "1f1c4b368ca287a6497374922d3b96fd7189ab1d4e17799582bc8a5e69942808",
    "s20331372-d6-b8": "9f59d26ac0907e4bc5ffae1dd1f01e1c7a6abcf4fcf68cec202bc4df531fc729",
    "s20331372-d7-b8": "c7614e6efa65cde502c22e693567aac9a958cf0cf3e05399e28b5ed638938cab",
    "s20339291-d4-b8": "0ab0881c221c08611e88beb2c3073471087c247003870ab1b413dc158b7a5ef6",
    "s20339291-d5-b8": "e46f08b47f463b67cf8e9a3c872fc1473dafad7eef91735f7c62d06abc722c49",
    "s20339291-d6-b8": "e79e1a25782345e6bcbdfa8715fa442c8d7d9f9d45cecfab08ae036bc54ce70b",
    "s20339291-d7-b8": "711ed992baa3546e97b78dcbd6d28cf788e82f64e47d7662aaed847dbaeda37f",
    "s20347210-d4-b8": "99478e984dd949a396d3a8e67baa6f09fb4cddd30b380bf5055b3507b63510f4",
    "s20347210-d5-b8": "aaf861e421ab84f8409289ea02c6da748f796c74d7aa6bb39e7d3f3ce6bc5193",
    "s20347210-d6-b8": "e901b5579b8be8e0229397617f6a547bc9450f12b41dc663a534d16f716b8a52",
    "s20347210-d7-b8": "fc819a3667c2e25e419638a686652b7729e70bf8c0404971ef2728df9738ec45",
    "s20260101-d4-b64": "3c2e8b4dc676ece2f8e08d073e72548348f7c8bf4e8e3f71a0346bc971eb99f8",
    "s20260101-d7-b64": "dc8546f974d59b79e89e32cd83ccbf999356bc7b8ad69a0d73680eed3cf80a10",
    "s20268020-d4-b64": "cf4af5b9709cba11f78e0af1d733c5129961da93cf67cd486dee54dce4157ec1",
    "s20268020-d7-b64": "3d9d555e0a7db1f8b15f15034514f5e0128cf2badd2af224d77e2c9843614901",
    "s20275939-d4-b64": "3831cb91a298309c717b66b912a9a8eaf6bdc6acac4a8c48ae31c3f1826507d6",
    "s20275939-d7-b64": "2dfcd7bafa0470898f34a230acecc5710567e04e12de40321ca90249d3e62e00",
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
    20283858: "62d46eff44ace82f3daec61d2bc167554debe85951caa5240d09c37d259ff4eb",
    20291777: "c5d69498f5b37d6a5252db81a504ba47081eb1043ac3b85f106d8a82edcd3144",
}

# The health counters, a row per call.
_HEALTH_COUNTERS = (
    "bfs_failed", "envs", "free_components", "free_largest_share_min", "free_largest_share_sum",
    "free_multi_component_envs", "ladder_passes", "parked_clutter", "parked_columns", "parked_furniture",
    "placed_clutter", "placed_columns", "placed_furniture", "spawn_count_min",
)
_HEALTH_GOLDEN = {
    20283858: (
        (0, 8, 26, 0.3870967626571655, 5.874053716659546, 7, 5, 5, 0, 0, 76, 8, 44, 120),
        (0, 3, 5, 0.8264925479888916, 2.808238983154297, 2, 0, 0, 0, 0, 30, 3, 16, 200),
        (0, 5, 12, 0.9218934774398804, 4.8925527930259705, 3, 0, 0, 0, 0, 46, 5, 28, 200),
    ),
    20291777: (
        (0, 8, 22, 0.46755725145339966, 7.07785302400589, 6, 0, 0, 0, 0, 76, 8, 44, 200),
        (0, 3, 10, 0.6572327017784119, 2.657232701778412, 1, 0, 0, 0, 0, 30, 3, 16, 200),
        (0, 5, 8, 0.9928300380706787, 4.987724721431732, 2, 0, 0, 0, 0, 46, 5, 28, 200),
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
