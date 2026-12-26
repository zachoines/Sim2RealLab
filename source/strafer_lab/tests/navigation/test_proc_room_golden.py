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
    "s20260101-d4-b1": "8b92f44706b15515e7053f0924615fc5b9a05a77d5c4f5af165f735862b68ebc",
    "s20260101-d5-b1": "bc902c7faddd232cd0a2e0963d390e23877c5746f16392861d77b96bbbfc911a",
    "s20260101-d6-b1": "81a8dbf2b3ed4a404e7e396dccf145bd2a5101114c901ea6489ded19a0061a65",
    "s20260101-d7-b1": "3563626463ac9cf26cc15325e193a2d6bcc8e5bb5d997ef4ab96385db7227b15",
    "s20268020-d4-b1": "5fa42bfe1bc079235c63bf131aa25732f8aa0557e41c785a9ca50b737643e11f",
    "s20268020-d5-b1": "82b68c0e49c1e1fdef8c256f072049f37033f5e004264230c2b215fdf45c8802",
    "s20268020-d6-b1": "9c10304dd1d2273725648980d75af551e639fde44dea957e49a739dde8f6e893",
    "s20268020-d7-b1": "03d979f4a89f88b6f366bcb861d5c6c82636f98b2da0de1ddc304f87bf8278db",
    "s20275939-d4-b1": "f949f76a30da32bde6d6c6f785a23215cc6b5177c71c63c16cb18840e2809d9b",
    "s20275939-d5-b1": "8135fc162ee2d98a1d67a9a2601179a0b203b0011e70a19da68f088cd37f4d76",
    "s20275939-d6-b1": "7ee863454230ed58d063b7e53a298779d6971ff5f3c344ed6a362b6c4af5ec9c",
    "s20275939-d7-b1": "b0413999705a7d85d9802f6a3dad05f1b35a38ca5eaa47ee049049b286201d71",
    "s20283858-d4-b1": "3dfd6c30b1ccdd6518fc4fedff3162e045648625a5813933faf5170b1a9dbbe6",
    "s20283858-d5-b1": "75b147a37e282e428ac9fa724fc2475643615cb510ec3650dd7cafa3bbb89a90",
    "s20283858-d6-b1": "cccc983557cc11ac47649968acb73240017c73b6019d82e519645e4484003f8d",
    "s20283858-d7-b1": "df60fe0fe571c21f67731946de011fba2e704788e9b580cf129a6a5c600bc3d2",
    "s20291777-d4-b1": "82684bddbf19085a391524d1225fbe5e2d3a42de9555862d4b021b9ccd642b78",
    "s20291777-d5-b1": "9505c517b608fd0b2b588450eabc65ded721a41f5a09ec3553c31574fed65532",
    "s20291777-d6-b1": "ae23ec53942eaac5075fe021bb39b1e5472c33eca2151e4eb3c314f4612726a1",
    "s20291777-d7-b1": "38c3440295be685f4a8628877cc5319efeed65b62e002eb266fc3c7127b0f03c",
    "s20299696-d4-b1": "6f7db0a804803db7649fa8e7c5a5fda74a44fa0cc75bfd4c7afdd3a15dd8be01",
    "s20299696-d5-b1": "1556aae584fa0746ccbd57e81a052f7b2e370fc8a088256019348f7148f615f1",
    "s20299696-d6-b1": "edfb12a55027c6de94308503c6dde3d92f8f83d2fc594e9f663c15e39da88845",
    "s20299696-d7-b1": "7cb0f808ade8c1ab882469b9848133170d61071694b7f69440201b2bb5d81764",
    "s20307615-d4-b1": "8afefe6e5b7b2b7e8b1fb899768711c1ad23ba31fa253cc0d880164f2c1b257c",
    "s20307615-d5-b1": "ec1f92fd4b73b0e49e81928c62db20ba1f795f87b0d4d325309c2aff5dc1ef45",
    "s20307615-d6-b1": "096b5b475106924758caa353b0ea89629e968849d7aa3dd59a1d3febb7fe6d0f",
    "s20307615-d7-b1": "4db2f1436b824ec00160796b7abb488b94694d3425e01acc03bbe5366e75964e",
    "s20315534-d4-b1": "9a7353678a931c2ab967b1697843e447b26ef1ea40161186e701fbdfa2df7521",
    "s20315534-d5-b1": "b6f787f262976d531217cc676587e60d3de6f1934876382eef319345e9dd3dc8",
    "s20315534-d6-b1": "0d014801f9b6640a65de6ee0af5e9eb735b44dad5f7468b5ddbde3593735f67b",
    "s20315534-d7-b1": "0841b38d161f62ce6103c776a744a14a9079e26eff079c69969d8d661019a51f",
    "s20323453-d4-b1": "cfd2fd904d4f0f3569ce5e12b86f629a222e2d1142e9cbb9f18b82b55caf6c9d",
    "s20323453-d5-b1": "629fe29fa5e4df096aeceecbcd592de9fa3af0ec71588fd20bc0088da5bece72",
    "s20323453-d6-b1": "a1d6a6fa680a0725ef394955c9f12db51e402902afc8cf40be984c015b46f801",
    "s20323453-d7-b1": "fc3ac6b4e74763c2d94da161151ff5ea05b794555197b832b3432ef0ccecbb6e",
    "s20331372-d4-b1": "d5d46455f1f80a65a1501115a1d87e7188924d9f4bb864921c51246eef0c7249",
    "s20331372-d5-b1": "249e3f9241b5c4671046331061aee3ea385e433904438aa66a38bef6803c23c0",
    "s20331372-d6-b1": "cc239b8a09f54d20d722833e19696206c2f362fc1aceb06d9e7b7686b6e12d64",
    "s20331372-d7-b1": "f45352a366955e1f57649847bfbf24843d8e6e7ff863c6157a8f7ae45221606f",
    "s20339291-d4-b1": "d815ddcc3d0e5afc1529f4d2e8568b3d24d0d512cc247e28de6f59a84ad9c251",
    "s20339291-d5-b1": "a357ba28d42260f7ee129229ad1750388c50228dd331fefed3248873fbaa3498",
    "s20339291-d6-b1": "75db2ca403bd60ab8b6bc4546867b11e22ce4370a265e7d13b397dd3f948a534",
    "s20339291-d7-b1": "82304a0ff2b6fbd221fa1eb4d69219e25bb0ed78f3f8d8aa6c72ce64aa68068b",
    "s20347210-d4-b1": "1e5deac7056893c69d6b91f26b5dd11a8af474150b9e98e342fcab18b31ab12e",
    "s20347210-d5-b1": "59aa0f38bbfbad9f0b1bbaf579f6dbd0785a6f2763810b5930943782242ac254",
    "s20347210-d6-b1": "d8770cca37630b7e493f3457589bf4571dcad5f006193b809ac7a531ce38bf73",
    "s20347210-d7-b1": "b2b4856ed38285c9f6054c268f8ba6bc54bb3ba49ad92a1c0a7d3b7dc43324f4",
    "s20260101-d4-b8": "694a738e05c867ac5a8762799f4c02a9541504d404738adcba218cc90b344b69",
    "s20260101-d5-b8": "4ade157a93fb25403dc02230b8ede48215d66a63a1995bd61445a98ab8ad99b4",
    "s20260101-d6-b8": "621d011676140c018144ab442a88add85804c05cb222f46e0bc797b5d613dcab",
    "s20260101-d7-b8": "dee85a22e111ad42b701581bd9c696e2dcede834cfea445382917fe5c8d52b5a",
    "s20268020-d4-b8": "0eaa2e245a9160089cd3806c9e3e9ddc71fa1b7d5b1a7ed3b67478dd74b230ec",
    "s20268020-d5-b8": "db0a7903c409853c2b350d9edb076d3cc10b6a2e0be9cfb38bcf3a9d3a310a1e",
    "s20268020-d6-b8": "53fe31ed00959e10e3054bb4379972425c9f5ca7108d796e4103c66d16dbe545",
    "s20268020-d7-b8": "6141394eb86bf518c76aba3330b8bc63373c60813ce01fea894c7c718a8483c0",
    "s20275939-d4-b8": "6961ed3a3a972d9dca35d7a670d85982fda8ee7f5752590699e42f8e5a8c6a97",
    "s20275939-d5-b8": "f0c04839ad19a0f08de833a4457391eea32a014ecb7b62c6be33a484f1ecebef",
    "s20275939-d6-b8": "69aed0695de64f2884fa55388b43ad0f35205e67e4ff24cf2c32400c6ec013a0",
    "s20275939-d7-b8": "d09b34e9a1fb9d0800e35213810310ddc61c461596d2dcccac3217b308ab2c2e",
    "s20283858-d4-b8": "2c7c38816bbfbce3c538639fcc102c8027443318d2e27c95d6b847d188395b8e",
    "s20283858-d5-b8": "d288bc820f5b67043026cb42f9ce426380c89ed01ae4d540ce79247ece6a3bcc",
    "s20283858-d6-b8": "3be751a1b9513a7b6ec3b0d2609557c190829643fc5d31f35e29e9730880e521",
    "s20283858-d7-b8": "53b531562532be40e574f47bff601e529e98a37eae8dfe5f9f0a40b5cacb013a",
    "s20291777-d4-b8": "e699bd5be5dee4ea93ddbc11df4878f435192c823a5e1698dbe2a6b5fd8a6261",
    "s20291777-d5-b8": "133f4e02a8f5299def0d443f305b9ac388c1a30c69f6a50d4013f652307817a5",
    "s20291777-d6-b8": "d4ea2e89ecdc9ea6822ab905115509fc93b29e34eede003a5535918bb4f8221f",
    "s20291777-d7-b8": "402745bdd6595fc5e286508415bbaf0b2427b84ee14adbbe08dbe1821d165c2f",
    "s20299696-d4-b8": "b2692ebf2212fe8e275e1cb5bbeaf5f9338894a6b4287b6163c4bacebddd9c6a",
    "s20299696-d5-b8": "43844ca36fb84512f0f21bc1ef57abb12ec40e63b7e5baceb6ca55f0d9c53ed3",
    "s20299696-d6-b8": "af9a26a2f315860728d128bfe46265c5669b0b15cdfbe75794e5cd59f8ae9770",
    "s20299696-d7-b8": "10122a2cda28376bad6eaa3185b8d2785f2020920bc7452569659942716f1c20",
    "s20307615-d4-b8": "6486f1b2e9895e696c62c3adee078a7b44b6ae9e98f0185e7b2e33259eebc52b",
    "s20307615-d5-b8": "a84af0695c2c9cac9c753500b2d6bd7d994d1db6873c8bac5df5c73bb7183675",
    "s20307615-d6-b8": "197c40ff4b3aabd9236cc47891fe07db645ff96e91373d7a5f5b37f0261a73d6",
    "s20307615-d7-b8": "bca3d24af14f5a53f00d18038d000549d8dfee212aee261fa429221ec7601c09",
    "s20315534-d4-b8": "f5a62b5a0ea0ec7046b743ce9f098e0ebdad8089d0471e555acbe7098b4ec55e",
    "s20315534-d5-b8": "7845529360e39f97ca793097aee8e204a68ff7a05103e24a5465061021f72460",
    "s20315534-d6-b8": "89a6490b9b5f220ba18ccfb2eb5e6903ae8f5a621b8b734bcbfc95206c179c52",
    "s20315534-d7-b8": "02cdf6e7d598cb36b6f1f5a1a7c0b9bbb452c0993d72698b0f9a037ae17bc101",
    "s20323453-d4-b8": "427100f35e118b70f48033aa8c887b99b06556766f5283dbc90f88d539b2ebde",
    "s20323453-d5-b8": "835f93797f4a3558f6d5822ae38beb7c3b191c50e1f492d235af8572422f19d0",
    "s20323453-d6-b8": "e4106eb8ccce0eeb875a68ade6acceed055c241b6e3427e748d21af6b8152b40",
    "s20323453-d7-b8": "05e92a4608535ae66d85513825913fe1f8fd381cf9e8c0f451cf33f58bd498e2",
    "s20331372-d4-b8": "fa00fb7d69a0b11d67be60d4642993cfc425af0ac9280fb562e1740ac331447f",
    "s20331372-d5-b8": "0bf9ae004f8c2968967343a7eca858c0e387cf1b85dc6f3fdbe623c5e06093d9",
    "s20331372-d6-b8": "c1616135b79c8a514832f0abc4c0741b8b1fa131dbbd5cc8cfc46f70cd5d9a64",
    "s20331372-d7-b8": "d5d6ceb2f14c88f02875702ab99ddec5dcb34e1a5155ab472a2bf6af93beddac",
    "s20339291-d4-b8": "b2a965552c818574b53ac6eca1d7f51ae2f4f15acfe14c4549db2e449a966c3d",
    "s20339291-d5-b8": "0718fa13e781dc256fc6d92d384f53b241eca727e1e36ae72601056aef600811",
    "s20339291-d6-b8": "6538f6208ffea2499fe4a1303aae7f76f922dc492cf3e81ba82199341860d292",
    "s20339291-d7-b8": "cd35e87ec6599e1f90550c244bf08b30f5c0bf22d13c140c14e4385345fe22ff",
    "s20347210-d4-b8": "dd9ebcd3aa0737c32575d51167d4235fd2c33b8adb373650f2be483f6bdadda2",
    "s20347210-d5-b8": "ead881c42297358ab3857b8ca78057cc03168d1ce9dfbd1b0545da6ab3cb9598",
    "s20347210-d6-b8": "90659a7ee95983a8a59234e54b7a39257777cffb0a196cd79295ae47cd9a61c2",
    "s20347210-d7-b8": "b0d94277e776d4415c60aa588b55e8da883a4b6a1cc2f69816d4ea5f888f6eba",
    "s20260101-d4-b64": "ed1b498f8bf6d2da4c0f882f54c8fb0ce0e82ba4eef10d7467c97a203f77415d",
    "s20260101-d7-b64": "408cd11ee00cd59424e5e5b263ee04ec44659368bab94da05e7122a23527c5c0",
    "s20268020-d4-b64": "68dbbff5d3fb24f54d4f347bfe94bedb13d8d59b5058e7a167b59c1314d55958",
    "s20268020-d7-b64": "a17a5df7595286f46fb39b8ab70c2d03c892a873c1026a5d66b667c9dd89aaaa",
    "s20275939-d4-b64": "8d9b3391c06949f0e304f1b7d2f35ba4850a4c3e1c11bf6081474d360c1636e6",
    "s20275939-d7-b64": "c3488405bee75254b1604aa9bf7be6fc6087feb62ad8edc00850712d5f68ebf9",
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
    20283858: "e55ca6aa68e008d90cb9ee559452a412a04c4b496493d986579506f12dc01527",
    20291777: "f08cbe17c02a0e0c3921e058d11f5140afd459de404d08d470839fc55f0e6b44",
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
