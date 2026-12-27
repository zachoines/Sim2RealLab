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
    "s20260101-d4-b1": "2b75263870de89f0f5225792d3fc0dd89326230713514ef8b16713c992e791b7",
    "s20260101-d5-b1": "12a42260b3370a36f375edde20ea48eeec45e26b9641b9a375996746c68c461e",
    "s20260101-d6-b1": "f04eca20e2fcec49e8266ab693036c1944cb8849bc30aa38b0483d06dd37cdb1",
    "s20260101-d7-b1": "716ffbfc3c7153f7f04070592a7f3894a7b5937d0658e5712e69ae1aaef7475d",
    "s20268020-d4-b1": "e7588f35f90daf49435af7f5ba17f77eb3b29787589cacc5e4cbb089d35386ca",
    "s20268020-d5-b1": "c959cefe2de43e5398d8959f9c7adea68bbcce2c22e229ef2c45fea1fa245be5",
    "s20268020-d6-b1": "2a419fe31a1dc5d4b73cd270ce5adf6cf1f7cb06846b82b81f36a399fa1cd267",
    "s20268020-d7-b1": "9000f6937708f7777bfb88265130e5a79a33592849a0dcc3d2bcf648962d9154",
    "s20275939-d4-b1": "9ab1ce3119bf6c7f5b2502434fe0d3cdb09773d52ff06fc665cc935a62720da9",
    "s20275939-d5-b1": "8572de6856de6169f22a219ffe1cc05871fc338c27b215d34d5f12f620e61882",
    "s20275939-d6-b1": "000a12c8b37754b78343ef9895c9b95e79efaf77be9872f506d23432feae58dd",
    "s20275939-d7-b1": "d3bd0d1f002a10806587fe9d8507ae57f99e3104f3d024f1d26d306a4b40974b",
    "s20283858-d4-b1": "84aa55068066d6758d0310ec8519ba1fd0e04cf9ddebb6a6b6d9c9225df5852d",
    "s20283858-d5-b1": "593b224667764eeaf4549b48725e5a4286e64a1fcd92c0960f1e66437e41d184",
    "s20283858-d6-b1": "3d0e85a10935b895ff186fe2ca11c502b326b72cdde604da8f381f970e3332f0",
    "s20283858-d7-b1": "0f01558b160def9f141e2b309661f9cf5115eb6873c92f7d21963836aa6bf3e9",
    "s20291777-d4-b1": "8e7489bdad0af7dc93b4049fd98f2b508eeb9d088381bff6b0c0ccca9472f248",
    "s20291777-d5-b1": "e58b4ecd46b48555acd3de46e7e24d5361c245cdd7cada3b43950382959294b9",
    "s20291777-d6-b1": "d558a29cd4bd5296d1c9c1024fd3fc6f28ba4451d5ea7ad46bbbcf521ef7d7ee",
    "s20291777-d7-b1": "da3d7ad02aea845fc8e93e08fc5c111880161965ec0e7a979aac3475b33d4f82",
    "s20299696-d4-b1": "fe0da8de3080f29dc81352e7f0427408702aaba833f1dbdf1748a5248b037cf8",
    "s20299696-d5-b1": "55a5d753e4680da1b84071307400929e86c543906cc4b1e2b73cf0dd8a684a7c",
    "s20299696-d6-b1": "0bba80bf44fd0a16befa2bb00f5118cbd14009e19521ca66ce1be00a9144e492",
    "s20299696-d7-b1": "2bc19cd3fa4ba9c2e75de49d3c6394f76d9991c946b7d5a57612e731f5c22267",
    "s20307615-d4-b1": "e61b0beb23bdd0251d8054a344a67f3a2ff10eedc005bcd93033389aa42ecfbe",
    "s20307615-d5-b1": "df3a088a3a5a7f32d25627b1612373065ba070a93932108e8e44a0ccf12cfc9c",
    "s20307615-d6-b1": "9109f6df4d4a37f61becbce1c764ce7ce7b927f5b498615405e5ebb2a9165ad3",
    "s20307615-d7-b1": "36b5b0975d9b7d7dfa915802b3125d5da75a006da00dad4ad39fc46d5aa5f8aa",
    "s20315534-d4-b1": "6ae1b1fd2602838a2f8f2b488b118054e169c2b7c1d6db770a8e4b0198ff3d35",
    "s20315534-d5-b1": "21be6b784388b3518acb0679dfdc75259c14994f9e5bbdd81131f5210982dd86",
    "s20315534-d6-b1": "5a8afcc091cd554ba6891dd5deda7b26adb003f241975492e91944a54cda8e59",
    "s20315534-d7-b1": "2cff3a4e0ec654d7882b72fda47a1d232226a8877e1f91e9e04b8361bc7253cf",
    "s20323453-d4-b1": "b531c2fe0db8b789a391733ecd0d413bb75a6679386f41a9dc4a599cc20c71f7",
    "s20323453-d5-b1": "b6e232fe4c07562face38cd8c2497144541fcea1b16d71ff8a8d534d07a8b4d0",
    "s20323453-d6-b1": "241accb99b42b6c51e4731507f981dbdad11b6f9d923218094207f037da1bd1b",
    "s20323453-d7-b1": "5ca9093835226fe998c91e3dbe418c3bdb834a790ff2bb6695d678d4e9bbf40c",
    "s20331372-d4-b1": "e0c1de42ebcec1d491907211c426de9fe34ffcf38fcbff5f39ae4a6f214ad584",
    "s20331372-d5-b1": "05a3d7a7488b80b5330086432a378abff59148612ca6c734ecebb8d1e17d0eff",
    "s20331372-d6-b1": "3721bab2ac3969b346fd3970347b1978efc4371bcb8e491df5aa5818e333cb35",
    "s20331372-d7-b1": "6fb22b428e0c4295dfead353b4d5d7d59c4c8667dce3f6038dbb4ebd2ea74392",
    "s20339291-d4-b1": "1db6d07d166cb1a3fe74ef71806651b4246a3bf53980b5fa867458ca6fe3d4e3",
    "s20339291-d5-b1": "4210f0aaa943cd67c40b2c63357de1456dd1c4ff3b4d796ba1eadf35eceffcc1",
    "s20339291-d6-b1": "4752fd356823468911f877c83c8ae02a9532ccb5e01e4afae6505f817c659f88",
    "s20339291-d7-b1": "dfff3710b0dc0ce80f6caab8954f8f67067bc971acd13a1b7d71cdbee7ebf826",
    "s20347210-d4-b1": "6d64bad878f465ed3c55efe9637ba747a887514fba57985b1fde75d9442a6375",
    "s20347210-d5-b1": "d8d0ffe105868cb909ef5b623687aede4bf82967f004fb2966094a5ee3705692",
    "s20347210-d6-b1": "2627107b88817281baf59913ef183a967870ba3e590c04101c1b0632a6ec7cf2",
    "s20347210-d7-b1": "b73db3dc6f5a272804039dbbfcfe3e158c157754010845d4a035431cdd627c84",
    "s20260101-d4-b8": "84329be1e4a4f49cce74f814b7379a9e74fa9ea0c9271fcaddaba10d884a9597",
    "s20260101-d5-b8": "69b4560b43c9c0de51ab1b4f87ba195e90dbc6fa199481f79997b1112d1e1fb2",
    "s20260101-d6-b8": "b76544329931c36a99b65a8c022c72f7a47c1808828bee07b8889c2565cd0a62",
    "s20260101-d7-b8": "3562e9e1b262c773b925b810f0eaede0fbb707e7ae21d98d000603e13c4d1f8e",
    "s20268020-d4-b8": "991f4460397205ac3c1c815bcc90c25c0d771e37da281607dc1584d3ace875df",
    "s20268020-d5-b8": "5a92e830781610201a7569c3a72665a23d4c84708bde4b6a080de0b386983091",
    "s20268020-d6-b8": "2ed17af84a6836ee2ae7e26fa5a4ac0b30d571b69bd69153ffe518a0dd98a35f",
    "s20268020-d7-b8": "4731ed4f59a8ba94dd4ba0c8c92ff074d4f6f71498c52c1c462643ab95780a6f",
    "s20275939-d4-b8": "0eb662824a4c679a1b4ce1cc9240fc1b1866d45e5b888608af0d644bfa6591fd",
    "s20275939-d5-b8": "a64a803eb4188e428e0c53f58b76cfdb77c7b59eea15bca2c8ddd1d5b41c9776",
    "s20275939-d6-b8": "547e193156516b8908a2a79f14efe65fafac37ca59506db3f4fd37b908e938c9",
    "s20275939-d7-b8": "abdd636f098a0135f01838d3777d27b9153893c66c91ba62c836f7070aebbea6",
    "s20283858-d4-b8": "5ce5a7e2909505d783050d9f6f8c265cd17c7d1c322d9b6dee565cbb77a0229f",
    "s20283858-d5-b8": "3e47a562dccfa98baca1887fe127336a3ffb73a9c5c8fc13516a105861e792f7",
    "s20283858-d6-b8": "061f88c038b6fa16b844d11830d2ead9c363269f7d33b43b57af7b31a2435ca0",
    "s20283858-d7-b8": "14360ab5f6b2d3653638ce04a88cc42524013e667208654412af1103c337a71e",
    "s20291777-d4-b8": "e3a8fa5f527e3c20d9e2798e350c1ad27b86cc581d494bd52016560bf340d00a",
    "s20291777-d5-b8": "5eacde48e15b76baeefad16e41a8700061187fa1186d0e70c2d75073a3dbec89",
    "s20291777-d6-b8": "10e8e9b54274efec31852411865ef914e1834d74ab3ce904167cfb8602487e21",
    "s20291777-d7-b8": "bfab1ae612056b493bba3eeac6e9512520473134b3cdd49d953e02efcb8ffc7f",
    "s20299696-d4-b8": "b0bb71c041c7cae458b4a505d8f66577e3becb0b0a0f7e323af5f8ce3f28d1aa",
    "s20299696-d5-b8": "e8155973d121c83062dec92891a994b5e20b2b5529e909909d8a29b49ab8eb6c",
    "s20299696-d6-b8": "28238c6cc8c342341badee847cd1a64756277ea088631792b31488a7037be710",
    "s20299696-d7-b8": "308d488df727bf180fa96a1e015f9410f0f9eecc77f150a6729a41bed6bbb2af",
    "s20307615-d4-b8": "c6d00509fbe5094a11bb34ca1e78eaa03516584c7a78a9f06bf3fc82c98e5521",
    "s20307615-d5-b8": "94cac624abc89161de6d416de7c1b039e28d82ed3ba29070d9e97ac207696bdc",
    "s20307615-d6-b8": "fd86a44dbf757a02c86f81b6ec45edf4a3f52ea612f9c456aa6540fec80f7d35",
    "s20307615-d7-b8": "b03ddce0136e483f67fdabeded237e725602e025f5301ed13d6c609d43a8f566",
    "s20315534-d4-b8": "6dab38e7b7cd0ef7c50c6446a1d5bf252859d7b8557e9295d30538ac2c97455f",
    "s20315534-d5-b8": "0ce9e23372594a55d7a3db3467ab6bbc0d2636576ce42bdda4f23d656a5be48d",
    "s20315534-d6-b8": "b592db59cac0ccc0a1432cd6520cc17a448738ead594eb4e2b60739823c9de72",
    "s20315534-d7-b8": "fac7eafcea41588bec104c45b3c1e86e98d276b263969aa2d63862568167e7f8",
    "s20323453-d4-b8": "40e5f97943e5d9ac00defadc184be2bbeef0f1c74f8ea48a0aca387ad46328c5",
    "s20323453-d5-b8": "503d09a2f8c1b828057d94bc38eab2277b2f84929cb844c51a1b0749be44f49e",
    "s20323453-d6-b8": "ad978d4b70ac2769b278bd37b4647049de82b043c7b9d79b8885ea125053c296",
    "s20323453-d7-b8": "826d90aee3ca385fab1ca8cb03f165656e4bd1d9c1260b0435030ab85859f624",
    "s20331372-d4-b8": "34e3a21bef3472e7269cb0c090e7cb27d1e54aabfeb8faf4af0ad921ca60855b",
    "s20331372-d5-b8": "258fd4b16af1a8dc01f52ecd02da8221b05e5b849ed3a58314004fbfb768aea2",
    "s20331372-d6-b8": "4abd4bee6b1fe5d1b0ae571b0bfef2645898f9e4cb472d69c85613ae96f70009",
    "s20331372-d7-b8": "123a689fef5c377197cceed2a904b6b0f7a889085887c977c32f0c94cee21190",
    "s20339291-d4-b8": "4f854489614bfe31df12109a6bc69719ae790fe5822fd8a9a9c6d5026c29c5fd",
    "s20339291-d5-b8": "8e91c3221c6f2fb61b5504b6db9696e85dacdc8d46c92818bfa27b4e4d8b78a1",
    "s20339291-d6-b8": "55c8d6f7c11d502738ad7018a9598af6fe7cbcfb81b29279ff93bc2c21ea7ea4",
    "s20339291-d7-b8": "45a6a05da7f2c453c7e26c7872cf97c390c0a099ae85da1dca41197c7ee41752",
    "s20347210-d4-b8": "56bcac7a5713caefdc575373f7669ebd592af15cd9bb2ee13440ba1fe835cc74",
    "s20347210-d5-b8": "47f09d8d8fdd66307ffb3bdf5e69c49482b31b69399f27c7aed51ddf6c5b3a2f",
    "s20347210-d6-b8": "682b44c2e6e7622d94ae24037f72a1e0b4706e2306aed499c307922e46f0b38e",
    "s20347210-d7-b8": "8a7d885d6a4990cd99c1823e51bfef87c7b9678870f3729778e824d636c65b3b",
    "s20260101-d4-b64": "f9e78f2d29c263b7c01e2fd9dcc4aebf7cefa8a18db2e9daf44a3b8bf232f278",
    "s20260101-d7-b64": "7de3aa9bf28cbac04cbd32f86d832c521f65f0de7803fb2e6c526a20e52e87c0",
    "s20268020-d4-b64": "90b37193d6ccdb2ff6a04c4ae0b0197bb1a3ffecaa1f115eeeeb87f00d582254",
    "s20268020-d7-b64": "8c0db50721f5ed68a2aa892571d28df790787565c8bcacfa92784f49168d34e9",
    "s20275939-d4-b64": "647f7353676fc259cbb85f461a4e9f794025fd27523ac4f977f30cd4838e5c03",
    "s20275939-d7-b64": "48b3b51f5c4fa5fa867c5f0408cc71d5dfeaf4615d3d67b47133dccb31ba83bc",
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
    20283858: "d7355a04a64ae018241311dcc3260ef72bce9693b568baae19768e69d76b0d53",
    20291777: "b3bd1f457333e9190a26c0c159a7decbdd06c0c9d18d2098fc0e2562a1c6c8bf",
}

# The health counters, a row per call.
_HEALTH_COUNTERS = (
    "bfs_failed", "envs", "free_components", "free_largest_share_min", "free_largest_share_sum",
    "free_multi_component_envs", "ladder_passes", "parked_clutter", "parked_columns", "parked_furniture",
    "placed_clutter", "placed_columns", "placed_furniture", "spawn_count_min",
)
_HEALTH_GOLDEN = {
    20283858: (
        (0, 8, 27, 0.4224599003791809, 6.433868408203125, 7, 0, 0, 0, 0, 76, 8, 44, 158),
        (0, 3, 7, 0.9835551977157593, 2.97850102186203, 2, 0, 0, 0, 0, 30, 3, 16, 200),
        (0, 5, 13, 0.5833333134651184, 4.473477244377136, 3, 0, 0, 0, 0, 46, 5, 28, 168),
    ),
    20291777: (
        (0, 8, 20, 0.5066445469856262, 7.317386269569397, 5, 0, 0, 0, 0, 76, 8, 44, 200),
        (0, 3, 6, 0.6958084106445312, 2.5781517028808594, 3, 0, 0, 0, 0, 30, 3, 16, 200),
        (0, 5, 10, 0.3474770784378052, 4.330570936203003, 2, 0, 0, 0, 0, 46, 5, 28, 200),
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
