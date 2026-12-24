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
    "s20260101-d4-b1": "ff4120a95c6690cd28cc007340805520df825fd5da2ddd9a57439318562f3671",
    "s20260101-d5-b1": "9dd722855cb08e413b7e86e4143cbcbdf665a1b4a7f4d6827cda7cd4ba93f2e8",
    "s20260101-d6-b1": "82da8481f637d004fb00eb9e36ed448b127e841f6a2cbee285d2799749853120",
    "s20260101-d7-b1": "2a7954ae41c9946073bca10045e066e8575252cfe4fad5fc21e99a77214601a2",
    "s20268020-d4-b1": "0f4adc33806e5d6edfcd3eee92a67f0fdd2978dbdce2449aa2a7ae8d364d219e",
    "s20268020-d5-b1": "c5ce981f44f9424f6d8d35d1467b56bf337da32329c1126a05e7faf0035fd0b8",
    "s20268020-d6-b1": "63f2e94829af790791097587b5edb644804296fb659b805cbf91839d10dd7ed5",
    "s20268020-d7-b1": "6f904b279a9af4946272a52276b1a217f0152f43e8499437a702f6bb59b3e365",
    "s20275939-d4-b1": "5a71b12ef7e3a26324a1923334dca3242636c4efb64dba86851939bef52b5d8b",
    "s20275939-d5-b1": "8901206be582fe1b93f257442af23e8f2bf6c9721282b9f6c7a02ddfc3c2b581",
    "s20275939-d6-b1": "8d0086e84cba847efdffc7365282e03b5df6bd3518c29e1e59cfcafd486d8b13",
    "s20275939-d7-b1": "adcb367eef78b07cd5df086423389d9bc81759cd4dc2410cded3475293278f9a",
    "s20283858-d4-b1": "7e7d6099a56bfda1ceeca1da4efcbe9c5f64a4cb5fdcbc72ab51313bd7f95c7a",
    "s20283858-d5-b1": "59b2ddf277c43951c3e27efa230186e8beb01d770ed2cdd10df27f4df8ef36d2",
    "s20283858-d6-b1": "48d6e22889df560d3ea3a1cd5de6c10b3894b409a4a18f440b4a9709f756c0ce",
    "s20283858-d7-b1": "a3eedc749b79d9498d8f90eea5a3e10f468dc33f57dacf657d06b9203349160f",
    "s20291777-d4-b1": "e018356f0716e464782dd0ed9573fddfdcf20b22f6457f38ecd05cfe3203adc2",
    "s20291777-d5-b1": "96f27b6dad8d5a781648ea3fd6bc720b975fd51f343abb6007c57f8e297098bd",
    "s20291777-d6-b1": "1ab24717c53a3f7c7ba4dbc742a777b268b9e0a29a3213c53c5b021a07b19be3",
    "s20291777-d7-b1": "43cdf148a6f6fb1b7640e06bd85e177de9f50ffc9646c1921529f6e2b26a8bdd",
    "s20299696-d4-b1": "bb5e722f133e5a0d1033e5805b2342faa3fd0549eaa80e8d9736a482206f313a",
    "s20299696-d5-b1": "9b82f72f3751c6242f5c5e9776cb0878bd254b67603e92c44287b085580dc57b",
    "s20299696-d6-b1": "ab5cd9a074b0270be57b0ed16b3dbae161c5bd4617579a02ec4ec333f4b95db8",
    "s20299696-d7-b1": "15420081a2868cef6780ce070136f42761d2de71e38ed2ebc5fb3fe12d9a4014",
    "s20307615-d4-b1": "3c481aa2ad250e8151f22acb57246aa6a1858de394fd4fb729e9c0c934f0c5eb",
    "s20307615-d5-b1": "c845ce84c7437876fa816973032abe89e2f47a0b907d17a65f7e006d5cbd4911",
    "s20307615-d6-b1": "f56a25af7d1d81d7fb3f32a5d85ed57287958395afbb915e98893c8202a1199d",
    "s20307615-d7-b1": "73143aac8b1aa591f27e4de8b5b366dec40cdfdc83f32bbb7e1c2b5e442db0c2",
    "s20315534-d4-b1": "59b5dbfb9894332b5773b86592f5c9f4703fa8de874ff89f8dc9a274642d6754",
    "s20315534-d5-b1": "edbd70b3306607c84a2ec82a1fe3967e330a3785074b8c07c01e9ded890ff681",
    "s20315534-d6-b1": "98b88a77639d1d442bdb69c700509e580c4a7d6fc207ec673363c3e6b8900532",
    "s20315534-d7-b1": "543170299345b7004f22fa18559f8a591beb68b8ec484639002a3b234c40ebd5",
    "s20323453-d4-b1": "b1812eaabbaa92459d6795fb43954ed86aa8df41f0e6b6188033b56824b55d4b",
    "s20323453-d5-b1": "a69f31f41d48db1ed746273b4aa2878425445d61b3bc07afedfacc10efc627fb",
    "s20323453-d6-b1": "5c857cdcdeaa380772d10eb4bbfebb017f0e3c30c31ac096cc096a59aab54e7c",
    "s20323453-d7-b1": "775f86e743b1778dfdf1edac011f359a664dc821e915d6dbfbefb2bf3623d42d",
    "s20331372-d4-b1": "c3578aa8b64495f3277e272947432f9d205326499191c13cd429412c7383b051",
    "s20331372-d5-b1": "ad45d4124a918eea4c8a8b1c7c6d0e138c8ac9262ebcb16217a0633914861009",
    "s20331372-d6-b1": "b2b652d926c97df8d9e67d00ec7bb3c32cd9ad07d659e1ff6eacf4e92aee8b04",
    "s20331372-d7-b1": "c4d9b17b9d38f4c59bdea8698f466db23fb2169fa0d97a087a37b406a8f14a43",
    "s20339291-d4-b1": "00482e276cc2ef5f766782bc48de4909f771be90da886f175b8d699270f2c120",
    "s20339291-d5-b1": "7444ce71cba902122a64a7f82cb8c27cf62bf4b036b8d1448b2341875d438e90",
    "s20339291-d6-b1": "6481d04fbc44e0448f4b19822d6526857b997f459553f0a12f7ea5cae7f5f64e",
    "s20339291-d7-b1": "881a1788287c50049dbce174a82904f82d136c8315cadea8f9b6651b841de516",
    "s20347210-d4-b1": "8305668255a7852d1bda1fae20e6a2225643e4c6bf798aeee2cc467a8d8438ed",
    "s20347210-d5-b1": "319bbbe98c4fb6c559a2027cd0000dba81ada49edc7474348dc4d0f048301fc1",
    "s20347210-d6-b1": "39c753fdb63c37bead5d6abbd6e35eb7548815e0d477a90b00ea7e1e8cdd5900",
    "s20347210-d7-b1": "49e4bad606fa4f86801a426d19eac00991260602e28c8546cc4c901993f03324",
    "s20260101-d4-b8": "2ef850edc0521a504ded040ccc2016308502b4ad1256f171c902e0585d5b3d18",
    "s20260101-d5-b8": "5a01bfb589a3d9a4f108f84dbc56651caee1d0e2a8ef5e30cface9c06451e686",
    "s20260101-d6-b8": "3e1d55093b522ecfaf06d0f6fca9d91ab32a03119959a63b71f5276a36cd70a7",
    "s20260101-d7-b8": "ac46e4d3bdd50cea9c8c565cf44b1a432e6fd1a06d63c87751ea9558a1bc4f0a",
    "s20268020-d4-b8": "cce0912d1f2593f2a098829403b2f2e987c86112478e9ae7f1e16fdba29e0ac0",
    "s20268020-d5-b8": "018b4bbd0dd3673e785a59849c6ddb6a0488b9252bb432bc48e467e7083dca9f",
    "s20268020-d6-b8": "afcc559447cc42c2c13d37bb4b79f10d353af6ef106aab6621fdfa82695e08ee",
    "s20268020-d7-b8": "aa113e3065c2b61b95b0ae0021efa19b66bd851f563fd54ea39df0c2a3900469",
    "s20275939-d4-b8": "9f0500cbacc5bd5dac0d48e331e4c49490d7e063679ba4d056e7bfdf17ea37b5",
    "s20275939-d5-b8": "4c651a83b421b9ba658a1af1e52ece4f5e837099defa73aea72b3f6b86e89709",
    "s20275939-d6-b8": "98dce43290e0343fbddcd9f6a2e4bdb2b86a4b40900e27ef934438cdce7d573c",
    "s20275939-d7-b8": "57358f3a5433fb3b2227c3a755d8f775cdad4e364c763ba0419c41024c6c5547",
    "s20283858-d4-b8": "83feaff814e11cf200777ceb9a1624555d99bcace5e7cb384c8b7cbe763bb915",
    "s20283858-d5-b8": "d89d849bbaecdbedbbc131bc7c732b88ace39ca9f23ae981288dd21cd723f968",
    "s20283858-d6-b8": "387a7bfdad1b75dfa6e7a6695e0dd7e9ddc5f5e08b41db107ff0196a2b967b16",
    "s20283858-d7-b8": "ea6cfac3cf929f48fa15365e00131599f5100f7356a3e56437b10af230eb651c",
    "s20291777-d4-b8": "e08a6889e0f9cdfdffa75bccd7ca4cc00dc643ea40e0a5d9d9bdb5cec5dd53fb",
    "s20291777-d5-b8": "8b63f14fc2f53183fdf76d16577c7ef6887855b83d5bf58e6591afa0af2cceb2",
    "s20291777-d6-b8": "3ae6a1ad18e4e710fead6cf87edb012a62cd2521740a3f30d50d0a9844df58e4",
    "s20291777-d7-b8": "35eff23265ce8f9e1b48837bbeb0e54fd6fe58565f52e3522ef8059596accdfa",
    "s20299696-d4-b8": "3e99b6ecbfc6aac82a0559c1fa1801480b470ed096b59dad637f7adae54d9a40",
    "s20299696-d5-b8": "b12d8608d4b38751189d04ed23f7742b077539727e85efa1a82bbf4ba1fc1af3",
    "s20299696-d6-b8": "a0fe95d3b4f358c3c6ed0ef29e3261815898ac0e338ebc7d5e9345824da6dc45",
    "s20299696-d7-b8": "2a7eaf1ee0fe0b03b765f6a57ff0efafd7d2b119d7fb21a1cef8de25c0d44d10",
    "s20307615-d4-b8": "77b95d2c9b8b109bf5431db5583c3653583983fb52f035519736dbd5d9629344",
    "s20307615-d5-b8": "579f6a8a4e6fa8d385ba3afcc6d1121a7b7a6e8a8071e4c02f0c15109eab497e",
    "s20307615-d6-b8": "3a7cdfb111100af3150eb64993e557e5e2d3510b4b44dc878ad45e56bd21b3c6",
    "s20307615-d7-b8": "e3ab1939dcdc1c468455668133cc1b5edab5c6f1f57cdf26cfb8bdf6f506e98b",
    "s20315534-d4-b8": "0d91d4da37cebfa97be163186387f01ae0c36a9d9cb665e54eefa95bd7253243",
    "s20315534-d5-b8": "266263e9bfe88bf445cee72ca582c97ad4a25f96d479a9993fba952156b5255b",
    "s20315534-d6-b8": "bc18e78ac61ab2c6595b27fe7bc46732c2646e09d2596f88b1ba54db704451a3",
    "s20315534-d7-b8": "fb107faafaf23654497d954b2246d634d39cc5838db491e0c7d2b4416f2a6aa8",
    "s20323453-d4-b8": "580372e75fbc8fde2eb7bdacd5ce57ef104833e0df3cefd4efaae1ef7b9f8f42",
    "s20323453-d5-b8": "6a11b35ef353abf879b94f2f8ff51b8f1da8b1d83dfbd15106325fd3d22678ef",
    "s20323453-d6-b8": "23681198254991ffc5729ef0c15e7e238fba646c1acf1baf6834a511252d4ecd",
    "s20323453-d7-b8": "fb9c2176da1ef2af95f8a50bd5033a8745ece24fb487198bbf20e3e4e38a202c",
    "s20331372-d4-b8": "be9a419ae5d90cceabdbfb157c36355bbddf9468deac4169dc116c37ee785a81",
    "s20331372-d5-b8": "21ee6c72b4845a486dd747ce14ee08195cac07debc7a8bdd68fd1c8ee06a20ae",
    "s20331372-d6-b8": "46f2d3f35f9ee2b7d7cf30fa957496d0f8cad2ef680004b5a6e07e893907f3e1",
    "s20331372-d7-b8": "1d963068f58dd29cb7be9d54eeea3aed30950bfce499e026b5b5cec371ecf911",
    "s20339291-d4-b8": "93317511b458197b93278d02e554744d68234bfa5311ea7324bcd424f42a2450",
    "s20339291-d5-b8": "af68cd29dd5ebbfc22b8192c040faaa8029e21aac6b399c4a1591583af9bc944",
    "s20339291-d6-b8": "b4a680f5400286a5aa46de72090619f1a2a0716b94b8c4edc3db6b37e3e9c071",
    "s20339291-d7-b8": "f13695e07a9260dea6ea3db839205c9e3d97435c878627550208ac6316e317df",
    "s20347210-d4-b8": "8cbf06ef4b215fc9527da03646babb64b690b29dfc045053a8c70ff6f86a2f59",
    "s20347210-d5-b8": "620ae24e13b315563663eae50db5e97546248f3f606188db17e6d3f50f0ee094",
    "s20347210-d6-b8": "a6b671125b39f2679e8da979d5b0e223fe9e5d68d7f1f84090ab93ccebec214f",
    "s20347210-d7-b8": "ac49b2b882a9c02ad4455726b0c03cda2a4b5dd621cd696bd8747923fd569c1b",
    "s20260101-d4-b64": "353ce17cdb6c7dfde270ea124272517e3ea43895bc4a20f524ae6236d9d368b9",
    "s20260101-d7-b64": "a2a7605fed3e40d17754e380c9ce110d82d6f4d62dd724add3087bbd61b1d312",
    "s20268020-d4-b64": "2063ab75e71148742240554d5e07ab10a7b64432121068f3be6433e96813ddf6",
    "s20268020-d7-b64": "ec4ac351471b98493d769c111cd66964aaa782b068606e3db11200d474b69f05",
    "s20275939-d4-b64": "fd9c78e06397a9ccea09706afa2367374530e3c51c29f3e7a918d2d16590539a",
    "s20275939-d7-b64": "7e259979cc20c7070254e3a65a84ebf47779b3421dda2e24501f0b8d557c9d04",
}


def test_the_sweep_covers_the_rooms_events():
    """The sweep's difficulties are the range the room's events draw, and its term poses the ceiling and
    places mid-room columns and furniture, so every phase those arguments reach runs under the guard."""
    difficulty = _env_cfg._RANDOMIZE_PROC_ROOM_DIFFICULTY.params
    assert (difficulty["min_level"], difficulty["max_level"]) == (DIFFICULTIES[0], DIFFICULTIES[-1])
    params = _room_params()
    assert params["column_prob"] > 0.0
    assert params["mid_room_furniture_prob"] > 0.0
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
    20283858: "b602505cfad88d3e310abe804668f48eba278947010a2694a1b028acdff13bd7",
    20291777: "ade4116438e2d65c2f2b7ffafe78ae5bd4db109c606606ebd35478d64d7ecd62",
}

# The health counters, a row per call.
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
