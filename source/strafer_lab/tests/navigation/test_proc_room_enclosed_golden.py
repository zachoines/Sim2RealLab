# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Frozen-output guard for the enclosed room, which every depth stack trains on: the generator with its arguments.

Pins absolute values: one digest per case of the generator's output and its RNG stream position, driven with the
arguments of the enclosed room's ``generate_room`` term. The frozen manager hashes see those arguments but not the
code that consumes them, and the vanilla guard drives the generator at its defaults, where the enclosure, the
ceiling, the wall-biased clutter, the robot spawn pool and the placement phases never run.

A diff is a change to the enclosed room, not a test to update.

No Kit, no GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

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


def _make_env(num_envs, difficulty):
    entities = {"room_primitives": _CaptureEntity(), "ceiling": _CaptureEntity()}
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene=_StubScene(entities, torch.zeros(num_envs, 3)),
    )
    env._proc_room_difficulty = torch.full((num_envs,), difficulty, dtype=torch.long)
    return env, entities


def _enclosed_room_params():
    return dict(_env_cfg._GENERATE_PROC_ROOM_ENCLOSED.params)


SEEDS = (20260101, 20268020, 20275939, 20283858, 20291777, 20299696,
         20307615, 20315534, 20323453, 20331372, 20339291, 20347210)
# The enclosed room's events draw the difficulty from this range at each reset.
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
    """{case-key: digest} over the sweep, with the enclosed room's arguments unless ``params`` is given."""
    params = _enclosed_room_params() if params is None else params
    return {
        f"s{seed}-d{difficulty}-b{num_envs}": _case_digest(module, params, seed, difficulty, num_envs)
        for seed, difficulty, num_envs in CASES
    }


_SWEEP_GOLDEN = {
    "s20260101-d4-b1": "b31bb67a4551624fd926abb0d2b7cb2efea474ab18dcd4b2d70c35bb554b399d",
    "s20260101-d5-b1": "95d20293d0496727568cc77af7b5a16d7d1330e2815f415c3926b36f3b43d4ec",
    "s20260101-d6-b1": "e2d31a850d2d05300696438d05d9b2cae626c237098d89e23e9425e414719bd9",
    "s20260101-d7-b1": "420336aa4ca9abe1563f8822d798691ea1bdeaed0d3d4e595d37440b6ea22f11",
    "s20268020-d4-b1": "247b0e8ae87986146c3efe6fcc26d76012dea77a675e212ebf80e445257db7f4",
    "s20268020-d5-b1": "978e3da03f3416e05738767df3ff4557e8840fe26c66166b5e4e2b250014f931",
    "s20268020-d6-b1": "467daecc8576a806c3ec9d8dbde6746e888a02cd8c0810ad3da4053db8f1d13e",
    "s20268020-d7-b1": "90ab7b047b599173514a6a7e532452d6b70316e4a03c4d2dda17ed161f428aa9",
    "s20275939-d4-b1": "06bb5070426cfc026267c1280f6645a05fb506fa2e1394e4c473541f54f96290",
    "s20275939-d5-b1": "c0dc9c6ef47c6cdbea9e5cb8ea28857d8de433a32c52cfbf4d8232d45b26f26c",
    "s20275939-d6-b1": "bc167d6dcef2ebec17350541691196f04e518c0d89feb26e73af20a6d1a7fc97",
    "s20275939-d7-b1": "a456f4ed95a4c1cf098a2315fab844d8e3b5af259bb6319e159e6cb795294178",
    "s20283858-d4-b1": "6f01ceb802edf7c770b38b8167ee4641ddcba6bd61c1e8afa23edfdfefb6d8e8",
    "s20283858-d5-b1": "9527087e7813ead62cecde8da75d80bfa9b797899c5594d08c7df23f6ade5955",
    "s20283858-d6-b1": "800b48d58a42ca97352ae0a81debc6ec84d67df90211356c46a8a5812d694a8d",
    "s20283858-d7-b1": "fcd1b4e8ddb29945c77bb255c4edc55bf1cf1c580c16df21bf038ef037f4da7d",
    "s20291777-d4-b1": "d40a7df78ae09a633e852882f160dd9fe242e7fde97afc7cf565c18e1d6d325e",
    "s20291777-d5-b1": "76990b33460549899a82edb4c9d368c6c8cacaccb0d45e4ca0cb7147a9703ab1",
    "s20291777-d6-b1": "406901f89170d6ae6605289dab95f9349f4f81021af70e3369e5759f6c5f72ca",
    "s20291777-d7-b1": "1dbf39bafc362705adae6389d7dce07871d8853372028302e08c38861aa5304d",
    "s20299696-d4-b1": "2f8a17ccacc2dc6941bf5a0384ffbe1cc4861b409ab199a384b6076586cbd326",
    "s20299696-d5-b1": "6b8df40f007a3b7e700a13311113d0d6904ac507b6e6cbb0cbc18c2e2b29a134",
    "s20299696-d6-b1": "5c23a05797cae5c3acd80994089e6a80bffd1e70208df4c00bcc694e40cd636d",
    "s20299696-d7-b1": "c0c8192081c7b33e02d98db0bc49f87688c4068f2efb508e9de32c2ff55205d0",
    "s20307615-d4-b1": "2ab80e12a5c5f2102af4ac7d97812df87a806cda8d7d8cd7b8a144e0265fedb6",
    "s20307615-d5-b1": "e33bd7715a5ee85c007744b9d33c8efaad32c769ba79efc5d4ee70f40e8b962f",
    "s20307615-d6-b1": "ba36c0791f59310873990dc6206f5edaf5470053da8975e333ad8bbfe1ac006f",
    "s20307615-d7-b1": "b88a995a027b42a3a1b0a132a6518e82d5cda795dd73d346f28c1e8f3d51927e",
    "s20315534-d4-b1": "a47659dfbf94f5aef1592006e07f27c343984510834acb972e3467216dcc6d22",
    "s20315534-d5-b1": "89aa4a5f07220be375f5ddaea8b4ffe90a4b268b3f0c41faafbf6e6c6e62fc0b",
    "s20315534-d6-b1": "dd7f655d9dfa7f1c73aadf1973a38ca16201904f9874d1247fc9660a73aac33c",
    "s20315534-d7-b1": "d87e7ffb6f2db271c717f7936ed5dd5ae34c31295910217d23d2ca36110cf546",
    "s20323453-d4-b1": "26ebbb33ba9fc7c3af65cf2b8c7e53787f38fb3f266d1e6e685b71e504d323d8",
    "s20323453-d5-b1": "4f5f0708c0980ed6961c8b696179ea8531c728e78aa174413341aba5c07f179b",
    "s20323453-d6-b1": "79c0708733bff60b3b1ac2e5c65927dc553d43fc8fc168161a79f0ab35092181",
    "s20323453-d7-b1": "1c814bcd75fe91912839676ed18546994ebbe5b14f05fdf1ed01f58c9d90a41e",
    "s20331372-d4-b1": "ed3371b57b9b9a6580513e0bc8ee8acff673deb671dcc6cbc659c66861f06a24",
    "s20331372-d5-b1": "7d7029c3cd0ffa6a5d2b56c8f93849036426fab2d0984481754805a88e2aa457",
    "s20331372-d6-b1": "af427675eec0e9484ed30034fef4ad2b26e43315a520d779a05f695a0ca49a99",
    "s20331372-d7-b1": "2b6d3d933329beaeff80f536eb637d4ab7b0356ebf5ab08591dac26c7f833c05",
    "s20339291-d4-b1": "96406b0b1e71317ede4d51211e43387fb21bbfc887a28da176fa07b8b549572a",
    "s20339291-d5-b1": "2363b06e97954a82dc1c15109abf3d6d8749869a1b61c67685f8b367703040f5",
    "s20339291-d6-b1": "6e88e40a9493ea98fe6392059966f49129fd78fddb07f210cce5102c39d9b81e",
    "s20339291-d7-b1": "224098c1213318b76d0ef7525665a760bad80012123f9d0c3c05fb08338168a0",
    "s20347210-d4-b1": "310cac7712d86b7a9d18c05d668e04d94a66f24206af6092fbb4a50ed4377593",
    "s20347210-d5-b1": "4bb280a1ff540beda79d18d1175cb1ca86648d00e1b5e1b5fc3562f78ea2d044",
    "s20347210-d6-b1": "e5f91164a2fb78fd393b5da6ef8633acc7a130757a863de97a82d6e2b83b3d62",
    "s20347210-d7-b1": "909b4f36d10177a453e89d8e89d4de1091b5dae0954c7ccb4dd81eff2560050a",
    "s20260101-d4-b8": "b3f87229710acfbac3cd99b24a1742c77d83cc328f4129507fd3a5fdc8bf3375",
    "s20260101-d5-b8": "2ba0aceaaa241e00342ce1cf74cbe3dd06fd171d437f2a5e300d15101cab8f5e",
    "s20260101-d6-b8": "7ef5376332a1a5a22a153eb92e3e432ff59e9bd29687057e63586b05bdedaba4",
    "s20260101-d7-b8": "8108d29fd1f8434a0217ab9f34ab7fc7e94c6080805e8bfe0ba455e8f0a833ec",
    "s20268020-d4-b8": "66785dcc87d8e2ef5632a2bd35691c79b7178cdd18a518b645789de58ed09af0",
    "s20268020-d5-b8": "4cc897e3315de07f38e0240676e94549f1a3fd9dcd123d29873b4640870ab08e",
    "s20268020-d6-b8": "46dc75953e4b53134e135e9da37b2f414f15f0d9f8a80ea6ac16cc5bc5f780bd",
    "s20268020-d7-b8": "0adda9e8c9f9836cbb0d4f1de0d5c26cdf7c98a8af9c3ed50550c58c47ade0c3",
    "s20275939-d4-b8": "d01bb2abe260ec53b1de7381d6031564589b5a8602c95b2bcc28c0dc22e3c6b6",
    "s20275939-d5-b8": "792b69757e7cc69cf5f956e2e2753cdc0237fa4f0473f0f83be3bdf45cbe6e9b",
    "s20275939-d6-b8": "0d856b89f46c3ffa0ccc35e3171c65ebc982ad2508d7945a7a9df081c29d3b66",
    "s20275939-d7-b8": "98206af75a6b1204dd480894aaa84b1f469b80bb0c3336ee6a841fcdada73fa7",
    "s20283858-d4-b8": "7f7a4aa0d51709c16da70b7fbf598802d0df32c9e0f650552a2de2ea17115737",
    "s20283858-d5-b8": "cf7acaa8d7435437b78a3778985193ed796aff99de4567d16e8d7e02beebcc81",
    "s20283858-d6-b8": "e8f1e00226c8c59a423d74a10546ce6038cf3881b43d713250fd5ae94655bba5",
    "s20283858-d7-b8": "0cce1245cf0b017366d1e87f3bba81e89a278b077025372fda9f0e96c3278062",
    "s20291777-d4-b8": "9c8e353a62d4d9cef96369553d1275fcf173acfffcf3a18041e629e820b0e377",
    "s20291777-d5-b8": "ec461427e4e7df4397750fcdcd023e303fb75c5b0f8c52303eff3160e5031365",
    "s20291777-d6-b8": "d6f2fa813f696437be71699fba7f5c86e86012b2f4a74e95cf1a78a071f21526",
    "s20291777-d7-b8": "1fd6c0319601fb7938c05c754432200790277dc4a9ae8536f119e03163202161",
    "s20299696-d4-b8": "a04124fd7e007b5fc179bed85cea07aea3c07d13affcd2b027abc6eae64d87fb",
    "s20299696-d5-b8": "ca3c135f903a7e408b7edf546dd0fe0c3abe6b18935ccd215a4abbb377c13fe2",
    "s20299696-d6-b8": "ac5bf6fed5993792f04bcf463e30911be6840edb56d49579b7467c8be783e089",
    "s20299696-d7-b8": "7986f5442de6c64d400e23b86e4a6fc4169609a18f9198b47f40d1332d2f902e",
    "s20307615-d4-b8": "b39572bbf41127bcc76e11afac2ea4d08f3d586b1dac5f39de39f85dfdea52a5",
    "s20307615-d5-b8": "658ff5363e7de39de15e9ec6839b574033dd1e3294c59e75daf5049cc080fe3a",
    "s20307615-d6-b8": "25cfc74668ca2ef3be76806b7a8f1a4eba415bb004c0d276a7a2e81ebc298c26",
    "s20307615-d7-b8": "a10d969e29a68889c0cc8a401696efe068339ba3ccfdcb67a057b8cdd72b92f6",
    "s20315534-d4-b8": "80cc0dac0a503c700bccc3a5cdbcfc6e7d961221087bb0b5f6ec7410726ea9b5",
    "s20315534-d5-b8": "9c7d67672904e1e5ec32a5ba3cb769f9f9ef429e20ec9d34930f52c8550e2e30",
    "s20315534-d6-b8": "bb1f500013e5a7db2ac7417df089c3d3d91902403e7783e5be172281389d9a52",
    "s20315534-d7-b8": "6d0ae4931c720f57c43c8479f42ca0f54afc42b032330bb6d0ad97b56c788fbb",
    "s20323453-d4-b8": "5a84e1e4d466c0a10f101ebab891c03e07c41b8f079944f655904fddf1a4cef9",
    "s20323453-d5-b8": "9ad48fd802725c20165ff567bbe35a8cd8c07b0e1837ed3b2270f914b7d66f44",
    "s20323453-d6-b8": "5c0d6aff3fb16bca17b73344efc0a392b175599c3102412dff6281e60ec4a129",
    "s20323453-d7-b8": "a3c47dc621f3cc24b8724b39c8780c6702cebe06be5a442b2eb9490b232cc281",
    "s20331372-d4-b8": "da94f952735eabba9b7f23fb51e15fb6c9249e475b280e49659fdb603ba590e6",
    "s20331372-d5-b8": "ac9a41301c3b107429fad61dc69737e4b087615b55c21ab77ca57fae90740fc9",
    "s20331372-d6-b8": "a90507cdaa71cbe88d8b8977e7d60b9a07e08d1d6ba40caf8d1a14105c4927ad",
    "s20331372-d7-b8": "e0f914d6cb2c9f145facc603a6b33a5c161688e562abb5825b3db22309a70cf5",
    "s20339291-d4-b8": "3852ee04ea489010edd2ffe2414babf791b13a16a876c8e91f8ef4710b9fa648",
    "s20339291-d5-b8": "624ef79e0c66906560b433ff2cbfa3d88533df9dd9d18098e22c2ecae6452b87",
    "s20339291-d6-b8": "d1e4a2f14e411f234c8faec5467f0ba92db15dcc237c11ca4c874c564fa77b6e",
    "s20339291-d7-b8": "8d0d18138fa451fcda54562c864a70c1772357eef929ce0bc2ee2fe8af69f348",
    "s20347210-d4-b8": "f39ec1034873cab99f726f9961dd6a732f65e5ba2439d1bc37c7fe6954f5f898",
    "s20347210-d5-b8": "fa617d6a45455d7e821aeeedf6f1636746d016e93b8e325d0bdfead338477b57",
    "s20347210-d6-b8": "0bdb803482bcdb358a753bb550d469a869997f71071173a66baf6138222b1284",
    "s20347210-d7-b8": "4f3bcefb4529775dde44db4badef651936204e72f805382de984224462dcce48",
    "s20260101-d4-b64": "ea743eeabefbf6d74e0ea4b5bb074166d8f3d577d74c71dd7c975b4ae7e1d826",
    "s20260101-d7-b64": "6518b558820b7e06068d0c98c95245e282394d62996238b6d6074784fda42d59",
    "s20268020-d4-b64": "80724201090dfada498d6b91cca17ada26de858afff488e84c10afb4c32ad3c8",
    "s20268020-d7-b64": "f5e6f52a6e43a742ed1c1b5bea553200db4c27e128192ff8a1b498e968d26f5c",
    "s20275939-d4-b64": "4236bfc21c45a9d9f4b2d234fadcee7e328d9946c1efee92bd2d3c85afa93e0f",
    "s20275939-d7-b64": "2c25cad2991d870234bb3e3e9a25af0fa2c17499355e7bf13c954f1ca25aee81",
}


def test_the_sweep_covers_the_enclosed_room_events():
    """The sweep's difficulties are the range the enclosed room's events draw, and its term poses the ceiling and
    builds the robot spawn pool, so every phase those arguments reach runs under the guard."""
    difficulty = _env_cfg._RANDOMIZE_PROC_ROOM_DIFFICULTY_ENCLOSED.params
    assert (difficulty["min_level"], difficulty["max_level"]) == (DIFFICULTIES[0], DIFFICULTIES[-1])
    params = _enclosed_room_params()
    assert params["ceiling_entity_name"] == "ceiling"
    assert params["robot_spawn_inflation_cells"] > 0
    assert params["placement"] is not None


def test_enclosed_room_output_matches_goldens():
    got = sweep_digests()
    assert set(got) == set(_SWEEP_GOLDEN), "sweep shape changed — goldens are stale"
    diverged = sorted(k for k in got if got[k] != _SWEEP_GOLDEN[k])
    assert not diverged, (
        f"{len(diverged)} of {len(got)} enclosed-room cases diverged from the frozen output; first: {diverged[:5]}"
    )
