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
    "s20260101-d4-b1": "fac2d82b2157f207bf4eed1be04946607d033c97d54efb3b761295dcbb549ada",
    "s20260101-d5-b1": "86f6c799c495ee53fad2d8c5f9595ee27cdc59a154206a609588e9c2c0792b09",
    "s20260101-d6-b1": "8b480928df16cc8dbc9242bcf0b09e9fa66b33e4d11a5d870199455cb82e7433",
    "s20260101-d7-b1": "86222c4457fdce708912d9cdecf308125cb781241b691f1a42b6e56ede658533",
    "s20268020-d4-b1": "50481c6d199870e251d8d896ba18c5c0e258f47285b808cffae787e2f98689cb",
    "s20268020-d5-b1": "d8ca21ac929516c10aa48463b015eabc26b7aea053170f375cdf22843333655d",
    "s20268020-d6-b1": "7690ed1712861f60d692a18d1604655464bbb8324d44534c45b14643f10f944f",
    "s20268020-d7-b1": "7743c4676190c73de381a998f84eb5d34367c7a5958b95240b50bf566ca390a5",
    "s20275939-d4-b1": "367211abc498db7a1f55bb83c2ffd97a598f95d5f2056f2cb1dc28c466885c55",
    "s20275939-d5-b1": "a630061e94e2d1141f16209e89f5cd96ab50568c46ac58a39d9419214bf8e7f0",
    "s20275939-d6-b1": "1d7620744a6ba09a65bee872d1977f7ef19c4f0dc6d45fe8a457a6df284faaa5",
    "s20275939-d7-b1": "b6454e2438e21cdb65f6e01bbb2e7ea98fdd0b06c4de108d950db77c72141fe2",
    "s20283858-d4-b1": "2f10244e9dc3b68045e7cd7685a93dad9dbf0591baf2cbf3f0b5feb8505acd0c",
    "s20283858-d5-b1": "def5a8c83a6181bfd974f2426ffc8dc4a1fbf81a930609865fb3155408243cbf",
    "s20283858-d6-b1": "092513324269a07f47895d7dbc9ea36e94c06d824f1e1ea085c92ffe789d94a3",
    "s20283858-d7-b1": "c8da880d441f521226de74f88c7c3f3a16fbdaf5228671af456cfa481bee3aca",
    "s20291777-d4-b1": "49093488f22a1e9736ee8a15097727182c25030e841c0dea831718d69c92cb38",
    "s20291777-d5-b1": "336ee4d717758a69bed2db1df01e72402b3c3be23c75eb7e9f4a9793b39c0861",
    "s20291777-d6-b1": "81c09956c49f32ad39b51b2038005ded49a74579cae88ca4d84d014bdfa878db",
    "s20291777-d7-b1": "2eff2fc5252d361caa137fdf5fde1ce37550bc1e3d500d72798696f24da78514",
    "s20299696-d4-b1": "5d3833fb32ff637c912643e06df86d4a91cb209ab0c6a4a40d59cbba88d674e8",
    "s20299696-d5-b1": "3cf85b837757f757b62d535136f9d9d9f901383c0031e33e12fd3088f3c27cf9",
    "s20299696-d6-b1": "f5cffa290157461123861b54a59da122fdfd16b6f57e5e83088bc4e7e0c85fdc",
    "s20299696-d7-b1": "d5f05d287b65410ab917e8c8f4021c9f6f8f5a5ef172313f42e7f74d3f3c3496",
    "s20307615-d4-b1": "5c60baa8c47825f021e25dfd3b18784f67071ed62c08e0218cac223195e7a043",
    "s20307615-d5-b1": "7d2969859aaf95dc329e1e877b5276fc2699f57d6adc599d76734bb6215836e3",
    "s20307615-d6-b1": "0206e91ce5c42da57c1933ffc7d577ea30a883b4b9423f7350b1b06a9fff1f37",
    "s20307615-d7-b1": "a6a676303db1dadeb30485c79e692a1e5ebb98629423dd0755abe2c2d7c34d2e",
    "s20315534-d4-b1": "6aedee744da13d50dfaf8918278c24fab7608798b3b19b387333015497bacdaa",
    "s20315534-d5-b1": "bddf271506001926d3b758d0741105643f8284cecdb747f88df405aa11ea226e",
    "s20315534-d6-b1": "6a3acecf73b8900c047e35efb206117762abc50c84d6a6745c95b117f3238a75",
    "s20315534-d7-b1": "887fb218a66a93dfb9aaef59f0ec08635d137b4663d468ba25c4172b4b987384",
    "s20323453-d4-b1": "37be17b257e9a614eaba3b7b4ad7d3b224752058efd374c3c54db4cb150c5b61",
    "s20323453-d5-b1": "2113c4b9e9a9696b5846378878555cee7b91e64820f6a4bbb968ab71d42daef7",
    "s20323453-d6-b1": "465bfec8643fc6c7123899622a40e793d4fe98f1fe5e7bc2ac70c6f7f6e65799",
    "s20323453-d7-b1": "33fcd77eee8f85ff6432c7f44a67439172324239b0c70639613437a2c7930613",
    "s20331372-d4-b1": "69a1ca7d588c85de7935311f59361c49749f6aa7cdc31e5fb0ab824ebad66986",
    "s20331372-d5-b1": "c663b69e54888b110e288c775a44bd4a3c5b8c09e9c06a5775b9b2c0f8eecbe2",
    "s20331372-d6-b1": "1caa652b27caaca16f1a2cce73781179a6ce8516fb3ea86a1b75cb15e2ae038c",
    "s20331372-d7-b1": "4f8f96d6e36c9a777fe248d72fcc50eeaf93eae24047fc75c5a0e781ae412fd5",
    "s20339291-d4-b1": "90ba5dd1cadbbf4f6133dad873ddce8f076ca74be920b9e8faddad3dc69a511a",
    "s20339291-d5-b1": "cc47211d2386cbe353dbb33940c9a707ba709ca828abcf597ec63bd0dc61a26c",
    "s20339291-d6-b1": "82543edad0270a20e4d21e2b3f4b25fa70acf6caf2f914b18b293f49a840cc32",
    "s20339291-d7-b1": "4f0b076bc9aeb7a5cf164fa017c152a23e321d7f5b3cd94941c1f0b81bbf1b58",
    "s20347210-d4-b1": "56af28acf41fd0c735c1a5942034ab7d77bb436434c5ba1c1a007ecace05ce00",
    "s20347210-d5-b1": "ab57b03a520d36a7047ee68dd8086dca0b0c12a15947d83ff34a1ae1418234db",
    "s20347210-d6-b1": "7d0370b6cdeb0f93b2968e50138dad5436967ed2a6d5cad89625930d9eacc588",
    "s20347210-d7-b1": "93e789c95ea15d433e62541015209e934f20ca64573ea2f0cc3711734265d183",
    "s20260101-d4-b8": "5406188e96a1ad7e6bb5a5c4b3930badd3ae3d7c45377e2564c7fea69738417f",
    "s20260101-d5-b8": "6b210dba2d538896347fdc59b7f6fcc4d76970a90593d8aa00a0a7bc622df6e4",
    "s20260101-d6-b8": "6c6731efa59bf6a2579309b6394abab66aab14f5d481acd30c96083aa281579a",
    "s20260101-d7-b8": "882c2a526f383a0bb550067b0339d1af2951928a5d9c2564b60ad7161a86ad4b",
    "s20268020-d4-b8": "097779904dc76a901b3bf5c78374a40fbf35941c9bc59903d582db0bdff8dbe8",
    "s20268020-d5-b8": "82765d523f452d23082c644fe68aaaf9ca56fa666e21b207e7ba0251ef74b6d7",
    "s20268020-d6-b8": "9afb76ccedd379379573f39c574e57c1f0bff3db37f872f19e69d8ca5415deac",
    "s20268020-d7-b8": "3f77bfe5e6b4306778ae818a48b8354086a6940f7b805f59b01e5739e72ec256",
    "s20275939-d4-b8": "a39ecdb1b5dcf975b16e80d5329dae4fe13cdc2cb136042d22471ff0cb9563c7",
    "s20275939-d5-b8": "6d87b73d6eb5debbcc7a2dc11f9d92d465777a8452a5b01165e35f7c470dd0d7",
    "s20275939-d6-b8": "46a089ed0bc54c90bf0bb55662cb271442122c9f9567dfeee45385f0368abadc",
    "s20275939-d7-b8": "892f24ae4855330fe04c9734b6686b3e49c199a098dc564c3c047ef3a849da2f",
    "s20283858-d4-b8": "1b5d54aca0a61d5045bd907aee6e1bf38cd14c82acc74cd7bef22f3f880ac9f0",
    "s20283858-d5-b8": "e6b59cce78d3dd12800222cf10a62a6e4f127e8abe84f517640f36cd8916d3ca",
    "s20283858-d6-b8": "c753cd8f3737bcefe7ab169b0ffb70e90e0ed26b407ec987aa857c31e68f8b3f",
    "s20283858-d7-b8": "f22111e1e8a5f5bc174a53ef8164ec1790cd2f564f1a348216b5437134fcddd2",
    "s20291777-d4-b8": "fa9892d56ac2c82080bef0be653527280e5d5d75a56723d55c001a4d11b57b6f",
    "s20291777-d5-b8": "c5a954862fa99640fbc533008bd840f90d6a8882cf9bc8df9dfed8cd3739a598",
    "s20291777-d6-b8": "33cae0dd145a4a1b4187414e920b8136d2280edd09c59c708dd1375c6ab064ad",
    "s20291777-d7-b8": "11059e236c7e86591dc4baf5ac6dc232c7548715ab2be6b85d79ac1963bd8250",
    "s20299696-d4-b8": "3ffa22f811496bff4afb30adde376d52535b2bd9c0b20e429e0c9c3974ecc3a6",
    "s20299696-d5-b8": "989153446d9843126a1e27ef20884d0dff1ad6af2ed39e3f1e8cb45e4706a922",
    "s20299696-d6-b8": "e240eb2b8000b1601b4559c6c7e131e45756045bf8c6013fa757b1eae5cd25e4",
    "s20299696-d7-b8": "d0c470082758e86123d6a88619d198cb3fa17705b09985e5db9db4ebcd48b63b",
    "s20307615-d4-b8": "933fbfc6920c40a7b1a03b7e458fbd659237d625a295f6861641179afabc4bb0",
    "s20307615-d5-b8": "c6360109de2b6e1f56f34a830969eb17fbf6dbe74e096ae4c7e40bc6194a1b9f",
    "s20307615-d6-b8": "a4dbdae602ac62dc802bc5eb042f805245e42cd8a1b5bc044974da5985d9c1d1",
    "s20307615-d7-b8": "71b88052381809538abf6c8cc24ce9eafb26b04b4f6ad898fff5781531ad2c32",
    "s20315534-d4-b8": "81f7e9b2c790cae43e1ee44ad1ed6c5ba6c807c1dfaca56e87971bc0d195a747",
    "s20315534-d5-b8": "ac88e8eebb70bf6ba0d153ac5773c56402686bc3149e41d40aac73f58943ddeb",
    "s20315534-d6-b8": "7206fa559bf0213f926ac8e5fa1ab0576e851a81b4727b8f94a8db9bbae0447c",
    "s20315534-d7-b8": "0e5edd5ef0c23f6aec57484b81c37455088452e262a3003a13e0c4eaeb9856d4",
    "s20323453-d4-b8": "54d1e9d86900f4afff0af98a7f550d1bb8d80fcae1660b29f4776cc53d6d0ec7",
    "s20323453-d5-b8": "91264f01b2f3b3dafbe4cd0bc6d05ad1c9f102c9603a87b0d1605576867b0948",
    "s20323453-d6-b8": "10f2d09ee025cc2323b6b1a9a0621ed1a451e2c54672458bf3f4f5c5a4b3d827",
    "s20323453-d7-b8": "543f7d546e0daa8f75afe9f1c607084db0fddead0c8ded1b6d98ba424a77c454",
    "s20331372-d4-b8": "08fdac1ff331234cf25c18068bdbe1010aa6b9b74c2f76c288b0b3a3bcf3a807",
    "s20331372-d5-b8": "9c872d2e04d87fae1cfa6c19ca2047b7b8fd3fd452b9355b7312306b119230ef",
    "s20331372-d6-b8": "a507c8b0f6b587fc347e4976d1134e79042fefda1b8439ba93cd7f5b204945f8",
    "s20331372-d7-b8": "cfe499cd47f5e6016e224d3ac6082e670c03df260baf019b325337fd2895ff0e",
    "s20339291-d4-b8": "17c5e595163794cb440c9ac07023ee9668c87f492178b07c206674b6211d342a",
    "s20339291-d5-b8": "97fc171fec5408927eb47edbbc27785de56d7d62aa15c38c1700eb8a233ad354",
    "s20339291-d6-b8": "750c25e93ba86e46ccf0be4e7b8ef0f8adab455a51e234126fe1b02d04cee949",
    "s20339291-d7-b8": "f8ba57a44fc2b98c719cc2ea7952e48b8ce67861d0a35d68d0670b58bef7d8de",
    "s20347210-d4-b8": "dd6f9c13685d9a7108b42b9121a1f43e3aff3e3ff873eefcf77c25c98aacb90a",
    "s20347210-d5-b8": "b28b20626f13efe9a6ab746bab9b9f48268edbe19f074f226bfb5311d7a963c4",
    "s20347210-d6-b8": "95d26177833ef281c5c283bcdf9d7ab04386ea34ab466673b10ea51f8efa2a2d",
    "s20347210-d7-b8": "ccf1ec59b0ed3c7b83fb4639dc41f25354d9253ee0e6926c8b40cbbe108b4e35",
    "s20260101-d4-b64": "d5df767cd0ee473d0af310426f900a97517016a9e12955a1c78bdc70df28266a",
    "s20260101-d7-b64": "9fbe31397b088e259b679bc3c62a92c023c24a150f4504472bf0e81b5a21598c",
    "s20268020-d4-b64": "f6bfabd1297e91e2aa9f9e5d37280b3bb76dec5d19d379397d84825918cdcca6",
    "s20268020-d7-b64": "385b5d14ec47ecbe0b8f0040b62388fa09fe9be4421297c985e96f94f413b6ab",
    "s20275939-d4-b64": "5b1002d4e9b4f878dd08b4662abf524c2a8332fe2ae272d606aa33e869d7d82f",
    "s20275939-d7-b64": "3c2403853b28f019f6cb0028800f9ce5222754a37b9e6deb933a87f06cd29577",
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
