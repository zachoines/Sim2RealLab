# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""Contract tests for the composable navigation env cfgs.

Each composed RL variant must keep the policy-facing contract a trained policy
depends on — observation terms (order, scales, noise), action layout, DR
sequence, scene size, shared runtime. Drift flips a stored golden hash and
fails here.

A camera's rendered channels are deliberately outside the hashed contract: a
depth-only observation never reads rgb, so what a camera renders beyond the
observed channels does not change the policy. A separate check confirms every
sensor an observation term reads is present with the channel it needs.

Inspects config dataclass attributes only — no simulation stepping.

Hermetic: the variant sweeps here construct every ``StraferNavCfg_*``, including
the Infinigen-source capture variants, which read the transient scene corpus at
construction time. Importing ``hermetic_scene_corpus`` binds a stand-in corpus
for the whole module, so nothing depends on the machine having generated one.

Usage:
    $ISAACLAB -p source/strafer_lab/run_tests.py env
"""

import dataclasses
import hashlib
import inspect
import json

import pytest

import strafer_lab.tasks.navigation.composed_env_cfg as composed
import strafer_lab.tasks.navigation.strafer_env_cfg as env_cfgs
from strafer_lab.tasks.navigation import mdp
# Autouse: binds a stand-in scene corpus for every test here, so the variant
# sweeps below never read the machine's. See test_sim/common/scenes.py.
from test_sim.common.scenes import hermetic_scene_corpus, scene_source_kind  # noqa: F401


# =====================================================================
# Canonical contract serializer (mirrors the one that produced the goldens)
# =====================================================================

_CONTRACT_FIELDS = (
    "seed", "decimation", "episode_length_s",
    "observations", "actions", "events",
    "commands", "rewards", "terminations", "curriculum",
)
_SIM_FIELDS = ("dt", "render_interval")


def _canon(obj, drop=frozenset()):
    """Canonical rendering of a cfg tree. ``drop`` omits attributes and term
    parameters by name — a term parameter is as much a named field of the
    contract as a cfg attribute is, and subtracting a new field's name before
    re-freezing is how a hash movement is shown to be that field's presence
    alone rather than a reorder or a rescale."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return repr(obj)
    if callable(obj) and hasattr(obj, "__qualname__"):
        return f"<fn {getattr(obj, '__module__', '?')}.{obj.__qualname__}>"
    if isinstance(obj, dict):
        return {
            str(k): _canon(obj[k], drop)
            for k in sorted(obj, key=str)
            if k not in drop
        }
    if isinstance(obj, (list, tuple)):
        return [_canon(v, drop) for v in obj]
    d = getattr(obj, "__dict__", None)
    if d is not None:
        return ["@" + type(obj).__name__] + [
            [k, _canon(v, drop)]
            for k, v in d.items()
            if not k.startswith("_") and k not in drop
        ]
    return repr(obj)


def _contract(cfg):
    snap = {f: _canon(getattr(cfg, f)) for f in _CONTRACT_FIELDS}
    sim = cfg.sim
    snap["sim"] = {f: _canon(getattr(sim, f)) for f in _SIM_FIELDS}
    snap["scene_num_envs"] = cfg.scene.num_envs
    snap["scene_env_spacing"] = cfg.scene.env_spacing
    return snap


def _hash(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


# Golden contract hashes: the obs/action/DR contract a trained policy + the
# DEPTH inference package depend on. Do not edit to make a test pass — a
# mismatch means the composition drifted from the contract a checkpoint was
# trained against.
#
# A randomization change moves the hash of every variant that carries it,
# because the snapshot walks the noise models, the event terms and the action
# term. That is correct — the training distribution did change — and it is why
# the layout golden below exists: it is the half a deployed checkpoint depends
# on, and it must not move.
#
# The snapshot does not see the defaults of D555NoiseCfg that no event param
# carries, so the depth noise can change with every hash here unmoved. The
# realism doc's test and the noise's own tests pin its fitted values and its
# table of codes.
_CONTRACT_GOLDENS = {
    "RLDepth_Real": "cf61caa53f2811890164897897a2ba243ccd1a1328fb5d362421ac33154e3351",
    "RLDepth_Robust": "3bca37b540d29b398aa801670787b126a213e2b4a64ffeb850421eda030d41ee",
    "RLNoCam": "147056adc4ff5a4c6737a74a705d1e98ee97d5ddc5ef16148ee3d6059bd93496",
    "RLDepth_Real_PLAY": "d6c285a99a454276dd611afa8d9493592288199b3a6bae3cfdf036cb2675dd7c",
    "RLDepth_Robust_PLAY": "f0909575f6ecfc182bbd36133587fc44f14d94bedf4ba2ec7fd298056dfbc577",
    "RLNoCam_PLAY": "6e5226cde59544197fd40a58470ff3db957c4d1d4fc40ad9556cc922975a682c",
    "RLNoCamSubgoal_Real": "ed2c7503bce5b395de1dfc70bd7b21d89b9ac714039fc7205b61c674155ad6f1",
    "RLNoCamSubgoal_Robust": "ff2b25b1cbc79de38d74933a6711f0a4b109e6d40430cc66815a75bcaad4fa25",
    "RLNoCamSubgoal_Real_PLAY": "4baa5bfe3eaad3edd8321b7491f290fe957ad2ee6e099bbb0fde73238edaa72d",
    "RLNoCamSubgoal_Robust_PLAY": "b7fe3c6c80e6c90d4d801fd43c9b48ba8aec6530f6b4e69f760ee9899a08adbc",
    "RLDepthSubgoal_Real": "adecc30820542a064ebd036fc421453904a8407ff02e447078bbd3e22931ee9f",
    "RLDepthSubgoal_Robust": "b25a19bfe126cf2e958b279123cbccf59b220c28849c863ef13fe1d32f587042",
    "RLDepthSubgoal_Real_PLAY": "0904e01412edd6e55ee95bf77b7fa2b4a024bf2c1165e5c9cb8b74e80324acc7",
    "RLDepthSubgoal_Robust_PLAY": "2045af2e540f4615867e8fe40be89d6968d8de533154bd4c7ecbea5b899a2b55",
}

# Frozen signature (slot name set + spawn sizes) of the room's palette.
# The composition hash cannot see it: it is on the scene, not a hashed manager.
_PALETTE_GOLDEN = "6300214f85c14f8663242c646df521df6e466bc2c010ecd4ac6d3c335e3a21ea"

# The realistic tier's depth observation, as a checkpoint consumes it, hashed
# on RLDepth_Real. This walks every observation group, so a privileged-group
# change moves it; the policy half is pinned separately by the layout golden
# below.
_DEPTH_OBS_GOLDEN = "ca25b0f588a7c2327143f8c1aa77cc56abcf0ece18a17d4c7ae5e1660d01e64b"

# The policy tensor's *layout* — terms, order, params and scales, with every
# noise model dropped. This is the half of the observation contract a deployed
# checkpoint cannot survive a change to: a reordered term or a rescaled dim
# feeds the network a different quantity, while a re-ranged sensor corruption
# feeds it the same quantity drawn differently. There are exactly two, one per
# observation profile, and they are tier-invariant by construction — realism
# selects the noise, never the layout.
_POLICY_OBS_LAYOUT_GOLDENS = {
    "depth": "ccb6f617eae1dff4887191fe807e9605786c159451747295f525768ba3a9d20c",
    "nocam": "26b1ece3f2001ccee496e784ca4737d1ad1d2be7afce33264d3f9dbd64fbe20d",
}

_COMPOSED_RL = {
    "RLDepth_Real": composed.StraferNavCfg_RLDepth_Real,
    "RLDepth_Robust": composed.StraferNavCfg_RLDepth_Robust,
    "RLNoCam": composed.StraferNavCfg_RLNoCam,
    "RLDepth_Real_PLAY": composed.StraferNavCfg_RLDepth_Real_PLAY,
    "RLDepth_Robust_PLAY": composed.StraferNavCfg_RLDepth_Robust_PLAY,
    "RLNoCam_PLAY": composed.StraferNavCfg_RLNoCam_PLAY,
    "RLNoCamSubgoal_Real": composed.StraferNavCfg_RLNoCamSubgoal_Real,
    "RLNoCamSubgoal_Robust": composed.StraferNavCfg_RLNoCamSubgoal_Robust,
    "RLNoCamSubgoal_Real_PLAY": composed.StraferNavCfg_RLNoCamSubgoal_Real_PLAY,
    "RLNoCamSubgoal_Robust_PLAY": composed.StraferNavCfg_RLNoCamSubgoal_Robust_PLAY,
    "RLDepthSubgoal_Real": composed.StraferNavCfg_RLDepthSubgoal_Real,
    "RLDepthSubgoal_Robust": composed.StraferNavCfg_RLDepthSubgoal_Robust,
    "RLDepthSubgoal_Real_PLAY": composed.StraferNavCfg_RLDepthSubgoal_Real_PLAY,
    "RLDepthSubgoal_Robust_PLAY": composed.StraferNavCfg_RLDepthSubgoal_Robust_PLAY,
}


# =====================================================================
# Snapshot gate: composed RL variant matches the frozen legacy contract
# =====================================================================


def test_no_hashed_variant_reads_the_scene_corpus():
    """No golden-hashed variant may be Infinigen-source.

    The Infinigen bind writes spawn points, the robot spawn-z and the
    ground-lift height into ``events`` and ``commands`` — all hashed fields.
    Those come out populated against a generated corpus and empty against the
    stand-in one, so a golden frozen for such a variant would encode whichever
    corpus its author happened to have: green there forever, red on every
    machine whose corpus differs. Freezing it in a worktree would be worst, the
    hash then matching nowhere a real corpus exists.

    That is the one way the stand-in corpus could reach a hashed field, and it
    is the property the goldens' machine-independence rests on.
    """
    leaking = sorted(
        name for name, factory in _COMPOSED_RL.items()
        if scene_source_kind(factory) == "infinigen"
    )
    assert leaking == [], (
        f"{leaking} carry frozen contract hashes but read the scene corpus at "
        "construction — their hash would embed corpus-dependent spawn and floor "
        "values. Hash a procroom/plane variant, or drop it from _COMPOSED_RL."
    )


@pytest.mark.parametrize("name", sorted(_COMPOSED_RL), ids=lambda n: n)
def test_composed_rl_variant_matches_frozen_contract(name):
    """The composed RL variant's policy-facing contract is byte-identical to
    the legacy class it replaced (frozen golden hash)."""
    got = _hash(_contract(_COMPOSED_RL[name]()))
    assert got == _CONTRACT_GOLDENS[name], (
        f"{name} diverged from the frozen contract — a trained policy or the "
        f"DEPTH inference package would silently break.\n  got    {got}\n  "
        f"golden {_CONTRACT_GOLDENS[name]}"
    )


def test_depth_obs_contract_matches_frozen_golden():
    """The depth observation a checkpoint consumes is unchanged."""
    got = _hash(_canon(composed.StraferNavCfg_RLDepth_Real().observations))
    assert got == _DEPTH_OBS_GOLDEN


def _policy_layout(cfg):
    """Hash of the policy tensor's layout, blind to every noise model."""
    return _hash(_canon(cfg.observations.policy, drop=frozenset({"noise"})))


def _obs_profile(cfg):
    return "depth" if hasattr(cfg.observations.policy, "depth_image") else "nocam"


@pytest.mark.parametrize("name", sorted(_COMPOSED_RL), ids=lambda n: n)
def test_policy_obs_layout_matches_its_profile_golden(name):
    """The tensor the policy consumes — terms, order, params, scales — is one
    of two layouts, and neither has moved.

    Separating this from the full contract hash above is what makes a
    randomization change readable. Re-ranging a sensor's noise moves every
    contract golden, correctly: the training distribution changed. It must not
    move this one, because a deployed checkpoint is fed the same quantities in
    the same order either way. A failure here is the serious kind."""
    cfg = _COMPOSED_RL[name]()
    profile = _obs_profile(cfg)
    assert _policy_layout(cfg) == _POLICY_OBS_LAYOUT_GOLDENS[profile], (
        f"{name} changed the {profile} policy observation layout — a trained "
        f"checkpoint would be fed a different tensor, not the same tensor "
        f"corrupted differently"
    )


def test_the_obs_layout_is_the_same_at_every_realism_tier():
    """Realism selects the sensor corruption, never the layout. Stated as its
    own assertion so a tier that quietly gained or dropped a term fails here
    rather than surviving as a fourth layout nobody compares."""
    layouts = {}
    for name in sorted(_COMPOSED_RL):
        cfg = _COMPOSED_RL[name]()
        layouts.setdefault(_obs_profile(cfg), set()).add(_policy_layout(cfg))
    assert set(layouts) == set(_POLICY_OBS_LAYOUT_GOLDENS)
    for profile, hashes in layouts.items():
        assert len(hashes) == 1, f"{profile} has {len(hashes)} layouts across tiers"


# =====================================================================
# Referent-frame drift: who reads the drifted referent and who reads truth
# =====================================================================

# Discovered, not listed: a tier class added without a variant to compose it
# would otherwise reach training un-gated.
_OBS_CFG_CLASSES = {
    name: getattr(env_cfgs, name)
    for name in dir(env_cfgs)
    if name.startswith("ObsCfg_")
}

def _is_drift_capable(func) -> bool:
    """Whether a term function reads a perceived quantity: the referent through
    the drifted frame, or the depth through the sensor's stereo validity.

    Discovered from the signature rather than from a name list: a name list
    only guards the terms that existed when it was written, and the failure a
    missed term produces — a value function fitted against a displaced referent
    — is silent.
    """
    if not callable(func):
        return False
    try:
        return "perceived" in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def _obs_groups(observations):
    """``(group_name, group_cfg)`` for every observation group on a cfg."""
    return [
        (name, group)
        for name, group in vars(observations).items()
        if not name.startswith("_") and hasattr(group, "__dict__")
    ]


def _obs_terms(group):
    """``(term_name, term_cfg)`` for every observation term in a group."""
    return [
        (name, term)
        for name, term in vars(group).items()
        if not name.startswith("_") and hasattr(term, "func") and hasattr(term, "params")
    ]


def _drift_switch_violations(observations, label):
    """Every group/term pair whose drift switch is set wrong.

    The rule is structural: exactly one group — ``policy`` — reads the drifted
    referent, and it does so by *not* pinning the switch, because the policy
    group's params are the layout a deployed checkpoint is hashed against.
    Every other group is privileged and must opt out explicitly, since the
    drift lives inside the term and the observation manager's
    ``enable_corruption`` switch therefore cannot strip it.
    """
    bad = []
    for group_name, group in _obs_groups(observations):
        for term_name, term in _obs_terms(group):
            if not _is_drift_capable(term.func):
                continue
            pinned = term.params.get("perceived")
            if group_name == "policy":
                if "perceived" in term.params:
                    bad.append(
                        f"{label}.policy.{term_name} pins the drift switch in "
                        f"the layout the deployed checkpoint is hashed against"
                    )
            elif pinned is not False:
                bad.append(
                    f"{label}.{group_name}.{term_name} would read the drifted "
                    f"referent (perceived={pinned!r})"
                )
    return bad


@pytest.mark.parametrize("name", sorted(_COMPOSED_RL), ids=lambda n: n)
def test_the_privileged_group_reads_the_true_referent(name):
    """Realism corrupts what the policy senses, never what the critic knows.

    Losing an opt-out would quietly fit the value function against a displaced
    referent, which is the one thing the asymmetric critic exists to avoid."""
    cfg = _COMPOSED_RL[name]()
    assert _drift_switch_violations(cfg.observations, name) == []


@pytest.mark.parametrize(
    "name", sorted(_OBS_CFG_CLASSES), ids=lambda n: n
)
def test_every_observation_tier_sets_the_drift_switch(name):
    """The same rule at the source, over every observation cfg class rather
    than only the ones a variant composes today.

    A new tier or a new goal-shaped term reaches this gate before it reaches a
    gym ID, and a term function that gains the drift without gaining an opt-out
    on the privileged groups fails here rather than in a training curve."""
    assert _drift_switch_violations(_OBS_CFG_CLASSES[name](), name) == []


def test_the_drift_switch_guard_can_see_a_violation():
    """The guard above is worth nothing if it cannot fail, and both of its
    halves are easy to break silently — a params dict that never mentions the
    switch reads as "fine" to a `.get`, and a signature check that mis-resolves
    reads every term as incapable."""
    cfg = composed.StraferNavCfg_RLNoCam()
    assert _is_drift_capable(mdp.goal_position_relative)
    assert not _is_drift_capable(mdp.body_velocity_xy)

    del cfg.observations.critic.goal_distance.params["perceived"]
    assert _drift_switch_violations(cfg.observations, "mutated") != []


def test_only_the_randomized_tiers_carry_referent_drift():
    """The drift is a realism-tier mechanism, present on every randomized RL
    variant and absent from the ideal tier — an ideal env stays structurally
    identical to a tree without this mechanism rather than carrying an inert
    term."""
    for name in sorted(_COMPOSED_RL):
        events = _COMPOSED_RL[name]().events
        assert getattr(events, "randomize_subgoal_drift", None) is not None, name
    for factory in (composed.StraferNavCfg_NoCam_Ideal, composed.StraferNavCfg_Depth_Ideal):
        assert not hasattr(factory().events, "randomize_subgoal_drift")


@pytest.mark.parametrize(
    "factory",
    [
        composed.StraferNavCfg_TeleopCapture,
        composed.StraferNavCfg_BridgeAutonomy,
        composed.StraferNavCfg_BridgeAutonomy_ProcRoom,
        composed.StraferNavCfg_Coverage,
    ],
    ids=lambda f: f.__name__,
)
def test_the_capture_variants_record_the_true_referent(factory):
    """A capture or bridge variant's observation is a record, not a policy
    input. The bridge hands its scene to a deploy stack that reads its own
    drifting TF, so a sim drift on top would double-count it and would corrupt
    the sim-vs-deploy observation parity the dump exists to measure."""
    assert factory().events.randomize_subgoal_drift is None


# =====================================================================
# One room for every ProcRoom task, and none of it in the observation
# =====================================================================


def _palette_sig(collection_cfg):
    """Slot name → (spawn type + XYZ/radius/height) signature of a palette."""
    sig = {}
    for name, cfg in sorted(collection_cfg.rigid_objects.items()):
        s = cfg.spawn
        row = {"spawn": type(s).__name__}
        for a in ("size", "radius", "height"):
            if hasattr(s, a):
                v = getattr(s, a)
                row[a] = list(v) if isinstance(v, (tuple, list)) else v
        sig[name] = row
    return sig


def test_every_procroom_task_builds_the_same_room():
    """The same palette, ceiling, generator arguments and levels, whatever the task's cameras, tier and objective."""
    rooms = {}
    for name in (n for n in dir(composed) if n.startswith("StraferNavCfg_")):
        if scene_source_kind(getattr(composed, name)) != "procroom":
            continue
        cfg = getattr(composed, name)()
        assert _hash(_palette_sig(cfg.scene.room_primitives)) == _PALETTE_GOLDEN, name
        room = (cfg.scene.ceiling, cfg.events.generate_room, cfg.events.randomize_difficulty)
        rooms[name] = _hash(_canon(room))
    assert set(_COMPOSED_RL) < {name.removeprefix("StraferNavCfg_") for name in rooms}
    assert len(set(rooms.values())) == 1, rooms


def test_the_room_never_reaches_the_observation():
    """The room changes the world, not what a network observes: every RL
    variant observes exactly its realism tier's building block for its sensor
    profile (the realistic depth block is itself part of the frozen depth
    golden above). The one group beside it tells a loss in training what
    stands around the robot, and no network reads it."""
    for name in sorted(_COMPOSED_RL):
        cfg = _COMPOSED_RL[name]()
        block = composed._OBS_BY_REALISM_PROFILE[(cfg.realism.level, cfg.sensors.obs_profile())]()
        vars(cfg.observations).pop("surroundings", None)
        assert _hash(_canon(cfg.observations)) == _hash(_canon(block)), (
            f"{name}'s observations differ from its tier's building block"
        )


def _obs_term_names(obs_cfg):
    return [
        k for k, v in obs_cfg.policy.__dict__.items()
        if not k.startswith("_") and hasattr(v, "func")
    ]


@pytest.mark.parametrize("name", sorted(_COMPOSED_RL), ids=lambda n: n)
def test_composed_rl_variant_sensors_present(name):
    """Every sensor an observation term reads is present with its channel."""
    cfg = _COMPOSED_RL[name]()
    scene = cfg.scene
    assert getattr(scene, "d555_imu", None) is not None
    assert getattr(scene, "contact_sensor", None) is not None
    names = _obs_term_names(cfg.observations)
    cam = getattr(scene, "d555_camera", None)
    if "depth_image" in names:
        assert cam is not None and "distance_to_image_plane" in list(cam.data_types)
    if "rgb_image" in names:
        assert cam is not None and "rgb" in list(cam.data_types)


@pytest.mark.parametrize(
    "name", ["RLDepth_Real", "RLDepth_Robust"], ids=lambda n: n
)
def test_depth_policy_camera_still_renders_rgb_for_viewport(name):
    """A depth-only RL variant's policy camera still renders the rgb channel.

    The observation is depth-only (guarded byte-for-byte by the frozen contract
    above), but the policy camera is also the scene's rgb render product: the
    RTX viewport / ``--video`` colour pipeline only comes up when some camera
    renders rgb. Drop it and clips are all-black and the headed viewport stalls.
    Guards against pruning the policy camera down to only the observed channel,
    which leaves the viewport / ``--video`` with no rgb render product.
    """
    cfg = _COMPOSED_RL[name]()
    cam = cfg.scene.d555_camera
    assert cam is not None, f"{name} has no policy camera"
    channels = list(cam.data_types)
    assert "rgb" in channels, (
        f"{name} policy camera dropped rgb ({channels}) — viewport/--video "
        f"will render black"
    )
    assert "distance_to_image_plane" in channels, (
        f"{name} policy camera dropped depth ({channels})"
    )


# =====================================================================
# Axis-cfg unit behavior
# =====================================================================


def test_sensor_stack_single_camera_selects_only_that_camera():
    """A stack of one perception RGB token requests only the perception
    camera, RGB channel only — no policy camera, no depth."""
    ss = composed.SensorStackCfg(cameras_required=("rgb_full",))
    assert ss.has_perception_camera() is True
    assert ss.has_policy_camera() is False
    assert ss.perception_data_types() == ("rgb",)
    assert ss.policy_data_types() == ()
    assert ss.obs_profile() == "nocam"


def test_sensor_stack_depth_policy_is_depth_profile():
    ss = composed.SensorStackCfg(cameras_required=("depth_policy",))
    assert ss.has_policy_camera() is True
    assert ss.policy_data_types() == ("distance_to_image_plane",)
    assert ss.obs_profile() == "depth"


def test_sensor_stack_rejects_unknown_token():
    with pytest.raises(ValueError):
        composed.SensorStackCfg(cameras_required=("lidar",)).normalized()


# =====================================================================
# Objective axis behavior
# =====================================================================


def test_subgoal_objective_swaps_task_blocks():
    """The subgoal objective selects the path-tracking command / reward /
    termination blocks while leaving the scene and obs selection alone."""
    cfg = composed.StraferNavCfg_RLNoCamSubgoal_Real()
    assert type(cfg.commands).__name__ == "CommandsCfg_ProcRoom_Subgoal"
    assert hasattr(cfg.rewards, "along_track_progress")
    assert hasattr(cfg.rewards, "cross_track_error")
    assert hasattr(cfg.terminations, "path_complete")
    assert hasattr(cfg.terminations, "off_path_divergence")


def test_subgoal_observations_match_nocam_baseline():
    """The subgoal variant's observation contract is byte-identical to the
    no-cam baseline's: same network input layout, only the command term
    behind the goal-shaped fields differs."""
    sub = composed.StraferNavCfg_RLNoCamSubgoal_Real()
    baseline = composed.StraferNavCfg_RLNoCam()
    assert _hash(_canon(sub.observations)) == _hash(_canon(baseline.observations))


def test_subgoal_lookahead_band_centered_on_shared_constant():
    """The realistic subgoal variant randomizes the lookahead over a tight
    band centered on the shared deployment lookahead distance — both tiers
    range (per the DR-tier convention), realistic just tighter than robust."""
    from strafer_shared.constants import SUBGOAL_LOOKAHEAD_M

    cmd = composed.StraferNavCfg_RLNoCamSubgoal_Real().commands.goal_command
    assert cmd.lookahead_m == SUBGOAL_LOOKAHEAD_M
    band = cmd.lookahead_randomization_m
    assert band is not None
    lo, hi = band
    assert lo < SUBGOAL_LOOKAHEAD_M < hi


def test_subgoal_robust_lookahead_band_wider_than_realistic():
    """Robust covers the realistic lookahead band and reaches farther down, not up, so
    the policy is not brittle to the deployed selector's exact lookahead distance."""
    real = composed.StraferNavCfg_RLNoCamSubgoal_Real().commands.goal_command
    robust = composed.StraferNavCfg_RLNoCamSubgoal_Robust().commands.goal_command
    r_lo, r_hi = real.lookahead_randomization_m
    b_lo, b_hi = robust.lookahead_randomization_m
    assert b_lo < r_lo and b_hi == r_hi
    assert b_lo < robust.lookahead_m < b_hi


def test_subgoal_objective_requires_procroom_scene():
    """The subgoal planner consumes the ProcRoom occupancy grids; other
    scene sources are rejected at composition time."""
    with pytest.raises(ValueError, match="subgoal"):
        composed._ComposedStraferNavEnvCfg(
            sensors=composed.SensorStackCfg(cameras_required=()),
            scene_source=composed.SceneSourceCfg(kind="plane"),
            realism=composed.RealismCfg(level="real"),
            objective=composed.ObjectiveCfg(kind="subgoal"),
        )


def _reward_term_names(rewards_cfg):
    return {
        k for k, v in rewards_cfg.__dict__.items()
        if not k.startswith("_") and hasattr(v, "func")
    }


def test_depth_subgoal_composes_depth_obs_with_subgoal_task():
    """The depth×subgoal corner: the depth observation composed with the
    subgoal command and termination blocks. The observation is byte-identical to
    depth-direct's (only the command behind the goal-shaped fields differs)."""
    cfg = composed.StraferNavCfg_RLDepthSubgoal_Real()
    assert type(cfg.commands).__name__ == "CommandsCfg_ProcRoom_Subgoal"
    assert type(cfg.terminations).__name__ == "TerminationsCfg_ProcRoom_Subgoal"
    assert "depth_image" in _obs_term_names(cfg.observations)
    depth_direct = composed.StraferNavCfg_RLDepth_Real()
    assert _hash(_canon(cfg.observations)) == _hash(_canon(depth_direct.observations))


def test_depth_subgoal_reward_adds_depth_penalty_additively():
    """Additive, no double-counting: the depth-subgoal reward set is the
    NoCam-subgoal set plus exactly one depth-sensed term. Every base term is
    preserved; the depth term is the only addition; and the NoCam-subgoal
    reward does NOT gain it (the running two-arm ablation stays clean)."""
    depth_terms = _reward_term_names(composed.StraferNavCfg_RLDepthSubgoal_Real().rewards)
    base_terms = _reward_term_names(composed.StraferNavCfg_RLNoCamSubgoal_Real().rewards)
    assert base_terms < depth_terms  # strict superset
    assert depth_terms - base_terms == {"depth_obstacle_proximity"}
    assert "depth_obstacle_proximity" not in base_terms


def test_depth_subgoal_reads_depth_camera_for_the_penalty():
    """The depth-sensed penalty needs the policy depth camera present with its
    distance channel — the composition supplies it (the ProcRoom depth scene)."""
    cfg = composed.StraferNavCfg_RLDepthSubgoal_Real()
    cam = getattr(cfg.scene, "d555_camera", None)
    assert cam is not None
    assert "distance_to_image_plane" in list(cam.data_types)
    term = cfg.rewards.depth_obstacle_proximity
    assert term.params["sensor_cfg"].name == "d555_camera"


def test_depth_subgoal_penalty_weight_is_negative_and_params_pinned():
    """Pin the sign and numeric params independently of the contract golden.

    The term ships **inert** (weight 0.0) — the current ProcRoom env starves the
    penalty, so DEPTH_SUBGOAL delivers the validated depth-*tracking* win with
    the penalty off, re-enabled later in a hardened env. The pinned invariant is
    therefore ``weight <= 0`` (a *positive* weight would reward driving toward
    obstacles — the one thing a re-enable must never do). The params must stay
    well-ordered so the re-enable is a pure one-float flip. The golden alone
    can't catch a flipped sign — it was snapshotted from this code — so this is
    the independent guard (cf. the geometric ``obstacle_proximity.weight`` pin
    in ``test_sim/rewards``)."""
    term = composed.StraferNavCfg_RLDepthSubgoal_Real().rewards.depth_obstacle_proximity
    assert term.weight <= 0.0, "depth obstacle penalty must never reward obstacles"
    p = term.params
    assert 0.0 < p["saturation_depth"] < p["distance_threshold"] <= p["max_depth"]
    assert p["epsilon"] > 0.0
    # Floor-plane exclusion must be active with a tight (render-tolerance)
    # margin: without it the always-visible floor saturates the term into an
    # ambient per-step tax that makes early termination return-optimal.
    assert 0.0 < p["floor_margin"] <= 0.15
    # Dense-stream discipline: bound the saturated cap to the same order as
    # the along-track income (weight 10 at ~0.5 m/s ~= 0.17 raw/step), not
    # several times it. Near-contact saturation legitimately exceeds income —
    # that is what forces retreat — but a cap that dwarfs the task signal
    # recreates the ambient-tax economics where terminating early beats
    # completing the path. Cap-raw here is
    # |weight| * (1/(saturation+eps) - 1/(threshold+eps)).
    cap_raw = abs(term.weight) * (
        1.0 / (p["saturation_depth"] + p["epsilon"])
        - 1.0 / (p["distance_threshold"] + p["epsilon"])
    )
    assert cap_raw < 0.5, (
        f"saturated depth penalty {cap_raw:.3f}/step dwarfs the task signal — "
        "re-run the episode-return arithmetic before raising the weight"
    )


# =====================================================================
# Composition: a capture variant renders exactly its stack
# =====================================================================


def test_teleop_capture_reduced_stack():
    """Teleop's default reduced stack = perception RGB only: the policy camera
    is dropped and no image observation term is present."""
    cfg = composed.StraferNavCfg_TeleopCapture()
    assert getattr(cfg.scene, "d555_camera", None) is None
    per = cfg.scene.d555_camera_perception
    assert tuple(per.data_types) == ("rgb",)
    img_terms = [t for t in _obs_term_names(cfg.observations) if "image" in t]
    assert img_terms == []


def test_bridge_autonomy_expanded_stack():
    """Bridge's default expanded stack renders perception RGB+depth and the
    policy depth camera."""
    cfg = composed.StraferNavCfg_BridgeAutonomy()
    per = cfg.scene.d555_camera_perception
    assert "rgb" in list(per.data_types) and "distance_to_image_plane" in list(per.data_types)
    pol = cfg.scene.d555_camera
    assert pol is not None and "distance_to_image_plane" in list(pol.data_types)


def test_bridge_procroom_expanded_stack():
    """The ProcRoom bridge variant renders the expanded stack (perception
    RGB+depth + policy depth) over a procedural room."""
    cfg = composed.StraferNavCfg_BridgeAutonomy_ProcRoom()
    per = cfg.scene.d555_camera_perception
    assert "rgb" in list(per.data_types) and "distance_to_image_plane" in list(per.data_types)
    pol = cfg.scene.d555_camera
    assert pol is not None and "distance_to_image_plane" in list(pol.data_types)
    assert hasattr(cfg.scene, "room_primitives")


def test_capture_variant_overrides_stack_per_session():
    """The stack is a per-session choice: overriding cameras_required on the
    axis cfg changes what the env renders."""
    cfg = composed.StraferNavCfg_TeleopCapture()
    cfg.sensors = composed.SensorStackCfg(cameras_required=("rgb_full", "depth_full"))
    cfg.__post_init__()
    per = cfg.scene.d555_camera_perception
    assert tuple(sorted(per.data_types)) == ("distance_to_image_plane", "rgb")


# =====================================================================
# Composition: the two halves of the D555 mount DR stay paired
# =====================================================================


def _terms_calling(events_cfg, func):
    """Names of the event terms that call ``func``, so a renamed field cannot
    slip past the check."""
    return [
        name
        for name, term in vars(events_cfg).items()
        if term is not None and getattr(term, "func", None) is func
    ]


def _mount_dr_rows():
    """One row per composed variant: what it samples, jitters and renders.

    Swept from the module rather than a list of names — a new variant is only
    covered if nothing has to be added here for it.
    """
    rows = []
    for name in sorted(n for n in dir(composed) if n.startswith("StraferNavCfg_")):
        cfg = getattr(composed, name)()
        jitter = _terms_calling(cfg.events, mdp.jitter_d555_camera_prim_pose)
        assert len(jitter) <= 1, f"{name} carries the camera jitter twice: {jitter}"
        rows.append({
            "name": name,
            "cfg": cfg,
            "offset": _terms_calling(cfg.events, mdp.randomize_d555_mount_offset),
            "jitter": jitter,
        })
    return rows


def test_the_camera_jitter_never_appears_without_its_offset():
    """The jitter consumes the realization the offset leaves behind, and points
    the camera prim it names, so alone it is either inert or a lie."""
    rows = _mount_dr_rows()
    assert len(rows) > 15, "the variant sweep collapsed"
    jittered = [r for r in rows if r["jitter"]]
    assert jittered, "no variant points the rendered camera through the mount"
    for row in jittered:
        assert row["offset"], (
            f"{row['name']} jitters the camera prim with nothing sampling the mount"
        )
        term = vars(row["cfg"].events)[row["jitter"][0]]
        sensor = term.params["sensor_name"]
        assert getattr(row["cfg"].scene, sensor, None) is not None, (
            f"{row['name']} jitters {sensor}, which it does not render"
        )


def test_the_camera_jitter_rides_exactly_the_procroom_source():
    """Among the variants that both sample the mount and render the camera the
    jitter targets, carrying it is the same question as composing the procroom
    source.

    Stated as an equivalence on purpose: a new ProcRoom tier that samples the
    mount and leaves the render at nominal fails here, and so does a jitter
    added on another source — where a nominal-mount TF tree would then
    disagree with the render.
    """
    rows = _mount_dr_rows()
    sensors = {
        vars(r["cfg"].events)[r["jitter"][0]].params["sensor_name"]
        for r in rows
        if r["jitter"]
    }
    assert sensors, "no variant points the rendered camera through the mount"
    assert len(sensors) == 1, f"the jitter targets more than one sensor: {sensors}"
    sensor = sensors.pop()

    checked = 0
    for row in rows:
        cfg = row["cfg"]
        if not row["offset"] or getattr(cfg.scene, sensor, None) is None:
            continue
        checked += 1
        assert bool(row["jitter"]) is (cfg.scene_source.kind == "procroom"), row["name"]
    assert checked > 7, "the paired-arm sweep matched too few variants"


# =====================================================================
# Composition: the command terms draw nothing any camera can render
# =====================================================================


def _camera_bearing_variants():
    """Every composed variant whose scene renders a camera, swept from the module."""
    from isaaclab.sensors import CameraCfg

    rows = []
    for name in sorted(n for n in dir(composed) if n.startswith("StraferNavCfg_")):
        cfg = getattr(composed, name)()
        if any(isinstance(v, CameraCfg) for v in vars(cfg.scene).values()):
            rows.append((name, cfg))
    return rows


def test_no_camera_bearing_variant_enables_command_debug_vis():
    """A command marker is scene geometry to the renderer: any camera in the scene --
    the policy's, the bridge's perception stream, a dataset's -- records it."""
    from isaaclab.managers import CommandTermCfg

    rows = _camera_bearing_variants()
    assert len(rows) > 10, "the camera-bearing sweep collapsed"
    drawing = [
        (name, term_name)
        for name, cfg in rows
        for term_name, term in vars(cfg.commands).items()
        if isinstance(term, CommandTermCfg) and term.debug_vis
    ]
    assert drawing == [], f"command debug markers would render into these cameras: {drawing}"


def test_command_terms_create_no_debug_geometry():
    """No command term in a camera-bearing variant implements debug visualisation, so
    enabling it at runtime adds nothing a camera can render."""
    from isaaclab.managers import CommandTerm, CommandTermCfg

    classes = {
        term.class_type
        for _, cfg in _camera_bearing_variants()
        for term in vars(cfg.commands).values()
        if isinstance(term, CommandTermCfg)
    }
    assert classes, "no command term found in the camera-bearing sweep"
    implementing = sorted(
        c.__name__ for c in classes
        if c._set_debug_vis_impl is not CommandTerm._set_debug_vis_impl
    )
    assert implementing == [], f"these command terms draw debug geometry: {implementing}"
