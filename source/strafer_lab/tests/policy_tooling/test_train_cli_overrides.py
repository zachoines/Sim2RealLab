"""Unit tests for the training script's overrides reaching the code that consumes them.

Each override is asserted where the framework reads it, never where the script writes it: the encoder type a depth
model hands its encoder factory, the device the runner's networks and storage live on, the config the runner gives
its logger, and the actions the wrapped environment is stepped with. A write to a key nothing reads passes any test
that checks the write. The encoder a depth model builds is checked the same way: a request for DeFM that cannot be
met stops the build rather than getting the CNN, and the manifest's record of each network's encoder is read from the
built networks. ``main()`` itself needs Kit, so its wiring of these helpers is checked from its source.

The configs come through the script's own pipeline, Kit-free: ``load_cfg_from_registry`` ->
``handle_deprecated_rsl_rl_cfg`` -> ``to_dict``. The consumers are the real ones: RSL-RL's ``OnPolicyRunner``, which
builds the actor and the critic from that dict on the device it is given, and Isaac Lab's ``RslRlVecEnvWrapper``.
The stand-ins are the environments and the DeFM backbone, which fetches its weights over the network; the factory
stand-in records every request and builds the real CNN encoder for ``"cnn"``.
"""

from __future__ import annotations

import ast
import builtins
import copy
import importlib.metadata
import inspect
import itertools
from types import SimpleNamespace

import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError
from tensordict import TensorDict
from torch import nn

import strafer_lab.tasks.navigation  # noqa: F401  (registers the gym IDs)
import train_strafer_navigation as train_script
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from rsl_rl.runners import OnPolicyRunner
from strafer_lab.tasks.navigation.agents import depth_encoders, depth_rnn_model
from strafer_lab.tasks.navigation.agents.depth_encoders import (
    DepthEncoder,
    DepthEncoderUnavailableError,
    create_depth_encoder,
)
from strafer_lab.tools.train_manifest import built_depth_encoders

DEPTH_ENV = "Isaac-Strafer-Nav-RLDepth-Real-v0"
NOCAM_ENV = "Isaac-Strafer-Nav-RLNoCam-v0"

_NUM_ENVS = 2
_NUM_ACTIONS = 3
_ACTOR_SCALARS = 19
_CRITIC_SCALARS = 25


def _agent_cfg(env_id: str):
    # The registry hands out the module-level runner config itself, and handle_deprecated_rsl_rl_cfg migrates it
    # in place: every test takes its own copy, so none sees another's edits.
    return copy.deepcopy(load_cfg_from_registry(env_id, "rsl_rl_cfg_entry_point"))


def _runner_dict(agent_cfg) -> dict:
    """The script's path from the agent config to the dict the runner is built from."""
    return handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib")).to_dict()


class _VecEnv:
    """What ``OnPolicyRunner`` reads from an environment while it builds the algorithm."""

    def __init__(self, obs: TensorDict) -> None:
        self.num_envs = obs.batch_size[0]
        self.num_actions = _NUM_ACTIONS
        self.device = "cpu"
        self.cfg = {}
        self._obs = obs

    def get_observations(self) -> TensorDict:
        return self._obs


def _depth_env() -> _VecEnv:
    depth = depth_rnn_model._DEFAULT_DEPTH_OBS_DIM
    return _VecEnv(
        TensorDict(
            {
                "policy": torch.rand(_NUM_ENVS, _ACTOR_SCALARS + depth),
                "critic": torch.rand(_NUM_ENVS, _CRITIC_SCALARS + depth),
            },
            batch_size=[_NUM_ENVS],
        )
    )


def _proprioceptive_env() -> _VecEnv:
    return _VecEnv(
        TensorDict(
            {"policy": torch.rand(_NUM_ENVS, _ACTOR_SCALARS), "critic": torch.rand(_NUM_ENVS, _CRITIC_SCALARS)},
            batch_size=[_NUM_ENVS],
        )
    )


class _StandInDeFM(nn.Module):
    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(1, output_dim)


@pytest.fixture
def requested_encoders(monkeypatch) -> list[str]:
    """The encoder type each depth model hands its factory, in build order (the actor, then the critic)."""
    requested: list[str] = []
    real = depth_rnn_model.create_depth_encoder

    def create(encoder_type, output_dim, defm_model_name):
        requested.append(encoder_type)
        if encoder_type == "defm":
            return _StandInDeFM(output_dim)
        return real(encoder_type, output_dim, defm_model_name)

    monkeypatch.setattr(depth_rnn_model, "create_depth_encoder", create)
    return requested


# -- --depth_encoder ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("encoder_type", ["cnn", "defm"])
def test_depth_encoder_builds_in_the_actor_and_the_critic(requested_encoders, encoder_type):
    agent_dict = _runner_dict(_agent_cfg(DEPTH_ENV))
    train_script.select_depth_encoder(agent_dict, encoder_type)

    runner = OnPolicyRunner(_depth_env(), agent_dict, log_dir=None, device="cpu")

    assert requested_encoders == [encoder_type, encoder_type]
    if encoder_type == "cnn":
        assert isinstance(runner.alg.actor.depth_encoder, DepthEncoder)
        assert isinstance(runner.alg.critic.depth_encoder, DepthEncoder)


def test_the_shipped_depth_config_builds_defm(requested_encoders):
    """Without the flag both networks build the config's encoder, so the ``cnn`` case above is a change."""
    OnPolicyRunner(_depth_env(), _runner_dict(_agent_cfg(DEPTH_ENV)), log_dir=None, device="cpu")

    assert requested_encoders == ["defm", "defm"]


def test_the_shipped_depth_config_teaches_the_distances_around_the_robot(requested_encoders):
    """With a weight, and the head at the networks' learning rate."""
    alg = OnPolicyRunner(_depth_env(), _runner_dict(_agent_cfg(DEPTH_ENV)), log_dir=None, device="cpu").alg
    assert alg.symmetry["distances"].weight > 0
    assert len(alg.optimizer.param_groups) == 2 and len({group["lr"] for group in alg.optimizer.param_groups}) == 1


def test_depth_encoder_is_refused_by_a_config_without_a_depth_model():
    agent_dict = _runner_dict(_agent_cfg(NOCAM_ENV))
    before = copy.deepcopy(agent_dict)

    with pytest.raises(ValueError, match="actor and critic model config has no depth_encoder_type"):
        train_script.select_depth_encoder(agent_dict, "cnn")

    assert agent_dict == before
    # Unchanged, the config still builds; given the key, its MLP models would refuse it at construction.
    OnPolicyRunner(_proprioceptive_env(), agent_dict, log_dir=None, device="cpu")


def test_depth_encoder_writes_nothing_unless_both_models_take_it():
    agent_dict = _runner_dict(_agent_cfg(DEPTH_ENV))
    del agent_dict["critic"]["depth_encoder_type"]
    before = copy.deepcopy(agent_dict)

    with pytest.raises(ValueError, match="the critic model config has no depth_encoder_type"):
        train_script.select_depth_encoder(agent_dict, "cnn")

    assert agent_dict == before


# -- A DeFM that cannot be built ---------------------------------------------------------------------------------

# One stand-in failure per cause: the package missing, the weights neither cached nor downloadable, a model name the
# pinned code does not define.
_DEFM_LOAD_FAILURES = {
    "package-missing": lambda: ModuleNotFoundError("No module named 'defm'"),
    "weights-unreachable": lambda: LocalEntryNotFoundError("defm_efficientnet_b0.pth is not in the local cache"),
    "model-name-unknown": lambda: RuntimeError("Cannot find callable defm_efficientnet_b9 in hubconf"),
}


@pytest.fixture(params=sorted(_DEFM_LOAD_FAILURES))
def unloadable_defm(request, monkeypatch) -> SimpleNamespace:
    """DeFM's backbone fails to load with one of the causes above. ``built`` records each CNN constructed."""
    cause = _DEFM_LOAD_FAILURES[request.param]()

    def no_backbone(model_name):
        raise cause

    monkeypatch.setattr(depth_encoders, "_load_defm_backbone", no_backbone)
    built: list[nn.Module] = []
    real_init = DepthEncoder.__init__

    def recording_init(self, *args, **kwargs):
        built.append(self)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(DepthEncoder, "__init__", recording_init)
    return SimpleNamespace(cause=cause, built=built)


def test_a_defm_that_cannot_be_built_raises_with_its_cause_and_the_cnn_request(unloadable_defm):
    with pytest.raises(DepthEncoderUnavailableError) as raised:
        create_depth_encoder("defm", 8, "efficientnet_b0")

    message = str(raised.value)
    assert f"{type(unloadable_defm.cause).__name__}: {unloadable_defm.cause}" in message
    assert "depth_encoder_type: cnn" in message and "--depth_encoder cnn to train_strafer_navigation.py" in message
    assert raised.value.__cause__ is unloadable_defm.cause
    assert unloadable_defm.built == []


def test_a_defm_that_cannot_be_built_stops_the_runner_build(unloadable_defm):
    """The shipped depth config asks for DeFM in both networks: the build stops at the first, with no CNN built."""
    with pytest.raises(DepthEncoderUnavailableError, match="--depth_encoder cnn"):
        OnPolicyRunner(_depth_env(), _runner_dict(_agent_cfg(DEPTH_ENV)), log_dir=None, device="cpu")

    assert unloadable_defm.built == []


def test_cnn_builds_the_cnn_without_defm_and_an_unknown_type_is_refused(unloadable_defm):
    """The route the refusal names works with DeFM unloadable, and the recorder above sees the CNN it builds."""
    encoder = create_depth_encoder("cnn", 8, "efficientnet_b0")

    assert type(encoder) is DepthEncoder and unloadable_defm.built == [encoder]
    with pytest.raises(ValueError, match="Unknown depth_encoder_type"):
        create_depth_encoder("resnet", 8, "efficientnet_b0")


@pytest.mark.parametrize(("encoder_type", "built"), [("cnn", "DepthEncoder"), ("defm", "_StandInDeFM")])
def test_the_manifest_records_the_encoder_each_network_built(requested_encoders, encoder_type, built):
    """Read from the built networks: the DeFM case's class is the stand-in the factory returned, not the request."""
    agent_dict = _runner_dict(_agent_cfg(DEPTH_ENV))
    train_script.select_depth_encoder(agent_dict, encoder_type)
    runner = OnPolicyRunner(_depth_env(), agent_dict, log_dir=None, device="cpu")

    entry = {"requested": encoder_type, "built": built}
    assert built_depth_encoders(runner.alg.actor, runner.alg.critic) == {"actor": entry, "critic": entry}


def test_the_manifest_records_each_network_from_itself(requested_encoders):
    """The two networks' configs name their encoders separately, so each entry is read from its own network."""
    agent_dict = _runner_dict(_agent_cfg(DEPTH_ENV))
    agent_dict["actor"]["depth_encoder_type"] = "cnn"
    runner = OnPolicyRunner(_depth_env(), agent_dict, log_dir=None, device="cpu")

    assert built_depth_encoders(runner.alg.actor, runner.alg.critic) == {
        "actor": {"requested": "cnn", "built": "DepthEncoder"},
        "critic": {"requested": "defm", "built": "_StandInDeFM"},
    }


def test_the_manifest_records_no_encoder_where_none_was_built(requested_encoders):
    """A depth model given no depth pixels builds no encoder; a model without a depth stage has none to record."""
    depth_config, no_camera = (
        OnPolicyRunner(_proprioceptive_env(), _runner_dict(_agent_cfg(env_id)), log_dir=None, device="cpu")
        for env_id in (DEPTH_ENV, NOCAM_ENV)
    )

    entry = {"requested": "defm", "built": None}
    assert built_depth_encoders(depth_config.alg.actor, depth_config.alg.critic) == {"actor": entry, "critic": entry}
    assert built_depth_encoders(no_camera.alg.actor, no_camera.alg.critic) == {"actor": None, "critic": None}
    assert requested_encoders == []


# -- --device ----------------------------------------------------------------------------------------------------


def test_the_runner_builds_on_the_environments_device(requested_encoders):
    """``--device cpu`` reaches the networks and the rollout storage, not only the environment.

    The agent config's class default is ``cuda:0``: unmatched, the runner builds on the GPU (or fails without one)
    while the environment steps on the CPU.
    """
    env_cfg = parse_env_cfg(DEPTH_ENV, device="cpu", num_envs=_NUM_ENVS)
    agent_cfg = _agent_cfg(DEPTH_ENV)
    assert agent_cfg.device != env_cfg.sim.device

    train_script.match_agent_to_env(agent_cfg, env_cfg)
    runner = OnPolicyRunner(_depth_env(), _runner_dict(agent_cfg), log_dir=None, device=agent_cfg.device)

    networks = itertools.chain(runner.alg.actor.parameters(), runner.alg.critic.parameters())
    assert {parameter.device for parameter in networks} == {torch.device("cpu")}
    assert runner.alg.storage.device == "cpu"


# -- --seed ------------------------------------------------------------------------------------------------------


def test_the_logged_config_carries_the_runs_seed(requested_encoders):
    """RSL-RL reads no seed; the one consumer is the config the logger uploads under wandb or neptune.

    The run's determinism comes from ``env_cfg.seed``, which the environment applies in its constructor.
    """
    env_cfg = parse_env_cfg(DEPTH_ENV, device="cpu", num_envs=_NUM_ENVS)
    env_cfg.seed = 1234
    agent_cfg = _agent_cfg(DEPTH_ENV)
    assert agent_cfg.seed != env_cfg.seed

    train_script.match_agent_to_env(agent_cfg, env_cfg)
    runner = OnPolicyRunner(_depth_env(), _runner_dict(agent_cfg), log_dir=None, device="cpu")

    # Logger.init_logging_writer passes this dict to a LogWriter's store_config.
    assert runner.logger.cfg["seed"] == 1234


# -- clip_actions ------------------------------------------------------------------------------------------------


class _RLEnv(ManagerBasedRLEnv):
    """Passes the wrapper's type check without a simulation, and records the actions it is stepped with."""

    num_envs = _NUM_ENVS
    device = "cpu"
    max_episode_length = 100

    def __init__(self) -> None:
        self.cfg = SimpleNamespace(is_finite_horizon=False)
        self.action_manager = SimpleNamespace(total_action_dim=_NUM_ACTIONS)
        self.stepped: list[torch.Tensor] = []

    def reset(self, *args, **kwargs):
        return {"policy": torch.zeros(_NUM_ENVS, _ACTOR_SCALARS)}, {}

    def step(self, action):
        self.stepped.append(action.clone())
        done = torch.zeros(_NUM_ENVS, dtype=torch.bool)
        return {"policy": torch.zeros(_NUM_ENVS, _ACTOR_SCALARS)}, torch.zeros(_NUM_ENVS), done, done, {}

    def close(self):
        pass

    def __del__(self):
        pass


_WIDE_ACTIONS = torch.tensor([[2.0, -2.0, 0.25]] * _NUM_ENVS)


def test_clip_actions_clamps_the_actions_the_environment_steps_with():
    agent_cfg = _agent_cfg(DEPTH_ENV)
    agent_cfg.clip_actions = 0.5
    env = _RLEnv()

    wrapped = train_script.wrap_for_rsl_rl(env, agent_cfg)
    wrapped.step(_WIDE_ACTIONS)

    torch.testing.assert_close(env.stepped[-1], _WIDE_ACTIONS.clamp(-0.5, 0.5))
    assert float(env.single_action_space.high.max()) == 0.5


@pytest.mark.parametrize("env_id", [DEPTH_ENV, NOCAM_ENV])
def test_the_shipped_configs_clip_nothing(env_id):
    agent_cfg = _agent_cfg(env_id)
    assert agent_cfg.clip_actions is None
    env = _RLEnv()

    train_script.wrap_for_rsl_rl(env, agent_cfg).step(_WIDE_ACTIONS)

    torch.testing.assert_close(env.stepped[-1], _WIDE_ACTIONS)


# -- main()'s wiring ---------------------------------------------------------------------------------------------


def _main() -> ast.FunctionDef:
    return ast.parse(inspect.getsource(train_script.main)).body[0]


def _calls(func: str) -> list[ast.Call]:
    """The calls in ``main()`` to ``func``, named as written there (``"gym.make"``), in line order."""
    calls = [node for node in ast.walk(_main()) if isinstance(node, ast.Call) and ast.unparse(node.func) == func]
    assert calls, f"main() calls no {func}"
    return sorted(calls, key=lambda node: node.lineno)


def _assignments(target: str) -> list[ast.Assign]:
    """The assignments in ``main()`` to ``target``, in line order."""
    assigned = [
        node
        for node in ast.walk(_main())
        if isinstance(node, ast.Assign) and any(ast.unparse(each) == target for each in node.targets)
    ]
    assert assigned, f"main() never assigns {target}"
    return sorted(assigned, key=lambda node: node.lineno)


def _arguments(call: ast.Call) -> list[str]:
    return [ast.unparse(argument) for argument in call.args]


def test_main_takes_the_device_and_seed_before_the_runner_dict_and_the_environment():
    (match,) = _calls("match_agent_to_env")
    assert _arguments(match) == ["agent_cfg", "env_cfg"]
    (select,) = _calls("select_depth_encoder")
    assert _arguments(select)[0] == "agent_dict"
    steps = {
        "env_cfg.seed = ...": _assignments("env_cfg.seed")[0].lineno,
        "match_agent_to_env": match.lineno,
        "handle_deprecated_rsl_rl_cfg": _calls("handle_deprecated_rsl_rl_cfg")[0].lineno,
        "agent_dict = ...": _assignments("agent_dict")[0].lineno,
        "select_depth_encoder": select.lineno,
        "gym.make": _calls("gym.make")[0].lineno,
    }

    assert list(steps.values()) == sorted(steps.values()), steps


def test_main_builds_the_runner_from_the_overridden_dict_on_the_agent_device():
    assert [ast.unparse(node.value) for node in _assignments("agent_dict")] == ["agent_cfg.to_dict()"]
    (runner,) = _calls("OnPolicyRunner")
    assert _arguments(runner)[1] == "agent_dict"
    assert {keyword.arg: ast.unparse(keyword.value) for keyword in runner.keywords}["device"] == "agent_cfg.device"


def test_main_wraps_the_environment_through_wrap_for_rsl_rl():
    (wrap,) = _calls("wrap_for_rsl_rl")
    assert _arguments(wrap)[1] == "agent_cfg"
    names = {node.id for node in ast.walk(_main()) if isinstance(node, ast.Name)}
    assert "RslRlVecEnvWrapper" not in names


def _calls_in(statement: ast.stmt, func: str) -> list[ast.Call]:
    return [node for node in ast.walk(statement) if isinstance(node, ast.Call) and ast.unparse(node.func) == func]


@pytest.mark.parametrize(
    ("guarded", "refusal"),
    [("select_depth_encoder", "ValueError"), ("OnPolicyRunner", "DepthEncoderUnavailableError")],
)
def test_main_ends_a_refused_depth_encoder_with_a_failing_status(guarded, refusal):
    """Kit's fast shutdown exits 0 unless ``close`` is given a status, and with one it exits inside ``close``.

    So the handler must hand ``close`` a non-zero status, and print the refusal to stderr before it: for a
    ``--depth_encoder`` the config cannot take, and for a DeFM the runner cannot build.
    """
    handlers = [
        handler
        for node in ast.walk(_main())
        if isinstance(node, ast.Try) and any(_calls_in(statement, guarded) for statement in node.body)
        for handler in node.handlers
    ]
    assert [ast.unparse(handler.type) for handler in handlers] == [refusal]
    if refusal not in dir(builtins):
        imported = {
            alias.name for node in ast.walk(_main()) if isinstance(node, ast.ImportFrom) for alias in node.names
        }
        assert refusal in imported, f"main() catches {refusal} without importing it"
    body = handlers[0].body
    assert isinstance(body[-1], ast.Raise) and body[-1].exc is None, "the handler must re-raise the refusal"
    closing = [index for index, statement in enumerate(body) if _calls_in(statement, "simulation_app.close")]
    printing = [
        index
        for index, statement in enumerate(body)
        for call in _calls_in(statement, "print")
        if any(keyword.arg == "file" and ast.unparse(keyword.value) == "sys.stderr" for keyword in call.keywords)
    ]
    assert closing and printing and min(printing) < min(closing), (printing, closing)
    for close in _calls_in(body[min(closing)], "simulation_app.close"):
        (status,) = [keyword.value for keyword in close.keywords if keyword.arg == "exit_code"]
        assert isinstance(status, ast.Constant) and status.value != 0, ast.unparse(status)
    if guarded == "OnPolicyRunner":
        # The refusal's own traceback, cause chained, goes out before the close: a non-zero close never returns to
        # the raise. It carries the message, so no print in the handler names the refusal.
        caught = handlers[0].name
        tracebacks = [
            index
            for index, statement in enumerate(body)
            for call in _calls_in(statement, "traceback.print_exception")
            if _arguments(call) == [caught]
            and {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords} == {"file": "sys.stderr"}
        ]
        assert tracebacks and min(tracebacks) < min(closing), (tracebacks, closing)
        repeats = [
            ast.unparse(call) for statement in body for call in _calls_in(statement, "print")
            if caught in {node.id for node in ast.walk(call) if isinstance(node, ast.Name)}
        ]
        assert repeats == [], repeats


def test_main_rewrites_the_manifest_with_the_built_encoders_before_training():
    """The first write precedes the networks; the second, after the runner is built, carries their encoders."""
    (record,) = _assignments("manifest['depth_encoders']")
    assert ast.unparse(record.value) == "built_depth_encoders(runner.alg.actor, runner.alg.critic)"
    writes = _calls("write_train_manifest")
    assert [_arguments(write) for write in writes] == [["log_dir", "manifest"], ["log_dir", "manifest"]]
    (runner,) = _calls("OnPolicyRunner")
    (learn,) = _calls("runner.learn")

    assert writes[0].lineno < runner.lineno < record.lineno < writes[1].lineno < learn.lineno
    # Both run on every path to training: statements of main()'s own body, as the call to runner.learn is.
    top_level = {statement.lineno for statement in _main().body}
    assert {record.lineno, writes[1].lineno, learn.lineno} <= top_level
