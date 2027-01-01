"""Unit tests for the training script's overrides reaching the code that consumes them.

Each override is asserted where the framework reads it, never where the script writes it: the device the runner's
networks and storage live on, the config the runner gives its logger, and the actions the wrapped environment is
stepped with. A write to a key nothing reads passes any test that checks the write. ``main()`` itself needs Kit, so its
wiring of these helpers is checked from its source.

The configs come through the script's own pipeline, Kit-free: ``load_cfg_from_registry`` ->
``handle_deprecated_rsl_rl_cfg`` -> ``to_dict``. The consumers are the real ones: RSL-RL's ``OnPolicyRunner``, which
builds the actor and the critic from that dict on the device it is given, and Isaac Lab's ``RslRlVecEnvWrapper``.
The stand-ins are the environments and the DeFM encoder, whose backbone fetches its weights over the network.
"""

from __future__ import annotations

import ast
import copy
import importlib.metadata
import inspect
import itertools
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from torch import nn

import strafer_lab.tasks.navigation  # noqa: F401  (registers the gym IDs)
import train_strafer_navigation as train_script
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from rsl_rl.runners import OnPolicyRunner
from strafer_lab.tasks.navigation.agents import depth_rnn_model
from strafer_lab.tasks.navigation.agents.store_policy import StorePolicy

DEPTH_ENV = "Isaac-Strafer-Nav-RLDepth-Real-v0"
NOCAM_ENV = "Isaac-Strafer-Nav-RLNoCam-v0"
NOCAM_GRU_ENV = "Isaac-Strafer-Nav-RLNoCam-Subgoal-Robust-GRU-v0"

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


class _StandInDeFM(nn.Module):
    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(1, output_dim)


@pytest.fixture
def stand_in_defm(monkeypatch):
    monkeypatch.setattr(depth_rnn_model, "DeFMDepthEncoder", _StandInDeFM)


# -- The shipped configs -------------------------------------------------------------------------------------------


def test_the_shipped_depth_config_gives_both_networks_the_encoder(stand_in_defm):
    alg = OnPolicyRunner(_depth_env(), _runner_dict(_agent_cfg(DEPTH_ENV)), log_dir=None, device="cpu").alg
    for network in (alg.actor, alg.critic):
        assert isinstance(network, depth_rnn_model.StraferDepthRNNModel)
        assert network.depth_encoder.projection.out_features == 128


def test_the_shipped_depth_config_teaches_the_recurrent_unit_and_a_held_memory(stand_in_defm):
    """Each with a weight, and both heads and the memory at the networks' learning rate."""
    alg = OnPolicyRunner(_depth_env(), _runner_dict(_agent_cfg(DEPTH_ENV)), log_dir=None, device="cpu").alg
    assert isinstance(alg.actor, StorePolicy) and not alg.actor.mlp[0].door.weight.requires_grad
    assert alg.symmetry["distances"].weight > 0 and alg.symmetry["store"].weight > 0
    assert len(alg.optimizer.param_groups) == 4 and len({group["lr"] for group in alg.optimizer.param_groups}) == 1


@pytest.mark.parametrize("env_id", [NOCAM_ENV, NOCAM_GRU_ENV])
def test_the_shipped_configs_without_a_camera_build(env_id):
    obs = {"policy": torch.rand(_NUM_ENVS, _ACTOR_SCALARS), "critic": torch.rand(_NUM_ENVS, _CRITIC_SCALARS)}
    env = _VecEnv(TensorDict(obs, batch_size=[_NUM_ENVS]))
    OnPolicyRunner(env, _runner_dict(_agent_cfg(env_id)), log_dir=None, device="cpu")


# -- --device ----------------------------------------------------------------------------------------------------


def test_the_runner_builds_on_the_environments_device(stand_in_defm):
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


def test_the_logged_config_carries_the_runs_seed(stand_in_defm):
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


# -- --release_store ---------------------------------------------------------------------------------------------


def test_the_runner_releases_the_memory(stand_in_defm):
    agent_cfg = _agent_cfg(DEPTH_ENV)
    agent_cfg.algorithm.store_released = True
    alg = OnPolicyRunner(_depth_env(), _runner_dict(agent_cfg), log_dir=None, device="cpu").alg
    assert alg.actor.mlp[0].door.weight.requires_grad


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


def test_main_refuses_an_option_it_does_not_have(monkeypatch, capsys):
    """Before the simulator starts. Passed over, the run would train something else than it was asked for."""

    class NoSimulator:
        add_app_launcher_args = staticmethod(lambda parser: None)

        def __init__(self, args):
            pytest.fail("the simulator was started")

    monkeypatch.setattr("isaaclab.app.AppLauncher", NoSimulator)
    monkeypatch.setattr("sys.argv", ["train_strafer_navigation.py", "--depth_encoder", "cnn"])
    with pytest.raises(SystemExit) as stop:
        train_script.main()
    assert stop.value.code == 2 and "--depth_encoder cnn" in capsys.readouterr().err


def test_main_takes_the_device_and_seed_before_the_runner_dict_and_the_environment():
    (match,) = _calls("match_agent_to_env")
    assert _arguments(match) == ["agent_cfg", "env_cfg"]
    steps = {
        "env_cfg.seed = ...": _assignments("env_cfg.seed")[0].lineno,
        "match_agent_to_env": match.lineno,
        "handle_deprecated_rsl_rl_cfg": _calls("handle_deprecated_rsl_rl_cfg")[0].lineno,
        "agent_dict = ...": _assignments("agent_dict")[0].lineno,
        "gym.make": _calls("gym.make")[0].lineno,
    }

    assert list(steps.values()) == sorted(steps.values()), steps


def test_main_releases_the_memory_on_its_option_alone():
    (release,) = [node for node in ast.walk(_main()) if isinstance(node, ast.If)
                  and ast.unparse(node.body) == "agent_cfg.algorithm.store_released = True"]
    assert ast.unparse(release.test) == "args.release_store"
    assert release.lineno < _calls("handle_deprecated_rsl_rl_cfg")[0].lineno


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


def test_main_ends_a_runner_that_cannot_be_built_with_a_failing_status():
    """Kit's fast shutdown exits 0 unless ``close`` is given a status, and with one it exits inside ``close``: for a
    frozen encoder that cannot be loaded, the traceback goes out first, then the status."""
    (handler,) = [
        handler
        for node in ast.walk(_main())
        if isinstance(node, ast.Try) and any(_calls_in(statement, "OnPolicyRunner") for statement in node.body)
        for handler in node.handlers
    ]
    assert ast.unparse(handler.type) == "Exception"
    assert [ast.unparse(statement) for statement in handler.body] == [
        "traceback.print_exc()", "simulation_app.close(exit_code=2)", "raise"
    ]
