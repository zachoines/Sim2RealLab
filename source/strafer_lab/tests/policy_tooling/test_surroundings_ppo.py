# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with the loss that teaches the recurrent unit the distances around the robot: what its gradient reaches, that it
compares what belongs together, what it logs, which checkpoints it loads, and that nothing of it is in an export.

Without its weight it has to be rsl_rl's own PPO bit for bit. Small networks, random observations and a stand-in for the
frozen encoder. No Kit, no GPU needed."""

import copy
import math

import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage

import export_policy
from strafer_lab.tasks.navigation.agents.surroundings_ppo import SurroundingsLoss, SurroundingsPPO
from strafer_lab.tasks.navigation.mdp.surroundings import N_SECTORS

from ..navigation.test_depth_rnn_valid_steps import _model, _obs, stand_in_defm  # noqa: F401

STEPS, ENVS = 48, 4
RESETS = {1: (3,), 2: (1, 30), 3: (0, 2, 47)}  # by robot


@pytest.fixture(autouse=True)
def _encoder(stand_in_defm):  # noqa: F811
    pass


@pytest.fixture
def steps():
    """Two windows of observations. The camera has shown a direction now, or up to 90 steps ago, or never."""
    generator, steps = torch.Generator().manual_seed(0), []
    for _ in range(2 * STEPS + 1):
        obs = _obs(generator)
        distance = (7.0 * torch.rand(ENVS, N_SECTORS, generator=generator)).clamp(0.1, 6.0)
        since = torch.randint(-20, 90, (ENVS, N_SECTORS), generator=generator).clamp(min=-1)
        obs["surroundings"] = torch.cat([distance, since], -1)
        steps.append(obs)
    return steps


def _algorithm(steps, weight=None):
    """rsl_rl's own PPO without a ``weight``. The networks are the same for every call."""
    torch.manual_seed(0)
    actor, critic = _model(steps[0], "actor"), _model(steps[0], "critic")
    # It starts at zero, and no gradient of the policy's would reach the recurrent unit.
    torch.nn.init.normal_(actor.mlp[-2].weight, std=0.3)
    storage = RolloutStorage("rl", ENVS, STEPS, steps[0], [3], "cpu")
    cls, more = (PPO, {}) if weight is None else (SurroundingsPPO, {"distances_weight": weight})
    return cls(actor, critic, storage, num_learning_epochs=2, num_mini_batches=2, learning_rate=3e-4, schedule="fixed",
               max_grad_norm=0.5, **more)


def _collect(alg, steps):
    """One window through rsl_rl's own ``act`` and ``process_env_step``; ``steps`` holds one observation more."""
    torch.manual_seed(1)
    alg.train_mode()
    with torch.inference_mode():
        for t in range(STEPS):
            alg.act(steps[t])
            dones = torch.tensor([float(t in RESETS.get(env, ())) for env in range(ENVS)])
            alg.process_env_step(steps[t + 1], torch.randn(ENVS), dones, {})
        alg.compute_returns(steps[STEPS])


def _networks(alg):
    parts = {"actor": alg.actor, "critic": alg.critic}
    return {f"{part}.{name}": value.clone() for part, net in parts.items() for name, value in net.state_dict().items()}


def _differ(one, other):
    assert one.keys() == other.keys()
    return {name for name in one if not torch.equal(one[name], other[name])}


def test_only_training_needs_the_group(steps):
    alg = _algorithm([steps[0].exclude("surroundings")], 0.1)
    alg.eval_mode()
    with pytest.raises(ValueError, match="'surroundings'.* does not have.*RLDepth"):
        alg.train_mode()
    alg = _algorithm(steps, 0.1)
    alg.eval_mode()
    alg.train_mode()
    assert alg.actor.training and alg.critic.training


@pytest.mark.parametrize("weight", [0.0, 0.1])
def test_without_its_weight_an_update_is_ppos_own(steps, weight):
    """And with it the critic's still is, and the actor's is not."""
    plain, taught = _algorithm(steps), _algorithm(steps, weight)
    for alg in (plain, taught):
        _collect(alg, steps)
        alg.update()
    moved = _differ(_networks(plain), _networks(taught))
    assert not any(name.startswith("critic.") for name in moved)
    assert bool(moved) == bool(weight)


def test_the_loss_teaches_the_recurrent_unit_and_what_feeds_it(steps):
    alg = _algorithm(steps, 0.1)
    _collect(alg, steps)
    batch = next(alg.storage.recurrent_mini_batch_generator(1, 1))
    alg.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
    alg.symmetry["distances"](alg.actor, batch).backward()
    reached = {name for name, p in alg.actor.named_parameters() if p.grad is not None and p.grad.any()}
    assert reached == {name for name, p in alg.actor.named_parameters()
                       if p.requires_grad and name.startswith(("rnn.", "depth_encoder.projection."))}


def test_the_head_hears_the_state_and_the_truth_of_one_robot_and_step(steps):
    """Over a window with resets: the unit's output is the state that the rollout went on with, and the truth is the
    group's of that step."""
    alg = _algorithm(steps, 0.1)
    alg.actor.obs_normalization = False  # else each step of a rollout sees another normalizer, and the update the last
    _collect(alg, steps)
    states = alg.storage.saved_hidden_state_a[0][1:, 0].clone()  # what each step but the last left behind
    ends = alg.storage.dones[:-1, :, 0].bool()
    compared, loss = [], alg.symmetry["distances"]

    def compare(heard, truth, steps):
        robots = slice(ENVS // 2) if not compared else slice(ENVS // 2, ENVS)
        assert steps == STEPS and torch.equal(truth, alg.storage.observations["surroundings"][:, robots])
        lasting = ~ends[:, robots]  # a reset clears the state that the step has left
        torch.testing.assert_close(heard[:-1][lasting], states[:, robots][lasting])
        compared.append(lasting.sum())
        return SurroundingsLoss.error(loss, heard, truth, steps)

    loss.error = compare
    alg.num_learning_epochs = 1
    for group in alg.optimizer.param_groups:
        group["lr"] = 0.0
    alg.update()
    assert sum(compared) == (STEPS - 1) * ENVS - 5


def _says(distance):
    """The loss with a head that hears nothing and tells each direction one distance (m)."""
    loss = SurroundingsLoss(4, [], 0.1)
    torch.nn.init.zeros_(loss.head[-1].weight)
    loss.head[-1].bias.data = torch.as_tensor(distance).expand(N_SECTORS).log()
    return loss


def test_an_error_counts_by_its_share_of_the_distance():
    """10 cm at 0.5 m cost as much as 50 cm at 2.5 m, and half as far as much as twice as far."""
    now = torch.zeros(3, 2, N_SECTORS)
    for told, distance, factor in ((0.6, 0.5, 1.2), (3.0, 2.5, 1.2), (1.0, 2.0, 2.0), (2.0, 1.0, 2.0), (1.0, 1.0, 1.0)):
        error = _says(told).error(torch.randn(3, 2, 4), torch.cat([torch.full_like(now, distance), now], -1), 3)
        assert error.item() == pytest.approx(math.log(factor) ** 2, rel=1e-5)


def test_the_error_is_what_the_group_says():
    """A direction with nothing in reach does not count, nor does a surface never shown. The log has the counted ones by
    age, as a share of the distance and against the mean."""
    distance, since = torch.full((3, 2, N_SECTORS), 6.0), torch.zeros(3, 2, N_SECTORS)
    distance[..., 0], distance[..., 1] = torch.tensor([[1.0], [1.5], [2.0]]), 1.5
    distance[..., 2], distance[..., 3] = torch.tensor([[4.0], [4.0], [2.0]]), 0.5
    since[..., 1], since[..., 2] = -1.0, 3.0
    # The first is told at 1.65 m in every step, the third where it stands in the last one, and the fourth exactly.
    told = torch.full((N_SECTORS,), 0.3)
    told[:4] = torch.tensor([1.65, 0.3, 2.0, 0.5])
    loss, heard, truth = _says(told), torch.randn(3, 2, 4), torch.cat([distance, since], -1)
    now = sum(math.log(1.65 / true) ** 2 for true in (1.0, 1.5, 2.0)) / 3
    older = 2 * math.log(2.0) ** 2 / 3
    assert loss.error(heard, truth, 3).item() == pytest.approx((now + older) / 3, rel=1e-5)
    loss.batches = 1
    loss.take_log("whole")
    for part in (slice(1), slice(1, 3)):  # the same in two mini-batches
        loss.error(heard[part], truth[part], 3)
    loss.batches = 2
    log = loss.take_log("told")
    # Two directions are shown now, and one of them is told exactly. Each has a mean of its own.
    spread = sum(math.log(true / 3.0 ** (1 / 3)) ** 2 for true in (1.0, 1.5, 2.0)) / 3
    assert log["told_now_relative_error"] == pytest.approx(math.exp(math.sqrt(now / 2)) - 1, rel=1e-4)
    assert log["told_now_skill"] == pytest.approx(1 - now / spread, rel=1e-4)
    assert log["told_older_relative_error"] == pytest.approx(math.exp(math.sqrt(older)) - 1, rel=1e-4)
    assert log["told_older_skill"] == pytest.approx(1 - older / (2 * math.log(2.0) ** 2 / 9), rel=1e-4)
    assert not any("in_update" in name for name in log)  # no step had one
    assert not any(sums.any() for sums in loss.buffers())


@pytest.mark.parametrize("size", [0.3, 1.6])
def test_rooms_of_another_size_teach_the_unit_as_much(size):
    """Where the head is off by the same shares, whatever these are."""
    torch.manual_seed(0)
    loss, heard = SurroundingsLoss(4, [], 0.1), torch.randn(3, 2, 4, requires_grad=True)
    distance, since = 0.5 + 3.0 * torch.rand(3, 2, N_SECTORS), torch.zeros(3, 2, N_SECTORS)
    pull, = torch.autograd.grad(loss.error(heard, torch.cat([distance, since], -1), 3), heard)
    loss.head[-1].bias.data += math.log(size)
    there, = torch.autograd.grad(loss.error(heard, torch.cat([size * distance, since], -1), 3), heard)
    assert pull.any()
    torch.testing.assert_close(there, pull, rtol=1e-4, atol=1e-6)


def test_with_nothing_to_tell_the_loss_is_zero():
    """Every surface is out of reach or was never shown."""
    loss, heard = SurroundingsLoss(4, [], 0.1), torch.randn(3, 2, 4, requires_grad=True)
    distance, since = torch.full((3, 2, N_SECTORS), 6.0), torch.zeros(3, 2, N_SECTORS)
    distance[0], since[0] = 1.0, -1.0
    error = loss.error(heard, torch.cat([distance, since], -1), 3)
    error.backward()
    assert error.item() == 0.0
    assert not any(value.grad.any() for value in (heard, *loss.head.parameters()))  # a NaN would count as one


def test_each_update_logs_its_loss_and_both_gradients_on_the_unit(steps, monkeypatch):
    """The gradients are an update's first, from before PPO's limit: the policy's is what rsl_rl's own PPO has there,
    and the loss's what comes on top. Only the second update learns: each begins with the same networks in every run."""
    clip, error, seen, losses = torch.nn.utils.clip_grad_norm_, SurroundingsLoss.error, [], []

    def clipped(parameters, limit):
        seen.append(torch.cat([p.grad.flatten() for p in unit]))
        whole = clip(parameters, limit)
        assert len(seen) > 1 or whole > limit
        return whole

    def told(*args):
        losses.append(error(*args))
        return losses[-1]

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clipped)
    monkeypatch.setattr(SurroundingsLoss, "error", told)
    runs = {weight: _algorithm(steps, weight) for weight in (None, 0.0, 0.1)}
    for window in (steps, steps[STEPS:]):
        for weight, alg in runs.items():
            for group in alg.optimizer.param_groups:
                group["lr"] = 0.0 if window is steps else 3e-4
            unit = list(alg.actor.rnn.rnn.parameters())
            seen.clear()
            losses.clear()
            _collect(alg, window)
            log = alg.update()
            if weight is None:
                policy, plain = seen[0], log
                continue
            assert log["distances"] == pytest.approx(torch.stack(losses).mean().item(), rel=1e-4)
            assert log["distances_gradient_policy"] == pytest.approx(policy.norm().item(), rel=1e-4)
            assert log["distances_gradient"] == pytest.approx((seen[0] - policy).norm().item(), rel=1e-3)
            assert bool(log["distances_gradient"]) == bool(weight)
            own = {f"distances_{age}_{what}" for age in ("now", "in_update", "older")
                   for what in ("relative_error", "skill")}
            own |= {"distances", "distances_gradient", "distances_gradient_policy", "kl", "kl_last_epoch"}
            assert log.keys() == plain.keys() | own
            assert all(math.isfinite(value) for value in log.values())


def _chances(mean, std):
    """The logarithm of a command's chance to fall into each of 2,000 equal parts of -1 to 1, by the mean and the spread
    of its Beta distribution."""
    mean, std = mean.double()[..., None], std.double()[..., None]
    total = (1 - mean**2) / std**2 - 1
    parts = (torch.arange(2000, dtype=torch.float64) + 0.5) / 2000
    return torch.distributions.Beta((1 + mean) / 2 * total, (1 - mean) / 2 * total).log_prob(parts) - math.log(2000)


def test_each_update_logs_how_far_it_moves_the_policy(steps):
    """The KL by its definition, a sum over all chances, from the means and spreads of the policy that drove and of the
    one that each mini-batch finds. At ten times the usual learning rate the KL's two directions differ enough."""
    alg, seen = _algorithm(steps, 0.1), []
    alg.num_learning_epochs = 3  # as many as mini-batches would not show one count in place of the other
    for group in alg.optimizer.param_groups:
        group["lr"] = 3e-3
    alg.actor.register_forward_hook(lambda *_: seen.append((alg.actor.output_mean, alg.actor.output_std)))
    for window in (steps, steps[STEPS:]):
        seen.clear()
        _collect(alg, window)
        drove = _chances(*(torch.stack(values) for values in zip(*seen))).chunk(2, dim=1)  # the robots by mini-batch
        seen.clear()
        log = alg.update()
        kls = [(old.exp() * (old - _chances(*found))).sum((-1, -2)).mean().item()
               for old, found in zip(3 * drove, seen, strict=True)]
        assert log["kl"] == pytest.approx(sum(kls) / 6, rel=1e-3)
        assert log["kl_last_epoch"] == pytest.approx(sum(kls[4:]) / 2, rel=1e-3)


@pytest.mark.parametrize("before", [False, True], ids=["from nothing", "from a run without the head"])
def test_a_saved_run_goes_on_as_it_would_have(steps, before):
    alg = _algorithm(steps, 0.1)
    if before:
        plain = _algorithm(steps)
        _collect(plain, steps)
        plain.update()
        alg.load(copy.deepcopy(plain.save()), None, True)
    _collect(alg, steps)
    alg.update()
    again = _algorithm(steps, 0.1)
    assert again.load(copy.deepcopy(alg.save()), None, True)  # as from a file: save() gives the live tensors
    for run in (alg, again):
        run.actor.reset()
        run.critic.reset()
        _collect(run, steps[STEPS:])
        run.update()
    assert _differ(_networks(alg), _networks(again)) == set()
    assert _differ(alg.save()["distances"], again.save()["distances"]) == set()


def test_a_run_without_the_head_goes_on_with_a_new_one(steps):
    """Its networks and its optimizer's history load as they are: without the weight it goes on as it would have."""
    plain = _algorithm(steps)
    _collect(plain, steps)
    plain.update()
    saved = copy.deepcopy(plain.save())
    taught, new = _algorithm(steps, 0.0), _algorithm(steps, 0.1)
    head = copy.deepcopy(new.symmetry["distances"].head.state_dict())
    assert taught.load(copy.deepcopy(saved), None, True) and new.load(copy.deepcopy(saved), None, True)
    assert _differ(head, new.save()["distances"]) == set()
    for run in (plain, taught, new):
        run.actor.reset()
        run.critic.reset()
        _collect(run, steps[STEPS:])
        run.update()
    assert _differ(_networks(plain), _networks(taught)) == set()
    assert _differ(head, new.save()["distances"]) == head.keys()  # and its parameters are the optimizer's again


def test_nothing_of_the_head_is_in_the_policy_or_its_exports(steps, tmp_path):
    """The ONNX file is, byte for byte, that of the same policy without the head. A TorchScript file never repeats its
    bytes, so there it is the weights and the actions."""
    plain, taught = _algorithm(steps), _algorithm(steps, 0.1)
    _collect(taught, steps)
    taught.update()
    saved = taught.save()
    assert saved.keys() == plain.save().keys() | {"distances"}
    assert saved["actor_state_dict"].keys() == plain.save()["actor_state_dict"].keys()
    plain.actor.load_state_dict(saved["actor_state_dict"])
    size = steps[0]["policy"].shape[-1]
    onnx, jit = [], []
    for name, alg in (("plain", plain), ("taught", taught)):
        policy = alg.get_policy()
        onnx.append(export_policy.export_onnx(policy.as_onnx(), tmp_path / name / "policy.onnx", obs_dim=size))
        jit.append(torch.jit.load(export_policy.export_torchscript(
            policy.as_jit(), tmp_path / name / "policy.pt", obs_dim=size, is_recurrent=True)))
    assert onnx[0].read_bytes() == onnx[1].read_bytes()
    assert _differ(jit[0].state_dict(), jit[1].state_dict()) == set()
    for obs in steps[:5]:
        assert torch.equal(*(policy(obs["policy"][:1]) for policy in jit))
