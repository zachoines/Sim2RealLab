# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with the memory's lesson: what the lesson compares and what it teaches, how far a strip looks, that a held memory
changes nothing in the driving, what a release does, and that a saved run goes on as it would have.

Small networks, random observations and a stand-in for the frozen encoder. No Kit, no GPU needed."""

import copy
import math
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.storage import RolloutStorage

import train_strafer_navigation as train_script
from strafer_lab.tasks.navigation.agents.store_policy import StorePolicy, motion_of, picture_taken_from
from strafer_lab.tasks.navigation.agents.store_ppo import RELEASED_PACE, StoreLoss, StorePPO, along_strips
from strafer_lab.tasks.navigation.agents.surroundings_ppo import SurroundingsLoss
from strafer_lab.tasks.navigation.agents.view_store import POINTS, STRIPS, Strips, ViewStore
from strafer_lab.tasks.navigation.mdp.surroundings import N_SECTORS
from strafer_shared.constants import CAMERA_OFFSET_X, CAMERA_OFFSET_Y

from ..navigation.test_depth_rnn_valid_steps import _model, stand_in_defm  # noqa: F401
from . import test_surroundings_ppo as plain
from .test_surroundings_ppo import ENVS, STEPS, _collect, _differ, _encoder, _networks, steps  # noqa: F401

RATE = 3e-4


def _algorithm(steps, released=False):
    """The memory has few places, so that it is full within a window, and every further view takes another's."""
    torch.manual_seed(0)
    actor, critic = _model(steps[0], "actor", StorePolicy), _model(steps[0], "critic")
    torch.nn.init.normal_(actor.mlp[-2].weight, std=0.3)  # it starts at zero and would hide everything before it
    actor.store.entries = 5
    storage = RolloutStorage("rl", ENVS, STEPS, steps[0], [3], "cpu")
    return StorePPO(actor, critic, storage, distances_weight=0.1, store_weight=0.25, store_released=released,
                    num_learning_epochs=2, num_mini_batches=2, learning_rate=RATE, schedule="fixed", max_grad_norm=0.5)


def _window(alg, steps):
    """One iteration of a training, from new drives: its commands and its log."""
    alg.actor.reset()
    alg.critic.reset()
    _collect(alg, steps)
    return alg.storage.actions.clone(), alg.update()


def _go_on(alg, saved):
    """As the training script goes on from a checkpoint."""
    alg.load(copy.deepcopy(saved), None, True)
    train_script.reset_lr_after_resume(SimpleNamespace(alg=alg), RATE, None)
    return alg


def _whole_update(alg):
    """An update of one step over the whole window."""
    alg.num_learning_epochs = alg.num_mini_batches = 1
    alg.update()


def test_the_lesson_compares_what_belongs_to_one_robot_and_step(steps):
    """Over a window that begins with full memories and has resets. Both parts are given what the drive had at each of
    its steps: the state, the answer, the view, where its picture was taken from, and the truth."""
    alg = _algorithm(steps)
    alg.actor.obs_normalization = False  # else each step of a drive sees another normalizer, and the update the last
    _collect(alg, steps)
    alg.storage.clear()
    drive, loss, compared = {"state": [], "answer": [], "view": []}, alg.symmetry["store"], {}
    alg.actor.store.questions.register_forward_hook(lambda _, heard, made: drive["state"].append(heard[0]))
    alg.actor.mlp[0].door.register_forward_hook(lambda _, heard, made: drive["answer"].append(heard[0]))
    alg.actor.store.strips.register_forward_hook(lambda _, heard, made: drive["view"].append(made))
    _collect(alg, steps[STEPS:])
    assert alg.storage.saved_hidden_state_a[1][0, :, :3, -1].all()
    state, answer, view = (torch.stack(drive[key]) for key in ("state", "answer", "view"))

    def error(heard, truth, steps):
        compared["first part"] = heard, truth
        return SurroundingsLoss.error(loss, heard, truth, steps)

    def surface(direction, *given):
        compared["second part"] = given
        return StoreLoss.surface(loss, direction, *given)

    loss.error, loss.surface = error, surface
    _whole_update(alg)
    obs = alg.storage.observations
    truth, taken_from = obs["surroundings"], picture_taken_from(motion_of(obs["policy"]))
    for key, own in {"first part": (torch.cat([state, answer], -1), truth),
                     "second part": (view, taken_from, truth[..., :N_SECTORS])}.items():
        for given, driven in zip(compared[key], own, strict=True):
            torch.testing.assert_close(given, driven, atol=1e-4, rtol=1e-4)


def test_the_lesson_teaches_all_of_the_memory_and_nothing_else(steps):
    alg = _algorithm(steps)
    _collect(alg, steps)
    lesson = alg.symmetry["store"]

    def forward(actor, batch):
        loss = StoreLoss.forward(lesson, actor, batch)
        loss.backward(retain_graph=True)
        reached = {name for name, p in actor.named_parameters() if p.grad is not None and p.grad.any()}
        assert reached == {f"store.{name}" for name, _ in actor.store.named_parameters()}
        return loss

    lesson.forward = forward
    _whole_update(alg)


def _seen_from(x, y, turn):
    """Where a picture was taken from whose lens stood at x, y, as seen from the robot now."""
    sn, cs = torch.sin(turn), torch.cos(turn)
    return torch.stack([x - cs * CAMERA_OFFSET_X + sn * CAMERA_OFFSET_Y,
                        y - sn * CAMERA_OFFSET_X - cs * CAMERA_OFFSET_Y, sn, cs], -1)


def test_a_strip_looks_as_far_as_the_surface():
    """In a round room around the robot by the circle's own formula. And from a lens in the robot's middle, where a
    strip stays in one direction, as far as the truth says for that one."""
    direction, turn = Strips().direction, torch.tensor([0.0, 0.4, -2.0])
    bearing = turn[:, None] + torch.atan2(*direction)
    x, y = torch.tensor([0.2, -0.3, 0.1]), torch.tensor([0.05, 0.2, -0.4])
    for radius in (0.8, 2.5, 6.0):
        toward = x[:, None] * bearing.cos() + y[:, None] * bearing.sin()
        want = (toward**2 + radius**2 - (x**2 + y**2)[:, None]).sqrt() - toward
        got = along_strips(direction, _seen_from(x, y, turn), torch.full((3, N_SECTORS), radius))
        torch.testing.assert_close(got, want.clamp(max=6.0), atol=0.021, rtol=0.0)
    room = torch.linspace(0.5, 5.0, N_SECTORS).expand(3, -1)
    want = room.gather(1, (torch.rad2deg(bearing) // (360 / N_SECTORS) % N_SECTORS).long())
    got = along_strips(direction, _seen_from(0 * turn, 0 * turn, turn), room)
    torch.testing.assert_close(got, want, atol=0.021, rtol=0.0)


@pytest.mark.parametrize("ahead, left, cost", [(0, 0, 0.0), (0.05, 0, 0.0125), (0.3, 0, 0.25), (0, 0.3, 0.09)])
def test_point_1_of_every_strip_is_held_to_the_surface(ahead, left, cost):
    """The other points and the free numbers are left alone."""
    loss, taken_from = StoreLoss(ViewStore(8), 1.0), _seen_from(*torch.tensor([0.1, -0.2, 0.7]))
    direction, distance = Strips().direction, torch.linspace(1.0, 2.0, N_SECTORS)
    far, (sn, cs) = along_strips(direction, taken_from, distance) + ahead, direction
    view = torch.randn(STRIPS, 12)
    view[:, 0], view[:, POINTS] = CAMERA_OFFSET_X + cs * far - sn * left, CAMERA_OFFSET_Y + sn * far + cs * left
    assert loss.surface(direction, view.flatten(), taken_from, distance).item() == pytest.approx(cost, abs=1e-5)


@pytest.mark.parametrize("released", [False, True])
def test_training_teaches_every_part_and_logs_the_lesson(steps, released):
    """Over two updates, since the door is still at zero where the first one measures the reward's pull on the memory. A
    held memory feels none, and its door stays. The lesson's own pull is shortened to the limit."""
    alg, pulls = _algorithm(steps, released), []
    alg.optimizer.register_step_pre_hook(
        lambda *_: pulls.append(torch.cat([p.grad.flatten() for p in alg.actor.store.parameters()]).norm().item()))
    parts = [*alg.actor.named_parameters(), *alg.critic.named_parameters("critic"), *alg.symmetry.named_parameters()]
    before = {name: p.detach().clone() for name, p in parts}
    _window(alg, steps)
    _, log = _window(alg, steps[STEPS:])
    stayed = {name for name, p in parts if torch.equal(p, before[name]) and "backbone" not in name}
    assert stayed == (set() if released else {"mlp.0.door.weight"})

    own = {"store", "store_surface", "store_gradient", "store_gradient_policy", "length_unit", "length_store"}
    own |= {f"store_{age}_{what}" for age in ("now", "in_update", "older") for what in ("relative_error", "skill")}
    assert own == {name for name in log if name.startswith(("store", "length"))}
    assert all(math.isfinite(log[name]) for name in own)
    assert log["store"] > log["store_surface"] > 0 and log["length_unit"] > 0
    assert log["store_gradient"] > 0.5 and max(pulls) < 0.5001
    assert bool(log["length_store"]) == released
    assert (log["store_gradient_policy"] > 1e-5) == released  # a difference of two: where there is none, it is rounding
    assert "view_tags" not in alg.storage.observations


def test_a_held_memory_learns_and_leaves_the_driving_as_it_is(steps):
    """Bit for bit that of a policy without a memory, over two updates."""
    held, other = _algorithm(steps), plain._algorithm(steps, 0.1)
    names = {name: name.replace("mlp.0.", "mlp.0.layer.") for name in other.actor.state_dict()}
    held.actor.load_state_dict({names[name]: value for name, value in other.actor.state_dict().items()}, strict=False)
    held.critic.load_state_dict(other.critic.state_dict())
    held.symmetry["distances"].load_state_dict(other.symmetry["distances"].state_dict())
    for window in (steps, steps[STEPS:]):
        (commands, _), (others, _) = (_window(alg, window) for alg in (held, other))
        assert torch.equal(commands, others)
    driving = held.actor.state_dict()
    assert _differ({name: driving[own] for name, own in names.items()}, other.actor.state_dict()) == set()
    assert _differ(held.critic.state_dict(), other.critic.state_dict()) == set()


def test_a_release_changes_no_command_until_the_door_has_learned(steps):
    held = _algorithm(steps)
    _window(held, steps)
    released = _go_on(_algorithm(steps, released=True), held.save())
    door = released.actor.mlp[0].door.weight
    assert not door.any()
    (commands, _), (others, _) = (_window(alg, steps[STEPS:]) for alg in (released, held))
    assert torch.equal(commands, others)
    assert 0 < door.abs().max() < 4.1 * RATE  # four steps, and without a history none is longer than the rate


@pytest.fixture
def one_order():
    """With several threads, PyTorch adds up the gradients of a view that many steps read in any order."""
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


@pytest.mark.parametrize("released", [False, True])
def test_a_saved_run_goes_on_as_it_would_have(steps, one_order, released):
    """Exactly, and at the same rates: a tenth of the policy's for a released memory and its head."""
    alg = _algorithm(steps, released)
    _window(alg, steps)
    again = _go_on(_algorithm(steps, released), alg.save())
    for run in (alg, again):
        _window(run, steps[STEPS:])
        rates = [group["lr"] for group in run.optimizer.param_groups]
        assert rates == 2 * [RATE] + 2 * [RATE * RELEASED_PACE if released else RATE]
    assert _differ(_networks(alg), _networks(again)) == set()
    assert _differ(alg.symmetry.state_dict(), again.symmetry.state_dict()) == set()


def test_a_released_memory_is_not_held_again(steps):
    """Its door would stand still as it is, half learned. A policy that only drives loads all the same."""
    released = _algorithm(steps, released=True)
    _window(released, steps)
    held = _go_on(_algorithm(steps), released.save())
    held.eval_mode()
    with pytest.raises(ValueError, match="--release_store"):
        held.train_mode()
    _go_on(_algorithm(steps, released=True), released.save()).train_mode()
