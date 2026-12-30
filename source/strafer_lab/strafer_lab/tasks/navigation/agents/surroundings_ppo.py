# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""PPO for the depth policy with one more loss, in training only: from the recurrent unit's output a small head tells
how far the nearest surface is in every direction around the robot, also where the camera no longer looks.

The truth is the simulator's and enters neither network. The loss's gradient goes into the recurrent unit, so that it
learns to carry what the reward alone seldom asks for, and through it into the encoder's projection. The head is the
algorithm's, not the policy's: a checkpoint holds it beside the policy, and an export has nothing of it.
"""

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.utils import unpad_trajectories
from torch import nn

from strafer_shared.constants import DEPTH_MAX

from ..mdp.surroundings import N_SECTORS

GROUP = "surroundings"  # the observation group of ``mdp.SurroundingsTruth``
# A head tells distances up to FAR (m), and whether one is under NEAR: the surfaces that a robot can hit next, for which
# an error in metres counts no more than for a far one.
FAR, NEAR = 2.5, 0.5
# (m) A head's first N_SECTORS numbers are told from here, so an untrained one says it: the mean distance, up to FAR,
# over a trained policy's drives in the training rooms.
USUAL = 1.66
AGES = ("now", "in_update", "older")  # shown now, within the steps of one update, before them


class SurroundingsLoss(nn.Module):
    """A head that tells what stands around the robot from ``hears`` numbers, and the loss that teaches it and all of
    the actor that these numbers come from. At ``taught``, the parameters that give them, the log compares the loss's
    gradient with the policy's: no third loss may reach those."""

    def __init__(self, hears, taught, weight):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(hears, 128), nn.ELU(), nn.Linear(128, 2 * N_SECTORS))
        self.taught, self.weight = list(taught), weight
        # For the log, summed over an update's mini-batches: the loss, and for each age and direction the count, the
        # squared error, the distance and its square. The squares of two gradients are from the first one.
        self.batches = 0
        for name, shape in dict(loss=(), by_age=(4, len(AGES), N_SECTORS), own=(), policy=()).items():
            self.register_buffer(f"sum_{name}", torch.zeros(shape), persistent=False)

    def forward(self, actor, batch):
        truth = unpad_trajectories(batch.observations[GROUP], batch.masks)
        return self.error(actor.rnn_output, truth, len(batch.masks))

    def error(self, heard, truth, steps):
        """``truth`` holds each direction's distance (m) and the steps since the camera showed it, -1 for never. A
        surface never shown counts a tenth: it can only be guessed. A direction with none in reach does not count."""
        distance, since = truth.chunk(2, -1)
        far, near = self.head(heard).chunk(2, -1)
        counts, told = distance < DEPTH_MAX, distance.clamp(max=FAR)
        square = (far + USUAL - told) ** 2
        # An untrained head says "seldom near", as it is: 1 in 20 against 1 in 30 on the drives of USUAL.
        miss = square + nn.functional.binary_cross_entropy_with_logits(
            near - 3.0, (distance < NEAR).float(), reduction="none"
        )
        weight = torch.where(since >= 0, 1.0, 0.1) * counts
        with torch.no_grad():
            ages = torch.stack([since == 0, (since > 0) & (since < steps), since >= steps]) & counts
            sums = [(ages * x).flatten(1, -2).sum(1) for x in (torch.ones_like(told), square, told, told**2)]
            self.sum_by_age += torch.stack(sums)
        return (miss * weight).sum() / weight.sum()

    def weigh(self, loss):
        """The loss by its weight. An update's first mini-batch also measures two gradients on ``taught``, this one's
        and, as what is left of the whole, the policy's: before PPO's limit, which hides their size."""
        self.sum_loss += loss.detach()
        loss = self.weight * loss
        if self.batches == 0:
            for parameter, own in zip(self.taught, torch.autograd.grad(loss, self.taught, retain_graph=True)):
                self.sum_own += own.square().sum()
                self.measure_policy(parameter, own)
        self.batches += 1
        return loss

    def measure_policy(self, parameter, own):
        def hook(whole):
            self.sum_policy += (whole - own).square().sum()
            handle.remove()

        handle = parameter.register_hook(hook)

    def take_log(self, name):
        """The log of the update that has ended; the next one starts from zero. Each age has its error (m) and its
        skill: 1 for an exact head, 0 for one no better than each direction's mean. The error alone also moves with the
        rooms and with where the robots are in them."""
        log = {name: self.sum_loss / self.batches}
        log |= {f"{name}_gradient": self.sum_own.sqrt(), f"{name}_gradient_policy": self.sum_policy.sqrt()}
        for age, (count, square, told, told_square) in zip(AGES, self.sum_by_age.unbind(1)):
            spread = (told_square - told**2 / count.clamp(min=1)).sum()
            if spread > 0:  # in a launch's first update nothing was shown before it
                log[f"{name}_{age}_m"] = (square.sum() / count.sum()).sqrt()
                log[f"{name}_{age}_skill"] = 1 - square.sum() / spread
        log = {key: value.item() for key, value in log.items()}
        self.batches = 0
        for sums in self.buffers():
            sums.zero_()
        return log


class FurtherLosses(nn.ModuleDict):
    """Losses beside PPO's own, each by its name in a checkpoint and in the log. Together they take the place of
    rsl_rl's mirror loss, the one slot that ``PPO.update`` has for more, and that names the attributes."""

    use_mirror_loss, mirror_loss_coeff = True, 1.0  # each loss has a weight of its own

    def augment_batch(self, batch, original_batch_size):
        pass

    def compute_loss(self, actor, batch, original_batch_size):
        return sum(loss.weigh(loss(actor, batch)) for loss in self.values())


class SurroundingsPPO(PPO):
    def __init__(self, actor, critic, storage, *, distances_weight, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        self.symmetry = FurtherLosses()
        unit = actor.rnn.rnn
        self.add_loss("distances", SurroundingsLoss(unit.hidden_size, unit.parameters(), distances_weight))

    def add_loss(self, name, loss):
        self.symmetry[name] = loss.to(self.device)
        # At the networks' rate, but not under ``max_grad_norm``, which PPO applies to the actor and the critic.
        self.optimizer.add_param_group({"params": loss.head.parameters()})

    def train_mode(self):
        # Not in the constructor: play, evaluation and export build the algorithm on environments without the group.
        if GROUP not in self.storage.observations.keys():
            raise ValueError(f"the loss of the distances needs the observation group '{GROUP}', which this environment "
                             "does not have: train on one of the Isaac-Strafer-Nav-RLDepth tasks")
        super().train_mode()

    def update(self):
        losses = super().update()
        del losses["symmetry"]  # the sum; each has its own line
        for name, loss in self.symmetry.items():
            losses |= loss.take_log(name)
        return losses

    def save(self):
        return super().save() | {name: loss.head.state_dict() for name, loss in self.symmetry.items()}

    def load(self, loaded_dict, load_cfg, strict):
        """A checkpoint from before the head loads as it is, with its optimizer's history. The head then starts new, and
        its parameters, the optimizer's second group, stand aside meanwhile."""
        aside = []
        if "distances" not in loaded_dict:
            print("[INFO] the checkpoint tells no distances: that head starts untrained")
            loaded_dict = loaded_dict | {"distances": self.symmetry["distances"].head.state_dict()}
            aside = [self.optimizer.param_groups.pop(1)]
        iteration = super().load(loaded_dict, load_cfg, strict)
        self.optimizer.param_groups[1:1] = aside
        for name, loss in self.symmetry.items():
            loss.head.load_state_dict(loaded_dict[name])
        return iteration
