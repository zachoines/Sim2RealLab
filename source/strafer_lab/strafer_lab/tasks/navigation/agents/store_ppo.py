# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""PPO for the depth policy with a memory of past camera views (:class:`StorePolicy`), with one more loss that teaches
the memory: its lesson.

A small head hears what the questions were made from and the memory's answer to them, and tells how far the nearest
surface is in every direction around the robot, also where the camera no longer looks. Where it is wrong, the memory is
corrected: what it writes into a view, what it asks, and its labels and contents. Nothing else of the policy is.

At first the memory is held: it learns from its lesson, and the door that its answer would come in by stays at zero, so
the policy drives as one without a memory. Once it is released, the door learns from the reward, and through the door
the reward teaches the memory too.
"""

import math

import torch
from rsl_rl.utils import unpad_trajectories
from torch import nn

from strafer_shared.constants import CAMERA_OFFSET_X, CAMERA_OFFSET_Y, DEPTH_MAX

from ..mdp.surroundings import N_SECTORS
from .surroundings_ppo import GROUP, SurroundingsLoss, SurroundingsPPO
from .view_store import POINTS, STRIPS

WALK_M = 0.02
RELEASED_PACE = 0.1  # of the policy's learning rate: at the full one a released memory loses some of what it knows


def along_strips(direction, taken_from, distance):
    """How far (m) the strips of a picture look from the lens before they meet a surface, ``DEPTH_MAX`` at most.

    ``direction`` holds the strips' sines and cosines, and ``taken_from`` (..., 4) tells where the picture was taken,
    as seen from the robot now. ``distance`` (..., N_SECTORS) is the truth, counted from the robot's middle. So every
    strip is walked along until it is as far from the middle as the truth says for the direction that it has reached."""
    way = torch.arange(0, DEPTH_MAX, WALK_M, device=distance.device)
    sn, cs = direction[..., None].unbind()
    px, py = CAMERA_OFFSET_X + cs * way, CAMERA_OFFSET_Y + sn * way
    x, y, sn, cs = taken_from[..., None, None].unbind(-3)
    x, y = x + cs * px - sn * py, y + sn * px + cs * py
    sector = (torch.atan2(y, x) * N_SECTORS / (2 * math.pi)).floor().long() % N_SECTORS
    met = x.hypot(y) >= distance.gather(-1, sector.flatten(-2)).view_as(x)
    return WALK_M * (met.cumsum(-1) == 0).sum(-1)


class StoreLoss(SurroundingsLoss):
    """The lesson, in two parts. The first is the loss of the distances that the head tells. The second holds point 1 of
    every strip to the surface that the strip looks at: with the first alone, the memory learns worse."""

    def __init__(self, store, weight):
        super().__init__(store.questions.in_features + store.answer_size, store.parameters(), weight)
        # For the log, summed over an update's mini-batches: the second part, and how long a vector the recurrent unit's
        # numbers and the memory's answer each give the last layers.
        self.register_buffer("sum_more", torch.zeros(3), persistent=False)

    def forward(self, actor, batch):
        state, answer, view, taken_from = actor.for_lesson
        truth = unpad_trajectories(batch.observations[GROUP], batch.masks)
        surface = self.surface(actor.store.strips.direction, view, taken_from, truth[..., :N_SECTORS])
        with torch.no_grad():
            first = actor.mlp[0]
            given = nn.functional.linear(actor.rnn_output, first.layer.weight), first.door(answer)
            self.sum_more += torch.stack([surface, *(vector.norm(dim=-1).mean() for vector in given)])
        return self.error(torch.cat([state, answer], -1), truth, len(batch.masks)) + surface

    def surface(self, direction, view, taken_from, distance):
        """How far point 1 of every strip lies from the surface, along the strip (m) and beside it (m squared)."""
        points = view.unflatten(-1, (STRIPS, -1))
        x, y = points[..., 0] - CAMERA_OFFSET_X, points[..., POINTS] - CAMERA_OFFSET_Y
        sn, cs = direction
        ahead, left = cs * x + sn * y, cs * y - sn * x
        # Not squared beyond 10 cm: a strip that looks just past an edge can be metres off.
        along = nn.functional.smooth_l1_loss(ahead, along_strips(direction, taken_from, distance), beta=0.1)
        return along + left.square().mean()

    def take_log(self, name):
        surface, unit, store = (self.sum_more / self.batches).tolist()
        return {f"{name}_surface": surface, "length_unit": unit, "length_store": store} | super().take_log(name)


class StorePPO(SurroundingsPPO):
    def __init__(self, actor, critic, storage, *, store_weight, store_released, max_grad_norm, **kwargs):
        # PPO shortens the whole actor's gradient as one, so a long one of the memory's would shorten the driving's too.
        # It is given no limit, and ``shorten`` has one for each part.
        super().__init__(actor, critic, storage, max_grad_norm=math.inf, **kwargs)
        store = list(actor.store.parameters())
        driving = [p for name, p in actor.named_parameters() if not name.startswith("store.")]
        self.parts, self.limit = (driving, store, list(critic.parameters())), max_grad_norm
        self.optimizer.register_step_pre_hook(self.shorten)
        # The memory is a group of its own, for a learning rate of its own. The group of its head comes after it.
        self.optimizer.param_groups[0]["params"] = driving + list(critic.parameters())
        self.optimizer.add_param_group({"params": store})
        self.add_loss("store", StoreLoss(actor.store, store_weight))
        # Frozen, not fed zeros: Adam would count those, and its first steps after a release would be several times as
        # long as the learning rate.
        actor.mlp[0].door.requires_grad_(store_released)
        self.released = store_released

    def shorten(self, *_):
        for part in self.parts:
            nn.utils.clip_grad_norm_(part, self.limit)

    def train_mode(self):
        # Not in ``load``: play, evaluation and export read a released memory with the settings of a held one.
        if self.actor.mlp[0].door.weight.any() and not self.released:
            raise ValueError("this checkpoint's memory has been released: go on training it with --release_store")
        super().train_mode()

    def update(self):
        # An update makes the views again, but only the drive knows which of them the memory held at each step. The tags
        # that the rollout saved with its state tell.
        obs, memory = self.storage.observations, self.storage.saved_hidden_state_a[1]
        obs["view_tags"] = memory[..., self.actor.store.size :].transpose(1, 2)
        # At every update, because a loaded checkpoint and the training script each write one rate into all groups.
        for group in self.optimizer.param_groups[2:]:
            group["lr"] = self.learning_rate * (RELEASED_PACE if self.released else 1.0)
        losses = super().update()
        del obs["view_tags"]
        return losses
