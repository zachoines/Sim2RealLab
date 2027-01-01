# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""The depth policy with a memory of past camera views (:class:`ViewStore`) beside its recurrent unit.

What the recurrent unit holds and what the robot senses now make the questions. The last layers read the memory's answer
beside the unit's numbers. It comes in through one layer of weights, the door, which starts at zero: a new policy drives
exactly as one without a memory. Shapes are written as in ``view_store``.
"""

from itertools import accumulate

import torch
from rsl_rl.utils import unpad_trajectories
from torch import nn

from strafer_shared.constants import (
    BODY_VEL_SCALE, IMU_GYRO_SCALE, PICTURE_AGE_STEPS, POLICY_PERIOD_S, WHEEL_TRAVEL_AHEAD, WHEEL_TRAVEL_SIDEWAYS,
)
from strafer_shared.policy_interface import PolicyVariant

from .depth_rnn_model import StraferDepthRNNModel
from .view_store import TAG, ViewStore, moved

_FIELDS = PolicyVariant.DEPTH_SUBGOAL.fields
STARTS = dict(zip((f.key for f in _FIELDS), accumulate((f.dims for f in _FIELDS), initial=0)))  # where an input begins


def motion_of(inputs):
    """The robot's motion in this step (ahead m, left m, turn rad), as its wheels and its gyro tell it."""
    speed, gyro = STARTS["body_velocity_xy"], STARTS["imu_gyro"]
    ahead = inputs[..., speed] / BODY_VEL_SCALE * WHEEL_TRAVEL_AHEAD
    left = inputs[..., speed + 1] / BODY_VEL_SCALE * WHEEL_TRAVEL_SIDEWAYS
    return torch.stack([ahead, left, inputs[..., gyro + 2] / IMU_GYRO_SCALE], -1) * POLICY_PERIOD_S


def picture_place(motion):
    """Where the newest picture was taken from (x, y, sine, cosine), as seen from the robot now: the robot has driven on
    since, and its motion in this step stands for that in each of them."""
    x, y, turn = (-PICTURE_AGE_STEPS * motion).unbind(-1)
    return torch.stack([x, y, torch.sin(turn), torch.cos(turn)], -1)


class WithDoor(nn.Module):
    """The first of the last layers, and beside it the door, through which alone the memory's answer reaches them. The
    door is a layer of its own so that it can be frozen at zero: then the memory learns, and the driving does not feel
    it."""

    def __init__(self, layer, answer_size):
        super().__init__()
        self.layer, self.door = layer, nn.Linear(answer_size, layer.out_features, bias=False)
        nn.init.zeros_(self.door.weight)

    def forward(self, latent):
        unit, answer = latent.split([self.layer.in_features, self.door.in_features], -1)
        return self.layer(unit) + self.door(answer)


class StorePolicy(StraferDepthRNNModel):
    """What a robot carries from step to step is a pair, like an LSTM's: the recurrent unit's numbers, and the memory as
    (V, B, size + TAG). Its places stand where rsl_rl has a unit's layers, so rsl_rl's own code empties, saves and gives
    back both."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.store = ViewStore(self.latent_dim + self.obs_dim)
        self.mlp[0] = WithDoor(self.mlp[0], self.store.answer_size)

    def get_latent(self, obs, masks=None, hidden_state=None):
        """The recurrent unit's numbers and the memory's answer: in a drive for the next step of every robot, and with
        ``masks`` for all steps of an update. An update also needs ``obs["view_tags"]``, the tags (..., V, TAG) that the
        memory had before each step: only the drive knows which views it kept."""
        inputs = torch.cat([obs[group] for group in self.obs_groups], -1)
        if masks is None:
            output, answer = self.step(inputs)
        else:
            output, answer = self.window(inputs, obs["view_tags"], masks, *hidden_state)
        self.rnn_output = output  # kept for the loss that teaches the unit, as in the policy without a memory
        return torch.cat([output, answer], -1)

    def sense(self, inputs):
        """What the robot senses now, the picture as the encoder's embedding, and the picture as a view."""
        scalars, picture = inputs.split([self._scalar_obs_dim, self._depth_obs_dim], -1)
        embedding, maps = self.depth_encoder.with_maps(picture)
        return self.obs_normalizer(torch.cat([scalars, embedding], -1)), self.store.strips(maps)

    def step(self, inputs):
        shape = self.store.entries, len(inputs), self.store.size + TAG
        unit, memory = self.rnn.hidden_state or (None, inputs.new_zeros(shape))  # no state before the first step
        now, view = self.sense(inputs)
        output, unit = self.rnn.rnn(now[None], unit)
        state, motion = torch.cat([output[0], now], -1), motion_of(inputs)
        answer, memory = self.store.step(state, view, picture_place(motion), motion, memory.transpose(0, 1))
        self.rnn.hidden_state = unit, memory.transpose(0, 1)
        return output[0], answer

    def window(self, inputs, tags, masks, unit, memory):
        """An update cuts the drives where a robot started anew and fills the pieces up to one length. ``masks`` (T, B)
        tells the steps of the drives from the filling; ``unit`` and ``memory`` are from before each piece."""
        now, view = inputs.new_zeros(*masks.shape, self.obs_dim), inputs.new_zeros(*masks.shape, self.store.size)
        now[masks], view[masks] = self.sense(inputs[masks])  # the encoder is slow: the filling stays at zero
        output, motion = self.rnn.rnn(now, unit)[0], motion_of(inputs)
        # The cut. What is taught through the answer teaches the memory, and not the recurrent unit or the encoder.
        state = torch.cat([output, now], -1).detach()
        first = memory.transpose(0, 1)[..., : self.store.size]
        place = picture_place(motion)
        answer = self.store.window(state, view, place, moved(tags, motion), first)
        self.for_lesson = [unpad_trajectories(z, masks) for z in (state, answer, view, place)]
        return unpad_trajectories(output, masks), self.for_lesson[1]
