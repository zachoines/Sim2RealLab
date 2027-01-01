# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""A memory of past camera views, which the depth policy can ask about what has left the picture.

A view is one picture as a few learned numbers: 14 upright strips, each with 4 points on the floor and 4 free numbers.
Its tag says where the picture was taken from, as seen from the robot now, and how old it is. A kept view never changes;
the robot's motion moves the tags, by plain arithmetic. At every step the policy makes eight questions. Each strip of
each view offers a label and a content, and an answer is the contents, mixed by how well their labels fit the question.
Books call this attention, and the questions, labels and contents queries, keys and values.

Lengths are in metres, x ahead and y to the left. Directions are the sine and cosine of a turn to the left. Shapes: B
robots, V views in the memory of each, T steps.
"""

import math

import torch
from torch import nn

from strafer_shared.constants import (
    CAMERA_OFFSET_X, CAMERA_OFFSET_Y, CAMERA_YAW, D555_MEASURED_CENTRE_PX, D555_MEASURED_FX_PX, PERCEPTION_WIDTH,
    POLICY_PERIOD_S,
)

# The numbers of a tag: x, y, sine, cosine, age in steps, in use. In use is 1, or 0 for an empty place of the memory:
# its other numbers then mean nothing.
TAG = 6
STRIPS = 14  # of a view, as many as the encoder's middle map has columns
POINTS, FREE = 4, 4
PER_STRIP = POINTS, POINTS, FREE  # the x of every point, the y of every point, the free numbers
# The encoder's maps of a picture: channels, cells a side, and how many numbers the memory makes of a cell's channels.
MAPS = {"P3": (40, 28, 8), "P4": (80, 14, 16), "P5": (192, 7, 16)}
QUESTIONS, WIDTH = 8, 32  # the width is that of a question, a label and a content
PARTS = 4  # these are cut into, each part with its own shares: one question can draw on several places
KEEP_M, KEEP_RAD = 0.20, math.radians(15)  # from one kept view to the next: 32 of them reach back 6 m or a full turn


def tag(taken_from):
    """The tag of a view that arrives now. ``taken_from`` is x, y, sine, cosine."""
    return torch.cat([taken_from, taken_from.new_tensor([0.0, 1.0]).expand(*taken_from.shape[:-1], 2)], -1)


def moved(tags, motion):
    """The tags (..., V, TAG) a step later. ``motion`` (..., 3) is the robot's in it: ahead, left, then a turn."""
    x, y, sn, cs, age, used = tags.unbind(-1)
    ahead, left, turn = motion[..., None, :].unbind(-1)
    x, y, s, c = x - ahead, y - left, torch.sin(turn), torch.cos(turn)
    return torch.stack([c * x + s * y, c * y - s * x, sn * c - cs * s, cs * c + sn * s, age + 1, used], -1)


def slot(tags, taken_from, share):
    """Where the newest view goes in the memory, True at one of the V places: the first empty one or, if all are taken,
    that of the view with the least ``share`` of this step's attention. True nowhere if the newest view was taken close
    to where the last kept one was: a robot that waits would fill its memory with one picture."""
    x, y, sn, cs, age, used = tags.unbind(-1)
    new_x, new_y, new_sn, new_cs = taken_from[..., None, :].unbind(-1)
    squared_way = (x - new_x) ** 2 + (y - new_y) ** 2
    cosine_of_turn = cs * new_cs + sn * new_sn
    close = (used > 0) & (squared_way < KEEP_M**2) & (cosine_of_turn > math.cos(KEEP_RAD))
    last = torch.where(used > 0, age, torch.inf).argmin(-1, keepdim=True)
    leaves = torch.where(used > 0, share, -1.0).argmin(-1, keepdim=True)  # no share is below 0: empty places go first
    return (torch.arange(tags.shape[-2], device=tags.device) == leaves) & ~close.gather(-1, last)


def polar(x, y):
    """Points as ten numbers each that a small layer can use: two of them change most close to the robot, and the sines
    and cosines of once, twice and four times the direction can single out a narrow one."""
    r = (x * x + y * y + 1e-4).sqrt()  # the root of 0 has no finite gradient
    c, s = x / r, y / r
    c2, s2 = c * c - s * s, 2 * c * s
    c4, s4 = c2 * c2 - s2 * s2, 2 * c2 * s2
    # Halved metres, and 0.3 and 0.1 m beside r, keep all ten between about -3 and 3 within the camera's reach.
    return torch.cat([x / 2, y / 2, 1 / (r + 0.3), torch.log(r + 0.1), c, s, c2, s2, c4, s4], -1)


class Strips(nn.Module):
    """Makes a view (N, size) of the encoder's maps of a picture. Every strip goes through the same weights. It reads
    the columns of the maps that lie over it: two of the fine map, one of the middle one, and one of the coarse one,
    which it shares with a neighbour."""

    def __init__(self):
        super().__init__()
        self.shorten = nn.ModuleDict({
            name: nn.Sequential(nn.Conv2d(channels, few, 1), nn.ELU()) for name, (channels, _, few) in MAPS.items()
        })
        seen = sum(few * side * max(side // STRIPS, 1) for _, side, few in MAPS.values())
        self.write = nn.Sequential(nn.Linear(seen, 32), nn.ELU(), nn.Linear(32, sum(PER_STRIP)))
        middle = (torch.arange(STRIPS) + 0.5) * PERCEPTION_WIDTH / STRIPS - 0.5  # px, a pixel's middle at its index
        bearing = CAMERA_YAW + torch.atan((D555_MEASURED_CENTRE_PX[0] - middle) / D555_MEASURED_FX_PX)
        self.register_buffer("direction", torch.stack([torch.sin(bearing), torch.cos(bearing)]), persistent=False)

    def forward(self, maps):
        seen = []
        for name, (_, side, _) in MAPS.items():
            columns = self.shorten[name](maps[name]).permute(0, 3, 1, 2).flatten(2)
            seen.append(columns.repeat_interleave(max(STRIPS // side, 1), 1).unflatten(1, (STRIPS, -1)).flatten(2))
        ahead, left, free = self.write(torch.cat(seen, -1)).split(PER_STRIP, -1)
        # The layers place a point from the lens, along the strip. A view has it from the robot's middle.
        sn, cs = self.direction[..., None].unbind()
        x, y = CAMERA_OFFSET_X + cs * ahead - sn * left, CAMERA_OFFSET_Y + sn * ahead + cs * left
        return torch.cat([x, y, free], -1).flatten(1)


class ViewStore(nn.Module):
    """The weights of the memory. What a robot remembers is a row of numbers that the caller carries from step to step:
    ``entries`` places of ``size + TAG`` numbers, a view and its tag. All zero is an empty memory."""

    entries, size, answer_size = 32, STRIPS * sum(PER_STRIP), QUESTIONS * WIDTH

    def __init__(self, state_size):
        super().__init__()
        self.strips = Strips()
        told = 10 * POINTS + FREE + 3  # as ``read`` puts them together
        # A strip's label and, behind it, its content.
        self.labels = nn.Sequential(nn.Linear(told, 2 * WIDTH), nn.ELU(), nn.Linear(2 * WIDTH, 2 * WIDTH))
        self.blank = nn.Parameter(torch.zeros(2 * WIDTH))  # a label and a content too, for what no view answers
        self.questions = nn.Linear(state_size, QUESTIONS * WIDTH)

    def read(self, state, view, taken_from, views, tags):
        """The answer (..., answer_size) to the questions made from the policy's ``state``, and the share of the
        attention that each kept view got, (..., V). Read are the newest ``view`` (..., size), ``taken_from`` as seen
        from the robot now, and the kept ``views`` (..., V, size) with their ``tags``."""
        views, tags = torch.cat([views, view[..., None, :]], -2), torch.cat([tags, tag(taken_from)[..., None, :]], -2)
        # What every strip offers: its points as they lie from the robot now, the free numbers, where from and how old.
        x, y, sn, cs, age, _ = (z[..., None, None] for z in tags.unbind(-1))
        px, py, free = views.unflatten(-1, (STRIPS, -1)).split(PER_STRIP, -1)
        points = polar(x + cs * px - sn * py, y + sn * px + cs * py)
        where_and_when = torch.cat([x / 2, y / 2, torch.log1p(age * POLICY_PERIOD_S)], -1).expand(*free.shape[:-1], 3)
        offers = self.labels(torch.cat([points, free, where_and_when], -1)).flatten(-3, -2)
        label, content = torch.cat([offers, self.blank.expand(*offers.shape[:-2], 1, -1)], -2).chunk(2, -1)
        # Every question's shares of all strips and the blank, for each part. An empty place of the memory gets none.
        question = self.questions(state).unflatten(-1, (QUESTIONS, WIDTH))
        question, label, content = (z.unflatten(-1, (PARTS, -1)).transpose(-2, -3) for z in (question, label, content))
        fit = question @ label.transpose(-1, -2) / math.sqrt(WIDTH / PARTS)
        used = nn.functional.pad(tags[..., -1:].expand(*tags.shape[:-1], STRIPS).flatten(-2), (0, 1), value=1.0)
        shares = torch.softmax(fit.masked_fill(used[..., None, None, :] == 0, -torch.inf), -1)
        of_views = shares[..., :-1].unflatten(-1, (-1, STRIPS)).sum(-1).mean((-2, -3))
        return (shares @ content).transpose(-2, -3).flatten(-3), of_views[..., :-1]

    def step(self, state, view, taken_from, motion, memory):
        """One step of the drive: the answer, and the ``memory`` (B, V, size + TAG) after it. ``view`` is the newest
        picture's, ``taken_from`` as seen from the robot now, and ``motion`` the robot's since the step before."""
        views, tags = memory[..., : self.size], moved(memory[..., self.size :], motion)
        answer, share = self.read(state, view, taken_from, views, tags)
        newest = torch.cat([view, tag(taken_from)], -1)[:, None]
        return answer, torch.where(slot(tags, taken_from, share)[..., None], newest, torch.cat([views, tags], -1))

    def window(self, state, view, taken_from, motion, memory, tags):
        """The answers (T, B, answer_size) for all steps of an update at once, each from the views that were in the
        memory at that step of the drive. ``view`` (T, B, size) are the views of these steps, made again with gradient.
        ``memory`` is the one from before the first step, and ``tags`` (T, B, V, TAG) are its tags before each step."""
        tags, before = moved(tags, motion), memory[..., : self.size]
        steps, robots = (torch.arange(n, device=view.device) for n in view.shape[:2])
        # A view's age tells at which of these steps it arrived. Below 0 is before them: then ``memory`` has it.
        arrived = steps[:, None, None] - tags[..., 4].long()
        views = torch.where((arrived >= 0)[..., None], view[arrived.clamp(min=0), robots[:, None]], before)
        return self.read(state, view, taken_from, views, tags)[0]
