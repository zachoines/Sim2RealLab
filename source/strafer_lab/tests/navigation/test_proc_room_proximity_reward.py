# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""CPU test of the proximity penalty on the room's objects.

No Kit / GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from strafer_lab.tasks.navigation.mdp.proc_room import FURNITURE, NUM_OBJECTS, ROBOT_FRAME_RADIUS, SLOTS
from strafer_lab.tasks.navigation.mdp.rewards import procroom_obstacle_proximity_penalty
from strafer_shared.constants import CHASSIS_LENGTH, CHASSIS_WIDTH


def test_the_penalty_counts_the_active_objects_near_the_frame():
    """Turned by 90 degrees, a shelf's face is 0.1 m from the frame's disc: one shelf on each side, one inactive shelf,
    and one too far away."""
    assert ROBOT_FRAME_RADIUS == pytest.approx(math.hypot(CHASSIS_LENGTH, CHASSIS_WIDTH) / 2.0, abs=0.002)
    shelves = [piece for piece in FURNITURE if piece.name.startswith("furn_shelf")]
    shelf, other = (SLOTS[piece.name].start for piece in shelves)
    face = shelves[0].forms[0].parts[0].size[1] / 2.0 + ROBOT_FRAME_RADIUS
    robot = torch.tensor([[5.0, -3.0, 0.1]]).repeat(3, 1)
    position = robot[:, None].repeat(1, NUM_OBJECTS, 1)  # the other objects are inactive, on the robot
    position[:, shelf, 0] += torch.tensor([face + 0.1, face + 0.1, face + 0.36])
    quat = torch.tensor([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]).repeat(3, NUM_OBJECTS, 1)
    active = torch.zeros(3, NUM_OBJECTS, dtype=torch.bool)
    active[[0, 2], shelf] = True
    position[0, other, 0] -= face + 0.1
    active[0, other] = True
    env = SimpleNamespace(
        num_envs=3,
        device="cpu",
        _proc_room_active_mask=active,
        scene={
            "robot": SimpleNamespace(data=SimpleNamespace(root_pos_w=wp.from_torch(robot))),
            "room_primitives": SimpleNamespace(
                data=SimpleNamespace(body_link_pose_w=wp.from_torch(torch.cat([position, quat], dim=2)))
            ),
        },
    )
    penalty = procroom_obstacle_proximity_penalty(env, sigma=0.12, distance_threshold=0.35)
    assert penalty.tolist() == pytest.approx([2 * math.exp(-0.1 / 0.12), 0.0, 0.0], abs=1e-5)
