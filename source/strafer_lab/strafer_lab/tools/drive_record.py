"""A rollout in procedural rooms on record: enough for ``scripts/film_drives.py`` to redraw its drives.

:class:`DriveRecorder` wraps the env of any rollout and writes one ``.npz`` when the env is closed. A drive is one
episode of one robot. Everything is the simulator's truth: nothing of what the policy saw, answered or remembered but
the twist it commanded. Places are in metres in the frame of the robot's own room, angles in radians, quaternions XYZW.
With T steps, N robots, E termination terms, D drives and K outlines of what can stand in a room:

each step
    ``pose`` (T, N, 3): x, y and yaw of the body when the policy acted
    ``camera`` (T, N, 7): position and optical frame of the policy's camera then, whether or not the task reads one
    ``target`` (T, N, 2): the point it was sent to then, the steering point of a path or the goal
    ``twist`` (T, N, 3): vx, vy and yaw rate commanded in the step, after the action term's caps
    ``ended`` (T, N, E): the termination terms that ended the drive in the step
each drive, in the order they began
    ``robot``, ``begun`` (D,): whose it is, and its first step
    ``path`` (P, 2), ``path_points`` (D,): the paths planned at the resets, end to end, and the length of each; for a
    task without a path the goal alone
    ``turning`` (D,): how much that plan turns, by ``path_planner.total_turning``
    ``ceiling`` (D,): its height, under the floor where the room has none
    ``xy``, ``axis``, ``bottom``, ``top``, ``standing`` (D, K, ...): the outlines, as in ``mdp.surroundings.Parts``
once
    ``half`` (K, 2), ``shape`` (K,), ``piece`` (K,): an outline's half sides, its solid and the name of its piece
    ``terms`` (E,), ``task``, ``step_s``: the names of the termination terms, the task's ID, seconds a step
"""

from __future__ import annotations

from typing import NamedTuple

import gymnasium as gym
import numpy as np
import torch
import warp as wp

from isaaclab.utils.math import euler_xyz_from_quat

from strafer_lab.tasks.navigation.mdp.proc_room import (
    BODIES, OUTLINE_IS_ROUND, OUTLINE_PIECE, OUTLINE_SIZES, OUTLINE_SLOT, PIECES,
)
from strafer_lab.tasks.navigation.mdp.surroundings import camera_pose, room_parts

# The solids that are not their outline's prism, by the class of their spawner.
_ROUNDED = {"SphereCfg": "sphere", "ConeCfg": "cone", "CapsuleCfg": "capsule"}


class DriveRecorder(gym.Wrapper):
    """Keeps the record of every robot's drives in memory, and writes it to ``path`` when the env is closed."""

    def __init__(self, env, path):
        super().__init__(env)
        self._file, self._steps, self._drives = open(path, "wb"), [], []  # a wrong path fails before the rollout
        self._beginning = torch.arange(env.unwrapped.num_envs, device=env.unwrapped.device)

    def step(self, action):
        # A reset runs inside the step, so whatever belongs to the drive is read before it.
        env, origins = self.unwrapped, self.unwrapped.scene.env_origins[:, :2]
        if len(self._beginning):
            self._drives.append(self._begin(self._beginning, origins))
        body, camera = wp.to_torch(env.scene["robot"].data.root_link_pose_w), camera_pose(env)
        yaw = euler_xyz_from_quat(body[:, 3:])[2]
        row = {
            "pose": torch.cat([body[:, :2] - origins, yaw[:, None]], dim=-1),
            "camera": torch.cat([camera[:, :2] - origins, camera[:, 2:]], dim=-1),
            "target": env.command_manager.get_command("goal_command")[:, :2] - origins,
        }
        result = self.env.step(action)
        terms = env.termination_manager
        row["twist"] = env.action_manager.get_term("wheel_velocities").commanded_twist
        row["ended"] = torch.stack([terms.get_term(name) for name in terms.active_terms], dim=-1)
        self._steps.append({name: value.cpu().numpy() for name, value in row.items()})
        self._beginning = row["ended"].any(dim=-1).nonzero()[:, 0]
        return result

    def _begin(self, robots, origins):
        env, term = self.unwrapped, self.unwrapped.command_manager.get_term("goal_command")
        if hasattr(term, "path_cursor"):
            paths = [term.path_cursor.paths[n, : term.path_cursor.path_len[n]] for n in robots]
            turning = term.path_turning[robots]
        else:
            paths, turning = term.command[robots, None, :2], torch.zeros(len(robots))
        parts, ceiling = room_parts(env), env.scene["ceiling"]
        row = {
            "robot": robots, "begun": torch.full_like(robots, len(self._steps)),
            "path": torch.cat([path - origin for path, origin in zip(paths, origins[robots])]),
            "path_points": torch.tensor([len(path) for path in paths]), "turning": turning,
            "ceiling": wp.to_torch(ceiling.data.root_link_pose_w)[robots, 2] - env.scene.env_origins[robots, 2]
            + ceiling.cfg.spawn.surface_offset,
            "xy": parts.xy[robots] - origins[robots, None],
            **{name: getattr(parts, name)[robots] for name in ("axis", "bottom", "top", "standing")},
        }
        return {name: value.cpu().numpy() for name, value in row.items()}

    def close(self):
        env, spawners = self.unwrapped, [type(BODIES[slot].spawn).__name__ for slot in OUTLINE_SLOT]
        np.savez_compressed(
            self._file,
            **{name: np.stack([step[name] for step in self._steps]) for name in self._steps[0]},
            **{name: np.concatenate([drive[name] for drive in self._drives]) for name in self._drives[0]},
            half=OUTLINE_SIZES.numpy() / 2.0, piece=[PIECES[i].name for i in OUTLINE_PIECE],
            shape=[_ROUNDED.get(s, "cylinder" if r else "box") for s, r in zip(spawners, OUTLINE_IS_ROUND)],
            terms=env.termination_manager.active_terms, task=env.spec.id, step_s=env.step_dt,
        )
        self._file.close()
        super().close()


class Drive(NamedTuple):
    """One drive of a record: its place in the record's drives, its robot, its steps, its path and how it ended."""

    number: int
    robot: int
    steps: slice
    path: np.ndarray
    turning: float
    ended: tuple[str, ...]  # empty where the rollout ended first


def read_drives(record) -> list[Drive]:
    """Every drive of a record, in the order they began."""
    paths = np.split(record["path"], np.cumsum(record["path_points"])[:-1])
    over, drives = record["ended"].any(axis=-1), []
    for number, (robot, begun) in enumerate(zip(record["robot"].tolist(), record["begun"].tolist())):
        last = next(iter(begun + np.flatnonzero(over[begun:, robot])), len(over) - 1)
        ended = tuple(record["terms"][record["ended"][last, robot]].tolist())
        drives.append(Drive(number, robot, slice(begun, last + 1), paths[number], record["turning"][number], ended))
    return drives
