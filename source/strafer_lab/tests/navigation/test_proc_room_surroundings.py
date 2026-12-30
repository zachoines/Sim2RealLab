# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""What stands around the robot and when the camera showed it, against slower ways to the same answers.

Distances are held to outlines drawn densely, and steps to a recount of the points in view. Which points are in view is
held to a brute force that marches along lines: it asks of points in space whether they lie inside a part, and shares no
formula with the module. It is asked twice, with every part a little smaller and a little larger: the module's answer
has to lie between the two.

No Kit, no GPU needed. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

import eval_cadence_emulation
from isaaclab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_from_euler_xyz, quat_mul
from strafer_lab.tasks.navigation import composed_env_cfg, strafer_env_cfg as _env_cfg
from strafer_lab.tasks.navigation.d555_cfg import D555_CAMERA_OFFSET, D555_OPTICAL_AXES
from strafer_lab.tasks.navigation.mdp import surroundings
from strafer_lab.tasks.navigation.mdp.proc_room import (
    FORM_SLOTS, GRID_RES, GRID_SIZE, NUM_OBJECTS, PIECES, SLOTS, WALLS, _part_poses, generate_proc_room,
)
from strafer_lab.tasks.navigation.sim_real_cfg import ROBUST_TRAINING_CONTRACT, get_depth_noise
from strafer_shared.constants import (
    CAMERA_OFFSET_X, CAMERA_OFFSET_Z, CAMERA_PITCH, CAMERA_ROLL, CAMERA_YAW, CHASSIS_COLLIDER_TOP,
    CHASSIS_GROUND_CLEARANCE, D555_BASELINE_M, D555_MEASURED_FX_PX, D555_MIN_DEPTH_M, DEPTH_MAX, PERCEPTION_HEIGHT,
    PERCEPTION_WIDTH, WHEEL_RADIUS,
)

_DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()
_ENVS, _STEPS, _RESET_AT = 10, 9, 5
_RESET = [1, 4]  # start a new episode, in a new room, in the middle of the others'
_SLACK = 0.01  # metres by which the brute force makes every part smaller, then larger
_HEIGHTS = 121  # it tries on every surface: closer together than the strip that the smaller parts leave open

# half x, half y, disc, bottom, top, piece, and the seat in the piece: four walls, a table on legs, a flat box, a low
# cylinder, a plant whose crown hangs over a thin stem, and a tall box
_WALLS = [(1.2, 0.075, False, 0.0, 1.2, k, 0.0, 0.0) for k in range(4)]
_LEGS = [(0.05, 0.05, False, 0.0, 0.7, 4, x, y) for x in (-0.45, 0.45) for y in (-0.25, 0.25)]
_PARTS = [
    *_WALLS, (0.5, 0.3, False, 0.6, 0.7, 4, 0.0, 0.0), *_LEGS, (0.2, 0.2, False, 0.0, 0.15, 5, 0.0, 0.0),
    (0.15, 0.15, True, 0.0, 0.4, 6, 0.0, 0.0), (0.35, 0.35, True, 0.45, 1.1, 7, 0.0, 0.0),
    (0.05, 0.05, True, 0.0, 0.5, 7, 0.0, 0.0), (0.25, 0.15, False, 0.0, 1.0, 8, 0.0, 0.0),
]
_HX, _HY, _DISC, _BOTTOM, _TOP, _PIECE, _SEAT_X, _SEAT_Y = map(np.array, zip(*_PARTS))


def _draw_room(rng):
    """One room: the parts' centres (K, 2) and yaws (K,), and which of them stand."""
    at = np.concatenate([[(0, 2.2), (0, -2.2), (2.2, 0), (-2.2, 0)], rng.uniform(-1.7, 1.7, (5, 2))])
    yaw = np.concatenate([[0.0, math.pi, math.pi / 2, -math.pi / 2], rng.uniform(-math.pi, math.pi, 5)])
    c, s = np.cos(yaw)[_PIECE], np.sin(yaw)[_PIECE]
    centre = at[_PIECE] + np.stack([c * _SEAT_X - s * _SEAT_Y, s * _SEAT_X + c * _SEAT_Y], axis=-1)
    stands = np.ones(9, dtype=bool)
    stands[rng.integers(4, 9)] = False
    return centre, yaw[_PIECE], stands[_PIECE]


def _inside(room, p, grows=(0.0,) * len(_PARTS)):
    """(...) whether points p (..., 3) lie inside any part of the room, each part so many metres larger."""
    solid = np.zeros(p.shape[:-1], dtype=bool)
    for (x, y), yaw, stands, hx, hy, disc, bottom, top, grow in zip(*room, _HX, _HY, _DISC, _BOTTOM, _TOP, grows):
        level = (p[..., 2] >= bottom - grow) & (p[..., 2] <= top + grow)
        if not stands or not level.any():
            continue
        dx, dy, c, s = p[..., 0] - x, p[..., 1] - y, math.cos(yaw), math.sin(yaw)
        if disc:
            solid |= level & (dx * dx + dy * dy <= (hx + grow) ** 2)
        else:
            solid |= level & (np.abs(c * dx + s * dy) <= hx + grow) & (np.abs(c * dy - s * dx) <= hy + grow)
    return solid


def _nearest(room, xy, yaw):
    """(24,) the least distance of any place of an outline at the body's heights, by sector."""
    centre, turn, stands = room
    least = np.full(24, np.inf)
    a = np.linspace(-1, 1, 1201)
    one = np.ones_like(a)
    square = np.concatenate([np.stack(side, -1) for side in ((a, one), (a, -one), (one, a), (-one, a))])
    disc = np.stack([np.cos(math.pi * a), np.sin(math.pi * a)], -1)
    for k in np.flatnonzero(stands & (_BOTTOM < CHASSIS_COLLIDER_TOP) & (_TOP > CHASSIS_GROUND_CLEARANCE)):
        x, y = ((disc if _DISC[k] else square) * (_HX[k], _HY[k])).T
        c, s = math.cos(turn[k]), math.sin(turn[k])
        d = centre[k] + np.stack([c * x - s * y, s * x + c * y], -1) - xy
        sector = np.floor(np.degrees((np.arctan2(d[:, 1], d[:, 0]) - yaw) % (2 * math.pi)) / 15.0).astype(int) % 24
        np.minimum.at(least, sector, np.hypot(d[:, 0], d[:, 1]))
    return least


def _camera_axes(yaw, pitch, roll):
    """The lens's right, down and forward in the world: the body at ``yaw``, the camera looking down by ``pitch`` and
    leaning to its right by ``roll``."""
    c, s, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    right, down = np.array([s, -c, 0.0]), np.array([-sp * c, -sp * s, -cp])
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array([cr * right + sr * down, cr * down - sr * right, [cp * c, cp * s, -sp]])


def _visible(room, pose, lens_z, points, part, grow):
    """(P,) whether any height of each point's part is in the image with nothing in front, all other parts ``grow``
    larger."""
    x, y, yaw, pitch, roll = pose
    ahead_x, ahead_y = CAMERA_OFFSET_X * math.cos(yaw), CAMERA_OFFSET_X * math.sin(yaw)
    lens = np.array([x + ahead_x, y + ahead_y, lens_z])
    heights = _BOTTOM[part] + np.linspace(0.0, 1.0, _HEIGHTS)[:, None] * (_TOP - _BOTTOM)[part]
    target = np.concatenate([np.broadcast_to(points, (_HEIGHTS, *points.shape)), heights[..., None]], axis=-1)
    right, down, ahead = np.moveaxis((target - lens) @ _camera_axes(yaw, pitch, roll).T, -1, 0)
    margin = 0.7 * grow
    side = (PERCEPTION_WIDTH / 2 / D555_MEASURED_FX_PX - margin) * ahead
    image = (right <= side) & (right - D555_BASELINE_M >= -side) & \
            (np.abs(down) <= (PERCEPTION_HEIGHT / 2 / D555_MEASURED_FX_PX - margin) * ahead) & \
            (ahead >= D555_MIN_DEPTH_M + margin) & (ahead <= DEPTH_MAX - margin)
    out = np.zeros(points.shape[0], dtype=bool)
    h, p = np.nonzero(image)
    if h.size:
        line = target[h, p] - lens
        far = np.linalg.norm(line, axis=-1, keepdims=True)
        # Up to just before the surface itself, which would hide its own points.
        t = np.linspace(0.0, 1.0, 280)[:, None, None] * (1.0 - surroundings.TOUCH_M / far)
        for own in np.unique(part[p]):
            to = part[p] == own
            grows = np.where(np.arange(len(_PARTS)) == own, min(grow, 0.0), grow)
            blocked = _inside(room, lens + t[:, to] * line[to], grows).any(axis=0)
            np.logical_or.at(out, p[to], ~blocked)
    return out


def _story(seed=3):
    """Rooms and drives: per env and step the room and the body's pose with the camera's pitch and roll."""
    rng = np.random.default_rng(seed)
    rooms, poses = [], np.zeros((_ENVS, _STEPS, 5))
    for n in range(_ENVS):
        own = []
        for t in range(_STEPS):
            if t == 0 or (n in _RESET and t == _RESET_AT):
                room = _draw_room(rng)
                (pitch, roll), turn = rng.uniform(-0.05, 0.05, 2), rng.choice([-1, 1]) * rng.uniform(0.3, 0.6)
                around = [(x, y, z) for x in (-0.25, 0, 0.25) for y in (-0.25, 0, 0.25) for z in (0.1, 0.2)]
                xy = rng.uniform(-1.6, 1.6, 2)
                while _inside(room, np.array([(*xy, 0.0)]) + around).any():
                    xy = rng.uniform(-1.6, 1.6, 2)
                yaw = rng.uniform(-math.pi, math.pi)
            else:
                yaw += turn
                ahead = xy + 0.15 * np.array([math.cos(yaw), math.sin(yaw)])
                xy = xy if _inside(room, np.array([(*ahead, 0.0)]) + around).any() else ahead
            own.append(room)
            poses[n, t] = (*xy, yaw, pitch, roll)
        rooms.append(own)
    return rooms, poses


def _parts(rooms, t, device):
    centre, yaw, stands = (torch.tensor(np.stack([own[t][i] for own in rooms]), device=device) for i in range(3))
    shape = centre.shape[:2]
    fixed = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    return surroundings.Parts(
        centre.float(), torch.stack([yaw.cos(), yaw.sin()], -1).float(), fixed(_BOTTOM).expand(shape),
        fixed(_TOP).expand(shape), stands, fixed(np.stack([_HX, _HY], -1)), torch.tensor(_DISC, device=device),
    )


def _outlines(parts):
    """The module's points of every outline, in the world (N, E, 2), and the part of each."""
    points, part = surroundings.outline_points(parts.half, parts.is_round)
    c, s = parts.axis[:, part].unbind(-1)
    turned = torch.stack([c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]], -1)
    return parts.xy[:, part] + turned, part


def _poses(poses, device):
    """The body's pose and the camera's, as the simulator has them: position and XYZW quaternion."""
    x, y, yaw, pitch, roll = torch.tensor(poses, dtype=torch.float32, device=device).unbind(-1)
    body = quat_from_euler_xyz(yaw * 0, yaw * 0, yaw)
    camera = quat_mul(quat_from_euler_xyz(roll, pitch, yaw), body.new_tensor(D555_OPTICAL_AXES).expand_as(body))
    z = torch.full_like(x, WHEEL_RADIUS)
    mount = body.new_tensor((CAMERA_OFFSET_X, 0, CAMERA_OFFSET_Z)).expand(len(x), 3)
    lens = torch.stack([x, y, z], -1) + quat_apply(body, mount)
    return torch.cat([torch.stack([x, y, z], -1), body], -1), torch.cat([lens, camera], -1)


@pytest.mark.parametrize("device", _DEVICES)
def test_the_nearest_of_every_sector_and_the_steps_since_it_was_shown(device):
    """The distance against outlines drawn densely, the steps against the frames that points_in_view() says show a point
    so far away; the next test holds that function to the brute force."""
    rooms, poses = _story()
    module, seen, answers = surroundings.Surroundings(_parts(rooms, 0, device)), [], []
    for t in range(_STEPS):
        if t == _RESET_AT:
            module.reset(torch.tensor(_RESET, device=device))
        parts, (body, camera) = _parts(rooms, t, device), _poses(poses[:, t], device)
        places, part = _outlines(parts)
        seen.append(surroundings.points_in_view(camera, places, part, parts).cpu().numpy())
        distance, since = (a.cpu().numpy() for a in module.update(parts, body, camera))
        away = (places - body[:, None, :2]).norm(dim=-1).cpu().numpy()
        for n in range(_ENVS):
            nearest = _nearest(rooms[n][t], poses[n, t, :2], poses[n, t, 2])
            assert (distance[n] >= nearest - 3e-3).all(), "nothing is as near as the module says"
            # Nearer than 0.2 m a sector is narrower than the spacing, and may hold no point. Nor may one that only the
            # edge of a disc enters, between two of its points: other seeds draw such rooms, this story does not.
            near_enough = distance[n] <= nearest + surroundings.POINT_SPACING_M
            assert near_enough[nearest > 0.2].all(), "a surface is nearer than the module says"
            begun = _RESET_AT if n in _RESET and t >= _RESET_AT else 0
            for d, steps in zip(distance[n], since[n]):
                frames = np.flatnonzero(np.stack(seen[begun:])[:, n, np.abs(away[n] - d) < 1e-6].any(axis=1))
                assert steps == (t - begun - frames[-1] if len(frames) else -1)
        answers.append(since)
    answers = np.stack(answers)
    assert (answers == 0).any() and (answers > 0).any() and (answers == -1).any()


def test_every_point_of_a_room_is_judged_as_by_the_marched_lines():
    """Not only the nearest: also those behind low pieces, under table tops and through gaps, from a tilted camera."""
    rng = np.random.default_rng(8)
    rooms, poses = _story(seed=8)
    poses[:, 0, 3:] = rng.uniform(-0.3, 0.3, (_ENVS, 2))
    parts = _parts(rooms, 0, "cpu")
    world, part = _outlines(parts)
    camera = _poses(poses[:, 0], "cpu")[1]
    # Every lens has a height of its own. The first's is near the middle: taken for every env by mistake, it is too high
    # for some and too low for others, and it takes both to notice the mistake in the tops and in the bottoms.
    camera[:, 2] += torch.linspace(-0.1, 0.1, _ENVS).roll(_ENVS // 2)
    got = surroundings.points_in_view(camera, world, part, parts).numpy()
    part = part.numpy()
    unsure = tried = 0
    for n in range(_ENVS):
        use = np.flatnonzero(rooms[n][0][2][part] & (_BOTTOM[part] < CHASSIS_COLLIDER_TOP))
        assert not np.delete(got[n], use).any()
        own = world[n, use].double().numpy()
        may, must = (_visible(rooms[n][0], poses[n, 0], camera[n, 2].item(), own, part[use], grow)
                     for grow in (-_SLACK, _SLACK))
        assert (must <= got[n, use]).all() and (got[n, use] <= may).all()
        unsure, tried = unsure + (may != must).sum(), tried + may.sum()
    assert tried > 100 and unsure < 0.35 * tried, "the two sizes of the brute force leave too much open"


_TALL, _LOW, _FLAT = (0.0, 1.0), (0.0, 0.25), (0.0, 0.05)
_HALF = 0.1


def _blocks(blocks):
    """One room of square blocks, each given by how far ahead its near side is, how far left, and its bottom and top."""
    x, y, levels = zip(*blocks)
    n = len(blocks)
    return surroundings.Parts(
        xy=torch.stack([torch.tensor(x) + _HALF, torch.tensor(y)], -1)[None],
        axis=torch.tensor([1.0, 0.0]).expand(1, n, 2),
        bottom=torch.tensor([low for low, _ in levels])[None],
        top=torch.tensor([high for _, high in levels])[None],
        standing=torch.ones(1, n, dtype=torch.bool),
        half=torch.full((n, 2), _HALF),
        is_round=torch.zeros(n, dtype=torch.bool),
    )


@pytest.mark.parametrize("shown, what, side, others, pitch", [
    # what: how far ahead of the lens its near side is, how far to the left, and its bottom and top; the others likewise
    (True, (2.0, 0.0, _TALL), "near", [(1.0, 0.0, _LOW)], 0.0),
    (True, (2.0, 0.0, _TALL), "near", [(1.0, 0.0, (0.35, 1.5))], 0.0),
    (False, (2.0, 0.0, _LOW), "near", [(1.0, 0.0, (0.0, 0.29))], 0.0),
    (False, (2.0, 0.0, _TALL), "near", [(1.0, 0.0, (0.0, 0.3)), (1.0, 0.0, (0.3, 1.5))], 0.0),
    (False, (2.0, 0.0, (0.0, 0.12)), "near", [(1.0, 0.0, (0.0, 0.2))], 0.0),  # by the far edge of the other's top
    (False, (2.0, 0.0, (0.0, 0.49)), "near", [(1.0, 0.0, (0.0, 0.4))], 0.0),  # by the near edge of a taller one's
    (False, (2.0, 0.0, _TALL), "near", [(1.0, 0.0, (0.0, 0.3)), (1.0, 0.0, (0.302, 1.5))], 0.0),  # less than a pixel
    # Between a low one and a raised one: by the far edge of the raised one's bottom above the lens, by the near below
    (False, (2.0, 0.0, _TALL), "near", [(0.5, 0.0, (0.0, 0.322)), (1.0, 0.0, (0.35, 1.5))], 0.0),
    (False, (2.0, 0.0, _TALL), "near", [(0.5, 0.0, (0.0, 0.235)), (1.0, 0.0, (0.2, 1.0))], 0.0),
    (False, (0.2, 0.0, _TALL), "near", [], 0.0),  # nearer than the least depth
    (True, (2.0, 0.0, _LOW), "far", [], 0.0),  # its upper edge shows over its top
    (True, (5.5, 3.9, _TALL), "near", [], 0.0),  # the limit is on the depth, not on the distance
    (False, (6.1, 4.3, _TALL), "near", [], 0.0),
    (True, (2.0, 1.85, _TALL), "near", [], 0.0),
    (False, (2.0, 1.93, _TALL), "near", [], 0.0),  # in the image, but outside the right imager's
    (False, (0.4, 0.0, _FLAT), "near", [], 0.0),  # under the image
    (True, (0.4, 0.0, _FLAT), "near", [], 0.2),  # a camera that looks down
])
def test_what_the_camera_shows(shown, what, side, others, pitch):
    parts = _blocks([what, *others])
    points, part = surroundings.outline_points(parts.half, parts.is_round)
    _, camera = _poses(np.array([(-CAMERA_OFFSET_X, 0.0, 0.0, pitch, 0.0)]), "cpu")
    seen = surroundings.points_in_view(camera, parts.xy[:, part] + points, part, parts)[0]
    middle = torch.tensor([-_HALF if side == "near" else _HALF, 0.0])
    point = torch.where(part == 0, (points - middle).norm(dim=-1), torch.inf).argmin()
    assert seen[point].item() is shown


# --- what is read from the env ---------------------------------------------------------------------------------------


class _Scene(dict):
    env_origins = torch.tensor([[0.0, 0.0, 0.0], [30.0, -15.0, 0.5], [-15.0, 45.0, 0.0], [15.0, 15.0, 0.25]])


class _Collection:
    def __init__(self):
        self.poses = torch.zeros(4, NUM_OBJECTS, 7)
        self.data = SimpleNamespace(body_link_pose_w=wp.from_torch(self.poses))

    def write_body_link_pose_to_sim_index(self, body_poses, env_ids, body_ids):
        self.poses[env_ids] = body_poses

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        pass


def test_the_parts_are_the_generated_rooms():
    """Every outline lies in cells that the generator's own raster marks, and no cell inside the walls is marked without
    a part in it, until every body of the catalogue has stood."""
    env = SimpleNamespace(num_envs=4, device="cpu", scene=_Scene(room_primitives=_Collection(), ceiling=_Collection()))
    env._proc_room_difficulty = torch.tensor([4, 5, 6, 7])
    centre = (torch.arange(GRID_SIZE) + 0.5) * GRID_RES - GRID_SIZE * GRID_RES / 2.0
    stood = torch.zeros(NUM_OBJECTS, dtype=torch.bool)
    for seed in range(12):
        torch.manual_seed(seed)
        generate_proc_room(env, torch.arange(4), **_env_cfg._GENERATE_PROC_ROOM.params)
        stood |= env._proc_room_active_mask.any(dim=0)
        parts = surroundings.room_parts(env)
        parts = parts._replace(xy=parts.xy - env.scene.env_origins[:, None, :2])

        places, part = _outlines(parts._replace(half=parts.half - 1e-3))
        cell = ((places + GRID_SIZE * GRID_RES / 2.0) / GRID_RES).floor().long()
        env_ids, point = parts.standing[:, part].nonzero(as_tuple=True)
        assert env._proc_room_occupancy[env_ids, cell[env_ids, point, 0], cell[env_ids, point, 1]].all()

        walls = (parts.xy.abs() * parts.standing[..., None])[:, :SLOTS[WALLS[-1].name].stop].amax(dim=1) - 1e-3
        inside = (centre.abs() < walls[:, :1])[:, :, None] & (centre.abs() < walls[:, 1:])[:, None]
        env_ids, row, column = (env._proc_room_occupancy & inside).nonzero(as_tuple=True)
        dx, dy = (torch.stack([centre[row], centre[column]], dim=-1)[:, None] - parts.xy[env_ids]).unbind(-1)
        c, s = parts.axis[env_ids].unbind(-1)
        beyond = torch.stack([(c * dx + s * dy).abs(), (c * dy - s * dx).abs()], dim=-1) - parts.half
        gap = torch.where(parts.is_round, torch.hypot(dx, dy) - parts.half[:, 0], beyond.clamp(min=0.0).norm(dim=-1))
        gap[~parts.standing[env_ids]] = torch.inf
        assert len(row) > 100 and (gap.amin(dim=1) <= GRID_RES * math.sqrt(0.5) + 1e-4).all()
    assert stood.all()


def _furnished(*placed):
    """The parts of a room with these pieces of the catalogue, each by name, the sides of its box, and how far ahead of
    the robot and how far left it stands, its width across the robot's view. The env's floor is at 0.5 m."""
    poses, standing = torch.zeros(1, NUM_OBJECTS, 7), torch.zeros(1, NUM_OBJECTS, dtype=torch.bool)
    for name, sides, ahead, left in placed:
        slots = FORM_SLOTS[name][0]
        form, = (piece.forms[0] for piece in PIECES if piece.name == name)
        poses[0, slots] = torch.tensor(_part_poses(form, sides, ahead, left, math.pi / 2.0))
        standing[0, slots] = True
    poses[..., 2] += 0.5
    scene = _Scene(room_primitives=SimpleNamespace(data=SimpleNamespace(body_link_pose_w=wp.from_torch(poses))))
    scene.env_origins = torch.tensor([[0.0, 0.0, 0.5]])
    return surroundings.room_parts(SimpleNamespace(device="cpu", scene=scene, _proc_room_active_mask=standing))


def test_a_tables_legs_end_at_the_floor_and_show_what_stands_behind_them():
    parts = _furnished(("furn_table_0", (1.4, 0.8, 0.75), 1.5, 0.0), ("clutter_box_0", (0.3, 0.3, 0.3), 2.75, 0.0))
    top_and_legs = FORM_SLOTS["furn_table_0"][0]  # two plates, and four legs that are longer than this table is high
    assert parts.bottom[0, top_and_legs].tolist() == pytest.approx([0.65] * 2 + [0.0] * 4, abs=1e-5)
    assert parts.top[0, top_and_legs].tolist() == pytest.approx([0.75] * 6, abs=1e-5)
    around = surroundings.Surroundings(parts).update(parts, *_poses(np.zeros((1, 5)), "cpu"))
    # Between the legs the box is nearest and shows: the top is out of the body's reach, and of the line of sight.
    assert (around.range_m[0, [22, 23, 0, 1]] < 2.0).tolist() == [True, False, False, True]
    assert around.steps_since_shown[0, [23, 0]].tolist() == [0, 0]


def _turn(axis, angle):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    turn = np.eye(3)
    turn[i, i] = turn[j, j] = math.cos(angle)
    turn[i, j], turn[j, i] = -math.sin(angle), math.sin(angle)
    return turn


def test_the_camera_pose_follows_the_body_and_the_mount():
    """The measured mount rides the body. A stored mount yaw of +3 degrees turns the housing by -3 degrees about its own
    upright, and a translation moves the lens."""
    yaw = torch.tensor([0.0, 1.0, -2.5, 3.0])
    at = _Scene.env_origins + torch.tensor([1.0, 2.0, WHEEL_RADIUS])
    body = torch.cat([at, quat_from_euler_xyz(yaw * 0, yaw * 0, yaw)], -1)
    robot = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=wp.from_torch(body)))
    env = SimpleNamespace(scene=_Scene(robot=robot))
    offset = torch.tensor([0.0, 0.0, math.radians(3.0), 0.0])
    env._d555_mount_quat = quat_from_euler_xyz(offset * 0, offset * 0, offset)
    env._d555_mount_translation = torch.tensor([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.02]])
    pose = surroundings.camera_pose(env)
    axes = matrix_from_quat(pose[:, 3:]).numpy()
    mount = _turn(2, CAMERA_YAW) @ _turn(1, CAMERA_PITCH) @ _turn(0, CAMERA_ROLL)
    for n in range(4):
        ahead, left, up = (_turn(2, yaw[n]) @ mount @ _turn(2, -offset[n])).T
        np.testing.assert_allclose(axes[n].T, [-left, -up, ahead], atol=1e-5)
        lens = _turn(2, yaw[n]) @ (np.array(D555_CAMERA_OFFSET) + env._d555_mount_translation[n].numpy())
        np.testing.assert_allclose(pose[n, :2], at[n, :2] + lens[:2], atol=1e-5)
        assert pose[n, 2].item() == pytest.approx(WHEEL_RADIUS + lens[2], abs=1e-5), "over the env's own floor"


def test_the_body_heights_are_the_colliders():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    from strafer_lab.assets.strafer import STRAFER_CFG

    stage = Usd.Stage.Open(str(STRAFER_CFG.spawn.usd_path))
    box, = (p for p in stage.Traverse(Usd.PrimAllPrimsPredicate) if p.GetName() == "collision_box")
    centre, half = (next(op.Get()[2] for op in UsdGeom.Xformable(box).GetOrderedXformOps() if op.GetOpType() == kind)
                    for kind in (UsdGeom.XformOp.TypeTranslate, UsdGeom.XformOp.TypeScale))
    # body_link rides one wheel radius above the floor
    assert WHEEL_RADIUS + centre - half == pytest.approx(CHASSIS_GROUND_CLEARANCE, abs=1e-6)
    assert WHEEL_RADIUS + centre + half == pytest.approx(CHASSIS_COLLIDER_TOP, abs=1e-6)


# --- the term in the observation manager ------------------------------------------------------------------------------


def _robot_at(env, env_ids, xy, yaw):
    env.body[env_ids, :2] = xy
    env.body[env_ids, 3:] = quat_from_euler_xyz(yaw * 0, yaw * 0, yaw)


def test_the_term_judges_each_frame_from_where_it_was_rendered():
    """Isaac Lab's own observation manager, with resets, holds and delays. The picture is the number of the step it was
    rendered in, so the frame in the policy's hands names the pose a second history is kept with."""
    torch.manual_seed(2)
    noise = get_depth_noise(ROBUST_TRAINING_CONTRACT).replace(
        height=1, width=9, disparity_noise_px=0.0, disparity_noise_px_range=None, hole_probability=0.0, max_range=1e3)
    policy, truth = ObservationGroupCfg(enable_corruption=True), _env_cfg.SurroundingsCfg()
    policy.depth_image = ObservationTermCfg(func=lambda env: env.picture, noise=noise)

    env = SimpleNamespace(num_envs=4, device="cpu", scene=_Scene(room_primitives=_Collection(), ceiling=_Collection()))
    env.sim = SimpleNamespace(is_playing=lambda: True)
    env.picture, env.body = torch.ones(4, 9), torch.zeros(4, 7)
    env.body[:, 2:] = torch.tensor([WHEEL_RADIUS, 0.0, 0.0, 0.0, 1.0])
    env.scene["robot"] = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=wp.from_torch(env.body)))
    env._d555_mount_quat = quat_from_euler_xyz(*(0.03 * torch.randn(3, 4)))
    env._proc_room_difficulty = torch.tensor([4, 5, 6, 7])
    # As in the environment: the managers are made before the first room is.
    env.observation_manager = manager = ObservationManager(SimpleNamespace(policy=policy, surroundings=truth), env)
    assert manager.group_obs_dim["surroundings"] == (48,)
    with pytest.raises(AttributeError):  # a reset without a room is an error, not a room without walls
        manager.reset(torch.arange(4))

    poses, late, since = [], [], []
    for step in range(200):
        yaw = 2.0 * torch.atan2(env.body[:, 5], env.body[:, 6]) + 0.1 * torch.rand(4)
        _robot_at(env, slice(None), env.body[:, :2] + 0.03 * torch.stack([yaw.cos(), yaw.sin()], -1), yaw)
        new = torch.rand(4) < (0.1 if step else 1.0)
        ids = new.nonzero()[:, 0]
        if len(ids):
            generate_proc_room(env, ids, **_env_cfg._GENERATE_PROC_ROOM.params)
            spawn = env._proc_room_robot_spawn_pts[ids, 0] + env.scene.env_origins[ids, :2]
            _robot_at(env, ids, spawn, 6.0 * torch.rand(len(ids)))
            manager.reset(ids)
        env.picture = torch.full((4, 9), 1.0 + step)
        poses.append(surroundings.camera_pose(env))
        out = manager.compute(update_history=True)

        parts = surroundings.room_parts(env)
        history = surroundings.Surroundings(parts) if step == 0 else history
        history.reset(ids)
        shown_in = out["policy"][:, 0].long() - 1
        around = history.update(parts, env.body, torch.stack(poses)[shown_in, torch.arange(4)])
        assert torch.equal(out["surroundings"][:, :24], around.range_m.clamp(max=DEPTH_MAX))
        assert torch.equal(out["surroundings"][:, 24:], around.steps_since_shown.float())
        late.append(step - shown_in)
        since.append(around.steps_since_shown)
    since = torch.stack(since)
    assert torch.stack(late).max() >= 2, "the pictures come late"
    assert (since == 0).any() and (since > 0).any() and (since == -1).any()


def test_the_truth_rides_every_composition_that_trains_on_depth():
    """After the policy's group, whose frame it judges, on the configuration as it is built. No other composition
    carries it: the others have no such room, no picture to judge, or, on the bridge, no training."""
    carry, others = [], []
    for name in sorted(n for n in dir(composed_env_cfg) if n.startswith("StraferNavCfg_")):
        cls = getattr(composed_env_cfg, name)
        kind = next(f.default_factory().kind for f in dataclasses.fields(cls) if f.name == "scene_source")
        if kind == "infinigen":
            continue  # reads the scene corpus at construction; composed by the same root
        cfg = cls()
        groups = list(cfg.observations.__dict__)
        wanted = name.startswith("StraferNavCfg_RLDepth")
        assert groups == ["policy", "critic"] + ["surroundings"] * wanted, name
        (carry if wanted else others).append(name)
    assert len(carry) == 8 and {"StraferNavCfg_BridgeAutonomy_ProcRoom", "StraferNavCfg_RLNoCam"} <= set(others)


def test_an_evaluation_without_corruption_leaves_the_truth_out():
    """The manager then drops the depth term's noise model, and the truth's first reset would ask it for its frame."""
    main = ast.parse(inspect.getsource(eval_cadence_emulation.main))
    block, = (node for node in ast.walk(main)
              if isinstance(node, ast.If) and ast.unparse(node.test) == "args.disable_obs_corruption")
    for name in sorted(n for n in dir(composed_env_cfg) if n.startswith("StraferNavCfg_RL")):
        cfg = getattr(composed_env_cfg, name)()
        exec(compile(ast.Module(block.body, []), "<main>", "exec"), {"env_cfg": cfg})
        assert not cfg.observations.policy.enable_corruption and cfg.observations.surroundings is None, name
