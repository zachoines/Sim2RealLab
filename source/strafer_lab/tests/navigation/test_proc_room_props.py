# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""CPU tests of the pieces: how their parts hold together, where they stand, how they are parked and charged.

They read the lists, so they check a new kind too, by the rules that the records in ``proc_room_pieces.py`` state.

No Kit / GPU. Run with the pure-Python lab tests.
"""
from __future__ import annotations

import itertools
import math
import random
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from strafer_lab.tasks.navigation import strafer_env_cfg as _env_cfg
from strafer_lab.tasks.navigation.mdp import proc_room
from strafer_lab.tasks.navigation.mdp.proc_room import (
    BODIES,
    CLUTTER,
    COLUMNS,
    FORM_SLOTS,
    FURNITURE,
    LEVEL_OBJECTS,
    NUM_OBJECTS,
    OUTLINE_PIECE,
    OUTLINE_SIZES,
    OUTLINE_SLOT,
    PIECES,
    ROBOT_FRAME_RADIUS,
    SLOTS,
    WALL_HALF_THICKNESS,
    WALLS,
    _inflate_obstacles,
    _moved,
    _overlap,
    _part_poses,
    _rotated_aabb_half_extents,
    _seat,
    _shuffled,
    generate_proc_room,
    outline_poses,
)
from strafer_lab.tasks.navigation.mdp.proc_room_pieces import FREE, WALL, Place
from strafer_lab.tasks.navigation.mdp.rewards import procroom_obstacle_proximity_penalty
from strafer_shared.constants import D555_BASELINE_M

LISTED = FURNITURE + COLUMNS + CLUTTER


class _Entity:
    def write_body_link_pose_to_sim_index(self, body_poses, env_ids, body_ids):
        self.poses = body_poses.clone()

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        pass


class _Scene(dict):
    env_origins = torch.zeros(256, 3)


def _run(num_envs=64, difficulty=7, seed=20261224, **overrides):
    """The bodies' poses, which of them stand, and the env with the rest of what the generator keeps."""
    torch.manual_seed(seed)
    env = SimpleNamespace(num_envs=num_envs, device="cpu", scene=_Scene(room_primitives=_Entity(), ceiling=_Entity()))
    env._proc_room_difficulty = torch.full((num_envs,), difficulty, dtype=torch.long)
    generate_proc_room(env, torch.arange(num_envs), **{**_env_cfg._GENERATE_PROC_ROOM.params, **overrides})
    return env.scene["room_primitives"].poses, env._proc_room_active_mask, env


def _wall_faces(poses, active):
    """(B, 2) how far each room's inner wall faces lie from its centre, along x and y."""
    walls = slice(SLOTS[WALLS[-1].name].stop)
    return (poses[:, walls, :2].abs() * active[:, walls, None]).amax(1) - WALL_HALF_THICKNESS


@pytest.fixture(scope="module")
def rooms():
    """1,024 full rooms: their body poses and the bodies that stand."""
    poses, active, _ = zip(*(_run(num_envs=256, seed=seed) for seed in range(4)))
    return torch.cat(poses), torch.cat(active)


@pytest.fixture(scope="module")
def standing(rooms):
    """By name, a row for each time a piece stands: its form's number, its box, its yaw, the hands (1, or -1 mirrored)
    that its parts agree with, the places it fits, and the hosts in the room. All read back from the poses."""
    rows = {piece.name: [] for piece in LISTED}
    for poses, active, faces in zip(rooms[0].double(), rooms[1], _wall_faces(*rooms).tolist()):
        inner = [2.0 * face for face in faces]
        hosts = {"room": [(0.0, 0.0, q * math.pi / 2.0, inner if q % 2 == 0 else inner[::-1]) for q in range(4)]}
        for piece in LISTED:
            shown = [slot for slot in range(SLOTS[piece.name].start, SLOTS[piece.name].stop) if active[slot]]
            if not shown:
                continue
            k = [sorted(slots) for slots in FORM_SLOTS[piece.name]].index(shown)  # raises where it shows no whole form
            form, at = piece.forms[k], poses[FORM_SLOTS[piece.name][k]]
            yaw = 2.0 * math.atan2(at[0, 5], at[0, 6])
            half = torch.tensor([part.size for part in form.parts]).double() / 2.0
            own = torch.tensor([_moved(0.0, 0.0, -yaw, *xy) for xy in at[:, :2].tolist()]).double()
            low, high = (own - half[:, :2]).amin(0), (own + half[:, :2]).amax(0)
            x, y = _moved(0.0, 0.0, yaw, *((low + high) / 2.0).tolist())
            box = [*(high - low).tolist(), float((at[:, 2] + half[:, 2]).max())]
            hands = [hand for hand in (1, -1)
                     if (torch.tensor(_part_poses(form, box, x, y, yaw, hand)).double() - at)[:, :3].abs().max() < 1e-3]
            fits = [place for of in piece.places for place in (of, *_ends(of)) if any(
                _fits(place, host, x, y, yaw, box, hand) for host in hosts.get(place.by, ()) for hand in hands)]
            rows[piece.name].append((k, box, yaw, hands, fits, set(hosts)))
            hosts.setdefault(piece.name.rsplit("_", 1)[0], []).append((x, y, yaw, box[:2]))
    return rows


def _ends(place):
    """The place with the first and with the last fifth of its gap."""
    low, high = place.gap
    fifth = (high - low) / 5.0
    return place._replace(gap=(low, low + fifth)), place._replace(gap=(high - fifth, high))


def _fits(place, host, x, y, yaw, box, hand):
    """Whether a piece at (x, y) and ``yaw`` stands by ``host``, (x, y, yaw, its two sides), as ``place`` says."""
    turn = math.degrees(math.remainder(yaw - host[2], 2.0 * math.pi)) * hand
    if not any(place.turn[0] - 0.1 <= turn + full <= place.turn[1] + 0.1 for full in (-360, 0, 360)):
        return False
    u, v = _moved(0.0, 0.0, -host[2], x - host[0], y - host[1])
    half = _rotated_aabb_half_extents(*box[:2], yaw - host[2])
    for at, seat, whole, own in zip((hand * u, v), (place.x, place.y), host[3], half):
        if abs(seat[0]) > 1:
            ends = [math.copysign(whole / 2.0 + own + gap, seat[0]) for gap in place.gap]
        else:
            gaps = place.gap if place.by == "room" else (0.0,)
            ends = [end * (whole / 2.0 - own - gap) for end in seat for gap in gaps]
        if not min(ends) - 2e-3 <= at <= max(ends) + 2e-3:
            return False
    return True


# --- what the lists say -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("form", [
    pytest.param(form, id=f"{piece.name}-{k}") for piece in PIECES for k, form in enumerate(piece.forms)
])
def test_a_form_is_sound_over_its_whole_range(form):
    half = torch.tensor([part.size for part in form.parts]) / 2.0
    assert 2.0 * half.min() >= D555_BASELINE_M
    for part in form.parts:  # its outlines reach as far as the part does
        for whole, *outlines in zip(part.size, *((zip(outline.at, outline.size)) for outline in part.footprint)):
            ends = [_seat(at, whole, own) + side * own / 2.0 for at, own in outlines for side in (-1, 1)]
            assert (min(ends), max(ends)) == pytest.approx((-whole / 2.0, whole / 2.0), abs=1e-6)
    joined = []
    for box in itertools.product(*form.size[:2], torch.linspace(*form.size[2], 11).tolist()):
        at = torch.tensor(_part_poses(form, box, 0.0, 0.0, 0.0))[:, :3]
        low, high = at - half, at + half
        # The parts fill the box from side to side and reach its top, and what is highest is not at the front.
        assert high.amax(0).tolist() == pytest.approx([box[0] / 2.0, box[1] / 2.0, box[2]], abs=1e-6)
        assert low.amin(0)[:2].tolist() == pytest.approx([-box[0] / 2.0, -box[1] / 2.0], abs=1e-6)
        assert at[high[:, 2] >= box[2] - 1e-6, 1].mean() >= -1e-6
        # Each part stands on the floor, or in it, or touches one that does, if need be over others.
        floor = low[:, 2] <= 1e-6
        touch = ((low[:, None] <= high + 1e-6) & (low <= high[:, None] + 1e-6)).all(-1)
        for _ in form.parts:
            touch = (touch.float() @ touch.float()) > 0
        assert touch[:, floor].any(1).all()
        joined.append(touch)
        # No underside hangs where the real camera would meet it, unless it ends within a part that stands on the floor.
        within = ((low[:, None, :2] >= low[:, :2] - 1e-6) & (high[:, None, :2] <= high[:, :2] + 1e-6)).all(-1)
        within &= floor & (high[:, 2] >= low[:, None, 2])
        assert ((low[:, 2] <= 0.2 + 1e-6) | (low[:, 2] >= 0.35 - 1e-6) | within.any(1)).all()
    assert all(torch.equal(touch, joined[0]) for touch in joined), "parts that touch at one size come apart at another"


def test_a_mirrored_form_is_the_form_seen_in_a_mirror():
    for form in (form for piece in FURNITURE for form in piece.forms):
        box = [high for _, high in form.size]
        plain, mirrored = (torch.tensor(_part_poses(form, box, 0.0, 0.0, 0.0, side)) for side in (1, -1))
        assert torch.equal(plain[:, 0], -mirrored[:, 0]) and torch.equal(plain[:, 1:], mirrored[:, 1:])


def test_the_places_can_be_taken():
    """The generator takes the lists at their word: a place that breaks these rules is never taken, or stops the run."""
    earlier = {"room"}
    for piece in LISTED:
        assert piece.places and min(piece.often, *piece.places.values()) > 0, f"{piece.name}: a weight must be above 0"
        for place in piece.places:
            assert place.by in earlier, f"{piece.name}: no kind {place.by} stands earlier in the list"
            outside = [seat for seat in (place.x, place.y) if seat in ((2, 2), (-2, -2))]
            assert all(seat in outside or max(map(abs, seat)) <= 1 for seat in (place.x, place.y)), piece.name
            assert bool(outside) == (place.by != "room"), f"{piece.name}: outside of another piece, inside the room"
        earlier.add(piece.name.rsplit("_", 1)[0])


def test_a_kind_comes_in_several_sizes():
    kinds = {}
    for piece in LISTED:
        kinds.setdefault(piece.name.rsplit("_", 1)[0], []).extend(form.size for form in piece.forms)
    for kind, sizes in kinds.items():
        footprints = {ends for width, depth, _ in sizes for ends in itertools.product(width, depth)}
        heights = {end for *_, height in sizes for end in height}
        assert min(len(footprints), len(heights)) > 1, f"{kind}: one footprint or one height"


def test_a_piece_finds_its_place_in_the_smallest_room():
    """4 m a side, less the walls. A larger one would stand nearer to them than its place says, or be tried in vain."""
    for piece in LISTED:
        for form, place in itertools.product(piece.forms, piece.places):
            width, depth = (high for _, high in form.size[:2])
            across = max(width, depth) if place.turn == (0, 0) else math.hypot(width, depth)
            assert place.by != "room" or across + 2.0 * place.gap[1] <= 4.0 - 2.0 * WALL_HALF_THICKNESS, piece.name


# --- what the rooms show ----------------------------------------------------------------------------------------------


def test_a_piece_stands_where_one_of_its_places_says(standing):
    astray = {name: sum(not fits for *_, fits, _ in rows) for name, rows in standing.items()}
    assert not any(astray.values()), astray


def test_forms_sides_places_and_sizes_come_as_often_as_they_say(standing):
    """Within five standard errors. A place only at least, and at 0.65 of its chance, as a full wall sends a piece on to
    the next one."""
    def near(count, chance, n):
        return abs(count - chance * n) <= 5.0 * math.sqrt(n * chance * (1.0 - chance))

    for piece in LISTED:
        rows = standing[piece.name]
        for k, form in enumerate(piece.forms):
            mine = [box for form_k, box, *_ in rows if form_k == k]
            assert near(len(mine), 1.0 / len(piece.forms), len(rows)), (piece.name, k)
            for axis, (low, high) in enumerate(form.size):
                least, most = min(box[axis] for box in mine), max(box[axis] for box in mine)
                fifth = (high - low) / 5.0
                assert low - 1e-3 <= least <= low + fifth + 1e-3, (piece.name, k, axis)
                assert high - fifth - 1e-3 <= most <= high + 1e-3, (piece.name, k, axis)
        for place, chance in piece.places.items():
            one_handed = [hands[0] for *_, hands, fits, _ in rows if place in fits and len(hands) == 1]
            assert near(one_handed.count(1), 0.5, len(one_handed)), (piece.name, place)
            there = [place in fits for *_, fits, hosts in rows if place.by in hosts]
            asked = 0.65 * chance / sum(piece.places.values()) * len(there)
            assert sum(there) >= asked - 5.0 * math.sqrt(asked), (piece.name, place)
            assert all(any(end in fits for *_, fits, _ in rows) for end in _ends(place)), (piece.name, place)
            if place.turn[0] != place.turn[1]:  # most of those that stand nowhere else are at an angle to the walls
                angles = [abs(math.remainder(yaw, math.pi / 2.0)) for _, _, yaw, _, fits, _ in rows
                          if set(piece.places).intersection(fits) == {place}]
                assert sorted(angles)[len(angles) // 2] > 0.05, (piece.name, place)


def test_a_piece_comes_as_often_as_it_says(standing):
    """Nearly all that are drawn stand, and a rare one stands less often than the others."""
    for pieces, tried in zip((FURNITURE, COLUMNS, CLUTTER), LEVEL_OBJECTS[7]):
        count = {piece.name: len(standing[piece.name]) for piece in pieces}
        assert sum(count.values()) > 0.95 * 1024 * tried
        rate = [count[piece.name] / piece.often for piece in pieces]
        assert max(rate) < 1.7 * min(rate)


def test_a_key_comes_first_as_often_as_its_weight_says():
    """Over 10,000 orders its share lies within an alpha = 1e-6 band of its weight's (half-width 0.015). A true share
    0.03 away falls inside it with probability below 1e-5."""
    rng, n, share = random.Random(20261225), 10_000, 0.9
    first = sum(_shuffled({"beside": 9, "elsewhere": 1}, rng)[0] == "beside" for _ in range(n))
    assert abs(first / n - share) <= 4.891638 * math.sqrt(share * (1.0 - share) / n), first


def test_a_piece_goes_to_its_next_place_where_the_first_is_full(monkeypatch):
    """The heaviest place has no room for it. The lightest, where it would stand at an angle, is always drawn last."""
    nowhere = Place(x=(0, 0), y=(1, 1), gap=(9, 9))
    shelf = next(piece for piece in FURNITURE if piece.name == "furn_shelf_0")
    shelf = shelf._replace(places={FREE: 1e-9, WALL: 1, nowhere: 1e9})
    monkeypatch.setattr(proc_room, "FURNITURE", [shelf])
    poses, active, _ = _run()
    assert active[:, SLOTS[shelf.name]].all()
    yaw = 2.0 * torch.atan2(*poses[:, SLOTS[shelf.name], 5:].unbind(-1))
    assert (2.0 * yaw).sin().abs().max() < 1e-3


def test_a_box_beside_a_turned_one_does_not_meet_it():
    for yaw, turn in itertools.product((0.0, 0.4, 2.0), (0.0, 0.7)):
        table, touching = (0.3, -0.2, yaw, (1.5, 0.8)), 0.4 + _rotated_aabb_half_extents(1.0, 0.4, turn)[1]
        for gap in (0.05, -0.05):
            bench = (*_moved(0.3, -0.2, yaw, 0.1, touching + gap), yaw + turn, (1.0, 0.4))
            assert _overlap(table, bench) == _overlap(bench, table) == (gap < 0)


def test_no_piece_overlaps_another_or_reaches_into_a_wall(rooms):
    """Of any two outlines of two pieces a side of one keeps them apart. A disc counts as the square at its body's
    yaw."""
    poses, active = (values[:256] for values in rooms)
    at, (x, y) = outline_poses(poses), (OUTLINE_SIZES / 2.0).unbind(1)
    yaw = 2.0 * torch.atan2(at[..., 5], at[..., 6])
    # Every outline as each frame sees it: the room's own first, then each outline's.
    own = torch.cat([at[..., :2], yaw.unsqueeze(2)], dim=2)
    frame = torch.cat([torch.zeros(len(at), 1, 3), own], dim=1).unsqueeze(2)
    c, s = frame[..., 2].cos(), frame[..., 2].sin()
    dx, dy = (at[:, None, :, :2] - frame[..., :2]).unbind(-1)
    centre = torch.stack([c * dx + s * dy, c * dy - s * dx], dim=-1).abs()
    c, s = (yaw.unsqueeze(1) - frame[..., 2]).cos().abs(), (yaw.unsqueeze(1) - frame[..., 2]).sin().abs()
    half = torch.stack([c * x + s * y, s * x + c * y], dim=-1)
    shown, loose = active[:, OUTLINE_SLOT], OUTLINE_PIECE >= len(WALLS)
    reach = (centre + half)[:, 0] - _wall_faces(poses, active).unsqueeze(1)
    assert reach[shown & loose].max() < 1.1e-3
    apart = ((centre - half)[:, 1:] - torch.stack([x, y], dim=1).unsqueeze(1)).amax(-1)
    meet = torch.maximum(apart, apart.transpose(1, 2)) < -2e-3
    other = (OUTLINE_PIECE.unsqueeze(1) != OUTLINE_PIECE) & loose & loose.unsqueeze(1)
    assert not (meet & other & shown.unsqueeze(1) & shown.unsqueeze(2)).any()


def test_the_walls_close_but_for_the_door(rooms):
    """Along the four sides, corner to corner, a room has one opening, as wide as a door may be."""
    widest = _env_cfg._GENERATE_PROC_ROOM.params["door_width_max"]
    half = torch.tensor([body.size[0] for body in BODIES]) / 2.0
    for at, stands, corner in zip(*rooms, (_wall_faces(*rooms) + WALL_HALF_THICKNESS).tolist()):
        stands = stands & (torch.arange(NUM_OBJECTS) < SLOTS[WALLS[-1].name].stop)
        openings = []
        for axis, end in itertools.product((0, 1), (-1, 1)):
            side = stands & ((at[:, 1 - axis] - end * corner[1 - axis]).abs() < 1e-3)
            low, high = ((at[side, axis] + way * half[side]).sort().values.tolist() for way in (-1, 1))
            assert low[0] > -corner[axis] - 1e-3 and high[-1] < corner[axis] + 1e-3
            openings += [b - a for a, b in zip([-corner[axis], *high], [*low, corner[axis]]) if b - a > 1e-3]
        assert len(openings) == 1 and 0.8 - 1e-3 < openings[0] < widest + 1e-3, openings


def test_the_ladder_takes_whole_pieces_from_the_end_of_the_list(monkeypatch):
    """Rooms of 4 m a side that have to keep 4 m2, without the ladder and with it: clutter goes before columns, columns
    before furniture, a guest before its host. What is kept of the room is that of the pieces left."""
    small = {"num_envs": 32, "span_max": 4.0}
    monkeypatch.setattr(proc_room, "MIN_REACHABLE_CELLS", 400)
    poses, active, env = _run(**small)
    assert torch.equal(env._proc_room_free_space, _inflate_obstacles(env._proc_room_occupancy.float()))
    assert torch.equal(active, poses[..., 2] > -5.0)
    monkeypatch.setattr(proc_room, "MIN_REACHABLE_CELLS", 0)
    _, before, _ = _run(**small)
    stood, left = (
        torch.stack([mask[:, SLOTS[piece.name]].any(1) for piece in LISTED], dim=1) for mask in (before, active)
    )
    assert (stood & ~left)[:, :len(FURNITURE)].any()
    assert torch.equal(left, stood & (stood.cumsum(1) <= left.sum(1, keepdim=True)))
    for i, piece in enumerate(LISTED):
        assert torch.equal(active[:, SLOTS[piece.name]], before[:, SLOTS[piece.name]] & left[:, i:i + 1]), piece.name


def test_every_level_meets_every_piece():
    _, active, _ = _run(num_envs=256, difficulty=4)
    assert all(active[:, SLOTS[piece.name]].any() for piece in LISTED)


# --- the proximity reward ---------------------------------------------------------------------------------------------


def _charge(piece_name, box, robots_xy):
    """The proximity penalty at robot positions around one standing piece at the origin."""
    poses = torch.full((len(robots_xy), NUM_OBJECTS, 7), 100.0)
    poses[..., 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    active = torch.zeros(len(robots_xy), NUM_OBJECTS, dtype=torch.bool)
    piece = next(piece for piece in PIECES if piece.name == piece_name)
    slots = FORM_SLOTS[piece_name][0]
    poses[:, slots] = torch.tensor(_part_poses(piece.forms[0], box, 0.0, 0.0, 0.0))
    active[:, slots] = True
    robot = torch.cat([torch.tensor(robots_xy), torch.zeros(len(robots_xy), 1)], dim=1)
    data = SimpleNamespace(body_link_pose_w=wp.from_torch(poses.contiguous()))
    scene = {"robot": SimpleNamespace(data=SimpleNamespace(root_pos_w=wp.from_torch(robot))),
             "room_primitives": SimpleNamespace(data=data)}
    env = SimpleNamespace(num_envs=len(robots_xy), device="cpu", scene=scene, _proc_room_active_mask=active)
    return procroom_obstacle_proximity_penalty(env)


@pytest.mark.parametrize(("name", "box", "robots", "gaps"), (
    # Beside a leg and the plate above it, off a corner of the top, and too far away.
    ("furn_table_0", (1.2, 0.8, 0.7), [(1.0, 0.35), (0.9, 0.8), (1.3, 0.0)], (0.4, 0.5, 0.7)),
    # A round top: its true rim, where the square around it would be 0.19 m nearer on the diagonal.
    ("furn_round_table_0", (0.9, 0.9, 0.7), [(0.6, 0.6), (0.0, 0.85)], (math.hypot(0.6, 0.6) - 0.45, 0.4)),
))
def test_a_piece_is_charged_once_at_its_nearest_part(name, box, robots, gaps):
    clear = [max(gap - ROBOT_FRAME_RADIUS, 0.0) for gap in gaps]
    want = [math.exp(-c / 0.12) if c < 0.35 else 0.0 for c in clear]
    assert _charge(name, box, robots).tolist() == pytest.approx(want, abs=1e-5)
