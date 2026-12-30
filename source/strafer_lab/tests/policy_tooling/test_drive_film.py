"""A rollout's record and the film of its drives: the round trip, the traced picture against the solids' own equations,
and short films of a made-up room.

No Kit, no GPU needed. Run with the pure-Python lab tests.
"""
import math
import sys
from types import SimpleNamespace

import cv2
import gymnasium as gym
import newton
import numpy as np
import pytest
import torch
import warp as wp

import film_drives
from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz, quat_mul
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from strafer_lab.tasks.navigation.d555_cfg import D555_CAMERA_ROT_ROS
from strafer_lab.tasks.navigation.mdp import surroundings
from strafer_lab.tasks.navigation.mdp.proc_room import NUM_OBJECTS, generate_proc_room
from strafer_lab.tasks.navigation.path_planner import PathCursor
from strafer_lab.tasks.navigation.strafer_env_cfg import _GENERATE_PROC_ROOM
from strafer_lab.tools.drive_record import DriveRecorder, read_drives
from strafer_shared.constants import (
    CAMERA_OFFSET_X, CAMERA_OFFSET_Z, CHASSIS_COLLIDER_TOP, CHASSIS_LENGTH, D555_MEASURED_FX_PX, DEPTH_HEIGHT,
    DEPTH_MAX, DEPTH_WIDTH, PERCEPTION_HEIGHT, TRACK_WIDTH, WHEEL_RADIUS, WHEEL_WIDTH,
)

_DEPTH_TASK, _BLIND_TASK = "Isaac-Strafer-Nav-RLDepth-Subgoal-Robust-v0", "Isaac-Strafer-Nav-RLNoCam-v0"
_TERMS = ["time_out", "sustained_collision", "path_complete"]


# --- the record ------------------------------------------------------------------------------------------------------


class _Body:
    """A scene entity that holds the pose it is given."""

    def __init__(self, *shape):
        self.pose = torch.zeros(*shape, 7)
        self.pose[..., 6] = 1.0
        pose = wp.from_torch(self.pose)
        self.data = SimpleNamespace(body_link_pose_w=pose, root_link_pose_w=pose)
        self.cfg = SimpleNamespace(spawn=SimpleNamespace(surface_offset=-0.05))

    def write_body_link_pose_to_sim_index(self, body_poses, env_ids, body_ids):
        self.pose[env_ids] = body_poses

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        self.pose[env_ids] = root_pose


class _Scene(dict):
    env_origins = torch.tensor([[0.0, 0.0, 0.0], [30.0, -15.0, 0.5], [-15.0, 45.0, 0.0]])


class _Env(gym.Env):
    """Three robots in generated rooms. Each step moves them 0.1 m along x and turns them. Robot 1 ends in the third
    step by a collision and in the seventh at its goal, and as in the real env it is in its next room when step returns.
    """

    num_envs, device, step_dt, spec = 3, "cpu", 1 / 30, SimpleNamespace(id=_DEPTH_TASK)

    def __init__(self, with_path):
        self.scene = _Scene(robot=_Body(3), room_primitives=_Body(3, NUM_OBJECTS), ceiling=_Body(3))
        self._proc_room_difficulty = torch.tensor([4, 5, 7])
        self._d555_mount_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(3, 1)
        self.goal = SimpleNamespace(command=torch.zeros(3, 3))
        if with_path:
            self.goal.path_cursor, self.goal.path_turning = PathCursor(3, 16, "cpu"), torch.zeros(3)
        self.ended, self.steps, self.wheels = torch.zeros(3, 3, dtype=torch.bool), 0, SimpleNamespace()
        self.command_manager = SimpleNamespace(get_term=lambda _: self.goal, get_command=lambda _: self.goal.command)
        self.action_manager = SimpleNamespace(get_term=lambda _: self.wheels)
        self.termination_manager = SimpleNamespace(
            active_terms=_TERMS, get_term=lambda name: self.ended[:, _TERMS.index(name)])
        self.begun, self.kept = [], []
        torch.manual_seed(4)
        self._begin(torch.arange(3))

    def _begin(self, ids):
        generate_proc_room(self, ids, **_GENERATE_PROC_ROOM.params)
        robot, origins = self.scene["robot"].pose, self.scene.env_origins
        robot[ids, :3] = origins[ids] + torch.rand(len(ids), 3)
        for n in ids.tolist():
            path = origins[n, :2] + torch.rand(3 + len(self.begun), 2)
            self.goal.command[n, :2] = path[-1]
            if hasattr(self.goal, "path_cursor"):
                self.goal.path_cursor.set_paths(torch.tensor([n]), [path])
                self.goal.path_turning[n] = len(self.begun)
            parts = surroundings.room_parts(self)
            room = {name: getattr(parts, name)[n].clone() for name in ("axis", "bottom", "top", "standing")}
            self.begun.append((path - origins[n, :2], {
                **room, "xy": parts.xy[n] - origins[n, :2],
                "ceiling": self.scene["ceiling"].pose[n, 2] - origins[n, 2] - 0.05}))

    def step(self, action):
        robot, origins = self.scene["robot"].pose, self.scene.env_origins
        self.wheels.commanded_twist = action * 2.0
        camera = surroundings.camera_pose(self)
        camera[:, :2] -= origins[:, :2]
        self.kept.append(
            (robot[:, :2] - origins[:, :2], self.goal.command[:, :2] - origins[:, :2], action * 2.0, camera))
        robot[:, 0] += 0.1
        robot[:, 3:] = quat_mul(robot[:, 3:], quat_from_euler_xyz(*torch.tensor([[0.0], [0.0], [0.3]])).repeat(3, 1))
        self.steps += 1
        self.ended = torch.zeros(3, 3, dtype=torch.bool)
        if self.steps in (3, 7):
            self.ended[1, 1 if self.steps == 3 else 2] = True
            self._begin(torch.tensor([1]))
        return None, None, None, None, {}


@pytest.mark.parametrize("with_path", [True, False])
def test_the_record_holds_what_the_rollout_did(tmp_path, with_path):
    env = _Env(with_path)
    with pytest.raises(FileNotFoundError):
        DriveRecorder(env, tmp_path / "no_folder" / "drives.npz")
    recorder = DriveRecorder(env, tmp_path / "drives.npz")
    for k in range(7):
        recorder.step(torch.full((3, 3), 0.1 * k))
    recorder.close()
    record = dict(np.load(tmp_path / "drives.npz"))
    drives = read_drives(record)

    # The room that robot 1 got in the last step was never driven in.
    assert [(d.robot, d.steps.start, d.steps.stop, d.ended) for d in drives] == [
        (0, 0, 7, ()), (1, 0, 3, ("sustained_collision",)), (2, 0, 7, ()), (1, 3, 7, ("path_complete",))]
    assert (str(record["task"]), record["step_s"]) == (_DEPTH_TASK, pytest.approx(1 / 30))
    for name, k in (("pose", 0), ("target", 1), ("twist", 2), ("camera", 3)):
        want = torch.stack([kept[k] for kept in env.kept]).numpy()
        np.testing.assert_allclose(record[name][..., : want.shape[-1]], want, atol=1e-5)
    np.testing.assert_allclose(record["pose"][:3, 1, 2], [0.0, 0.3, 0.6], atol=1e-5)
    for drive, (path, room) in zip(drives, env.begun):
        np.testing.assert_allclose(drive.path, path if with_path else path[-1:], atol=1e-5)
        assert drive.turning == (drive.number if with_path else 0)
        for name, value in room.items():
            np.testing.assert_allclose(record[name][drive.number], value, atol=1e-5, err_msg=name)
    assert {name.split("_")[0] for name in record["piece"]} == {"wall", "furn", "clutter"}
    shape = dict(zip(record["piece"], record["shape"]))
    assert [shape[f"clutter_{kind}_0"] for kind in ("box", "cyl", "sphere", "cone", "capsule")] == [
        "box", "cylinder", "sphere", "cone", "capsule"]


# --- the traced picture ----------------------------------------------------------------------------------------------

_HALF, _BOTTOM, _TOP = np.array([0.25, 0.15]), 0.1, 0.9


def _round(p):
    return np.hypot(p[..., 0], p[..., 1])


# How far a point (..., 3) is outside a solid that stands at the origin, negative inside.
_OUTSIDE = {
    "box": lambda p: np.maximum(np.abs(p[..., :2]) - _HALF, np.abs(p[..., 2:] - 0.5) - 0.4).max(-1),
    "cylinder": lambda p: np.maximum(_round(p) - 0.25, np.abs(p[..., 2] - 0.5) - 0.4),
    "cone": lambda p: np.maximum(_round(p) - 0.25 * (_TOP - p[..., 2]) / 0.8, np.abs(p[..., 2] - 0.5) - 0.4),
    "capsule": lambda p: np.hypot(_round(p), np.maximum(np.abs(p[..., 2] - 0.5) - 0.15, 0.0)) - 0.25,
    "sphere": lambda p: np.linalg.norm(p - (0.0, 0.0, 0.5), axis=-1) - 0.25,
}


def _lens(x, y, z, yaw=0.0, pitch=0.0, roll=0.0):
    turn = quat_from_euler_xyz(*torch.tensor([[roll], [pitch], [yaw]]))
    return np.float32([x, y, z]), quat_mul(turn, torch.tensor([D555_CAMERA_ROT_ROS]))[0].numpy()


@pytest.mark.parametrize("shape", _OUTSIDE)
def test_every_ray_ends_on_the_solid_or_the_floor_and_meets_nothing_before(shape):
    builder, turn = newton.ModelBuilder(), 0.5
    film_drives.add_solid(builder, shape, _HALF, *((0.25, 0.75) if shape == "sphere" else (_BOTTOM, _TOP)), "furn_x_0",
                          (2.0, 1.0), (math.cos(turn), math.sin(turn)))
    width, height, focal = 96, 54, 60.0
    position, quaternion = _lens(0.6, 0.2, 0.7, yaw=0.6, pitch=0.15, roll=0.1)
    depth = film_drives.View(builder, width, height, focal).depth(position, quaternion).cpu().numpy()
    u, v = np.meshgrid(np.arange(width) + 0.5 - width / 2, np.arange(height) + 0.5 - height / 2)
    rays = np.stack([u / focal, v / focal, np.ones_like(u)], -1) @ matrix_from_quat(torch.tensor(quaternion)).numpy().T
    # Along each ray to where it ends, or 20 m far where it meets nothing; in the solid's own frame.
    along = np.append(np.linspace(0.0, 0.999, 500), 1.0)[:, None, None, None]
    points = position + along * np.where(depth > 0, depth, 20.0)[..., None] * rays
    floor, points = points[-1, ..., 2], points - (2.0, 1.0, 0.0)
    points[..., :2] = points[..., :2] @ [[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]
    outside = _OUTSIDE[shape](points)
    ends_on = np.abs(outside[-1]) < 1e-4
    assert 100 < ends_on.sum() < 3000
    assert (ends_on | (np.abs(floor) < 1e-4) | (depth == 0)).all()
    assert outside[:-1].min() > -1e-3 and points[:-1, ..., 2].min() > -1e-3
    assert (rays[depth == 0] @ (0.0, 0.0, 1.0) > -0.05).all(), "only what looks up meets nothing"


def test_the_depth_of_a_face_and_of_the_floor_is_along_the_axis():
    builder = newton.ModelBuilder()
    film_drives.add_solid(builder, "box", (0.5, 0.2), 0.0, 0.5, "furn_x_0", (3.0, 0.0))
    depth = film_drives.View(builder, 64, 36, 32.0).depth(*_lens(0.0, 0.0, 0.4)).cpu().numpy()
    np.testing.assert_allclose(depth[18, 30:34], 2.5, atol=1e-5)
    np.testing.assert_allclose(depth[27:, 5], 0.4 * 32.0 / (np.arange(27, 36) + 0.5 - 18.0), rtol=1e-5)


# --- the film --------------------------------------------------------------------------------------------------------


def _record(yaw=(0.3, 0.5, 0.785), task=_DEPTH_TASK, ceiling=-10.0):
    """One drive of three steps in a room of 6 m by 4 m with walls 1.5 m high, a table, a ball and a high shelf."""
    outlines = [  # name, shape, half, centre, bottom, top
        ("wall_a_0", "box", (3.0, 0.075), (0, 2), 0.0, 1.5), ("wall_a_1", "box", (3.0, 0.075), (0, -2), 0.0, 1.5),
        ("wall_b_0", "box", (2.0, 0.075), (3, 0), 0.0, 1.5), ("wall_b_1", "box", (2.0, 0.075), (-3, 0), 0.0, 1.5),
        ("furn_low_table_0", "cylinder", (0.4, 0.4), (1.5, 0.9), 0.4, 0.5),
        ("furn_low_table_0", "box", (0.05, 0.05), (1.5, 0.9), 0.0, 0.45),
        ("clutter_ball_0", "sphere", (0.2, 0.2), (0.2, -0.46), 0.0, 0.4),
        ("furn_shelf_0", "box", (0.15, 0.3), (0.2, 0.3), 1.2, 1.4),
        ("clutter_parked_0", "box", (0.3, 0.3), (0.3, 0.0), 0.0, 0.3),
    ]
    piece, shape, half, xy, bottom, top = zip(*outlines)
    pose = np.float32([(-0.8, 0.0, yaw[0]), (-0.3, 0.0, yaw[1]), (0.2, 0.0, yaw[2])])
    camera = [np.concatenate(_lens(x + CAMERA_OFFSET_X * math.cos(a), y + CAMERA_OFFSET_X * math.sin(a),
                                   WHEEL_RADIUS + CAMERA_OFFSET_Z, a)) for x, y, a in pose]
    per_drive = {"xy": np.float32(xy), "axis": np.float32([(1, 0)] * 2 + [(0, 1)] * 2 + [(1, 0)] * 5),
                 "bottom": np.float32(bottom), "top": np.float32(top),
                 "standing": np.array(["parked" not in name for name in piece])}
    ended = np.zeros((3, 1, 3), bool)
    ended[2, 0, 1] = True
    return {
        "pose": pose[:, None], "camera": np.float32(camera)[:, None],
        "target": np.float32([[(0.5, 0.0)], [(0.7, 0.0)], [(1.0, 0.0)]]),
        "twist": np.float32([[(0.3, 0.4, 0.0)], [(0.3, 0.4, 0.0)], [(0.6, 0.8, 0.0)]]), "ended": ended,
        "robot": np.array([0]), "begun": np.array([0]), "turning": np.float32([0.5]),
        "path": np.float32([(-0.8, 0), (1, 0), (2, 0)]), "path_points": np.array([3]),
        "ceiling": np.float32([ceiling]), **{name: value[None] for name, value in per_drive.items()},
        "half": np.float32(half), "shape": np.array(shape), "piece": np.array(piece), "terms": np.array(_TERMS),
        "task": np.array(task), "step_s": np.array(1 / 30),
    }


def _film(record):
    cfg = load_cfg_from_registry(str(record["task"]), "env_cfg_entry_point")
    return list(film_drives.frames(record, read_drives(record)[0], cfg, "a title"))


def _is(frame, colour, away=25):
    return np.abs(frame.astype(int) - colour).max(-1) < away


def test_a_film_shows_the_robot_the_path_and_the_goal_in_both_views():
    frames = _film(_record())
    assert len(frames) == 3 and {f.shape for f in frames} == {(720, 1280, 3)}
    chase, room_map = frames[-1][:486, :864], frames[-1][64:, 864:]
    # The map: 6.3 m across 392 pixels, the room's centre in the middle, y up.
    scale, (h, w) = 392 / 6.3, room_map.shape[:2]

    def at(x, y, frame=-1):
        return frames[frame][64:, 864:][round(h / 2 - scale * y), round(w / 2 + scale * x)]

    for x, y, colour in ((0.2, 0.0, film_drives.DRIVEN), (1.0, 0.0, film_drives.INK), (1.6, 0.0, film_drives.PATH),
                         (2.0, 0.3, film_drives.GOAL), (1.5, 1.1, film_drives.COLOURS["furn"]),
                         (0.0, 2.0, film_drives.COLOURS["wall"]), (-1.5, 1.0, film_drives.COLOURS["floor"]),
                         (-0.3, 0.0, film_drives.DRIVEN),
                         (0.2, 0.28, film_drives.COLOURS["floor"])):  # beside its nose, under the shelf
        assert _is(at(x, y), colour), (x, y)
    assert _is(at(0.0, 0.0, 0), film_drives.PATH) and _is(at(0.5, 0.0, 0), film_drives.INK)
    rows, columns = np.nonzero(_is(chase, film_drives.DRIVEN))
    assert abs(np.median(columns) - 432) < 60 and abs(np.median(rows) - 243) < 80
    for colour in (film_drives.PATH, film_drives.GOAL, film_drives.INK):
        assert _is(chase, colour).sum() > 30
    # In the first frame the camera has no lag: the middle of the chassis' top is where its geometry puts it.
    down = math.atan2(film_drives.CHASE_UP_M - CHASSIS_COLLIDER_TOP, film_drives.CHASE_BACK_M)
    row = 243 + film_drives.CHASE_FOCAL_PX * math.tan(down - film_drives.CHASE_DOWN_RAD)
    assert _is(frames[0][round(row), 432], film_drives.DRIVEN)
    robot = _is(frames[0][:486, :864], film_drives.DRIVEN)
    assert (robot != robot[:, ::-1]).sum() < 0.02 * robot.sum(), "seen from right behind it"
    speed = [f[575:595, 570:864] for f in frames]
    assert (speed[0] == speed[1]).all() and (speed[1] != speed[2]).any(), "the speed of the step"
    words = [f[600:655, 436:864] for f in frames]
    assert (words[0] == words[1]).all() and (words[1] != words[2]).any(), "only the last frame tells the end"


def test_what_is_higher_than_the_cut_is_cut_or_left_out():
    room = film_drives.View(film_drives.room_solids(_record(), 0, 1.0), 16, 16, 16.0)
    over = {xy: room.depth(*_lens(*xy, 3.0, pitch=math.pi / 2)).cpu().numpy()[8, 8] for xy in ((0, 2), (0.2, 0.4))}
    assert over == {(0, 2): pytest.approx(2.0), (0.2, 0.4): pytest.approx(3.0)}


def test_the_camera_follows_a_heading_past_half_a_turn():
    last = [_film(_record(yaw, _BLIND_TASK))[-1] for yaw in ((3.1, 3.14, -3.1032), (3.1, 3.14, 3.18))]
    assert np.abs(last[0].astype(int) - last[1]).mean() < 0.1


def test_the_depth_picture_is_only_there_for_a_policy_with_a_camera():
    seen, later = (frame[486:, :416] for frame in _film(_record())[::2])
    assert np.abs(seen.astype(int) - later).mean() > 5, "it is what the camera sees now"
    assert seen[-10, 200].sum() > seen[120, 200].sum() > 0, "the floor before the robot is brighter than the wall"
    blind = _film(_record(task=_BLIND_TASK))[0][486:, :416]
    assert (seen != film_drives.PAPER).any(-1).all() and not (blind[:, :15] != film_drives.PAPER).any()


def test_the_depth_picture_is_the_sensors_and_shows_the_ceiling():
    cfg = load_cfg_from_registry(_DEPTH_TASK, "env_cfg_entry_point")
    ceiling, level = 1.8, (0.0, 0.0, 0.0)
    (under, _), (open_, later) = (
        [make(record["camera"][2, 0]) for make in [film_drives.PolicyDepth(record, 0, cfg)] * 2]
        for record in (_record(level, ceiling=ceiling), _record(level)))
    assert under.shape == open_.shape == (DEPTH_HEIGHT, DEPTH_WIDTH)
    wall = under[15:26, 35:45]
    assert abs(np.median(wall) - (3.0 - 0.075 - 0.2 - CAMERA_OFFSET_X)) < 0.15
    assert np.unique(wall).size > 5, "as smooth as no sensor sees it"
    assert (open_ != later).any(), "each picture has its own draw of the noise"
    assert (under[:, 0] == DEPTH_MAX).all(), "a stereo match at the left edge"
    over_the_wall = (ceiling - WHEEL_RADIUS - CAMERA_OFFSET_Z) * D555_MEASURED_FX_PX / (PERCEPTION_HEIGHT / 2 - 4)
    assert abs(np.median(under[0, 20:70]) - over_the_wall) < 0.15 and (open_[0, 20:70] == DEPTH_MAX).all()


def test_the_nearest_piece_is_by_the_robots_sides_and_of_those_it_can_hit():
    record = _record(yaw=(0.0, 0.0, 0.0))
    # The ball's edge is 0.26 m from the robot's middle, and 0.034 m from its wheels; the shelf hangs over the robot.
    piece, away = film_drives.nearest_piece(record, read_drives(record)[0])
    assert piece == "ball" and away == pytest.approx(0.46 - 0.2 - (TRACK_WIDTH + WHEEL_WIDTH) / 2, abs=2e-3)
    # Turned, and with the ball ahead of its right side.
    record["pose"][2, 0] = (0.2 - 0.45, -0.46 + 0.35, 0.6)
    c, s = math.cos(0.6), math.sin(0.6)
    ahead, right = 0.45 * c - 0.35 * s, 0.45 * s + 0.35 * c
    assert ahead < CHASSIS_LENGTH / 2
    piece, away = film_drives.nearest_piece(record, read_drives(record)[0])
    assert piece == "ball" and away == pytest.approx(right - 0.2 - (TRACK_WIDTH + WHEEL_WIDTH) / 2, abs=2e-3)
    record["pose"][2, 0] = (2.6, 0.0, 0.0)
    piece, away = film_drives.nearest_piece(record, read_drives(record)[0])
    assert piece == "wall b" and away == pytest.approx(3.0 - 0.075 - 2.6 - CHASSIS_LENGTH / 2, abs=1e-3)


def test_the_command_lists_the_drives_and_writes_the_film(tmp_path, monkeypatch, capsys):
    record = _record(task=_BLIND_TASK)
    np.savez_compressed(tmp_path / "drives.npz", **record)

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["film_drives.py", str(tmp_path / "drives.npz"), *arguments])
        film_drives.main()
        return capsys.readouterr().out

    steps = ("pose", "camera", "target", "twist", "ended")
    once = ("half", "shape", "piece", "terms", "task", "step_s")
    two = {name: value if name in once else np.concatenate([value, value], int(name in steps))
           for name, value in record.items()}
    np.savez_compressed(tmp_path / "drives.npz", **{**two, "robot": [0, 1], "turning": [0.5, 1.0]})
    assert run().index("drive 1: robot 1, 0.1 s, turning 57°") < run().index("drive 0: robot 0")
    assert "drive 0" not in run("--count", "1") and "drive 0" not in run("--drives", "1")
    np.savez_compressed(tmp_path / "drives.npz", **record)
    listed = run("--ended", "sustained_collision")
    assert "drive 0: robot 0, 0.1 s, turning 29°, ended by sustained_collision" in listed
    with pytest.raises(SystemExit):
        run("--ended", "path_complete")
    run("--drives", "0", "--out", str(tmp_path / "film.mp4"))
    video = cv2.VideoCapture(str(tmp_path / "film.mp4"))
    assert video.get(cv2.CAP_PROP_FPS) == 30 and video.get(cv2.CAP_PROP_FRAME_COUNT) == 3 + 45
    assert video.read()[1].shape == (720, 1280, 3)

    np.savez_compressed(tmp_path / "drives.npz", **{**record, "ended": record["ended"] & False})
    with pytest.raises(SystemExit):
        run()  # a drive that the rollout cut short is shown only by its number
    assert "ended by the end of the record" in run("--drives", "0")
