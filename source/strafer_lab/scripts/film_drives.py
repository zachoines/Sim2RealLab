#!/usr/bin/env python3
"""Redraw drives that ``play_strafer_navigation.py --record`` recorded, as an MP4 and without the simulator.

A frame is one control step: the room from above and behind the robot, a map, the state of the drive and, for a policy
that reads the camera, its depth picture. Newton's camera traces the rays, on a CUDA device where one is visible.

    # The four drives whose paths turn most; with --ended sustained_collision, of those that a collision ended
    $STRAFER_ISAACLAB_PYTHON source/strafer_lab/scripts/film_drives.py logs/drives.npz --out logs/drives.mp4
"""

import argparse
import math
from types import SimpleNamespace

import cv2
import imageio_ffmpeg
import newton
import numpy as np
import torch
import warp as wp
from PIL import Image, ImageDraw, ImageFont

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import strafer_lab  # noqa: F401  (registers the tasks)
from strafer_lab.tasks.navigation.mdp.surroundings import Parts, at_body_height, outline_points
from strafer_lab.tools.drive_record import read_drives
from strafer_shared.constants import (
    CAMERA_HEIGHT, CAMERA_LENGTH, CAMERA_OFFSET_X, CAMERA_OFFSET_Y, CAMERA_OFFSET_Z, CAMERA_WIDTH, CHASSIS_COLLIDER_TOP,
    CHASSIS_GROUND_CLEARANCE, CHASSIS_LENGTH, CHASSIS_WIDTH, D555_MEASURED_FX_PX, DEPTH_HEIGHT, DEPTH_MAX, DEPTH_WIDTH,
    GOAL_ARRIVAL_RADIUS_M, PERCEPTION_HEIGHT, PERCEPTION_WIDTH, TRACK_WIDTH, WHEEL_BASE, WHEEL_RADIUS, WHEEL_WIDTH,
)

WIDTH, HEIGHT, CHASE_W, CHASE_H, MAP_TOP = 1280, 720, 864, 486, 64
CHASE_BACK_M, CHASE_UP_M, CHASE_DOWN_RAD, CHASE_FOCAL_PX = 1.9, 2.35, math.radians(43.0), 560.0
MAP_UP_M = 100.0  # so high that the map shows no side of a wall
MAP_FROM_M = 2.0  # over the floor, and over every solid that is drawn
CUT_M = 1.0  # what is higher would hide the robot
HOLD_S = 1.5  # the end of a drive stands still for so long

INK, SOFT, PAPER = (28, 34, 42), (96, 106, 118), (247, 248, 250)
PATH, DRIVEN, GOAL = (46, 120, 196), (214, 78, 52), (34, 150, 84)
# By the first word of a solid's name, which for a piece is its list in the catalogue.
COLOURS = {"wall": (196, 202, 210), "furn": (176, 142, 104), "clutter": (92, 142, 170), "floor": (236, 232, 224),
           "chassis": DRIVEN, "wheel": INK, "camera": INK}
LIGHT = np.array([0.35, 0.25, 0.9], np.float32)  # about a unit long
ROBOT_HALF = np.array([CHASSIS_LENGTH, TRACK_WIDTH + WHEEL_WIDTH]) / 2.0  # over the wheels


def add_solid(builder, shape, half, bottom, top, name, xy=(0.0, 0.0), axis=(1.0, 0.0), body=-1):
    """One upright solid, its shape by the name that Newton's builder has for it."""
    tall = (top - bottom) / 2.0
    size = {"box": {"hx": half[0], "hy": half[1], "hz": tall}, "sphere": {"radius": half[0]},
            "capsule": {"radius": half[0], "half_height": tall - half[0]}}
    turn = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.atan2(axis[1], axis[0]))
    getattr(builder, f"add_shape_{shape}")(body, wp.transform((*xy, bottom + tall), turn), label=name,
                                           **size.get(shape, {"radius": half[0], "half_height": tall}))


def room_solids(record, number, cut=math.inf):
    """A builder with a drive's room: nothing that hangs over ``cut``, and its boxes and cylinders end there."""
    builder, room = newton.ModelBuilder(), {n: record[n][number] for n in ("xy", "axis", "bottom", "top", "standing")}
    for k in np.flatnonzero(room["standing"] & (room["bottom"] < cut)):
        shape, top = record["shape"][k], room["top"][k]
        add_solid(builder, shape, record["half"][k], room["bottom"][k],
                  min(top, cut) if shape in ("box", "cylinder") else top,
                  record["piece"][k], room["xy"][k], room["axis"][k])
    return builder


def add_robot(builder):
    """The chassis up to its rails, the wheels and the camera: one body, whose origin is on the floor."""
    body, lens = builder.add_body(), WHEEL_RADIUS + CAMERA_OFFSET_Z
    add_solid(builder, "box", (CHASSIS_LENGTH / 2, CHASSIS_WIDTH / 2), CHASSIS_GROUND_CLEARANCE, CHASSIS_COLLIDER_TOP,
              "chassis", body=body)
    add_solid(builder, "box", (CAMERA_LENGTH / 2, CAMERA_WIDTH / 2), lens - CAMERA_HEIGHT / 2, lens + CAMERA_HEIGHT / 2,
              "camera", (CAMERA_OFFSET_X, CAMERA_OFFSET_Y), body=body)
    for xy in ((x * WHEEL_BASE / 2, y * TRACK_WIDTH / 2) for x in (-1, 1) for y in (-1, 1)):
        add_solid(builder, "box", (WHEEL_RADIUS, WHEEL_WIDTH / 2), 0.0, 2 * WHEEL_RADIUS, "wheel", xy, body=body)


class View:
    """What a pinhole camera sees of a builder's solids and the floor under them. Its rays start ``skip_m`` from the
    lens: the tracer tells the faces of a solid apart to a micrometre, which float32 holds for a few metres."""

    def __init__(self, builder, width, height, focal_px, skip_m=0.0):
        self._floor = builder.add_ground_plane(label="floor")
        self._model = builder.finalize()
        self._state = self._model.state()
        newton.geometry.build_bvh_shape(self._model, self._state)
        self._camera = newton.sensors.SensorTiledCamera(self._model)
        self._colours = np.array([COLOURS[name.split("_")[0]] for name in self._model.shape_label], np.float32)
        self._focal_px, self._centre = focal_px, np.array([width, height]) / 2.0
        x, y = np.meshgrid(np.arange(width) + 0.5 - width / 2, np.arange(height) + 0.5 - height / 2)
        # In the optical frame and of length 1: for any other length the tracer's cone is wrong.
        rays = np.stack([x, y, np.full_like(x, focal_px)], axis=-1).astype(np.float32)
        self._rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        self._from_lens = wp.array(np.stack([skip_m * self._rays, self._rays], axis=-2)[None], dtype=wp.vec3f)

    def _trace(self, position, quaternion, *channels):
        make, (height, width) = self._camera.utils, self._rays.shape[:2]
        images = {f"{name}_image": getattr(make, f"create_{name}_image_output")(width, height) for name in channels}
        pose = wp.array(np.float32([[[*position, *quaternion]]]), dtype=wp.transformf)
        self._camera.update(self._state, pose, self._from_lens, **images)
        return [wp.to_torch(image)[0, 0] for image in images.values()]

    def depth(self, position, quaternion):
        """The depth along the optical axis, 0 where nothing is met."""
        return self._trace(position, quaternion, "depth")[0] * wp.to_torch(self._from_lens)[0, :, :, 1, 2]

    def place_robot(self, x, y, yaw):
        turn = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
        self._state.body_q.assign([wp.transform((x, y, 0.0), turn)])
        newton.geometry.refit_bvh_shape(self._model, self._state)

    def picture(self, eye, heading, down):
        """The shaded picture from ``eye``, ``down`` by an angle from ``heading``, and where it shows the floor."""
        ahead = np.array([math.cos(down) * math.cos(heading), math.cos(down) * math.sin(heading), -math.sin(down)])
        right = np.array([math.sin(heading), -math.cos(heading), 0.0])
        self._eye, self._turn = np.array(eye), np.stack([right, np.cross(ahead, right), ahead], axis=1)
        quaternion = wp.quat_from_matrix(wp.mat33(*self._turn.flatten()))
        solid, normal = (a.cpu().numpy() for a in self._trace(eye, quaternion, "shape_index", "normal"))
        image, floor = self._colours[solid], solid == self._floor
        rays = self._rays[floor] @ np.float32(self._turn.T)
        metre = np.floor(np.float32(eye[:2]) - rays[:, :2] * (eye[2] / rays[:, 2:]))
        image[floor] *= 1.0 - 0.035 * (metre.sum(axis=-1, keepdims=True) % 2)
        image *= 0.5 + 0.5 * np.clip(normal @ LIGHT, 0.0, 1.0)[..., None]
        return image, floor

    def mark(self, image, where, points, colour, width):
        """Draws a line along ``points`` on the floor into the last picture, only ``where``; width -1 fills it."""
        seen = (np.c_[points, np.zeros(len(points))] - self._eye) @ self._turn
        pixels = 16.0 * (seen[:, :2] / seen[:, 2:] * self._focal_px + self._centre)  # OpenCV's four fractional bits
        lines = np.stack([pixels[:-1], pixels[1:]], axis=1)[np.minimum(seen[:-1, 2], seen[1:, 2]) > 0.1]
        mask = np.zeros(image.shape[:2], np.uint8)
        if width < 0:
            cv2.fillPoly(mask, [np.int32(pixels)], 255, cv2.LINE_AA, 4)
        else:
            cv2.polylines(mask, list(np.int32(lines)), False, 255, width, cv2.LINE_AA, 4)
        image += (np.float32(colour) - image) * ((mask * where)[..., None] / np.float32(255.0))


class PolicyDepth:
    """The depth picture as the task makes it: the event that draws the sensor's state, then the observation term, on
    what the camera sees of the whole room. Not in it: the delayed and repeated frames, which the observation manager
    adds, and the neighbours' rooms, which the simulated camera sees through a doorway."""

    def __init__(self, record, number, cfg):
        builder, ceiling = room_solids(record, number), record["ceiling"][number]
        if ceiling > 0.0:
            add_solid(builder, "box", np.divide(cfg.scene.ceiling.spawn.size, 2.0), ceiling, ceiling + 0.1, "wall")
        self._view = View(builder, PERCEPTION_WIDTH, PERCEPTION_HEIGHT, D555_MEASURED_FX_PX)
        self._term, self._output = cfg.observations.policy.depth_image, {}
        sensor = SimpleNamespace(data=SimpleNamespace(output=self._output))
        self._env = SimpleNamespace(
            num_envs=1, device=wp.device_to_torch(wp.get_device()), cfg=cfg,
            common_step_counter=None,  # so that the sensor draws anew for each picture
            scene=SimpleNamespace(sensors={self._term.params["sensor_cfg"].name: sensor}))
        draw = cfg.events.randomize_d555_sensor
        draw.func(self._env, None, **draw.params)

    def __call__(self, camera):
        self._output["distance_to_image_plane"] = self._view.depth(camera[:3], camera[3:])[None, ..., None]
        return self._term.func(self._env, **self._term.params).view(DEPTH_HEIGHT, DEPTH_WIDTH).cpu().numpy()


def nearest_piece(record, drive):
    """The piece nearest to the robot's footprint in the drive's last step, of those it can hit, and how far off.

    Worked out from the places, not sensed: the contact sensor names no partner, and the last pose on record is the one
    before the step that ended the drive."""
    room = [torch.from_numpy(record[name][[drive.number]]) for name in ("xy", "axis", "bottom", "top", "standing")]
    parts = Parts(*room, torch.from_numpy(record["half"]), torch.from_numpy(record["shape"] != "box"))
    points, part = outline_points(parts.half, parts.is_round)
    x, y, yaw = record["pose"][drive.steps, drive.robot][-1].tolist()
    (c, s), (u, v) = parts.axis[0, part].unbind(-1), points.unbind(-1)
    offset = parts.xy[0, part] + torch.stack([c * u - s * v, s * u + c * v], dim=-1) - torch.tensor([x, y])
    c, s = math.cos(yaw), math.sin(yaw)
    away = ((offset @ torch.tensor([[c, -s], [s, c]])).abs() - torch.from_numpy(ROBOT_HALF)).clamp(min=0.0).norm(dim=-1)
    point = torch.where(at_body_height(parts)[0, part], away, torch.inf).argmin()
    kind = record["piece"][part[point]].rsplit("_", 1)[0].removeprefix("furn_").removeprefix("clutter_")
    return kind.replace("_", " "), away[point].item()


def frames(record, drive, cfg, title):
    """The drive's frames, one a control step."""
    pose, target, twist, camera = (record[n][drive.steps, drive.robot] for n in ("pose", "target", "twist", "camera"))
    pose = np.column_stack([pose[:, :2], np.unwrap(pose[:, 2])])  # the camera follows the heading past half a turn
    solids = room_solids(record, drive.number, CUT_M)
    add_robot(solids)
    chase = View(solids, CHASE_W, CHASE_H, CHASE_FOCAL_PX)

    walls = record["standing"][drive.number] & np.char.startswith(record["piece"], "wall")
    low, high = (end(record["xy"][drive.number][walls], axis=0) for end in (np.min, np.max))
    size = np.array([WIDTH - CHASE_W, HEIGHT - MAP_TOP])
    scale = ((size - 24) / (high - low + 0.3)).min()  # pixels a metre, for the room with its walls
    plan = View(room_solids(record, drive.number, CUT_M), *size.tolist(), scale * MAP_UP_M, MAP_UP_M - MAP_FROM_M)
    room_map, _ = plan.picture([*(low + high) / 2, MAP_UP_M], math.pi / 2, math.pi / 2)

    depth, eye_w, eye_h = None, 0, HEIGHT - CHASE_H
    note = f"Redrawn from the simulator's record, not filmed. Boxes and\ncolumns are cut at {CUT_M:.0f} m."
    if hasattr(cfg.observations.policy, "depth_image"):
        depth, eye_w = PolicyDepth(record, drive.number, cfg), eye_h * DEPTH_WIDTH // DEPTH_HEIGHT
        note += " Left: the depth picture, remade by\nthe sensor model; black: no depth."

    circle = np.linspace(0.0, 2.0 * np.pi, 40)
    ring = drive.path[-1] + GOAL_ARRIVAL_RADIUS_M * np.stack([np.cos(circle), np.sin(circle)], axis=-1)
    footprint = ROBOT_HALF * [(1, 0), (0.5, 1), (-1, 1), (-1, -1), (0.5, -1)]  # it points ahead
    length = np.linalg.norm(np.diff(drive.path, axis=0), axis=1).sum()
    way = f"{length:.1f} m, turning {math.degrees(drive.turning):.0f}°" if length else "none, only a goal"
    piece, away = nearest_piece(record, drive)
    end = (f"ended by {' and '.join(drive.ended).replace('_', ' ') or 'the end of the record'}",
           f"nearest then: {piece}, {away:.2f} m from the robot")
    at = pose[0]
    for i, (x, y, yaw) in enumerate(pose):
        at = at + (pose[i] - at) * (0.12, 0.12, 0.05)  # the camera lags, or the picture would shake with the robot
        behind = at[:2] - CHASE_BACK_M * np.array([np.cos(at[2]), np.sin(at[2])])
        chase.place_robot(x, y, yaw)
        image, floor = chase.picture([*behind, CHASE_UP_M], at[2], CHASE_DOWN_RAD)
        drawn = room_map.copy()
        for points, colour, width in ((drive.path, PATH, 3), (ring, GOAL, 3), (pose[: i + 1, :2], DRIVEN, 3),
                                      (target[[i, i]], INK, 9)):
            chase.mark(image, floor, points, colour, width)
            plan.mark(drawn, True, points, colour, width)
        turn = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        plan.mark(drawn, True, (x, y) + footprint @ turn, DRIVEN, -1)

        page = np.full((HEIGHT, WIDTH, 3), PAPER, np.uint8)
        page[:CHASE_H, :CHASE_W], page[MAP_TOP:, CHASE_W:] = image, drawn
        if depth:
            metres = depth(camera[i])
            eye = cv2.applyColorMap(np.uint8(40 + 215 * (1.0 - metres / DEPTH_MAX)), cv2.COLORMAP_VIRIDIS)[..., ::-1]
            eye = np.where(metres[..., None] < DEPTH_MAX, eye, 0)
            page[CHASE_H:, :eye_w] = cv2.resize(eye, (eye_w, eye_h), interpolation=cv2.INTER_NEAREST)
        page = Image.fromarray(page)
        state = end if i == len(pose) - 1 else ("driving", "")
        now = f"{way}\n{i * record['step_s']:.1f} s\n{np.hypot(*twist[i, :2]):.2f} m/s"
        for left, top, height, colour, text in (
            (CHASE_W + 12, 8, 18, INK, title),
            (CHASE_W + 12, 36, 13, SOFT, "blue: planned path   red: driven   black dot: where it is sent"),
            (eye_w + 20, 496, 24, INK, f"Drive {drive.number}"),
            (eye_w + 20, 534, 15, SOFT, "path\ntime\ncommanded speed"), (eye_w + 160, 534, 15, INK, now),
            (eye_w + 20, 606, 19, INK, state[0]), (eye_w + 20, 631, 15, INK, state[1]),
            (eye_w + 20, 662, 13, SOFT, note),
        ):
            ImageDraw.Draw(page).text((left, top), text, font=ImageFont.load_default(height), fill=colour, spacing=5)
        yield np.asarray(page)


def main():
    parser = argparse.ArgumentParser(description="Redraw recorded drives as an MP4")
    parser.add_argument("record", help="The .npz that play_strafer_navigation.py --record wrote")
    parser.add_argument("--out", help="The MP4 to write; without it the chosen drives are only listed")
    parser.add_argument("--drives", type=int, nargs="+",
                        help="These drives, by number; the only way to see one that the end of the rollout cut short")
    parser.add_argument("--ended", help="Only drives that this termination term of the task ended")
    parser.add_argument("--count", type=int, default=4, help="How many otherwise, the paths that turn most first")
    parser.add_argument("--title", help="Shown over the map (default: the task's ID)")
    args = parser.parse_args()

    record = dict(np.load(args.record))
    drives = read_drives(record)
    if args.drives:
        chosen = [drives[number] for number in args.drives]
    else:
        ended = [drive for drive in drives if drive.ended and args.ended in (None, *drive.ended)]
        chosen = sorted(ended, key=lambda drive: -drive.turning)[: args.count]
    if not chosen:
        parser.error(f"no such drive among {len(drives)}; the task's terms are {', '.join(record['terms'])}")
    for d in chosen:
        print(f"drive {d.number}: robot {d.robot}, {(d.steps.stop - d.steps.start) * record['step_s']:.1f} s, "
              f"turning {math.degrees(d.turning):.0f}°, ended by {', '.join(d.ended) or 'the end of the record'}")
    if args.out is None:
        return

    task, rate = str(record["task"]), round(1.0 / record["step_s"])
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    video = imageio_ffmpeg.write_frames(args.out, (WIDTH, HEIGHT), fps=rate, quality=7,
                                        output_params=["-movflags", "+faststart"])  # it plays before it is all there
    video.send(None)
    for drive in chosen:
        for frame in frames(record, drive, cfg, args.title or task.removeprefix("Isaac-Strafer-Nav-")):
            video.send(frame)
        for _ in range(round(HOLD_S * rate)):
            video.send(frame)
    video.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
