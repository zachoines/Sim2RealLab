# Copyright (c) 2025, Strafer Lab Project
# SPDX-License-Identifier: BSD-3-Clause

"""What stands around the robot, and whether the policy's camera has shown it: the simulator's truth, for every env.

A training target, never an observation of the policy. The room is a set of upright prisms (:class:`Parts`), read from
its own data; what a camera sees of a neighbour's room through a doorway is not in it. ``Surroundings`` keeps, for
points along every outline, how long ago a frame last showed them. A point is shown when the frame the policy was given
has any height of the surface there in its field, between the sensor's least and greatest depth, with nothing in front.
The field is what both imagers see: the band at the image's left that has no stereo match is out. The sensor's noise and
the stereo shadows beside near surfaces are not modelled, so more counts as shown here than the sensor returns.

Heights are above the env's floor, and quaternions are XYZW.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import torch
import warp as wp

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import combine_frame_transforms, euler_xyz_from_quat, matrix_from_quat

from strafer_shared.constants import (
    CHASSIS_COLLIDER_TOP, CHASSIS_GROUND_CLEARANCE, D555_BASELINE_M, D555_MEASURED_FX_PX, D555_MIN_DEPTH_M, DEPTH_MAX,
    PERCEPTION_HEIGHT, PERCEPTION_WIDTH,
)

from ..d555_cfg import D555_CAMERA_OFFSET, D555_CAMERA_ROT_ROS
from .events import d555_camera_mount_local_quat
from .proc_room import BODIES, OUTLINE_IS_ROUND, OUTLINE_SIZES, OUTLINE_SLOT, outline_poses

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

N_SECTORS = 24  # of 15 degrees, counter-clockwise from straight ahead

POINT_SPACING_M = 0.05
# What a sight line meets nearer than this to its point is the surface itself, or a piece flush with it.
TOUCH_M = 0.01

_BODY_HEIGHTS = torch.tensor([body.size[2] for body in BODIES])


class Parts(NamedTuple):
    """The upright prisms of every env's room, (N, K) where not said otherwise."""

    xy: torch.Tensor  # (N, K, 2) the outline's centre
    axis: torch.Tensor  # (N, K, 2) cosine and sine of its yaw
    bottom: torch.Tensor
    top: torch.Tensor
    standing: torch.Tensor  # whether it is in the room
    half: torch.Tensor  # (K, 2) half the outline's sides
    is_round: torch.Tensor  # (K,) a disc of radius ``half[:, 0]`` rather than a rectangle


class Around(NamedTuple):
    """Per env and sector, (N, 24)."""

    # From the body's centre to the nearest outline point at the body's height, inf where there is none: at most one
    # spacing too far, unless a disc's edge enters the sector between two of its points or the outline is nearer than
    # 0.19 m, where a sector can be narrower than the spacing.
    range_m: torch.Tensor
    steps_since_shown: torch.Tensor  # since a frame last showed that point: 0 in this step's, -1 never in this episode


def room_parts(env: ManagerBasedEnv) -> Parts:
    """The ProcRoom's outlines, each one part as high as its body, so the outlines of one body share its heights.

    A ball, a cone or a capsule is the cylinder around it: larger than the body, most of all beside a cone's tip and
    under and over a ball. What reaches into the floor begins at the floor.
    """
    poses = outline_poses(wp.to_torch(env.scene["room_primitives"].data.body_link_pose_w))
    slot = OUTLINE_SLOT.to(env.device)
    half_height = _BODY_HEIGHTS.to(env.device)[slot] / 2.0
    centre = poses[..., 2] - env.scene.env_origins[:, 2:]
    return Parts(
        xy=poses[..., :2],
        axis=matrix_from_quat(poses[..., 3:])[..., :2, 0],
        bottom=(centre - half_height).clamp(min=0.0),
        top=centre + half_height,
        standing=env._proc_room_active_mask[:, slot],
        half=OUTLINE_SIZES.to(env.device) / 2.0,
        is_round=OUTLINE_IS_ROUND.to(env.device),
    )


def camera_pose(env: ManagerBasedEnv) -> torch.Tensor:
    """(N, 7) the camera's position and its optical frame's orientation, through this episode's mount offset.

    Composed from the body's pose: the sensor's own reading is as old as its last reset.
    """
    body = wp.to_torch(env.scene["robot"].data.root_link_pose_w)
    position = body.new_tensor(D555_CAMERA_OFFSET) + getattr(env, "_d555_mount_translation", 0.0)
    turn = d555_camera_mount_local_quat(env._d555_mount_quat, body.new_tensor(D555_CAMERA_ROT_ROS))
    xyz, quat = combine_frame_transforms(body[:, :3], body[:, 3:], position.expand(len(body), 3), turn)
    xyz[:, 2] -= env.scene.env_origins[:, 2]
    return torch.cat([xyz, quat], dim=-1)


def outline_points(half: torch.Tensor, is_round: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(E, 2) points along every outline, each in its part's frame, and (E,) the part of each.

    Every corner has one: it is often what is nearest, and it is shown when either of its sides is.
    """
    points, part = [], []
    for k, ((hx, hy), disc) in enumerate(zip(half.tolist(), is_round.tolist())):
        if disc:
            n = math.ceil(2.0 * math.pi * hx / POINT_SPACING_M)
            own = [(hx * math.cos(i * 2.0 * math.pi / n), hx * math.sin(i * 2.0 * math.pi / n)) for i in range(n)]
        else:
            corners, own = [(hx, -hy), (hx, hy), (-hx, hy), (-hx, -hy)], []
            for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
                n = math.ceil(math.dist((ax, ay), (bx, by)) / POINT_SPACING_M - 1e-4)  # less the rounding of a float32
                own += [(ax + (bx - ax) * i / n, ay + (by - ay) * i / n) for i in range(n)]
        points += own
        part += [k] * len(own)
    return half.new_tensor(points), torch.tensor(part, device=half.device)


def _crossings(origin, direction, xy, axis, half, is_round) -> tuple[torch.Tensor, torch.Tensor]:
    """How far along each ray, or behind its origin, it enters and leaves each outline; it leaves first on a miss."""
    c, s = axis.unbind(-1)
    # The ray's origin from the outline's centre, and its direction: (rx, ry) and (ux, uy) in the world's axes, (ox, oy)
    # and (dx, dy) in the outline's own, where its sides are at -hx, hx, -hy and hy.
    rx, ry = (origin - xy).unbind(-1)
    ox, oy = c * rx + s * ry, c * ry - s * rx
    ux, uy = direction.unbind(-1)
    dx, dy = c * ux + s * uy, c * uy - s * ux
    # A ray along a side: a tiny slope sends both crossings far to one side unless the ray runs between the two faces.
    ix, iy = (1.0 / torch.where(d.abs() < 1e-7, 1e-7, d) for d in (dx, dy))
    hx, hy = half.unbind(-1)
    mid_x, half_x = -ox * ix, hx * ix.abs()
    mid_y, half_y = -oy * iy, hy * iy.abs()
    enter = torch.maximum(mid_x - half_x, mid_y - half_y)
    leave = torch.minimum(mid_x + half_x, mid_y + half_y)
    middle, aside = -(ox * dx + oy * dy), ox * dy - oy * dx
    reach_squared = hx.square() - aside.square()
    reach = reach_squared.clamp(min=0.0).sqrt()
    hit = reach_squared >= 0.0
    return (torch.where(is_round, torch.where(hit, middle - reach, torch.inf), enter),
            torch.where(is_round, torch.where(hit, middle + reach, -torch.inf), leave))


def at_body_height(parts: Parts) -> torch.Tensor:
    """(N, K) whether the robot can hit it: it reaches the heights of ``collision_box``, body_link's one collider."""
    return parts.standing & (parts.bottom < CHASSIS_COLLIDER_TOP) & (parts.top > CHASSIS_GROUND_CLEARANCE)


def _heights_in_field(camera: torch.Tensor, rel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Per point ``rel`` (N, E, 2) from the lens, the lowest and highest height over the lens that is in the image.

    How far down the image reaches at the depth z, seen from the side; y points down. Two triangles share the angle at
    the lens, one inside the camera and one out in the room::

        lens
         o-----------+---------------+--> centre line (y = 0), depth z
             \       | half height,  |
                 \   | px            |
                     \               | Y
                         \           |
                             \       |
                                 \   |
                                     \ lower edge of the view
         |- fx, px --|               v +y
         |------------ z ------------|

        Y / z = half the image height / fx = tan_v,  so  Y = tan_v * z

    A point is inside this edge if y <= tan_v * z, and ``tan_v * z - y`` is the room it has left. At the height h over
    the lens it is at ``a + h * b``: ``a`` is where it is at the lens's height and ``b`` is 1 m straight up, both in the
    camera's axes. Put in, and grouped by h::

        room = tan_v * (az + h * bz) - (ay + h * by)
             = (tan_v * az - ay)  +  h * (tan_v * bz - by)
                    at_lens                  per_m

    All six boundaries go this way, each with a room of its own::

        boundary   inside if             room                at_lens               per_m
        nearest    z >= near             z - near            az - near             bz
        farthest   z <= far              far - z             far - az              -bz
        right      x <= tan_h * z        tan_h * z - x       tan_h * az - ax       tan_h * bz - bx
        left       x - B >= -tan_h * z   tan_h * z + x - B   tan_h * az + ax - B   tan_h * bz + bx
        lower      y <= tan_v * z        tan_v * z - y       tan_v * az - ay       tan_v * bz - by
        upper      y >= -tan_v * z       tan_v * z + y       tan_v * az + ay       tan_v * bz + by

    ``per_m`` is the room with ``b`` in place of ``a`` and without the constants, which do not change on the way up:
    near is ``D555_MIN_DEPTH_M``, far ``DEPTH_MAX`` and B ``D555_BASELINE_M``. The left edge is the right imager's. That
    one sits at x = B, so it sees the point at x - B.

    The ``cut`` is where the room left is exactly zero, so set it to zero and solve for h::

        at_lens + h * per_m = 0,  so  h = -at_lens / per_m

    The heights above the cut are inside if the room grows with the height (per_m > 0), those below it if it shrinks.
    """
    rot = matrix_from_quat(camera[:, 3:])
    (ax, ay, az), (bx, by, bz) = (rel @ rot[:, :2]).unbind(-1), rot[:, 2, None].unbind(-1)
    tan_h, tan_v = PERCEPTION_WIDTH / 2.0 / D555_MEASURED_FX_PX, PERCEPTION_HEIGHT / 2.0 / D555_MEASURED_FX_PX
    low, high = torch.full_like(az, -torch.inf), torch.full_like(az, torch.inf)
    for at_lens, per_m in (
        (az - D555_MIN_DEPTH_M, bz), (DEPTH_MAX - az, -bz),
        (tan_h * az - ax, tan_h * bz - bx), (tan_h * az + ax - D555_BASELINE_M, tan_h * bz + bx),
        (tan_v * az - ay, tan_v * bz - by), (tan_v * az + ay, tan_v * bz + by),
    ):
        # A level camera's side edges do not depend on the height: a tiny slope then takes all heights or none.
        per_m = torch.where(per_m.abs() < 1e-7, 1e-7, per_m)
        cut = -at_lens / per_m
        low = torch.where(per_m > 0.0, torch.maximum(low, cut), low)
        high = torch.where(per_m < 0.0, torch.minimum(high, cut), high)
    return low, high


def _not_all_hidden(low, high, hidden_low, hidden_high, least) -> torch.Tensor:
    """Whether the intervals (P, K) leave more than ``least`` of (low, high) (P,) free in one stretch."""
    hidden_low, order = hidden_low.sort(dim=-1)
    covered = torch.cat([low[:, None], hidden_high.gather(1, order)], dim=-1).cummax(dim=-1).values
    next_start = torch.cat([torch.minimum(hidden_low, high[:, None]), high[:, None]], dim=-1)
    return (next_start - covered > least[:, None]).any(dim=-1)


def _shadows(camera, rel, part_of_point, parts, env_ids, point_ids) -> tuple[torch.Tensor, torch.Tensor]:
    """What each part hides at each of the points ``rel[env_ids, point_ids]``: the lowest and the highest height over
    the lens, both (P, K); inf and -inf where it hides nothing.

    The numbers are those of the drawing in :func:`points_in_view`. Each ratio says how many times bigger the shadow is
    than the thing that casts it. One triangle at a time: take the sight line that just grazes the box's back top
    corner. The small triangle ends at that corner and the big one at the pole, and they share the angle at the lens.
    The big one is far / leave = 1.67 times as wide, so it is also 1.67 times as tall: ``far_ratio``. ``near_ratio`` is
    the same for the box's front: far / enter = 2. Both ends of the shadow::

        hidden_high = -0.10 * 1.67 = -0.17    the back top corner
        hidden_low  = -0.30 * 2    = -0.60    the front bottom corner; here it is under the floor
    """
    to_point = rel[env_ids, point_ids]
    far = to_point.norm(dim=-1, keepdim=True)
    enter, leave = _crossings(camera[env_ids, None, :2], (to_point / far)[:, None], parts.xy[env_ids],
                              parts.axis[env_ids], parts.half, parts.is_round)
    enter, leave = enter.clamp(min=1e-6), torch.minimum(leave, far)
    bottom, top = parts.bottom[env_ids] - camera[env_ids, 2:3], parts.top[env_ids] - camera[env_ids, 2:3]
    # The far side of a part lower than the lens shows its upper edge, over the part's top. It is taken as shown at
    # every height, which is too generous where the side of a tilted image, or a part with a gap under it that stands in
    # front, leaves only heights below that edge.
    own = part_of_point[point_ids, None] == torch.arange(len(parts.half), device=part_of_point.device)
    edge_shows = own & (top < 0.0)
    hides = parts.standing[env_ids] & (enter <= leave) & (enter < far - TOUCH_M) & ~edge_shows
    near_ratio, far_ratio = far / enter, far / leave
    # Which corners matter is not known in advance, so front and back are tried for both ends and the widest shadow is
    # kept. A top at -0.10 hides most with its back corner, a bottom at -0.30 with its front one, and the top of a
    # taller box, at +0.10, with its front one.
    hidden_low = torch.where(hides, torch.minimum(bottom * near_ratio, bottom * far_ratio), torch.inf)
    hidden_high = torch.where(hides, torch.maximum(top * near_ratio, top * far_ratio), -torch.inf)
    return hidden_low, hidden_high


def points_in_view(camera: torch.Tensor, points: torch.Tensor, part_of_point: torch.Tensor,
                   parts: Parts) -> torch.Tensor:
    """(N, E) whether a camera at ``camera`` (N, 7) sees any height of the surface at each point (N, E, 2).

    For every outline point it asks: is any part of the surface here visible, or does something in front hide it all?
    Think of an upright pole at the point, with shadows on it:

    1. Take the stretch of the pole that is inside the picture (:func:`_heights_in_field`).
    2. Trim it to the surface that really stands there.
    3. Each object in front casts a shadow on the pole: a range of heights that it hides (:func:`_shadows`).
    4. If a piece is left uncovered, the point was seen (:func:`_not_all_hidden`).

    From the side, with a box on the floor in front of a wall, in metres::

        height lens                                            the pole
         0.00   o.___                                             |
                     ''---..___                                   |  uncovered: the point was seen
                               ''---..___                         |
        -0.10                            +----+.___               |
                                         |    |    ''---..___     |
                                         |    |              ''---+  hidden_high = -0.17
                                         |box |                   #
                                         |    |                   #  in the box's shadow
                                         |    |                   #
        -0.30   =========================+----+===================#=== floor
        distance               enter = 1.0    leave = 1.2         far = 2.0
    """
    rel = points - camera[:, None, :2]
    bottom, top = parts.bottom - camera[:, 2:3], parts.top - camera[:, 2:3]  # over the lens
    lowest, highest = _heights_in_field(camera, rel)
    low, high = torch.maximum(lowest, bottom[:, part_of_point]), torch.minimum(highest, top[:, part_of_point])
    env_ids, point_ids = ((low < high) & at_body_height(parts)[:, part_of_point]).nonzero(as_tuple=True)
    hidden_low, hidden_high = _shadows(camera, rel, part_of_point, parts, env_ids, point_ids)
    # A stretch thinner than about one rendered pixel shows nothing; between two parts that touch it is only rounding.
    pixel = rel[env_ids, point_ids].norm(dim=-1) / D555_MEASURED_FX_PX
    shown = torch.zeros(points.shape[:2], dtype=torch.bool, device=points.device)
    shown[env_ids, point_ids] = _not_all_hidden(low[env_ids, point_ids], high[env_ids, point_ids],
                                                hidden_low, hidden_high, pixel)
    return shown


class Surroundings:
    """Per env, how long ago a frame showed each point of the room's outlines, and what is nearest around the robot.

    The parts stand still within an episode, so an old frame is judged against them where they are now.
    """

    def __init__(self, parts: Parts):
        self._points, self._part = outline_points(parts.half, parts.is_round)
        self._since = torch.full((len(parts.xy), len(self._points)), -1, device=parts.xy.device)  # steps; -1 never

    def reset(self, env_ids: torch.Tensor) -> None:
        self._since[env_ids] = -1

    def update(self, parts: Parts, body_pose: torch.Tensor, frame_camera: torch.Tensor) -> Around:
        """One control step. ``frame_camera`` (N, 7) is the camera's pose when the frame that the policy is given in
        this step was rendered: a delayed or repeated frame shows what stood before the lens then, not now."""
        x, y = self._points.unbind(-1)
        c, s = parts.axis[:, self._part].unbind(-1)
        points = parts.xy[:, self._part] + torch.stack([c * x - s * y, s * x + c * y], dim=-1)
        shown = points_in_view(frame_camera, points, self._part, parts)
        self._since = torch.where(shown, 0, self._since + (self._since >= 0))

        rel = points - body_pose[:, None, :2]
        bearing = torch.atan2(rel[..., 1], rel[..., 0]) - euler_xyz_from_quat(body_pose[:, 3:])[2][:, None]
        sector = (bearing * (N_SECTORS / (2.0 * math.pi))).floor() % N_SECTORS
        inside = sector[:, None] == torch.arange(N_SECTORS, device=sector.device)[:, None]
        away = torch.where(at_body_height(parts)[:, self._part], rel.norm(dim=-1), torch.inf)
        distance, point = torch.where(inside, away[:, None], torch.inf).min(dim=-1)
        return Around(distance, torch.where(distance.isfinite(), self._since.gather(1, point), -1))


class SurroundingsTruth(ManagerTermBase):
    """(N, 48) for a training loss: per sector the distance in metres, at most the camera's range, then the steps since
    that place was shown, -1 never. Its group has to come after the policy's, whose frame it judges, and to be computed
    once a step, as that frame is: every call is a step of the history."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._state = None

    def reset(self, env_ids=None):
        if env_ids is None and not hasattr(self._env, "_proc_room_active_mask"):  # the manager's, before any room
            return
        if self._state is None:
            self._state = Surroundings(room_parts(self._env))
            self._depth = self._env.observation_manager.cfg.policy.depth_image.noise.func  # the manager's own copy
            self._depth.rendered_from = lambda: camera_pose(self._env)
        self._state.reset(env_ids)

    def __call__(self, env) -> torch.Tensor:
        if self._state is None:
            return torch.zeros(self.num_envs, 2 * N_SECTORS, device=self.device)
        body = wp.to_torch(env.scene["robot"].data.root_link_pose_w)
        around = self._state.update(room_parts(env), body, self._depth.delivered_from)
        return torch.cat([around.range_m.clamp(max=DEPTH_MAX), around.steps_since_shown], dim=-1)
