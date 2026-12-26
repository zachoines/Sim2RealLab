"""Procedural room generation with a solvability check on the GPU.

Generates house-like rooms from the pieces (walls, furniture, clutter) at each
episode reset. Labels the free space by morphological dilation to guarantee a
solvable path between robot spawn and goal.

Architecture:
    - One palette of pieces, listed in ``proc_room_pieces.py``: walls, furniture, clutter and columns
    - Every part is one kinematic body of a single RigidObjectCollectionCfg; the forms of a piece share bodies
    - An 80x80 occupancy grid per room, inflated by the planner's clearance
    - Spawn points from the largest connected part of what stays free
"""

from __future__ import annotations

import math
import random
from itertools import count, product
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCollectionCfg, RigidObjectCfg

from ..path_planner.planner import CLEARANCE_TOL_CELLS
from .proc_room_pieces import CLUTTER, COLUMNS, FURNITURE, WALLS, XYZ, Form, Part, Piece

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

# ===========================================================================
# Constants
# ===========================================================================

PIECES = WALLS + FURNITURE + CLUTTER + COLUMNS


def _seat(at: float, whole: float, own: float, gap: float = 0.0) -> float:
    """The centre, along one axis, of a side ``own`` seated ``at`` a side ``whole``: from -1 to 1 inside it, at 2 and -2
    outside; ``gap`` away from the end it sits at."""
    out = 1 if abs(at) > 1 else -1
    return max(-1.0, min(1.0, at)) * ((whole + out * own) / 2.0 + out * gap)


BODIES: list[Part] = []  # the collection's, by slot
SLOTS: dict[str, slice] = {}  # each piece's
FORM_SLOTS: dict[str, list[list[int]]] = {}  # for each form of a piece, the slot of each of its parts
for _piece in PIECES:
    _first = len(BODIES)
    FORM_SLOTS[_piece.name] = []
    for _form in _piece.forms:
        _slots = []
        for _part in _form.parts:
            # Forms share the bodies that are alike in all but their seat, since only one form stands at a time.
            _alike = (s for s in range(_first, len(BODIES)) if s not in _slots and BODIES[s][:3] == _part[:3])
            _slots.append(next(_alike, len(BODIES)))
            if _slots[-1] == len(BODIES):
                BODIES.append(_part)
        FORM_SLOTS[_piece.name].append(_slots)
    SLOTS[_piece.name] = slice(_first, len(BODIES))
NUM_OBJECTS = len(BODIES)

# A row per outline, of which a body may have several: its size (X, Y); whether it is a disc of radius x / 2 rather than
# its rectangle at its body's yaw; its centre from its body's; its body's slot; and its piece, by its place in PIECES.
_OUTLINES = [(outline, body, slot) for slot, body in enumerate(BODIES) for outline in body.footprint]
OUTLINE_SIZES = torch.tensor([outline.size for outline, _, _ in _OUTLINES])
OUTLINE_IS_ROUND = torch.tensor([outline.is_round for outline, _, _ in _OUTLINES])
OUTLINE_AT = torch.tensor([list(map(_seat, outline.at, body.size, outline.size)) for outline, body, _ in _OUTLINES])
OUTLINE_SLOT = torch.tensor([slot for _, _, slot in _OUTLINES])
OUTLINE_PIECE = torch.tensor([
    i for i, piece in enumerate(PIECES) for body in BODIES[SLOTS[piece.name]] for _ in body.footprint
])

# The occupancy grid
GRID_RES = 0.1          # meters per cell
GRID_SIZE = 80           # cells per axis (covers 8m x 8m)
# Hard clearance of planned paths: every free cell's centre, and every point a path is tested at, is at least this far
# from an occupied cell. It covers the robot's half-width over its wheels, 0.226 m ((TRACK_WIDTH + WHEEL_WIDTH) / 2).
# Keeping farther away where there is room is the policy's to learn.
PLANNER_CLEARANCE_M = 0.25
# The disc the proximity reward measures from: about half the diagonal of the bare 0.432 m x 0.360 m frame, so it covers
# the frame at any yaw. The wheels reach farther, 0.312 m.
ROBOT_FRAME_RADIUS = 0.28
MIN_REACHABLE_CELLS = 100  # 1 m2; asking for more takes more pieces back
NUM_SPAWN_POINTS = 200   # per env

# Where a body waits outside the room: x, y, z and the quaternion, XYZW. Each 3 m under the last, so that no two meet:
# the physics engine keeps every pair that meets, and in one place these would grow with the square of the catalogue.
PARK_POSES = [[100.0, 100.0, -10.0 - 3.0 * slot, 0.0, 0.0, 0.0, 1.0] for slot in range(NUM_OBJECTS)]


# ===========================================================================
# Placement
# ===========================================================================

# Furniture, columns and clutter tried per level, chosen with the pieces' weights. A dict: a level outside it raises.
LEVEL_OBJECTS = {4: (4, 1, 4), 5: (4, 1, 8), 6: (6, 1, 12), 7: (8, 1, 14)}

# A wall's inner face lies this far in from its centre line, to which the room's sides are measured.
WALL_HALF_THICKNESS = max(wall.forms[0].parts[0].size[1] for wall in WALLS) / 2.0

# Below this depth an overlap of two pieces' boxes is flush placement (a shared face),
# not interpenetration; the rejection ignores it so touching pieces still seat.
OVERLAP_EPS = 0.001  # 1 mm

# Cells the robot's own spawn pool is eroded by beyond the shared pool. The robot spawns at any yaw, where its wheels
# reach 0.312 m from its centre: more than PLANNER_CLEARANCE_M's 0.25 m, less than the 0.35 m one more cell gives.
ROBOT_SPAWN_EROSION_CELLS = 1


def _rotated_aabb_half_extents(size_x: float, size_y: float, yaw: float) -> tuple[float, float]:
    """Half-extents of a footprint's axis-aligned bounding box after a yaw.

    For the placement-time overlap tests, which are wider than the occupancy
    raster: two boxes can meet where the footprints in them do not.
    """
    c = abs(math.cos(yaw))
    s = abs(math.sin(yaw))
    hx = (size_x / 2.0) * c + (size_y / 2.0) * s
    hy = (size_x / 2.0) * s + (size_y / 2.0) * c
    return hx, hy


# ===========================================================================
# Palette builder (for RigidObjectCollectionCfg)
# ===========================================================================

def build_proc_room_collection_cfg() -> dict[str, RigidObjectCfg]:
    """The pieces' bodies by name, in slot order, for a ``RigidObjectCollectionCfg``.

    A body is named after its piece, and by its place in it where the piece has several.
    """
    cfgs = {}
    for piece in PIECES:
        bodies = BODIES[SLOTS[piece.name]]
        for k, body in enumerate(bodies):
            name = piece.name if len(bodies) == 1 else f"{piece.name}_{k}"
            cfgs[name] = RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                # Said here for every body: it collides, and only a reset moves it.
                spawn=body.spawn.replace(
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(PARK_POSES[len(cfgs)][:3])),
            )
    return cfgs


# ===========================================================================
# The grid and its free space
# ===========================================================================

def _rounded(fn, *args: torch.Tensor) -> torch.Tensor:
    """``fn`` evaluated in float64 and rounded once to the inputs' dtype.

    CPU float32 sin, cos and atan2 differ by an ulp between kernel builds (SLEEF
    on aarch64, MKL on x86_64); the float64 result rounded once agrees.
    """
    return fn(*(a.double() for a in args)).to(args[0].dtype)


def outline_poses(body_poses: torch.Tensor) -> torch.Tensor:
    """(B, M, 7) poses of the outlines of the bodies at ``body_poses``, (B, N, 7), which turn about z only."""
    poses = body_poses[:, OUTLINE_SLOT.to(body_poses.device)]
    u, v = OUTLINE_AT.to(poses).unbind(1)
    z, w = poses[..., 5], poses[..., 6]  # XYZW: sine and cosine of half the yaw
    c, s = w * w - z * z, 2.0 * w * z
    moved = poses[..., :2] + torch.stack([c * u - s * v, s * u + c * v], dim=-1)
    return torch.cat([moved, poses[..., 2:]], dim=-1)


def _build_occupancy_grid(
    poses: torch.Tensor,
    active_mask: torch.Tensor,
    sizes: torch.Tensor,
    is_round: torch.Tensor,
    room_w: torch.Tensor,
    room_h: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Rasterize objects onto an occupancy grid: every cell whose closed square touches a footprint.

    Args:
        poses: (B, N, 7) object poses in env-local frame [x, y, z, qx, qy, qz, qw] (XYZW).
        active_mask: (B, N) bool — True if object is placed (not parked).
        sizes: (N, 2) footprint dimensions (X, Y) — same for all envs.
        is_round: (N,) bool — True where the footprint is a disc of radius x / 2, False where it is the
            rectangle at its yaw.
        room_w: (B,) room width.
        room_h: (B,) room height.
        device: torch device.

    Returns:
        occupancy: (B, GRID_SIZE, GRID_SIZE) float — 1.0 = occupied, 0.0 = free.
    """
    B = poses.shape[0]
    N = poses.shape[1]
    G = GRID_SIZE

    occupancy = torch.zeros(B, G, G, device=device)

    # Grid origin: bottom-left corner of the bounding area
    # Center the grid on the room (rooms are centered at origin)
    grid_origin_x = -G * GRID_RES / 2.0  # -4.0 for 80 cells

    # From each object's centre to each row's and each column's centre line. In float64, so that rounding decides only
    # an edge that falls exactly on a cell's border, where the object covers none of the cell.
    half = GRID_RES / 2.0
    centres = (torch.arange(G, device=device, dtype=torch.float64) + 0.5) * GRID_RES + grid_origin_x
    dx = centres - poses[:, :, 0:1].double()  # (B, N, G)
    dy = centres - poses[:, :, 1:2].double()  # (B, N, G)
    yaw = 2.0 * _rounded(torch.atan2, poses[:, :, 5], poses[:, :, 6])  # (B, N) — XYZW: indices 5, 6 are qz, qw
    cos_yaw = _rounded(torch.cos, yaw).double()
    sin_yaw = _rounded(torch.sin, yaw).double()
    wx = (sizes[:, 0] / 2.0).double()  # (N,)
    wy = (sizes[:, 1] / 2.0).double()  # (N,)

    # Rasterize each object
    for j in range(N):
        envs = torch.where(active_mask[:, j])[0]
        if len(envs) == 0:
            continue
        x, y = dx[envs, j].unsqueeze(2), dy[envs, j].unsqueeze(1)  # (M, G, 1), (M, 1, G)
        if is_round[j]:
            gap_x, gap_y = (x.abs() - half).clamp(min=0.0), (y.abs() - half).clamp(min=0.0)
            touch = gap_x**2 + gap_y**2 <= wx[j] ** 2
        else:
            # The square and the rectangle touch when no axis of either one separates them.
            c, s = cos_yaw[envs, j].view(-1, 1, 1), sin_yaw[envs, j].view(-1, 1, 1)
            square = half * (c.abs() + s.abs())
            touch = (
                (x.abs() <= wx[j] * c.abs() + wy[j] * s.abs() + half)
                & (y.abs() <= wx[j] * s.abs() + wy[j] * c.abs() + half)
                & ((x * c + y * s).abs() <= wx[j] + square)
                & ((y * c - x * s).abs() <= wy[j] + square)
            )
        occupancy[envs] = occupancy[envs].masked_fill(touch, 1.0)

    # Mark cells outside the room bounding box as occupied.
    # Without this the free space runs through doorway gaps into the unbounded
    # exterior, and robot and goals spawn outside the room.
    from_centre = (torch.arange(G, device=device).float() * GRID_RES + grid_origin_x + GRID_RES / 2.0).abs()
    outside_x = from_centre > room_w.unsqueeze(1) / 2.0  # (B, G)
    outside_y = from_centre > room_h.unsqueeze(1) / 2.0  # (B, G)
    return occupancy.masked_fill(outside_x.unsqueeze(2) | outside_y.unsqueeze(1), 1.0)


def _inflate_obstacles(occupancy: torch.Tensor) -> torch.Tensor:
    """Free the cells whose centre is at least ``PLANNER_CLEARANCE_M`` from every occupied cell's square.

    Args:
        occupancy: (B, Gx, Gy) float — 1.0 = occupied.

    Returns:
        free_space: (B, Gx, Gy) bool — True = passable after inflation.
    """
    cells = PLANNER_CLEARANCE_M / GRID_RES
    reach = math.ceil(cells + 0.5)
    gap = (torch.arange(-reach, reach + 1, dtype=torch.float64).abs() - 0.5).clamp(min=0.0)
    blocked = (torch.hypot(gap.unsqueeze(1), gap) < cells - CLEARANCE_TOL_CELLS).to(occupancy)
    return F.conv2d(occupancy.unsqueeze(1), blocked[None, None], padding=reach).squeeze(1) < 0.5


def _erode_reachable(reachable: torch.Tensor) -> torch.Tensor:
    """Keep the cells whose neighbours within ``ROBOT_SPAWN_EROSION_CELLS`` (Chebyshev) are all reachable.

    Args:
        reachable: (B, Gx, Gy) bool — the room's largest free part.

    Returns:
        eroded: (B, Gx, Gy) bool.
    """
    inv = (~reachable).float().unsqueeze(1)
    cells = ROBOT_SPAWN_EROSION_CELLS
    return F.max_pool2d(inv, kernel_size=2 * cells + 1, stride=1, padding=cells).squeeze(1) < 0.5


def _corner_rule_vias(free: torch.Tensor) -> list[tuple[int, int, torch.Tensor]]:
    """Per diagonal offset (dr, dc), where a step from cell (i + dr, j + dc) into (i, j) obeys A*'s corner rule.

    The rule (``planner.py``'s neighbour expansion) lets a diagonal step through only where at least one of the two
    orthogonal cells beside it, (i + dr, j) and (i, j + dc), is free. Off the grid counts as blocked.

    Args:
        free: (B, 1, Gx, Gy) float — 1 = passable.
    """
    Gx, Gy = free.shape[-2:]
    padded = F.pad(free, (1, 1, 1, 1))
    vias = []
    for dr in (1, -1):
        for dc in (1, -1):
            beside_row = padded[..., 1 + dr:1 + dr + Gx, 1:1 + Gy]
            beside_col = padded[..., 1:1 + Gx, 1 + dc:1 + dc + Gy]
            vias.append((dr, dc, torch.maximum(beside_row, beside_col)))
    return vias


def _corner_rule_dilate(values: torch.Tensor, vias: list[tuple[int, int, torch.Tensor]]) -> torch.Tensor:
    """The largest value over each cell and the neighbours A* can step from: the four orthogonal ones, and each
    diagonal one where ``vias`` allows the step.

    Args:
        values: (B, 1, Gx, Gy) float, non-negative.
        vias: ``_corner_rule_vias`` of the free mask the steps are taken on.
    """
    Gx, Gy = values.shape[-2:]
    padded = F.pad(values, (1, 1, 1, 1))
    out = values
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        out = torch.maximum(out, padded[..., 1 + dr:1 + dr + Gx, 1 + dc:1 + dc + Gy])
    for dr, dc, via in vias:
        out = torch.maximum(out, padded[..., 1 + dr:1 + dr + Gx, 1 + dc:1 + dc + Gy] * via)
    return out


def _largest_free_part(free_space: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The largest connected part of each room's free space, within which A* plans between any two cells.

    Each free cell starts as its own flat index and repeatedly takes the largest label among the cells A* could step
    from, so surviving labels are component maxima. It ends, since labels only grow and none exceeds the number of
    cells. A plain 3x3 dilation would also cross a diagonal gap between two blocked cells, which A* refuses, and leave
    spawn points with no plan to the rest of the room.

    Args:
        free_space: (B, Gx, Gy) bool — True = passable after inflation.

    Returns:
        largest: (B, Gx, Gy) bool — True in the largest component.
        count: (B,) long — components per env (0 where nothing is free).
        share: (B,) float — largest component's fraction of the free cells
            (0 where nothing is free).
    """
    B, Gx, Gy = free_space.shape
    free = free_space.unsqueeze(1).float()
    seed = torch.arange(
        1, Gx * Gy + 1, device=free_space.device, dtype=torch.float32
    ).view(1, 1, Gx, Gy)
    labels = seed * free
    vias = _corner_rule_vias(free)
    while not torch.equal(grown := _corner_rule_dilate(labels, vias) * free, labels):
        labels = grown

    flat = labels.view(B, -1).long()
    offsets = torch.arange(B, device=flat.device).view(B, 1) * (Gx * Gy + 1)
    sizes = torch.bincount(
        (flat + offsets).view(-1), minlength=B * (Gx * Gy + 1)
    ).view(B, -1)
    sizes[:, 0] = 0  # label 0 is "blocked", not a component
    cells, label = sizes.max(dim=-1)
    largest = free_space & (flat == label.unsqueeze(1)).view(B, Gx, Gy)
    return largest, (sizes > 0).sum(dim=-1), cells.float() / sizes.sum(dim=-1).clamp(min=1).float()


def _grid_to_xy(row: torch.Tensor, col: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert grid cell indices to env-local XY coordinates (cell centers).

    Args:
        row, col: (B, K) or (K,) grid indices.

    Returns:
        x, y: Coordinates in meters (env-local frame).
    """
    origin = -GRID_SIZE * GRID_RES / 2.0
    x = row.float() * GRID_RES + origin + GRID_RES / 2.0
    y = col.float() * GRID_RES + origin + GRID_RES / 2.0
    return x, y


def _extract_spawn_points(reachable: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random reachable cells as spawn/goal candidates.

    Args:
        reachable: (B, Gx, Gy) bool — the cells to sample.

    Returns:
        spawn_xy: (B, NUM_SPAWN_POINTS, 2) float — XY positions in env-local frame.
        spawn_count: (B,) int — actual number of valid points per env
            (fewer than NUM_SPAWN_POINTS where fewer cells are reachable).
    """
    B, Gx, Gy = reachable.shape
    device = reachable.device

    spawn_xy = torch.zeros(B, NUM_SPAWN_POINTS, 2, device=device)
    spawn_count = torch.zeros(B, dtype=torch.long, device=device)

    for b in range(B):
        reachable_cells = reachable[b].nonzero()  # (K, 2)
        K = reachable_cells.shape[0]
        if K == 0:
            continue
        n = min(K, NUM_SPAWN_POINTS)
        indices = torch.randperm(K, device=device)[:n]
        selected = reachable_cells[indices]  # (n, 2)
        x, y = _grid_to_xy(selected[:, 0], selected[:, 1])
        spawn_xy[b, :n, 0] = x
        spawn_xy[b, :n, 1] = y
        spawn_count[b] = n

    return spawn_xy, spawn_count


# ===========================================================================
# Room Generation
# ===========================================================================

def _pack_wall_segments(total_length: float, walls: list[Piece]) -> list[Piece]:
    """Take the segments for one stretch out of ``walls``, which stands longest first: each one that still fits."""
    segments = []
    for wall in list(walls):
        length = wall.forms[0].parts[0].size[0]
        if total_length >= length - 0.01:
            walls.remove(wall)
            segments.append(wall)
            total_length -= length
    return segments


def _shuffled(weights: dict, rng: random.Random) -> list:
    """The keys of ``weights`` in a random order, where a heavier one tends to come earlier."""
    return sorted(weights, key=lambda key: rng.random() ** (1.0 / weights[key]), reverse=True)


def _moved(x: float, y: float, yaw: float, u: float, v: float) -> tuple[float, float]:
    """The point ``u`` along and ``v`` across a frame that stands at (x, y) and ``yaw``."""
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * u - s * v, y + s * u + c * v


def _overlap(a: tuple, b: tuple) -> bool:
    """Whether two boxes on the floor meet, each (x, y, yaw, its two sides): no side of either one separates them."""
    for (x, y, yaw, own), (px, py, pyaw, other) in ((a, b), (b, a)):
        u, v = _moved(0.0, 0.0, -yaw, px - x, py - y)
        hx, hy = _rotated_aabb_half_extents(*other, pyaw - yaw)
        if abs(u) >= own[0] / 2.0 + hx - OVERLAP_EPS or abs(v) >= own[1] / 2.0 + hy - OVERLAP_EPS:
            return False
    return True


def _part_poses(form: Form, box: XYZ, x: float, y: float, yaw: float, hand: int = 1) -> list[list[float]]:
    """The poses of a form's parts, each at its seat in ``box``, which stands on the floor at (x, y) and ``yaw``.

    ``hand`` -1 is the form mirrored: the parts change sides, none of them is mirrored itself.
    """
    turn = [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]
    poses = []
    for part in form.parts:
        u, v, z = map(_seat, part.at, box, part.size)
        poses.append([*_moved(x, y, yaw, hand * u, v), box[2] / 2.0 + z, *turn])
    return poses


def _pose_ceiling_surface(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    p_ceil: float,
    height_range: tuple[float, float],
    device: torch.device,
) -> None:
    """Teleport the standalone ceiling surface per env (or park it).

    The surface is a scene entity *outside* the room-primitive collection, so it
    never enters the occupancy grid, the retry ladder, or the geometric
    ``obstacle_proximity`` active mask (which is keyed on the collection). With
    probability ``p_ceil`` the env gets a ceiling — the surface drops to a
    per-episode height in ``height_range``; otherwise it parks below the floor
    (no ceiling this episode), so the far-clamp top-band stays a scene-class
    mixture rather than always under a ceiling.
    """
    B = len(env_ids)
    ceiling = env.scene["ceiling"]
    env_origins = env.scene.env_origins[env_ids]  # (B, 3)

    has_ceil = torch.rand(B, device=device) < p_ceil
    ceil_h = torch.rand(B, device=device) * (height_range[1] - height_range[0]) + height_range[0]
    z_local = torch.where(has_ceil, ceil_h, torch.full_like(ceil_h, PARK_POSES[0][2]))

    root_pose = torch.zeros(B, 7, device=device)
    root_pose[:, 0] = env_origins[:, 0]
    root_pose[:, 1] = env_origins[:, 1]
    root_pose[:, 2] = env_origins[:, 2] + z_local
    root_pose[:, 6] = 1.0  # qw (identity) — XYZW
    ceiling.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)


def generate_proc_room(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    door_width_max: float,
    span_max: float,
    max_span_sum: float,
    p_ceil: float,
    ceiling_height_range: tuple[float, float],
    health_sink: dict | None = None,
) -> None:
    """Generate procedural rooms for specified environments.

    This is the main EventTerm function. Called at episode reset, after ``randomize_proc_room_difficulty`` has drawn
    each env's level and before the robot's reset, which reads the spawn points.

    Args:
        env: The environment instance.
        env_ids: Indices of environments to regenerate rooms for.
        door_width_max: Upper bound of the doorway width sampler ``U[0.8, x]``.
        span_max: Upper bound of the per-axis room span sampler ``U[4.0, x]``.
        max_span_sum: Cap on ``room_w + room_h``, above which both shrink equally,
            so that the wall segments can close the perimeter.
        p_ceil: Per-episode probability the room has a ceiling.
        ceiling_height_range: Per-episode ceiling height sampler ``U[lo, hi]``.
        health_sink: When given, a dict the generator fills with this call's
            placement, park and free-space counters, for tests and offline
            checks.
    """
    B = len(env_ids)
    if B == 0:
        return

    device = env.device
    difficulty = env._proc_room_difficulty[env_ids]

    # --- Phase 1: Parameter sampling ---
    span_range = span_max - 4.0
    room_w = torch.rand(B, device=device) * span_range + 4.0  # [4, span_max]
    room_h = torch.rand(B, device=device) * span_range + 4.0  # [4, span_max]
    # Keep the perimeter within the wall-segment budget: shrink both axes
    # equally when their sum exceeds what the walls can seal (any pack-gap is a
    # floor-to-ceiling far-clamp slit).
    excess = (room_w + room_h - max_span_sum).clamp(min=0.0)
    room_w = room_w - 0.5 * excess
    room_h = room_h - 0.5 * excess

    # --- Phase 2: Furnishing (per-env loop — small B) ---
    # On the host, from one seed a room, so that the device is read before the tries and not at each one.
    seeds = torch.randint(2**31, (B,), device=device)
    rooms = []  # each room's body poses, in slot order
    standing = []  # each room's pieces that stand, by name, in the order they were placed
    for w, h, level, seed in zip(room_w.tolist(), room_h.tolist(), difficulty.tolist(), seeds.tolist()):
        rng = random.Random(seed)
        rows = list(PARK_POSES)

        walls = list(WALLS)  # the segments no stretch has taken yet

        # Doorway: pick 1 random side
        door_side = rng.randrange(4)
        door_pos = rng.random()  # 0-1 along wall
        door_width = rng.uniform(0.8, door_width_max)

        # Build 4 walls: N(top), S(bottom), E(right), W(left)
        # Convention: room spans [-w/2, w/2] x [-h/2, h/2]
        sides = [
            # (start_x, start_y, is_horizontal)
            (-w / 2, h / 2, True),    # N
            (-w / 2, -h / 2, True),   # S
            (w / 2, -h / 2, False),   # E
            (-w / 2, -h / 2, False),  # W
        ]
        for side_idx, (sx, sy, is_horiz) in enumerate(sides):
            wall_length = w if is_horiz else h
            stretches = [(0.0, wall_length)]  # (start along the side, length)
            if side_idx == door_side:
                door_center = door_pos * (wall_length - door_width - 0.5) + door_width / 2 + 0.25
                stretches = [
                    (0.0, door_center - door_width / 2),
                    (door_center + door_width / 2, wall_length - door_center - door_width / 2),
                ]
            for cursor, length in stretches:
                for wall in _pack_wall_segments(length, walls):
                    size = wall.forms[0].parts[0].size
                    seg_len = size[0]
                    if is_horiz:
                        px, py, yaw = sx + cursor + seg_len / 2, sy, 0.0
                    else:
                        px, py, yaw = sx, sy + cursor + seg_len / 2, math.pi / 2
                    rows[SLOTS[wall.name]] = _part_poses(wall.forms[0], size, px, py, yaw)
                    cursor += seg_len

        inner = (w - 2.0 * WALL_HALF_THICKNESS, h - 2.0 * WALL_HALF_THICKNESS)
        # What a piece can stand by, each as (x, y, yaw, sides of its box): the room, seen from each of its four walls
        # as the back, and by kind every piece that stands.
        hosts = {"room": [(0.0, 0.0, q * math.pi / 2.0, inner if q % 2 == 0 else inner[::-1]) for q in range(4)]}
        spots = {}  # the same of every piece that stands, by its name

        # Of each list a random part, so that every level meets every kind, in the list's order.
        for pieces, tried in zip((FURNITURE, COLUMNS, CLUTTER), LEVEL_OBJECTS[level]):
            for i in sorted(_shuffled({i: piece.often for i, piece in enumerate(pieces)}, rng)[:tried]):
                piece = pieces[i]
                # The form and the order of the places are drawn before the tries, so that a small form or an easy place
                # is not favoured. The sides are drawn at each try, which favours small ones by millimetres. Ten tries a
                # place are enough: about one piece of furniture in a thousand finds no spot. It stays parked.
                form, slots = rng.choice(list(zip(piece.forms, FORM_SLOTS[piece.name])))
                places = _shuffled({place: weight for place, weight in piece.places.items() if place.by in hosts}, rng)
                for place, _ in product(places, range(10)):
                    host_x, host_y, host_yaw, host_sides = rng.choice(hosts[place.by])
                    box = [rng.uniform(*span) for span in form.size]
                    hand = rng.choice((-1, 1))
                    turn, gap = hand * math.radians(rng.uniform(*place.turn)), rng.uniform(*place.gap)
                    # By another piece the gap is to the side it stands outside of; along that side its seat alone
                    # counts.
                    u, v = (
                        _seat(rng.uniform(*seat), whole, 2.0 * half,
                              gap if place.by == "room" or abs(seat[0]) > 1 else 0.0)
                        for seat, whole, half in zip(
                            (place.x, place.y), host_sides, _rotated_aabb_half_extents(*box[:2], turn))
                    )
                    x, y = _moved(host_x, host_y, host_yaw, hand * u, v)
                    yaw = host_yaw + turn
                    hx, hy = _rotated_aabb_half_extents(*box[:2], yaw)
                    spot = (x, y, yaw, box[:2])
                    if max(abs(x) + hx - inner[0] / 2.0, abs(y) + hy - inner[1] / 2.0) > OVERLAP_EPS or any(
                        _overlap(spot, other) for other in spots.values()
                    ):
                        continue
                    for slot, pose in zip(slots, _part_poses(form, box, x, y, yaw, hand)):
                        rows[slot] = pose
                    spots[piece.name] = spot
                    hosts.setdefault(piece.name.rsplit("_", 1)[0], []).append(spot)
                    break
        rooms.append(rows)
        standing.append(list(spots))
    poses = torch.tensor(rooms, device=device)
    active_mask = poses[:, :, 2] > PARK_POSES[0][2]

    # --- Phase 3: Solvability check ---
    # A room with too few cells that hang together gives up the piece that was placed last, and is checked again, until
    # it passes or has none left: so it stays as full as it can, and a piece never loses the one it stands by.
    occupancy = torch.zeros(B, GRID_SIZE, GRID_SIZE, device=device)
    free_space, reachable = (torch.zeros_like(occupancy, dtype=torch.bool) for _ in range(2))
    n_components, largest_share = torch.zeros(B, dtype=torch.long, device=device), torch.zeros(B, device=device)
    parked = []  # by name, over all rooms
    check = torch.arange(B, device=device)
    for ladder_passes in count():
        occupancy[check] = _build_occupancy_grid(
            outline_poses(poses[check]), active_mask[check][:, OUTLINE_SLOT.to(device)], OUTLINE_SIZES.to(device),
            OUTLINE_IS_ROUND, room_w[check], room_h[check], device,
        )
        free_space[check] = _inflate_obstacles(occupancy[check])
        reachable[check], n_components[check], largest_share[check] = _largest_free_part(free_space[check])
        failed = reachable.view(B, -1).sum(dim=-1) < MIN_REACHABLE_CELLS
        thinned = [room for room in torch.where(failed)[0].tolist() if standing[room]]
        if not thinned:
            break
        for room in thinned:
            parked.append(standing[room].pop())
            active_mask[room, SLOTS[parked[-1]]] = False
            poses[room, SLOTS[parked[-1]]] = poses.new_tensor(PARK_POSES[SLOTS[parked[-1]]])
        check = torch.tensor(thinned, device=device)

    # --- Phase 4: Extract spawn points ---
    # The shared pool feeds the goal command and the subgoal planner endpoints.
    spawn_xy, spawn_count = _extract_spawn_points(reachable)

    # Store on env for the goal command and path planning
    if not hasattr(env, "_proc_room_spawn_pts"):
        env._proc_room_spawn_pts = torch.zeros(
            env.num_envs, NUM_SPAWN_POINTS, 2, device=device
        )
        env._proc_room_spawn_count = torch.zeros(
            env.num_envs, dtype=torch.long, device=device
        )
        env._proc_room_robot_spawn_pts = torch.zeros_like(env._proc_room_spawn_pts)
        env._proc_room_robot_spawn_count = torch.zeros_like(env._proc_room_spawn_count)
        env._proc_room_active_mask = torch.zeros(
            env.num_envs, NUM_OBJECTS, dtype=torch.bool, device=device
        )
        env._proc_room_free_space = torch.zeros(
            env.num_envs, GRID_SIZE, GRID_SIZE, dtype=torch.bool, device=device
        )
        env._proc_room_occupancy = torch.zeros_like(env._proc_room_free_space)

    env._proc_room_spawn_pts[env_ids] = spawn_xy
    env._proc_room_spawn_count[env_ids] = spawn_count
    env._proc_room_active_mask[env_ids] = active_mask
    env._proc_room_free_space[env_ids] = free_space
    # A path keeps its distance from what is occupied, not from what is blocked.
    env._proc_room_occupancy[env_ids] = occupancy > 0.5

    # Robot-spawn-only pool: a more-eroded interior read solely by the robot
    # reset event, so the robot starts with more clearance than the goal /
    # subgoal endpoints (which stay on the shared pool). Falls back per-env to
    # the shared pool where the extra erosion emptied the room.
    robot_spawn_xy, robot_spawn_count = _extract_spawn_points(_erode_reachable(reachable))
    empty = robot_spawn_count == 0
    robot_spawn_xy[empty] = spawn_xy[empty]
    robot_spawn_count[empty] = spawn_count[empty]
    env._proc_room_robot_spawn_pts[env_ids] = robot_spawn_xy
    env._proc_room_robot_spawn_count[env_ids] = robot_spawn_count

    if health_sink is not None:
        # A piece is counted once, however many bodies its form shows.
        for key, pieces in (("furniture", FURNITURE), ("clutter", CLUTTER), ("columns", COLUMNS)):
            names = {piece.name for piece in pieces}
            gone = sum(name in names for name in parked)
            left = sum(name in names for room in standing for name in room)
            health_sink.update({f"placed_{key}": gone + left, f"parked_{key}": gone})
        health_sink.update({
            "envs": B,
            "ladder_passes": ladder_passes,
            "bfs_failed": int(failed.sum()),
            "spawn_count_min": int(spawn_count.min()),
            # Free-space fragmentation. Spawn, goal and subgoal all draw from the
            # largest part. These measure the split, they do not police it. Sums
            # over the batch; divide by "envs" for the per-room mean.
            "free_components": int(n_components.sum()),
            "free_multi_component_envs": int((n_components > 1).sum()),
            "free_largest_share_sum": float(largest_share.double().sum()),
            "free_largest_share_min": float(largest_share.min()),
        })

    # --- Phase 5: Offset by env origins and write ---
    env_origins = env.scene.env_origins[env_ids]  # (B, 3)
    poses[:, :, 0] += env_origins[:, 0:1]
    poses[:, :, 1] += env_origins[:, 1:2]
    poses[:, :, 2] += env_origins[:, 2:3]

    # Write every slot in one batched call
    collection = env.scene["room_primitives"]
    all_object_ids = torch.arange(NUM_OBJECTS, device=device)
    collection.write_body_link_pose_to_sim_index(body_poses=poses, env_ids=env_ids, body_ids=all_object_ids)

    _pose_ceiling_surface(env, env_ids, p_ceil, ceiling_height_range, device)
