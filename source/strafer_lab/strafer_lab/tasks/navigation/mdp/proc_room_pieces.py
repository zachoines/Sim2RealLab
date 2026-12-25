"""What can stand in the procedural room. The generator places what the lists at the end hold, and knows no kind of it.

A kind is a function that returns a ``Piece``, and a ``Piece`` is all that the generator reads: how the thing can look,
its ``forms``; where it may stand, its ``places``; and how ``often`` a room draws it. A function's arguments are what
may differ between two pieces of the kind; the rest is written inside it.

A seat says where one thing is in another, per axis, wherever a field is called ``at``, ``x`` or ``y``: any number from
-1, flush with the low side, over 0, the middle, to 1, flush with the high side. A place also knows 2 and -2, outside
that side.
"""

from __future__ import annotations

from typing import NamedTuple

import isaaclab.sim as sim_utils

XYZ = tuple[float, float, float]
RGB = tuple[float, float, float]
Range = tuple[float, float]  # the least and the greatest a placement may draw


class Outline(NamedTuple):
    """A rectangle, or a disc of diameter x, that a part covers on the floor; ``at`` is its seat in the part's box."""

    size: tuple[float, float]
    is_round: bool = False
    at: tuple[float, float] = (0, 0)


class Part(NamedTuple):
    """One rigid body of a piece. ``spawn`` makes it, with its origin at the centre of its ``size``, the upright box
    around it.

    The grid marks its ``footprint`` and the reward measures to it, so together the outlines must cover all that the
    camera sees of the part from above. ``at`` is its seat in the piece's box; between floor and top it moves with the
    height.
    """

    spawn: sim_utils.RigidObjectSpawnerCfg
    size: XYZ
    footprint: tuple[Outline, ...]
    at: XYZ = (0, 0, 1)


class Form(NamedTuple):
    """One way a piece can look: the parts it shows, in a box whose sides each placement draws from their ranges.

    Every part keeps its seat in the box, and no body changes its size: the footprint varies because parts slide apart
    as the box widens, the height because a part at the top that is taller than the box reaches into the floor. The +y
    side is the back, so what is highest does not stand at the front. A part stands on the floor or touches another;
    what touches does so at every size.
    """

    size: tuple[Range, Range, Range]
    parts: tuple[Part, ...]


class Place(NamedTuple):
    """Where a piece may stand: its seat in the room, seen from any of the four walls as the back, or by another piece.

    ``x`` and ``y`` are the seat of the box around it, and ``turn`` is its angle to the host in degrees. ``by`` is the
    host: the room, or a kind that stands earlier in the list; the place then counts only in a room where one stands,
    and its seat lies outside the host on one axis or both. ``gap`` is the metres it keeps from the walls, or from that
    side of the host.
    """

    x: Range
    y: Range
    gap: Range = (0, 0)
    turn: Range = (0, 0)
    by: str = "room"


class Piece(NamedTuple):
    """One thing in the room: placed, parked, counted and charged as one.

    Each placement draws one of ``forms``, all equally likely, and left or right: a mirrored piece has its parts and its
    seat along x on the other side. Forms share the bodies that are alike, so a form that leaves parts out adds none.

    ``places`` gives each place its weight, against the others that the room offers. The first drawn is tried first, the
    others where it finds no room. ``often`` is the weight in the draw of a room's pieces. All weights are above 0.
    ``name`` is the list, the kind and a number; tools count by the kind.
    """

    name: str
    forms: tuple[Form, ...]
    places: dict[Place, float]
    often: float = 1.0


# The narrowest a part may be, just over the stereo baseline of 9.5 cm: beside a thinner one the depth noise marks too
# many pixels invalid.
THIN = 0.1

WOOD, DARK_WOOD, FABRIC, LEAF = (0.55, 0.35, 0.15), (0.50, 0.30, 0.12), (0.40, 0.25, 0.55), (0.2, 0.45, 0.15)

WALL = Place(x=(-1, 1), y=(1, 1))  # the back to a wall, anywhere along it
CORNER = Place(x=(-1, -1), y=(1, 1))  # the same, with the low side of x at the next wall
FREE = Place(x=(-1, 1), y=(-1, 1), gap=(0.5, 0.5), turn=(-180, 180))  # off the walls, at any angle


# ===========================================================================
# Parts, and the form of a single one
# ===========================================================================


def box(size: XYZ, color: RGB, at: XYZ = (0, 0, 1)) -> Part:
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=color)
    return Part(sim_utils.CuboidCfg(size=size, visual_material=material), size, (Outline(size[:2]),), at)


def cylinder(diameter: float, height: float, color: RGB, at: XYZ = (0, 0, 1)) -> Part:
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=color)
    spawn = sim_utils.CylinderCfg(radius=diameter / 2.0, height=height, visual_material=material)
    return Part(spawn, (diameter, diameter, height), (Outline((diameter, diameter), True),), at)


def cone(diameter: float, height: float, color: RGB) -> Part:
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=color)
    spawn = sim_utils.ConeCfg(radius=diameter / 2.0, height=height, visual_material=material)
    return Part(spawn, (diameter, diameter, height), (Outline((diameter, diameter), True),))


def sphere(diameter: float, color: RGB) -> Part:
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=color)
    spawn = sim_utils.SphereCfg(radius=diameter / 2.0, visual_material=material)
    return Part(spawn, (diameter, diameter, diameter), (Outline((diameter, diameter), True),))


def capsule(diameter: float, height: float, color: RGB) -> Part:
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=color)
    middle = round(height - diameter, 6)  # the simulator's height leaves out the two half-spheres
    spawn = sim_utils.CapsuleCfg(radius=diameter / 2.0, height=middle, visual_material=material)
    return Part(spawn, (diameter, diameter, height), (Outline((diameter, diameter), True),))


def solid(part: Part) -> Form:
    """One part, always of the same size."""
    return Form(tuple((side, side) for side in part.size), (part,))


# ===========================================================================
# Kinds
# ===========================================================================


def table(name: str, width: Range, depth: float, height: Range, places: dict[Place, float]) -> Piece:
    """Four legs under a top of two plates that slide apart."""
    plate = (width[1] / 2.0 + 0.05, depth, THIN)  # at the greatest width the two still overlap
    return Piece(name, (Form((width, (depth, depth), height), (
        *(box(plate, WOOD, (x, 0, 1)) for x in (-1, 1)),
        *(box((THIN, THIN, height[1]), WOOD, (x, y, 1)) for x in (-1, 1) for y in (-1, 1)),
    )),), places)


def desk(name: str, width: Range, depth: float, height: Range) -> Piece:
    """A table on two sides, open in front, with or without a panel at its back."""
    size, plate = (width, (depth, depth), height), (width[1] / 2.0 + 0.05, depth, THIN)
    open_behind = (
        *(box(plate, DARK_WOOD, (x, 0, 1)) for x in (-1, 1)),
        *(box((THIN, depth, height[1]), DARK_WOOD, (x, 0, 1)) for x in (-1, 1)),
    )
    panel = tuple(box((plate[0], THIN, height[1]), DARK_WOOD, (x, 1, 1)) for x in (-1, 1))
    forms = Form(size, open_behind + panel), Form(size, open_behind)
    return Piece(name, forms, {WALL: 0.6, CORNER: 0.15, FREE: 0.25})


def round_table(name: str, width: Range, height: Range) -> Piece:
    """A column on a foot, under a top of two discs that slide apart from a round one to a long one."""
    disc = width[0]
    return Piece(name, (Form((width, (disc, disc), height), (
        *(cylinder(disc, THIN, WOOD, (x, 0, 1)) for x in (-1, 1)),
        cylinder(0.16, height[1], WOOD),
        cylinder(0.5, THIN, WOOD, (0, 0, -1)),
    )),), {FREE: 1})


def armchair(name: str, width: float, depth: Range, height: Range) -> Piece:
    """A back, and a seat that slides out from under it."""
    back = 0.2
    return Piece(name, (Form(((width, width), depth, height), (
        box((width, back, height[1]), FABRIC, (0, 1, 1)),
        box((width, depth[1] - back, 0.42), FABRIC, (0, -1, -1)),
    )),), {WALL: 0.35, CORNER: 0.25, FREE: 0.4})


def corner_sofa(name: str, width: float, depth: Range, height: Range) -> Piece:
    """A back and a seat, with or without a chaise that slides out from under the seat, on the side of the corner."""
    back, seat = 0.2, 0.85
    straight = (box((width, back, height[1]), FABRIC, (0, 1, 1)), box((width, seat, 0.42), FABRIC, (0, 1, -1)))
    chaise = box((0.75, depth[0] - back, 0.42), FABRIC, (-1, -1, -1))
    return Piece(name, (
        Form(((width, width), depth, height), (*straight, chaise)),
        Form(((width, width), (seat, seat), height), straight),
    ), {CORNER: 0.5, WALL: 0.35, FREE: 0.15})


def plant(name: str, crown: float, height: Range) -> Piece:
    """A pot, and a crown whose stem reaches down to it at every height."""
    pot = 0.36
    beside_a_seat = Place(x=(2, 2), y=(0, 1), gap=(0.05, 0.3), by="furn_armchair")
    return Piece(name, (Form(((crown, crown), (crown, crown), height), (
        sphere(crown, LEAF),
        cylinder(THIN, height[1] - pot, LEAF),
        cylinder(0.34, pot, LEAF, (0, 0, -1)),
    )),), {beside_a_seat: 0.5, CORNER: 0.35, WALL: 0.25, FREE: 0.4})


# ===========================================================================
# The room's pieces
# ===========================================================================

# No underside hangs between 0.20 and 0.35 m: it would meet the real robot's camera, and nothing in simulation.
# Everything but the walls stays under the lowest ceiling surface, 2.15 m.

# The longest first: a stretch of wall is packed in this order. A wall stands around the room, not at a place in it.
WALLS = [
    *(Piece(f"wall_long_{i}", (solid(box((2.0, 0.15, 2.7), (0.75, 0.75, 0.75))),), {}) for i in range(8)),
    *(Piece(f"wall_med_{i}", (solid(box((1.0, 0.15, 2.7), (0.70, 0.70, 0.72))),), {}) for i in range(8)),
    *(Piece(f"wall_short_{i}", (solid(box((0.5, 0.15, 2.7), (0.65, 0.65, 0.68))),), {}) for i in range(4)),
]
# The large ones first: a room's pieces are tried in this order, and a large one finds its place in a still empty room.
# A piece that stands by another comes after it.
FURNITURE = [
    corner_sofa("furn_corner_sofa_0", width=1.8, depth=(1.2, 1.5), height=(0.75, 0.95)),
    table("furn_low_table_0", width=(0.9, 1.1), depth=0.55, height=(0.45, 0.50), places={
        Place(x=(-0.5, 0.5), y=(-2, -2), gap=(0.35, 0.8), by="furn_corner_sofa"): 4, FREE: 1}),
    table("furn_table_0", width=(1.0, 1.5), depth=0.8, height=(0.71, 0.78), places={FREE: 0.9, WALL: 0.1}),
    desk("furn_desk_0", width=(1.0, 1.5), depth=0.65, height=(0.70, 0.78)),
    round_table("furn_round_table_0", width=(0.9, 1.2), height=(0.70, 0.78)),
    *(Piece(f"furn_shelf_{i}", (solid(box((1.2, 0.3, 2.0), DARK_WOOD)),), {WALL: 1}) for i in range(2)),
    armchair("furn_armchair_0", width=0.8, depth=(0.75, 0.9), height=(0.70, 0.95)),
    plant("furn_plant_0", crown=0.7, height=(1.1, 1.4)),
    plant("furn_plant_1", crown=0.5, height=(0.95, 1.4)),
    *(Piece(f"furn_cabinet_{i}", (solid(box((0.5, 0.5, 2.1), (0.45, 0.28, 0.10))),), {WALL: 0.6, CORNER: 0.4}, 0.8)
      for i in range(2)),
]
# The last ones are the first the retry ladder takes, so the plain boxes stand there.
LOOSE = {
    Place(x=(-1, 1), y=(-1, 1), gap=(0.2, 0.2), turn=(-180, 180)): 0.6,  # anywhere
    Place(x=(-1, 1), y=(1, 1), gap=(0.0, 0.1), turn=(-180, 180)): 0.4,  # along the walls, which leaves the middle open
}
CLUTTER = [
    *(Piece(f"clutter_cyl_{i}", (solid(cylinder(0.3, 0.4, (0.2, 0.5, 0.2))),), LOOSE) for i in range(2)),
    Piece("clutter_sphere_0", (solid(sphere(0.3, (0.7, 0.4, 0.1))),), LOOSE),
    Piece("clutter_sphere_1", (solid(sphere(0.22, (0.7, 0.4, 0.1))),), LOOSE),
    Piece("clutter_cone_0", (solid(cone(0.24, 0.35, (0.8, 0.5, 0.1))),), LOOSE),
    Piece("clutter_cone_1", (solid(cone(0.34, 0.5, (0.8, 0.5, 0.1))),), LOOSE),
    Piece("clutter_capsule_0", (solid(capsule(0.2, 0.6, (0.3, 0.3, 0.6))),), LOOSE),
    Piece("clutter_capsule_1", (solid(capsule(0.26, 0.45, (0.3, 0.3, 0.6))),), LOOSE),
    *(Piece(f"clutter_flat_{i}", (solid(box((0.4, 0.4, 0.15), (0.5, 0.5, 0.2))),), LOOSE) for i in range(2)),
    *(Piece(f"clutter_box_{i}", (solid(box((0.3, 0.3, 0.3), (0.6, 0.2, 0.2))),), LOOSE) for i in range(4)),
]
COLUMNS = [Piece(f"clutter_tall_cyl_{i}", (solid(cylinder(0.2, 1.8, (0.4, 0.6, 0.3))),), {FREE: 1}) for i in range(2)]
