"""What can stand in the procedural room. The generator places what the lists at the end hold, and knows no kind of it.

A kind is a ``Piece``, written out in its list or returned by a function, and that is all the generator reads: how the
thing can look, its ``forms``; where it may stand, its ``places``; and how ``often`` a room draws it. A function's
arguments are what may differ between two pieces of the kind; the rest is written inside it.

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

    A model file must hold a rigid body and a collider, since its spawner sets their values and adds neither. The tests
    see no more of a model than its box: that nothing in it is narrower than ``THIN``, or hangs where the lists allow no
    underside, is its author's to check.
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
    host: the room, or the name, without its number, of a kind earlier in the list; the place then counts only in a room
    where one stands, and its seat lies outside the host on one axis or both. ``gap`` is the metres it keeps from the
    walls, or from that side of the host.
    """

    x: Range
    y: Range
    gap: Range = (0, 0)
    turn: Range = (0, 0)
    by: str = "room"


class Piece(NamedTuple):
    """One thing in the room: placed, parked, counted and charged as one.

    Each placement draws one of ``forms``, all equally likely, and left or right: a mirrored piece has its parts and its
    seat along x on the other side. No part is mirrored itself, so its left and right have to look the same. Forms share
    the bodies that are alike, so a form that leaves parts out adds none.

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
WHITE = (0.85, 0.85, 0.82)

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


def bed(name: str, width: Range, length: float, height: Range) -> Piece:
    """A mattress down to the floor, of two halves that slide apart, with or without a board at its head."""
    head = (0.85, 1.0)
    halves = [box((width[1] / 2.0 + 0.05, length, height[1]), FABRIC, (x, 0, 1)) for x in (-1, 1)]
    return Piece(name, (
        Form((width, (length, length), height), tuple(halves)),
        Form((width, (length, length), head), (
            *(half._replace(at=(half.at[0], 0, -1)) for half in halves),
            *(box((width[1] / 2.0 + 0.05, THIN, head[1]), DARK_WOOD, (x, 1, 1)) for x in (-1, 1)),
        )),
    ), {WALL: 0.6, CORNER: 0.4}, often=0.4)


def sofa(name: str, width: float, depth: Range, height: Range) -> Piece:
    """A back and a seat, with an arm at both ends or at one."""
    back, arm = 0.2, 0.18
    body = (
        box((width, back, height[1]), FABRIC, (0, 1, 1)),
        box((width, depth[1] - back, 0.42), FABRIC, (0, -1, -1)),
        box((arm, depth[0], 0.6), FABRIC, (-1, -1, -1)),
    )
    size = ((width, width), depth, height)
    return Piece(name, (Form(size, (*body, box((arm, depth[0], 0.6), FABRIC, (1, -1, -1)))), Form(size, body)),
                 {WALL: 0.6, FREE: 0.4}, often=0.6)


def daybed(name: str, width: Range, depth: float, height: Range) -> Piece:
    """A long seat with a back at one end, out of which it slides."""
    head = 0.25
    return Piece(name, (Form((width, (depth, depth), height), (
        box((head, depth, height[1]), FABRIC, (-1, 0, 1)),
        box((width[1] - head, depth, 0.4), FABRIC, (1, 0, -1)),
    )),), {FREE: 0.5, WALL: 0.5}, often=0.5)


def block(name: str, color: RGB, width: Range, depth: float, height: Range, places: dict[Place, float],
          often: float = 1.0) -> Piece:
    """Two halves that slide apart, each as long as the least width: a wardrobe, a shelf, a carton, a wall. The greatest
    width is at most twice the least."""
    halves = tuple(box((width[0], depth, height[1]), color, (x, 0, 1)) for x in (-1, 1))
    return Piece(name, (Form((width, (depth, depth), height), halves),), places, often)


def kitchen(name: str, height: Range) -> Piece:
    """A row of two, three or four cupboards."""
    side = 0.6
    return Piece(name, tuple(
        Form(((n * side, n * side), (side, side), height),
             tuple(box((side, side, height[1]), WOOD, (2 * k / (n - 1) - 1, 0, 1)) for k in range(n)))
        for n in (2, 3, 4)
    ), {CORNER: 0.6, WALL: 0.4}, often=0.4)


def toilet(name: str, depth: Range, height: Range) -> Piece:
    """A bowl before its tank."""
    bowl, tank = 0.4, 0.2
    return Piece(name, (Form(((bowl, bowl), depth, height), (
        box((bowl, tank, height[1]), WHITE, (0, 1, 1)),
        cylinder(bowl, 0.42, WHITE, (0, -1, -1)),
    )),), {WALL: 1}, often=0.5)


def conifer(name: str, crowns: tuple[float, ...], height: Range) -> Piece:
    """A cone over a pot, in a few widths; the lower it is, the more of the pot it hides."""
    pot = cylinder(0.3, height[1] - height[0] + 0.1, DARK_WOOD, (0, 0, -1))
    return Piece(name, tuple(
        Form(((crown, crown), (crown, crown), height), (cone(crown, height[0], LEAF), pot)) for crown in crowns
    ), {CORNER: 0.4, WALL: 0.3, FREE: 0.3})


# ===========================================================================
# The room's pieces
# ===========================================================================

# No underside hangs between 0.20 and 0.35 m: it would meet the real robot's camera, and nothing in simulation. Both
# ends leave a margin: the simulated body touches up to 0.24 m, and the real camera ends at about 0.30 m.
# Everything but the walls stays under the lowest ceiling surface, 2.15 m.
# The weights are chosen, not measured, together with the numbers a room tries: most paths have to turn, some furniture
# has to stand mid-room, and plain boxes have to stay the minority. The largest kinds come less often, so that the floor
# stays open.

# Each stretch of wall takes the first one left that can be so long: 0.24 to 0.475 m, 0.475 to 0.95, 0.95 to 1.9 (two),
# 1.9 to 3.8 (two) or 3.8 to 7.6 (four). The three whole sides, of 4 to 7.5 m, and the two stretches beside the door, of
# at least 0.25 m each and 2 m together, never need more. A wall stands around the room, not at a place in it, and
# reaches the highest ceiling, so that no slit shows.
WALLS = [
    block(f"wall_panel_{i}", (0.75, 0.75, 0.75), width=(half, 2.0 * half), depth=0.15, height=(2.9, 2.9), places={})
    for i, half in enumerate((0.2375, 0.475, 0.95, 0.95, 1.9, 1.9, 3.8, 3.8, 3.8, 3.8))
]
# The large ones first: a room's pieces are tried in this order, and a large one finds its place in a still empty room.
# A piece that stands by another comes after it.
FURNITURE = [
    bed("furn_bed_0", width=(0.9, 1.6), length=2.0, height=(0.45, 0.55)),
    Piece("furn_nightstand_0", (
        solid(cylinder(0.4, 0.45, DARK_WOOD)),
        solid(cylinder(0.5, 0.55, DARK_WOOD)),
        solid(box((0.5, 0.4, 0.55), WOOD)),
    ), {Place(x=(2, 2), y=(1, 1), gap=(0.05, 0.2), by="furn_bed"): 9, WALL: 1}, often=0.7),
    kitchen("furn_kitchen_0", height=(0.85, 0.92)),
    corner_sofa("furn_corner_sofa_0", width=1.8, depth=(1.2, 1.5), height=(0.75, 0.95)),
    table("furn_low_table_0", width=(0.9, 1.1), depth=0.55, height=(0.45, 0.50), places={
        Place(x=(-0.5, 0.5), y=(-2, -2), gap=(0.35, 0.8), by="furn_corner_sofa"): 4, FREE: 1}),
    block("furn_tv_bench_0", DARK_WOOD, width=(1.2, 1.7), depth=0.4, height=(0.45, 0.6), often=0.4, places={
        Place(x=(-0.5, 0.5), y=(-2, -2), gap=(1.2, 2.0), turn=(180, 180), by="furn_corner_sofa"): 2, WALL: 1}),
    sofa("furn_sofa_0", width=1.6, depth=(0.8, 0.95), height=(0.75, 0.95)),
    daybed("furn_daybed_0", width=(1.55, 1.8), depth=0.7, height=(0.65, 0.8)),
    block("furn_wardrobe_0", DARK_WOOD, width=(1.0, 1.6), depth=0.6, height=(1.9, 2.1), often=0.4,
          places={WALL: 0.7, CORNER: 0.3}),
    table("furn_table_0", width=(1.0, 1.5), depth=0.8, height=(0.71, 0.78), places={FREE: 0.9, WALL: 0.1}),
    desk("furn_desk_0", width=(1.0, 1.5), depth=0.65, height=(0.70, 0.78)),
    round_table("furn_round_table_0", width=(0.9, 1.2), height=(0.70, 0.78)),
    *(block(f"furn_shelf_{i}", DARK_WOOD, width=(0.8, 1.6), depth=0.3, height=(1.5, 2.1), places={WALL: 1})
      for i in range(2)),
    armchair("furn_armchair_0", width=0.8, depth=(0.75, 0.9), height=(0.70, 0.95)),
    Piece("furn_pouf_0", (solid(cylinder(0.5, 0.42, FABRIC)), solid(cylinder(0.7, 0.38, FABRIC))), {
        Place(x=(-0.5, 0.5), y=(-2, -2), gap=(0.2, 0.7), by="furn_armchair"): 1, FREE: 1}),
    conifer("furn_conifer_0", crowns=(0.5, 0.65), height=(1.2, 1.4)),
    Piece("furn_beanbag_0", (solid(sphere(0.7, FABRIC)), solid(sphere(0.9, FABRIC))), {FREE: 0.5, CORNER: 0.5}),
    toilet("furn_toilet_0", depth=(0.55, 0.6), height=(0.75, 0.85)),
    block("furn_dresser_0", DARK_WOOD, width=(0.8, 1.4), depth=0.45, height=(0.75, 1.0), often=0.4,
          places={WALL: 0.8, CORNER: 0.2}),
    plant("furn_plant_0", crown=0.7, height=(1.1, 1.4)),
    plant("furn_plant_1", crown=0.5, height=(0.95, 1.4)),
    *(block(f"furn_cabinet_{i}", (0.45, 0.28, 0.10), width=(0.4, 0.7), depth=depth, height=(1.6, 2.1), often=0.8,
            places={WALL: 0.6, CORNER: 0.4}) for i, depth in enumerate((0.35, 0.55))),
]
# The last ones are the first the retry ladder takes, so the plain boxes stand there.
LOOSE = {
    Place(x=(-1, 1), y=(-1, 1), gap=(0.2, 0.2), turn=(-180, 180)): 0.6,  # anywhere
    Place(x=(-1, 1), y=(1, 1), gap=(0.0, 0.1), turn=(-180, 180)): 0.4,  # along the walls
}
CLUTTER = [
    Piece("clutter_cyl_0", (solid(cylinder(0.25, 0.3, (0.2, 0.5, 0.2))),), LOOSE),
    Piece("clutter_cyl_1", (solid(cylinder(0.35, 0.45, (0.2, 0.5, 0.2))),), LOOSE),
    Piece("clutter_sphere_0", (solid(sphere(0.3, (0.7, 0.4, 0.1))),), LOOSE),
    Piece("clutter_sphere_1", (solid(sphere(0.22, (0.7, 0.4, 0.1))),), LOOSE),
    Piece("clutter_cone_0", (solid(cone(0.24, 0.35, (0.8, 0.5, 0.1))),), LOOSE),
    Piece("clutter_cone_1", (solid(cone(0.34, 0.5, (0.8, 0.5, 0.1))),), LOOSE),
    Piece("clutter_capsule_0", (solid(capsule(0.2, 0.6, (0.3, 0.3, 0.6))),), LOOSE),
    Piece("clutter_capsule_1", (solid(capsule(0.26, 0.45, (0.3, 0.3, 0.6))),), LOOSE),
    Piece("clutter_bin_0", (solid(cylinder(0.28, 0.35, WOOD)), solid(cylinder(0.38, 0.65, WOOD))), LOOSE),
    Piece("clutter_bag_0", (solid(sphere(0.4, DARK_WOOD)), solid(sphere(0.5, DARK_WOOD))), LOOSE),
    Piece("clutter_planter_0", (solid(cylinder(0.3, 0.3, WOOD)), solid(cone(0.4, 0.8, LEAF))), LOOSE),
    Piece("clutter_drum_0", (solid(cylinder(0.33, 0.45, WOOD)), solid(cylinder(0.4, 0.5, WOOD))), LOOSE),
    *(block(f"clutter_flat_{i}", (0.5, 0.5, 0.2), width=(0.35, 0.6), depth=depth, height=(0.1, 0.2), places=LOOSE)
      for i, depth in enumerate((0.25, 0.45))),
    *(block(f"clutter_box_{i}", (0.6, 0.2, 0.2), width=(0.2, 0.4), depth=depth, height=(0.2, 0.4), places=LOOSE)
      for i, depth in enumerate((0.2, 0.25, 0.35, 0.4))),
]
COLUMNS = [
    Piece("clutter_tall_cyl_0", (solid(cylinder(0.15, 1.8, (0.4, 0.6, 0.3))),), {FREE: 1}),
    Piece("clutter_tall_cyl_1", (solid(cylinder(0.25, 2.1, (0.4, 0.6, 0.3))),), {FREE: 1}),
]
