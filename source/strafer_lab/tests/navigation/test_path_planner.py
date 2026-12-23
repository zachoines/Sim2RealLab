"""Unit tests for the grid A* path planner.

Pure numpy — no Isaac Sim, no torch. Grids mirror the procedural-room
rasterization convention: row = x index, col = y index, origin at the
bottom-left corner, cell centers at ``idx * res + origin + res / 2``.
"""

from __future__ import annotations

import numpy as np
import pytest

from strafer_lab.tasks.navigation.path_planner import (
    InvalidEndpointError,
    NoPathError,
    perturb_waypoints,
    plan_path,
    resample_polyline,
)

GRID = 80
RES = 0.1
ORIGIN = (-GRID * RES / 2.0, -GRID * RES / 2.0)
SPACING = 0.05


def _xy_to_cell(x: float, y: float) -> tuple[int, int]:
    return (
        int(np.floor((x - ORIGIN[0]) / RES)),
        int(np.floor((y - ORIGIN[1]) / RES)),
    )


def _open_grid() -> np.ndarray:
    return np.ones((GRID, GRID), dtype=bool)


def _grid_with_doorway(gap_lo: int = 38, gap_hi: int = 42) -> np.ndarray:
    """Wall across the middle row (x = 0) with a doorway gap in y."""
    free = _open_grid()
    free[40, :] = False
    free[40, gap_lo:gap_hi] = True
    return free


def _assert_collision_free(path: np.ndarray, free: np.ndarray) -> None:
    for x, y in path:
        r, c = _xy_to_cell(float(x), float(y))
        assert free[r, c], f"waypoint ({x:.3f}, {y:.3f}) lies in occupied cell ({r}, {c})"


def _arc_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def test_plan_through_doorway_is_collision_free_and_bounded():
    free = _grid_with_doorway()
    start = np.array([-2.0, -2.0])
    goal = np.array([2.0, 2.0])
    path = plan_path(
        start, goal, free,
        grid_res=RES, grid_origin_xy=ORIGIN, discretization_m=SPACING,
    )
    assert path.shape[0] >= 2 and path.shape[1] == 2
    np.testing.assert_allclose(path[0], start, atol=1e-5)
    np.testing.assert_allclose(path[-1], goal, atol=1e-5)
    _assert_collision_free(path, free)
    straight = float(np.linalg.norm(goal - start))
    assert straight <= _arc_length(path) <= 3.0 * straight


def test_plan_routes_through_the_gap_not_the_wall():
    free = _grid_with_doorway(gap_lo=38, gap_hi=42)
    path = plan_path(
        np.array([-2.0, 0.0]), np.array([2.0, 0.0]), free,
        grid_res=RES, grid_origin_xy=ORIGIN, discretization_m=SPACING,
    )
    # Where the path crosses x = 0 it must be inside the doorway's y-band.
    crossing_ys = path[np.abs(path[:, 0]) < 0.15][:, 1]
    assert len(crossing_ys) > 0
    y_lo = 38 * RES + ORIGIN[1]
    y_hi = 42 * RES + ORIGIN[1]
    assert ((crossing_ys >= y_lo - RES) & (crossing_ys <= y_hi + RES)).all()


def test_waypoints_are_uniformly_spaced():
    free = _open_grid()
    path = plan_path(
        np.array([-3.0, -3.0]), np.array([3.0, 2.0]), free,
        grid_res=RES, grid_origin_xy=ORIGIN, discretization_m=SPACING,
    )
    deltas = np.linalg.norm(np.diff(path, axis=0), axis=1)
    # Interior spacing is exact; the final segment may be shorter.
    assert (deltas[:-1] <= SPACING + 1e-5).all()
    assert (deltas[:-1] >= SPACING - 1e-5).all()
    assert deltas[-1] <= SPACING + 1e-5


def test_no_path_raises():
    free = _open_grid()
    free[40, :] = False  # sealed wall, no doorway
    with pytest.raises(NoPathError):
        plan_path(
            np.array([-2.0, 0.0]), np.array([2.0, 0.0]), free,
            grid_res=RES, grid_origin_xy=ORIGIN, discretization_m=SPACING,
        )


def test_coincident_endpoints_raise():
    with pytest.raises(InvalidEndpointError):
        plan_path(
            np.array([1.0, 1.0]), np.array([1.0, 1.0]), _open_grid(),
            grid_res=RES, grid_origin_xy=ORIGIN, discretization_m=SPACING,
        )


def test_endpoint_outside_grid_raises():
    with pytest.raises(InvalidEndpointError):
        plan_path(
            np.array([-100.0, 0.0]), np.array([2.0, 0.0]), _open_grid(),
            grid_res=RES, grid_origin_xy=ORIGIN, discretization_m=SPACING,
        )


def test_start_deep_in_obstacle_raises():
    free = _open_grid()
    free[10:30, 10:30] = False  # 2 m x 2 m block
    blocked_center = np.array([
        20 * RES + ORIGIN[0] + RES / 2.0,
        20 * RES + ORIGIN[1] + RES / 2.0,
    ])
    with pytest.raises(InvalidEndpointError):
        plan_path(
            blocked_center, np.array([3.0, 3.0]), free,
            grid_res=RES, grid_origin_xy=ORIGIN, discretization_m=SPACING,
            snap_radius_m=0.3,
        )


def test_start_just_inside_obstacle_snaps_to_free():
    free = _open_grid()
    free[40:43, :] = False  # 0.3 m-thick slab
    # One cell deep into the slab; nearest free cell is within snap radius.
    start = np.array([40 * RES + ORIGIN[0] + RES / 2.0, 0.0])
    path = plan_path(
        start, np.array([-3.0, 0.0]), free,
        grid_res=RES, grid_origin_xy=ORIGIN, discretization_m=SPACING,
        snap_radius_m=0.3,
    )
    # The path starts at the robot's exact (occupied) pose, so its head may
    # cross the occupied cell — but it must escape within the snap radius
    # and stay free from there on.
    dist_from_start = np.linalg.norm(path - start, axis=1)
    _assert_collision_free(path[dist_from_start > 0.3], free)
    np.testing.assert_allclose(path[0], start, atol=1e-5)


def test_resample_polyline_preserves_endpoints():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    out = resample_polyline(pts, 0.05)
    np.testing.assert_allclose(out[0], pts[0], atol=1e-6)
    np.testing.assert_allclose(out[-1], pts[-1], atol=1e-6)
    assert len(out) == pytest.approx(2.0 / 0.05, abs=2)


def test_perturbation_is_bounded_and_stays_free():
    free = _grid_with_doorway()
    path = plan_path(
        np.array([-2.0, -2.0]), np.array([2.0, 2.0]), free,
        grid_res=RES, grid_origin_xy=ORIGIN, discretization_m=SPACING,
    )
    noise_std = 0.025
    rng = np.random.default_rng(7)
    noised = perturb_waypoints(
        path, noise_std, free, grid_res=RES, grid_origin_xy=ORIGIN, rng=rng,
    )
    # Endpoints exact.
    np.testing.assert_allclose(noised[0], path[0], atol=1e-6)
    np.testing.assert_allclose(noised[-1], path[-1], atol=1e-6)
    # Truncated at two sigma per axis -> displacement <= 2 * sigma * sqrt(2).
    disp = np.linalg.norm(noised - path, axis=1)
    assert disp.max() <= 2.0 * noise_std * np.sqrt(2.0) + 1e-6
    assert disp.max() > 0.0  # noise actually applied
    _assert_collision_free(noised, free)


def test_zero_noise_is_identity():
    free = _open_grid()
    path = plan_path(
        np.array([-2.0, 0.0]), np.array([2.0, 0.0]), free,
        grid_res=RES, grid_origin_xy=ORIGIN, discretization_m=SPACING,
    )
    out = perturb_waypoints(
        path, 0.0, free, grid_res=RES, grid_origin_xy=ORIGIN,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(out, path)


# ---------------------------------------------------------------------------
# The optional clearance
# ---------------------------------------------------------------------------

CLEARANCE = 0.25
# A cell is blocked when its centre is nearer than the clearance to an occupied cell's square: on this grid, the 5 x 5
# cells around it.
_BLOCKED_REACH = 2


def _cluttered_grid(seed: int, share: float = 0.008) -> tuple[np.ndarray, np.ndarray]:
    """Scattered occupied cells and the free grid that keeps ``CLEARANCE`` from them; both planning ends are open."""
    occupied = np.random.default_rng(seed).random((GRID, GRID)) < share
    for x, y in ((-3.0, -3.0), (3.0, 3.0)):
        r, c = _xy_to_cell(x, y)
        occupied[r - 5:r + 6, c - 5:c + 6] = False
    free = np.ones((GRID, GRID), dtype=bool)
    k = _BLOCKED_REACH
    for r, c in np.argwhere(occupied):
        free[max(r - k, 0):r + k + 1, max(c - k, 0):c + k + 1] = False
    return occupied, free


def _distance_to_occupied(points: np.ndarray, occupied: np.ndarray) -> np.ndarray:
    """Each point's distance to the nearest occupied cell's square, by direct search."""
    centres = (np.argwhere(occupied) + 0.5) * RES + np.array(ORIGIN)
    gap = np.maximum(np.abs(np.asarray(points, dtype=np.float64)[:, None] - centres[None]) - RES / 2.0, 0.0)
    return np.hypot(gap[..., 0], gap[..., 1]).min(axis=1)


def _clearance_paths(with_clearance: bool, seeds=range(12)):
    """Planned and noised paths across cluttered grids, with the occupied grid of each."""
    extra = {}
    for seed in seeds:
        occupied, free = _cluttered_grid(seed)
        if with_clearance:
            extra = {"occupancy": occupied, "clearance_m": CLEARANCE}
        grid = dict(grid_res=RES, grid_origin_xy=ORIGIN, **extra)
        path = plan_path(np.array([-3.05, -3.05]), np.array([2.95, 2.95]), free, discretization_m=SPACING, **grid)
        yield path, perturb_waypoints(path, 0.025, free, rng=np.random.default_rng(seed), **grid), occupied


def test_a_clearance_holds_on_the_planned_and_the_noised_path():
    """Half-cell samples keep it exactly; the waypoints between them, within the 1.3 mm a straight stretch can lose;
    a waypoint the noise moves, exactly. Without the clearance the same grids give nearer paths."""
    planned, moved, without = [], [], []
    for path, noised, occupied in _clearance_paths(True):
        planned.append(_distance_to_occupied(path, occupied).min())
        shifted = (noised != path).any(axis=1)
        assert shifted.any()
        moved.append(_distance_to_occupied(noised[shifted], occupied).min())
    for path, noised, occupied in _clearance_paths(False):
        without.append((_distance_to_occupied(path, occupied).min(), _distance_to_occupied(noised, occupied).min()))
    assert min(planned) >= CLEARANCE - 0.0013
    assert min(moved) >= CLEARANCE - 1.1e-6
    assert min(p for p, _ in without) < 0.24 and min(n for _, n in without) < 0.23


def test_the_distance_test_is_the_distance():
    """Against a direct search, on random points on and off the grid and on every free cell's centre in float32."""
    from strafer_lab.tasks.navigation.path_planner import planner

    rng = np.random.default_rng(3)
    for seed in range(4):
        occupied, free = _cluttered_grid(seed, share=0.02)
        test = planner._ClearanceTest(free, occupied, CLEARANCE, ORIGIN, RES)
        points = rng.uniform(-4.3, 4.3, (4000, 2))
        cell = np.floor((points - np.array(ORIGIN)) / RES).astype(int)
        on_grid = ((cell >= 0) & (cell < GRID)).all(axis=1)
        want = np.zeros(len(points), dtype=bool)
        want[on_grid] = free[cell[on_grid, 0], cell[on_grid, 1]]
        want &= _distance_to_occupied(points, occupied) >= CLEARANCE - 1e-6
        got = test.holds(points)
        np.testing.assert_array_equal(got, want)
        assert got.any() and (~got & on_grid).any()
        centres = ((np.argwhere(free) + 0.5) * RES + np.array(ORIGIN)).astype(np.float32)
        assert test.holds(centres).all()


def test_a_shift_is_scaled_back_not_dropped():
    """A path at exactly the clearance beside a wall, with a shift toward it at some waypoints and away at others: the
    ones away move in full, and the ones toward it stay where they are, since any part of theirs breaks the clearance.
    A path a little farther off takes the part of the shift that fits."""
    occupied = np.zeros((GRID, GRID), dtype=bool)
    occupied[:, 40] = True  # the wall's face is at y = 0
    free = np.ones((GRID, GRID), dtype=bool)
    free[:, 40 - _BLOCKED_REACH:41 + _BLOCKED_REACH] = False
    grid = dict(grid_res=RES, grid_origin_xy=ORIGIN, occupancy=occupied, clearance_m=CLEARANCE)
    partial = 0
    for off, seed in ((0.0, 11), (0.01, 11), (0.01, 12), (0.01, 13)):
        x = np.arange(-2.0, 2.0 + 1e-9, SPACING)
        path = np.stack([x, np.full_like(x, -CLEARANCE - off)], axis=1).astype(np.float32)
        full = perturb_waypoints(path, 0.025, np.ones_like(free), grid_res=RES, grid_origin_xy=ORIGIN,
                                 rng=np.random.default_rng(seed))
        got = perturb_waypoints(path, 0.025, free, rng=np.random.default_rng(seed), **grid)
        shift, kept = (full - path)[1:-1], (got - path)[1:-1]
        assert (got[1:-1, 1] <= -CLEARANCE + 1.1e-6).all()
        away = shift[:, 1] < 0.0
        assert away.any() and (~away).any()
        np.testing.assert_array_equal(kept[away], shift[away])
        part = np.linalg.norm(kept, axis=1) / np.linalg.norm(shift, axis=1)
        np.testing.assert_allclose(part * 8.0, np.round(part * 8.0), atol=1e-3)
        fits = np.floor(np.clip(off / np.maximum(shift[:, 1], 1e-9), 0.0, 1.0) * 8.0 + 1e-4) / 8.0
        np.testing.assert_allclose(part[~away], fits[~away], atol=1e-3)
        partial += int(((part > 0.0) & (part < 1.0)).sum())
    assert partial > 0


def test_the_clearance_draws_no_extra_noise():
    """The random stream is at the same place after the noise step with and without it."""
    after = []
    for extra in ({}, {"clearance_m": CLEARANCE}):
        occupied, free = _cluttered_grid(5)
        extra = {"occupancy": occupied, **extra} if extra else {}
        x = np.arange(0.0, 1.0, SPACING)
        rng = np.random.default_rng(2)
        perturb_waypoints(np.stack([x, x], axis=1), 0.025, free, grid_res=RES, grid_origin_xy=ORIGIN, rng=rng, **extra)
        after.append(rng.random(4))
    np.testing.assert_array_equal(*after)


def test_a_start_inside_the_clearance_can_leave():
    occupied = np.zeros((GRID, GRID), dtype=bool)
    occupied[40, 40] = True
    free = np.ones((GRID, GRID), dtype=bool)
    free[40 - _BLOCKED_REACH:41 + _BLOCKED_REACH, 40 - _BLOCKED_REACH:41 + _BLOCKED_REACH] = False
    start = np.array([0.18, 0.05])
    assert _distance_to_occupied(start[None], occupied)[0] < CLEARANCE
    path = plan_path(start, np.array([-2.0, 0.05]), free, grid_res=RES, grid_origin_xy=ORIGIN,
                     occupancy=occupied, clearance_m=CLEARANCE)
    np.testing.assert_allclose(path[0], start, atol=1e-6)
    near = _distance_to_occupied(path, occupied)
    out = int(np.argmax(near >= CLEARANCE - 0.0013))
    assert (np.diff(near[: out + 1]) > 0.0).all() and (near[out:] >= CLEARANCE - 0.0013).all()


@pytest.mark.parametrize("extra", (
    {"occupancy": np.zeros((GRID, GRID), dtype=bool)}, {"clearance_m": CLEARANCE},
    {"occupancy": np.zeros((GRID, GRID - 1), dtype=bool), "clearance_m": CLEARANCE},
    {"occupancy": np.zeros((GRID, GRID), dtype=bool), "clearance_m": 0.0},
))
def test_a_partial_or_mismatched_clearance_is_refused(extra):
    grid = dict(grid_res=RES, grid_origin_xy=ORIGIN, **extra)
    with pytest.raises(ValueError):
        plan_path(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), _open_grid(), **grid)
    with pytest.raises(ValueError):
        perturb_waypoints(np.zeros((5, 2)), 0.025, _open_grid(), rng=np.random.default_rng(0), **grid)
