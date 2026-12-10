#!/usr/bin/env python3
"""Precompute a terrain-stratified Mavic survey route for Webots.

From the repository root, run ``./world/scripts/generate_survey_route.py``.
Edit DEFAULTS below for repeatable settings or pass command-line overrides.
This script only uses the Python standard library and ant_colony.py.
"""

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[2]
TERRAIN_FILE = ROOT / "world/protos/CatalinaTerrain.proto"
DEFAULT_OUTPUT = ROOT / "world/controllers/maveric_patrol/survey_route.csv"

# Edit these defaults for the normal project route. CLI flags override them.
DEFAULTS = {
    "waypoints": 20,
    "candidate_spacing": 500.0,
    "elevation_breaks": (150.0, 350.0),
    "slope_breaks": (10.0, 25.0),
    "start": (34988.9, 15793.9),
    "flight_clearance": 35.0,
    "path_waypoint_spacing": 250.0,
    "seed": 42,
    "ants": 30,
    "iterations": 100,
    "alpha": 1.0,
    "beta": 3.0,
    "evaporation": 0.3,
    "turn_weight": 10.0,
    "return_to_start": False,
    "output": DEFAULT_OUTPUT,
}


@dataclass(frozen=True)
class TerrainGrid:
    width: int
    height: int
    x_spacing: float
    y_spacing: float
    elevations: tuple

    def elevation_at(self, x, y):
        """Bilinearly sample the same grid used by CatalinaTerrain."""
        gx = min(max(x / self.x_spacing, 0.0), self.width - 1.0)
        gy = min(max(y / self.y_spacing, 0.0), self.height - 1.0)
        x0, y0 = int(gx), int(gy)
        x1, y1 = min(x0 + 1, self.width - 1), min(y0 + 1, self.height - 1)
        tx, ty = gx - x0, gy - y0
        h00 = self.elevations[y0 * self.width + x0]
        h10 = self.elevations[y0 * self.width + x1]
        h01 = self.elevations[y1 * self.width + x0]
        h11 = self.elevations[y1 * self.width + x1]
        return ((1 - ty) * ((1 - tx) * h00 + tx * h10)
                + ty * ((1 - tx) * h01 + tx * h11))

    def slope_at(self, ix, iy):
        """Estimate terrain slope in degrees with centered grid differences."""
        left, right = max(ix - 1, 0), min(ix + 1, self.width - 1)
        down, up = max(iy - 1, 0), min(iy + 1, self.height - 1)
        dzdx = (
            self.elevations[iy * self.width + right]
            - self.elevations[iy * self.width + left]
        ) / ((right - left) * self.x_spacing)
        dzdy = (
            self.elevations[up * self.width + ix]
            - self.elevations[down * self.width + ix]
        ) / ((up - down) * self.y_spacing)
        return math.degrees(math.atan(math.hypot(dzdx, dzdy)))


def load_terrain(filename=TERRAIN_FILE):
    """Read the first ElevationGrid from CatalinaTerrain.proto."""
    text = Path(filename).read_text(encoding="utf-8")

    def number(name, convert):
        match = re.search(rf"\b{name}\s+([\d.]+)", text)
        if not match:
            raise ValueError(f"Could not find {name} in {filename}")
        return convert(match.group(1))

    height_match = re.search(r"\bheight\s*\[([^]]+)\]", text)
    if not height_match:
        raise ValueError(
            f"Could not find an ElevationGrid height array in {filename}"
        )

    grid = TerrainGrid(
        width=number("xDimension", int),
        height=number("yDimension", int),
        x_spacing=number("xSpacing", float),
        y_spacing=number("ySpacing", float),
        elevations=tuple(map(float, height_match.group(1).split())),
    )
    expected = grid.width * grid.height
    if len(grid.elevations) != expected:
        raise ValueError(
            f"Terrain has {len(grid.elevations)} heights; expected {expected}"
        )
    if not all(math.isfinite(value) for value in grid.elevations):
        raise ValueError("Terrain heights must all be finite")
    if (grid.width < 2 or grid.height < 2
            or grid.x_spacing <= 0 or grid.y_spacing <= 0):
        raise ValueError("Terrain dimensions and grid spacing must be positive")
    return grid


def terrain_candidates(grid, spacing_m):
    """Sample land candidates at approximately spacing_m across the grid."""
    if not math.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("Candidate spacing must be a positive number of meters")

    x_stride = max(1, round(spacing_m / grid.x_spacing))
    y_stride = max(1, round(spacing_m / grid.y_spacing))
    cells = []
    for iy in range(0, grid.height, y_stride):
        for ix in range(0, grid.width, x_stride):
            elevation = grid.elevations[iy * grid.width + ix]
            # Catalina uses zero/near-zero elevations for water.
            if elevation <= 1.0:
                continue
            cells.append({
                "x": ix * grid.x_spacing,
                "y": iy * grid.y_spacing,
                "elevation": elevation,
                "slope": grid.slope_at(ix, iy),
            })
    return cells


def optimize_route(cells, options):
    # The optimizer lives at the repository root so Webots does not need to
    # add project-level paths or import any visualization packages.
    sys.path.insert(0, str(ROOT))
    from ant_colony import ant_colony_optimization, select_waypoints

    start = tuple(options.start)
    survey_cells = [
        cell for cell in cells
        if math.dist(start, (cell["x"], cell["y"])) >= 1e-6
    ]
    selected, _, _ = select_waypoints(
        survey_cells,
        options.waypoints,
        options.elevation_breaks,
        options.slope_breaks,
        seed=options.seed,
    )
    points = [start]
    records = [{
        "x": start[0],
        "y": start[1],
        "elevation": options.grid.elevation_at(*start),
        "slope": options.grid.slope_at(
            min(max(round(start[0] / options.grid.x_spacing), 0), options.grid.width - 1),
            min(max(round(start[1] / options.grid.y_spacing), 0), options.grid.height - 1),
        ),
    }]
    for cell in selected:
        point = (cell["x"], cell["y"])
        if math.dist(start, point) < 1e-6:
            continue
        points.append(point)
        records.append(cell)

    route, cost = ant_colony_optimization(
        points,
        ants=options.ants,
        iterations=options.iterations,
        alpha=options.alpha,
        beta=options.beta,
        evaporation=options.evaporation,
        turn_weight=options.turn_weight,
        return_to_start=options.return_to_start,
        seed=options.seed,
    )
    # The optimizer starts at record 0. Omit that first row: Webots takes off
    # at the drone's actual launch position. A final index 0 is retained for
    # routes configured to return to the start.
    ordered = [records[index] for index in route[1:]]
    return ordered, cost, len(selected)


def add_clearance_waypoints(grid, route, start, clearance, waypoint_spacing):
    """Densify route legs and set each target above that leg's highest terrain."""
    if not math.isfinite(waypoint_spacing) or waypoint_spacing <= 0:
        raise ValueError("Path waypoint spacing must be a positive number of meters")
    if not math.isfinite(clearance) or clearance <= 0:
        raise ValueError("Flight clearance must be a positive number of meters")

    terrain_sample_spacing = min(grid.x_spacing, grid.y_spacing) / 2.0
    waypoints = []
    previous = tuple(start)
    for endpoint in route:
        end_x, end_y = endpoint["x"], endpoint["y"]
        leg_start = previous
        leg_distance = math.hypot(end_x - leg_start[0], end_y - leg_start[1])
        waypoint_count = max(1, math.ceil(leg_distance / waypoint_spacing))
        for waypoint_index in range(1, waypoint_count + 1):
            fraction = waypoint_index / waypoint_count
            x = leg_start[0] + (end_x - leg_start[0]) * fraction
            y = leg_start[1] + (end_y - leg_start[1]) * fraction
            segment_distance = math.hypot(x - previous[0], y - previous[1])
            sample_count = max(
                1, math.ceil(segment_distance / terrain_sample_spacing)
            )
            segment_max_elevation = max(
                grid.elevation_at(
                    previous[0] + (x - previous[0]) * sample_index / sample_count,
                    previous[1] + (y - previous[1]) * sample_index / sample_count,
                )
                for sample_index in range(sample_count + 1)
            )
            ix = min(max(round(x / grid.x_spacing), 0), grid.width - 1)
            iy = min(max(round(y / grid.y_spacing), 0), grid.height - 1)
            elevation = grid.elevation_at(x, y)
            waypoints.append({
                "x": x,
                "y": y,
                "z": segment_max_elevation + clearance,
                "elevation": elevation,
                "slope": grid.slope_at(ix, iy),
                "segment_max_elevation": segment_max_elevation,
                "clearance": clearance,
            })
            previous = (x, y)
    return waypoints


def write_route(filename, cells, clearance):
    if not cells:
        raise ValueError("The optimized route contains no survey points")
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("order", "x", "y", "z", "elevation", "slope",
                        "segment_max_elevation", "clearance"),
            lineterminator="\n",
        )
        writer.writeheader()
        for order, cell in enumerate(cells, start=1):
            writer.writerow({
                "order": order,
                "x": f"{cell['x']:.3f}",
                "y": f"{cell['y']:.3f}",
                "z": f"{cell.get('z', cell['elevation'] + clearance):.3f}",
                "elevation": f"{cell['elevation']:.3f}",
                "slope": f"{cell['slope']:.3f}",
                "segment_max_elevation": (
                    f"{cell.get('segment_max_elevation', cell['elevation']):.3f}"
                ),
                "clearance": f"{cell.get('clearance', clearance):.3f}",
            })
    return destination


def make_parser():
    parser = argparse.ArgumentParser(
        description="Select and order Catalina terrain survey points for Webots."
    )
    parser.add_argument("--waypoints", type=int, default=DEFAULTS["waypoints"],
                        help="number of survey points (default: %(default)s)")
    parser.add_argument("--candidate-spacing", type=float,
                        default=DEFAULTS["candidate_spacing"], metavar="METERS",
                        help="approximate spacing between terrain candidates")
    parser.add_argument("--elevation-breaks", type=float, nargs=2,
                        default=DEFAULTS["elevation_breaks"], metavar=("LOW", "HIGH"))
    parser.add_argument("--slope-breaks", type=float, nargs=2,
                        default=DEFAULTS["slope_breaks"], metavar=("LOW", "HIGH"))
    parser.add_argument("--start", type=float, nargs=2, default=DEFAULTS["start"],
                        metavar=("X", "Y"), help="route origin in Webots coordinates")
    parser.add_argument("--flight-clearance", type=float,
                        default=DEFAULTS["flight_clearance"], metavar="METERS")
    parser.add_argument("--path-waypoint-spacing", type=float,
                        default=DEFAULTS["path_waypoint_spacing"], metavar="METERS",
                        help="maximum spacing between terrain-clearance waypoints")
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--ants", type=int, default=DEFAULTS["ants"])
    parser.add_argument("--iterations", type=int, default=DEFAULTS["iterations"])
    parser.add_argument("--alpha", type=float, default=DEFAULTS["alpha"])
    parser.add_argument("--beta", type=float, default=DEFAULTS["beta"])
    parser.add_argument("--evaporation", type=float, default=DEFAULTS["evaporation"])
    parser.add_argument("--turn-weight", type=float, default=DEFAULTS["turn_weight"])
    parser.add_argument("--return-to-start", action=argparse.BooleanOptionalAction,
                        default=DEFAULTS["return_to_start"],
                        help="add a final waypoint back at the route origin")
    parser.add_argument("--output", type=Path, default=DEFAULTS["output"],
                        help="route CSV consumed by maveric_patrol")
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    args.grid = load_terrain()
    if args.waypoints < 1:
        parser.error("--waypoints must be at least 1")
    if not math.isfinite(args.flight_clearance) or args.flight_clearance <= 0:
        parser.error("--flight-clearance must be positive")
    if (not math.isfinite(args.path_waypoint_spacing)
            or args.path_waypoint_spacing <= 0):
        parser.error("--path-waypoint-spacing must be positive")
    if not all(math.isfinite(value) for value in args.start):
        parser.error("--start coordinates must be finite")
    if not (0 <= args.start[0] <= (args.grid.width - 1) * args.grid.x_spacing
            and 0 <= args.start[1] <= (args.grid.height - 1) * args.grid.y_spacing):
        parser.error("--start must lie within the Catalina terrain bounds")
    if args.grid.elevation_at(*args.start) <= 1.0:
        parser.error("--start must lie over land")

    try:
        cells = terrain_candidates(args.grid, args.candidate_spacing)
    except ValueError as error:
        parser.error(str(error))
    start = tuple(args.start)
    cells = [
        cell for cell in cells
        if math.dist(start, (cell["x"], cell["y"])) >= 1e-6
    ]
    if args.waypoints > len(cells):
        parser.error(
            f"Requested {args.waypoints} survey points, but only {len(cells)} "
            "terrain candidates are available; reduce --waypoints or spacing."
        )
    try:
        route, cost, selected_count = optimize_route(cells, args)
    except ValueError as error:
        parser.error(str(error))
    route_start = (args.start[0], args.start[1])
    route = add_clearance_waypoints(
        args.grid, route, route_start, args.flight_clearance,
        args.path_waypoint_spacing,
    )
    output = write_route(args.output, route, args.flight_clearance)
    print(f"Terrain candidates: {len(cells)}")
    print(f"Survey points selected: {selected_count}")
    print(f"Terrain-clearance waypoints: {len(route)}")
    print(f"Route distance/turn cost: {cost:.2f}")
    print(
        f"Flight clearance: at least {args.flight_clearance:.1f} m above "
        "sampled terrain along each leg"
    )
    print(f"Path waypoint spacing: at most {args.path_waypoint_spacing:.1f} m")
    print(f"Wrote Webots route: {output}")


if __name__ == "__main__":
    main()
