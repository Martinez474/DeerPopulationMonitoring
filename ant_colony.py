import math
import random


def ant_colony_optimization(
    points,
    ants=30,
    iterations=100,
    alpha=1.0,
    beta=3.0,
    evaporation=0.3,
    turn_weight=0.0,
    return_to_start=False,
    seed=42,
):
    """
    Find a short route visiting every point once, starting at index 0.

    points: coordinates such as [(0, 0), (10, 5), (20, 15)]
    alpha: influence of pheromone
    beta: preference for shorter moves
    evaporation: fraction of pheromone removed each iteration
    turn_weight: optional turning penalty; 0 optimizes distance only

    Returns (route_indices, route_cost).
    Cost = distance + turn_weight * total turn angle in radians.
    This heuristic does not guarantee the global optimum.
    """
    points = [tuple(map(float, point)) for point in points]
    n = len(points)

    if not points or not points[0]:
        raise ValueError("Provide at least one coordinate.")

    if any(
        len(p) != len(points[0]) or not all(map(math.isfinite, p))
        for p in points
    ):
        raise ValueError("Coordinates must be finite and have equal dimensions.")

    if any(
        not isinstance(v, int) or isinstance(v, bool) or v < 1
        for v in (ants, iterations)
    ):
        raise ValueError("ants and iterations must be positive integers.")

    if not math.isfinite(evaporation) or not 0 < evaporation < 1:
        raise ValueError("evaporation must be between 0 and 1.")

    if any(
        not math.isfinite(v) or v < 0
        for v in (alpha, beta, turn_weight)
    ):
        raise ValueError(
            "alpha, beta and turn_weight must be finite and nonnegative."
        )

    rng = random.Random(seed)

    distances = [
        [math.dist(a, b) for b in points]
        for a in points
    ]
    pheromones = [[1.0] * n for _ in range(n)]

    def turn(a, b, c):
        incoming = [y - x for x, y in zip(points[a], points[b])]
        outgoing = [y - x for x, y in zip(points[b], points[c])]
        denominator = math.hypot(*incoming) * math.hypot(*outgoing)

        if denominator == 0:
            return 0.0

        cosine = sum(x * y for x, y in zip(incoming, outgoing)) / denominator
        return math.acos(max(-1.0, min(1.0, cosine)))

    def route_cost(route):
        distance = sum(
            distances[a][b] for a, b in zip(route, route[1:])
        )
        turning = sum(
            turn(a, b, c)
            for a, b, c in zip(route, route[1:], route[2:])
        )

        if return_to_start and n >= 3:
            turning += turn(route[-2], route[0], route[1])

        return distance + turn_weight * turning

    best_route = list(range(n))

    if return_to_start and n > 1:
        best_route.append(0)

    best_cost = route_cost(best_route)
    deposit_scale = max(best_cost, 1.0)

    for _ in range(iterations):
        colony = []

        for _ in range(ants):
            route = [0]
            unvisited = set(range(1, n))

            while unvisited:
                current = route[-1]
                candidates = sorted(unvisited)
                log_weights = []

                for candidate in candidates:
                    cost = distances[current][candidate]

                    if len(route) >= 2:
                        cost += turn_weight * turn(
                            route[-2], current, candidate
                        )

                    log_weights.append(
                        alpha * math.log(pheromones[current][candidate])
                        - beta * math.log(max(cost, 1e-9))
                    )

                maximum = max(log_weights)
                weights = [math.exp(w - maximum) for w in log_weights]
                next_point = rng.choices(candidates, weights=weights)[0]

                route.append(next_point)
                unvisited.remove(next_point)

            if return_to_start and n > 1:
                route.append(0)

            cost = route_cost(route)
            colony.append((route, cost))

            if cost < best_cost:
                best_route = route[:]
                best_cost = cost

        # Evaporate existing pheromone.
        for row in pheromones:
            for j in range(n):
                row[j] = max(1e-9, row[j] * (1 - evaporation))

        # Better complete routes deposit more pheromone.
        for route, cost in colony + [(best_route, best_cost)]:
            deposit = deposit_scale / max(cost, 1e-9) / (ants + 1)

            for a, b in zip(route, route[1:]):
                pheromones[a][b] = min(
                    1e6, pheromones[a][b] + deposit
                )

    return best_route, best_cost


def select_waypoints(cells, count, elevation_breaks, slope_breaks, seed=42):
    from collections import defaultdict

    if not cells or not isinstance(count, int) or not 1 <= count <= len(cells):
        raise ValueError(
            "Waypoint count must be between 1 and the number of cells."
        )

    has_land_cover = "land_cover" in cells[0]
    if any(("land_cover" in cell) != has_land_cover for cell in cells):
        raise ValueError("All map cells must either include land_cover or omit it.")

    for limits in (elevation_breaks, slope_breaks):
        if (
            len(limits) != 2
            or not all(math.isfinite(v) for v in limits)
            or limits[0] >= limits[1]
        ):
            raise ValueError(
                "Each classification needs two increasing finite boundaries."
            )

    def classify(value, limits):
        return sum(value >= boundary for boundary in limits)

    groups = defaultdict(list)
    coordinates = set()

    for cell in cells:
        if not all(
            math.isfinite(cell[key])
            for key in ("x", "y", "elevation", "slope")
        ):
            raise ValueError("Map values must be finite.")

        if not 0 <= cell["slope"] <= 90:
            raise ValueError("Slope must be in degrees, between 0 and 90.")

        land_cover = cell.get("land_cover") if has_land_cover else None
        if has_land_cover and land_cover not in ("forest", "open"):
            raise ValueError("Land cover must be forest or open.")

        point = (cell["x"], cell["y"])

        if point in coordinates:
            raise ValueError("Each map cell must have unique coordinates.")

        coordinates.add(point)

        key = (
            (land_cover,) if land_cover is not None else ()
        ) + (
            classify(cell["elevation"], elevation_breaks),
            classify(cell["slope"], slope_breaks),
        )
        groups[key].append(cell)

    keys = sorted(groups)
    quotas = {
        key: count * len(groups[key]) / len(cells)
        for key in keys
    }
    allocation = {
        key: math.floor(quotas[key])
        for key in keys
    }

    remainder = count - sum(allocation.values())
    ranked = sorted(
        keys,
        key=lambda key: (-(quotas[key] - allocation[key]), key),
    )

    for key in ranked[:remainder]:
        allocation[key] += 1

    rng = random.Random(seed)
    selected = []

    for key in keys:
        candidates = sorted(
            groups[key],
            key=lambda cell: (cell["x"], cell["y"]),
        )
        selected.extend(rng.sample(candidates, allocation[key]))

    return selected, allocation, {
        key: len(groups[key])
        for key in keys
    }


def load_map(filename):
    import csv

    with open(filename, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"x", "y", "elevation", "slope", "land_cover"}

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "CSV columns required: x,y,elevation,slope,land_cover"
            )

        return [
            dict(
                x=float(row["x"]),
                y=float(row["y"]),
                elevation=float(row["elevation"]),
                slope=float(row["slope"]),
                land_cover=row["land_cover"].strip().lower(),
            )
            for row in reader
        ]


def example_map():
    cells = []

    for x in range(0, 501, 50):
        for y in range(0, 501, 50):
            cells.append(
                dict(
                    x=float(x),
                    y=float(y),
                    elevation=10 + 0.12 * x + 0.06 * y,
                    slope=5 + 25 * abs(
                        math.sin(x / 170) * math.cos(y / 180)
                    ),
                    land_cover="forest" if x + y >= 450 else "open",
                )
            )

    return cells


def main():
    import argparse
    import csv
    from pathlib import Path
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(
        description="Stratified waypoint selection followed by ACO."
    )
    parser.add_argument(
        "--map",
        help=(
            "CSV of equal-area candidate grid cells; "
            "omitted uses synthetic terrain."
        ),
    )
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument(
        "--elevation-breaks",
        type=float,
        nargs=2,
        default=(40, 70),
    )
    parser.add_argument(
        "--slope-breaks",
        type=float,
        nargs=2,
        default=(10, 20),
    )
    parser.add_argument(
        "--start",
        type=float,
        nargs=2,
        default=(0, 0),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--return-to-start", action="store_true")
    parser.add_argument("--output", default="deer_route.csv")
    parser.add_argument("--plot", help="Save the plot to this path.")
    parser.add_argument("--no-show", action="store_true")

    args = parser.parse_args()

    if not all(math.isfinite(value) for value in args.start):
        parser.error("Start coordinates must be finite.")

    cells = load_map(args.map) if args.map else example_map()

    selected, allocation, sizes = select_waypoints(
        cells,
        args.count,
        args.elevation_breaks,
        args.slope_breaks,
        args.seed,
    )

    start = tuple(args.start)
    points = [start] + [
        (cell["x"], cell["y"])
        for cell in selected
        if (cell["x"], cell["y"]) != start
    ]

    route, cost = ant_colony_optimization(
        points,
        turn_weight=10.0,
        return_to_start=args.return_to_start,
        seed=args.seed,
    )

    distance = sum(
        math.dist(points[a], points[b])
        for a, b in zip(route, route[1:])
    )

    print("Map:", args.map or "SYNTHETIC EXAMPLE (not measured terrain)")
    print("Stratum (cover, elevation class, slope class): cells -> waypoints")

    for key, number in allocation.items():
        print(f"{key}: {sizes[key]} -> {number}")

    print(f"Selected survey waypoints: {len(selected)}")
    print("Route:", route)
    print(
        f"Distance: {distance:.2f} m; "
        f"cost including turning: {cost:.2f}"
    )

    with Path(args.output).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["order", "point_index", "x", "y"])
        writer.writerows(
            (order, index, *points[index])
            for order, index in enumerate(route)
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax in axes:
        for cover, color in (
            ("forest", "seagreen"),
            ("open", "goldenrod"),
        ):
            group = [
                cell for cell in cells
                if cell["land_cover"] == cover
            ]
            ax.scatter(
                [cell["x"] for cell in group],
                [cell["y"] for cell in group],
                c=color,
                alpha=0.25,
                marker="s",
                label=cover,
            )

        ax.scatter(
            *zip(*[(cell["x"], cell["y"]) for cell in selected]),
            color="black",
            s=24,
            label="Selected survey points",
        )
        ax.scatter(
            *start,
            color="red",
            s=130,
            marker="*",
            label="Start",
            zorder=5,
        )
        ax.set(xlabel="X (m)", ylabel="Y (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    axes[0].set_title("Proportional stratified waypoint selection")

    axes[1].plot(
        [points[i][0] for i in route],
        [points[i][1] for i in route],
        color="blue",
    )
    axes[1].set_title(f"ACO route: {distance:.1f} m")

    fig.suptitle(
        "Deer survey" if args.map else "Synthetic terrain example"
    )
    fig.tight_layout()

    if args.plot:
        fig.savefig(args.plot, dpi=160)

    if not args.no_show:
        plt.show()

    plt.close(fig)


if __name__ == "__main__":
    main()
