"""Tests for terrain sampling and Webots route CSV integration."""

import csv
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCRIPT = ROOT / "world/scripts/generate_survey_route.py"
sys.path.insert(0, str(SCRIPT.parent))
import generate_survey_route as survey


class TerrainSamplingTests(unittest.TestCase):
    def test_loads_elevation_grid_and_rejects_wrong_height_count(self):
        with tempfile.TemporaryDirectory() as directory:
            proto = Path(directory) / "terrain.proto"
            proto.write_text(
                "ElevationGrid { xDimension 3 yDimension 2 "
                "xSpacing 10 ySpacing 20 height [ 0 2 4 0 2 4 ] }",
                encoding="utf-8",
            )
            grid = survey.load_terrain(proto)
            self.assertEqual((grid.width, grid.height), (3, 2))
            self.assertEqual(grid.elevation_at(5, 10), 1.0)
            self.assertAlmostEqual(grid.slope_at(1, 0), 11.309932, places=5)
            proto.write_text(
                "ElevationGrid { xDimension 3 yDimension 2 "
                "xSpacing 10 ySpacing 20 height [ 0 1 ] }",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "expected 6"):
                survey.load_terrain(proto)

    def test_candidates_skip_water_and_include_terrain_slope(self):
        grid = survey.TerrainGrid(
            width=3,
            height=3,
            x_spacing=10.0,
            y_spacing=10.0,
            elevations=(0.0, 0.0, 0.0, 0.0, 10.0, 20.0, 0.0, 20.0, 40.0),
        )
        cells = survey.terrain_candidates(grid, 10.0)
        self.assertEqual(len(cells), 4)
        self.assertTrue(all(cell["elevation"] > 1.0 for cell in cells))
        self.assertTrue(all(0.0 <= cell["slope"] < 90.0 for cell in cells))

    def test_terrain_only_stratification_is_seeded(self):
        from ant_colony import select_waypoints

        cells = [
            {"x": float(x), "y": 0.0, "elevation": float(x * 10),
             "slope": float(x * 5)}
            for x in range(1, 9)
        ]
        selected_a, allocations_a, _ = select_waypoints(
            cells, 4, (30, 60), (10, 25), seed=8,
        )
        selected_b, allocations_b, _ = select_waypoints(
            cells, 4, (30, 60), (10, 25), seed=8,
        )
        self.assertEqual(selected_a, selected_b)
        self.assertEqual(allocations_a, allocations_b)
        self.assertEqual(len(selected_a), 4)
        self.assertTrue(all(len(key) == 2 for key in allocations_a))

    def test_land_cover_strata_remain_supported_and_mixed_cells_fail(self):
        from ant_colony import select_waypoints

        cells = [
            {"x": 0.0, "y": 0.0, "elevation": 10.0, "slope": 5.0,
             "land_cover": "open"},
            {"x": 1.0, "y": 0.0, "elevation": 20.0, "slope": 15.0,
             "land_cover": "forest"},
        ]
        _, allocation, _ = select_waypoints(cells, 2, (15, 25), (10, 20))
        self.assertTrue(all(len(key) == 3 for key in allocation))
        with self.assertRaisesRegex(ValueError, "either include land_cover"):
            select_waypoints(cells + [{"x": 2.0, "y": 0.0,
                                       "elevation": 30.0, "slope": 25.0}],
                             2, (15, 25), (10, 20))

    def test_optimizer_can_close_route_at_configured_origin(self):
        grid = survey.TerrainGrid(
            width=5, height=5, x_spacing=10.0, y_spacing=10.0,
            elevations=(100.0,) * 25,
        )
        options = SimpleNamespace(
            waypoints=2, elevation_breaks=(110.0, 120.0),
            slope_breaks=(10.0, 20.0), seed=3, start=(1.0, 1.0), grid=grid,
            ants=4, iterations=5, alpha=1.0, beta=3.0,
            evaporation=0.3, turn_weight=1.0, return_to_start=True,
        )
        route, _, selected_count = survey.optimize_route(
            survey.terrain_candidates(grid, 10.0), options,
        )
        self.assertEqual(selected_count, 2)
        self.assertEqual(len(route), 3)
        self.assertEqual((route[-1]["x"], route[-1]["y"]), options.start)

    def test_csv_has_webots_xyz_and_clearance(self):
        cells = [{"x": 12.0, "y": 34.0, "elevation": 56.0, "slope": 4.0}]
        with tempfile.TemporaryDirectory() as directory:
            path = survey.write_route(Path(directory) / "route.csv", cells, 35.0)
            with path.open(newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))
        self.assertEqual((row["x"], row["y"], row["z"]), ("12.000", "34.000", "91.000"))
        self.assertEqual(row["order"], "1")

    def test_path_waypoints_clear_intermediate_terrain_ridge(self):
        elevations = []
        for _ in range(2):
            elevations.extend([10.0, 10.0, 10.0, 10.0, 10.0,
                               100.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        grid = survey.TerrainGrid(
            width=11, height=2, x_spacing=10.0, y_spacing=10.0,
            elevations=tuple(elevations),
        )
        route = survey.add_clearance_waypoints(
            grid,
            [{"x": 100.0, "y": 5.0}],
            start=(0.0, 5.0),
            clearance=15.0,
            waypoint_spacing=20.0,
        )
        self.assertEqual(len(route), 5)
        ridge_waypoint = route[2]
        self.assertEqual((ridge_waypoint["x"], ridge_waypoint["y"]), (60.0, 5.0))
        self.assertEqual(ridge_waypoint["segment_max_elevation"], 100.0)
        self.assertEqual(ridge_waypoint["z"], 115.0)
        self.assertTrue(all(
            route[index]["x"] - route[index - 1]["x"] <= 20.0
            for index in range(1, len(route))
        ))


class PatrolRouteLoadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        controller_dir = ROOT / "world/controllers/maveric_patrol"
        spec = importlib.util.spec_from_file_location(
            "maveric_patrol_route_test", controller_dir / "maveric_patrol.py",
        )
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"controller": types.SimpleNamespace(Supervisor=object, Keyboard=object)}):
            spec.loader.exec_module(module)
        cls.load_route_csv = staticmethod(module.load_route_csv)

    def test_loads_ordered_absolute_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "route.csv"
            path.write_text("order,x,y,z\n2,40,50,60\n1,10,20,30\n", encoding="utf-8")
            self.assertEqual(self.load_route_csv(path), ((10.0, 20.0, 30.0), (40.0, 50.0, 60.0)))

    def test_rejects_invalid_or_empty_route(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "route.csv"
            path.write_text("order,x,y,z\n1,nan,2,3\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                self.load_route_csv(path)
            path.write_text("order,x,y,z\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no survey waypoints"):
                self.load_route_csv(path)


if __name__ == "__main__":
    unittest.main()
