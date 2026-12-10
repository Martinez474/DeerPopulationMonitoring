"""Offline regression checks for the combined tree, AI, and thermal world."""
import ast
import importlib.util
import re
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'world/controllers/drone_tracker'))
from detection import DeerDetection, THERMAL_MODE
from patrol_vision import PatrolVision
from thermal_image_detection import ThermalImageDeerDetector


class IntegrationTests(unittest.TestCase):
    def test_world_and_python(self):
        world = (ROOT / 'world/worlds/CatalinaIsland.wbt').read_text()
        for token in ['Forest {', 'DEF LaunchPad', 'DEF Waypoints',
                      'name "thermal depth"', 'name "thermal display"',
                      'DEF SURVEY_SUN', 'segmentation TRUE']:
            self.assertIn(token, world)
        self.assertEqual(world.count('Mavic2Pro {'), 1)
        self.assertEqual(world.count(' Deer {'), 31)
        self.assertEqual(world.count('ThermalShrub {'), 21)
        self.assertEqual(world.count('DEF THERMAL_SHRUB_'), 24)
        launch_deer = re.findall(
            r'DEF THERMAL_DEER_(\d+) Deer \{\s+translation ([\d.-]+) ([\d.-]+) ([\d.-]+)',
            world,
        )
        deer_numbers = {int(number) for number, *_ in launch_deer}
        self.assertEqual(deer_numbers, set(range(1, 32)))
        self.assertIn('THERMAL_DEER_31', __import__('thermal_detection').DEER_DEFS)
        close_to_launch = [
            int(number) for number, x, y, _ in launch_deer
            if 11 <= int(number) <= 20
            and ((float(x) - 34988.9) ** 2 + (float(y) - 15793.9) ** 2) ** 0.5 < 210
        ]
        self.assertEqual(len(close_to_launch), 10)
        self.assertEqual(world.count('{'), world.count('}'))
        for folder in ['drone_startup', 'drone_tracker', 'maveric_patrol']:
            for path in (ROOT / 'world/controllers' / folder).glob('*.py'):
                ast.parse(path.read_text())
        # An accidental leading 's' is syntactically valid, but fails on import.
        patrol = ROOT / 'world/controllers/maveric_patrol/maveric_patrol.py'
        with patch.dict(sys.modules, {'controller': SimpleNamespace(Supervisor=object, Keyboard=object)}):
            spec = importlib.util.spec_from_file_location('patrol_import', patrol)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))

    def test_thermal_pixels_and_shared_result(self):
        detector = ThermalImageDeerDetector()
        width = height = 32
        temperatures = [10.] * (width * height)
        depths = [20.] * (width * height)
        self.assertEqual(detector.detect(temperatures, depths, width, height, 1., 640, 360, 10), [])
        for y in range(14, 17):
            for x in range(14, 17):
                temperatures[y * width + x] = 35.
        found = detector.detect(temperatures, depths, width, height, 1., 640, 360, 10)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].model, 'thermal_candidate')
        self.assertIsNotNone(found[0].thermal_contrast_c)
        rgb = DeerDetection(None, 'deer', 1, 2, 3, 4, None, None, None, .8)
        self.assertEqual(rgb.confidence, .8)
        self.assertIsNone(rgb.thermal_contrast_c)

    def test_toggle_preserves_yolo_and_thermal(self):
        spec = importlib.util.spec_from_file_location('tracker_merge_test',
            ROOT / 'world/controllers/drone_tracker/drone_tracker.py')
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'controller': SimpleNamespace(Keyboard=object, Supervisor=object),
                                      'tracker_merge_test': module}):
            spec.loader.exec_module(module)
        drone = module.WildlifeSurveyDrone.__new__(module.WildlifeSurveyDrone)
        thermal = SimpleNamespace(mode=THERMAL_MODE)
        yolo = SimpleNamespace(mode='yolo')
        drone.detectors = {THERMAL_MODE: thermal}
        drone.detector = thermal
        drone.next_action_time = 0
        drone.time_step = 8
        drone.view = Mock()
        drone._sync_thermal_screen = Mock()
        with patch.dict(sys.modules, {'yolo_detection': SimpleNamespace(YoloDeerDetector=Mock(return_value=yolo))}):
            drone._toggle_detector(1)
        self.assertIs(drone.detector, yolo)
        self.assertFalse(drone.view.thermal_mode)
        self.assertEqual(drone.detections, [])
        drone._toggle_detector(2)
        self.assertIs(drone.detector, thermal)
        self.assertTrue(drone.view.thermal_mode)

    def test_patrol_vision_toggles_rgb_and_thermal(self):
        vision = PatrolVision.__new__(PatrolVision)
        thermal = SimpleNamespace(mode=THERMAL_MODE)
        yolo = SimpleNamespace(mode='yolo')
        vision.detectors = {THERMAL_MODE: thermal}
        vision.detector = thermal
        vision.third_person = False
        vision.next_action_time = 0
        vision.view = Mock()
        vision._sync_thermal_screen = Mock()
        vision.detections = [object()]
        vision.next_detection_time = 1
        vision.next_thermal_frame_time = 1
        vision.next_hud_update = 1
        vision.last_hud_text = 'old'
        with patch.dict(sys.modules, {'yolo_detection': SimpleNamespace(YoloDeerDetector=Mock(return_value=yolo))}):
            vision._toggle_mode(1)
        self.assertIs(vision.detector, yolo)
        self.assertFalse(vision.view.thermal_mode)
        self.assertEqual(vision.detections, [])
        vision._toggle_mode(2)
        self.assertIs(vision.detector, thermal)
        self.assertTrue(vision.view.thermal_mode)

    def test_patrol_third_person_changes_view_only(self):
        vision = PatrolVision.__new__(PatrolVision)
        vision.third_person = False
        vision.drone_node = Mock()
        vision.drone_node.getPosition.return_value = [100.0, 200.0, 300.0]
        rotation = Mock()
        rotation.getSFRotation.return_value = [0.0, 0.0, 1.0, 0.0]
        name = Mock()
        name.getSFString.return_value = "Wildlife survey drone"
        vision.drone_node.getField.side_effect = lambda field: {
            "rotation": rotation, "name": name,
        }[field]
        follow, follow_type, smoothness = Mock(), Mock(), Mock()
        vision.viewpoint = Mock()
        vision.viewpoint.getField.side_effect = lambda field: {
            "follow": follow,
            "followType": follow_type,
            "followSmoothness": smoothness,
        }[field]
        position = Mock()
        vision.view = SimpleNamespace(position=position, update=Mock())
        vision._sync_thermal_screen = Mock()

        vision._toggle_viewpoint()
        self.assertTrue(vision.third_person)
        follow.setSFString.assert_called_once_with("Wildlife survey drone")
        follow_type.setSFString.assert_called_once_with("Pan and Tilt Shot")
        position.setSFVec3f.assert_called_once_with([75.0, 200.0, 310.0])
        self.assertEqual(vision.view.update.call_count, 0)

        vision._toggle_viewpoint()
        self.assertFalse(vision.third_person)
        follow.setSFString.assert_called_with("")
        follow_type.setSFString.assert_called_with("None")
        self.assertEqual(vision.view.update.call_count, 1)


if __name__ == '__main__':
    unittest.main()
