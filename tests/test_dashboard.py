import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'world/controllers/drone_tracker'))
import mock_dashboard as dashboard
from dashboard_results import make_snapshot, write_snapshot


class DashboardTests(unittest.TestCase):
    def snapshot(self, scores=(.8, None, .6), timestamp=100):
        return make_snapshot([SimpleNamespace(confidence=c) for c in scores],
                             'yolo', 12, timestamp)

    def test_average_and_empty_frame(self):
        self.assertAlmostEqual(self.snapshot()['average_confidence'], .7)
        self.assertEqual(self.snapshot()['deer_count'], 3)
        self.assertIsNone(self.snapshot((None,))['average_confidence'])
        empty = self.snapshot(())
        self.assertEqual(empty['deer_count'], 0)
        self.assertIsNone(empty['average_confidence'])

    def test_atomic_handoff_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'latest.json'
            with self.assertRaises(OSError):
                dashboard.read_snapshot(path, 100)
            write_snapshot(self.snapshot(), path)
            self.assertEqual(dashboard.read_snapshot(path, 101), self.snapshot())
            self.assertEqual(len(list(Path(folder).iterdir())), 1)
            with self.assertRaises(ValueError):
                dashboard.read_snapshot(path, 131)
            path.write_text('{')
            with self.assertRaises(ValueError):
                dashboard.read_snapshot(path, 100)

    def test_publish_zero_na_threshold_equality_and_throttle(self):
        client = Mock()
        client.receive.return_value.value = '3'
        consumer = dashboard.DashboardConsumer(client)
        self.assertTrue(consumer.update(self.snapshot(), 0))
        client.send_data.assert_any_call('alert-status', 'Warning: Excessive deer count')
        client.send_data.assert_any_call('avg-confidence', self.snapshot()['average_confidence'])
        self.assertFalse(consumer.update(self.snapshot(), 16))
        empty = self.snapshot((), 101)
        self.assertFalse(consumer.update(empty, 5))
        self.assertTrue(consumer.update(empty, 15))
        client.send_data.assert_any_call('deer-count', 0)
        client.send_data.assert_any_call('avg-confidence', 'N/A')
        client.send_data.assert_any_call('alert-status', 'Normal')
        self.assertFalse(any(call.args[0] == 'deer-threshold'
                             for call in client.send_data.call_args_list))

    def test_failure_retries_and_missing_threshold_skips_alert(self):
        client = Mock()
        client.receive.side_effect = RuntimeError('unavailable')
        client.send_data.side_effect = RuntimeError('unavailable')
        consumer = dashboard.DashboardConsumer(client)
        self.assertFalse(consumer.update(self.snapshot(), 0))
        client.send_data.side_effect = None
        self.assertFalse(consumer.update(self.snapshot(), 1))
        self.assertTrue(consumer.update(self.snapshot(), 15))
        self.assertFalse(any(call.args[0] == 'alert-status'
                             for call in client.send_data.call_args_list))

    def test_controller_detection_reaches_consumer(self):
        spec = importlib.util.spec_from_file_location(
            'dashboard_tracker_test', ROOT / 'world/controllers/drone_tracker/drone_tracker.py')
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {
            'controller': SimpleNamespace(Keyboard=object, Supervisor=object),
            'dashboard_tracker_test': module,
        }):
            spec.loader.exec_module(module)
        drone = module.WildlifeSurveyDrone.__new__(module.WildlifeSurveyDrone)
        drone.next_detection_time = 0
        drone.detection_interval = .2
        drone.camera = object()
        drone.detector = SimpleNamespace(mode='yolo', detect=Mock(
            side_effect=[[SimpleNamespace(confidence=.8)], []]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'results.json'
            with patch.object(module, 'write_snapshot',
                              side_effect=lambda data: write_snapshot(data, path)):
                drone.update_detection(1)
                data = dashboard.read_snapshot(path, __import__('time').time())
                self.assertEqual(data['deer_count'], 1)
                consumer = dashboard.DashboardConsumer()
                consumer.update(data, 1)
                self.assertEqual(dashboard.avg_confidence_cur_session, .8)
                drone.update_detection(2)
                consumer.update(dashboard.read_snapshot(path, __import__('time').time()), 2)
                self.assertEqual(dashboard.deer_count_cur_session, 0)
                self.assertIsNone(dashboard.avg_confidence_cur_session)

    def test_preview_cli_needs_no_client_or_credentials(self):
        import time
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'latest.json'
            write_snapshot(self.snapshot(timestamp=time.time()), path)
            script = """import runpy,sys
sys.modules['Adafruit_IO'] = None
sys.argv = ['mock_dashboard.py', '--once', '--results', sys.argv[1]]
runpy.run_path('mock_dashboard.py', run_name='__main__')
"""
            result = subprocess.run([sys.executable, '-c', script, str(path)],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('[preview]', result.stdout)
            self.assertIn('deer=3', result.stdout)


if __name__ == '__main__':
    unittest.main()
