"""Exercise publisher lifecycle and diagnostics without cloud requests."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'world/controllers/drone_startup'))
import mock_dashboard as dashboard
import dashboard_process


class PublisherStartupTests(unittest.TestCase):
    def test_explicit_opt_in_and_credentials(self):
        with patch.object(dashboard_process.subprocess, 'Popen') as popen:
            with patch.dict(os.environ, {}, clear=True):
                self.assertIsNone(dashboard_process.start_publisher(False, 'drone_tracker'))
                self.assertIsNone(dashboard_process.start_publisher(True, 'patrol'))
                self.assertIsNone(dashboard_process.start_publisher(True, 'drone_tracker'))
                popen.assert_not_called()
            with patch.dict(os.environ, {'AIO_USERNAME': 'test', 'AIO_KEY': 'secret'}):
                child = dashboard_process.start_publisher(True, 'drone_tracker')
                command = popen.call_args.args[0]
                self.assertEqual(command[0], sys.executable)
                self.assertIn('--publish', command)
                self.assertIn('--managed', command)
                self.assertNotIn('secret', command)
                dashboard_process.stop_publisher(child)
                child.stdin.close.assert_called_once()
                child.wait.assert_called_once_with(timeout=2)

    def test_child_exits_when_parent_pipe_closes(self):
        with tempfile.TemporaryDirectory() as directory:
            child = subprocess.Popen(
                [sys.executable, '-u', str(ROOT / 'mock_dashboard.py'), '--managed',
                 '--results', str(Path(directory) / 'absent.json')],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                child.stdin.close()
                self.assertEqual(child.wait(timeout=5), 0)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
                child.stdout.close()
                child.stderr.close()

    def test_lock_excludes_other_publisher_and_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'latest.json'
            with dashboard.publisher_lock(path):
                with self.assertRaises(RuntimeError):
                    with dashboard.publisher_lock(path):
                        pass
            with dashboard.publisher_lock(path):
                pass

    def test_feed_errors_are_specific_and_do_not_expose_response(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            dashboard.report_feed_error('write', 'avg-confidence',
                RuntimeError('Adafruit IO request failed: 404 Not Found - secret-api-key'))
        self.assertIn('avg-confidence', output.getvalue())
        self.assertIn('HTTP 404', output.getvalue())
        self.assertNotIn('secret-api-key', output.getvalue())

    def test_partial_failure_still_updates_other_feeds(self):
        client = Mock()
        client.receive.return_value.value = '20'
        def send(feed, value):
            if feed == 'avg-confidence':
                raise RuntimeError('Adafruit IO request failed: 404 Not Found')
        client.send_data.side_effect = send
        consumer = dashboard.DashboardConsumer(client)
        snapshot = {'deer_count': 3, 'average_confidence': .8, 'detection_mode': 'yolo'}
        self.assertFalse(consumer.update(snapshot, 0))
        client.send_data.assert_any_call('deer-count', 3)
        client.send_data.assert_any_call('alert-status', 'Normal')
        self.assertEqual(client.send_data.call_count, 3)
        self.assertFalse(consumer.update(snapshot, 1))
        self.assertEqual(client.send_data.call_count, 3)


if __name__ == '__main__':
    unittest.main()
