"""Manage the optional dashboard publisher independently of simulation steps."""
import os
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def start_publisher(enabled, drone_mode):
    if not enabled or drone_mode != 'drone_tracker':
        return None
    if not os.environ.get('AIO_USERNAME') or not os.environ.get('AIO_KEY'):
        print('[dashboard] Publishing disabled: launch Webots with AIO_USERNAME and AIO_KEY set.')
        return None
    try:
        process = subprocess.Popen(
            [sys.executable, '-u', str(PROJECT_ROOT / 'mock_dashboard.py'),
             '--publish', '--managed'],
            cwd=PROJECT_ROOT, stdin=subprocess.PIPE,
        )
    except OSError:
        print('[dashboard] Could not start publisher; flight will continue.')
        return None
    print('[dashboard] Publisher launched; its output appears in this console.')
    return process


def stop_publisher(process):
    if process is None:
        return
    if process.stdin is not None:
        process.stdin.close()  # EOF also stops the child if Webots kills us on reload.
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
