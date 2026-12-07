"""Atomic, local handoff of current-frame results to the dashboard consumer."""
import json
import os
from pathlib import Path
import tempfile
import time

RESULTS_PATH = Path(__file__).resolve().parents[2] / 'recordings/latest_detection.json'


def make_snapshot(detections, backend, simulation_time, timestamp=None):
    scores = [d.confidence for d in detections if d.confidence is not None]
    return {
        'deer_count': len(detections),
        'average_confidence': sum(scores) / len(scores) if scores else None,
        'detection_mode': backend,
        'simulation_time_s': simulation_time,
        'timestamp': time.time() if timestamp is None else timestamp,
    }


def write_snapshot(snapshot, path=RESULTS_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False,
                                         encoding='utf-8') as output:
            temporary = Path(output.name)
            json.dump(snapshot, output, allow_nan=False)
            output.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
