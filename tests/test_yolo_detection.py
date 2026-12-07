"""Adapter checks without starting Webots or loading model weights."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'world/controllers/drone_tracker'))
from yolo_detection import YoloDeerDetector


class YoloDetectionTests(unittest.TestCase):
    def setUp(self):
        self.detector = YoloDeerDetector.__new__(YoloDeerDetector)
        self.detector.np = np
        self.detector.confidence = 0.35
        self.detector.image_size = 640
        self.detector.deer_classes = [0]
        self.detector.model = Mock()
        self.detector.model.names = {0: 'deer', 1: 'tree'}
        pixels = np.array([[[10, 20, 30, 255], [40, 50, 60, 255]]], dtype=np.uint8)
        self.camera = SimpleNamespace(getImage=lambda: pixels.tobytes(),
                                      getWidth=lambda: 2, getHeight=lambda: 1)

    def test_no_camera_sample_skips_inference(self):
        self.camera.getImage = lambda: None
        self.assertEqual(self.detector.detect(self.camera), [])
        self.detector.model.predict.assert_not_called()

    def test_bgra_conversion_and_empty_result(self):
        self.detector.model.predict.return_value = [SimpleNamespace(boxes=None)]
        self.assertEqual(self.detector.detect(self.camera), [])
        args = self.detector.model.predict.call_args.kwargs
        np.testing.assert_array_equal(args['source'], [[[10, 20, 30], [40, 50, 60]]])
        self.assertTrue(args['source'].flags.c_contiguous)
        self.assertEqual(args['classes'], [0])

    def test_all_deer_retained_without_inventing_ids_or_depth(self):
        def box(cls, confidence, coords):
            return SimpleNamespace(cls=np.array([cls]), conf=np.array([confidence]),
                                   xyxy=np.array([coords]))
        self.detector.model.predict.return_value = [SimpleNamespace(boxes=[
            box(0, .9, [10, 20, 30, 60]), box(0, .8, [40, 50, 80, 90]),
            box(1, .95, [1, 2, 3, 4]), box(0, .1, [1, 2, 3, 4]),
        ])]
        detections = self.detector.detect(self.camera)
        self.assertEqual(len(detections), 2)
        self.assertEqual((detections[0].image_x, detections[0].image_y), (20, 40))
        self.assertEqual((detections[0].image_width, detections[0].image_height), (20, 40))
        for detection in detections:
            self.assertIsNone(detection.object_id)
            self.assertIsNone(detection.camera_z)
            self.assertGreaterEqual(detection.confidence, .35)
            self.assertIsNone(detection.to_dict()['camera_x'])


if __name__ == '__main__':
    unittest.main()
