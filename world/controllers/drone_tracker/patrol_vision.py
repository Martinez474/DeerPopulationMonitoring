"""Thermal/RGB camera modes for the autonomous patrol controller."""

import math

from detection import THERMAL_MODE, VisualShapeDeerDetector
from thermal_detection import (
    background_temperature_c,
    hour_of_day,
    sunlight_direction,
    sunlight_fraction,
)
from thermal_image_detection import ThermalImageDeerDetector
from thermal_scene import render_temperature_frame
from thermal_view import (
    blur_temperatures,
    colorize_temperatures,
    display_temperature_range,
)
from view_control import DroneViewController


RGB_BACKEND = "yolo"  # "yolo" or "visual_shape"
CAMERA_UPDATE_STEPS = 32


class PatrolVision:
    """Run survey-camera vision without changing the patrol flight controls."""

    def __init__(self, supervisor, time_step):
        from controller import Keyboard

        self.supervisor = supervisor
        self.time_step = time_step
        self.keyboard = supervisor.getKeyboard()
        self.keyboard.enable(time_step)
        self.camera = supervisor.getDevice("camera")
        self.camera_period = time_step * CAMERA_UPDATE_STEPS
        self.camera.enable(self.camera_period)
        self.camera.recognitionEnable(self.camera_period)
        self.camera.enableRecognitionSegmentation()
        self.range_finder = supervisor.getDevice("thermal depth")
        self.range_finder.enable(self.camera_period)
        supervisor.getDevice("camera roll").setPosition(0.0)
        self.camera_pitch_motor = supervisor.getDevice("camera pitch")
        self.camera_pitch_motor.setPosition(1.15)

        self.detectors = {THERMAL_MODE: ThermalImageDeerDetector()}
        self.detector = self.detectors[THERMAL_MODE]
        self.detections = []
        self.detection_interval = self.camera_period / 1000.0
        self.next_detection_time = 0.0
        self.next_action_time = 0.0
        self.next_hud_update = 0.0
        self.last_hud_text = None
        self.thermal_time_offset = 0.0
        self.thermal_frame_number = 0
        self.next_thermal_frame_time = 0.0
        self.thermal_display_range = None
        self.rgb_error_reported = False

        self.shrubs = [
            node for number in range(1, 24)
            if (node := supervisor.getFromDef(f"THERMAL_SHRUB_{number}")) is not None
        ]
        self.view = DroneViewController(supervisor, self.camera, "SURVEY_VIEWPOINT")
        self.camera_pitch_checked = False
        self.drone_node = supervisor.getSelf()
        self.viewpoint = self.view.viewpoint_node
        self.third_person = False
        self.thermal_display = supervisor.getDevice("thermal display")
        display_node = supervisor.getFromDevice(self.thermal_display._tag)
        if display_node is None:
            raise RuntimeError("Could not access the thermal display node")
        self.thermal_screen_position = display_node.getField("translation")
        self.thermal_screen_visible = False
        self._sync_thermal_screen()

        sun = supervisor.getFromDef("SURVEY_SUN")
        if sun is None:
            raise RuntimeError("Could not find the survey sun")
        self.sun_direction = sun.getField("direction")
        self.sun_intensity = sun.getField("intensity")
        self.sun_color = sun.getField("color")
        self.sun_on = sun.getField("on")
        self.next_sun_update = 0.0
        self._update_sun(0.0)
        print("[patrol-vision] Thermal view active. Press T to switch to RGB detection.", flush=True)

    def _update_sun(self, now):
        if now < self.next_sun_update:
            return
        hour = hour_of_day(now, self.thermal_time_offset)
        strength = sunlight_fraction(hour)
        self.sun_direction.setSFVec3f(sunlight_direction(hour))
        self.sun_intensity.setSFFloat(1.5 * strength)
        self.sun_color.setSFColor([1.0, 0.75 + 0.25 * strength, 0.55 + 0.45 * strength])
        self.sun_on.setSFBool(strength > 0.01)
        self.next_sun_update = now + 1.0

    def _sync_thermal_screen(self):
        visible = self.detector.mode == THERMAL_MODE and not self.third_person
        if visible == self.thermal_screen_visible:
            return
        self.thermal_screen_position.setSFVec3f(
            [-0.5, 0.0, 0.0] if visible else [0.0, 0.0, 1000.0]
        )
        self.thermal_screen_visible = visible

    def _toggle_mode(self, now):
        if now < self.next_action_time:
            return
        self.next_action_time = now + 0.25
        next_mode = RGB_BACKEND if self.detector.mode == THERMAL_MODE else THERMAL_MODE
        if next_mode not in self.detectors:
            try:
                if next_mode == "yolo":
                    from yolo_detection import YoloDeerDetector
                    self.detectors[next_mode] = YoloDeerDetector()
                elif next_mode == "visual_shape":
                    self.detectors[next_mode] = VisualShapeDeerDetector()
                else:
                    raise ValueError(f"Unknown RGB detection backend: {next_mode}")
            except Exception as error:
                print(f"[patrol-vision] Could not load {next_mode}: {error}", flush=True)
                return
        self.detector = self.detectors[next_mode]
        self.view.thermal_mode = next_mode == THERMAL_MODE
        self._sync_thermal_screen()
        if not self.third_person:
            self.view.update()
        self.detections = []
        self.next_detection_time = 0.0
        self.next_thermal_frame_time = 0.0
        self.next_hud_update = 0.0
        self.last_hud_text = None
        print(f"[patrol-vision] {next_mode} active", flush=True)

    def _toggle_viewpoint(self):
        self.third_person = not self.third_person
        follow = self.viewpoint.getField("follow")
        follow_type = self.viewpoint.getField("followType")
        if self.third_person:
            position = self.drone_node.getPosition()
            rotation = self.drone_node.getField("rotation").getSFRotation()
            yaw = rotation[3] * (1.0 if rotation[2] >= 0.0 else -1.0)
            # Keep a modest trailing offset so the drone stays recognizable.
            self.view.position.setSFVec3f([
                position[0] - 25.0 * math.cos(yaw),
                position[1] - 25.0 * math.sin(yaw),
                position[2] + 10.0,
            ])
            follow.setSFString(self.drone_node.getField("name").getSFString())
            follow_type.setSFString("Pan and Tilt Shot")
            self.viewpoint.getField("followSmoothness").setSFFloat(0.15)
        else:
            follow.setSFString("")
            follow_type.setSFString("None")
            self.view.update()
        self._sync_thermal_screen()
        print(
            "[patrol-vision] Third-person chase view active; onboard detection continues"
            if self.third_person else "[patrol-vision] First-person camera view active",
            flush=True,
        )

    def _read_keys(self, now):
        key = self.keyboard.getKey()
        while key > 0:
            if key in (ord("T"), ord("t")):
                self._toggle_mode(now)
            elif key in (ord("V"), ord("v")):
                self._toggle_viewpoint()
            elif key in (ord("O"), ord("o")):
                if now >= self.next_action_time:
                    self.next_action_time = now + 0.25
                    self.thermal_time_offset += 6.0
                    self.next_sun_update = 0.0
                    self.next_thermal_frame_time = 0.0
                    print("[patrol-vision] Simulated time advanced by six hours", flush=True)
            key = self.keyboard.getKey()

    def _update_thermal(self, now):
        if now < self.next_thermal_frame_time:
            return
        depths = self.range_finder.getRangeImage()
        if depths is None or len(depths) == 0:
            return
        width, height = self.range_finder.getWidth(), self.range_finder.getHeight()
        hour = hour_of_day(now, self.thermal_time_offset)
        frame = render_temperature_frame(
            depths,
            self.camera.getRecognitionSegmentationImage(),
            self.view.camera_node.getPosition(),
            self.view.camera_node.getOrientation(),
            [tuple(node.getPosition()[axis] + (1.8 if axis == 2 else 0.0)
                   for axis in range(3)) for node in self.shrubs],
            hour,
            width,
            height,
            self.camera.getFov(),
            self.camera.getWidth(),
            self.camera.getHeight(),
            self.thermal_frame_number,
        )
        temperatures = blur_temperatures(frame.temperatures, width, height)
        self.thermal_display_range = display_temperature_range(frame.background_c)
        pixels = colorize_temperatures(temperatures, width, height, *self.thermal_display_range)
        image = self.thermal_display.imageNew(pixels, self.thermal_display.RGB, width, height)
        self.thermal_display.imagePaste(image, 0, 0, False)
        self.thermal_display.imageDelete(image)
        self.detections = self.detector.detect(
            temperatures,
            depths,
            width,
            height,
            self.camera.getFov(),
            self.camera.getWidth(),
            self.camera.getHeight(),
            frame.background_c,
        )
        self.thermal_frame_number += 1
        self.next_thermal_frame_time = now + self.detection_interval

    def _update_rgb(self, now):
        if now < self.next_detection_time:
            return
        try:
            self.detections = self.detector.detect(self.camera)
            self.rgb_error_reported = False
        except Exception as error:
            self.detections = []
            if not self.rgb_error_reported:
                print(f"[patrol-vision] RGB detection failed; patrol continues: {error}", flush=True)
                self.rgb_error_reported = True
        self.next_detection_time = now + max(self.detection_interval, 0.2)

    def _update_hud(self, now):
        if now < self.next_hud_update:
            return
        thermal = self.detector.mode == THERMAL_MODE
        count_label = "Thermal candidates" if thermal else "Deer visible"
        text = (
            f"PATROL | {'THERMAL' if thermal else 'RGB'} | "
            f"{count_label}: {len(self.detections)} | T: thermal/RGB, "
            f"V: {'first-person' if self.third_person else 'third-person'}, O: +6h"
        )
        if text != self.last_hud_text:
            color = 0xFF6B38 if thermal else 0x9EEBFF
            self.supervisor.setLabel(0, text, 0.02, 0.02, 0.045, color, 0.0, "Arial")
            self.last_hud_text = text
        average = None
        confidences = [d.confidence for d in self.detections if d.confidence is not None]
        if confidences:
            average = sum(confidences) / len(confidences)
        confidence_text = f", avg confidence: {average:.2f}" if average is not None else ""
        print(
            f"[patrol-{self.detector.mode}] {count_label.lower()}: "
            f"{len(self.detections)}{confidence_text}",
            flush=True,
        )
        self.next_hud_update = now + 1.0

    def update(self, now):
        """Update sensors and display; never alter the autopilot controls."""
        self._read_keys(now)
        self._check_camera_pitch(now)
        self._update_sun(now)
        if not self.third_person:
            self.view.update()
        if self.detector.mode == THERMAL_MODE:
            self._update_thermal(now)
        else:
            self._update_rgb(now)
        self._update_hud(now)

    def _check_camera_pitch(self, now):
        """Correct the gimbal direction if this Webots version uses the opposite sign."""
        if self.camera_pitch_checked or now < 2.0:
            return

        # The Mavic camera looks along its local +X axis. In Webots' row-major
        # orientation matrix, element 6 is the world-Z component of that axis.
        forward_z = self.view.camera_node.getOrientation()[6]
        if forward_z > -0.5:
            self.camera_pitch_motor.setPosition(-1.15)
            print(
                "[patrol-vision] Camera pitch was not downward; reversing gimbal "
                f"command (forward Z={forward_z:.2f}).",
                flush=True,
            )
        else:
            print(
                f"[patrol-vision] Camera points down (forward Z={forward_z:.2f}).",
                flush=True,
            )
        self.camera_pitch_checked = True
