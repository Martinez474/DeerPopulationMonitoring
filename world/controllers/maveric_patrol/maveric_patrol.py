# Copyright 1996-2024 Cyberbotics Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Climb above launch, then visit absolute world XYZ waypoints in order.

Select controller "maveric_patrol" on the Mavic2Pro in Webots.
The supplied flight tuning expects WorldInfo.basicTimeStep = 8 and
WorldInfo.defaultDamping linear = 0.5, angular = 0.5.
Takeoff height is relative to launch; route altitudes are absolute world Z.
Waypoint heights provide planned terrain clearance along sampled route legs.
No obstacle avoidance is performed for trees or other objects.
"""

import csv
import math
from pathlib import Path
import sys

from controller import Supervisor

# Reuse the same detector, thermal renderer, and camera-view implementation as
# the manual survey controller without making patrol import its flight logic.
TRACKER_CONTROLLER = Path(__file__).resolve().parents[1] / "drone_tracker"
if str(TRACKER_CONTROLLER) not in sys.path:
    sys.path.insert(0, str(TRACKER_CONTROLLER))
from patrol_vision import PatrolVision


def clamp(value, low, high):
    return min(max(value, low), high)


def load_route_csv(filename):
    """Load ordered absolute XYZ waypoints generated outside Webots."""
    with Path(filename).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"order", "x", "y", "z"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Route CSV must contain order, x, y, and z columns")
        ordered_waypoints = []
        seen_orders = set()
        for line_number, row in enumerate(reader, start=2):
            try:
                order = int(row["order"])
                waypoint = tuple(float(row[key]) for key in ("x", "y", "z"))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid order or XYZ coordinate on route CSV line {line_number}"
                ) from error
            if order < 1 or order in seen_orders:
                raise ValueError(
                    f"Invalid or duplicate waypoint order on route CSV line {line_number}"
                )
            if not all(math.isfinite(value) for value in waypoint):
                raise ValueError(
                    f"Non-finite XYZ coordinate on route CSV line {line_number}"
                )
            seen_orders.add(order)
            ordered_waypoints.append((order, waypoint))
    if not ordered_waypoints:
        raise ValueError("Route CSV contains no survey waypoints")
    ordered_waypoints.sort(key=lambda item: item[0])
    if [order for order, _ in ordered_waypoints] != list(
            range(1, len(ordered_waypoints) + 1)):
        raise ValueError("Waypoint order values must be consecutive starting at 1")
    return tuple(waypoint for _, waypoint in ordered_waypoints)


class Mavic(Supervisor):
    K_VERTICAL_THRUST = 68.5
    K_VERTICAL_OFFSET = 0.6
    K_VERTICAL_P = 3.0
    K_ROLL_P = 50.0
    K_PITCH_P = 30.0
    MAX_YAW_DISTURBANCE = 1.3
    K_YAW_P = 1.0
    K_YAW_D = 0.8
    MAX_PITCH_DISTURBANCE = -1.0
    TARGET_PRECISION = 2.0

    ALTITUDE_PRECISION = 2.0
    ROUTE_CSV = Path(__file__).with_name("survey_route.csv")
    # Absolute world X, Y, Z coordinates in meters, visited once in this order.
    WAYPOINTS = (
        (34460.2, 15170.1, 382.85),
        (34142.3, 14365.7, 352.0),
    )
    ALTITUDE_ABOVE_START = 15.0

    def __init__(self):
        super().__init__()
        self.time_step = int(self.getBasicTimeStep())
        self.camera = self.getDevice("camera")
        self.imu = self.getDevice("inertial unit")
        self.gps = self.getDevice("gps")
        self.gyro = self.getDevice("gyro")
        for sensor in (self.camera, self.imu, self.gps, self.gyro):
            sensor.enable(self.time_step)

        self.vision = PatrolVision(self, self.time_step)
        self.vision_enabled = True

        self.motors = [self.getDevice(name) for name in (
            "front left propeller", "front right propeller",
            "rear left propeller", "rear right propeller",
        )]
        for motor in self.motors:
            motor.setPosition(float("inf"))
            motor.setVelocity(1.0)
        self.target_index = 0

    def move_to_target(self, x, y, altitude, yaw, yaw_rate):
        target_x, target_y, target_z = self.waypoints[self.target_index]
        horizontal_reached = math.hypot(target_x - x, target_y - y) < self.TARGET_PRECISION
        altitude_reached = abs(target_z - altitude) < self.ALTITUDE_PRECISION
        if altitude_reached and (self.target_index == 0 or horizontal_reached):
            if self.target_index < len(self.waypoints) - 1:
                self.target_index += 1
                target_x, target_y, target_z = self.waypoints[self.target_index]
                print(f"Next target: ({target_x:.2f}, {target_y:.2f}, {target_z:.2f})")
            elif not self.route_complete:
                self.route_complete = True
                print("Final waypoint reached; maintaining the final target.")
        self.target_altitude = target_z

        # Complete the initial vertical climb before traveling toward the route.
        # At subsequent targets, stop forward input while altitude settles.
        distance = math.hypot(target_x - x, target_y - y)
        pitch_disturbance = 0.0
        if self.target_index != 0 and distance >= self.TARGET_PRECISION:
            self.target_heading = math.atan2(target_y - y, target_x - x)

        angle_left = (self.target_heading - yaw + math.pi) % (2 * math.pi) - math.pi
        # Positive mixer yaw input turns left. Oppose measured yaw rotation.
        yaw_disturbance = clamp(
            self.K_YAW_P * angle_left - self.K_YAW_D * yaw_rate,
            -self.MAX_YAW_DISTURBANCE, self.MAX_YAW_DISTURBANCE,
        )
        # Turn first; taper forward input near the target and while turning.
        if (self.target_index != 0 and distance >= self.TARGET_PRECISION
                and abs(angle_left) < 0.3
                and altitude >= target_z - self.ALTITUDE_PRECISION):
            pitch_disturbance = (self.MAX_PITCH_DISTURBANCE
                                 * min(distance / 10.0, 1.0)
                                 * max(0.0, 1.0 - abs(angle_left) / 0.3))
        return yaw_disturbance, pitch_disturbance

    def run(self):
        # Step once so GPS reports the launch position before we create targets.
        if self.step(self.time_step) == -1:
            return
        start_x, start_y, start_z = self.gps.getValues()
        self.target_altitude = start_z + self.ALTITUDE_ABOVE_START
        try:
            patrol_waypoints = load_route_csv(self.ROUTE_CSV)
            route_source = f"CSV: {self.ROUTE_CSV}"
        except FileNotFoundError:
            patrol_waypoints = self.WAYPOINTS
            route_source = f"built-in fallback (CSV not found: {self.ROUTE_CSV})"
        self.waypoints = [(start_x, start_y, self.target_altitude), *patrol_waypoints]
        self.route_complete = False
        self.target_heading = self.imu.getRollPitchYaw()[2]
        print(f"[patrol] Route source: {route_source}", flush=True)
        print(f"[patrol] Survey points loaded: {len(patrol_waypoints)}", flush=True)
        print(
            f"[patrol] Takeoff target: X={start_x:.2f}, Y={start_y:.2f}, "
            f"Z={self.target_altitude:.2f} m "
            f"({self.ALTITUDE_ABOVE_START:.1f} m above launch)",
            flush=True,
        )
        print("[patrol] Survey route (absolute world XYZ, meters):", flush=True)
        for index, (x, y, z) in enumerate(patrol_waypoints, start=1):
            print(
                f"[patrol]   {index:02d}: X={x:.2f}, Y={y:.2f}, Z={z:.2f}",
                flush=True,
            )
        print(
            "[patrol] Each leg waits for its planned terrain-clearance altitude "
            "before forward travel.",
            flush=True,
        )
        print(
            "[patrol] Terrain clearance is precomputed from the height map; "
            "trees and other obstacles are not avoided.",
            flush=True,
        )
        print(
            "[patrol] Thermal starts automatically; T: RGB/thermal, "
            "V: third-person view, O: advance thermal time.",
            flush=True,
        )

        last_report = self.getTime()
        yaw_disturbance = pitch_disturbance = 0.0
        while self.step(self.time_step) != -1:
            now = self.getTime()
            if self.vision_enabled:
                try:
                    self.vision.update(now)
                except Exception as error:
                    print(
                        f"[patrol] Vision disabled after an error; route continues: {error}",
                        flush=True,
                    )
                    self.vision_enabled = False
            roll, pitch, yaw = self.imu.getRollPitchYaw()
            x, y, altitude = self.gps.getValues()
            roll_velocity, pitch_velocity, yaw_rate = self.gyro.getValues()

            # Run heading feedback on every physics step, including takeoff.
            yaw_disturbance, pitch_disturbance = self.move_to_target(
                x, y, altitude, yaw, yaw_rate,
            )
            if self.getTime() - last_report >= 5.0:
                tx, ty, tz = self.waypoints[self.target_index]
                print(f"Target {self.target_index}: distance={math.hypot(tx-x, ty-y):.1f} m, "
                      f"altitude={altitude:.1f}/{tz:.1f} m, "
                      f"yaw rate={math.degrees(yaw_rate):.1f} deg/s")
                last_report = self.getTime()

            roll_input = self.K_ROLL_P * clamp(roll, -1, 1) + roll_velocity
            pitch_input = self.K_PITCH_P * clamp(pitch, -1, 1) + pitch_velocity + pitch_disturbance
            altitude_error = clamp(self.target_altitude - altitude + self.K_VERTICAL_OFFSET, -1, 1)
            thrust = self.K_VERTICAL_THRUST + self.K_VERTICAL_P * altitude_error ** 3
            motor_inputs = (
                thrust - yaw_disturbance + pitch_input - roll_input,
                -(thrust + yaw_disturbance + pitch_input + roll_input),
                -(thrust + yaw_disturbance - pitch_input - roll_input),
                thrust - yaw_disturbance - pitch_input + roll_input,
            )
            for motor, velocity in zip(self.motors, motor_inputs):
                motor.setVelocity(velocity)


if __name__ == "__main__":
    Mavic().run()
