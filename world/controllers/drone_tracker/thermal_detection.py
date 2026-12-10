"""Survey clock and ground-truth checks for the simulated thermal sensor.

Deer scene nodes are used here only to evaluate image-derived candidates.
The active thermal detector in thermal_image_detection.py never reads them.
"""

import math
from typing import Sequence

from detection import DeerDetection


DAY_SECONDS = 600.0
START_HOUR = 6.0
DEER_DEFS = tuple(f"THERMAL_DEER_{number}" for number in range(1, 32))
# Approximate 1991-2020 monthly daily low/high normals (C) for NOAA station
# USW00023191, Avalon Catalina Airport. August is the default survey scenario.
# Station elevation is about 488 m; local weather and shaded ground will differ.
SURVEY_MONTH = 8
CATALINA_MONTHLY_LOW_HIGH_C = (
    (10.1, 16.6), (9.6, 15.7), (9.6, 16.3), (10.1, 17.7),
    (11.1, 19.4), (12.7, 21.0), (15.2, 24.8), (16.8, 26.1),
    (17.1, 25.7), (14.4, 22.6), (12.1, 19.3), (9.7, 15.7),
)


def hour_of_day(simulation_time: float, offset_hours: float = 0.0) -> float:
    return (START_HOUR + simulation_time * 24.0 / DAY_SECONDS + offset_hours) % 24.0


def background_temperature_c(hour: float, month: int = SURVEY_MONTH) -> float:
    """Smooth daily air temperature between Catalina airport monthly normals."""

    if not math.isfinite(hour) or not isinstance(month, int) or not 1 <= month <= 12:
        raise ValueError("Hour must be finite and month must be 1 through 12")
    low, high = CATALINA_MONTHLY_LOW_HIGH_C[month - 1]
    return low + (high - low) * (1.0 + math.cos(2.0 * math.pi * (hour - 15.0) / 24.0)) / 2.0


def sunlight_fraction(hour: float) -> float:
    """Daylight rises at 06:00, peaks at noon, and ends at 18:00."""

    return max(0.0, math.sin(math.pi * (hour - 6.0) / 12.0))


def solar_heating_fraction(hour: float, time_constant_hours: float) -> float:
    """Periodic first-order response to the illustrative daily solar cycle.

    This solves d(response)/dh = (sunlight - response) / time_constant in
    steady state. It represents thermal inertia, not measured temperatures or
    actual weather, and remains deterministic when the survey clock jumps.
    """

    if not math.isfinite(hour) or not math.isfinite(time_constant_hours) or time_constant_hours <= 0:
        raise ValueError("Hour must be finite and time constant must be positive and finite")
    elapsed = (hour - 6.0) % 24.0
    omega = math.pi / 12.0
    omega_tau = omega * time_constant_hours
    scale = 1.0 / (1.0 + omega_tau * omega_tau)
    offset = scale * omega_tau
    decay = math.exp(-12.0 / time_constant_hours)
    dawn = offset * decay / -math.expm1(-12.0 / time_constant_hours)
    dusk = offset + (dawn + offset) * decay
    if elapsed < 12.0:
        return (scale * (math.sin(omega * elapsed) - omega_tau * math.cos(omega * elapsed))
                + (dawn + offset) * math.exp(-elapsed / time_constant_hours))
    return dusk * math.exp(-(elapsed - 12.0) / time_constant_hours)


def sunlight_direction(hour: float) -> list[float]:
    """Direction of parallel light rays in this world's Z-up coordinates."""

    phase = math.pi * (hour - 6.0) / 12.0
    elevation = math.radians(5.0 + 65.0 * sunlight_fraction(hour))
    horizontal = math.cos(elevation)
    return [
        -horizontal * math.cos(phase),
        horizontal * math.sin(phase),
        -math.sin(elevation),
    ]


def project_to_camera(camera_position, orientation, target, width, height, fov):
    """Project a world point through Webots' local +X camera axis."""

    delta = [target[i] - camera_position[i] for i in range(3)]
    depth = sum(orientation[i * 3] * delta[i] for i in range(3))
    right = -sum(orientation[i * 3 + 1] * delta[i] for i in range(3))
    up = sum(orientation[i * 3 + 2] * delta[i] for i in range(3))
    if depth <= 0.2 or depth > 250.0:
        return None
    focal = width / (2.0 * math.tan(fov / 2.0))
    x = width / 2.0 + focal * right / depth
    y = height / 2.0 - focal * up / depth
    if not (0.0 <= x < width and 0.0 <= y < height):
        return None
    return x, y, depth, focal


def count_ground_truth_matches(
    candidates: Sequence[DeerDetection], deer_positions: Sequence[Sequence[float]],
    camera_position, camera_orientation, width: int, height: int, fov: float,
) -> int:
    """Count nearby known deer solely for reporting detector accuracy."""

    projected_deer = []
    for deer_position in deer_positions:
        target = (deer_position[0], deer_position[1], deer_position[2] + 1.1)
        projection = project_to_camera(camera_position, camera_orientation,
                                       target, width, height, fov)
        if projection is not None:
            projected_deer.append(projection)

    matches = 0
    for candidate in candidates:
        allowed = max(24.0, 0.75 * max(candidate.image_width, candidate.image_height))
        nearest = min(
            range(len(projected_deer)),
            key=lambda index: math.hypot(candidate.image_x - projected_deer[index][0],
                                         candidate.image_y - projected_deer[index][1]),
            default=None,
        )
        if nearest is not None:
            deer = projected_deer[nearest]
            if math.hypot(candidate.image_x - deer[0], candidate.image_y - deer[1]) <= allowed:
                matches += 1
                projected_deer.pop(nearest)
    return matches
