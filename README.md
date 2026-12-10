# Deer Population Monitoring

Survey deer on Catalina Island with a manually flown drone in Webots. The
prototype creates a simulated thermal image and marks possible animals.

> **Status:** Temperatures are illustrative. Thermal results are heat candidates;
> RGB YOLO detection is integrated; thermal-trained YOLO and animal tracking remain future work.

## Get started

Use **Webots with Python controllers**. NumPy is optional and accelerates
rendering when installed in the Python environment Webots uses.

1. Open [CatalinaIsland.wbt](world/worlds/CatalinaIsland.wbt).
2. Click **Reload World**, then **Play** if paused.
3. Thermal starts automatically. Look for **Drone thermal view**.
4. Click the main 3D view before using the keyboard.

## Controls

| Key | Action |
| --- | --- |
| Up / Down | Fly forward / backward |
| Left / Right | Turn left / right |
| Shift + Left / Right | Move sideways |
| Shift + Up / Down | Raise / lower the drone |
| **T** | Switch thermal / RGB |
| **O** | Advance the clock six hours |

## How it works

**See → assign temperature → find warm regions → show candidates**

1. **See:** Depth identifies the first visible surface. Webots segmentation
   marks visible deer pixels; shrub geometry identifies canopy surfaces.
2. **Assign temperature:** The air temperature follows an illustrative daily
   cycle for Catalina Airport. Change `SURVEY_MONTH` in `thermal_detection.py`
   to select the month. Direct sun warms soil and fur, while the three shrub
   canopies shade parts of the scene. Soil retains heat after sunset and cools
   toward the sky. Fur exchanges heat with the body and surrounding air.
   Emissivity and atmospheric loss affect the apparent temperature.
3. **Find warm regions:** After a slight blur, the detector groups unusually hot
   pixels and filters by size and shape. It uses temperatures and depth, without
   deer labels or known positions.
4. **Show candidates:** Orange `+` marks and the count describe possible animals
   in the current frame. RGB mode uses YOLO by default, with Webots recognition available as a fallback.

The purple-to-yellow color scale adjusts with the background temperature.
Check its range on the HUD when comparing frames. A simulated day starts at
**06:00** and lasts **ten simulation minutes**.

The air temperature presets approximate [NOAA's 1991–2020 monthly normals](https://www.ncei.noaa.gov/access/search/datasets/normals-monthly-1991-2020/)
for Avalon Catalina Airport (USW00023191).

## Current limits

- Warm ground can cause false alarms. Deer that blend into the thermal
  background, are hidden, or are too distant can be missed.
- Counts are per frame; the system does not yet identify unique animals.
- The visible sun shares the thermal clock. The model uses approximate material
  properties and simplified shrub shade. Terrain shadows, local weather, and
  the seasonal solar path are outside the current model.
- Known deer positions only score a console diagnostic and never alter detections.

## Performance

Thermal depth and display use **256 × 144 pixels**. RGB uses **640 × 360**, with
antialiasing off. Sensors update every **256 ms** with this world's 8 ms step.
NumPy accelerates thermal rendering; a Python fallback works without it.

## Where to look

| File | Purpose |
| --- | --- |
| [drone_tracker.py](world/controllers/drone_tracker/drone_tracker.py) | Flight, sensors, clock, and HUD |
| [thermal_detection.py](world/controllers/drone_tracker/thermal_detection.py) | Survey clock, air temperature, and solar response |
| [thermal_scene.py](world/controllers/drone_tracker/thermal_scene.py) | Temperature image |
| [thermal_image_detection.py](world/controllers/drone_tracker/thermal_image_detection.py) | Hot-region detection |
| [thermal_view.py](world/controllers/drone_tracker/thermal_view.py) | Blur and display colors |

## Next steps

1. Model local solar position, weather, and terrain shadows.
2. Validate against independent thermal observations.
3. Validate or train YOLO26 for thermal images, then consider Kalman tracking.

## Quick fixes

- **Keyboard unresponsive:** Click the main 3D view.
- **Sensor overlay blocks the scene:** Close the overlay with **X**.
- **Need thermal view:** Press **T**. **Plain Rendering** only changes drawing style.


## Integrated patrol, forest, and RGB detection

`world/controllers/drone_startup/drone_startup.py` retains the one-line
`DRONE_MODE` selector: `"patrol"` follows precomputed terrain survey points;
`"drone_tracker"` starts the manual survey near the herd.
The manual survey starts in simulated thermal mode. Press **T** for RGB YOLO
and press **T** again to return to thermal. `DETECTION_BACKEND` in
`drone_tracker.py` selects `"yolo"` or `"visual_shape"` for RGB only.
Thermal segmentation uses simulator labels to synthesize temperatures; RGB
YOLO predictions use camera pixels, not those labels. Thermal candidates are
not confirmed deer. Their confidence is a heat-contrast heuristic, not a YOLO
confidence score. Recognition-only results have no confidence score.

Use pyenv Python 3.12.11 and install `requirements.txt` in `.venv`; point Webots
at the absolute path of `.venv/bin/python`. YOLO weights are loaded from
`yolo_exported_models_and_weights/best.pt` when RGB is first selected.

The world includes `forest/catalina.forest` with 100,000 positions. Regenerate
from the repository root with `python world/scripts/generate_island_forest.py`.
These original positions include ocean areas. The forest can affect simulation
performance. The thermal shrub model remains specific to the three survey
shrubs; forest trees are not assigned individual material temperatures.

### Precompute a terrain survey route

From the repository root, run:

```bash
./world/scripts/generate_survey_route.py
```

The script reads `CatalinaTerrain.proto`, selects land points across elevation
and slope bands, orders them with ant-colony optimization, and writes
`world/controllers/maveric_patrol/survey_route.csv`. Edit the `DEFAULTS`
settings near the top of the script, or override them for one run with flags
such as `--waypoints 30 --candidate-spacing 750 --seed 7`. Run
`./world/scripts/generate_survey_route.py --help` to see all options. Webots
patrol mode loads this CSV; if it is absent, patrol uses its built-in
waypoints. After optimization, each route leg is sampled against the terrain
height grid and subdivided into clearance waypoints (250 m maximum spacing by
default). Each sub-leg targets an altitude at least the configured clearance
above its highest sampled terrain. The patrol controller reaches that target
altitude before moving forward along the sub-leg. Set `--flight-clearance` and
`--path-waypoint-spacing` to adjust these values. This is clearance relative to
the terrain model, not live sensor-based terrain following; trees and other
obstacles are not avoided. Forest density can be added later when satellite
imagery is available.

## AI detection environment

This branch adds a YOLO backend using
`yolo_exported_models_and_weights/best.pt` (class `0: deer`).

```bash
pyenv install -s 3.12.11
pyenv local 3.12.11
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Set the Python interpreter used by Webots to the **absolute path** of this
project's `.venv/bin/python`. The base pyenv interpreter does not automatically
use packages installed inside `.venv`.

Select `DRONE_MODE = "drone_tracker"` in `drone_startup.py`. In
`world/controllers/drone_tracker/drone_tracker.py`, `DETECTION_BACKEND = "yolo"`
selects the RGB detector; press T to switch from the initial thermal view.
Reload the world after changing settings. Patrol mode does not run detection.

YOLO reads camera pixels, retains all qualifying deer boxes, and reports a count
in the HUD. The default confidence is 0.35 and inference size is 640. Inference
runs at most every 0.2 simulation seconds and is synchronous, so slow inference
can reduce simulation speed. The first prediction includes model warmup.
Simulator segmentation remains enabled for thermal synthesis; RGB YOLO uses
only camera pixels and currently displays counts rather than YOLO boxes. IDs and 3D locations
are `None` because image detection does not supply them.

## Live detection dashboard

The tracker writes current-frame results atomically to
`world/recordings/latest_detection.json` after every detection update. This
contains metadata only; it does not enable image recording. Start the world in
`drone_tracker` mode, then run this separate process from the repository root:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python mock_dashboard.py
```

The default is **local preview only**, with no Adafruit connection. The script
polls once per second, displays new snapshots, and waits if the file is missing,
malformed, or more than 30 wall-clock seconds old. Pausing Webots eventually
makes its last snapshot stale; existing cloud values remain until fresh results
are published. `--once` reads once and exits.

To explicitly enable cloud publishing, configure credentials in the terminal
running the dashboard consumer (never commit credentials):

```bash
export AIO_USERNAME='your-username'
read -r -s -p 'Adafruit IO key: ' AIO_KEY
export AIO_KEY
python mock_dashboard.py --publish
```

Publishing may trigger the dashboard's existing Adafruit SMS action. Preview
and automated tests never publish. Network operations run in this separate
process, so they cannot block Webots flight control. Failed sends retry on the
next publishing interval; errors omit credential-bearing exception details.

The default feed keys are `deer-count`, `avg-confidence`, `alert-status`, and
`deer-threshold`. Match your existing keys with `--count-feed`,
`--confidence-feed`, `--alert-feed`, and `--threshold-feed` as needed. Updates
use the newest snapshot, no more often than once every 15 wall-clock seconds;
the same snapshot is not resent after successful publication. The threshold is
read from Adafruit, never overwritten. Count greater than or equal to the
threshold produces `Warning: Excessive deer count`; otherwise `Normal`.
If the threshold cannot be read, count/confidence still publish but the alert
feed is left unchanged for that cycle.

Count means deer in the latest camera result, **not unique deer over a session**.
Confidence is the arithmetic mean of available detection scores on a 0–1 scale.
No detections, or detections without scores, produce `N/A`; use a text/value
block for the confidence feed rather than a numeric-only gauge. Zero detections
always update the count to zero. Multiple feed writes are not an atomic cloud
transaction, so a failed request can leave temporarily mixed values until retry.

Run offline checks with `python -m unittest discover -s tests -v`.

Dashboard snapshots are currently written only for RGB detection updates.
Thermal candidates are not published as confirmed deer; the last RGB snapshot
will expire after 30 seconds while viewing thermal.

### Start the publisher automatically from Webots

In `world/controllers/drone_startup/drone_startup.py`, set:

```python
DRONE_MODE = "drone_tracker"
DASHBOARD_PUBLISH = True
```

The default is `False` (no automatic cloud publishing). With `True`, the startup
controller launches `mock_dashboard.py --publish` using the same Python
interpreter as Webots. Flight and network publishing run in separate processes.
Publisher messages appear in the Webots console. The publisher stops when its
controller exits or reloads, including abrupt controller termination. Only one
publisher can use a results file at a time; stop your manually launched publisher
before enabling automatic startup. Preview consumers can still run alongside it.

Credentials must be present in the environment **when Webots is launched**.
Setting them in a terminal does not update an already-running Webots process.
Close Webots, then launch it from the terminal where the variables are set:

```bash
source .venv/bin/activate
export AIO_USERNAME='marsmars'
read -r -s -p 'Adafruit IO key: ' AIO_KEY
export AIO_KEY
webots world/worlds/CatalinaIsland.wbt
```

Keep the Webots Python command set to this project's `.venv/bin/python` absolute
path. Press **T** to switch from the initial thermal view to RGB detection;
thermal candidates are not currently sent to the deer-count feed. Missing
credentials disable the automatic publisher without stopping flight. Do not
store the API key in controller code or Git.

Each successful feed update now logs `Sent <feed>: <value>`. Errors identify the
feed and HTTP status when available without exposing response bodies or keys.
A failed confidence update does not prevent attempts to update other feeds.
For a missing feed, verify its exact key; for `deer-threshold`, also provide an
initial numeric value. Stale results messages mean Webots has not produced a
fresh RGB snapshot in 30 seconds; they are separate from cloud request failures.
Automatic publishing can trigger any SMS action configured on your account.
