# Safety Vision

**One camera feed in; missing-PPE, fall, wet-floor and restricted-zone alerts out.** A YOLO26s detector, a tracker that keeps each worker's identity, and a layer of temporal checks that decides when a detection is worth an alert.

[![CI](https://github.com/Baraa-Rj/safety-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/Baraa-Rj/safety-vision/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Detector: YOLO26s](https://img.shields.io/badge/detector-YOLO26s-111F68)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

![A worker on the ground at three moments, boxed and labelled Fall detected with severity LOW, then MEDIUM, then HIGH](docs/assets/fall-severity.jpg)

*Pipeline output on a staged recording: severity rises while the worker stays down.*

- **0.986 mAP@50** on a de-duplicated held-out set (760 instances), with the [remaining leakage risk written down](#results)
- **No alert from a single frame:** a violation or a fall must persist before anyone is notified
- **Identity from a QR badge**, cached per track, so a worker stays recognised after turning away
- **169 unit tests** that run in CI without a camera or model weights

This is the vision half of my graduation project at Birzeit University, built for Royal Industry Company, a plastic-pipe manufacturer. The backend and the mobile app that receive the alerts live outside this repository. The [project report](https://github.com/Baraa-Rj/introduction_Report) covers the whole system.

## What it detects

| Event | How it is decided |
|---|---|
| **Missing helmet or vest** | Compliance is tracked per worker over a sliding window. The alert goes out only after the violation has held for 8 seconds. |
| **Fall** | The detector has its own `fallen` class, so there is no crop and no second classifier. Five consecutive `fallen` frames on one track confirm a fall, box geometry filters false hits, and severity climbs LOW → MEDIUM → HIGH. |
| **Restricted-zone entry** | Polygon zones with a list of allowed workers, checked against the lower part of the worker's box. Zones are read from `data/zones.json`; `ZONES_ENABLED=0` turns them off. |
| **Wet floor** | A separate YOLO26 segmentation model, smoothed over frames. It stays silent if its weights are missing. |
| **Who it is** | A QR badge read from the worker's crop and cached against the track ID. |

Identified workers send only their ID. Unidentified workers attach the frame for review. Every event type has its own endpoint and cooldown.

## How it works

```mermaid
flowchart LR
    C[Camera<br/>RTSP or file] --> D[PPEDetector<br/>YOLO26s + BoT-SORT]
    D --> I[WorkerIdentifier<br/>QR badge]
    D --> P[ComplianceTracker<br/>ViolationConfirmer]
    D --> F[FallDetector<br/>temporal gate]
    D --> Z[ZoneMonitor<br/>polygons]
    C --> W[WetFloorDetector<br/>YOLO26-seg]
    I & P & F & Z & W --> S[SafetyPipeline]
    S --> R[FrameRenderer]
    S --> A[AlertClient] --> B[(Backend over HTTP)]
```

Capture and detection run on separate threads. The display stays at camera speed while inference runs as fast as the CPU allows, and the last known boxes are held through short detection dropouts.

## Results

`models/best.pt` on 266 held-out images, 760 instances, 640 px:

| Class | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| fallen | 155 | 0.963 | 0.929 | 0.980 | 0.901 |
| helmet | 136 | 0.962 | 0.941 | 0.977 | 0.899 |
| person | 241 | 0.994 | 0.983 | 0.995 | 0.978 |
| vest | 228 | 0.985 | 0.952 | 0.992 | 0.953 |
| **all** | **760** | **0.976** | **0.951** | **0.986** | **0.933** |

**How far to trust these numbers.** An earlier split turned out to share source frames with the training data, so this set was rebuilt without every frame found in a training pool. The images still come from the same recording sessions as the training footage. Read the table as in-distribution accuracy, not as performance on a new site.

**Speed.** Inference takes about 95 ms per image on a laptop CPU (Intel i7-1165G7). That is the detector alone, not the whole pipeline.

Not measured: false alarms per hour, time from event to alert, and accuracy at other sites. Curves, confusion matrices and the commands to reproduce the runs are in [`runs/`](runs/README.md).

## Run it

Requires **Python 3.10+**.

```bash
git clone https://github.com/Baraa-Rj/safety-vision
cd safety-vision
pip install -r requirements.txt
cp .env.example .env        # then edit it
python3 -m src.main         # press q to stop
```

The app needs two things that are not in git, and it exits with a message naming whichever is missing:

- **Weights** in `models/best.pt`, with the classes helmet, person, vest and fallen. `models/wet_floor.pt` is optional.
- **A video source:** set `CAMERA_RTSP_URL`, or put a file at `data/sample_videos/0712.mp4`.

| Variable | Purpose | Default |
|---|---|---|
| `CAMERA_RTSP_URL` | Live RTSP stream; keeps camera credentials out of git | the sample video path above |
| `BACKEND_URL` | Base URL the alert endpoints derive from | `http://localhost:8080` |
| `PPE_ALERTS_ENDPOINT`, `FALL_ALERTS_ENDPOINT`, `WET_ALERTS_ENDPOINT`, `ZONE_ALERTS_ENDPOINT`, `ZONES_ENDPOINT` | Override a single endpoint | derived from `BACKEND_URL` |

Thresholds, windows and cooldowns live in [`config/settings.py`](config/settings.py), each with the reason for its value. RTSP sources use TCP, a one-frame buffer to stay at the live edge, and automatic reconnection.

**Process a video file without a display or a backend:**

```bash
python3 tools/run_video.py my_clip.mp4 --out-dir out/
```

It writes an annotated copy and a JSON summary of events, and uses the video's own clock so every time-based rule behaves as it would live.

**Print QR badges:** edit the `WORKERS` list in `scripts/generate_qr_badges.py` and run it. Badges are written to `data/qr_badges/`.

## Tests

```bash
pytest                    # 169 unit tests, no camera or weights needed
pytest -m integration     # needs the sample video and models/best.pt
```

## Repository layout

```
src/       pipeline, detectors, identity, zones, alerting, rendering
config/    settings and tracker configuration
tools/     batch video runner, demo launcher, zone editor
scripts/   dataset preparation, training, QR badges
runs/      validation curves, confusion matrices and how to reproduce them
tests/     unit and integration tests
```

## Credits

Graduation project at Birzeit University with Mohammad Nemer and Laith Atawneh, supervised by Dr. Mamoun Nawahdah. The fall dataset is on Roboflow under CC BY 4.0; [`runs/README.md`](runs/README.md) names it.

## License

[MIT](LICENSE)
