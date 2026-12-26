# VisionTrack

[![CI](https://github.com/alman002/VisionTrack/actions/workflows/ci.yml/badge.svg)](https://github.com/alman002/VisionTrack/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3572A5)
[![License MIT](https://img.shields.io/badge/license-MIT-34d3bf)](LICENSE)

**Count bolts, washers and hex nuts as they cross a conveyor inspection line.** VisionTrack turns a top-down video into a time-stamped parts ledger. Run a repeatable seven-second demo or inspect a local clip, trace an ID through an occlusion, and export the annotated MP4 and the underlying events.

![Synthetic conveyor and real predicted tracks](assets/visiontrack.gif)

The clean demo produces **2,099 frame detections, 34 confirmed tracks and 22 crossings**. A part appears many times. Some tracks never cross the line. The count comes from a directed crossing by a confirmed ID.

## Run locally

From a clean clone with [uv](https://docs.astral.sh/uv/) installed, run one command in the repository root.

```bash
uv run --locked streamlit run app.py
```

Open [localhost:8501](http://127.0.0.1:8501) and select **Run demo**. The first launch installs the locked Python 3.12 dependencies. The app generates training crops and fits its model locally on CPU. No camera, GPU, cloud account or pretrained weights are needed.

![VisionTrack running locally in Chromium](assets/dashboard.png)

- **Settings** changes the scenario, crossing line, direction, brightness threshold, minimum area, matching gate and overlays. Try **Challenging** to see short occlusions.
- **Frames** and **Compare** let you examine the exact input and result. Playback uses H.264. Frame navigation remains available in browsers without AVC support.
- **Analytics** shows observations per frame, crossing totals by class and the event ledger. Export CSV, JSON or MP4 from **Inspection**. **Reset** clears the active session.
- **Upload** accepts constant-rate MP4 or AVI of bright, separated hardware on a dark belt. Limits are 32 MiB, 64×64 to 1920×1080, 15 seconds and 360 decoded frames. Frames are scaled down to fit 800×720. Keep the inspection line away from the edges. Uploads are processed in memory on the local Streamlit server.

## How it works

```mermaid
flowchart LR
    A[Generated scene] -->|pixels| B[OpenCV segmentation]
    C[Local file] -->|PyAV decode| B
    B --> D[Contours and crops]
    D --> E[Shape + HOG classifier]
    F[Independent training crops] --> E
    E --> G[Kalman + gated assignment]
    G --> H[Directed crossing]
    H --> I[Streamlit / CSV / JSON]
    G --> J[Annotated MP4]
    A -. reference only .-> K[Event evaluation]
    H --> K
```

OpenCV smooths each frame, thresholds the bright foreground and closes small gaps. The detector rejects tiny contours and parts clipped by the left or right border. Scikit-learn classifies each crop from 7 shape descriptors and 36 HOG values. SciPy solves a gated one-to-one assignment against predicted centers. Tracks use a running class vote, require three observations and survive ten missing frames. The counter arms upstream, then waits for the center to clear a ±5 px band before committing one interpolated event per ID.

### Follow one nut

| Raw frame 4 | Predicted frame 4 |
|---|---|
| ![Original generated frame 4](assets/raw-004.jpg) | ![Predicted track 08 in the bottom lane](assets/frame-004.jpg) |

In the bottom lane of the default demo (seed 404, frames numbered from zero), [detect](visiontrack/vision.py) finds a box at **(416, 349)** measuring **44 × 43** pixels. Its polygon has six vertices and the hole covers 17.6% of the outer contour area. The forest predicts **Hex nut**. [Tracker.update](visiontrack/tracking.py) associates the observation to **#08**, confirmed on frame 2. The center moves from x = 438 to 447 on frame 5. It clears x = 445, so the counter records the earlier intersection with x = 440 at `(4 + 2/9) / 24 = 0.175926 s`. The CSV stores the nearest frame, 4, and the subframe timestamp.

## Experiments

**Synthetic benchmark only.** These numbers describe a controlled generator with three known classes. They do not estimate factory accuracy.

Balanced independent crops use seeds 101 (540 train), 202 (180 validation) and 303 (360 test). Standardization is fitted on training features only. Validation macro-F1 selects the classifier.

| Classifier | Validation accuracy | Validation macro-F1 |
|---|---:|---:|
| Logistic regression | 99.44% | 0.9944 |
| RBF SVM | 99.44% | 0.9944 |
| Random forest, 64 trees | 100% | 1.0000 |

The selected forest classified 360/360 held-out crops correctly. Accuracy, macro precision, recall and F1 were all 1.000. Isolated crops are substantially easier than partially hidden video observations. See the [confusion matrix and evaluation dashboard](assets/evaluation.png).

### Counting on held-out video

Five clean clips (seeds 9001–9005) and five challenging clips (9006–9010) were encoded as H.264 and decoded before inference. Each is 800×448 at 24 FPS for 168 frames. The same detections feed both trackers. Baseline greedily pairs nearby centroids. Predictive uses a constant-velocity Kalman filter and global assignment.

| Scene | Tracker | TP / FP / FN | P | R | F1 | MAE | ID changes | FPS | ms/frame |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | baseline | 108 / 0 / 2 | 1.000 | 0.982 | 0.991 | 0.40 | 0 | 528.2 | 1.89 |
| clean | predictive | 108 / 0 / 2 | 1.000 | 0.982 | 0.991 | 0.40 | 0 | 490.8 | 2.04 |
| challenge | baseline | 85 / 0 / 28 | 1.000 | 0.752 | 0.859 | 5.60 | 51 | 498.7 | 2.01 |
| challenge | predictive | 112 / 1 / 1 | 0.991 | 0.991 | 0.991 | 0.00 | 0 | 463.6 | 2.16 |

Events are matched once within each clip by class and direction within **±0.20 s**, then pooled per scenario. MAE averages absolute total count errors per clip. ID changes count switches between confirmed IDs matched to the same reference by IoU ≥ 0.50, including reacquisition after a gap. Timing covers segmentation, classification, association and counting. It excludes generation, codec I/O, evaluation and drawing.

Measured on **Apple M4, arm64, Python 3.12.16**. Fitting and selection took 0.47 s. The full run took 12.10 s including encoding, decoding, both trackers and saving artifacts. [Per-clip JSON](reports/metrics.json) · [Comparison table](reports/comparison.md) · [Analytics](assets/analytics.png)

**What failed?** In seed 9003 a nut started inside the dead band at 0.007 s. In 9004 a washer crossed at 6.951 s without clearing the band before the clip ended. In 9008 a partially occluded washer at 0.225 s was counted as a bolt. Total MAE stayed zero on challenging clips even though this class error produced one false positive and one false negative.

## Reproduce

```bash
uv run --locked python -m visiontrack.demo
uv run --locked python -m visiontrack.evaluate
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The demo saves source and annotated MP4, reference JSON and event exports under `artifacts/demo/`. Evaluation writes independent labels, encoded clips, predictions and a fitted model under `artifacts/benchmark/`, plus the shareable summaries in `reports/`. Use `--smoke` for one scene per condition. Generated data stays out of Git.

For the optional Chromium test, leave the dashboard running, generate the demo, then run the following in another terminal.

```bash
uv run --locked --group browser playwright install chromium
uv run --locked --group browser python scripts/browser_smoke.py
```

### Container

```bash
docker build -t visiontrack .
docker run --rm -p 127.0.0.1:8501:8501 visiontrack
```

The image runs as an unprivileged user. GitHub Actions runs Linux tests, an end-to-end evaluation, a container demo and an HTTP health check.

## Explore the code

| Path | Responsibility |
|---|---|
| [app.py](app.py), [dashboard.py](dashboard.py) | Streamlit controls, session cache, Pandas tables and Plotly charts |
| [synthetic.py](visiontrack/synthetic.py) | Procedural parts, rotating poses, lighting, shadows, noise and guards |
| [media.py](visiontrack/media.py), [pipeline.py](visiontrack/pipeline.py) | Bounded local decoding, inference, timing and export |
| [vision.py](visiontrack/vision.py), [tracking.py](visiontrack/tracking.py) | Detection, supervised learning, motion and counting |
| [evaluate.py](visiontrack/evaluate.py), [metrics.py](visiontrack/metrics.py) | Independent tests against reference boxes and events |
| [tests/](tests) | Unit, codec, tracking, integration and dashboard checks |
| [Model card](docs/MODEL_CARD.md) | Data splits, evaluation, intended use and failure modes |
| [Architecture](docs/ARCHITECTURE.md) | Inference, tracking, data boundaries and extension points |
| [Учебное руководство](docs/LEARNING_GUIDE_RU.md) | Russian beginner guide, ten exercises and a 14-day roadmap |

## Deployment limits

The renderer and test data share one family of shapes. Touching parts may merge, dark objects may disappear and reflections may create extra contours. A long occlusion can create a new ID. Every accepted crop receives a known label, including unfamiliar parts. The app is intended for short local videos from a fixed camera. Before a real deployment, collect independently annotated clips across shifts, calibrate the lighting and line, and evaluate unknown-part rejection, merged objects and drift.

[MIT license](LICENSE)
