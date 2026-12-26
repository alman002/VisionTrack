# VisionTrack architecture

```mermaid
flowchart LR
    A[Synthetic scene] --> C[BGR frames]
    B[Local MP4 or AVI] --> D[Bounded PyAV decoder] --> C
    C --> E[OpenCV contours and crops]
    E --> F[Shape and HOG classifier]
    G[Generated training crops] --> F
    F --> H[Track association and class vote]
    H --> I[Directed line crossing]
    H --> J[Frame overlays and MP4]
    I --> K[Session results and event exports]
    J --> K
    A -. reference labels .-> L[Offline evaluation]
    I --> L
```

## Runtime

1. [media.py](../visiontrack/media.py) validates local MP4 or AVI files and decodes them into BGR images. It checks the format, dimensions, frame rate, duration and frame count. Frames are resized to fit 800 × 720 pixels. The demo can instead supply frames directly from [synthetic.py](../visiontrack/synthetic.py).
2. [vision.py](../visiontrack/vision.py) smooths and thresholds each frame, closes small gaps, filters small contours and skips contours clipped at the left or right edge. It classifies the remaining crops in one batch, returning boxes in pixel coordinates and class labels.
3. [tracking.py](../visiontrack/tracking.py) predicts each track’s center with a constant-velocity Kalman filter. A distance gate removes infeasible pairs. SciPy minimizes the assignment cost across the remaining pairs, with small penalties for changes in class or box area. A running class vote supplies the track label. A track confirms after three observations and can survive ten missing frames.
4. The crossing counter arms when a track is observed upstream of the line’s five-pixel dead band. It commits one event per confirmed ID after a downstream observation clears the band. The timestamp comes from interpolation between the two observed centers that bracket the line. Predictions during a missing observation cannot emit events.
5. [pipeline.py](../visiontrack/pipeline.py) assembles the annotated video, frame previews, timing and events. [app.py](../app.py) caches the trained classifier and stores the upload and results in the active Streamlit session. The event ledger exports a rounded frame number, subframe time in seconds, track ID, class and direction.

## Data boundary

Only decoded pixels and settings enter the inference pipeline. Synthetic truth is used afterward to score events. The app processes uploads and results in memory on the local Streamlit server and ignores audio. The default server binds to loopback and does not collect usage statistics. Treat exported annotated video as a copy of the source footage. Load Joblib files only from trusted sources.

## Reproduce and extend

```bash
uv run --locked python -m visiontrack.demo
uv run --locked python -m visiontrack.evaluate
uv run --locked pytest -q
```

The demo writes local video and event files under `artifacts/demo/`. Evaluation writes encoded clips, references, predictions and the fitted classifier under `artifacts/benchmark/`. The [committed report](../reports/metrics.json) summarizes those experiments. Use `--smoke` to run one clip per condition. [GitHub Actions](../.github/workflows/ci.yml) checks formatting, tests, an evaluation smoke run and the container.

To add a part class, extend the labels and crop renderer, then retrain and rerun the classifier and video evaluations. To compare trackers, feed both the same detections in [evaluate.py](../visiontrack/evaluate.py). To tune the line, threshold or matching gate for a new camera, use a labeled calibration set, then report results on separate footage. Keep both event F1 and total count error so class mistakes remain visible.
