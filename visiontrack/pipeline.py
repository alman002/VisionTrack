"""Shared application service for synthetic input and local files."""

import csv
import io
import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from time import perf_counter

import cv2
import numpy as np
from sklearn.pipeline import Pipeline

from .media import MAX_BYTES as MAX_BYTES
from .media import MAX_FRAMES, Encoder, VideoError, read_video
from .metrics import crossings, match_counts, scores
from .render import annotate
from .synthetic import FPS, FRAMES, scene
from .tracking import Tracker
from .types import Event, Truth
from .vision import detect, train

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Config:
    seed: int = 404
    challenging: bool = False
    line: float = 0.55
    direction: str = "right"
    gate: float = 55
    threshold: int = 140
    min_area: int = 180
    show_labels: bool = True
    show_boxes: bool = True


@dataclass
class Result:
    video: bytes
    originals: list[bytes]
    annotated: list[bytes]
    events: list[Event]
    detections: list[int]
    unique: int
    fps: float
    processing_fps: float
    latency_ms: float
    reference_count: int | None
    event_f1: float | None
    config: Config

    def csv(self) -> bytes:
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(Event.__annotations__))
        writer.writeheader()
        for event in self.events:
            writer.writerow({**asdict(event), "time_s": f"{event.time_s:.6f}"})
        return output.getvalue().encode()

    def json(self) -> bytes:
        return json.dumps(
            {
                "settings": asdict(self.config),
                "source_fps": self.fps,
                "processing_fps": self.processing_fps,
                "latency_ms": self.latency_ms,
                "confirmed_tracks": self.unique,
                "detections_per_frame": self.detections,
                "reference_count": self.reference_count,
                "event_f1": self.event_f1,
                "events": [asdict(e) for e in self.events],
            },
            indent=2,
        ).encode()


def load_classifier() -> Pipeline:
    model, report = train()
    log.info("Selected %s on validation data", report["selected"])
    return model


def _jpg(frame: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 89])[1].tobytes()


def _analyze(
    model: Pipeline,
    config: Config,
    frames: Iterator[np.ndarray],
    fps: float,
    progress: Callable[[float], None] | None,
    expected: int,
) -> Result:
    if not 0 < config.line < 1:
        raise ValueError("Line must be inside the frame.")
    events, counts, originals, annotated = [], [], [], []
    unique = set()
    elapsed = 0.0
    with Encoder(fps) as video:
        for i, pixels in enumerate(frames):
            if i == 0:
                line_x = round(pixels.shape[1] * config.line)
                tracker = Tracker(line_x, fps, config.direction, config.gate)
            start = perf_counter()
            found = detect(pixels, model, config.threshold, config.min_area)
            views, new = tracker.update(i, found)
            elapsed += perf_counter() - start
            unique.update(t.id for t in views if t.confirmed)
            events.extend(new)
            counts.append(len(found))
            rendered = annotate(
                pixels, views, line_x, config.direction, config.show_labels, config.show_boxes
            )
            video.write(rendered)
            originals.append(_jpg(pixels))
            annotated.append(_jpg(rendered))
            if progress and i % 8 == 0:
                progress((i + 1) / expected)
    if not counts:
        raise VideoError("No decodable frames.")
    if progress:
        progress(1.0)
    events.sort(key=lambda e: e.time_s)
    log.info(
        "Processed %d frames, %d events in %.3fs of inference", len(counts), len(events), elapsed
    )
    return Result(
        video.buffer.getvalue(),
        originals,
        annotated,
        events,
        counts,
        len(unique),
        fps,
        len(counts) / elapsed,
        1000 * elapsed / len(counts),
        None,
        None,
        config,
    )


def process(
    model: Pipeline,
    config: Config,
    data: bytes | None = None,
    filename: str = "",
    progress: Callable[[float], None] | None = None,
) -> Result:
    if data is not None:
        with read_video(data, filename) as (fps, frames):
            return _analyze(model, config, frames, fps, progress, MAX_FRAMES)

    truth: list[list[Truth]] = []

    def pixels() -> Iterator[np.ndarray]:
        for frame, objects in scene(config.seed, config.challenging):
            truth.append(objects)
            yield frame

    result = _analyze(model, config, pixels(), FPS, progress, FRAMES)
    from .synthetic import WIDTH

    reference = crossings(truth, round(WIDTH * config.line), FPS, config.direction)
    result.reference_count = len(reference)
    if reference or result.events:
        result.event_f1 = scores(*match_counts(result.events, reference))["f1"]
    return result
