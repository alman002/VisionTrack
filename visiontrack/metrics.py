"""Evaluation only. Labels enter after image processing has completed."""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import Box, Event, TrackView, Truth

TOLERANCE_S = 0.20


def crossings(
    frames: Sequence[list[Truth]], line_x: int, fps: float, direction: str
) -> list[Event]:
    """Interpolate reference center crossings, independent of tracker confirmation."""
    last: dict[int, float] = {}
    events = []
    sign = 1 if direction == "right" else -1
    for frame, parts in enumerate(frames):
        for part in parts:
            x, _, width, _ = part.box
            distance = sign * (x + width / 2 - line_x)
            previous = last.get(part.id)
            if previous is not None and previous < 0 <= distance:
                t = frame - distance / (distance - previous)
                events.append(Event(round(t), t / fps, part.id, part.label, direction))
            last[part.id] = distance
    return events


def match_counts(
    predicted: list[Event], reference: list[Event], tolerance: float = TOLERANCE_S
) -> tuple[int, int, int]:
    """Maximum-cardinality matching of ordered equal-radius time windows in each class."""
    queues = defaultdict(list)
    for event in sorted(reference, key=lambda e: -e.time_s):
        queues[event.label, event.direction].append(event.time_s)
    hits = 0
    for event in sorted(predicted, key=lambda e: e.time_s):
        times = queues[event.label, event.direction]
        while times and times[-1] < event.time_s - tolerance - 1e-9:
            times.pop()
        if times and times[-1] <= event.time_s + tolerance + 1e-9:
            times.pop()
            hits += 1
    return hits, len(predicted) - hits, len(reference) - hits


def scores(tp: int, fp: int, fn: int) -> dict[str, float]:
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }


def iou(a: Box, b: Box) -> float:
    x, y, w, h = a
    u, v, s, t = b
    width = max(0, min(x + w, u + s) - max(x, u))
    height = max(0, min(y + h, v + t) - max(y, v))
    overlap = width * height
    return overlap / max(1, w * h + s * t - overlap)


class AssociationAudit:
    """Count changes to the last confirmed ID matched to a reference part, including gaps."""

    def __init__(self) -> None:
        self.last: dict[int, int] = {}
        self.switches = 0
        self.matched = 0

    def update(self, views: list[TrackView], parts: list[Truth]) -> None:
        observed = [v for v in views if v.confirmed]
        if not observed or not parts:
            return
        overlap = np.array([[iou(p.box, v.box) for v in observed] for p in parts])
        overlap[overlap < 0.5] = 0
        rows, cols = linear_sum_assignment(overlap, maximize=True)
        for row, col in zip(rows, cols, strict=True):
            if not overlap[row, col]:
                continue
            ref, track = parts[row].id, observed[col].id
            self.matched += 1
            self.switches += int(ref in self.last and self.last[ref] != track)
            self.last[ref] = track
