"""Association and directed crossing detection on pixel-derived observations only."""

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from visiontrack.types import Box, Detection, Event, TrackView


def _center(box: Box) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2, y + h / 2


class _Motion:
    """Constant-velocity Kalman filter. The two independent axes share a covariance."""

    def __init__(self, box: Box):
        self.state = np.array([_center(box), (0.0, 0.0)])  # [position, velocity] × [x, y]
        self.cov = np.diag([4.0, 225.0])
        self.width = float(box[2])

    def predict(self, dt: int) -> np.ndarray:
        return self.state[0] + dt * self.state[1]

    def correct(self, dt: int, box: Box) -> None:
        # Advance from the last *observation* over the entire gap in frames.
        transition = np.array([[1.0, dt], [0.0, 1.0]])
        acceleration = np.array([0.5 * dt**2, dt])
        prior = transition @ self.cov @ transition.T + 0.25 * np.outer(acceleration, acceleration)
        # A box cut by a guard shrinks and its visible center appears to slow down.
        # Trust it less until it recovers. Decay the reference width for pose changes.
        self.width = max(self.width * 0.99**dt, box[2])
        variance = 4.0 + (self.width - box[2]) ** 2
        gain = prior[:, 0] / (prior[0, 0] + variance)
        self.state = transition @ self.state
        self.state += np.outer(gain, _center(box) - self.state[0])
        self.cov = prior - np.outer(gain, prior[0])


@dataclass
class _Track:
    id: int
    frame: int
    box: Box
    motion: _Motion | None
    votes: Counter[str] = field(default_factory=Counter)
    armed: bool = False
    crossing: float | None = None
    counted: bool = False

    @property
    def label(self) -> str:
        return self.votes.most_common(1)[0][0]

    @property
    def confirmed(self) -> bool:
        return self.votes.total() >= 3


class Tracker:
    """Online tracker with one event per confirmed ID and a shared baseline counter.

    The baseline greedily links the nearest observed centroids. The default mode
    predicts motion and solves one gated assignment per frame. Neither mode emits
    boxes or events for missing observations.
    """

    def __init__(
        self,
        line_x: int,
        fps: float,
        direction: str = "right",
        gate: float = 55,
        baseline: bool = False,
        dead_band: int = 5,
        max_missed: int = 10,
    ):
        if direction not in ("left", "right"):
            raise ValueError("Direction must be left or right")
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(gate) or gate <= 0:
            raise ValueError("FPS and association gate must be positive and finite")
        if dead_band < 0 or max_missed < 0:
            raise ValueError("Dead band and missed frame limit cannot be negative")
        self.line_x = line_x
        self.fps = fps
        self.direction = direction
        self._sign = 1 if direction == "right" else -1
        self.gate = gate
        self.baseline = baseline
        self.dead_band = dead_band
        self.max_missed = max_missed
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._last_frame = -1

    def _associate(self, frame: int, detections: list[Detection]) -> dict[int, _Track]:
        if not self._tracks or not detections:
            return {}
        origins = [
            t.motion.predict(frame - t.frame) if t.motion else _center(t.box) for t in self._tracks
        ]
        distances = cdist(origins, [_center(d.box) for d in detections])
        allowed = distances <= self.gate
        if self.baseline:
            pairs = sorted((distances[i, j], i, j) for i, j in zip(*allowed.nonzero(), strict=True))
            used = set()
            matches = {}
            for _, i, j in pairs:
                if i not in used and j not in matches:
                    used.add(i)
                    matches[j] = self._tracks[i]
            return matches

        # Soft penalties tolerate individual classification errors and changing poses.
        cost = distances / self.gate
        for i, t in enumerate(self._tracks):
            label = t.label
            area = t.box[2] * t.box[3]
            for j, d in enumerate(detections):
                other = d.box[2] * d.box[3]
                cost[i, j] += 0.2 * (label != d.label) + 0.3 * abs(area - other) / max(area, other)
        # Exclude out-of-gate pairs before assignment, even for rectangular matrices.
        cost[~allowed] = 2 * (min(cost.shape) + 1)
        rows, cols = linear_sum_assignment(cost)
        return {j: self._tracks[i] for i, j in zip(rows, cols, strict=True) if allowed[i, j]}

    def _crossing(self, track: _Track, frame: int, box: Box) -> Event | None:
        """Arm upstream, interpolate across observations, commit downstream."""
        if track.counted:
            return None
        before = self._sign * (_center(track.box)[0] - self.line_x)
        after = self._sign * (_center(box)[0] - self.line_x)
        if after < 0:
            track.crossing = None
            if after <= -self.dead_band:
                track.armed = True
        elif track.armed and before < 0:
            track.crossing = track.frame + (frame - track.frame) * (-before) / (after - before)
        if track.crossing is None or after < self.dead_band or not track.confirmed:
            return None
        track.counted = True
        return Event(
            round(track.crossing),
            track.crossing / self.fps,
            track.id,
            track.label,
            self.direction,
        )

    def update(
        self, frame: int, detections: list[Detection]
    ) -> tuple[list[TrackView], list[Event]]:
        """Return current observations in input order and newly confirmed crossings."""
        if frame <= self._last_frame:
            raise ValueError("Frame numbers must increase monotonically")
        self._last_frame = frame
        self._tracks = [t for t in self._tracks if frame - t.frame - 1 <= self.max_missed]
        matches = self._associate(frame, detections)
        views, events = [], []
        for index, detection in enumerate(detections):
            box = detection.box
            track = matches.get(index)
            if track is None:
                motion = None if self.baseline else _Motion(box)
                track = _Track(self._next_id, frame, box, motion)
                self._next_id += 1
                self._tracks.append(track)
            elif track.motion:
                track.motion.correct(frame - track.frame, box)
            track.votes[detection.label] += 1
            if event := self._crossing(track, frame, box):
                events.append(event)
            track.frame, track.box = frame, box
            views.append(TrackView(track.id, box, track.label, track.confirmed))
        return views, events
