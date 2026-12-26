"""Procedural machined hardware. Only the evaluator consumes the truth stream."""

from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.random import Generator

from visiontrack.types import LABELS, Truth

WIDTH, HEIGHT, FPS, FRAMES = 800, 448, 24, 168
_RADIUS = 54
_Y, _X = np.mgrid[-_RADIUS:_RADIUS, -_RADIUS:_RADIUS].astype(np.float32)


@dataclass
class _Sprite:
    pixels: np.ndarray
    transmission: np.ndarray
    box: tuple[int, int, int, int]

    def paint(self, frame: np.ndarray, x: int, y: int) -> None:
        h, w = frame.shape[:2]
        left, top = x - _RADIUS, y - _RADIUS
        roi = frame[max(0, top) : min(h, y + _RADIUS), max(0, left) : min(w, x + _RADIUS)]
        i, j = max(0, -top), max(0, -left)
        crop = np.s_[i : i + roi.shape[0], j : j + roi.shape[1]]
        cv2.multiply(roi, self.transmission[crop], dst=roi, scale=1 / 255)
        cv2.add(roi, self.pixels[crop], dst=roi)


def _hardware(label: str, rng: Generator, blur: int) -> _Sprite:
    """Render in object coordinates for rotation-independent bevels and thread pitch."""
    scale = rng.uniform(0.79, 1.17)
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle) / scale, np.sin(angle) / scale
    x, y = _X * c + _Y * s, _Y * c - _X * s
    if label == "Bolt":
        # Side view: chamfered head, shaft, thread crests and a tapered tip.
        shaft = (x > -21) & (x < 37) & (np.abs(y) < np.minimum(9, 44 - x))
        head = (np.abs(x + 29) < 8) & (np.abs(y) < np.minimum(17, 23 - np.abs(x + 29)))
        mask = shaft | head
        light = 192 + 53 * np.exp(-(((y + 3) / 3.4) ** 2)) - 23 * np.sin(y * 0.36)
        light += np.where(x > -6, 31 * np.cos((x + y * 0.17) * 1.86), 0)
        facets = np.select([y < -9, y > 9], [249, 155], default=213 - y)
        light = np.where(head, facets - 32 * (x > -23), light)
    else:
        r = np.hypot(x, y)
        theta = np.arctan2(y, x)
        shine = 28 * np.sin(2 * theta) + 13 * np.sin(5 * theta + 0.25 * r)
        if label == "Washer":
            inner = rng.uniform(12, 15)
            mask = (r < 25) & (r > inner)
            light = 211 + shine + 6 * np.cos(4 * r)
            light = np.where((r > 23.5) | (r < inner + 1.3), 183 + 66 * np.sin(theta), light)
        else:
            # Distance to nearest flat of the outer hexagon.
            flat = r * np.cos((theta + np.pi / 6) % (np.pi / 3) - np.pi / 6)
            mask = (flat < 24) & (r > 8.6)
            facet = np.round(theta / (np.pi / 3)) * np.pi / 3
            light = np.where(flat > 20, 195 + 56 * np.cos(facet + 1), 217 + shine * 0.72)
            light = np.where(r < 13, 156 + 48 * np.sin(theta) + 22 * np.cos(5 * r + theta), light)
            light += 35 * ((r > 13) & (r < 14))
    light = light * rng.uniform(0.91, 1.06) + rng.normal(0, 5, x.shape)
    color = np.clip(light[..., None] * np.array([1.03, 1, 0.97]), 0, 255)
    matte = mask.astype(np.float32)
    shadow = cv2.GaussianBlur(np.roll(matte, (5, 4), (0, 1)), (13, 13), 3)
    transmission = (1 - matte) * (1 - 0.68 * shadow)
    pixels = cv2.blur((color * matte[..., None]).astype(np.uint8), (blur, 1))
    alpha = cv2.blur(np.uint8(transmission * 255), (blur, 1))
    return _Sprite(
        pixels, cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGR), cv2.boundingRect(np.uint8(mask))
    )


def crops(seed: int, n: int) -> tuple[list[np.ndarray], list[str]]:
    """Generate n independent close-ups per class, without consulting any video."""
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for label in LABELS:
        for _ in range(n):
            part = _hardware(label, rng, int(rng.choice([1, 3, 5])))
            frame = np.full(part.pixels.shape, rng.integers(23, 78), np.uint8)
            part.paint(frame, _RADIUS, _RADIUS)
            x, y, w, h = part.box
            pad = int(rng.integers(-1, 4))
            images.append(frame[y - pad : y + h + pad, x - pad : x + w + pad].copy())
            labels.append(label)
    return images, labels


def _belt(rng: Generator) -> np.ndarray:
    """Directional rubber weave, broad lamp falloff and moving grain."""
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    value = 43 + 3 * np.cos(x * 1.57) + 2 * np.cos(y * 3.14 + x * 0.5)
    value += 7 * np.sin(y * 0.014) + rng.normal(0, 4, x.shape)
    rubber = np.uint8(value[..., None] * [1.12, 1, 0.88])
    return np.hstack([rubber, rubber])


def _rails(frame: np.ndarray) -> None:
    for y, sign in ((0, 1), (HEIGHT - 1, -1)):
        for edge, shade in [(34, 14), (28, 68), (26, 34), (23, 58), (21, 44), (4, 74), (3, 23)]:
            cv2.rectangle(
                frame, (0, y), (WIDTH, y + sign * edge), (shade + 10, shade + 3, shade), -1
            )
        for x in range(26, WIDTH, 94):
            center = (x, y + sign * 13)
            for r, shade in [(6, 20), (5, 97), (4, 62), (2, 24)]:
                cv2.circle(frame, center, r, (shade + 8, shade + 2, shade), -1, cv2.LINE_AA)
        for x in (68, 350, 726):
            for i in range(3):
                dx = x + i * 9
                cv2.polylines(
                    frame,
                    [np.array([[dx, y + 8 * sign], [dx + 4, y + 13 * sign], [dx, y + 18 * sign]])],
                    False,
                    (30, 95, 136),
                    2,
                    cv2.LINE_AA,
                )


def _guard(frame: np.ndarray, left: int, width: int, bottom: bool = False) -> None:
    """A fixed inspection head briefly blocks the optical path in one lane."""
    y = HEIGHT - 1 if bottom else 0
    sign = -1 if bottom else 1
    right = left + width - 1
    for inset, height, color in [
        (0, 129, (19, 16, 15)),
        (3, 124, (62, 54, 50)),
        (8, 110, (39, 33, 30)),
    ]:
        cv2.rectangle(frame, (left + inset, y), (right - inset, y + sign * height), color, -1)
    for dy in range(16, 108, 10):
        cv2.line(frame, (left + 14, y + sign * dy), (right - 14, y + sign * dy), (19, 15, 13), 4)
    cv2.line(frame, (left + 17, y + sign * 117), (right - 17, y + sign * 117), (43, 117, 182), 3)


def scene(seed: int, challenging: bool = False) -> Iterator[tuple[np.ndarray, list[Truth]]]:
    """Yield BGR frames and separate unclipped boxes, including during occlusion."""
    rng = np.random.default_rng(seed)
    belt = _belt(rng)
    parts = []
    for center in (82, 176, 271, 365):
        speed = rng.uniform(6.5, 9.2)
        origin = rng.integers(650, 835)
        while origin > -(speed * FRAMES + _RADIUS):
            label = str(rng.choice(LABELS))
            blur = int(rng.choice([3, 5, 7]) if challenging else rng.choice([1, 1, 3]))
            part = _hardware(label, rng, blur)
            parts.append((label, part, speed, origin, center + rng.integers(-9, 10)))
            origin -= rng.integers(174, 298)
    noise = rng.normal(0, 7 if challenging else 2, (HEIGHT, WIDTH * 2)).astype(np.int16)
    noise = np.repeat(noise[..., None], 3, axis=2)
    for index in range(FRAMES):
        offset = (-index * 8) % WIDTH
        frame = belt[:, offset : offset + WIDTH].copy()
        truth = []
        for uid, (label, part, speed, start, row) in enumerate(parts, 1):
            cx, cy = round(start + index * speed), int(row)
            if not -_RADIUS < cx < WIDTH + _RADIUS:
                continue
            part.paint(frame, cx, cy)
            x, y, w, h = part.box
            left, top = cx - _RADIUS + x, cy - _RADIUS + y
            if left + w > 0 and left < WIDTH:
                truth.append(Truth(uid, label, (left, top, w, h)))
        _rails(frame)
        if challenging:
            _guard(frame, 238, 76)
            _guard(frame, 410, 60, bottom=True)
        gain = 1 + (0.13 if challenging else 0.04) * np.sin(index * 0.065)
        start = index * 37 % WIDTH
        frame = cv2.addWeighted(frame, gain, noise[:, start : start + WIDTH], 1, 0, dtype=cv2.CV_8U)
        yield frame, truth
