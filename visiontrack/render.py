"""Presentation layer. Only observed track views may produce overlays."""

import cv2
import numpy as np

from .types import TrackView

CYAN = (250, 228, 46)
AMBER = (37, 181, 255)
INK = (25, 20, 9)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _tag(image: np.ndarray, title: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    width = cv2.getTextSize(title, FONT, 0.43, 1)[0][0] + 11
    x = max(0, min(image.shape[1] - width, x))
    y = max(0, min(image.shape[0] - 20, y))
    cv2.rectangle(image, (x, y), (x + width, y + 19), INK, -1)
    cv2.putText(image, title, (x + 5, y + 14), FONT, 0.43, color, 1, cv2.LINE_AA)


def _label_position(
    title: str,
    rect: tuple[int, int, int, int],
    occupied: list[tuple[int, int, int, int]],
    size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Prefer a label immediately above its box, then slide it clear of adjacent parts."""
    a, b, c, d = rect
    width = cv2.getTextSize(title, FONT, 0.43, 1)[0][0] + 11
    height, columns = size
    candidates = [
        (a, b - 22),
        (c - width, b - 22),
        (a, d + 2),
        (c - width, d + 2),
        (c + 3, b),
        (a - width - 3, b),
        (c + 3, d - 20),
        (a - width - 3, d - 20),
    ]
    best = None
    for x, y in candidates:
        x = max(0, min(columns - width, x))
        y = max(0, min(height - 20, y))
        overlap = sum(
            max(0, min(x + width, r) - max(x, lft)) * max(0, min(y + 20, bot) - max(y, top))
            for lft, top, r, bot in occupied
        )
        if best is None or overlap < best[0]:
            best = (overlap, (x, y, x + width, y + 20))
        if not overlap:
            break
    return best[1]


def annotate(
    frame: np.ndarray,
    views: list[TrackView],
    line_x: int,
    direction: str,
    show_labels: bool = True,
    show_boxes: bool = True,
) -> np.ndarray:
    image = frame.copy()
    height = image.shape[0]
    cv2.line(image, (line_x, 0), (line_x, height), AMBER, 2, cv2.LINE_AA)
    boxes = [(x - 4, y - 4, x + w + 3, y + h + 3) for x, y, w, h in (v.box for v in views)]
    occupied = [*boxes, (line_x - 37, 3, line_x + 37, 23)]
    for track, rect in zip(views, boxes, strict=True):
        a, b, c, d = rect
        if show_boxes:
            cv2.rectangle(image, (a, b), (c, d), (166, 142, 25), 1)
            for left, dx in [(a, 1), (c, -1)]:
                for top, dy in [(b, 1), (d, -1)]:
                    cv2.line(image, (left, top), (left + dx * 9, top), CYAN, 2)
                    cv2.line(image, (left, top), (left, top + dy * 9), CYAN, 2)
        if show_labels:
            title = f"#{track.id:02} {track.label}"
            position = _label_position(title, rect, occupied, frame.shape[:2])
            occupied.append(position)
            _tag(image, title, position[0], position[1], CYAN)
    _tag(image, "COUNT >" if direction == "right" else "< COUNT", line_x - 37, 3, AMBER)
    return image
