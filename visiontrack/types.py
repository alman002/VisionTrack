"""Image coordinates are in pixels, boxes are (left, top, width, height)."""

from dataclasses import dataclass

type Box = tuple[int, int, int, int]
LABELS = ("Bolt", "Washer", "Hex nut")


@dataclass(frozen=True, slots=True)
class Detection:
    box: Box
    label: str


@dataclass(frozen=True, slots=True)
class Truth:
    id: int
    label: str
    box: Box


@dataclass(frozen=True, slots=True)
class TrackView:
    id: int
    box: Box
    label: str
    confirmed: bool


@dataclass(frozen=True, slots=True)
class Event:
    frame: int
    time_s: float
    track_id: int
    label: str
    direction: str
