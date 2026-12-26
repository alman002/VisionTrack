"""Bounded, local, memory-only video I/O. Audio and other streams are ignored."""

from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import av
import cv2
import numpy as np

MAX_BYTES = 32 * 1024 * 1024
MAX_FRAMES = 360
MAX_DURATION = 15
MAX_WIDTH = 1920
MAX_HEIGHT = 1080
MAX_OUTPUT_WIDTH = 800
CODECS = {"h264", "mpeg4", "mjpeg", "hevc", "vp8", "vp9", "av1", "rawvideo"}


class VideoError(ValueError):
    """Safe, displayable input error."""


def _size(width: int, height: int) -> None:
    if not (64 <= width <= MAX_WIDTH and 64 <= height <= MAX_HEIGHT):
        raise VideoError("Video resolution must be between 64 × 64 and 1920 × 1080.")


def _decode(
    container: av.container.InputContainer, stream: av.video.stream.VideoStream, fps: float
) -> Iterator[np.ndarray]:
    # PyAV can update stream dimensions while decoding. Keep the original size.
    size = stream.width, stream.height
    start = None
    count = 0
    for i, frame in enumerate(container.decode(stream)):
        count += 1
        if count > MAX_FRAMES:
            raise VideoError("Decoded video exceeds 360 frames.")
        if frame.is_corrupt:
            raise VideoError("A damaged frame was found.")
        _size(frame.width, frame.height)
        if (frame.width, frame.height) != size:
            raise VideoError("Frame size must stay constant.")
        if frame.time is not None:
            if start is None:
                start = frame.time - i / fps
            if abs(frame.time - start - i / fps) > 0.5 / fps + 0.002:
                raise VideoError("Use a constant frame rate video.")
        if count / fps > MAX_DURATION + 0.001:
            raise VideoError("Decoded video exceeds 15 seconds.")
        pixels = frame.to_ndarray(format="bgr24")
        scale = min(1, MAX_OUTPUT_WIDTH / frame.width, 720 / frame.height)
        w, h = (max(2, int(d * scale) // 2 * 2) for d in (frame.width, frame.height))
        if (w, h) != (frame.width, frame.height):
            pixels = cv2.resize(pixels, (w, h), interpolation=cv2.INTER_AREA)
        yield pixels
    if not count or (stream.frames and count < stream.frames):
        raise VideoError("No complete video could be decoded.")


@contextmanager
def read_video(data: bytes, filename: str) -> Iterator[tuple[float, Iterator[np.ndarray]]]:
    """Allow only local MP4/AVI buffers, verify metadata and enforce limits again on decode."""
    if not data or len(data) > MAX_BYTES:
        raise VideoError("Choose a nonempty file up to 32 MiB.")
    ext = Path(filename).suffix.lower()
    if ext == ".mp4" and data[4:8] == b"ftyp":
        fmt = "mov"
    elif ext == ".avi" and data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        fmt = "avi"
    else:
        raise VideoError("Expected MP4 or AVI content matching its file extension.")
    try:
        with av.open(BytesIO(data), format=fmt, options={"protocol_whitelist": "pipe"}) as video:
            if not video.streams.video:
                raise VideoError("No video stream found.")
            stream = video.streams.video[0]
            _size(stream.width, stream.height)
            if stream.codec_context.name not in CODECS:
                raise VideoError("Unsupported codec. Try H.264 MP4 or MJPEG AVI.")
            stream.thread_count = 2
            fps = float(stream.average_rate or stream.guessed_rate or 0)
            if not 1 <= fps <= 120:
                raise VideoError("Expected a frame rate between 1 and 120 FPS.")
            if stream.frames > MAX_FRAMES:
                raise VideoError("Use a clip with 360 frames or fewer.")
            if (video.duration or 0) / av.time_base > MAX_DURATION + 0.001:
                raise VideoError("Use a clip up to 15 seconds long.")
            yield fps, _decode(video, stream, fps)
    except VideoError:
        raise
    except (av.FFmpegError, OverflowError, ValueError, ZeroDivisionError, OSError) as exc:
        raise VideoError("Cannot decode this file. Try an intact H.264 MP4 or MJPEG AVI.") from exc


class Encoder:
    """Browser-compatible AVC in MP4. The caller owns the context and its in-memory buffer."""

    def __init__(self, fps: float):
        self.buffer = BytesIO()
        self.container = av.open(self.buffer, mode="w", format="mp4")
        self.stream = self.container.add_stream(
            "libx264", rate=Fraction(fps).limit_denominator(1001)
        )
        self.stream.pix_fmt = "yuv420p"
        self.stream.thread_count = 2
        self.stream.options = {"preset": "veryfast", "crf": "20", "tune": "zerolatency"}
        self.started = False

    def __enter__(self) -> "Encoder":
        return self

    def write(self, frame: np.ndarray) -> None:
        if not self.started:
            self.stream.height, self.stream.width = frame.shape[:2]
            self.started = True
        self.container.mux(self.stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")))

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if self.started and not exc_type:
                self.container.mux(self.stream.encode(None))
        finally:
            self.container.close()
