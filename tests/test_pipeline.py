"""Run the real codec, classifier and tracker together without external footage."""

import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from visiontrack.evaluate import CROP_SEED, SCENARIOS, evaluate_clip, summarize
from visiontrack.media import MAX_BYTES, Encoder, VideoError, read_video
from visiontrack.metrics import AssociationAudit, crossings, match_counts, scores
from visiontrack.pipeline import Config, load_classifier, process
from visiontrack.types import Event, TrackView, Truth
from visiontrack.vision import TRAIN_SEED, VALIDATION_SEED


@pytest.fixture(scope="module")
def model():
    return load_classifier()


def video(length=3, width=128, height=96, fps=24):
    blank = np.zeros((height, width, 3), np.uint8)
    with Encoder(fps) as encoder:
        for _ in range(length):
            encoder.write(blank)
    return encoder.buffer.getvalue()


@pytest.mark.parametrize(
    "data,filename",
    [
        (b"", "blank.mp4"),
        (b"0000ftyp" + bytes(500), "bad.mp4"),
        (b"RIFF0000AVI garbage", "broken.avi"),
        (b"0000ftyp", "video.txt"),
        (b"unrecognized", "unknown.mp4"),
        (bytes(MAX_BYTES + 1), "large.mp4"),
    ],
    ids=["empty", "corrupt-mp4", "corrupt-avi", "wrong-suffix", "wrong-header", "too-large"],
)
def test_reject_invalid_media(data, filename):
    with pytest.raises(VideoError), read_video(data, filename) as (_, frames):
        list(frames)


@pytest.mark.parametrize(
    "options",
    [{"width": 1922}, {"height": 1082}, {"length": 361, "fps": 30}, {"length": 16, "fps": 1}],
)
def test_media_limits(options):
    with pytest.raises(VideoError), read_video(video(**options), "limit.mp4") as (_, frames):
        list(frames)


def test_decoded_limits_independent_of_headers(monkeypatch):
    from visiontrack import media

    monkeypatch.setattr(media, "MAX_FRAMES", 2)
    with av.open(io.BytesIO(video())) as container, pytest.raises(VideoError, match="frames"):
        list(media._decode(container, container.streams.video[0], 24))


def test_local_avi_and_exports(model, tmp_path):
    path = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (160, 120))
    assert writer.isOpened()
    for x in range(30, 130, 8):
        frame = np.zeros((120, 160, 3), np.uint8)
        cv2.circle(frame, (x, 60), 20, (230, 230, 230), -1)
        cv2.circle(frame, (x, 60), 10, (0, 0, 0), -1)
        writer.write(frame)
    writer.release()
    progress = []
    result = process(model, Config(), path.read_bytes(), path.name, progress.append)
    assert result.reference_count is result.event_f1 is None
    assert progress == sorted(progress) and progress[-1] == 1.0
    assert result.unique == 1 and len(result.events) == 1
    rows = list(csv.DictReader(io.StringIO(result.csv().decode())))
    assert rows[0]["label"] == result.events[0].label
    assert float(rows[0]["time_s"]) == pytest.approx(result.events[0].time_s, abs=1e-6)
    assert json.loads(result.json())["events"][0]["direction"] == "right"
    with read_video(result.video, "export.mp4") as (fps, frames):
        assert fps == 20 and len(list(frames)) == len(result.originals)
    assert list(tmp_path.iterdir()) == [path]


def test_empty_content(model):
    result = process(model, Config(), video(), "empty.MP4")
    assert result.unique == 0 and not result.events and result.detections == [0, 0, 0]
    assert result.csv().decode().splitlines() == ["frame,time_s,track_id,label,direction"]


def test_disjoint_seeds():
    seeds = [TRAIN_SEED, VALIDATION_SEED, CROP_SEED, Config().seed, *sum(SCENARIOS.values(), [])]
    assert len(seeds) == len(set(seeds))


def test_event_matching_and_interpolation():
    ref = crossings([[Truth(7, "Bolt", (x, 0, 10, 5))] for x in (1, 9)], 10, 10, "right")
    assert ref[0].time_s == 0.05

    def event(t, label="Bolt", direction="right"):
        return Event(0, t, 1, label, direction)

    assert match_counts([event(0.25), event(0.04)], ref) == (1, 1, 0)
    assert match_counts(
        [event(0.251), event(0.05, "Washer"), event(0.05, direction="left")], ref
    ) == (0, 3, 1)
    assert match_counts([event(0.25), event(0.40)], ref + [event(0.3)]) == (2, 0, 0)
    assert scores(1, 1, 0)["f1"] == pytest.approx(2 / 3)


def test_id_audit_reacquisition():
    audit = AssociationAudit()
    truth = Truth(20, "Bolt", (10, 10, 20, 20))
    for track in [1, 1, None, 2, 2]:
        audit.update([TrackView(track, truth.box, "Bolt", True)] if track else [], [truth])
    assert audit.switches == 1 and audit.matched == 4


def test_reproducible_end_to_end(model, tmp_path: Path):
    first = evaluate_clip(model, 730, True, tmp_path)
    second = evaluate_clip(model, 730, True)
    assert (
        len(json.loads((tmp_path / "730.truth.json").read_text())["events"]) == first["reference"]
    )
    assert first["reference"] > 0
    for mode in ("baseline", "predictive"):
        assert summarize([first], mode)["processing_fps"] > 0
        first[mode].pop("seconds")
        second[mode].pop("seconds")
    assert first == second


def test_reject_resolution_change_even_when_stream_metadata_updates():
    from visiontrack.media import _decode

    stream = SimpleNamespace(width=128, height=96, frames=2)

    def decode(stream):
        yield av.VideoFrame(128, 96, "bgr24")
        stream.width = 160
        yield av.VideoFrame(160, 96, "bgr24")

    with pytest.raises(VideoError, match="constant"):
        list(_decode(SimpleNamespace(decode=decode), stream, 24))


def test_clutter_reports_actionable_error(model):
    block = np.zeros((32, 32, 3), np.uint8)
    block[6:26, 6:26] = 255
    with Encoder(24) as encoder:
        encoder.write(np.tile(block, (12, 12, 1)))
    with pytest.raises(VideoError, match="components"):
        process(model, Config(), encoder.buffer.getvalue(), "clutter.mp4")
