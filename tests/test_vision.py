"""Test rendering, learning and pixel-only detection independently of the tracker."""

from pathlib import Path

import numpy as np
import pytest

from visiontrack.metrics import iou
from visiontrack.synthetic import HEIGHT, WIDTH, crops, scene
from visiontrack.types import LABELS
from visiontrack.vision import (
    TRAIN_SEED,
    VALIDATION_SEED,
    detect,
    features,
    load_model,
    predict,
    save_model,
    train,
)


@pytest.fixture(scope="module")
def fitted():
    return train()


def test_crop_split_and_reproducibility():
    train_images, labels = crops(TRAIN_SEED, 4)
    val_images, _ = crops(VALIDATION_SEED, 4)
    test_images, _ = crops(303, 4)
    sets = [{a.tobytes() for a in group} for group in (train_images, val_images, test_images)]
    assert len(set.union(*sets)) == 36
    assert all(labels.count(label) == 4 for label in LABELS)
    assert np.array_equal(train_images[0], crops(TRAIN_SEED, 4)[0][0])


def test_validation_selection_and_round_trip(fitted, tmp_path: Path):
    model, report = fitted
    scores = {k: v["macro_f1"] for k, v in report["validation"].items()}
    assert len(scores) == 3
    assert scores[report["selected"]] == max(scores.values())
    images, labels = crops(714, 12)
    predictions = predict(model, images)
    assert np.mean(np.equal(predictions, labels)) >= 0.9
    archive = tmp_path / "hardware.joblib"
    save_model(model, archive)
    assert predict(load_model(archive), images) == predictions


def test_empty_and_uninformative_frames(fitted):
    model, _ = fitted
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    assert detect(blank, model) == []
    assert detect(blank[:0], model) == []
    assert predict(model, []) == []
    assert np.isfinite(features(blank)).all()


@pytest.mark.parametrize("challenging", [False, True])
def test_deterministic_video(challenging):
    frame, truth = next(scene(808, challenging))
    repeat, labels = next(scene(808, challenging))
    assert frame.shape == (HEIGHT, WIDTH, 3)
    assert frame.dtype == np.uint8
    assert truth == labels
    assert np.array_equal(frame, repeat)


def test_clean_components_are_found_and_classified(fitted):
    model, _ = fitted
    frame, truth = next(scene(812))
    before = frame.copy()
    detections = detect(frame, model)
    assert np.array_equal(before, frame)
    visible = [t for t in truth if t.box[0] > 0 and t.box[0] + t.box[2] < WIDTH]
    hits = sum(
        any(iou(d.box, t.box) > 0.7 and d.label == t.label for d in detections) for t in visible
    )
    assert hits / len(visible) >= 0.9
    assert not detect(frame, model, threshold=255)
    assert not detect(frame, model, min_area=HEIGHT * WIDTH)


def test_excessive_components_are_rejected(fitted):
    block = np.zeros((32, 32, 3), np.uint8)
    block[5:25, 5:25] = 255
    with pytest.raises(ValueError, match="components"):
        detect(np.tile(block, (12, 12, 1)), fitted[0])


def test_horizontal_boundary_slivers_do_not_bias_tracks(fitted):
    pixels = np.zeros((95, 200, 3), np.uint8)
    pixels[20:75, :25] = 220
    pixels[20:75, -25:] = 220
    assert not detect(pixels, fitted[0])
    pixels[20:75, 72:127] = 220
    assert len(detect(pixels, fitted[0])) == 1
