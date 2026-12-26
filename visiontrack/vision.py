"""Brightness segmentation and supervised classification from BGR pixel crops."""

from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from visiontrack.media import VideoError
from visiontrack.types import Detection

TRAIN_SEED, VALIDATION_SEED = 101, 202
TRAIN_PER_CLASS, VALIDATION_PER_CLASS = 180, 60
MAX_DETECTIONS = 128


def features(crop: np.ndarray) -> np.ndarray:
    """Combine edge orientations with dimensionless shape and hole descriptors."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    hog = cv2.HOGDescriptor((16, 16), (16, 16), (8, 8), (8, 8), 9)
    edges = hog.compute(small).ravel()
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    shape = np.zeros(7)
    if contours:
        index = max(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]))
        contour = contours[index]
        area = max(cv2.contourArea(contour), 1)
        hull = cv2.contourArea(cv2.convexHull(contour))
        perimeter = cv2.arcLength(contour, True)
        a, b = cv2.minAreaRect(contour)[1]
        holes = [cv2.contourArea(c) for i, c in enumerate(contours) if hierarchy[0, i, 3] == index]
        shape[:] = [
            min(a, b) / max(1, a, b),
            area / max(1, hull),
            area / max(1, a * b),
            4 * np.pi * area / max(1, perimeter**2),
            max(holes, default=0) / area,
            cv2.countNonZero(mask) / mask.size,
            len(cv2.approxPolyDP(contour, 0.02 * perimeter, True)),
        ]
    return np.concatenate([shape, edges])


def train() -> tuple[Pipeline, dict]:
    """Fit three estimators once, select on validation only. Ties favor simpler models."""
    from visiontrack.synthetic import crops

    training, targets = crops(TRAIN_SEED, TRAIN_PER_CLASS)
    validation, labels = crops(VALIDATION_SEED, VALIDATION_PER_CLASS)
    x_train = np.stack([features(c) for c in training])
    x_valid = np.stack([features(c) for c in validation])
    estimators = {
        "Logistic regression": LogisticRegression(max_iter=500),
        "SVM (RBF)": SVC(C=3),
        "Random forest": RandomForestClassifier(n_estimators=64, random_state=TRAIN_SEED),
    }
    metrics = {}
    models = {}
    for name, estimator in estimators.items():
        model = make_pipeline(StandardScaler(), estimator).fit(x_train, targets)
        pred = model.predict(x_valid)
        models[name] = model
        metrics[name] = {
            "accuracy": float(accuracy_score(labels, pred)),
            "macro_f1": float(f1_score(labels, pred, average="macro")),
        }
    selected = max(metrics, key=lambda name: metrics[name]["macro_f1"])
    return models[selected], {
        "train_seed": TRAIN_SEED,
        "validation_seed": VALIDATION_SEED,
        "train_per_class": TRAIN_PER_CLASS,
        "validation_per_class": VALIDATION_PER_CLASS,
        "selected": selected,
        "validation": metrics,
    }


def save_model(model: Pipeline, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)


def load_model(path: Path | str) -> Pipeline:
    """Only open a trusted, locally trained artifact. Joblib can execute code."""
    return joblib.load(path)


def predict(model: Pipeline, crops: list[np.ndarray]) -> list[str]:
    if not crops:
        return []
    return model.predict(np.stack([features(c) for c in crops])).tolist()


def detect(
    frame: np.ndarray, model: Pipeline, threshold: int = 140, min_area: int = 180
) -> list[Detection]:
    """Find bright connected parts and classify them in one batch per frame."""
    if frame.size == 0:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1)
    _, mask = cv2.threshold(smooth, threshold, 255, cv2.THRESH_BINARY)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = sorted(cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_area)
    if len(boxes) > MAX_DETECTIONS:
        raise VideoError(
            f"More than {MAX_DETECTIONS} components in one frame. Raise the minimum area "
            "or adjust the brightness threshold."
        )
    # A sliver entering or leaving the belt can lose its hole and bias track votes.
    # Wait for both horizontal edges of a component to be visible.
    boxes = [box for box in boxes if box[0] > 0 and box[0] + box[2] < frame.shape[1]]
    crops = [frame[y : y + h, x : x + w] for x, y, w, h in boxes]
    return [Detection(box, label) for box, label in zip(boxes, predict(model, crops), strict=True)]
