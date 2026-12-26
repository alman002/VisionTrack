"""Train, select on validation, then score independent crops and encoded test videos."""

import argparse
import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from .media import Encoder, read_video
from .metrics import TOLERANCE_S, AssociationAudit, crossings, match_counts, scores
from .pipeline import Config
from .synthetic import FPS, FRAMES, HEIGHT, WIDTH, crops, scene
from .tracking import Tracker
from .types import LABELS, Event, Truth
from .vision import detect, predict, save_model, train

CROP_SEED = 303
TEST_PER_CLASS = 120
SCENARIOS = {"clean": list(range(9001, 9006)), "challenge": list(range(9006, 9011))}
MODES = ("baseline", "predictive")


def classify_test(model: Pipeline, n: int = TEST_PER_CLASS) -> dict:
    images, expected = crops(CROP_SEED, n)
    output = predict(model, images)
    p, r, f, _ = precision_recall_fscore_support(expected, output, average="macro", zero_division=0)
    return {
        "seed": CROP_SEED,
        "per_class": n,
        "labels": list(LABELS),
        "accuracy": float(accuracy_score(expected, output)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f),
        "confusion_matrix": confusion_matrix(expected, output, labels=LABELS).tolist(),
    }


def source(seed: int, challenging: bool) -> tuple[bytes, list[list[Truth]]]:
    """Keep ground truth apart from the encoded H.264 stream."""
    truth = []
    with Encoder(FPS) as writer:
        for pixels, objects in scene(seed, challenging):
            writer.write(pixels)
            truth.append(objects)
    return writer.buffer.getvalue(), truth


def evaluate_clip(
    model: Pipeline, seed: int, challenging: bool, output: Path | None = None
) -> dict:
    data, truth = source(seed, challenging)
    config = Config(seed=seed, challenging=challenging)
    line = round(config.line * WIDTH)
    reference = crossings(truth, line, FPS, config.direction)
    trackers = {
        k: Tracker(line, FPS, config.direction, config.gate, baseline=k == "baseline")
        for k in MODES
    }
    audits = {k: AssociationAudit() for k in MODES}
    predictions: dict[str, list[Event]] = {k: [] for k in MODES}
    seconds = dict.fromkeys(MODES, 0.0)
    frame_count = 0
    with read_video(data, "test.mp4") as (_, frames):
        for index, pixels in enumerate(frames):
            frame_count += 1
            start = perf_counter()
            found = detect(pixels, model, config.threshold, config.min_area)
            common = perf_counter() - start
            for k in MODES:
                start = perf_counter()
                views, events = trackers[k].update(index, found)
                seconds[k] += common + perf_counter() - start
                predictions[k].extend(events)
                audits[k].update(views, truth[index])
    if frame_count != FRAMES:
        raise RuntimeError("Encoded frame count changed")
    if output:
        output.mkdir(parents=True, exist_ok=True)
        (output / f"{seed}.mp4").write_bytes(data)
        (output / f"{seed}.truth.json").write_text(
            json.dumps(
                {
                    "parts": [[asdict(t) for t in parts] for parts in truth],
                    "events": [asdict(e) for e in reference],
                }
            )
        )
        (output / f"{seed}.predictions.json").write_text(
            json.dumps(
                {k: [asdict(e) for e in events] for k, events in predictions.items()}, indent=2
            )
        )
    report = {"seed": seed, "reference": len(reference)}
    for k in MODES:
        tp, fp, fn = match_counts(predictions[k], reference)
        report[k] = {
            "predicted": len(predictions[k]),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "id_switches": audits[k].switches,
            "matched_boxes": audits[k].matched,
            "seconds": seconds[k],
        }
    return report


def summarize(clips: list[dict], mode: str) -> dict:
    rows = [clip[mode] for clip in clips]
    totals = {key: sum(r[key] for r in rows) for key in rows[0]}
    frames = len(rows) * FRAMES
    return {
        **totals,
        **scores(totals["tp"], totals["fp"], totals["fn"]),
        "mae": sum(abs(c["reference"] - c[mode]["predicted"]) for c in clips) / len(rows),
        "processing_fps": frames / totals["seconds"],
        "latency_ms": totals["seconds"] * 1000 / frames,
    }


def hardware() -> dict:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        probe = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        cpu = probe.stdout.strip() or cpu
    return {
        "cpu": cpu,
        "arch": platform.machine(),
        "os": platform.system(),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
    }


def run(smoke: bool = False, output: Path | None = None) -> dict:
    start = perf_counter()
    model, training = train()
    training["seconds"] = perf_counter() - start
    if output:
        save_model(model, output / "classifier.joblib")
    report = {
        "hardware": hardware(),
        "training": training,
        "classification": classify_test(model, 10 if smoke else TEST_PER_CLASS),
        "video": {
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "frames_per_clip": FRAMES,
            "codec": "H.264",
            "line": Config().line,
            "tolerance_s": TOLERANCE_S,
        },
        "scenarios": {},
    }
    for name, seeds in SCENARIOS.items():
        clips = [
            evaluate_clip(model, seed, name == "challenge", output)
            for seed in (seeds[:1] if smoke else seeds)
        ]
        report["scenarios"][name] = {
            "clips": clips,
            **{k: summarize(clips, k) for k in MODES},
        }
    report["wall_seconds"] = perf_counter() - start
    return report


def table(report: dict) -> str:
    lines = [
        "| Scene | Tracker | TP / FP / FN | P | R | F1 | MAE | ID changes | FPS | ms/frame |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, scenario in report["scenarios"].items():
        for mode in MODES:
            r = scenario[mode]
            lines.append(
                f"| {name} | {mode} | {r['tp']} / {r['fp']} / {r['fn']} | "
                f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
                f"{r['mae']:.2f} | {r['id_switches']} | {r['processing_fps']:.1f} | "
                f"{r['latency_ms']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="One clip per scenario, smaller crop set"
    )
    parser.add_argument("--out", type=Path, help="Directory for summaries")
    args = parser.parse_args()
    destination = args.out or Path("artifacts/smoke" if args.smoke else "reports")
    destination.mkdir(parents=True, exist_ok=True)
    report = run(args.smoke, Path("artifacts/smoke" if args.smoke else "artifacts/benchmark"))
    (destination / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (destination / "comparison.md").write_text(table(report))
    print(table(report))
    if args.smoke and (
        report["scenarios"]["clean"]["predictive"]["f1"] < 0.75
        or report["classification"]["macro_f1"] < 0.8
    ):
        raise SystemExit("Clean synthetic smoke score below minimum")


if __name__ == "__main__":
    main()
