"""Export a reproducible demo with source, independent labels and actual predictions."""

import json
from dataclasses import asdict
from pathlib import Path

from .evaluate import source
from .metrics import crossings
from .pipeline import Config, load_classifier, process
from .synthetic import FPS, WIDTH


def main() -> None:
    out = Path("artifacts/demo")
    out.mkdir(parents=True, exist_ok=True)
    config = Config()
    model = load_classifier()
    result = process(model, config)
    raw, truth = source(config.seed, config.challenging)
    reference = crossings(truth, round(WIDTH * config.line), FPS, config.direction)
    (out / "source.mp4").write_bytes(raw)
    (out / "truth.json").write_text(
        json.dumps(
            {
                "frames": [[asdict(t) for t in frame] for frame in truth],
                "events": [asdict(e) for e in reference],
            }
        )
    )
    (out / "annotated.mp4").write_bytes(result.video)
    (out / "events.csv").write_bytes(result.csv())
    (out / "inspection.json").write_bytes(result.json())
    (out / "preview.jpg").write_bytes(result.annotated[0])
    print(f"{len(result.events)} events, {len(reference)} references, F1 {result.event_f1:.3f}")
    print(f"{result.processing_fps:.1f} inference FPS. Saved to {out}/")


if __name__ == "__main__":
    main()
