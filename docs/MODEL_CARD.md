# VisionTrack model card

## Intended use

VisionTrack is a CPU demonstration of detecting, classifying and counting bolts, washers and hex nuts in short clips of a fixed, top-down conveyor. The detector expects separated, bright parts on a dark belt. Review counts and ambiguous crossings in the annotated video. Factory accuracy, safety decisions and automatic quality acceptance are outside the evaluated use.

## Model and data

The supervised model labels each detected crop with one of three classes. It uses seven shape descriptors and 36 histogram-of-oriented-gradients values. A scikit-learn pipeline fits its standardizer on the training set and compares logistic regression, an RBF SVM and a 64-tree random forest. Validation macro F1 selects the winner. Detection, track association and crossing counts use separate algorithms.

| Split | Seed | Images | Role |
|---|---:|---:|---|
| Training | 101 | 540 | Fit preprocessing and classifiers |
| Validation | 202 | 180 | Select the classifier |
| Test | 303 | 360 | Evaluate the selected classifier once |

All splits are balanced and come from the procedural renderer in [synthetic.py](../visiontrack/synthetic.py). The splits use independent random seeds and share the same shape generator. The video benchmark uses ten additional seeds and generator reference labels. It decodes H.264 frames before inference and keeps the reference boxes and IDs separate from model inputs. The training pipeline uses synthetic data only. Local uploads are processed in memory and never used to train the model.

## Measured results

The random forest achieved 1.000 validation macro F1 and classified all 360 test crops correctly. Accuracy, macro precision, macro recall and macro F1 on those crops were each 1.000.

| Held-out videos | Tracker | True positives | False positives | False negatives | Event F1 | ID switches |
|---|---|---:|---:|---:|---:|---:|
| Clean | Predictive | 108 | 0 | 2 | 0.991 | 0 |
| Challenging | Greedy centroid | 85 | 0 | 28 | 0.859 | 51 |
| Challenging | Predictive | 112 | 1 | 1 | 0.991 | 0 |

Each evaluation event must match class, direction and time within ±0.20 seconds. On challenging clips, the predictive tracker averaged 2.16 ms/frame on an Apple M4 for detection, classification, association and counting. This timing excludes video decoding, encoding, rendering and evaluation. Full splits, per-clip results and environment details are in the [benchmark report](../reports/metrics.json).

## Failure modes and validation

- A part can begin in the crossing band or end the clip before its track clears the band. Both cases caused misses in held-out clips.
- Partial occlusion can change the apparent class. One washer was counted as a bolt, producing a false positive and false negative while leaving the total count unchanged.
- Touching parts may become one contour, dim parts can disappear, and long gaps can split a track. Unfamiliar parts still receive one of the known labels.
- Collect and label independent footage across camera positions, shifts, lighting and part batches before applying the system on a real belt. Keep clips from the same recording together when splitting data. Measure detection, class-specific event errors and identity switches under the expected operating conditions.

Reproduce the run with `uv run --locked python -m visiontrack.evaluate` from the repository root. See the [architecture guide](ARCHITECTURE.md) for the pipeline and extension points.
