# Video evaluation protocol

This directory contains a reproducible runner for evaluating the existing V.E.R.I.T.A.S. video API on a labeled, held-out set. It computes metrics from actual API responses; it does not provide pre-filled or fabricated performance claims.

## Prepare data

Use a dataset you are authorized to access. FaceForensics++ is a reasonable starting point; follow its access and usage terms. Keep videos outside Git, and split by source identity/video before evaluation so related clips do not leak across splits. For a simple binary benchmark, include equal or clearly reported numbers of authentic and manipulated clips.

Create a CSV with a header and paths relative to that CSV (or absolute paths):

```csv
path,label
videos/real_001.mp4,real
videos/fake_001.mp4,fake
```

Accepted labels: `real`/`authentic`/`pristine` or `fake`/`manipulated`/`synthetic` (also 0 and 1). Record dataset version, manipulation methods, compression level, split rule, class counts, and any exclusions in your experiment notes.

## Run

Start the backend with the same model/configuration you intend to report, then run:

```bash
python evaluation/run_video_benchmark.py \
  --manifest /path/to/held-out.csv \
  --api http://127.0.0.1:8000/analyze/video/quick \
  --score-key final_score \
  --threshold 0.5 \
  --output evaluation/results/held-out-quick
```

For the simple frame-average endpoint, use `--api http://127.0.0.1:8000/analyze/video` and `--score-key average_fake_probability`. The quick endpoint reports `final_score`; verify that score semantics remain “higher means more likely fake” before comparing runs. Choose and document a decision threshold before inspecting test outcomes; 0.5 is only the default operating point, not an empirically optimal threshold.

The runner writes `predictions.csv` (one row per video) and `metrics.json`. Metrics include accuracy, fake precision/recall/F1, ROC-AUC, confusion counts, inference time, failures, and majority-class accuracy. Failed requests remain visible in predictions.csv and are excluded from score-based metrics; report their count.

## Reporting and comparisons

Report the dataset and exact split, number of videos and class balance, model/checkpoint and configuration, API endpoint/mode, threshold, all metrics, confusion matrix, failed samples, and compute environment. To compare the current system with a baseline, evaluate both on the exact same clips and report both prediction sets. A majority-class baseline is included for context; it is not a meaningful detector baseline. A useful model baseline could be the existing frame-average route versus the quick route, subject to verifying that both scores have the same direction and comparable interpretation.

For robustness, create separate labeled manifests for compression/resolution conditions, preserve the same source-video split, and run the same frozen checkpoint. If choosing a threshold or tuning weights, do so on a validation split only; keep the test split untouched. Repeat runs only when there is nondeterminism and describe that protocol. Do not describe the internal risk score as a calibrated probability without calibration analysis.

## Current evidence status

No evaluation results are bundled here. Populate the generated outputs by running this benchmark against real labeled videos; do not copy example numbers into project claims.
