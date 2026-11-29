#!/usr/bin/env python3
"""Run V.E.R.I.T.A.S. video scoring against a labeled CSV manifest.

CSV columns: path,label; labels may be real/fake or 0/1. Scores are interpreted
as fake probabilities, matching the API's documented output semantics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import mimetypes
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def parse_label(value: str) -> int:
    value = value.strip().lower()
    if value in {"1", "fake", "manipulated", "synthetic"}:
        return 1
    if value in {"0", "real", "authentic", "pristine"}:
        return 0
    raise ValueError(f"Unsupported label {value!r}; use 0/1 or real/fake")


def upload_video(url: str, file_path: Path, timeout: int) -> dict:
    boundary = "----veritas-" + uuid.uuid4().hex
    mime = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode()
    body = header + file_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def auc(labels: list[int], scores: list[float]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    # Mann–Whitney statistic; average ranks handle tied scores.
    ordered = sorted(enumerate(scores), key=lambda item: item[1])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][1] == ordered[i][1]:
            j += 1
        average_rank = ((i + 1) + j) / 2
        for k in range(i, j):
            ranks[ordered[k][0]] = average_rank
        i = j
    positive_rank_sum = sum(r for r, label in zip(ranks, labels) if label == 1)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def metric_report(labels: list[int], scores: list[float], threshold: float) -> dict:
    predictions = [int(score >= threshold) for score in scores]
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(labels),
        "threshold": threshold,
        "accuracy": (tp + tn) / len(labels),
        "precision_fake": precision,
        "recall_fake": recall,
        "f1_fake": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "roc_auc": auc(labels, scores),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="CSV with path,label columns")
    parser.add_argument("--api", default="http://127.0.0.1:8000/analyze/video/quick")
    parser.add_argument("--score-key", default="final_score", help="API JSON key containing fake probability")
    parser.add_argument("--threshold", type=float, default=0.5, help="Predeclared fake-score decision threshold")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--output", type=Path, default=Path("evaluation/results"))
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    manifest_path = args.manifest.resolve()
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"path", "label"}.issubset(reader.fieldnames):
            parser.error("Manifest must contain path,label columns")
        for line, row in enumerate(reader, 2):
            video_path = Path(row["path"])
            if not video_path.is_absolute():
                video_path = manifest_path.parent / video_path
            if not video_path.is_file():
                raise FileNotFoundError(f"Manifest line {line}: {video_path}")
            label = parse_label(row["label"])
            started = time.perf_counter()
            try:
                payload = upload_video(args.api, video_path, args.timeout)
                score = float(payload[args.score_key])
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f"Score must be in [0,1], got {score}")
                rows.append({
                    "path": str(video_path), "label": label, "score_fake": score,
                    "prediction": int(score >= args.threshold),
                    "seconds": round(time.perf_counter() - started, 3),
                    "risk_level": payload.get("risk_level", ""),
                    "error": "",
                })
                print(f"[{len(rows)}] {video_path.name}: label={label}, fake_score={score:.3f}")
            except (urllib.error.URLError, urllib.error.HTTPError, KeyError, ValueError) as exc:
                rows.append({
                    "path": str(video_path), "label": label, "score_fake": "",
                    "prediction": "", "seconds": round(time.perf_counter() - started, 3),
                    "risk_level": "", "error": str(exc),
                })
                print(f"[ERROR] {video_path}: {exc}", file=sys.stderr)

    scored = [row for row in rows if row["error"] == ""]
    (args.output / "predictions.csv").write_text(
        "path,label,score_fake,prediction,seconds,risk_level,error\n" +
        "".join(
            csv_line(row) for row in rows
        ), encoding="utf-8"
    )
    if not scored:
        print("No videos produced valid scores; see predictions.csv", file=sys.stderr)
        return 2

    labels = [row["label"] for row in scored]
    scores = [row["score_fake"] for row in scored]
    metrics = metric_report(labels, scores, args.threshold)
    metrics.update({
        "api": args.api, "score_key": args.score_key,
        "manifest": str(manifest_path), "requested": len(rows),
        "scored": len(scored), "failed": len(rows) - len(scored),
        "class_counts": {"real": labels.count(0), "fake": labels.count(1)},
        "mean_inference_seconds": sum(row["seconds"] for row in scored) / len(scored),
        "majority_class_baseline_accuracy": max(labels.count(0), labels.count(1)) / len(labels),
        "note": "Metrics describe only this manifest/run. Scores and thresholds are not calibrated unless separately validated.",
    })
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0 if not metrics["failed"] else 1


def csv_line(row: dict) -> str:
    import io
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([row[k] for k in ("path", "label", "score_fake", "prediction", "seconds", "risk_level", "error")])
    return buffer.getvalue()


if __name__ == "__main__":
    raise SystemExit(main())
