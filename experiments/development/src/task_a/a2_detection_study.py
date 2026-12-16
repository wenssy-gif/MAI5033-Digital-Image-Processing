
"""
MAI5033 - Phase 3A.3
Face Detection Optimisation Study

Compare confidence thresholds and temporal support
using independently annotated additional frames.
"""

from pathlib import Path
import argparse
import csv
import json

import cv2

from a2_evaluation import (
    match_boxes,
    calculate_metrics,
    iou
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

ORIGINAL_RUN = (
    ROOT / "evaluation/task_a/a2"
    / "run_20261213_225725_484771"
)

STUDY = (
    ROOT / "evaluation/task_a/a2"
    / "detection_study_v1"
)

VIDEO = (
    ROOT / "outputs/task_a/a1/street_a1.mp4"
)

SPLITS = {
    "development": [
        90, 120, 180, 210,
        270, 330, 390, 420
    ],
    "audit": [
        570, 630, 660, 720,
        750, 810, 900, 1005
    ]
}

THRESHOLDS = [
    0.45, 0.50, 0.55, 0.60, 0.65
]

TEMPORAL_IOU = 0.25
TEMPORAL_RADIUS = 2
MINIMUM_SUPPORT = 2

CURRENT_METHOD = "threshold_0.45"

SELECTION = STUDY / "selected_method.json"


# ==========================================================
# 2. PREPARE ADDITIONAL SAMPLE FRAMES
# ==========================================================

def prepare_samples():

    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Cannot open A1 video.")

    targets = {}

    for split, frames in SPLITS.items():

        folder = STUDY / split / "samples"
        folder.mkdir(parents=True, exist_ok=True)

        for frame_id in frames:
            targets[frame_id] = folder

    frame_id = 0
    saved = set()

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            if frame_id in targets:

                destination = (
                    targets[frame_id]
                    / f"frame_{frame_id:06d}.png"
                )

                if not destination.exists():

                    if not cv2.imwrite(
                        str(destination), frame
                    ):
                        raise IOError(destination)

                saved.add(frame_id)

                print("Prepared:", destination.name)

            frame_id += 1

    finally:
        cap.release()

    if saved != set(targets):
        raise RuntimeError("Missing sample frames.")

    print("\nDevelopment frames:", SPLITS["development"])
    print("Audit frames:", SPLITS["audit"])
    print("Total prepared:", len(saved))


# ==========================================================
# 3. MANUAL ANNOTATION
# ==========================================================

def annotate(split):

    import a2_evaluation as evaluator

    if split == "audit" and not SELECTION.exists():
        raise RuntimeError(
            "Select the method using development "
            "frames before opening audit annotations."
        )

    folder = STUDY / split

    # Reuse the existing Qt-compatible annotation tool
    # but store annotations in a NEW directory.
    evaluator.RUN = folder
    evaluator.SAMPLES = folder / "samples"

    evaluator.ANNOTATIONS = (
        folder / "ground_truth.json"
    )

    evaluator.annotate_frames()


# ==========================================================
# 4. LOAD EXISTING DETECTIONS
# ==========================================================

def load_detections():

    detections = {}

    with (ORIGINAL_RUN / "detections.csv").open() as file:

        for row in csv.DictReader(file):

            if row["method"] != "alternative":
                continue

            frame_id = int(row["frame_id"])

            box = (
                float(row["x1"]),
                float(row["y1"]),
                float(row["x2"]),
                float(row["y2"]),
                float(row["confidence"])
            )

            detections.setdefault(
                frame_id, []
            ).append(box)

    total = sum(map(len, detections.values()))

    if total != 4072:
        raise RuntimeError(
            f"Unexpected detection count: {total}"
        )

    return detections


# ==========================================================
# 5. TEMPORAL SUPPORT FILTER
# ==========================================================

def supported_by_neighbours(
    frame_id, box, detections
):

    # Preserve higher-confidence detections.
    if box[4] >= 0.60:
        return True

    support = 0

    for offset in range(
        -TEMPORAL_RADIUS,
        TEMPORAL_RADIUS + 1
    ):

        if offset == 0:
            continue

        neighbours = detections.get(
            frame_id + offset, []
        )

        matched = any(
            iou(box, other) >= TEMPORAL_IOU
            for other in neighbours
        )

        if matched:
            support += 1

    return support >= MINIMUM_SUPPORT


# ==========================================================
# 6. BUILD EXPERIMENTAL CONFIGURATIONS
# ==========================================================

def build_methods(detections):

    methods = {}

    for threshold in THRESHOLDS:

        name = f"threshold_{threshold:.2f}"

        methods[name] = {
            frame_id: [
                box for box in boxes
                if box[4] >= threshold
            ]
            for frame_id, boxes
            in detections.items()
        }

    methods["temporal_support_0.45"] = {

        frame_id: [
            box for box in boxes
            if supported_by_neighbours(
                frame_id, box, detections
            )
        ]

        for frame_id, boxes in detections.items()
    }

    return methods


# ==========================================================
# 7. EVALUATE A SPLIT
# ==========================================================

def evaluate(split):

    folder = STUDY / split

    annotation_path = (
        folder / "ground_truth.json"
    )

    if not annotation_path.exists():
        raise FileNotFoundError(annotation_path)

    truth = json.loads(
        annotation_path.read_text()
    )

    expected = set(SPLITS[split])
    actual = set(map(int, truth.keys()))

    if actual != expected:
        raise RuntimeError(
            "Complete all required annotations first."
        )

    if sum(map(len, truth.values())) == 0:
        raise RuntimeError(
            "Zero ground-truth faces. "
            "Check the annotations."
        )

    detections = load_detections()
    methods = build_methods(detections)

    results = []
    frame_results = []

    for name, predictions in methods.items():

        total_tp = 0
        total_fp = 0
        total_fn = 0
        missed_frames = 0

        for frame_id in SPLITS[split]:

            ground_truth = truth[str(frame_id)]

            boxes = predictions.get(frame_id, [])

            tp, fp, fn = match_boxes(
                boxes, ground_truth
            )

            total_tp += tp
            total_fp += fp
            total_fn += fn

            missed_frames += int(fn > 0)

            frame_results.append({
                "method": name,
                "frame": frame_id,
                "tp": tp,
                "fp": fp,
                "fn": fn
            })

        metrics = calculate_metrics(
            total_tp, total_fp, total_fn
        )

        results.append({
            "method": name,
            "split": split,
            "sample_frames": len(expected),
            **metrics,
            "frames_with_misses": missed_frames
        })

    for filename, rows in [
        ("metrics.csv", results),
        ("frame_metrics.csv", frame_results)
    ]:

        with (folder / filename).open(
            "w", newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0])
            )

            writer.writeheader()
            writer.writerows(rows)

    print(f"\n{split.upper()} RESULTS")

    print(
        f"{'Method':<26}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
        f"{'F2':>10}"
    )

    for row in results:

        print(
            f"{row['method']:<26}"
            f"{row['precision']:>12.4f}"
            f"{row['recall']:>10.4f}"
            f"{row['f1_score']:>10.4f}"
            f"{row['f2_score']:>10.4f}"
        )

    current = next(
        row for row in results
        if row["method"] == CURRENT_METHOD
    )

    if current["true_positives"] == 0:
        raise RuntimeError(
            "No matched faces for the reference "
            "method. Check annotation quality."
        )

    return results, current


# ==========================================================
# 8. SELECT USING DEVELOPMENT DATA ONLY
# ==========================================================

def select_method():

    if SELECTION.exists():
        raise FileExistsError(
            "Selection already frozen. "
            "Do not retune using audit results."
        )

    results, current = evaluate("development")

    # Reject methods that reduce development recall.
    eligible = [
        row for row in results
        if row["recall"] >= current["recall"]
    ]

    selected = max(
        eligible,
        key=lambda row: (
            row["f2_score"],
            row["precision"]
        )
    )

    summary = {
        "iou_threshold": 0.50,
        "reference_method": CURRENT_METHOD,
        "selection_rule": (
            "Maintain reference recall, then "
            "maximise F2 and precision."
        ),
        "selected_method": selected["method"],
        "development_results": results
    }

    SELECTION.write_text(
        json.dumps(summary, indent=4)
    )

    print("\nFROZEN METHOD SELECTION")
    print(json.dumps(summary, indent=4))


# ==========================================================
# 9. INDEPENDENT ADDITIONAL AUDIT
# ==========================================================

def audit_method():

    if not SELECTION.exists():
        raise RuntimeError(
            "Development selection not completed."
        )

    selection = json.loads(SELECTION.read_text())

    results, current = evaluate("audit")

    selected_name = selection["selected_method"]

    selected = next(
        row for row in results
        if row["method"] == selected_name
    )

    summary = {
        "selected_method": selected_name,
        "reference": current,
        "selected_method_results": selected,
        "recall_maintained": (
            selected["recall"] >= current["recall"]
        ),
        "precision_improvement": round(
            selected["precision"]
            - current["precision"], 4
        ),
        "all_results": results,
        "limitations": (
            "Additional samples from one existing "
            "video. Not external validation. "
            "Detection metrics do not guarantee "
            "complete privacy protection."
        )
    }

    (STUDY / "audit_results.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nFINAL AUDIT RESULTS")
    print(json.dumps(summary, indent=4))


# ==========================================================
# 10. EXECUTION
# ==========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=[
            "prepare",
            "annotate-development",
            "select",
            "annotate-audit",
            "audit"
        ]
    )

    args = parser.parse_args()

    if args.action == "prepare":
        prepare_samples()

    elif args.action == "annotate-development":
        annotate("development")

    elif args.action == "select":
        select_method()

    elif args.action == "annotate-audit":
        annotate("audit")

    elif args.action == "audit":
        audit_method()

