
"""
MAI5033 - Task A2 Performance Evaluation

Manual ground-truth annotation and quantitative comparison
of baseline, alternative and temporally improved detection.
"""

from pathlib import Path
import csv
import json

import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2]

RUN = (
    ROOT / "evaluation" / "task_a" / "a2"
    / "run_20261213_225725_484771"
)

SAMPLES = RUN / "samples"
ANNOTATIONS = RUN / "ground_truth.json"

METHODS = ["baseline", "alternative", "improved"]

IOU_THRESHOLD = 0.50
EVALUATION_START_FRAME = 450


# ==========================================================
# 1. MANUAL GROUND-TRUTH ANNOTATION
# ==========================================================

def annotate_frames():

    if ANNOTATIONS.exists():
        data = json.loads(ANNOTATIONS.read_text())
    else:
        data = {}

    images = sorted(SAMPLES.glob("frame_*.png"))

    if not images:
        raise RuntimeError("No sample images found.")

    for index, path in enumerate(images):

        frame_id = int(path.stem.split("_")[-1])
        key = str(frame_id)

        if key in data:
            continue

        image = plt.imread(path)
        height, width = image.shape[:2]

        boxes = []
        patches = []
        state = {"accepted": False}

        fig, ax = plt.subplots(figsize=(14, 8))

        ax.imshow(image)
        ax.axis("off")

        def refresh_title():

            ax.set_title(
                f"Frame {frame_id} | "
                f"Sample {index + 1}/{len(images)} | "
                f"Faces: {len(boxes)}\n"
                "Drag boxes around camera-facing faces. "
                "U: undo | ENTER: save | ESC: stop",
                fontsize=11
            )

            fig.canvas.draw_idle()

        def on_select(click, release):

            values = [
                click.xdata, click.ydata,
                release.xdata, release.ydata
            ]

            if any(value is None for value in values):
                return

            x1, x2 = sorted([
                click.xdata, release.xdata
            ])

            y1, y2 = sorted([
                click.ydata, release.ydata
            ])

            x1 = max(0, round(x1))
            y1 = max(0, round(y1))
            x2 = min(width, round(x2))
            y2 = min(height, round(y2))

            if x2 <= x1 or y2 <= y1:
                return

            boxes.append([x1, y1, x2, y2])

            rectangle = Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="lime",
                linewidth=1.5
            )

            ax.add_patch(rectangle)
            patches.append(rectangle)

            refresh_title()

        def on_key(event):

            if event.key == "u" and boxes:

                boxes.pop()
                patches.pop().remove()
                refresh_title()

            elif event.key == "enter":

                state["accepted"] = True
                plt.close(fig)

            elif event.key == "escape":

                plt.close(fig)

        selector = RectangleSelector(
            ax,
            on_select,
            useblit=False,
            button=[1],
            minspanx=2,
            minspany=2,
            spancoords="pixels",
            interactive=False
        )

        fig.canvas.mpl_connect(
            "key_press_event", on_key
        )

        refresh_title()
        plt.show(block=True)

        if not state["accepted"]:

            print("Annotation stopped.")
            print("Previously saved frames are preserved.")
            return False

        data[key] = boxes

        ANNOTATIONS.write_text(
            json.dumps(data, indent=4)
        )

        print(
            f"Saved frame {frame_id}: "
            f"{len(boxes)} ground-truth faces"
        )

    print("\nAll sample frames annotated.")
    return True


# ==========================================================
# 2. INTERSECTION OVER UNION
# ==========================================================

def iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0])
        * max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0])
        * max(0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union else 0.0


# ==========================================================
# 3. ONE-TO-ONE DETECTION MATCHING
# ==========================================================

def match_boxes(predictions, ground_truth):

    pairs = []

    for p, prediction in enumerate(predictions):

        for g, truth in enumerate(ground_truth):

            overlap = iou(prediction, truth)

            if overlap >= IOU_THRESHOLD:

                pairs.append((overlap, p, g))

    pairs.sort(reverse=True)

    matched_predictions = set()
    matched_truth = set()

    for overlap, p, g in pairs:

        if p in matched_predictions:
            continue

        if g in matched_truth:
            continue

        matched_predictions.add(p)
        matched_truth.add(g)

    tp = len(matched_truth)
    fp = len(predictions) - tp
    fn = len(ground_truth) - tp

    return tp, fp, fn


# ==========================================================
# 4. PERFORMANCE METRICS
# ==========================================================

def calculate_metrics(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0

    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0
    )

    f2 = (
        5 * precision * recall
        / (4 * precision + recall)
        if 4 * precision + recall else 0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "f2_score": round(f2, 4)
    }


# ==========================================================
# 5. EVALUATE ALL THREE METHODS
# ==========================================================

def evaluate():

    annotations = json.loads(
        ANNOTATIONS.read_text()
    )

    predictions = {
        method: {} for method in METHODS
    }

    with (RUN / "detections.csv").open() as file:

        for row in csv.DictReader(file):

            method = row["method"]
            frame_id = int(row["frame_id"])

            box = [
                float(row["x1"]),
                float(row["y1"]),
                float(row["x2"]),
                float(row["y2"])
            ]

            predictions[method].setdefault(
                frame_id, []
            ).append(box)

    results = []
    frame_results = []

    for split in ["calibration", "evaluation"]:

        frame_ids = sorted(
            int(key) for key in annotations
            if (
                int(key) < EVALUATION_START_FRAME
            ) == (split == "calibration")
        )

        for method in METHODS:

            total_tp = 0
            total_fp = 0
            total_fn = 0
            missed_frames = 0

            for frame_id in frame_ids:

                truth = annotations[str(frame_id)]

                detected = predictions[method].get(
                    frame_id, []
                )

                tp, fp, fn = match_boxes(
                    detected, truth
                )

                total_tp += tp
                total_fp += fp
                total_fn += fn

                missed_frames += int(fn > 0)

                frame_results.append({
                    "split": split,
                    "method": method,
                    "frame_id": frame_id,
                    "ground_truth_count": len(truth),
                    "predicted_count": len(detected),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn
                })

            metrics = calculate_metrics(
                total_tp, total_fp, total_fn
            )

            results.append({
                "split": split,
                "method": method,
                "sample_frames": len(frame_ids),
                **metrics,
                "frames_with_missed_detections":
                    missed_frames
            })

    for filename, rows in [
        ("evaluation_metrics.csv", results),
        ("frame_evaluation.csv", frame_results)
    ]:

        with (RUN / filename).open(
            "w", newline=""
        ) as file:

            writer = csv.DictWriter(
                file, fieldnames=list(rows[0])
            )

            writer.writeheader()
            writer.writerows(rows)

    calibration_results = [
        row for row in results
        if row["split"] == "calibration"
    ]

    selected = max(
        calibration_results,
        key=lambda row: (
            row["f2_score"],
            row["recall"],
            row["precision"]
        )
    )

    summary = {
        "iou_threshold": IOU_THRESHOLD,
        "total_annotated_frames": len(annotations),
        "ground_truth_faces": sum(
            len(boxes) for boxes in annotations.values()
        ),
        "selection_criterion":
            "Calibration F2, then recall and precision",
        "selected_method": selected["method"],
        "results": results,
        "limitations": (
            "Manual annotations of sampled frames "
            "from one video. Detection matching does "
            "not independently verify anonymisation."
        )
    }

    (RUN / "evaluation_metrics.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nA2 PERFORMANCE EVALUATION")
    print(json.dumps(summary, indent=4))

    return results


# ==========================================================
# 6. GENERATE COMPARISON GRAPHS
# ==========================================================

def plot_results(results):

    evaluation = [
        row for row in results
        if row["split"] == "evaluation"
    ]

    metrics = [
        "precision", "recall",
        "f1_score", "f2_score"
    ]

    labels = [
        "Precision", "Recall",
        "F1-score", "F2-score"
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    positions = list(range(len(metrics)))
    bar_width = 0.25

    for i, row in enumerate(evaluation):

        offsets = [
            x + (i - 1) * bar_width
            for x in positions
        ]

        values = [
            row[metric] for metric in metrics
        ]

        bars = ax.bar(
            offsets,
            values,
            width=bar_width,
            label=row["method"].capitalize()
        )

        ax.bar_label(
            bars, fmt="%.2f", fontsize=9
        )

    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Performance score")

    ax.set_title(
        "A2 Face Detection: Evaluation Comparison"
    )

    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        RUN / "figures"
        / "ground_truth_method_comparison.png",
        dpi=200
    )

    plt.close(fig)

    print("\nEvaluation graph saved.")


if __name__ == "__main__":

    completed = annotate_frames()

    if completed:

        results = evaluate()
        plot_results(results)

        print("\nA2 quantitative evaluation completed.")
