
"""
MAI5033 - Task B Performance Evaluation

Compare baseline and improved paragraph extraction,
verify crop integrity and evaluate lecturer references and all-page annotations.
"""

from pathlib import Path
import csv
import json

import cv2
import numpy as np

from b1_extraction import preprocess, detect_paragraphs


ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "Task_B:" / "Converted Paper (8)"
REFERENCES = ROOT / "Task_B:" / "Sample outputs from 008.png"

CROPS = ROOT / "outputs/task_b/extraction"
EVAL = ROOT / "evaluation/task_b/extraction"

IOU_THRESHOLD = 0.50


def box_iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2-x1) * max(0, y2-y1)
    )

    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    union = area_a + area_b - intersection

    return intersection / union if union else 0


def get_box(record):

    return tuple(
        int(record[key])
        for key in ("x1", "y1", "x2", "y2")
    )


def evaluate_detection(predictions, truth):

    candidates = []

    for p, prediction in enumerate(predictions):
        for g, reference in enumerate(truth):

            score = box_iou(prediction, reference)

            if score >= IOU_THRESHOLD:
                candidates.append((score, p, g))

    candidates.sort(reverse=True)

    used_predictions = set()
    used_references = set()
    matches = []

    for score, p, g in candidates:

        if p in used_predictions or g in used_references:
            continue

        used_predictions.add(p)
        used_references.add(g)

        matches.append((p, g, score))

    tp = len(matches)
    fp = len(predictions) - tp
    fn = len(truth) - tp

    precision = tp / (tp+fp) if tp+fp else 0
    recall = tp / (tp+fn) if tp+fn else 0

    f1 = (
        2 * precision * recall / (precision+recall)
        if precision+recall else 0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_matched_iou": round(
            float(np.mean([m[2] for m in matches])), 4
        ) if matches else None
    }, matches


def evaluate_all_pages(records, baselines, reference_008):
    """Evaluate saved predictions against separate reference annotations."""
    annotation_path = EVAL / "ground_truth.json"
    with annotation_path.open() as file:
        annotations = json.load(file)

    expected = {f"{i:03d}.png" for i in range(1, 8)}
    if set(annotations["pages"]) != expected:
        raise ValueError("Ground truth must contain exactly pages 001-007.")
    ground_truth = dict(annotations["pages"])
    ground_truth["008.png"] = reference_008
    layouts = dict(zip(
        (f"{i:03d}.png" for i in range(1, 9)),
        (1, 3, 2, 2, 1, 3, 2, 2)
    ))  # Reference layout labels, not detection inputs.
    if {p.name for p in SOURCE.glob("*.png")} != set(ground_truth):
        raise ValueError("Source pages and reference pages differ.")
    if any(r["page"] not in ground_truth for r in records):
        raise ValueError("CSV contains an unexpected page.")

    def validate_boxes(boxes, width, height, label):
        for box in boxes:
            if len(box) != 4:
                raise ValueError(f"Invalid box in {label}: {box}")
            x1, y1, x2, y2 = box
            if not all(isinstance(v, (int, np.integer)) for v in box):
                raise ValueError(f"Non-integer coordinate in {label}: {box}")
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Out-of-bounds box in {label}: {box}")

    rows = []
    # Preserve unrounded IoUs for micro-averaged results.
    ious = {}
    for page in sorted(ground_truth):
        image = cv2.imread(str(SOURCE / page))
        if image is None:
            raise IOError(f"Cannot read {page}")
        height, width = image.shape[:2]
        truth_boxes = ground_truth[page]
        if not truth_boxes:
            raise ValueError(f"Empty annotation list for {page}")
        validate_boxes(truth_boxes, width, height, page + " references")

        selected = sorted(
            (r for r in records if r["page"] == page),
            key=lambda r: int(r["paragraph"])
        )
        if [int(r["paragraph"]) for r in selected] != list(range(1, len(selected)+1)):
            raise ValueError(f"Invalid paragraph numbering for {page}")
        predictions = [get_box(r) for r in selected]
        baseline_boxes = baselines[Path(page).stem]
        validate_boxes(predictions, width, height, page + " improved")
        validate_boxes(baseline_boxes, width, height, page + " baseline")

        baseline_metrics, baseline_matches = evaluate_detection(baseline_boxes, truth_boxes)
        improved_metrics, improved_matches = evaluate_detection(predictions, truth_boxes)
        ious[page] = {
            "baseline": [m[2] for m in baseline_matches],
            "improved": [m[2] for m in improved_matches]
        }
        expected_order = list(range(1, len(truth_boxes)+1))
        matched_order = [g+1 for p, g, score in sorted(improved_matches)]
        exact_order = (matched_order == expected_order and len(predictions) == len(truth_boxes))
        rows.append({
            "page": page,
            "reference_source": "lecturer" if page == "008.png" else "AI-assisted",
            "reference_columns": layouts[page],
            "reference_paragraphs": len(truth_boxes),
            "predicted_paragraphs": len(predictions),
            "baseline": baseline_metrics,
            "improved": improved_metrics,
            "reference_order": expected_order,
            "matched_order": matched_order,
            "exact_reading_order": exact_order,
            "matched_paragraphs": [
                {"prediction": p+1, "reference": g+1, "iou": round(score, 4)}
                for p, g, score in sorted(improved_matches)
            ]
        })

    def aggregate(subset, method):
        tp, fp, fn = (sum(r[method][key] for r in subset) for key in
                      ("true_positives", "false_positives", "false_negatives"))
        precision = tp/(tp+fp) if tp+fp else 0
        recall = tp/(tp+fn) if tp+fn else 0
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0
        scores = [score for r in subset for score in ious[r["page"]][method]]
        return {
            "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4),
            "mean_matched_iou": round(float(np.mean(scores)), 4) if scores else None
        }

    def summarise(subset):
        correct = sum(r["exact_reading_order"] for r in subset)
        return {
            "pages_evaluated": len(subset),
            "reference_paragraphs": sum(r["reference_paragraphs"] for r in subset),
            "baseline": aggregate(subset, "baseline"),
            "improved": aggregate(subset, "improved"),
            "correctly_ordered_pages": correct,
            "exact_reading_order_accuracy": round(correct/len(subset), 4)
        }

    summary = summarise(rows)
    summary.update({
        "iou_threshold": IOU_THRESHOLD,
        "layout_results": {
            f"{n}_column": summarise([r for r in rows if r["reference_columns"] == n])
            for n in (1, 2, 3)
        },
        "reference_source_results": {
            source: summarise([r for r in rows if r["reference_source"] == source])
            for source in ("AI-assisted", "lecturer")
        },
        "page_results": rows,
        "annotation_method": annotations["annotation_method"],
        "limitations": (
            "Pages 001-007 use AI-assisted annotations requiring human verification. "
            "Page 008 uses lecturer-provided references. Padding conventions differ. "
            "All eight pages were available during development; this is not external validation. "
            "Detection and reading order refer to spatial paragraph regions, not semantic paragraphs. "
            "Matching uses greedy one-to-one IoU at 0.50. Mean IoU covers matched regions only."
        )
    })
    destination = EVAL / "all_page_evaluation.json"
    destination.write_text(json.dumps(summary, indent=4))
    print("\nALL-PAGE EVALUATION RESULTS")
    print(json.dumps(summary, indent=4))
    print("\nSaved:", destination)
    return summary


def main():

    with (EVAL / "paragraph_index.csv").open() as file:
        records = list(csv.DictReader(file))

    page_results = []
    baselines = {}
    verified_crops = 0

    # Compare baseline and improved counts.
    for path in sorted(SOURCE.glob("*.png")):

        image = cv2.imread(str(path))

        if image is None:
            raise IOError(f"Cannot read {path}")

        h, w = image.shape[:2]

        binary = preprocess(image)

        # Baseline: treat entire page as one column.
        baseline = detect_paragraphs(binary, [(0, w)])

        baseline_boxes = []

        for p in baseline:

            baseline_boxes.append((
                max(0, p["x1"]-8),
                max(0, p["y1"]-8),
                min(w, p["x2"]+8),
                min(h, p["y2"]+8)
            ))

        baselines[path.stem] = baseline_boxes

        selected = [
            r for r in records
            if r["page"] == path.name
        ]

        order = [
            (int(r["column"]), int(r["y1"]))
            for r in selected
        ]

        for r in selected:

            x1, y1, x2, y2 = get_box(r)

            crop = cv2.imread(str(
                CROPS / path.stem / r["filename"]
            ))

            original = image[y1:y2, x1:x2]

            if not np.array_equal(crop, original):
                raise RuntimeError("Crop integrity failed.")

            verified_crops += 1

        page_results.append({
            "page": path.name,
            "baseline_regions": len(baseline_boxes),
            "improved_regions": len(selected),
            "column_first_order": order == sorted(order)
        })

    # Locate lecturer reference crops in page 008.
    image = cv2.imread(str(SOURCE / "008.png"))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    foreground = preprocess(image) > 0

    truth = []

    for i in range(1, 8):

        ref = cv2.imread(str(
            REFERENCES / f"paragraph {i}.png"
        ))

        if ref is None:
            raise IOError("Missing lecturer reference.")

        template = cv2.cvtColor(
            ref, cv2.COLOR_BGR2GRAY
        )

        h, w = template.shape

        similarity = cv2.matchTemplate(
            gray, template,
            cv2.TM_CCOEFF_NORMED
        )

        _, score, _, (x, y) = cv2.minMaxLoc(similarity)

        if score < 0.99:
            raise RuntimeError("Reference alignment failed.")

        if not np.array_equal(
            ref, image[y:y+h, x:x+w]
        ):
            raise RuntimeError("Reference pixel mismatch.")

        truth.append((x, y, x+w, y+h))

    predictions = [
        get_box(r) for r in sorted(
            (r for r in records if r["page"] == "008.png"),
            key=lambda r: int(r["paragraph"])
        )
    ]

    baseline_metrics, _ = evaluate_detection(
        baselines["008"], truth
    )

    improved_metrics, matches = evaluate_detection(
        predictions, truth
    )

    reference_results = []

    for p, g, score in sorted(matches):

        a, b, c, d = predictions[p]
        x1, y1, x2, y2 = truth[g]

        ix1 = max(a, x1)
        iy1 = max(b, y1)
        ix2 = min(c, x2)
        iy2 = min(d, y2)

        retained = np.count_nonzero(
            foreground[iy1:iy2, ix1:ix2]
        )

        reference_ink = np.count_nonzero(
            foreground[y1:y2, x1:x2]
        )

        predicted_ink = np.count_nonzero(
            foreground[b:d, a:c]
        )

        reference_results.append({
            "predicted_paragraph": p+1,
            "reference_paragraph": g+1,
            "iou": round(score, 4),
            "foreground_retention": round(
                retained / reference_ink, 4
            ),
            "foreground_contamination": round(
                1-retained/predicted_ink, 4
            ),
            "correct_order": p == g
        })

    summary = {
        "pages": page_results,
        "pixel_exact_crops": verified_crops,
        "iou_threshold": IOU_THRESHOLD,
        "reference_page": "008.png",
        "reference_paragraphs": len(truth),
        "baseline": baseline_metrics,
        "improved": improved_metrics,
        "reference_results": reference_results,
        "correctly_ordered_references": sum(
            r["correct_order"]
            for r in reference_results
        ),
        "limitations": (
            "Quantitative detection metrics use page 008 "
            "references only. Other pages require separate "
            "ground-truth verification. All supplied pages "
            "were available during development."
        )
    }

    (EVAL / "performance_summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nTASK B PERFORMANCE RESULTS")
    print(json.dumps(summary, indent=4))

    evaluate_all_pages(records, baselines, truth)


if __name__ == "__main__":
    main()
