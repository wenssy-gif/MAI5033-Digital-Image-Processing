
"""
MAI5033 - Phase 3A.4
Face Blur Technique Comparison

Compare rectangular Gaussian blur, feathered
rectangular blur and feathered elliptical blur.

Detection configuration remains fixed at 0.45.
"""

from pathlib import Path
from time import perf_counter
import csv
import json
import math

import cv2
import numpy as np

from a2 import blur_faces


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

RUN = (
    ROOT / "evaluation/task_a/a2"
    / "run_20261213_225725_484771"
)

SAMPLES = (
    ROOT / "evaluation/task_a/a2/detection_study_v1"
    / "development/samples"
)

STUDY = (
    ROOT / "evaluation/task_a/a2/blur_study_v1"
)

FRAME_IDS = [
    90, 120, 180, 210,
    270, 330, 390, 420
]

PADDING = 0.20
FEATHER = 0.20


# ==========================================================
# 2. LOAD FIXED FACE DETECTIONS
# ==========================================================

def load_detections():

    detections = {}

    with (RUN / "detections.csv").open() as file:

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
# 3. FEATHERED GAUSSIAN BLUR
# ==========================================================

def feathered_blur(frame, boxes, shape):

    result = frame.copy()

    height, width = frame.shape[:2]

    coverage_checks = []

    for box in boxes:

        x1, y1, x2, y2 = box[:4]

        face_width = x2 - x1
        face_height = y2 - y1

        if min(face_width, face_height) <= 0:
            raise ValueError("Invalid face box.")

        # Protected core includes a 20% safety margin.
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        rx = max(
            1.0, face_width * (0.5 + PADDING)
        )

        ry = max(
            1.0, face_height * (0.5 + PADDING)
        )

        # Circumscribe the protected rectangle when
        # using an elliptical mask.
        scale = (
            math.sqrt(2)
            if shape == "ellipse"
            else 1.0
        )

        outer_rx = rx * scale * (1 + FEATHER)
        outer_ry = ry * scale * (1 + FEATHER)

        left = max(
            0, math.floor(cx - outer_rx)
        )

        right = min(
            width, math.ceil(cx + outer_rx) + 1
        )

        top = max(
            0, math.floor(cy - outer_ry)
        )

        bottom = min(
            height, math.ceil(cy + outer_ry) + 1
        )

        if left >= right or top >= bottom:
            raise ValueError("Face ROI outside frame.")

        roi = result[top:bottom, left:right]

        yy, xx = np.ogrid[top:bottom, left:right]

        dx = np.abs((xx - cx) / rx)
        dy = np.abs((yy - cy) / ry)

        if shape == "ellipse":

            distance = np.sqrt(
                dx ** 2 + dy ** 2
            ) / math.sqrt(2)

        elif shape == "rectangle":

            distance = np.maximum(dx, dy)

        else:
            raise ValueError("Unknown mask shape.")

        # Alpha = 1 inside protected region.
        # Feathering is applied outside the core.
        alpha = np.clip(
            (1 + FEATHER - distance) / FEATHER,
            0, 1
        )

        # Smoothstep blending for softer transitions.
        alpha = alpha ** 2 * (3 - 2 * alpha)

        protected_core = (dx <= 1) & (dy <= 1)

        coverage_ok = (
            np.any(protected_core)
            and np.all(
                alpha[protected_core] >= 0.999999
            )
        )

        coverage_checks.append(bool(coverage_ok))

        sigma = max(
            8.0, 0.28 * min(2 * rx, 2 * ry)
        )

        blurred = cv2.GaussianBlur(
            roi,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        )

        alpha = alpha.astype(
            np.float32
        )[:, :, None]

        blended = (
            alpha * blurred.astype(np.float32)
            + (1 - alpha) * roi.astype(np.float32)
        )

        result[top:bottom, left:right] = (
            np.clip(
                np.rint(blended), 0, 255
            ).astype(np.uint8)
        )

    return result, coverage_checks


# ==========================================================
# 4. SAVE SIDE-BY-SIDE COMPARISON
# ==========================================================

def save_comparison(frame_id, images):

    panels = []

    for name, image in images:

        panel = cv2.resize(
            image,
            (640, 360),
            interpolation=cv2.INTER_AREA
        )

        panel = cv2.copyMakeBorder(
            panel, 42, 0, 0, 0,
            cv2.BORDER_CONSTANT,
            value=(25, 25, 25)
        )

        cv2.putText(
            panel,
            name,
            (12, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        panels.append(panel)

    comparison = np.hstack(panels)

    path = (
        STUDY / f"comparison_{frame_id:06d}.png"
    )

    if not cv2.imwrite(str(path), comparison):
        raise IOError(path)


# ==========================================================
# 5. RUN THE EXPERIMENT
# ==========================================================

def main():

    STUDY.mkdir(parents=True, exist_ok=True)

    detections = load_detections()

    results = []

    methods = [
        "rectangular_baseline",
        "feathered_rectangle",
        "feathered_ellipse"
    ]

    for method in methods:

        (STUDY / method).mkdir(
            parents=True, exist_ok=True
        )

    for frame_id in FRAME_IDS:

        path = (
            SAMPLES / f"frame_{frame_id:06d}.png"
        )

        frame = cv2.imread(str(path))

        if frame is None:
            raise FileNotFoundError(path)

        boxes = detections.get(frame_id, [])

        images = []

        for method in methods:

            start = perf_counter()

            if method == "rectangular_baseline":

                output = blur_faces(
                    frame.copy(), boxes
                )

                coverage = None

            elif method == "feathered_rectangle":

                output, checks = feathered_blur(
                    frame, boxes, "rectangle"
                )

                coverage = all(checks)

            else:

                output, checks = feathered_blur(
                    frame, boxes, "ellipse"
                )

                coverage = all(checks)

            elapsed_ms = (
                perf_counter() - start
            ) * 1000

            changed = np.any(
                frame != output, axis=2
            )

            changed_percentage = (
                np.mean(changed) * 100
            )

            if coverage is False:
                raise RuntimeError(
                    "Protected core coverage failed."
                )

            filename = (
                STUDY / method
                / f"frame_{frame_id:06d}.png"
            )

            if not cv2.imwrite(
                str(filename), output
            ):
                raise IOError(filename)

            results.append({
                "frame_id": frame_id,
                "method": method,
                "face_regions": len(boxes),
                "changed_pixel_percentage":
                    round(changed_percentage, 4),
                "processing_ms":
                    round(elapsed_ms, 4),
                "full_alpha_core_check":
                    coverage
            })

            images.append((method, output))

        save_comparison(frame_id, images)

        print(
            f"Completed frame {frame_id}: "
            f"{len(boxes)} detected regions"
        )

    with (STUDY / "blur_metrics.csv").open(
        "w", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0])
        )

        writer.writeheader()
        writer.writerows(results)

    summary = {
        "confidence_threshold": 0.45,
        "sample_frames": len(FRAME_IDS),
        "padding": PADDING,
        "feather": FEATHER,
        "methods": {}
    }

    for method in methods:

        rows = [
            row for row in results
            if row["method"] == method
        ]

        summary["methods"][method] = {

            "mean_changed_pixel_percentage":
                round(float(np.mean([
                    row["changed_pixel_percentage"]
                    for row in rows
                ])), 4),

            "mean_processing_ms":
                round(float(np.mean([
                    row["processing_ms"]
                    for row in rows
                ])), 4),

            "core_coverage_check": (
                "Not measured"
                if method == "rectangular_baseline"
                else all(
                    row["full_alpha_core_check"]
                    for row in rows
                )
            )
        }

    summary["limitations"] = (
        "Mask coverage is measured relative to detected "
        "face boxes, not proof of anonymisation. "
        "Feathered methods may alter more background. "
        "Timing measurements are preliminary."
    )

    (STUDY / "blur_summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nBLUR STUDY RESULTS")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()

