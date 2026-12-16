
"""
MAI5033 - A2 Computational Efficiency Study

Compare full-resolution and downsampled Gaussian
blurring while retaining feathered rectangular masks.
"""

from pathlib import Path
from time import perf_counter
from statistics import median
import csv
import json
import math

import cv2
import numpy as np

from a2_blur_study import (
    feathered_blur,
    load_detections,
    SAMPLES,
    FRAME_IDS,
    PADDING,
    FEATHER
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

STUDY = (
    ROOT / "evaluation/task_a/a2/speed_study_v1"
)

TRUTH = (
    ROOT / "evaluation/task_a/a2/detection_study_v1"
    / "development/ground_truth.json"
)

SCALES = [1.0, 0.5, 0.25]

REPEATS = 3


# ==================================================
# 2. DOWNSAMPLED GAUSSIAN FILTER
# ==================================================

def scaled_gaussian(roi, sigma, scale):

    if scale == 1.0:
        return cv2.GaussianBlur(
            roi, (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        )

    h, w = roi.shape[:2]

    small_w = max(1, round(w * scale))
    small_h = max(1, round(h * scale))

    small = cv2.resize(
        roi,
        (small_w, small_h),
        interpolation=cv2.INTER_AREA
    )

    # Preserve the approximate Gaussian strength
    # in original-image coordinates.
    blurred = cv2.GaussianBlur(
        small,
        (0, 0),
        sigmaX=sigma * small_w / w,
        sigmaY=sigma * small_h / h
    )

    return cv2.resize(
        blurred,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )


# ==================================================
# 3. FEATHERED RECTANGULAR BLUR
# ==================================================

def efficient_blur(frame, boxes, scale):

    result = frame.copy()

    height, width = frame.shape[:2]

    for box in boxes:

        x1, y1, x2, y2 = box[:4]

        if min(x2 - x1, y2 - y1) <= 0:
            raise ValueError("Invalid face box.")

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        rx = max(
            1.0, (x2 - x1) * (0.5 + PADDING)
        )

        ry = max(
            1.0, (y2 - y1) * (0.5 + PADDING)
        )

        left = max(
            0, math.floor(cx - rx * (1 + FEATHER))
        )

        right = min(
            width,
            math.ceil(cx + rx * (1 + FEATHER)) + 1
        )

        top = max(
            0, math.floor(cy - ry * (1 + FEATHER))
        )

        bottom = min(
            height,
            math.ceil(cy + ry * (1 + FEATHER)) + 1
        )

        if left >= right or top >= bottom:
            raise ValueError("Invalid ROI.")

        roi = result[top:bottom, left:right]

        yy, xx = np.ogrid[top:bottom, left:right]

        dx = np.abs((xx - cx) / rx)
        dy = np.abs((yy - cy) / ry)

        distance = np.maximum(dx, dy)

        alpha = np.clip(
            (1 + FEATHER - distance) / FEATHER,
            0, 1
        )

        # Smoothstep blending.
        alpha = alpha ** 2 * (3 - 2 * alpha)

        core = (dx <= 1) & (dy <= 1)

        if not np.any(core):
            raise RuntimeError("Empty protected core.")

        if not np.all(alpha[core] >= 0.999999):
            raise RuntimeError("Core coverage failed.")

        sigma = max(
            8.0, 0.28 * min(2 * rx, 2 * ry)
        )

        blurred = scaled_gaussian(
            roi, sigma, scale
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

    return result


# ==================================================
# 4. IMAGE QUALITY MEASUREMENTS
# ==================================================

def face_quality(original, reference, candidate, truth):

    differences = []
    original_edges = []
    reference_edges = []
    candidate_edges = []

    h, w = original.shape[:2]

    def edge_energy(image):

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        lap = cv2.Laplacian(
            gray, cv2.CV_32F
        )

        return float(
            np.mean(np.abs(lap[1:-1, 1:-1]))
        )

    for box in truth:

        x1, y1, x2, y2 = box

        x1 = max(0, math.floor(x1))
        y1 = max(0, math.floor(y1))
        x2 = min(w, math.ceil(x2))
        y2 = min(h, math.ceil(y2))

        if min(x2 - x1, y2 - y1) < 3:
            continue

        source_roi = original[y1:y2, x1:x2]
        reference_roi = reference[y1:y2, x1:x2]
        candidate_roi = candidate[y1:y2, x1:x2]

        mae = np.mean(np.abs(
            reference_roi.astype(np.float32)
            - candidate_roi.astype(np.float32)
        ))

        differences.append(float(mae))

        original_edges.append(
            edge_energy(source_roi)
        )

        reference_edges.append(
            edge_energy(reference_roi)
        )

        candidate_edges.append(
            edge_energy(candidate_roi)
        )

    if not differences:
        raise RuntimeError(
            "No eligible annotated face regions."
        )

    return {
        "faces_measured": len(differences),
        "mean_face_mae": float(np.mean(differences)),
        "worst_face_mae": max(differences),
        "mean_original_edge_energy":
            float(np.mean(original_edges)),
        "mean_reference_edge_energy":
            float(np.mean(reference_edges)),
        "mean_candidate_edge_energy":
            float(np.mean(candidate_edges))
    }


# ==================================================
# 5. SAVE COMPARISON IMAGE
# ==================================================

def save_comparison(frame_id, outputs):

    panels = []

    for scale, output in outputs.items():

        panel = cv2.resize(
            output, (640, 360),
            interpolation=cv2.INTER_AREA
        )

        panel = cv2.copyMakeBorder(
            panel, 40, 0, 0, 0,
            cv2.BORDER_CONSTANT,
            value=(25, 25, 25)
        )

        cv2.putText(
            panel,
            f"Gaussian scale: {scale:.2f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        panels.append(panel)

    destination = (
        STUDY / f"comparison_{frame_id:06d}.png"
    )

    if not cv2.imwrite(
        str(destination), np.hstack(panels)
    ):
        raise IOError(destination)


# ==================================================
# 6. RUN BENCHMARK
# ==================================================

def main():

    STUDY.mkdir(parents=True, exist_ok=True)

    detections = load_detections()

    truth = json.loads(TRUTH.read_text())

    rows = []

    for frame_id in FRAME_IDS:

        frame = cv2.imread(str(
            SAMPLES / f"frame_{frame_id:06d}.png"
        ))

        if frame is None:
            raise FileNotFoundError(frame_id)

        boxes = detections.get(frame_id, [])

        reference, checks = feathered_blur(
            frame, boxes, "rectangle"
        )

        if not all(checks):
            raise RuntimeError("Reference core failed.")

        # Verify that the new full-resolution function
        # reproduces the previous selected method.
        full = efficient_blur(
            frame, boxes, 1.0
        )

        if not np.array_equal(reference, full):
            raise RuntimeError(
                f"Reference mismatch at frame {frame_id}"
            )

        # Warm-up and retain full-resolution samples.
        outputs = {
            scale: efficient_blur(
                frame, boxes, scale
            )
            for scale in SCALES
        }

        timings = {
            scale: [] for scale in SCALES
        }

        # Interleave method timings to reduce
        # order-related benchmarking bias.
        for repeat in range(REPEATS):

            order = (
                SCALES[repeat:] + SCALES[:repeat]
            )

            for scale in order:

                start = perf_counter()

                efficient_blur(
                    frame, boxes, scale
                )

                elapsed = (
                    perf_counter() - start
                ) * 1000

                timings[scale].append(elapsed)

        for scale in SCALES:

            output = outputs[scale]

            quality = face_quality(
                frame,
                reference,
                output,
                truth[str(frame_id)]
            )

            elapsed = median(timings[scale])

            rows.append({
                "frame_id": frame_id,
                "scale": scale,
                "median_processing_ms": elapsed,
                "changed_pixel_percentage": float(
                    np.mean(
                        np.any(frame != output, axis=2)
                    ) * 100
                ),
                "detected_core_check": True,
                **quality
            })

            folder = STUDY / f"scale_{scale:.2f}"

            folder.mkdir(
                parents=True, exist_ok=True
            )

            if not cv2.imwrite(
                str(folder / f"frame_{frame_id:06d}.png"),
                output
            ):
                raise IOError("Cannot save image.")

        save_comparison(frame_id, outputs)

        print(f"Completed frame {frame_id}")

    # ==============================================
    # 7. RESULTS
    # ==============================================

    baseline_ms = float(np.mean([
        row["median_processing_ms"]
        for row in rows
        if row["scale"] == 1.0
    ]))

    summary = {
        "sample_frames": len(FRAME_IDS),
        "repeats_per_method_per_frame": REPEATS,
        "confidence_threshold": 0.45,
        "mask": "feathered_rectangle",
        "methods": {}
    }

    for scale in SCALES:

        selected = [
            row for row in rows
            if row["scale"] == scale
        ]

        mean_ms = float(np.mean([
            row["median_processing_ms"]
            for row in selected
        ]))

        total_faces = sum(
            row["faces_measured"]
            for row in selected
        )

        def weighted_mean(key):

            return round(
                sum(
                    row[key] * row["faces_measured"]
                    for row in selected
                ) / total_faces,
                4
            )

        summary["methods"][str(scale)] = {

            "mean_processing_ms":
                round(mean_ms, 4),

            "estimated_blur_only_fps":
                round(1000 / mean_ms, 2),

            "speedup_vs_full_resolution":
                round(baseline_ms / mean_ms, 4),

            "time_reduction_percentage":
                round(
                    (1 - mean_ms / baseline_ms) * 100,
                    2
                ),

            "mean_face_mae":
                weighted_mean("mean_face_mae"),

            "worst_face_mae":
                round(max(
                    row["worst_face_mae"]
                    for row in selected
                ), 4),

            "mean_original_edge_energy":
                weighted_mean(
                    "mean_original_edge_energy"
                ),

            "mean_reference_edge_energy":
                weighted_mean(
                    "mean_reference_edge_energy"
                ),

            "mean_candidate_edge_energy":
                weighted_mean(
                    "mean_candidate_edge_energy"
                ),

            "annotated_faces_measured":
                total_faces,

            "detected_core_check":
                all(
                    row["detected_core_check"]
                    for row in selected
                )
        }

    summary["limitations"] = (
        "Sampled blur-only benchmark, excluding "
        "video decoding, detection and encoding. "
        "MAE and edge energy are image quality "
        "proxies, not proof of anonymisation. "
        "Human visual review remains necessary."
    )

    with (STUDY / "speed_metrics.csv").open(
        "w", newline=""
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    (STUDY / "speed_summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nSPEED OPTIMISATION RESULTS")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
