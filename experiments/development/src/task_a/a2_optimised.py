
"""
MAI5033 - Task A2 Optimised Final Export

Final configuration:
- YuNet confidence threshold: 0.45
- Feathered rectangular Gaussian blur
- Half-resolution Gaussian processing
- Full-video and annotated-face verification
"""

from pathlib import Path
from time import perf_counter
import csv
import json
import math

import cv2
import numpy as np

from a2 import verify_video

from a2_speed_study import efficient_blur

from a2_blur_study import (
    load_detections,
    PADDING,
    FEATHER
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "outputs/task_a/a1/street_a1.mp4"

OUTPUT_DIR = ROOT / "outputs/task_a/a2/optimised"

EVAL_DIR = ROOT / "evaluation/task_a/a2/optimised"

OUTPUT = OUTPUT_DIR / "street_a2_optimised.mp4"

REVIEW = EVAL_DIR / "review_frames"

SCALE = 0.50

EXPECTED_FRAMES = 1034

EXPECTED_REGIONS = 4072

TRUTH_FILES = [
    ROOT / (
        "evaluation/task_a/a2/"
        "run_20261213_225725_484771/"
        "ground_truth.json"
    ),
    ROOT / (
        "evaluation/task_a/a2/detection_study_v1/"
        "development/ground_truth.json"
    ),
    ROOT / (
        "evaluation/task_a/a2/detection_study_v1/"
        "audit/ground_truth.json"
    )
]


# ==========================================================
# 2. LOAD ANNOTATED FACE REGIONS
# ==========================================================

def load_ground_truth():

    truth = {}

    for path in TRUTH_FILES:

        data = json.loads(path.read_text())

        for key, boxes in data.items():

            frame_id = int(key)

            if frame_id in truth:
                raise RuntimeError(
                    f"Duplicate annotated frame {frame_id}"
                )

            truth[frame_id] = boxes

    total_faces = sum(map(len, truth.values()))

    if len(truth) != 30 or total_faces != 96:

        raise RuntimeError(
            f"Expected 30 frames and 96 faces, "
            f"found {len(truth)} frames "
            f"and {total_faces} faces."
        )

    return truth


# ==========================================================
# 3. VERIFY PROTECTED FACE COVERAGE
# ==========================================================

def protected_mask(shape, boxes):

    height, width = shape[:2]

    mask = np.zeros(
        (height, width), dtype=bool
    )

    for box in boxes:

        x1, y1, x2, y2 = box[:4]

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        rx = max(
            1.0, (x2 - x1) * (0.5 + PADDING)
        )

        ry = max(
            1.0, (y2 - y1) * (0.5 + PADDING)
        )

        left = max(0, math.ceil(cx - rx))
        right = min(width, math.floor(cx + rx) + 1)

        top = max(0, math.ceil(cy - ry))
        bottom = min(height, math.floor(cy + ry) + 1)

        if left < right and top < bottom:

            mask[top:bottom, left:right] = True

    return mask


def check_ground_truth(frame, boxes, annotations):

    mask = protected_mask(frame.shape, boxes)

    height, width = frame.shape[:2]

    results = []

    for face_id, annotation in enumerate(
        annotations, start=1
    ):

        x1, y1, x2, y2 = annotation

        left = max(0, math.floor(x1))
        right = min(width, math.ceil(x2))

        top = max(0, math.floor(y1))
        bottom = min(height, math.ceil(y2))

        if left >= right or top >= bottom:

            raise ValueError(
                "Invalid ground-truth bounding box."
            )

        roi = mask[top:bottom, left:right]

        coverage = float(np.mean(roi) * 100)

        results.append({
            "face_id": face_id,
            "protected_core_coverage_percentage":
                round(coverage, 4),
            "fully_covered": bool(np.all(roi))
        })

    return results


# ==========================================================
# 4. CSV AND IMAGE HELPERS
# ==========================================================

def save_csv(path, rows):

    if not rows:
        return

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def save_image(path, image):

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Cannot save {path}")


def consecutive_runs(frame_ids):

    if not frame_ids:
        return []

    runs = []

    start = previous = frame_ids[0]

    for frame_id in frame_ids[1:]:

        if frame_id != previous + 1:

            runs.append({
                "start": start,
                "end": previous,
                "length": previous - start + 1
            })

            start = frame_id

        previous = frame_id

    runs.append({
        "start": start,
        "end": previous,
        "length": previous - start + 1
    })

    return runs


# ==========================================================
# 5. FULL VIDEO EXPORT
# ==========================================================

def main():

    if OUTPUT.exists():

        raise FileExistsError(
            "Optimised video already exists. "
            "Preserve or back up the previous export."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    REVIEW.mkdir(parents=True, exist_ok=True)

    detections = load_detections()

    truth = load_ground_truth()

    cap = cv2.VideoCapture(str(INPUT))

    writer = None

    frame_rows = []
    coverage_rows = []

    zero_detection_frames = []

    frame_id = 0
    total_regions = 0
    blur_seconds = 0.0

    start = perf_counter()

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot open A1 video."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        expected = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if (
            expected != EXPECTED_FRAMES
            or (width, height) != (1280, 720)
            or abs(fps - 30) > 0.01
        ):

            raise RuntimeError(
                "Unexpected input video metadata."
            )

        writer = cv2.VideoWriter(
            str(OUTPUT),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():

            raise RuntimeError(
                "Cannot initialise video writer."
            )

        print("OPTIMISED A2 VIDEO EXPORT")
        print("Confidence threshold: 0.45")
        print("Mask: feathered rectangle")
        print("Gaussian scale:", SCALE)

        previous_count = None

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            boxes = detections.get(frame_id, [])

            count = len(boxes)

            # Apply the tested optimised blur function.

            blur_start = perf_counter()

            result = efficient_blur(
                frame, boxes, SCALE
            )

            elapsed = perf_counter() - blur_start

            blur_seconds += elapsed

            writer.write(result)

            total_regions += count

            change = (
                0 if previous_count is None
                else count - previous_count
            )

            frame_rows.append({
                "frame_id": frame_id,
                "time_seconds":
                    round(frame_id / fps, 4),
                "detected_faces": count,
                "detection_count_change": change,
                "blur_processing_ms":
                    round(elapsed * 1000, 4)
            })

            # Check every independently annotated frame.

            if frame_id in truth:

                checks = check_ground_truth(
                    frame, boxes, truth[frame_id]
                )

                for check in checks:

                    coverage_rows.append({
                        "frame_id": frame_id,
                        **check
                    })

                save_image(
                    REVIEW / (
                        f"annotated_{frame_id:06d}.png"
                    ),
                    result
                )

            # Save frames without detections for review.

            if count == 0:

                zero_detection_frames.append(frame_id)

                save_image(
                    REVIEW / (
                        f"no_detection_{frame_id:06d}.png"
                    ),
                    result
                )

            previous_count = count

            frame_id += 1

            if frame_id % 100 == 0:

                print(
                    f"Processed: "
                    f"{frame_id}/{expected}"
                )

    finally:

        cap.release()

        if writer is not None:
            writer.release()

    render_seconds = perf_counter() - start

    if frame_id != EXPECTED_FRAMES:

        raise RuntimeError(
            "Unexpected processed frame count."
        )

    if total_regions != EXPECTED_REGIONS:

        raise RuntimeError(
            "Unexpected detection count."
        )

    if len(coverage_rows) != 96:

        raise RuntimeError(
            "Incomplete annotated-face verification."
        )

    # ======================================================
    # 6. FINAL VERIFICATION
    # ======================================================

    verification = verify_video(
        OUTPUT,
        EXPECTED_FRAMES,
        width,
        height,
        fps
    )

    save_csv(
        EVAL_DIR / "frame_metrics.csv",
        frame_rows
    )

    save_csv(
        EVAL_DIR / "face_coverage.csv",
        coverage_rows
    )

    coverage_values = [
        row["protected_core_coverage_percentage"]
        for row in coverage_rows
    ]

    incomplete = [
        row for row in coverage_rows
        if not row["fully_covered"]
    ]

    zero_runs = consecutive_runs(
        zero_detection_frames
    )

    summary = {
        "detector": "YuNet",
        "confidence_threshold": 0.45,
        "temporal_interpolation": False,
        "temporal_support_filtering": False,
        "blur_method": "feathered_rectangle",
        "padding": PADDING,
        "feather": FEATHER,
        "gaussian_scale": SCALE,

        "frames_processed": frame_id,
        "total_face_regions": total_regions,
        "resolution": [width, height],
        "fps": fps,

        "duration_seconds":
            round(frame_id / fps, 4),

        "total_blur_seconds":
            round(blur_seconds, 4),

        "mean_blur_ms_per_frame":
            round(
                blur_seconds / frame_id * 1000, 4
            ),

        "blur_only_fps":
            round(frame_id / blur_seconds, 2),

        "render_and_evidence_seconds":
            round(render_seconds, 4),

        "render_and_evidence_fps":
            round(frame_id / render_seconds, 2),

        "annotated_frames_checked": len(truth),

        "annotated_faces_checked":
            len(coverage_rows),

        "mean_annotated_face_core_coverage":
            round(float(np.mean(coverage_values)), 4),

        "minimum_annotated_face_core_coverage":
            min(coverage_values),

        "fully_covered_annotated_faces":
            len(coverage_rows) - len(incomplete),

        "incomplete_coverage_cases": incomplete,

        "frames_without_detections":
            len(zero_detection_frames),

        "zero_detection_runs": zero_runs,

        "video_verification": verification,

        "human_privacy_review_required": True,

        "output": str(OUTPUT.relative_to(ROOT)),

        "limitations": (
            "Coverage measures intended full-alpha "
            "mask geometry against annotated faces. "
            "It does not prove identity protection. "
            "Annotations are AI-assisted and require "
            "human verification. Rendering uses cached "
            "detections and excludes detector inference. "
            "Full-video visual privacy review is required."
        )
    }

    (EVAL_DIR / "optimised_summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nOPTIMISED A2 RESULTS")

    print(json.dumps(summary, indent=4))

    if not verification["passed"]:

        raise RuntimeError(
            "Final video verification failed."
        )

    if incomplete:

        print(
            "\nWARNING: Some annotated faces "
            "are not fully covered by protected cores. "
            "Review face_coverage.csv."
        )

    print("\nOptimised A2 candidate exported.")
    print("Human privacy review remains required.")


if __name__ == "__main__":
    main()
