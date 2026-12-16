
"""
MAI5033 Digital Image Processing for Computer Vision
Task A2: Face Detection and Blurring

Methods:
1. YuNet confidence threshold baseline.
2. Lower-confidence face detection.
3. Temporal gap interpolation.
4. Adaptive Gaussian face blurring.
"""

from pathlib import Path
from datetime import datetime
from time import perf_counter
import csv
import json
import math

import cv2
import numpy as np


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_VIDEO = (
    ROOT / "outputs" / "task_a" / "a1" / "street_a1.mp4"
)

MODEL_PATH = (
    ROOT / "models" / "face_detection_yunet_2026may.onnx"
)

BASELINE_THRESHOLD = 0.60
CANDIDATE_THRESHOLD = 0.45

NMS_THRESHOLD = 0.30
TOP_K = 5000

MAX_MISSING_FRAMES = 3
MATCH_IOU = 0.25

FACE_PADDING = 0.20

SAMPLE_SECONDS = [
    0, 2, 5, 8, 10, 12, 15,
    17, 20, 23, 26, 29, 32, 34
]


# ==========================================================
# 2. BOUNDING BOX UTILITIES
# ==========================================================

def calculate_iou(box_a, box_b):
    """Calculate intersection over union between two boxes."""

    ax1, ay1, ax2, ay2 = box_a[:4]
    bx1, by1, bx2, by2 = box_b[:4]

    intersection_width = max(
        0, min(ax2, bx2) - max(ax1, bx1)
    )

    intersection_height = max(
        0, min(ay2, by2) - max(ay1, by1)
    )

    intersection = intersection_width * intersection_height

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def expanded_box(box, width, height):
    """Expand the detected face region and clip to image bounds."""

    x1, y1, x2, y2 = box[:4]

    pad_x = (x2 - x1) * FACE_PADDING
    pad_y = (y2 - y1) * FACE_PADDING

    return (
        max(0, math.floor(x1 - pad_x)),
        max(0, math.floor(y1 - pad_y)),
        min(width, math.ceil(x2 + pad_x)),
        min(height, math.ceil(y2 + pad_y))
    )


# ==========================================================
# 3. FACE DETECTION
# ==========================================================

def create_detector():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    return cv2.FaceDetectorYN.create(
        str(MODEL_PATH),
        "",
        (320, 320),
        CANDIDATE_THRESHOLD,
        NMS_THRESHOLD,
        TOP_K
    )


def detect_faces(frame, detector):
    """Return face coordinates and detection confidence."""

    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(frame)

    detections = []

    if faces is not None:

        for face in faces:

            if not np.all(np.isfinite(face)):
                continue

            x, y, w, h = map(float, face[:4])
            confidence = float(face[-1])

            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(width), x + w)
            y2 = min(float(height), y + h)

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(
                (x1, y1, x2, y2, confidence)
            )

    return detections


# ==========================================================
# 4. TEMPORAL GAP INTERPOLATION
# ==========================================================

def interpolate_gaps(raw_detections):
    """
    Fill short detection gaps between matching face boxes.

    Interpolation is applied only when a face is detected
    both before and after a short missing interval.
    """

    improved = [list(boxes) for boxes in raw_detections]

    active_tracks = {}
    next_track_id = 0
    recovered_boxes = 0

    for frame_id, detections in enumerate(raw_detections):

        # Remove expired tracks.
        active_tracks = {
            track_id: track
            for track_id, track in active_tracks.items()
            if frame_id - track[0] <= MAX_MISSING_FRAMES + 1
        }

        possible_matches = []

        for track_id, (last_frame, last_box) in active_tracks.items():

            for detection_id, box in enumerate(detections):

                overlap = calculate_iou(last_box, box)

                if overlap >= MATCH_IOU:

                    possible_matches.append(
                        (overlap, track_id, detection_id)
                    )

        possible_matches.sort(reverse=True)

        used_tracks = set()
        used_detections = set()

        for _, track_id, detection_id in possible_matches:

            if track_id in used_tracks:
                continue

            if detection_id in used_detections:
                continue

            last_frame, last_box = active_tracks[track_id]
            current_box = detections[detection_id]

            gap = frame_id - last_frame

            if 1 < gap <= MAX_MISSING_FRAMES + 1:

                for step in range(1, gap):

                    ratio = step / gap

                    coordinates = tuple(
                        (1 - ratio) * last_box[k]
                        + ratio * current_box[k]
                        for k in range(4)
                    )

                    # -1 identifies an interpolated region,
                    # rather than a model confidence score.
                    estimated_box = coordinates + (-1.0,)

                    target_frame = last_frame + step

                    duplicate = any(
                        calculate_iou(estimated_box, existing)
                        >= 0.50
                        for existing in improved[target_frame]
                    )

                    if not duplicate:

                        improved[target_frame].append(
                            estimated_box
                        )

                        recovered_boxes += 1

            active_tracks[track_id] = (
                frame_id, current_box
            )

            used_tracks.add(track_id)
            used_detections.add(detection_id)

        for detection_id, box in enumerate(detections):

            if detection_id not in used_detections:

                active_tracks[next_track_id] = (
                    frame_id, box
                )

                next_track_id += 1

    return improved, recovered_boxes


# ==========================================================
# 5. ADAPTIVE GAUSSIAN BLUR
# ==========================================================

def blur_faces(frame, boxes):
    """Blur expanded face regions without changing other pixels."""

    result = frame.copy()

    height, width = result.shape[:2]

    for box in boxes:

        x1, y1, x2, y2 = expanded_box(
            box, width, height
        )

        if x2 <= x1 or y2 <= y1:
            continue

        roi = result[y1:y2, x1:x2]

        # Larger faces require stronger blurring.
        sigma = max(
            8.0,
            min(roi.shape[:2]) * 0.28
        )

        result[y1:y2, x1:x2] = cv2.GaussianBlur(
            roi,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        )

    return result


def draw_boxes(frame, boxes):
    """Draw bounding boxes for local evaluation only."""

    result = frame.copy()
    height, width = result.shape[:2]

    for box in boxes:

        x1, y1, x2, y2 = expanded_box(
            box, width, height
        )

        interpolated = box[4] < 0

        colour = (
            (0, 165, 255)
            if interpolated
            else (0, 255, 0)
        )

        label = (
            "Interpolated"
            if interpolated
            else f"{box[4]:.2f}"
        )

        cv2.rectangle(
            result,
            (x1, y1),
            (x2 - 1, y2 - 1),
            colour,
            2
        )

        cv2.putText(
            result,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            colour,
            1,
            cv2.LINE_AA
        )

    return result


# ==========================================================
# 6. VISUAL COMPARISON
# ==========================================================

def comparison_panel(
    frame,
    baseline,
    alternative,
    improved,
    blurred
):

    images = [
        (
            draw_boxes(frame, baseline),
            "Baseline: threshold 0.60"
        ),
        (
            draw_boxes(frame, alternative),
            "Alternative: threshold 0.45"
        ),
        (
            draw_boxes(frame, improved),
            "Improved: temporal interpolation"
        ),
        (
            blurred,
            "Adaptive Gaussian blur"
        )
    ]

    panels = []

    for image, label in images:

        panel = cv2.resize(image, (640, 360))

        cv2.rectangle(
            panel, (0, 0), (640, 30), (0, 0, 0), -1
        )

        cv2.putText(
            panel,
            label,
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        panels.append(panel)

    top = np.hstack(panels[:2])
    bottom = np.hstack(panels[2:])

    return np.vstack([top, bottom])


def save_image(path, image):

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Unable to save {path}")


# ==========================================================
# 7. OUTPUT VIDEO VERIFICATION
# ==========================================================

def verify_video(path, expected_frames, width, height, fps):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError("Cannot reopen output video.")

    decoded = 0
    shape_errors = 0

    try:

        output_fps = cap.get(cv2.CAP_PROP_FPS)

        while True:

            success, frame = cap.read()

            if not success:
                break

            decoded += 1

            if frame.shape[:2] != (height, width):
                shape_errors += 1

    finally:
        cap.release()

    return {
        "expected_frames": expected_frames,
        "decoded_frames": decoded,
        "output_fps": output_fps,
        "shape_errors": shape_errors,
        "passed": (
            decoded == expected_frames
            and shape_errors == 0
            and abs(output_fps - fps) < 0.05
        )
    }


# ==========================================================
# 8. MAIN PROCESSING PIPELINE
# ==========================================================

def main():

    start_time = perf_counter()

    if not INPUT_VIDEO.is_file():
        raise FileNotFoundError(INPUT_VIDEO)

    run_id = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        ROOT / "outputs" / "task_a" / "a2" / run_id
    )

    evaluation_dir = (
        ROOT / "evaluation" / "task_a" / "a2" / run_id
    )

    figures_dir = evaluation_dir / "figures"
    samples_dir = evaluation_dir / "samples"

    output_dir.mkdir(parents=True, exist_ok=False)
    figures_dir.mkdir(parents=True, exist_ok=False)
    samples_dir.mkdir(parents=True, exist_ok=False)

    output_video = output_dir / "street_a2_candidate.mp4"

    detector = create_detector()

    cap = cv2.VideoCapture(str(INPUT_VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Cannot open A1 output.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid source video metadata.")

    print("A2 Face Detection and Blurring")
    print("Input:", INPUT_VIDEO)
    print(f"Resolution: {width} x {height}")
    print("FPS:", fps)
    print("Expected frames:", expected_frames)

    # ------------------------------------------------------
    # PASS 1: Detect faces in every frame.
    # ------------------------------------------------------

    alternative = []
    detection_time = 0.0

    print("\nPass 1: Detecting faces...")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            t0 = perf_counter()

            boxes = detect_faces(frame, detector)

            detection_time += perf_counter() - t0

            alternative.append(boxes)

            if len(alternative) % 100 == 0:

                print(
                    f"Detected frames: "
                    f"{len(alternative)}/{expected_frames}"
                )

    finally:
        cap.release()

    frame_count = len(alternative)

    if frame_count == 0:
        raise RuntimeError("No frames decoded.")

    if expected_frames > 0 and frame_count != expected_frames:
        raise RuntimeError("Source frame count mismatch.")

    # Derive the baseline from shared detections using
    # the higher confidence threshold.

    baseline = [
        [
            box for box in boxes
            if box[4] >= BASELINE_THRESHOLD
        ]
        for boxes in alternative
    ]

    improved, interpolated_count = interpolate_gaps(
        alternative
    )

    print("\nFace detection completed.")
    print("Baseline boxes:", sum(map(len, baseline)))
    print("Alternative boxes:", sum(map(len, alternative)))
    print("Improved boxes:", sum(map(len, improved)))
    print("Interpolated boxes:", interpolated_count)

    # ------------------------------------------------------
    # PASS 2: Apply blurring and export the video.
    # ------------------------------------------------------

    print("\nPass 2: Applying face blurring...")

    cap = cv2.VideoCapture(str(INPUT_VIDEO))

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not cap.isOpened() or not writer.isOpened():

        cap.release()
        writer.release()

        raise RuntimeError("Cannot initialise video export.")

    sample_frames = {
        round(second * fps)
        for second in SAMPLE_SECONDS
    }

    blur_time = 0.0
    written = 0

    try:

        for frame_id in range(frame_count):

            success, frame = cap.read()

            if not success:
                raise RuntimeError(
                    f"Failed to read frame {frame_id}"
                )

            t0 = perf_counter()

            blurred = blur_faces(
                frame, improved[frame_id]
            )

            blur_time += perf_counter() - t0

            writer.write(blurred)
            written += 1

            if frame_id in sample_frames:

                save_image(
                    samples_dir / f"frame_{frame_id:06d}.png",
                    frame
                )

                panel = comparison_panel(
                    frame,
                    baseline[frame_id],
                    alternative[frame_id],
                    improved[frame_id],
                    blurred
                )

                save_image(
                    figures_dir /
                    f"comparison_{frame_id:06d}.png",
                    panel
                )

            if written % 100 == 0:

                print(
                    f"Processed frames: "
                    f"{written}/{frame_count}"
                )

    finally:

        cap.release()
        writer.release()

    # ------------------------------------------------------
    # 9. SAVE EXPERIMENTAL EVIDENCE
    # ------------------------------------------------------

    counts_path = evaluation_dir / "frame_counts.csv"

    with counts_path.open("w", newline="") as file:

        csv_writer = csv.writer(file)

        csv_writer.writerow([
            "frame_id",
            "time_seconds",
            "baseline_count",
            "alternative_count",
            "improved_count",
            "interpolated_count"
        ])

        for i in range(frame_count):

            csv_writer.writerow([
                i,
                round(i / fps, 4),
                len(baseline[i]),
                len(alternative[i]),
                len(improved[i]),
                sum(box[4] < 0 for box in improved[i])
            ])

    boxes_path = evaluation_dir / "detections.csv"

    with boxes_path.open("w", newline="") as file:

        csv_writer = csv.writer(file)

        csv_writer.writerow([
            "method", "frame_id",
            "x1", "y1", "x2", "y2",
            "confidence", "interpolated"
        ])

        methods = {
            "baseline": baseline,
            "alternative": alternative,
            "improved": improved
        }

        for method, frames in methods.items():

            for frame_id, boxes in enumerate(frames):

                for box in boxes:

                    csv_writer.writerow([
                        method,
                        frame_id,
                        *box[:4],
                        box[4] if box[4] >= 0 else "",
                        box[4] < 0
                    ])

    verification = verify_video(
        output_video,
        frame_count,
        width,
        height,
        fps
    )

    summary = {
        "run_id": run_id,
        "opencv_version": cv2.__version__,
        "model": MODEL_PATH.name,
        "input": str(INPUT_VIDEO.relative_to(ROOT)),
        "output": str(output_video.relative_to(ROOT)),
        "width": width,
        "height": height,
        "fps": fps,
        "frames_processed": written,
        "baseline_threshold": BASELINE_THRESHOLD,
        "candidate_threshold": CANDIDATE_THRESHOLD,
        "maximum_missing_frames": MAX_MISSING_FRAMES,
        "matching_iou": MATCH_IOU,
        "face_padding": FACE_PADDING,
        "baseline_total_boxes": sum(map(len, baseline)),
        "alternative_total_boxes": sum(map(len, alternative)),
        "improved_total_boxes": sum(map(len, improved)),
        "interpolated_boxes": interpolated_count,
        "baseline_frames_with_detections": sum(
            bool(boxes) for boxes in baseline
        ),
        "improved_frames_with_detections": sum(
            bool(boxes) for boxes in improved
        ),
        "detection_seconds": round(detection_time, 4),
        "blur_seconds": round(blur_time, 4),
        "detector_processing_fps": round(
            frame_count / max(detection_time, 1e-9), 2
        ),
        "total_seconds": round(
            perf_counter() - start_time, 4
        ),
        "video_verification": verification,
        "privacy_review_required": True,
        "limitations": (
            "Detection counts are not ground-truth accuracy. "
            "Temporal interpolation may associate different faces. "
            "Manual evaluation is required before final selection."
        )
    }

    summary_path = evaluation_dir / "run_summary.json"

    with summary_path.open("w") as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("A2 PROCESSING RESULTS")
    print("=" * 60)

    print(json.dumps(summary, indent=4))

    print("\nEvaluation directory:", evaluation_dir)

    if not verification["passed"]:
        raise RuntimeError("Output video verification failed.")

    print("\nA2 candidate video successfully generated.")
    print("Manual accuracy and privacy review still required.")


if __name__ == "__main__":
    main()
