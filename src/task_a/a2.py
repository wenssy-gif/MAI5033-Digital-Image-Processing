"""MAI5033 A2 — consolidated face detection and privacy blurring.

Fresh YuNet detections, half-resolution feathered Gaussian blur and
video-specific review corrections. No experimental CSV dependency.
Candidate output is isolated from the existing reviewed video.
"""
from pathlib import Path
from time import perf_counter
import csv
import hashlib
import json
import math

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INPUT_VIDEO = ROOT / "outputs/task_a/a1/street_a1.mp4"
MODEL_PATH = ROOT / "models/face_detection_yunet_2026may.onnx"
OUTPUT_DIR = ROOT / "outputs/task_a/a2/consolidated"
EVAL_DIR = ROOT / "evaluation/task_a/a2/consolidated"
OUTPUT = OUTPUT_DIR / "street_a2_consolidated.avi"

CANDIDATE_THRESHOLD = 0.45
NMS_THRESHOLD = 0.30
TOP_K = 5000
PADDING = 0.20
FEATHER = 0.20
SCALE = 0.50

# Fingerprint from A1 run_003/street_a1_passthrough.json.
REVIEWED_SHA256 = "09fbf97a3b7cd131f09befb39c70b019eae5990c125e11240b25569518f018b6"

# Review-assisted boxes for the fingerprint-matched clip.
CORRECTIONS = {
    # A locally confirmed missed detection between frames 302 and 304.
    303: [(395, 212, 441, 272)],

    # Entering from right boundary.
    929: [(1255, 180, 1455, 500)],
    930: [(1240, 180, 1440, 500)],
    931: [(1225, 180, 1425, 500)],
    932: [(1205, 180, 1405, 500)],

    # Exiting through left boundary.
    995: [(-110, 170, 100, 520)],
    996: [(-135, 170, 75, 520)],
    997: [(-160, 170, 50, 520)],
    998: [(-185, 170, 25, 520)]
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def main():
    """Run fresh detection, blur and export, preserving earlier results."""
    if OUTPUT_DIR.exists() or EVAL_DIR.exists():
        raise FileExistsError("Consolidated run already exists; preserve it before retrying.")
    if not INPUT_VIDEO.is_file():
        raise FileNotFoundError(INPUT_VIDEO)

    start = perf_counter()
    fingerprint = sha256(INPUT_VIDEO)
    apply_corrections = fingerprint == REVIEWED_SHA256
    detector = create_detector()
    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    writer = None
    detection_seconds = blur_seconds = 0.0
    frame_id = automatic_regions = manual_regions = 0
    counts = []
    rows = []
    corrected_frames = []

    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open A1 video.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if min(fps, width, height, expected) <= 0:
            raise RuntimeError("Invalid input metadata.")
        if apply_corrections and (width, height, expected) != (1280, 720, 1034):
            raise RuntimeError("Reviewed input metadata mismatch.")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
        EVAL_DIR.mkdir(parents=True, exist_ok=False)
        writer = cv2.VideoWriter(
            str(OUTPUT), cv2.VideoWriter_fourcc(*"FFV1"),
            fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError("Cannot create output video.")

        print("A2 CONSOLIDATED — FRESH FACE DETECTION")
        print("Reviewed source fingerprint matched:", apply_corrections)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise RuntimeError(f"Invalid input frame shape: {frame_id}")

            t0 = perf_counter()
            automatic = detect_faces(frame, detector)
            detection_seconds += perf_counter() - t0
            manual = CORRECTIONS.get(frame_id, []) if apply_corrections else []

            t0 = perf_counter()
            result = efficient_blur(frame, list(automatic) + list(manual), SCALE)
            blur_seconds += perf_counter() - t0
            writer.write(result)

            for box in automatic:
                rows.append(("automatic", frame_id, *box[:4], box[4]))
            for box in manual:
                rows.append(("review_correction", frame_id, *box[:4], ""))
            counts.append((frame_id, len(automatic), len(manual)))
            automatic_regions += len(automatic)
            manual_regions += len(manual)

            if manual:
                corrected_frames.append(frame_id)
                destination = EVAL_DIR / f"corrected_{frame_id:06d}.png"
                if not cv2.imwrite(str(destination), result):
                    raise IOError(f"Cannot save {destination}")

            frame_id += 1
            if frame_id % 100 == 0:
                print(f"Processed: {frame_id}/{expected}", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    processing_seconds = perf_counter() - start
    verification = verify_video(OUTPUT, expected, width, height, fps)
    if frame_id != expected or not verification["passed"]:
        raise RuntimeError("Output video integrity verification failed.")
    if apply_corrections and set(corrected_frames) != set(CORRECTIONS):
        raise RuntimeError("Incomplete review corrections.")

    with (EVAL_DIR / "detections.csv").open("x", newline="") as file:
        writer_csv = csv.writer(file)
        writer_csv.writerow(["method", "frame_id", "x1", "y1", "x2", "y2", "confidence"])
        writer_csv.writerows(rows)

    with (EVAL_DIR / "frame_counts.csv").open("x", newline="") as file:
        writer_csv = csv.writer(file)
        writer_csv.writerow(["frame_id", "automatic_count", "review_correction_count"])
        writer_csv.writerows(counts)

    elapsed = perf_counter() - start
    summary = {
        "input_sha256": fingerprint,
        "reviewed_source_matched": apply_corrections,
        "confidence_threshold": CANDIDATE_THRESHOLD,
        "nms_threshold": NMS_THRESHOLD,
        "top_k": TOP_K,
        "blur_method": "feathered_rectangle",
        "padding": PADDING,
        "feathering": FEATHER,
        "gaussian_scale": SCALE,
        "temporal_interpolation": False,
        "frames_processed": frame_id,
        "automatic_face_regions": automatic_regions,
        "review_assisted_regions": manual_regions,
        "corrected_frames": corrected_frames,
        "zero_automatic_detection_frames": sum(a == 0 for _, a, _ in counts),
        "detection_seconds": round(detection_seconds, 4),
        "blur_seconds": round(blur_seconds, 4),
        "processing_seconds_including_initialisation_and_encoding": round(processing_seconds, 4),
        "elapsed_seconds_including_verification_and_csv": round(elapsed, 4),
        "end_to_end_fps": round(frame_id / elapsed, 2),
        "video_verification": verification,
        "output": str(OUTPUT.relative_to(ROOT)),
        "human_privacy_review_required": True,
        "limitations": (
            "Fresh automatic detections are not unique individuals. Review corrections "
            "are specific to the fingerprint-matched input. Geometric mask coverage "
            "does not establish anonymity. Audio is not preserved."
        )
    }
    with (EVAL_DIR / "consolidated_summary.json").open("x") as file:
        json.dump(summary, file, indent=4)

    print("\nA2 CONSOLIDATED RESULTS")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
