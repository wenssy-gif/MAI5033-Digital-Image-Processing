
"""
MAI5033 - Task A2 Final Export

Reuse existing face detections to generate the
privacy-oriented deployment candidate.

Experimental selection: baseline (0.60).
Deployment candidate: alternative (0.45).
"""

from pathlib import Path
from datetime import datetime
from time import perf_counter
import csv
import json

import cv2

from a2 import blur_faces, verify_video


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

RUN = (
    ROOT / "evaluation" / "task_a" / "a2"
    / "run_20261213_225725_484771"
)

INPUT_VIDEO = (
    ROOT / "outputs" / "task_a" / "a1"
    / "street_a1.mp4"
)

FINAL_METHOD = "alternative"

OUTPUT_DIR = (
    ROOT / "outputs" / "task_a" / "a2"
    / "final"
)

OUTPUT_VIDEO = OUTPUT_DIR / "street_a2_final.mp4"
SUMMARY_PATH = OUTPUT_DIR / "final_summary.json"


# ==========================================================
# 2. LOAD EXISTING DETECTIONS
# ==========================================================

def load_detections():

    detections = {}

    with (RUN / "detections.csv").open() as file:

        for row in csv.DictReader(file):

            if row["method"] != FINAL_METHOD:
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

    if not detections:
        raise RuntimeError("No detections found.")

    return detections


# ==========================================================
# 3. FINAL VIDEO PROCESSING
# ==========================================================

def main():

    start = perf_counter()

    if OUTPUT_VIDEO.exists() or SUMMARY_PATH.exists():
        raise FileExistsError(
            "Final output already exists. "
            "Back it up before running again."
        )

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    detections = load_detections()

    metrics = json.loads(
        (RUN / "evaluation_metrics.json").read_text()
    )

    if (
        metrics["total_annotated_frames"] != 14
        or metrics["ground_truth_faces"] <= 0
    ):
        raise RuntimeError("Invalid evaluation data.")

    cap = cv2.VideoCapture(str(INPUT_VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Cannot open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    expected_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if min(fps, width, height, expected_frames) <= 0:
        cap.release()
        raise RuntimeError("Invalid video metadata.")

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        writer.release()
        raise RuntimeError("Cannot create output video.")

    frame_id = 0
    total_boxes = 0
    frames_without_detections = []

    print("A2 FINAL VIDEO EXPORT")
    print("Deployment method:", FINAL_METHOD)
    print("Confidence threshold: 0.45")
    print("Temporal interpolation: Disabled")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            boxes = detections.get(frame_id, [])

            if not boxes:
                frames_without_detections.append(
                    frame_id
                )

            blurred = blur_faces(frame, boxes)

            writer.write(blurred)

            total_boxes += len(boxes)
            frame_id += 1

            if frame_id % 100 == 0:

                print(
                    f"Processed: "
                    f"{frame_id}/{expected_frames}"
                )

    finally:

        cap.release()
        writer.release()

    if frame_id != expected_frames:
        raise RuntimeError("Input frame count mismatch.")

    verification = verify_video(
        OUTPUT_VIDEO,
        expected_frames,
        width,
        height,
        fps
    )

    summary = {
        "created_at": datetime.now().isoformat(),
        "experimental_selected_method":
            metrics["selected_method"],
        "deployment_candidate": FINAL_METHOD,
        "confidence_threshold": 0.45,
        "temporal_interpolation": False,
        "frames_processed": frame_id,
        "total_face_regions": total_boxes,
        "resolution": [width, height],
        "fps": fps,
        "processing_seconds": round(
            perf_counter() - start, 4
        ),
        "frames_without_detections":
            frames_without_detections,
        "video_verification": verification,
        "selection_reason": (
            "Post-evaluation privacy-oriented decision. "
            "Alternative achieved full sampled recall "
            "with fewer false positives than interpolation."
        ),
        "output": str(
            OUTPUT_VIDEO.relative_to(ROOT)
        ),
        "human_privacy_review_required": True,
        "limitations": (
            "AI-assisted annotations require human review. "
            "Sampled recall does not guarantee complete "
            "anonymisation throughout the video."
        )
    }

    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=4)
    )

    print("\nFINAL A2 SUMMARY")
    print(json.dumps(summary, indent=4))

    if not verification["passed"]:
        raise RuntimeError("Video verification failed.")

    print("\nFinal A2 candidate successfully exported.")


if __name__ == "__main__":
    main()
