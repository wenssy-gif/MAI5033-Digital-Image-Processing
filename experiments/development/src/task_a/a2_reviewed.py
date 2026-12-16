
"""
MAI5033 - A2 Final Privacy Safeguard

Apply the selected optimised algorithm with separately
documented human-assisted boundary corrections.

These corrections are specific to the reviewed video.
They are not automatic YuNet detections.
"""

from pathlib import Path
from time import perf_counter
import json

import cv2

from a2 import verify_video
from a2_speed_study import efficient_blur
from a2_blur_study import load_detections

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "outputs/task_a/a1/street_a1.mp4"

OUTPUT_DIR = ROOT / "outputs/task_a/a2/reviewed"

EVAL_DIR = ROOT / "evaluation/task_a/a2/reviewed"

OUTPUT = OUTPUT_DIR / "street_a2_reviewed.mp4"

SCALE = 0.50

# Human-assisted boundary corrections.
# Format: x1, y1, x2, y2
#
# Virtual boxes may extend outside the image.
# efficient_blur clips the processing ROI safely.

CORRECTIONS = {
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


def main():

    if OUTPUT.exists():
        raise FileExistsError(
            "Reviewed output already exists."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    detections = load_detections()

    cap = cv2.VideoCapture(str(INPUT))

    if not cap.isOpened():
        raise RuntimeError("Cannot open A1 video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if (width, height, expected) != (1280, 720, 1034):
        cap.release()
        raise RuntimeError(
            "Input does not match the reviewed video."
        )

    writer = cv2.VideoWriter(
        str(OUTPUT),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        writer.release()
        raise RuntimeError("Cannot create output.")

    start = perf_counter()

    frame_id = 0
    automatic_regions = 0
    manual_regions = 0
    corrected_frames = []

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            automatic = detections.get(frame_id, [])
            manual = CORRECTIONS.get(frame_id, [])

            boxes = list(automatic) + list(manual)

            result = efficient_blur(
                frame, boxes, SCALE
            )

            writer.write(result)

            automatic_regions += len(automatic)
            manual_regions += len(manual)

            if manual:

                corrected_frames.append(frame_id)

                saved = cv2.imwrite(
                    str(
                        EVAL_DIR /
                        f"corrected_{frame_id:06d}.png"
                    ),
                    result
                )

                if not saved:
                    raise IOError(
                        "Cannot save correction evidence."
                    )

            frame_id += 1

            if frame_id % 100 == 0:
                print(f"Processed: {frame_id}/{expected}")

    finally:

        cap.release()
        writer.release()

    render_seconds = perf_counter() - start

    verification = verify_video(
        OUTPUT,
        expected,
        width,
        height,
        fps
    )

    if frame_id != expected:
        raise RuntimeError("Frame count mismatch.")

    if automatic_regions != 4072:
        raise RuntimeError("Detection count mismatch.")

    if set(corrected_frames) != set(CORRECTIONS):
        raise RuntimeError("Incomplete corrections.")

    summary = {
        "confidence_threshold": 0.45,
        "blur_method": "feathered_rectangle",
        "gaussian_scale": SCALE,
        "frames_processed": frame_id,
        "automatic_face_regions": automatic_regions,
        "human_assisted_regions": manual_regions,
        "corrected_frames": corrected_frames,
        "manual_correction_boxes": CORRECTIONS,
        "render_seconds": round(render_seconds, 4),
        "render_fps": round(
            frame_id / render_seconds, 2
        ),
        "video_verification": verification,
        "output": str(OUTPUT.relative_to(ROOT)),
        "human_privacy_review_required": True,
        "limitations": (
            "Boundary corrections are video-specific "
            "human-assisted safeguards. They must not "
            "be counted as automatic detections or used "
            "to inflate detector evaluation metrics."
        )
    }

    (EVAL_DIR / "reviewed_summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nFINAL A2 PRIVACY REVIEW RESULTS")
    print(json.dumps(summary, indent=4))

    if not verification["passed"]:
        raise RuntimeError("Video verification failed.")

    print("\nReviewed A2 candidate exported.")


if __name__ == "__main__":
    main()
