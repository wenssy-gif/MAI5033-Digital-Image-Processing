
"""
MAI5033 - Task A5: End-screen Integration

Concatenate the processed street video and the original
end-screen video while preserving resolution, frame rate,
frame sequence and duration.
"""

from pathlib import Path
from time import perf_counter
import json
import math

import cv2

from a2 import verify_video


# 1. Configuration

ROOT = Path(__file__).resolve().parents[2]

STREET = ROOT / "outputs/task_a/a4/street_a4.mp4"

ENDSCREEN = ROOT / "Task_A:" / "endscreen.mp4"

OUTPUT_DIR = ROOT / "outputs/task_a/a5"
EVAL_DIR = ROOT / "evaluation/task_a/a5"

OUTPUT = OUTPUT_DIR / "task_a_final.mp4"


# 2. Read video properties

def get_properties(cap):

    if not cap.isOpened():
        raise RuntimeError("Cannot open input video.")

    properties = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    }

    if min(properties.values()) <= 0:
        raise ValueError("Invalid video metadata.")

    return properties


# 3. Concatenate both videos

def main():

    if OUTPUT.exists():
        raise FileExistsError("A5 output already exists.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    street = cv2.VideoCapture(str(STREET))
    endscreen = cv2.VideoCapture(str(ENDSCREEN))

    writer = None
    start = perf_counter()

    try:

        street_info = get_properties(street)
        end_info = get_properties(endscreen)

        width = street_info["width"]
        height = street_info["height"]
        fps = street_info["fps"]

        # Confirm both videos have compatible properties.
        if (
            width != end_info["width"]
            or height != end_info["height"]
        ):
            raise ValueError("Video resolutions do not match.")

        if not math.isclose(
            fps, end_info["fps"], abs_tol=0.001
        ):
            raise ValueError("Video frame rates do not match.")

        expected = (
            street_info["frames"] + end_info["frames"]
        )

        writer = cv2.VideoWriter(
            str(OUTPUT),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError("Cannot create final video.")

        print("A5 END-SCREEN INTEGRATION")
        print("Street frames:", street_info["frames"])
        print("End-screen frames:", end_info["frames"])
        print("Expected total frames:", expected)

        total_written = 0
        segment_counts = {}

        segments = [
            ("street", street, street_info["frames"]),
            ("endscreen", endscreen, end_info["frames"])
        ]

        for name, cap, expected_segment in segments:

            segment_count = 0

            while True:

                ok, frame = cap.read()

                if not ok:
                    break

                if frame.shape[:2] != (height, width):
                    raise RuntimeError("Unexpected frame shape.")

                # Write directly without additional overlays.
                writer.write(frame)

                # Save first and last frames of each segment.
                if segment_count in (
                    0, expected_segment - 1
                ):

                    path = (
                        EVAL_DIR /
                        f"{name}_{total_written:06d}.png"
                    )

                    if not cv2.imwrite(str(path), frame):
                        raise IOError("Cannot save evidence.")

                segment_count += 1
                total_written += 1

                if total_written % 100 == 0:
                    print(
                        f"Processed: {total_written}/{expected}"
                    )

            if segment_count != expected_segment:
                raise RuntimeError(
                    f"{name} frame count mismatch."
                )

            segment_counts[name] = segment_count

    finally:

        street.release()
        endscreen.release()

        if writer is not None:
            writer.release()

    # 4. Verify the final video

    if total_written != expected:
        raise RuntimeError("Final frame count mismatch.")

    verification = verify_video(
        OUTPUT, expected, width, height, fps
    )

    elapsed = perf_counter() - start

    summary = {
        "street_frames": segment_counts["street"],
        "endscreen_frames": segment_counts["endscreen"],
        "total_frames": total_written,

        "resolution": [width, height],
        "fps": fps,

        "street_duration_seconds": round(
            segment_counts["street"] / fps, 4
        ),

        "endscreen_duration_seconds": round(
            segment_counts["endscreen"] / fps, 4
        ),

        "total_duration_seconds": round(
            total_written / fps, 4
        ),

        "transition_frame": segment_counts["street"],

        "transition_time_seconds": round(
            segment_counts["street"] / fps, 4
        ),

        "transition_method": "direct_cut",

        "additional_endscreen_overlays": False,

        "processing_seconds": round(elapsed, 4),

        "processing_fps": round(
            total_written / elapsed, 2
        ),

        "video_verification": verification,

        "audio_preserved": False,

        "output": str(OUTPUT.relative_to(ROOT))
    }

    (EVAL_DIR / "a5_summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nA5 RESULTS")
    print(json.dumps(summary, indent=4))

    if not verification["passed"]:
        raise RuntimeError("Final video verification failed.")

    print("\nA5 completed successfully.")


if __name__ == "__main__":
    main()
