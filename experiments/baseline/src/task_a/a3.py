
"""
MAI5033 - Task A3: Presenter Video Overlay

Aspect-ratio-preserving resizing, frame synchronisation,
automatic looping and output verification.
"""

from pathlib import Path
from time import perf_counter
import math
import json

import cv2
import numpy as np

from a2 import verify_video


# 1. Configuration

ROOT = Path(__file__).resolve().parents[2]

BACKGROUND = (
    ROOT / "outputs/task_a/a2/consolidated/street_a2_consolidated.mp4"
)

PRESENTER = ROOT / "Task_A:" / "talking.mp4"

OUTPUT_DIR = ROOT / "outputs/task_a/a3"
EVAL_DIR = ROOT / "evaluation/task_a/a3"

OUTPUT = OUTPUT_DIR / "street_a3.mp4"

OVERLAY_RATIO = 0.20
MARGIN = 10


# 2. Presenter overlay

def main():

    if OUTPUT.exists():
        raise FileExistsError("A3 output already exists.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    background = cv2.VideoCapture(str(BACKGROUND))
    presenter = cv2.VideoCapture(str(PRESENTER))

    writer = None
    start = perf_counter()

    try:

        if not background.isOpened():
            raise RuntimeError("Cannot open background.")

        if not presenter.isOpened():
            raise RuntimeError("Cannot open presenter.")

        fps = background.get(cv2.CAP_PROP_FPS)
        width = int(background.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(background.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(background.get(cv2.CAP_PROP_FRAME_COUNT))

        p_fps = presenter.get(cv2.CAP_PROP_FPS)
        p_count = int(presenter.get(cv2.CAP_PROP_FRAME_COUNT))
        p_width = int(presenter.get(cv2.CAP_PROP_FRAME_WIDTH))
        p_height = int(presenter.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if min(
            fps, width, height, total,
            p_fps, p_count, p_width, p_height
        ) <= 0:
            raise RuntimeError("Invalid video metadata.")

        # Resize without distorting the presenter.
        ow = max(1, round(width * OVERLAY_RATIO))
        oh = max(1, round(ow * p_height / p_width))

        x = y = MARGIN

        if x + ow > width or y + oh > height:
            raise ValueError("Overlay exceeds frame boundaries.")

        writer = cv2.VideoWriter(
            str(OUTPUT),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError("Cannot create output video.")

        frame_id = 0
        current_cycle = 0
        current_index = -1
        loop_starts = [0]
        overlay = None
        roi_checks = []

        print("A3 PRESENTER OVERLAY")
        print("Background frames:", total)
        print("Presenter frames:", p_count)
        print("Overlay size:", ow, oh)

        while True:

            ok, frame = background.read()

            if not ok:
                break

            # Synchronise using the output video clock.
            absolute_index = math.floor(
                frame_id * p_fps / fps + 1e-9
            )

            cycle, target = divmod(
                absolute_index, p_count
            )

            # Restart presenter at each new loop.
            if cycle != current_cycle:

                presenter.release()

                presenter = cv2.VideoCapture(
                    str(PRESENTER)
                )

                if not presenter.isOpened():
                    raise RuntimeError("Cannot restart presenter.")

                current_index = -1
                current_cycle = cycle
                loop_starts.append(frame_id)

            # Decode sequentially.
            while current_index < target:

                ok, p_frame = presenter.read()

                if not ok:
                    raise RuntimeError("Presenter decoding failed.")

                current_index += 1

                if current_index == target:

                    interpolation = (
                        cv2.INTER_AREA
                        if ow < p_width
                        else cv2.INTER_LINEAR
                    )

                    overlay = cv2.resize(
                        p_frame,
                        (ow, oh),
                        interpolation=interpolation
                    )

            if overlay is None:
                raise RuntimeError("Missing presenter frame.")

            # Insert presenter into the selected ROI.
            result = frame.copy()

            result[y:y+oh, x:x+ow] = overlay

            writer.write(result)

            # Save representative evidence.
            if (
                frame_id in loop_starts
                or target == p_count - 1
                or frame_id % max(1, round(fps * 5)) == 0
                or frame_id == total - 1
            ):

                mask = np.ones(
                    (height, width), dtype=bool
                )

                mask[y:y+oh, x:x+ow] = False

                roi_checks.append(
                    bool(np.array_equal(
                        frame[mask], result[mask]
                    ))
                )

                saved = cv2.imwrite(
                    str(EVAL_DIR / f"frame_{frame_id:06d}.png"),
                    result
                )

                if not saved:
                    raise IOError("Cannot save evidence image.")

            frame_id += 1

            if frame_id % 100 == 0:
                print(f"Processed: {frame_id}/{total}")

    finally:

        background.release()
        presenter.release()

        if writer is not None:
            writer.release()

    # 3. Verification

    if frame_id != total:
        raise RuntimeError("Frame count mismatch.")

    verification = verify_video(
        OUTPUT, total, width, height, fps
    )

    summary = {
        "frames_processed": frame_id,
        "resolution": [width, height],
        "fps": fps,
        "duration_seconds": round(frame_id / fps, 4),
        "overlay_position": [x, y],
        "overlay_size": [ow, oh],
        "original_aspect_ratio": p_width / p_height,
        "overlay_aspect_ratio": ow / oh,
        "presenter_frames": p_count,
        "presenter_fps": p_fps,
        "loop_start_frames": loop_starts,
        "outside_roi_checks": len(roi_checks),
        "outside_roi_unchanged": all(roi_checks),
        "processing_seconds": round(perf_counter() - start, 4),
        "video_verification": verification,
        "audio_preserved": False,
        "output": str(OUTPUT.relative_to(ROOT))
    }

    (EVAL_DIR / "a3_summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nA3 RESULTS")
    print(json.dumps(summary, indent=4))

    if not verification["passed"] or not all(roi_checks):
        raise RuntimeError("A3 verification failed.")

    print("\nA3 completed successfully.")


if __name__ == "__main__":
    main()

