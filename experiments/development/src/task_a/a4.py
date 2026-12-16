
"""
MAI5033 - Task A4: Watermark Integration

Aspect-ratio-preserving watermark resizing,
transparent alpha blending and output verification.
"""

from pathlib import Path
from time import perf_counter
import json

import cv2
import numpy as np

from a2 import verify_video


# 1. Configuration

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "outputs/task_a/a3/street_a3.mp4"

ASSETS = ROOT / "Task_A:"

OUTPUT_DIR = ROOT / "outputs/task_a/a4"
EVAL_DIR = ROOT / "evaluation/task_a/a4"

OUTPUT = OUTPUT_DIR / "street_a4.mp4"

MARGIN = 20
OPACITY = 1.0


# 2. Prepare transparent watermarks

def prepare_watermark(path, target_width):

    image = cv2.imread(
        str(path), cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise FileNotFoundError(path)

    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError("Watermark must contain BGRA channels.")

    # Remove unnecessary transparent padding.
    alpha = image[:, :, 3]

    ys, xs = np.where(alpha > 0)

    if len(xs) == 0:
        raise ValueError("Watermark is completely transparent.")

    cropped = image[
        ys.min():ys.max()+1,
        xs.min():xs.max()+1
    ]

    h, w = cropped.shape[:2]

    target_height = max(
        1, round(target_width * h / w)
    )

    size = (target_width, target_height)

    # Premultiply colours before resizing.
    # This reduces unwanted transparent-edge halos.
    colours = cropped[:, :, :3].astype(np.float32)

    alpha = cropped[:, :, 3].astype(np.float32) / 255.0

    premultiplied = colours * alpha[:, :, None]

    interpolation = (
        cv2.INTER_AREA
        if target_width < w
        else cv2.INTER_LINEAR
    )

    resized_colours = cv2.resize(
        premultiplied, size,
        interpolation=interpolation
    )

    resized_alpha = cv2.resize(
        alpha, size,
        interpolation=interpolation
    )

    return resized_colours, resized_alpha


# 3. Alpha compositing

def apply_watermark(frame, watermark, x, y, opacity):

    colours, alpha = watermark

    h, w = alpha.shape

    height, width = frame.shape[:2]

    if x < 0 or y < 0 or x+w > width or y+h > height:
        raise ValueError("Watermark exceeds frame boundaries.")

    roi = frame[y:y+h, x:x+w]

    effective_alpha = alpha[:, :, None] * opacity

    # Premultiplied alpha compositing.
    blended = (
        colours * opacity
        + roi.astype(np.float32) * (1 - effective_alpha)
    )

    frame[y:y+h, x:x+w] = np.clip(
        np.rint(blended), 0, 255
    ).astype(np.uint8)


# 4. Process video

def main():

    if OUTPUT.exists():
        raise FileExistsError("A4 output already exists.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    wm1 = prepare_watermark(
        ASSETS / "watermark1.png", 150
    )

    wm2 = prepare_watermark(
        ASSETS / "watermark2.png", 40
    )

    cap = cv2.VideoCapture(str(INPUT))

    writer = None
    start = perf_counter()

    try:

        if not cap.isOpened():
            raise RuntimeError("Cannot open A3 video.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if min(fps, width, height, total) <= 0:
            raise RuntimeError("Invalid video metadata.")

        h1, w1 = wm1[1].shape
        h2, w2 = wm2[1].shape

        # Top-right watermark.
        x1 = width - w1 - MARGIN
        y1 = MARGIN

        # Bottom-right watermark.
        x2 = width - w2 - MARGIN
        y2 = height - h2 - MARGIN

        writer = cv2.VideoWriter(
            str(OUTPUT),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError("Cannot create video.")

        # Identify pixels that should remain untouched.
        support = np.zeros(
            (height, width), dtype=bool
        )

        support[y1:y1+h1, x1:x1+w1] |= wm1[1] > 0
        support[y2:y2+h2, x2:x2+w2] |= wm2[1] > 0

        frame_id = 0
        checks = []

        sample_frames = {
            0, total // 4, total // 2,
            3 * total // 4, total - 1
        }

        print("A4 WATERMARK INTEGRATION")
        print("Watermark 1 size:", w1, h1)
        print("Watermark 2 size:", w2, h2)

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            result = frame.copy()

            apply_watermark(
                result, wm1, x1, y1, OPACITY
            )

            apply_watermark(
                result, wm2, x2, y2, OPACITY
            )

            writer.write(result)

            if frame_id in sample_frames:

                unchanged = np.array_equal(
                    frame[~support],
                    result[~support]
                )

                checks.append(bool(unchanged))

                path = (
                    EVAL_DIR / f"frame_{frame_id:06d}.png"
                )

                if not cv2.imwrite(str(path), result):
                    raise IOError("Cannot save evidence.")

                # Compare two global opacity settings.
                if frame_id == 0:

                    alternative = frame.copy()

                    apply_watermark(
                        alternative, wm1, x1, y1, 0.70
                    )

                    apply_watermark(
                        alternative, wm2, x2, y2, 0.70
                    )

                    if not cv2.imwrite(
                        str(EVAL_DIR / "opacity_070.png"),
                        alternative
                    ):
                        raise IOError("Cannot save comparison.")

            frame_id += 1

            if frame_id % 100 == 0:
                print(f"Processed: {frame_id}/{total}")

    finally:

        cap.release()

        if writer is not None:
            writer.release()

    # 5. Verify output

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

        "watermark1": {
            "position": [x1, y1],
            "size": [w1, h1],
            "anchor": "top_right"
        },

        "watermark2": {
            "position": [x2, y2],
            "size": [w2, h2],
            "anchor": "bottom_right"
        },

        "opacity": OPACITY,
        "transparent_padding_removed": True,
        "premultiplied_alpha": True,

        "transparency_checks": len(checks),
        "pixels_outside_alpha_support_unchanged":
            all(checks),

        "processing_seconds":
            round(perf_counter() - start, 4),

        "video_verification": verification,

        "output": str(OUTPUT.relative_to(ROOT))
    }

    (EVAL_DIR / "a4_summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nA4 RESULTS")
    print(json.dumps(summary, indent=4))

    if not verification["passed"] or not all(checks):
        raise RuntimeError("A4 verification failed.")

    print("\nA4 completed successfully.")


if __name__ == "__main__":
    main()
