
"""
MAI5033 - Digital Image Processing Final Project

Unified execution pipeline for Task A and Task B.
Preserves original inputs and records end-to-end execution time.
"""

from pathlib import Path
from time import perf_counter
import subprocess
import sys
import json


ROOT = Path(__file__).resolve().parent



def check_environment():
    """Verify required video codecs before processing."""

    import tempfile
    import shutil
    import cv2
    import numpy as np

    print("\nCHECKING ENVIRONMENT")
    print("Python:", sys.version.split()[0])
    print("OpenCV:", cv2.__version__)
    print("NumPy:", np.__version__)

    free_gb = shutil.disk_usage(ROOT).free / 1e9

    print("Available storage (GB):", round(free_gb, 2))

    if free_gb < 3:
        raise RuntimeError(
            "Insufficient storage for lossless intermediate videos."
        )

    model = ROOT / "models/face_detection_yunet_2026may.onnx"

    if not model.is_file():
        raise FileNotFoundError(model)

    detector = cv2.FaceDetectorYN.create(
        str(model), "", (320, 320), 0.45, 0.30, 5000
    )

    if detector is None:
        raise RuntimeError("YuNet initialisation failed.")

    rng = np.random.default_rng(5033)

    frames = rng.integers(
        0, 256,
        size=(3, 96, 128, 3),
        dtype=np.uint8
    )

    results = {}

    with tempfile.TemporaryDirectory(dir=ROOT) as folder:

        for codec, extension in [
            ("FFV1", ".avi"),
            ("avc1", ".mp4")
        ]:

            output = Path(folder) / (codec + extension)

            writer = cv2.VideoWriter(
                str(output),
                cv2.VideoWriter_fourcc(*codec),
                30.0,
                (128, 96)
            )

            if not writer.isOpened():
                writer.release()

                raise RuntimeError(
                    f"Required codec unavailable: {codec}"
                )

            backend = writer.getBackendName()

            try:
                for frame in frames:
                    writer.write(frame)
            finally:
                writer.release()

            cap = cv2.VideoCapture(str(output))

            if not cap.isOpened():
                cap.release()
                raise RuntimeError(
                    f"Cannot decode {codec} output."
                )

            identical = 0

            try:
                for original in frames:

                    ret, decoded = cap.read()

                    if not ret or decoded.shape != original.shape:
                        raise RuntimeError(
                            f"Codec verification failed: {codec}"
                        )

                    if np.array_equal(original, decoded):
                        identical += 1

                extra, _ = cap.read()

                if extra:
                    raise RuntimeError(
                        f"Unexpected extra frame: {codec}"
                    )

            finally:
                cap.release()

            if codec == "FFV1" and identical != len(frames):
                raise RuntimeError(
                    "FFV1 failed lossless pixel verification."
                )

            results[codec] = {
                "backend": backend,
                "frames_verified": len(frames),
                "pixel_identical_frames": identical
            }

            print(f"{codec}: PASSED")

    print("ENVIRONMENT CHECK PASSED")

    return {
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "codecs": results,
        "yunet_initialisation": "passed"
    }


def run_stage(name, script):

    print(f"\n{'=' * 60}", flush=True)
    print(f"RUNNING {name}", flush=True)
    print("=" * 60, flush=True)

    start = perf_counter()

    subprocess.run(
        [sys.executable, str(ROOT / script)],
        cwd=ROOT,
        check=True
    )

    elapsed = perf_counter() - start

    print(f"{name} completed in {elapsed:.4f} seconds")

    return {
        "stage": name,
        "status": "completed",
        "execution_seconds": round(elapsed, 4)
    }


def main():

    if (ROOT / "outputs").exists():
        raise FileExistsError(
            "Existing outputs detected. Preserve them before rerunning."
        )

    compatibility = check_environment()

    print("MAI5033 DIGITAL IMAGE PROCESSING")
    print("Python interpreter:", sys.executable)

    stages_a = [
        ("A1 - Day/Night and Enhancement", "src/task_a/a1.py"),
        ("A2 - Face Privacy Protection", "src/task_a/a2.py"),
        ("A3 - Presenter Overlay", "src/task_a/a3.py"),
        ("A4 - Watermark Integration", "src/task_a/a4.py"),
        ("A5 - End-Screen Integration", "src/task_a/a5.py")
    ]

    stages_b = [
        ("B1 - Paragraph Extraction", "src/task_b/b1_extraction.py"),
        ("B2 - Performance Evaluation", "src/task_b/b2_evaluation.py")
    ]

    results = []
    overall_start = perf_counter()

    # Task A
    start_a = perf_counter()

    for name, script in stages_a:
        results.append(run_stage(name, script))

    elapsed_a = perf_counter() - start_a

    # Task B
    start_b = perf_counter()

    for name, script in stages_b:
        results.append(run_stage(name, script))

    elapsed_b = perf_counter() - start_b

    summary = {
        "task_a_execution_seconds": round(elapsed_a, 4),
        "task_b_execution_seconds": round(elapsed_b, 4),
        "total_execution_seconds": round(
            perf_counter() - overall_start, 4
        ),
        "completed_stages": len(results),
        "compatibility": compatibility,
        "stages": results,
        "timing_scope": (
            "Includes subprocess startup, fresh processing, "
            "encoding, verification and evidence generation."
        ),
        "final_video": "outputs/task_a/a5/task_a_final.mp4",
        "paragraph_outputs": "outputs/task_b/extraction",
        "status": "completed"
    }

    destination = ROOT / "evaluation/pipeline_summary.json"

    with destination.open("x") as file:
        json.dump(summary, file, indent=4)

    print("\nFINAL PIPELINE RESULTS")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
