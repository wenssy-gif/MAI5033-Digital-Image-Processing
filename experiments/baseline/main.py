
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
