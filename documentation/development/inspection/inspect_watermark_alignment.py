"""Measure a candidate layout in the lecturer sample; not a video compositor.

No processed video is written. Candidate coordinates were identified visually;
the fitted opacity is approximate because the sample is lossy encoded.
"""
from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "Task_A:"


def read_frame(name, index):
    cap = cv2.VideoCapture(str(ASSETS / name))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot read {name} frame {index}")
        return frame.astype(np.float32)
    finally:
        cap.release()


def main():
    rows = []
    for index in [0, 163, 408, 816, 1033]:
        sample = read_frame("part_a_sample.avi", index)
        background = read_frame("street.mp4", index)
        for number, y in [(1, 20), (2, 620)]:
            mark = cv2.imread(str(ASSETS / f"watermark{number}.png"), cv2.IMREAD_UNCHANGED)
            mark = cv2.resize(mark, (150, 80))
            alpha = mark[:, :, 3:4] / 255.0
            foreground = mark[:, :, :3]
            source = background[y:y+80, 1110:1260]
            observed = sample[y:y+80, 1110:1260]
            predicted = source * (1-alpha) + foreground * alpha
            visible = alpha[:, :, 0] > 0.5
            delta = alpha * (foreground-source)
            opacity = float(np.sum((observed-source)[visible] * delta[visible]) / np.sum(delta[visible]**2))
            rows.append({
                "frame": index, "watermark": number,
                "candidate_xywh": [1110, y, 150, 80],
                "mae_all_pixels": float(np.abs(observed-predicted).mean()),
                "mae_visible_ink": float(np.abs(observed-predicted)[visible].mean()),
                "fitted_global_opacity": opacity,
            })
    target = ROOT / "documentation/inspection/watermark_alignment.json"
    target.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
