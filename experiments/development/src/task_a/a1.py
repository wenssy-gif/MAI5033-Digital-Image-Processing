"""A1 only: measurable illumination heuristics and luminance enhancement.

Run this file in VS Code/Spyder, or use its CLI. No face detection, overlays,
watermarks, end screen, OCR, or environment changes are performed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import shutil
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_frame(frame):
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError("Expected a non-empty uint8 BGR image with three channels")


def gray_statistics(gray, dark_level=50, highlight_level=250):
    """Use one 256-bin histogram, avoiding repeated full-image sorts.

    Median equals numpy.median; p10/p90 use the nearest-rank definition.
    'Highlight' means near-clipping >=250, not necessarily exactly saturated.
    """
    hist = np.bincount(gray.ravel(), minlength=256)
    n = int(hist.sum())
    if n == 0:
        raise ValueError("Empty image")
    cumulative = np.cumsum(hist)
    levels = np.arange(256, dtype=np.float64)
    mean = float(hist @ levels / n)
    median = float((np.searchsorted(cumulative, (n-1)//2, side="right") +
                    np.searchsorted(cumulative, n//2, side="right")) / 2)
    p10 = int(np.searchsorted(cumulative, math.ceil(.1*n), side="left"))
    p90 = int(np.searchsorted(cumulative, math.ceil(.9*n), side="left"))
    result = {
        "mean": mean, "median": median, "p10": p10, "p90": p90,
        "spread_p90_p10": p90-p10,
        "stddev": math.sqrt(max(0., float(hist @ (levels**2)/n - mean**2))),
        "dark_pct": float(hist[:dark_level].sum()/n*100),
        "highlight_pct": float(hist[highlight_level:].sum()/n*100),
        "saturated_pct": float(hist[255]/n*100),
        "black_pct": float(hist[0]/n*100),
    }
    return result, hist


def frame_statistics(frame, analysis_width=None):
    validate_frame(frame)
    if analysis_width and frame.shape[1] > analysis_width:
        height = max(1, round(frame.shape[0]*analysis_width/frame.shape[1]))
        frame = cv2.resize(frame, (analysis_width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray_statistics(gray)


def video_info(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not np.isfinite(fps) or fps <= 0 or n <= 0 or min(width, height) <= 0:
            raise ValueError("Video requires valid fps, dimensions and frame count")
        return {"fps": fps, "frames": n, "width": width, "height": height,
                "duration_seconds": n/fps, "backend": cap.getBackendName()}
    finally:
        cap.release()


def sampled_frames(path, interval_seconds=1.0):
    """Sequential decoding with approximately 1 Hz samples and the final frame.

    Yields source index/time/image. Caller can discard images immediately.
    Current time mapping assumes a constant-frame-rate input.
    """
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("Sampling interval must be finite and positive")
    info = video_info(path)
    wanted = {min(info["frames"]-1, round(t*info["fps"]))
              for t in np.arange(0, info["duration_seconds"], interval_seconds)}
    wanted.add(info["frames"]-1)
    cap = cv2.VideoCapture(str(path)); decoded = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if decoded in wanted:
                yield decoded, decoded/info["fps"], frame
            decoded += 1
        if decoded != info["frames"]:
            raise RuntimeError(f"Incomplete decode: {decoded}/{info['frames']} frames")
    finally:
        cap.release()


def illumination_score(stats, config):
    """Four correlated cues, expressed as ratios to configurable boundaries.

    Above 1 suggests day/adequate exposure; below 1 suggests low light.
    Histogram p90 protects against a dark foreground occupying much of a frame.
    These are engineering cues, NOT independent votes or probabilities.
    """
    t = float(config["threshold"])
    if not math.isfinite(t) or not 0 < t < 255:
        raise ValueError("threshold must be between 0 and 255")
    bright_boundary = 100-float(config.get("dark_percentage_boundary", 55))
    if not 0 < bright_boundary < 100:
        raise ValueError("dark_percentage_boundary must be between 0 and 100")
    if any(not np.isfinite(config.get(k,default)) or config.get(k,default)<=0
           for k,default in [("median_ratio",.9),("p90_ratio",1.8)]):
        raise ValueError("Cue ratios must be finite and positive")
    return float(np.median([
        stats["mean"]/t,
        stats["median"]/(t*config.get("median_ratio", .9)),
        stats["p90"]/(t*config.get("p90_ratio", 1.8)),
        (100-stats["dark_pct"])/bright_boundary,
    ]))


def classify_statistics(samples, config, baseline=False):
    if not samples:
        raise ValueError("At least one sample is required")
    if baseline:
        if not 0 < config["threshold"] < 255:
            raise ValueError("threshold must be between 0 and 255")
        mean = samples[0]["mean"]
        return {"label": "night" if mean < config["threshold"] else "day",
                "ambiguous": False, "score": mean/config["threshold"],
                "sample_count": 1, "agreement": None,
                "reason": "Baseline: first available frame mean threshold"}
    scores = np.array([illumination_score(s, config) for s in samples])
    score = float(np.median(scores))
    margin = float(config.get("ambiguity_margin", .08))
    if not 0 <= margin < 1 or not .5 <= config.get("minimum_agreement",.7) <= 1:
        raise ValueError("Invalid ambiguity margin or temporal agreement")
    support = float(np.mean(scores < 1-margin) if score < 1 else np.mean(scores > 1+margin))
    ambiguous = abs(score-1) <= margin or support < config.get("minimum_agreement", .7)
    return {"label": "ambiguous" if ambiguous else ("night" if score < 1 else "day"),
            "ambiguous": bool(ambiguous), "score": score, "sample_count": len(samples),
            "agreement": support,
            "reason": "Robust median of sampled cue scores; agreement is not a calibrated probability"}


def analyse_video(path, config):
    rows = []
    for index, seconds, frame in sampled_frames(path, config.get("sample_interval_seconds", 1)):
        stats, _ = frame_statistics(frame, config.get("analysis_width", 640))
        rows.append({"frame": index, "time_seconds": seconds, **stats})
    return rows, classify_statistics(rows, config)


class LuminanceEnhancer:
    """Precompute a LUT or CLAHE instance once, then keep it fixed for a clip."""
    def __init__(self, method="gamma", parameter=.6, tile_grid=(8,8)):
        if method not in {"none", "additive", "gamma", "clahe"}:
            raise ValueError(f"Unknown method: {method}")
        if not np.isfinite(parameter) or (method in {"gamma", "clahe"} and parameter <= 0):
            raise ValueError("Enhancement parameter must be finite and valid")
        self.method, self.parameter = method, float(parameter)
        self.lut = None; self.clahe = None
        levels = np.arange(256, dtype=np.float64)
        if method == "gamma":
            self.lut = np.clip(np.rint(255*(levels/255)**parameter),0,255).astype(np.uint8)
        elif method == "additive":
            self.lut = np.clip(np.rint(levels+parameter),0,255).astype(np.uint8)
        elif method == "clahe":
            if len(tile_grid) != 2 or min(tile_grid) < 1:
                raise ValueError("CLAHE tile grid must have two positive integers")
            self.clahe = cv2.createCLAHE(clipLimit=float(parameter), tileGridSize=tuple(tile_grid))

    def apply(self, frame):
        validate_frame(frame)
        if self.method == "none":
            return frame.copy()
        ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        ycc[:,:,0] = self.clahe.apply(ycc[:,:,0]) if self.clahe is not None else cv2.LUT(ycc[:,:,0], self.lut)
        # Cr/Cb are unchanged here. Conversion/clipping can still alter output colour.
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def synthetic_low_light(frame, case, frame_index, seed=5033, noisy=True):
    """Controlled encoded-BGR darkening, NOT a physical night/camera simulator.

    Multiplicative exposure and power curves are deliberately both included to
    avoid testing gamma only against its own inverse. Gaussian read-noise is a
    reproducible stressor; no claims about real sensor distributions are made.
    """
    validate_frame(frame)
    image = 255*case["gain"]*(frame.astype(np.float32)/255)**case["power"]
    if noisy and case.get("noise_sigma", 0):
        rng = np.random.default_rng(seed+int(frame_index))
        image += rng.normal(0,case["noise_sigma"],image.shape).astype(np.float32)
    return np.clip(np.rint(image),0,255).astype(np.uint8)


def verify_video(path, expected):
    info = video_info(path)
    cap = cv2.VideoCapture(str(path)); count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            if frame.shape != (expected["height"], expected["width"], 3):
                raise RuntimeError("Output frame dimensions changed")
            count += 1
    finally:
        cap.release()
    if count != expected["frames"] or abs(info["fps"]-expected["fps"]) > .001:
        raise RuntimeError(f"Output verification failed: {count} frames, {info['fps']} fps")
    return {**info, "decoded_frames": count, "verified": True}


def process_video(input_path, output_path, config):
    """A1's two-pass clip policy: enhance only confident low-light decisions.

    Day/ambiguous inputs are copied byte-for-byte with a recorded decision.
    Ambiguity requires review; it never silently triggers enhancement.
    No audio handling is added: the enhanced branch writes video frames only.
    """
    source, target = Path(input_path).resolve(), Path(output_path).resolve()
    if source == target or target.exists() or target.with_suffix(".json").exists():
        raise FileExistsError("Output must be a new file, distinct from all inputs")
    if target.suffix.lower() != ".mp4":
        raise ValueError("This A1 entry point exports .mp4; use a new .mp4 output path")
    before = sha256(source); info = video_info(source)
    start = time.perf_counter()
    samples, decision = analyse_video(source, config["detector"])
    analysis_seconds = time.perf_counter()-start
    target.parent.mkdir(parents=True, exist_ok=True)
    process_start = time.perf_counter()
    if decision["label"] != "night":
        if source.suffix.lower() != target.suffix.lower():
            raise ValueError("Pass-through requires matching file extensions")
        shutil.copyfile(source, target)
        action = "byte_identical_passthrough"
    else:
        if info["width"] % 2 or info["height"] % 2:
            raise ValueError("mp4v output requires even dimensions; no implicit crop")
        enhancement = config["enhancement"]
        enhancer = LuminanceEnhancer(enhancement["method"], enhancement["parameter"], enhancement.get("tile_grid",[8,8]))
        writer = cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*"mp4v"),info["fps"],(info["width"],info["height"]))
        cap = cv2.VideoCapture(str(source)); count = 0
        try:
            if not writer.isOpened(): raise RuntimeError("mp4v writer failed")
            while True:
                ok, frame = cap.read()
                if not ok: break
                writer.write(enhancer.apply(frame)); count += 1
            if count != info["frames"]: raise RuntimeError("Source stopped decoding early")
        finally:
            cap.release(); writer.release()
        action = "fixed_luminance_enhancement_video_only"
    process_seconds = time.perf_counter()-process_start
    verified = verify_video(target, info)
    if sha256(source) != before: raise RuntimeError("Input changed")
    result = {"source":str(source),"output":str(target),"decision":decision,"action":action,
              "samples":samples,"config":config,"analysis_seconds":analysis_seconds,
              "processing_seconds":process_seconds,"end_to_end_seconds":time.perf_counter()-start,
              "processing_fps":info["frames"]/process_seconds,"verification":verified,
              "source_sha256":before,"output_sha256":sha256(target),
              "limitation":"Brightness-based day/night proxy; no validation on genuine nighttime footage"}
    write_json(target.with_suffix(".json"), result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"Task_A:/street.mp4")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/task_a/a1/street_a1.mp4")
    parser.add_argument("--config",type=Path,default=Path(__file__).with_name("a1_config.json"))
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    result = process_video(args.input,args.output,config)
    print(json.dumps({k:v for k,v in result.items() if k not in {"samples","config"}},indent=2))


if __name__ == "__main__":
    main()
