"""Phase 1 input audit only; does not implement either assessment task.

Run with /opt/anaconda3/bin/python documentation/inspection/inspect_inputs.py.
Original inputs are opened read-only. Only inspection evidence is written.
Explicit third-party imports are limited to OpenCV, NumPy and Matplotlib.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import platform
import sys
import tempfile
import time

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mai5033_mpl_"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.mkdtemp(prefix="mai5033_cache_"))
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "documentation/inspection"
EVAL_A = ROOT / "evaluation/task_a/inspection"
EVAL_B = ROOT / "evaluation/task_b/inspection"


def save_json(name, obj):
    (AUDIT / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def contact_sheet(items, target, columns=3, width=480, height=310):
    rows = (len(items) + columns - 1) // columns
    sheet = np.full((rows * height, columns * width, 3), 244, np.uint8)
    for i, (label, img) in enumerate(items):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            alpha = img[:, :, 3:4].astype(np.float32) / 255
            img = np.rint(img[:, :, :3] * alpha + 255 * (1-alpha)).astype(np.uint8)
        h, w = img.shape[:2]
        scale = min((width-16)/w, (height-44)/h)
        thumb = cv2.resize(img, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
        y, x = (i // columns)*height, (i % columns)*width
        yy, xx = y+36, x+(width-thumb.shape[1])//2
        sheet[yy:yy+thumb.shape[0], xx:xx+thumb.shape[1]] = thumb
        cv2.putText(sheet, label, (x+8,y+23), cv2.FONT_HERSHEY_SIMPLEX, .48, (25,25,25), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(target), sheet):
        raise RuntimeError(f"Cannot write {target}")


def main():
    for path in (AUDIT, EVAL_A / "frames", EVAL_B):
        path.mkdir(parents=True, exist_ok=True)
    # Functional checks use synthetic inputs solely to verify installed packages.
    array = np.arange(256, dtype=np.uint8).reshape(16,16)
    bgr = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
    assert np.array_equal(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), array)
    assert int(np.sum(np.array([1,2,3]))) == 6
    fig, ax = plt.subplots(figsize=(4,2))
    ax.plot([0,1,2], [0,1,0]); ax.set_title("Matplotlib installation check")
    plot = AUDIT / "environment_smoke_plot.png"
    fig.savefig(plot, dpi=100); plt.close(fig)
    assert cv2.imread(str(plot)) is not None
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade_api = hasattr(cv2, "CascadeClassifier")
    cascade = cv2.CascadeClassifier(str(cascade_path)) if cascade_api and cascade_path.is_file() else None
    cascade_loaded = cascade is not None and not cascade.empty()
    blank_result = cascade.detectMultiScale(np.zeros((128,128),np.uint8)) if cascade_loaded else None
    writer_results = []
    with tempfile.TemporaryDirectory(prefix="mai5033_codec_") as tmp:
        for extension, codec in (("avi", "MJPG"), ("mp4", "mp4v")):
            path = Path(tmp) / f"smoke.{extension}"
            writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*codec),24.,(64,48))
            opened = writer.isOpened()
            if opened:
                for i in range(12):
                    writer.write(np.full((48,64,3),i*15,np.uint8))
            writer.release()
            capture = cv2.VideoCapture(str(path))
            count = 0
            while capture.read()[0]:
                count += 1
            capture.release()
            writer_results.append({"codec":codec,"extension":extension,"opened":opened,"decoded_frames":count,"expected":12})
    environment = {
        "python":platform.python_version(),"python_full":sys.version,
        "executable":sys.executable,"platform":platform.platform(),
        "opencv":cv2.__version__,"numpy":np.__version__,"matplotlib":matplotlib.__version__,
        "matplotlib_backend":matplotlib.get_backend(),
        "numpy_arithmetic":"passed","opencv_roundtrip":"passed","matplotlib_render":"passed",
        "writer_smoke_tests":writer_results,
        "cascade_path":str(cascade_path),"cascade_api_present":cascade_api,
        "cascade_file_exists":cascade_path.is_file(),"cascade_loaded":cascade_loaded,
        "cascade_blank_detections":len(blank_result) if blank_result is not None else None,
        "cascade_sha256":hashlib.sha256(cascade_path.read_bytes()).hexdigest() if cascade_path.is_file() else None,
        "local_xml_files":[str(p.relative_to(ROOT)) for p in ROOT.rglob("*.xml")],
    }
    save_json("environment.json", environment)
    (AUDIT/"opencv_build_information.txt").write_text(cv2.getBuildInformation())
    print(json.dumps(environment,indent=2),flush=True)

    videos = []
    for path in sorted((ROOT/"Task_A:").iterdir()):
        if path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".m4v"}:
            continue
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            videos.append({"path":str(path.relative_to(ROOT)),"opened":False})
            continue
        fps = cap.get(cv2.CAP_PROP_FPS)
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        indices = sorted({0, max(0,reported-1), *[min(reported-1,round((reported-1)*p)) for p in (.1,.25,.5,.75,.9,.97)]})
        record = {"path":str(path.relative_to(ROOT)),"opened":True,"backend":cap.getBackendName(),
                  "width":int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),"height":int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                  "fps":fps,"reported_frames":reported,"nominal_duration_seconds":reported/fps if fps else None,
                  "fourcc":"".join(chr((fourcc >> (8*i)) & 255) for i in range(4)),
                  "fourcc_integer":fourcc,"samples":[]}
        n = 0; count_shape_errors = 0; items = []; start = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None or frame.shape[:2] != (record["height"],record["width"]):
                count_shape_errors += 1
            if n in indices:
                filename = f"{path.stem}_frame_{n:06d}.png"
                target = EVAL_A / "frames" / filename
                assert cv2.imwrite(str(target),frame)
                gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                stats = {"frame":n,"nominal_time_seconds":n/fps,"reported_time_ms":cap.get(cv2.CAP_PROP_POS_MSEC),
                         "mean_gray":float(gray.mean()),"p10_gray":float(np.percentile(gray,10)),
                         "p50_gray":float(np.percentile(gray,50)),"p90_gray":float(np.percentile(gray,90)),
                         "path":str(target.relative_to(ROOT))}
                record["samples"].append(stats)
                items.append((f"frame {n} | {n/fps:.3f} s",frame))
            n += 1
        record.update(decoded_frames=n,decode_seconds=time.perf_counter()-start,
                      shape_errors=count_shape_errors,frame_count_matches=(n==reported))
        cap.release()
        contact_sheet(items,EVAL_A/f"{path.stem}_contact_sheet.jpg",columns=3)
        videos.append(record)
        print(json.dumps({k:v for k,v in record.items() if k != "samples"}),flush=True)
    save_json("video_metadata.json", videos)
    fields = ["path","width","height","fps","reported_frames","decoded_frames","nominal_duration_seconds","fourcc","backend","frame_count_matches","shape_errors","decode_seconds"]
    with (AUDIT/"video_metadata.csv").open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=fields,extrasaction="ignore")
        writer.writeheader(); writer.writerows(videos)

    images=[]; pages=[]; paragraphs=[]; watermarks=[]
    paths=[p for p in sorted((ROOT/"Task_A:").glob("*.png"))+sorted((ROOT/"Task_B:").rglob("*.png")) if p.is_file()]
    for path in paths:
        img=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Cannot read {path}")
        row={"path":str(path.relative_to(ROOT)),"width":img.shape[1],"height":img.shape[0],
             "channels":1 if img.ndim==2 else img.shape[2],"dtype":str(img.dtype)}
        if row["channels"] == 4:
            a=img[:,:,3]
            row["alpha"]={"min":int(a.min()),"max":int(a.max()),"unique_count":int(len(np.unique(a))),
                          "transparent_pixels":int(np.sum(a==0)),"partial_pixels":int(np.sum((a>0)&(a<255))),
                          "opaque_pixels":int(np.sum(a==255))}
        images.append(row)
        if path.parent.name == "Converted Paper (8)": pages.append((path.name,img))
        elif path.name.startswith("paragraph"): paragraphs.append((path.name,img))
        else: watermarks.append((path.name,img))
    save_json("image_metadata.json",images)
    contact_sheet(pages,EVAL_B/"document_overview.jpg",columns=4,width=460,height=690)
    contact_sheet(paragraphs,EVAL_B/"reference_paragraphs.jpg",columns=2,width=760,height=440)
    contact_sheet(watermarks,EVAL_A/"watermarks.png",columns=2,width=600,height=350)
    print(json.dumps(images,indent=2),flush=True)

    manifest=json.loads((AUDIT/"original_manifest.json").read_text())
    verification=[]
    for item in manifest:
        path=ROOT/item["path"]
        verification.append({"path":item["path"],"unchanged":hashlib.sha256(path.read_bytes()).hexdigest()==item["sha256"]})
    save_json("original_integrity_check.json",verification)
    assert all(x["unchanged"] for x in verification)
    print(f"Original integrity verified: {len(verification)} / {len(verification)} unchanged",flush=True)


if __name__ == "__main__":
    main()
