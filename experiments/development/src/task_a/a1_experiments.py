"""Reproducible A1 experiments; all low-light material is synthetic.

Fresh run directories prevent accidental overwrites. Selection uses calibration
blocks only; the chosen configuration is frozen before evaluation processing.
Uses only stdlib, OpenCV, NumPy and Matplotlib explicitly.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="a1_mpl_"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.mkdtemp(prefix="a1_cache_"))
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parent))
from a1 import (ROOT, LuminanceEnhancer, classify_statistics, frame_statistics,
                gray_statistics, illumination_score, process_video, sampled_frames,
                sha256, synthetic_low_light, verify_video, video_info, write_json)

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,
                    "axes.labelsize":10,"figure.dpi":140,"savefig.dpi":170,
                    "axes.spines.top":False,"axes.spines.right":False})
COLORS = ["#334155", "#0e7490", "#b45309", "#7c3aed", "#be123c", "#15803d", "#0369a1", "#9f1239", "#64748b", "#9333ea"]


def write_csv(path, rows):
    if not rows: raise ValueError(f"No rows for {path}")
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def save_image(path, image):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),image):raise RuntimeError(f"Cannot write {path}")
    decoded=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.shape!=image.shape or not np.array_equal(decoded,image):
        raise RuntimeError(f"PNG round-trip failed: {path}")


def split_for(seconds, protocol):
    for name in ["calibration","evaluation"]:
        if any(start<=seconds<end for start,end in protocol[f"{name}_intervals_seconds"]):return name
    return "guard"


def gradient(gray):
    return cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3,scale=1/8),
                         cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3,scale=1/8))


def image_metrics(output, source, reference, reference_y, reference_gradient):
    ycc=cv2.cvtColor(output,cv2.COLOR_BGR2YCrCb);y=ycc[:,:,0]
    source_ycc=cv2.cvtColor(source,cv2.COLOR_BGR2YCrCb)
    stats,_=gray_statistics(y)
    diff=y.astype(np.float32)-reference_y.astype(np.float32)
    grad=gradient(y)
    stats.update({
        "rgb_highlight_pct":float(np.mean(np.any(output>=250,axis=2))*100),
        "luma_rmse_to_reference":float(np.sqrt(np.mean(diff**2))),
        "luma_mae_to_reference":float(np.mean(np.abs(diff))),
        "gradient_mae_to_reference":float(np.mean(np.abs(grad-reference_gradient))),
        "gradient_strength_ratio":float(grad.mean()/max(float(reference_gradient.mean()),1e-9)),
        "chroma_mae_from_input":float(np.mean(np.abs(ycc[:,:,1:].astype(np.float32)-source_ycc[:,:,1:].astype(np.float32)))),
    })
    return stats


def methods_for(protocol):
    candidates=protocol["enhancement_candidates"]
    methods={"none":("none",1.)}
    for name,key in [("additive","additive_beta"),("gamma","gamma"),("clahe","clahe_clip")]:
        for p in candidates[key]:methods[f"{name}_{p:g}"]=(name,p)
    return methods


def median_plateau(rows):
    best=min(r["balanced_error"] for r in rows)
    values=sorted(r["threshold"] for r in rows if abs(r["balanced_error"]-best)<1e-10)
    runs=[]
    for value in values:
        if not runs or value-runs[-1][-1]>5:runs.append([value])
        else:runs[-1].append(value)
    longest=max(runs,key=lambda r:(len(r),-r[0]))
    return longest[len(longest)//2],best,longest


def classification_sweep(rows, protocol):
    results=[]
    for method in ["baseline","improved"]:
        for threshold in protocol["detection_threshold_grid"]:
            config={"threshold":threshold,"ambiguity_margin":.08,"minimum_agreement":.7,
                    "dark_percentage_boundary":55,"median_ratio":.9,"p90_ratio":1.8}
            group_errors={}
            for case in sorted({r["case"] for r in rows}):
                group=[r for r in rows if r["case"]==case]
                expected="day" if case=="genuine_day" else "night"
                labels=[classify_statistics([r],config,baseline=method=="baseline")["label"] for r in group]
                error=float(np.mean([label!=expected for label in labels]))
                group_errors[case]=error
                results.append({"method":method,"threshold":threshold,"case":case,"n":len(group),
                                "error":error,"ambiguous":labels.count("ambiguous"),"balanced_error":None})
            balanced=.5*group_errors["genuine_day"]+.5*np.mean([v for k,v in group_errors.items() if k!="genuine_day"])
            results.append({"method":method,"threshold":threshold,"case":"balanced_summary","n":len(rows),
                            "error":None,"ambiguous":None,"balanced_error":float(balanced)})
    return results


def summarise(rows):
    result=[]
    fields=["mean","median","dark_pct","highlight_pct","rgb_highlight_pct","spread_p90_p10",
            "stddev","saturated_pct","luma_rmse_to_reference","luma_mae_to_reference",
            "gradient_mae_to_reference","gradient_strength_ratio","chroma_mae_from_input",
            "noise_amplification","transform_ms"]
    groups=sorted({(r["split"],r["case"],r["method"]) for r in rows})
    for split,case,method in groups:
        group=[r for r in rows if (r["split"],r["case"],r["method"])==(split,case,method)]
        record={"split":split,"case":case,"method":method,"n":len(group)}
        for f in fields:
            vals=[r[f] for r in group if r.get(f) is not None]
            record[f]=float(np.mean(vals)) if vals else None
        record["transform_fps"]=1000/record["transform_ms"]
        result.append(record)
    return result


def select_enhancement(summary, frame_rows, methods):
    rows=[]
    for method in methods:
        if method=="none":continue
        groups=[r for r in summary if r["split"]=="calibration" and r["case"]!="genuine_day" and r["method"]==method]
        # Apply the frozen median-noise constraint to frame measurements,
        # not to means already aggregated over a condition.
        noise=[r["noise_amplification"] for r in frame_rows
               if r["split"]=="calibration" and r["method"]==method
               and r["noise_amplification"] is not None]
        row={"method":method,"reference_rmse":float(np.mean([r["luma_rmse_to_reference"] for r in groups])),
             "highlight_pct":float(np.mean([r["highlight_pct"] for r in groups])),
             "rgb_highlight_pct":float(np.mean([r["rgb_highlight_pct"] for r in groups])),
             "noise_amplification":float(np.median(noise)) if noise else 1.}
        row["eligible"]=bool(row["highlight_pct"]<=1 and row["rgb_highlight_pct"]<=3 and row["noise_amplification"]<=3)
        rows.append(row)
    eligible=[r for r in rows if r["eligible"]]
    if not eligible:raise RuntimeError("No candidate meets frozen constraints; report failure before changing protocol")
    return min(eligible,key=lambda r:r["reference_rmse"])["method"],rows


def run_metrics(samples, cases, methods, protocol, run, split):
    rows=[]
    enhancers={name:LuminanceEnhancer(m,p) for name,(m,p) in methods.items()}
    representative={0,180,300,510,690,930}
    for sample in samples:
        if sample["split"]!=split:continue
        frame=sample["image"];idx=sample["frame"]
        # Use exactly the same luminance conversion as the output metric.
        ref_y=cv2.cvtColor(frame,cv2.COLOR_BGR2YCrCb)[:,:,0];ref_grad=gradient(ref_y)
        if idx in representative:save_image(run/"frames/original_day"/f"frame_{idx:06d}.png",frame)
        for case in cases:
            is_day=case["id"]=="genuine_day"
            source=frame if is_day else synthetic_low_light(frame,case,idx,protocol["seed"])
            if not is_day and idx in representative:save_image(run/"frames/synthetic"/case["id"]/f"frame_{idx:06d}.png",source)
            clean=synthetic_low_light(frame,case,idx,protocol["seed"],noisy=False) if case.get("noise_sigma",0) else None
            for name,enhancer in enhancers.items():
                start=time.perf_counter();out=enhancer.apply(source);elapsed=time.perf_counter()-start
                measured=image_metrics(out,source,frame,ref_y,ref_grad)
                noise_amp=None
                if clean is not None:
                    clean_out=enhancer.apply(clean)
                    delta=cv2.cvtColor(out,cv2.COLOR_BGR2GRAY).astype(np.float32)-cv2.cvtColor(clean_out,cv2.COLOR_BGR2GRAY).astype(np.float32)
                    input_delta=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY).astype(np.float32)-cv2.cvtColor(clean,cv2.COLOR_BGR2GRAY).astype(np.float32)
                    # Matched clean/noisy versions isolate injected noise response;
                    # this is not a blind estimate of real sensor noise.
                    flat=ref_grad<2
                    noise_amp=float(np.std(delta[flat])/max(float(np.std(input_delta[flat])),1e-9))
                rows.append({"frame":idx,"time_seconds":sample["time_seconds"],"split":split,"case":case["id"],
                             "synthetic":not is_day,"method":name,**measured,"noise_amplification":noise_amp,
                             "transform_ms":elapsed*1000})
    return rows


def plot_panel(path, images, labels, title, columns=3):
    rows=(len(images)+columns-1)//columns
    fig,axes=plt.subplots(rows,columns,figsize=(columns*4.8,rows*3.1),squeeze=False,layout="constrained")
    for ax in axes.flat:ax.axis("off")
    for ax,img,label in zip(axes.flat,images,labels):
        ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),vmin=0,vmax=255);ax.set_title(label,fontsize=10)
    fig.suptitle(title,fontsize=14);fig.savefig(path);plt.close(fig)


def create_figures(run, samples, metrics, sensitivity, selection, methods, protocol, frozen, classifications, dense_rows, timings):
    folder=run/"figures";folder.mkdir()
    selected=selection
    show=["none","additive_40","additive_60","gamma_0.6","gamma_0.75","gamma_0.9","clahe_2"]
    if selected not in show:show.append(selected)
    histogram_ceiling=0.
    for idx in [180,690]:
        ref=next(s["image"] for s in samples if s["frame"]==idx)
        case=next(c for c in protocol["synthetic_cases"] if c["id"]=="gain035_noise3")
        source=synthetic_low_light(ref,case,idx,protocol["seed"])
        for im in [ref]+[LuminanceEnhancer(*methods[m]).apply(source) for m in show]:
            _,hist=frame_statistics(im)
            histogram_ceiling=max(histogram_ceiling,float(hist.max()/hist.sum())*1.05)
    for idx in [180,690]:
        sample=next(s for s in samples if s["frame"]==idx);ref=sample["image"]
        case=next(c for c in protocol["synthetic_cases"] if c["id"]=="gain035_noise3")
        source=synthetic_low_light(ref,case,idx,protocol["seed"])
        images=[ref]+[LuminanceEnhancer(*methods[m]).apply(source) for m in show]
        labels=["Original day (known reference)"]+["Synthetic input" if m=="none" else m+(" [SELECTED]" if m==selected else "") for m in show]
        plot_panel(folder/f"enhancement_comparison_{sample['split']}.png",images,labels,
                   f"Synthetic low-light comparison | source {sample['time_seconds']:.0f}s | {sample['split']}")
        fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout="constrained")
        for ax,indices in zip(axes,[[0,1,show.index(selected)+1],[1,show.index('gamma_0.6')+1,show.index('clahe_2')+1,show.index('additive_60')+1]]):
            for j in indices:
                _,hist=frame_statistics(images[j]);ax.plot(np.arange(256),hist/hist.sum(),label=labels[j],lw=1.5)
            ax.set(xlim=(0,255),ylim=(0,histogram_ceiling),xlabel="Grayscale intensity (0–255)",ylabel="Fraction of pixels per bin")
            ax.grid(alpha=.18);ax.legend(fontsize=8)
        fig.suptitle(f"Identical-input intensity histograms | {sample['split']} | synthetic exposure 0.35 + noise")
        fig.savefig(folder/f"histograms_{sample['split']}.png");plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout="constrained")
    for method,color in zip(["baseline","improved"],COLORS):
        for ax,split in zip(axes,["calibration","evaluation"]):
            rows=[r for r in sensitivity if r["method"]==method and r["split"]==split and r["case"]=="balanced_summary"]
            ax.plot([r["threshold"] for r in rows],[100*r["balanced_error"] for r in rows],"o-",label=method,color=color,ms=3)
            threshold=frozen["baseline_threshold"] if method=="baseline" else frozen["detector"]["threshold"]
            ax.axvline(threshold,color=color,ls="--",alpha=.5)
            ax.set(title=split.title(),xlabel="Mean-cue threshold (0–255 units)",ylabel="Balanced proxy error incl. ambiguity (%)",ylim=(0,100))
            ax.grid(alpha=.2);ax.legend()
    fig.suptitle("Threshold sensitivity | evaluation sweep is diagnostic only; selection frozen on calibration")
    fig.savefig(folder/"threshold_sensitivity.png");plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(11,7),layout="constrained")
    original=[r for r in classifications if r["case"]=="genuine_day"]
    x=[r["time_seconds"] for r in original]
    for f,label,color in [("mean","Mean",COLORS[0]),("median","Median",COLORS[1]),("p90","Histogram p90",COLORS[2])]:
        axes[0].plot(x,[r[f] for r in original],".-",label=label,color=color)
    axes[0].axhline(frozen["baseline_threshold"],ls="--",color="#be123c",label="Calibrated baseline threshold")
    axes[0].set(ylabel="Grayscale intensity",ylim=(0,255),title="Genuine daylight street: foreground motion changes brightness")
    for a,b in protocol["calibration_intervals_seconds"]:axes[0].axvspan(a,b,color="#cbd5e1",alpha=.3)
    axes[0].legend(ncol=2);axes[0].grid(alpha=.2)
    for case,color in zip(["genuine_day"]+[c["id"] for c in protocol["synthetic_cases"]],COLORS):
        rr=[r for r in classifications if r["case"]==case]
        axes[1].plot([r["time_seconds"] for r in rr],[r["improved_score"] for r in rr],label=case,color=color)
    axes[1].axhspan(.92,1.08,color="#fbbf24",alpha=.2,label="Ambiguity band")
    axes[1].set(xlabel="Source-video time (s)",ylabel="Four-cue illumination score",ylim=(0,2.5))
    axes[1].legend(fontsize=8,ncol=3);axes[1].grid(alpha=.2)
    fig.savefig(folder/"temporal_classification.png");plt.close(fig)

    summary=summarise(metrics)
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout="constrained")
    for ax,field,title in zip(axes,["luma_rmse_to_reference","spread_p90_p10","noise_amplification"],
                              ["Paired synthetic recovery RMSE ↓","Intensity spread (p90–p10)","Injected noise amplification ↓"]):
        values=[]
        for name in methods:
            rr=[r for r in summary if r["split"]=="evaluation" and r["case"]!="genuine_day" and r["case"]!="stress_gain010_noise6" and r["method"]==name and r[field] is not None]
            values.append(float(np.mean([r[field] for r in rr])))
        ax.barh(list(methods),values,color=["#0e7490" if m==selected else "#94a3b8" for m in methods]);ax.set_title(title)
        ax.set_xlabel("Amplification ratio" if field=="noise_amplification" else "Intensity units (0–255 scale)");ax.grid(axis="x",alpha=.2)
    fig.suptitle("Held-out synthetic evaluation | same inputs for every method | selected method in teal")
    fig.savefig(folder/"method_comparison.png");plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout="constrained")
    for ax,family in zip(axes,["additive","gamma","clahe"]):
        names=[m for m in methods if m.startswith(family)]
        for split,color in zip(["calibration","evaluation"],COLORS):
            values=[np.mean([r["luma_rmse_to_reference"] for r in summary if r["split"]==split and r["case"] not in {"genuine_day","stress_gain010_noise6"} and r["method"]==m]) for m in names]
            ax.plot([methods[m][1] for m in names],values,"o-",label=split,color=color)
        ax.set(title=family.title(),xlabel={"additive":"Additive offset","gamma":"Gamma exponent (<1 brightens)","clahe":"CLAHE clip limit"}[family],ylabel="Paired luminance RMSE",ylim=(0,100))
        ax.legend();ax.grid(alpha=.2)
    fig.suptitle("Enhancement parameter sensitivity | evaluation does not change the selection")
    fig.savefig(folder/"enhancement_parameter_sensitivity.png");plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(11,7),layout="constrained")
    for name,color in zip(["original","synthetic"]+list(methods),COLORS+COLORS):
        if name=="none":continue
        rows=[r for r in dense_rows if r["method"]==name]
        if not rows:continue
        axes[0].plot([r["time_seconds"] for r in rows],[r["mean"] for r in rows],label=name,color=color,alpha=.8)
        if name not in {"original","synthetic"}:
            axes[1].plot([r["time_seconds"] for r in rows],[r["mean"]-r["reference_mean"] for r in rows],label=name,color=color,alpha=.8)
    axes[0].set(ylabel="Mean grayscale intensity",ylim=(0,255),title="Dense 30 fps test | synthetic gain 0.35 + noise | fixed parameters")
    axes[1].set(ylabel="Mean deviation from original",xlabel="Original source time (s)")
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=4)
    fig.savefig(folder/"temporal_enhancement.png");plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    axes[0].barh([r["method"] for r in timings],[r["median_ms"] for r in timings],color="#0e7490")
    axes[1].barh([r["method"] for r in timings],[r["fps"] for r in timings],color="#7c3aed")
    axes[0].set(xlabel="Median transform time (ms/frame)",title="1280 × 720 | conversion + enhancement")
    axes[1].set(xlabel="Frames per second",title="Decode, metrics, figures and encoding excluded")
    for ax in axes:ax.grid(axis="x",alpha=.2)
    fig.suptitle("Processing-time comparison | warmed, interleaved repetitions")
    fig.savefig(folder/"processing_times.png");plt.close(fig)

    # Preserve a severe case even if every candidate performs badly.
    sample=next(s for s in samples if s["frame"]==690)
    low=synthetic_low_light(sample["image"],protocol["stress_case"],690,protocol["seed"])
    output=LuminanceEnhancer(*methods[selected]).apply(low)
    save_image(run/"frames/failure_cases/stress_input.png",low)
    save_image(run/"frames/failure_cases/stress_selected.png",output)
    plot_panel(folder/"failure_severe_low_light.png",[sample["image"],low,output],
               ["Known original daylight reference","SYNTHETIC gain 0.10 + noise σ=6",f"Selected {selected}: detail may remain lost"],
               "Failure case | severe underexposure is outside calibration severity")
    gray=np.tile(np.linspace(15,210,1280,dtype=np.uint8),(720,1))
    lowkey=cv2.cvtColor(np.minimum(gray,45),cv2.COLOR_GRAY2BGR)
    glare=np.full((720,1280,3),20,np.uint8);glare[:,:480]=240
    adversarial=[lowkey,glare]
    adv=[]
    for name,img in zip(["dark_content_ambiguous_semantics","dark_scene_bright_glare"],adversarial):
        stats,_=frame_statistics(img,640);decision=classify_statistics([stats],frozen["detector"])
        adv.append({"case":name,"classification":decision,"stats":stats,"meaning":"Procedural stress fixture; no true time-of-day label"})
        save_image(run/"frames/failure_cases"/f"{name}.png",img)
    write_json(run/"procedural_stress.json",adv)
    plot_panel(folder/"failure_semantic_ambiguity.png",adversarial,
               [f"Dark content: {adv[0]['classification']['label']}",f"Bright glare: {adv[1]['classification']['label']}"],
               "Intensity cannot determine capture time | procedural fixtures, not real scenes",columns=2)


def dense_experiment(source, run, methods, protocol):
    info=video_info(source);start_s,end_s=protocol["dense_temporal_segment_seconds"]
    start_i,end_i=round(start_s*info["fps"]),round(end_s*info["fps"])
    case=next(c for c in protocol["synthetic_cases"] if c["id"]=="gain035_noise3")
    dest=run/"synthetic_gain035_noise3_22s_26s.mp4"
    writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*"mp4v"),info["fps"],(info["width"],info["height"]))
    if not writer.isOpened():raise RuntimeError("Synthetic writer failed")
    cap=cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_FRAMES,start_i)
    enhancers={n:LuminanceEnhancer(*spec) for n,spec in methods.items()};rows=[]
    try:
        for i in range(start_i,end_i):
            ok,frame=cap.read()
            if not ok:raise RuntimeError("Dense segment decode failed")
            low=synthetic_low_light(frame,case,i,protocol["seed"]);writer.write(low)
            ref_mean=float(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).mean())
            for name,image in [("original",frame),("synthetic",low)]+[(n,e.apply(low)) for n,e in enhancers.items()]:
                rows.append({"frame":i,"time_seconds":i/info["fps"],"method":name,
                             "mean":float(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).mean()),"reference_mean":ref_mean})
    finally:cap.release();writer.release()
    verified=verify_video(dest,{**info,"frames":end_i-start_i})
    summaries=[]
    for name in sorted({r["method"] for r in rows}):
        group=[r for r in rows if r["method"]==name]
        means=np.array([r["mean"] for r in group]);ref=np.array([r["reference_mean"] for r in group])
        summaries.append({"method":name,"n":len(group),"frame_mean_std":float(means.std()),
                          "mean_absolute_adjacent_delta":float(np.abs(np.diff(means)).mean()),
                          "max_absolute_adjacent_delta":float(np.abs(np.diff(means)).max()),
                          "reference_relative_delta_std":float(np.diff(means-ref).std()),
                          "note":"Motion and noise affect these proxies; not a perceptual flicker score"})
    write_csv(run/"dense_temporal_frames.csv",rows);write_csv(run/"dense_temporal_summary.csv",summaries)
    return dest,rows,summaries,verified


def benchmark(samples, methods, protocol):
    inputs=[];case=protocol["synthetic_cases"][2]
    for sample in [s for s in samples if s["split"]=="evaluation"][::4]:
        inputs.append(synthetic_low_light(sample["image"],case,sample["frame"],protocol["seed"]))
    enhancers={n:LuminanceEnhancer(*v) for n,v in methods.items()};durations={n:[] for n in methods}
    for e in enhancers.values():e.apply(inputs[0])
    for repeat in range(3):
        for frame in inputs:
            names=list(methods)
            names=names[repeat:]+names[:repeat]
            for name in names:
                before=time.perf_counter();enhancers[name].apply(frame);durations[name].append((time.perf_counter()-before)*1000)
    result=[]
    for name,values in durations.items():
        median=float(np.median(values));result.append({"method":name,"n":len(values),"median_ms":median,
          "p10_ms":float(np.percentile(values,10)),"p90_ms":float(np.percentile(values,90)),"fps":1000/median})
    return result


def benchmark_optimisations(sample, run):
    """Verify equivalent results before measuring two simple optimisations."""
    frame=sample["image"]
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    cached=LuminanceEnhancer("gamma",.6)
    def direct_gamma():
        ycc=cv2.cvtColor(frame,cv2.COLOR_BGR2YCrCb)
        ycc[:,:,0]=np.clip(np.rint(255*(ycc[:,:,0].astype(np.float64)/255)**.6),0,255).astype(np.uint8)
        return cv2.cvtColor(ycc,cv2.COLOR_YCrCb2BGR)
    def naive_statistics():
        p10,p90=np.percentile(gray,[10,90],method="inverted_cdf")
        return {"mean":float(gray.mean()),"median":float(np.median(gray)),
                "p10":int(p10),"p90":int(p90),"stddev":float(gray.std()),
                "dark_pct":float((gray<50).mean()*100),
                "highlight_pct":float((gray>=250).mean()*100)}
    assert np.array_equal(direct_gamma(),cached.apply(frame))
    fast,_=gray_statistics(gray)
    assert all(np.isclose(v,fast[k],rtol=1e-10,atol=1e-10) for k,v in naive_statistics().items())
    operations={"gamma_numpy_per_pixel":direct_gamma,"gamma_cached_lut":lambda:cached.apply(frame),
                "statistics_separate_numpy":naive_statistics,"statistics_shared_histogram":lambda:gray_statistics(gray)}
    for function in operations.values():function()
    raw=[]
    for repetition in range(20):
        names=list(operations)
        if repetition%2:names.reverse()
        for name in names:
            start=time.perf_counter();operations[name]()
            raw.append({"operation":name,"repetition":repetition,"milliseconds":1000*(time.perf_counter()-start)})
    summary=[]
    for name in operations:
        values=[r["milliseconds"] for r in raw if r["operation"]==name]
        summary.append({"operation":name,"n":len(values),"median_ms":float(np.median(values)),
                        "p10_ms":float(np.percentile(values,10)),"p90_ms":float(np.percentile(values,90)),
                        "equivalence_verified":True})
    write_csv(run/"optimisation_repetitions.csv",raw);write_csv(run/"optimisation_summary.csv",summary)
    fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
    ax.barh([r["operation"].replace("_"," ") for r in summary],[r["median_ms"] for r in summary],color=COLORS[:4])
    ax.set(xlabel="Median time (ms; 20 interleaved repetitions)",title="Measured optimisation | identical results | full 1280 × 720 frame")
    ax.grid(axis="x",alpha=.2);fig.savefig(run/"figures/optimisation.png");plt.close(fig)
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name",default="run_001")
    parser.add_argument("--protocol",type=Path,default=ROOT/"evaluation/task_a/a1/protocol.json")
    args=parser.parse_args(argv)
    if Path(args.run_name).name!=args.run_name:raise ValueError("run-name must be one directory name")
    run=ROOT/"evaluation/task_a/a1"/args.run_name
    if run.exists():raise FileExistsError(f"Choose a fresh run name: {run}")
    run.mkdir(parents=True);protocol=json.loads(args.protocol.read_text());source=ROOT/protocol["source"]
    write_json(run/"protocol.json",protocol)
    cv2.setNumThreads(1)
    # Some backends ignore the requested thread count. Report the actual value.
    thread_settings={"requested":1,"reported":cv2.getNumThreads(),
                     "request_honoured":cv2.getNumThreads()==1}
    started=time.perf_counter();original_hash=sha256(source)
    samples=[]
    for index,seconds,image in sampled_frames(source,protocol["sample_interval_seconds"]):
        samples.append({"frame":index,"time_seconds":seconds,"split":split_for(seconds,protocol),"image":image})
    cases=[{"id":"genuine_day"}]+protocol["synthetic_cases"]
    classification=[]
    for sample in samples:
        for case in cases:
            im=sample["image"] if case["id"]=="genuine_day" else synthetic_low_light(sample["image"],case,sample["frame"],protocol["seed"])
            stats,hist=frame_statistics(im,640)
            classification.append({k:v for k,v in sample.items() if k!="image"}|{"case":case["id"],**stats})
    calibration=[r for r in classification if r["split"]=="calibration"]
    sensitivity=classification_sweep(calibration,protocol)
    for row in sensitivity:row["split"]="calibration"
    chosen={}
    for method in ["baseline","improved"]:
        threshold,error,plateau=median_plateau([r for r in sensitivity if r["method"]==method and r["case"]=="balanced_summary"])
        chosen[method]={"threshold":threshold,"balanced_error":error,"optimal_plateau":plateau}
    print("Calibration thresholds:",json.dumps(chosen),flush=True)
    methods=methods_for(protocol)
    calibration_metrics=run_metrics(samples,cases,methods,protocol,run,"calibration")
    selected,selection_table=select_enhancement(summarise(calibration_metrics),calibration_metrics,methods)
    frozen={"detector":{"threshold":chosen["improved"]["threshold"],"ambiguity_margin":.08,
                         "minimum_agreement":.7,"dark_percentage_boundary":55,"median_ratio":.9,"p90_ratio":1.8,
                         "analysis_width":640,"sample_interval_seconds":1.0},
            "baseline_threshold":chosen["baseline"]["threshold"],
            "enhancement":{"method":methods[selected][0],"parameter":methods[selected][1],"tile_grid":[8,8]},
            "selection_source":"calibration temporal blocks only; synthetic exposure recovery objective",
            "limitations":"No real night validation; ambiguous clips pass through unchanged and require review"}
    write_json(run/"selected_config.json",frozen);write_json(run/"threshold_selection.json",chosen)
    write_csv(run/"enhancement_selection_calibration.csv",selection_table)
    print("FROZEN enhancement:",selected,flush=True)
    evaluation_metrics=run_metrics(samples,cases,methods,protocol,run,"evaluation")
    stress_metrics=run_metrics(samples,[protocol["stress_case"]],methods,protocol,run,"evaluation")
    metrics=calibration_metrics+evaluation_metrics+stress_metrics
    write_csv(run/"enhancement_frame_metrics.csv",metrics);write_csv(run/"enhancement_summary.csv",summarise(metrics))
    evaluation_sensitivity=classification_sweep([r for r in classification if r["split"]=="evaluation"],protocol)
    for row in evaluation_sensitivity:row["split"]="evaluation"
    sensitivity+=evaluation_sensitivity;write_csv(run/"classification_threshold_sensitivity.csv",sensitivity)
    for row in classification:
        row["baseline_label"]=classify_statistics([row],{"threshold":frozen["baseline_threshold"]},baseline=True)["label"]
        result=classify_statistics([row],frozen["detector"]);row["improved_label"]=result["label"];row["improved_score"]=result["score"]
    write_csv(run/"classification_frames.csv",classification)
    blocks={"calibration_0_8":(0,8),"calibration_16_20":(16,20),"evaluation_9_15":(9,15),"evaluation_21_end":(21,35),"complete_clip":(0,35)}
    block_results=[]
    for block,(start,end) in blocks.items():
        for case in cases:
            rr=[r for r in classification if r["case"]==case["id"] and start<=r["time_seconds"]<end]
            for method in ["baseline","improved"]:
                cfg={"threshold":frozen["baseline_threshold"]} if method=="baseline" else frozen["detector"]
                block_results.append({"block":block,"case":case["id"],"method":method,
                                      **classify_statistics(rr,cfg,baseline=method=="baseline")})
            # Diagnostic ablation isolates temporal aggregation from extra cues.
            temporal_mean={"mean":float(np.median([r["mean"] for r in rr]))}
            result=classify_statistics([temporal_mean],{"threshold":frozen["baseline_threshold"]},baseline=True)
            result.update(sample_count=len(rr),reason="Diagnostic ablation: temporal median of frame means; baseline threshold unchanged")
            block_results.append({"block":block,"case":case["id"],"method":"mean_temporal_ablation",**result})
    write_csv(run/"classification_blocks.csv",block_results)
    dense_path,dense_rows,dense_summary,dense_verified=dense_experiment(source,run,methods,protocol)
    timings=benchmark(samples,methods,protocol);write_csv(run/"processing_times.csv",timings)
    print("Evaluation and dense temporal measurements complete",flush=True)
    create_figures(run,samples,metrics,sensitivity,selected,methods,protocol,frozen,classification,dense_rows,timings)
    optimisation=benchmark_optimisations(next(s for s in samples if s["frame"]==690),run)
    print("Figures rendered",flush=True)
    # Exercise both branches through the actual reusable A1 video entry point.
    genuine=process_video(source,run/"street_a1_passthrough.mp4",frozen)
    synthetic=process_video(dense_path,run/"synthetic_a1_enhanced.mp4",frozen)
    integrity=[]
    for record in json.loads((ROOT/"documentation/inspection/original_manifest.json").read_text()):
        integrity.append({"path":record["path"],"unchanged":sha256(ROOT/record["path"])==record["sha256"]})
    assert all(r["unchanged"] for r in integrity)
    write_json(run/"original_integrity.json",integrity)
    validations=[]
    for p in sorted(run.rglob("*")):
        if not p.is_file():continue
        if p.suffix==".png":
            image=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
            assert image is not None and image.size
            validations.append({"path":str(p.relative_to(run)),"kind":"png","shape":list(image.shape),"verified":True})
        elif p.suffix==".csv":
            with p.open() as stream:rows=list(csv.DictReader(stream));assert rows
            validations.append({"path":str(p.relative_to(run)),"kind":"csv","rows":len(rows),"verified":True})
        elif p.suffix==".json":json.loads(p.read_text())
    write_json(run/"artifact_validation.json",validations)
    result={"run":str(run),"created_utc":datetime.now(timezone.utc).isoformat(),"source_sha256":original_hash,
            "protocol_sha256":sha256(args.protocol),"python":sys.version,"executable":sys.executable,"opencv":cv2.__version__,
            "numpy":np.__version__,"matplotlib":matplotlib.__version__,"platform":platform.platform(),"opencv_threads":cv2.getNumThreads(),
            "thread_settings":thread_settings,"optimisation":optimisation,
            "sample_count":len(samples),"split_counts":{s:sum(x["split"]==s for x in samples) for s in ["calibration","evaluation","guard"]},
            "selected_method":selected,"selected_config":frozen,"genuine_decision":genuine["decision"],
            "genuine_passthrough_byte_identical":genuine["source_sha256"]==genuine["output_sha256"],
            "synthetic_video_decision":synthetic["decision"],"synthetic_video_action":synthetic["action"],
            "dense_video_verification":dense_verified,"original_files_unchanged":len(integrity),
            "experiment_seconds":time.perf_counter()-started,"artifact_count":len(validations),
            "source_files":{p.name:sha256(p) for p in Path(__file__).parent.glob("a1*.py")}}
    write_json(run/"run_summary.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":main()
