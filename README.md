# MAI5033 Digital Image Processing for Computer Vision

**Video processing and multi-column paragraph extraction**

Oon Jing Xuan · Master in Artificial Intelligence · Sunway University

This repository is the supplementary digital appendix to the MAI5033 final technical report. It brings together the assessed Python implementation, the measurements used to choose its algorithms, and the technical checks on the submitted outputs. The [digital appendix](APPENDIX.md) maps those records to the report.

The project addresses two problems from the individual assessment brief. Task A prepares a street video for a content creator by assessing illumination, enhancing low-light input where applicable, blurring faces, compositing a presenter and two watermarks, and appending an end screen. Task B extracts image crops of paragraphs in reading order for a researcher working with single-, double- and triple-column pages. Both tasks evaluate the quality of the outputs alongside the cost and limitations of producing them.

## Processing workflow

```mermaid
flowchart LR
    S[Street clip] --> A1[A1 Assess illumination]
    A1 --> A2[A2 Detect and blur faces]
    A2 -->|FFV1| A3[A3 Overlay presenter]
    A3 -->|FFV1| A4[A4 Blend watermarks]
    A4 -->|FFV1| A5[A5 Append end screen]
    A5 --> V[H.264 MP4]
    P[Page images] --> B1[B1 Segment and order paragraph crops]
    B1 --> C[Original-colour crops and coordinates]
    C --> B2[B2 Measure matching, order and fidelity]
    R[Reference annotations and lecturer crops] --> B2
```

The [runner](main.py) checks the video backend, model and storage before launching A1–A5 and B1–B2. The video stages operate sequentially. Task B can run independently with B1 before B2.

### Task A methods and evidence

| Decision | Comparison | Result and interpretation |
| --- | --- | --- |
| Illumination | First-frame mean at threshold 75, temporal median of frame means, and a temporal multi-cue score | The methods gave 9, 10 and 8 correct decisions respectively over 10 evaluation blocks. The multi-cue method abstained twice. It uses the mean, median, 90th percentile and dark-pixel proportion to flag ambiguity. The street clip passed through byte-for-byte. [Classification records](experiments/records/A1_run_003/classification_blocks.csv) |
| Night enhancement | Additive offsets, gamma correction and CLAHE on YCrCb luminance | Gamma 0.60 had the best calibration RMSE among settings that met the highlight and noise constraints. On four evaluation degradations it reduced RMSE from 75.30 to 40.18 and dark-pixel proportion from 65.14% to 23.12%. Additive 60 attained lower RMSE with more RGB highlights. [Calibration](experiments/records/A1_run_003/enhancement_selection_calibration.csv) · [Evaluation](experiments/records/A1_run_003/enhancement_summary.csv) |
| Face detection | YuNet confidence thresholds and temporal methods | The initial evaluation favoured lower confidence for recall. In the eight-frame audit, 0.65 recovered 18/19 reference faces and 0.45 recovered 19/19, with respective precision of 78.26% and 70.37%. The final runner uses 0.45 confidence, 0.30 NMS and no interpolation. The suggested Haar API was unavailable in the inspected build. [Initial metrics](experiments/records/A2_initial/evaluation_metrics.json) · [Audit](experiments/records/A2_detector_study/audit_results.json) |
| Face blur | Hard rectangular, feathered rectangular and feathered elliptical masks. Full-, half- and quarter-scale Gaussian filtering | The selected mask pads the detection by 20% per side and feathers the rectangle. Half-scale filtering took 8.44 ms on average against 51.69 ms at full scale, with mean face-region MAE 0.3152. Quarter scale took 2.67 ms with MAE 0.6543. [Mask study](experiments/records/A2_blur_study/blur_summary.json) · [Scale benchmark](experiments/records/A2_speed_study/speed_summary.json) |
| Integration | Proportional inset, premultiplied-alpha watermark resize, direct end-screen cut | The 256 × 144 presenter at (10, 10) restarts after each 465-frame cycle. The two watermarks retain native transparency after trimming alpha padding. The cut follows 1,034 street frames. [Presenter](Supporting_Evidence/Verification/a3_summary.json) · [Watermarks](Supporting_Evidence/Verification/a4_summary.json) · [End screen](Supporting_Evidence/Verification/a5_summary.json) |
| Encoding | MP4V, H.264, MJPG and FFV1 | In the 90-frame experiment, MAE was 2.8224, 2.7127, 1.2919 and 0 respectively. FFV1 preserves intermediate fidelity at a storage cost. A2–A4 use FFV1 and A5 encodes the final MP4 with H.264. [Codec measurements](experiments/records/Encoding/encoding_summary.json) |

The latest run recorded **4,072 automatic face regions and nine review-assisted regions**. The additional correction is at zero-based frame 303 and applies only to the fingerprint-matched clip. The final video has **1,633 frames at 1280 × 720 and 30 fps**, lasts **54.43 seconds**, and is silent. The earlier codec comparison found a 75.42% reduction in background MAE over 35 selected regions (10.5937 to 2.6035), with PSNR increasing from 26.84 to 38.21 dB and final size decreasing from 33.86 to 11.24 MB. The latest verification independently records a background MAE of approximately 2.6035 on the same selection. [Historical quality comparison](experiments/records/Encoding/final_quality_comparison.json) · [Latest validation](Supporting_Evidence/Verification/final_validation.json)

### Task B methods and evidence

B1 converts the input to greyscale and applies inverted Otsu thresholding. HSV saturation, morphological closing and connected components identify photographic regions. Horizontal morphological opening and aligned rules identify tables. Vertical foreground projection detects gutters, and horizontal projection within each column groups lines and paragraphs. Crops come from the original colour pixels and follow column-first order, then top-to-bottom order within each column. B2 uses greedy one-to-one matching at IoU ≥ 0.50 and compares the output with a full-width projection baseline. [Extraction](src/task_b/b1_extraction.py) · [Evaluation](src/task_b/b2_evaluation.py)

| Method | True positives | False positives | False negatives | Precision | Recall | F1 | Mean matched IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-width projection | 10 | 7 | 44 | 58.82% | 18.52% | 28.17% | 96.66% |
| Column-aware projection | 54 | 0 | 0 | 100% | 100% | 100% | 94.53% |

The higher baseline IoU covers only its ten successful matches. The column-aware method produced **54 pixel-exact crops** in the recorded reference order across all eight pages and excluded two photographs and two tables. The reference set comprises 47 AI-assisted annotations and seven lecturer-provided crops from page 008. The seven lecturer crops alone gave **100% F1 and 79.96% mean IoU**, with full foreground retention and zero measured contamination. [All-page and per-layout metrics](Supporting_Evidence/Verification/b2_all_page_evaluation.json) · [Lecturer reference comparison](Supporting_Evidence/Verification/b2_lecturer_reference_evaluation.json)

![Baseline and improved paragraph precision, recall and F1 on the eight supplied pages](report_figures/Figure_09_Paragraph_Performance.png)

## Computational efficiency

On the tested Apple Silicon configuration, caching the gamma lookup table reduced median enhancement time from 8.08 to 1.75 ms. Using a shared histogram reduced median statistics time from 4.71 to 1.54 ms in the same microbenchmark. The earlier codec experiment increased seven-stage time from 45.51 s to 152.42 s and used approximately 1.95 GB of lossless intermediates. The latest clean run took **148.7713 s** outside preflight, including subprocess startup, encoding and verification. Blur-only and A1 microbenchmarks use narrower timing scopes than either pipeline measurement. [Timing records](experiments/records/A1_run_003/optimisation_summary.csv) · [Historical runs](experiments/records/Encoding/) · [Latest clean run](Supporting_Evidence/Verification/clean_run_summary.json)

## Reproduce the assessed pipeline

1. Use a fresh writable checkout with at least **3 GB free**. The verified environment was Apple Silicon macOS, Python **3.14.6**, OpenCV **5.0.0** (`opencv-python==5.0.0.93`) and NumPy **2.5.3**. Matplotlib **3.11.2** was used for research figures. Runtime requirements are pinned in [requirements.txt](requirements.txt).
2. Restore the authorised [Task A assets](Task_A/README.md) and [Task B assets](Task_B/README.md). The bundled [YuNet model](models/face_detection_yunet_2026may.onnx), its [licence](models/YuNet_LICENSE.txt), [A1 configuration](src/task_a/a1_config.json) and [Task B reference annotations](evaluation/task_b/extraction/ground_truth.json) are already in place.
3. Activate a compatible Python environment. The OpenCV video backend must decode the inputs and write and reopen both FFV1 and H.264 (`avc1`). The runner exercises these codecs, tests FFV1 pixel equality and initialises YuNet before processing.

```bash
python -m pip install -r requirements.txt
python main.py
```

In the original Anaconda environment the interpreter was invoked as `/opt/anaconda3/bin/python main.py`. For individual stages, run these commands from the checkout root in the order shown for each task.

| Task A | Task B |
| --- | --- |
| `python src/task_a/a1.py` | `python src/task_b/b1_extraction.py` |
| `python src/task_a/a2.py` | `python src/task_b/b2_evaluation.py` |
| `python src/task_a/a3.py` | |
| `python src/task_a/a4.py` | |
| `python src/task_a/a5.py` | |

A1 writes `outputs/task_a/a1/street_a1.mp4`. A2–A4 write AVI intermediates in their respective subdirectories, and A5 writes `outputs/task_a/a5/task_a_final.mp4`. B1 writes crops to `outputs/task_b/extraction/` and evaluation metadata to `evaluation/task_b/extraction/`. The runner writes `evaluation/pipeline_summary.json`. Use a fresh checkout for a repeat run because `main.py` rejects an existing root `outputs/` directory. The historical experiments and archived review outputs live outside that directory.

## Repository guide

| Path | Contents |
| --- | --- |
| [APPENDIX.md](APPENDIX.md) | Section-by-section report evidence and limitations |
| [src/](src/) and [models/](models/) | Assessed processing stages, configuration, model and licence |
| [Task_A/](Task_A/) and [Task_B/](Task_B/) | Instructions for restoring supplied inputs at the runtime paths |
| [evaluation/](evaluation/) | Runtime annotation data required by B2 |
| [experiments/](experiments/) | Historical scripts, protocols, measurements and distinct pipeline variants |
| [Supporting_Evidence/](Supporting_Evidence/) | Latest validation, clean-copy timing, paragraph index and review guidance |
| [documentation/](documentation/) | Inspection notes, file-level provenance, source comparison and publication instructions |
| [report/](report/README.md) and [report_figures/](report_figures/README.md) | Report identification, exact figures and authorised access information |

## Ethics, scope and future work

The author personally reviewed the final video and paragraph outputs. The technical records document the checks performed on the supplied assets. They still call for independent privacy and annotation review. Face blurring reduces visible facial detail, while presentation, clothing and setting can still identify people. The project preserves the supplied presenter inset, and distribution requires appropriate permission. Task B annotations and measured reading order support review of these eight pages. Crops retain source content and should be used in accordance with the source rights.

The night study uses synthetic degradations of one daylight clip, and the detector samples also come from that clip. The eight clean page images provide limited evidence for irregular layouts, skew, greyscale photographs, borderless tables or degraded scans. The pipeline preserves spatial reading order and produces image crops without OCR. The final video has no audio. Codec support, timings and numerical results depend on the execution environment. Windows and a fresh dependency installation are outside the recorded clean-run check.

Future research could evaluate authentic night footage, reduce false-positive face regions while maintaining recall, and compare a single-pass compositing design with the validated stagewise pipeline. Task B priorities include independently annotated unseen layouts, retention and analysis of tables, and OCR evaluation.

This repository supports MAI5033 assessment and research review. Acknowledgements go to the module lecturer for the brief and reference assets, and to the YuNet authors and OpenCV, NumPy and Matplotlib projects. The technical report records the research references, with bibliographic checks indexed in the [reference verification record](Supporting_Evidence/Verification/reference_check.tsv). See the [publication instructions and permissions review](documentation/PUBLICATION.md).
