# Digital evidence appendix

Use the section and figure numbers of the [final technical report](report/README.md). Each section links to the data behind the report’s measurements. The [file inventory](documentation/evidence_inventory.csv) provides original source groups, relative paths, hashes and reasons for each excluded item. The [figure register](report_figures/README.md) identifies all nine exact images from the submitted Word file and their access conditions.

| Appendix | Report section | Evidence focus |
| --- | --- | --- |
| A1 | §§2.1–2.2, Figures 1–2 | Illumination, calibration and enhancement |
| A2 | §§3, 5 and 9, Figures 3–4 | Detector decisions, blur and privacy verification |
| A3 | §5, Figure 7 | Presenter, watermarks and end screen |
| A4 | §§4, 6 and 10, Figures 5–6 | Historical codec and background-quality comparisons |
| A5 | §§2.2, 3 and 6 | Timing, environment and clean-copy execution |
| B1 | §7, Figure 8 | Preprocessing, layout, cropping and reading order |
| B2 | §§8 and 10, Figure 9 | Detection, per-layout performance and reference provenance |
| C | §§5–6, 8–10 and Evidence and reproducibility records | Final verification, checklist and review scope |
| D | §§1, 2–8 and 10 | Inspection, design history and version comparison |

## Appendix A1 — Illumination Classification and Brightness Enhancement

Report §§2.1–2.2 and Figures 1–2. The investigation tests whether single-frame brightness is stable enough for a street scene and how to lift shadows within measured highlight and noise constraints.

| Claim or method | Evidence and finding |
| --- | --- |
| Baseline, temporal ablation and multi-cue classifier | The single-frame threshold was 75. The multi-cue method samples at width 640 and approximately one-second intervals, and combines mean, median, p90 and the proportion below intensity 50. It uses a normalising intensity threshold of 70, an ambiguity margin of 0.08 around score 1 and a 70% minimum agreement. [Protocol](experiments/records/A1_run_003/protocol.json) · [Final settings](src/task_a/a1_config.json) · [Threshold selection](experiments/records/A1_run_003/threshold_selection.json) |
| Calibration, guard and evaluation | The original split records 12 calibration, 21 evaluation and three guard samples. Across the ten evaluation block/case combinations, first-frame mean gave 9 correct, temporal median of frame means gave 10 and multi-cue gave 8 correct plus 2 abstentions. [Block decisions](experiments/records/A1_run_003/classification_blocks.csv) · [Per-frame cue measurements](experiments/records/A1_run_003/classification_frames.csv) · [Threshold sensitivity](experiments/development/evaluation/task_a/a1/run_001/classification_threshold_sensitivity.csv) |
| Daytime and synthetic night decisions | The whole street clip scored 1.6138 with 94.44% agreement and passed through byte-identically. The four-second synthetic clip triggered enhancement and decoded to 120 frames. [Run summary](experiments/records/A1_run_003/run_summary.json) · [Daytime hash record](experiments/development/evaluation/task_a/a1/run_003/street_a1_passthrough.json) · [Synthetic verification](experiments/records/A1_run_003/synthetic_a1_enhanced.json) · [Figure 1](report_figures/Figure_01_Illumination_Classification.png) |
| Method selection | Calibration compared offsets 20/40/60, gamma 0.60/0.75/0.90 and CLAHE clip limits 1/2/3. CLAHE 3 reached RMSE 39.25 with noise amplification 3.34, above the limit of 3. Gamma 0.60 reached the lowest eligible calibration RMSE, 41.36. [Selection table](experiments/records/A1_run_003/enhancement_selection_calibration.csv) · [Parameter plot](experiments/development/evaluation/task_a/a1/run_003/figures/enhancement_parameter_sensitivity.png) |
| Evaluation RMSE, residual darkness and clipping | Across four degradations, gamma 0.60 reduced RMSE 75.30 → 40.18 (46.65%) and dark pixels 65.14% → 23.12%. Additive 60 reached RMSE 38.62 with 2.23% RGB highlights versus 1.21% for gamma. Severe degradation left 75.11% dark. [Summary](experiments/records/A1_run_003/enhancement_summary.csv) · [Per-frame table](experiments/records/A1_run_003/enhancement_frame_metrics.csv) · [Stress record](experiments/records/A1_run_003/procedural_stress.json) · [Histogram plot](experiments/development/evaluation/task_a/a1/run_003/figures/histograms_evaluation.png) |

The [experiment driver](experiments/development/src/task_a/a1_experiments.py), [historical tests](experiments/development/src/task_a/test_a1.py), [run log](experiments/development/evaluation/task_a/a1/run_003/execution.log) and [detailed results](documentation/development/a1_results.md) provide the original context. Figure 2 and selected failure and enhancement comparisons are local review assets. Real night data and a formal viewer study remain unverified. Agreement describes consensus among samples with correlated cues. The evaluation demonstrates the cost of abstention on these blocks.

## Appendix A2 — Facial Privacy Protection and Detector Evaluation

Report §§3, 5 and 9 and Figures 3–4. The investigation prioritises recall for camera-facing faces and measures blur cost and fidelity after detection.

| Investigation | Result and evidence |
| --- | --- |
| Initial YuNet comparison | At IoU ≥ 0.50, the eight evaluation frames contain 18 reference faces. Threshold 0.60 gave precision 80.95%, recall 94.44%, F1 87.18% and F2 91.40%. At 0.45 these were 75.00%, 100%, 85.71% and 93.75%. Short-gap interpolation yielded 69.23% precision at 100% recall. The original six calibration frames have their own rows. [Metrics](experiments/records/A2_initial/evaluation_metrics.json) · [Frame outcomes](experiments/records/A2_initial/frame_evaluation.csv) · [Provisional boxes](experiments/records/A2_initial/ground_truth.json) · [Evaluation code](experiments/development/src/task_a/a2_evaluation.py) |
| Development selection | Eight additional development frames supported a 0.65 candidate. Reference boxes were drafted with AI assistance by inspecting the imagery without inspecting predictions. [Selection rationale](experiments/records/A2_detector_study/selected_method.json) · [Development metrics](experiments/development/evaluation/task_a/a2/detection_study_v1/development/metrics.csv) · [Development boxes](experiments/records/A2_detector_study/development/ground_truth.json) · [Label provenance](experiments/development/evaluation/task_a/a2/detection_study_v1/development/annotation_review/README.md) |
| Eight-frame audit | With 19 reference faces, 0.45 gave 19 TP, 8 FP, 0 FN. At 0.65 these were 18 TP, 5 FP, 1 FN, with F2 falling from 92.23% to 90.91%. Temporal support reached 76% precision and 100% recall. The released pipeline retains 0.45 with NMS 0.30 and interpolation disabled. [Audit summary and full grid](experiments/records/A2_detector_study/audit_results.json) · [Frame outcomes](experiments/records/A2_detector_study/audit/frame_metrics.csv) · [Audit boxes](experiments/records/A2_detector_study/audit/ground_truth.json) · [Annotation-stage notes](experiments/development/evaluation/task_a/a2/detection_study_v1/audit/annotation_review/README.md) · [Study driver](experiments/development/src/task_a/a2_detection_study.py) |
| Mask design | The hard rectangle changed 5.40% of pixels on average, the feathered rectangle 7.24%, and the feathered ellipse 10.76%. The selected rectangle uses 20% padding and feathering. [Summary](experiments/records/A2_blur_study/blur_summary.json) · [Per-frame metrics](experiments/records/A2_blur_study/blur_metrics.csv) · [Mask experiment](experiments/development/src/task_a/a2_blur_study.py) |
| Gaussian scale benchmark | Eight frames and three repetitions per method. Full-, half- and quarter-scale mean times were 51.6873, 8.4423 and 2.6710 ms, with MAE relative to full scale of 0, 0.3152 and 0.6543. Half scale achieved 6.1224× speedup. [Summary](experiments/records/A2_speed_study/speed_summary.json) · [Measurements](experiments/records/A2_speed_study/speed_metrics.csv) · [Benchmark code](experiments/development/src/task_a/a2_speed_study.py) · [Figure 4](report_figures/Figure_04_Gaussian_Optimisation.png) |
| Final source-specific corrections | The latest result counts 4,072 automatic regions and nine review-assisted regions. Frame 303 at 10.10 s adds box (395, 212, 441, 272) to the fingerprint-matched path. [Final implementation](src/task_a/a2.py) · [Region counts and clip fingerprint](Supporting_Evidence/Verification/a2_summary.json) · [Correction row](Supporting_Evidence/Verification/frame_303_correction.csv) · [Changed pixels and frames](Supporting_Evidence/Verification/final_validation.json) |

The initial label record, development labels and audit labels have distinct provenance. The audit annotation-stage README predates the later evaluation results. The earlier invalid and coarse annotation attempts are methodological history and are outside the reported metrics. All 30 sampled frames come from one clip. The mask and speed benchmarks measure coverage, similarity and processing cost. Reviewer corrections are separate from detector scores, and neither sampled recall nor geometric coverage establishes anonymity. The local review archive contains Figure 3 and selected visual comparisons. Raw annotation sample images remain in the original development evidence.

## Appendix A3 — Presenter Overlay, Watermark and End-Screen Integration

Report §5 and Figure 7. These tests check geometric integrity, alpha behaviour and sequence boundaries.

| Stage | Method, checks and evidence |
| --- | --- |
| A3 | Preserves 16:9 with a 256 × 144 inset at (10, 10), covering 4% of the frame. The 465-frame presenter loops at 465 and 930. Twelve outside-ROI samples passed, and final validation records 1,034 exact reconstructed frames. [Code](src/task_a/a3.py) · [Latest summary](Supporting_Evidence/Verification/a3_summary.json) · [Historical lecturer sample alignment](documentation/development/inspection/reference_alignment.json) |
| A4 | Trims visible alpha bounds, resizes to 150 × 77 and 40 × 11, anchors opposite right corners with 20-pixel margins and composites with premultiplied-alpha resizing at native transparency. Five checks preserved pixels outside alpha support. Historical lower-opacity evidence is indexed as `opacity_070.png` in the local review files. [Code](src/task_a/a4.py) · [Latest summary](Supporting_Evidence/Verification/a4_summary.json) · [Sample alpha investigation](documentation/development/inspection/watermark_alignment.json) |
| A5 | Direct cut after 1,034 street frames, at 34.47 s. The 599-frame end screen produces a 1,633-frame, 1280 × 720, 30 fps MP4 lasting 54.43 s, with zero recorded shape errors. [Code](src/task_a/a5.py) · [Transition and decode record](Supporting_Evidence/Verification/a5_summary.json) · [Current output hash](Supporting_Evidence/Verification/final_validation.json) |

Loop-boundary, opacity and transition stills from the earlier builds remain local, and the author-reviewed final MP4 accompanies the local report. The final video retains the presenter and omits audio. Watermark readability on other displays and audience engagement were outside the measured scope. See the [figure and media access information](report_figures/README.md).

## Appendix A4 — Video Quality and Encoding Investigation

Report §§4, 6 and 10 and Figures 5–6. The codec-only experiment controls for processing by re-encoding 90 decoded source frames beginning at 944. A second experiment tracks the same background ROI across stages.

| Codec | MAE | PSNR (dB) | Size (MB) | Encode time (s) |
| --- | ---: | ---: | ---: | ---: |
| MP4V | 2.8224 | 37.2710 | 1.3479 | 0.1642 |
| H.264 (`avc1`) | 2.7127 | 37.5506 | 0.5290 | 0.3410 |
| MJPG | 1.2919 | 43.2244 | 5.3522 | 0.2913 |
| FFV1 | 0.0000 | Infinity | 48.6116 | 2.1046 |

[Codec evaluation record](experiments/records/Encoding/encoding_summary.json)

Across 35 corresponding regions on frames 999–1033, within `[300, 170, 1080, 665)` (exclusive right and bottom bounds), A2–A4 preserved every tested pixel. The previous and improved A5 encodes had MAEs of 10.5937 and 2.6035, PSNRs of 26.8373 and 38.2139 dB and sizes of 33.86 and 11.24 MB. Mean signed RGB deviations changed from (−13.8728, −4.9459, −12.9517) to (−3.1908, −1.1736, −3.0837). This is the **pre-frame-303 codec experiment**. The latest verification reports MAE 2.6035068388401723 and PSNR 38.21391677856445 dB over the same selected ROI frames.

- [Historical region protocol and comparison](experiments/records/Encoding/final_quality_comparison.json) · [Figure 5](report_figures/Figure_05_Encoding_Quality.png) · [Latest validation](Supporting_Evidence/Verification/final_validation.json)
- [Original lossy runner](experiments/baseline/main.py) · [Lossless-preflight runner](main.py) · [Version comparison](documentation/implementation_comparison.csv)

The measured gain reflects changes to both intermediate and final codecs. The defocused region in local Figure 6 supports the colour comparison. Full-video perceptual quality and colour metadata equivalence were outside its scope. The archive contains the recorded comparison settings and outputs, with the standalone codec benchmark driver unavailable in the inspected material.

## Appendix A5 — Computational Efficiency and Reproducibility

Report §§2.2, 3 and 6. Figures 1 and 4 provide context for the statistics and blur optimisations.

| Claim | Scope and records |
| --- | --- |
| A1 gamma and shared-histogram acceleration | Across 20 measurements per operation, gamma 8.0816 → 1.7542 ms and statistics 4.7127 → 1.5370 ms, with benchmark equivalence checks. OpenCV reported ten threads despite the request for one. [Repetitions](experiments/records/A1_run_003/optimisation_repetitions.csv) · [Summary](experiments/records/A1_run_003/optimisation_summary.csv) · [Environment in run summary](experiments/records/A1_run_003/run_summary.json) |
| Blur cost and fidelity | The 6.12× result is a sampled blur-only comparison. The latest A2 record gives 16.47 fps end to end, including the wider stage costs. [Blur-only record](experiments/records/A2_speed_study/speed_summary.json) · [Final A2 timing](Supporting_Evidence/Verification/a2_summary.json) |
| Earlier pipeline comparison | 45.5128 s versus 152.4205 s excluding preflight, approximately 3.35×. Lossless intermediates totalled about 1.95 GB in decimal units. The report and submission execution notes record identical decoded frames across two earlier improved runs. [Baseline timing](experiments/records/Encoding/historical_baseline_pipeline_summary.json) · [Improved timing](experiments/records/Encoding/historical_improved_pipeline_summary.json) · [Size table](experiments/records/Encoding/final_quality_comparison.json) |
| Latest clean-copy execution | All seven stages completed in 148.7713 s excluding preflight. FFV1 preserved all three round-trip test frames, both codecs decoded three frames, and YuNet initialised. A repeat invocation hit the existing-output guard according to the submission checklist. [Clean-run JSON](Supporting_Evidence/Verification/clean_run_summary.json) · [Checklist](Supporting_Evidence/Verification/SUBMISSION_CHECKLIST.md) · [Dependency pins](requirements.txt) · [Executed preflight and guard](main.py) |

The [inspection environment](documentation/development/inspection/environment.json) and [OpenCV build information](documentation/development/inspection/opencv_build_information.txt) describe the earlier development configuration. The dedicated earlier repeat-run frame-by-frame record and latest repeat-guard terminal transcript were not found in the inspected folders. The cited evidence for those checks is the [codec release notes](experiments/codec-release/RELEASE_NOTES.md), the original report and the checklist. Other platforms and fresh dependency resolution were outside the clean-copy check.

## Appendix B1 — Document Preprocessing and Paragraph Extraction

Report §7 and Figure 8. B1 applies inverted Otsu thresholding, removes photographs using HSV saturation, morphological closing and connected components, and removes ruled tables using horizontal opening and alignment tests. A vertical projection finds gutters of at least 35 px. Within each column, horizontal projection merges line fragments at short gaps and separates paragraphs using the larger of 12 px and 1.25 times median line height. Crops are padded by eight pixels, clipped to page edges and taken directly from the original pixels, in column-first order.

| Record | What it supports |
| --- | --- |
| [Final B1 implementation](src/task_b/b1_extraction.py) and [development source](experiments/development/src/task_b/b1_extraction.py) | Preprocessing, exclusion, gutter selection, paragraph bounds and reading order. |
| [Extraction summary](experiments/codec-release/evaluation/task_b/extraction/extraction_summary.json) and [local-review coordinate index](Supporting_Evidence/Task_B_Manual_Review/paragraph_index.csv) | Pages 001–008 produced 6, 8, 7, 7, 4, 8, 7 and 7 crops. The index records source coordinates and paragraph and column numbers. |
| [Page inspection](documentation/development/inspection/document_validation.json) and [inspection notes](documentation/development/project_inspection.md) | Image/input characteristics and the original inspection of lecturer examples. |
| [Review guide](Supporting_Evidence/Task_B_Manual_Review/README.md) and [final validation](Supporting_Evidence/Verification/final_validation.json) | All 54 crops and eight source overlays are available in the local review archive. Figure 8 shows single-, double- and triple-column examples. |

The projection reconstructs spatial order. Semantically continuous paragraphs split across columns may remain separate crops, consistent with the lecturer’s examples. Greyscale photographs, borderless tables and more complex layouts were outside the demonstrated scope.

## Appendix B2 — Quantitative Performance and Reading-Order Evaluation

Report §§8 and 10 and Figure 9. B2 uses one-to-one greedy matching at IoU ≥ 0.50. The baseline applies the same paragraph detector across the full width using `detect_paragraphs(binary, [(0, w)])`. The improved method evaluates the column-aware crops. [Baseline and matching implementation](src/task_b/b2_evaluation.py)

| Scope | Baseline result | Improved result |
| --- | --- | --- |
| All eight pages | 10 TP, 7 FP, 44 FN. Precision 58.82%, recall 18.52%, F1 28.17%, mean matched IoU 96.66%. | 54 TP, 0 FP, 0 FN. Precision, recall and F1 100%, mean matched IoU 94.53%, correct order on 8/8 pages. |
| Single-column, 2 pages | F1 95.24%, 10 matches. | 10/10 matches, mean IoU 96.69%. |
| Double-column, 4 pages | F1 0%, 0 matches. | 28/28 matches, mean IoU 92.42%. |
| Triple-column, 2 pages | F1 0%, 0 matches. | 16/16 matches, mean IoU 96.87%. |
| Lecturer references, page 008 | 0/7 matches. | 7/7 matches, mean IoU 79.96%, minimum 0.5998, full measured foreground retention and zero measured contamination. |

- [All-page scores, order and per-layout matches](Supporting_Evidence/Verification/b2_all_page_evaluation.json) · [Lecturer-reference alignment, scores and pixel-fidelity checks](Supporting_Evidence/Verification/b2_lecturer_reference_evaluation.json) · [Figure 9](report_figures/Figure_09_Paragraph_Performance.png)
- [Runtime annotation file](evaluation/task_b/extraction/ground_truth.json) · [Historical annotation tool](experiments/development/src/task_b/annotate_ground_truth.py) · [Coordinate index](Supporting_Evidence/Task_B_Manual_Review/paragraph_index.csv)

The 47 AI-assisted boxes on pages 001–007 need independent adjudication. The seven lecturer crops are the independently supplied references for page 008. The final validation recovered all 54 pixel-exact crops and reproduced all eight overlays. Exact crop pixels establish preservation within the chosen bounds. The 100% score applies to these eight development pages at the stated threshold, and the baseline IoU describes only its ten matches.

## Appendix C — Final Verification and Supporting Evidence

Report §§5–6, 8–10 and the report’s Evidence and reproducibility records.

- The [final validation JSON](Supporting_Evidence/Verification/final_validation.json) records the street SHA-256, frame counts, A3 and A4 exact reconstruction, frame-303 pixel bounds and final MP4 hash. A2–A4 list frame 303 as the only changed decoded frame in the comparison with the backup. A5’s inter-frame re-encode changed additional decoded frames.
- The [frame-303 correction CSV](Supporting_Evidence/Verification/frame_303_correction.csv), [A2 summary](Supporting_Evidence/Verification/a2_summary.json) and [final A2 source](src/task_a/a2.py) distinguish the review-assisted correction from automatic detections. The archived final MP4 matches the latest verification SHA-256.
- The [clean-run record](Supporting_Evidence/Verification/clean_run_summary.json), [submission checklist](Supporting_Evidence/Verification/SUBMISSION_CHECKLIST.md) and [reference verification TSV](Supporting_Evidence/Verification/reference_check.tsv) support the execution, report and submission checks. The checklist predates the current package naming.
- The [report register](report/README.md), [figure register](report_figures/README.md) and [local-output guide](Supporting_Evidence/Task_B_Manual_Review/README.md) locate the exact report, figures, crops and overlays. The author personally reviewed the final video and paragraph outputs. Independent privacy review and adjudication of AI-assisted labels remain open in the project records.

## Appendix D — Development Documentation and Historical Experiments

Report §§1, 2–8 and 10. Use the earlier records to understand why the method changed and how each measurement was obtained.

- [Initial inspection](documentation/development/project_inspection.md), [implementation plan](documentation/development/implementation_plan.md), [input manifest](documentation/development/inspection/original_manifest.json) and [original integrity check](documentation/development/inspection/original_integrity_check.json). The plan contains proposals. The observed input measurements and later experimental outcomes have separate records.
- [A1 development results](documentation/development/a1_results.md), [A1 runs 001–003](experiments/development/evaluation/task_a/a1/) and [selected run 003 records](experiments/records/A1_run_003/). The file inventory resolves identical artefacts from multiple runs or source folders to their canonical copy.
- [A2 earlier methods and annotation attempts](experiments/development/evaluation/task_a/a2/) and [development source](experiments/development/src/). The coarse and invalid annotation analyses remain historical diagnostics.
- [Historical lossy baseline](experiments/baseline/), [pre-correction codec release](experiments/codec-release/) and [implementation comparison](documentation/implementation_comparison.csv). The older runners and versions support inspection of the original encoding and processing decisions. Paths and evidence vintages are described in the [experiments guide](experiments/README.md).
- [Inventory and evidence status](documentation/README.md) and [publication review](documentation/PUBLICATION.md) locate retained, local-only, duplicate and source-only assets with their provenance and disclosure decisions.
