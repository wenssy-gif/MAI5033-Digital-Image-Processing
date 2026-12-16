# A1 implementation and measured results

**Completed:** 7 December 2026, Malaysia time. **Scope:** Task A1 only. This is a component results record, not the final technical report. Authoritative evidence: `evaluation/task_a/a1/run_003/`.

## 1. Outcome and scope of the evidence

The implemented multi-cue detector classifies the complete genuine `Task_A:/street.mp4` as **day**, with 36 samples, median score **1.61380**, and **34/36 = 94.44%** decisive temporal agreement. Agreement is a consistency measure, not a probability of correctness. The output at `outputs/task_a/a1/street_a1.mp4` is **byte-for-byte identical** to the original, so it receives no unnecessary enhancement. Both contain **1,034 frames, 1280 × 720, 30 fps, 34.4667 seconds** and decode completely.

The calibration-selected enhancement is **gamma 0.60 on Y in YCrCb**, with a fixed lookup table throughout each enhanced clip. It improves visibility on the tested synthetic cases but cannot recover all lost detail or colour. It is not universally best: additive +60 has a slightly lower held-out average paired RMSE, and CLAHE provides stronger local contrast. The frozen selection is retained rather than changed after seeing evaluation results.

Only one genuine location video is available, and it is daytime. **No genuine nighttime accuracy, four-location coverage, real-world generalisation or assured Excellent grade is claimed.** Low-light results below are controlled synthetic exposure tests derived from this same clip. A2–A5 and Task B have not been implemented or changed.

## 2. Source, environment and execution

| Item | Verified value or location |
|---|---|
| Original input | `Task_A:/street.mp4`; the folder name includes the colon |
| Interpreter | `/opt/anaconda3/bin/python` |
| Versions | Python 3.14.6; OpenCV 5.0.0; NumPy 2.5.3; Matplotlib 3.11.2 |
| Core implementation | [`src/task_a/a1.py`](../../experiments/development/src/task_a/a1.py) |
| Frozen configuration | [`src/task_a/a1_config.json`](../../src/task_a/a1_config.json) |
| Reproducible experiments | [`src/task_a/a1_experiments.py`](../../experiments/development/src/task_a/a1_experiments.py) |
| Regression tests | [`src/task_a/test_a1.py`](../../experiments/development/src/task_a/test_a1.py) |
| Execution and IDE guide | [`src/task_a/README_A1.md`](../../experiments/development/src/task_a/README_A1.md) |
| Protocol fixed before experiments | [`evaluation/task_a/a1/protocol.json`](../../experiments/records/A1_run_003/protocol.json) |
| Experiment execution | `run_003/execution.log`, `run_003/run_summary.json` |
| Tests | **11 tests passed**, including actual day/low-light/ambiguous video branches |

Only permitted libraries are explicitly imported, plus the project's own A1 module. No package installation or base-environment modification was performed. Temporary plotting caches are placed in the system temporary directory. Paths are based on the source location, configuration is JSON, and errors are explicit for unreadable inputs, invalid parameters, incomplete decoding and existing outputs.

The production pipeline streams decoded frames; it does not hold a full video in memory. The experiment harness keeps 36 representative full-resolution frames (about 95 MiB of pixel arrays) to give all candidates identical inputs. At 1 Hz, classification statistics use aspect-preserving downsampling to width 640; image-quality measurements and transformations use native 1280 × 720 resolution.

## 3. Experimental design and separation

| Role | Source-time intervals | Number of sampled source frames |
|---|---|---:|
| Calibration | [0, 8) s and [16, 20) s | 12 |
| Evaluation | [9, 15) s and [21, 35) s, limited by clip length | 21 |
| Guard samples | 8, 15 and 20 s | 3 |
| Whole-clip descriptive decision | Every integer second 0–34, plus final frame at 34.4333 s | 36 |

Intervals are half-open. The final sample supplements the approximate one-second spacing. Guard samples are excluded from parameter calibration and held-out scores, but retained for whole-clip analysis. Calibration and evaluation use different temporal blocks; the same scene and nearby frames remain correlated. These are **held-out temporal tests, not an independent or blind dataset**: the original clip was inspected in Phase 1. There are only two evaluation blocks, so frame counts must not be treated as independent subjects for confidence intervals or significance claims.

Synthetic inputs use encoded BGR values, rounding and clipping to uint8:

`synthetic = clip(round(255 × gain × (original / 255)^power + noise), 0, 255)`

| Case ID | Gain | Power | Gaussian noise σ, per BGR channel | Use |
|---|---:|---:|---:|---|
| `gain045` | 0.45 | 1 | 0 | Calibration and evaluation |
| `gain025` | 0.25 | 1 | 0 | Calibration and evaluation |
| `gain035_noise3` | 0.35 | 1 | 3 | Calibration and evaluation; dense temporal video |
| `power220` | 1.00 | 2.2 | 0 | Nonlinear darkening, calibration and evaluation |
| `stress_gain010_noise6` | 0.10 | 1 | 6 | Evaluation-only severe failure case |

Seed **5033 + source frame index** makes the noise reproducible. All methods receive the same pixels. A paired clean/noisy version isolates response to injected noise. This is not a physical simulation of illumination, shot noise, exposure time, colour temperature, compression or a real camera at night. Multiplicative and nonlinear cases reduce, but do not remove, favouritism toward any one inverse transform. The stress case is excluded from method selection and the primary four-case averages.

## 4. Classification algorithms and actual results

**Baseline:** convert BGR to grayscale and compare the mean with a configurable threshold. For the simple video/block baseline, use the first available sampled frame. For the fair per-frame comparison, apply this same rule separately to every sampled image.

**Multi-cue design:** calculate mean, median, a 256-bin histogram, its p90, and the percentage of grayscale pixels below 50. For each frame, take the median of four normalised quantities:

`score = median(mean/T, median/(0.9T), p90/(1.8T), (100 − dark_pct)/45)`.

Take the median score across sampled frames. A score below 1 suggests low exposure; above 1 suggests adequate exposure. Flag **ambiguous** when the aggregate is within ±0.08 of 1, or fewer than 70% of samples decisively support its side of that band. The cues are correlated engineering measurements, not independent votes or calibrated probabilities. All cue boundaries, margin, agreement and sampling interval are configurable; no classification depends on the filename.

Thresholds 40–125 in steps of five were calibrated. The objective weights genuine-day error 50% and the mean error across the four synthetic conditions 50%; an abstention counts as an error for this conservative comparison. A widest-optimal-plateau midpoint rule was specified, but the optima here were isolated: **baseline T=75**, calibration balanced error **0.00%**; **multi-cue T=70**, calibration error **8.33%**. Other cue constants were fixed engineering assumptions, not learned from evaluation data. The selected threshold and enhancement were written to `selected_config.json` before evaluation metrics were processed.

| Evaluation condition | Frames | Baseline: day / low-light / ambiguous | Multi-cue: day / low-light / ambiguous |
|---|---|---|---|
| genuine_day | 21 | 20 / 1 / 0 | 20 / 1 / 0 |
| gain045 | 21 | 0 / 21 / 0 | 0 / 19 / 2 |
| gain025 | 21 | 0 / 21 / 0 | 0 / 21 / 0 |
| gain035_noise3 | 21 | 0 / 21 / 0 | 0 / 21 / 0 |
| power220 | 21 | 4 / 17 / 0 | 4 / 10 / 7 |

The table uses the software label `night` as **low-light** for synthetic inputs. Expected synthetic labels are exposure-test labels, not actual time-of-day annotations. Held-out balanced proxy error is **4.76% baseline** and **10.12% multi-cue**, including ambiguity. Thus the more elaborate design does **not** demonstrate superior per-frame classification on these data. It abstains on nine synthetic frames and still calls four nonlinear-darkened frames day.

At the block level, the baseline calls the genuine [21, end) block night because the first frame has mean **60.24**. The multi-cue temporal decision correctly calls both genuine evaluation blocks day. On the complete clip, both methods call it day. Individual genuine frames at 20 s (guard) and 21 s (evaluation) are wrongly called night by both frame rules because foreground content is dark. Temporal aggregation prevents these isolated errors from triggering enhancement of the full daytime clip.

A diagnostic ablation takes the temporal median of the frame means, retaining the baseline threshold 75. It classifies all ten evaluation block/condition combinations as expected. The first-frame baseline gets nine; multi-cue gets eight with two abstentions on `power220`. **The observed robustness benefit is attributable to sampling/aggregation; these results do not establish that the additional cues are necessary.** The multi-cue pipeline is retained as the requested configurable, conservative implementation; this ablation supports reconsidering a simpler temporal-mean decision when more genuine videos become available.

## 5. Enhancement comparison and frozen selection

Candidates were additive offsets **+20, +40, +60**; gamma **0.60, 0.75, 0.90**; and CLAHE clip limits **1, 2, 3** with an **8 × 8 tile grid**. `none` is the unchanged control. Each transform changes Y only in YCrCb, retaining Cr/Cb before conversion back to BGR. Additive/gamma use a cached 256-entry lookup table. CLAHE uses a reusable object; its local mappings remain image-dependent.

The predeclared selection objective minimises the average per-frame luminance RMSE against the known original across four equally weighted synthetic calibration conditions. Constraints are mean Y≥250 percentage ≤1%, mean any-BGR-channel≥250 percentage ≤3%, and **median per-frame injected-noise amplification ≤3**. These are project-specific engineering guardrails, not perceptual standards. They apply to aggregate calibration results, not every frame or condition.

| Candidate | Calibration paired RMSE | Median injected noise × | Eligible |
|---|---|---|---|
| additive_20 | 58.80 | 1.00 | True |
| additive_40 | 46.82 | 1.00 | True |
| additive_60 | 42.47 | 1.00 | True |
| gamma_0.6 | 41.36 | 2.30 | True |
| gamma_0.75 | 55.67 | 1.57 | True |
| gamma_0.9 | 67.77 | 1.19 | True |
| clahe_1 | 55.92 | 1.76 | True |
| clahe_2 | 44.84 | 2.55 | True |
| clahe_3 | 39.25 | 3.34 | False |

Gamma **0.60** has the lowest eligible calibration RMSE. CLAHE 3 has lower error but violates the noise constraint. The selection margin over additive +60 is small (about 1.11 intensity units); no statistical superiority is asserted. The choice remained unchanged after corrected measurements and visual review.

**Held-out four-condition averages:**

| Method | Mean Y | Mean of frame medians | Dark % | Y ≥ 250 % | p90 − p10 | Paired RMSE | Noise × |
|---|---|---|---|---|---|---|---|
| none | 44.08 | 37.93 | 65.14 | 0.04 | 76.54 | 75.30 | 1.00 |
| additive_20 | 63.99 | 57.93 | 40.03 | 0.28 | 76.46 | 58.75 | 1.00 |
| additive_40 | 83.85 | 77.93 | 14.98 | 0.36 | 76.32 | 45.31 | 1.00 |
| additive_60 | 103.62 | 97.93 | 0.00 | 0.47 | 76.12 | 38.62 | 1.00 |
| gamma_0.6 | 80.84 | 79.85 | 23.12 | 0.09 | 98.05 | 40.18 | 2.18 |
| gamma_0.75 | 63.78 | 60.27 | 38.72 | 0.05 | 91.00 | 55.37 | 1.52 |
| gamma_0.9 | 50.94 | 45.65 | 55.59 | 0.05 | 82.38 | 68.17 | 1.17 |
| clahe_1 | 60.32 | 53.82 | 46.69 | 0.06 | 101.25 | 57.62 | 1.77 |
| clahe_2 | 73.01 | 66.51 | 37.95 | 0.07 | 122.04 | 45.93 | 2.55 |
| clahe_3 | 83.00 | 76.56 | 32.73 | 0.07 | 138.49 | 39.34 | 3.32 |

Values are means of frame-level metrics, equally averaged across the four conditions. “Median” is the mean of individual frame medians, not a pooled-image median. Noise amplification is evaluated only on the noisy condition; other summary columns include all four conditions. Raw, unrounded per-frame values are in `enhancement_frame_metrics.csv` and condition summaries in `enhancement_summary.csv`.

**Metric definitions:** Y uses `COLOR_BGR2YCrCb` for both reference and output. Dark pixels have Y<50. Y≥250 and any-channel≥250 are **near-clipping warnings**, not proof of saturation. Exact Y=255 percentage is separately recorded as `saturated_pct`. Contrast uses p90−p10 and standard deviation; percentile values use a nearest-rank histogram convention. Paired luminance RMSE and MAE are valid here because the source frame is known; they are not available as reference-free quality measurements for genuine night footage. No-op reference RMSE is exactly zero after the evaluation consistency fix.

| Synthetic condition | Mean Y: before → after | Dark %: before → after | Paired RMSE: before → after | After RGB ≥ 250 % |
|---|---|---|---|---|
| gain045 | 49.42 → 89.36 | 50.14 → 15.36 | 69.89 → 34.77 | 0.00 |
| gain025 | 27.45 → 62.77 | 90.03 → 29.25 | 95.31 → 60.64 | 0.00 |
| gain035_noise3 | 38.54 → 77.29 | 66.35 → 20.12 | 82.62 → 46.75 | 0.00 |
| power220 | 60.90 → 93.93 | 54.04 → 27.76 | 53.39 → 18.54 | 4.85 |
| stress_gain010_noise6 | 11.47 → 37.43 | 100.00 → 75.11 | 114.31 → 89.00 | 0.00 |

The selected setting reduces four-condition average RMSE from **75.30 to 40.18**, raises intensity spread from **76.54 to 98.05**, and reduces dark-pixel percentage from **65.14% to 23.12%**. These do not by themselves establish visual quality. Additive +60 obtains a lower held-out RMSE (**38.62**) but eliminates all dark pixels and leaves a visible grey veil in the inspected examples. Gamma retains deeper blacks and more tonal separation, while gamma 0.75/0.90 leave more underexposure. CLAHE 2/3 reveals local detail but makes injected grain more conspicuous.

**Detail, noise and colour:** Sobel-gradient MAE against the known reference is **2.55** unchanged, **2.05** gamma 0.60, **2.50** additive +60 and **1.77** CLAHE 2, averaged over the primary evaluation cases. This edge-based proxy is affected by noise and contrast and cannot establish semantic detail recovery. The noise proxy compares the luma difference between matched noisy/clean outputs within reference regions whose Sobel magnitude is below 2, divided by the corresponding input-noise standard deviation. On the noisy evaluation condition it is **2.18× gamma 0.60**, **1.00× additive**, and **3.32× CLAHE 3**. Gamma therefore amplifies noise substantially; no denoising or missing-detail recovery is claimed.

Average Cr/Cb round-trip MAE relative to the synthetic input is about **0.030** for gamma 0.60 versus **0.135** for additive +60, on a 0–255 channel scale. Retaining input chroma does not restore chroma suppressed by synthetic darkening. Visually, enhanced examples remain less colourful than their original daylight references. Output conversion can clip coloured highlights: `power220` reaches **4.85%** near-clipping in at least one BGR channel after gamma, despite the pooled calibration constraint passing. Mean exact Y saturation after gamma across the primary evaluation cases is **0.00194%**; low Y saturation does not rule out colour-channel clipping.

Forced enhancement of genuine daylight is included only as a counterfactual experiment. It raises mean Y from **109.83 to 144.35**, and any-channel near-clipping from **3.05% to 7.30%** for gamma 0.60. These results support the no-op daytime policy. The delivered genuine output is not this counterfactual; it is unchanged.

## 6. Temporal consistency and actual video export

A dense **22–26 s**, 120-frame, 30 fps segment is evaluated using synthetic gain 0.35 plus σ=3 noise. Parameters stay fixed for the whole clip; there are **zero parameter changes**. Frame-mean brightness and deviations from the aligned original are measured before video encoding.

| Method | SD of frame means | Mean absolute adjacent change | Max adjacent change | SD of reference-relative changes |
|---|---|---|---|---|
| original | 8.737 | 0.546 | 2.157 | 0.000 |
| synthetic | 2.978 | 0.188 | 0.752 | 0.428 |
| additive_60 | 2.978 | 0.188 | 0.752 | 0.428 |
| gamma_0.6 | 5.880 | 0.319 | 1.357 | 0.288 |
| gamma_0.75 | 4.610 | 0.265 | 1.110 | 0.342 |
| gamma_0.9 | 3.552 | 0.216 | 0.883 | 0.396 |
| clahe_2 | 4.070 | 0.286 | 1.502 | 0.400 |
| clahe_3 | 4.755 | 0.335 | 1.624 | 0.416 |

Gamma 0.60's adjacent change is **0.319** intensity units on average, compared with **0.188** for the darkened input and **0.546** for the original. The reference-relative adjacent-change SD drops from **0.428** for the synthetic input to **0.288** after gamma. Increased absolute variation can simply restore scene contrast; lower variation alone is not necessarily better. Motion and independently sampled noise contribute to every curve, so these are **temporal brightness proxies, not a perceptual or motion-compensated flicker score**. A fixed LUT avoids parameter-induced jumps, but cannot prove absence of visible flicker in all scenes.

The actual compressed synthetic MP4 is classified as low-light from five samples (score **0.48810**, agreement 100%), enhanced and completely decoded. Input and output are both **120 frames, 1280 × 720, 30 fps, 4.0 s**. Transform comparisons use uncompressed frame arrays; the saved `mp4v` demonstration can introduce additional codec loss and is not the source of the paired enhancement-quality tables. Actual encode/decode branch timing is recorded separately.

## 7. Performance and optimisation

Each method was warmed and timed on six identical evaluation images over three interleaved repetitions: **18 timings per method**. Timings include colour conversion and enhancement, but exclude decode, encode, metrics, plotting and object/LUT creation. Values are specific to this Mac and run. OpenCV was asked for one thread but **reported 10**; the request was not honoured. These are therefore not single-thread benchmark claims.

| Method | Median ms/frame | p10–p90 ms | Transform FPS |
|---|---|---|---|
| none | 0.142 | 0.090–0.228 | 7058.8 |
| additive_20 | 1.884 | 1.752–2.099 | 530.8 |
| additive_40 | 1.825 | 1.709–2.044 | 548.0 |
| additive_60 | 1.843 | 1.710–2.124 | 542.7 |
| gamma_0.6 | 1.773 | 1.701–2.274 | 564.0 |
| gamma_0.75 | 1.805 | 1.746–2.237 | 554.1 |
| gamma_0.9 | 1.811 | 1.669–1.979 | 552.2 |
| clahe_1 | 3.268 | 3.050–3.613 | 306.0 |
| clahe_2 | 3.233 | 3.043–3.518 | 309.3 |
| clahe_3 | 3.242 | 3.057–3.560 | 308.4 |

For the real synthetic-video branch, processing including decode/transform/encode took **0.596 s**, or **201.5 FPS**. The recorded analysis + processing + verification interval was **0.698 s**, around **172 FPS** for the short 120-frame clip; this excludes process startup, initial metadata/hash preflight and final log writing. Do not extrapolate such short, cached-input timings to long videos without measuring them. The genuine pass-through's copy-rate FPS is merely file copying and is **not** enhancement performance.

Two implementation optimisations were checked against equivalent calculations on a full-resolution held-out frame, then measured with 20 interleaved repetitions:

| Operation | Direct calculation | Optimised calculation | Measured speed-up | Equivalence |
|---|---:|---:|---:|---|
| Gamma transform including colour conversions | 8.082 ms | 1.754 ms cached LUT | 4.61× | Output bytes exactly equal |
| Brightness distribution statistics | 4.713 ms separate NumPy reductions/percentiles | 1.537 ms shared histogram | 3.07× | Same statistics within numerical tolerance |

The histogram benchmark's direct version computes a subset of the fast version's returned statistics, so this comparison does not artificially give the reference extra work. Raw optimisation timings are retained in `optimisation_repetitions.csv`. These small changes improve speed without adding external dependencies or changing the selected algorithm.

## 8. Visual evidence and measured-data index

All paths below are relative to `evaluation/task_a/a1/run_003/`. Original/synthetic PNGs are lossless and were reopened to verify their pixels. Figures use fixed intensity scales and consistent axes where comparisons require them; histogram ceilings include the full peaks.

| Evidence | Files |
|---|---|
| Six original frames at 0, 6, 10, 17, 23 and 31 s | `frames/original_day/frame_*.png` |
| Matched synthetic frames, clearly separated by case | `frames/synthetic/<case>/frame_*.png` |
| Before/after candidate panels at 6 s and 23 s | `figures/enhancement_comparison_calibration.png`, `figures/enhancement_comparison_evaluation.png` |
| Paired intensity histograms | `figures/histograms_calibration.png`, `figures/histograms_evaluation.png` |
| Sampled classification and dense temporal brightness | `figures/temporal_classification.png`, `figures/temporal_enhancement.png` |
| Enhancement and threshold sensitivity | `figures/method_comparison.png`, `figures/enhancement_parameter_sensitivity.png`, `figures/threshold_sensitivity.png` |
| Processing-time and optimisation comparisons | `figures/processing_times.png`, `figures/optimisation.png` |
| Retained severe and semantic failure examples | `figures/failure_severe_low_light.png`, `figures/failure_semantic_ambiguity.png`, `frames/failure_cases/` |
| Classification raw measurements and block decisions | `classification_frames.csv`, `classification_blocks.csv`, `classification_threshold_sensitivity.csv`, `threshold_selection.json` |
| Quality measurements and selection | `enhancement_frame_metrics.csv`, `enhancement_summary.csv`, `enhancement_selection_calibration.csv`, `selected_config.json` |
| Dense timing-independent temporal data | `dense_temporal_frames.csv`, `dense_temporal_summary.csv` |
| Timing measurements | `processing_times.csv`, `optimisation_summary.csv`, `optimisation_repetitions.csv` |
| Synthetic video and actual enhanced export | `synthetic_gain035_noise3_22s_26s.mp4`, `synthetic_a1_enhanced.mp4`, accompanying JSON |
| Integrity and checks | `original_integrity.json`, `artifact_validation.json`, `tests.log`, `run_summary.json` |

Held-out comparison of identical synthetic inputs (`../evaluation/task_a/a1/run_003/figures/enhancement_comparison_evaluation.png`, original evidence location)

![Threshold calibration and held-out sensitivity](../../experiments/development/evaluation/task_a/a1/run_001/figures/threshold_sensitivity.png)

## 9. Weaknesses, assumptions and responsible decisions

**Measured failures:** nonlinear darkening preserves bright histogram tails and produces incorrect day decisions or abstention. Dark foreground at 20–21 s defeats individual-frame rules. On the severe gain 0.10/σ=6 case, gamma leaves **75.11%** of pixels dark and paired RMSE **89.00**, with noise amplification **2.62×**; the example remains visibly dim and grainy. The method cannot reconstruct detail removed by quantisation, clipping or low signal-to-noise ratio.

**Procedural counterexamples:** a capped-dark gradient is labelled night, while a dark image with a large bright glare strip is labelled day. These fixtures have no true capture time; they demonstrate that pixel intensity cannot distinguish a dark daytime subject from nighttime, or a brightly illuminated night scene from day. Their recorded labels are in `procedural_stress.json`. They are not real-world false-positive rates.

**Assumptions and untested cases:** one stable clip-level decision is suitable for this short source. A video containing a real day-to-night transition may need separately assessed temporal segments; the current policy can miss such transitions or flag disagreement. Letterboxing, unusual colour casts, camera motion blur, auto-exposure changes, real sensor noise, different cameras and additional locations were not validated. Sample thinning and independent genuine videos should be used in future evaluation. The current support clips must not be substituted for missing locations.

**Stakeholder implications and leadership decisions:** preserve the lecturer's source and record all derivatives; disclose synthetic data and alterations to the assessor; retain adverse results and the simpler ablation; treat uncertainty as a review signal rather than forcing a brightness change. The student/content owner should inspect ambiguous or mixed-light clips before selecting alternate settings. Enhancement can change viewers' interpretation of scene visibility and is not evidence of actual capture conditions. Pedestrians remain identifiable because face privacy processing belongs to A2 and is not complete; these A1 outputs should not be presented as anonymised or as the finished publication-ready Task A video. No consent, stakeholder interview, publication approval or team activity is invented.

The evaluator should receive the exact protocol, settings and raw data alongside these conclusions. The parameter-sensitivity plots on evaluation data are diagnostic only; no settings were changed in response to them. The final report should later distinguish the successful A1 engineering demonstration from the still-missing genuine night/location validation.

## 10. Verification, corrections and provenance

All **22 original lecturer files** match the Phase 1 SHA-256 manifest. The street input and delivered pass-through share SHA-256:

`09fbf97a3b7cd131f09befb39c70b019eae5990c125e11240b25569518f018b6`

The final experiment reopens **50 PNGs**, parses **11 CSVs** and all generated JSON, and fully decodes its three MP4 outputs. A separate actual CLI invocation verifies the delivered genuine output. The regression suite exercises saturation arithmetic, monotonic gamma, exact no-op, seeded noise, robust/ambiguous decisions, malformed settings, numerical statistics, identity-reference quality metrics, real video IO and refusal to overwrite source/output/sidecars. The two optimisation comparisons also assert equivalent outputs. Run metadata records versions, source/protocol hashes and actual OpenCV thread reporting.

Development records `run_001` and `run_002` are retained but superseded. Corrections before `run_003`: (1) the noise-selection constraint now uses the intended median of individual calibration frames instead of a median of already averaged condition results; (2) reference and output quality metrics now use identical Y conversion, removing a tiny spurious no-op RMSE; (3) histogram axes no longer truncate a peak; (4) requested and reported thread counts are distinguished. A quality-metric regression test and quantitative optimisation checks were added. The full corrected run was executed again; detector thresholds and the selected enhancement remained unchanged. Earlier numbers must not be mixed into the final tables.

These checks establish file readability, numerical contracts and the stated behavior on the supplied/synthetic data. They do not establish flawless detection, perceptual quality in every frame, external validity, or completed integration with later tasks.

## 11. Reproduction instructions

From the project directory, using the existing interpreter:

```bash
cd development-workspace
/opt/anaconda3/bin/python src/task_a/a1.py \
  --input 'Task_A:/street.mp4' \
  --output outputs/task_a/a1/street_a1_repeat.mp4
/opt/anaconda3/bin/python src/task_a/a1_experiments.py --run-name run_004
/opt/anaconda3/bin/python -m unittest discover -s src/task_a -p 'test_a1.py' -v
```

Use unused output filenames/run names. Existing outputs are never silently overwritten. The main entry point reads `src/task_a/a1_config.json` by default; use `--config` for a separately recorded configuration. The experiment regenerates synthetic inputs and figures from the untouched source and protocol. Numerical outputs are deterministic for the same environment; timings and encoded bytes can vary across builds/hardware. Detailed Spyder/VS Code instructions are in `src/task_a/README_A1.md`; CLI execution has been tested, while graphical IDE operation has not been exercised in this run.

## 12. Relevant Excellent-rubric evidence

The assessment brief, pages 4–5, is the authority. The following maps evidence to the Phase 1 criterion IDs; it does not assign marks.

| Criterion | Excellent expectation | Actual A1 evidence | Remaining gap |
|---|---|---|---|
| A-R1: Day/Night Detection & Brightness Enhancement, 15% of Task A (4.5 marks) | Highly accurate brightness/histogram classification; effective visibility improvement while preserving quality | Genuine clip unchanged; mean/histogram/temporal comparison; threshold sensitivity; gamma/additive/CLAHE comparison; clipping, colour, noise, detail and temporal evidence | One genuine daylight clip only; synthetic failures and ambiguities prevent a general high-accuracy claim; real nighttime footage still needed |
| A-R5: Algorithm Performance Evaluation, 15% (4.5 marks) | Thorough suitable metrics, comparisons and experimental investigation across scenarios/contexts | Separate temporal blocks; multiple controlled exposure/noise cases; paired baseline and temporal ablation; measured trade-offs, runtime, optimisation and retained failures | Synthetic contexts are limited; A2–A5 and genuine cross-location evaluation remain outside A1 |
| A-R6: Leadership, Ethics & Stakeholders, 10% (3 marks) | Excellent ethical/privacy/security awareness and responsible professional decisions | Preserved originals; transparent uncertainty and synthetic provenance; no false anonymity/generalisation claims; accountable review and publication recommendations | Full face-privacy analysis and integrated Task A release decisions await later components |
| A-R7: Code Quality, Documentation & Report, 15% (4.5 marks) | Organised modular efficient commented code and technically clear documentation/report | Reusable functions, cached LUT/histogram, JSON config, explicit errors, regression tests, source hashes, raw data, plots and IDE/CLI instructions | Final technical report intentionally not written; integrated project documentation remains future work |

## 13. Technical references

The local assessment PDF and Phase 1 inspection/plan define the task and constraints. Official OpenCV references support the transformation principles, not the measured performance:

- [Basic linear transforms and gamma correction](https://docs.opencv.org/4.x/d3/dc1/tutorial_basic_linear_transform.html).
- [Histogram equalisation and CLAHE](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html).

API behavior and numerical results were verified against the installed OpenCV 5.0.0 rather than assumed from a documentation version.
