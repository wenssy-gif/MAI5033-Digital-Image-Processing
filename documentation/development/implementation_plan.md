# MAI5033 final project: implementation and evaluation plan

Prepared **7 December 2026** from the complete assessment brief and the measured [Phase 1 inspection](project_inspection.md).

**Planning only.** All techniques, experiments, outputs, thresholds and acceptance checks below are proposed. No Task A or Task B solution, evaluated result, final report or predicted mark has been produced. The target is 45–50/50, but the eventual grade is the assessor's decision.

## 1. Design constraints and decisions

1. Explicit project imports stay within Python standard library, `cv2`, `numpy` and `matplotlib`. No Pillow, SciPy, pandas, scikit-image, scikit-learn, OCR packages, MoviePy, PyAV, deep-learning frameworks or external processing services. OpenCV's internal decoder backend is part of the permitted OpenCV package; do not invoke external FFmpeg as a workaround.
2. Inputs are read-only and are resolved using `pathlib`. Actual source roots are `Task_A:` and `Task_B:`. Exclude directories masquerading as `.png` paths with `is_file()`.
3. Resolve **missing `CascadeClassifier` and Haar XML** before A2. Do not hide the problem with an unrelated dependency or label a loaded XML as a working detector. Retest imports, classifier loading, positive/negative examples and video I/O after any later agreed environment change.
4. Keep the implementation small: one streaming pipeline per task, small testable functions, one configuration file per task, CSV/JSON evidence and PNG/video outputs. Avoid deep learning, GUI applications and a large framework.
5. Defaults should be justified by observations: 30 fps, 1280 × 720 for current Task A inputs; loop the presenter; append the existing animated end screen; preserve alpha; retain original document pixels when cropping.
6. Treat the lecturer video as an appearance example, not detector ground truth. Preserve aspect ratios and improve privacy coverage instead of copying its mistakes.
7. Task B extracts **spatial paragraph image regions**, not recognised text or reconstructed semantic paragraphs. A paragraph crossing a column boundary remains two ordered crops, as references 3 and 4 demonstrate.
8. Keep experimental labels, manual corrections and lecturer reference boxes outside runtime detection logic. No filename-specific coordinates or expected counts may determine algorithm output.

## 2. Proposed structure and reproducibility

| Planned location | Responsibility and deliverables |
|---|---|
| `src/task_a/main.py` | CLI/Spyder-compatible entry function, input discovery, streaming orchestration and per-video summary |
| `src/task_a/processing.py` | Brightness analysis/enhancement, face detection/blur, geometry, alpha compositing and time-to-frame mapping |
| `src/task_a/config.json` | Input paths, explicit exclusions, classifier path, enhancement parameters, layout, loop policy, output fps/codec |
| `src/task_b/main.py` | Page discovery, orchestration, ordered export and per-page summary |
| `src/task_b/segmentation.py` | Preprocessing, non-text regions, columns, line/paragraph grouping and reading order |
| `src/task_b/config.json` | Scale-normalised segmentation parameters and output settings; no page-specific boxes |
| `outputs/task_a/<input_stem>_processed.avi` | One processed video per genuine location input; never process reference/support clips as locations |
| `outputs/task_b/<page_stem>/paragraph_001.png`, etc. | Native-resolution crops with deterministic numbering, plus a CSV/JSON index |
| `evaluation/task_a/` | Manual face annotations, configuration comparisons, timing/coverage tables, aligned before/after frames and boundary checks |
| `evaluation/task_b/` | Manual paragraph/exclusion annotations, per-page metrics, numbered box overlays, projections and error cases |
| `documentation/` | Run instructions, parameter rationale, decision/limitation log, source attributions and rubric evidence index |
| `report/` | Final Word report in a later phase only |

Use paths relative to a known project root, explicit function arguments, clear docstrings and useful comments explaining decisions. Check failed reads/writes, dimensions, fps, even writer dimensions, model availability and empty detections. Release captures/writers with `try/finally`. Stream full-resolution video rather than loading all frames; keep only bounded buffers. Process pages one at a time.

Each run records input SHA-256 hashes, interpreter and package versions, configuration, start time, selected codec/backend, frame/output counts and elapsed times. Save to a fresh run/output directory or refuse to overwrite an existing final result without an explicit overwrite flag. Emit clear messages for missing inputs. Numeric result tables should be reproducible from saved machine-readable records.

### Reusable location-video discovery

Accept both an explicit list of location paths and an input directory. For directory discovery, select regular video files and exclude the resolved paths of `talking.mp4`, `endscreen.mp4`, `part_a_sample.avi`, configured outputs and any evaluation derivatives. Show and log the resulting input manifest. Allow additional excluded paths in configuration. Newly supplied lecturer location videos can then be processed automatically without changing algorithm code. If the manifest contains only street, report “1 location video” and the missing-context limitation; never demand four files merely to execute street.

## 3. Task A: processing plan

Pipeline order: inspect genuine location input → analyse illumination → enhance only when justified → detect and blur location faces → composite presenter and watermarks → write main segment → append normalised end-screen frames → reopen and verify the result.

### A1. Day/night detection and brightness enhancement

**Method.** Sample frames uniformly over each location video (initial proposal: approximately one per second, including endpoints). Analyse the original scene before any overlay. Compute grayscale or Y-channel means, robust percentiles, dark-pixel proportion and a histogram. Aggregate over time with medians/votes so a passing dark coat or one bright sign does not determine the entire video label. Exclude letterbox margins if present and log the analysed region. Mixed/ambiguous clips should receive a low-confidence review flag; any optional override is recorded separately from automatic classification.

Start with a simple mean-brightness baseline; compare it with the temporal histogram summary. Calibrate a small threshold range on labelled development material. The sampled daylight means already span 80.553–137.513, so a universal threshold such as 100 cannot be justified from this clip alone. No final threshold is selected in Phase 1.

For low-light enhancement, begin with a lookup-table gamma mapping on luminance:

`Y_out = 255 * (Y_in / 255) ** gamma`, where `0 < gamma < 1` brightens.

Keep chroma unchanged, work in floating point where required, and clip only when converting back to uint8. Compare a small gamma set (e.g. 0.60, 0.75, 0.90) with a simple additive-brightness baseline. CLAHE on luminance is a **conditional comparator**, using restrained settings such as clip limit 2.0 and an 8 × 8 tile grid; it is not automatically stacked on gamma. Select the simplest method with convincing evidence of improved visibility and acceptable highlights/noise.

Use one stable transform per consistently lit clip/shot. If later inputs genuinely change lighting, use shot-based decisions or slowly smoothed parameters with hysteresis; do not switch enhancement abruptly on every frame.

**Evidence and checks (A-E1/A-E2).** Save aligned originals, outputs, luminance histograms, dark-pixel and clipped-highlight fractions, percentile spread and temporal luminance traces. Inspect faces and background detail for noise, colour distortion and blown highlights. A brighter mean or greater entropy alone is not proof of better quality. Do not use PSNR against the original dark image as a measure of successful enhancement; there is no clean bright reference.

**Limitation.** Street is the sole observed real daylight location. A valid real day/night confusion matrix and accuracy claim require genuine labelled examples of both classes. Derived darkened copies may be a separately labelled stress test, never substitutes for the three missing locations or proof of nighttime generalisation.

### A2. Face detection and blurring

**Prerequisite.** A permitted working cascade API plus `haarcascade_frontalface_default.xml`, with source/version/hash and licence attribution recorded. Do not proceed with a silently empty classifier.

**Method.** Detect on grayscale at every frame initially. Compare plain grayscale with histogram-equalised detection input; enhancement from A1 precedes detection when warranted. Test a small set of `scaleFactor`/`minNeighbors` values, for example 1.1 versus 1.2 and 4 versus 6, with `minSize` based on the annotated smallest eligible faces. If using a downscaled detection image, transform boxes back exactly and evaluate lost small-face recall.

Clip boxes to image bounds, expand them modestly to cover facial edges (initial 10–20% margin), then apply strong Gaussian blur with an odd kernel scaled to face size. Keep pixels outside the intended privacy regions unchanged before compositing/encoding. Retain detection boxes and actual blur boxes separately for evaluation. Pixelation can be one comparator if Gaussian blur leaves recognisable detail; choose one default rather than layering arbitrary effects.

Inspect temporal failures first. Only if needed, add short-lived box association/smoothing with bounded IoU matching and at most a few frames of retention. Revalidate every frame; reset at scene cuts and expiry. Track retention can improve continuity but can also blur unrelated regions after movement, so it requires an ablation, not an assumption that tracking is always better.

**Scope.** Annotate camera-facing and mildly turned visible faces consistently. Record severe profiles, distant unreadable faces, occlusions, edge truncation and faces printed on posters as separate categories/ambiguities. No claim of “all faces” can be based only on selected successful examples. The sample keeps the presenter visible; follow the processing order of blurring the location before overlay, document the consent assumption, and provide a configurable presenter-blur option where needed.

**Evidence and checks (A-E3).** Manually label a fixed set of dispersed frames plus consecutive windows around missed detections, entrances/exits and occlusions. Match detections one-to-one to ground truth using a declared IoU threshold (0.5 initially), report precision, recall, F1, false positives and misses by face-size/pose/occlusion stratum. Record frames with an unprotected eligible face, longest consecutive unprotected run, unintended blur area and processing speed. Evaluate actual blur coverage and a visual recognisability checklist as well as box accuracy; detector recall is not proof of anonymity.

### A3. Talking-video overlay

**Method.** Use a configurable top-left anchor, initial margin 10 pixels at 720p, scaled with output dimensions. Proposed default **256 × 144** at 1280 × 720 preserves 16:9 and is close to the sample's footprint without its distortion. Keep the same geometry throughout each main segment; clip/reject invalid layouts rather than silently writing outside the frame.

Drive both streams from one output clock. For output frame `k` at fps `F_out`, time is `t = k / F_out`; choose source frame `floor(t * F_source)` for constant-frame-rate sources. The presenter uses `floor(t * F_talking) % N_talking` when looping. Advance sequentially/caching repeated frames instead of seeking unnecessarily every time. Current inputs all have equal frame rate, so this reduces to direct indexing and looping at 465 frames. The final partial loop is truncated when the location ends.

**Evidence and checks (A-E4).** Verify the first frame, repeat boundaries at 15.5/31.0 seconds and the final main frame. Check fixed placement, correct ratio, frame continuity and no speed change. Test a deliberately different-fps derived fixture only as a labelled timing test, not as another location. No overlay remains over the end screen.

### A4. Watermark integration

**Method.** Load BGRA, preserve antialiased alpha, resize consistently and composite in floating point:

`output = alpha_eff * foreground + (1 - alpha_eff) * background`, with `alpha_eff = opacity * alpha / 255`.

Use the supplied course-name mark at top right and year mark at bottom right. Determine visible content from nonzero alpha and optionally trim only transparent padding before aspect-preserving scaling; this avoids the extremely sparse year canvas producing misleading placement. Initial visible widths can be roughly 150 pixels and 40 pixels at 720p, with 20-pixel margins; final visibility should be reviewed on bright and dark backgrounds. Compare restrained opacity settings (e.g. 0.70 and 1.00) and choose one consistent readable setting. Do not claim a watermark prevents theft; it provides attribution/deterrence.

**Evidence and checks (A-E4).** Show both marks on several timestamps/backgrounds, confirm transparent areas leave scene pixels untouched before encoding and text has no solid rectangular background. Check clipping, aspect ratio and stable anchors. If resizing introduces edge halos, resize premultiplied colours and alpha consistently. Treat this as a fix only if observed.

### A5. End-screen integration and export

**Method.** Use one writer with a declared output frame rate and size. Fit new inputs/end screen by aspect-preserving scaling with padding where needed, not stretching. For the existing assets no resizing is necessary. Append the end screen after the last main frame, with no presenter or marks, using the same clock/frame-count policy.

Default to a direct cut into the end asset's existing animation, matching the reference. An extra crossfade is not necessary; if later selected, specify whether frames overlap and recalculate duration. For street with no overlap, expected output is **1633 frames, 54.433333 s at 30 fps**, including all 599 end frames. This is an expected contract derived from inputs, not a generated student result.

Use MJPG/AVI as an initial inspectable export consistent with the brief's writer example; the local 12-frame smoke check passed. mp4v/MP4 is an optional tested compatibility alternative. Do not infer that the sample's MPEG-4 codec is mandatory. Full-resolution output/playback must still be tested. Save video-only output as the documented default; `VideoWriter` does not provide the required AAC audio compositing/muxing workflow, and the lecturer sample itself is silent.

**Evidence and checks (A-E5).** Reopen the entire output, count every decodable frame, assert dimensions/fps, check first/final main frames and first/final end frames, and inspect the join for black/duplicated/dropped frames. Confirm durations to within one output frame for resampling cases. Record codec, file size, wall time and throughput.

## 4. Task B: segmentation and extraction plan

### B1. Image preprocessing

Keep an untouched original grayscale/colour image for export. Make a separate analysis copy. Compare global Otsu inverted thresholding with adaptive thresholding on the clean supplied pages; start with Otsu because the backgrounds are uniform. Do not denoise or erode characters by default. If a future scan is noisy, compare minimal filtering and document lost punctuation/diacritics. Deskew only if a measured angle justifies it, preserve coordinate transforms, and retain the original source mapping.

Estimate typical character-component heights and line spacing robustly from text-like components. Use those estimates to scale kernels and gap thresholds instead of arbitrary page-specific constants. Save threshold/projection views to explain decisions (B-E1).

### B2. Identify figures, tables and other non-paragraph content

Detect long horizontal and vertical ruling lines using directional morphological opening; combine intersecting lines into table candidates. Reject the **enclosed table regions including their cell text**, not merely the lines. This matters for both the spanning table in 004 and embedded table in 008.

For the colour photographs in 005/007, use colour/saturation extent, dense texture and absence of regular text baselines as complementary cues. Expand candidate regions to include pale edges; do not assume every image is highly saturated or every dense region is a figure. Save proposed exclusion boxes and reasons for review. Exclusion masks affect analysis only, not the stored original.

There are no clear standalone headings/captions in these eight pages. If later encountered, flag ambiguous large-font/isolated blocks for review rather than deleting them solely by size. Distinguishing headings from very short paragraphs without OCR is a known limitation. Do not introduce a complex general-purpose layout model for features absent from the provided data (B-E2).

### B3. Automatic column detection

Analyse vertical foreground projections after removing non-paragraph regions and outer whitespace. Identify broad low-occupancy gutters that persist through many text-bearing rows; require substantial text on each side. Cross-check with the horizontal distribution of text-line boxes. This prevents justified inter-word spaces from being mistaken for full-height gutters.

Infer one, two or three body columns from the evidence; never use filename or known expected count as an input. Use local projection bands if a spanning region would otherwise hide a gutter. The table in 004 must be masked before global body-column estimation. The embedded photo/table in 007/008 should create exclusion zones within the right column, **not reset the whole page's reading order**. If future content genuinely changes column structure vertically, represent separate layout zones and flag uncertain cases (B-E3).

### B4. Paragraph detection

Within each detected column, group text components horizontally into line candidates with a short horizontal dilation or row projection; avoid kernels wide enough to bridge column gutters. Measure line-box vertical gaps and distinguish ordinary line spacing from larger paragraph gaps. Group consecutive lines until a paragraph gap or excluded table/figure boundary occurs. Use indentation/short final lines only as supporting evidence, never a sole reason to split.

Retain short continuation blocks, especially the two-line reference 4 in 008. Bound grouping within column and non-text boundaries so table cells, pictures and adjacent columns cannot be merged into a paragraph. Avoid treating blank spaces inside letters/line rows as paragraph breaks. Compare a simple projection-only baseline with the combined line-gap/morphology method; add complexity only when errors show the need (B-E1/B-E2/B-E3).

### B5. Extraction and reading order

Compute a tight ink/content box, add a modest scale-aware white margin, clamp to page and column boundaries and avoid including adjacent regions. Crop the **original grayscale image** at native resolution; do not export the dilated/binary analysis mask. Do not rescale, reflow, retype, stretch or sharpen the text by default. Preserve source coordinates and any transformations in metadata.

For the current layouts, sort columns left to right, then paragraph blocks top to bottom within each column. For a true spanning text region in a future page, order layout zones before sorting within each zone. A figure confined to one column does not create a page-wide zone boundary. Do not stitch column continuations: 008 must produce references 1–3 from the left, then 4–7 from the right, with the table excluded.

Output a numbered crop sequence plus an index containing source image, column/zone, order, original box, padding and flags. Save a copy of the source with numbered boxes for review. The provisional manual counts in the inspection are checks for evaluation, not values the algorithm must force (B-E4/B-E5).

## 5. Experimental design and evidence

### Shared rules

Freeze annotation definitions and development/assessment splits before tuning. Keep manual labels separate from predictions. Log every intervention; report both automatic results and any corrected results separately. Use identical input samples across compared methods. Give denominators, per-context results, failure examples and runtime, not just a pooled score or attractive screenshots.

For Task A, use separated time blocks for calibration and held-out checks, stratified to include near/far faces, occlusion and empty frames. Retain consecutive windows for temporal failure analysis; recognise that adjacent frames are correlated and not independent samples. Additional genuine location clips should be held out by video where feasible. A one-video evaluation cannot establish broad generalisation.

For Task B, a practical development set is **001, 002, 004, 005** (single/triple columns, a table and a photograph). Freeze parameters before assessing **003, 006, 007, 008**. All layouts have already been inspected and 008 references are public, so describe this as a predefined evaluation split, not a blind/unseen test. Do not tune to exact 008 boxes. There are only eight closely related Lorem ipsum pages; no broad journal-layout claim is warranted.

| Experiment | Controlled comparison | Measures and evidence | Rubric links |
|---|---|---|---|
| A-E1 | Single-frame mean threshold versus temporal brightness/histogram decision | Clip-level labels and confusion matrix only when both real classes exist; ambiguity rate, sampled brightness traces, failure from foreground occlusion | A-R1, A-R5 |
| A-E2 | Additive lift versus gamma; restrained CLAHE only if useful | Aligned frames/histograms, clipping/dark fractions, contrast, visible noise/colour, temporal stability, runtime; label artificial low-light controls | A-R1, A-R5 |
| A-E3 | Haar parameters/plain versus equalised input; blur strength; temporal retention only if needed | Face precision/recall/F1, strata, actual blur coverage, consecutive misses, false blur regions, runtime; compare privacy/quality costs | A-R2, A-R5, A-R6 |
| A-E4 | Aspect-preserving inset and alpha settings; equal/different-fps timing fixtures | Loop-frame logs, no geometry drift/stretch, transparency checks, representative backgrounds, full main-duration coverage | A-R3, A-R5 |
| A-E5 | Final integrated output and join inspection | All-frame decode, frame count, 30 fps/1280 × 720 for current inputs, 1633 expected frames for street, end boundaries, file size and throughput | A-R4, A-R5, A-R7 |
| B-E1 | Projection-only baseline versus scale-aware line grouping; Otsu versus adaptive threshold | Per-page detection precision/recall/F1 and runtime; projection/mask views; split/merge/missed-block examples | B-R1, B-R4, B-R5 |
| B-E2 | With/without whole-table and photograph exclusion | False paragraph regions, ink lost to false exclusion, detections next to figures/tables; review pages 004/005/007/008 | B-R1, B-R2, B-R4, B-R5 |
| B-E3 | Global versus region-aware column inference | Exact column-count accuracy, gutter positions, cross-column merges, paragraph metrics across 1/2/3 columns | B-R1, B-R3, B-R4, B-R5 |
| B-E4 | Export from original versus analysis mask (illustrative comparator) and padding choices | Native pixel preservation, foreground clipping/contamination, readability and original spacing; 008 references; no OCR metrics | B-R2, B-R5 |
| B-E5 | Whole-page y-sort baseline versus column-first ordering | Pairwise order accuracy and exact sequence correctness, conditional on matched regions; report missing/extra regions separately | B-R3, B-R5 |
| B-E6 | Small labelled perturbations: downscaling, mild rotation and contrast variation | Degradation in per-page metrics and runtime; compare to each same original page; never count derivatives as independent papers | B-R1, B-R4, B-R5 |
| X-E1 | Reproducible rerun and failure handling | Stable output order/counts/config, readable errors on missing inputs/model, original hashes preserved, source import review | A-R7, B-R7 |
| X-E2 | Stakeholder/decision review | Written risks, owners, mitigations, residual trade-offs and review decisions linked to observed failure examples | A-R6, B-R6 |

### Metric definitions and interpretation

- **Detection:** `IoU = intersection_area / union_area`. Use deterministic one-to-one maximum-cardinality matching at IoU ≥ 0.5, with IoU as a tie-breaker; a small standard-library matching implementation is sufficient. `precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`, and `F1 = 2PR/(P+R)`. Define empty-denominator cases as not applicable or according to a declared rule; do not silently report 100%.
- **Paragraph boxes:** annotate tight content boxes plus exclusion regions. Compare tight boxes for detection, padding separately for extraction; the lecturer's generous overlapping whitespace padding should not distort the assessment. Record over-segmentation and under-segmentation explicitly.
- **Text retention:** foreground coverage is the fraction of annotated paragraph ink retained; contamination is non-target ink inside the crop. State the binarisation used for measuring these proxies. Pixel equality with source verifies preservation, not correctness of the selected region. Inspect clipped punctuation and first/last lines manually.
- **Reading order:** among one-to-one matched paragraph pairs, compute `1 - inversions / (m*(m-1)/2)` for `m >= 2`; otherwise N/A. Also report whether every expected block appears exactly once in the correct full sequence. A missing paragraph must not disappear from the headline quality conclusion just because conditional ordering is perfect.
- **Privacy:** report eligible-face recall, the proportion of reviewed frames with any visible unprotected eligible face and longest consecutive miss. Report false blur as well; excessive background/subject blurring does not satisfy the rubric.
- **Speed:** `perf_counter()` timings, processing fps/seconds per page, actual hardware and whether decode/encode is included. Repeat final selected configurations a few times only if needed for stable timing; avoid unnecessary grids. Streaming working-memory behaviour can be described without adding profiling dependencies.

Working goals (not rubric-specified cutoffs): exact column counts on all eight pages, exact reading sequences, no clipped text, zero table/photo crops, no visible unprotected eligible faces in reviewed release footage and all-frame playable exports. Report measured misses honestly if these goals are not met; there is no invented numerical threshold guaranteeing 5/5.

## 6. Complete Excellent (5/5) rubric mapping

The criterion weights apply **within each task**. Maximum marks below are derived as task marks × criterion weight. A3 and A4 share one integration criterion; they are not separately worth 4.5 marks each.

| ID / criterion | Weight; maximum marks | Excellent requirement from brief (condensed) | Proposed techniques / experiments | Reviewable deliverables and acceptance evidence |
|---|---|---|---|---|
| A-R1 Day/Night & Enhancement | 15%; **4.5** | Highly accurate classification with suitable brightness/histogram analysis; visibility improved while image quality preserved | A1; A-E1/A-E2 | Label/decision log, representative histograms and comparisons, clipping/noise discussion; real-class limitation explicitly stated |
| A-R2 Face Detection & Blurring | 20%; **6.0** | Nearly all frames have accurate, consistent face blurring without affecting unrelated regions | A2; A-E3 | Ground-truth/prediction boxes, recall/precision, consecutive misses, coverage and false blur evidence; privacy release review |
| A-R3 Overlay & Watermarks | 15%; **4.5** | Professional positioning, scaling, transparency and consistent integration | A3/A4; A-E4 | Correct aspect ratios, alpha validation, stable anchors and looping, representative frame panels |
| A-R4 End Screen | 10%; **3.0** | Smooth append with synchronisation, transition, frame-rate and resolution consistency | A5; A-E5 | Join frames, duration arithmetic, decoded counts/size/fps, complete end animation |
| A-R5 Performance Evaluation | 15%; **4.5** | Thorough investigation using suitable metrics, comparisons, observations/experiments across contexts | A-E1–A-E5 | Paired baselines, ablations, quantitative tables, failure cases, runtime and discussion of missing real-night/location contexts |
| A-R6 Leadership / Ethics / Stakeholders | 10%; **3.0** | Strong privacy/security/ethical awareness with professional leadership recommendations and responsible decisions | X-E2, stakeholder controls below | Decision log, consent policy, release gate, data-handling plan, explicit recall–false-blur trade-off and risk ownership |
| A-R7 Code / Documentation / Report | 15%; **4.5** | Highly organised modular efficient commented code; clear structured technically detailed report | Structure/run records; X-E1 | Source, configuration, reproducible run guide, evidence index and later compliant report |
| B-R1 Paragraph Detection | 20%; **4.0** | Accurate across single/double/triple columns with minimal/no errors | B1–B4; B-E1/B-E2/B-E3/B-E6 | All-page labelled overlays, per-layout metrics, missed/split/merged-region analysis |
| B-R2 Extraction Quality | 15%; **3.0** | Clean readable proper segmentation preserving original text structure | B5; B-E2/B-E4 | Native grayscale crops, source-coordinate index, ink-retention/contamination review, comparison with seven references |
| B-R3 Column Sorting / Reading Order | 20%; **4.0** | Perfect reading sequence for multi-column paragraphs | B3/B5; B-E3/B-E5 | Column map, numbered page overlays, exact-sequence and pairwise-order results including continuation cases |
| B-R4 Image Processing Techniques | 10%; **2.0** | Appropriate advanced techniques selected and applied effectively | B1–B4; B-E1/B-E2/B-E3/B-E6 | Justified thresholding, connected components, projections, directional morphology and local layout reasoning; ablations show value |
| B-R5 Performance Evaluation | 15%; **3.0** | Thorough suitable metrics/comparisons/experiments across layouts and conditions | B-E1–B-E6 | Per-page/per-layout tables, baseline versus improved results, stress conditions, timing, failure analysis and generalisation limits |
| B-R6 Leadership / Ethics / Stakeholders | 10%; **2.0** | Excellent awareness of document-analysis impact, ethical use, privacy, handling and responsible decisions | X-E2, stakeholder controls below | Attribution/provenance index, handling of uncertainty, plagiarism risks, human review for excluded/missing regions |
| B-R7 Code / Documentation / Report | 10%; **2.0** | Clean modular efficient fully documented code and detailed structured report | Structure/run records; X-E1 | Source/configuration, annotation policy, extraction index, run guide, reproducible evidence and later compliant report |

Task A totals **30**, Task B totals **20**. A planning score under the usual proportional interpretation is `sum(maximum_criterion_marks * rating / 5)`; this is not a prediction or a substitute for the lecturer's grading method. Addressing every row does not itself establish Excellent performance.

## 7. Leadership, ethics and stakeholder impact

This is an **individual** assessment. Demonstrate leadership through documented priorities, responsibility and release decisions; do not invent collaborators, approvals or stakeholder interviews.

| Stakeholder / consequence | Proposed responsible decision | Owner / evidence / residual trade-off |
|---|---|---|
| Pedestrians: identification through missed faces | Prioritise coverage, inspect hard frames and all release footage; require review of unresolved privacy misses before any publication | Student developer records misses and corrective actions; content owner makes actual publication decision. No public upload is part of this project phase. Stronger blur may reduce visual appeal and still does not establish anonymity. |
| Presenter: intentional appearance versus privacy | Document the sample-based presenter-visible default and make presenter blur available where consent is absent | Content owner supplies consent; developer records the policy. Consent is not inferred merely from receiving a file. |
| Creator/viewers: branding, visibility, altered appearance | Preserve aspect ratios and natural colour; avoid distracting opacity; disclose enhancement and residual detector limitations | Developer chooses settings from paired evidence. Watermarks deter copying but cannot guarantee ownership protection. |
| Authors/researcher: extracted text loses context or supports plagiarism | Keep page/box/order provenance; retain punctuation and column continuations; use extracted material with attribution, not as an authorship claim | Researcher reviews context before using prose or analysing style. No OCR/semantic fidelity claim from image crops alone. |
| Document subjects: private data in later documents | Process locally, limit retained derivatives, preserve originals and avoid sending source material to external recognition services | Developer maintains an input/output manifest and retention decision. Current supplied pages are layout fixtures; future real papers may have different sensitivities. |
| Reader/assessor: misleading benchmark results | Separate calibration from evaluation, label artificial variants, report omissions and corrections, and retain failure cases | Student owns reproducibility and honest claims; no fabricated four-location coverage, blind-test claim, consent record or grade assurance. |
| Future maintainer/user: wrong file or silent failure | Clear configuration, exclusions, model preflight and explicit failure reporting | Developer supplies run instructions and logs. Ambiguous cases are flagged rather than silently discarded. |

Each decision entry should state the issue, evidence, alternatives, chosen option, accountable role, residual limitation and review trigger. This creates concrete CLO4 evidence beyond a generic paragraph about “ethical AI”.

## 8. Later report and submission preparation

Do not draft the final report during Phase 1. After results exist, prepare one **2000–2500-word** Word technical report, single-column, single-spaced, 12-point Times New Roman (confirm the brief's font wording if needed). Suggested 2300-word allocation: scope/requirements 150; Task A method 400; Task B method 400; experiments and critical evaluation 750; leadership/ethics 350; limitations/conclusion 250. Confirm how captions/references count under the lecturer's rules; do not assume appendices exempt required analysis.

Use a few high-value figures: pipeline overview, aligned enhancement/blur examples, sample-to-output join, numbered multi-column extraction and a compact comparison table. Explain **why a method succeeds or fails**, alternative explanations, parameter sensitivity, real-world limitations and the next responsible decision. The main evaluation must compare alternatives using actual saved results, not only describe functions. Cite the lecturer assets and method/model sources, and link each reported value to a saved run record. Keep detailed raw tables/annotations/code documentation outside the word-limited narrative as appropriate.

Deadline in the brief is **18 December 2026 at 11:59 p.m.**; verify eLearn's timezone and submission interface before submission. No submission/upload to eLearn is authorised or performed in Phase 1.

## 9. Phase gates and remaining decisions

1. **Environment gate:** choose an approved OpenCV setup and obtain/verify the classifier. A2 is currently blocked; other modules can be developed after Phase 2 is authorised.
2. **Data gate:** retain street-only coverage until the three missing genuine location assets arrive. Determine whether the lecturer has additional night footage. This does not block designing a reusable batch pipeline, but it limits evaluation claims.
3. **Annotation gate:** finalise the eligible-face and paragraph-region policies, manual labels, evaluation split and metrics before tuning.
4. **Component gate:** implement and inspect A1–A5 and B1–B5 separately, using the experiments above; retain the simplest effective option.
5. **Integration gate:** run every available genuine location/all eight pages, fully decode videos, review all crops and reading order, verify original hashes and record unresolved failures.
6. **Evidence/report gate:** freeze a selected configuration, reproduce its results, write the later report and perform a criterion-by-criterion evidence audit. Flag any criterion still lacking evidence rather than assigning it 5/5.

The sample-supported defaults (silent video, looping presenter, direct end-screen cut and spatial continuation crops) are concrete planning choices. They do not require another confirmation merely to document them. No Phase 2 implementation or environment modification has begun.

## 10. Primary technical sources consulted

These support API/method selection, not measured performance on this project. Accessed 7 December 2026; verify availability against the final selected environment.

- [OpenCV 4-to-5 migration guide](https://github.com/opencv/opencv/wiki/OpenCV-4-to-5-migration): cascade API movement into contrib and version compatibility.
- [OpenCV maintainer issue 1259](https://github.com/opencv/opencv-python/issues/1259): confirmation of the missing cascade API in the main 5.x package.
- [OpenCV image thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html): global, adaptive and Otsu thresholding.
- [OpenCV morphological operations](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html): directional kernels, opening/dilation and component grouping.
- [OpenCV VideoWriter reference](https://docs.opencv.org/4.x/dd/d9e/classcv_1_1VideoWriter.html): writer initialisation, codec/fps/frame-size contract and frame writing.
- Primary assessment authority: the local seven-page `Digital Image Processing Project.pdf`, especially pp. 1–3 (requirements) and pp. 4–7 (rubrics).
