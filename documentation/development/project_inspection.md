# MAI5033 final project: Phase 1 inspection

Inspection date: **7 December 2026 (Malaysia)**. Workspace: `development-workspace`.

**Status:** Assessment and input inspection completed. No Task A processing pipeline, Task B segmentation pipeline, or final technical report has been implemented. The companion [implementation plan](implementation_plan.md) contains proposed work, not experimental results.

## 1. Evidence and scope

The entire seven-page `Digital Image Processing Project.pdf` was read as text and visually reviewed, including the two code examples, projection diagram, every rubric column and the criteria continuing onto the following pages. macOS's native PDFKit reader/rendering facilities were used through the system Swift executable for assessment inspection only. No additional packages were installed. The Python inspection scripts explicitly import only the standard library, OpenCV, NumPy and Matplotlib.

The workspace was recursively inventoried before creating new material. All **22 lecturer-provided files** were recorded with byte sizes and SHA-256 hashes in [original_manifest.json](inspection/original_manifest.json). After inspection, all 22 hashes remained unchanged; see [original_integrity_check.json](inspection/original_integrity_check.json). Originals were not moved, renamed, deleted or overwritten.

Evidence labels used below:

- **Measured:** decoded metadata, container headers, image arrays or pixel comparisons.
- **Observed:** visual inspection of the supplied material.
- **Inferred:** an explanation consistent with measurements, not access to the lecturer's source code.
- **Proposed:** a later implementation decision; no performance claim.

## 2. Assessment requirements, page by page

| Brief page | Requirements and material reviewed |
|---|---|
| 1 | Individual final project; module assessment weight 50%; Task A 30 marks. Submit a **2000–2500-word technical report plus source code**, deadline **18 December 2026, 11:59 p.m.** The brief does not state a timezone; use the eLearn deadline as authoritative. CLO3 requires investigation of performance using suitable metrics across contexts; CLO4 requires leadership in managing stakeholder impact. Task A specifies day/night classification and night enhancement, blurring camera-facing faces, talking overlay, both watermark assets and an appended end screen. The scenario mentions four location videos. |
| 2 | `part_a_sample.avi` demonstrates the five Task A assets. Guide states 30 fps. The pictured writer example uses MJPG, 30.0 fps and 1280 × 720; these are example settings, not the sample's actual codec. The face example loads `face_detector.xml` with `CascadeClassifier`, calls `detectMultiScale(frame, 1.3, 5)` and draws rectangles. Task B requires extracting and sorting paragraphs from all eight single-, double- and triple-column images; seven example crops from 008 are supplied. |
| 3 | Projection diagram counts black pixels along rows and columns around “Hello” and “World!”. This demonstrates spatial projection, distinct from an intensity histogram. Allowed libraries: **Python standard library, OpenCV, NumPy, Matplotlib**. Report and code go to eLearn. Report is to be prepared in Microsoft Word, single-column, single-spaced, font size 12; the brief literally says “Times in Romans” (normally interpreted as Times New Roman). Diagrams are allowed. |
| 4–5 | All seven Task A criteria and all five performance bands reviewed. End-screen criterion continues onto page 5 with “resolution consistency”. Functionality alone is insufficient: evaluation, ethical leadership and code/report quality carry a combined 40% of Task A. |
| 6–7 | All seven Task B criteria and all five performance bands reviewed. Evaluation wording continues onto page 7. Detection, clean extraction and perfect reading sequence are separate criteria. Evaluation, stakeholder responsibility and documentation must have their own evidence. |

The brief does **not** mandate Spyder, VS Code, a particular video filename for the final result, audio preservation, OCR, a learned detector, or exact replication of the sample's geometry. It permits deciding the overlay location and enhancement amount. The plan follows the sample where helpful while addressing its visible defects.

## 3. Actual input inventory

**Important path correction:** the actual directories are `Task_A:` and `Task_B:`, including a trailing colon. There are no original directories called `Task_A` or `Task_B` without that colon. `Sample outputs from 008.png` is a **directory**, despite ending in `.png`; image discovery must check `is_file()`.

| Actual relative path | Files present | Count |
|---|---|---:|
| Project root | `Digital Image Processing Project.pdf` | 1 |
| `Task_A:/` | `street.mp4`, `talking.mp4`, `endscreen.mp4`, `part_a_sample.avi`, `watermark1.png`, `watermark2.png` | 6 |
| `Task_B:/Converted Paper (8)/` | `001.png`, `002.png`, `003.png`, `004.png`, `005.png`, `006.png`, `007.png`, `008.png` | 8 |
| `Task_B:/Sample outputs from 008.png/` | `paragraph 1.png`, `paragraph 2.png`, `paragraph 3.png`, `paragraph 4.png`, `paragraph 5.png`, `paragraph 6.png`, `paragraph 7.png` | 7 |

No other original location videos, lecturer XML classifiers, ONNX models, source-code solutions, annotations or final report were found in this workspace. **Only one of the four scenario location videos is available.** Talking, end-screen and sample clips must not be counted as extra locations. There is no genuine night-location input here, so day/night generalisation cannot yet be evaluated across both real classes.

## 4. Environment: actual checks

| Component | Actual version / result |
|---|---|
| Interpreter | `/opt/anaconda3/bin/python` |
| Python | **3.14.6**, Anaconda, arm64 |
| Host reported by Python | macOS 26.5.1, Apple arm64 |
| OpenCV | **5.0.0**, imported from `/opt/anaconda3/lib/python3.14/site-packages/cv2/__init__.py` |
| NumPy | **2.5.3** |
| Matplotlib | **3.11.2** |
| NumPy arithmetic | Passed actual array calculation |
| OpenCV image operation | Passed grayscale → BGR → grayscale equality check; all 17 input PNGs decoded |
| Matplotlib | Agg backend rendered a PNG, then OpenCV reopened it successfully |
| Video decoding | All frames of all four video inputs decoded; zero observed frame-shape errors |
| Video encoding smoke checks | MJPG/AVI and mp4v/MP4 each wrote and reopened all 12 synthetic test frames; temporary videos removed |
| Face cascade API | **Unavailable: `hasattr(cv2, 'CascadeClassifier')` is false** |
| Bundled frontal-face XML | **Unavailable** at the advertised data path |

Detailed records: [environment.json](inspection/environment.json), [OpenCV build information](inspection/opencv_build_information.txt), [smoke plot](inspection/environment_smoke_plot.png). These functional checks establish the tested capabilities, not that every API works. Headless plotting was tested; Spyder's interactive plot windows were not exercised.

An initial plotting attempt emitted font-cache write warnings in this restricted session. Using temporary `MPLCONFIGDIR` and `XDG_CACHE_HOME` directories resolved the inspection run. This did not require a package change. OpenCV was built with its FFMPEG and AVFoundation backends; all four videos selected **FFMPEG**. There is no standalone `ffmpeg` or `ffprobe` executable on the inspected PATH, and none was installed or invoked.

### Haar classifier blocker

No project XML exists. `cv2.data.haarcascades` resolves to `/opt/anaconda3/lib/python3.14/site-packages/cv2/data/`, but `haarcascade_frontalface_default.xml` is absent. A broader filename search under `/opt/anaconda3` found no Haar cascade file. It did find an LBP cascade belonging to another installed package; that package and file were **not used**, and would not fix the missing OpenCV API.

OpenCV's [official 4-to-5 migration guide](https://github.com/opencv/opencv/wiki/OpenCV-4-to-5-migration) and [maintainer response on issue 1259](https://github.com/opencv/opencv-python/issues/1259) explain that Haar/HOG moved to `opencv_contrib` in OpenCV 5. This is consistent with the local failure. The lecturer's example cannot run unchanged in the existing environment. Merely downloading an XML would not restore `CascadeClassifier`.

**Required before A2:** select and verify an OpenCV configuration exposing the cascade API and a valid classifier asset. A separate project environment with a compatible OpenCV build is preferable to disrupting Anaconda base; an OpenCV 5 contrib build is another candidate subject to the course's interpretation of permitted OpenCV components. No environment creation, upgrade, downgrade, download or installation was performed in Phase 1. A pretrained ONNX alternative would introduce a new model asset and is not silently substituted.

## 5. Task A video measurements

Resolution is width × height. Duration below is the video frame count divided by fps, not the timestamp of the last frame.

| File in `Task_A:/` | Resolution | FPS | Reported / decoded frames | Video duration | OpenCV FourCC | Container sample entry / handler |
|---|---:|---:|---:|---:|---|---|
| `street.mp4` | 1280 × 720 | 30.000 | 1034 / 1034 | 34.466667 s | `h264` | `avc1` (H.264/AVC) |
| `talking.mp4` | 1280 × 720 | 30.000 | 465 / 465 | 15.500000 s | `h264` | `avc1` (H.264/AVC) |
| `endscreen.mp4` | 1280 × 720 | 30.000 | 599 / 599 | 19.966667 s | `h264` | `avc1` (H.264/AVC) |
| `part_a_sample.avi` | 1280 × 720 | 30.000 | 1633 / 1633 | 54.433333 s | `FMP4` | AVI `XVID` handler, MPEG-4 Part 2 family |

All opened successfully and decoded sequentially through the stated final frame. MP4 timing tables have a single video sample delta, confirming constant frame timing for these inputs. FourCC values are backend identifiers; the AVI `FMP4` versus `XVID` labels are recorded separately instead of pretending they are identical fields. The sample does not use the MJPG codec shown in the brief's example.

Header inspection found an `mp4a` audio track in **talking** and **endscreen**, no audio track in **street**, and only a video stream in the **AVI sample**. Audio duration fields are 15.530667 s and 19.968000 s respectively; these include container/sample timing and are not substituted for the video durations. Audio was not decoded or listened to. The sample is a video-only reference, supporting a video-only OpenCV submission unless the lecturer later specifies sound.

Metadata and timing evidence: [video_metadata.csv](inspection/video_metadata.csv), [video_metadata.json](inspection/video_metadata.json), [container_metadata.json](inspection/container_metadata.json).

### Representative frames

Eight full-resolution frames per video were saved, spanning the first frame, approximately 10%, 25%, 50%, 75%, 90%, 97% and the last frame. Frame numbers and nominal times are listed in `video_metadata.json`; 11 further sample frames were saved around loop/end boundaries.

- Street contact sheet (`../evaluation/task_a/inspection/street_contact_sheet.jpg`, original evidence location): daylight pedestrian scene, changing face scale and pose, occlusion, glasses, moving foreground people, a poster face and eventual loss of foreground subjects.
- Talking contact sheet (`../evaluation/task_a/inspection/talking_contact_sheet.jpg`, original evidence location): seated presenter indoors, light background, 16:9 source.
- End-screen contact sheet (`../evaluation/task_a/inspection/endscreen_contact_sheet.jpg`, original evidence location): existing animated entrance followed by “Thank you for watching!”, subscription circle and two recommendation boxes.
- Lecturer sample contact sheet (`../evaluation/task_a/inspection/part_a_sample_contact_sheet.jpg`, original evidence location): combined street scene, presenter inset, two corner watermarks, rectangular strong blur regions, then end screen.

The eight sampled street grayscale means span **80.553–137.513 / 255**, although all observed street samples are daylight. The 17.2-second sample is darkened by a large foreground garment/occlusion. A per-frame mean threshold alone can therefore falsely interpret scene composition as night. These are descriptive input measurements, not classifier outputs or an evaluation dataset.

## 6. Lecturer sample: appearance and timing

Coordinates use zero-based `(x, y, width, height)`; bounding-box endpoints elsewhere are exclusive.

| Element | Finding and confidence |
|---|---|
| Main scene | Street fills 1280 × 720. No letterbox visible. Background looks close to the supplied daylight scene; no strong evidence that the sample intentionally applies a daylight brightness change. Exact enhancement parameters cannot be recovered from lossy video. |
| Talking inset | Observed/measured rectangle approximately **(10, 10, 250, 180)**, throughout the street section. This is a 1.389 aspect ratio versus the source's 1.778, so the example visibly compresses the presenter horizontally. The later solution should preserve aspect ratio. |
| Talking synchronisation | Pixel matching supports playback starting at source frame 0 and **looping every 465 frames / 15.5 s**. Sample frames 465 and 930 match talking frame 0; 466 and 931 match frame 1; 816 matches 351; 1033 matches 103. Nearby nearly identical frames sometimes give a ±1–3-frame best match, so these comparisons are evidence of the loop policy, not proof of every exact source index. |
| Watermark 1 | Course-name text at top right. Strongly supported candidate canvas **(1110, 20, 150, 80)**. |
| Watermark 2 | “2026” at lower right. Strongly supported candidate canvas **(1110, 620, 150, 80)**. Its glyphs occupy only a small upper-right area within the mostly transparent PNG. |
| Transparency | Street remains visible around the letters; there is no opaque white rectangle. Alpha compositing with nearly full-opacity black text fits the sample. Fitted global opacity is about **0.970–0.999** across two marks and five frames. Compression and resize differences prevent treating these estimates as exact source settings. |
| Face blur | Strong, hard-edged rectangular patches suppress facial detail. Some visible faces remain unblurred, while a background/post-like region is blurred even in frame 0. These observations show imperfect coverage and false positives; no numeric detector accuracy is asserted. The presenter remains unblurred. The precise blur operator and kernel are unknown. |
| End-screen transition | Last street frame is index **1033**; index **1034**, at **34.466667 s**, matches end-screen frame 0. End-screen frame 598 matches sample frame 1632. A direct cut is followed by the end asset's own animation; no extra crossfade is evident. Talking and both watermarks disappear during this segment. |
| Duration consistency | **1034 + 599 = 1633 frames**, exactly matching sample length. Output resolution and rate stay 1280 × 720 and 30 fps. |

The sample is a visual guide, not ground truth for correct face detections. Its false blur regions, missed visible faces and stretched inset must not become implementation targets.

Measurement records: [reference_alignment.json](inspection/reference_alignment.json), [watermark_alignment.json](inspection/watermark_alignment.json). End-screen comparisons at six corresponding frames have mean absolute channel differences of approximately 1.916–2.142 on the 0–255 scale, consistent with a re-encoded copy. These are reference-alignment diagnostics, not quality scores for a student implementation.

## 7. Watermark image inspection

Both PNGs decode as **666 × 375, uint8, BGRA**. OpenCV channel order is BGR plus alpha; preserve the fourth channel by using `IMREAD_UNCHANGED`.

| Asset | Alpha min–max | Distinct alpha values | Fully transparent pixels | Partially transparent pixels | Fully opaque pixels | Nonzero-alpha bounds `(x1,y1,x2,y2)` |
|---|---:|---:|---:|---:|---:|---|
| `watermark1.png` | 0–255 | 17 | 203,191 (81.36%) | 6,309 | 40,250 | (25, 31, 650, 350) |
| `watermark2.png` | 0–255 | 17 | 244,723 (97.99%) | 698 | 4,329 | (444, 39, 612, 87) |

The intermediate alpha values represent edge transparency. Dropping alpha or applying a single opacity to the whole canvas would produce incorrect rectangles/backgrounds. The two equally sized files have very different visible-content bounds, so sizing by canvas width alone makes the year unusually small. Watermark preview (`../evaluation/task_a/inspection/watermarks.png`, original evidence location).

## 8. Task B: every page inspected

All eight PNGs are **1654 × 2339**, uint8, three-channel images. They are clean, upright, white-background, predominantly black-text **Lorem ipsum layout specimens**, rather than evidence of diverse real journal papers. No visible standalone titles, section headings, captions, running headers, footers or page numbers were found. Tables contain header rows, which are non-paragraph content. No obvious rotation was observed; no skew correction has been applied.

“Block” below means a spatial paragraph region within one column, including a continuation from the previous column. Counts are **manual inspection estimates**, not outputs from a segmentation algorithm; only 008 has lecturer-provided extraction references. Exclude tables and photographs.

| Page | Columns | Visible paragraph blocks | Layout / non-paragraph regions | Main segmentation challenge |
|---|---:|---|---|---|
| 001 | 1 | 6 | Six complete text blocks, broad margins, regular gaps | Distinguish line spacing from paragraph spacing without fragmenting short final lines |
| 002 | 3 | 8: left 2, centre 3, right 3 | Narrow justified columns; continuation at the top of centre/right columns; no figures or tables | Large inter-word gaps can imitate gutters; six semantic paragraphs become eight spatial pieces; final passage continues beyond this image |
| 003 | 2 | 7: left 3, right 4 | Right column begins with continuation of left-bottom paragraph | Complete left column before right; retain the short continuation as its own crop |
| 004 | 2 below a spanning table | 7: left 3, right 4 | Full-width six-column, four-row table at top | Table bridges the central gutter and adds a grid of text; exclude the whole table before inferring body columns |
| 005 | 1 | 4 | Wide colour flower photograph between paragraphs 1 and 2 | Pale photograph blends into page white; image texture must not become text components; preserve paragraphs immediately above/below |
| 006 | 3 | 8: left 2, centre 3, right 3 | Different column width/margins from 002; continuation fragments at column tops | Avoid fixed coordinates copied from 002; preserve short lines and justification spacing; last passage incomplete at page end |
| 007 | 2 | 7: left 3, right 4 | Tree/landscape photograph inside right column between third and fourth right-column blocks | Do not split the entire page into horizontal reading bands merely because one column contains a figure; right-top continuation is short |
| 008 | 2 | **7 references: left 3, right 4** | Three-column, four-row table within the right column, between references 5 and 6 | Reject table text as paragraphs; keep short reference 4; order all left blocks before all right blocks |

The current dataset covers **two single-column, four double-column and two triple-column pages**. It does not test severely skewed scans, handwriting, equations, captions, genuine headings, mixed scripts or heavily degraded paper. Robustness experiments must be labelled as derived perturbations, not new independent documents. Eight-page overview (`../evaluation/task_b/inspection/document_overview.jpg`, original evidence location).

## 9. Seven reference paragraphs from 008

All seven are single-channel grayscale, uint8 PNGs. Template alignment followed by direct pixel comparison found **each is an exact grayscale crop from 008: mean absolute difference 0; every pixel equal at the matching location**. This establishes the intended quality: preserve antialiasing and the original text pixels/spacing, allow white margin, omit the table. It is not a Task B detection result.

| Reference / expected order | Dimensions | Exact source box `(x1,y1,x2,y2)` | Content role |
|---|---:|---|---|
| paragraph 1 | 706 × 839 | (106, 178, 812, 1017) | Left top, begins “Lorem ipsum” |
| paragraph 2 | 706 × 609 | (106, 1014, 812, 1623) | Left middle, begins “Pellentesque sodales” |
| paragraph 3 | 702 × 379 | (110, 1620, 812, 1999) | Left bottom, begins “Proin vel accumsan”; continues into right column |
| paragraph 4 | 701 × 132 | (842, 178, 1543, 310) | Right top, two-line continuation beginning “tincidunt purus” |
| paragraph 5 | 706 × 576 | (842, 299, 1548, 875) | Right column above table, begins “Aliquam volutpat” |
| paragraph 6 | 708 × 457 | (842, 1070, 1550, 1527) | Right column below table, begins “Etiam non semper” |
| paragraph 7 | 706 × 530 | (842, 1517, 1548, 2047) | Right bottom, begins “Suspendisse urna odio” |

Reading order is **left top → left middle → left bottom → right top → right second → right third → right bottom**. Reference 3 and reference 4 belong to one semantic paragraph but are deliberately separate image regions. Do not stitch them into one crop, perform OCR, or reorder by page-wide y-coordinate. Some crop boxes overlap only in blank padding; matching ink/content is more meaningful than requiring identical padding coordinates.

The coordinates above are for reference verification and later evaluation only. They must never be hard-coded into the automatic segmentation algorithm. Evidence: reference crops overview (`../evaluation/task_b/inspection/reference_paragraphs.jpg`, original evidence location), locations on page 008 (`../evaluation/task_b/inspection/008_reference_locations.jpg`, original evidence location).

## 10. Project organisation created

| Directory | Current purpose/status |
|---|---|
| `src/task_a/`, `src/task_b/` | Created, empty; implementation deliberately deferred |
| `outputs/task_a/`, `outputs/task_b/` | Created, empty; no student outputs generated |
| `evaluation/task_a/inspection/` | Full-resolution representative frames, boundary frames and contact sheets |
| `evaluation/task_b/inspection/` | Page/reference overviews and reference-location diagram |
| `documentation/` | This findings document and implementation plan |
| `documentation/inspection/` | Diagnostic scripts, manifests, raw metadata and inspection-only measurements |
| `report/` | Created, empty; final technical report deferred |

The diagnostic scripts are inspection utilities, not implementations of the assessed pipelines. `inspect_inputs.py` reproduces metadata, full decode checks, representative frames, image metadata and integrity verification. `inspect_reference_alignment.py` reproduces reference/timing alignment and container checks. Neither is a paragraph detector or a face-blurring/compositing solution.

## 11. Remaining issues and Phase 2 readiness

| Priority | Issue | Consequence / next step |
|---|---|---|
| Blocking A2 | Cascade API and Haar XML absent | Resolve a compatible permitted OpenCV environment/model asset, then verify loading and an actual detection before claiming A2 readiness |
| Limits evaluation | Three scenario location videos missing; no real night video | Request/obtain lecturer originals when available; continue with a configurable single-input/batch design; never substitute sample/support clips |
| Limits claims | Only one real location and eight clean layout pages | Report scope honestly; use held-out portions and labelled perturbations, without calling them independent locations/papers |
| Design choice supported by sample | Silent output, looping presenter and direct end cut | Use these as documented defaults; audio processing would need a separately agreed scope compatible with permitted tools |
| Privacy interpretation | Sample leaves presenter visible | Blur location faces before overlay; document presenter-consent assumption and provide a blur-presenter option if consent is absent; do not claim consent was obtained |
| Evaluation preparation | No face labels or 001–007 boxes supplied | Create and review manual annotations in Phase 2; 008 reference coordinates are evaluation evidence only |

The inspection is complete, but the project is not yet ready to promise 45–50 marks or full A2 execution. High marks depend on measured outcomes and critical evaluation after implementation. Phase 2 has not started.
