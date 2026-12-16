# Historical codec release notes

These are the original pre-frame-303 release notes. The student number has been removed. Current execution instructions are in the [repository README](../../README.md).

# MAI5033 – Digital Image Processing for Computer Vision

## Final Project: Video Processing and Document Paragraph Extraction

**Student:** Oon Jing Xuan  
**Programme:** Master in Artificial Intelligence  
**Institution:** Sunway University  
**Module:** MAI5033 – Digital Image Processing for Computer Vision

## 1. Project Overview

This project implements two digital image processing applications using Python, OpenCV and NumPy.

Task A focuses on automated video processing, including illumination classification, brightness enhancement, facial privacy protection, presenter integration, watermark placement and end-screen integration.

Task B focuses on automated paragraph detection, extraction and reading-order reconstruction from document images containing different column layouts, photographs and tables.

Both tasks incorporate algorithm comparisons, quantitative performance evaluation, computational efficiency considerations and reproducibility verification.

## 2. Project Structure

| Directory / File | Description |
|---|---|
| `Task_A/` | Original video and watermark assets supplied for Task A |
| `Task_B/` | Original document images and lecturer-provided reference crops |
| `models/` | YuNet face detection model and associated licence |
| `src/task_a/a1.py` | Day/night classification and brightness enhancement |
| `src/task_a/a1_config.json` | Illumination classification and enhancement parameters |
| `src/task_a/a2.py` | Face detection and privacy-preserving Gaussian blurring |
| `src/task_a/a3.py` | Presenter video overlay |
| `src/task_a/a4.py` | Transparent watermark integration |
| `src/task_a/a5.py` | End-screen integration and final video encoding |
| `src/task_b/b1_extraction.py` | Paragraph detection, extraction and sorting |
| `src/task_b/b2_evaluation.py` | Quantitative paragraph extraction evaluation |
| `outputs/` | Generated videos and paragraph images |
| `evaluation/` | Performance metrics, reference annotations and verification evidence |
| `main.py` | Unified pipeline execution and environment compatibility checks |
| `README.md` | Project documentation and execution instructions |

## 3. Software Requirements

The implementation was developed and tested using the following environment:

| Component | Tested Environment |
|---|---|
| Operating system | macOS, Apple Silicon |
| Python | 3.14.6 |
| OpenCV | 5.0.0 |
| NumPy | 2.5.3 |
| Matplotlib | 3.11.2 |
| Video backend | FFmpeg through OpenCV |
| Development environment | Visual Studio Code and Anaconda |

The project uses Python Standard Library, OpenCV, NumPy and Matplotlib. No additional deep learning framework is required.

The supplied YuNet ONNX model is used through OpenCV's FaceDetectorYN interface.

### Video Codec Requirements

The OpenCV installation must support:

- FFV1 for lossless intermediate video encoding.
- H.264 (`avc1`) for final MP4 video encoding.
- Decoding of the original supplied video files.

The pipeline automatically checks codec compatibility, verifies lossless encoding, checks available storage and initialises the YuNet model before processing.

At least 3 GB of available disk space is required by the compatibility check. Additional storage is recommended.

## 4. Execution Instructions

### 4.1 Prepare the Project

Open the project root directory using Visual Studio Code or a terminal.

Ensure that the supplied input files, model, configuration file and reference annotations are present in their respective directories.

Activate a compatible Python environment containing the required dependencies.

### 4.2 Execute the Complete Pipeline

From the project root directory, execute:

`python main.py`

For the original development environment on macOS, the following command was used:

`/opt/anaconda3/bin/python main.py`

The main script performs compatibility verification before sequentially executing all seven processing and evaluation stages.

### 4.3 Execute Individual Stages

The stages may also be executed individually in the following order:

| Stage | Command |
|---|---|
| A1 | `python src/task_a/a1.py` |
| A2 | `python src/task_a/a2.py` |
| A3 | `python src/task_a/a3.py` |
| A4 | `python src/task_a/a4.py` |
| A5 | `python src/task_a/a5.py` |
| B1 | `python src/task_b/b1_extraction.py` |
| B2 | `python src/task_b/b2_evaluation.py` |

Task A stages must be executed sequentially because each subsequent stage uses the previous stage's output. Task B may be executed independently of Task A, provided B1 is executed before B2.

### 4.4 Re-execution and Output Protection

The implementation intentionally prevents existing generated results from being overwritten.

If completed outputs are already present, prepare a fresh working copy containing the following:

- `Task_A/`
- `Task_B/`
- `models/`
- `src/`
- `main.py`
- `evaluation/task_b/extraction/ground_truth.json`

Run the pipeline from this fresh working copy.

Preserve the original generated outputs and experimental evidence separately. The reference annotation file is required for all-page quantitative evaluation.

## 5. Task A – Video Processing

### A1: Day/Night Detection and Brightness Enhancement

The illumination classification method combines grayscale mean intensity, median intensity, histogram-derived percentiles, dark-pixel proportion and robust temporal aggregation.

Gamma correction is used for brightness enhancement when the video is classified as nighttime.

The supplied street video is classified as daytime and is preserved through a byte-identical pass-through operation to avoid unnecessary enhancement and compression.

### A2: Face Detection and Privacy Protection

The YuNet face detector identifies facial regions using a confidence threshold of 0.45 and a non-maximum suppression threshold of 0.30.

A feathered rectangular Gaussian blur is applied to the detected regions. Reduced-resolution Gaussian filtering improves computational efficiency while maintaining effective facial detail suppression.

Additional review-assisted corrections address selected missed regions in the supplied video. These corrections are restricted to the verified source video fingerprint.

### A3: Presenter Overlay

The presenter video is resized proportionally and placed in the upper-left corner of the street video.

The presenter maintains its original aspect ratio and loops when necessary to match the background video duration.

### A4: Watermark Integration

Two transparent watermarks are integrated using alpha blending.

Transparent padding is removed before resizing. Premultiplied-alpha processing reduces unwanted edge artefacts and preserves transparency.

### A5: End-Screen Integration

The processed street video is concatenated with the supplied end-screen video using a direct transition.

The final output maintains a resolution of 1280 × 720 pixels and a frame rate of 30 FPS.

### Video Encoding Strategy

To minimise cumulative compression artefacts and colour distortion, FFV1 lossless encoding is used for intermediate stages A2–A4.

The final video is encoded using H.264 for compact storage and playback compatibility.

For the supplied daytime video, this reduces the number of lossy re-encoding operations from four to one.

## 6. Task B – Paragraph Extraction

The document processing pipeline consists of grayscale conversion, Otsu thresholding, photograph exclusion, morphological table detection, column segmentation, horizontal projection analysis and paragraph extraction.

Paragraph regions are sorted according to column-first reading order, followed by their vertical positions.

The detected regions are extracted directly from the original colour document images to preserve their pixel content.

The implementation supports the supplied single-column, double-column and triple-column document layouts.

## 7. Generated Outputs

### Task A

| Output | File Path |
|---|---|
| A1 | `outputs/task_a/a1/street_a1.mp4` |
| A2 | `outputs/task_a/a2/consolidated/street_a2_consolidated.avi` |
| A3 | `outputs/task_a/a3/street_a3.avi` |
| A4 | `outputs/task_a/a4/street_a4.avi` |
| Final video | `outputs/task_a/a5/task_a_final.mp4` |

The FFV1 intermediate videos are intended for lossless processing and may not be supported by every standard video player. The final H.264 MP4 is intended for normal playback.

### Task B

Extracted paragraphs are stored in:

`outputs/task_b/extraction/`

Each document has a separate output directory containing sequentially numbered paragraph images.

The paragraph coordinates, ordering information, detection visualisations and performance evaluation results are stored in:

`evaluation/task_b/extraction/`

The unified pipeline execution summary is stored in:

`evaluation/pipeline_summary.json`

## 8. Performance Summary

### Task A

| Metric | Result |
|---|---:|
| Street video frames | 1,034 |
| Automatic face regions detected | 4,072 |
| Additional review-assisted regions | 8 |
| Presenter dimensions | 256 × 144 |
| Final video frames | 1,633 |
| Final video duration | 54.43 seconds |
| Final video resolution | 1280 × 720 |
| Frame rate | 30 FPS |

### Video Quality Evaluation

| Metric | Original Implementation | Improved Implementation |
|---|---:|---:|
| Background MAE | 10.5937 | 2.6035 |
| Background PSNR | 26.8373 dB | 38.2139 dB |
| Final video size | 33.86 MB | 11.24 MB |
| Lossy encoding operations | 4 | 1 |

The improved implementation achieved a 75.42% reduction in mean absolute pixel error across 35 selected background regions.

All tested background regions remained pixel-identical across intermediate stages A2–A4.

### Task B

| Metric | Result |
|---|---:|
| Documents processed | 8 |
| Paragraphs extracted | 54 |
| Pixel-exact paragraph crops | 54/54 |
| Photographs excluded | 2 |
| Tables excluded | 2 |
| Precision | 100% |
| Recall | 100% |
| F1-score | 100% |
| Mean intersection over union | 94.53% |
| Correctly ordered document pages | 8/8 |

Detection metrics were calculated using an IoU threshold of 0.50. The reference dataset comprises 47 AI-assisted paragraph annotations and seven lecturer-provided paragraph references.

For the lecturer-provided references alone, the implementation achieved an F1-score of 100% and mean IoU of 79.96%.

### Computational Performance

| Stage | Execution Time |
|---|---:|
| A1 | 1.3440 s |
| A2 | 63.0007 s |
| A3 | 37.8658 s |
| A4 | 36.9802 s |
| A5 | 11.4093 s |
| B1 | 0.8972 s |
| B2 | 0.9229 s |
| **Total** | **152.4205 s** |

The reported execution time includes subprocess startup, processing, video encoding, output verification and evidence generation, excluding the preliminary compatibility check.

The results represent measurements from the tested development environment. Execution time may vary on different hardware.

## 9. Reproducibility

The final implementation was executed successfully through the unified main script, completing all seven stages.

The final-release video was compared against the improved quality-test video. All 1,633 decoded frames were pixel-identical, with a mean absolute difference of 0.0.

The Task B extraction and evaluation results were also reproduced successfully.

Equivalent functionality is expected in compatible environments. However, differences in OpenCV builds, hardware and video encoding backends may affect processing times and numerical reproducibility.

## 10. Ethical Considerations and Limitations

The implementation incorporates facial blurring to reduce the exposure of identifiable facial details. However, face detection and blurring do not guarantee complete anonymity.

Human privacy review is required before wider distribution of the processed video. The original footage and intermediate results should be handled responsibly, with appropriate attention to consent and authorised use.

The illumination classification method relies on brightness-based indicators rather than semantic scene understanding. Brightness enhancement was evaluated using synthetic low-light conditions rather than genuine nighttime footage.

The lossless intermediate encoding strategy improves visual fidelity but increases processing time and storage requirements.

Video audio is not preserved by the current implementation.

The document processing approach was evaluated using the eight supplied document images. Performance on unseen documents, irregular layouts, skewed scans, borderless tables or degraded images has not been established.

AI-assisted reference annotations require human verification. The reported evaluation results should not be interpreted as evidence of universal paragraph detection accuracy.

## 11. Conclusion

The project demonstrates an integrated approach to video enhancement, facial privacy protection, image compositing and document paragraph extraction.

The final implementation balances algorithm effectiveness, visual quality, computational efficiency, ethical considerations and reproducibility through systematic experimentation and verification.

All seven pipeline stages were executed successfully in the tested development environment.