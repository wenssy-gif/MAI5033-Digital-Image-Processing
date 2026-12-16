
"""
MAI5033 - Task B: Paragraph Extraction and Sorting

Automatically detect columns, exclude photographs and tables,
extract paragraph regions and preserve correct reading order.
"""

from pathlib import Path
import csv
import json
import time

import cv2
import numpy as np


# ============================================================
# 1. Project configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "Task_B:" / "Converted Paper (8)"

OUTPUT = ROOT / "outputs/task_b/extraction"
EVAL = ROOT / "evaluation/task_b/extraction"

MIN_GUTTER = 35
PARAGRAPH_GAP_FACTOR = 1.25
CROP_PADDING = 8


# ============================================================
# 2. Utility functions
# ============================================================

def find_runs(condition):

    changes = np.flatnonzero(
        np.diff(np.r_[False, condition, False])
    )

    return [
        (int(start), int(end))
        for start, end in zip(
            changes[::2], changes[1::2]
        )
    ]


# ============================================================
# 3. Image preprocessing
# ============================================================

def preprocess(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return binary


# ============================================================
# 4. Photograph exclusion
# ============================================================

def remove_photographs(image, binary):

    blurred = cv2.GaussianBlur(
        image, (11, 11), 0
    )

    hsv = cv2.cvtColor(
        blurred, cv2.COLOR_BGR2HSV
    )

    saturation = hsv[:, :, 1]

    mask = (
        (saturation > 35).astype(np.uint8) * 255
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (25, 25)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    count, _, stats, _ = (
        cv2.connectedComponentsWithStats(mask)
    )

    photographs = []

    height, width = binary.shape

    for i in range(1, count):

        x, y, w, h, area = map(int, stats[i])

        if w > 100 and h > 70 and area > 2500:

            photographs.append((x, y, w, h))

            x1 = max(0, x - 30)
            y1 = max(0, y - 12)

            x2 = min(width, x + w + 30)
            y2 = min(height, y + h + 12)

            binary[y1:y2, x1:x2] = 0

    return binary, photographs


# ============================================================
# 5. Table exclusion
# ============================================================

def remove_tables(binary):

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (80, 1)
    )

    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel
    )

    count, _, stats, _ = (
        cv2.connectedComponentsWithStats(horizontal)
    )

    lines = []

    for i in range(1, count):

        x, y, w, h, area = map(int, stats[i])

        if w > 100:
            lines.append((x, y, w, h))

    lines.sort(key=lambda line: line[1])

    groups = []

    for line in lines:

        x, y, w, h = line

        if groups:

            px, py, pw, ph = groups[-1][-1]

            if (
                abs(x - px) < 20
                and abs(w - pw) < 30
                and y - py < 100
            ):

                groups[-1].append(line)
                continue

        groups.append([line])

    tables = []

    height, width = binary.shape

    for group in groups:

        if len(group) < 3:
            continue

        x1 = min(line[0] for line in group)
        y1 = min(line[1] for line in group)

        x2 = max(
            line[0] + line[2] for line in group
        )

        y2 = max(
            line[1] + line[3] for line in group
        )

        tables.append((
            x1,
            y1,
            x2 - x1,
            y2 - y1
        ))

        binary[
            max(0, y1 - 3):min(height, y2 + 3),
            max(0, x1 - 3):min(width, x2 + 3)
        ] = 0

    return binary, tables


# ============================================================
# 6. Automatic column detection
# ============================================================

def detect_columns(binary):

    projection = np.count_nonzero(
        binary, axis=0
    )

    occupied = np.flatnonzero(
        projection > 5
    )

    if len(occupied) == 0:
        return []

    left = int(occupied[0])
    right = int(occupied[-1]) + 1

    gaps = find_runs(
        projection[left:right] <= 5
    )

    separators = []

    for start, end in gaps:

        if end - start >= MIN_GUTTER:

            if start > 0 and end < right - left:

                midpoint = (
                    left + (start + end) // 2
                )

                separators.append(midpoint)

    boundaries = [
        left, *separators, right
    ]

    columns = [
        (boundaries[i], boundaries[i + 1])
        for i in range(len(boundaries) - 1)
    ]

    return columns


# ============================================================
# 7. Paragraph detection
# ============================================================

def detect_paragraphs(binary, columns):

    paragraphs = []

    for column_number, (left, right) in enumerate(
        columns, start=1
    ):

        region = binary[:, left:right]

        projection = np.count_nonzero(
            region, axis=1
        )

        line_runs = find_runs(
            projection > 2
        )

        if not line_runs:
            continue

        # Merge small gaps within text lines.
        merged = []

        for start, end in line_runs:

            if merged and start - merged[-1][1] <= 3:

                merged[-1] = (
                    merged[-1][0], end
                )

            else:
                merged.append((start, end))

        line_heights = [
            end - start
            for start, end in merged
        ]

        median_height = float(
            np.median(line_heights)
        )

        paragraph_gap = max(
            12,
            round(
                PARAGRAPH_GAP_FACTOR
                * median_height
            )
        )

        # Group text lines into paragraphs.
        groups = []

        for start, end in merged:

            if (
                groups
                and start - groups[-1][1]
                <= paragraph_gap
            ):

                groups[-1] = (
                    groups[-1][0], end
                )

            else:
                groups.append((start, end))

        # Calculate tight foreground bounding boxes.
        for start, end in groups:

            paragraph_region = region[start:end, :]

            ys, xs = np.nonzero(paragraph_region)

            if len(xs) == 0:
                continue

            x1 = left + int(xs.min())
            y1 = start + int(ys.min())

            x2 = left + int(xs.max()) + 1
            y2 = start + int(ys.max()) + 1

            paragraphs.append({
                "column": column_number,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            })

    # Correct reading order:
    # left to right by column,
    # top to bottom within each column.
    paragraphs.sort(
        key=lambda p: (
            p["column"],
            p["y1"],
            p["x1"]
        )
    )

    return paragraphs


# ============================================================
# 8. Process an individual document
# ============================================================

def process_page(path):

    start_time = time.perf_counter()

    image = cv2.imread(str(path))

    if image is None:
        raise IOError(f"Cannot read {path}")

    height, width = image.shape[:2]

    binary = preprocess(image)

    cleaned, photographs = remove_photographs(
        image, binary.copy()
    )

    cleaned, tables = remove_tables(cleaned)

    columns = detect_columns(cleaned)

    paragraphs = detect_paragraphs(
        cleaned, columns
    )

    output_folder = OUTPUT / path.stem
    evidence_folder = EVAL / path.stem

    output_folder.mkdir(
        parents=True, exist_ok=True
    )

    evidence_folder.mkdir(
        parents=True, exist_ok=True
    )

    visualisation = image.copy()

    records = []

    # Draw column separators.
    for left, right in columns[:-1]:

        cv2.line(
            visualisation,
            (right, 0),
            (right, height - 1),
            (255, 0, 0),
            3
        )

    # Draw excluded non-text regions.
    for x, y, w, h in photographs:

        cv2.rectangle(
            visualisation,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            3
        )

        cv2.putText(
            visualisation,
            "PHOTO",
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    for x, y, w, h in tables:

        cv2.rectangle(
            visualisation,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            3
        )

        cv2.putText(
            visualisation,
            "TABLE",
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # Extract paragraphs from the original image.
    for number, p in enumerate(
        paragraphs, start=1
    ):

        x1 = max(0, p["x1"] - CROP_PADDING)
        y1 = max(0, p["y1"] - CROP_PADDING)

        x2 = min(
            width, p["x2"] + CROP_PADDING
        )

        y2 = min(
            height, p["y2"] + CROP_PADDING
        )

        crop = image[y1:y2, x1:x2]

        filename = f"paragraph_{number:02d}.png"

        destination = output_folder / filename

        if not cv2.imwrite(str(destination), crop):
            raise IOError(f"Cannot save {destination}")

        cv2.rectangle(
            visualisation,
            (x1, y1),
            (x2 - 1, y2 - 1),
            (0, 180, 0),
            3
        )

        cv2.putText(
            visualisation,
            f"P{number}",
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 180, 0),
            2
        )

        records.append({
            "page": path.name,
            "paragraph": number,
            "column": p["column"],
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "filename": filename
        })

    # Save intermediate evaluation evidence.
    evidence = {
        "01_binary.png": binary,
        "02_cleaned.png": cleaned,
        "03_detected_paragraphs.png": visualisation
    }

    for filename, result in evidence.items():

        destination = evidence_folder / filename

        if not cv2.imwrite(str(destination), result):
            raise IOError(f"Cannot save {destination}")

    elapsed = time.perf_counter() - start_time

    summary = {
        "page": path.name,
        "resolution": [width, height],
        "columns": len(columns),
        "paragraphs": len(paragraphs),
        "photographs_excluded": len(photographs),
        "tables_excluded": len(tables),
        "processing_seconds": round(elapsed, 4)
    }

    print(
        f"{path.name}: "
        f"{len(columns)} columns, "
        f"{len(paragraphs)} paragraphs, "
        f"{len(photographs)} photos, "
        f"{len(tables)} tables"
    )

    return records, summary


# ============================================================
# 9. Process all supplied documents
# ============================================================

def main():

    print("TASK B - PARAGRAPH EXTRACTION\n")

    if not INPUT.is_dir():
        raise FileNotFoundError(
            f"Input directory not found: {INPUT}"
        )

    # Protect previous experimental results.
    if OUTPUT.exists():
        raise FileExistsError(
            f"Existing output directory: {OUTPUT}\n"
            "Previous results have been preserved."
        )

    for filename in (
        "paragraph_index.csv",
        "extraction_summary.json"
    ):

        if (EVAL / filename).exists():

            raise FileExistsError(
                f"Existing evidence: {EVAL / filename}"
            )

    paths = sorted(INPUT.glob("*.png"))

    if not paths:
        raise FileNotFoundError(
            "No input document images found."
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    EVAL.mkdir(parents=True, exist_ok=True)

    all_records = []
    page_summaries = []

    start_time = time.perf_counter()

    for path in paths:

        records, summary = process_page(path)

        all_records.extend(records)
        page_summaries.append(summary)

    if not all_records:
        raise RuntimeError(
            "No paragraphs detected."
        )

    elapsed = time.perf_counter() - start_time

    # Save coordinates and reading order.
    csv_path = EVAL / "paragraph_index.csv"

    with csv_path.open("x", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "page",
                "paragraph",
                "column",
                "x1",
                "y1",
                "x2",
                "y2",
                "filename"
            ]
        )

        writer.writeheader()
        writer.writerows(all_records)

    # Save extraction summary.
    summary = {
        "pages_processed": len(page_summaries),

        "total_paragraphs": len(all_records),

        "total_photographs_excluded": sum(
            p["photographs_excluded"]
            for p in page_summaries
        ),

        "total_tables_excluded": sum(
            p["tables_excluded"]
            for p in page_summaries
        ),

        "processing_seconds": round(elapsed, 4),

        "reading_order": (
            "column_first_top_to_bottom"
        ),

        "filename_specific_rules": False,

        "pages": page_summaries
    }

    summary_path = EVAL / "extraction_summary.json"

    with summary_path.open("x") as file:

        json.dump(summary, file, indent=4)

    print("\nTASK B EXTRACTION RESULTS")
    print(json.dumps(summary, indent=4))

    print("\nParagraph extraction completed.")


if __name__ == "__main__":
    main()
