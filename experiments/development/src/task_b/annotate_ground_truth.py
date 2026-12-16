
"""
MAI5033 - Interactive Ground-Truth Annotation

Human-assisted paragraph annotation using original images.
No predicted paragraph coordinates are used.
"""

from pathlib import Path
import json

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "Task_B:" / "Converted Paper (8)"

OUTPUT = (
    ROOT / "evaluation/task_b/extraction"
    / "ground_truth_manual.json"
)


def annotate_page(path):

    image = cv2.imread(str(path))

    if image is None:
        raise IOError(f"Cannot read {path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    height, width = image.shape[:2]

    boxes = []

    fig, ax = plt.subplots(figsize=(10, 12))

    ax.imshow(image)

    ax.set_title(
        f"{path.name}\n"
        "Click top-left and bottom-right corners.\n"
        "Press Enter without clicking to finish the page."
    )

    ax.axis("off")
    plt.tight_layout()
    plt.show(block=False)

    while True:

        points = plt.ginput(
            2,
            timeout=0,
            show_clicks=True
        )

        if len(points) == 0:
            break

        if len(points) != 2:
            print("Select both corners.")
            continue

        (xa, ya), (xb, yb) = points

        x1 = max(0, round(min(xa, xb)))
        y1 = max(0, round(min(ya, yb)))

        x2 = min(width, round(max(xa, xb)))
        y2 = min(height, round(max(ya, yb)))

        if x2 <= x1 or y2 <= y1:
            print("Invalid rectangle.")
            continue

        boxes.append([x1, y1, x2, y2])

        rectangle = Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor="green",
            facecolor="none"
        )

        ax.add_patch(rectangle)

        ax.text(
            x1, max(0, y1 - 10),
            f"P{len(boxes)}",
            color="green",
            fontsize=12,
            fontweight="bold"
        )

        fig.canvas.draw_idle()

        print(
            f"{path.name} - Paragraph {len(boxes)}:",
            boxes[-1]
        )

    plt.close(fig)

    return boxes


def main():

    if OUTPUT.exists():
        raise FileExistsError(
            "Manual annotation file already exists."
        )

    annotations = {}

    # Page 008 uses the lecturer's references.
    for number in range(1, 8):

        path = SOURCE / f"{number:03d}.png"

        while True:

            boxes = annotate_page(path)

            print(f"\n{path.name}: {len(boxes)} annotations")

            confirm = input(
                "Accept annotations? (y/n): "
            ).strip().lower()

            if confirm == "y" and boxes:
                annotations[path.name] = boxes
                break

    result = {
        "annotation_method": (
            "Manual bounding-box annotation using "
            "Matplotlib on original document images, "
            "without predicted paragraph coordinates."
        ),
        "pages": annotations
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("x") as file:
        json.dump(result, file, indent=4)

    print("\nGROUND-TRUTH ANNOTATION COMPLETED")

    print(
        "Total annotations:",
        sum(len(boxes) for boxes in annotations.values())
    )

    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()
