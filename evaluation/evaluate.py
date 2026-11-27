
from pathlib import Path
import json

import torch
from PIL import Image
from torchmetrics.detection.mean_ap import MeanAveragePrecision


CLASS_NAMES = {
    0: "scooter_upright",
    1: "scooter_fallen"
}


def load_ground_truth(image_path, label_path):
    """Convert YOLO annotations to pixel xyxy boxes."""

    image_path = Path(image_path)
    label_path = Path(label_path)

    with Image.open(image_path) as image:
        image_width, image_height = image.size

    boxes = []
    labels = []

    if label_path.exists():

        with open(label_path, "r") as file:

            for line in file:

                if not line.strip():
                    continue

                class_id, xc, yc, w, h = map(
                    float, line.split()
                )

                x_min = (xc - w / 2) * image_width
                y_min = (yc - h / 2) * image_height

                x_max = (xc + w / 2) * image_width
                y_max = (yc + h / 2) * image_height

                boxes.append([
                    x_min,
                    y_min,
                    x_max,
                    y_max
                ])

                labels.append(int(class_id))

    return {
        "boxes": torch.tensor(
            boxes, dtype=torch.float32
        ).reshape(-1, 4),

        "labels": torch.tensor(
            labels, dtype=torch.int64
        )
    }


def evaluate_predictions(
    predictions,
    targets,
    output_path=None
):
    """Calculate shared object detection metrics."""

    if len(predictions) != len(targets):
        raise ValueError(
            "Prediction and target counts must match."
        )

    if not targets:
        raise ValueError("No evaluation images provided.")

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        class_metrics=True
    )

    metric.update(predictions, targets)

    results = metric.compute()

    summary = {
        "images": len(targets),
        "map_50": results["map_50"].item(),
        "map_50_95": results["map"].item(),
        "map_75": results["map_75"].item()
    }

    print("\n===== EVALUATION RESULTS =====")

    print(f"Images: {summary['images']}")
    print(f"mAP@0.50: {summary['map_50']:.4f}")
    print(f"mAP@0.50:0.95: {summary['map_50_95']:.4f}")
    print(f"mAP@0.75: {summary['map_75']:.4f}")

    for cls, ap in zip(
        results["classes"].reshape(-1),
        results["map_per_class"].reshape(-1)
    ):

        name = CLASS_NAMES.get(
            cls.item(), "unknown"
        )

        value = ap.item()

        summary[f"AP_{name}"] = (
            value if value >= 0 else None
        )

        print(f"AP ({name}): {value:.4f}")

    if output_path:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(output_path, "w") as file:
            json.dump(summary, file, indent=4)

        print(f"\nResults saved to: {output_path}")

    return summary
