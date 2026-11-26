
from pathlib import Path
import argparse

import torch
from ultralytics import YOLO

from evaluation.evaluate import (
    load_ground_truth,
    evaluate_predictions
)


def run_baseline(
    dataset_path,
    split="valid",
    output_path="runs/eval/pretrained_yolo_valid.json"
):

    dataset_path = Path(dataset_path)

    image_dir = dataset_path / split / "images"
    label_dir = dataset_path / split / "labels"

    model = YOLO("yolo26n.pt")

    # COCO class 1: bicycle
    # COCO class 3: motorcycle
    # Proxy mapping to upright scooters.
    coco_mapping = {
        1: 0,
        3: 0
    }

    predictions = []
    targets = []

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    )

    if not images:
        raise ValueError("No images found.")

    device = (
        0 if torch.cuda.is_available()
        else "cpu"
    )

    print("Model: Pretrained YOLO26n")
    print("Fine-tuning: None")
    print(f"Split: {split}")
    print(f"Device: {device}")
    print(f"Images: {len(images)}")

    for index, image_path in enumerate(images):

        result = model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.001,
            classes=list(coco_mapping),
            device=device,
            max_det=100,
            verbose=False
        )[0]

        boxes = []
        scores = []
        labels = []

        for box in result.boxes:

            coco_class = int(box.cls.item())

            if coco_class in coco_mapping:

                boxes.append(
                    box.xyxy[0].cpu().tolist()
                )

                scores.append(
                    box.conf.item()
                )

                labels.append(
                    coco_mapping[coco_class]
                )

        predictions.append({
            "boxes": torch.tensor(
                boxes, dtype=torch.float32
            ).reshape(-1, 4),

            "scores": torch.tensor(
                scores, dtype=torch.float32
            ),

            "labels": torch.tensor(
                labels, dtype=torch.int64
            )
        })

        label_path = (
            label_dir / f"{image_path.stem}.txt"
        )

        targets.append(
            load_ground_truth(
                image_path, label_path
            )
        )

        if (index + 1) % 20 == 0:
            print(
                f"Processed {index + 1}"
                f"/{len(images)}"
            )

    return evaluate_predictions(
        predictions,
        targets,
        output_path
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True
    )

    parser.add_argument(
        "--split",
        default="valid",
        choices=["train", "valid", "test"]
    )

    parser.add_argument(
        "--output",
        default=None
    )

    args = parser.parse_args()

    output = args.output or (
        f"runs/eval/pretrained_yolo_{args.split}.json"
    )

    run_baseline(
        args.dataset,
        args.split,
        output
    )
