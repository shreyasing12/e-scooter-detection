
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation.evaluate import (
    load_ground_truth,
    evaluate_predictions
)

from baselines.faster_rcnn import (
    ScooterDataset,
    build_model,
    collate_fn,
    evaluate_model
)


def evaluate_yolo(
    weights,
    dataset,
    split,
    output,
    imgsz,
    device
):

    model = YOLO(str(weights))

    expected_classes = {
        0: "scooter_upright",
        1: "scooter_fallen"
    }

    if model.names != expected_classes:
        raise ValueError(
            f"Unexpected model classes: {model.names}"
        )

    image_dir = dataset / split / "images"
    label_dir = dataset / split / "labels"

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    )

    if not images:
        raise ValueError("No evaluation images found")

    predictions = []
    targets = []

    print(f"Model: {weights}")
    print(f"Split: {split}")
    print(f"Images: {len(images)}")
    print(f"Image size: {imgsz}")

    for image_path in tqdm(
        images,
        desc="Evaluating YOLO"
    ):

        result = model.predict(
            source=str(image_path),
            imgsz=imgsz,
            conf=0.001,
            iou=0.7,
            max_det=100,
            rect=False,
            half=False,
            device=str(device),
            verbose=False
        )[0]

        predictions.append({
            "boxes": result.boxes.xyxy.cpu(),
            "scores": result.boxes.conf.cpu(),
            "labels": result.boxes.cls.cpu().long()
        })

        label_path = (
            label_dir / f"{image_path.stem}.txt"
        )

        targets.append(
            load_ground_truth(
                image_path,
                label_path
            )
        )

    return evaluate_predictions(
        predictions,
        targets,
        output
    )


def evaluate_faster_rcnn(
    weights,
    dataset,
    split,
    output,
    device
):

    # Recreate the same architecture used in training.
    model = build_model()

    state_dict = torch.load(
        weights,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    evaluation_dataset = ScooterDataset(
        dataset,
        split
    )

    loader = DataLoader(
        evaluation_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2
    )

    return evaluate_model(
        model,
        loader,
        device,
        output
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["yolo", "faster_rcnn"],
        required=True
    )

    parser.add_argument(
        "--weights",
        required=True
    )

    parser.add_argument(
        "--dataset",
        required=True
    )

    parser.add_argument(
        "--split",
        choices=["valid", "test"],
        default="valid"
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda:0" if torch.cuda.is_available()
        else "cpu"
    )

    dataset = Path(args.dataset)
    weights = Path(args.weights)

    if not dataset.is_dir():
        raise FileNotFoundError(dataset)

    if not weights.is_file():
        raise FileNotFoundError(weights)

    print(f"Device: {device}")

    if args.model == "yolo":

        evaluate_yolo(
            weights,
            dataset,
            args.split,
            args.output,
            args.imgsz,
            device
        )

    elif args.model == "faster_rcnn":

        evaluate_faster_rcnn(
            weights,
            dataset,
            args.split,
            args.output,
            device
        )
