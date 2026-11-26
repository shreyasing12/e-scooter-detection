
import argparse
import json
import math
import random
from pathlib import Path

import torch
import torchvision

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights
)
from torchvision.models.detection.faster_rcnn import (
    FastRCNNPredictor
)
from tqdm import tqdm

from evaluation.evaluate import (
    load_ground_truth,
    evaluate_predictions
)


# =========================================
# 1. Dataset loader
# =========================================

class ScooterDataset(Dataset):

    def __init__(self, dataset_path, split):

        self.root = Path(dataset_path)
        self.image_dir = self.root / split / "images"
        self.label_dir = self.root / split / "labels"

        self.images = sorted(
            p for p in self.image_dir.iterdir()
            if p.suffix.lower() in {
                ".jpg", ".jpeg", ".png"
            }
        )

        if not self.images:
            raise ValueError(
                f"No images found in {self.image_dir}"
            )

        print(f"{split}: {len(self.images)} images")

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]

        label_path = (
            self.label_dir / f"{image_path.stem}.txt"
        )

        with Image.open(image_path) as image:
            image = to_tensor(image.convert("RGB"))

        target = load_ground_truth(
            image_path,
            label_path
        )

        # Faster R-CNN reserves class 0 for background.
        # Dataset classes 0 and 1 become 1 and 2.

        target["labels"] = target["labels"] + 1

        return image, target


def collate_fn(batch):

    return tuple(zip(*batch))


# =========================================
# 2. Model initialization
# =========================================

def build_model(pretrained=True):

    weights = (
        FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        if pretrained else None
    )

    model = fasterrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=None,
        min_size=640,
        max_size=640,
        box_score_thresh=0.001,
        box_detections_per_img=100
    )

    in_features = (
        model.roi_heads.box_predictor
        .cls_score.in_features
    )

    model.roi_heads.box_predictor = (
        FastRCNNPredictor(
            in_features,
            num_classes=3
        )
    )

    return model


# =========================================
# 3. Training function
# =========================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    epoch
):

    model.train()

    total_loss = 0.0

    progress = tqdm(
        loader,
        desc=f"Training epoch {epoch}"
    )

    for images, targets in progress:

        images = [
            image.to(device)
            for image in images
        ]

        targets = [
            {
                key: value.to(device)
                for key, value in target.items()
            }
            for target in targets
        ]

        loss_dict = model(images, targets)

        losses = sum(loss_dict.values())

        if not math.isfinite(losses.item()):
            raise RuntimeError(
                f"Invalid loss: {losses.item()}"
            )

        optimizer.zero_grad()

        losses.backward()

        optimizer.step()

        total_loss += losses.item()

        progress.set_postfix(
            loss=f"{losses.item():.4f}"
        )

    return total_loss / len(loader)


# =========================================
# 4. Shared evaluation
# =========================================

@torch.inference_mode()
def evaluate_model(
    model,
    loader,
    device,
    output_path=None
):

    model.eval()

    predictions = []
    targets = []

    for images, ground_truth in tqdm(
        loader,
        desc="Evaluating"
    ):

        images = [
            image.to(device)
            for image in images
        ]

        outputs = model(images)

        for prediction, target in zip(
            outputs,
            ground_truth
        ):

            predictions.append({
                "boxes": prediction["boxes"].cpu(),
                "scores": prediction["scores"].cpu(),

                # Convert classes back to 0 and 1.
                "labels": prediction["labels"].cpu() - 1
            })

            targets.append({
                "boxes": target["boxes"].cpu(),
                "labels": target["labels"].cpu() - 1
            })

    return evaluate_predictions(
        predictions,
        targets,
        output_path
    )


# =========================================
# 5. Complete training pipeline
# =========================================

def run_training(
    dataset_path,
    output_dir,
    epochs,
    batch_size,
    learning_rate
):

    random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"Device: {device}")
    print("Model: Faster R-CNN ResNet50 FPN")
    print("Classes: background, upright, fallen")

    train_dataset = ScooterDataset(
        dataset_path,
        "train"
    )

    valid_dataset = ScooterDataset(
        dataset_path,
        "valid"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2
    )

    model = build_model()
    model.to(device)

    params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.SGD(
        params,
        lr=learning_rate,
        momentum=0.9,
        weight_decay=0.0005
    )

    scheduler = (
        torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=3,
            gamma=0.1
        )
    )

    best_map = -1
    history = []

    for epoch in range(1, epochs + 1):

        print("\n" + "=" * 50)
        print(f"EPOCH {epoch}/{epochs}")
        print("=" * 50)

        current_lr = optimizer.param_groups[0]["lr"]

        avg_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch
        )

        print(f"Average training loss: {avg_loss:.4f}")

        metrics = evaluate_model(
            model,
            valid_loader,
            device
        )

        history.append({
            "epoch": epoch,
            "training_loss": avg_loss,
            "learning_rate": current_lr,
            **metrics
        })

        scheduler.step()

        torch.save(
            model.state_dict(),
            output_dir / "last.pth"
        )

        if metrics["map_50_95"] > best_map:

            best_map = metrics["map_50_95"]

            torch.save(
                model.state_dict(),
                output_dir / "best.pth"
            )

            with open(
                output_dir / "best_valid_metrics.json",
                "w"
            ) as file:
                json.dump(metrics, file, indent=4)

            print("New best model saved!")

        with open(
            output_dir / "training_history.json",
            "w"
        ) as file:

            json.dump(
                history,
                file,
                indent=4
            )

    print("\nTRAINING COMPLETE")
    print(f"Best validation mAP: {best_map:.4f}")

    # Evaluate the best checkpoint, not the last epoch.

    model.load_state_dict(
        torch.load(
            output_dir / "best.pth",
            map_location=device,
            weights_only=True
        )
    )

    evaluate_model(
        model,
        valid_loader,
        device,
        output_dir / "faster_rcnn_valid.json"
    )


# =========================================
# 6. Command-line arguments
# =========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.005
    )

    args = parser.parse_args()

    run_training(
        args.dataset,
        args.output,
        args.epochs,
        args.batch_size,
        args.lr
    )
