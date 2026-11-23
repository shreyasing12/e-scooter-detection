from pathlib import Path
from collections import defaultdict
from PIL import Image
import hashlib
import math
import re
import sys

ROOT = Path(__file__).resolve().parents[1] / "data" / "splits"
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png"}
LOCATION_PATTERN = re.compile(r"^(loc\d+)_")
CLASS_IDS = {0, 1}

errors = []
warnings = []
hashes = defaultdict(list)
locations = defaultdict(set)
total_images = 0
total_boxes = 0

for split in SPLITS:
    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split

    if not image_dir.is_dir():
        errors.append(f"Missing image directory: {image_dir}")
        continue

    if not label_dir.is_dir():
        errors.append(f"Missing label directory: {label_dir}")
        continue

    images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    labels = list(label_dir.glob("*.txt"))
    label_map = {p.stem: p for p in labels}
    image_stems = defaultdict(list)
    split_boxes = 0

    for image in images:
        image_stems[image.stem].append(image)

        match = LOCATION_PATTERN.match(image.name)
        if match:
            locations[match.group(1)].add(split)
        else:
            errors.append(f"Missing location ID: {image}")

        try:
            with Image.open(image) as picture:
                picture.verify()
        except Exception as exc:
            errors.append(f"Corrupted or unreadable image: {image}: {exc}")
            continue

        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        hashes[digest].append((split, image.name))

        label = label_map.get(image.stem)
        if label is None:
            errors.append(
                f"{image}: missing label file"
            )
            continue

        for number, line in enumerate(
            label.read_text().splitlines(), start=1
        ):
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                errors.append(f"{label}:{number}: expected 5 values")
                continue

            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                errors.append(f"{label}:{number}: invalid values")
                continue

            if class_id not in CLASS_IDS:
                errors.append(f"{label}:{number}: invalid class ID")

            if not all(math.isfinite(v) for v in (x, y, w, h)):
                errors.append(f"{label}:{number}: nonfinite coordinate")
                continue

            if not (
                0 <= x <= 1 and 0 <= y <= 1
                and 0 < w <= 1 and 0 < h <= 1
                and x - w / 2 >= -1e-6
                and x + w / 2 <= 1 + 1e-6
                and y - h / 2 >= -1e-6
                and y + h / 2 <= 1 + 1e-6
            ):
                errors.append(f"{label}:{number}: invalid box")

            split_boxes += 1

    for stem, paths in image_stems.items():
        if len(paths) > 1:
            errors.append(
                f"{split}: duplicate image basename {stem}: {paths}"
            )

    for label in labels:
        if label.stem not in image_stems:
            errors.append(f"{split}: orphan label {label.name}")

    total_images += len(images)
    total_boxes += split_boxes
    print(f"{split}: {len(images)} images, {split_boxes} boxes")

for digest, occurrences in hashes.items():
    if len(occurrences) > 1:
        split_names = {item[0] for item in occurrences}
        message = f"Duplicate image content: {occurrences}"

        if len(split_names) > 1:
            errors.append(message + " (cross-split leakage)")
        else:
            warnings.append(message)

for location, split_names in locations.items():
    if len(split_names) > 1:
        errors.append(
            f"Location leakage: {location} in {sorted(split_names)}"
        )

print(f"\nTotal images: {total_images}")
print(f"Total boxes: {total_boxes}")
print(f"Errors: {len(errors)}")
print(f"Warnings: {len(warnings)}")

for message in errors:
    print("ERROR:", message)

for message in warnings:
    print("WARNING:", message)

if total_images == 0:
    print("Dataset is empty. Waiting for photos and labels.")
    errors.append("No images available for validation.")
elif errors:
    print("Dataset validation failed.")
else:
    print("Automated dataset checks passed.")

if errors:
    sys.exit(1)
