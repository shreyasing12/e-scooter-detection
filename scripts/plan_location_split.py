from pathlib import Path
from collections import defaultdict
import argparse
import random
import re
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "data" / "labeled"
DEST = PROJECT / "data" / "splits"
SPLITS = ("train", "val", "test")
TARGETS = {"train": 0.70, "val": 0.15, "test": 0.15}
EXTENSIONS = {".jpg", ".jpeg", ".png"}
LOCATION = re.compile(r"^(loc\d+)_")

parser = argparse.ArgumentParser()
parser.add_argument("--apply", action="store_true")
args = parser.parse_args()

groups = defaultdict(list)
errors = []
seen_names = set()
seen_stems = set()

for image in sorted(SOURCE.rglob("*")):
    if not image.is_file() or image.suffix.lower() not in EXTENSIONS:
        continue

    match = LOCATION.match(image.name)
    if not match:
        errors.append(f"Missing location ID: {image.name}")
        continue

    if image.name in seen_names or image.stem in seen_stems:
        errors.append(f"Duplicate image name or stem: {image.name}")
        continue

    seen_names.add(image.name)
    seen_stems.add(image.stem)

    label = image.parent.parent / "labels" / (image.stem + ".txt")
    if not label.is_file():
        errors.append(
            f"Missing label file: {image.name}. "
            "Use an empty .txt file for negative images."
        )
        continue

    groups[match.group(1)].append((image, label))

if errors:
    for error in errors:
        print("ERROR:", error)
    sys.exit(1)

if not groups:
    print("No labeled images yet. Split planning is ready.")
    sys.exit(0)

if len(groups) < 3:
    print("ERROR: At least 3 distinct locations are required.")
    sys.exit(1)

locations = sorted(groups, key=lambda loc: (-len(groups[loc]), loc))
random.Random(4391).shuffle(locations)
locations.sort(key=lambda loc: -len(groups[loc]))

total = sum(len(items) for items in groups.values())
targets = {name: total * fraction for name, fraction in TARGETS.items()}
assignment = {name: [] for name in SPLITS}
counts = {name: 0 for name in SPLITS}

for location in locations:
    size = len(groups[location])
    remaining = len(locations) - sum(len(v) for v in assignment.values())
    empty = [name for name in SPLITS if not assignment[name]]

    if empty and remaining == len(empty):
        candidates = empty
    else:
        candidates = SPLITS

    def score(split):
        projected = dict(counts)
        projected[split] += size
        return sum(
            abs(projected[name] - targets[name])
            for name in SPLITS
        )

    best = min(
        candidates,
        key=lambda split: (
            score(split),
            -TARGETS[split],
            SPLITS.index(split)
        )
    )
    assignment[best].append(location)
    counts[best] += size

print(f"Total images: {total}")
for split in SPLITS:
    percentage = 100 * counts[split] / total
    print(
        f"{split}: {counts[split]} images ({percentage:.1f}%), "
        f"locations: {assignment[split]}"
    )

print("\nReview these percentages before finalizing.")
print("Location groups remain separate across splits.")

if not args.apply:
    print("Planning only. No files copied.")
    sys.exit(0)

for split in SPLITS:
    for kind in ("images", "labels"):
        folder = DEST / kind / split
        if folder.exists() and any(folder.iterdir()):
            print(f"ERROR: Destination is not empty: {folder}")
            sys.exit(1)

for split in SPLITS:
    for location in assignment[split]:
        for image, label in groups[location]:
            image_dest = DEST / "images" / split / image.name
            label_dest = DEST / "labels" / split / label.name
            image_dest.parent.mkdir(parents=True, exist_ok=True)
            label_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, image_dest)
            shutil.copy2(label, label_dest)

print("\nDataset copied successfully.")
print("Run scripts/check_dataset.py before training.")
