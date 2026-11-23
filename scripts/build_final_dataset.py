from pathlib import Path
from collections import defaultdict
import csv
import math
import random
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/metadata/dataset_approval_manifest.csv"
DEST = ROOT / "data/final_dataset"
SPLITS = ("train", "val", "test")
RATIOS = (0.70, 0.15, 0.15)
SEED = 42

def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path

def check_label(path):
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 fields")
        if parts[0] not in ("0", "1"):
            raise ValueError(f"{path}:{line_number}: invalid class")
        try:
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            raise ValueError(f"{path}:{line_number}: invalid coordinates")
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError(f"{path}:{line_number}: nonfinite coordinates")
        if not (0 <= x <= 1 and 0 <= y <= 1 and
                0 < w <= 1 and 0 < h <= 1 and
                x - w/2 >= -1e-6 and x + w/2 <= 1+1e-6 and
                y - h/2 >= -1e-6 and y + h/2 <= 1+1e-6):
            raise ValueError(f"{path}:{line_number}: box outside image")

def main():
    if not MANIFEST.is_file():
        raise SystemExit("Approval manifest missing.")

    with MANIFEST.open(newline="") as f:
        rows = list(csv.DictReader(f))

    approved = [
        row for row in rows
        if row.get("approved_for_training", "").strip().lower() == "yes"
    ]

    if not approved:
        print("No approved images yet.")
        print("Dataset builder is ready; no files were changed.")
        return

    required = ("curation_status", "annotation_status", "license_status")
    for row in approved:
        if row.get("curation_status", "").strip().lower() != "accepted":
            raise ValueError("Approved image has not passed curation.")
        if row.get("annotation_status", "").strip().lower() != "verified":
            raise ValueError("Approved image has unverified annotations.")
        if row.get("license_status", "").strip().lower() not in (
            "verified", "approved", "synthetic"
        ):
            raise ValueError("Approved image has unverified source permissions.")

    groups = defaultdict(list)
    seen_images = set()

    for row in approved:
        image = resolve_path(row["original_path"])
        label_value = row.get("label_path", "").strip()
        group = row.get("scene_group", "").strip()

        if not image.is_file():
            raise ValueError(f"Missing image: {image}")
        if not label_value:
            raise ValueError(f"Missing label path: {image}")
        if not group:
            raise ValueError(f"Missing scene group: {image}")

        label = resolve_path(label_value)
        if not label.is_file():
            raise ValueError(f"Missing label: {label}")

        check_label(label)

        image_key = image.resolve()
        if image_key in seen_images:
            raise ValueError(f"Duplicate image entry: {image}")
        seen_images.add(image_key)

        groups[group].append((image, label))

    if len(groups) < 3:
        raise ValueError("At least three distinct scene groups are required.")

    rng = random.Random(SEED)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda item: len(item[1]), reverse=True)

    assignments = {name: [] for name in SPLITS}
    totals = {name: 0 for name in SPLITS}
    targets = dict(zip(SPLITS, (len(approved)*r for r in RATIOS)))

    for group, items in group_items:
        split = max(
            SPLITS,
            key=lambda name: (
                targets[name] - totals[name],
                -totals[name]
            )
        )
        assignments[split].extend(items)
        totals[split] += len(items)

    if any(not assignments[name] for name in SPLITS):
        raise ValueError("Split would leave a partition empty.")

    if any(DEST.iterdir()) if DEST.exists() else False:
        raise ValueError("Final dataset directory is not empty; refusing overwrite.")

    DEST.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST.parent) as temp:
        staging = Path(temp) / "final_dataset"

        for split in SPLITS:
            (staging / "images" / split).mkdir(parents=True)
            (staging / "labels" / split).mkdir(parents=True)

            for index, (image, label) in enumerate(assignments[split], 1):
                name = f"{split}_{index:06d}"
                shutil.copy2(
                    image,
                    staging / "images" / split / f"{name}{image.suffix.lower()}"
                )
                shutil.copy2(
                    label,
                    staging / "labels" / split / f"{name}.txt"
                )

        (staging / "data.yaml").write_text(
            "path: " + str(DEST) + "\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "nc: 2\n"
            "names:\n"
            "  0: scooter_upright\n"
            "  1: scooter_fallen\n"
        )

        metadata_path = staging / "split_manifest.csv"
        with metadata_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "image", "label", "scene_group"])
            for split in SPLITS:
                for image, label in assignments[split]:
                    scene = next(
                        group for group, items in groups.items()
                        if (image, label) in items
                    )
                    index = assignments[split].index((image, label)) + 1
                    renamed = f"{split}_{index:06d}"
                    writer.writerow([
                        split,
                        renamed + image.suffix.lower(),
                        renamed + ".txt",
                        scene
                    ])

        staging.rename(DEST)

    print("Final dataset created.")
    for split in SPLITS:
        print(f"{split}: {totals[split]} images")
    print("Scene groups were kept together.")

if __name__ == "__main__":
    main()
