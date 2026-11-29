import argparse
import csv
import json
import hashlib
import math
from pathlib import Path
from collections import Counter, defaultdict

import yaml
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument(
    "dataset",
    nargs="?",
    default="data/provisional_dataset_v1"
)
parser.add_argument(
    "--integrity",
    type=Path,
    default=(
        Path(__file__).resolve().parents[1]
        / "results/dataset_v1/dataset_integrity.json"
    ),
    help="Trusted dataset integrity reference"
)
args = parser.parse_args()

root = Path(args.dataset).resolve()
errors = []
stats = defaultdict(Counter)
hash_splits = defaultdict(set)
group_splits = defaultdict(set)
seen_ids = set()

def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fail_early(message):
    print("ERROR:", message)
    print("Technical validation: FAIL")
    raise SystemExit(1)

if not root.is_dir():
    fail_early("Dataset directory does not exist")

# Invalidate an earlier PASS before starting a new validation.
report_path = root / "validation_report.json"

try:
    report_path.write_text(json.dumps({
        "technical_validation": "FAIL",
        "release_status": "provisional",
        "errors": ["Validation started but not completed"]
    }, indent=2))
except OSError as exc:
    fail_early(f"Cannot initialize validation report: {exc}")

try:
    integrity = json.loads(args.integrity.read_text())

    if integrity["dataset_version"] != "provisional_v1":
        raise ValueError("Incorrect integrity dataset version")

    if integrity["package_revision"] != 2:
        raise ValueError("Incorrect integrity package revision")

    if integrity["hash_algorithm"] != "SHA256":
        raise ValueError("Incorrect integrity hash algorithm")

    trusted_images = integrity["image_sha256"]
    trusted_labels = integrity["label_sha256"]

    if len(trusted_images) != 1107:
        raise ValueError("Incorrect trusted image count")

    if len(trusted_labels) != 1107:
        raise ValueError("Incorrect trusted annotation count")

    expected_subsets = {
        f"ablations/train_{p}_manifest.csv"
        for p in (25, 50, 100)
    }

    if set(integrity["subset_manifest_sha256"]) != expected_subsets:
        raise ValueError("Incorrect trusted subset inventory")

except (OSError, ValueError, KeyError, TypeError) as exc:
    fail_early(f"Invalid integrity reference: {exc}")

required_directories = [
    root / split / kind
    for split in ("train", "valid", "test")
    for kind in ("images", "labels")
]

for directory in required_directories:
    if not directory.is_dir():
        errors.append(
            "Missing directory: "
            + directory.relative_to(root).as_posix()
        )

required_files = {
    "split_manifest.csv":
        integrity["master_manifest_sha256"],
    **integrity["subset_manifest_sha256"]
}

for relative, expected_hash in required_files.items():
    path = root / relative

    if not path.is_file():
        errors.append(f"Missing manifest: {relative}")
    elif file_sha256(path) != expected_hash:
        errors.append(f"Manifest checksum mismatch: {relative}")

if errors:
    report_path.write_text(json.dumps({
        "technical_validation": "FAIL",
        "release_status": "provisional",
        "errors": errors
    }, indent=2))

    for error in errors:
        print("ERROR:", error)

    raise SystemExit(1)

actual_label_paths = set()


extensions = {
    ".jpg", ".jpeg", ".png", ".webp"
}

try:
    config = yaml.safe_load(
        (root / "data.yaml").read_text()
    )

    if not isinstance(config, dict):
        raise ValueError("Dataset YAML must be a mapping")

except (OSError, ValueError, yaml.YAMLError) as exc:
    fail_early(f"Invalid dataset configuration: {exc}")

expected_names = {
    0: "scooter_upright",
    1: "scooter_fallen"
}

names = config.get("names")

if isinstance(names, list):
    names = dict(enumerate(names))

if names != expected_names:
    errors.append("Incorrect class mapping")

if config.get("nc") != 2:
    errors.append("Incorrect number of classes")

configured_root = config.get("path")

if configured_root:
    if Path(configured_root).resolve() != root:
        errors.append("YAML dataset root mismatch")

expected_paths = {
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images"
}

for key, expected in expected_paths.items():
    if config.get(key) != expected:
        errors.append(f"Incorrect YAML path: {key}")

    if not (root / expected).is_dir():
        errors.append(f"Missing directory: {expected}")

with (root / "split_manifest.csv").open() as f:
    manifest = list(csv.DictReader(f))

manifest_by_image = {
    r["dataset_image"]: r
    for r in manifest
}

if len(manifest_by_image) != len(manifest):
    errors.append("Duplicate manifest image paths")

actual_paths = set()

for split in ("train", "valid", "test"):
    image_dir = root / split / "images"
    label_dir = root / split / "labels"

    images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in extensions
    )

    labels = sorted(label_dir.glob("*.txt"))

    for label in labels:
        actual_label_paths.add(
            label.relative_to(root).as_posix()
        )

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    if len(image_stems) != len(images):
        errors.append(
            f"{split}: duplicate image stems"
        )

    for stem in image_stems - label_stems:
        errors.append(
            f"{split}: missing label {stem}"
        )

    for stem in label_stems - image_stems:
        errors.append(
            f"{split}: orphan label {stem}"
        )

    stats[split]["images"] = len(images)
    stats[split]["labels"] = len(labels)

    for image in images:
        relative = image.relative_to(root).as_posix()
        actual_paths.add(relative)

        row = manifest_by_image.get(relative)

        if row is None:
            errors.append(
                f"Missing manifest entry: {relative}"
            )
            continue

        if row["split"] != split:
            errors.append(
                f"Manifest split mismatch: {relative}"
            )

        image_id = row["image_id"]

        if image_id in seen_ids:
            errors.append(
                f"Duplicate image ID: {image_id}"
            )

        seen_ids.add(image_id)

        try:
            with Image.open(image) as im:
                im.load()

                if im.width <= 0 or im.height <= 0:
                    raise ValueError(
                        "Invalid image dimensions"
                    )

            digest = hashlib.sha256(
                image.read_bytes()
            ).hexdigest()

            if digest != trusted_images.get(relative):
                errors.append(
                    f"Trusted image checksum mismatch: {image_id}"
                )

            if digest != row["sha256"]:
                errors.append(
                    f"Image hash mismatch: {image_id}"
                )

            hash_splits[digest].add(split)

            group_splits[
                row["potential_leakage_group"]
            ].add(split)

            label = label_dir / f"{image.stem}.txt"

            if (
                label.relative_to(root).as_posix()
                != row["dataset_label"]
            ):
                errors.append(
                    f"Label path mismatch: {image_id}"
                )

            label_relative = label.relative_to(root).as_posix()

            if file_sha256(label) != trusted_labels.get(
                label_relative
            ):
                errors.append(
                    f"Trusted annotation checksum mismatch: {image_id}"
                )

            lines = label.read_text().splitlines()

            if not lines:
                errors.append(
                    f"Unexpected empty label: {image_id}"
                )

            classes = Counter()
            seen_boxes = set()

            for line in lines:
                parts = line.split()

                if len(parts) != 5:
                    raise ValueError(
                        "Incorrect YOLO field count"
                    )

                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                if cls not in (0, 1):
                    raise ValueError(
                        "Invalid class ID"
                    )

                if not all(
                    math.isfinite(v)
                    for v in (x, y, w, h)
                ):
                    raise ValueError(
                        "Non-finite box coordinate"
                    )

                if not (
                    w > 0 and h > 0
                    and x-w/2 >= -1e-6
                    and y-h/2 >= -1e-6
                    and x+w/2 <= 1+1e-6
                    and y+h/2 <= 1+1e-6
                ):
                    raise ValueError(
                        "Invalid bounding-box geometry"
                    )

                box = (cls, x, y, w, h)

                if box in seen_boxes:
                    errors.append(
                        f"Duplicate bounding box: {image_id}"
                    )

                seen_boxes.add(box)
                classes[cls] += 1

            if classes[0] != int(row["upright_boxes"]):
                errors.append(
                    f"Upright count mismatch: {image_id}"
                )

            if classes[1] != int(row["fallen_boxes"]):
                errors.append(
                    f"Fallen count mismatch: {image_id}"
                )

            stats[split]["upright_boxes"] += classes[0]
            stats[split]["fallen_boxes"] += classes[1]
            stats[split]["fallen_images"] += int(
                classes[1] > 0
            )

            if row["source"] == "sanvi":
                original = row["original_split"]

                if original == "train" and split != "train":
                    errors.append(
                        f"Original train leakage: {image_id}"
                    )

                if original == "test" and split != "test":
                    errors.append(
                        f"Original test reassigned: {image_id}"
                    )

        except Exception as exc:
            errors.append(f"{image_id}: {exc}")

if actual_paths != set(manifest_by_image):
    errors.append(
        "Exported files and manifest do not match"
    )

if actual_paths != set(trusted_images):
    errors.append("Trusted image inventory mismatch")

if actual_label_paths != set(trusted_labels):
    errors.append("Trusted annotation inventory mismatch")

hash_leaks = [
    h for h, splits in hash_splits.items()
    if len(splits) > 1
]

group_leaks = [
    g for g, splits in group_splits.items()
    if len(splits) > 1
]

if hash_leaks:
    errors.append("Cross-split identical image hashes")

if group_leaks:
    errors.append("Cross-split related image groups")

expected_counts = {
    "train": 775,
    "valid": 166,
    "test": 166
}

for split, expected in expected_counts.items():
    if stats[split]["images"] != expected:
        errors.append(
            f"Incorrect image count: {split}"
        )

    if stats[split]["labels"] != expected:
        errors.append(
            f"Incorrect label count: {split}"
        )

    if (
        stats[split]["upright_boxes"] == 0
        or stats[split]["fallen_boxes"] == 0
    ):
        errors.append(
            f"Missing class in {split}"
        )

expected_annotations = {
    "train": (797, 28, 26),
    "valid": (168, 6, 4),
    "test": (178, 6, 6)
}

for split, expected in expected_annotations.items():
    actual = (
        stats[split]["upright_boxes"],
        stats[split]["fallen_boxes"],
        stats[split]["fallen_images"]
    )

    if actual != expected:
        errors.append(
            f"Unexpected annotation totals in {split}: {actual}"
        )

total_images = sum(
    s["images"] for s in stats.values()
)

total_labels = sum(
    s["labels"] for s in stats.values()
)

total_upright = sum(
    s["upright_boxes"] for s in stats.values()
)

total_fallen = sum(
    s["fallen_boxes"] for s in stats.values()
)

if (
    total_images, total_labels,
    total_upright, total_fallen
) != (1107, 1107, 1143, 40):
    errors.append("Unexpected dataset totals")

report = {
    "technical_validation": (
        "PASS" if not errors else "FAIL"
    ),
    "release_status": "provisional",
    "total_images": total_images,
    "total_labels": total_labels,
    "upright_boxes": total_upright,
    "fallen_boxes": total_fallen,
    "splits": {
        k: dict(v) for k, v in stats.items()
    },
    "cross_split_hash_leaks": hash_leaks,
    "cross_split_group_leaks": group_leaks,
    "geographic_locations_verified": False,
    "source_permissions_fully_verified": False,
    "source_2_additional_augmentations_reported": False,
    "source_2_publisher_augmentations_verified": False,
    "course_permission_confirmed": False,
    "trusted_integrity_validation": (
        "PASS" if not errors else "FAIL"
    ),
    "errors": errors
}

(root / "validation_report.json").write_text(
    json.dumps(report, indent=2)
)

print("===== DATASET INTEGRITY VALIDATION =====")

for split, values in stats.items():
    print("\nSPLIT:", split.upper())
    for key, value in values.items():
        print(key, ":", value)

print("\n===== VALIDATION SUMMARY =====")
print("Total images:", total_images)
print("Total labels:", total_labels)
print("Upright boxes:", total_upright)
print("Fallen boxes:", total_fallen)
print("Cross-split hash leaks:", len(hash_leaks))
print("Cross-split group leaks:", len(group_leaks))
print("Total errors:", len(errors))

for error in errors[:30]:
    print("ERROR:", error)

print("Technical validation:", report["technical_validation"])
print("Release status: PROVISIONAL")
print("Report:", root / "validation_report.json")
print("===== BATCH 23 COMPLETE =====")

raise SystemExit(1 if errors else 0)
