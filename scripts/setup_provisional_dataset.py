"""Configure the frozen provisional dataset for YOLO."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

import yaml


EXPECTED_COUNTS = {
    25: 194,
    50: 388,
    100: 775
}

EXPECTED_SPLITS = {
    "train": 775,
    "valid": 166,
    "test": 166
}

CLASS_NAMES = {
    0: "scooter_upright",
    1: "scooter_fallen"
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def safe_path(root, relative, split, kind):
    path = PurePosixPath(relative)

    require(
        not path.is_absolute()
        and ".." not in path.parts
        and len(path.parts) == 3
        and path.parts[0] == split
        and path.parts[1] == kind
        and "\\" not in relative,
        f"Unsafe or incorrect dataset path: {relative}"
    )

    resolved = (root / relative).resolve()

    require(
        resolved.is_relative_to(root),
        f"Dataset path escapes root: {relative}"
    )

    require(
        resolved == root / relative,
        f"Unexpected symbolic link: {relative}"
    )

    require(
        resolved.is_file(),
        f"Missing dataset file: {relative}"
    )

    return resolved


def make_config(root, training):
    return {
        "path": str(root),
        "train": training,
        "val": "valid/images",
        "test": "test/images",
        "nc": 2,
        "names": CLASS_NAMES
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument("dataset")

    parser.add_argument(
        "--integrity",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "results/dataset_v1/dataset_integrity.json"
        )
    )

    args = parser.parse_args()
    root = Path(args.dataset).resolve()

    require(
        root.is_dir(),
        "Dataset directory does not exist"
    )

    integrity = json.loads(
        args.integrity.read_text()
    )

    require(
        integrity["dataset_version"] == "provisional_v1"
        and integrity["package_revision"] == 2
        and integrity["hash_algorithm"] == "SHA256",
        "Incorrect integrity reference"
    )

    trusted_images = integrity["image_sha256"]
    trusted_labels = integrity["label_sha256"]

    require(
        len(trusted_images) == 1107
        and len(trusted_labels) == 1107,
        "Incorrect trusted file inventory"
    )

    master_path = root / "split_manifest.csv"

    require(
        digest(master_path)
        == integrity["master_manifest_sha256"],
        "Master manifest checksum mismatch"
    )

    master = read_csv(master_path)

    require(
        len(master) == 1107,
        "Incorrect master manifest count"
    )

    master_by_id = {}
    image_paths = set()
    label_paths = set()

    partitions = {
        name: set()
        for name in EXPECTED_SPLITS
    }

    group_partitions = {}

    for row in master:
        image_id = row["image_id"]
        split = row["split"]

        require(
            bool(image_id)
            and image_id not in master_by_id,
            "Missing or duplicate image ID"
        )

        require(
            split in EXPECTED_SPLITS,
            f"Invalid partition: {split}"
        )

        image_relative = row["dataset_image"]
        label_relative = row["dataset_label"]

        image = safe_path(
            root, image_relative, split, "images"
        )

        label = safe_path(
            root, label_relative, split, "labels"
        )

        require(
            image.stem == label.stem,
            f"Image-label pairing mismatch: {image_id}"
        )

        require(
            image_relative not in image_paths
            and label_relative not in label_paths,
            f"Duplicate dataset path: {image_id}"
        )

        require(
            digest(image)
            == trusted_images.get(image_relative)
            == row["sha256"],
            f"Image checksum mismatch: {image_id}"
        )

        require(
            digest(label)
            == trusted_labels.get(label_relative),
            f"Annotation checksum mismatch: {image_id}"
        )

        group = row["potential_leakage_group"]

        require(
            bool(group),
            f"Missing related-image group: {image_id}"
        )

        previous = group_partitions.setdefault(
            group, split
        )

        require(
            previous == split,
            f"Cross-partition group leakage: {group}"
        )

        master_by_id[image_id] = row
        partitions[split].add(image_id)
        image_paths.add(image_relative)
        label_paths.add(label_relative)

    require(
        image_paths == set(trusted_images)
        and label_paths == set(trusted_labels),
        "Trusted file inventory mismatch"
    )

    for split, expected in EXPECTED_SPLITS.items():

        require(
            len(partitions[split]) == expected,
            f"Incorrect partition count: {split}"
        )

        for kind, trusted in (
            ("images", image_paths),
            ("labels", label_paths)
        ):
            directory = root / split / kind

            actual = {
                path.relative_to(root).as_posix()
                for path in directory.iterdir()
                if path.is_file()
            }

            expected_paths = {
                path for path in trusted
                if path.startswith(f"{split}/{kind}/")
            }

            require(
                actual == expected_paths,
                f"Unexpected file inventory: {split}/{kind}"
            )

    evaluation_ids = (
        partitions["valid"] | partitions["test"]
    )

    subsets = {}
    outputs = {}

    expected_manifest_paths = {
        f"ablations/train_{p}_manifest.csv"
        for p in EXPECTED_COUNTS
    }

    require(
        set(integrity["subset_manifest_sha256"])
        == expected_manifest_paths,
        "Incorrect trusted subset manifest inventory"
    )

    for percentage, expected in EXPECTED_COUNTS.items():

        relative = (
            f"ablations/train_{percentage}_manifest.csv"
        )

        manifest = root / relative

        require(
            digest(manifest)
            == integrity["subset_manifest_sha256"][relative],
            f"Subset manifest checksum mismatch: {percentage}%"
        )

        rows = read_csv(manifest)

        require(
            len(rows) == expected,
            f"Incorrect subset count: {percentage}%"
        )

        ids = set()
        paths = []

        for row in rows:
            image_id = row["image_id"]

            require(
                image_id not in ids,
                f"Duplicate subset image: {image_id}"
            )

            require(
                image_id in partitions["train"]
                and image_id not in evaluation_ids,
                f"Non-training image in subset: {image_id}"
            )

            require(
                row == master_by_id[image_id],
                f"Subset/master record mismatch: {image_id}"
            )

            image = safe_path(
                root,
                row["dataset_image"],
                "train",
                "images"
            )

            ids.add(image_id)
            paths.append(str(image))

        require(
            len(set(paths)) == expected,
            f"Duplicate training paths: {percentage}%"
        )

        groups = {}

        for image_id in partitions["train"]:
            row = master_by_id[image_id]

            groups.setdefault(
                row["potential_leakage_group"], set()
            ).add(image_id)

        for group, members in groups.items():
            overlap = ids & members

            require(
                not overlap or overlap == members,
                f"Partial related-image group: {group}"
            )

        subsets[percentage] = ids

        outputs[
            root / f"ablations/train_{percentage}.txt"
        ] = "\n".join(paths) + "\n"

        outputs[
            root / f"data_{percentage}.yaml"
        ] = yaml.safe_dump(
            make_config(
                root,
                f"ablations/train_{percentage}.txt"
            ),
            sort_keys=False
        )

    require(
        subsets[25] < subsets[50] < subsets[100],
        "Training subsets are not strictly nested"
    )

    require(
        subsets[100] == partitions["train"],
        "100% subset differs from master training set"
    )

    outputs[root / "data.yaml"] = yaml.safe_dump(
        make_config(root, "train/images"),
        sort_keys=False
    )

    # Validate all output destinations before writing.
    for path in outputs:
        require(
            path.resolve() == path
            and path.is_relative_to(root),
            f"Unsafe configuration output: {path.name}"
        )

    # No configuration is written until all checks pass.
    for path, content in outputs.items():
        path.write_text(content)

    for percentage, expected in EXPECTED_COUNTS.items():
        print(
            f"{percentage}%: {expected} training images"
        )

    print("Trusted dataset integrity: PASS")
    print("Exact training membership: PASS")
    print("Nested training subsets: PASS")
    print("Fixed evaluation partitions: PASS")
    print("Portable configuration setup: PASS")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        csv.Error,
        yaml.YAMLError
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Portable configuration setup: FAIL")
        raise SystemExit(1)
