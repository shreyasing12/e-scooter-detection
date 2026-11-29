import csv
from pathlib import Path

root = Path(__file__).resolve().parent

for percentage, expected in [
    (25, 194),
    (50, 388),
    (100, 775)
]:
    manifest = (
        root / "ablations" /
        f"train_{percentage}_manifest.csv"
    )

    with manifest.open() as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == expected

    paths = []

    for row in rows:
        assert row["split"] == "train"

        image = root / row["dataset_image"]
        label = root / row["dataset_label"]

        assert image.is_file(), image
        assert label.is_file(), label

        paths.append(str(image.resolve()))

    assert len(set(paths)) == expected

    train_list = (
        root / "ablations" /
        f"train_{percentage}.txt"
    )

    train_list.write_text(
        "\n".join(paths) + "\n"
    )

    config = {
        "path": str(root),
        "train": f"ablations/train_{percentage}.txt",
        "val": "valid/images",
        "test": "test/images",
        "nc": 2,
        "names": {
            0: "scooter_upright",
            1: "scooter_fallen"
        }
    }

    import yaml

    config_path = root / f"data_{percentage}.yaml"

    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False)
    )

    print(
        f"{percentage}%: {expected} training images",
        "| Configuration:", config_path
    )

full_config = {
    "path": str(root),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": 2,
    "names": {
        0: "scooter_upright",
        1: "scooter_fallen"
    }
}

import yaml

(root / "data.yaml").write_text(
    yaml.safe_dump(full_config, sort_keys=False)
)

print("Portable configuration setup: PASS")
