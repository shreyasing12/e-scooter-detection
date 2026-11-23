from pathlib import Path
from collections import defaultdict
import csv
import random

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/final_dataset"
OUTPUT = ROOT / "results/data_ablations"
SEED = 42

def main():
    metadata = DATASET / "split_manifest.csv"

    if not metadata.exists():
        print("Final dataset metadata not available. Ablation script ready.")
        return

    with metadata.open(newline="") as f:
        rows = list(csv.DictReader(f))

    train = [row for row in rows if row["split"] == "train"]

    if not train:
        print("No training records available.")
        return

    groups = defaultdict(list)
    for row in train:
        groups[row["scene_group"]].append(row)

    rng = random.Random(SEED)
    group_names = sorted(groups)
    rng.shuffle(group_names)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for fraction in (0.25, 0.50, 1.00):
        target = round(len(train) * fraction)
        selected = []
        for group in group_names:
            if len(selected) >= target:
                break
            selected.extend(groups[group])

        path = OUTPUT / f"train_{int(fraction * 100)}.txt"
        with path.open("w") as f:
            for row in selected:
                image = DATASET / "images/train" / row["image"]
                if not image.exists():
                    raise ValueError(f"Missing training image: {image}")
                f.write(str(image.resolve()) + "\n")

        print(f"{int(fraction * 100)}%: {len(selected)} images")

    print("Ablation subsets prepared.")

if __name__ == "__main__":
    main()
