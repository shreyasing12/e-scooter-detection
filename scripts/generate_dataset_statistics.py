from pathlib import Path
from collections import Counter
import csv

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/final_dataset"
OUTPUT = ROOT / "results/dataset_statistics/dataset_statistics.csv"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def main():
    if not (DATASET / "data.yaml").is_file():
        print("Final dataset not available. Statistics script ready.")
        return

    records = []
    for split in ("train", "val", "test"):
        image_dir = DATASET / "images" / split
        label_dir = DATASET / "labels" / split

        images = sorted(
            p for p in image_dir.iterdir()
            if p.suffix.lower() in EXTENSIONS
        )

        counts = Counter()
        negatives = 0

        for image in images:
            label = label_dir / (image.stem + ".txt")
            if not label.is_file():
                raise ValueError(f"Missing annotation: {image.name}")

            lines = [line for line in label.read_text().splitlines()
                     if line.strip()]

            if not lines:
                negatives += 1

            for line in lines:
                class_id = line.split()[0]
                if class_id not in ("0", "1"):
                    raise ValueError(f"Invalid class: {label}")
                counts[class_id] += 1

        records.append({
            "split": split,
            "images": len(images),
            "scooter_upright": counts["0"],
            "scooter_fallen": counts["1"],
            "negative_images": negatives,
            "lighting_unknown": len(images)
        })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)

    for record in records:
        print(record)
    print("Dataset statistics generated.")

if __name__ == "__main__":
    main()
