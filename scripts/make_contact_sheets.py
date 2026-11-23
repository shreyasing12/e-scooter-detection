from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import csv
import math

inventory = Path("data/metadata/image_inventory.csv")
output_dir = Path("data/review/contact_sheets")
output_dir.mkdir(parents=True, exist_ok=True)

with inventory.open(newline="") as f:
    rows = list(csv.DictReader(f))

columns = 8
rows_per_sheet = 10
page_size = columns * rows_per_sheet

thumb_w = 160
thumb_h = 125
cell_w = 180
cell_h = 160

for source in sorted(set(r["source_id"] for r in rows)):
    source_rows = [r for r in rows if r["source_id"] == source]

    for start in range(0, len(source_rows), page_size):
        batch = source_rows[start:start + page_size]

        sheet = Image.new(
            "RGB",
            (columns * cell_w, rows_per_sheet * cell_h),
            "white"
        )
        draw = ImageDraw.Draw(sheet)

        for index, row in enumerate(batch):
            x = (index % columns) * cell_w
            y = (index // columns) * cell_h

            try:
                with Image.open(row["path"]) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    img.thumbnail((thumb_w, thumb_h))
                    sheet.paste(img, (x + 10, y + 5))
            except Exception:
                draw.text((x + 10, y + 10), "IMAGE ERROR", fill="red")

            draw.text(
                (x + 10, y + 133),
                f"{start + index + 1}",
                fill="black"
            )

        page_number = start // page_size + 1

        output = output_dir / f"{source}_page_{page_number:02d}.jpg"
        sheet.save(output, quality=88)

        print("Created:", output)

print("\nContact sheets complete.")
