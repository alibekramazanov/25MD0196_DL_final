"""Prepare my own phone test set.

python prepare_test.py init   # copy new photos without EXIF, add rows to labels.csv
python prepare_test.py blur   # hide licence plates by hand (blur img_0134.jpg = start there)
python prepare_test.py check  # count photos and cars per brand
python prepare_test.py keep changan hyundai kia lexus toyota  # drop other brands
"""
import csv
import os
import sys

import cv2
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()  # lets PIL open iPhone .HEIC files

RAW_DIR = os.path.expanduser("~/cars_raw")  # originals, never pushed
OUT_DIR = "data/test_own/images"
LABELS = "data/test_own/labels.csv"


def init():
    """Copy new photos only. Running it again keeps existing labels."""
    os.makedirs(OUT_DIR, exist_ok=True)
    done, last = set(), 0
    if os.path.exists(LABELS):
        with open(LABELS) as f:
            for row in csv.DictReader(f):
                done.add(row["original"])
                last = max(last, int(row["file"][4:8]))  # img_0137.jpg -> 137
    else:
        with open(LABELS, "w", newline="") as f:
            csv.writer(f).writerow(["file", "original", "brand", "car_id",
                                    "view", "light", "badge_visible"])
    i = last  # continue after the largest existing number, never reuse a name
    with open(LABELS, "a", newline="") as f:  # "a" = append to the end
        writer = csv.writer(f)
        for name in sorted(os.listdir(RAW_DIR)):
            if name in done or not name.lower().endswith((".heic", ".jpg", ".jpeg")):
                continue  # already copied, or not a photo (e.g. macOS .DS_Store)
            i += 1
            img = Image.open(os.path.join(RAW_DIR, name))
            img = ImageOps.exif_transpose(img).convert("RGB")  # fix rotation
            img.thumbnail((1024, 1024))                        # longest side 1024 px
            new_name = f"img_{i:04d}.jpg"
            img.save(os.path.join(OUT_DIR, new_name))          # saved without EXIF/GPS
            writer.writerow([new_name, name, "", "", "", "", ""])
    print(i - last, "new photos copied, now fill in", LABELS)


def blur(start="img_0001.jpg"):
    """python prepare_test.py blur img_0134.jpg -> start from that photo."""
    with open(LABELS) as f:
        files = [row["file"] for row in csv.DictReader(f)]
    for name in files:
        if name < start:
            continue
        path = os.path.join(OUT_DIR, name)
        img = cv2.imread(path)
        # draw a box around each plate, press ENTER after each box, ESC when done
        boxes = cv2.selectROIs(name, img)
        cv2.destroyAllWindows()
        for x, y, w, h in boxes:
            img[y:y + h, x:x + w] = cv2.GaussianBlur(img[y:y + h, x:x + w], (51, 51), 0)
        cv2.imwrite(path, img)
        print(name, "-", len(boxes), "boxes blurred")


def keep(*brands):
    """python prepare_test.py keep changan hyundai kia lexus toyota
    Removes rows and copied images of all other brands (originals stay in ~/cars_raw)."""
    with open(LABELS) as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    bad = [row["file"] for row in rows if None in row or None in row.values()]
    if bad:  # wrong number of commas -> stop BEFORE changing anything
        sys.exit(f"rows with too many/too few commas, fix them first: {bad}")
    for row in rows:
        path = os.path.join(OUT_DIR, row["file"])
        if row["brand"] not in brands and os.path.exists(path):
            os.remove(path)
    kept = [row for row in rows if row["brand"] in brands]
    with open(LABELS, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)
    print(len(rows) - len(kept), "removed,", len(kept), "kept")


def check():
    with open(LABELS) as f:
        rows = list(csv.DictReader(f))
    photos, cars = {}, {}
    for row in rows:
        brand = row["brand"]
        photos[brand] = photos.get(brand, 0) + 1
        cars.setdefault(brand, set()).add(row["car_id"])
    print("brand        photos  cars")
    for brand in sorted(photos):
        print(f"{brand:12s} {photos[brand]:6d} {len(cars[brand]):5d}")
    print("total photos:", len(rows))


if __name__ == "__main__":
    command = {"init": init, "blur": blur, "check": check, "keep": keep}[sys.argv[1]]
    command(*sys.argv[2:])  # extra argument, e.g. start file for blur
