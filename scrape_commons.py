"""Download training images from Wikimedia Commons.

python scrape_commons.py count     # only count files per brand
python scrape_commons.py download  # download images + data/web/metadata.csv

Each brand = a list of Commons categories of its modern models.
Only free licences (CC0, CC BY, CC BY-SA, public domain) are kept.
"""
import csv
import os
import random
import sys
import time
import zlib

import requests

BRANDS = {
    "hyundai": ["Hyundai Accent", "Hyundai Elantra", "Hyundai Tucson",
                "Hyundai Santa Fe", "Hyundai Sonata", "Hyundai Creta"],
    "toyota": ["Toyota Camry", "Toyota Corolla", "Toyota RAV4",
               "Toyota Land Cruiser Prado", "Toyota Land Cruiser (J200)",
               "Toyota Land Cruiser (J300)"],  # modern Land Cruisers only
    "kia": ["Kia Rio", "Kia Sportage", "Kia K5", "Kia Optima",
            "Kia Sorento", "Kia Cerato", "Kia Seltos"],
    # on Commons the brand is written "Chang'an"
    "changan": ["Chang'an CS35", "Chang'an CS35 Plus", "Chang'an CS55", "Chang'an CS55 Plus",
                "Chang'an CS75", "Chang'an CS75 Plus", "Chang'an CS85", "Chang'an CS95",
                "Chang'an UNI-K", "Chang'an UNI-V", "Chang'an UNI-T",
                "Chang'an Eado", "Chang'an Alsvin"],
    "lexus": ["Lexus RX", "Lexus ES", "Lexus GX", "Lexus NX", "Lexus LX",
              "Lexus LX (J200)", "Lexus LX (J310)"],  # LX photos sit one level deeper
}
MAX_PER_BRAND = 300
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "KBTU-DSSC5113-student-project/1.0 (github.com/alibekramazanov)"}
FREE = ("cc0", "cc by", "cc-by", "public domain", "pd")
OUT = "data/web"


def get(url, params=None):
    """GET with a pause; on 429 (too many requests) wait longer and try again."""
    for attempt in range(6):
        r = requests.get(url, params=params, headers=HEADERS, timeout=30)
        if r.status_code != 429:
            r.raise_for_status()
            time.sleep(1)  # be polite to the server
            return r
        wait = 10 * (attempt + 1)
        print(f"  server says too many requests, waiting {wait} s")
        time.sleep(wait)
    r.raise_for_status()


def api(params):
    params.update(format="json", formatversion="2")
    return get(API, params).json()


def category_members(category, kind):
    """kind = 'file' or 'subcat'."""
    titles, cont = [], {}
    while True:
        data = api({"action": "query", "list": "categorymembers", "cmtype": kind,
                    "cmtitle": "Category:" + category, "cmlimit": "500", **cont})
        titles += [m["title"] for m in data["query"]["categorymembers"]]
        if "continue" not in data:
            return titles
        cont = data["continue"]


def files_of_model(category):
    """Files in the model category and in its direct subcategories (generations)."""
    files = category_members(category, "file")
    for sub in category_members(category, "subcat"):
        name = sub.removeprefix("Category:")
        if "interior" in name.lower() or "engine" in name.lower():
            continue  # we want outside views of the car only
        files += category_members(name, "file")
    return [f for f in files if f.lower().endswith((".jpg", ".jpeg"))]


def count():
    for brand, categories in BRANDS.items():
        total = 0
        for cat in categories:
            n = len(files_of_model(cat))
            print(f"  {cat:30s} {n}")
            total += n
        print(f"{brand:10s} total {total}\n")


def download(only_brand=None):
    """python scrape_commons.py download        -> all brands
    python scrape_commons.py download toyota -> only this brand, other rows are kept"""
    old = []
    if only_brand and os.path.exists(f"{OUT}/metadata.csv"):
        with open(f"{OUT}/metadata.csv") as f:
            old = [r for r in csv.reader(f)][1:]
        old = [r for r in old if r[1] != only_brand]  # keep rows of the other brands
    rows, seen = [], set()
    for brand, categories in BRANDS.items():
        if only_brand and brand != only_brand:
            continue
        os.makedirs(f"{OUT}/{brand}", exist_ok=True)
        quota = MAX_PER_BRAND // len(categories)  # the same number from every model
        for cat in categories:
            print("  model", cat)
            files = sorted(set(files_of_model(cat)))
            random.Random(0).shuffle(files)  # random (but reproducible) choice
            kept = 0
            for i in range(0, len(files), 50):  # the API accepts 50 titles per request
                if kept >= quota:
                    break  # enough images of this model
                data = api({"action": "query", "prop": "imageinfo",
                            "titles": "|".join(files[i:i + 50]), "iiurlwidth": "512",
                            "iiprop": "url|user|timestamp|extmetadata|sha1"})
                for page in data["query"]["pages"]:
                    if kept >= quota or "imageinfo" not in page:
                        continue
                    info = page["imageinfo"][0]
                    licence = info["extmetadata"].get("LicenseShortName", {}).get("value", "")
                    if info["sha1"] in seen or not licence.lower().startswith(FREE):
                        continue  # exact duplicate or not a free licence
                    seen.add(info["sha1"])
                    path = f"{OUT}/{brand}/{info['sha1'][:16]}.jpg"
                    if not os.path.exists(path):  # after a restart, skip what is already there
                        with open(path, "wb") as f:
                            f.write(get(info["thumburl"]).content)
                    # same uploader on the same day ~ same car -> keep them in one split
                    group = info["user"] + "_" + info["timestamp"][:10]
                    split = "val" if zlib.crc32(group.encode()) % 5 == 0 else "train"
                    rows.append([path, brand, split, group, page["title"],
                                 info["descriptionurl"], licence])
                    kept += 1
            print("   ", kept, "images")
    with open(f"{OUT}/metadata.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "brand", "split", "group", "title", "source_url", "licence"])
        writer.writerows(old + rows)


if __name__ == "__main__":
    command = {"count": count, "download": download}[sys.argv[1]]
    command(*sys.argv[2:])  # optional brand, e.g. download toyota
