import base64, json, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mapbox_vector_tile
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.environ["MAPILLARY_TOKEN"]

MIN_YEAR = 2017
CELL_M = 10          # one image per ~10 m cell; smaller = more images
BATCH = 200
WORKERS = 8

OUT = Path("data/detections.csv")
DONE = Path("data/detections_done.txt")   # ids already fetched (even if 0 detections)

# ---------- choose images ----------
images = pd.DataFrame(json.load(open("data/images.json")))
images["captured_at"] = pd.to_datetime(images["captured_at"], unit="ms")
images["year"] = images["captured_at"].dt.year
images["lon"] = images["geometry"].apply(lambda g: g["coordinates"][0])
images["lat"] = images["geometry"].apply(lambda g: g["coordinates"][1])
images = images[(images.year >= MIN_YEAR) & (~images.is_pano)]

dlat, dlon = CELL_M / 111_000, CELL_M / 96_000   # approx degrees at Austin's latitude
images["cell"] = list(zip((images.lon / dlon).round().astype(int),
                          (images.lat / dlat).round().astype(int)))
sample = (images.sort_values("captured_at", ascending=False)
                .drop_duplicates("cell"))
print(f"{len(images):,} images after filter -> {len(sample):,} after 1-per-cell sampling")

done = set(DONE.read_text().split()) if DONE.exists() else set()
todo = [i for i in sample["id"] if i not in done]
print(f"{len(todo):,} still to fetch")


# ---------- helpers ----------
def ring_area(ring):
    s = 0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def polygon_area_fraction(b64):
    tile = mapbox_vector_tile.decode(base64.b64decode(b64))
    total, extent = 0, 4096
    for layer in tile.values():
        extent = layer.get("extent", 4096)
        for feat in layer["features"]:
            g = feat["geometry"]
            if g["type"] not in ("Polygon", "MultiPolygon"):
                continue
            polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
            for rings in polys:
                rings = [[tuple(p) for p in r] for r in rings]
                total += ring_area(rings[0]) - sum(ring_area(r) for r in rings[1:])
    return total / (extent * extent)


def fetch(image_id):
    for attempt in range(4):
        try:
            r = requests.get(
                f"https://graph.mapillary.com/{image_id}/detections",
                params={"access_token": TOKEN, "fields": "value,geometry"},
                timeout=30,
            )
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            rows = []
            for d in r.json().get("data", []):
                try:
                    frac = polygon_area_fraction(d["geometry"])
                except Exception:
                    frac = None
                rows.append({"image_id": image_id, "value": d["value"], "area_frac": frac})
            return image_id, rows
        time.sleep(2 ** attempt)
    return image_id, None   # failed: not marked done, so it retries next run


# ---------- run in batches, saving as we go ----------
start = time.time()
for b in range(0, len(todo), BATCH):
    chunk = todo[b:b + BATCH]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        results = list(ex.map(fetch, chunk))

    rows, ok_ids = [], []
    for image_id, res in results:
        if res is not None:
            ok_ids.append(image_id)
            rows.extend(res)

    pd.DataFrame(rows, columns=["image_id", "value", "area_frac"]).to_csv(
        OUT, mode="a", header=not OUT.exists(), index=False)
    with open(DONE, "a") as f:
        f.write("\n".join(ok_ids) + "\n")

    n = b + len(chunk)
    rate = n / (time.time() - start)
    print(f"{n:,}/{len(todo):,} done ({rate:.1f} img/s, "
          f"{len(chunk) - len(ok_ids)} failed this batch)")

print("Finished. Rerun to retry any failures.")