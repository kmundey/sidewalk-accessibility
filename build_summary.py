import json
import pandas as pd

d = pd.read_csv("data/detections.csv")
imgs = pd.DataFrame(json.load(open("data/images.json")))
imgs["lon"] = imgs["geometry"].apply(lambda g: g["coordinates"][0])
imgs["lat"] = imgs["geometry"].apply(lambda g: g["coordinates"][1])
imgs["captured_at"] = pd.to_datetime(imgs["captured_at"], unit="ms")

# map short name -> exact Mapillary class name
keep = {
    "sidewalk": "construction--flat--sidewalk",
    "curb_cut": "construction--flat--curb-cut",
    "crosswalk": "marking--discrete--crosswalk-zebra",
    "crosswalk_plain": "construction--flat--crosswalk-plain",
    "ped_signal": "object--traffic-light--pedestrians-front",
    "temp_barrier": "construction--barrier--temporary",
    "cone": "object--traffic-cone",
    "driveway": "construction--flat--driveway",
}

# Total share of the image frame covered by each class, per image
area = d.pivot_table(index="image_id", columns="value", values="area_frac",
                     aggfunc="sum", fill_value=0)

summary = pd.DataFrame(index=area.index)
for short, full in keep.items():
    summary[f"{short}_area"] = area[full] if full in area.columns else 0.0
    summary[f"has_{short}"] = summary[f"{short}_area"] > 0

summary = summary.reset_index().rename(columns={"image_id": "id"})
summary["id"] = summary["id"].astype(str)
imgs["id"] = imgs["id"].astype(str)

out = imgs[["id", "lon", "lat", "captured_at", "compass_angle"]].merge(summary, on="id")
out.to_csv("data/image_summary.csv", index=False)

print(f"{len(out):,} images in summary")
print(out.filter(like="has_").mean().map("{:.1%}".format).to_string())