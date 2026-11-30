import requests, itertools, json, os
from dotenv import load_dotenv

# Mapillary API configuration
load_dotenv() # loads environment variables from .env file
TOKEN = os.environ["MAPILLARY_TOKEN"]

# Mapillary API bounding box
BBOX = (-97.753236, 30.281676, -97.741048, 30.298129) # min_lon, min_lat, max_lon, max_lat

def tiles(bbox, n=4):
    """Split bbox into n x n cells so each request stays within API limits"""
    x0, y0, x1, y1 = bbox
    dx, dy = (x1-x0)/n, (y1-y0)/n
    for i, j in itertools.product(range(n), range(n)):
        yield (x0+i*dx, y0+j*dy, x0+(i+1)*dx, y0+(j+1)*dy)

def fetch(endpoint, fields, bbox):
    """Fetch data from the Mapillary API for a given endpoint, fields, and bbox"""
    r = requests.get(
        f"https://graph.mapillary.com/{endpoint}",
        params={"access_token": TOKEN,
                "bbox": ",".join(map(str, bbox)),
                "fields": fields,
                "limit": 2000},
    )
    r.raise_for_status()
    return r.json().get("data", [])

# Fetch images and map features for each tile within the bounding box
print(f'Fetching data for bbox: {BBOX}')
images, features = {}, {}
for cell in tiles(BBOX):
    for d in fetch("images", "id,captured_at,compass_angle,geometry,is_pano,sequence,thumb_1024_url", cell):
        images[d["id"]] = d
    for d in fetch("map_features", "id,object_value,geometry,first_seen_at,last_seen_at", cell):
        features[d["id"]] = d
print(f'Fetched {len(images)} images and {len(features)} map features')

# Save fetched data to JSON files
json.dump(list(images.values()), open("data/images.json", "w"))
json.dump(list(features.values()), open("data/map_features.json", "w"))
print('Data saved to data/images.json and data/map_features.json')