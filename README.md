# sidewalk-accessibility

## View the dashboard:
https://sidewalk-accessibility-6zczm8hkdyc2seabkbknbo.streamlit.app/

## Short presentation:
https://drive.google.com/file/d/1TRfRa0icIdP7OZAhSWmgtH8-hAJCsQGV/view?usp=sharing

---

## Data Processing

### Step 1: `src/extract.py`
Extracts raw data over the Wampus area from Mapillary API. Saves raw data to `data/images.json` and `data/map_features.json`

### Step 2: `src/extract_detections.py`
Preliminary "cleaning" for the raw data we have. Selects desired sidewalk infrastructure detections/classifications for each photo and saves them to `detections.csv`

### Step 3: `src/build_summary.py`
Secondary cleaning step that copmresses individual observations into a single observation per photo. `data/image_summary.csv` is used directly in the dashboard

### Optional: `src/verify.ipynb`
This notebook can be used to do some preliminary exploration of the data so we know what we're working with and can get a summary of the data we have. Use as needed; add cells as needed.

---

## Dashboard Building: `streamlit_app/`

* `app_final.py` --> all code that builds the dashboard via Streamlit library
* `Image_Summary.py` --> data inputted into the dashboard
* `requirements.txt` --> required packages to run the dashboard
* `stops.txt` --> locations of Austin CapMetro bus stops used for elements of the dashboard (source: [City of Austin](!https://catalog.data.gov/dataset/capmetro-gtfs))
