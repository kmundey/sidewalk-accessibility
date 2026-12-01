"""
West Campus Sidewalk Accessibility: which gaps should the City fix first?
=========================================================================

Run it:
    pip install streamlit pandas numpy plotly requests
    streamlit run app.py

Put image_summary.csv (or Image_Summary.csv) next to this file, or upload it from the sidebar.

USER      City of Austin sidewalk / ADA program planner with a limited annual budget for West Campus.
DECISION  Which West Campus blocks should get sidewalk or curb-ramp work first this budget cycle?

One page, read top to bottom. Each step answers one question and feeds the next:
  Step 1  Orient    Can I trust the data?               coverage by zone, images by year, detector accuracy
  Step 2  Orient    What issues are there, how big?      issue rates, issue rates by zone
  Step 3  Diagnose  Where are the problems?              block status map (+ issue dots, click for photos)
  Step 4  Explain   Isolated spots or long breaks?       run-length histogram (short / medium / long)
  Step 5  Compare   Which gaps matter most to people?    need score = issue severity x exposure (adjustable)
  Step 6  Decide    What do we fix first?                need vs. cost chart + priority table with action labels

Linked views: clicking a block on the map, a bar in Step 5, a dot in Step 6 or a row in the
priority table focuses that block everywhere (outlined on the map, details beside the map).

Assumptions that the team should replace are marked "ASSUMPTION" or "PLACEHOLDER" in the UI:
severity weights, exposure points (bus stops / campus entrances), unit costs, detector accuracy.

Imagery and detections © Mapillary contributors, CC BY-SA.
"""

from datetime import datetime
from pathlib import Path
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="West Campus Sidewalk Priorities", page_icon="🚶", layout="wide")

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
DATA_FILES = [Path(__file__).parent / n for n in ("image_summary.csv", "Image_Summary.csv")]
import os
MAP_STYLE = os.environ.get("MAP_STYLE", "carto-positron")
TODAY = datetime.now()

# Sequence rebuild: consecutive images belong to one drive/walk if they are close in time and space.
SEQ_MAX_GAP_S = 30
SEQ_MAX_STEP_M = 60

# Zones (approximate). Split lines are constants so the team can move them to real streets.
ZONE_SPLIT_LAT = 30.2900   # roughly Dean Keeton / 26th St
ZONE_SPLIT_LON = -97.7475  # roughly the middle of south West Campus
ZONES = ["North", "Southwest", "Southeast"]

# Colors: one per issue, reused in every chart
C_GAP, C_RAMP, C_BARRIER, C_OK, C_GREY = "#d1402f", "#e8a33d", "#7b4fb3", "#2f6fdf", "#b9bec7"
ISSUES = {  # name -> (column, color, small map offset so overlapping dots stay visible)
    "No sidewalk detected": ("gap", C_GAP, (0.0, 0.0)),
    "Crossing without ramp": ("crossing_no_cut", C_RAMP, (0.00003, 0.00003)),
    "Cone or barrier": ("blockage", C_BARRIER, (-0.00003, -0.00003)),
}
ISSUE_COLORS = {k: v[1] for k, v in ISSUES.items()}

STATUS_COLORS = {
    "Sidewalk detected": "#4caf7a",
    "Possible gap": "#f0a35e",
    "Possible abrupt end": "#c62828",
    "Too few images": "#d9d9d9",
    "No imagery": "#f4f4f4",
}
ACTION_COLORS = {"Fix first (quick win)": "#2e7d32", "Plan & fund (big project)": "#c62828",
                 "Later / monitor": "#9e9e9e", "No action": "#dddddd"}
TIER_NAMES = {1: "Tier 1 · ramp retrofit", 2: "Tier 2 · short gap fill", 3: "Tier 3 · new sidewalk segment", 0: "None"}

# PLACEHOLDER exposure points. Positions are approximate; replace with CapMetro GTFS stops and UT entrances.
DEFAULT_EXPOSURE = pd.DataFrame([
    {"name": "Guadalupe & 21st (UT entrance)", "type": "Campus entrance", "lat": 30.2836, "lon": -97.7421},
    {"name": "Guadalupe & 24th (UT entrance)", "type": "Campus entrance", "lat": 30.2873, "lon": -97.7419},
    {"name": "Guadalupe & Dean Keeton (UT entrance)", "type": "Campus entrance", "lat": 30.2898, "lon": -97.7418},
    {"name": "Guadalupe & MLK (bus)", "type": "Bus stop", "lat": 30.2820, "lon": -97.7422},
    {"name": "Guadalupe & 27th (bus)", "type": "Bus stop", "lat": 30.2920, "lon": -97.7417},
    {"name": "Guadalupe & 29th (bus)", "type": "Bus stop", "lat": 30.2950, "lon": -97.7415},
    {"name": "Rio Grande & 24th (bus)", "type": "Bus stop", "lat": 30.2869, "lon": -97.7456},
    {"name": "Lamar & 24th (bus)", "type": "Bus stop", "lat": 30.2858, "lon": -97.7527},
])


# --------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------
def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


@st.cache_data
def load_data(file) -> pd.DataFrame:
    df = pd.read_csv(file, dtype={"id": str})
    for col in [c for c in df.columns if c.startswith("has_")]:
        df[col] = df[col].astype(str).str.strip().str.lower().eq("true")
    df["captured_at"] = pd.to_datetime(df["captured_at"], errors="coerce", format="mixed")
    df = df.dropna(subset=["captured_at", "lat", "lon"]).copy()
    df["year"] = df["captured_at"].dt.year.astype(int)
    df["age_years"] = (TODAY - df["captured_at"]).dt.days / 365.25
    df["gap"] = ~df["has_sidewalk"]
    df["blockage"] = df["has_cone"] | df["has_temp_barrier"]
    df["crossing"] = df["has_crosswalk"] | df["has_crosswalk_plain"] | df["has_ped_signal"]
    df["crossing_no_cut"] = df["crossing"] & ~df["has_curb_cut"]
    df["crossing_ramp"] = df["crossing"] & df["has_curb_cut"]
    df["noramp_only"] = df["crossing_no_cut"] & ~df["gap"]  # so each image counts once
    df["mapillary_url"] = "https://www.mapillary.com/app/?pKey=" + df["id"]
    df["zone"] = np.where(df["lat"] >= ZONE_SPLIT_LAT, "North",
                          np.where(df["lon"] < ZONE_SPLIT_LON, "Southwest", "Southeast"))

    # Rebuild capture sequences (Mapillary images come in ordered runs along a street)
    df = df.sort_values("captured_at").reset_index(drop=True)
    dt = df["captured_at"].diff().dt.total_seconds()
    step = haversine_m(df["lat"].shift(), df["lon"].shift(), df["lat"], df["lon"])
    new_seq = dt.isna() | (dt > SEQ_MAX_GAP_S) | (step > SEQ_MAX_STEP_M)
    df["seq"] = new_seq.cumsum()
    df["step_m"] = np.where(new_seq, 0.0, step)
    df["cum_m"] = df.groupby("seq")["step_m"].cumsum()
    return df


@st.cache_data
def find_runs(df: pd.DataFrame, short_max: float, long_min: float):
    """For each issue flag, group consecutive flagged images in the same sequence into runs.

    Returns (runs table, per-image columns: gap run class and abrupt-end marker)."""
    spacing = float(np.median(df.loc[df["step_m"] > 0, "step_m"])) if (df["step_m"] > 0).any() else 10.0
    runs, img = [], pd.DataFrame(index=df.index)
    img["gap_run_class"] = ""
    img["gap_run_m"] = 0.0
    img["abrupt_end"] = False
    for name, (col, _, _) in ISSUES.items():
        flag = df[col]
        change = (flag != flag.shift()) | (df["seq"] != df["seq"].shift())
        run_id = change.cumsum()
        g = df.assign(_i=df.index)[flag].groupby(run_id[flag])
        r = pd.DataFrame({
            "images": g.size(),
            "length_m": g["cum_m"].max() - g["cum_m"].min() + spacing,
            "first_idx": g["_i"].min(),
        })
        r["issue"] = name
        r["class"] = np.select([r["length_m"] <= short_max, r["length_m"] >= long_min],
                               ["Short", "Long"], "Medium")
        runs.append(r)
        if col == "gap":
            cls = run_id[flag].map(r["class"])
            img.loc[flag, "gap_run_class"] = cls
            img.loc[flag, "gap_run_m"] = run_id[flag].map(r["length_m"])
            # Abrupt end: a sidewalk image in the same sequence directly before a medium/long gap run
            for idx in r.loc[r["class"] != "Short", "first_idx"]:
                prev = idx - 1
                if prev in df.index and df.at[prev, "seq"] == df.at[idx, "seq"] and df.at[prev, "has_sidewalk"]:
                    img.at[idx, "abrupt_end"] = True
    runs = pd.concat(runs, ignore_index=True)
    return runs, img, spacing


def col_label(i: int) -> str:
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def grid_spec(df: pd.DataFrame, block_m: int):
    lat0, lon0 = df["lat"].min(), df["lon"].min()
    dlat = block_m / 111_320
    dlon = block_m / (111_320 * math.cos(math.radians(df["lat"].mean())))
    return lat0, lon0, dlat, dlon


def assign_blocks(df: pd.DataFrame, spec) -> pd.DataFrame:
    lat0, lon0, dlat, dlon = spec
    out = df.copy()
    out["bcol"] = ((out["lon"] - lon0) // dlon).astype(int)
    out["brow"] = ((out["lat"] - lat0) // dlat).astype(int)
    out["block"] = [f"{col_label(c)}{r + 1}" for c, r in zip(out["bcol"], out["brow"])]
    return out


def all_cells(spec, ncol, nrow) -> pd.DataFrame:
    lat0, lon0, dlat, dlon = spec
    cells = [(c, r) for c in range(ncol) for r in range(nrow)]
    t = pd.DataFrame(cells, columns=["bcol", "brow"])
    t["block"] = [f"{col_label(c)}{r + 1}" for c, r in cells]
    t["lon"] = lon0 + (t["bcol"] + 0.5) * dlon
    t["lat"] = lat0 + (t["brow"] + 0.5) * dlat
    return t


def cell_polygon(spec, c, r):
    lat0, lon0, dlat, dlon = spec
    x0, y0 = lon0 + c * dlon, lat0 + r * dlat
    return [[x0, y0], [x0 + dlon, y0], [x0 + dlon, y0 + dlat], [x0, y0 + dlat], [x0, y0]]


def block_table(scored: pd.DataFrame, cells: pd.DataFrame, min_images: int, gap_thr: float) -> pd.DataFrame:
    g = scored.groupby("block").agg(
        images=("id", "size"),
        newest_year=("year", "max"),
        median_age=("age_years", "median"),
        zone=("zone", lambda z: z.mode().iat[0]),
        gap_n=("gap", "sum"),
        noramp_only_n=("noramp_only", "sum"),
        crossing_n=("crossing", "sum"),
        ramp_n=("crossing_ramp", "sum"),
        no_ramp_n=("crossing_no_cut", "sum"),
        blockage_n=("blockage", "sum"),
        abrupt_n=("abrupt_end", "sum"),
        long_gap_n=("is_long_gap", "sum"),
        short_gap_n=("is_short_gap", "sum"),
    ).reset_index()
    b = cells.merge(g, on="block", how="left")
    b["images"] = b["images"].fillna(0).astype(int)
    for c in [c for c in b.columns if c.endswith("_n")]:
        b[c] = b[c].fillna(0).astype(int)
    n = b["images"].replace(0, np.nan)
    b["gap_share"] = (b["gap_n"] / n * 100).fillna(0)
    b["noramp_share"] = (b["noramp_only_n"] / n * 100).fillna(0)
    b["issue_share"] = b["gap_share"] + b["noramp_share"]
    b["well_covered"] = b["images"] >= min_images
    b["status"] = np.select(
        [b["images"] == 0, ~b["well_covered"],
         (b["gap_share"] >= gap_thr) & (b["abrupt_n"] > 0), b["gap_share"] >= gap_thr],
        ["No imagery", "Too few images", "Possible abrupt end", "Possible gap"],
        "Sidewalk detected",
    )
    return b


@st.cache_data(show_spinner=False)
def mapillary_thumb(image_id: str, token: str):
    try:
        r = requests.get(f"https://graph.mapillary.com/{image_id}",
                         params={"fields": "thumb_1024_url", "access_token": token}, timeout=8)
        return r.json().get("thumb_1024_url") if r.ok else None
    except requests.RequestException:
        return None


def selected_points(event):
    if event is None:
        return []
    try:
        return event.selection.points or []
    except AttributeError:
        try:
            return event["selection"]["points"] or []
        except (KeyError, TypeError):
            return []


def blocks_from_points(points):
    """Choropleth points carry the block in 'location'; every other trace puts the block first in customdata."""
    out = []
    for p in points:
        cd = p.get("customdata")
        if p.get("location"):
            out.append(p["location"])
        elif isinstance(cd, (list, tuple)) and cd:
            out.append(str(cd[0]))
        elif isinstance(cd, str):
            out.append(cd)
    return out


def consume_click(key: str):
    """If the chart with this key has a new selection since last run, return the clicked block."""
    pts = selected_points(st.session_state.get(key))
    sig = str([(p.get("location"), p.get("customdata"), p.get("point_index")) for p in pts])
    last = st.session_state.get(f"_sig_{key}")
    st.session_state[f"_sig_{key}"] = sig
    if pts and sig != last:
        bl = blocks_from_points(pts)
        img_ids = [str(p["customdata"][1])[4:] for p in pts
                   if isinstance(p.get("customdata"), (list, tuple)) and len(p["customdata"]) > 1
                   and str(p["customdata"][1]).startswith("img:")]
        return (bl[0] if bl else None), (img_ids[0] if img_ids else None)
    return None, None


def show_photo(r, token):
    st.markdown(f"**{r['captured_at']:%b %d, %Y}** · " +
                (", ".join(n for n, (c, _, _) in ISSUES.items() if r[c]) or "no issue flagged"))
    if token:
        url = mapillary_thumb(r["id"], token)
        if url:
            st.image(url, caption="© Mapillary contributors, CC BY-SA")
        else:
            st.caption("Couldn't fetch the photo with that token.")
    st.link_button("Open on Mapillary", r["mapillary_url"])


def apply_editor_edits(df: pd.DataFrame, ed) -> pd.DataFrame:
    """Rebuild the edited exposure table from st.data_editor's stored edits (so it can be used before the editor draws)."""
    out = df.copy()
    if not ed:
        return out
    for i, changes in ed.get("edited_rows", {}).items():
        for c, v in changes.items():
            out.at[int(i), c] = v
    out = out.drop(index=[i for i in ed.get("deleted_rows", []) if i in out.index])
    added = [r for r in ed.get("added_rows", []) if r]
    if added:
        out = pd.concat([out, pd.DataFrame(added)], ignore_index=True)
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
    out["name"] = out["name"].fillna("Unnamed point").astype(str)
    return out.dropna(subset=["lat", "lon"]).reset_index(drop=True)


def pr(pred: pd.Series, true: pd.Series):
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    p = tp / (tp + fp) * 100 if tp + fp else np.nan
    r = tp / (tp + fn) * 100 if tp + fn else np.nan
    return p, r, int(true.sum())


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.title("Controls")
uploaded = st.sidebar.file_uploader("Image summary CSV", type="csv", help="Defaults to image_summary.csv next to app.py")
data_path = next((p for p in DATA_FILES if p.exists()), None)
if uploaded is not None:
    raw = load_data(uploaded)
elif data_path is not None:
    raw = load_data(data_path)
else:
    st.info("Upload **image_summary.csv** in the sidebar to start.")
    st.stop()

st.sidebar.subheader("Filters")
years = sorted(raw["year"].unique())
pick_years = st.sidebar.multiselect("Capture years", years, default=years)
pick_zones = st.sidebar.multiselect("Zones", ZONES, default=ZONES,
                                    help="Approximate: North of ~Dean Keeton; south half split east/west.")
st.sidebar.subheader("Blocks")
block_m = st.sidebar.slider("Block size (metres)", 50, 300, 110, step=10)
min_images = st.sidebar.slider("Minimum images per block", 1, 50, 10,
                               help="Blocks with fewer images are greyed out and not ranked.")
gap_thr = st.sidebar.slider("'Possible gap' if ≥ this % of images show no sidewalk", 5, 80, 30, step=5)
st.sidebar.subheader("Break length (Step 4)")
short_max = st.sidebar.slider("Short break: up to (m)", 5, 50, 20, step=5)
long_min = st.sidebar.slider("Long break: at least (m)", 30, 200, 60, step=10)
if long_min <= short_max:
    long_min = short_max + 10
st.sidebar.subheader("Street photos (optional)")
token = st.sidebar.text_input("Mapillary client token", type="password",
                              help="Free from mapillary.com/dashboard/developers. Shows photos for clicked blocks/dots.")

if not pick_years or not pick_zones:
    st.warning("Pick at least one capture year and one zone in the sidebar.")
    st.stop()

# --------------------------------------------------------------------------
# Build everything
# --------------------------------------------------------------------------
runs_all, img_cols, spacing = find_runs(raw, short_max, long_min)
full = raw.join(img_cols)
full["is_long_gap"] = full["gap_run_class"].eq("Long")
full["is_short_gap"] = full["gap"] & ~full["is_long_gap"]
in_view = full["year"].isin(pick_years) & full["zone"].isin(pick_zones)
base = full[in_view].copy()
if base.empty:
    st.warning("No images match the filters.")
    st.stop()

spec = grid_spec(full, block_m)  # grid fixed on the full extent so labels don't move with filters
scored = assign_blocks(base, spec)
full_b = assign_blocks(full, spec)
cells = all_cells(spec, int(full_b["bcol"].max()) + 1, int(full_b["brow"].max()) + 1)
blocks = block_table(scored, cells, min_images, gap_thr)
has_img = blocks[blocks["images"] > 0]
ranked = blocks[blocks["well_covered"]].copy()
runs = runs_all[runs_all["first_idx"].isin(base.index)]
xing = int(base["crossing"].sum())

# ---- focus handling for linked views (read clicks from last run before drawing anything)
for key in ("main_map", "need_bar", "tradeoff", "prio_table"):
    if key == "prio_table":
        state = st.session_state.get(key)
        rows = []
        try:
            rows = state.selection.rows
        except AttributeError:
            try:
                rows = state["selection"]["rows"]
            except (KeyError, TypeError):
                rows = []
        sig = str(rows)
        if rows and sig != st.session_state.get("_sig_prio"):
            tbl = st.session_state.get("_prio_blocks", [])
            if rows[0] < len(tbl):
                st.session_state["focus_block"] = tbl[rows[0]]
                st.session_state["focus_image"] = None
        st.session_state["_sig_prio"] = sig
        continue
    blk, im = consume_click(key)
    if blk:
        st.session_state["focus_block"] = blk
        st.session_state["focus_image"] = im
focus_options = ["(none)"] + sorted(has_img["block"], key=lambda s: (len(s), s))
if st.session_state.get("focus_block") not in focus_options:
    st.session_state["focus_block"] = "(none)"

# --------------------------------------------------------------------------
# Step 5 inputs are needed by the map (labels) so compute the scoring here; controls live in Step 5.
# --------------------------------------------------------------------------
w_long = st.session_state.get("w_long", 3)
w_gap = st.session_state.get("w_gap", 2)
w_ramp = st.session_state.get("w_ramp", 3)
alpha = st.session_state.get("alpha", 0.5)
decay = st.session_state.get("decay", 250)
exposure_pts = apply_editor_edits(DEFAULT_EXPOSURE, st.session_state.get("expo_editor"))
cost_ramp = st.session_state.get("cost_ramp", 8000)
cost_m = st.session_state.get("cost_m", 300)
top_pct = st.session_state.get("top_pct", 25)


def score_blocks(b: pd.DataFrame) -> pd.DataFrame:
    b = b.copy()
    n = b["images"].replace(0, np.nan)
    # mean severity per image (each image counted once): long gap > short gap > no-ramp crossing
    b["severity"] = ((w_long * b["long_gap_n"] + w_gap * b["short_gap_n"] + w_ramp * b["noramp_only_n"]) / n).fillna(0)
    pts = exposure_pts.dropna(subset=["lat", "lon"])
    if len(pts):
        d = haversine_m(b["lat"].to_numpy()[:, None], b["lon"].to_numpy()[:, None],
                        pts["lat"].to_numpy()[None, :], pts["lon"].to_numpy()[None, :])
        b["nearest_m"] = d.min(axis=1)
        b["nearest_pt"] = pts["name"].to_numpy()[d.argmin(axis=1)]
        b["exposure"] = np.exp(-b["nearest_m"] / decay)
    else:
        b["nearest_m"], b["nearest_pt"], b["exposure"] = np.nan, "", 1.0
    b["need"] = b["severity"] * (1 - alpha + alpha * b["exposure"])
    b["tier"] = np.select([b["long_gap_n"] > 0, b["short_gap_n"] > 0, b["noramp_only_n"] > 0], [3, 2, 1], 0)
    b["tier_name"] = b["tier"].map(TIER_NAMES)
    gap_m = (b["long_gap_n"] + b["short_gap_n"]) * spacing
    ramps = np.ceil(b["noramp_only_n"] / 3)  # ~3 consecutive images per crossing
    b["est_cost"] = gap_m * cost_m + ramps * cost_ramp
    cutoff = b.loc[b["need"] > 0, "need"].quantile(1 - top_pct / 100) if (b["need"] > 0).any() else np.inf
    b["top_need"] = (b["need"] >= cutoff) & (b["need"] > 0)
    b["action"] = np.select(
        [b["tier"] == 0, b["top_need"] & b["tier"].isin([1, 2]), b["top_need"] & (b["tier"] == 3)],
        ["No action", "Fix first (quick win)", "Plan & fund (big project)"], "Later / monitor")
    return b.sort_values(["need", "images"], ascending=False)


ranked = score_blocks(ranked)
focus = st.session_state.get("focus_block", "(none)")

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("West Campus sidewalks: which blocks should the City fix first?")
st.markdown(
    "**For:** City of Austin sidewalk/ADA planners with a limited budget. "
    "**Decision:** which West Campus blocks get sidewalk or ramp work this cycle. "
    "Read the six steps top to bottom: *trust → issues → where → how big → who's affected → what to fix first.* "
    "Click any block, bar, dot or table row to focus that block across all views."
)
fix_first = ranked[ranked["action"] == "Fix first (quick win)"]
plan_fund = ranked[ranked["action"] == "Plan & fund (big project)"]
k = st.columns(5)
k[0].metric("Images analyzed", f"{len(base):,}")
k[1].metric("Newest imagery", f"{int(base['year'].max())}", f"{TODAY.year - int(base['year'].max())} yrs old",
            delta_color="off")
k[2].metric("Images with no sidewalk", f"{base['gap'].mean():.0%}")
k[3].metric("Blocks to fix first", f"{len(fix_first)}")
k[4].metric("Blocks to plan & fund", f"{len(plan_fund)}")

# ==========================================================================
# STEP 1 · Orient: trust
# ==========================================================================
cov = has_img.groupby("zone").agg(blocks=("block", "size"), well=("well_covered", "sum")).reset_index()
cov_img = base.groupby("zone").agg(images=("id", "size"), median_age=("age_years", "median"),
                                   newest=("year", "max")).reset_index()
cov = cov_img.merge(cov, on="zone", how="left")
cov["% blocks well covered"] = cov["well"] / cov["blocks"] * 100
weak_zone = cov.sort_values("% blocks well covered").iloc[0]
med_age = base["age_years"].median()

with st.container(border=True):
    st.subheader(f"Step 1 · Data covers {len(has_img)} blocks, but imagery is about {med_age:.0f} years old: "
                 f"treat flags as leads to field-check")
    st.caption("ORIENT · Can I trust the data? Where is coverage thin, how recent is it, and how accurate is the detector?")
    c1, c2, c3 = st.columns([1.1, 1.1, 1])
    with c1:
        by_year = base.groupby(["year", "zone"]).size().reset_index(name="images")
        yfig = px.bar(by_year, x="year", y="images", color="zone", height=280,
                      title="Images by capture year and zone",
                      labels={"year": "Capture year", "images": "Images", "zone": ""},
                      color_discrete_sequence=["#2f6fdf", "#7fa8ec", "#c2d4f6"])
        yfig.update_xaxes(type="category", categoryorder="category ascending")
        yfig.update_layout(margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=1.0, x=0.45))
        st.plotly_chart(yfig, width="stretch")
    with c2:
        st.markdown("**Coverage and recency by zone**")
        st.dataframe(
            cov[["zone", "images", "blocks", "% blocks well covered", "median_age", "newest"]].rename(columns={
                "zone": "Zone", "images": "Images", "blocks": "Blocks with images",
                "median_age": "Median data age (yrs)", "newest": "Newest year"}),
            hide_index=True, width="stretch",
            column_config={"% blocks well covered": st.column_config.ProgressColumn(
                format="%.0f%%", min_value=0, max_value=100),
                "Median data age (yrs)": st.column_config.NumberColumn(format="%.1f")})
        st.caption(f"Weakest coverage: **{weak_zone['zone']}** "
                   f"({weak_zone['% blocks well covered']:.0f}% of blocks have ≥ {min_images} images). "
                   f"Sidewalks built or removed after {int(base['year'].max())} won't show.")
    with c3:
        labels_file = st.file_uploader("Hand-labeled sample (CSV: id, sidewalk, curb_cut, blockage as true/false)",
                                       type="csv", key="labels")
        if labels_file is not None:
            lab = pd.read_csv(labels_file, dtype={"id": str})
            for c in ("sidewalk", "curb_cut", "blockage"):
                lab["true_" + c] = lab[c].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])
            m = lab[["id", "true_sidewalk", "true_curb_cut", "true_blockage"]].merge(raw, on="id", how="inner")
            rows = []
            for name, pred, true in [("No sidewalk", m["gap"], ~m["true_sidewalk"]),
                                     ("Ramp", m["has_curb_cut"], m["true_curb_cut"]),
                                     ("Cone / barrier", m["blockage"], m["true_blockage"])]:
                p, r, n = pr(pred, true)
                rows += [{"flag": name, "metric": "Precision", "value": p}, {"flag": name, "metric": "Recall", "value": r}]
            val = pd.DataFrame(rows)
            vtitle = f"Detector accuracy (n = {len(m)} hand-labeled)"
        else:
            val = pd.DataFrame({"flag": ["No sidewalk", "No sidewalk", "Ramp", "Ramp", "Cone / barrier", "Cone / barrier"],
                                "metric": ["Precision", "Recall"] * 3, "value": [95, 93, 95, 97, 78, 76]})
            vtitle = "Detector accuracy (PLACEHOLDER)"
        vfig = px.bar(val, x="value", y="flag", color="metric", barmode="group", orientation="h", height=210,
                      title=vtitle, range_x=[0, 100], text=val["value"].map(lambda v: f"{v:.0f}%" if pd.notna(v) else "n/a"),
                      color_discrete_map={"Precision": "#5b6b7f", "Recall": "#a9b4c2"},
                      labels={"value": "%", "flag": "", "metric": ""})
        vfig.update_layout(margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(vfig, width="stretch")
        sample = pd.concat([g.sample(min(len(g), 50), random_state=1) for _, g in raw.groupby("gap")])
        st.download_button("Download 100 images to hand-label",
                           sample[["id", "mapillary_url"]].assign(sidewalk="", curb_cut="", blockage="").to_csv(index=False),
                           "label_sample.csv", "text/csv")

# ==========================================================================
# STEP 2 · Orient: what issues, how big
# ==========================================================================
rates = pd.DataFrame({
    "issue": list(ISSUES),
    "share": [base["gap"].mean() * 100,
              base["crossing_no_cut"].sum() / xing * 100 if xing else 0.0,
              base["blockage"].mean() * 100],
    "count": [int(base["gap"].sum()), int(base["crossing_no_cut"].sum()), int(base["blockage"].sum())],
    "out of": ["all images", "images showing a crossing", "all images"],
})
top_issue = rates.sort_values("share", ascending=False).iloc[0]
zone_rates = base.groupby("zone").agg(
    **{"No sidewalk detected": ("gap", "mean"), "Cone or barrier": ("blockage", "mean")}).mul(100)
zx = base[base["crossing"]].groupby("zone")["crossing_no_cut"].mean().mul(100).rename("Crossing without ramp")
zone_rates = zone_rates.join(zx).reset_index().melt(id_vars="zone", var_name="issue", value_name="share")
worst_zone = zone_rates[zone_rates["issue"] == "No sidewalk detected"].sort_values("share").iloc[-1]

with st.container(border=True):
    st.subheader(f"Step 2 · {rates.at[0, 'share']:.0f}% of images show no sidewalk and {rates.at[1, 'share']:.0f}% of "
                 f"crossings show no ramp; {worst_zone['zone']} has the most missing sidewalk")
    st.caption("ORIENT · What kinds of issues are there and how big are they? Rates, not raw counts, "
               "so heavily photographed areas don't look worse.")
    c1, c2 = st.columns(2)
    with c1:
        measure = st.radio("Show", ["Rate (%)", "Raw count"], horizontal=True, key="rate_mode")
        xcol = "share" if measure == "Rate (%)" else "count"
        rr = rates.sort_values(xcol)
        rfig = px.bar(rr, x=xcol, y="issue", orientation="h", color="issue", color_discrete_map=ISSUE_COLORS,
                      text=rr[xcol].map("{:.1f}%".format if xcol == "share" else "{:,}".format),
                      hover_data={"out of": True, "issue": False},
                      labels={"share": "% of images", "count": "Images", "issue": ""}, height=260,
                      title="Most common sidewalk issues, West Campus")
        rfig.update_layout(margin=dict(l=0, r=0, t=40, b=0), showlegend=False)
        st.plotly_chart(rfig, width="stretch")
    with c2:
        zfig = px.bar(zone_rates, x="zone", y="share", color="issue", barmode="group", height=300,
                      color_discrete_map=ISSUE_COLORS, category_orders={"zone": ZONES, "issue": list(ISSUES)},
                      title="Issue rate by zone", labels={"share": "% of images (ramp: % of crossings)", "zone": "", "issue": ""})
        zfig.update_layout(margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(zfig, width="stretch")
    st.caption("“Crossing without ramp” is out of images showing a crosswalk or pedestrian signal. "
               "A missing detection can mean a sidewalk or ramp hidden by cars, trees or camera angle.")

# ==========================================================================
# STEP 3 · Diagnose: where
# ==========================================================================
status_counts = has_img["status"].value_counts()
n_gap_blocks = int(status_counts.get("Possible gap", 0) + status_counts.get("Possible abrupt end", 0))

with st.container(border=True):
    st.subheader(f"Step 3 · {n_gap_blocks} blocks show a possible sidewalk gap "
                 f"({int(status_counts.get('Possible abrupt end', 0))} where the sidewalk stops abruptly)")
    st.caption("DIAGNOSE · Where are the problems? Blocks are colored by status; grey means too few images "
               "and very light means no imagery at all (not the same as no sidewalk). Click a block or dot for details and photos.")
    o = st.columns(5)
    show_dots = [name for i, name in enumerate(ISSUES)
                 if o[i].checkbox(f"Dots: {name}", value=(i == 1), key=f"dots_{i}")]
    show_expo = o[3].checkbox("Bus stops / entrances", value=True)
    label_top = o[4].checkbox("Label top-10 need blocks", value=True)

    map_col, side_col = st.columns([3, 1.25], gap="medium")
    with map_col:
        mb = blocks.copy()
        geo = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "id": r.block, "properties": {},
             "geometry": {"type": "Polygon", "coordinates": [cell_polygon(spec, r.bcol, r.brow)]}}
            for r in mb.itertuples()]}
        mb["gap %"] = mb["gap_share"].round(0)
        fig = px.choropleth_map(
            mb, geojson=geo, locations="block", color="status", color_discrete_map=STATUS_COLORS,
            category_orders={"status": list(STATUS_COLORS)}, opacity=0.55,
            hover_name="block", hover_data={"status": True, "images": True, "gap %": True, "crossing_n": True, "block": False},
            center={"lat": full["lat"].mean(), "lon": full["lon"].mean()}, zoom=14.4, height=620, map_style=MAP_STYLE,
        )
        fig.update_traces(marker_line_width=0.3, marker_line_color="white", selector=dict(type="choroplethmap"))
        sc = assign_blocks(base, spec)
        for name in show_dots:
            col, colr, (dla, dlo) = ISSUES[name]
            p = sc[sc[col]]
            fig.add_trace(go.Scattermap(
                lat=p["lat"] + dla, lon=p["lon"] + dlo, mode="markers", name=name,
                marker=dict(size=7, color=colr, opacity=0.85), customdata=np.stack([p["block"], "img:" + p["id"]], axis=1),
                hovertemplate=f"{name}<br>Block %{{customdata[0]}}<extra></extra>"))
        if show_expo and len(exposure_pts):
            ep = exposure_pts.dropna(subset=["lat", "lon"])
            fig.add_trace(go.Scattermap(lat=ep["lat"], lon=ep["lon"], mode="markers+text", name="Bus stop / entrance",
                                        marker=dict(size=13, color="#111111"), text=["★"] * len(ep),
                                        hovertext=ep["name"], hoverinfo="text", textfont=dict(color="white", size=9)))
        if label_top:
            t10 = ranked.head(10)
            fig.add_trace(go.Scattermap(lat=t10["lat"], lon=t10["lon"], mode="text", text=t10["block"],
                                        textfont=dict(size=14, color="#111111"), hoverinfo="skip", showlegend=False))
        if focus != "(none)":
            fr = cells[cells["block"] == focus]
            if len(fr):
                poly = np.array(cell_polygon(spec, int(fr.bcol.iat[0]), int(fr.brow.iat[0])))
                fig.add_trace(go.Scattermap(lon=poly[:, 0], lat=poly[:, 1], mode="lines", name=f"Focus: {focus}",
                                            line=dict(width=4, color="#0d47a1"), hoverinfo="skip"))
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.02, x=0, title=""))
        st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="main_map")

    with side_col:
        st.selectbox("Focused block", focus_options, key="focus_block")
        focus = st.session_state["focus_block"]
        if focus == "(none)":
            st.info("Click a block on the map (or a bar / dot / row below) to see its numbers, "
                    "rank and example photos here.")
        else:
            b = blocks[blocks["block"] == focus].iloc[0]
            rk = ranked.reset_index(drop=True)
            rrow = rk[rk["block"] == focus]
            st.markdown(f"### Block {focus}")
            st.markdown(f"**{b['status']}** · {b['zone']} · {b['images']} images · newest {int(b['newest_year'])}")
            m1, m2 = st.columns(2)
            m1.metric("No sidewalk", f"{b['gap_share']:.0f}%")
            m2.metric("Crossings w/o ramp", f"{int(b['no_ramp_n'])} of {int(b['crossing_n'])}")
            if len(rrow):
                rr_ = rrow.iloc[0]
                st.markdown(f"**Need rank:** #{rrow.index[0] + 1} of {len(rk)} · score {rr_['need']:.2f}  \n"
                            f"**Effort:** {rr_['tier_name']}  \n**Action:** {rr_['action']}  \n"
                            f"**Est. cost:** ${rr_['est_cost']:,.0f} · nearest {rr_['nearest_pt']} "
                            f"({rr_['nearest_m']:.0f} m)")
            else:
                st.caption(f"Not ranked: fewer than {min_images} images.")
            imgs = sc[sc["block"] == focus]
            fi = st.session_state.get("focus_image")
            if fi and fi in set(imgs["id"]):
                st.markdown("**Clicked image**")
                show_photo(imgs[imgs["id"] == fi].iloc[0], token)
            flagged = imgs[imgs["gap"] | imgs["crossing_no_cut"]].head(3)
            if len(flagged):
                with st.expander(f"Example flagged photos ({len(flagged)})", expanded=True):
                    for _, r in flagged.iterrows():
                        show_photo(r, token)
            if not token:
                st.caption("Add a Mapillary token in the sidebar to show photos inline.")
        st.caption("Imagery © Mapillary contributors, CC BY-SA.")

# ==========================================================================
# STEP 4 · Explain: isolated spots or long breaks?
# ==========================================================================
gr = runs[runs["issue"] == "No sidewalk detected"]
short_share = (gr["class"] == "Short").mean() * 100 if len(gr) else 0
long_m_share = gr.loc[gr["class"] == "Long", "length_m"].sum() / gr["length_m"].sum() * 100 if len(gr) else 0

with st.container(border=True):
    st.subheader(f"Step 4 · {short_share:.0f}% of no-sidewalk breaks are short spots, "
                 f"but long breaks make up {long_m_share:.0f}% of missing length")
    st.caption("EXPLAIN · Are problems isolated spots (spot repairs) or long continuous breaks (corridor projects)? "
               f"Consecutive flagged images along a capture sequence form one break. Short ≤ {short_max} m, "
               f"long ≥ {long_min} m (sidebar). Images are about {spacing:.0f} m apart.")
    c1, c2 = st.columns([2, 1])
    with c1:
        rl_mode = st.radio("Measure", ["Number of breaks", "Total length (m)"], horizontal=True, key="rl_mode")
        rl_issues = st.multiselect("Issue types", list(ISSUES), default=list(ISSUES)[:2], key="rl_issues")
        agg = runs[runs["issue"].isin(rl_issues)].groupby(["class", "issue"]).agg(
            breaks=("images", "size"), metres=("length_m", "sum")).reset_index()
        ycol = "breaks" if rl_mode == "Number of breaks" else "metres"
        hfig = px.bar(agg, x="class", y=ycol, color="issue", barmode="group", color_discrete_map=ISSUE_COLORS,
                      category_orders={"class": ["Short", "Medium", "Long"], "issue": list(ISSUES)}, height=320,
                      labels={"class": "Break length", "breaks": "Number of breaks", "metres": "Total metres", "issue": ""},
                      title="Problem run length: short, medium and long breaks")
        hfig.update_layout(margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(hfig, width="stretch")
    with c2:
        st.markdown("**Hypothesis (to test):** most breaks are short, with a minority of long ones.")
        verdict = "supported" if short_share >= 50 else "not supported"
        st.markdown(f"**Result:** {verdict} · {short_share:.0f}% of no-sidewalk breaks are short.")
        cls = gr["class"].value_counts().reindex(["Short", "Medium", "Long"]).fillna(0).astype(int)
        st.dataframe(pd.DataFrame({"Breaks": cls, "Total m": gr.groupby("class")["length_m"].sum()
                                   .reindex(cls.index).fillna(0).round(0).astype(int)}), width="stretch")
        st.caption("What this means: short breaks → spot repairs (Tier 2). Long breaks → new sidewalk segment "
                   "(Tier 3), used in Step 6. Ramp problems are almost always single spots (Tier 1). "
                   "Caveat: a long run can also be a camera angle that never shows the sidewalk.")

# ==========================================================================
# STEP 5 · Compare: which gaps matter most to people?
# ==========================================================================
with st.container(border=True):
    top1 = ranked.iloc[0] if len(ranked) else None
    st.subheader(f"Step 5 · Block {top1['block']} ranks highest on need "
                 f"({top1['nearest_m']:.0f} m from {top1['nearest_pt'].split(' (')[0]})"
                 if top1 is not None else "Step 5 · No blocks to rank")
    st.caption("COMPARE · Which flagged blocks are worst *and* near where most people walk? "
               "Need = issue severity × exposure. Weights are judgment calls; adjust them and watch the ranking change.")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**ASSUMPTION · Severity weights (0–3)**")
        st.slider("Long missing stretch", 0, 3, 3, key="w_long")
        st.slider("Short / medium gap", 0, 3, 2, key="w_gap")
        st.slider("Crossing without ramp", 0, 3, 3, key="w_ramp")
        st.markdown("**Exposure**")
        st.slider("How much exposure matters (0 = issues only, 1 = full product)", 0.0, 1.0, 0.5, 0.1, key="alpha")
        st.slider("Exposure fades over (m)", 100, 800, 250, 50, key="decay")
        with st.expander("PLACEHOLDER · Bus stops & campus entrances (editable)"):
            st.caption("Approximate positions. Replace with CapMetro GTFS stops and UT entrances; add rows freely.")
            st.data_editor(DEFAULT_EXPOSURE, num_rows="dynamic", hide_index=True, key="expo_editor", width="stretch")
    with c2:
        top_n = st.slider("Blocks shown", 5, 30, 15, key="top_n")
        tb = ranked[ranked["need"] > 0].head(top_n).copy()
        tb["issue part"] = tb["severity"] * (1 - alpha)
        tb["exposure part"] = tb["need"] - tb["issue part"]
        long5 = tb.melt(id_vars=["block", "severity", "exposure", "nearest_pt", "images"],
                        value_vars=["issue part", "exposure part"], var_name="part", value_name="score")
        nfig = px.bar(long5, x="score", y="block", color="part", orientation="h", height=max(320, 24 * top_n),
                      category_orders={"block": tb["block"].tolist()},
                      color_discrete_map={"issue part": C_GAP, "exposure part": "#5c6bc0"},
                      custom_data=["block"],
                      hover_data={"severity": ":.2f", "exposure": ":.2f", "nearest_pt": True, "images": True},
                      labels={"score": "Need score (severity × exposure)", "block": "", "part": ""},
                      title="Ranked need score by block (click a bar to focus)")
        if focus in set(tb["block"]):
            nfig.add_annotation(x=tb.loc[tb["block"] == focus, "need"].iat[0], y=focus, text="◀ focus",
                                showarrow=False, xanchor="left", font=dict(color="#0d47a1"))
        nfig.update_layout(margin=dict(l=0, r=0, t=60, b=0), legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0.5))
        st.plotly_chart(nfig, width="stretch", on_select="rerun", selection_mode="points", key="need_bar")
        st.caption("Severity = average weight per image in the block (each image counted once). "
                   "Exposure = 1 next to a bus stop/entrance, fading with distance. "
                   "Not included: pedestrian counts, residential density.")

# ==========================================================================
# STEP 6 · Evaluate + Decide
# ==========================================================================
with st.container(border=True):
    nf = len(fix_first)
    st.subheader(f"Step 6 · Fix {nf} block{'s' if nf != 1 else ''} first as quick wins "
                 f"(est. \\${fix_first['est_cost'].sum():,.0f}); plan & fund {len(plan_fund)} larger projects "
                 f"(est. \\${plan_fund['est_cost'].sum():,.0f})")
    st.caption("EVALUATE & DECIDE · Among high-need blocks, which are easy wins and which need real investment? "
               "Rule: top need + Tier 1/2 → fix first; top need + Tier 3 → plan & fund; lower need → later.")
    c0 = st.columns(4)
    c0[0].slider("“Top need” = top % of ranked blocks", 5, 60, 25, 5, key="top_pct")
    c0[1].number_input("PLACEHOLDER · $ per curb ramp", 0, 100_000, 8000, 500, key="cost_ramp")
    c0[2].number_input("PLACEHOLDER · $ per metre of sidewalk", 0, 5_000, 300, 25, key="cost_m")
    tier_pick = c0[3].multiselect("Effort tiers", [TIER_NAMES[i] for i in (1, 2, 3)],
                                  default=[TIER_NAMES[i] for i in (1, 2, 3)], key="tier_pick")

    act = ranked[ranked["tier_name"].isin(tier_pick)].copy()
    c1, c2 = st.columns([1, 1.15])
    with c1:
        act["cost_plot"] = act["est_cost"].clip(lower=1000)
        tfig = px.scatter(act, x="cost_plot", y="need", color="action", size="images", log_x=True,
                          color_discrete_map=ACTION_COLORS, custom_data=["block"], height=430,
                          hover_name="block", hover_data={"tier_name": True, "est_cost": ":$,.0f", "cost_plot": False,
                                                          "images": True, "need": ":.2f"},
                          labels={"cost_plot": "Estimated cost (log scale, PLACEHOLDER unit costs)",
                                  "need": "Need score", "action": ""},
                          title="Need vs. cost: top-left = best value")
        if focus in set(act["block"]):
            fr = act[act["block"] == focus]
            tfig.add_trace(go.Scatter(x=fr["cost_plot"], y=fr["need"], mode="markers", showlegend=False,
                                      marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(width=3, color="#0d47a1")),
                                      hoverinfo="skip"))
        tfig.update_layout(margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(tfig, width="stretch", on_select="rerun", selection_mode="points", key="tradeoff")
    with c2:
        act_pick = st.multiselect("Actions", list(ACTION_COLORS)[:3], default=list(ACTION_COLORS)[:2], key="act_pick")
        tbl = act[act["action"].isin(act_pick)].reset_index(drop=True)
        st.session_state["_prio_blocks"] = tbl["block"].tolist()
        show = tbl[["block", "zone", "need", "tier_name", "action", "est_cost", "gap_share", "no_ramp_n",
                    "nearest_pt", "images"]].rename(columns={
            "block": "Block", "zone": "Zone", "need": "Need", "tier_name": "Effort tier", "action": "Action",
            "est_cost": "Est. cost", "gap_share": "No sidewalk %", "no_ramp_n": "No-ramp crossing imgs",
            "nearest_pt": "Nearest stop/entrance", "images": "Images"})
        st.markdown(f"**Priority table** ({len(show)} blocks, click a row to focus)")
        st.dataframe(show, hide_index=True, width="stretch", height=380, key="prio_table",
                     on_select="rerun", selection_mode="single-row",
                     column_config={"Need": st.column_config.ProgressColumn(format="%.2f", min_value=0,
                                                                            max_value=float(ranked["need"].max() or 1)),
                                    "Est. cost": st.column_config.NumberColumn(format="$%,.0f"),
                                    "No sidewalk %": st.column_config.NumberColumn(format="%.0f%%")})
        st.download_button("Download priority list (CSV)", tbl.drop(columns=["bcol", "brow"]).to_csv(index=False),
                           "priority_list.csv", "text/csv")
    st.caption("Limitations: detections are not field-verified; costs use placeholder unit costs and image counts "
               "as a proxy for metres; blocks are grid cells, not street segments; left/right side of the street "
               "is not resolved; cones and barriers are temporary and are mapped but not ranked.")

# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
with st.expander("Definitions, method and data"):
    st.markdown(
        "- **Source:** Mapillary street-level images and object detections (© Mapillary contributors, CC BY-SA), "
        f"{int(raw['year'].min())}–{int(raw['year'].max())}.\n"
        "- **No sidewalk detected:** no sidewalk found in the image (real gap, or hidden by a car, tree or angle).\n"
        "- **Crossing without ramp:** crosswalk or pedestrian signal visible but no curb cut detected.\n"
        "- **Possible abrupt end:** a sidewalk image directly followed by a medium/long run with no sidewalk, in a block "
        "over the gap threshold.\n"
        f"- **Breaks:** images in one capture sequence (≤ {SEQ_MAX_GAP_S} s and ≤ {SEQ_MAX_STEP_M} m apart), "
        "consecutive images with the same flag form one break.\n"
        "- **Need score:** average severity per image × (1 − α + α × exposure), exposure = e^(−distance / fade).\n"
        "- **Effort tier:** Tier 3 if the block has a long no-sidewalk break, Tier 2 if it has shorter gaps, "
        "Tier 1 if only crossings without ramps.\n"
        "- **Blocks:** square grid cells (letter = column west→east, number = row south→north), not street names. "
        "Street names are visible on the map."
    )
    st.dataframe(ranked.drop(columns=["bcol", "brow"]), hide_index=True, width="stretch", height=300)
