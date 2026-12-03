"""
West Campus Sidewalk Inspection Planner — merged dashboard
===========================================================

Run it:
    pip install streamlit pandas numpy plotly requests
    streamlit run app.py

Put image_summary.csv (or Image_Summary.csv) and CapMetro's stops.txt next to this file, or upload them
from the page if missing. Without stops.txt the exposure score uses distance to campus only.

USER      A City of Austin sidewalk-program planner with a limited number of field-inspection days for West Campus.
DECISION  Which West Campus blocks should the inspection crew visit first this season?

THE STORY: each answer changes what the planner does next
  Part 1 · Orient   Q1  Can I rely on this imagery?                 stacked year bars (by area) next to a coverage table
                    Q2  How much is flagged?                        issue-rate bars
  Part 2 · Locate   Q3  Where are the raw issues?                   plain map: photo dots, bus stops, campus edge
  Part 3 · Explain  Q4  Is the problem worse where people walk?     flagged % by distance to campus and to bus stops
  Part 4 · Decide   Q5  Which blocks should the crew check first?   top-10 need table (clickable) beside a map of the
                                                                    priority blocks
                    Q6  What would repairs cost?                    need vs. estimated cost scatter (top 5 in blue)

NEED SCORE (panel Q5), in plain words
  need = (% of the block's photos showing an issue) x (1 - a + a x exposure)
  exposure = average of two closeness scores, to the nearest bus stop and to the campus edge, each
  1 at the stop / edge and fading in a straight line to 0 at FADE_M metres. a is one slider.
  No severity weights: every flagged photo counts the same.

REPAIR COST (panel Q6), unit prices from TxDOT average low bid prices, Item 531 (sidewalks and curb ramps):
  curb ramp = average of all 26 "CURB RAMPS" items priced per ramp (EA), twelve-month-moving column
  sidewalk  = average of the 5 standard "CONC SIDEWALK(S)" 4"/5"/6" items priced per square yard (SY)
  Source: https://www.dot.state.tx.us/insdtdot/orgchart/cmd/cserve/bidprice/s_0503.htm

STYLE: one highlight color. The answer in each chart is blue, everything else is grey, values are printed on the bars.

Imagery and detections © Mapillary contributors, CC BY-SA. Bus stops: CapMetro GTFS.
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

st.set_page_config(page_title="West Campus Sidewalk Inspection Planner", page_icon="🚶", layout="wide")

# Charts use transparent backgrounds so they match the page. The map basemap follows the page theme too.
# If the automatic detection guesses wrong, set FORCE_THEME to "dark" or "light".
FORCE_THEME = None


def detect_dark() -> bool:
    try:
        t = st.context.theme.type          # newer Streamlit versions
        if t in ("dark", "light"):
            return t == "dark"
    except Exception:
        pass
    try:
        return str(st.get_option("theme.base")).lower() == "dark"
    except Exception:
        return False


DARK = (FORCE_THEME == "dark") if FORCE_THEME else detect_dark()

# --------------------------------------------------------------------------
# Constants (team decisions; change them here)
# --------------------------------------------------------------------------
DATA_FILES = [Path(__file__).parent / n for n in ("image_summary.csv", "Image_Summary.csv")]
STOPS_FILES = [Path(__file__).parent / "stops.txt"]
MAP_STYLE = "carto-darkmatter" if DARK else "carto-positron"
TODAY = datetime.now()

BBOX = (-97.753236, 30.281676, -97.741048, 30.298129)   # min_lon, min_lat, max_lon, max_lat of the download
CAMPUS_EDGE_LON = BBOX[2]     # east edge of the data = Guadalupe St = where campus begins
STOP_BUFFER_M = 300           # keep bus stops this far outside the box, since they still serve blocks inside it
FADE_M = 400                  # exposure fades to zero at this distance (about a 5-minute walk)
TOP_N = 10                    # blocks in the ranking
HOT_SHARE = 50                # a block is "heavily flagged" when this % of its photos show no sidewalk
FIX_N = 5                     # blocks highlighted as "check first" in Q6
ALL_AREAS = "All West Campus"

# Repair unit costs: TxDOT average low bid prices, Item 531, twelve-month-moving average column.
# Curb ramps come in many types (TY 1-22, modified, older item numbers); all per-ramp (EA) prices are averaged.
TXDOT_RAMP_EA = [1360.59, 1416.67, 1700.00, 1900.00, 1435.52, 2149.09, 1545.45, 1150.00, 1200.00,  # 531 20xx
                 1598.61, 1528.38, 1275.26, 1947.83, 1933.96, 1433.75, 2177.90, 1840.10, 2311.67,  # 531 60xx
                 2581.14, 2037.71, 3267.98, 1958.08, 2450.00, 1934.75, 1950.00, 1500.00]
TXDOT_SIDEWALK_SY = [48.38, 61.79, 50.62, 53.06, 51.23]   # CONC SIDEWALK(S): 4", 5", 4", 5", 6"
COST_RAMP = float(np.mean(TXDOT_RAMP_EA))                  # about $1,830 per ramp
COST_SIDEWALK_M2 = float(np.mean(TXDOT_SIDEWALK_SY)) / 0.836127   # $/SY -> $/m2, about $63
SIDEWALK_WIDTH_M = 1.524          # 5 ft, the usual minimum sidewalk width
PHOTO_SPACING_M = 10              # photos in this data are about 10 m apart along a street
PHOTOS_PER_CROSSING = 3           # a crossing usually shows up in about 3 consecutive photos
TXDOT_URL = "https://www.dot.state.tx.us/insdtdot/orgchart/cmd/cserve/bidprice/s_0503.htm"
AREAS = ["Northwest", "Northeast", "Southwest", "Southeast"]

# Colors. Orange / purple = the two issues (same in dots and bars). Blue = block-level shading and priority.
C_GAP, C_RAMP, C_STOP = "#E69F00", "#CC79A7", "#009E73"
HI, HI_DARK, LO, LO_LIGHT, C_NEUTRAL = "#1a73e8", "#0b3d91", "#a6a6a6", "#e6e6e6", "#6b7280"
TXT_ON_HI, TXT_ON_LO = "#ffffff", "#262626"
C_CAMPUS = "#d1d5db" if DARK else "#4b5563"     # campus edge: the map line and the campus distance bars
C_REF = "#c4c4c4" if DARK else "#555555"         # dashed reference line: dark grey (light grey on a dark page)
AXIS_LINE = "rgba(128,128,128,0.45)"
AREA_COLORS = ["#1a73e8", "#7fb0f2", "#a6a6a6", "#d4d4d4"]   # NW, NE, SW, SE in the stacked year bars
ISSUES = {  # name -> (column, color, small map offset in degrees so overlapping dots stay visible)
    "No sidewalk detected": ("gap", C_GAP, (0.0, 0.0)),
    "Crossing without ramp": ("crossing_no_cut", C_RAMP, (0.00003, 0.00003)),
}


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


def col_label(i: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA (spreadsheet-style column letters)."""
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def grid_spec(df: pd.DataFrame, block_m: int):
    """Grid anchored on the full data extent so block labels don't move when filters change."""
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


def all_cells(spec, ncol: int, nrow: int, lat_mid: float, lon_mid: float) -> pd.DataFrame:
    """Every grid cell (with or without photos). Each cell's area comes from its center, so a block is never split."""
    lat0, lon0, dlat, dlon = spec
    t = pd.DataFrame([(c, r) for c in range(ncol) for r in range(nrow)], columns=["bcol", "brow"])
    t["block"] = [f"{col_label(c)}{r + 1}" for c, r in zip(t["bcol"], t["brow"])]
    t["lon"] = lon0 + (t["bcol"] + 0.5) * dlon
    t["lat"] = lat0 + (t["brow"] + 0.5) * dlat
    ns = np.where(t["lat"] >= lat_mid, "North", "South")
    ew = np.where(t["lon"] < lon_mid, "west", "east")
    t["zone"] = [a + b for a, b in zip(ns, ew)]
    return t


def cell_polygon(spec, c, r):
    lat0, lon0, dlat, dlon = spec
    x0, y0 = lon0 + c * dlon, lat0 + r * dlat
    return [[x0, y0], [x0 + dlon, y0], [x0 + dlon, y0 + dlat], [x0, y0 + dlat], [x0, y0]]


# --------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------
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
    df["crossing"] = df["has_crosswalk"] | df["has_crosswalk_plain"] | df["has_ped_signal"]
    df["crossing_no_cut"] = df["crossing"] & ~df["has_curb_cut"]
    df["crossing_ramp"] = df["crossing"] & df["has_curb_cut"]
    df["noramp_only"] = df["crossing_no_cut"] & ~df["gap"]     # so each photo is counted once
    df["flag"] = df["gap"] | df["crossing_no_cut"]              # photo shows a ranked issue
    df["mapillary_url"] = "https://www.mapillary.com/app/?pKey=" + df["id"]
    return df


@st.cache_data
def load_stops(file):
    """CapMetro GTFS stops.txt -> name, lat, lon for stops inside the data box plus a buffer."""
    s = pd.read_csv(file, dtype=str)
    s["lat"] = pd.to_numeric(s["stop_lat"], errors="coerce")
    s["lon"] = pd.to_numeric(s["stop_lon"], errors="coerce")
    if "location_type" in s:                                    # keep real stops, drop parent stations
        s = s[pd.to_numeric(s["location_type"], errors="coerce").fillna(0) == 0]
    min_lon, min_lat, max_lon, max_lat = BBOX
    lat_mid = (min_lat + max_lat) / 2
    dlat = STOP_BUFFER_M / 111_320
    dlon = STOP_BUFFER_M / (111_320 * math.cos(math.radians(lat_mid)))
    s = s.dropna(subset=["lat", "lon"])
    s = s[s["lat"].between(min_lat - dlat, max_lat + dlat) & s["lon"].between(min_lon - dlon, max_lon + dlon)]
    s = s.rename(columns={"stop_name": "name"})[["name", "lat", "lon"]]
    return s.reset_index(drop=True) if len(s) else None


def block_table(scored: pd.DataFrame, cells: pd.DataFrame, min_images: int) -> pd.DataFrame:
    g = scored.groupby("block").agg(
        images=("id", "size"),
        newest_year=("year", "max"),
        avg_age=("age_years", "mean"),
        flag_n=("flag", "sum"),
        gap_n=("gap", "sum"),
        crossing_n=("crossing", "sum"),
        no_ramp_n=("crossing_no_cut", "sum"),
    ).reset_index()
    b = cells.merge(g, on="block", how="left")
    b["images"] = b["images"].fillna(0).astype(int)
    for c in ("flag_n", "gap_n", "crossing_n", "no_ramp_n"):
        b[c] = b[c].fillna(0).astype(int)
    n = b["images"].replace(0, np.nan)
    b["gap_share"] = (b["gap_n"] / n * 100).fillna(0)
    b["issue_share"] = (b["flag_n"] / n * 100).fillna(0)       # % of the block's photos showing either issue
    b["well_covered"] = b["images"] >= min_images
    return b


def add_exposure(b: pd.DataFrame, stops, fade: float) -> pd.DataFrame:
    """Exposure = average of closeness to the nearest bus stop and to the campus edge (linear fade to 0 at `fade` m)."""
    b = b.copy()
    k_lon = 111_320 * math.cos(math.radians(b["lat"].mean()))
    b["campus_m"] = np.maximum(CAMPUS_EDGE_LON - b["lon"], 0) * k_lon      # east-west distance to the campus edge
    prox_campus = np.clip(1 - b["campus_m"] / fade, 0, 1)
    if stops is not None and len(stops):
        d = haversine_m(b["lat"].to_numpy()[:, None], b["lon"].to_numpy()[:, None],
                        stops["lat"].to_numpy()[None, :], stops["lon"].to_numpy()[None, :])
        b["stop_m"] = d.min(axis=1)
        b["stop_name"] = stops["name"].to_numpy()[d.argmin(axis=1)]
        b["exposure"] = (np.clip(1 - b["stop_m"] / fade, 0, 1) + prox_campus) / 2
    else:
        b["stop_m"], b["stop_name"] = np.nan, ""
        b["exposure"] = prox_campus
    return b


def add_costs(b: pd.DataFrame) -> pd.DataFrame:
    """Rough repair cost if every flag is confirmed: missing sidewalk length + ramps at crossings without one."""
    b = b.copy()
    b["ramps_needed"] = np.ceil(b["no_ramp_n"] / PHOTOS_PER_CROSSING).astype(int)
    b["gap_m"] = b["gap_n"] * PHOTO_SPACING_M
    b["sidewalk_cost"] = b["gap_m"] * SIDEWALK_WIDTH_M * COST_SIDEWALK_M2
    b["ramp_cost"] = b["ramps_needed"] * COST_RAMP
    b["est_cost"] = b["sidewalk_cost"] + b["ramp_cost"]
    return b


def add_need_and_ranks(b: pd.DataFrame, alpha: float) -> pd.DataFrame:
    b = b.copy()
    b["need"] = b["issue_share"] * (1 - alpha + alpha * b["exposure"])
    ok = b[b["well_covered"]]
    by_need = ok.sort_values(["need", "images"], ascending=False)
    by_share = ok.sort_values(["issue_share", "images"], ascending=False)
    b["rank"] = pd.Series(range(1, len(by_need) + 1), index=by_need.index).astype("Int64")
    b["rank_plain"] = pd.Series(range(1, len(by_share) + 1), index=by_share.index).astype("Int64")
    return b


def add_photo_distances(df: pd.DataFrame, stops) -> pd.DataFrame:
    """Per-photo distance (m) to the campus edge (east-west) and to the nearest bus stop."""
    out = df.copy()
    k_lon = 111_320 * math.cos(math.radians(out["lat"].mean()))
    out["campus_m"] = np.maximum(CAMPUS_EDGE_LON - out["lon"], 0) * k_lon
    if stops is not None and len(stops):
        d = haversine_m(out["lat"].to_numpy()[:, None], out["lon"].to_numpy()[:, None],
                        stops["lat"].to_numpy()[None, :], stops["lon"].to_numpy()[None, :])
        out["stop_m"] = d.min(axis=1)
    else:
        out["stop_m"] = np.nan
    return out


def band_rates(df: pd.DataFrame, col: str, edges, labels) -> pd.DataFrame:
    """% of photos flagged in each distance band, with the number of photos in the band."""
    band = pd.cut(df[col], bins=edges, labels=labels, right=False)
    g = df.assign(band=band).groupby("band", observed=False).agg(photos=("id", "size"), rate=("flag", "mean")).reset_index()
    g["rate"] = g["rate"] * 100
    g["band"] = g["band"].astype(str)
    return g


# --------------------------------------------------------------------------
# Photos and click handling
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def mapillary_thumb(image_id: str, token: str):
    try:
        r = requests.get(f"https://graph.mapillary.com/{image_id}",
                         params={"fields": "thumb_1024_url", "access_token": token}, timeout=8)
        return r.json().get("thumb_1024_url") if r.ok else None
    except requests.RequestException:
        return None


def detected_text(r) -> str:
    parts = []
    if r["gap"]:
        parts.append("No sidewalk")
    if r["crossing_no_cut"]:
        parts.append("Crossing without ramp")
    return " + ".join(parts) or "No issue flagged"


def show_photo(r, token):
    st.markdown(f"**{r['captured_at']:%b %d, %Y}** · {detected_text(r)}")
    if token:
        url = mapillary_thumb(r["id"], token)
        if url:
            st.image(url, caption="© Mapillary contributors, CC BY-SA")
        else:
            st.caption("Couldn't fetch the photo with that token.")
    st.link_button("Open on Mapillary", r["mapillary_url"])


def selected_points(state):
    try:
        return state.selection.points or []
    except AttributeError:
        try:
            return state["selection"]["points"] or []
        except (KeyError, TypeError):
            return []


def table_rows(state):
    try:
        return list(state.selection.rows)
    except AttributeError:
        try:
            return list(state["selection"]["rows"])
        except (KeyError, TypeError):
            return []


def block_from_point(p):
    """A clicked map cell carries the block in 'location'; dots and bars carry it in customdata (or the y label)."""
    if p.get("location"):
        return str(p["location"])
    cd = p.get("customdata")
    if isinstance(cd, (list, tuple)) and cd:
        return str(cd[0])
    if isinstance(cd, str):
        return cd
    if isinstance(p.get("y"), str):
        return p["y"].split("·")[-1].strip()
    return None


def set_focus(block, image=None):
    if block:
        st.session_state["focus_block"] = block
        st.session_state["focus_image"] = image


def focus_from_map():
    for p in selected_points(st.session_state.get("main_map")):
        cd = p.get("customdata")
        img = str(cd[1])[4:] if isinstance(cd, (list, tuple)) and len(cd) > 1 and str(cd[1]).startswith("img:") else None
        blk = block_from_point(p)
        if blk:
            set_focus(blk, img)
            return


def focus_from_table():
    """Clicking a row in the Q5 ranking table highlights that block on the map."""
    rows = table_rows(st.session_state.get("prio_table"))
    order = st.session_state.get("_prio_blocks", [])
    if rows and rows[0] < len(order):
        set_focus(order[rows[0]])


# --------------------------------------------------------------------------
# Storytelling helpers
# --------------------------------------------------------------------------
def question(label: str, takeaway: str = "", note: str = "", sub: str = ""):
    """The question in small type, the data-driven answer as the title, an optional sub-header under it."""
    st.markdown(f"<div style='color:{C_NEUTRAL};font-size:0.85rem;font-weight:600;letter-spacing:0.03em'>{label}</div>",
                unsafe_allow_html=True)
    if takeaway:
        st.subheader(takeaway.replace("$", "\\$"))  # escape $ so Streamlit doesn't read it as math
    if sub:
        st.markdown(f"##### {sub}".replace("$", "\\$"))
    if note:
        st.caption(note.replace("$", "\\$"))


def part(n: int, name: str, purpose: str):
    st.markdown(f"### Part {n} · {name}")
    st.caption(purpose)


def tidy(fig, height=None, top=10, title=None, grid_y=False):
    """Clean chart style: bold title in the chart, transparent background, no clutter, grey axis text."""
    fig.update_layout(margin=dict(l=0, r=10, t=(50 if title else top), b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=13), bargap=0.25,
                      **({"title": dict(text=f"<b>{title}</b>", x=0, xanchor="left", font=dict(size=17))}
                         if title else {}),
                      **({"height": height} if height else {}))
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False, ticks="", tickfont=dict(color=C_NEUTRAL),
                     title_font=dict(color=C_NEUTRAL, size=14))
    fig.update_yaxes(showgrid=grid_y, gridcolor="rgba(128,128,128,0.2)", zeroline=False, showline=False, ticks="",
                     tickfont=dict(color=C_NEUTRAL), title_font=dict(color=C_NEUTRAL, size=14))
    return fig


def highlight_hbar(labels, values, fmt, title, xtitle, hover_extra=None, height=None):
    """Horizontal bars sorted largest-first (top), largest in blue, the rest grey, value printed inside the bar end."""
    order = list(np.argsort(values)[::-1])
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]
    hi = [i == 0 for i in range(len(values))]
    fig = go.Figure(go.Bar(
        y=labels, x=values, orientation="h", marker_color=[HI if h else LO for h in hi],
        text=[fmt(v) for v in values], textposition="inside", insidetextanchor="end",
        textfont=dict(color=[TXT_ON_HI if h else TXT_ON_LO for h in hi], size=14),
        customdata=[hover_extra[i] for i in order] if hover_extra else None,
        hovertemplate="%{y}: %{text}" + (" %{customdata}" if hover_extra else "") + "<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=14))
    fig.update_xaxes(title=xtitle, rangemode="tozero")
    return tidy(fig, height or 90 + 75 * len(values), title=title)


def style_map(fig, height: int, legend_px: int, ui: str, clickable: bool = False):
    """Legend sits in a strip ABOVE the map (not on it). The strip is transparent so it matches the page."""
    fig.update_layout(
        map=dict(style=MAP_STYLE, zoom=15.0, center={"lat": (BBOX[1] + BBOX[3]) / 2, "lon": (BBOX[0] + BBOX[2]) / 2}),
        margin=dict(l=0, r=0, t=legend_px, b=0), height=height + legend_px,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
        uirevision=ui,           # keeps legend toggles, zoom and pan when the page re-renders after a click
        **({"clickmode": "event+select"} if clickable else {}))
    return fig


def bus_stop_traces(stops, visible=True):
    """Bus stops drawn as small squares (a filled polygon around each stop) plus an invisible marker for hover names."""
    half = 18  # metres from the stop to each side of the square
    dlat = half / 111_320
    dlon = half / (111_320 * math.cos(math.radians(stops["lat"].mean())))
    lats, lons = [], []
    for la, lo in zip(stops["lat"], stops["lon"]):
        lats += [la - dlat, la - dlat, la + dlat, la + dlat, la - dlat, None]
        lons += [lo - dlon, lo + dlon, lo + dlon, lo - dlon, lo - dlon, None]
    square = go.Scattermap(lat=lats, lon=lons, mode="lines", fill="toself", fillcolor=C_STOP,
                           line=dict(width=1, color=C_STOP), name="Bus stop", legendgroup="stops", visible=visible,
                           hoverinfo="skip")
    hover = go.Scattermap(lat=stops["lat"], lon=stops["lon"], mode="markers", marker=dict(size=14, opacity=0),
                          hovertext=stops["name"], hoverinfo="text", showlegend=False, legendgroup="stops",
                          visible=visible)
    return square, hover


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
# No sidebar: the settings below are fixed team decisions (change them here).
BLOCK_M = 150          # grid block size in metres
MIN_IMAGES = 10        # blocks with fewer photos are "not enough data" and are not ranked
# Optional Mapillary token to show photos inline: set the MAPILLARY_TOKEN environment variable.
import os
token = os.environ.get("MAPILLARY_TOKEN", "")

data_path = next((p for p in DATA_FILES if p.exists()), None)
if data_path is not None:
    raw = load_data(data_path)
else:
    uploaded = st.file_uploader("Upload image_summary.csv to start (or put it next to app.py)", type="csv")
    if uploaded is None:
        st.stop()
    raw = load_data(uploaded)

def find_stops():
    """stops.txt next to app.py or in the folder the app was started from; also accepts renamed downloads
    such as 'stops (1).txt' or 'Stops.txt'."""
    for folder in dict.fromkeys([Path(__file__).parent, Path.cwd()]):
        exact = folder / "stops.txt"
        if exact.exists():
            return exact
        found = sorted(p for p in folder.glob("*.txt") if p.name.lower().startswith("stops"))
        if found:
            return found[0]
    return None


stops_path = find_stops()
stops = load_stops(stops_path) if stops_path else None

pick_years = sorted(raw["year"].unique())
block_m, min_images = BLOCK_M, MIN_IMAGES

# --------------------------------------------------------------------------
# Build everything the panels need
# --------------------------------------------------------------------------
alpha = st.session_state.get("alpha", 0.5)      # the exposure slider lives in panel Q5; read last run's value here

spec = grid_spec(raw, block_m)
full_b = assign_blocks(raw, spec)
cells = all_cells(spec, int(full_b["bcol"].max()) + 1, int(full_b["brow"].max()) + 1,
                  (raw["lat"].min() + raw["lat"].max()) / 2, (raw["lon"].min() + raw["lon"].max()) / 2)
base = raw[raw["year"].isin(pick_years)].copy()
scored = assign_blocks(base, spec)
scored["zone"] = scored["block"].map(cells.set_index("block")["zone"])
blocks = add_costs(add_need_and_ranks(add_exposure(block_table(scored, cells, min_images), stops, FADE_M), alpha))

ranked = blocks[blocks["well_covered"]]
top10 = ranked[ranked["need"] > 0].sort_values(["need", "images"], ascending=False).head(TOP_N)
top10_plain = ranked[ranked["issue_share"] > 0].sort_values(["issue_share", "images"], ascending=False).head(TOP_N)
campus_rate = base["flag"].mean() * 100

# Block in focus: set by clicking the map or by the dropdown in Q3. The page opens on the #1 priority block.
focus_options = ["(none)"] + sorted(cells["block"], key=lambda b: (len(b), b))
if st.session_state.get("focus_block") not in focus_options:
    st.session_state["focus_block"] = top10["block"].iat[0] if len(top10) else "(none)"
focus = None if st.session_state["focus_block"] == "(none)" else st.session_state["focus_block"]

# Thin vertical divider lines between side-by-side panels (drawn on columns that contain a .vdiv marker)
st.markdown(
    """<style>
    div[data-testid="stColumn"]:has(.vdiv), div[data-testid="column"]:has(.vdiv) {
        border-left: 1px solid #d1d5db; padding-left: 1.5rem;
    }
    </style>""",
    unsafe_allow_html=True,
)


def vdiv():
    st.markdown('<span class="vdiv"></span>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Header, the answer up front, overview stats
# --------------------------------------------------------------------------
st.title("Which West Campus sidewalks should city officials assess first for potential accessibility issues?")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Photos analyzed", f"{len(base):,}")
k2.metric("Years covered", f"{int(base['year'].min())}–{int(base['year'].max())}")
k3.metric("Blocks with enough photos", f"{len(ranked):,} of {len(blocks):,}")
k4.metric("Average photo age", f"{base['age_years'].mean():.1f} years")
st.divider()

# ==========================================================================
# Part 1 · Orient
# ==========================================================================


def area_slice(name, df):
    return df if name == ALL_AREAS else df[df["zone"] == name]


def rates_for(df):
    xing_ = int(df["crossing"].sum())
    return (df["gap"].mean() * 100 if len(df) else 0.0,
            df["crossing_no_cut"].sum() / xing_ * 100 if xing_ else 0.0)


# ---- Q1: photos by year, stacked by area, next to the coverage table
all_years = sorted(base["year"].unique())
well, n_cells = int(blocks["well_covered"].sum()), len(blocks)
avg_age = base["age_years"].mean()
pct_thin = (1 - well / n_cells) * 100 if n_cells else 0
question("Q1 · Can I rely on this imagery?",
         f"Critical need for updated {TODAY.year} street image data" if avg_age >= 3
         else "The street imagery is recent enough to plan from")
q1_left, q1_right = st.columns(2, gap="large")
with q1_left:
    by_zone = scored.groupby(["year", "zone"]).size().unstack(fill_value=0).reindex(index=all_years, columns=AREAS,
                                                                                    fill_value=0)
    totals = by_zone.sum(axis=1)
    yfig = go.Figure()
    for z, colr in zip(AREAS, AREA_COLORS):
        yfig.add_trace(go.Bar(x=[str(y) for y in all_years], y=by_zone[z].values, name=z, marker_color=colr,
                              hovertemplate=z + ", %{x}: %{y:,} photos<extra></extra>"))
    yfig.add_trace(go.Scatter(x=[str(y) for y in all_years], y=totals.values, mode="text",
                              text=[f"{t:,}" for t in totals.values], textposition="top center", showlegend=False,
                              hoverinfo="skip"))
    yfig.update_layout(barmode="stack", legend=dict(orientation="h", y=-0.25, x=0, title=""))
    yfig.update_yaxes(range=[0, totals.max() * 1.15], title="Photos")
    yfig.update_xaxes(type="category", title="Capture year")
    st.plotly_chart(tidy(yfig, 380, title=f"Current data is ~{avg_age:.0f} years old on average"), width="stretch")
with q1_right:
    vdiv()
    rows = []
    for name in [ALL_AREAS] + AREAS:
        img, blk = area_slice(name, scored), area_slice(name, blocks)
        rows.append({"Area": name, "Photos": len(img), "Blocks": len(blk),
                     "Enough photos (%)": blk["well_covered"].mean() * 100 if len(blk) else np.nan,
                     "Avg photo age (yrs)": img["age_years"].mean() if len(img) else np.nan})
    st.markdown(f"**About {pct_thin:.0f}% of West Campus does not have enough photos to judge**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Photos": st.column_config.NumberColumn(format="%d"),
                                "Enough photos (%)": st.column_config.NumberColumn(format="%.0f%%"),
                                "Avg photo age (yrs)": st.column_config.NumberColumn(format="%.1f")})
    st.caption(f"Areas are four equal quadrants of the data box. “Enough photos” = blocks with at least {min_images} "
               f"photos. Anything built or removed after {int(base['year'].max())} won't show.")
st.divider()

# ---- Q2: how much is flagged (all of West Campus, full width, under Q1)
gap_rate, ramp_rate = rates_for(scored)
question("Q2 · How much is flagged?",
         "Plan for mostly curb-ramp fixes" if ramp_rate >= gap_rate else "Plan for mostly sidewalk fixes",
         "The most common issue is blue. Both charts use rates so heavily photographed areas don't look worse.")
q2_left, q2_right = st.columns(2, gap="large")
names = list(ISSUES)
PLURAL = {"No sidewalk detected": "Missing sidewalks", "Crossing without ramp": "Missing curb ramps"}
with q2_left:
    vals, fmt, xt = [gap_rate, ramp_rate], (lambda v: f"{v:.1f}%"), "% of photos (ramp: % of crossing photos)"
    extra = ["of all photos", "of photos showing a crossing"]
    top_issue = PLURAL[names[int(np.argmax(vals))]]
    st.plotly_chart(highlight_hbar(names, vals, fmt, f"{top_issue} are the most common issue", xt, extra, 260),
                    width="stretch")
with q2_right:
    vdiv()
    z_issue = st.selectbox("Issue by area", names, index=0, key="q2_area_issue")
    zvals = [rates_for(area_slice(a, scored))[0 if z_issue == names[0] else 1] for a in AREAS]
    worst = AREAS[int(np.argmax(zvals))]
    lo_z, hi_z = min(zvals), max(zvals)
    z_title = (f"{PLURAL[z_issue]} are common in all four areas ({lo_z:.0f}–{hi_z:.0f}%)" if hi_z - lo_z < 10
               else f"{worst} West Campus has the most {PLURAL[z_issue].lower()} ({hi_z:.0f}%)")
    st.plotly_chart(highlight_hbar(AREAS, zvals, lambda v: f"{v:.1f}%", z_title,
                                   "% of the area's photos" if z_issue == names[0] else "% of the area's crossing photos",
                                   height=330), width="stretch")
st.caption("“Crossing without ramp” is out of photos that show a crosswalk or pedestrian signal. "
           "A missing detection can mean a hidden sidewalk or ramp, not a missing one.")
st.divider()

# ==========================================================================
# Part 2 · Locate
# ==========================================================================
n_gap_ph, n_ramp_ph = int(scored["gap"].sum()), int(scored["crossing_no_cut"].sum())
_cm = add_photo_distances(scored, None)["campus_m"]


def _mostly(d):
    return "missing curb ramps" if d["crossing_no_cut"].sum() >= d["gap"].sum() else "missing sidewalks"


near_kind, far_kind = _mostly(scored[_cm < 250]), _mostly(scored[_cm >= 250])
q3_title = (f"Near campus, crews will mostly find {near_kind}; farther west, mostly {far_kind}"
            if near_kind != far_kind else f"Crews will mostly find {near_kind}, both near campus and farther west")
question("Q3 · Where are the raw issues?", q3_title,
         "Every dot is one photo. Bus stops (green squares) and the campus edge are on the map so you can judge distance before the next chart. Click an item in the legend to show or hide it. Nothing is ranked here.")
plain = go.Figure()
for name, label in (("No sidewalk detected", "No sidewalk"),
                    ("Crossing without ramp", "No curb ramp")):
    col, colr, (dla, dlo) = ISSUES[name]
    p = scored[scored[col]]
    plain.add_trace(go.Scattermap(
        lat=p["lat"] + dla, lon=p["lon"] + dlo, mode="markers", name=label,
        marker=dict(size=6, color=colr, opacity=0.8),
        text=(name + "<br>" + p["captured_at"].dt.strftime("%b %d, %Y")).tolist(),
        hovertemplate="%{text}<extra></extra>"))
plain.add_trace(go.Scattermap(lat=[BBOX[1], BBOX[3]], lon=[CAMPUS_EDGE_LON] * 2, mode="lines",
                              name="Campus edge (Guadalupe St)", line=dict(width=3, color=C_CAMPUS), hoverinfo="skip"))
if stops is not None:
    for tr in bus_stop_traces(stops):
        plain.add_trace(tr)
style_map(plain, height=600, legend_px=60, ui="plain-map")
st.plotly_chart(plain, width="stretch")
st.caption("Street names are on the basemap. A missing detection can mean a hidden sidewalk or ramp, not a missing one.")
st.divider()

# ==========================================================================
# Part 3 · Explain
# ==========================================================================
pd_ = add_photo_distances(base, stops)
campus_bands = band_rates(pd_, "campus_m", [0, 250, 500, 750, np.inf], ["0–250 m", "250–500 m", "500–750 m", "750+ m"])
stop_bands = (band_rates(pd_, "stop_m", [0, 100, 250, 400, np.inf], ["0–100 m", "100–250 m", "250–400 m", "400+ m"])
              if stops is not None else None)


def ends(g):
    """Rates in the nearest and farthest bands that have photos."""
    g = g[g["photos"] > 0]
    return (g["rate"].iat[0], g["rate"].iat[-1]) if len(g) >= 2 else (np.nan, np.nan)


def near_far(col, cut=250):
    """Flagged % within `cut` m vs. beyond it, and whether the near side is similar / higher / lower (5-point band)."""
    n, f = pd_.loc[pd_[col] < cut, "flag"].mean() * 100, pd_.loc[pd_[col] >= cut, "flag"].mean() * 100
    word = "similar" if np.isnan(n) or np.isnan(f) or abs(n - f) < 5 else ("higher" if n > f else "lower")
    return n, f, word


c_near, c_far, c_word = near_far("campus_m")
title_campus = {
    "similar": "Issues are evenly spread across campus",
    "higher": "There is more immediate need for repairs near campus",
    "lower": "There is less immediate need for repairs near campus"}[c_word]
s_word = "similar"
if stop_bands is not None:
    s_near, s_far, s_word = near_far("stop_m")
    title_stop = {
        "similar": "Issues are evenly spread around bus stops",
        "higher": "There is more immediate need for repairs near bus stops",
        "lower": "There is less immediate need for repairs near bus stops"}[s_word]
hot = [w for w, word in (("campus", c_word), ("bus stops", s_word)) if word == "higher"]
q4_title = (f"Issues cluster near {' and '.join(hot)}, where most people walk"
            if hot else "Issues are spread across West Campus, not clustered near campus or bus stops")
question("Q4 · Is the problem worse where people walk?", q4_title,
         "Share of photos flagged (no sidewalk, or a crossing without a ramp), by distance. Both charts use the same "
         "scale. Blue marks the finding: the closest band, or the dashed West Campus average line when every band is close to it.")
ymax3 = max([campus_bands["rate"].max()] + ([stop_bands["rate"].max()] if stop_bands is not None else [])
            + [campus_rate]) * 1.2 + 5


def distance_chart(g, xtitle, title, word="higher"):
    """Blue marks the answer: the closest band when it differs from the rest ('higher' or 'lower'), or, when
    rates are similar, no bar but the West Campus average line, to show every band sits near average."""
    pick = None
    if word in ("higher", "lower"):
        has = np.flatnonzero(g["photos"].to_numpy() > 0)
        pick = int(has[0]) if len(has) else None
    hi = [i == pick for i in range(len(g))]
    n_bands = len(g)
    ticks = [("Closest" if i == 0 else "Furthest" if i == n_bands - 1 else " ") + f"<br>({b})"
             for i, b in enumerate(g["band"])]
    avg_color = HI if word == "similar" else C_REF
    fig_ = go.Figure(go.Bar(
        x=ticks, y=g["rate"],
        marker_color=[HI if h else LO for h in hi],
        text=[f"{r:.0f}%" if n else "" for r, n in zip(g["rate"], g["photos"])], textposition="inside",
        insidetextanchor="end", textfont=dict(color=[TXT_ON_HI if h else TXT_ON_LO for h in hi], size=14),
        customdata=np.stack([g["band"], g["photos"]], axis=1),
        hovertemplate="%{customdata[0]}: %{y:.0f}% flagged (%{customdata[1]:,} photos)<extra></extra>"))
    fig_.add_hline(y=campus_rate, line_dash="dash", line_color=avg_color, line_width=3 if word == "similar" else 2,
                   annotation_text=f"Average West Campus: {campus_rate:.0f}%", annotation_position="top left",
                   annotation_font_color=avg_color, annotation_font_size=13)
    fig_.update_yaxes(range=[0, ymax3], title="% of photos flagged")
    fig_.update_xaxes(title=xtitle)
    return tidy(fig_, 360, top=20, title=title)


d_left, d_right = st.columns(2, gap="large")
with d_left:
    st.markdown('<span></span>', unsafe_allow_html=True)   # same spacer as the divider marker, so both titles line up
    st.markdown(f"#### {title_campus}")
    st.plotly_chart(distance_chart(campus_bands, "Distance to the campus edge (Guadalupe St)", None, c_word), width="stretch")
with d_right:
    vdiv()
    if stop_bands is not None:
        st.markdown(f"#### {title_stop}")
        st.plotly_chart(distance_chart(stop_bands, "Distance to the nearest bus stop", None, s_word), width="stretch")
    else:
        st.info("Add CapMetro's stops.txt (next to app.py) to see this chart.")
thin = [n for g in (campus_bands, stop_bands) if g is not None for n in g["photos"] if 0 < n < 30]
st.caption("Distance to campus is really east-west position: the campus edge is the east side of the data box. "
           "Bands with few photos are noisy" + (" (some here have fewer than 30)." if thin else "."))
st.divider()

# ==========================================================================
# Part 4 · Decide
# ==========================================================================

# ---- Q5: ranking next to the block map
if top10.empty:
    question("Q5 · Which blocks should the crew check first?", "No block scores above zero with these settings",
             "Lower the minimum photos in the code (MIN_IMAGES), or lower the exposure weight below.")
else:
    overlap = len(set(top10["block"]) & set(top10_plain["block"]))
    top3 = top10["block"].head(3).tolist()
    on_guadalupe = bool((top10.head(3)["campus_m"] < block_m).all())   # all within one block of the campus edge
    question("Q5 · Which blocks should the crew check first?",
             f"Prioritize site reviews on Guadalupe St first (blocks {', '.join(top3)})" if on_guadalupe
             else f"Prioritize site reviews at blocks {', '.join(top3)} first",
             "Need = % of the block's photos showing an issue × (1 − a + a × exposure). Exposure = how close the block "
             f"is to a bus stop and to campus (fading to zero at {FADE_M} m). Every flagged photo counts the same, so "
             "there are no severity weights. Click a table row to highlight that block (blue) on the map.")

rank_col, map_col = st.columns([1.1, 1.1], gap="large")

with rank_col:
    st.slider("How much exposure counts (a)", 0.0, 1.0, 0.5, 0.1, key="alpha",
              help="0 = rank only by how much is flagged. 1 = a block with no exposure scores zero.")
    if not top10.empty:
        st.session_state["_prio_blocks"] = top10["block"].tolist()
        show = pd.DataFrame({
            "Selected": ["●" if bk == focus else "" for bk in top10["block"]],
            "Rank": top10["rank"].astype(int), "Block": top10["block"], "Area": top10["zone"], "Need": top10["need"],
            "Photos flagged (%)": top10["issue_share"], "Bus stop (m)": top10["stop_m"],
            "Campus edge (m)": top10["campus_m"], "Est. cost": top10["est_cost"], "Photos": top10["images"],
            "Newest": top10["newest_year"]})
        if stops is None:
            show = show.drop(columns=["Bus stop (m)"])
        st.markdown("**Click a priority block below to view it on the map**")
        st.dataframe(show, hide_index=True, width="stretch", height=390, key="prio_table",
                     on_select=focus_from_table, selection_mode="single-row",
                     column_config={"Selected": st.column_config.TextColumn(width="small"),
                                    "Need": st.column_config.NumberColumn(format="%.0f"),
                                    "Photos flagged (%)": st.column_config.NumberColumn(format="%.0f%%"),
                                    "Bus stop (m)": st.column_config.NumberColumn(format="%.0f"),
                                    "Campus edge (m)": st.column_config.NumberColumn(format="%.0f"),
                                    "Est. cost": st.column_config.NumberColumn(format="$%,.0f"),
                                    "Newest": st.column_config.NumberColumn(format="%d")})
        st.write(f"**Sensitivity:** {overlap} of these {len(top10)} blocks also make the top {TOP_N} when exposure is "
                 f"ignored. The typical block's exposure is {ranked['exposure'].median():.2f} (1 = at a bus stop and the "
                 f"campus edge).")
        if ranked["exposure"].median() > 0.7:
            st.caption("Most blocks score high on exposure, so it barely separates them.")
    st.caption(("Bus stops: CapMetro GTFS. " if stops is not None else
                "No bus stop file found, so exposure uses distance to campus only. ")
               + "Campus edge = the east side of the data box (Guadalupe St), so campus exposure is really east-west "
                 "position. Not included: pedestrian counts, density. Repair cost (Q6) is shown but not used in the ranking.")
    st.divider()
    if focus is None:
        st.info("Click a table row, a dot or a number to see that block's numbers.")
    else:
        b = blocks[blocks["block"] == focus].iloc[0]
        in_table = focus in set(top10["block"])       # if so, rank, area, need, distances, cost are in the table
        st.markdown(f"### Block {focus}")
        if b["images"] == 0:
            st.write(f"{b['zone']} · no imagery here.")
        else:
            if not in_table:
                st.markdown(f"{b['zone']} · {int(b['images'])} photos · newest {int(b['newest_year'])}"
                            + (f" · priority rank #{int(b['rank'])} of {len(ranked)}" if pd.notna(b["rank"]) else ""))
            if not b["well_covered"]:
                st.warning(f"Fewer than {min_images} photos: not ranked, treat these rates with caution.")
            m1, m2 = st.columns(2)
            m1.metric("No sidewalk", f"{b['gap_share']:.0f}%")
            m2.metric("Crossings w/o ramp", f"{int(b['no_ramp_n'])} of {int(b['crossing_n'])}")
            m3, m4 = st.columns(2)
            m3.metric("Ramps needed", f"{int(b['ramps_needed'])}")
            m4.metric("Sidewalk to build", f"{int(b['gap_m'])} m")
            if stops is not None:
                st.caption(f"Nearest bus stop: {b['stop_name']}" + ("" if in_table else f" ({b['stop_m']:.0f} m)"))
            fi = st.session_state.get("focus_image")
            img_row = scored[scored["id"] == fi] if fi else scored.iloc[0:0]
            if len(img_row) and img_row["block"].iat[0] == focus:
                st.markdown("**Clicked photo**")
                show_photo(img_row.iloc[0], token)
            else:
                newest = scored[(scored["block"] == focus) & scored["flag"]].sort_values(
                    "captured_at", ascending=False).head(3)
                if len(newest):
                    st.markdown("**Newest flagged photos to review**")
                    for _, r in newest.iterrows():
                        st.markdown(f"- {r['captured_at']:%b %d, %Y} · {detected_text(r)} · [open]({r['mapillary_url']})")
    st.caption("Imagery © Mapillary contributors, CC BY-SA.")

with map_col:
    vdiv()
    st.markdown("**Priority blocks outlined in gray; the selected block in blue**")
    fig = go.Figure()
    # 1. photo dots (on by default)
    for name, label in (("No sidewalk detected", "No sidewalk"),
                        ("Crossing without ramp", "No curb ramp")):
        col, colr, (dla, dlo) = ISSUES[name]
        p = scored[scored[col]]
        fig.add_trace(go.Scattermap(
            lat=p["lat"] + dla, lon=p["lon"] + dlo, mode="markers", name=label,
            marker=dict(size=6, color=colr, opacity=0.8),
            customdata=np.stack([p["block"], "img:" + p["id"]], axis=1) if len(p) else None,
            hovertemplate=f"{name}<br>Block %{{customdata[0]}}<extra></extra>"))
    # 2. campus edge and bus stops (exposure inputs), hidden until the legend item is clicked
    fig.add_trace(go.Scattermap(lat=[BBOX[1], BBOX[3]], lon=[CAMPUS_EDGE_LON] * 2, mode="lines", visible="legendonly",
                                name="Campus edge (Guadalupe St)", line=dict(width=3, color=C_CAMPUS), hoverinfo="skip"))
    if stops is not None:
        for tr in bus_stop_traces(stops, visible="legendonly"):
            fig.add_trace(tr)
    # 3. priority blocks: gray outlined squares with numbered circles; the selected block is drawn in blue
    others = top10[top10["block"] != focus]
    if len(others):
        lats, lons = [], []
        for r in others.itertuples():
            poly = cell_polygon(spec, r.bcol, r.brow)
            lons += [q[0] for q in poly] + [None]
            lats += [q[1] for q in poly] + [None]
        fig.add_trace(go.Scattermap(lat=lats, lon=lons, mode="lines", line=dict(width=2.5, color=LO),
                                    legendgroup="prio", showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scattermap(
            lat=others["lat"], lon=others["lon"], mode="markers+text", name="Priority blocks (outlined, number = rank)",
            legendgroup="prio", text=others["rank"].astype(str), textfont=dict(size=12, color="#111111"),
            textposition="middle center", marker=dict(size=22, color=LO), customdata=others["block"].tolist(),
            hovertemplate="Priority rank %{text}<br>Block %{customdata}<extra></extra>"))
    # 4. block in focus (chosen by clicking a bar, a map dot or a number): thick blue outline
    fr = cells[cells["block"] == focus] if focus else cells.iloc[0:0]
    if len(fr):
        poly = np.array(cell_polygon(spec, int(fr["bcol"].iat[0]), int(fr["brow"].iat[0])))
        fig.add_trace(go.Scattermap(lon=poly[:, 0], lat=poly[:, 1], mode="lines", name=f"Selected block: {focus}",
                                    legendgroup="focus", line=dict(width=5, color=HI), hoverinfo="skip"))
        sel_row = top10[top10["block"] == focus]
        if len(sel_row):
            fig.add_trace(go.Scattermap(
                lat=sel_row["lat"], lon=sel_row["lon"], mode="markers+text", legendgroup="focus", showlegend=False,
                text=sel_row["rank"].astype(str), textfont=dict(size=12, color="white"), textposition="middle center",
                marker=dict(size=24, color=HI), customdata=sel_row["block"].tolist(),
                hovertemplate="Priority rank %{text}<br>Block %{customdata}<extra></extra>"))
    style_map(fig, height=600, legend_px=100, ui="decision-map", clickable=True)
    st.plotly_chart(fig, width="stretch", key="main_map", selection_mode="points", on_select=focus_from_map)
    st.caption("Outlined squares are the priority blocks (the number is the rank); the selected block is blue. "
               "Grid squares are not street blocks, so use the basemap for street names. Click a dot or number for details.")

st.divider()

# ---- Q6: need vs. estimated repair cost
def focus_from_cost():
    for p in selected_points(st.session_state.get("cost_chart")):
        cd = p.get("customdata")
        if isinstance(cd, (list, tuple)) and cd:
            set_focus(str(cd[0]))
            return


GRP_HI, GRP_LO = f"Check first (top {FIX_N})", "Other ranked blocks"
c5 = ranked[(ranked["need"] > 0) & (ranked["est_cost"] > 0)].copy()
fix5 = top10.head(FIX_N)
fix5_cost = float(fix5["est_cost"].sum())
all_cost = float(c5["est_cost"].sum())
rest5 = c5[~c5["block"].isin(fix5["block"])]
fix5_cheaper = bool(len(rest5)) and fix5["est_cost"].median() <= rest5["est_cost"].median()
question("Q6 · What would repairs cost?",
         f"${fix5_cost:,.0f} is needed to repair the {FIX_N} blocks with the most need"
         if all_cost else "No ranked block has a repair to price",
         f"Cost = missing sidewalk (flagged photos × {PHOTO_SPACING_M} m × 5 ft wide × ${COST_SIDEWALK_M2:,.0f}/m²) "
         f"+ curb ramps (one per {PHOTOS_PER_CROSSING} no-ramp crossing photos × ${COST_RAMP:,.0f}). Unit prices are "
         "TxDOT statewide average bids. Click a dot to highlight that block in Q5 above.")
q5_left, q5_right = st.columns([1.4, 1], gap="large")
with q5_left:
    if len(c5):
        c5["group"] = np.where(c5["block"].isin(fix5["block"]), GRP_HI, GRP_LO)
        cfig = go.Figure()
        for grp, colr in ((GRP_LO, LO), (GRP_HI, HI)):        # blue drawn last, on top
            d = c5[c5["group"] == grp]
            cfig.add_trace(go.Scatter(
                x=d["est_cost"], y=d["need"], mode="markers", name=grp,
                marker=dict(size=np.sqrt(d["images"]) * 3, color=colr, opacity=0.9 if colr == HI else 0.7,
                            line=dict(width=0)),
                customdata=np.stack([d["block"], d["ramps_needed"], d["gap_m"], d["images"]], axis=1),
                hovertemplate="<b>Block %{customdata[0]}</b><br>Need %{y:.0f}<br>Est. cost $%{x:,.0f}<br>"
                              "%{customdata[1]} ramps, about %{customdata[2]} m of sidewalk<br>"
                              "%{customdata[3]} photos<extra></extra>"))
        if focus in set(c5["block"]):
            fr = c5[c5["block"] == focus]
            cfig.add_trace(go.Scatter(x=fr["est_cost"], y=fr["need"], mode="markers", showlegend=False,
                                      hoverinfo="skip",
                                      marker=dict(size=np.sqrt(fr["images"]) * 3 + 10, color="rgba(0,0,0,0)",
                                                  line=dict(width=3, color=HI_DARK))))
        ticks = [v for v in (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000)
                 if c5["est_cost"].min() / 2 <= v <= c5["est_cost"].max() * 2]
        cfig.update_xaxes(type="log", title="Estimated repair cost (log scale, TxDOT average bid prices)",
                          tickvals=ticks, ticktext=[f"${v / 1000:,.0f}k" for v in ticks])
        cfig.update_yaxes(title="Need score")
        cfig.update_layout(legend=dict(orientation="h", y=-0.25, x=0, title=""), clickmode="event+select")
        cost_title = (f"Blocks {', '.join(fix5['block'])} (blue) have higher need and "
                      + ("lower repair costs" if fix5_cheaper else "higher repair costs"))
        st.plotly_chart(tidy(cfig, 460, title=cost_title, grid_y=True),
                        width="stretch", key="cost_chart", on_select=focus_from_cost, selection_mode="points")
    else:
        st.info("No ranked block has a flagged issue to price.")
with q5_right:
    vdiv()
    if len(fix5):
        t = fix5[["rank", "block", "ramps_needed", "gap_m", "est_cost"]].copy()
        t.columns = ["Rank", "Block", "Ramps", "Sidewalk (m)", "Est. cost"]
        st.markdown(f"**Cost breakdown for the top {FIX_N} priority blocks**")
        st.dataframe(t, hide_index=True, width="stretch",
                     column_config={"Rank": st.column_config.NumberColumn(format="%d"),
                                    "Sidewalk (m)": st.column_config.NumberColumn(format="%d"),
                                    "Est. cost": st.column_config.NumberColumn(format="$%,.0f")})
    with st.expander("Unit costs (TxDOT average low bids, Item 531)"):
      st.dataframe(pd.DataFrame({
        "Item": ["Curb ramp (each)", "Concrete sidewalk (per m²)", "Concrete sidewalk (per m, 5 ft wide)"],
        "Average": [COST_RAMP, COST_SIDEWALK_M2, COST_SIDEWALK_M2 * SIDEWALK_WIDTH_M],
        "Based on": [f"{len(TXDOT_RAMP_EA)} curb-ramp types, per ramp",
                     f"{len(TXDOT_SIDEWALK_SY)} items, 4–6 in. thick, $/SY ÷ 0.836", "per m² × 1.524 m"]}),
        hide_index=True, width="stretch", column_config={"Average": st.column_config.NumberColumn(format="$%,.0f")})
      st.caption(f"[TxDOT bid prices]({TXDOT_URL}), twelve-month moving average. Statewide construction averages "
                 "only; Austin prices, design, utility moves and drainage can add a lot. Photo counts stand in for "
                 "metres, so treat these as rough, comparable estimates, not quotes.")

# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
st.divider()
with st.expander("How this dashboard was designed (user, decision, questions, data)"):
    st.markdown(
        "**User.** A City of Austin sidewalk-program planner with limited inspection days for West Campus.  \n"
        "**Need.** A defensible, checkable list of where to look first, instead of walking every block.  \n"
        "**Decision.** Which West Campus blocks should the inspection crew visit first this season?\n\n"
        "| Part | Question | Data used | Level of detail | View |\n|---|---|---|---|---|\n"
        "| Orient | Q1 Can I rely on this imagery? | `captured_at`, photo count | photo → year, block, area | Year bars; coverage table |\n"
        "| Orient | Q2 How much is flagged? | `has_sidewalk`, crossing and ramp flags | photo → area | Issue-rate bars |\n"
        "| Locate | Q3 Where are the raw issues? | `lat`, `lon`, flags, CapMetro stops | photo | Plain map |\n"
        "| Explain | Q4 Is the problem worse where people walk? | flags, campus edge, CapMetro stops | photo → distance band | Two distance bar charts |\n"
        "| Decide | Q5 Which blocks first? | issue share, CapMetro stops, campus edge | block | Clickable ranking table beside a map of the priority blocks |\n"
        "| Decide | Q6 What would repairs cost? | flag counts, TxDOT Item 531 average bids | block | Need vs. cost scatter; top-5 cost table |\n\n"
        "**Sources.** Mapillary street-level imagery and its object detections (CC BY-SA); CapMetro GTFS stops; "
        "TxDOT average low bid prices (Item 531).  \n"
        "**Interactions.** Clickable map legends "
        "(Q4, Q5); exposure slider and clickable ranking table (Q5).")

with st.expander("Data: block table"):
    st.write(f"{len(blocks):,} blocks built from {len(base):,} photos.")
    st.dataframe(blocks.drop(columns=["bcol", "brow"]), hide_index=True, width="stretch", height=380)

with st.expander("Definitions and limitations"):
    st.markdown(
        "- **No sidewalk detected:** the detector found no sidewalk in the photo. It can be a real gap or one hidden by a "
        "parked car, tree, shadow or camera angle.\n"
        "- **Crossing without ramp:** the photo shows a crosswalk or pedestrian signal but no curb cut or ramp was detected. "
        "Ramp detection is the less reliable of the two flags.\n"
        "- **Flagged / photos flagged (%):** a photo with no sidewalk, or a crossing without a ramp; each photo counted once.\n"
        "- **Blocks:** a square grid of 150 m cells (BLOCK_M in the code), standing in for street blocks. Each block's area is "
        "set by its center. The four areas are equal quadrants of the data box.\n"
        "- **Not enough data:** fewer than 10 photos (MIN_IMAGES in the code), or no imagery. These blocks are never ranked.\n"
        "- **Need score:** flagged share × (1 − a + a × exposure). Exposure = average of closeness to the nearest bus stop "
        f"and to the campus edge, each fading in a straight line to 0 at {FADE_M} m. The campus edge is the east side of "
        "the data box, so that part is east-west position. Pedestrian counts, density and repair cost are not included.\n"
        f"- **Repair cost:** flagged no-sidewalk photos × {PHOTO_SPACING_M} m × 5 ft width × TxDOT average sidewalk "
        f"price, plus one ramp per {PHOTOS_PER_CROSSING} no-ramp crossing photos × TxDOT average curb-ramp price. "
        "Rough and comparable between blocks, not a quote.\n"
        "- **Flags are not field-verified.** They come from an automated detector, so the crew's visit is the verification.\n"
        "- **Left versus right side of the street** is not resolved.\n"
        "- Imagery and detections © Mapillary contributors, CC BY-SA. Bus stops: CapMetro GTFS.")
