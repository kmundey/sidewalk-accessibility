"""
West Campus Sidewalk Accessibility — Streamlit dashboard (five questions, six views)
====================================================================================

Run it:
    pip install streamlit pandas numpy plotly requests
    streamlit run app.py

Put Image_Summary.csv (or image_summary.csv) next to this file, or upload it from the sidebar.

One page, read top to bottom, one panel per question:
  1 Can I trust the data?        -> images by year + images per block (two views)
  2 What are the common issues?  -> issue-rate bars
  3 Where are they?              -> map of image dots, one color per issue
  4 Do crossings have ramps?     -> ramp vs. no ramp at the busiest crossings
  5 Which blocks come first?     -> top blocks by share of images showing an issue

Imagery and detections © Mapillary contributors, CC BY-SA.


1 · Can I trust the data?	Two views: images by capture year and images per block, plus a sentence on low-coverage blocks
2 · What are the most common issues?	Bar chart of the three issue rates
3 · Where are they?	Full-width map of image dots with one color per issue
4 · Do crossings have ramps?	Stacked bars for the 10 blocks with the most crossing images, split into ramp detected and no ramp detected
5 · Which blocks should be fixed first?	Top 10 blocks by share of images showing an issue, with an "only blocks with crossings" checkbox
"""

from pathlib import Path
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="West Campus Sidewalk Accessibility", page_icon="🚶", layout="wide")

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
DATA_FILES = [Path(__file__).parent / n for n in ("Image_Summary.csv", "image_summary.csv")]
MAP_STYLE = "carto-positron"
MIN_CROSSINGS = 2     # crossing images a block needs to count as "has crossings" in panel 5
TOP_N = 10            # blocks shown in panels 4 and 5

# One color per issue, used identically in the map and the bar charts
C_GAP, C_RAMP, C_BARRIER, C_OK = "#d1402f", "#e8a33d", "#7b4fb3", "#2f6fdf"
# issue name -> (column in the data, color, small map offset in degrees so overlapping dots stay visible)
ISSUES = {
    "No sidewalk detected": ("gap", C_GAP, (0.0, 0.0)),
    "Crossing without ramp": ("crossing_no_cut", C_RAMP, (0.00003, 0.00003)),
    "Cone or barrier": ("blockage", C_BARRIER, (-0.00003, -0.00003)),
}
ISSUE_COLORS = {name: v[1] for name, v in ISSUES.items()}


# --------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------
@st.cache_data
def load_data(file) -> pd.DataFrame:
    df = pd.read_csv(file, dtype={"id": str})
    for col in [c for c in df.columns if c.startswith("has_")]:
        df[col] = df[col].astype(str).str.strip().str.lower().eq("true")
    df["captured_at"] = pd.to_datetime(df["captured_at"], errors="coerce")
    df["year"] = df["captured_at"].dt.year
    df["gap"] = ~df["has_sidewalk"]
    df["blockage"] = df["has_cone"] | df["has_temp_barrier"]
    df["crossing"] = df["has_crosswalk"] | df["has_crosswalk_plain"] | df["has_ped_signal"]
    df["crossing_no_cut"] = df["crossing"] & ~df["has_curb_cut"]
    df["crossing_ramp"] = df["crossing"] & df["has_curb_cut"]
    df["noramp_only"] = df["crossing_no_cut"] & ~df["gap"]       # so each image counts once in panel 5
    df["mapillary_url"] = "https://www.mapillary.com/app/?pKey=" + df["id"]
    return df


def col_label(i: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA (spreadsheet-style column letters)."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def assign_blocks(df: pd.DataFrame, block_m: int) -> pd.DataFrame:
    """Snap every image to a square grid block of roughly block_m metres."""
    lat0, lon0 = df["lat"].min(), df["lon"].min()
    dlat = block_m / 111_320
    dlon = block_m / (111_320 * math.cos(math.radians(df["lat"].mean())))
    out = df.copy()
    bcol = ((out["lon"] - lon0) // dlon).astype(int)
    brow = ((out["lat"] - lat0) // dlat).astype(int)
    out["block"] = [f"{col_label(c)}{r + 1}" for c, r in zip(bcol, brow)]
    out["block_lon"] = lon0 + (bcol + 0.5) * dlon
    out["block_lat"] = lat0 + (brow + 0.5) * dlat
    return out


def block_table(df: pd.DataFrame, min_images: int) -> pd.DataFrame:
    g = df.groupby("block").agg(
        lon=("block_lon", "first"), lat=("block_lat", "first"),
        images=("id", "size"),
        gap_n=("gap", "sum"),
        noramp_only_n=("noramp_only", "sum"),
        crossing_n=("crossing", "sum"),
        ramp_n=("crossing_ramp", "sum"),
        no_ramp_n=("crossing_no_cut", "sum"),
    ).reset_index()
    g["gap_share"] = g["gap_n"] / g["images"] * 100              # % of the block's images with no sidewalk
    g["noramp_share"] = g["noramp_only_n"] / g["images"] * 100   # % with a crossing, no ramp (sidewalk present)
    g["issue_share"] = g["gap_share"] + g["noramp_share"]        # % of images showing either issue, counted once
    g["well_covered"] = g["images"] >= min_images
    return g


def top_blocks_issue(blocks: pd.DataFrame, only_crossings: bool, n: int = TOP_N) -> pd.DataFrame:
    """Panel 5: well-covered blocks ranked by share of images showing an issue."""
    b = blocks[blocks["well_covered"]]
    if only_crossings:
        b = b[b["crossing_n"] >= MIN_CROSSINGS]
    return b.sort_values(["issue_share", "images"], ascending=False).head(n)


def top_blocks_crossings(blocks: pd.DataFrame, n: int = TOP_N) -> pd.DataFrame:
    """Panel 4: well-covered blocks with the most crossing images."""
    b = blocks[blocks["well_covered"] & (blocks["crossing_n"] > 0)]
    return b.sort_values(["crossing_n", "images"], ascending=False).head(n)


def map_points(df: pd.DataFrame, chosen: list) -> pd.DataFrame:
    """One dot per image per chosen issue, nudged apart so overlapping issues stay visible."""
    parts = []
    for name in chosen:
        col, _, (dlat, dlon) = ISSUES[name]
        p = df.loc[df[col], ["id", "lat", "lon", "captured_at", "mapillary_url", "year"]].copy()
        p["issue"] = name
        p["lat"] += dlat
        p["lon"] += dlon
        parts.append(p)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


@st.cache_data(show_spinner=False)
def mapillary_thumb(image_id: str, token: str):
    """Fetch a photo URL from the Mapillary Graph API (needs a free client token)."""
    try:
        r = requests.get(
            f"https://graph.mapillary.com/{image_id}",
            params={"fields": "thumb_1024_url", "access_token": token},
            timeout=8,
        )
        return r.json().get("thumb_1024_url") if r.ok else None
    except requests.RequestException:
        return None


def selected_points(event):
    """Return the list of clicked points from a Plotly selection event, if any."""
    try:
        return event.selection.points or []
    except AttributeError:
        try:
            return event["selection"]["points"] or []
        except (KeyError, TypeError):
            return []


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.title("Controls")

uploaded = st.sidebar.file_uploader("Image summary CSV", type="csv", help="Defaults to Image_Summary.csv next to app.py")
data_path = next((p for p in DATA_FILES if p.exists()), None)
if uploaded is not None:
    raw = load_data(uploaded)
elif data_path is not None:
    raw = load_data(data_path)
else:
    st.info("Upload **Image_Summary.csv** in the sidebar to start.")
    st.stop()

years = sorted(raw["year"].dropna().astype(int).unique())
pick_years = st.sidebar.multiselect("Capture years", years, default=years)
block_m = st.sidebar.slider("Block size (metres)", 50, 300, 110, step=10, help="Used by panels 1, 4 and 5.")
min_images = st.sidebar.slider("Minimum images per block", 1, 50, 10,
                               help="Blocks with fewer images are left out of panels 4 and 5.")

st.sidebar.subheader("Street photos (optional)")
token = st.sidebar.text_input(
    "Mapillary client token", type="password",
    help="Free from mapillary.com/dashboard/developers. Shows the photo for a clicked dot.",
)

# --------------------------------------------------------------------------
# Build everything the panels need
# --------------------------------------------------------------------------
if not pick_years:
    st.warning("Pick at least one capture year in the sidebar.")
    st.stop()
base = raw[raw["year"].isin(pick_years)]
scored = assign_blocks(base, block_m)
blocks = block_table(scored, min_images)
ranked = blocks[blocks["well_covered"]]

# --------------------------------------------------------------------------
# Header and overview stats
# --------------------------------------------------------------------------
st.title("West Campus sidewalk accessibility")
st.markdown(
    "**Decision:** which West Campus sidewalk gaps should the City fix first? "
    "Read the five panels in order, from *can I trust this data?* to *which blocks come first?*"
)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Images analyzed", f"{len(base):,}")
k2.metric("Years covered", f"{int(base['year'].min())}–{int(base['year'].max())}")
k3.metric("Blocks with enough images", f"{len(ranked):,} of {len(blocks):,}")
k4.metric("Images with a sidewalk detected", f"{base['has_sidewalk'].mean():.0%}")

# ==========================================================================
# Row 1: Q1 Trust | Q2 Common issues
# ==========================================================================
row1_left, row1_right = st.columns([3, 2])

with row1_left, st.container(border=True):
    st.subheader("1 · Can I trust the data?")
    st.caption("Where is there enough imagery, and how recent is it?")
    c1, c2 = st.columns(2)
    by_year = base.groupby("year").size().reset_index(name="images")
    yfig = px.bar(by_year, x="year", y="images", height=300, title="Images by capture year",
                  labels={"year": "Capture year", "images": "Images"})
    yfig.update_traces(marker_color=C_OK)
    yfig.update_xaxes(type="category")
    yfig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    c1.plotly_chart(yfig, width="stretch")
    hist = px.histogram(blocks, x="images", nbins=30, height=300, title="Images per block",
                        labels={"images": "Images in the block"})
    hist.update_traces(marker_color=C_OK)
    hist.add_vline(x=min_images, line_dash="dash", annotation_text=f"cutoff ({min_images})")
    hist.update_layout(margin=dict(l=0, r=0, t=40, b=0), yaxis_title="Blocks")
    c2.plotly_chart(hist, width="stretch")
    low = int((~blocks["well_covered"]).sum())
    st.write(
        f"**{low}** of **{len(blocks)}** blocks have fewer than {min_images} images and are left out of panels 4 and 5. "
        f"The newest imagery is from **{int(base['year'].max())}**, so sidewalks built or removed since then won't show."
    )
    st.caption("Detector accuracy has not been measured against hand-labeled photos. Treat every flag as a lead to "
               "check in the field, not a confirmed fact.")

with row1_right, st.container(border=True):
    st.subheader("2 · What are the most common issues?")
    st.caption("Rates, not raw counts, so heavily photographed areas don't look worse.")
    xing = int(base["crossing"].sum())
    rates = pd.DataFrame({
        "issue": list(ISSUES),
        "share": [base["gap"].mean() * 100,
                  base["crossing_no_cut"].sum() / xing * 100 if xing else 0.0,
                  base["blockage"].mean() * 100],
        "out of": ["all images", "images showing a crossing", "all images"],
    }).sort_values("share")
    rfig = px.bar(rates, x="share", y="issue", orientation="h", text=rates["share"].map("{:.1f}%".format),
                  color="issue", color_discrete_map=ISSUE_COLORS, hover_data={"out of": True, "share": ":.1f", "issue": False},
                  labels={"share": "% of images", "issue": ""}, height=300)
    rfig.update_layout(margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
    st.plotly_chart(rfig, width="stretch")
    st.caption("“Crossing without ramp” is out of images that show a crosswalk or pedestrian signal. "
               "A missing detection can mean a hidden sidewalk or ramp, not a missing one.")

# ==========================================================================
# Row 2: Q3 Where (map)
# ==========================================================================
rank5_default = top_blocks_issue(blocks, st.session_state.get("only_cross", False))  # same list panel 5 shows

with st.container(border=True):
    st.subheader("3 · Where are they?")
    st.caption("Each dot is one street-level image showing an issue. Tick the issues you want to see. Click a dot for its photo.")
    cols = st.columns(len(ISSUES) + 1)
    chosen = [name for i, name in enumerate(ISSUES)
              if cols[i].checkbox(name, value=True, key=f"chk_{i}")]
    label_blocks = cols[-1].checkbox("Label the top blocks from panel 5", value=True)

    map_col, side_col = st.columns([3, 1.3], gap="medium")
    with map_col:
        pts = map_points(base, chosen)
        if pts.empty:
            st.info("Tick at least one issue above to see dots.")
            event = None
        else:
            fig = px.scatter_map(
                pts, lat="lat", lon="lon", color="issue", color_discrete_map=ISSUE_COLORS,
                category_orders={"issue": list(ISSUES)}, custom_data=["id"], hover_name="issue",
                hover_data={"captured_at": "|%Y-%m-%d", "lat": False, "lon": False, "issue": False},
                zoom=14.6, center={"lat": base["lat"].mean(), "lon": base["lon"].mean()}, height=600,
                opacity=0.75, map_style=MAP_STYLE,
            )
            fig.update_traces(marker={"size": 8})
            if label_blocks and not rank5_default.empty:
                fig.add_trace(go.Scattermap(
                    lat=rank5_default["lat"], lon=rank5_default["lon"], mode="text", text=rank5_default["block"],
                    textfont=dict(size=15, color="#111111"), hoverinfo="skip", showlegend=False,
                ))
            fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.02, x=0, title=""))
            event = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="main_map")

    with side_col:
        ids = [p["customdata"][0] for p in selected_points(event) if p.get("customdata")] if event is not None else []
        sel = base[base["id"].isin(ids)]
        if len(sel) == 1:
            r = sel.iloc[0]
            st.markdown(f"**Image from {r['captured_at']:%b %d, %Y}**")
            found = [name for name, (col, _, _) in ISSUES.items() if r[col]]
            st.write("Issues: " + (", ".join(found) if found else "none"))
            if r["crossing"]:
                st.write("Crossing: " + ("ramp detected" if r["has_curb_cut"] else "no ramp detected"))
            if token:
                url = mapillary_thumb(r["id"], token)
                if url:
                    st.image(url, caption="© Mapillary contributors, CC BY-SA")
                else:
                    st.caption("Couldn't fetch the photo with that token.")
            st.link_button("Open photo on Mapillary", r["mapillary_url"])
            if not token:
                st.caption("Add a Mapillary token in the sidebar to show the photo here. © Mapillary contributors, CC BY-SA.")
        elif len(sel) > 1:
            st.markdown(f"**{len(sel)} images selected**")
            st.write(f"{sel['gap'].mean():.0%} show no sidewalk.")
            st.caption("Click a single dot to see its photo.")
        else:
            st.caption("Click a dot to see its date, what was detected, and the photo. "
                       "Dots for different issues in the same image are nudged slightly apart.")
        st.caption("Block labels (letter + number) match the blocks ranked in panel 5.")

# ==========================================================================
# Row 3: Q4 Ramps | Q5 Priority
# ==========================================================================
row3_left, row3_right = st.columns(2)

with row3_left, st.container(border=True):
    st.subheader("4 · Do crossings have ramps?")
    st.caption(f"The {TOP_N} blocks with the most crossing images. Orange means no ramp was detected at the crossing.")
    top4 = top_blocks_crossings(blocks)
    if top4.empty:
        st.info("No blocks with enough images show a crossing. Lower the minimum images in the sidebar.")
    else:
        long4 = top4.melt(id_vars=["block", "images"], value_vars=["ramp_n", "no_ramp_n"],
                          var_name="kind", value_name="crossing_images")
        long4["kind"] = long4["kind"].map({"ramp_n": "Ramp detected", "no_ramp_n": "No ramp detected"})
        f4 = px.bar(long4, x="crossing_images", y="block", color="kind", orientation="h",
                    color_discrete_map={"Ramp detected": C_OK, "No ramp detected": C_RAMP},
                    category_orders={"block": top4["block"].tolist()[::-1], "kind": ["Ramp detected", "No ramp detected"]},
                    hover_data={"images": True}, labels={"crossing_images": "Crossing images", "block": "", "kind": ""},
                    height=400)
        f4.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(f4, width="stretch")
        ramp_total = int(base["crossing_ramp"].sum())
        if xing:
            st.write(f"Across West Campus, **{ramp_total:,}** of **{xing:,}** crossing images "
                     f"(**{ramp_total / xing:.1%}**) show a ramp.")
            if ramp_total / xing < 0.01:
                st.warning("Very few ramps are detected at all. The detector may be missing ramps, so read this chart "
                           "as “no ramp detected,” not “no ramp.”")
        st.caption("A ramp detection means a ramp is visible, not that it meets ADA slope or surface rules.")

with row3_right, st.container(border=True):
    st.subheader("5 · Which blocks should be fixed first?")
    st.caption("Blocks ranked by the share of their images that show an issue. Each image is counted once.")
    only_cross = st.checkbox("Only blocks with crossings (busier spots)", value=False, key="only_cross")
    top5 = top_blocks_issue(blocks, only_cross)
    if top5.empty:
        st.info("No blocks match. Lower the minimum images in the sidebar or untick the crossings filter.")
    else:
        long5 = top5.melt(id_vars=["block", "images", "issue_share"], value_vars=["gap_share", "noramp_share"],
                          var_name="kind", value_name="share")
        long5["kind"] = long5["kind"].map({"gap_share": "No sidewalk detected", "noramp_share": "Crossing without ramp"})
        f5 = px.bar(long5, x="share", y="block", color="kind", orientation="h",
                    color_discrete_map={"No sidewalk detected": C_GAP, "Crossing without ramp": C_RAMP},
                    category_orders={"block": top5["block"].tolist()[::-1],
                                     "kind": ["No sidewalk detected", "Crossing without ramp"]},
                    hover_data={"images": True, "issue_share": ":.0f"},
                    labels={"share": "% of the block's images showing an issue", "block": "", "kind": ""}, height=400)
        f5.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(f5, width="stretch")
        st.write("**Top 3:** " + ", ".join(top5["block"].head(3)) + f". Blocks need at least {min_images} images to be ranked.")
        st.caption("Cones and barriers are temporary, so they are shown on the map but not ranked. "
                   "Crossing and sidewalk counts do not include pedestrian volume, bus stops or campus entrances.")

# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
with st.expander("Data: block table"):
    st.write(f"{len(blocks):,} blocks built from {len(base):,} images.")
    st.dataframe(blocks.drop(columns=["lon", "lat"]), hide_index=True, width="stretch", height=380)
    st.download_button("Download block table (CSV)", blocks.to_csv(index=False), "block_table.csv", "text/csv")

with st.expander("Definitions and limitations"):
    st.markdown(
        "- **No sidewalk detected:** the detector found no sidewalk in the image. It can be a real gap or one hidden by a "
        "parked car, tree, shadow or camera angle.\n"
        "- **Crossing without ramp:** the image shows a crosswalk or pedestrian signal but no curb cut or ramp was detected.\n"
        "- **Cone or barrier:** a traffic cone or temporary barrier appears anywhere in the image.\n"
        "- **Blocks:** a square grid sized by the sidebar slider. It stands in for street segments. Letters and numbers "
        "label grid cells, not street names.\n"
        "- **Panel 5 ranking:** share of a block's images showing no sidewalk, or a crossing without a ramp where a sidewalk "
        "is present, so each image is counted once.\n"
        "- **Coverage bias:** heavily photographed areas can raise more flags than sparse ones. Rates, not counts, are used "
        "to reduce this, and low-coverage blocks are excluded from rankings.\n"
        "- **Left versus right side of the street** is not resolved.\n"
        "- Imagery and detections © Mapillary contributors, CC BY-SA."
    )
