"""
West Campus Sidewalk Accessibility — Streamlit dashboard (MVP, six-question version)
====================================================================================

Run it:
    pip install streamlit pandas numpy plotly requests
    streamlit run app.py

Put Image_Summary.csv (or image_summary.csv) next to this file, or upload it from the sidebar.

One scrolling page. A large map stays pinned on the left; the six questions scroll on the right:
  1 Trust -> 2 Scale -> 3 Where -> 4 Pattern -> 5 Need -> 6 Decide
The "Map shows" switch (or the "Show on map" button in each section) recolors the map for that question.

Imagery and detections © Mapillary contributors, CC BY-SA.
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
# Constants (all of these are ASSUMPTIONS the team chose; change them here)
# --------------------------------------------------------------------------
DATA_FILES = [Path(__file__).parent / n for n in ("Image_Summary.csv", "image_summary.csv")]
MAP_STYLE = "carto-positron"

ISSUE_WEIGHT = {"gap": 3, "cut": 3}   # severity of each issue type, 1 (minor) to 3 (blocks the route)
MIN_CROSSINGS = 2                     # crossing images needed before a block's curb-cut rate is trusted
TOP_SHARE = 1 / 3                     # top third of flagged blocks by need count as "high need"
SHORT_MAX = 3                         # clusters of 1-3 flagged blocks = short break, 4+ = corridor
CORRIDOR_MIN = SHORT_MAX + 1

STATUS_COLORS = {"Sidewalk detected": "#2f6fdf", "No sidewalk detected": "#d1402f"}
CATEGORY_COLORS = {
    "Possible gap": "#d1402f",
    "Crossing, no curb cut": "#e8a33d",
    "Gap + crossing, no curb cut": "#7a1f17",
    "No flag": "#2f6fdf",
    "No data / too few images": "#bdbdbd",
}
TIER_LABELS = {1: "Tier 1: ramp retrofit", 2: "Tier 2: short gap fill", 3: "Tier 3: new sidewalk segment"}
LAYER_COVERAGE = "1 · Coverage"
LAYER_FLAGS = "3 · Flags"
LAYER_PATTERN = "4 · Connected breaks"
LAYER_NEED = "5 · Need score"
LAYER_ACTION = "6 · Action"
LAYERS = [LAYER_COVERAGE, LAYER_FLAGS, LAYER_PATTERN, LAYER_NEED, LAYER_ACTION]
NONE_GROUP = "Not flagged / no data"
BIN_COLORS = {"1 block (isolated)": "#e8a33d", "2–3 blocks": "#d1402f", "4+ blocks (corridor)": "#7a1f17", NONE_GROUP: "#d9d9d9"}
ACTION_COLORS = {"Fix first": "#2f6fdf", "Plan and fund": "#e8a33d", "Later": "#bdbdbd", NONE_GROUP: "#e6e6e6"}
BIN_ORDER = ["1 block (isolated)", f"2–{SHORT_MAX} blocks", f"{CORRIDOR_MIN}+ blocks (corridor)"]
ACTION_ORDER = {"Fix first": 0, "Plan and fund": 1, "Later": 2}


# --------------------------------------------------------------------------
# Data loading and preparation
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
    df["status"] = np.where(df["has_sidewalk"], "Sidewalk detected", "No sidewalk detected")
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
    out["bcol"] = ((out["lon"] - lon0) // dlon).astype(int)
    out["brow"] = ((out["lat"] - lat0) // dlat).astype(int)
    out["block"] = [f"{col_label(c)}{r + 1}" for c, r in zip(out["bcol"], out["brow"])]
    out["block_lon"] = lon0 + (out["bcol"] + 0.5) * dlon
    out["block_lat"] = lat0 + (out["brow"] + 0.5) * dlat
    return out


def cluster_info(cells) -> dict:
    """Group touching grid cells (8 neighbours) into clusters. Returns {(col,row): (cluster_id, size)}."""
    cells = set(cells)
    seen, info, cid = set(), {}, 0
    for start in cells:
        if start in seen:
            continue
        cid += 1
        seen.add(start)
        stack, comp = [start], []
        while stack:
            c, r = stack.pop()
            comp.append((c, r))
            for dc in (-1, 0, 1):
                for dr in (-1, 0, 1):
                    n = (c + dc, r + dr)
                    if n in cells and n not in seen:
                        seen.add(n)
                        stack.append(n)
        for cell in comp:
            info[cell] = (cid, len(comp))
    return info


def size_bin(size: int) -> str:
    if size <= 1:
        return BIN_ORDER[0]
    if size <= SHORT_MAX:
        return BIN_ORDER[1]
    return BIN_ORDER[2]


def block_table(df: pd.DataFrame, min_images: int, threshold: float, expo_w: float) -> pd.DataFrame:
    """One row per block: rates (Q2/Q3), flags and category (Q3), clusters (Q4), need (Q5), tier/action (Q6)."""
    g = df.groupby("block").agg(
        lon=("block_lon", "first"), lat=("block_lat", "first"),
        bcol=("bcol", "first"), brow=("brow", "first"),
        images=("id", "size"),
        gap_rate=("gap", "mean"),
        crossing_images=("crossing", "sum"),
        crossing_no_cut=("crossing_no_cut", "sum"),
        latest_year=("year", "max"),
    ).reset_index()
    g["gap_rate"] = (g["gap_rate"] * 100).round(1)
    has_cross = g["crossing_images"] >= MIN_CROSSINGS
    g["cut_rate"] = np.where(has_cross, g["crossing_no_cut"] / g["crossing_images"].clip(lower=1) * 100, np.nan)
    g["cut_rate"] = g["cut_rate"].round(1)

    # Q3: flags and map category
    g["well_covered"] = g["images"] >= min_images
    g["flag_gap"] = g["well_covered"] & (g["gap_rate"] > threshold)
    g["flag_cut"] = g["well_covered"] & has_cross & (g["cut_rate"] > threshold)
    g["category"] = np.select(
        [~g["well_covered"], g["flag_gap"] & g["flag_cut"], g["flag_gap"], g["flag_cut"]],
        ["No data / too few images", "Gap + crossing, no curb cut", "Possible gap", "Crossing, no curb cut"],
        default="No flag",
    )

    # Q4: clusters of touching flagged blocks
    flagged = g["flag_gap"] | g["flag_cut"]
    info = cluster_info(zip(g.loc[flagged, "bcol"], g.loc[flagged, "brow"]))
    g["cluster_id"] = [info.get((c, r), (0, 0))[0] for c, r in zip(g["bcol"], g["brow"])]
    g["cluster_size"] = [info.get((c, r), (0, 0))[1] for c, r in zip(g["bcol"], g["brow"])]

    # Q5: need = severity x exposure
    w_gap, w_cut = ISSUE_WEIGHT["gap"], ISSUE_WEIGHT["cut"]
    num = w_gap * g["gap_rate"] / 100 + w_cut * g["cut_rate"].fillna(0) / 100
    den = w_gap + np.where(has_cross, w_cut, 0)
    g["severity"] = num / den                                    # 0 to 1
    g["crossing_rate"] = g["crossing_images"] / g["images"]      # crossings per image, so busy-camera blocks aren't favored
    max_x = g.loc[g["well_covered"], "crossing_rate"].max() if g["well_covered"].any() else 0
    g["exposure"] = (g["crossing_rate"] / max_x).clip(upper=1.0) if max_x and max_x > 0 else 0.0   # 0 to 1
    g["need"] = (100 * g["severity"] * ((1 - expo_w) + expo_w * g["exposure"])).round(1)

    # Q6: effort tier and action label (flagged, well-covered blocks only)
    g["tier"] = np.select(
        [g["flag_gap"] & (g["cluster_size"] >= CORRIDOR_MIN), g["flag_gap"], g["flag_cut"]], [3, 2, 1], default=0
    )
    g["action"] = ""
    if flagged.any():
        cutoff = g.loc[flagged, "need"].quantile(1 - TOP_SHARE)
        high = flagged & (g["need"] >= cutoff)
        g["action"] = np.select(
            [flagged & high & (g["tier"] <= 2), flagged & high & (g["tier"] == 3), flagged],
            ["Fix first", "Plan and fund", "Later"], default="",
        )

    # Map layers: group labels for the Q4 and Q6 map views
    g["break_group"] = np.where(flagged, g["cluster_size"].map(size_bin), NONE_GROUP)
    g["action_group"] = np.where(g["action"] == "", NONE_GROUP, g["action"])
    return g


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


def pct_fmt(v) -> str:
    return "—" if pd.isna(v) else f"{v:.1f}%"


# --------------------------------------------------------------------------
# Sidebar: data and the few controls that matter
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

st.sidebar.subheader("Blocks and flags")
block_m = st.sidebar.slider("Block size (metres)", 50, 300, 110, step=10)
min_images = st.sidebar.slider("Minimum images to trust a block", 1, 50, 10)
threshold = st.sidebar.slider(
    "Flag a block when more than this % of its images show the issue", 20, 90, 50, step=5,
    help="Applies to 'no sidewalk detected' and to 'crossing with no curb cut'.",
)

st.sidebar.subheader("Need score")
expo_w = st.sidebar.slider(
    "How much exposure counts", 0.0, 1.0, 0.5, 0.05,
    help="0 = rank by issue severity only. 1 = severity is fully multiplied by exposure (crossings per image).",
)

st.sidebar.subheader("Street photos (optional)")
token = st.sidebar.text_input(
    "Mapillary client token", type="password",
    help="Free from mapillary.com/dashboard/developers. Shows example photos for a clicked block.",
)

# --------------------------------------------------------------------------
# Build the block table once; every tab reads from it
# --------------------------------------------------------------------------
if not pick_years:
    st.warning("Pick at least one capture year in the sidebar.")
    st.stop()
base = raw[raw["year"].isin(pick_years)]
scored = assign_blocks(base, block_m)
blocks = block_table(scored, min_images, threshold, expo_w)
ranked = blocks[blocks["well_covered"]]
flagged = blocks[blocks["flag_gap"] | blocks["flag_cut"]]

# --------------------------------------------------------------------------
# Session state, linked selection, and map helpers
# --------------------------------------------------------------------------
st.session_state.setdefault("layer", LAYER_FLAGS)
st.session_state.setdefault("sel", None)            # the block currently highlighted on the map
st.session_state.setdefault("pick_block", "—")
st.session_state.setdefault("last_map_pick", None)
st.session_state.setdefault("last_table_pick", None)
if "pending_sel" in st.session_state:               # set by the priority table, applied before widgets are built
    st.session_state["sel"] = st.session_state["pick_block"] = st.session_state.pop("pending_sel")


def set_layer(name: str):
    st.session_state["layer"] = name


def layer_button(name: str, key: str):
    st.button(f"Show on map: {name}", key=key, on_click=set_layer, args=(name,))


def on_pick():
    v = st.session_state["pick_block"]
    st.session_state["sel"] = None if v == "—" else v


def build_map(layer: str, selected):
    m = blocks
    hover = {"images": True, "gap_rate": ":.1f", "cut_rate": ":.1f", "need": ":.1f", "latest_year": True,
             "lat": False, "lon": False}
    kw = dict(lat="lat", lon="lon", custom_data=["block"], hover_name="block", zoom=14.6,
              center={"lat": base["lat"].mean(), "lon": base["lon"].mean()}, height=540, opacity=0.85,
              map_style=MAP_STYLE)
    if layer == LAYER_COVERAGE:
        fig = px.scatter_map(m, color="images", color_continuous_scale="Blues",
                             range_color=(0, float(max(m["images"].quantile(0.95), 1))),
                             hover_data=hover, labels={"images": "Images"}, **kw)
    elif layer == LAYER_PATTERN:
        fig = px.scatter_map(m, color="break_group", color_discrete_map=BIN_COLORS,
                             category_orders={"break_group": list(BIN_COLORS)},
                             hover_data={**hover, "break_group": False}, **kw)
    elif layer == LAYER_NEED:
        fig = px.scatter_map(m[m["well_covered"]], color="need", color_continuous_scale="Reds", range_color=(0, 100),
                             hover_data=hover, labels={"need": "Need"}, **kw)
    elif layer == LAYER_ACTION:
        fig = px.scatter_map(m, color="action_group", color_discrete_map=ACTION_COLORS,
                             category_orders={"action_group": list(ACTION_COLORS)},
                             hover_data={**hover, "action_group": False}, **kw)
    else:
        fig = px.scatter_map(m, color="category", color_discrete_map=CATEGORY_COLORS,
                             category_orders={"category": list(CATEGORY_COLORS)},
                             hover_data={**hover, "category": False}, **kw)
    fig.update_traces(marker={"size": 14})
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.02, x=0, title=""))
    row = blocks[blocks["block"] == selected] if selected else blocks.iloc[0:0]
    if len(row):  # dark ring drawn underneath the selected block's dot
        ring = go.Scattermap(lat=row["lat"], lon=row["lon"], mode="markers", marker=dict(size=24, color="#111111"),
                             hoverinfo="skip", showlegend=False)
        fig.data = (ring,) + tuple(fig.data)
    return fig


# --------------------------------------------------------------------------
# Header and KPIs
# --------------------------------------------------------------------------
st.title("West Campus sidewalk accessibility")
st.markdown(
    "**Decision:** which West Campus sidewalk gaps should the City fix first? "
    "Scroll the six sections on the right, from *can I trust this data?* to *what do we fix first?*, "
    "and use the map on the left to see where each result sits. Clicking a block on the map or a row in a table highlights it."
)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Images analyzed", f"{len(base):,}")
k2.metric("Blocks with enough images", f"{len(ranked):,} of {len(blocks):,}")
k3.metric("Flagged blocks", f"{len(flagged):,}")
k4.metric("Newest imagery", int(base["year"].max()))

# Pin the map column while the right column scrolls (wide screens only)
st.markdown(
    """<style>
    @media (min-width: 900px) {
      div[data-testid="stColumn"]:has(#sticky-map), div[data-testid="column"]:has(#sticky-map) {
        position: sticky; top: 4rem; align-self: flex-start;
      }
    }
    </style>""",
    unsafe_allow_html=True,
)

map_col, flow_col = st.columns([3, 2], gap="large")

# --------------------------------------------------------------------------
# LEFT: one big map, pinned
# --------------------------------------------------------------------------
with map_col:
    st.markdown('<div id="sticky-map"></div>', unsafe_allow_html=True)
    st.radio("Map shows", LAYERS, key="layer", horizontal=True)
    event = st.plotly_chart(build_map(st.session_state["layer"], st.session_state["sel"]), width="stretch",
                            on_select="rerun", selection_mode="points", key="main_map")
    for p in selected_points(event):
        cd = p.get("customdata")
        if cd and cd[0] != st.session_state["last_map_pick"]:
            st.session_state["last_map_pick"] = cd[0]
            st.session_state["sel"] = st.session_state["pick_block"] = cd[0]
            break

    sel_row = blocks[blocks["block"] == st.session_state["sel"]]
    if len(sel_row):
        r = sel_row.iloc[0]
        line = (f"**Block {r['block']}** · {r['category']} · {int(r['images'])} images · "
                f"no sidewalk {pct_fmt(r['gap_rate'])} · crossing, no curb cut {pct_fmt(r['cut_rate'])} · "
                f"need {r['need']:.0f}")
        if r["tier"] > 0:
            line += f" · {TIER_LABELS[int(r['tier'])]} · **{r['action']}**"
        st.markdown(line)
    else:
        st.caption("Click a block on the map, or pick one in section 3, to inspect it. "
                   "A missing sidewalk detection can mean a hidden sidewalk (parked car, tree, shadow), not a missing one.")

# --------------------------------------------------------------------------
# RIGHT: the six questions, in order
# --------------------------------------------------------------------------
with flow_col:
    # ---- 1 Trust ----
    st.subheader("1 · How much can I trust the data?")
    st.caption("Orient: where is there enough imagery, and how recent is it?")
    layer_button(LAYER_COVERAGE, "btn1")
    c1, c2 = st.columns(2)
    by_year = base.groupby("year").size().reset_index(name="images")
    yfig = px.bar(by_year, x="year", y="images", height=260, labels={"year": "Capture year", "images": "Images"},
                  title="Images by year")
    yfig.update_traces(marker_color="#2f6fdf")
    yfig.update_xaxes(type="category")
    yfig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    c1.plotly_chart(yfig, width="stretch")
    hist = px.histogram(blocks, x="images", nbins=30, height=260, labels={"images": "Images per block"},
                        title="Images per block")
    hist.update_traces(marker_color="#2f6fdf")
    hist.add_vline(x=min_images, line_dash="dash", annotation_text=f"cutoff ({min_images})")
    hist.update_layout(margin=dict(l=0, r=0, t=40, b=0), yaxis_title="Blocks")
    c2.plotly_chart(hist, width="stretch")
    low = int((~blocks["well_covered"]).sum())
    st.write(
        f"**{low}** of **{len(blocks)}** blocks with any imagery have fewer than {min_images} images and are shown as "
        f"*no data*. Imagery runs from **{int(base['year'].min())}** to **{int(base['year'].max())}**, so sidewalks "
        f"built or removed since then won't show."
    )
    st.caption("Detector accuracy has not been measured against hand-labeled photos. Treat every flag as a lead to "
               "check in the field, not a confirmed fact.")
    st.divider()

    # ---- 2 Scale ----
    st.subheader("2 · What kinds of issues exist, and how big are they?")
    st.caption("Orient: rates, not raw counts, so heavily photographed areas don't look worse.")
    xing = int(base["crossing"].sum())
    rates = pd.DataFrame({
        "issue": ["No sidewalk detected", "Crossing, no curb cut", "Cone or barrier"],
        "share": [base["gap"].mean() * 100,
                  base["crossing_no_cut"].sum() / xing * 100 if xing else 0.0,
                  base["blockage"].mean() * 100],
        "out of": ["all images", "images showing a crossing", "all images"],
    }).sort_values("share")
    rfig = px.bar(rates, x="share", y="issue", orientation="h", text=rates["share"].map("{:.1f}%".format),
                  hover_data={"out of": True, "share": ":.1f"}, labels={"share": "% of images", "issue": ""}, height=240)
    rfig.update_traces(marker_color="#d1402f")
    rfig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(rfig, width="stretch")
    m1, m2 = st.columns(2)
    m1.metric("Blocks flagged: possible gap", f"{int(ranked['flag_gap'].sum())} of {len(ranked)}")
    m2.metric("Blocks flagged: no curb cut", f"{int(ranked['flag_cut'].sum())} of {len(ranked)}")
    st.caption("A curb cut detection means a ramp is visible, not that it meets ADA slope or surface rules.")
    st.divider()

    # ---- 3 Where ----
    st.subheader("3 · Where are the problems?")
    st.caption("Diagnose: the map colors each block by flag. Gray means too few images to judge.")
    layer_button(LAYER_FLAGS, "btn3")
    options = ["—"] + blocks.sort_values("need", ascending=False)["block"].tolist()
    st.selectbox("Inspect a block", options, key="pick_block", on_change=on_pick)
    sel_id = st.session_state["sel"]
    if sel_id:
        imgs = scored[scored["block"] == sel_id]
        st.markdown(f"**Example photos from block {sel_id}** (images without a detected sidewalk first)")
        for _, im in imgs.sort_values("has_sidewalk").head(3).iterrows():
            if token:
                url = mapillary_thumb(im["id"], token)
                if url:
                    st.image(url, caption=f"{im['captured_at']:%b %d, %Y} · © Mapillary contributors, CC BY-SA")
            st.link_button(f"Open photo from {im['captured_at']:%b %d, %Y} on Mapillary", im["mapillary_url"],
                           key=f"photo_{im['id']}")
        if not token:
            st.caption("Add a Mapillary token in the sidebar to show photos here. Photos © Mapillary contributors, CC BY-SA.")
    st.divider()

    # ---- 4 Pattern ----
    st.subheader("4 · Are the problems isolated spots or long, continuous breaks?")
    st.caption("Explain: touching flagged blocks are grouped into clusters. Isolated spots point to spot repairs; "
               f"clusters of {CORRIDOR_MIN}+ blocks point to a corridor-level project.")
    layer_button(LAYER_PATTERN, "btn4")
    if flagged.empty:
        st.info("No blocks are flagged at the current threshold. Lower the flag threshold or block size in the sidebar.")
    else:
        clusters = flagged.drop_duplicates("cluster_id")[["cluster_id", "cluster_size"]].copy()
        clusters["bin"] = clusters["cluster_size"].map(size_bin)
        counts = clusters["bin"].value_counts().reindex(BIN_ORDER, fill_value=0).reset_index()
        counts.columns = ["bin", "clusters"]
        cfig = px.bar(counts, x="bin", y="clusters", text="clusters", height=280,
                      labels={"bin": "Size of connected break", "clusters": "Number of breaks"})
        cfig.update_traces(marker_color="#d1402f")
        cfig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(cfig, width="stretch")
        st.write(f"**{len(clusters)}** connected breaks: **{int(counts.loc[0, 'clusters'])}** isolated, "
                 f"**{int(counts.loc[2, 'clusters'])}** corridor-length ({CORRIDOR_MIN}+ blocks).")
        st.caption("Hypothesis (to confirm): most breaks are short, with a minority of long ones. Cluster sizes change "
                   "with block size and flag threshold, so check they hold when you move those.")
    st.divider()

    # ---- 5 Need ----
    st.subheader("5 · Which gaps matter most?")
    st.caption("Compare: need = severity × exposure. Use the sidebar slider to change how much exposure counts.")
    layer_button(LAYER_NEED, "btn5")
    top_n = st.slider("How many blocks to show", 5, max(5, min(40, len(ranked))), min(12, max(5, len(ranked))))
    table = ranked.sort_values(["need", "images"], ascending=False).head(top_n)
    nfig = px.bar(table.sort_values("need"), x="need", y="block", orientation="h", height=max(280, 24 * len(table)),
                  hover_data={"severity": ":.2f", "exposure": ":.2f", "images": True, "need": ":.1f"},
                  labels={"need": "Need score (0–100)", "block": ""})
    nfig.update_traces(marker_color="#d1402f")
    nfig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(nfig, width="stretch")
    st.caption(
        f"Severity (assumption): no sidewalk = {ISSUE_WEIGHT['gap']}, crossing with no curb cut = {ISSUE_WEIGHT['cut']}, "
        f"on a 1–3 scale. Exposure = share of a block's images showing a crossing, scaled 0–1; bus stops, campus "
        f"entrances and pedestrian counts are not included. Blocks with fewer than {min_images} images are excluded."
    )
    st.divider()

    # ---- 6 Decide ----
    st.subheader("6 · What should be fixed first?")
    st.caption("Decide: flagged blocks ranked by need, with a rough effort tier. Fix first = top third of need and "
               "Tier 1–2. Plan and fund = top third and Tier 3. Later = the rest.")
    layer_button(LAYER_ACTION, "btn6")
    tier_pick = st.multiselect("Effort tier", list(TIER_LABELS.values()), default=list(TIER_LABELS.values()))
    pri = flagged.copy()
    pri["effort"] = pri["tier"].map(TIER_LABELS)
    pri = pri[pri["effort"].isin(tier_pick)]
    pri["_order"] = pri["action"].map(ACTION_ORDER)
    pri = pri.sort_values(["_order", "need"], ascending=[True, False])
    if pri.empty:
        st.info("No flagged blocks match these filters. Widen the tier filter or lower the flag threshold.")
    else:
        st.caption("Click a row to highlight that block on the map.")
        shown = pri[["block", "action", "need", "effort", "cluster_size", "images"]]
        tbl_event = st.dataframe(
            shown,
            column_config={
                "block": "Block", "action": "Action",
                "need": st.column_config.ProgressColumn("Need", format="%.0f", min_value=0, max_value=100),
                "effort": "Effort tier",
                "cluster_size": st.column_config.NumberColumn("Connected blocks", format="%d"),
                "images": "Images",
            },
            hide_index=True, width="stretch", height=380, on_select="rerun", selection_mode="single-row",
        )
        rows = tbl_event.selection.rows if hasattr(tbl_event, "selection") else []
        if rows:
            picked = pri.iloc[rows[0]]["block"]
            if picked != st.session_state["last_table_pick"]:
                st.session_state["last_table_pick"] = picked
                st.session_state["pending_sel"] = picked
                st.rerun()
        st.download_button("Download priority list (CSV)", shown.to_csv(index=False), "priority_list.csv", "text/csv")

# --------------------------------------------------------------------------
# Footer: data and definitions
# --------------------------------------------------------------------------
with st.expander("Data: all block scores"):
    st.write(f"{len(blocks):,} blocks built from {len(base):,} images.")
    st.dataframe(blocks.drop(columns=["bcol", "brow", "cluster_id", "break_group", "action_group"]),
                 hide_index=True, width="stretch", height=380)
    st.download_button("Download all block scores (CSV)", blocks.to_csv(index=False), "block_scores.csv", "text/csv")

with st.expander("Definitions and limitations"):
    st.markdown(
        "- **Possible gap:** more than the flag threshold of a block's images show no sidewalk. It can be a real gap or one "
        "hidden by a parked car, tree, shadow or camera angle.\n"
        "- **Crossing, no curb cut:** among images showing a crosswalk or pedestrian signal, more than the threshold show "
        f"no curb cut or ramp. Needs at least {MIN_CROSSINGS} crossing images in the block.\n"
        "- **No data / too few images:** fewer images than the trust cutoff. These blocks are never ranked. "
        "Grid cells with no images at all are not drawn.\n"
        "- **Blocks:** a square grid sized by the slider. It stands in for street segments.\n"
        "- **Need score:** severity (assumed weights) × exposure (crossings per image). It is a judgment call, "
        "which is why the exposure weight is adjustable.\n"
        "- **Effort tier:** a rough guide from flag type and cluster size, not a cost estimate.\n"
        "- **Coverage bias:** heavily photographed areas can raise more flags than sparse ones. Rates, not counts, are used "
        "to reduce this.\n"
        "- **Left versus right side of the street** is not resolved.\n"
        "- Imagery and detections © Mapillary contributors, CC BY-SA."
    )
