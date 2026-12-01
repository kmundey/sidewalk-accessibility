"""
West Campus Sidewalk Accessibility — Streamlit dashboard
=========================================================

Run it:
    pip install -r requirements.txt
    streamlit run app.py

Put Image_Summary.csv next to this file, or upload it from the sidebar.

What's interactive:
  * Sidebar filters: capture years, image status, minimum images per block
  * Sliders: block size, issue-score weights, point size, map opacity
  * Map: switch between individual images and blocks, choose what colors them
    and the color scheme, then CLICK a dot or block to inspect it
  * Ranking table: click a row to inspect that block
  * Optional Mapillary token: shows the actual street photo for a clicked image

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

DATA_FILE = Path(__file__).parent / "Image_Summary.csv"
FEATURES = {
    "has_sidewalk": "Sidewalk",
    "has_driveway": "Driveway",
    "has_cone": "Traffic cone",
    "has_crosswalk": "Crosswalk (zebra)",
    "has_curb_cut": "Curb cut / ramp",
    "has_ped_signal": "Pedestrian signal",
    "has_crosswalk_plain": "Crosswalk (plain)",
    "has_temp_barrier": "Temporary barrier",
}
STATUS_COLORS = {
    "Sidewalk detected": "#2f6fdf",
    "No sidewalk detected": "#d1402f",
}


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
    # Flags used throughout the dashboard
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


def block_table(df: pd.DataFrame, weights: dict, min_images: int) -> pd.DataFrame:
    g = df.groupby("block").agg(
        lon=("block_lon", "first"),
        lat=("block_lat", "first"),
        images=("id", "size"),
        gap_rate=("gap", "mean"),
        blockage_rate=("blockage", "mean"),
        crossing_images=("crossing", "sum"),
        crossing_no_cut=("crossing_no_cut", "sum"),
        latest_year=("year", "max"),
    ).reset_index()
    g["crossing_no_cut_rate"] = np.where(
        g["crossing_images"] > 0, g["crossing_no_cut"] / g["crossing_images"].clip(lower=1), np.nan
    )
    for c in ["gap_rate", "blockage_rate", "crossing_no_cut_rate"]:
        g[c] = (g[c] * 100).round(1)

    # Weighted issue score; a block with no crossings photographed is scored
    # on the flags it does have, so it isn't rewarded with a 0.
    w_gap, w_blk, w_x = weights["gap"], weights["blockage"], weights["crossing"]
    num = g["gap_rate"] * w_gap + g["blockage_rate"] * w_blk + g["crossing_no_cut_rate"].fillna(0) * w_x
    den = w_gap + w_blk + np.where(g["crossing_no_cut_rate"].notna(), w_x, 0)
    g["issue_score"] = np.where(den > 0, num / np.where(den > 0, den, 1), 0).round(1)
    g["well_covered"] = g["images"] >= min_images
    return g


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
# Sidebar: data, filters, sliders, styling
# --------------------------------------------------------------------------
st.sidebar.title("Controls")

uploaded = st.sidebar.file_uploader("Image summary CSV", type="csv", help="Defaults to Image_Summary.csv next to app.py")
if uploaded is not None:
    raw = load_data(uploaded)
elif DATA_FILE.exists():
    raw = load_data(DATA_FILE)
else:
    st.info("Upload **Image_Summary.csv** in the sidebar to start.")
    st.stop()

st.sidebar.subheader("Filters")
years = sorted(raw["year"].dropna().astype(int).unique())
pick_years = st.sidebar.multiselect("Capture years", years, default=years)

status_options = ["Sidewalk detected", "No sidewalk detected", "Possible blockage", "Crossing, no curb cut"]
pick_status = st.sidebar.multiselect(
    "Show images that are…", status_options, default=status_options[:2],
    help="An image is kept if it matches any selected status.",
)
feature_filter = st.sidebar.multiselect(
    "…and contain these features (optional)", list(FEATURES.values()),
    help="Keep only images where all of these were detected.",
)

st.sidebar.subheader("Blocks and scoring")
block_m = st.sidebar.slider("Block size (metres)", 50, 300, 110, step=10)
min_images = st.sidebar.slider("Minimum images to rank a block", 1, 50, 10)
st.sidebar.caption("Issue-score weights (how much each flag counts)")
w_gap = st.sidebar.slider("No sidewalk detected", 0.0, 1.0, 0.5, 0.05)
w_blk = st.sidebar.slider("Cone or barrier", 0.0, 1.0, 0.25, 0.05)
w_x = st.sidebar.slider("Crossing with no curb cut", 0.0, 1.0, 0.25, 0.05)
weights = {"gap": w_gap, "blockage": w_blk, "crossing": w_x}

st.sidebar.subheader("Map style")
map_style = st.sidebar.selectbox("Basemap", ["carto-positron", "open-street-map", "carto-darkmatter"])
color_scale = st.sidebar.selectbox("Block color scheme", ["Reds", "OrRd", "YlOrRd", "Viridis", "Plasma", "Cividis"])
point_size = st.sidebar.slider("Dot size", 3, 15, 7)
opacity = st.sidebar.slider("Opacity", 0.2, 1.0, 0.8, 0.05)

st.sidebar.subheader("Street photos (optional)")
token = st.sidebar.text_input(
    "Mapillary client token", type="password",
    help="Free from mapillary.com/dashboard/developers. Lets the app show the photo for a clicked image.",
)

# --------------------------------------------------------------------------
# Apply filters
# --------------------------------------------------------------------------
df = raw[raw["year"].isin(pick_years)]
status_mask = pd.Series(False, index=df.index)
if "Sidewalk detected" in pick_status:
    status_mask |= df["has_sidewalk"]
if "No sidewalk detected" in pick_status:
    status_mask |= df["gap"]
if "Possible blockage" in pick_status:
    status_mask |= df["blockage"]
if "Crossing, no curb cut" in pick_status:
    status_mask |= df["crossing_no_cut"]
df = df[status_mask]
name_to_col = {v: k for k, v in FEATURES.items()}
for f in feature_filter:
    df = df[df[name_to_col[f]]]

if df.empty:
    st.warning("No images match these filters. Loosen them in the sidebar.")
    st.stop()

# Block scores always use every image from the chosen years, so a status filter
# changes what you see on the map, not the block rates themselves.
scored = assign_blocks(raw[raw["year"].isin(pick_years)], block_m)
blocks = block_table(scored, weights, min_images)
df = df.merge(scored[["id", "block"]], on="id", how="left")

# --------------------------------------------------------------------------
# Header and KPIs
# --------------------------------------------------------------------------
st.title("West Campus sidewalk accessibility")
base = raw[raw["year"].isin(pick_years)]
ranked = blocks[blocks["well_covered"]]
hot = ranked[ranked["gap_rate"] > 50]
top = ranked.sort_values(["gap_rate", "images"], ascending=False).head(1)
st.markdown(
    f"A sidewalk was detected in **{base['has_sidewalk'].mean():.1%}** of **{len(base):,}** street-level images "
    f"({min(pick_years)}–{max(pick_years)}). **{len(hot)}** well-covered blocks have no sidewalk detected in more "
    f"than half their images"
    + (f", led by block **{top.iloc[0]['block']}** ({top.iloc[0]['gap_rate']:.1f}%)." if len(top) else ".")
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Images analyzed", f"{len(base):,}", help="Images in the selected years")
k2.metric("Sidewalk detected", f"{base['has_sidewalk'].mean():.1%}")
k3.metric("Possible blockage", f"{base['blockage'].mean():.1%}", help="Traffic cone or temporary barrier in the image")
xing = base["crossing"].sum()
k4.metric(
    "Crossings with no curb cut detected",
    f"{(base['crossing_no_cut'].sum() / xing):.1%}" if xing else "—",
    help="Of images showing a crosswalk or pedestrian signal",
)

tab_map, tab_rank, tab_feat, tab_cov, tab_data = st.tabs(
    ["🗺️ Map", "🏆 Priority ranking", "🔍 Detections", "📅 Coverage", "📄 Data"]
)

# --------------------------------------------------------------------------
# Map tab
# --------------------------------------------------------------------------
with tab_map:
    c1, c2 = st.columns([1, 1])
    view = c1.radio("Show", ["Individual images", "Blocks"], horizontal=True)
    if view == "Blocks":
        color_by = c2.selectbox(
            "Color blocks by",
            ["issue_score", "gap_rate", "blockage_rate", "crossing_no_cut_rate", "images", "latest_year"],
            format_func=lambda c: {
                "issue_score": "Issue score", "gap_rate": "No sidewalk detected (%)",
                "blockage_rate": "Cone or barrier (%)", "crossing_no_cut_rate": "Crossing, no curb cut (%)",
                "images": "Number of images", "latest_year": "Latest capture year",
            }[c],
        )
        only_ranked = c2.checkbox(f"Only blocks with ≥ {min_images} images", value=False)

    center = {"lat": base["lat"].mean(), "lon": base["lon"].mean()}
    map_col, detail_col = st.columns([3, 2])

    with map_col:
        if view == "Individual images":
            fig = px.scatter_map(
                df, lat="lat", lon="lon", color="status", color_discrete_map=STATUS_COLORS,
                custom_data=["id"], hover_name="status",
                hover_data={"captured_at": "|%Y-%m-%d", "block": True, "lat": False, "lon": False, "status": False},
                zoom=14.6, center=center, height=640, opacity=opacity, map_style=map_style,
            )
            fig.update_traces(marker={"size": point_size})
        else:
            b = blocks[blocks["well_covered"]] if only_ranked else blocks
            fig = px.scatter_map(
                b, lat="lat", lon="lon", color=color_by, size="images", size_max=point_size * 3,
                color_continuous_scale=color_scale, custom_data=["block"], hover_name="block",
                hover_data={"images": True, "gap_rate": ":.1f", "blockage_rate": ":.1f",
                            "crossing_no_cut_rate": ":.1f", "issue_score": ":.1f", "latest_year": True,
                            "lat": False, "lon": False},
                zoom=14.6, center=center, height=640, opacity=opacity, map_style=map_style,
            )
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.02, x=0))
        event = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key=f"map_{view}")
        st.caption("Click a dot to inspect it (shift-click or lasso to pick several). "
                   "A missing detection can mean a hidden sidewalk, not a missing one.")

    with detail_col:
        pts = selected_points(event)
        if not pts:
            st.subheader("Click something on the map")
            st.write("Pick a dot to see what the detector found there, or switch to **Blocks** and pick a block "
                     "to see its scores.")
            # Fallback picker, in case clicking isn't convenient
            pick = st.selectbox("…or choose a block", ["—"] + ranked.sort_values("issue_score", ascending=False)["block"].tolist())
            pts = [{"customdata": [pick]}] if pick != "—" else []
            view_for_detail = "Blocks" if pts else view
        else:
            view_for_detail = view

        if pts and view_for_detail == "Individual images":
            ids = [p["customdata"][0] for p in pts]
            sel = df[df["id"].isin(ids)]
            if len(sel) == 1:
                r = sel.iloc[0]
                st.subheader("✅ Sidewalk detected" if r["has_sidewalk"] else "⚠️ No sidewalk detected")
                st.write(f"Captured **{r['captured_at']:%b %d, %Y}** · block **{r['block']}**")
                found = [name for col, name in FEATURES.items() if r[col]]
                st.write("Detected: " + (", ".join(found) if found else "nothing"))
                if token:
                    url = mapillary_thumb(r["id"], token)
                    if url:
                        st.image(url, caption="© Mapillary contributors, CC BY-SA")
                    else:
                        st.caption("Couldn't fetch the photo with that token.")
                st.link_button("Open photo on Mapillary", r["mapillary_url"])
            else:
                st.subheader(f"{len(sel)} images selected")
                st.metric("With sidewalk detected", f"{sel['has_sidewalk'].mean():.0%}")
                st.dataframe(
                    sel[["captured_at", "status", "block", "mapillary_url"]],
                    column_config={"mapillary_url": st.column_config.LinkColumn("Photo", display_text="Open")},
                    hide_index=True, width="stretch",
                )
        elif pts:
            bid = pts[0]["customdata"][0]
            row = blocks[blocks["block"] == bid]
            if len(row):
                r = row.iloc[0]
                st.subheader(f"Block {bid}")
                if not r["well_covered"]:
                    st.warning(f"Only {r['images']} images here, so treat these rates with caution.")
                m1, m2 = st.columns(2)
                m1.metric("Images", int(r["images"]))
                m2.metric("Issue score", f"{r['issue_score']:.1f}")
                m1.metric("No sidewalk detected", f"{r['gap_rate']:.1f}%")
                m2.metric("Cone or barrier", f"{r['blockage_rate']:.1f}%")
                m1.metric("Crossing, no curb cut",
                          "—" if pd.isna(r["crossing_no_cut_rate"]) else f"{r['crossing_no_cut_rate']:.1f}%")
                m2.metric("Latest image", int(r["latest_year"]))
                imgs = scored[scored["block"] == bid]
                mini = px.pie(imgs, names="status", color="status", color_discrete_map=STATUS_COLORS, hole=0.55, height=220)
                mini.update_layout(margin=dict(l=0, r=0, t=10, b=0), showlegend=True)
                st.plotly_chart(mini, width="stretch")
                with st.expander("Photos in this block"):
                    st.dataframe(
                        imgs[["captured_at", "status", "mapillary_url"]].sort_values("status"),
                        column_config={"mapillary_url": st.column_config.LinkColumn("Photo", display_text="Open")},
                        hide_index=True, width="stretch",
                    )

# --------------------------------------------------------------------------
# Ranking tab
# --------------------------------------------------------------------------
with tab_rank:
    c1, c2 = st.columns([2, 1])
    rank_by = c1.selectbox(
        "Rank blocks by", ["issue_score", "gap_rate", "blockage_rate", "crossing_no_cut_rate"],
        format_func=lambda c: {"issue_score": "Issue score (uses your weights)", "gap_rate": "No sidewalk detected",
                               "blockage_rate": "Cone or barrier", "crossing_no_cut_rate": "Crossing, no curb cut"}[c],
    )
    top_n = c2.slider("How many blocks", 5, max(5, len(ranked)), min(15, max(5, len(ranked))))
    table = ranked.sort_values([rank_by, "images"], ascending=False).head(top_n)
    st.caption(f"Blocks with at least {min_images} images. Weights: no sidewalk {w_gap:.2f}, "
               f"blockage {w_blk:.2f}, crossing {w_x:.2f}. Click a row for details.")

    pct = lambda label: st.column_config.ProgressColumn(label, format="%.1f%%", min_value=0, max_value=100)
    rank_event = st.dataframe(
        table[["block", "images", "gap_rate", "blockage_rate", "crossing_no_cut_rate", "latest_year", "issue_score"]],
        column_config={
            "block": "Block", "images": "Images", "latest_year": st.column_config.NumberColumn("Latest", format="%d"),
            "gap_rate": pct("No sidewalk"), "blockage_rate": pct("Cone/barrier"),
            "crossing_no_cut_rate": pct("Crossing, no cut"), "issue_score": pct("Issue score"),
        },
        hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
    )
    rows = rank_event.selection.rows if hasattr(rank_event, "selection") else []
    if rows:
        r = table.iloc[rows[0]]
        imgs = scored[scored["block"] == r["block"]]
        st.markdown(f"#### Block {r['block']}: {len(imgs)} images")
        zoom = px.scatter_map(
            imgs, lat="lat", lon="lon", color="status", color_discrete_map=STATUS_COLORS,
            zoom=17, height=380, map_style=map_style, hover_data={"captured_at": "|%Y-%m-%d"},
        )
        zoom.update_traces(marker={"size": 10})
        zoom.update_layout(margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(zoom, width="stretch")

    bar = px.bar(table.sort_values(rank_by), x=rank_by, y="block", orientation="h",
                 color=rank_by, color_continuous_scale=color_scale, height=max(300, 26 * len(table)),
                 labels={rank_by: "Percent", "block": ""})
    bar.update_layout(margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
    st.plotly_chart(bar, width="stretch")
    st.download_button("Download block scores (CSV)", blocks.to_csv(index=False), "block_scores.csv", "text/csv")

# --------------------------------------------------------------------------
# Detections tab
# --------------------------------------------------------------------------
with tab_feat:
    feat = pd.DataFrame({
        "feature": list(FEATURES.values()),
        "share": [base[c].mean() * 100 for c in FEATURES],
        "images": [int(base[c].sum()) for c in FEATURES],
    }).sort_values("share")
    fig = px.bar(feat, x="share", y="feature", orientation="h", text=feat["share"].map("{:.1f}%".format),
                 hover_data={"images": True, "share": ":.1f"}, labels={"share": "% of images", "feature": ""},
                 color="share", color_continuous_scale=color_scale, height=380)
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")
    st.info("A curb cut detection means a ramp is visible, not that it meets ADA slope or surface rules.")

    st.markdown("##### How often features appear together")
    co = base[list(FEATURES)].astype(int)
    co.columns = list(FEATURES.values())
    heat = (co.T @ co) / len(base) * 100
    hfig = px.imshow(heat.round(1), text_auto=".1f", color_continuous_scale=color_scale, aspect="auto",
                     labels={"color": "% of images"}, height=460)
    st.plotly_chart(hfig, width="stretch")

# --------------------------------------------------------------------------
# Coverage tab
# --------------------------------------------------------------------------
with tab_cov:
    c1, c2 = st.columns(2)
    by_year = base.groupby("year").size().reset_index(name="images")
    yfig = px.bar(by_year, x="year", y="images", text="images", height=320, labels={"year": "Capture year"})
    yfig.update_xaxes(type="category")
    c1.plotly_chart(yfig, width="stretch")
    hist = px.histogram(blocks, x="images", nbins=30, height=320, labels={"images": "Images per block"})
    hist.add_vline(x=min_images, line_dash="dash", annotation_text=f"ranking cutoff ({min_images})")
    c2.plotly_chart(hist, width="stretch")
    low = (~blocks["well_covered"]).sum()
    st.write(f"**{low}** of **{len(blocks)}** blocks with images have fewer than {min_images} images and are left "
             f"out of the ranking. The newest imagery is from **{int(base['year'].max())}**, so sidewalks built or "
             f"removed since then won't show.")

    st.markdown("##### Validation")
    st.caption("Not measured yet: hand-label a sample of flagged and unflagged images and report precision and "
               "recall for each flag here.")

# --------------------------------------------------------------------------
# Data tab
# --------------------------------------------------------------------------
with tab_data:
    st.write(f"{len(df):,} images match the current filters.")
    st.dataframe(
        df[["id", "captured_at", "status", "block", *FEATURES, "mapillary_url"]],
        column_config={"mapillary_url": st.column_config.LinkColumn("Photo", display_text="Open")},
        hide_index=True, width="stretch", height=420,
    )
    st.download_button("Download filtered images (CSV)", df.to_csv(index=False), "filtered_images.csv", "text/csv")

with st.expander("Definitions and limitations"):
    st.markdown(
        "- **No sidewalk detected (possible gap):** the detector found no sidewalk in the image. That can be a real "
        "gap or one hidden by a parked car, tree, shadow or camera angle.\n"
        "- **Possible blockage:** a traffic cone or temporary barrier anywhere in the image.\n"
        "- **Crossing, no curb cut:** a crosswalk or pedestrian signal with no curb cut or ramp detected.\n"
        "- **Blocks:** a square grid sized by the slider. It stands in for street segments until OpenStreetMap or "
        "City of Austin centerlines are added.\n"
        "- **Coverage bias:** heavily photographed areas can raise more flags than sparse ones.\n"
        "- Imagery and detections © Mapillary contributors, CC BY-SA."
    )
