"""
West Campus Sidewalk Inspection Planner — Streamlit dashboard
=============================================================

Run it:
    pip install streamlit pandas numpy plotly requests
    streamlit run app.py

Put Image_Summary.csv (or image_summary.csv) next to this file, or upload it from the sidebar.

DESIGN SEQUENCE (follows the final-project guidelines)
------------------------------------------------------
USER      A planner on the City of Austin sidewalk program who has a limited number of
          field-inspection days for West Campus, a dense student neighborhood next to UT.
NEED      Walking every block is too slow. The planner needs a defensible list of where
          to look first, built from evidence they can check.
DECISION  Which West Campus blocks should the inspection crew visit first this season?

QUESTIONS, in the order the planner answers them (orient -> compare -> diagnose -> decide)
  Part 1 · Orient
    Q1  Is there enough recent imagery to rely on?            views: images by year, images per block
    Q2  Which problems does the imagery flag most often?      view:  issue-rate bars
  Part 2 · Compare
    Q3  Where are the flags concentrated?                     views: map + block concentration bars
  Part 3 · Diagnose
    Q4  At crossings, is the problem a missing ramp?          view:  ramp vs. no ramp by block
    Q5  Do the flags repeat across years, or are they one-off photos?   view: block x year heatmap
  Part 4 · Decide
    Q6  Which blocks should the crew inspect first, and where?  views: ranked shortlist, clickable block map
    Q7  What will the crew find at a given block?             view:  block detail (trend + photo list)

STORYTELLING
  Every panel title is the data-driven takeaway (computed live), and the question it
  answers sits above it. The page opens with the answer ("the big idea") and the four
  parts explain why.

COLOR (three only)
  red    = no sidewalk detected
  orange = crossing without a ramp detected
  gray   = context: coverage, ramps detected, cones/barriers, labels
  The heatmap uses a light-gray-to-red ramp of the same red.

Imagery and detections © Mapillary contributors, CC BY-SA.
"""

from pathlib import Path
import math

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="West Campus Sidewalk Inspection Planner", page_icon="🚶", layout="wide")

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
DATA_FILES = [Path(__file__).parent / n for n in ("Image_Summary.csv", "image_summary.csv")]
MAP_STYLE = "carto-positron"
MIN_CROSSINGS = 2       # crossing images a block needs to count as "has crossings"
MIN_YEAR_IMAGES = 3     # images a block needs in a year for that year to count in Q5
TOP_N = 10              # blocks shown in the bar charts

# The whole app uses exactly three colors.
C_GAP, C_RAMP, C_NEUTRAL = "#d1402f", "#e8a33d", "#6b7280"
C_LIGHT = "#e5e7eb"     # a light tint of the gray, used only for backgrounds of the heatmap scale

# issue name -> (column in the data, color, small map offset in degrees so overlapping dots stay visible)
ISSUES = {
    "No sidewalk detected": ("gap", C_GAP, (0.0, 0.0)),
    "Crossing without ramp": ("crossing_no_cut", C_RAMP, (0.00003, 0.00003)),
    "Cone or barrier (temporary)": ("blockage", C_NEUTRAL, (-0.00003, -0.00003)),
}
ISSUE_COLORS = {name: v[1] for name, v in ISSUES.items()}
KIND_COLORS = {"No sidewalk detected": C_GAP, "Crossing without ramp": C_RAMP}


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
    df["noramp_only"] = df["crossing_no_cut"] & ~df["gap"]   # so each image counts once
    df["flag"] = df["gap"] | df["crossing_no_cut"]            # image shows a ranked issue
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


def assign_blocks(df: pd.DataFrame, block_m: int):
    """Snap every image to a square grid block of roughly block_m metres. Returns (df, dlat, dlon)."""
    lat0, lon0 = df["lat"].min(), df["lon"].min()
    dlat = block_m / 111_320
    dlon = block_m / (111_320 * math.cos(math.radians(df["lat"].mean())))
    out = df.copy()
    bcol = ((out["lon"] - lon0) // dlon).astype(int)
    brow = ((out["lat"] - lat0) // dlat).astype(int)
    out["block"] = [f"{col_label(c)}{r + 1}" for c, r in zip(bcol, brow)]
    out["block_lon"] = lon0 + (bcol + 0.5) * dlon
    out["block_lat"] = lat0 + (brow + 0.5) * dlat
    return out, dlat, dlon


def block_year_table(df: pd.DataFrame) -> pd.DataFrame:
    """Share of flagged images per block per year, compared with West Campus that year."""
    by = df.groupby(["block", "year"]).agg(images=("id", "size"), flagged=("flag", "sum")).reset_index()
    by["share"] = by["flagged"] / by["images"] * 100
    campus = df.groupby("year")["flag"].mean().mul(100).rename("campus_share")
    by = by.merge(campus, on="year")
    by["counted"] = by["images"] >= MIN_YEAR_IMAGES
    by["above"] = by["counted"] & (by["share"] > by["campus_share"])
    return by


def block_table(df: pd.DataFrame, by_year: pd.DataFrame, min_images: int) -> pd.DataFrame:
    g = df.groupby("block").agg(
        lon=("block_lon", "first"), lat=("block_lat", "first"),
        images=("id", "size"),
        flagged_n=("flag", "sum"),
        gap_n=("gap", "sum"),
        noramp_only_n=("noramp_only", "sum"),
        crossing_n=("crossing", "sum"),
        ramp_n=("crossing_ramp", "sum"),
        no_ramp_n=("crossing_no_cut", "sum"),
        latest_year=("year", "max"),
    ).reset_index()
    g["gap_share"] = g["gap_n"] / g["images"] * 100              # % of images with no sidewalk
    g["noramp_share"] = g["noramp_only_n"] / g["images"] * 100   # % with a crossing, no ramp (sidewalk present)
    g["issue_share"] = g["gap_share"] + g["noramp_share"]        # % showing either issue, each image once
    g["well_covered"] = g["images"] >= min_images
    yrs = by_year.groupby("block").agg(years_counted=("counted", "sum"), years_above=("above", "sum")).reset_index()
    g = g.merge(yrs, on="block", how="left")
    g[["years_counted", "years_above"]] = g[["years_counted", "years_above"]].fillna(0).astype(int)
    return g


def candidates(blocks: pd.DataFrame, only_cross: bool, only_persistent: bool) -> pd.DataFrame:
    """Q6: well-covered blocks that pass the shortlist rules, ranked by share of flagged images."""
    b = blocks[blocks["well_covered"]]
    if only_cross:
        b = b[b["crossing_n"] >= MIN_CROSSINGS]
    if only_persistent:
        b = b[b["years_above"] >= 2]
    return b.sort_values(["issue_share", "images"], ascending=False)


def map_points(df: pd.DataFrame, chosen: list) -> pd.DataFrame:
    """One dot per image per chosen issue, nudged apart so overlapping issues stay visible."""
    parts = []
    for name in chosen:
        col, _, (dlat, dlon) = ISSUES[name]
        p = df.loc[df[col], ["id", "lat", "lon", "captured_at", "mapillary_url", "year", "block"]].copy()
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


def question(label: str, takeaway: str, note: str = ""):
    """Storytelling header: the question in small type, the data-driven answer as the title."""
    st.markdown(f"<div style='color:{C_NEUTRAL};font-size:0.85rem;font-weight:600;letter-spacing:0.03em'>"
                f"{label}</div>", unsafe_allow_html=True)
    st.subheader(takeaway)
    if note:
        st.caption(note)


def part(n: int, name: str, purpose: str):
    st.markdown(f"### Part {n} · {name}")
    st.caption(purpose)


def focus_from_click(chart_key: str, field: str):
    """Callback: a click on a block (map point or ranking bar) puts that block in focus."""
    pts = selected_points(st.session_state.get(chart_key))
    if pts:
        p = pts[0]
        block = p.get(field)
        if isinstance(block, list):
            block = block[0]
        if block:
            st.session_state["focus_block"] = block


def tidy(fig, height=None, top=10):
    fig.update_layout(margin=dict(l=0, r=0, t=top, b=0), plot_bgcolor="white",
                      font=dict(color="#374151"), **({"height": height} if height else {}))
    fig.update_xaxes(showgrid=False, linecolor=C_LIGHT)
    fig.update_yaxes(gridcolor=C_LIGHT, linecolor=C_LIGHT)
    return fig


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

st.sidebar.subheader("Evidence")
years = sorted(raw["year"].dropna().astype(int).unique())
pick_years = st.sidebar.multiselect("Capture years", years, default=years)
block_m = st.sidebar.slider("Block size (metres)", 50, 300, 110, step=10,
                            help="Grid cells stand in for street blocks.")
min_images = st.sidebar.slider("Minimum images per block", 1, 50, 10,
                               help="Blocks with fewer images are too thin to rank (see Q1).")

st.sidebar.subheader("Shortlist rules")
crew_n = st.sidebar.slider("Blocks the crew can inspect", 1, TOP_N, 5,
                           help="How many blocks fit in the available inspection days.")
only_cross = st.sidebar.checkbox(f"Only blocks with {MIN_CROSSINGS}+ crossing images",
                                 help="Focus on blocks where people cross streets (see Q4).")
multi_year = len(pick_years) >= 2
only_persistent = st.sidebar.checkbox("Only blocks above average in 2+ years", disabled=not multi_year,
                                      help="Drop blocks whose flags may be one-off photos (see Q5). "
                                           "Needs at least two capture years.")
only_persistent = only_persistent and multi_year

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
scored, DLAT, DLON = assign_blocks(base, block_m)
by_year = block_year_table(scored)
blocks = block_table(scored, by_year, min_images)
ranked = blocks[blocks["well_covered"]]
cand = candidates(blocks, only_cross, only_persistent)
shortlist = cand.head(crew_n)
campus_share = base["flag"].mean() * 100
xing = int(base["crossing"].sum())
ramp_total = int(base["crossing_ramp"].sum())

# Block in focus (chosen in Q7, also outlined on the map in Q3)
# Any ranked block can be in focus: shortlist first, then the rest by share of flagged photos.
focus_options = shortlist["block"].tolist() + [b for b in cand["block"] if b not in shortlist["block"].tolist()] \
    + [b for b in ranked.sort_values("issue_share", ascending=False)["block"] if b not in cand["block"].tolist()]
if st.session_state.get("focus_block") not in focus_options:
    if focus_options:
        st.session_state["focus_block"] = focus_options[0]
    else:
        st.session_state.pop("focus_block", None)
focus = st.session_state.get("focus_block")

# --------------------------------------------------------------------------
# Header: user, decision, and the answer up front (the big idea)
# --------------------------------------------------------------------------
st.title("Where should the sidewalk crew inspect first in West Campus?")
st.markdown(
    "**For:** a City of Austin sidewalk-program planner with limited inspection days for West Campus.  \n"
    "**Decision:** which blocks should the crew visit first this season?  \n"
    "**Evidence:** street-level photos from Mapillary, scanned for missing sidewalks and crossings without ramps."
)

with st.container(border=True):
    if shortlist.empty:
        st.markdown("**The big idea:** no block passes the current shortlist rules. Loosen them in the sidebar.")
    else:
        lo, hi = shortlist["issue_share"].min(), shortlist["issue_share"].max()
        st.markdown(
            f"**The big idea:** send the crew to **{', '.join(shortlist['block'])}** first. "
            f"In these blocks **{lo:.0f}–{hi:.0f}%** of street photos show no sidewalk or a crossing without a ramp, "
            f"compared with **{campus_share:.0f}%** across West Campus. The four parts below show how we got there."
        )

k1, k2, k3, k4 = st.columns(4)
k1.metric("Images analyzed", f"{len(base):,}")
k2.metric("Years covered", f"{int(base['year'].min())}–{int(base['year'].max())}")
k3.metric("Blocks with enough images", f"{len(ranked):,} of {len(blocks):,}")
k4.metric("Images with an issue flagged", f"{campus_share:.0f}%")

st.divider()

# ==========================================================================
# Part 1 · Orient
# ==========================================================================
part(1, "Orient", "Before comparing blocks, check that the evidence is good enough and learn what the problems are.")
c_left, c_right = st.columns([3, 2])

with c_left, st.container(border=True):
    low = int((~blocks["well_covered"]).sum())
    newest = int(base["year"].max())
    question("Q1 · Is there enough recent imagery to rely on?",
             f"{len(ranked)} of {len(blocks)} blocks have enough photos to rank; the newest are from {newest}")
    c1, c2 = st.columns(2)
    yc = base.groupby("year").size().reset_index(name="images")
    yfig = px.bar(yc, x="year", y="images", labels={"year": "Capture year", "images": "Images"})
    yfig.update_traces(marker_color=C_NEUTRAL)
    yfig.update_xaxes(type="category")
    c1.plotly_chart(tidy(yfig, 280), width="stretch")
    hist = px.histogram(blocks, x="images", nbins=30, labels={"images": "Images in the block"})
    hist.update_traces(marker_color=C_NEUTRAL)
    hist.add_vline(x=min_images, line_dash="dash", line_color=C_RAMP,
                   annotation_text=f"ranking cutoff ({min_images})", annotation_font_color=C_RAMP)
    hist.update_layout(yaxis_title="Blocks")
    c2.plotly_chart(tidy(hist, 280), width="stretch")
    st.write(f"**{low}** blocks have fewer than {min_images} images and are not ranked. "
             f"Anything built or removed after {newest} won't show.")
    st.caption("Detector accuracy has not been checked against hand-labeled photos. Every flag is a lead to verify "
               "in the field, which is exactly what the crew's visit does.")

with c_right, st.container(border=True):
    rates = pd.DataFrame({
        "issue": list(ISSUES),
        "share": [base["gap"].mean() * 100,
                  base["crossing_no_cut"].sum() / xing * 100 if xing else 0.0,
                  base["blockage"].mean() * 100],
        "out of": ["all images", "images showing a crossing", "all images"],
    }).sort_values("share")
    top_issue = rates.iloc[-1]
    question("Q2 · Which problems does the imagery flag most often?",
             f"{top_issue['issue']}: {top_issue['share']:.0f}% of {top_issue['out of']}",
             "Rates, not raw counts, so heavily photographed areas don't look worse.")
    rfig = px.bar(rates, x="share", y="issue", orientation="h", text=rates["share"].map("{:.1f}%".format),
                  color="issue", color_discrete_map=ISSUE_COLORS,
                  hover_data={"out of": True, "share": ":.1f", "issue": False},
                  labels={"share": "% of images", "issue": ""})
    rfig.update_traces(textposition="outside", cliponaxis=False)
    rfig.update_layout(showlegend=False)
    st.plotly_chart(tidy(rfig, 280), width="stretch")
    st.caption("Red and orange are ranked later. Cones and barriers (gray) are temporary, so they stay on the map "
               "but are not ranked. A missing detection can mean a hidden sidewalk or ramp, not a missing one.")

st.divider()

# ==========================================================================
# Part 2 · Compare
# ==========================================================================
part(2, "Compare", "Are the problems spread evenly, or concentrated in a few blocks?")

top_flag_blocks = blocks.sort_values("flagged_n", ascending=False).head(TOP_N)
flag_total = max(int(blocks["flagged_n"].sum()), 1)
conc_flag = top_flag_blocks["flagged_n"].sum() / flag_total
conc_img = top_flag_blocks["images"].sum() / max(len(base), 1)

with st.container(border=True):
    question("Q3 · Where are the flags concentrated?",
             f"The {TOP_N} most-flagged blocks hold {conc_flag:.0%} of flagged photos but only {conc_img:.0%} of all photos",
             "Each dot is one photo with an issue detected. Labels mark the shortlisted blocks; the outlined block is "
             "the one in focus in Q7. Click a dot to see its photo.")
    cols = st.columns(len(ISSUES))
    chosen = [name for i, name in enumerate(ISSUES) if cols[i].checkbox(name, value=True, key=f"chk_{i}")]

    map_col, side_col = st.columns([3, 1.3], gap="medium")
    with map_col:
        pts = map_points(scored, chosen)
        event = None
        if pts.empty:
            st.info("Tick at least one issue above to see dots.")
        else:
            fig = px.scatter_map(
                pts, lat="lat", lon="lon", color="issue", color_discrete_map=ISSUE_COLORS,
                category_orders={"issue": list(ISSUES)}, custom_data=["id"], hover_name="issue",
                hover_data={"captured_at": "|%Y-%m-%d", "block": True, "lat": False, "lon": False, "issue": False},
                zoom=14.6, center={"lat": base["lat"].mean(), "lon": base["lon"].mean()}, height=560,
                opacity=0.7, map_style=MAP_STYLE,
            )
            fig.update_traces(marker={"size": 8})
            if focus is not None:
                fb = blocks.loc[blocks["block"] == focus].iloc[0]
                la, lo_ = fb["lat"], fb["lon"]
                fig.add_trace(go.Scattermap(
                    lat=[la - DLAT / 2, la - DLAT / 2, la + DLAT / 2, la + DLAT / 2, la - DLAT / 2],
                    lon=[lo_ - DLON / 2, lo_ + DLON / 2, lo_ + DLON / 2, lo_ - DLON / 2, lo_ - DLON / 2],
                    mode="lines", line=dict(width=3, color=C_NEUTRAL), hoverinfo="skip", showlegend=False))
            if not shortlist.empty:
                fig.add_trace(go.Scattermap(
                    lat=shortlist["lat"], lon=shortlist["lon"], mode="text", text=shortlist["block"],
                    textfont=dict(size=15, color="#1f2937"), hoverinfo="skip", showlegend=False))
            fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.02, x=0, title=""))
            event = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="main_map")

    with side_col:
        ids = [p["customdata"][0] for p in selected_points(event) if p.get("customdata")] if event is not None else []
        sel = scored[scored["id"].isin(ids)]
        if len(sel) == 1:
            r = sel.iloc[0]
            st.markdown(f"**Block {r['block']} · {r['captured_at']:%b %d, %Y}**")
            found = [name for name, (col, _, _) in ISSUES.items() if r[col]]
            st.write("Detected: " + (", ".join(found) if found else "no issue"))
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
                st.caption("Add a Mapillary token in the sidebar to show the photo here.")
        elif len(sel) > 1:
            st.markdown(f"**{len(sel)} photos selected**")
            st.write(f"{sel['gap'].mean():.0%} show no sidewalk; "
                     f"{sel['crossing_no_cut'].mean():.0%} show a crossing without a ramp.")
            st.caption("Click a single dot to see its photo.")
        else:
            st.caption("Click a dot to see its block, date, what was detected and the photo. "
                       "Dots for different issues in the same photo are nudged slightly apart.")
        # Concentration view: flagged photos vs all photos, most-flagged blocks
        cf = top_flag_blocks.assign(
            flagged_pct=lambda d: d["flagged_n"] / flag_total * 100,
            photos_pct=lambda d: d["images"] / max(len(base), 1) * 100)
        cfig = go.Figure()
        cfig.add_bar(y=cf["block"], x=cf["photos_pct"], orientation="h", name="% of all photos",
                     marker_color=C_LIGHT)
        cfig.add_bar(y=cf["block"], x=cf["flagged_pct"], orientation="h", name="% of flagged photos",
                     marker_color=C_GAP, width=0.4)
        cfig.update_layout(barmode="overlay", legend=dict(orientation="h", y=1.15, x=0),
                           yaxis=dict(categoryorder="array", categoryarray=cf["block"].tolist()[::-1]),
                           xaxis_title="%")
        st.markdown("**Most-flagged blocks**")
        st.plotly_chart(tidy(cfig, 300, top=30), width="stretch")
        st.caption("Red bar longer than gray = the block has more than its share of flags.")

st.divider()

# ==========================================================================
# Part 3 · Diagnose
# ==========================================================================
part(3, "Diagnose", "What kind of problem is it, and is it real enough to send a crew?")
d_left, d_right = st.columns(2)

with d_left, st.container(border=True):
    ramp_rate = ramp_total / xing if xing else 0.0
    question("Q4 · At crossings, is the problem a missing ramp?",
             f"Only {ramp_rate:.1%} of crossing photos show a ramp" if xing else "No crossing photos in this selection",
             f"The {TOP_N} ranked blocks with the most photos of a crosswalk or pedestrian signal. "
             "Orange = no ramp detected, gray = ramp detected.")
    top4 = ranked[ranked["crossing_n"] > 0].sort_values(["crossing_n", "images"], ascending=False).head(TOP_N)
    if top4.empty:
        st.info("No ranked block shows a crossing. Lower the minimum images in the sidebar.")
    else:
        f4 = go.Figure()
        f4.add_bar(y=top4["block"], x=top4["ramp_n"], orientation="h", name="Ramp detected", marker_color=C_NEUTRAL)
        f4.add_bar(y=top4["block"], x=top4["no_ramp_n"], orientation="h", name="No ramp detected", marker_color=C_RAMP)
        f4.update_layout(barmode="stack", legend=dict(orientation="h", y=1.1, x=0),
                         yaxis=dict(categoryorder="array", categoryarray=top4["block"].tolist()[::-1]),
                         xaxis_title="Crossing photos")
        st.plotly_chart(tidy(f4, 380, top=30), width="stretch")
        if xing and ramp_rate < 0.01:
            st.warning("Very few ramps are detected anywhere. The detector may be missing ramps, so read this as "
                       "“no ramp detected,” not “no ramp.” The crew visit is how to confirm it.")
    st.caption("A ramp detection means a ramp is visible, not that it meets ADA slope or surface rules.")

with d_right, st.container(border=True):
    heat_blocks = cand.head(TOP_N)
    if not multi_year:
        question("Q5 · Do the flags repeat across years, or are they one-off photos?",
                 "Pick two or more capture years to test this")
        st.info("This check compares the same block across capture years. Select at least two years in the sidebar.")
    elif heat_blocks.empty:
        question("Q5 · Do the flags repeat across years, or are they one-off photos?", "No candidate blocks to check")
    else:
        persistent_n = int((heat_blocks["years_above"] >= 2).sum())
        question("Q5 · Do the flags repeat across years, or are they one-off photos?",
                 f"{persistent_n} of the top {len(heat_blocks)} candidates are above the West Campus rate in 2+ years",
                 "Share of each candidate block's photos showing an issue, by capture year. Darker red = more flagged. "
                 f"Blank = fewer than {MIN_YEAR_IMAGES} photos that year. ★ = above the West Campus rate for that year.")
        hy = by_year[by_year["block"].isin(heat_blocks["block"]) & by_year["counted"]]
        grid = hy.pivot(index="block", columns="year", values="share").reindex(heat_blocks["block"])
        star = hy.pivot(index="block", columns="year", values="above").reindex(heat_blocks["block"])
        star = star.fillna(False).astype(bool)
        text = [[("" if pd.isna(v) else f"{v:.0f}%" + (" ★" if star.iloc[i, j] else ""))
                 for j, v in enumerate(row)] for i, row in enumerate(grid.values)]
        hfig = go.Figure(go.Heatmap(
            z=grid.values, x=[str(c) for c in grid.columns], y=grid.index, text=text, texttemplate="%{text}",
            colorscale=[[0, "#f9fafb"], [1, C_GAP]], zmin=0, zmax=100, xgap=2, ygap=2,
            colorbar=dict(title="% flagged", thickness=10),
            hovertemplate="Block %{y} · %{x}<br>%{z:.0f}% of photos flagged<extra></extra>"))
        hfig.update_yaxes(autorange="reversed", showgrid=False)
        hfig.update_xaxes(type="category")
        st.plotly_chart(tidy(hfig, 380), width="stretch")
    st.caption("A block flagged year after year is less likely to be a parked car or a bad camera angle.")

st.divider()

# ==========================================================================
# Part 4 · Decide
# ==========================================================================
part(4, "Decide", "Rank the blocks that pass the evidence checks, see where they are, and pick the ones the crew can cover.")
x_left, x_right = st.columns(2)

with x_left, st.container(border=True):
    show = cand.head(TOP_N)
    if show.empty:
        question("Q6 · Which blocks should the crew inspect first?", "No block passes the shortlist rules",
                 "Loosen the shortlist rules or lower the minimum images in the sidebar.")
    else:
        question("Q6 · Which blocks should the crew inspect first?",
                 f"Inspect {', '.join(shortlist['block'])} first",
                 f"Ranked by the share of each block's photos showing an issue (each photo counted once). "
                 f"The {len(shortlist)} solid bars fit the crew's capacity; faded bars are next in line. "
                 f"Dashed line = West Campus rate ({campus_share:.0f}%). Click a bar to focus on that block.")
        in_list = show["block"].isin(shortlist["block"]).tolist()
        op = [1.0 if s else 0.35 for s in in_list]
        hover = (show["images"].astype(str) + " photos · above average in " + show["years_above"].astype(str)
                 + " of " + show["years_counted"].astype(str) + " years").tolist()
        f6 = go.Figure()
        f6.add_bar(y=show["block"], x=show["gap_share"], orientation="h", name="No sidewalk detected",
                   marker=dict(color=C_GAP, opacity=op), customdata=hover,
                   hovertemplate="%{y}: %{x:.0f}% no sidewalk<br>%{customdata}<extra></extra>")
        f6.add_bar(y=show["block"], x=show["noramp_share"], orientation="h", name="Crossing without ramp",
                   marker=dict(color=C_RAMP, opacity=op), customdata=hover,
                   hovertemplate="%{y}: %{x:.0f}% crossing without ramp<br>%{customdata}<extra></extra>")
        f6.add_vline(x=campus_share, line_dash="dash", line_color=C_NEUTRAL)
        f6.update_layout(barmode="stack", legend=dict(orientation="h", y=1.1, x=0), clickmode="event+select",
                         yaxis=dict(categoryorder="array", categoryarray=show["block"].tolist()[::-1]),
                         xaxis_title="% of the block's photos showing an issue")
        st.plotly_chart(tidy(f6, 430, top=30), width="stretch", key="rank_bars", selection_mode="points",
                        on_select=lambda: focus_from_click("rank_bars", "y"))
        out = shortlist[["block", "images", "issue_share", "gap_share", "noramp_share", "crossing_n",
                         "years_above", "years_counted", "latest_year"]].round(1)
        st.download_button("Download the crew's shortlist (CSV)", out.to_csv(index=False),
                           "inspection_shortlist.csv", "text/csv")
    st.caption("This ranks how often problems are detected, not how much a fix matters. The data has no foot traffic, "
               "bus stops, campus entrances or repair costs. Weigh those after the crew confirms the problems.")

with x_right, st.container(border=True):
    question("Q6 · Where are the shortlisted blocks?",
             f"The shortlist on the map: {', '.join(shortlist['block'])}" if not shortlist.empty else "No shortlist to map",
             "Each circle is a ranked block; bigger = higher share of flagged photos. Shaded red squares are on the "
             "shortlist, faded red are next in line, gray are other ranked blocks. Click a circle to focus on that block.")
    if ranked.empty:
        st.info("No block has enough images to rank. Lower the minimum images in the sidebar.")
    else:
        next_in_line = set(cand.head(TOP_N)["block"]) - set(shortlist["block"])
        bm = ranked.copy()
        bm["status"] = "Other ranked block"
        bm.loc[bm["block"].isin(next_in_line), "status"] = "Next in line"
        bm.loc[bm["block"].isin(shortlist["block"]), "status"] = "Shortlisted"
        style = {"Shortlisted": (C_GAP, 0.95), "Next in line": (C_GAP, 0.4), "Other ranked block": (C_NEUTRAL, 0.45)}

        def square(lat, lon):
            return ([lat - DLAT / 2, lat - DLAT / 2, lat + DLAT / 2, lat + DLAT / 2, lat - DLAT / 2, None],
                    [lon - DLON / 2, lon + DLON / 2, lon + DLON / 2, lon - DLON / 2, lon - DLON / 2, None])

        mfig = go.Figure()
        # Block outlines: shortlisted in red, next in line in faded red (not clickable)
        for status, width in (("Next in line", 1), ("Shortlisted", 2.5)):
            sub = bm[bm["status"] == status]
            if sub.empty:
                continue
            la, lo = [], []
            for _, r in sub.iterrows():
                a, b = square(r["lat"], r["lon"])
                la += a
                lo += b
            mfig.add_trace(go.Scattermap(lat=la, lon=lo, mode="lines", fill="toself",
                                         fillcolor="rgba(209,64,47,0.18)" if status == "Shortlisted" else "rgba(209,64,47,0.06)",
                                         line=dict(color=C_GAP, width=width), hoverinfo="skip", showlegend=False))
        # Clickable block circles, sized by share of flagged photos
        for status in ("Other ranked block", "Next in line", "Shortlisted"):
            sub = bm[bm["status"] == status]
            if sub.empty:
                continue
            color, opac = style[status]
            mfig.add_trace(go.Scattermap(
                lat=sub["lat"], lon=sub["lon"], mode="markers", name=status,
                marker=dict(size=6 + sub["issue_share"] / 100 * 22, color=color, opacity=opac),
                customdata=sub[["block", "issue_share", "images", "years_above", "years_counted"]].values,
                hovertemplate="<b>Block %{customdata[0]}</b><br>%{customdata[1]:.0f}% of %{customdata[2]} photos flagged"
                              "<br>above average in %{customdata[3]} of %{customdata[4]} years<extra></extra>"))
        # Labels for the shortlist
        if not shortlist.empty:
            mfig.add_trace(go.Scattermap(lat=shortlist["lat"] + DLAT * 0.62, lon=shortlist["lon"], mode="text",
                                         text=shortlist["block"], textfont=dict(size=14, color="#1f2937"),
                                         hoverinfo="skip", showlegend=False))
        # Block in focus: thick dark outline
        if focus is not None:
            fb = blocks.loc[blocks["block"] == focus].iloc[0]
            a, b = square(fb["lat"], fb["lon"])
            mfig.add_trace(go.Scattermap(lat=a, lon=b, mode="lines", line=dict(width=4, color="#1f2937"),
                                         hoverinfo="skip", showlegend=False))
        mfig.update_layout(
            map=dict(style=MAP_STYLE, zoom=14.6, center={"lat": base["lat"].mean(), "lon": base["lon"].mean()}),
            margin=dict(l=0, r=0, t=0, b=0), height=430, clickmode="event+select",
            legend=dict(orientation="h", y=1.0, x=0, bgcolor="rgba(255,255,255,0.8)"))
        st.plotly_chart(mfig, width="stretch", key="decide_map", selection_mode="points",
                        on_select=lambda: focus_from_click("decide_map", "customdata"))
        st.caption("Block letters and numbers label grid cells, not street names. The dark outline marks the block in "
                   "focus below, which is also outlined on the Q3 map.")

with st.container(border=True):
    if focus is None:
        question("Q7 · What will the crew find at a given block?", "No block to show")
    else:
        st.selectbox("Block in focus (or click a block on the map or a bar above)", focus_options, key="focus_block",
                     format_func=lambda b: f"{b}  (shortlisted)" if b in shortlist["block"].values else b)
        focus = st.session_state["focus_block"]
        fb = blocks.loc[blocks["block"] == focus].iloc[0]
        status = ("on the shortlist" if focus in shortlist["block"].values
                  else "next in line" if focus in cand.head(TOP_N)["block"].values else "not on the shortlist")
        question("Q7 · What will the crew find at a given block?",
                 f"Block {focus} ({status}): {fb['issue_share']:.0f}% of {int(fb['images'])} photos show an issue",
                 f"{fb['gap_share']:.0f}% no sidewalk · {fb['noramp_share']:.0f}% crossing without ramp · "
                 f"above the West Campus rate in {int(fb['years_above'])} of {int(fb['years_counted'])} years")
        q7a, q7b = st.columns([2, 3])
        fy = by_year[by_year["block"] == focus].sort_values("year")
        tfig = go.Figure()
        tfig.add_bar(x=fy["year"].astype(str), y=fy["share"], marker_color=C_GAP, name="This block",
                     customdata=fy["images"], hovertemplate="%{x}: %{y:.0f}% of %{customdata} photos<extra></extra>")
        tfig.add_scatter(x=fy["year"].astype(str), y=fy["campus_share"], mode="markers+lines", name="West Campus",
                         line=dict(color=C_NEUTRAL, dash="dash"), marker=dict(color=C_NEUTRAL))
        tfig.update_layout(legend=dict(orientation="h", y=1.15, x=0), yaxis_title="% flagged",
                           yaxis_range=[0, 100])
        q7a.plotly_chart(tidy(tfig, 260, top=30), width="stretch")
        photos = scored.loc[(scored["block"] == focus) & scored["flag"],
                            ["captured_at", "gap", "crossing_no_cut", "mapillary_url"]].sort_values(
                                "captured_at", ascending=False)
        photos = photos.assign(issue=lambda d: d["gap"].map({True: "No sidewalk", False: "Crossing without ramp"}))
        q7b.markdown(f"**Photos to review before the visit ({len(photos)})**")
        q7b.dataframe(photos[["captured_at", "issue", "mapillary_url"]], hide_index=True, width="stretch", height=230,
                      column_config={"captured_at": st.column_config.DatetimeColumn("Date", format="YYYY-MM-DD"),
                                     "issue": "Detected",
                                     "mapillary_url": st.column_config.LinkColumn("Photo", display_text="Open")})

# --------------------------------------------------------------------------
# Footer: documentation of the design and the data
# --------------------------------------------------------------------------
st.divider()
with st.expander("How this dashboard was designed (user, decision, questions, data)"):
    st.markdown(
        "**User.** A City of Austin sidewalk-program planner with a limited number of inspection days for West Campus.  \n"
        "**Need.** A defensible, checkable list of where to look first, instead of walking every block.  \n"
        "**Decision.** Which West Campus blocks should the inspection crew visit first this season?\n\n"
        "| Step | Question | Data used | Level of detail | View |\n"
        "|---|---|---|---|---|\n"
        "| Orient | Q1 Is there enough recent imagery? | `captured_at`, image count | image → year, block | Bar by year; histogram per block |\n"
        "| Orient | Q2 Which problems are flagged most? | `has_sidewalk`, crossing and ramp flags, cone/barrier | all images | Issue-rate bars |\n"
        "| Compare | Q3 Where are flags concentrated? | `lat`, `lon`, issue flags | image, block | Map; concentration bars |\n"
        "| Diagnose | Q4 Is the crossing problem a missing ramp? | crosswalk, ped signal, `has_curb_cut` | block | Ramp vs. no-ramp bars |\n"
        "| Diagnose | Q5 Do flags repeat across years? | issue flags × `year` | block × year | Heatmap |\n"
        "| Decide | Q6 Which blocks first, and where are they? | block issue shares, coverage, persistence, block location | block | Ranked shortlist; clickable shortlist map |\n"
        "| Decide | Q7 What will the crew find? | block photos, dates, links | image | Trend + photo list |\n\n"
        "**Source.** Mapillary street-level imagery and its object detections (CC BY-SA), summarised one row per image.  \n"
        "**Interactions.** Year, block-size and coverage filters change every view; shortlist rules and crew size set the "
        "decision; clicking a map dot shows its photo; clicking a block on the Part 4 map or a ranking bar puts it in focus, outlines it on both maps and details it in Q7."
    )

with st.expander("Data: block table"):
    st.write(f"{len(blocks):,} blocks built from {len(base):,} images.")
    st.dataframe(blocks.drop(columns=["lon", "lat"]), hide_index=True, width="stretch", height=380)
    st.download_button("Download block table (CSV)", blocks.to_csv(index=False), "block_table.csv", "text/csv")

with st.expander("Definitions and limitations"):
    st.markdown(
        "- **No sidewalk detected:** the detector found no sidewalk in the photo. It can be a real gap or one hidden by a "
        "parked car, tree, shadow or camera angle.\n"
        "- **Crossing without ramp:** the photo shows a crosswalk or pedestrian signal but no curb cut or ramp was detected.\n"
        "- **Cone or barrier:** a traffic cone or temporary barrier appears in the photo. Shown on the map, not ranked.\n"
        "- **Blocks:** a square grid sized by the sidebar slider. It stands in for street blocks. Letters and numbers "
        "label grid cells, not street names.\n"
        "- **Ranking (Q6):** share of a block's photos showing no sidewalk, or a crossing without a ramp where a sidewalk "
        "is present, so each photo is counted once. No hidden composite score.\n"
        f"- **Persistence (Q5):** a year counts when the block has at least {MIN_YEAR_IMAGES} photos that year; the block is "
        "above average when its flagged share beats the West Campus share for the same year.\n"
        "- **Coverage bias:** heavily photographed areas can raise more flags. Rates, not counts, are used, and "
        "low-coverage blocks are not ranked.\n"
        "- **Left versus right side of the street** is not resolved.\n"
        "- Imagery and detections © Mapillary contributors, CC BY-SA."
    )
