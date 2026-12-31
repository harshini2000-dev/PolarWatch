import calendar
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import segmentation_models_pytorch as smp
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
import habitat

HF_REPO = "harshini1711/polarwatch"
HERE = Path(__file__).parent
BEAR_FILE = HERE / "polarBear_kernelUD_beaufortChukchi_1985-2016_durner.csv"

NAMES = ["Open water", "Partial ice", "Solid ice", "Land"]
HEX = ["#185FA5", "#85B7EB", "#EEEDFE", "#BA7517"]
COLORS = np.array([[24, 95, 165], [133, 183, 235], [238, 237, 254], [186, 117, 23]], dtype=np.uint8)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

st.set_page_config(page_title="PolarWatch", page_icon="❄️", layout="wide")
st.markdown("""
<style>
button[data-baseweb="tab"] p, button[data-testid="stTab"] p {font-size: 1.05rem; font-weight: 600;}
[data-testid="stMetricValue"] {font-size: 1.8rem;}
.block-container {padding-top: 2.5rem; padding-bottom: 2rem; max-width: 1200px;}
.swatch {display:inline-block; width:18px; height:18px; border-radius:4px;
         border:1px solid #888; vertical-align:-3px; margin-right:6px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    local = HERE / "unet_r34.pt"
    weights = local if local.exists() else hf_hub_download(HF_REPO, "unet_r34.pt")
    model = smp.Unet("resnet34", encoder_weights=None, classes=4)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.eval()


def predict(img):
    x = np.array(img.resize((320, 320)), dtype=np.float32) / 255
    x = torch.from_numpy((x - MEAN) / STD).permute(2, 0, 1)[None]
    with torch.no_grad():
        return load_model()(x).argmax(1)[0].numpy().astype(np.uint8)


@st.cache_data(ttl=86400)
def load_trend(month):
    url = f"https://noaadata.apps.nsidc.org/NOAA/G02135/north/monthly/data/N_{month:02d}_extent_v4.0.csv"
    t = pd.read_csv(url, skipinitialspace=True)
    t.columns = t.columns.str.strip()
    return t[t["extent"] > 0].set_index("year")["extent"]


@st.cache_data
def load_bears():
    return pd.read_csv(BEAR_FILE)


st.title("❄️ PolarWatch 🐻‍❄️")
st.write("Polar bears hunt from sea ice. This app uses deep learning to map that ice from satellite images.")

tab_map, tab_trend, tab_habitat, tab_bears, tab_about = st.tabs(
    ["🛰️ Ice map", "📉 Ice trends", "🧠 Habitat model", "📍 Bear locations", "ℹ️ How it works"])

with tab_map:
    controls, results = st.columns([1, 2], gap="large")
    samples = sorted((HERE / "samples").glob("*.jpg"))
    choice = None

    with controls:
        st.subheader("Choose an image")
        st.write("Try a sample or upload your own.")
        if samples:
            choice = st.selectbox("Sample (not used in training)", samples, index=None,
                                  format_func=lambda p: p.stem, placeholder="Choose a sample")
        else:
            st.info("Add .jpg files to the samples folder.")
        upload = st.file_uploader("Or upload an image", type=["jpg", "jpeg", "png"])
        st.caption("⚠️ Trained only on Hudson Bay false-color images. Other images give unreliable results.")
        if samples:
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as z:
                for p in samples:
                    z.write(p, p.name)
            st.download_button("⬇️ Download samples", buffer.getvalue(),
                               "polarwatch_samples.zip", "application/zip")

    with results:
        source = upload or choice
        if not source:
            st.info("👈 Choose a sample or upload an image to see the result.")
        else:
            img = Image.open(source).convert("RGB")
            with st.spinner("Reading the ice..."):
                mask = predict(img)
            a, b = st.columns(2)
            a.markdown("**Satellite image**")
            a.image(img, width="stretch")
            b.markdown("**Predicted map**")
            b.image(Image.fromarray(COLORS[mask]).resize(img.size, Image.NEAREST), width="stretch")
            st.markdown(" &nbsp;&nbsp; ".join(
                f'<span class="swatch" style="background:{c}"></span>{n}' for n, c in zip(NAMES, HEX)),
                unsafe_allow_html=True)

            share = 100 * np.bincount(mask.ravel(), minlength=4) / mask.size
            land = share[3]
            sea = 100 - land
            if sea < 5:
                st.metric("Land", f"{land:.0f}%", border=True)
                st.info("This image is almost all land, so there is no ice summary.")
            else:
                water, partial, solid = 100 * share[:3] / sea
                for col, name, value in zip(st.columns(4), NAMES, [water, partial, solid, land]):
                    col.metric(name, f"{value:.0f}%", border=True)
                st.caption("Water and ice are shares of the sea. Land is a share of the whole image.")

                ice = partial + solid
                if solid >= 50:
                    note = "Mostly solid ice, which likely gives bears a wide platform to hunt and travel."
                elif ice >= 50:
                    note = "Most of the sea has ice, but much of it is broken up, so bears may need to swim more."
                elif ice >= 9:
                    note = "Less than half of the sea has ice, so bears have fewer places to rest and hunt."
                else:
                    note = "Very little to no ice, so bears have few places to rest or hunt."
                st.info(f"🐻‍❄️ **{note}**  \nIce covers {ice:.0f}% of the sea in this image.")
                st.caption("Based on the predicted map, which can be wrong. A simple rule, not a habitat score.")

with tab_trend:
    controls, results = st.columns([1, 2], gap="large")
    with controls:
        st.subheader("Is Arctic sea ice shrinking?")
        st.write("Average ice extent for one month in each year. "
                 "September is usually the yearly low and March the yearly high.")
        month = st.selectbox("Month", list(range(1, 13)), index=8,
                             format_func=lambda m: calendar.month_name[m])
    name = calendar.month_name[month]
    try:
        trend = load_trend(month)
    except Exception:
        results.error("Could not load the NSIDC data. Please try again later.")
    else:
        first, last = trend.iloc[:10].mean(), trend.iloc[-10:].mean()
        controls.metric(f"{name}: last 10 years vs. first 10",
                        f"{100 * (last - first) / first:+.0f}%", border=True)
        results.line_chart(trend, y_label=f"{name} extent (million sq km)", height=420)
        results.caption("Source: NSIDC Sea Ice Index. Covers the whole Arctic, not only Hudson Bay.")

with tab_bears:
    controls, results = st.columns([1, 2], gap="large")
    seasons = {"Winter": "max", "Spring melt": "mlt", "Summer": "min", "Autumn freeze-up": "gth"}
    periods = {"1985-1995": 8595, "1996-2006": 9606, "2007-2016": 716}
    with controls:
        st.subheader("Where were tracked polar bears?")
        st.write("Adult female bears with satellite collars, north of Alaska and nearby.")
        season = st.selectbox("Season", list(seasons))
        period = st.selectbox("Period", list(periods), index=2)
        st.caption("Source: USGS. A different region from the ice images. Differences between periods "
                   "are not necessarily caused by ice loss.")
    with results:
        if not BEAR_FILE.exists():
            st.info("The bear location file is missing.")
        else:
            bears = load_bears()
            sel = bears[(bears["season"] == seasons[season]) &
                        (bears["period"].astype(int) == periods[period])]
            if sel.empty:
                st.info("No records for this selection.")
            else:
                shown = sel.sample(min(len(sel), 3000), random_state=1)
                fig = px.scatter_geo(shown, lat="latitude_ud", lon="longitude_ud")
                fig.update_traces(marker=dict(size=4, color="crimson"))
                fig.update_geos(projection_type="stereographic",
                                projection_rotation=dict(lat=90, lon=-160),
                                lataxis_range=[55, 90], showland=True, landcolor="#D9D2B8",
                                showocean=True, oceancolor="#CFE6F5", showcountries=True,
                                bgcolor="rgba(0,0,0,0)")
                fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=420,
                                  paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig)
                st.caption(f"Showing {len(shown):,} of {len(sel):,} locations.")

with tab_habitat:
    habitat.render()

with tab_about:
    controls, results = st.columns([1, 2], gap="large")
    with controls:
        st.subheader("How PolarWatch works")
        st.markdown("""
1. **Satellite image** of Hudson Bay (Sentinel-2, false color)
2. **Deep learning model** (U-Net with a ResNet34 encoder) labels every pixel
3. **Ice shares** are calculated, leaving land out
4. **Habitat note** explains what the solid ice share may mean for bears
""")
    with results:
        st.subheader("How accurate is it?")
        st.write("Scores on 595 test images from weeks the model did not train on. "
                 "The score (IoU) measures overlap with the true map: 1.0 is a perfect match.")
        for col, n, v in zip(st.columns(4), NAMES, [0.81, 0.59, 0.90, 0.85]):
            col.metric(n, f"{v:.2f}", border=True)
        st.subheader("Limitations")
        st.markdown("""
- Partial ice is the hardest class.
- The true maps come from coarse weekly ice charts, so edges and small floes are approximate.
- It has not been tested outside Hudson Bay or on other image types.
- It can mistake smooth, snow-covered ice near the coast for land, which makes the ice shares wrong.
""")