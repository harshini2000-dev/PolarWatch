import calendar
import tempfile
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import rasterio
import streamlit as st
from matplotlib.path import Path as Poly
from rasterio.warp import transform
from scipy.ndimage import distance_transform_edt as edt, uniform_filter

MODEL_FILE = Path(__file__).parent / "habitat.joblib"


def read_ice(year, month):
    url = ("https://noaadata.apps.nsidc.org/NOAA/G02135/north/monthly/geotiff/"
           f"{month:02d}_{calendar.month_abbr[month]}/N_{year}{month:02d}_concentration_v4.0.tif")
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "ice.tif"
        urllib.request.urlretrieve(url, file)
        with rasterio.open(file) as src:
            return src.read(1).astype(float), src.transform, src.crs


@st.cache_data(ttl=86400)
def habitat_grid(year, month):
    saved = joblib.load(MODEL_FILE)
    names = saved["features"]
    a, tf, crs = read_ice(year, month)
    prev = None
    if "change" in names:
        try:
            prev = read_ice(*((year - 1, 12) if month == 1 else (year, month - 1)))[0]
        except Exception:
            pass

    rows, cols = np.indices(a.shape)
    x, y = tf * (cols + 0.5, rows + 0.5)
    area = Poly(saved["hull"]).contains_points(np.c_[x.ravel(), y.ravel()]).reshape(a.shape)

    ocean = a <= 1000
    conc = np.where(ocean, a / 10, 0)
    ice = ocean & (conc >= 15)
    near = uniform_filter(conc, 5) / np.maximum(uniform_filter(ocean.astype(float), 5), 1e-6)
    edge = np.where(ice, edt(~(ocean & ~ice)), -edt(~ice)) * 25

    coast = edt(~((a == 2530) | (a == 2540))) * 25
    change = np.zeros_like(conc)
    if prev is not None:
        change = np.where(ocean & (prev <= 1000), conc - prev / 10, 0)

    cells = area & ocean
    features = pd.DataFrame({"ice": conc[cells], "ice_near": near[cells], "edge_km": edge[cells],
                             "coast_km": coast[cells], "change": change[cells],
                             "sin": np.sin(2 * np.pi * month / 12),
                             "cos": np.cos(2 * np.pi * month / 12)})[names]
    lon, lat = transform(crs, "EPSG:4326", x[cells].tolist(), y[cells].tolist())
    return pd.DataFrame({"lat": lat, "lon": lon, "ice": conc[cells],
                         "suitability": saved["model"].predict_proba(features)[:, 1]})


def render():
    controls, results = st.columns([1, 2], gap="large")
    with controls:
        st.subheader("Habitat suitability model")
        st.write("A neural network scores each sea area by how much its ice conditions and "
                 "distance to coast resemble places where tracked bears were.")
        month = st.selectbox("Month", list(range(1, 13)), index=8,
                             format_func=lambda m: calendar.month_name[m], key="hab_month")
        year = st.selectbox("Year", list(range(2025, 2006, -1)), index=9, key="hab_year")
        if MODEL_FILE.exists():
            score = joblib.load(MODEL_FILE)["auc"]
            st.caption(f"Test score (AUC) {score:.2f} on 2007-2016, where 0.5 is random guessing. "
                       "Distance to coast and season alone score 0.77.")
    with results:
        if not MODEL_FILE.exists():
            st.info("Add habitat.joblib next to app.py to see this map.")
            return
        try:
            grid = habitat_grid(year, month)
        except Exception:
            st.error("Could not build the map for this month. Please try another.")
            return
        fig = px.scatter_geo(grid, lat="lat", lon="lon", color="suitability", range_color=(0, 1),
                             color_continuous_scale="Viridis", hover_data={"ice": ":.0f"})
        fig.update_traces(marker=dict(size=5, symbol="square"))
        fig.update_geos(projection_type="stereographic", projection_rotation=dict(lat=90, lon=-160),
                        lataxis_range=[55, 90], showland=True, landcolor="#D9D2B8",
                        bgcolor="rgba(0,0,0,0)")
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=420, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig)
        st.caption("Relative suitability, not the chance of seeing a bear. Based only on collared adult "
                   "females in the Beaufort and Chukchi Seas, so it partly reflects where bears were tracked. "
                   "Years after 2016 are outside the bear data.")