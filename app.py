"""Streamlit app: species + season toggle showing predicted suitability map."""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from config import SPECIES, PROCESSED_DIR, RAW_DIR, SEASONS, OUTPUTS_DIR

st.set_page_config(page_title="Where Do the Birds Go?", layout="wide")
st.title("Where Do the Birds Go?")

species_options = {v["common_name"]: k for k, v in SPECIES.items()}
selected_species_label = st.sidebar.selectbox("Species", list(species_options.keys()))
selected_season = st.sidebar.selectbox("Season", [s.capitalize() for s in SEASONS])

grid = pd.read_csv(f"{PROCESSED_DIR}/prediction_grid.csv")
subset = grid[grid["season"] == selected_season.lower()]

with open(f"{RAW_DIR}/geo/us_states.geojson") as f:
    us_states = json.load(f)

# scatter_map (not density_map) so each grid point's color is a direct, stable mapping
# to its own predicted_suitability value -- density_map instead renders a kernel-density
# estimate with a screen-pixel radius, so the same data looks different at every zoom
# level (everything saturates toward the top of the color scale when zoomed out and many
# grid points fall within one pixel's kernel).
fig = px.scatter_map(
    subset, lat="lat", lon="lon", color="predicted_suitability",
    center=dict(lat=39, lon=-98), zoom=2.8,
    map_style="carto-positron", color_continuous_scale="Viridis",
    range_color=(0, 1),
    title=f"{selected_species_label} — predicted suitability ({selected_season})",
)
fig.update_traces(marker=dict(size=9, opacity=0.85))
fig.update_layout(
    map={
        "layers": [{
            "sourcetype": "geojson",
            "source": us_states,
            "type": "line",
            "color": "rgba(80, 80, 80, 0.6)",
            "line": {"width": 1},
        }],
    },
    height=650,
)
st.plotly_chart(fig, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Top environmental drivers")
importance_df = pd.read_csv(f"{OUTPUTS_DIR}/feature_importance_comparison.csv")
st.sidebar.dataframe(
    importance_df[["feature", "importance_model_b_targetgroup"]]
    .sort_values("importance_model_b_targetgroup", ascending=False)
    .head(5),
    hide_index=True,
)
