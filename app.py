"""Streamlit app: species + season toggle showing predicted suitability map."""
import pandas as pd
import plotly.express as px
import streamlit as st

from config import SPECIES, PROCESSED_DIR, SEASONS, OUTPUTS_DIR

st.set_page_config(page_title="Where Do the Birds Go?", layout="wide")
st.title("Where Do the Birds Go?")

species_options = {v["common_name"]: k for k, v in SPECIES.items()}
selected_species_label = st.sidebar.selectbox("Species", list(species_options.keys()))
selected_season = st.sidebar.selectbox("Season", [s.capitalize() for s in SEASONS])

grid = pd.read_csv(f"{PROCESSED_DIR}/prediction_grid.csv")
subset = grid[grid["season"] == selected_season.lower()]

fig = px.density_mapbox(
    subset, lat="lat", lon="lon", z="predicted_suitability",
    radius=8, center=dict(lat=39, lon=-98), zoom=2.8,
    mapbox_style="carto-positron", color_continuous_scale="Viridis",
    range_color=(0, 1),
    title=f"{selected_species_label} — predicted suitability ({selected_season})",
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
