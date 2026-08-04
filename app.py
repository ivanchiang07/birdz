"""Streamlit app: species + season + model toggle showing predicted suitability map."""
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import SPECIES, PROCESSED_DIR, RAW_DIR, SEASONS, OUTPUTS_DIR

MODEL_LABELS = {
    "target_group": "Target-group background (bias-corrected, primary)",
    "naive": "Naive random background",
}
MODEL_IMPORTANCE_COLS = {
    "target_group": "importance_model_b_targetgroup",
    "naive": "importance_model_a_naive",
}

st.set_page_config(page_title="Where Do the Birds Go?", layout="wide")
st.title("Where Do the Birds Go?")

species_options = {v["common_name"]: k for k, v in SPECIES.items()}
selected_species_label = st.sidebar.selectbox("Species", list(species_options.keys()))
selected_season = st.sidebar.selectbox("Season", [s.capitalize() for s in SEASONS])
selected_model_label = st.sidebar.radio("Background model", list(MODEL_LABELS.values()))
selected_model_key = next(k for k, v in MODEL_LABELS.items() if v == selected_model_label)
show_occurrences = st.sidebar.checkbox("Show actual occurrence points", value=True)

grid = pd.read_csv(f"{PROCESSED_DIR}/prediction_grid.csv")
subset = grid[(grid["season"] == selected_season.lower()) & (grid["model"] == selected_model_key)]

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
    title=f"{selected_species_label} — predicted suitability ({selected_season}, {selected_model_label})",
)
fig.update_traces(marker=dict(size=9, opacity=0.85), name="Predicted suitability", showlegend=False)

if show_occurrences:
    presence = pd.read_csv(f"{PROCESSED_DIR}/feature_table_presence.csv")
    presence_subset = presence[presence["season"] == selected_season.lower()]
    fig.add_trace(go.Scattermap(
        lat=presence_subset["lat"], lon=presence_subset["lon"],
        mode="markers",
        marker=dict(size=4, color="red", opacity=0.6),
        name=f"Actual occurrences ({len(presence_subset)})",
        showlegend=True,
        hoverinfo="skip",
    ))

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
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.7)"),
)
st.plotly_chart(fig, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Top environmental drivers")
importance_df = pd.read_csv(f"{OUTPUTS_DIR}/feature_importance_comparison.csv")
importance_col = MODEL_IMPORTANCE_COLS[selected_model_key]
st.sidebar.dataframe(
    importance_df[["feature", importance_col]]
    .sort_values(importance_col, ascending=False)
    .head(5),
    hide_index=True,
)
