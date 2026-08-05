"""Compare Model A (naive background) vs Model B (target-group background), per species."""
import os

import joblib
import pandas as pd

from config import SPECIES, FEATURE_COLS, MODELS_DIR, PROCESSED_DIR, OUTPUTS_DIR


def compare_feature_importance(bundle_a: dict, bundle_b: dict, feature_cols: list) -> pd.DataFrame:
    return pd.DataFrame({
        "feature": feature_cols,
        "importance_model_a_naive": bundle_a["model"].feature_importances_,
        "importance_model_b_targetgroup": bundle_b["model"].feature_importances_,
    }).sort_values("importance_model_b_targetgroup", ascending=False)


def compare_prediction_surfaces(pred_a: pd.DataFrame, pred_b: pd.DataFrame) -> dict:
    merged = pred_a.merge(pred_b, on=["lon", "lat", "season"], suffixes=("_a", "_b"))
    correlation = merged["predicted_suitability_a"].corr(merged["predicted_suitability_b"])
    mean_abs_diff = (merged["predicted_suitability_a"] - merged["predicted_suitability_b"]).abs().mean()
    return {"correlation": correlation, "mean_abs_diff": mean_abs_diff, "n_points": len(merged)}


if __name__ == "__main__":
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # Prediction surfaces are read from the already-built prediction_grid.csv (produced by
    # build_prediction_grid.py, which must run first) rather than recomputed here --
    # avoids redundantly re-running the slow land-cover buffer sampling a second time.
    grid = pd.read_csv(f"{PROCESSED_DIR}/prediction_grid.csv")

    for species_key, info in SPECIES.items():
        bundle_a = joblib.load(f"{MODELS_DIR}/model_a_rf_naive_{species_key}.joblib")
        bundle_b = joblib.load(f"{MODELS_DIR}/model_b_rf_targetgroup_{species_key}.joblib")

        importance_df = compare_feature_importance(bundle_a, bundle_b, FEATURE_COLS)
        importance_df.to_csv(f"{OUTPUTS_DIR}/feature_importance_comparison_{species_key}.csv", index=False)
        print(f"\n{info['common_name']}")
        print(importance_df.to_string(index=False))

        species_grid = grid[grid["species"] == species_key]
        pred_a = species_grid[species_grid["model"] == "naive"][["lon", "lat", "season", "predicted_suitability"]]
        pred_b = species_grid[species_grid["model"] == "target_group"][["lon", "lat", "season", "predicted_suitability"]]

        comparison = compare_prediction_surfaces(pred_a, pred_b)
        print(f"Prediction surface correlation (A vs B): {comparison['correlation']:.3f}")
        print(f"Mean absolute difference: {comparison['mean_abs_diff']:.3f}")

        with open(f"{OUTPUTS_DIR}/bias_comparison_summary_{species_key}.md", "w") as f:
            f.write(f"# Bias Comparison: Naive Random Background vs. Target-Group Background ({info['common_name']})\n\n")
            f.write(f"- Predicted-surface correlation (A vs. B): {comparison['correlation']:.3f}\n")
            f.write(f"- Mean absolute difference in predicted suitability: {comparison['mean_abs_diff']:.3f}\n")
            f.write(f"- Grid points compared: {comparison['n_points']}\n\n")
            f.write("## Feature importance comparison\n\n")
            f.write(importance_df.to_markdown(index=False))
            f.write("\n")
