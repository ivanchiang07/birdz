"""Train Random Forest (Models A & B), Logistic Regression, and MLP; evaluate and save."""
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

from config import FEATURE_COLS


def prepare_xy(presence_df: pd.DataFrame, background_df: pd.DataFrame):
    combined = pd.concat([presence_df, background_df], ignore_index=True)
    return combined[FEATURE_COLS], combined["label"]


def train_and_evaluate(X, y, model, scale: bool = False, random_state: int = 42) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
        X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": model,
        "scaler": scaler,
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
    }


def save_bundle(result: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({"model": result["model"], "scaler": result["scaler"], "feature_cols": FEATURE_COLS}, path)


if __name__ == "__main__":
    from config import SPECIES, PROCESSED_DIR, MODELS_DIR

    naive_bg = pd.read_csv(f"{PROCESSED_DIR}/feature_table_background_naive.csv")
    targetgroup_bg = pd.read_csv(f"{PROCESSED_DIR}/feature_table_background_targetgroup.csv")

    rows = []
    for species_key, info in SPECIES.items():
        presence = pd.read_csv(f"{PROCESSED_DIR}/feature_table_presence_{species_key}.csv")
        label = info["common_name"]

        X, y = prepare_xy(presence, naive_bg)
        result_a = train_and_evaluate(X, y, RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))
        save_bundle(result_a, f"{MODELS_DIR}/model_a_rf_naive_{species_key}.joblib")
        rows.append((label, "Model A (RF, naive background)", result_a["roc_auc"], result_a["pr_auc"]))

        X, y = prepare_xy(presence, targetgroup_bg)

        result_b = train_and_evaluate(X, y, RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))
        save_bundle(result_b, f"{MODELS_DIR}/model_b_rf_targetgroup_{species_key}.joblib")
        rows.append((label, "Model B (RF, target-group background)", result_b["roc_auc"], result_b["pr_auc"]))

        result_lr = train_and_evaluate(X, y, LogisticRegression(max_iter=1000, random_state=42), scale=True)
        save_bundle(result_lr, f"{MODELS_DIR}/logreg_targetgroup_{species_key}.joblib")
        rows.append((label, "Logistic Regression (target-group background)", result_lr["roc_auc"], result_lr["pr_auc"]))

        result_mlp = train_and_evaluate(
            X, y, MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42, early_stopping=True),
            scale=True,
        )
        save_bundle(result_mlp, f"{MODELS_DIR}/mlp_targetgroup_{species_key}.joblib")
        rows.append((label, "MLP (target-group background)", result_mlp["roc_auc"], result_mlp["pr_auc"]))

        print(f"\n{label}")
        print(f"{'Model':<45}{'ROC-AUC':>10}{'PR-AUC':>10}")
        for _, name, roc, pr in rows[-4:]:
            print(f"{name:<45}{roc:>10.3f}{pr:>10.3f}")

    pd.DataFrame(rows, columns=["species", "model", "roc_auc", "pr_auc"]).to_csv(
        f"{MODELS_DIR}/model_comparison.csv", index=False
    )
