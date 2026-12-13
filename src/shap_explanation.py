from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"


def compute_shap_or_fallback(dataset_key: str, max_samples: int = 1000) -> pd.DataFrame:
    bundle = joblib.load(MODELS_DIR / f"{dataset_key}_XGBoost.joblib")
    payload = joblib.load(MODELS_DIR / f"preprocessed_{dataset_key}.joblib")

    model = bundle["model"]
    features = list(bundle["features"])
    dataset_name = bundle["dataset"]

    X_test_df = payload["X_test_scaled"][features]
    if len(X_test_df) > max_samples:
        X_sample = X_test_df.sample(n=max_samples, random_state=42)
    else:
        X_sample = X_test_df.copy()

    method_used = "SHAP_TreeExplainer"
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        if isinstance(shap_values, list):
            sv = np.asarray(shap_values[-1], dtype=float)
        else:
            sv = np.asarray(shap_values, dtype=float)
            if sv.ndim == 3:
                sv = sv[:, :, -1]
        if sv.ndim != 2:
            raise ValueError(f"Unexpected SHAP shape: {sv.shape}")

        mean_abs_shap = np.mean(np.abs(sv), axis=0)

        plt.figure(figsize=(9, 5))
        shap.summary_plot(sv, X_sample, feature_names=features, show=False, max_display=15)
        plt.title(f"SHAP Summary Plot (XGBoost) - {dataset_name}")
        plt.tight_layout()
        plt.savefig(GRAPHS_DIR / f"step9_shap_summary_{dataset_key}.png", dpi=150, bbox_inches="tight")
        plt.close()

    except Exception as exc:
        method_used = f"Fallback_Tree_Gain ({type(exc).__name__})"
        raw_imp = np.asarray(getattr(model, "feature_importances_", np.ones(len(features))), dtype=float)
        mean_abs_shap = raw_imp

    imp_df = pd.DataFrame({
        "dataset": dataset_name,
        "feature": features,
        "mean_abs_importance": np.round(mean_abs_shap, 6),
        "explanation_method": method_used,
    }).sort_values("mean_abs_importance", ascending=False).reset_index(drop=True)

    top15 = imp_df.head(15).iloc[::-1]
    plt.figure(figsize=(8, 5))
    plt.barh(top15["feature"], top15["mean_abs_importance"])
    plt.xlabel("Mean |SHAP Value| / Importance")
    plt.title(f"Top 15 Influential Features (XGBoost) - {dataset_name}")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / f"step9_shap_top15_{dataset_key}.png", dpi=150)
    plt.close()

    return imp_df


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    df_pbd = compute_shap_or_fallback("phishbd", max_samples=1000)
    df_phiu = compute_shap_or_fallback("phiusiil", max_samples=1000)

    combined = pd.concat([df_pbd, df_phiu], ignore_index=True)
    out_csv = TABLES_DIR / "step9_shap_feature_importance.csv"
    combined.to_csv(out_csv, index=False)

    print("\n" + "=" * 75)
    print("STEP 9: TOP SHAP / FEATURE EXPLANATIONS (XGBoost)")
    print("=" * 75)
    print("\n--- PhishBD_2026 Top 10 ---")
    print(df_pbd.head(10).to_string(index=False))
    print("\n--- PhiUSIIL Top 10 ---")
    print(df_phiu.head(10).to_string(index=False))
    print(f"\nSaved SHAP explanation table to: {out_csv}")
    print(f"Saved SHAP plots to: {GRAPHS_DIR}")


if __name__ == "__main__":
    main()
