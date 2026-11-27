from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"


def probability_to_risk_score(probs: np.ndarray) -> np.ndarray:
    """Convert model probability [0, 1] into a 0-100 risk score."""
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    return np.round(p * 100.0, 2)


def classify_risk_tier(scores: np.ndarray) -> list[str]:
    """Map 0-100 risk scores into Low, Medium, High, or Critical risk tiers."""
    tiers = []
    for s in scores:
        if s < 25.0:
            tiers.append("Low")
        elif s < 55.0:
            tiers.append("Medium")
        elif s < 80.0:
            tiers.append("High")
        else:
            tiers.append("Critical")
    return tiers


def evaluate_risk_for_dataset(dataset_key: str, model_name: str = "XGBoost") -> tuple[pd.DataFrame, dict]:
    """Compute risk scores & tiers on test predictions for a given dataset and model."""
    preds_bundle = joblib.load(MODELS_DIR / f"preds_{dataset_key}.joblib")
    dataset_name = preds_bundle["dataset"]
    y_test = np.asarray(preds_bundle["y_test"])
    y_prob = np.asarray(preds_bundle["predictions"][model_name]["y_prob"])

    risk_scores = probability_to_risk_score(y_prob)
    risk_tiers = classify_risk_tier(risk_scores)

    df_risk = pd.DataFrame({
        "actual_label": y_test,
        "phish_probability": np.round(y_prob, 4),
        "risk_score_0_100": risk_scores,
        "risk_tier": risk_tiers,
    })

    tier_order = ["Low", "Medium", "High", "Critical"]
    tier_counts = df_risk["risk_tier"].value_counts().reindex(tier_order, fill_value=0)
    phish_rate_by_tier = (
        df_risk.groupby("risk_tier")["actual_label"].mean().reindex(tier_order).fillna(0.0)
    )

    summary = {
        "dataset": dataset_name,
        "model": model_name,
        "total_test_samples": len(df_risk),
        "mean_risk_score": round(float(np.mean(risk_scores)), 2),
        "median_risk_score": round(float(np.median(risk_scores)), 2),
        "Low_count": int(tier_counts["Low"]),
        "Medium_count": int(tier_counts["Medium"]),
        "High_count": int(tier_counts["High"]),
        "Critical_count": int(tier_counts["Critical"]),
        "Critical_actual_phish_rate": round(float(phish_rate_by_tier["Critical"]), 4),
    }
    return df_risk, summary


def save_risk_plot(df_pbd: pd.DataFrame, df_phiu: pd.DataFrame) -> None:
    """Save risk tier distribution bar chart for both datasets."""
    tier_order = ["Low", "Medium", "High", "Critical"]
    c1 = df_pbd["risk_tier"].value_counts().reindex(tier_order, fill_value=0)
    c2 = df_phiu["risk_tier"].value_counts().reindex(tier_order, fill_value=0)

    x = np.arange(len(tier_order))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, c1.values, width, label="PhishBD_2026 (XGBoost)")
    ax.bar(x + width / 2, c2.values, width, label="PhiUSIIL (XGBoost)")
    ax.set_title("Test Set Phishing Risk Tier Distribution")
    ax.set_xlabel("Risk Tier")
    ax.set_ylabel("Number of URLs")
    ax.set_xticks(x)
    ax.set_xticklabels(tier_order)
    ax.legend()
    plt.tight_layout()

    out_path = GRAPHS_DIR / "step10_risk_tiers.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved risk tier chart to: {out_path}")


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    df_pbd, sum_pbd = evaluate_risk_for_dataset("phishbd", model_name="XGBoost")
    df_phiu, sum_phiu = evaluate_risk_for_dataset("phiusiil", model_name="XGBoost")

    summary_df = pd.DataFrame([sum_pbd, sum_phiu])
    out_csv = TABLES_DIR / "step10_risk_assessment_summary.csv"
    summary_df.to_csv(out_csv, index=False)

    joblib.dump(
        {
            "risk_tiers_definition": {
                "Low": "0 - 24.99",
                "Medium": "25.00 - 54.99",
                "High": "55.00 - 79.99",
                "Critical": "80.00 - 100.00",
            },
            "phishbd_test_risk": df_pbd,
            "phiusiil_test_risk": df_phiu,
        },
        MODELS_DIR / "risk_assessment_bundle.joblib",
    )

    print("\n" + "=" * 75)
    print("STEP 10: PHISHING RISK ASSESSMENT SUMMARY")
    print("=" * 75)
    print(summary_df.to_string(index=False))
    print(f"\nSaved risk summary table to: {out_csv}")
    save_risk_plot(df_pbd, df_phiu)


if __name__ == "__main__":
    main()