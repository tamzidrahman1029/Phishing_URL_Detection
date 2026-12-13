from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"


def evaluate_dataset_models(dataset_key: str) -> list[dict]:
    preds_bundle = joblib.load(MODELS_DIR / f"preds_{dataset_key}.joblib")
    dataset_name = preds_bundle["dataset"]
    selected_features = preds_bundle["selected_features"]
    y_test = np.asarray(preds_bundle["y_test"])
    model_preds = preds_bundle["predictions"]

    rows = []
    roc_data = {}
    pr_data = {}

    fig_cm, axes_cm = plt.subplots(2, 2, figsize=(10, 8))
    axes_cm_flat = axes_cm.ravel()

    for idx, (model_name, info) in enumerate(model_preds.items()):
        y_pred = np.asarray(info["y_pred"])
        y_prob = np.asarray(info["y_prob"])

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        brier = brier_score_loss(y_test, y_prob)

        rows.append({
            "dataset": dataset_name,
            "model": model_name,
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(roc_auc), 4),
            "pr_auc": round(float(pr_auc), 4),
            "false_positive_rate": round(float(fpr), 4),
            "brier_score": round(float(brier), 4),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        })

        ax = axes_cm_flat[idx]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{model_name} ({dataset_name})")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Legit (0)", "Phish (1)"])
        ax.set_yticklabels(["Legit (0)", "Phish (1)"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="black", fontsize=10)

        fpr_curve, tpr_curve, _ = roc_curve(y_test, y_prob)
        roc_data[model_name] = (fpr_curve, tpr_curve, roc_auc)

        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)
        pr_data[model_name] = (rec_curve, prec_curve, pr_auc)

    plt.tight_layout()
    cm_path = GRAPHS_DIR / f"step7_confusion_matrix_{dataset_key}.png"
    fig_cm.savefig(cm_path, dpi=150)
    plt.close(fig_cm)

    fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
    for model_name, (fpr_c, tpr_c, auc_val) in roc_data.items():
        ax_roc.plot(fpr_c, tpr_c, label=f"{model_name} (AUC={auc_val:.4f})")
    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax_roc.set_title(f"ROC Curves - {dataset_name}")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")
    plt.tight_layout()
    roc_path = GRAPHS_DIR / f"step7_roc_curve_{dataset_key}.png"
    fig_roc.savefig(roc_path, dpi=150)
    plt.close(fig_roc)

    fig_pr, ax_pr = plt.subplots(figsize=(7, 5))
    for model_name, (rec_c, prec_c, ap_val) in pr_data.items():
        ax_pr.plot(rec_c, prec_c, label=f"{model_name} (AP={ap_val:.4f})")
    ax_pr.set_title(f"Precision-Recall Curves - {dataset_name}")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left")
    plt.tight_layout()
    pr_path = GRAPHS_DIR / f"step7_pr_curve_{dataset_key}.png"
    fig_pr.savefig(pr_path, dpi=150)
    plt.close(fig_pr)

    rf_bundle = joblib.load(MODELS_DIR / f"{dataset_key}_Random_Forest.joblib")
    rf_model = rf_bundle["model"]
    importances = getattr(rf_model, "feature_importances_", None)
    if importances is not None:
        imp_series = pd.Series(importances, index=selected_features).sort_values(ascending=True).tail(15)
        fig_fi, ax_fi = plt.subplots(figsize=(8, 5))
        ax_fi.barh(imp_series.index, imp_series.values)
        ax_fi.set_title(f"Top Feature Importances (Random Forest) - {dataset_name}")
        ax_fi.set_xlabel("Importance Score")
        plt.tight_layout()
        fi_path = GRAPHS_DIR / f"step7_feature_importance_{dataset_key}.png"
        fig_fi.savefig(fi_path, dpi=150)
        plt.close(fig_fi)

    return rows


def threshold_analysis(dataset_key: str) -> pd.DataFrame:
    preds_bundle = joblib.load(MODELS_DIR / f"preds_{dataset_key}.joblib")
    dataset_name = preds_bundle["dataset"]
    y_test = np.asarray(preds_bundle["y_test"])
    rows = []
    for model_name, info in preds_bundle["predictions"].items():
        y_prob = np.asarray(info["y_prob"])
        for threshold in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
            y_pred = (y_prob >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
            rows.append({
                "dataset": dataset_name,
                "model": model_name,
                "threshold": threshold,
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "FPR": round(float(fp / max(fp + tn, 1)), 4),
                "FNR": round(float(fn / max(fn + tp, 1)), 4),
                "FP": int(fp),
                "FN": int(fn),
            })
    return pd.DataFrame(rows)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    all_rows.extend(evaluate_dataset_models("phishbd"))
    all_rows.extend(evaluate_dataset_models("phiusiil"))

    eval_df = pd.DataFrame(all_rows)
    out_csv = TABLES_DIR / "step7_model_evaluation.csv"
    eval_df.to_csv(out_csv, index=False)

    threshold_df = pd.concat(
        [threshold_analysis("phishbd"), threshold_analysis("phiusiil")],
        ignore_index=True,
    )
    threshold_path = TABLES_DIR / "step7_threshold_analysis.csv"
    threshold_df.to_csv(threshold_path, index=False)

    print("\n" + "=" * 80)
    print("STEP 7: MODEL PERFORMANCE EVALUATION SUMMARY")
    print("=" * 80)
    cols_to_show = [
        "dataset", "model", "accuracy", "precision", "recall",
        "f1_score", "roc_auc", "pr_auc", "false_positive_rate", "brier_score"
    ]
    print(eval_df[cols_to_show].to_string(index=False))
    print(f"\nSaved evaluation table to: {out_csv}")
    print(f"Saved threshold trade-off table to: {threshold_path}")
    print(f"Saved plots to: {GRAPHS_DIR}")


if __name__ == "__main__":
    main()
