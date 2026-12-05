from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"


def collect_confusion_matrices(dataset_key: str) -> tuple[pd.DataFrame, dict]:
    """Compute TN, FP, FN, TP and rates for all saved models on a dataset."""
    bundle = joblib.load(MODELS_DIR / f"preds_{dataset_key}.joblib")
    dataset_name = bundle["dataset"]
    y_test = np.asarray(bundle["y_test"], dtype=int)
    preds_map = bundle["predictions"]

    rows = []
    cm_dict = {}

    for model_name, res in preds_map.items():
        y_pred = np.asarray(res["y_pred"], dtype=int)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        total = max(tn + fp + fn + tp, 1)
        fpr = fp / max(fp + tn, 1)
        fnr = fn / max(fn + tp, 1)

        rows.append({
            "dataset": dataset_name,
            "model": model_name,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "FPR": round(float(fpr), 4),
            "FNR": round(float(fnr), 4),
            "error_rate": round(float((fp + fn) / total), 4),
        })
        cm_dict[model_name] = cm

    return pd.DataFrame(rows), cm_dict


def plot_confusion_grids(dataset_name: str, cm_dict: dict, out_path: Path) -> None:
    """Plot a 2x2 heatmap grid of confusion matrices for all 4 models."""
    models = ["Logistic_Regression", "Random_Forest", "SVM", "XGBoost"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle(f"Confusion Matrices - {dataset_name}", fontsize=13, fontweight="bold")

    for ax, model_name in zip(axes.flat, models):
        cm = cm_dict.get(model_name, np.zeros((2, 2), dtype=int))
        im = ax.imshow(cm, cmap="Blues")

        for r in range(2):
            for c in range(2):
                val = int(cm[r, c])
                thresh = cm.max() / 2.0 if cm.max() > 0 else 0
                color = "white" if val > thresh else "black"
                ax.text(c, r, f"{val:,}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

        ax.set_title(model_name)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0 (Safe)", "Pred 1 (Phish)"])
        ax.set_yticklabels(["Actual 0 (Safe)", "Actual 1 (Phish)"])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    df_pbd, cm_pbd = collect_confusion_matrices("phishbd")
    df_phiu, cm_phiu = collect_confusion_matrices("phiusiil")

    combined = pd.concat([df_pbd, df_phiu], ignore_index=True)
    csv_path = TABLES_DIR / "step6_confusion_matrix.csv"
    combined.to_csv(csv_path, index=False)

    pbd_img = GRAPHS_DIR / "step6_cm_phishbd.png"
    phiu_img = GRAPHS_DIR / "step6_cm_phiusiil.png"
    plot_confusion_grids("PhishBD_2026", cm_pbd, pbd_img)
    plot_confusion_grids("PhiUSIIL", cm_phiu, phiu_img)

    print("\n" + "=" * 80)
    print("CONFUSION MATRIX SUMMARY (TN, FP, FN, TP)")
    print("=" * 80)
    print(combined.to_string(index=False))
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved PhishBD plot: {pbd_img}")
    print(f"Saved PhiUSIIL plot: {phiu_img}")


if __name__ == "__main__":
    main()