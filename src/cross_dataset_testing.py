from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"


def build_models(random_state: int = 42) -> dict:
    svm_base = LinearSVC(C=1.0, random_state=random_state, max_iter=2000)
    svm_calibrated = CalibratedClassifierCV(estimator=svm_base, cv=3, method="sigmoid")

    return {
        "Logistic_Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=random_state),
        "Random_Forest": RandomForestClassifier(
            n_estimators=150, max_depth=20, min_samples_split=5, n_jobs=-1, random_state=random_state
        ),
        "SVM": svm_calibrated,
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def run_cross_experiment(
    exp_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    train_label_name: str,
    test_label_name: str,
) -> list[dict]:
    """Train on train_df (common features) and evaluate directly on unseen test_df."""
    X_train_raw = train_df[features].to_numpy()
    y_train = train_df["label"].to_numpy()
    X_test_raw = test_df[features].to_numpy()
    y_test = test_df["label"].to_numpy()

    # Fit scaler ONLY on training dataset (no leakage from test dataset)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    models = build_models(random_state=42)
    exp_rows = []

    print("\n" + "=" * 75)
    print(f"{exp_name}: Train={train_label_name} ({len(y_train)} rows) -> Test={test_label_name} ({len(y_test)} rows)")
    print("=" * 75)

    for model_name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        brier = brier_score_loss(y_test, y_prob)

        row = {
            "experiment": exp_name,
            "train_dataset": train_label_name,
            "test_dataset": test_label_name,
            "model": model_name,
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(roc_auc), 4),
            "pr_auc": round(float(pr_auc), 4),
            "brier_score": round(float(brier), 4),
        }
        exp_rows.append(row)
        print(
            f"  [{model_name:20s}] Acc: {acc:.4f} | Prec: {prec:.4f} | "
            f"Rec: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {roc_auc:.4f}"
        )

    return exp_rows


def save_cross_dataset_plot(df_res: pd.DataFrame) -> None:
    """Save bar chart comparing F1 and Accuracy across Experiment 1 and Experiment 2."""
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, exp in enumerate(["Exp1_Train_PhishBD_Test_PhiUSIIL", "Exp2_Train_PhiUSIIL_Test_PhishBD"]):
        sub = df_res[df_res["experiment"] == exp]
        x = np.arange(len(sub))
        width = 0.35
        axes[idx].bar(x - width / 2, sub["accuracy"], width, label="Accuracy")
        axes[idx].bar(x + width / 2, sub["f1_score"], width, label="F1-Score")
        axes[idx].set_title(exp)
        axes[idx].set_xticks(x)
        axes[idx].set_xticklabels(sub["model"], rotation=20)
        axes[idx].set_ylim(0, 1.05)
        axes[idx].legend()

    plt.tight_layout()
    out_path = GRAPHS_DIR / "step8_cross_dataset_comparison.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved cross-dataset comparison graph to: {out_path}")


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(MODELS_DIR / "common_url_features.joblib")
    features = bundle["features"]
    pbd_df = bundle["phishbd_df"]
    phiu_df = bundle["phiusiil_df"]

    all_rows = []
    all_rows.extend(
        run_cross_experiment(
            "Exp1_Train_PhishBD_Test_PhiUSIIL",
            pbd_df,
            phiu_df,
            features,
            "PhishBD_2026",
            "PhiUSIIL",
        )
    )
    all_rows.extend(
        run_cross_experiment(
            "Exp2_Train_PhiUSIIL_Test_PhishBD",
            phiu_df,
            pbd_df,
            features,
            "PhiUSIIL",
            "PhishBD_2026",
        )
    )

    res_df = pd.DataFrame(all_rows)
    out_csv = TABLES_DIR / "step8_cross_dataset_evaluation.csv"
    res_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print("STEP 8: CROSS-DATASET EVALUATION SUMMARY")
    print("=" * 80)
    print(res_df.to_string(index=False))
    print(f"\nSaved cross-dataset table to: {out_csv}")

    save_cross_dataset_plot(res_df)


if __name__ == "__main__":
    main()