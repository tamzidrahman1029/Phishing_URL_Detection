from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from url_features import FEATURE_SCHEMA_VERSION

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"

POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0


def build_models(random_state: int = 42) -> dict:
    svm_base = LinearSVC(C=1.0, random_state=random_state, max_iter=2000)
    svm_calibrated = CalibratedClassifierCV(estimator=svm_base, cv=3, method="sigmoid")

    return {
        "Logistic_Regression": LogisticRegression(
            C=1.0, max_iter=1000, random_state=random_state
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_split=5,
            n_jobs=-1,
            random_state=random_state,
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


def positive_class_probability(model, X) -> np.ndarray:
    classes = list(getattr(model, "classes_", []))
    if POSITIVE_LABEL not in classes:
        raise ValueError(
            f"Model has no positive class {POSITIVE_LABEL}; classes={classes}"
        )
    return np.asarray(model.predict_proba(X))[:, classes.index(POSITIVE_LABEL)]


def train_and_save_for_dataset(dataset_key: str, payload: dict, selected_features: list[str]) -> list[dict]:
    feature_order = list(payload["feature_names"])
    for feature in selected_features:
        if feature not in feature_order:
            raise ValueError(f"GA selected unknown feature: {feature}")

    X_train = payload["X_train_scaled"][selected_features].to_numpy()
    y_train = payload["y_train"].to_numpy()
    X_test = payload["X_test_scaled"][selected_features].to_numpy()
    y_test = payload["y_test"].to_numpy()

    models = build_models(random_state=42)
    records = []
    saved_preds = {
        "dataset": payload["dataset_name"],
        "dataset_key": dataset_key,
        "selected_features": selected_features,
        "y_test": y_test,
        "label_convention": "1=phishing, 0=legitimate",
        "predictions": {},
    }

    print("\n" + "=" * 70)
    print(f"TRAINING MODELS ON {payload['dataset_name']} ({len(selected_features)} GA features)")
    print("=" * 70)

    for model_name, clf in models.items():
        t_train_start = time.perf_counter()
        clf.fit(X_train, y_train)
        train_time = time.perf_counter() - t_train_start

        t_pred_start = time.perf_counter()
        y_pred = clf.predict(X_test)
        y_prob = positive_class_probability(clf, X_test)
        pred_time = time.perf_counter() - t_pred_start

        classes = [int(c) for c in getattr(clf, "classes_", [])]
        model_file = MODELS_DIR / f"{dataset_key}_{model_name}.joblib"
        joblib.dump(
            {
                "model": clf,
                "model_name": model_name,
                "dataset": payload["dataset_name"],
                "dataset_key": dataset_key,
                "features": list(selected_features),
                "feature_order": feature_order,
                "scaler": payload["scaler"],
                "positive_label": POSITIVE_LABEL,
                "negative_label": NEGATIVE_LABEL,
                "label_convention": "1=phishing, 0=legitimate",
                "classes": classes,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
            },
            model_file,
        )

        saved_preds["predictions"][model_name] = {
            "y_pred": y_pred,
            "y_prob": y_prob,
            "train_time_sec": round(train_time, 4),
            "pred_time_sec": round(pred_time, 4),
        }

        records.append({
            "dataset": payload["dataset_name"],
            "model": model_name,
            "num_features": len(selected_features),
            "train_time_sec": round(train_time, 4),
            "pred_time_sec": round(pred_time, 4),
            "saved_model": model_file.name,
        })

        print(f"  [{model_name:20s}] Train: {train_time:6.2f}s | Pred ({len(y_test)} rows): {pred_time:6.4f}s | classes={classes}")

    joblib.dump(saved_preds, MODELS_DIR / f"preds_{dataset_key}.joblib")
    return records


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    pbd_payload = joblib.load(MODELS_DIR / "preprocessed_phishbd.joblib")
    phiu_payload = joblib.load(MODELS_DIR / "preprocessed_phiusiil.joblib")
    ga_bundle = joblib.load(MODELS_DIR / "ga_selected_features.joblib")

    pbd_feats = ga_bundle["phishbd_selected_features"]
    phiu_feats = ga_bundle["phiusiil_selected_features"]

    all_records = []
    all_records.extend(train_and_save_for_dataset("phishbd", pbd_payload, pbd_feats))
    all_records.extend(train_and_save_for_dataset("phiusiil", phiu_payload, phiu_feats))

    timing_df = pd.DataFrame(all_records)
    out_csv = TABLES_DIR / "step6_model_training_times.csv"
    timing_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 70)
    print("STEP 6: MODEL TRAINING & PREDICTION TIME SUMMARY")
    print("=" * 70)
    print(timing_df.to_string(index=False))
    print(f"\nSaved timing summary to: {out_csv}")


if __name__ == "__main__":
    main()
