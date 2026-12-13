from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from url_features import (
    DATASET_SCHEMAS,
    extract_features_for_dataset,
    validate_feature_dict,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

DATASETS = {
    "phishbd": "PhishBD_2026",
    "phiusiil": "PhiUSIIL",
}
DATASET_LABELS = {v: k for k, v in DATASETS.items()}
MODELS = ["XGBoost", "Random_Forest", "Logistic_Regression", "SVM"]
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0

RISK_TIERS = [
    (0.0, 25.0, "Low"),
    (25.0, 55.0, "Medium"),
    (55.0, 80.0, "High"),
    (80.0, 100.01, "Critical"),
]

HOSTNAME_RE = re.compile(r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+[a-z0-9\-]{2,63}$", re.I)


class PredictionError(RuntimeError):
    pass


@dataclass
class PredictionResult:
    url: str
    dataset: str
    dataset_key: str
    model_name: str
    verdict: str
    predicted_class: int
    phishing_probability: float
    risk_score: float
    risk_tier: str
    classes: list[int]
    n_features_total: int
    n_features_selected: int
    top_signals: list[tuple[str, float, float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_phishing(self) -> bool:
        return self.predicted_class == POSITIVE_LABEL


def risk_tier_for(score: float) -> str:
    for low, high, name in RISK_TIERS:
        if low <= score < high:
            return name
    return "Critical"


def validate_url(raw_url: str) -> str:
    if raw_url is None:
        raise PredictionError("No URL was provided.")
    url = str(raw_url).strip()
    if not url:
        raise PredictionError("Please enter a URL.")
    if any(ch.isspace() for ch in url):
        raise PredictionError("The URL contains spaces. Please enter a single URL.")
    if len(url) > 4096:
        raise PredictionError("The URL is too long (maximum 4096 characters).")

    candidate = url if re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", url) else "http://" + url
    authority = candidate.split("://", 1)[1].split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if "@" in authority:
        authority = authority.rsplit("@", 1)[1]
    host = authority
    if authority.startswith("["):
        end = authority.find("]")
        host = authority[: end + 1] if end != -1 else ""
    elif ":" in authority:
        host = authority.rsplit(":", 1)[0]
    host = host.strip(".").lower()

    if not host:
        raise PredictionError("The URL does not contain a hostname.")
    if host in {"localhost", "localhost.localdomain"}:
        return url
    try:
        import ipaddress

        ipaddress.ip_address(host.strip("[]"))
        return url
    except ValueError:
        pass
    if not HOSTNAME_RE.fullmatch(host):
        raise PredictionError(
            "This does not look like a valid URL hostname. "
            "Example: https://www.example.com/page"
        )
    return url


@lru_cache(maxsize=32)
def _load_bundle_cached(dataset_key: str, model_name: str, model_mtime_ns: int) -> dict:
    path = MODELS_DIR / f"{dataset_key}_{model_name}.joblib"
    if not path.exists():
        raise PredictionError(
            f"Model file not found:\n{path}\n\n"
            f"Run the training pipeline first:\n"
            f"  .\\venv\\Scripts\\python.exe src\\run_pipeline.py"
        )
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        raise PredictionError(f"Could not load model:\n{path}\n\n{exc}") from exc
    return bundle


def load_bundle(dataset_key: str, model_name: str) -> dict:
    if dataset_key not in DATASET_SCHEMAS:
        raise PredictionError(f"Unknown dataset key: {dataset_key}")
    if model_name not in MODELS:
        raise PredictionError(f"Unknown model: {model_name}")
    path = MODELS_DIR / f"{dataset_key}_{model_name}.joblib"
    mtime = path.stat().st_mtime_ns if path.exists() else 0
    bundle = _load_bundle_cached(dataset_key, model_name, mtime)

    required = {"model", "scaler", "features", "feature_order"}
    missing = required - set(bundle)
    if missing:
        raise PredictionError(
            "This model file is from the old, inconsistent training pipeline "
            f"(missing metadata: {sorted(missing)}).\n\n"
            "Regenerate the models with:\n  .\\venv\\Scripts\\python.exe src\\run_pipeline.py"
        )
    return bundle


def inspect_bundle(dataset_key: str, model_name: str) -> dict:
    bundle = load_bundle(dataset_key, model_name)
    scaler = bundle["scaler"]
    model = bundle["model"]
    schema = DATASET_SCHEMAS[dataset_key]
    scaler_names = list(getattr(scaler, "feature_names_in_", []))
    feature_order = list(bundle.get("feature_order", []))
    selected = list(bundle.get("features", []))
    classes = [int(c) for c in getattr(model, "classes_", [])]
    report = {
        "dataset_key": dataset_key,
        "model_name": model_name,
        "scaler_features_match_schema": scaler_names == schema,
        "scaler_feature_count": len(scaler_names),
        "schema_feature_count": len(schema),
        "feature_order_matches_schema": feature_order == schema,
        "selected_features_are_subset": set(selected).issubset(set(feature_order)),
        "model_n_features_in": int(getattr(model, "n_features_in_", -1)),
        "selected_feature_count": len(selected),
        "classes": classes,
        "positive_label": bundle.get("positive_label"),
        "feature_schema_version": bundle.get("feature_schema_version"),
    }
    report["compatible"] = all([
        report["scaler_features_match_schema"],
        report["feature_order_matches_schema"],
        report["selected_features_are_subset"],
        report["model_n_features_in"] == len(selected),
        POSITIVE_LABEL in classes,
    ])
    return report


def _top_signals(scaled_row: np.ndarray, columns: list[str], selected: list[str],
                 limit: int = 6) -> list[tuple[str, float, float]]:
    index = {name: i for i, name in enumerate(columns)}
    signals = [(name, float(scaled_row[index[name]])) for name in selected]
    signals.sort(key=lambda item: abs(item[1]), reverse=True)
    return [(name, value, abs(value)) for name, value in signals[:limit]]


def predict_url(raw_url: str, dataset_key: str, model_name: str) -> PredictionResult:
    url = validate_url(raw_url)
    scoring_url = url if re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", url) else "http://" + url
    bundle = load_bundle(dataset_key, model_name)

    scaler = bundle["scaler"]
    model = bundle["model"]
    selected = list(bundle["features"])
    feature_order = list(bundle["feature_order"])
    schema = DATASET_SCHEMAS[dataset_key]

    if feature_order != schema:
        raise PredictionError(
            "Model feature order does not match the canonical schema. "
            "The model must be retrained. Run: .\\venv\\Scripts\\python.exe src\\run_pipeline.py"
        )
    if list(getattr(scaler, "feature_names_in_", [])) != schema:
        raise PredictionError(
            "Scaler feature names do not match the canonical schema. "
            "The model must be retrained. Run: .\\venv\\Scripts\\python.exe src\\run_pipeline.py"
        )

    features = extract_features_for_dataset(dataset_key, scoring_url)
    validate_feature_dict(features, schema, context=f"{dataset_key} prediction")

    input_df = pd.DataFrame([[features[name] for name in feature_order]], columns=feature_order)
    scaled = scaler.transform(input_df)
    scaled_df = pd.DataFrame(scaled, columns=feature_order)
    X = scaled_df[selected]
    if X.shape[1] != int(getattr(model, "n_features_in_", -1)):
        raise PredictionError(
            f"Feature count mismatch: model expects {getattr(model, 'n_features_in_', '?')}, "
            f"received {X.shape[1]}."
        )

    classes = [int(c) for c in getattr(model, "classes_", [])]
    if POSITIVE_LABEL not in classes:
        raise PredictionError(
            f"Model does not contain the phishing class {POSITIVE_LABEL}. "
            f"classes_={classes}. Check the training label mapping."
        )
    if not hasattr(model, "predict_proba"):
        raise PredictionError("This model does not support predict_proba().")

    predicted_class = int(model.predict(X)[0])
    probability = float(np.asarray(model.predict_proba(X))[0][classes.index(POSITIVE_LABEL)])
    probability = min(max(probability, 0.0), 1.0)
    risk_score = round(probability * 100.0, 2)
    tier = risk_tier_for(risk_score)

    warnings = []
    if abs(probability - 0.5) < 0.10:
        warnings.append("Close to the 0.5 decision boundary; treat this result with caution.")

    return PredictionResult(
        url=url,
        dataset=DATASETS[dataset_key],
        dataset_key=dataset_key,
        model_name=model_name,
        verdict="PHISHING" if predicted_class == POSITIVE_LABEL else "LEGITIMATE",
        predicted_class=predicted_class,
        phishing_probability=probability,
        risk_score=risk_score,
        risk_tier=tier,
        classes=classes,
        n_features_total=len(feature_order),
        n_features_selected=len(selected),
        top_signals=_top_signals(scaled[0], feature_order, selected),
        warnings=warnings,
    )



def predict_all_models(raw_url: str, dataset_key: str) -> list[PredictionResult]:
    return [predict_url(raw_url, dataset_key, name) for name in MODELS]


def consensus_verdict(results: list[PredictionResult]) -> tuple[str, int]:
    if not results:
        raise PredictionError("No model results were supplied for the consensus.")
    votes = sum(1 for result in results if result.is_phishing)
    if votes >= 3:
        return "PHISHING", votes
    if votes <= 1:
        return "LEGITIMATE", votes
    return "NEEDS REVIEW", votes
