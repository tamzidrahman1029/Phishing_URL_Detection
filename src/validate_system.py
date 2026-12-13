from __future__ import annotations

import sys
import traceback
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predictor import (
    DATASETS,
    MODELS,
    PredictionError,
    inspect_bundle,
    predict_url,
    risk_tier_for,
)
from url_features import (
    COMMON_FEATURES,
    PHISHBD_FEATURES,
    PHIUSIIL_FEATURES,
    extract_common_features,
    extract_features_for_dataset,
    validate_feature_dict,
)

MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"

SAFE_URLS = [
    "https://www.google.com",
    "https://www.microsoft.com",
    "https://www.wikipedia.org",
    "https://github.com",
    "https://www.amazon.com",
    "https://www.bkash.com",
    "https://www.example.com",
]
PHISHING_URLS = [
    "http://nagad-bonus-free-claim.top/login/verify.php",
    "http://secure-paypal-login.xyz/account/verify",
    "http://bkash-verify.xyz/login",
    "http://google.com.secure-login.tk/verify",
    "http://paypal.com.account-verify.cf/",
    "http://192.168.1.1/login",
]
BAD_URLS = ["", "   ", "http://exa mple.com", "not-a-url", "https://"]


class Checker:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def check(self, name: str, func) -> None:
        try:
            ok, detail = func()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}" + (f" - {detail}" if detail else ""))
        self.rows.append({"check": name, "status": status, "detail": detail})

    @property
    def failures(self) -> int:
        return sum(row["status"] == "FAIL" for row in self.rows)


def _model_file(dataset_key: str, model_name: str) -> Path:
    return MODELS_DIR / f"{dataset_key}_{model_name}.joblib"


def check_files() -> tuple[bool, str]:
    required = [
        MODELS_DIR / "ga_selected_features.joblib",
        MODELS_DIR / "canonical_feature_metadata.joblib",
        MODELS_DIR / "common_url_features.joblib",
        BASE_DIR / "datasets" / "PhishBD_2026" / "PhishBD_2026_canonical.csv",
        BASE_DIR / "datasets" / "PhiUSIIL" / "PhiUSIIL_canonical.csv",
        TABLES_DIR / "feature_parity_report.csv",
    ]
    required += [_model_file(ds, model) for ds in DATASETS for model in MODELS]
    missing = [str(path.relative_to(BASE_DIR)) for path in required if not path.exists()]
    return (not missing, f"missing: {missing}" if missing else f"{len(required)} required files found")


def check_schemas() -> tuple[bool, str]:
    unique_ok = (
        len(PHISHBD_FEATURES) == len(set(PHISHBD_FEATURES)) == 73
        and len(PHIUSIIL_FEATURES) == len(set(PHIUSIIL_FEATURES)) == 16
        and len(COMMON_FEATURES) == len(set(COMMON_FEATURES)) == 13
    )
    detail = (
        f"PhishBD={len(PHISHBD_FEATURES)}, PhiUSIIL={len(PHIUSIIL_FEATURES)}, "
        f"Common={len(COMMON_FEATURES)}"
    )
    return unique_ok, detail


def check_bundles() -> tuple[bool, str]:
    problems = []
    for dataset_key in DATASETS:
        for model_name in MODELS:
            report = inspect_bundle(dataset_key, model_name)
            if not report["compatible"]:
                problems.append(f"{dataset_key}/{model_name}: {report}")
    return not problems, "all 8 model bundles are compatible" if not problems else str(problems)


def check_feature_extraction() -> tuple[bool, str]:
    urls = [
        "https://www.google.com",
        "https://www.google.com/search?q=phishing&hl=en",
        "http://nagad-bonus-free-claim.top/login/verify.php",
        "http://192.168.1.1:8080/login",
        "https://example.co.uk/path/file.exe",
        "https://xn--80adsajisqq.xn--p1ai/",
        "",
    ]
    problems = []
    for dataset_key, schema in (("phishbd", PHISHBD_FEATURES), ("phiusiil", PHIUSIIL_FEATURES)):
        for url in urls:
            features = extract_features_for_dataset(dataset_key, url)
            try:
                validate_feature_dict(features, schema)
            except ValueError as exc:
                problems.append(f"{dataset_key} {url!r}: {exc}")
            if len(features) != len(schema):
                problems.append(f"{dataset_key} {url!r}: {len(features)} features")
    return not problems, "schemas, names and finite values verified" if not problems else str(problems[:5])


def check_safe_urls() -> tuple[bool, str]:
    problems = []
    for dataset_key in DATASETS:
        for url in SAFE_URLS:
            result = predict_url(url, dataset_key, "XGBoost")
            if result.verdict != "LEGITIMATE":
                problems.append(
                    f"{dataset_key} {url}: {result.verdict} p={result.phishing_probability:.3f}"
                )
    return not problems, "all safe URLs predicted legitimate" if not problems else str(problems[:5])


def check_phishing_urls() -> tuple[bool, str]:
    problems = []
    for dataset_key in DATASETS:
        for url in PHISHING_URLS:
            result = predict_url(url, dataset_key, "XGBoost")
            if result.verdict != "PHISHING":
                problems.append(
                    f"{dataset_key} {url}: {result.verdict} p={result.phishing_probability:.3f}"
                )
    return not problems, "all phishing URLs predicted phishing" if not problems else str(problems[:5])


def check_probability_and_risk() -> tuple[bool, str]:
    problems = []
    samples = [
        ("phishbd", SAFE_URLS[0]),
        ("phishbd", PHISHING_URLS[0]),
        ("phiusiil", SAFE_URLS[0]),
        ("phiusiil", PHISHING_URLS[0]),
    ]
    for dataset_key, url in samples:
        result = predict_url(url, dataset_key, "XGBoost")
        expected_score = round(result.phishing_probability * 100.0, 2)
        if abs(result.risk_score - expected_score) > 0.011:
            problems.append(f"{dataset_key} {url}: risk={result.risk_score} expected={expected_score}")
        if result.risk_tier != risk_tier_for(result.risk_score):
            problems.append(f"{dataset_key} {url}: tier={result.risk_tier}")
        if (result.phishing_probability >= 0.5) != result.is_phishing:
            problems.append(f"{dataset_key} {url}: probability/verdict mismatch")
    return not problems, "probability, 0-100 score, tier and verdict agree" if not problems else str(problems)


def check_error_handling() -> tuple[bool, str]:
    problems = []
    for bad in BAD_URLS:
        try:
            predict_url(bad, "phiusiil", "XGBoost")
        except PredictionError:
            continue
        except Exception as exc:
            problems.append(f"{bad!r}: raised {type(exc).__name__} instead of PredictionError")
        else:
            problems.append(f"{bad!r}: was accepted")
    return not problems, "invalid inputs raise a friendly PredictionError" if not problems else str(problems)


def check_label_metadata() -> tuple[bool, str]:
    metadata = joblib.load(MODELS_DIR / "canonical_feature_metadata.joblib")
    problems = []
    if metadata.get("label_convention") != {"1": "phishing", "0": "legitimate"}:
        problems.append(f"unexpected label convention: {metadata.get('label_convention')}")
    phishbd_meta = metadata["datasets"]["phishbd"]
    phi_meta = metadata["datasets"]["phiusiil"]
    if phishbd_meta.get("label_was_inverted") is not False:
        problems.append("PhishBD should not have been inverted")
    if phi_meta.get("label_was_inverted") is not True:
        problems.append("PhiUSIIL inversion is not recorded")
    for key, column in (("phishbd", "label"), ("phiusiil", "label")):
        frame = pd.read_csv(metadata["datasets"][key]["canonical"], usecols=[column])
        values = set(frame[column].dropna().astype(int).unique())
        if not values.issubset({0, 1}):
            problems.append(f"{key} labels are not binary: {values}")
    return not problems, "1=phishing / 0=legitimate metadata is consistent" if not problems else str(problems)


def check_parity_report() -> tuple[bool, str]:
    report = pd.read_csv(TABLES_DIR / "feature_parity_report.csv")
    problems = []
    phi = report[report["dataset"] == "PhiUSIIL"]
    if len(phi) != len(PHIUSIIL_FEATURES):
        problems.append(f"PhiUSIIL parity rows={len(phi)}")
    elif phi["within_0.002_pct"].min() < 99.0:
        problems.append(f"PhiUSIIL parity too low: {phi['within_0.002_pct'].min()}")
    pbd = report[report["dataset"] == "PhishBD_2026"]
    cv_rows = pbd[pbd["feature"] == "cv_ratio_url"]
    if cv_rows.empty or float(cv_rows.iloc[0]["within_0.002_pct"]) >= 50.0:
        problems.append("the documented PhishBD cv_ratio inconsistency is missing")
    return not problems, "PhiUSIIL parity ~100%; legacy PhishBD inconsistency documented" if not problems else str(problems)


def check_test_metrics() -> tuple[bool, str]:
    problems = []
    details = []
    thresholds = {"phishbd": (0.93, 0.20), "phiusiil": (0.98, 0.02)}
    for dataset_key, (min_acc, max_fpr) in thresholds.items():
        bundle = joblib.load(MODELS_DIR / f"preds_{dataset_key}.joblib")
        y = np.asarray(bundle["y_test"])
        info = bundle["predictions"]["XGBoost"]
        y_pred = np.asarray(info["y_pred"])
        accuracy = float((y_pred == y).mean())
        tn = int(((y == 0) & (y_pred == 0)).sum())
        fp = int(((y == 0) & (y_pred == 1)).sum())
        fpr = fp / max(tn + fp, 1)
        details.append(f"{dataset_key}: acc={accuracy:.4f}, FPR={fpr:.4f}")
        if accuracy < min_acc:
            problems.append(f"{dataset_key} accuracy {accuracy:.4f} < {min_acc}")
        if fpr > max_fpr:
            problems.append(f"{dataset_key} FPR {fpr:.4f} > {max_fpr}")
    return not problems, "; ".join(details)


def check_common_bundle() -> tuple[bool, str]:
    bundle = joblib.load(MODELS_DIR / "common_url_features.joblib")
    problems = []
    if list(bundle.get("features", [])) != COMMON_FEATURES:
        problems.append("common feature list mismatch")
    for key in ("phishbd_df", "phiusiil_df"):
        frame = bundle.get(key)
        if frame is None:
            problems.append(f"{key} missing")
            continue
        missing = [name for name in COMMON_FEATURES if name not in frame.columns]
        if missing:
            problems.append(f"{key} missing columns {missing}")
        labels = set(pd.to_numeric(frame["label"], errors="coerce").dropna().astype(int).unique())
        if not labels.issubset({0, 1}):
            problems.append(f"{key} non-binary labels {labels}")
    return not problems, "13-feature cross-dataset bundle is consistent" if not problems else str(problems)


def check_gui_import() -> tuple[bool, str]:
    import importlib

    module = importlib.import_module("desktop_app")
    ok = hasattr(module, "PhishingDetectorApp")
    return ok, "desktop_app.PhishingDetectorApp imported successfully" if ok else "class missing"


def check_canonical_columns() -> tuple[bool, str]:
    problems = []
    specs = {
        "phishbd": (
            BASE_DIR / "datasets" / "PhishBD_2026" / "PhishBD_2026_canonical.csv",
            "url",
            PHISHBD_FEATURES,
        ),
        "phiusiil": (
            BASE_DIR / "datasets" / "PhiUSIIL" / "PhiUSIIL_canonical.csv",
            "URL",
            PHIUSIIL_FEATURES,
        ),
    }
    for key, (path, url_col, schema) in specs.items():
        header = pd.read_csv(path, nrows=0)
        expected = [url_col, "label", *schema]
        missing = [name for name in expected if name not in header.columns]
        extra = [name for name in header.columns if name not in expected]
        if missing:
            problems.append(f"{key} missing columns {missing}")
        if extra:
            problems.append(f"{key} unexpected columns {extra}")
    return not problems, "canonical CSV columns and order verified" if not problems else str(problems)


def check_end_to_end_consistency() -> tuple[bool, str]:
    problems = []
    details = []
    thresholds = {"phishbd": 0.90, "phiusiil": 0.97}
    for dataset_key, min_accuracy in thresholds.items():
        payload = joblib.load(MODELS_DIR / f"preprocessed_{dataset_key}.joblib")
        urls = pd.Series(payload["url_test"]).astype(str).to_numpy()
        labels = np.asarray(payload["y_test"])
        rng = np.random.default_rng(123)
        n = min(250, len(urls))
        picked = rng.choice(len(urls), size=n, replace=False)

        correct = 0
        scored = 0
        skipped = 0
        legit_total = legit_fp = 0
        for index in picked:
            try:
                result = predict_url(str(urls[index]), dataset_key, "XGBoost")
            except PredictionError:
                skipped += 1
                continue
            scored += 1
            actual = int(labels[index])
            if result.predicted_class == actual:
                correct += 1
            if actual == 0:
                legit_total += 1
                if result.predicted_class == 1:
                    legit_fp += 1
        accuracy = correct / max(scored, 1)
        fpr = legit_fp / max(legit_total, 1)
        details.append(
            f"{dataset_key}: scored={scored}, skipped={skipped}, "
            f"end-to-end accuracy={accuracy:.4f}, sample FPR={fpr:.4f}"
        )
        if scored < 100:
            problems.append(f"{dataset_key}: only {scored} URLs could be scored")
        if accuracy < min_accuracy:
            problems.append(
                f"{dataset_key} end-to-end accuracy {accuracy:.4f} < {min_accuracy}"
            )
    return not problems, "; ".join(details) if not problems else str(problems)


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    checker = Checker()

    print("=" * 78)
    print("PHISHING URL DETECTION - SYSTEM VALIDATION")
    print("=" * 78)

    checker.check("Required files exist", check_files)
    checker.check("Feature schema sizes and uniqueness", check_schemas)
    checker.check("Canonical CSV columns", check_canonical_columns)
    checker.check("Model bundles are compatible", check_bundles)
    checker.check("Label metadata is consistent", check_label_metadata)
    checker.check("Feature extraction is valid for both schemas", check_feature_extraction)
    checker.check("Feature parity report", check_parity_report)
    checker.check("Held-out test metrics", check_test_metrics)
    checker.check("Cross-dataset bundle", check_common_bundle)
    checker.check("Known safe URLs", check_safe_urls)
    checker.check("End-to-end held-out URL spot check", check_end_to_end_consistency)
    checker.check("Known phishing URLs", check_phishing_urls)
    checker.check("Probability / risk mapping", check_probability_and_risk)
    checker.check("Invalid URL error handling", check_error_handling)
    checker.check("GUI imports", check_gui_import)

    report = pd.DataFrame(checker.rows)
    report_path = TABLES_DIR / "validation_report.txt"
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Validation run: {datetime.now().isoformat(timespec='seconds')}\n")
        handle.write(f"Checks: {len(checker.rows)} | Failures: {checker.failures}\n\n")
        for row in checker.rows:
            handle.write(f"[{row['status']}] {row['check']}\n")
            if row["detail"]:
                handle.write(f"       {row['detail']}\n")

    print("\n" + "=" * 78)
    print(f"RESULT: {len(checker.rows) - checker.failures}/{len(checker.rows)} checks passed")
    print(f"Report saved to: {report_path}")
    print("=" * 78)

    return 1 if checker.failures else 0


if __name__ == "__main__":
    sys.exit(main())
