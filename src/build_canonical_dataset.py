from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from url_features import (
    COMMON_FEATURES,
    FEATURE_SCHEMA_VERSION,
    PHISHBD_FEATURES,
    PHIUSIIL_FEATURES,
    extract_common_features,
    extract_phishbd_features,
    extract_phiusiil_features,
)

BASE_DIR = Path(__file__).resolve().parent.parent
PHISHBD_DIR = BASE_DIR / "datasets" / "PhishBD_2026"
PHIUSIIL_DIR = BASE_DIR / "datasets" / "PhiUSIIL"
MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"

PHISHBD_SOURCE = PHISHBD_DIR / "PhishBD_2026_73_features.csv"
PHIUSIIL_SOURCE = PHIUSIIL_DIR / "url_features_extracted1.csv"


def _extract_frame(urls: pd.Series, extractor) -> pd.DataFrame:
    rows = []
    total = len(urls)
    for i, url in enumerate(urls, 1):
        rows.append(extractor(url))
        if i % 20000 == 0:
            print(f"    extracted {i:,}/{total:,}")
    return pd.DataFrame(rows)


def build_phishbd() -> tuple[pd.DataFrame, dict]:
    print(f"\n[PhishBD_2026] reading {PHISHBD_SOURCE.name}")
    source = pd.read_csv(PHISHBD_SOURCE, low_memory=False)
    urls = source["url"].fillna("").astype(str)
    labels = source["label"].astype(int)
    print(f"  rows={len(source):,} | label counts={labels.value_counts().to_dict()}")

    features = _extract_frame(urls, extract_phishbd_features)
    canonical = pd.concat(
        [pd.DataFrame({"__row_id__": source.index, "url": urls, "label": labels}), features[PHISHBD_FEATURES]],
        axis=1,
    )
    canonical = canonical.dropna(subset=["label"]).reset_index(drop=True)
    return canonical, source


def build_phiusiil() -> tuple[pd.DataFrame, dict]:
    print(f"\n[PhiUSIIL] reading {PHIUSIIL_SOURCE.name}")
    source = pd.read_csv(PHIUSIIL_SOURCE, low_memory=False)
    urls = source["URL"].fillna("").astype(str)
    original_class = pd.to_numeric(source["ClassLabel"], errors="coerce")
    labels = (1 - original_class).astype("Int64")
    print(f"  rows={len(source):,} | original ClassLabel={original_class.value_counts(dropna=False).to_dict()}")
    print(f"  harmonised label (1=phishing)={labels.value_counts(dropna=False).to_dict()}")

    features = _extract_frame(urls, extract_phiusiil_features)
    canonical = pd.concat(
        [pd.DataFrame({"__row_id__": source.index, "URL": urls, "label": labels}), features[PHIUSIIL_FEATURES]],
        axis=1,
    )
    canonical = canonical.dropna(subset=["label"]).reset_index(drop=True)
    canonical["label"] = canonical["label"].astype(int)
    return canonical, source


def parity_report(canonical: pd.DataFrame, source: pd.DataFrame,
                  schema: list[str], dataset_name: str,
                  url_col: str) -> pd.DataFrame:
    rows = []
    stored_indexed = source.copy()
    stored_indexed["__row_id__"] = stored_indexed.index
    stored_indexed = stored_indexed.set_index("__row_id__")
    computed_indexed = canonical.set_index("__row_id__")
    common_ids = stored_indexed.index.intersection(computed_indexed.index)
    for name in schema:
        if name not in source.columns:
            rows.append({"dataset": dataset_name, "feature": name, "stored_column": False})
            continue
        stored = pd.to_numeric(stored_indexed.loc[common_ids, name], errors="coerce").to_numpy(dtype=float)
        recomputed = pd.to_numeric(computed_indexed.loc[common_ids, name], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(stored) & np.isfinite(recomputed)
        if mask.sum() == 0:
            rows.append({"dataset": dataset_name, "feature": name, "stored_column": True})
            continue
        diff = np.abs(stored[mask] - recomputed[mask])
        correlation = (
            float(np.corrcoef(stored[mask], recomputed[mask])[0, 1])
            if stored[mask].std() > 0 and recomputed[mask].std() > 0
            else float("nan")
        )
        rows.append({
            "dataset": dataset_name,
            "feature": name,
            "stored_column": True,
            "n_compared": int(mask.sum()),
            "exact_match_pct": round(float((diff < 1e-6).mean() * 100), 2),
            "within_0.002_pct": round(float((diff < 0.002).mean() * 100), 2),
            "mae": round(float(diff.mean()), 6),
            "max_abs_error": round(float(diff.max()), 6),
            "correlation": round(correlation, 6),
        })
    return pd.DataFrame(rows)


def build_common_bundle(phishbd: pd.DataFrame, phiusiil: pd.DataFrame) -> None:
    print("\n[Common features] extracting 13-feature cross-dataset bundle")
    pbd_common = _extract_frame(phishbd["url"], extract_common_features)
    pbd_df = pd.concat(
        [pd.DataFrame({"url": phishbd["url"], "label": phishbd["label"].astype(int)}), pbd_common],
        axis=1,
    )
    phi_common = _extract_frame(phiusiil["URL"], extract_common_features)
    phi_df = pd.concat(
        [pd.DataFrame({"url": phiusiil["URL"], "label": phiusiil["label"].astype(int)}), phi_common],
        axis=1,
    )
    joblib.dump(
        {
            "features": COMMON_FEATURES,
            "phishbd_df": pbd_df,
            "phiusiil_df": phi_df,
            "label_convention": "1=phishing, 0=legitimate",
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
        },
        MODELS_DIR / "common_url_features.joblib",
    )
    print(f"  saved {MODELS_DIR / 'common_url_features.joblib'}")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    phishbd, pbd_source = build_phishbd()
    phiusiil, phi_source = build_phiusiil()

    pbd_out = PHISHBD_DIR / "PhishBD_2026_canonical.csv"
    phi_out = PHIUSIIL_DIR / "PhiUSIIL_canonical.csv"
    phishbd.drop(columns="__row_id__").to_csv(pbd_out, index=False)
    phiusiil.drop(columns="__row_id__").to_csv(phi_out, index=False)
    print(f"\nSaved {pbd_out} ({phishbd.shape[0]:,} x {phishbd.shape[1]})")
    print(f"Saved {phi_out} ({phiusiil.shape[0]:,} x {phiusiil.shape[1]})")

    parity = pd.concat(
        [
            parity_report(phishbd, pbd_source, PHISHBD_FEATURES, "PhishBD_2026", "url"),
            parity_report(phiusiil, phi_source, PHIUSIIL_FEATURES, "PhiUSIIL", "URL"),
        ],
        ignore_index=True,
    )
    parity_out = TABLES_DIR / "feature_parity_report.csv"
    parity.to_csv(parity_out, index=False)
    print(f"Saved {parity_out}")

    metadata = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "label_convention": {"1": "phishing", "0": "legitimate"},
        "datasets": {
            "phishbd": {
                "name": "PhishBD_2026",
                "key": "phishbd",
                "source": str(PHISHBD_SOURCE),
                "canonical": str(pbd_out),
                "url_column": "url",
                "label_column": "label",
                "features": PHISHBD_FEATURES,
                "label_was_inverted": False,
                "rows": int(len(phishbd)),
            },
            "phiusiil": {
                "name": "PhiUSIIL",
                "key": "phiusiil",
                "source": str(PHIUSIIL_SOURCE),
                "canonical": str(phi_out),
                "url_column": "URL",
                "label_column": "label",
                "features": PHIUSIIL_FEATURES,
                "label_was_inverted": True,
                "original_label_note": "Original ClassLabel uses 1=legitimate, 0=phishing; inverted here.",
                "rows": int(len(phiusiil)),
            },
        },
    }
    joblib.dump(metadata, MODELS_DIR / "canonical_feature_metadata.joblib")

    build_common_bundle(phishbd, phiusiil)

    print("\n" + "=" * 78)
    print("CANONICAL FEATURE REBUILD COMPLETE")
    print("=" * 78)
    print(phishbd["label"].value_counts().rename("PhishBD rows").to_string())
    print(phiusiil["label"].value_counts().rename("PhiUSIIL rows").to_string())
    worst = parity.dropna(subset=["exact_match_pct"]).sort_values("exact_match_pct").head(15)
    print("\nFeatures with the largest divergence from the legacy CSV (proof of inconsistency):")
    print(worst[["dataset", "feature", "exact_match_pct", "mae", "correlation"]].to_string(index=False))


if __name__ == "__main__":
    main()
