import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
PHISHBD_DIR = BASE_DIR / "datasets" / "PhishBD_2026"
PHIUSIIL_DIR = BASE_DIR / "datasets" / "PhiUSIIL"
MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"

DATASET_FILES = {
    "phishbd": {
        "name": "PhishBD_2026",
        "path": PHISHBD_DIR / "PhishBD_2026_canonical.csv",
        "url_col": "url",
        "target_col": "label",
        "key": "phishbd",
    },
    "phiusiil": {
        "name": "PhiUSIIL",
        "path": PHIUSIIL_DIR / "PhiUSIIL_canonical.csv",
        "url_col": "URL",
        "target_col": "label",
        "key": "phiusiil",
    },
}


def find_dataset_file(folder: Path, preferred_names: list[str]) -> Path:
    for name in preferred_names:
        candidate = folder / name
        if candidate.exists():
            return candidate
    files = list(folder.glob("*.csv")) + list(folder.glob("*.xlsx")) + list(folder.glob("*.xls"))
    if not files:
        raise FileNotFoundError(f"No dataset file found in: {folder}")
    return files[0]


def augmented_path(canonical: Path) -> Path:
    return canonical.with_name(canonical.stem + "_augmented.csv")


def resolve_dataset_path(cfg: dict, use_augmented: bool) -> Path:
    canonical = cfg["path"]
    if not use_augmented:
        return canonical
    augmented = augmented_path(canonical)
    if not augmented.exists():
        raise FileNotFoundError(
            f"Augmented dataset not found: {augmented}\n\n"
            "Create it first with:\n"
            "  .\\venv\\Scripts\\python.exe src\\augment_dataset.py"
        )
    return augmented


def load_table(file_path: Path) -> pd.DataFrame:
    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path, low_memory=False)
    if file_path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)
    raise ValueError(f"Unsupported file format: {file_path.suffix}")


def clean_and_prepare_split(
    name: str,
    df: pd.DataFrame,
    target_col: str,
    url_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
    selected_columns: list[str] | None = None,
) -> tuple[dict, dict]:
    initial_rows = len(df)

    df_clean = df.drop_duplicates().copy()
    after_dup_rows = len(df_clean)

    df_clean = df_clean.dropna(subset=[target_col]).copy()
    y = df_clean[target_col].astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(f"{name}: labels must be binary 0/1, found {sorted(y.unique())}")

    urls = df_clean[url_col].astype(str) if url_col in df_clean.columns else pd.Series([""] * len(df_clean))

    drop_cols = [c for c in [target_col, url_col] if c in df_clean.columns]
    X_raw = df_clean.drop(columns=drop_cols).select_dtypes(include=["number"]).copy()
    if selected_columns is not None:
        X_raw = X_raw[selected_columns].copy()

    X_raw = X_raw.replace([np.inf, -np.inf], np.nan)
    for col in X_raw.columns:
        if X_raw[col].isna().any():
            median_val = X_raw[col].median()
            X_raw[col] = X_raw[col].fillna(0.0 if pd.isna(median_val) else median_val)

    X_train, X_test, y_train, y_test, url_train, url_test = train_test_split(
        X_raw,
        y,
        urls,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    info = {
        "dataset": name,
        "initial_rows": initial_rows,
        "after_duplicates_removed": after_dup_rows,
        "final_clean_rows": len(df_clean),
        "num_features": X_raw.shape[1],
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_class_1": int((y_train == 1).sum()),
        "train_class_0": int((y_train == 0).sum()),
        "test_class_1": int((y_test == 1).sum()),
        "test_class_0": int((y_test == 0).sum()),
        "label_convention": "1=phishing, 0=legitimate",
    }

    payload = {
        "dataset_name": name,
        "dataset_key": df.attrs.get("dataset_key", name.lower()),
        "feature_names": list(X_raw.columns),
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "url_train": url_train,
        "url_test": url_test,
        "scaler": scaler,
        "label_convention": "1=phishing, 0=legitimate",
        "positive_label": 1,
        "negative_label": 0,
    }
    return info, payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--augmented",
        action="store_true",
        help=(
            "Use *_canonical_augmented.csv (created by src/augment_dataset.py) "
            "instead of the original canonical files."
        ),
    )
    args = parser.parse_args(argv)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    infos = []
    for key, cfg in DATASET_FILES.items():
        path = resolve_dataset_path(cfg, args.augmented)
        if not path.exists():
            raise FileNotFoundError(
                f"Canonical dataset not found: {path}\n"
                "Run: .\\venv\\Scripts\\python.exe src\\build_canonical_dataset.py"
            )
        print(f"Preprocessing {cfg['name']} from: {path}")
        df = load_table(path)
        df.attrs["dataset_key"] = key
        info, payload = clean_and_prepare_split(
            cfg["name"],
            df,
            target_col=cfg["target_col"],
            url_col=cfg["url_col"],
        )
        payload["dataset_key"] = key
        payload["source_file"] = str(path)
        payload["augmented"] = bool(args.augmented)
        joblib.dump(payload, MODELS_DIR / f"preprocessed_{key}.joblib")
        info["source_file"] = path.name
        info["augmented"] = bool(args.augmented)
        infos.append(info)

    summary_df = pd.DataFrame(infos)
    summary_path = TABLES_DIR / "step3_preprocessing_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 65)
    print("STEP 3: PREPROCESSING SUMMARY")
    print("=" * 65)
    print(summary_df.to_string(index=False))
    print(f"\nSaved preprocessed data to '{MODELS_DIR}' and summary to '{summary_path}'")


if __name__ == "__main__":
    main()
