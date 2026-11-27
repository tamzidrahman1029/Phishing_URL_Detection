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


def find_dataset_file(folder: Path, preferred_names: list[str]) -> Path:
    for name in preferred_names:
        candidate = folder / name
        if candidate.exists():
            return candidate
    files = list(folder.glob("*.csv")) + list(folder.glob("*.xlsx")) + list(folder.glob("*.xls"))
    if not files:
        raise FileNotFoundError(f"No dataset file found in: {folder}")
    return files[0]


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
) -> dict:
    """Clean duplicates/missing values, separate URL & target, split, and scale without leakage."""
    initial_rows = len(df)

    # 1. Remove exact duplicate rows
    df_clean = df.drop_duplicates().copy()
    after_dup_rows = len(df_clean)

    # 2. Drop rows where target label is missing
    df_clean = df_clean.dropna(subset=[target_col]).copy()
    y = df_clean[target_col].astype(int)

    # Keep URL column separately (not passed into ML model as raw text)
    urls = df_clean[url_col].astype(str) if url_col in df_clean.columns else pd.Series([""] * len(df_clean))

    # Select numeric feature columns only (exclude target)
    drop_cols = [c for c in [target_col, url_col] if c in df_clean.columns]
    X_raw = df_clean.drop(columns=drop_cols).select_dtypes(include=["number"]).copy()

    # Replace inf/-inf with NaN, then fill remaining feature NaNs using median
    X_raw = X_raw.replace([np.inf, -np.inf], np.nan)
    for col in X_raw.columns:
        if X_raw[col].isna().any():
            median_val = X_raw[col].median()
            X_raw[col] = X_raw[col].fillna(0.0 if pd.isna(median_val) else median_val)

    # 3. Stratified train-test split BEFORE scaling (prevents data leakage)
    X_train, X_test, y_train, y_test, url_train, url_test = train_test_split(
        X_raw,
        y,
        urls,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # 4. Fit scaler ONLY on X_train, then transform both X_train and X_test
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
    }

    payload = {
        "dataset_name": name,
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
    }
    return info, payload


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    phishbd_df = load_table(find_dataset_file(PHISHBD_DIR, ["PhishBD_2026_73_features.csv"]))
    phiusiil_df = load_table(find_dataset_file(PHIUSIIL_DIR, ["url_features_extracted1.csv"]))

    info1, payload1 = clean_and_prepare_split(
        "PhishBD_2026", phishbd_df, target_col="label", url_col="url"
    )
    info2, payload2 = clean_and_prepare_split(
        "PhiUSIIL", phiusiil_df, target_col="ClassLabel", url_col="URL"
    )

    joblib.dump(payload1, MODELS_DIR / "preprocessed_phishbd.joblib")
    joblib.dump(payload2, MODELS_DIR / "preprocessed_phiusiil.joblib")

    summary_df = pd.DataFrame([info1, info2])
    summary_path = TABLES_DIR / "step3_preprocessing_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 65)
    print("STEP 3: PREPROCESSING SUMMARY")
    print("=" * 65)
    print(summary_df.to_string(index=False))
    print(f"\nSaved preprocessed data to '{MODELS_DIR}' and summary to '{summary_path}'")


if __name__ == "__main__":
    main()