from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
PHISHBD_DIR = BASE_DIR / "datasets" / "PhishBD_2026"
PHIUSIIL_DIR = BASE_DIR / "datasets" / "PhiUSIIL"
TABLES_DIR = BASE_DIR / "results" / "tables"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"


def find_dataset_file(folder: Path, preferred_names: list[str]) -> Path:
    """Find CSV or Excel file inside the given dataset folder."""
    for name in preferred_names:
        candidate = folder / name
        if candidate.exists():
            return candidate

    files = list(folder.glob("*.csv")) + list(folder.glob("*.xlsx")) + list(folder.glob("*.xls"))
    if not files:
        raise FileNotFoundError(f"No dataset file found in: {folder}")
    return files[0]


def load_table(file_path: Path) -> pd.DataFrame:
    """Load CSV or Excel dataset."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path, low_memory=False)
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)
    raise ValueError(f"Unsupported file format: {suffix}")


def inspect_dataset(name: str, df: pd.DataFrame, target_col: str) -> dict:
    """Print dataset details and save summary table."""
    print("\n" + "=" * 65)
    print(f"DATASET SUMMARY: {name}")
    print("=" * 65)
    print(f"Shape (rows, columns): {df.shape}")

    print("\nFirst 5 rows (selected columns):")
    preview_cols = df.columns[: min(6, len(df.columns))]
    print(df[preview_cols].head(5))

    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=["number"]).columns.tolist()
    print(f"\nNumerical columns ({len(num_cols)}): {num_cols[:8]}{' ...' if len(num_cols) > 8 else ''}")
    print(f"Categorical/Object columns ({len(cat_cols)}): {cat_cols}")

    missing_total = int(df.isna().sum().sum())
    dup_total = int(df.duplicated().sum())
    print(f"\nTotal missing values: {missing_total}")
    print(f"Total duplicate rows: {dup_total}")

    label_counts = {}
    if target_col in df.columns:
        print(f"\nTarget column ('{target_col}') distribution:")
        vc = df[target_col].value_counts(dropna=False)
        print(vc)
        label_counts = vc.to_dict()
    else:
        print(f"\nWarning: Target column '{target_col}' not found. Available columns: {list(df.columns)}")

    summary_row = {
        "dataset": name,
        "rows": df.shape[0],
        "columns": df.shape[1],
        "numerical_cols": len(num_cols),
        "categorical_cols": len(cat_cols),
        "missing_values": missing_total,
        "duplicate_rows": dup_total,
        "label_distribution": str(label_counts),
    }
    return summary_row


def save_class_distribution_plot(phishbd_df: pd.DataFrame, phiusiil_df: pd.DataFrame) -> None:
    """Save a simple side-by-side bar chart of target labels."""
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    if "label" in phishbd_df.columns:
        s1 = phishbd_df["label"].fillna("Missing").astype(str).value_counts()
        sns.barplot(x=s1.index, y=s1.values, ax=axes[0])
        axes[0].set_title("PhishBD_2026 Label Counts")
        axes[0].set_xlabel("label")
        axes[0].set_ylabel("Count")

    if "ClassLabel" in phiusiil_df.columns:
        s2 = phiusiil_df["ClassLabel"].fillna("Missing").astype(str).value_counts()
        sns.barplot(x=s2.index, y=s2.values, ax=axes[1])
        axes[1].set_title("PhiUSIIL ClassLabel Counts")
        axes[1].set_xlabel("ClassLabel")
        axes[1].set_ylabel("Count")

    plt.tight_layout()
    out_path = GRAPHS_DIR / "step2_class_distribution.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nSaved class distribution graph to: {out_path}")


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    phishbd_file = find_dataset_file(PHISHBD_DIR, ["PhishBD_2026_73_features.csv"])
    phiusiil_file = find_dataset_file(PHIUSIIL_DIR, ["url_features_extracted1.csv"])

    print(f"Loading PhishBD_2026 from: {phishbd_file}")
    phishbd_df = load_table(phishbd_file)

    print(f"Loading PhiUSIIL from: {phiusiil_file}")
    phiusiil_df = load_table(phiusiil_file)

    row1 = inspect_dataset("PhishBD_2026", phishbd_df, "label")
    row2 = inspect_dataset("PhiUSIIL", phiusiil_df, "ClassLabel")

    summary_df = pd.DataFrame([row1, row2])
    summary_path = TABLES_DIR / "step2_dataset_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved dataset summary table to: {summary_path}")

    save_class_distribution_plot(phishbd_df, phiusiil_df)


if __name__ == "__main__":
    main()