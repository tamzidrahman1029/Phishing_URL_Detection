from pathlib import Path
import re
from urllib.parse import parse_qs, urlparse
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
PHISHBD_DIR = BASE_DIR / "datasets" / "PhishBD_2026"
PHIUSIIL_DIR = BASE_DIR / "datasets" / "PhiUSIIL"
MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"
GRAPHS_DIR = BASE_DIR / "results" / "graphs"

SUSPICIOUS_KEYWORDS = {
    "login", "verify", "update", "secure", "account", "banking",
    "confirm", "signin", "free", "bonus", "urgent", "suspended",
    "bkash", "nagad", "rocket", "dbbl", "brac", "gov", "bd"
}

COMMON_FEATURES = [
    "url_length",
    "domain_length",
    "dot_count",
    "hyphen_count",
    "special_char_count",
    "is_https",
    "has_ip",
    "subdomain_count",
    "path_length",
    "query_param_count",
    "tld_length",
    "digit_count",
    "has_suspicious_words",
]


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


def extract_lexical_from_url(raw_url: str) -> dict:
    """Extract basic lexical features directly from raw URL string if needed."""
    url = str(raw_url or "").strip()
    url_lower = url.lower()

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        parsed = urlparse("http://" + url)
    else:
        parsed = urlparse(url)

    host = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""

    parts = [p for p in host.split(".") if p]
    if len(parts) >= 2:
        tld = parts[-1]
        domain = parts[-2]
        subdomains = parts[:-2]
    elif len(parts) == 1:
        tld = ""
        domain = parts[0]
        subdomains = []
    else:
        tld = ""
        domain = ""
        subdomains = []

    ip_pattern = r"^(?:\d{1,3}\.){3}\d{1,3}$"
    has_ip = 1 if re.match(ip_pattern, host) else 0
    is_https = 1 if parsed.scheme.lower() == "https" else 0
    special_chars = sum(1 for ch in url if not ch.isalnum())
    has_susp = 1 if any(kw in url_lower for kw in SUSPICIOUS_KEYWORDS) else 0
    query_params = len(parse_qs(query, keep_blank_values=True))

    return {
        "url_length": len(url),
        "domain_length": len(domain),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "special_char_count": special_chars,
        "is_https": is_https,
        "has_ip": has_ip,
        "subdomain_count": len(subdomains),
        "path_length": len(path),
        "query_param_count": query_params,
        "tld_length": len(tld),
        "digit_count": sum(1 for ch in url if ch.isdigit()),
        "has_suspicious_words": has_susp,
    }


def build_common_feature_df(df: pd.DataFrame, url_col: str, target_col: str, col_map: dict) -> pd.DataFrame:
    """Create a DataFrame with COMMON_FEATURES + target label, extracting from URL when missing."""
    df_clean = df.drop_duplicates().dropna(subset=[target_col]).copy()
    extracted_rows = [extract_lexical_from_url(u) for u in df_clean[url_col]] if url_col in df_clean.columns else [{} for _ in range(len(df_clean))]
    extracted_df = pd.DataFrame(extracted_rows, index=df_clean.index)

    out = pd.DataFrame(index=df_clean.index)
    for feat in COMMON_FEATURES:
        src_col = col_map.get(feat)
        if src_col and src_col in df_clean.columns:
            out[feat] = pd.to_numeric(df_clean[src_col], errors="coerce")
        else:
            out[feat] = pd.to_numeric(extracted_df[feat], errors="coerce")

        median_val = out[feat].median()
        out[feat] = out[feat].replace([np.inf, -np.inf], np.nan).fillna(0.0 if pd.isna(median_val) else median_val)

    out["label"] = df_clean[target_col].astype(int)
    return out


def save_feature_comparison_plot(pbd_common: pd.DataFrame, phiu_common: pd.DataFrame) -> None:
    """Save mean comparison plot of key common features across both datasets."""
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    key_cols = ["url_length", "domain_length", "dot_count", "hyphen_count", "path_length", "digit_count"]

    m1 = pbd_common[key_cols].mean().rename("PhishBD_2026")
    m2 = phiu_common[key_cols].mean().rename("PhiUSIIL")
    comp = pd.concat([m1, m2], axis=1).reset_index().melt(id_vars="index", var_name="Dataset", value_name="Mean_Value")
    comp.rename(columns={"index": "Feature"}, inplace=True)

    plt.figure(figsize=(10, 5))
    sns.barplot(data=comp, x="Feature", y="Mean_Value", hue="Dataset")
    plt.title("Mean of Key Common URL Features Across Datasets")
    plt.xticks(rotation=20)
    plt.tight_layout()
    out_path = GRAPHS_DIR / "step4_common_features_mean.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved common feature comparison graph to: {out_path}")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    pbd_raw = load_table(find_dataset_file(PHISHBD_DIR, ["PhishBD_2026_73_features.csv"]))
    phiu_raw = load_table(find_dataset_file(PHIUSIIL_DIR, ["url_features_extracted1.csv"]))

    pbd_map = {
        "url_length": "url_length",
        "domain_length": "domain_length",
        "dot_count": "dot_count",
        "hyphen_count": "hyphen_count",
        "special_char_count": "special_char_count",
        "is_https": "is_https",
        "has_ip": "has_ip",
        "subdomain_count": "subdomain_count",
        "path_length": "path_length",
        "query_param_count": "query_param_count",
        "tld_length": "tld_length",
        "digit_count": "digit_count",
        "has_suspicious_words": "has_suspicious_words",
    }

    phiu_map = {
        "url_length": "url_length",
        "domain_length": "domain_name_length",
        "dot_count": "dot_count",
        "hyphen_count": None,          # Extracted from URL
        "special_char_count": None,  # Extracted from URL
        "is_https": "https_flag",
        "has_ip": "has_ip_address",
        "subdomain_count": "subdomain_count",
        "path_length": "path_length",
        "query_param_count": "query_param_count",
        "tld_length": "tld_length",
        "digit_count": "number_of_digits",
        "has_suspicious_words": None, # Extracted from URL
    }

    pbd_common = build_common_feature_df(pbd_raw, "url", "label", pbd_map)
    phiu_common = build_common_feature_df(phiu_raw, "URL", "ClassLabel", phiu_map)

    joblib.dump(
        {"features": COMMON_FEATURES, "phishbd_df": pbd_common, "phiusiil_df": phiu_common},
        MODELS_DIR / "common_url_features.joblib",
    )

    mapping_rows = []
    for feat in COMMON_FEATURES:
        p_src = pbd_map[feat] if pbd_map[feat] else "Extracted from URL"
        u_src = phiu_map[feat] if phiu_map[feat] else "Extracted from URL"
        mapping_rows.append({
            "common_feature": feat,
            "PhishBD_2026_source": p_src,
            "PhiUSIIL_source": u_src,
            "PhishBD_mean": round(float(pbd_common[feat].mean()), 4),
            "PhiUSIIL_mean": round(float(phiu_common[feat].mean()), 4),
        })

    map_df = pd.DataFrame(mapping_rows)
    map_path = TABLES_DIR / "step4_common_feature_mapping.csv"
    map_df.to_csv(map_path, index=False)

    print("\n" + "=" * 75)
    print("STEP 4: COMMON URL FEATURES MAPPING & SUMMARY")
    print("=" * 75)
    print(map_df.to_string(index=False))
    print(f"\nSaved common feature mapping table to: {map_path}")
    print(f"Saved common feature dataset bundle to: {MODELS_DIR / 'common_url_features.joblib'}")

    save_feature_comparison_plot(pbd_common, phiu_common)


if __name__ == "__main__":
    main()