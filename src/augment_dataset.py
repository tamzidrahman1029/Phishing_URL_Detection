from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from url_features import (
    PHISHBD_FEATURES,
    PHIUSIIL_FEATURES,
    extract_features_for_dataset,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DEFAULT_EXTRA_FILE = BASE_DIR / "datasets" / "extra_benign" / "benign_urls.csv"

DATASET_SPECS = {
    "phishbd": {
        "name": "PhishBD_2026",
        "canonical": BASE_DIR / "datasets" / "PhishBD_2026" / "PhishBD_2026_canonical.csv",
        "url_col": "url",
        "schema": PHISHBD_FEATURES,
    },
    "phiusiil": {
        "name": "PhiUSIIL",
        "canonical": BASE_DIR / "datasets" / "PhiUSIIL" / "PhiUSIIL_canonical.csv",
        "url_col": "URL",
        "schema": PHIUSIIL_FEATURES,
    },
}

URL_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://[^\s/?#]+\.[^\s/?#]+", re.I)


def augmented_path(canonical: Path) -> Path:
    return canonical.with_name(canonical.stem + "_augmented.csv")


def load_extra_urls(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Extra URL file not found: {path}\n\n"
            "Create it with this header and at least a few hundred real URLs:\n"
            "  url,label\n"
            "  https://www.wikipedia.org/wiki/Phishing,0\n"
            "  https://github.com/features/actions,0\n\n"
            "label is optional (default 0 = legitimate)."
        )

    frame = pd.read_csv(path, encoding="utf-8-sig")
    columns = {str(name).strip().lower(): name for name in frame.columns}
    url_col = columns.get("url")
    if url_col is None:
        raise ValueError(
            f"{path} must contain a 'url' column. Found: {list(frame.columns)}"
        )
    label_col = columns.get("label")

    extra = pd.DataFrame({"url": frame[url_col].fillna("").astype(str).str.strip()})
    if label_col is None:
        extra["label"] = 0
    else:
        extra["label"] = (
            pd.to_numeric(frame[label_col], errors="coerce").fillna(0).astype(int)
        )

    total = len(extra)
    extra = extra[extra["url"] != ""]
    bad_labels = extra[~extra["label"].isin([0, 1])]
    extra = extra[extra["label"].isin([0, 1])]
    bad_urls = extra[~extra["url"].str.match(URL_RE)]
    extra = extra[extra["url"].str.match(URL_RE)]
    extra = extra.drop_duplicates(subset="url", keep="first").reset_index(drop=True)

    print(
        f"  extra file rows={total:,} | valid={len(extra):,} | "
        f"dropped empty={total - len(extra) - len(bad_labels) - len(bad_urls):,} | "
        f"bad label={len(bad_labels):,} | bad url={len(bad_urls):,}"
    )
    if len(extra) == 0:
        raise ValueError(f"No usable URLs found in {path}")
    print(f"  label counts in extra file: {extra['label'].value_counts().to_dict()}")
    return extra


def build_augmented(dataset_key: str, extra: pd.DataFrame, verbose: bool = True) -> Path:
    cfg = DATASET_SPECS[dataset_key]
    canonical_path: Path = cfg["canonical"]
    url_col: str = cfg["url_col"]
    schema: list[str] = cfg["schema"]

    if not canonical_path.exists():
        raise FileNotFoundError(
            f"Canonical dataset not found: {canonical_path}\n"
            "Run: .\\venv\\Scripts\\python.exe src\\build_canonical_dataset.py"
        )

    print(f"\n[{cfg['name']}] reading {canonical_path.name}")
    canonical = pd.read_csv(canonical_path, low_memory=False)
    existing = set(canonical[url_col].fillna("").astype(str).str.strip().str.lower())

    new_rows = extra[
        ~extra["url"].astype(str).str.strip().str.lower().isin(existing)
    ].reset_index(drop=True)
    already = len(extra) - len(new_rows)
    print(
        f"  canonical rows={len(canonical):,} | new extra rows={len(new_rows):,} | "
        f"duplicates skipped={already:,}"
    )

    records: list[dict] = []
    failed: list[tuple[str, str]] = []
    for index, (url, label) in enumerate(
        zip(new_rows["url"], new_rows["label"]), start=1
    ):
        try:
            features = extract_features_for_dataset(dataset_key, url)
        except Exception as exc:
            failed.append((url, f"{type(exc).__name__}: {exc}"))
            continue
        row = {url_col: url, "label": int(label)}
        row.update({name: features[name] for name in schema})
        records.append(row)
        if verbose and index % 500 == 0:
            print(f"    extracted {index:,}/{len(new_rows):,}")

    if failed:
        print(f"  skipped {len(failed)} rows that the extractor could not read")
        for url, reason in failed[:5]:
            print(f"    - {url}: {reason}")

    if not records:
        raise ValueError(
            f"No new rows were added for {cfg['name']}: every extra URL already "
            "exists in the canonical file or could not be parsed."
        )

    added = pd.DataFrame(records, columns=[url_col, "label", *schema])
    combined = pd.concat([canonical[[url_col, "label", *schema]], added], ignore_index=True)

    out_path = augmented_path(canonical_path)
    combined.to_csv(out_path, index=False)

    added_legit = int((added["label"] == 0).sum())
    added_phish = int((added["label"] == 1).sum())
    print(
        f"  wrote {out_path} "
        f"({len(combined):,} rows = {len(canonical):,} original + "
        f"{len(added):,} new; {added_legit:,} legitimate, {added_phish:,} phishing)"
    )
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_EXTRA_FILE,
        help=f"Extra URL CSV (default: {DEFAULT_EXTRA_FILE})",
    )
    parser.add_argument(
        "--dataset",
        choices=["both", *DATASET_SPECS],
        default="both",
        help="Which canonical dataset(s) to augment (default: both).",
    )
    args = parser.parse_args()

    print("=" * 78)
    print("DATASET AUGMENTATION - extra legitimate URLs")
    print("=" * 78)
    print(f"Extra file : {args.file}")
    print(f"Datasets   : {args.dataset}")

    extra = load_extra_urls(args.file)
    keys = list(DATASET_SPECS) if args.dataset == "both" else [args.dataset]

    outputs = {}
    for key in keys:
        outputs[key] = str(build_augmented(key, extra))

    manifest_path = MODELS_DIR / "augmentation_manifest.joblib"
    joblib.dump(
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "extra_file": str(args.file),
            "extra_rows_used": int(len(extra)),
            "outputs": outputs,
            "label_convention": "1=phishing, 0=legitimate",
            "note": (
                "Augmented files are separate from the originals. Train on them "
                "with: python src/preprocessing.py --augmented"
            ),
        },
        manifest_path,
    )

    print("\n" + "=" * 78)
    print("AUGMENTATION COMPLETE")
    print("=" * 78)
    print(f"Manifest: {manifest_path}")
    print("\nRetrain on the augmented data:")
    print("  .\\venv\\Scripts\\python.exe src\\preprocessing.py --augmented")
    print("  .\\venv\\Scripts\\python.exe src\\model_training.py")
    print("  .\\venv\\Scripts\\python.exe src\\model_evaluation.py")
    print("  .\\venv\\Scripts\\python.exe src\\validate_system.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
