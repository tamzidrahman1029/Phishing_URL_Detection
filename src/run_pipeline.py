from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
VENV_PYTHON = BASE_DIR / "venv" / "Scripts" / "python.exe"


def python_executable() -> str:
    if VENV_PYTHON.exists():
        return str(VENV_PYTHON)
    return sys.executable


def run_step(label: str, script_name: str, extra_args: list[str] | None = None) -> None:
    script = SRC_DIR / script_name
    if not script.exists():
        raise FileNotFoundError(f"Pipeline step is missing: {script}")
    print("\n" + "=" * 78)
    print(f"[{label}] {script_name}" + (f" {' '.join(extra_args)}" if extra_args else ""))
    print("=" * 78, flush=True)
    started = time.perf_counter()
    subprocess.run(
        [python_executable(), str(script), *(extra_args or [])],
        cwd=str(BASE_DIR),
        check=True,
    )
    elapsed = time.perf_counter() - started
    print(f"[{label}] finished in {elapsed:,.1f} seconds", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Reuse datasets/*_canonical.csv instead of recomputing features.",
    )
    parser.add_argument(
        "--skip-heavy",
        action="store_true",
        help="Skip SHAP and cross-dataset experiments.",
    )
    parser.add_argument(
        "--run-ga",
        action="store_true",
        help="Rerun the Genetic Algorithm instead of reusing the saved selection.",
    )
    parser.add_argument(
        "--augmented",
        action="store_true",
        help=(
            "Merge datasets/extra_benign/benign_urls.csv into the datasets and "
            "train on the augmented copies. The original canonical files are "
            "not modified."
        ),
    )
    args = parser.parse_args()

    ga_file = BASE_DIR / "models" / "ga_selected_features.joblib"
    if not ga_file.exists() and not args.run_ga:
        print(
            "ERROR: models/ga_selected_features.joblib is missing.\n"
            "Run again with --run-ga to generate it.",
            file=sys.stderr,
        )
        return 2

    print("=" * 78)
    print("PHISHING URL DETECTION - FULL REPRODUCTION PIPELINE")
    print("=" * 78)
    print(f"Project : {BASE_DIR}")
    print(f"Python  : {python_executable()}")
    print(f"GA mode : {'rerun' if args.run_ga else 'reuse saved selection'}")
    print(f"Data    : {'augmented (extra URLs merged)' if args.augmented else 'original canonical files'}")

    steps: list[tuple[str, list[str]]] = []
    if not args.skip_build:
        steps.append(("build_canonical_dataset.py", []))
    steps.append(("data_loading.py", []))
    if args.augmented:
        steps.append(("augment_dataset.py", []))
    steps.append((
        "preprocessing.py",
        ["--augmented"] if args.augmented else [],
    ))
    if args.run_ga:
        steps.append(("feature_selection.py", []))
    steps.extend([
        ("model_training.py", []),
        ("model_evaluation.py", []),
        ("confusion_matrix_analysis.py", []),
        ("risk_assessment.py", []),
    ])
    if not args.skip_heavy:
        steps.append(("shap_explanation.py", []))
        steps.append(("cross_dataset_testing.py", []))
    steps.append(("validate_system.py", []))

    for index, (script, extra_args) in enumerate(steps, 1):
        run_step(f"{index}/{len(steps)}", script, extra_args)

    print("\n" + "=" * 78)
    print("PIPELINE COMPLETE")
    print("=" * 78)
    print("Start the desktop app with:")
    print("  .\\venv\\Scripts\\python.exe src\\desktop_app.py")
    print("Validation report:")
    print("  results\\tables\\validation_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
