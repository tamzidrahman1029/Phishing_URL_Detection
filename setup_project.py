from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

for folder in [
    "datasets/PhishBD_2026",
    "datasets/PhiUSIIL",
    "src",
    "models",
    "results/graphs",
    "results/tables",
    "reports",
]:
    (BASE_DIR / folder).mkdir(parents=True, exist_ok=True)

for py_file in [
    "src/data_loading.py",
    "src/preprocessing.py",
    "src/feature_extraction.py",
    "src/feature_selection.py",
    "src/model_training.py",
    "src/model_evaluation.py",
    "src/cross_dataset_testing.py",
    "src/shap_explanation.py",
    "src/risk_assessment.py",
    "src/desktop_app.py",
]:
    p = BASE_DIR / py_file
    if not p.exists():
        p.write_text("", encoding="utf-8")

print("Done!")
