# Phishing URL Detection — Audit, Root Cause, and Fix Report

**Project:** `D:\Phishing_URL_Detection`
**Date:** 14 December 2026
**Scope:** keep the research datasets, Genetic Algorithm selection, and the four model algorithms; fix the broken feature/label pipeline that made legitimate URLs look like phishing.

---

## 1. Short version (what was wrong and what to run)

The desktop app was **not** feeding the trained models the same numbers that the
models were trained on. There were three independent bugs:

1. **The app used a different feature extractor than the CSV files.**
   Features with the same name (for example `domain_length`, `subdomain_count`,
   `entropy_url`) were calculated differently in different places.
2. **The PhishBD CSV itself was internally inconsistent.**
   `cv_ratio_url` was computed with **two different formulas** in different row
   groups, so no single extractor could ever match the stored column.
3. **PhiUSIIL labels were inverted.**
   The original `ClassLabel` uses `1 = legitimate, 0 = phishing`, while the app
   assumed `1 = phishing`.

In addition, the app counted the presentation prefix **`www.`** as a real
subdomain and as an extra dot. In PhishBD, almost all legitimate training URLs
are bare domains, so every normal `https://www.google.com` style URL looked
"one subdomain deep" and was pushed toward phishing.

The fix is a **data-consistency rebuild**, not a change of research method:

- original URLs and labels are preserved;
- every feature is recomputed by one canonical extractor (`src/url_features.py`);
- labels are harmonised to `1 = phishing, 0 = legitimate`;
- the same GA-selected feature lists, the same four models, the same
  hyperparameters and the same random seed are reused;
- the old models and result tables are kept under
  `models/legacy_original/` and `results/legacy_original/` for audit.

**Run the app:**

```powershell
cd D:\Phishing_URL_Detection
.\venv\Scripts\python.exe src\desktop_app.py
```

**Run every check:**

```powershell
.\venv\Scripts\python.exe src\validate_system.py
```

**Rebuild everything from the original CSVs (optional, slower):**

```powershell
.\venv\Scripts\python.exe src\run_pipeline.py
```

---

## 2. Root cause in detail

### 2.1 Two incompatible feature extractors

The repository shipped two implementations of the same feature names:

- `src/feature_extraction.py` (used by the old desktop app), and
- the script that generated the training CSV (not present in the repository).

For example, the old app built the host differently, counted subdomains
differently, and used a different `www` policy. A model trained on one
definition cannot be trusted when it receives the other definition.

The old app is preserved at `src/legacy_original/desktop_app.py` and
`src/legacy_original/feature_extraction.py` so the audit is reproducible.

### 2.2 PhishBD `cv_ratio_*` was computed with two formulas

For the same PhishBD file:

| Formula | Rows | Dominant label |
|---|---:|---|
| `consonants / vowels` | 30,795 | legitimate |
| `consonants / (consonants + vowels)` | 101,822 | phishing |
| neither (rounding / unusual rows) | 248 | — |

No single prediction-time formula can reproduce both groups. This is **not** a
modelling problem; it is a data-generation problem. The evidence is saved in
`results/tables/feature_parity_report.csv`.

The canonical extractor now uses **one** documented definition for every row:
`c / v` when vowels exist, `1.0` when there are consonants but no vowels, and
`0.0` when there are no letters.

### 2.3 PhiUSIIL labels were inverted

Original file:

- `ClassLabel = 1` → legitimate
- `ClassLabel = 0` → phishing

The old app treated `1` as phishing, so legitimate URLs received a high
"phishing probability" (and vice versa).

`src/build_canonical_dataset.py` now writes `label = 1 - ClassLabel` and records
the inversion in `models/canonical_feature_metadata.joblib`. Every model bundle
also records `label_convention = "1=phishing, 0=legitimate"`.

### 2.4 PhiUSIIL needs its own parser

PhiUSIIL was generated with a simpler parser than PhishBD:

```python
netloc = urlparse(url).netloc
labels = netloc.split(".")
tld_length = len(labels[-1])
domain_name_length = len(labels[-2]) if len(labels) >= 2 else 0
subdomain_count = len(labels) - 2          # can be -1 for scheme-less URLs
query_param_count = len(query.split("&")) if query else 1
```

The canonical PHP/USIIL extractor reproduces all 16 stored features exactly
(one malformed row excepted). See the parity report.

### 2.5 The `www` artefact

PhishBD legitimate rows are almost all bare domains:

- 39,341 of 39,350 legitimate rows do **not** start with `www.`
- 17,849 phishing rows **do** start with `www.`

Counting `www` as a subdomain (and its dot as a real dot) made normal websites
look like phishing. The canonical definition now treats `www.` as a
**presentation prefix**:

- `subdomain_count` ignores a leading `www`;
- `dot_count` ignores the `www` dot.

This is applied to every URL equally, during training and prediction.

### 2.6 Probability column assumption

The old app read `predict_proba(...)[:, 1]` and assumed column 1 was always
phishing. The new predictor resolves the positive class from `model.classes_`.
If `1` is not in `classes_`, it raises a clear error instead of silently
returning the wrong probability.

---

## 3. What changed

| File | Purpose |
|---|---|
| `src/url_features.py` | **Single source of truth** for 73 PhishBD features, 16 PhiUSIIL features, and 13 common cross-dataset features. |
| `src/build_canonical_dataset.py` | Rebuilds both datasets from their original URLs/labels, harmonises labels, writes the parity report and the 13-feature bundle. |
| `src/preprocessing.py` | Loads canonical data, stratified 80/20 split, scaler fitted on the training split only. |
| `src/model_training.py` | Trains the same 4 models, records `feature_order`, `classes`, `positive_label`, and schema version. |
| `src/predictor.py` | Shared prediction service: URL validation, feature schema checks, scaler, GA feature order, probability, 0–100 risk score, tier, top signals. |
| `src/desktop_app.py` | Rewritten GUI. Defaults to PhiUSIIL (best real-world behaviour), supports dataset/model selection, URL entry, safe/phishing samples, verdict, probability, risk score, risk tier, and friendly error dialogs. |
| `src/validate_system.py` | 15 end-to-end checks, including a held-out URL spot check through the same code path as the GUI. |
| `src/run_pipeline.py` | One command to rebuild, preprocess, train, evaluate, explain, and validate. GA selection is reused by default. |
| `src/feature_extraction.py` | Backwards-compatible wrapper; all definitions moved to `url_features.py`. |
| `src/model_evaluation.py` | Correct label/probability semantics + threshold trade-off table. |
| `src/cross_dataset_testing.py` | Resolves `P(phishing)` from `classes_`; uses the 13 common features only. |
| `src/shap_explanation.py` | Handles both old and new SHAP return shapes, keeping class 1 = phishing. |
| `src/risk_assessment.py` | 0–100 risk score and tier analysis (unchanged mapping, now on corrected predictions). |
| `src/data_loading.py` | Inspects the canonical files and records the PhiUSIIL label inversion. |

Generated / updated artefacts:

- `datasets/PhishBD_2026/PhishBD_2026_canonical.csv` — 131,167 × 75
- `datasets/PhiUSIIL/PhiUSIIL_canonical.csv` — 101,218 × 18
- `models/ga_selected_features.joblib` — original GA lists preserved
  (35 PhishBD features, 8 PhiUSIIL features)
- `models/phishbd_*.joblib`, `models/phiusiil_*.joblib` — 8 corrected models
- `models/canonical_feature_metadata.joblib` — label and schema metadata
- `models/common_url_features.joblib` — 13-feature cross-dataset bundle
- `results/tables/feature_parity_report.csv` — proof of the legacy differences
- `results/tables/step7_threshold_analysis.csv` — FPR/recall trade-off
- `results/tables/validation_report.txt` — latest 15/15 check result

The 13-feature `COMMON_FEATURES` workflow remains **separate** from the
73-feature and 16-feature schemas, exactly as before.

---

## 4. How a prediction is produced now

1. The URL is validated. Empty strings, spaces, missing hosts, and invalid
   hostnames raise a friendly `PredictionError`.
2. The dataset schema (`phishbd` or `phiusiil`) chooses the extractor.
3. The exact feature order used during training is rebuilt.
4. The model's own scaler is applied.
5. Only the GA-selected features are passed to the model, in the saved order.
6. `P(phishing)` is read from `model.classes_.index(1)`.
7. Verdict = `model.predict(...)` at the standard 0.5 threshold.
8. Risk score = `round(P(phishing) * 100, 2)`.
9. Risk tier:

| Score | Tier |
|---|---|
| 0 – 24.99 | Low |
| 25 – 54.99 | Medium |
| 55 – 79.99 | High |
| 80 – 100 | Critical |

Nothing forces a URL to be "safe". The probability is the model's actual
output.

---

## 5. Verified results

### 5.1 Held-out test set (80/20 stratified split, seed 42)

**PhishBD_2026**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9452 | 0.9453 | 0.9783 | 0.9615 | 0.9861 | 0.1320 |
| Random Forest | 0.9506 | 0.9527 | 0.9779 | 0.9651 | 0.9896 | 0.1133 |
| SVM | 0.9443 | 0.9440 | 0.9784 | 0.9609 | 0.9854 | 0.1353 |
| **XGBoost** | **0.9514** | **0.9525** | **0.9795** | **0.9658** | **0.9898** | **0.1141** |

**PhiUSIIL**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9966 | 0.9991 | 0.9955 | 0.9973 | 0.9999 | 0.0016 |
| Random Forest | 0.9992 | 0.9987 | 1.0000 | 0.9994 | 0.9999 | 0.0021 |
| SVM | 0.9965 | 0.9990 | 0.9954 | 0.9972 | 0.9999 | 0.0017 |
| **XGBoost** | **0.9992** | **0.9987** | **1.0000** | **0.9994** | **1.0000** | **0.0021** |

### 5.2 After-fix predictions (XGBoost)

| URL | PhiUSIIL | PhishBD_2026 |
|---|---|---|
| `https://www.google.com` | LEGITIMATE, p=0.00 | LEGITIMATE, p=0.01 |
| `https://www.microsoft.com` | LEGITIMATE, p=0.00 | LEGITIMATE, p=0.12 |
| `https://www.wikipedia.org` | LEGITIMATE, p=0.00 | LEGITIMATE, p=0.03 |
| `https://www.amazon.com` | LEGITIMATE, p=0.00 | LEGITIMATE, p=0.02 |
| `https://www.paypal.com` | LEGITIMATE, p=0.00 | LEGITIMATE, p=0.05 |
| `https://www.bracbank.com` | LEGITIMATE, p=0.00 | LEGITIMATE, p=0.13 |
| `https://github.com` | LEGITIMATE, p=0.00 | LEGITIMATE, p=0.00 |
| `http://nagad-bonus-free-claim.top/login/verify.php` | PHISHING, p=1.00 | PHISHING, p=1.00 |
| `http://secure-paypal-login.xyz/account/verify` | PHISHING, p=1.00 | PHISHING, p=1.00 |
| `http://google.com.secure-login.tk/verify` | PHISHING, p=1.00 | PHISHING, p=1.00 |
| `http://192.168.1.1/login` | PHISHING, p=1.00 | PHISHING, p=1.00 |

### 5.3 Threshold trade-off (PhishBD XGBoost)

The app keeps the standard 0.5 threshold. If you prefer fewer false alarms at
the cost of missing some phishing URLs:

| Threshold | Accuracy | Recall | FPR |
|---:|---:|---:|---:|
| 0.50 | 0.9514 | 0.9795 | 0.1141 |
| 0.60 | 0.9506 | 0.9654 | 0.0840 |
| 0.70 | 0.9450 | 0.9476 | 0.0610 |
| 0.80 | 0.9327 | 0.9197 | 0.0370 |
| 0.90 | 0.9009 | 0.8662 | 0.0180 |

This table is saved at `results/tables/step7_threshold_analysis.csv`.

### 5.4 Validation

`src/validate_system.py` currently passes **15/15 checks**:

- required files and 8 compatible model bundles;
- exact 73 / 16 / 13 feature schemas;
- canonical CSV columns;
- label metadata (`1 = phishing`);
- feature extraction, names, finiteness;
- PhiUSIIL parity and the documented PhishBD inconsistency;
- held-out metrics;
- 13-feature cross-dataset bundle;
- known safe and known phishing URLs;
- **held-out URL spot check through the exact GUI prediction path**;
- probability / risk / tier / verdict consistency;
- friendly invalid-URL handling;
- GUI import.

Report: `results/tables/validation_report.txt`.

---

## 6. Honest limitations (important for the paper and the demo)

1. **PhishBD benign coverage is narrow.**
   Its legitimate class contains 39,341 bare domains out of 39,350 rows. It has
   almost no legitimate URLs with long paths. Consequently, the PhishBD model
   can still over-flag real pages such as:

   - `https://www.paypal.com/login` → PHISHING (PhishBD), LEGITIMATE (PhiUSIIL)
   - `https://www.google.com/search?q=phishing` → PHISHING (PhishBD),
     LEGITIMATE (PhiUSIIL)

   This is a **dataset coverage limitation**, not a code bug, and the GUI warns
   about it. The GUI therefore defaults to **PhiUSIIL** for everyday URLs.

2. **PhiUSIIL is not perfect either.**
   A deep help-centre path such as
   `https://www.amazon.com/gp/help/customer/display.html` is still scored as
   phishing because `path_length` and `token_count` are strong learned signals
   and the benign class has few comparable deep paths. Always treat a single
   model score as evidence, not proof.

3. **Cross-dataset generalisation is asymmetric.**
   With only 13 common lexical features:

   - training on PhishBD and testing on PhiUSIIL is hard for tree models
     (XGBoost accuracy ≈ 0.83, recall ≈ 1.00, i.e. many legitimate PhiUSIIL
     URLs are flagged);
   - training on PhiUSIIL and testing on PhishBD is better
     (XGBoost accuracy ≈ 0.89).

   This is expected domain shift and is reported honestly in
   `results/tables/step8_cross_dataset_evaluation.csv`.

4. **A few PhishBD feature definitions remain best-effort.**
   The original generator script is not in the repository. Definitions for
   features such as `digit_substitution_score`, `bd_gov_keyword`,
   `tld_count_in_url`, and some brand lists are explicit and documented in
   `src/url_features.py`, but they cannot be proven identical to the missing
   script. The parity report records every divergence. The model is trained and
   evaluated on the **same canonical definitions**, so its inputs are
   internally consistent.

5. **The GA lists were preserved, not re-optimised.**
   The 35 PhishBD and 8 PhiUSIIL features in `models/ga_selected_features.joblib`
   are the original GA output. They were selected on the legacy feature matrix,
   so they are not guaranteed to be the best possible subset for the corrected
   data. Re-running the GA would change the study's feature selection, which the
   task explicitly asked to preserve. Use `src/run_pipeline.py --run-ga` only if
   you deliberately want to repeat the selection experiment.

---

## 7. Exact reproduction commands

```powershell
cd D:\Phishing_URL_Detection

# 0. (optional) check your environment
.\venv\Scripts\python.exe -c "import numpy, pandas, sklearn, xgboost, shap; print('ok')"

# 1. Rebuild canonical datasets + parity report
.\venv\Scripts\python.exe src\build_canonical_dataset.py

# 2. Recreate the 80/20 splits and the scaler
.\venv\Scripts\python.exe src\preprocessing.py

# 3. Retrain the same four models on the preserved GA features
.\venv\Scripts\python.exe src\model_training.py

# 4. Evaluation, confusion matrices, SHAP, risk, cross-dataset
.\venv\Scripts\python.exe src\model_evaluation.py
.\venv\Scripts\python.exe src\confusion_matrix_analysis.py
.\venv\Scripts\python.exe src\shap_explanation.py
.\venv\Scripts\python.exe src\risk_assessment.py
.\venv\Scripts\python.exe src\cross_dataset_testing.py

# 5. 15-check validation
.\venv\Scripts\python.exe src\validate_system.py

# 6. Desktop app
.\venv\Scripts\python.exe src\desktop_app.py
```

Or run the whole sequence in one command:

```powershell
.\venv\Scripts\python.exe src\run_pipeline.py
```

Useful flags:

```powershell
# reuse the canonical CSVs, skip the expensive feature rebuild
.\venv\Scripts\python.exe src\run_pipeline.py --skip-build

# skip SHAP and cross-dataset experiments
.\venv\Scripts\python.exe src\run_pipeline.py --skip-heavy

# deliberately rerun the Genetic Algorithm
.\venv\Scripts\python.exe src\run_pipeline.py --run-ga
```

---

## 8. Where to look in the GUI

1. Choose **Dataset** (`PhiUSIIL` is the default and recommended for real web
   URLs; `PhishBD_2026` is the Bangladesh research dataset).
2. Choose **Model** (`XGBoost`, `Random Forest`, `Logistic Regression`, `SVM`).
3. Paste a URL or load one of the safe / phishing samples.
4. Click **Check URL**.
5. Read:
   - **Verdict** (`LEGITIMATE` / `PHISHING`),
   - **Phishing probability** (model output),
   - **Risk score (0–100)**,
   - **Risk tier** (`Low` / `Medium` / `High` / `Critical`),
   - strongest model signals,
   - dataset-specific warning when applicable.

The app never visits the URL, so it is safe to test suspicious links.

---

## 9. Audit trail

- Legacy model bundles: `models/legacy_original/`
- Legacy result tables and graphs: `results/legacy_original/`
- Legacy app/extractor source: `src/legacy_original/`
- Feature divergence evidence: `results/tables/feature_parity_report.csv`
- Latest validation: `results/tables/validation_report.txt`

No original URL or label was changed. No row was added, removed, or
re-labelled by hand. The only dataset-level change is the documented PhiUSIIL
label inversion (to make `1 = phishing`) and the recomputation of features from
the original URLs.
