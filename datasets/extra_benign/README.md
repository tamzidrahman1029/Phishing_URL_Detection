# Extra benign URLs (optional data augmentation)

This folder is **not** part of the original research datasets. It is an optional
extension you can use to reduce false positives on real-world legitimate URLs.

## Files

| File | Meaning |
|---|---|
| `benign_urls.csv` | Extra URLs to merge into the canonical datasets. |
| `*_canonical_augmented.csv` | Created by `src/augment_dataset.py`. Never edited by hand. |

## CSV format

```csv
url,label
https://www.wikipedia.org/wiki/Phishing,0
https://github.com/features/actions,0
```

- `label = 0` means legitimate, `label = 1` means phishing.
- `label` is optional and defaults to `0`.
- Header names are case-insensitive (`url` or `URL` both work).
- Duplicate URLs already present in the canonical dataset are ignored.
- Invalid or empty rows are skipped and counted in the output.

## Honesty rule (important)

**Do not put the exact URL you want to demo into this file.** Training on a URL
and then reporting that the model now classifies it correctly is test-set
leakage and the improvement is fake.

Add a broad, varied collection of real legitimate URLs instead:

- free page builders (`buat.page`, `carrd.co`, `notion.site`, `github.io`,
  `blogspot.com`, `wordpress.com`, `web.app`, `vercel.app`, `netlify.app`);
- university and government sites with paths;
- news sites, documentation sites, online shops with help pages;
- URLs with query strings and long hyphenated paths.

A few hundred rows is a start; 1,000–5,000 varied rows is the realistic range
for a measurable change.

## Workflow

```powershell
cd D:\Phishing_URL_Detection

# 1. Rebuild both canonical datasets (or run with --skip-build if already done)
.\venv\Scripts\python.exe src\build_canonical_dataset.py

# 2. Merge the extra URLs and write *_canonical_augmented.csv
.\venv\Scripts\python.exe src\augment_dataset.py

# 3. Split + scale + retrain + evaluate + validate on the augmented data
.\venv\Scripts\python.exe src\run_pipeline.py --skip-build --augmented

# 4. Start the app
.\venv\Scripts\python.exe src\desktop_app.py
```

To go back to the original published data, run the pipeline **without**
`--augmented`:

```powershell
.\venv\Scripts\python.exe src\run_pipeline.py --skip-build
```

The original canonical files are never modified. The augmented files are
separate, so both experiments can be reported side by side.

## What to expect

This extension changes the study's training data. If you publish results, report
the original-data metrics and the augmented-data metrics separately, and state
exactly which URLs were added.
