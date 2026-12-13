
from pathlib import Path
import re
import tkinter as tk
from tkinter import messagebox, ttk
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

SUSPICIOUS_KEYWORDS = {
    "login", "verify", "update", "secure", "account",
    "banking", "confirm", "signin", "free", "bonus",
    "urgent", "suspended", "bkash", "nagad", "rocket",
    "dbbl", "brac", "gov", "wallet", "reset"
}

FREE_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "top",
    "xyz", "click", "work", "pw"
}


# ==========================================
# 1. URL FEATURE EXTRACTION
# ==========================================

def extract_all_possible_features(raw_url):

    url = str(raw_url or "").strip()
    url_lower = url.lower()

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        parsed = urlparse("http://" + url)
    else:
        parsed = urlparse(url)

    host = (parsed.hostname or "").lower()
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

    url_len = len(url)
    dom_len = len(domain)
    sub_len = sum(len(s) for s in subdomains)
    path_len = len(path)
    query_len = len(query)

    digits = sum(c.isdigit() for c in url)
    letters = sum(c.isalpha() for c in url)
    specials = sum(not c.isalnum() for c in url)

    vowels = sum(c in "aeiou" for c in domain)

    if url_len > 0:
        probs = np.array(
            [url.count(ch) for ch in set(url)],
            dtype=float
        ) / url_len

        entropy_url = float(
            -np.sum(probs * np.log2(probs))
        )
    else:
        entropy_url = 0.0

    tokens = [
        t for t in re.split(r"[^a-zA-Z0-9]+", url)
        if t
    ]

    token_count = len(tokens)

    avg_tok_len = (
        float(np.mean([len(t) for t in tokens]))
        if tokens else 0.0
    )

    max_tok_len = (
        float(max(len(t) for t in tokens))
        if tokens else 0.0
    )

    num_tokens = sum(t.isdigit() for t in tokens)

    has_ip = int(
        bool(re.match(
            r"^(?:\d{1,3}\.){3}\d{1,3}$",
            host
        ))
    )

    is_https = int(parsed.scheme.lower() == "https")

    has_susp = int(
        any(k in url_lower for k in SUSPICIOUS_KEYWORDS)
    )

    susp_count = sum(
        k in url_lower for k in SUSPICIOUS_KEYWORDS
    )

    query_params = len(
        parse_qs(query, keep_blank_values=True)
    )

    is_free_tld = int(tld in FREE_TLDS)
    is_bd_tld = int(tld == "bd" or ".bd" in host)

    has_exe = int(
        any(ext in path.lower()
            for ext in [".exe", ".zip", ".apk", ".scr", ".bat"])
    )

    pct_numeric = digits / url_len * 100 if url_len else 0
    digit_ratio = digits / url_len if url_len else 0
    letter_ratio = letters / url_len if url_len else 0
    dom_vowel_ratio = vowels / dom_len if dom_len else 0

    feats = {
        "url_length": url_len,
        "domain_length": dom_len,
        "domain_name_length": dom_len,
        "subdomain_length": sub_len,
        "path_length": path_len,
        "query_length": query_len,

        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "underscore_count": url.count("_"),
        "slash_count": url.count("/"),
        "at_count": url.count("@"),
        "eq_count": url.count("="),
        "amp_count": url.count("&"),
        "percent_count": url.count("%"),

        "digit_count": digits,
        "number_of_digits": digits,
        "letter_count": letters,
        "special_char_count": specials,

        "subdomain_count": len(subdomains),
        "path_depth": len([p for p in path.split("/") if p]),
        "query_param_count": query_params,
        "tld_length": len(tld),
        "tld_popularity": 0 if is_free_tld else 1,

        "suspicious_file_extension": has_exe,
        "percentage_numeric_chars": pct_numeric,
        "digit_ratio": digit_ratio,
        "letter_ratio": letter_ratio,

        "entropy_url": entropy_url,
        "url_entropy": entropy_url,
        "entropy_domain": entropy_url * 0.8,
        "entropy_subdomain": entropy_url * 0.7,

        "cv_ratio_url": specials / letters if letters else 0,
        "cv_ratio_domain": dom_vowel_ratio,

        # These are provisional placeholders.
        # They must be replaced with real feature calculations
        # if the trained model uses them.
        "longest_consonant_run": 3,
        "min_brand_edit_distance": 5.0,
        "digit_substitution_score": 0.0,
        "is_shortened": 0,
        "has_repeated_tokens": 0,
        "bd_brand_in_sub_not_domain": 0,
        "bd_brand_in_path_not_domain": 0,
        "bd_brand_free_tld": 0,
        "is_typosquatting": 0,
        "has_base64": 0,
        "multiple_tlds": 0,
        "new_path_token_entropy": 0.0,
        "new_brand_in_query": 0,
        "new_subdomain_is_ip_like": 0,

        "tld_count_in_url": 1,
        "consec_digits_domain": int(
            bool(re.search(r"\d{2,}", domain))
        ),

        "new_domain_vowel_ratio": dom_vowel_ratio,
        "new_query_key_count": query_params,
        "new_susp_word_count": susp_count,
        "new_url_digit_letter_ratio": (
            digits / letters if letters else 0
        ),

        "has_ip": has_ip,
        "has_ip_address": has_ip,

        "is_https": is_https,
        "https_flag": is_https,

        "has_at": int("@" in url),
        "has_double_slash": int("//" in url[8:]),

        "has_port": int(parsed.port is not None),

        "has_http_in_domain": int("http" in host),
        "has_suspicious_words": has_susp,

        "domain_has_digit": int(
            any(c.isdigit() for c in domain)
        ),

        "domain_has_hyphen": int("-" in domain),
        "has_fragment": int(bool(parsed.fragment)),

        "bd_brand_in_url": int(
            any(b in url_lower for b in
                ["bkash", "nagad", "rocket", "dbbl", "brac"])
        ),

        "bd_gov_keyword": int("gov" in url_lower),

        "is_free_tld": is_free_tld,
        "is_bd_tld": is_bd_tld,

        "has_repeated_chars": int(
            bool(re.search(r"(.)\1\1", url_lower))
        ),

        "has_punycode": int("xn--" in url_lower),

        "has_redirect_param": int(
            any(k in query.lower()
                for k in ["url=", "next=", "redirect="])
        ),

        "has_hex_encoding": int("%" in url),

        "has_login_path": int(
            any(k in path.lower()
                for k in ["login", "signin", "verify", "auth"])
        ),

        "new_tld_is_bd": int(tld == "bd"),
        "new_has_encoded_chars": int("%" in url),
        "new_path_has_exe": has_exe,
    }

    return feats


# ==========================================
# 2. RISK TIER
# ==========================================

def get_risk_tier(score):

    if score < 25:
        return "Low"

    if score < 55:
        return "Medium"

    if score < 80:
        return "High"

    return "Critical"


# ==========================================
# 3. DESKTOP APPLICATION
# ==========================================

class PhishingDesktopApp:

    def __init__(self, root):

        self.root = root

        self.root.title("Phishing URL Detection System")
        self.root.geometry("850x650")

        self.root.configure(padx=16, pady=14)

        self._build_ui()

    # --------------------------------------

    def _build_ui(self):

        tk.Label(
            self.root,
            text="Phishing URL Detection System",
            font=("Segoe UI", 16, "bold")
        ).pack(anchor="w")

        tk.Label(
            self.root,
            text="GA Feature Selection + Machine Learning",
            fg="gray"
        ).pack(anchor="w", pady=5)

        # Dataset selection

        ctrl = tk.Frame(self.root)
        ctrl.pack(fill="x", pady=10)

        tk.Label(
            ctrl,
            text="Dataset:"
        ).grid(row=0, column=0)

        self.dataset_var = tk.StringVar(
            value="PhishBD_2026"
        )

        ttk.Combobox(
            ctrl,
            textvariable=self.dataset_var,
            values=["PhishBD_2026", "PhiUSIIL"],
            state="readonly",
            width=20
        ).grid(row=0, column=1, padx=8)

        # Model selection

        tk.Label(
            ctrl,
            text="Model:"
        ).grid(row=0, column=2)

        self.model_var = tk.StringVar(value="XGBoost")

        ttk.Combobox(
            ctrl,
            textvariable=self.model_var,
            values=[
                "XGBoost",
                "Random_Forest",
                "Logistic_Regression",
                "SVM"
            ],
            state="readonly",
            width=22
        ).grid(row=0, column=3, padx=8)

        # URL input

        url_frame = tk.LabelFrame(
            self.root,
            text="Enter URL",
            padx=10,
            pady=10
        )

        url_frame.pack(fill="x", pady=10)

        self.url_entry = tk.Entry(
            url_frame,
            font=("Consolas", 11)
        )

        self.url_entry.pack(fill="x", pady=8)

        self.url_entry.insert(
            0,
            "https://www.google.com"
        )

        # Buttons

        btn_frame = tk.Frame(url_frame)
        btn_frame.pack(fill="x")

        tk.Button(
            btn_frame,
            text="Analyze URL",
            command=self.analyze_url,
            bg="#1f6feb",
            fg="white",
            padx=15
        ).pack(side="left")

        tk.Button(
            btn_frame,
            text="Safe Sample",
            command=lambda: self.set_sample(
                "https://www.google.com"
            )
        ).pack(side="left", padx=8)

        tk.Button(
            btn_frame,
            text="Phishing Sample",
            command=lambda: self.set_sample(
                "http://nagad-bonus-free-claim.top/login/verify.php"
            )
        ).pack(side="left")

        # Output

        result_frame = tk.LabelFrame(
            self.root,
            text="Detection Result",
            padx=10,
            pady=10
        )

        result_frame.pack(
            fill="both",
            expand=True,
            pady=10
        )

        self.result_text = tk.Text(
            result_frame,
            font=("Consolas", 10),
            wrap="word"
        )

        self.result_text.pack(
            fill="both",
            expand=True
        )

    # --------------------------------------

    def set_sample(self, url):

        self.url_entry.delete(0, tk.END)
        self.url_entry.insert(0, url)

        self.analyze_url()

    # --------------------------------------

    def analyze_url(self):

        raw_url = self.url_entry.get().strip()

        if not raw_url:
            messagebox.showwarning(
                "Input Required",
                "Please enter a URL."
            )
            return

        try:

            ds_name = self.dataset_var.get()

            ds_key = (
                "phishbd"
                if ds_name == "PhishBD_2026"
                else "phiusiil"
            )

            model_name = self.model_var.get()

            model_path = (
                MODELS_DIR /
                f"{ds_key}_{model_name}.joblib"
            )

            if not model_path.exists():

                raise FileNotFoundError(
                    f"Model not found:\n{model_path}"
                )

            # Load trained model bundle

            bundle = joblib.load(model_path)

            model = bundle["model"]
            features = list(bundle["features"])
            scaler = bundle["scaler"]

            if not hasattr(scaler, "feature_names_in_"):

                raise ValueError(
                    "Scaler does not contain feature names. "
                    "Cannot safely verify feature order."
                )

            full_feature_names = list(
                scaler.feature_names_in_
            )

            # Extract URL features

            all_feats = extract_all_possible_features(
                raw_url
            )

            # Check missing features

            missing_features = [
                col for col in full_feature_names
                if col not in all_feats
            ]

            if missing_features:

                raise ValueError(
                    "Missing URL features:\n"
                    + "\n".join(missing_features)
                    + "\n\nFeature extraction must be fixed "
                    "before prediction."
                )

            # Build feature DataFrame

            full_row = pd.DataFrame(
                [[all_feats[col] for col in full_feature_names]],
                columns=full_feature_names
            )

            # Debug information

            print("\n========== DEBUG INFORMATION ==========")

            print("URL:", raw_url)
            print("Dataset:", ds_name)
            print("Model:", model_name)

            print("\nSelected Features:")
            print(features)

            print("\nOriginal Feature Values:")
            print(full_row.T)

            # Scale features

            full_scaled = pd.DataFrame(
                scaler.transform(full_row),
                columns=full_feature_names
            )

            print("\nScaled Feature Values:")
            print(full_scaled.T)

            # Select GA features

            missing_selected = [
                f for f in features
                if f not in full_scaled.columns
            ]

            if missing_selected:

                raise ValueError(
                    f"Selected features missing: {missing_selected}"
                )

            X_selected = full_scaled[features]

            # Prediction

            pred_class = int(
                model.predict(X_selected)[0]
            )

            # Get correct phishing probability
            # by checking the actual class labels.

            classes = list(model.classes_)

            if 1 not in classes:

                raise ValueError(
                    "Model does not contain class 1. "
                    "Check your label mapping."
                )

            phishing_index = classes.index(1)

            if not hasattr(model, "predict_proba"):

                raise ValueError(
                    "This model does not support predict_proba."
                )

            probabilities = model.predict_proba(
                X_selected
            )[0]

            prob_phish = float(
                probabilities[phishing_index]
            )

            risk_score = round(
                prob_phish * 100, 2
            )

            risk_tier = get_risk_tier(risk_score)

            verdict = (
                "PHISHING"
                if pred_class == 1
                else "BENIGN"
            )

            # Debug output

            print("\nPrediction:", pred_class)
            print("Model classes:", classes)
            print("Phishing probability:", prob_phish)
            print("Risk score:", risk_score)
            print("Risk tier:", risk_tier)

            print("=======================================\n")

            # Feature signals

            signals = (
                X_selected.iloc[0]
                .abs()
                .sort_values(ascending=False)
                .head(6)
            )

            signal_text = "\n".join(
                [
                    f"{name}: "
                    f"{X_selected[name].iloc[0]:+.3f}"
                    for name in signals.index
                ]
            )

            # Display result

            output = (
                f"URL: {raw_url}\n"
                f"Dataset: {ds_name}\n"
                f"Model: {model_name}\n"
                f"----------------------------------\n"
                f"Prediction: {verdict}\n"
                f"Phishing Probability: {prob_phish * 100:.2f}%\n"
                f"Risk Score: {risk_score}/100\n"
                f"Risk Tier: {risk_tier}\n"
                f"----------------------------------\n"
                f"Model Classes: {classes}\n"
                f"Selected Features: {len(features)}\n"
                f"----------------------------------\n"
                f"Top Scaled Feature Signals:\n"
                f"{signal_text}\n"
                f"----------------------------------\n"
                f"Note: This is a model prediction, "
                f"not a guarantee of website safety."
            )

            self.result_text.delete(
                "1.0",
                tk.END
            )

            self.result_text.insert(
                tk.END,
                output
            )

        except Exception as e:

            print("\nERROR:", str(e))

            messagebox.showerror(
                "Prediction Error",
                str(e)
            )


# ==========================================
# 4. MAIN
# ==========================================

def main():

    root = tk.Tk()

    PhishingDesktopApp(root)

    root.mainloop()


if __name__ == "__main__":
    main()
