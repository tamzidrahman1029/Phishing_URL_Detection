
from pathlib import Path
import re
import tkinter as tk
from tkinter import ttk, messagebox
from urllib.parse import urlparse, parse_qs

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

SUSPICIOUS_KEYWORDS = {
    "login", "verify", "update", "secure", "account",
    "banking", "confirm", "signin", "free", "bonus",
    "urgent", "suspended", "bkash", "nagad", "rocket",
    "dbbl", "brac", "gov", "bd"
}


# ==========================================
# 1. FEATURE EXTRACTION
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

    tokens = [
        t for t in re.split(r"[^a-zA-Z0-9]+", url)
        if t
    ]

    token_count = len(tokens)

    avg_token_length = (
        float(np.mean([len(t) for t in tokens]))
        if tokens else 0.0
    )

    max_token_length = (
        float(max(len(t) for t in tokens))
        if tokens else 0.0
    )

    numeric_token_count = sum(
        t.isdigit() for t in tokens
    )

    digits = sum(c.isdigit() for c in url)
    letters = sum(c.isalpha() for c in url)

    special_chars = sum(
        not c.isalnum() for c in url
    )

    query_params = len(
        parse_qs(query, keep_blank_values=True)
    )

    has_ip = int(
        bool(re.match(
            r"^(?:\d{1,3}\.){3}\d{1,3}$",
            host
        ))
    )

    is_https = int(
        parsed.scheme.lower() == "https"
    )

    suspicious_count = sum(
        keyword in url_lower
        for keyword in SUSPICIOUS_KEYWORDS
    )

    has_suspicious_words = int(
        suspicious_count > 0
    )

    url_length = len(url)

    feats = {

        "url_length": url_length,
        "domain_length": len(domain),
        "domain_name_length": len(domain),

        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "special_char_count": special_chars,

        "is_https": is_https,
        "https_flag": is_https,

        "has_ip": has_ip,
        "has_ip_address": has_ip,

        "subdomain_count": len(subdomains),
        "path_length": len(path),
        "query_param_count": query_params,
        "tld_length": len(tld),

        "digit_count": digits,
        "number_of_digits": digits,

        "has_suspicious_words": has_suspicious_words,

        "token_count": token_count,
        "avg_token_length": avg_token_length,
        "max_token_length": max_token_length,
        "numeric_token_count": numeric_token_count,

        "letter_count": letters,
        "slash_count": url.count("/"),
        "at_count": url.count("@"),
        "underscore_count": url.count("_"),
        "percent_count": url.count("%"),

        "subdomain_length": sum(
            len(s) for s in subdomains
        ),

        "query_length": len(query),

        "path_depth": len([
            p for p in path.split("/") if p
        ]),

        "has_at": int("@" in url),

        "has_double_slash": int(
            "//" in url[8:]
        ),

        "has_punycode": int(
            "xn--" in url_lower
        ),

        "has_fragment": int(
            bool(parsed.fragment)
        ),

        "domain_has_digit": int(
            any(c.isdigit() for c in domain)
        ),

        "domain_has_hyphen": int(
            "-" in domain
        ),

        "has_repeated_chars": int(
            bool(re.search(r"(.)\1\1", url_lower))
        ),

        "has_redirect_param": int(
            any(k in query.lower()
                for k in ["url=", "next=", "redirect="])
        ),

        "has_login_path": int(
            any(k in path.lower()
                for k in ["login", "signin", "verify", "auth"])
        ),

        "new_susp_word_count": suspicious_count,

        "new_query_key_count": query_params,

        "new_url_digit_letter_ratio": (
            digits / letters if letters else 0.0
        ),

        "percentage_numeric_chars": (
            digits / url_length * 100
            if url_length else 0.0
        ),

        "digit_ratio": (
            digits / url_length
            if url_length else 0.0
        ),

        "letter_ratio": (
            letters / url_length
            if url_length else 0.0
        ),

        "is_shortened": 0,
        "is_typosquatting": 0,
        "min_brand_edit_distance": 5.0,
        "longest_consonant_run": 3,
    }

    return feats


# ==========================================
# 2. RISK CLASSIFICATION
# ==========================================

def get_risk_tier(score):

    if score < 25:
        return "Low"

    elif score < 55:
        return "Medium"

    elif score < 80:
        return "High"

    return "Critical"


# ==========================================
# 3. DESKTOP APP
# ==========================================

class PhishingDesktopApp:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Phishing URL Detection System"
        )

        self.root.geometry("850x650")

        self.build_ui()

    # --------------------------------------

    def build_ui(self):

        tk.Label(
            self.root,
            text="Phishing URL Detection System",
            font=("Arial", 17, "bold")
        ).pack(pady=10)

        tk.Label(
            self.root,
            text="GA Feature Selection + Machine Learning",
            font=("Arial", 10)
        ).pack()

        control_frame = tk.Frame(self.root)
        control_frame.pack(pady=15)

        tk.Label(
            control_frame,
            text="Dataset:"
        ).grid(row=0, column=0, padx=5)

        self.dataset_var = tk.StringVar(
            value="PhishBD_2026"
        )

        ttk.Combobox(
            control_frame,
            textvariable=self.dataset_var,
            values=[
                "PhishBD_2026",
                "PhiUSIIL"
            ],
            state="readonly",
            width=18
        ).grid(row=0, column=1, padx=5)

        tk.Label(
            control_frame,
            text="Model:"
        ).grid(row=0, column=2, padx=5)

        self.model_var = tk.StringVar(
            value="XGBoost"
        )

        ttk.Combobox(
            control_frame,
            textvariable=self.model_var,
            values=[
                "XGBoost",
                "Random_Forest",
                "Logistic_Regression",
                "SVM"
            ],
            state="readonly",
            width=22
        ).grid(row=0, column=3, padx=5)

        url_frame = tk.LabelFrame(
            self.root,
            text="Enter URL",
            padx=10,
            pady=10
        )

        url_frame.pack(
            fill="x",
            padx=15,
            pady=10
        )

        self.url_entry = tk.Entry(
            url_frame,
            font=("Arial", 11)
        )

        self.url_entry.pack(
            fill="x",
            pady=10
        )

        self.url_entry.insert(
            0,
            "https://www.google.com"
        )

        button_frame = tk.Frame(url_frame)
        button_frame.pack()

        tk.Button(
            button_frame,
            text="Analyze URL",
            command=self.analyze_url,
            bg="blue",
            fg="white",
            padx=15
        ).pack(side="left", padx=5)

        tk.Button(
            button_frame,
            text="Safe Sample",
            command=lambda: self.set_sample(
                "https://www.google.com"
            )
        ).pack(side="left", padx=5)

        tk.Button(
            button_frame,
            text="Phishing Sample",
            command=lambda: self.set_sample(
                "http://nagad-bonus-free-claim.top/login/verify.php"
            )
        ).pack(side="left", padx=5)

        result_frame = tk.LabelFrame(
            self.root,
            text="Detection Result",
            padx=10,
            pady=10
        )

        result_frame.pack(
            fill="both",
            expand=True,
            padx=15,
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
                "Warning",
                "Please enter a URL."
            )

            return

        try:

            dataset = self.dataset_var.get()

            model_name = self.model_var.get()

            dataset_key = (
                "phishbd"
                if dataset == "PhishBD_2026"
                else "phiusiil"
            )

            model_path = (
                MODELS_DIR /
                f"{dataset_key}_{model_name}.joblib"
            )

            if not model_path.exists():

                raise FileNotFoundError(
                    f"Model file not found:\n{model_path}"
                )

            # Load model bundle

            bundle = joblib.load(model_path)

            model = bundle["model"]
            scaler = bundle["scaler"]
            features = list(bundle["features"])

            # Extract features

            all_features = extract_all_possible_features(
                raw_url
            )

            # Validate scaler feature names

            if not hasattr(scaler, "feature_names_in_"):

                raise ValueError(
                    "Scaler feature names not found. "
                    "Please check model training."
                )

            scaler_features = list(
                scaler.feature_names_in_
            )

            missing_features = [
                f for f in scaler_features
                if f not in all_features
            ]

            if missing_features:

                raise ValueError(
                    "Missing URL features:\n"
                    + "\n".join(missing_features)
                )

            # Create input DataFrame

            input_df = pd.DataFrame(
                [[all_features[f] for f in scaler_features]],
                columns=scaler_features
            )

            # Scale input

            scaled_array = scaler.transform(input_df)

            scaled_df = pd.DataFrame(
                scaled_array,
                columns=scaler_features
            )

            # Select GA features

            missing_selected = [
                f for f in features
                if f not in scaled_df.columns
            ]

            if missing_selected:

                raise ValueError(
                    f"Missing selected features: {missing_selected}"
                )

            X = scaled_df[features]

            # Debug information

            print("\n========== DEBUG ==========")
            print("URL:", raw_url)
            print("Dataset:", dataset)
            print("Model:", model_name)
            print("Scaler features:", scaler_features)
            print("GA selected features:", features)
            print("Input features:\n", input_df.T)
            print("Scaled features:\n", scaled_df.T)

            # Prediction

            prediction = int(
                model.predict(X)[0]
            )

            if not hasattr(model, "predict_proba"):

                raise ValueError(
                    "Model does not support probability prediction."
                )

            classes = list(model.classes_)

            # Assumes class 1 represents phishing.
            if 1 not in classes:

                raise ValueError(
                    f"Phishing label 1 not found. "
                    f"Model classes: {classes}. "
                    "Check training label mapping."
                )

            phishing_index = classes.index(1)

            probabilities = model.predict_proba(X)[0]

            phishing_probability = float(
                probabilities[phishing_index]
            )

            risk_score = round(
                phishing_probability * 100, 2
            )

            risk_tier = get_risk_tier(risk_score)

            verdict = (
                "PHISHING"
                if prediction == 1
                else "LEGITIMATE"
            )

            print("Classes:", classes)
            print("Prediction:", prediction)
            print("Phishing probability:", phishing_probability)
            print("Risk score:", risk_score)
            print("===========================\n")

            # Display output

            result = (
                f"URL: {raw_url}\n\n"
                f"Dataset: {dataset}\n"
                f"Model: {model_name}\n"
                f"{'=' * 45}\n"
                f"Prediction: {verdict}\n\n"
                f"Phishing Probability: "
                f"{phishing_probability * 100:.2f}%\n\n"
                f"Risk Score: {risk_score}/100\n\n"
                f"Risk Tier: {risk_tier}\n"
                f"{'=' * 45}\n"
                f"Number of GA Features: {len(features)}\n\n"
                f"Model Classes: {classes}\n\n"
                "Note: Prediction is based on the trained ML model. "
                "It does not guarantee website safety."
            )

            self.result_text.delete(
                "1.0",
                tk.END
            )

            self.result_text.insert(
                tk.END,
                result
            )

        except Exception as error:

            print("\nERROR:", error)

            messagebox.showerror(
                "Prediction Error",
                str(error)
            )


# ==========================================
# 4. MAIN
# ==========================================

def main():

    root = tk.Tk()

    app = PhishingDesktopApp(root)

    root.mainloop()


if __name__ == "__main__":
    main()
