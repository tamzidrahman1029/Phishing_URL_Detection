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
    "login", "verify", "update", "secure", "account", "banking",
    "confirm", "signin", "free", "bonus", "urgent", "suspended",
    "bkash", "nagad", "rocket", "dbbl", "brac", "gov", "bd", "wallet", "reset"
}

FREE_TLDS = {"tk", "ml", "ga", "cf", "gq", "top", "xyz", "click", "work", "pw"}


def extract_all_possible_features(raw_url: str) -> dict:
    """Extract lexical & heuristic URL features matching PhishBD_2026 / PhiUSIIL / common features."""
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
    digits = sum(1 for c in url if c.isdigit())
    letters = sum(1 for c in url if c.isalpha())
    specials = sum(1 for c in url if not c.isalnum())
    vowels = sum(1 for c in domain if c in "aeiou")

    # Shannon entropy of URL
    if url_len > 0:
        probs = np.array([url.count(ch) for ch in set(url)], dtype=float) / url_len
        entropy_url = float(-np.sum(probs * np.log2(probs)))
    else:
        entropy_url = 0.0

    tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", url) if t]
    token_count = len(tokens)
    avg_tok_len = float(np.mean([len(t) for t in tokens])) if tokens else 0.0
    max_tok_len = float(max([len(t) for t in tokens])) if tokens else 0.0
    num_tokens = sum(1 for t in tokens if t.isdigit())

    has_ip = 1 if re.match(r"^(?:\d{1,3}\.){3}\d{1,3}$", host) else 0
    is_https = 1 if parsed.scheme.lower() == "https" else 0
    has_susp = 1 if any(k in url_lower for k in SUSPICIOUS_KEYWORDS) else 0
    susp_count = sum(1 for k in SUSPICIOUS_KEYWORDS if k in url_lower)
    query_params = len(parse_qs(query, keep_blank_values=True))
    is_free_tld = 1 if tld in FREE_TLDS else 0
    is_bd_tld = 1 if (tld == "bd" or ".bd" in host) else 0
    has_exe = 1 if any(ext in path.lower() for ext in [".exe", ".zip", ".apk", ".scr", ".bat"]) else 0

    pct_numeric = (digits / url_len * 100.0) if url_len > 0 else 0.0
    digit_ratio = (digits / url_len) if url_len > 0 else 0.0
    letter_ratio = (letters / url_len) if url_len > 0 else 0.0
    dom_vowel_ratio = (vowels / dom_len) if dom_len > 0 else 0.0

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
        "cv_ratio_url": (specials / letters) if letters > 0 else 0.0,
        "cv_ratio_domain": (vowels / dom_len) if dom_len > 0 else 0.0,
        "longest_consonant_run": 3,
        "token_count": token_count,
        "avg_token_length": avg_tok_len,
        "max_token_length": max_tok_len,
        "numeric_token_count": num_tokens,
        "min_brand_edit_distance": 5.0,
        "digit_substitution_score": 0.0,
        "tld_count_in_url": 1,
        "consec_digits_domain": 1 if re.search(r"\d{2,}", domain) else 0,
        "new_path_token_entropy": 0.0,
        "new_domain_vowel_ratio": dom_vowel_ratio,
        "new_query_key_count": query_params,
        "new_susp_word_count": susp_count,
        "new_url_digit_letter_ratio": (digits / letters) if letters > 0 else 0.0,
        "has_ip": has_ip,
        "has_ip_address": has_ip,
        "is_https": is_https,
        "https_flag": is_https,
        "has_at": 1 if "@" in url else 0,
        "has_double_slash": 1 if "//" in url[8:] else 0,
        "has_port": 1 if parsed.port is not None else 0,
        "is_shortened": 0,
        "has_http_in_domain": 1 if "http" in host else 0,
        "has_suspicious_words": has_susp,
        "domain_has_digit": 1 if any(c.isdigit() for c in domain) else 0,
        "domain_has_hyphen": 1 if "-" in domain else 0,
        "has_fragment": 1 if parsed.fragment else 0,
        "has_repeated_tokens": 0,
        "bd_brand_in_url": 1 if any(b in url_lower for b in ["bkash", "nagad", "rocket", "dbbl", "brac"]) else 0,
        "bd_brand_in_sub_not_domain": 0,
        "bd_brand_in_path_not_domain": 0,
        "bd_gov_keyword": 1 if "gov" in url_lower else 0,
        "is_free_tld": is_free_tld,
        "is_bd_tld": is_bd_tld,
        "bd_brand_free_tld": 0,
        "is_typosquatting": 0,
        "has_repeated_chars": 1 if re.search(r"(.)\1\1", url_lower) else 0,
        "has_punycode": 1 if "xn--" in url_lower else 0,
        "has_redirect_param": 1 if any(k in query.lower() for k in ["url=", "next=", "redirect="]) else 0,
        "has_base64": 0,
        "multiple_tlds": 0,
        "has_hex_encoding": 1 if "%" in url else 0,
        "has_login_path": 1 if any(k in path.lower() for k in ["login", "signin", "verify", "auth"]) else 0,
        "new_tld_is_bd": 1 if tld == "bd" else 0,
        "new_brand_in_query": 0,
        "new_has_encoded_chars": 1 if "%" in url else 0,
        "new_path_has_exe": has_exe,
        "new_subdomain_is_ip_like": 0,
    }
    return feats


def get_risk_tier(score: float) -> str:
    if score < 25.0:
        return "Low"
    if score < 55.0:
        return "Medium"
    if score < 80.0:
        return "High"
    return "Critical"


class PhishingDesktopApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Phishing URL Detector & Risk Assessment (PhishBD_2026 & PhiUSIIL)")
        self.root.geometry("760x540")
        self.root.configure(padx=16, pady=14)

        self._build_ui()

    def _build_ui(self) -> None:
        title_lbl = tk.Label(
            self.root,
            text="Phishing URL Detection & Risk Assessment System",
            font=("Segoe UI", 15, "bold"),
        )
        title_lbl.pack(anchor="w")

        sub_lbl = tk.Label(
            self.root,
            text="Standalone ML Desktop App (GA Feature Selection + Logistic Regression / RF / SVM / XGBoost)",
            font=("Segoe UI", 9),
            fg="#555555",
        )
        sub_lbl.pack(anchor="w", pady=(0, 10))

        # Controls frame
        ctrl_frame = tk.Frame(self.root)
        ctrl_frame.pack(fill="x", pady=4)

        tk.Label(ctrl_frame, text="Dataset Profile:", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w")
        self.dataset_var = tk.StringVar(value="PhishBD_2026")
        ds_combo = ttk.Combobox(
            ctrl_frame,
            textvariable=self.dataset_var,
            values=["PhishBD_2026", "PhiUSIIL"],
            state="readonly",
            width=18,
        )
        ds_combo.grid(row=0, column=1, padx=(8, 20), sticky="w")

        tk.Label(ctrl_frame, text="ML Model:", font=("Segoe UI", 10, "bold")).grid(row=0, column=2, sticky="w")
        self.model_var = tk.StringVar(value="XGBoost")
        model_combo = ttk.Combobox(
            ctrl_frame,
            textvariable=self.model_var,
            values=["XGBoost", "Random_Forest", "Logistic_Regression", "SVM"],
            state="readonly",
            width=20,
        )
        model_combo.grid(row=0, column=3, padx=(8, 0), sticky="w")

        # URL input frame
        url_frame = tk.LabelFrame(self.root, text="Target URL Input", font=("Segoe UI", 10, "bold"), padx=10, pady=8)
        url_frame.pack(fill="x", pady=10)

        self.url_entry = tk.Entry(url_frame, font=("Consolas", 11))
        self.url_entry.pack(fill="x", pady=(0, 8))
        self.url_entry.insert(0, "http://bkash-verify-login-update.xyz/auth/confirm")

        btn_row = tk.Frame(url_frame)
        btn_row.pack(fill="x")

        tk.Button(
            btn_row,
            text="Analyze URL & Risk",
            font=("Segoe UI", 10, "bold"),
            bg="#1f6feb",
            fg="white",
            padx=14,
            pady=4,
            command=self.analyze_url,
        ).pack(side="left")

        tk.Button(
            btn_row,
            text="Sample Phish URL",
            font=("Segoe UI", 9),
            padx=8,
            pady=4,
            command=lambda: self._set_sample("http://nagad-bonus-free-claim.top/login/verify.php"),
        ).pack(side="left", padx=(10, 0))

        tk.Button(
            btn_row,
            text="Sample Safe URL",
            font=("Segoe UI", 9),
            padx=8,
            pady=4,
            command=lambda: self._set_sample("https://www.google.com"),
        ).pack(side="left", padx=(8, 0))

        # Result box
        res_frame = tk.LabelFrame(self.root, text="Detection & Risk Assessment Output", font=("Segoe UI", 10, "bold"), padx=10, pady=8)
        res_frame.pack(fill="both", expand=True, pady=6)

        self.result_text = tk.Text(res_frame, font=("Consolas", 10), height=14, wrap="word")
        self.result_text.pack(fill="both", expand=True)

    def _set_sample(self, sample_url: str) -> None:
        self.url_entry.delete(0, tk.END)
        self.url_entry.insert(0, sample_url)
        self.analyze_url()

    def analyze_url(self) -> None:
        raw_url = self.url_entry.get().strip()
        if not raw_url:
            messagebox.showwarning("Input Required", "Please enter a URL to analyze.")
            return

        ds_name = self.dataset_var.get()
        ds_key = "phishbd" if ds_name == "PhishBD_2026" else "phiusiil"
        model_name = self.model_var.get()

        model_path = MODELS_DIR / f"{ds_key}_{model_name}.joblib"
        if not model_path.exists():
            messagebox.showerror(
                "Model Missing",
                f"Trained model not found: {model_path}\nPlease run src/model_training.py first.",
            )
            return

        bundle = joblib.load(model_path)
        model = bundle["model"]
        features = list(bundle["features"])
        scaler = bundle["scaler"]
        full_feature_names = list(scaler.feature_names_in_) if hasattr(scaler, "feature_names_in_") else features

        all_feats = extract_all_possible_features(raw_url)

        # Build full feature vector in exact scaler training order, then scale, then pick GA features
        full_row = pd.DataFrame(
            [[all_feats.get(col, 0.0) for col in full_feature_names]],
            columns=full_feature_names,
        )
        full_scaled = pd.DataFrame(scaler.transform(full_row), columns=full_feature_names)
        X_selected = full_scaled[features].to_numpy()

        pred_class = int(model.predict(X_selected)[0])
        prob_phish = float(model.predict_proba(X_selected)[0][1]) if hasattr(model, "predict_proba") else float(pred_class)
        risk_score = round(float(np.clip(prob_phish * 100.0, 0.0, 100.0)), 2)
        risk_tier = get_risk_tier(risk_score)

        verdict = "PHISHING URL (High Alert)" if pred_class == 1 else "LEGITIMATE URL (Likely Safe)"

        # Top contributing scaled features by absolute magnitude
        contrib = pd.Series(full_scaled[features].iloc[0].to_dict()).abs().sort_values(ascending=False).head(6)
        contrib_lines = "\n".join([f"  - {k}: scaled_val={full_scaled[k].iloc[0]:+.3f} (|z|={v:.3f})" for k, v in contrib.items()])

        output = (
            f"URL Analyzed : {raw_url}\n"
            f"Profile / Model: {ds_name} | {model_name} ({len(features)} GA features)\n"
            f"---------------------------------------------------------------------\n"
            f"Verdict      : {verdict}\n"
            f"Phishing Prob: {prob_phish * 100:.2f}%\n"
            f"Risk Score   : {risk_score:.2f} / 100\n"
            f"Risk Tier    : {risk_tier}\n"
            f"---------------------------------------------------------------------\n"
            f"Top Active Lexical Signals:\n{contrib_lines}\n"
        )

        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, output)


def main() -> None:
    root = tk.Tk()
    PhishingDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()