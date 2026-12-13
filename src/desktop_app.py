from __future__ import annotations

import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk
from urllib.parse import urlparse

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predictor import (
    DATASETS,
    PredictionError,
    PredictionResult,
    consensus_verdict,
    inspect_bundle,
    predict_all_models,
    predict_url,
)

DATASET_CHOICES = ["PhiUSIIL", "PhishBD_2026"]
DATASET_KEYS = {"PhishBD_2026": "phishbd", "PhiUSIIL": "phiusiil"}

MODEL_CHOICES = ["XGBoost", "Random Forest", "Logistic Regression", "SVM"]
MODEL_KEYS = {
    "XGBoost": "XGBoost",
    "Random Forest": "Random_Forest",
    "Logistic Regression": "Logistic_Regression",
    "SVM": "SVM",
}

SAFE_SAMPLES = {
    "phishbd": [
        "https://www.google.com",
        "https://www.microsoft.com",
        "https://www.wikipedia.org",
        "https://www.amazon.com",
        "https://www.bkash.com",
        "https://www.daraz.com.bd",
        "https://www.prothomalo.com",
        "https://github.com",
    ],
    "phiusiil": [
        "https://www.google.com",
        "https://www.wikipedia.org/wiki/Phishing",
        "https://github.com/features",
        "https://www.microsoft.com/en-us/",
        "https://www.python.org/about/",
        "https://www.bkash.com",
    ],
}

PHISHING_SAMPLES = [
    "http://nagad-bonus-free-claim.top/login/verify.php",
    "http://secure-paypal-login.xyz/account/verify",
    "http://bkash-verify.xyz/login",
    "http://google.com.secure-login.tk/verify",
    "http://paypal.com.account-verify.cf/",
    "http://192.168.1.1/login",
    "http://free-gift-card.top/claim",
]

GREEN = "#146c2e"
RED = "#b00020"
AMBER = "#a15c00"
GREY = "#5f6368"
CARD_BG = "#f4f7fb"


class PhishingDetectorApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Phishing URL Detection System")
        self.root.geometry("980x700")
        self.root.minsize(860, 600)

        self.dataset_var = tk.StringVar(value=DATASET_CHOICES[0])
        self.model_var = tk.StringVar(value=MODEL_CHOICES[0])
        self.url_var = tk.StringVar(value="https://www.google.com")
        self.safe_sample_var = tk.StringVar()
        self.phish_sample_var = tk.StringVar()

        self.verdict_var = tk.StringVar(value="No URL checked yet")
        self.prob_var = tk.StringVar(value="-")
        self.risk_var = tk.StringVar(value="-")
        self.tier_var = tk.StringVar(value="-")
        self.status_var = tk.StringVar(value="Ready.")
        self.model_status_var = tk.StringVar(value="")

        self._configure_style()
        self._build_ui()
        self._on_dataset_change()
        self._clear_result_display()
        self.url_entry.focus_set()

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("SubHeader.TLabel", font=("Segoe UI", 9), foreground=GREY)
        style.configure("Field.TLabel", font=("Segoe UI", 9, "bold"))
        style.configure("CardValue.TLabel", font=("Segoe UI", 15, "bold"))
        style.configure("CardTitle.TLabel", font=("Segoe UI", 8), foreground=GREY)
        style.configure("TLabelframe.Label", font=("Segoe UI", 9, "bold"))
        style.configure("TCheckbutton", font=("Segoe UI", 9))

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=(18, 14))
        outer.grid(row=0, column=0, sticky="nsew")
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)

        ttk.Label(outer, text="Phishing URL Detection", style="Header.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            outer,
            text="Paste a URL and check it with the selected model. The page is never opened.",
            style="SubHeader.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(1, 12))

        self._build_model_frame(outer).grid(row=2, column=0, sticky="ew", pady=(0, 8))
        self._build_url_frame(outer).grid(row=3, column=0, sticky="ew", pady=(0, 10))
        self._build_result_frame(outer).grid(row=4, column=0, sticky="nsew")
        outer.rowconfigure(4, weight=1)

        ttk.Separator(outer, orient="horizontal").grid(
            row=5, column=0, sticky="ew", pady=(10, 6)
        )
        ttk.Label(
            outer,
            textvariable=self.status_var,
            style="SubHeader.TLabel",
            anchor="w",
        ).grid(row=6, column=0, sticky="ew")

    def _build_model_frame(self, parent: ttk.Frame) -> ttk.Frame:
        frame = ttk.Frame(parent)
        frame.columnconfigure(3, weight=1)

        ttk.Label(frame, text="Dataset", style="Field.TLabel").grid(row=0, column=0, sticky="w")
        self.dataset_combo = ttk.Combobox(
            frame,
            textvariable=self.dataset_var,
            values=DATASET_CHOICES,
            state="readonly",
            width=18,
        )
        self.dataset_combo.grid(row=0, column=1, sticky="w", padx=(8, 24))
        self.dataset_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_dataset_change())

        ttk.Label(frame, text="Model", style="Field.TLabel").grid(row=0, column=2, sticky="w")
        self.model_combo = ttk.Combobox(
            frame,
            textvariable=self.model_var,
            values=MODEL_CHOICES,
            state="readonly",
            width=20,
        )
        self.model_combo.grid(row=0, column=3, sticky="w", padx=(8, 0))
        self.model_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_model_status())

        self.model_status_label = ttk.Label(
            frame,
            textvariable=self.model_status_var,
            style="SubHeader.TLabel",
        )
        self.model_status_label.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))
        return frame

    def _build_url_frame(self, parent: ttk.Frame) -> ttk.Frame:
        frame = ttk.Frame(parent)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="URL", style="Field.TLabel").grid(row=0, column=0, sticky="w")
        self.url_entry = ttk.Entry(frame, textvariable=self.url_var, font=("Consolas", 11))
        self.url_entry.grid(row=0, column=1, sticky="ew", padx=(8, 8))
        self.url_entry.bind("<Return>", lambda _e: self.check_url())

        button_row = ttk.Frame(frame)
        button_row.grid(row=0, column=2, sticky="e")
        self.check_button = ttk.Button(button_row, text="Check URL", command=self.check_url)
        self.check_button.pack(side="left")
        self.compare_button = ttk.Button(
            button_row,
            text="Compare all models",
            command=self.compare_models,
        )
        self.compare_button.pack(side="left", padx=(8, 0))

        samples = ttk.Frame(frame)
        samples.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        samples.columnconfigure(2, weight=1)
        samples.columnconfigure(5, weight=1)

        ttk.Label(samples, text="Safe", style="Field.TLabel").grid(row=0, column=0, sticky="w")
        self.safe_combo = ttk.Combobox(
            samples, textvariable=self.safe_sample_var, state="readonly", width=42
        )
        self.safe_combo.grid(row=0, column=1, sticky="w", padx=(8, 6))
        ttk.Button(samples, text="Load", command=self._load_safe_sample).grid(
            row=0, column=2, sticky="w"
        )

        ttk.Label(samples, text="Phishing", style="Field.TLabel").grid(
            row=0, column=3, sticky="w", padx=(18, 0)
        )
        self.phish_combo = ttk.Combobox(
            samples, textvariable=self.phish_sample_var, state="readonly", width=42
        )
        self.phish_combo.grid(row=0, column=4, sticky="w", padx=(8, 6))
        ttk.Button(samples, text="Load", command=self._load_phish_sample).grid(
            row=0, column=5, sticky="w"
        )
        ttk.Button(samples, text="Clear", command=self.clear).grid(
            row=0, column=6, sticky="e", padx=(12, 0)
        )
        return frame

    def _build_result_frame(self, parent: ttk.Frame) -> ttk.Frame:
        frame = ttk.Frame(parent)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(3, weight=1)

        self.verdict_label = tk.Label(
            frame,
            textvariable=self.verdict_var,
            font=("Segoe UI", 20, "bold"),
            fg=GREY,
            anchor="w",
        )
        self.verdict_label.grid(row=0, column=0, sticky="w")

        cards = ttk.Frame(frame)
        cards.grid(row=1, column=0, sticky="ew", pady=(8, 10))
        for index in range(3):
            cards.columnconfigure(index, weight=1, uniform="cards")
        self.prob_value_label = self._make_card(cards, 0, "Phishing probability", self.prob_var)
        self.risk_value_label = self._make_card(cards, 1, "Risk score (0-100)", self.risk_var)
        self.tier_value_label = self._make_card(cards, 2, "Risk tier", self.tier_var)

        ttk.Label(frame, text="Top signals", style="Field.TLabel").grid(
            row=2, column=0, sticky="w", pady=(0, 4)
        )
        self.signals_text = tk.Text(
            frame,
            height=8,
            wrap="word",
            state="disabled",
            relief="solid",
            borderwidth=1,
            background=CARD_BG,
            font=("Consolas", 9),
        )
        self.signals_text.grid(row=3, column=0, sticky="nsew")

        self.warnings_label = ttk.Label(
            frame,
            text="",
            style="SubHeader.TLabel",
            foreground=AMBER,
            wraplength=940,
            justify="left",
        )
        self.warnings_label.grid(row=4, column=0, sticky="w", pady=(6, 0))
        return frame

    def _make_card(
        self, parent: ttk.Frame, column: int, title: str, value_var: tk.StringVar
    ) -> ttk.Label:
        card = tk.Frame(parent, background=CARD_BG, highlightthickness=1, highlightbackground="#d7dee8")
        card.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 8, 0))
        ttk.Label(card, text=title, style="CardTitle.TLabel", background=CARD_BG).pack(
            anchor="w", padx=10, pady=(8, 0)
        )
        value = ttk.Label(card, textvariable=value_var, style="CardValue.TLabel", background=CARD_BG)
        value.pack(anchor="w", padx=10, pady=(0, 8))
        return value

    def _dataset_key(self) -> str:
        return DATASET_KEYS[self.dataset_var.get()]

    def _model_key(self) -> str:
        return MODEL_KEYS[self.model_var.get()]

    def _on_dataset_change(self) -> None:
        dataset_key = self._dataset_key()
        self.safe_combo["values"] = SAFE_SAMPLES[dataset_key]
        self.safe_sample_var.set(SAFE_SAMPLES[dataset_key][0])
        self.phish_combo["values"] = PHISHING_SAMPLES
        self.phish_sample_var.set(PHISHING_SAMPLES[0])
        self._refresh_model_status()
        self._clear_result_display()

    def _refresh_model_status(self) -> None:
        dataset_key = self._dataset_key()
        model_key = self._model_key()
        try:
            report = inspect_bundle(dataset_key, model_key)
        except PredictionError as exc:
            self.model_status_var.set(
                f"Model unavailable. Run: .\\venv\\Scripts\\python.exe src\\run_pipeline.py ({exc})"
            )
            self.model_status_label.configure(foreground=RED)
            return

        if report["compatible"]:
            if dataset_key == "phishbd":
                dataset_note = "PhishBD_2026 (bare-domain benign data)"
            else:
                dataset_note = "PhiUSIIL (recommended)"
            text = (
                f"{dataset_note} | {model_key} | "
                f"{report['selected_feature_count']}/{report['schema_feature_count']} features | "
                f"1 = phishing"
            )
            self.model_status_label.configure(foreground=GREEN)
        else:
            text = (
                "This model file is not compatible. Run: "
                ".\\venv\\Scripts\\python.exe src\\run_pipeline.py"
            )
            self.model_status_label.configure(foreground=RED)
        self.model_status_var.set(text)

    def _load_safe_sample(self) -> None:
        value = self.safe_sample_var.get()
        if value:
            self.url_var.set(value)
            self.url_entry.focus_set()

    def _load_phish_sample(self) -> None:
        value = self.phish_sample_var.get()
        if value:
            self.url_var.set(value)
            self.url_entry.focus_set()

    def clear(self) -> None:
        self.url_var.set("")
        self._clear_result_display()
        self._set_status("Cleared.")
        self.url_entry.focus_set()

    def check_url(self) -> None:
        url = self.url_var.get().strip()
        if not url:
            self._show_error("No URL entered", "Please type or paste a URL first.")
            self.url_entry.focus_set()
            return

        dataset_key = self._dataset_key()
        model_key = self._model_key()
        self._set_status(f"Checking with {self.dataset_var.get()} / {self.model_var.get()} ...")
        self.root.update_idletasks()

        try:
            result = predict_url(url, dataset_key, model_key)
        except PredictionError as exc:
            self._show_error("Cannot check this URL", str(exc))
            return
        except Exception as exc:
            self._show_error(
                "Unexpected error",
                f"{type(exc).__name__}: {exc}\n\n"
                "Run `.\\venv\\Scripts\\python.exe src\\validate_system.py` to check the installation.",
            )
            return

        self._show_result(result)
        self._set_status(
            f"Checked at {datetime.now().strftime('%H:%M:%S')} with "
            f"{result.dataset} / {result.model_name}."
        )

    def compare_models(self) -> None:
        url = self.url_var.get().strip()
        if not url:
            self._show_error("No URL entered", "Please type or paste a URL first.")
            self.url_entry.focus_set()
            return

        dataset_key = self._dataset_key()
        self._set_status(f"Comparing all four models on {self.dataset_var.get()} ...")
        self.root.update_idletasks()

        try:
            results = predict_all_models(url, dataset_key)
            verdict, votes = consensus_verdict(results)
        except PredictionError as exc:
            self._show_error("Cannot compare models", str(exc))
            return
        except Exception as exc:
            self._show_error(
                "Unexpected error",
                f"{type(exc).__name__}: {exc}\n\n"
                "Run `.\\venv\\Scripts\\python.exe src\\validate_system.py` to check the installation.",
            )
            return

        self._show_comparison(results, verdict, votes)
        self._set_status(
            f"Compared all four models at {datetime.now().strftime('%H:%M:%S')} "
            f"for {DATASETS[dataset_key]}."
        )

    def _show_comparison(
        self,
        results: list[PredictionResult],
        verdict: str,
        votes: int,
    ) -> None:
        colour = {
            "PHISHING": RED,
            "LEGITIMATE": GREEN,
            "NEEDS REVIEW": AMBER,
        }.get(verdict, GREY)

        probabilities = [r.phishing_probability for r in results]
        scores = [r.risk_score for r in results]
        tiers = [r.risk_tier for r in results]
        highest_tier = max(tiers, key=self._tier_rank)

        self.verdict_var.set(verdict)
        self.verdict_label.configure(fg=colour)
        self.prob_var.set(
            f"{min(probabilities) * 100:.2f}% - {max(probabilities) * 100:.2f}%"
        )
        self.risk_var.set(f"{min(scores):.2f} - {max(scores):.2f} / 100")
        self.tier_var.set(
            highest_tier if len(set(tiers)) == 1 else f"Mixed ({highest_tier} max)"
        )
        self.tier_value_label.configure(foreground=self._tier_colour(highest_tier))

        lines = [
            (
                f"Dataset: {results[0].dataset} | {len(results)} models | "
                "3-4 = PHISHING, 0-1 = LEGITIMATE, 2 = NEEDS REVIEW"
            ),
            "",
            f"{'Model':<20s} {'Verdict':<14s} {'Probability':>12s} {'Risk':>8s}  Tier",
            "-" * 74,
        ]
        for result in results:
            lines.append(
                f"{result.model_name:<20s} {result.verdict:<14s} "
                f"{result.phishing_probability * 100:>11.2f}% "
                f"{result.risk_score:>7.2f}  {result.risk_tier}"
            )
        lines.append("")
        lines.append(
            f"Consensus: {verdict} ({votes}/{len(results)} models say phishing)"
        )
        if verdict == "NEEDS REVIEW":
            lines.append(
                "The models disagree. Do not treat this URL as definitely safe "
                "or definitely phishing; verify it manually."
            )
        self._set_text(self.signals_text, "\n".join(lines))

        warnings = []
        if verdict == "NEEDS REVIEW":
            warnings.append(
                "Split vote: the models disagree, so verify this URL manually."
            )
        if results[0].dataset_key == "phishbd":
            parsed_path = urlparse(results[0].url).path.strip("/")
            if parsed_path:
                warnings.append(
                    "PhishBD benign URLs are mostly bare domains; prefer PhiUSIIL for paths."
                )
        self.warnings_label.configure(
            text=("Note: " + " ".join(warnings)) if warnings else "",
            foreground=AMBER,
        )

    def _show_result(self, result: PredictionResult) -> None:
        if result.is_phishing:
            verdict = "PHISHING"
            colour = RED
        else:
            verdict = "LEGITIMATE"
            colour = GREEN

        self.verdict_var.set(verdict)
        self.verdict_label.configure(fg=colour)
        self.prob_var.set(f"{result.phishing_probability * 100:.2f}%")
        self.risk_var.set(f"{result.risk_score:.2f} / 100")
        self.tier_var.set(result.risk_tier)
        self.tier_value_label.configure(foreground=self._tier_colour(result.risk_tier))

        lines = []
        for name, value, deviation in result.top_signals:
            lines.append(f"- {name:<28s} value = {value:>10.4f}   |z| = {deviation:6.2f}")
        if not lines:
            lines.append("No signal details available for this model.")
        self._set_text(self.signals_text, "\n".join(lines))

        warnings = list(result.warnings)
        if result.dataset_key == "phishbd":
            parsed_path = urlparse(result.url).path.strip("/")
            if parsed_path:
                warnings.append(
                    "PhishBD benign URLs are mostly bare domains; prefer PhiUSIIL for paths."
                )
        self.warnings_label.configure(
            text=("Note: " + " ".join(warnings)) if warnings else "",
            foreground=AMBER,
        )

    def _clear_result_display(self) -> None:
        self.verdict_var.set("No URL checked yet")
        self.verdict_label.configure(fg=GREY)
        self.prob_var.set("-")
        self.risk_var.set("-")
        self.tier_var.set("-")
        self.tier_value_label.configure(foreground=GREY)
        self._set_text(self.signals_text, "")
        self.warnings_label.configure(text="")

    TIER_ORDER = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}

    @classmethod
    def _tier_rank(cls, tier: str) -> int:
        return cls.TIER_ORDER.get(tier, -1)

    @staticmethod
    def _tier_colour(tier: str) -> str:
        return {
            "Low": GREEN,
            "Medium": AMBER,
            "High": "#c05600",
            "Critical": RED,
        }.get(tier, GREY)

    def _set_text(self, widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _set_status(self, message: str) -> None:
        self.status_var.set(message)

    def _show_error(self, title: str, message: str) -> None:
        self._set_status(f"Error: {title}")
        messagebox.showerror(title, message, parent=self.root)


def main() -> None:
    root = tk.Tk()
    PhishingDetectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
