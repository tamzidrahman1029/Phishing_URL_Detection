from __future__ import annotations

from predictor import risk_tier_for
from url_features import (
    COMMON_FEATURES,
    PHISHBD_FEATURES,
    PHIUSIIL_FEATURES,
    extract_common_features,
    extract_features_for_dataset,
    extract_phishbd_features,
    extract_phiusiil_features,
)


def extract_all_possible_features(raw_url: str) -> dict:
    return extract_phishbd_features(raw_url)


def get_risk_tier(score: float) -> str:
    return risk_tier_for(float(score))


def main() -> None:
    examples = [
        "https://www.google.com",
        "http://nagad-bonus-free-claim.top/login/verify.php",
    ]
    for url in examples:
        print(f"\nURL: {url}")
        print(f"  PhishBD features : {len(PHISHBD_FEATURES)}")
        print(f"  PhiUSIIL features: {len(PHIUSIIL_FEATURES)}")
        print(f"  Common features  : {len(COMMON_FEATURES)}")
        print(f"  PhishBD sample   : {extract_phishbd_features(url)}")
        print(f"  PhiUSIIL sample  : {extract_phiusiil_features(url)}")
        print(f"  Common sample    : {extract_common_features(url)}")
    _ = extract_features_for_dataset


if __name__ == "__main__":
    main()
