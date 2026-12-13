from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from functools import lru_cache
from urllib.parse import parse_qs, urlparse

try:
    from rapidfuzz.distance import Levenshtein as _RapidLevenshtein
except Exception:
    _RapidLevenshtein = None



PHISHBD_FEATURES = [
    "url_length", "domain_length", "subdomain_length", "path_length",
    "query_length", "dot_count", "hyphen_count", "underscore_count",
    "slash_count", "at_count", "eq_count", "amp_count", "percent_count",
    "digit_count", "letter_count", "special_char_count", "subdomain_count",
    "path_depth", "query_param_count", "tld_length", "digit_ratio",
    "letter_ratio", "entropy_url", "entropy_domain", "entropy_subdomain",
    "cv_ratio_url", "cv_ratio_domain", "longest_consonant_run", "token_count",
    "avg_token_length", "max_token_length", "numeric_token_count",
    "min_brand_edit_distance", "digit_substitution_score", "tld_count_in_url",
    "consec_digits_domain", "new_path_token_entropy",
    "new_domain_vowel_ratio", "new_query_key_count", "new_susp_word_count",
    "new_url_digit_letter_ratio", "has_ip", "is_https", "has_at",
    "has_double_slash", "has_port", "is_shortened", "has_http_in_domain",
    "has_suspicious_words", "domain_has_digit", "domain_has_hyphen",
    "has_fragment", "has_repeated_tokens", "bd_brand_in_url",
    "bd_brand_in_sub_not_domain", "bd_brand_in_path_not_domain",
    "bd_gov_keyword", "is_free_tld", "is_bd_tld", "bd_brand_free_tld",
    "is_typosquatting", "has_repeated_chars", "has_punycode",
    "has_redirect_param", "has_base64", "multiple_tlds", "has_hex_encoding",
    "has_login_path", "new_tld_is_bd", "new_brand_in_query",
    "new_has_encoded_chars", "new_path_has_exe", "new_subdomain_is_ip_like",
]

PHIUSIIL_FEATURES = [
    "url_length", "has_ip_address", "dot_count", "https_flag", "url_entropy",
    "token_count", "subdomain_count", "query_param_count", "tld_length",
    "path_length", "has_hyphen_in_domain", "number_of_digits",
    "tld_popularity", "suspicious_file_extension", "domain_name_length",
    "percentage_numeric_chars",
]

COMMON_FEATURES = [
    "url_length", "domain_length", "dot_count", "hyphen_count",
    "special_char_count", "is_https", "has_ip", "subdomain_count",
    "path_length", "query_param_count", "tld_length", "digit_count",
    "has_suspicious_words",
]

DATASET_SCHEMAS = {
    "phishbd": PHISHBD_FEATURES,
    "phiusiil": PHIUSIIL_FEATURES,
}

FEATURE_SCHEMA_VERSION = "canonical-v1"



MULTI_LABEL_SUFFIXES = {
    "com.br", "co.uk", "com.pl", "com.au", "co.jp", "net.pl", "co.za",
    "gov.bd", "com.ar", "com.tr", "co.kr", "co.in", "com.cn", "com.ua",
    "gov.in", "org.pl", "com.kz", "com.mx", "com.tw", "org.uk", "com.bd",
    "co.il", "co.nz", "co.id", "edu.cn", "gov.cn", "ac.uk", "ac.id",
    "or.jp", "com.co", "go.id", "com.vn", "net.au", "gov.uk", "ac.bd",
    "ac.in", "ne.jp", "io.vn", "org.br", "org.au", "ac.jp", "net.br",
    "go.th", "com.pk", "co.th", "com.hk", "gov.br", "lg.jp", "com.my",
    "co.ke", "gov.au", "go.jp", "com.pe", "com.ng", "edu.bd", "nic.in",
    "gob.mx", "org.in", "gov.tr", "gov.my", "or.kr", "com.py", "com.sg",
    "edu.au", "in.ua", "gob.pe", "edu.br", "pro.br", "gov.tw", "net.id",
    "edu.pl", "edu.ph", "com.ph", "gov.np", "com.uy", "edu.vn", "gouv.fr",
    "ac.th", "com.do", "edu.ar", "edu.pk", "org.cn", "edu.tr", "sch.id",
    "com.np", "gov.ua", "edu.mx", "ac.ir", "co.ao", "gov.pk", "net.ua",
    "com.ve", "gov.vn", "co.mz", "gov.ph", "edu.tw", "edu.in", "net.cn",
    "jus.br", "com.ec", "gov.sg", "com.kh", "com.gt", "org.tw", "gov.ar",
    "or.id", "com.sa", "gov.za", "gov.co", "org.tr", "com.bo", "edu.pe",
    "edu.ng", "com.cy", "gob.es", "web.id", "pr.gov.br", "gob.ec", "vn.ua",
    "mus.br", "org.hk", "com.sv", "go.kr", "gov.ma", "gov.ng", "co.tz",
    "ac.kr", "gov.it", "net.vn", "org.nz", "mg.gov.br", "org.il", "net.co",
    "nhs.uk", "ed.jp", "gob.ar", "com.kw", "com.gh", "net.tr", "com.mt",
    "gob.cl", "edu.my", "edu.co", "sp.gov.br", "edu.sa", "org.ua", "edu.ec",
    "bet.ar", "gov.sa", "com.pt", "edu.bo", "net.nz", "desa.id", "sc.gov.br",
    "gov.py", "org.pk", "co.bw", "ad.jp", "org.za", "org.co", "org.ar",
    "gov.gr", "gov.pl", "com.mk", "police.uk", "net.uk", "com.hn", "in.th",
    "co.at", "co.zw", "gov.ae", "net.tw", "com.es", "co.zm", "ac.ke",
    "org.mx", "gov.et", "go.gov.br", "edu.hk", "gv.at", "go.cr", "ac.zw",
    "net.in", "com.mm", "org.ve", "com.kg", "co.ma", "res.in", "gov.lk",
    "edu.py", "co.ls", "com.hr", "gob.gt", "gov.eg", "com.ni", "gov.ge",
    "gc.ca", "com.pa", "edu.eg", "org.bd", "gov.pt", "gob.bo", "org.my",
    "net.sa", "com.ly", "org.np", "com.fj", "com.lb", "com.qa", "gov.mm",
    "bel.tr", "ac.at", "edu.kz", "ac.nz", "gov.by", "gov.hk", "com.ps",
    "com.eg", "gov.az", "gov.ly", "org.rw", "com.jm", "ne.kr", "co.ug",
    "gov.qa", "net.gr", "gov.om", "edu.gh", "com.na", "co.ve", "gov.cl",
    "com.ai", "k12.tr", "co.uz", "ac.mz", "gov.bn", "net.qa", "edu.cv",
    "gov.bt", "gov.gh", "ac.ma", "org.ec", "com.ag", "com.gr", "com.bn",
    "mil.br", "md.us", "int.in", "go.ug", "com.nf", "com.im", "mil.ec",
    "ac.lk", "edu.to", "gob.sv", "com.bz", "com.af", "mil.id", "org.et",
    "edu.ni", "edu.jo", "com.cm", "gov.il", "co.ck", "org.kz", "gov.af",
    "gov.iq", "gov.mo", "tur.ar", "gub.uy", "co.me", "com.ye", "com.cu",
    "org.vn", "gov.dm", "re.kr", "edu.ua", "com.mg", "com.pr", "nat.tn",
    "edu.mo", "com.om", "qc.ca", "com.et", "gov.kw", "edu.do", "gov.so",
    "net.mx", "ac.tz", "bank.in", "mil.bd", "com.ee", "edu.ee", "ac.ae",
    "com.am", "edu.sg", "ac.cn", "edu.ge", "gov.lv", "co.cr", "asn.au",
    "ac.za", "mil.nz", "net.hk", "edu.lb", "com.pg", "ac.gov.br", "com.tm",
    "edu.it", "edu.np", "gob.do", "edu.gt", "org.bo", "gov.kg",
}

FREE_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "top", "xyz", "club", "vip", "buzz",
    "fun", "icu", "info", "live", "online", "site", "work", "click", "pw",
    "cyou", "sbs", "cfd", "shop", "store", "space", "life", "world",
}

POPULAR_TLDS = {
    "com", "net", "org", "edu", "gov", "mil", "int", "co", "uk", "us",
    "de", "fr", "it", "nl", "eu", "ca", "au", "in", "br", "jp", "kr",
    "cn", "ru", "pl", "es", "se", "no", "fi", "dk", "ch", "at", "be",
    "cz", "gr", "hu", "ie", "pt", "ro", "tr", "ua", "za", "mx", "ar",
    "cl", "pe", "ve", "id", "my", "ph", "sg", "th", "vn", "pk", "bd",
    "info", "biz", "io", "ai", "app", "dev", "me", "tv", "cc", "ws",
}

SHORTENER_DOMAINS = {
    "bit.ly", "bit.do", "t.co", "tinyurl.com", "tiny.cc", "goo.gl", "ow.ly",
    "is.gd", "buff.ly", "cutt.ly", "rebrand.ly", "t.ly", "shorturl.at",
    "rb.gy", "shorte.st", "adf.ly", "bl.ink", "lnkd.in", "s.id", "v.gd",
    "clck.ru", "short.link", "qr.ae", "x.co", "po.st", "soo.gd", "trib.al",
}

SUSPICIOUS_WORDS = {
    "login", "signin", "sign-in", "logon", "verify", "verification",
    "account", "update", "secure", "security", "banking", "confirm",
    "confirmation", "password", "passwd", "reset", "recover", "unlock",
    "suspended", "urgent", "alert", "warning", "free", "bonus", "claim",
    "prize", "gift", "reward", "winner", "invoice", "refund", "payment",
    "wallet", "support", "helpdesk", "authenticate", "authorize",
    "validation", "validate", "webscr", "cmd", "dispatch", "session",
}

BRANDS = {
    "google", "gmail", "youtube", "facebook", "instagram", "whatsapp",
    "twitter", "linkedin", "microsoft", "outlook", "office", "apple",
    "icloud", "amazon", "netflix", "paypal", "stripe", "shopify", "dropbox",
    "wordpress", "github", "gitlab", "yahoo", "telegram", "binance",
    "coinbase", "metamask", "trustwallet", "steam", "adobe", "spotify",
    "tiktok", "snapchat", "reddit", "pinterest", "ebay", "alibaba",
    "dhl", "fedex", "ups", "usps",
    "bkash", "nagad", "rocket", "upay", "surecash", "mcash", "dbbl",
    "bracbank", "brac", "mtb", "nrb", "citybank", "primebank", "banglalink",
    "grameenphone", "teletalk", "robi", "bangladesh", "gov",
}

BD_BRANDS = {
    "bkash", "nagad", "rocket", "dbbl", "brac", "bracbank", "mtb", "robi",
    "upay", "surecash", "nrb", "primebank", "citybank", "banglalink",
    "grameenphone", "teletalk", "mcash", "bangladesh",
}

EXECUTABLE_EXTENSIONS = {".exe", ".zip", ".rar", ".apk", ".scr", ".bat",
                         ".cmd", ".msi", ".jar", ".vbs", ".ps1", ".dll"}

REDIRECT_KEYS = {"url", "next", "redirect", "redirect_uri", "target",
                 "return", "return_url", "continue", "dest", "destination"}

LEET_DIGITS = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"}

URL_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
TOKEN_RE = re.compile(r"[^A-Za-z0-9]+")
BASE64_RE = re.compile(r"[A-Za-z0-9+/]{20,}={0,2}")
HEX_ESCAPE_RE = re.compile(r"%[0-9A-Fa-f]{2}")
REPEATED_CHARS_RE = re.compile(r"(.)\1\1")
DASHED_IP_RE = re.compile(r"^\d{1,3}(?:-\d{1,3}){3}$")
DIGIT_RUN_RE = re.compile(r"\d{2,}")



def _entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    counts = Counter(text)
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))


def _token_entropy(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    n = len(tokens)
    counts = Counter(tokens)
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))


def _consonant_vowel(text: str) -> tuple[int, int]:
    consonants = sum(1 for c in text if c.isalpha() and c.lower() not in "aeiou")
    vowels = sum(1 for c in text if c.lower() in "aeiou")
    return consonants, vowels


def _cv_ratio(text: str) -> float:
    consonants, vowels = _consonant_vowel(text)
    if vowels:
        return consonants / vowels
    return 1.0 if consonants else 0.0


def _longest_consonant_run(text: str) -> int:
    best = current = 0
    for ch in text:
        if ch.isalpha() and ch.lower() not in "aeiou":
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


@lru_cache(maxsize=200_000)
def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if _RapidLevenshtein is not None:
        return int(_RapidLevenshtein.distance(a, b))
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _min_brand_distance(domain: str) -> int:
    if not domain:
        return max((len(b) for b in BRANDS), default=0)
    return min(_levenshtein(domain, brand) for brand in BRANDS)


def _split_host_and_port(raw: str) -> tuple[str, int | None, bool]:
    authority = raw.split("://", 1)[-1]
    authority = re.split(r"[/?#]", authority, 1)[0]
    if "@" in authority:
        authority = authority.rsplit("@", 1)[1]

    port = None
    host = authority
    if authority.startswith("["):
        end = authority.find("]")
        if end != -1:
            host = authority[: end + 1]
            rest = authority[end + 1:]
            if rest.startswith(":") and rest[1:].isdigit():
                port = int(rest[1:])
    elif authority.count(":") == 1:
        candidate_host, candidate_port = authority.rsplit(":", 1)
        if candidate_port.isdigit():
            host, port = candidate_host, int(candidate_port)

    host = host.strip(".").lower()
    host_is_ip = False
    try:
        ipaddress.ip_address(host.strip("[]"))
        host_is_ip = True
    except ValueError:
        host_is_ip = False
    return host, port, host_is_ip


HOST_RE = re.compile(r"^[a-z0-9._~\-]+$")


def _split_suffix_and_domain(host: str, host_is_ip: bool) -> tuple[str, str, list[str]]:
    if not host or host_is_ip:
        return "", host, []
    if not HOST_RE.fullmatch(host):
        return "", host, []
    labels = [label for label in host.split(".") if label]
    if not labels:
        return "", "", []
    suffix_labels = [labels[-1]]
    for size in range(min(4, len(labels)), 1, -1):
        candidate = ".".join(labels[-size:])
        if candidate in MULTI_LABEL_SUFFIXES:
            suffix_labels = labels[-size:]
            break
    suffix = ".".join(suffix_labels)
    remainder = labels[: len(labels) - len(suffix_labels)]
    domain = remainder[-1] if remainder else ""
    subdomains = remainder[:-1] if remainder else []
    if subdomains and subdomains[0] == "www":
        subdomains = subdomains[1:]
    return suffix, domain, subdomains


class ParsedURL:

    __slots__ = ("raw", "parse_url", "scheme", "host", "host_orig", "port",
                 "host_is_ip", "path", "query", "fragment", "suffix", "domain",
                 "subdomains", "tokens")

    def __init__(self, raw_url: str):
        raw = str(raw_url or "").strip()
        self.raw = raw
        has_scheme = bool(URL_RE.match(raw))
        parse_url = raw if has_scheme else "http://" + raw
        parsed = urlparse(parse_url)
        host, port, host_is_ip = _split_host_and_port(parse_url)
        suffix, domain, subdomains = _split_suffix_and_domain(host, host_is_ip)

        self.parse_url = parse_url
        self.scheme = parsed.scheme.lower() if has_scheme else ""
        self.host = host
        self.host_orig = host
        self.port = port
        self.host_is_ip = host_is_ip
        self.path = parsed.path or ""
        self.query = parsed.query or ""
        self.fragment = parsed.fragment or ""
        self.suffix = suffix
        self.domain = domain
        self.subdomains = subdomains
        self.tokens = [t for t in re.split(r"[./?=&_-]", raw) if t]

    @property
    def canonical_host_for_lookup(self) -> str:
        return ".".join([*self.subdomains, self.domain, self.suffix]) if self.suffix else self.host


def parse_url(raw_url: str) -> ParsedURL:
    return ParsedURL(raw_url)



def _base_features(p: ParsedURL) -> dict:
    raw = p.raw
    length = len(raw)
    digits = sum(c.isdigit() for c in raw)
    letters = sum(c.isalpha() for c in raw)
    specials = sum(not c.isalnum() for c in raw)
    query_keys = list(parse_qs(p.query, keep_blank_values=True).keys())
    lower = raw.lower()

    tld_pattern = "|".join(sorted(POPULAR_TLDS, key=len, reverse=True))
    tld_count = len(re.findall(r"\.(?:" + tld_pattern + r")(?=[./?&#:]|$)", lower))

    domain_digits = sum(c.isdigit() for c in p.domain)
    domain_vowels = sum(c in "aeiou" for c in p.domain)
    domain_letters = sum(c.isalpha() for c in p.domain)
    path_tokens = [t.lower() for t in TOKEN_RE.split(p.path) if t]

    www_prefix = int(p.host.startswith("www.") and p.host.count(".") >= 2)

    suspicious_hits = sorted({w for w in SUSPICIOUS_WORDS if w in lower})
    bd_in_url = sorted({b for b in BD_BRANDS if b in lower})
    bd_in_sub = sorted({b for b in BD_BRANDS if any(b in s for s in p.subdomains)})
    bd_in_path = sorted({b for b in BD_BRANDS if b in p.path.lower()})
    bd_in_domain = {b for b in BD_BRANDS if b in p.domain}

    brand_distance = _min_brand_distance(p.domain)
    lower_domain = p.domain.lower()

    features = {
        "url_length": length,
        "domain_length": len(p.domain),
        "subdomain_length": sum(len(s) for s in p.subdomains),
        "path_length": len(p.path),
        "query_length": len(p.query),
        "dot_count": raw.count(".") - www_prefix,
        "hyphen_count": raw.count("-"),
        "underscore_count": raw.count("_"),
        "slash_count": raw.count("/"),
        "at_count": raw.count("@"),
        "eq_count": raw.count("="),
        "amp_count": raw.count("&"),
        "percent_count": raw.count("%"),
        "digit_count": digits,
        "letter_count": letters,
        "special_char_count": specials,
        "subdomain_count": len(p.subdomains),
        "path_depth": len([x for x in p.path.split("/") if x]),
        "query_param_count": len(query_keys),
        "tld_length": len(p.suffix),

        "digit_ratio": digits / length if length else 0.0,
        "letter_ratio": letters / length if length else 0.0,
        "entropy_url": _entropy(raw),
        "entropy_domain": _entropy(p.domain),
        "entropy_subdomain": _entropy(".".join(p.subdomains)),
        "cv_ratio_url": _cv_ratio(raw),
        "cv_ratio_domain": _cv_ratio(p.domain),
        "longest_consonant_run": _longest_consonant_run(p.domain),
        "token_count": len(p.tokens),
        "avg_token_length": (sum(len(t) for t in p.tokens) / len(p.tokens)) if p.tokens else 0.0,
        "max_token_length": max((len(t) for t in p.tokens), default=0),
        "numeric_token_count": sum(any(c.isdigit() for c in t) for t in p.tokens),

        "min_brand_edit_distance": brand_distance,
        "digit_substitution_score": sum(1 for c in lower_domain if c in LEET_DIGITS),
        "tld_count_in_url": tld_count,
        "consec_digits_domain": int(bool(DIGIT_RUN_RE.search(p.domain))),
        "new_path_token_entropy": _token_entropy(path_tokens),
        "new_domain_vowel_ratio": (domain_vowels / len(p.domain)) if p.domain else 0.0,
        "new_query_key_count": len(query_keys),
        "new_susp_word_count": len(suspicious_hits),
        "new_url_digit_letter_ratio": (digits / letters) if letters else 0.0,

        "has_ip": int(p.host_is_ip),
        "is_https": int(p.scheme == "https"),
        "has_at": int("@" in raw),
        "has_double_slash": int("//" in (raw.split("://", 1)[1] if "://" in raw else raw)),
        "has_port": int(p.port is not None),
        "is_shortened": int(p.host in SHORTENER_DOMAINS or p.domain + "." + p.suffix in SHORTENER_DOMAINS),
        "has_http_in_domain": int("http" in p.host),
        "has_suspicious_words": int(bool(suspicious_hits)),
        "domain_has_digit": int(any(c.isdigit() for c in p.domain)),
        "domain_has_hyphen": int("-" in p.domain),
        "has_fragment": int(bool(p.fragment)),
        "has_repeated_tokens": int(len(p.tokens) != len({t.lower() for t in p.tokens})),
        "bd_brand_in_url": int(bool(bd_in_url)),
        "bd_brand_in_sub_not_domain": int(bool(bd_in_sub) and not bool(bd_in_domain)),
        "bd_brand_in_path_not_domain": int(bool(bd_in_path) and not bool(bd_in_domain)),
        "bd_gov_keyword": int(any(k in lower for k in ("gov", "bangladesh", "dhaka"))),
        "is_free_tld": int(p.suffix in FREE_TLDS),
        "is_bd_tld": int(p.suffix == "bd" or p.suffix.endswith(".bd") or p.host.endswith(".bd")),
        "bd_brand_free_tld": int(bool(bd_in_url) and p.suffix in FREE_TLDS),
        "is_typosquatting": int(brand_distance in (1, 2)),
        "has_repeated_chars": int(bool(REPEATED_CHARS_RE.search(lower))),
        "has_punycode": int("xn--" in lower),
        "has_redirect_param": int(any(k in REDIRECT_KEYS for k in query_keys)),
        "has_base64": int(bool(BASE64_RE.search(p.path + "?" + p.query))),
        "multiple_tlds": int(tld_count > 1),
        "has_hex_encoding": int(bool(HEX_ESCAPE_RE.search(raw))),
        "has_login_path": int(any(w in p.path.lower() for w in ("login", "signin", "sign-in", "verify", "auth", "account"))),
        "new_tld_is_bd": int(p.suffix == "bd" or p.suffix.endswith(".bd")),
        "new_brand_in_query": int(any(b in p.query.lower() for b in BRANDS)),
        "new_has_encoded_chars": int("%" in raw),
        "new_path_has_exe": int(any(p.path.lower().endswith(ext) or ext in p.path.lower() for ext in EXECUTABLE_EXTENSIONS)),
        "new_subdomain_is_ip_like": int(any(DASHED_IP_RE.match(s) or _is_ip_literal(s) for s in p.subdomains)),
    }

    features["_domain_letters"] = domain_letters
    features["_domain_digits"] = domain_digits
    return features


def _is_ip_literal(text: str) -> bool:
    try:
        ipaddress.ip_address(text)
        return True
    except ValueError:
        return False



def extract_phishbd_features(raw_url: str) -> dict:
    parsed = parse_url(raw_url)
    features = _base_features(parsed)
    return {name: float(features[name]) for name in PHISHBD_FEATURES}


def extract_phiusiil_features(raw_url: str) -> dict:
    raw = str(raw_url or "").strip()
    parsed = urlparse(raw)
    netloc = parsed.netloc
    labels = netloc.split(".")
    length = len(raw)
    digits = sum(ch.isdigit() for ch in raw)

    features = {
        "url_length": length,
        "has_ip_address": int(bool(re.search(r"\d{1,3}(?:\.\d{1,3}){3}", raw))),
        "dot_count": raw.count("."),
        "https_flag": int(parsed.scheme.lower() == "https"),
        "url_entropy": _entropy(raw),
        "token_count": len(re.split(r"[./?=&]", raw)),
        "subdomain_count": len(labels) - 2,
        "query_param_count": len(parsed.query.split("&")) if parsed.query else 1,
        "tld_length": len(labels[-1]),
        "path_length": len(parsed.path),
        "has_hyphen_in_domain": int("-" in netloc),
        "number_of_digits": digits,
        "tld_popularity": int(labels[-1].lower() in {"com", "org", "net", "edu", "gov"}),
        "suspicious_file_extension": int(
            raw.lower().split("?")[0].split("#")[0].endswith(
                ("exe", "zip", "bin", "apk", "cmd", "js")
            )
        ),
        "domain_name_length": len(labels[-2]) if len(labels) >= 2 else 0,
        "percentage_numeric_chars": (digits / length * 100.0) if length else 0.0,
    }
    return {name: float(features[name]) for name in PHIUSIIL_FEATURES}


def extract_common_features(raw_url: str) -> dict:
    parsed = parse_url(raw_url)
    base = _base_features(parsed)
    return {name: float(base[name]) for name in COMMON_FEATURES}


def extract_features_for_dataset(dataset_key: str, raw_url: str) -> dict:
    key = str(dataset_key).lower()
    if key == "phishbd":
        return extract_phishbd_features(raw_url)
    if key == "phiusiil":
        return extract_phiusiil_features(raw_url)
    raise ValueError(f"Unknown dataset key: {dataset_key!r}. Expected 'phishbd' or 'phiusiil'.")


def extract_all_possible_features(raw_url: str) -> dict:
    return extract_phishbd_features(raw_url)


def validate_feature_dict(features: dict, schema: list[str], context: str = "") -> None:
    import math as _math

    missing = [name for name in schema if name not in features]
    extra = [name for name in features if name not in schema and not name.startswith("_")]
    if missing:
        raise ValueError(f"Missing features{f' ({context})' if context else ''}: {missing}")
    if extra:
        raise ValueError(f"Unexpected features{f' ({context})' if context else ''}: {extra}")
    bad = [name for name in schema if not isinstance(features[name], (int, float)) or not _math.isfinite(float(features[name]))]
    if bad:
        raise ValueError(f"Non-finite feature values{f' ({context})' if context else ''}: {bad}")
