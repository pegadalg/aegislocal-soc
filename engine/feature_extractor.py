"""Heuristic feature extraction for offline phishing detection.

Extracts URLs, raw IP hosts, URL shorteners, punycode homographs, high-risk TLDs,
corporate/Brazilian brand typosquatting, urgency/coercion triggers, and
credential/financial solicitation patterns across English and Portuguese (PT-BR).
"""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Dict, List, Set, Tuple
from urllib.parse import urlparse


# Major global tech/financial/corporate domains + common Brazilian domains
PROTECTED_DOMAINS: Dict[str, List[str]] = {
    "microsoft.com": ["microsoft", "office365", "outlook", "sharepoint", "onedrive"],
    "google.com": ["google", "gmail", "googleworkspace"],
    "linkedin.com": ["linkedin"],
    "github.com": ["github"],
    "aws.amazon.com": ["amazon", "aws"],
    "gov.br": ["govbr", "gov-br", "receitafazenda"],
    "itau.com.br": ["itau", "itaubanco"],
    "nubank.com.br": ["nubank", "nuconta"],
    "bradesco.com.br": ["bradesco"],
    "bb.com.br": ["bancodobrasil"],
    "santander.com.br": ["santander"],
    "caixa.gov.br": ["caixa", "caixaeconomica"],
    "correios.com.br": ["correios"],
    "mercadolivre.com.br": ["mercadolivre", "mercadopago"],
    "apple.com": ["apple", "icloud"],
    "paypal.com": ["paypal"],
    "docusign.com": ["docusign"],
    "okta.com": ["okta"],
    "dropbox.com": ["dropbox"],
    "salesforce.com": ["salesforce"],
}

URL_SHORTENERS: Set[str] = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "rb.gy",
    "cutt.ly",
    "shorturl.at",
    "tiny.cc",
    "rebrand.ly",
    "bl.ink",
    "lnkd.in",
    "s.id",
    "encurtador.com.br",
    "migre.me",
    "shrtco.de",
    "bitly.com",
}

SUSPICIOUS_TLDS: Set[str] = {
    "xyz",
    "top",
    "click",
    "tk",
    "ml",
    "ga",
    "cf",
    "gq",
    "work",
    "zip",
    "mov",
    "loan",
    "buzz",
    "rest",
    "cam",
    "icu",
    "cfd",
    "sbs",
}

# Bilingual urgency & coercion triggers (EN + PT-BR)
URGENCY_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\b(?:urgent|urgently|immediate action|immediately|asap|right away)\b", re.I),
    re.compile(r"\b(?:within 24 hours|within 48 hours|before \d+\s*(?:am|pm)|today only|final notice|last warning)\b", re.I),
    re.compile(r"\b(?:account\s+(?:will be\s+)?(?:suspended|locked|terminated|deactivated|disabled)|permanent suspension|loss of access)\b", re.I),
    re.compile(r"\b(?:keep this confidential|cannot take calls|in a board meeting|incur penalties)\b", re.I),
    re.compile(r"\b(?:urgente|urgência|ação imediata|imediatamente|agora mesmo|prazo final|último aviso)\b", re.I),
    re.compile(r"\b(?:em até 24 horas|em 24 horas|ainda hoje|hoje até \d+h|evitar multa|evitar o bloqueio)\b", re.I),
    re.compile(r"\b(?:conta\s+(?:será\s+)?(?:suspensa|bloqueada|cancelada|desativada)|bloqueio imediato|suspensão de conta|acesso.*suspenso)\b", re.I),
    re.compile(r"\b(?:trate com sigilo|não posso atender|reunião de conselho|máxima urgência)\b", re.I),
]

# Bilingual credential / MFA harvesting triggers (EN + PT-BR)
CREDENTIAL_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\b(?:verify your password|confirm your credentials|reset your password|re-?authenticate|update your password)\b", re.I),
    re.compile(r"\b(?:mfa token|2fa code|one-time password|otp code|sso account|sign-?in credentials|log ?in immediately)\b", re.I),
    re.compile(r"\b(?:valide sua senha|confirme suas credenciais|redefinir sua senha|atualize sua senha|reative seu token)\b", re.I),
    re.compile(r"\b(?:token mfa|código mfa|código de verificação|acesso corporativo|dados de login|confirmar acesso)\b", re.I),
]

# Negation contexts where legitimate IT notices remind users NOT to share passwords
NEGATION_CONTEXT_RE = re.compile(
    r"\b(?:never ask|will not ask|won't ask|do not share|don't share|no action is required|"
    r"nunca solicita|não solicita|jamais pedirá|jamais solicita|nenhuma ação é necessária)\b",
    re.I,
)

# Bilingual financial / payment solicitation triggers (EN + PT-BR)
FINANCIAL_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\b(?:wire transfer|bank routing|urgent\s+(?:vendor\s+)?invoice|payment is released|gift cards?|crypto wallet|bank details)\b", re.I),
    re.compile(r"\b(?:overdue invoice|remittance advice|billing suspended|update payment method)\b", re.I),
    re.compile(r"\b(?:pagamento via pix|transferência bancária|boleto atualizado|dados bancários|fatura urgente|fatura de fornecedor)\b", re.I),
    re.compile(r"\b(?:chave pix|fatura em aberto|pagamento for compensado|cobrança pendente|regularização de cpf)\b", re.I),
]

# URL matcher supporting standard and slightly defanged URLs
URL_REGEX = re.compile(
    r"(?:(?:https?|hxxps?)://|www\.)[^\s<>\"'\)\]]+",
    re.IGNORECASE,
)

VECTOR_WEIGHTS: Dict[str, int] = {
    "raw_ip_url": 35,
    "punycode_homograph": 35,
    "typosquatting": 38,
    "url_shortener": 22,
    "suspicious_tld": 16,
    "credential_harvesting": 25,
    "financial_request": 24,
    "urgency_coercion": 18,
}


@dataclass
class ThreatVectorMatch:
    """Single triggered heuristic threat vector with evidence tokens."""

    code: str
    weight: int
    evidence: List[str] = field(default_factory=list)


@dataclass
class ExtractionResult:
    """Structured output of heuristic feature analysis."""

    urls: List[str]
    defanged_urls: List[str]
    vectors: List[ThreatVectorMatch]
    heuristic_score: int
    raw_ip_hosts: List[str] = field(default_factory=list)
    shortener_hosts: List[str] = field(default_factory=list)
    typosquat_matches: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def vector_codes(self) -> List[str]:
        return [v.code for v in self.vectors]


def defang_url(url: str) -> str:
    """Defang a URL so it can be displayed safely without accidental clicks."""
    safe = re.sub(r"^http", "hxxp", url, flags=re.IGNORECASE)
    return safe.replace(".", "[.]")


def _normalize_refang(raw_url: str) -> str:
    """Normalize defanged URLs and trailing punctuation for parsing."""
    cleaned = raw_url.rstrip(".,;:!?)'\"")
    cleaned = cleaned.replace("[.]", ".").replace("(.)", ".")
    cleaned = re.sub(r"^hxxp", "http", cleaned, flags=re.IGNORECASE)
    if cleaned.lower().startswith("www."):
        cleaned = "http://" + cleaned
    return cleaned


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def _normalize_homoglyphs(domain_part: str) -> str:
    """Normalize common leetspeak / visual homoglyph substitutions."""
    s = domain_part.lower()
    s = s.replace("rn", "m").replace("vv", "w")
    table = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a"})
    return s.translate(table)


def _extract_hostname(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def _is_raw_ip(host: str) -> bool:
    if not host:
        return False
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _is_official_domain(host: str, target_domain: str) -> bool:
    return host == target_domain or host.endswith("." + target_domain)


def _get_registrable_base(host: str) -> str:
    """Approximate registrable domain handling common multi-part ccTLDs like .com.br / .gov.br."""
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    if parts[-1] == "br" and parts[-2] in {"com", "gov", "org", "net", "edu", "mil"}:
        return ".".join(parts[-3:]) if len(parts) >= 3 else host
    if parts[-2:] == ["amazon", "com"] and len(parts) >= 3 and parts[-3] == "aws":
        return "aws.amazon.com"
    return ".".join(parts[-2:])


def _check_typosquatting(host: str) -> Tuple[bool, str]:
    """Detect lookalike or combosquatted domains against PROTECTED_DOMAINS.

    Returns (is_typosquat, matched_target_domain).
    """
    if not host or _is_raw_ip(host):
        return False, ""

    # If the host is an exact match or official subdomain of ANY protected domain, it is legitimate.
    for official in PROTECTED_DOMAINS:
        if _is_official_domain(host, official):
            return False, ""

    reg_domain = _get_registrable_base(host)
    norm_host = _normalize_homoglyphs(host)
    norm_reg = _normalize_homoglyphs(reg_domain)
    host_tokens = [tok for tok in re.split(r"[.-]+", norm_host) if tok]

    for target_domain, brand_stems in PROTECTED_DOMAINS.items():
        # 1. Domain-level string similarity (e.g., micros0ft.com vs microsoft.com, g0v.br vs gov.br)
        sim_raw = SequenceMatcher(None, reg_domain, target_domain).ratio()
        sim_norm = SequenceMatcher(None, norm_reg, target_domain).ratio()
        if max(sim_raw, sim_norm) >= 0.78:
            return True, target_domain

        # Special handling for gov.br lookalikes like gov-br-portal.com or portal-govbr.net
        if target_domain == "gov.br":
            if "gov-br" in norm_host or "govbr" in norm_host:
                return True, target_domain

        # 2. Brand combosquatting or single-label typosquatting (e.g., micros0ft-sso-verify.com, itau-seguro.net)
        for stem in brand_stems:
            if len(stem) >= 4 and stem in norm_host:
                return True, target_domain

            # Check individual domain tokens for 1-char edit / high similarity typosquatting
            if len(stem) >= 5:
                for token in host_tokens:
                    if len(token) >= 4 and SequenceMatcher(None, token, stem).ratio() >= 0.82:
                        return True, target_domain

    return False, ""


def _match_patterns_with_negation(
    text: str,
    patterns: List[re.Pattern[str]],
    check_negation: bool = False,
) -> List[str]:
    """Find unique matched phrases, skipping lines with explicit IT negation advisories."""
    matches: List[str] = []
    seen: Set[str] = set()

    lines = text.splitlines() or [text]
    for line in lines:
        if check_negation and NEGATION_CONTEXT_RE.search(line):
            continue
        for pat in patterns:
            for m in pat.finditer(line):
                phrase = m.group(0).strip()
                key = _strip_accents(phrase.lower())
                if key not in seen:
                    seen.add(key)
                    matches.append(phrase)
    return matches


def extract_features(text: str) -> ExtractionResult:
    """Run all offline heuristic extractors on raw message/URL text."""
    if not text or not text.strip():
        return ExtractionResult(urls=[], defanged_urls=[], vectors=[], heuristic_score=0)

    raw_urls = URL_REGEX.findall(text)
    normalized_urls: List[str] = []
    seen_urls: Set[str] = set()
    for raw in raw_urls:
        norm = _normalize_refang(raw)
        if norm not in seen_urls:
            seen_urls.add(norm)
            normalized_urls.append(norm)

    defanged_urls = [defang_url(u) for u in normalized_urls]

    raw_ip_hosts: List[str] = []
    shortener_hosts: List[str] = []
    typosquat_matches: List[Tuple[str, str]] = []
    punycode_hosts: List[str] = []
    suspicious_tld_hosts: List[str] = []

    for url in normalized_urls:
        host = _extract_hostname(url)
        if not host:
            continue

        if _is_raw_ip(host):
            if host not in raw_ip_hosts:
                raw_ip_hosts.append(host)
            continue

        if any(label.startswith("xn--") for label in host.split(".")):
            if host not in punycode_hosts:
                punycode_hosts.append(host)

        if host in URL_SHORTENERS or any(host.endswith("." + s) for s in URL_SHORTENERS):
            if host not in shortener_hosts:
                shortener_hosts.append(host)

        is_typo, target = _check_typosquatting(host)
        if is_typo:
            pair = (host, target)
            if pair not in typosquat_matches:
                typosquat_matches.append(pair)

        tld = host.rsplit(".", 1)[-1] if "." in host else ""
        if tld in SUSPICIOUS_TLDS and host not in suspicious_tld_hosts:
            suspicious_tld_hosts.append(host)

    vectors: List[ThreatVectorMatch] = []

    if raw_ip_hosts:
        vectors.append(
            ThreatVectorMatch(
                code="raw_ip_url",
                weight=VECTOR_WEIGHTS["raw_ip_url"],
                evidence=[h.replace(".", "[.]") for h in raw_ip_hosts],
            )
        )

    if punycode_hosts:
        vectors.append(
            ThreatVectorMatch(
                code="punycode_homograph",
                weight=VECTOR_WEIGHTS["punycode_homograph"],
                evidence=[h.replace(".", "[.]") for h in punycode_hosts],
            )
        )

    if typosquat_matches:
        vectors.append(
            ThreatVectorMatch(
                code="typosquatting",
                weight=VECTOR_WEIGHTS["typosquatting"],
                evidence=[f"{h.replace('.', '[.]')} ≈ {t}" for h, t in typosquat_matches],
            )
        )

    if shortener_hosts:
        vectors.append(
            ThreatVectorMatch(
                code="url_shortener",
                weight=VECTOR_WEIGHTS["url_shortener"],
                evidence=[h.replace(".", "[.]") for h in shortener_hosts],
            )
        )

    if suspicious_tld_hosts:
        vectors.append(
            ThreatVectorMatch(
                code="suspicious_tld",
                weight=VECTOR_WEIGHTS["suspicious_tld"],
                evidence=[h.replace(".", "[.]") for h in suspicious_tld_hosts],
            )
        )

    cred_hits = _match_patterns_with_negation(text, CREDENTIAL_PATTERNS, check_negation=True)
    if cred_hits:
        vectors.append(
            ThreatVectorMatch(
                code="credential_harvesting",
                weight=VECTOR_WEIGHTS["credential_harvesting"],
                evidence=cred_hits[:5],
            )
        )

    fin_hits = _match_patterns_with_negation(text, FINANCIAL_PATTERNS, check_negation=True)
    if fin_hits:
        vectors.append(
            ThreatVectorMatch(
                code="financial_request",
                weight=VECTOR_WEIGHTS["financial_request"],
                evidence=fin_hits[:5],
            )
        )

    urgency_hits = _match_patterns_with_negation(text, URGENCY_PATTERNS, check_negation=True)
    if urgency_hits:
        vectors.append(
            ThreatVectorMatch(
                code="urgency_coercion",
                weight=VECTOR_WEIGHTS["urgency_coercion"],
                evidence=urgency_hits[:5],
            )
        )

    raw_score = sum(v.weight for v in vectors)
    # Cap at 100
    heuristic_score = min(100, raw_score)

    return ExtractionResult(
        urls=normalized_urls,
        defanged_urls=defanged_urls,
        vectors=vectors,
        heuristic_score=heuristic_score,
        raw_ip_hosts=raw_ip_hosts,
        shortener_hosts=shortener_hosts,
        typosquat_matches=typosquat_matches,
    )
