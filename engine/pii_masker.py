"""PII / LGPD Masking Layer applied strictly before local LLM inference.

Redacts sensitive personally identifiable information and secrets into canonical
[REDACTED_*] placeholders:
    - API Keys / Secrets / JWTs  -> [REDACTED_API_KEY]
    - Email Addresses            -> [REDACTED_EMAIL]
    - Brazilian CNPJs            -> [REDACTED_CNPJ]
    - Brazilian CPFs             -> [REDACTED_CPF]
    - IPv4 Addresses             -> [REDACTED_IPV4]
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict


# Provider-specific and structured API keys / tokens / JWTs
_PROVIDER_API_KEY_RE = re.compile(
    r"(?:"
    r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b|"
    r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b|"
    r"\bgh[pousr]_[A-Za-z0-9]{20,}\b|"
    r"\bgithub_pat_[A-Za-z0-9_]{20,}\b|"
    r"\bAKIA[0-9A-Z]{16}\b|"
    r"\bAIza[0-9A-Za-z_-]{30,}\b|"
    r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b|"
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
    r")"
)

# Generic labeled API key / secret / token assignments
_LABELED_API_KEY_RE = re.compile(
    r"(\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|x-api-key)\s*[:=]\s*[\"']?)"
    r"([A-Za-z0-9_\-./+=]{15,}[A-Za-z0-9_\-/+=])"
    r"([\"']?)",
    re.IGNORECASE,
)

_BEARER_TOKEN_RE = re.compile(
    r"(\bBearer\s+)([A-Za-z0-9_\-./+=]{15,}[A-Za-z0-9_\-/+=])",
    re.IGNORECASE,
)

# Email addresses
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

# Brazilian CNPJ: formatted (00.000.000/0000-00) and explicitly labeled 14-digit form
_CNPJ_FORMATTED_RE = re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b")
_CNPJ_LABELED_RE = re.compile(r"(\bcnpj\s*[:#-]?\s*)(\d{14})\b", re.IGNORECASE)

# Brazilian CPF: formatted (000.000.000-00) and explicitly labeled 11-digit form
_CPF_FORMATTED_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
_CPF_LABELED_RE = re.compile(r"(\bcpf\s*[:#-]?\s*)(\d{11})\b", re.IGNORECASE)

# Valid IPv4 addresses (0-255 per octet; supports trailing sentence punctuation while ignoring 5+ octet versions)
_IPV4_RE = re.compile(
    r"(?<![0-9])(?<!\d\.)(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![0-9])(?!\.[0-9])"
)


@dataclass
class PIIMaskResult:
    """Result of PII/LGPD redaction prior to LLM context construction."""

    masked_text: str
    total_masked: int
    counts: Dict[str, int] = field(default_factory=dict)


def mask_pii(text: str) -> PIIMaskResult:
    """Redact emails, CPFs, CNPJs, API keys, and IPv4 addresses into [REDACTED_*] tokens."""
    if not text:
        return PIIMaskResult(
            masked_text="",
            total_masked=0,
            counts={"api_key": 0, "email": 0, "cnpj": 0, "cpf": 0, "ipv4": 0},
        )

    counts: Dict[str, int] = {
        "api_key": 0,
        "email": 0,
        "cnpj": 0,
        "cpf": 0,
        "ipv4": 0,
    }
    masked = text

    # 1. API keys / tokens / JWTs first to prevent partial overlaps
    masked, n = _PROVIDER_API_KEY_RE.subn("[REDACTED_API_KEY]", masked)
    counts["api_key"] += n

    masked, n = _LABELED_API_KEY_RE.subn(r"\1[REDACTED_API_KEY]\3", masked)
    counts["api_key"] += n

    masked, n = _BEARER_TOKEN_RE.subn(r"\1[REDACTED_API_KEY]", masked)
    counts["api_key"] += n

    # 2. Email addresses
    masked, n = _EMAIL_RE.subn("[REDACTED_EMAIL]", masked)
    counts["email"] += n

    # 3. Brazilian CNPJs (before CPF to avoid any digit-boundary overlap)
    masked, n = _CNPJ_FORMATTED_RE.subn("[REDACTED_CNPJ]", masked)
    counts["cnpj"] += n

    masked, n = _CNPJ_LABELED_RE.subn(r"\1[REDACTED_CNPJ]", masked)
    counts["cnpj"] += n

    # 4. Brazilian CPFs
    masked, n = _CPF_FORMATTED_RE.subn("[REDACTED_CPF]", masked)
    counts["cpf"] += n

    masked, n = _CPF_LABELED_RE.subn(r"\1[REDACTED_CPF]", masked)
    counts["cpf"] += n

    # 5. IPv4 addresses
    masked, n = _IPV4_RE.subn("[REDACTED_IPV4]", masked)
    counts["ipv4"] += n

    total = sum(counts.values())
    return PIIMaskResult(masked_text=masked, total_masked=total, counts=counts)
