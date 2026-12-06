"""Offline .eml email parser and RFC 5322/8601 header forensics engine.

Extracts From, Reply-To, Return-Path, Subject, body text, and Authentication-Results
(SPF / DKIM / DMARC) strictly in volatile memory with zero external network lookups.
"""

from __future__ import annotations

import email
import html
import re
from dataclasses import dataclass, field
from email import policy
from email.message import Message
from email.utils import parseaddr
from typing import Dict, List, Optional, Tuple

from .feature_extractor import ThreatVectorMatch, _get_registrable_base


HEADER_SPOOFING_WEIGHT = 32
EMAIL_AUTH_HARD_FAIL_WEIGHT = 30
EMAIL_AUTH_SOFT_FAIL_WEIGHT = 20

_AUTH_MECHANISM_RE = {
    "spf": re.compile(
        r"\bspf\s*=\s*(pass|fail|softfail|neutral|none|temperror|permerror)\b",
        re.IGNORECASE,
    ),
    "dkim": re.compile(
        r"\bdkim\s*=\s*(pass|fail|neutral|none|temperror|permerror|policy)\b",
        re.IGNORECASE,
    ),
    "dmarc": re.compile(
        r"\bdmarc\s*=\s*(pass|fail|bestguesspass|none|temperror|permerror)\b",
        re.IGNORECASE,
    ),
}

_RECEIVED_SPF_RE = re.compile(
    r"^\s*(pass|fail|softfail|neutral|none|temperror|permerror)\b",
    re.IGNORECASE,
)

_STATUS_SEVERITY: Dict[str, int] = {
    "unknown": 0,
    "none": 1,
    "neutral": 2,
    "bestguesspass": 3,
    "pass": 4,
    "temperror": 5,
    "permerror": 6,
    "policy": 6,
    "softfail": 7,
    "fail": 8,
}

_HTML_HREF_RE = re.compile(r'<a\b[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', re.I | re.S)
_HTML_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.I | re.S)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass
class EmlParseResult:
    """Structured header forensics and body extraction result for an uploaded .eml file."""

    filename: str
    subject: str
    from_header: str
    from_address: str
    from_domain: str
    reply_to_header: str
    reply_to_address: str
    reply_to_domain: str
    return_path_header: str
    return_path_address: str
    return_path_domain: str
    to_header: str
    date_header: str
    auth_results_raw: List[str]
    spf_status: str
    dkim_status: str
    dmarc_status: str
    reply_to_mismatch: bool
    return_path_mismatch: bool
    spoofing_detected: bool
    auth_failures: List[str]
    body_text: str
    combined_text: str
    forensic_vectors: List[ThreatVectorMatch] = field(default_factory=list)


def _extract_email_and_domain(header_value: str) -> Tuple[str, str]:
    """Parse an RFC 5322 address header into (email_address, domain)."""
    if not header_value:
        return "", ""
    _, addr = parseaddr(header_value)
    addr = addr.strip().lower()
    if "@" not in addr:
        return addr, ""
    domain = addr.rsplit("@", 1)[-1].strip().strip(">").strip(".").lower()
    return addr, domain


def _domains_mismatch(domain_a: str, domain_b: str) -> bool:
    """Return True if two non-empty domains do not share the same registrable base."""
    if not domain_a or not domain_b:
        return False
    base_a = _get_registrable_base(domain_a.lower())
    base_b = _get_registrable_base(domain_b.lower())
    return base_a != base_b


def _pick_most_severe(current: str, candidate: str) -> str:
    """Select the higher-severity authentication result across multiple header entries."""
    cand = candidate.lower()
    if _STATUS_SEVERITY.get(cand, 0) > _STATUS_SEVERITY.get(current, 0):
        return cand
    return current


def _parse_auth_results(msg: Message) -> Tuple[str, str, str, List[str]]:
    """Extract SPF, DKIM, and DMARC verdicts from Authentication-Results and Received-SPF headers."""
    auth_headers: List[str] = []
    for hdr_name in ("Authentication-Results", "ARC-Authentication-Results"):
        for val in msg.get_all(hdr_name, []):
            cleaned = " ".join(str(val).split())
            if cleaned:
                auth_headers.append(cleaned)

    received_spf_headers = [
        " ".join(str(v).split()) for v in msg.get_all("Received-SPF", []) if str(v).strip()
    ]

    statuses: Dict[str, str] = {"spf": "unknown", "dkim": "unknown", "dmarc": "unknown"}

    for header_val in auth_headers:
        for mech, pattern in _AUTH_MECHANISM_RE.items():
            for match in pattern.finditer(header_val):
                statuses[mech] = _pick_most_severe(statuses[mech], match.group(1))

    for spf_val in received_spf_headers:
        m = _RECEIVED_SPF_RE.match(spf_val)
        if m:
            statuses["spf"] = _pick_most_severe(statuses["spf"], m.group(1))
        auth_headers.append(f"Received-SPF: {spf_val}")

    return statuses["spf"], statuses["dkim"], statuses["dmarc"], auth_headers


def _html_to_text_with_urls(html_content: str) -> str:
    """Strip HTML markup while preserving embedded hyperlink URLs for phishing inspection."""
    cleaned = _HTML_SCRIPT_STYLE_RE.sub(" ", html_content)

    def _replace_anchor(match: re.Match[str]) -> str:
        href = match.group(1).strip()
        label = _HTML_TAG_RE.sub("", match.group(2)).strip()
        if href.lower().startswith(("http://", "https://", "www.")):
            return f"{label} ({href})" if label else href
        return label

    cleaned = _HTML_HREF_RE.sub(_replace_anchor, cleaned)
    cleaned = re.sub(r"<(?:br|p|div|li|tr)\b[^>]*>", "\n", cleaned, flags=re.I)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _decode_part_payload(part: Message) -> str:
    """Safely decode a MIME text part into a Python string."""
    try:
        content = part.get_content()
        if isinstance(content, str):
            return content
    except Exception:
        pass

    payload = part.get_payload(decode=True)
    if not isinstance(payload, (bytes, bytearray)):
        return str(part.get_payload() or "")

    charset = part.get_content_charset() or "utf-8"
    for enc in (charset, "utf-8", "latin-1"):
        try:
            return bytes(payload).decode(enc, errors="replace")
        except LookupError:
            continue
    return bytes(payload).decode("utf-8", errors="replace")


def _extract_body_text(msg: Message) -> str:
    """Extract plain text body from MIME message, falling back to link-preserving HTML text."""
    plain_parts: List[str] = []
    html_parts: List[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            disposition = str(part.get_content_disposition() or "").lower()
            if disposition == "attachment":
                continue
            ctype = part.get_content_type().lower()
            if ctype == "text/plain":
                text = _decode_part_payload(part).strip()
                if text:
                    plain_parts.append(text)
            elif ctype == "text/html":
                raw_html = _decode_part_payload(part).strip()
                if raw_html:
                    html_parts.append(_html_to_text_with_urls(raw_html))
    else:
        ctype = msg.get_content_type().lower()
        raw_content = _decode_part_payload(msg).strip()
        if ctype == "text/html":
            html_parts.append(_html_to_text_with_urls(raw_content))
        elif raw_content:
            plain_parts.append(raw_content)

    if plain_parts:
        return "\n\n".join(plain_parts).strip()
    if html_parts:
        return "\n\n".join(html_parts).strip()
    return ""


def _defang_domain(domain: str) -> str:
    return domain.replace(".", "[.]") if domain else ""


def parse_eml_bytes(raw_bytes: bytes, filename: str = "uploaded.eml") -> EmlParseResult:
    """Parse raw .eml bytes and run offline RFC header forensics."""
    msg = email.message_from_bytes(raw_bytes, policy=policy.default)

    subject = str(msg.get("Subject", "") or "").strip()
    from_header = str(msg.get("From", "") or "").strip()
    reply_to_header = str(msg.get("Reply-To", "") or "").strip()
    return_path_header = str(msg.get("Return-Path", "") or "").strip()
    to_header = str(msg.get("To", "") or "").strip()
    date_header = str(msg.get("Date", "") or "").strip()

    from_addr, from_domain = _extract_email_and_domain(from_header)
    reply_to_addr, reply_to_domain = _extract_email_and_domain(reply_to_header)
    return_path_addr, return_path_domain = _extract_email_and_domain(return_path_header)

    spf_status, dkim_status, dmarc_status, auth_results_raw = _parse_auth_results(msg)

    reply_to_mismatch = _domains_mismatch(from_domain, reply_to_domain)
    return_path_mismatch = _domains_mismatch(from_domain, return_path_domain)
    spoofing_detected = reply_to_mismatch or return_path_mismatch

    auth_failures: List[str] = []
    has_hard_fail = False
    if spf_status in {"fail", "softfail"}:
        auth_failures.append(f"SPF={spf_status}")
        if spf_status == "fail":
            has_hard_fail = True
    if dkim_status == "fail":
        auth_failures.append("DKIM=fail")
        has_hard_fail = True
    if dmarc_status == "fail":
        auth_failures.append("DMARC=fail")
        has_hard_fail = True

    forensic_vectors: List[ThreatVectorMatch] = []
    if spoofing_detected:
        evidence: List[str] = []
        if reply_to_mismatch:
            evidence.append(
                f"From ({_defang_domain(from_domain)}) ≠ Reply-To ({_defang_domain(reply_to_domain)})"
            )
        if return_path_mismatch:
            evidence.append(
                f"From ({_defang_domain(from_domain)}) ≠ Return-Path ({_defang_domain(return_path_domain)})"
            )
        forensic_vectors.append(
            ThreatVectorMatch(
                code="header_spoofing",
                weight=HEADER_SPOOFING_WEIGHT,
                evidence=evidence,
            )
        )

    if auth_failures:
        forensic_vectors.append(
            ThreatVectorMatch(
                code="email_auth_failure",
                weight=EMAIL_AUTH_HARD_FAIL_WEIGHT if has_hard_fail else EMAIL_AUTH_SOFT_FAIL_WEIGHT,
                evidence=auth_failures,
            )
        )

    body_text = _extract_body_text(msg)
    if subject and body_text:
        combined_text = f"Subject: {subject}\n\n{body_text}"
    elif subject:
        combined_text = f"Subject: {subject}"
    else:
        combined_text = body_text

    return EmlParseResult(
        filename=filename,
        subject=subject,
        from_header=from_header,
        from_address=from_addr,
        from_domain=from_domain,
        reply_to_header=reply_to_header,
        reply_to_address=reply_to_addr,
        reply_to_domain=reply_to_domain,
        return_path_header=return_path_header,
        return_path_address=return_path_addr,
        return_path_domain=return_path_domain,
        to_header=to_header,
        date_header=date_header,
        auth_results_raw=auth_results_raw,
        spf_status=spf_status,
        dkim_status=dkim_status,
        dmarc_status=dmarc_status,
        reply_to_mismatch=reply_to_mismatch,
        return_path_mismatch=return_path_mismatch,
        spoofing_detected=spoofing_detected,
        auth_failures=auth_failures,
        body_text=body_text,
        combined_text=combined_text,
        forensic_vectors=forensic_vectors,
    )


def parse_eml_text(raw_text: str, filename: str = "uploaded.eml") -> EmlParseResult:
    """Convenience wrapper to parse a raw .eml string."""
    return parse_eml_bytes(raw_text.encode("utf-8", errors="replace"), filename=filename)
