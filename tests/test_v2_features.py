"""Unit and integration tests for AegisLocal SOC v2.0 upgrades:
- .eml Email Parser & Header Forensics (SPF / DKIM / DMARC & Spoofing)
- PII / LGPD Masking Layer before LLM Inference
- Human-in-the-Loop Analyst Feedback & Model Precision KPI
- Bilingual Markdown Incident Ticket & Anonymized CSV Export
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from engine import (
    LocalPhishingClassifier,
    build_incident_report_markdown,
    build_rule_based_fallback,
    calculate_hybrid_risk,
    clear_logs,
    export_audit_logs_csv,
    extract_features,
    fetch_recent_logs,
    get_analytics_summary,
    log_scan,
    mask_pii,
    parse_eml_bytes,
    parse_eml_text,
    record_feedback,
)
from engine.ollama_copilot import _build_ollama_messages

BASE_DIR = Path(__file__).resolve().parent.parent
LOCALES_DIR = BASE_DIR / "locales"
SAMPLE_EML_PATH = BASE_DIR / "data" / "sample_phishing_microsoft_spoof.eml"


# ---------------------------------------------------------------------------
# 1. .eml Parser & Header Forensics Tests
# ---------------------------------------------------------------------------


def test_sample_eml_file_forensics_and_risk_fusion(tmp_path: Path) -> None:
    """Sample .eml file should detect spoofing mismatches, SPF/DKIM/DMARC fails, and score CRITICAL."""
    assert SAMPLE_EML_PATH.exists(), "Sample .eml file must exist in data/"
    parsed = parse_eml_bytes(SAMPLE_EML_PATH.read_bytes(), filename=SAMPLE_EML_PATH.name)

    assert parsed.from_domain == "microsoft.com"
    assert parsed.reply_to_domain == "micros0ft-sso-verify.com"
    assert parsed.return_path_domain == "secure-mailer-relay.xyz"
    assert parsed.reply_to_mismatch is True
    assert parsed.return_path_mismatch is True
    assert parsed.spoofing_detected is True

    assert parsed.spf_status == "fail"
    assert parsed.dkim_status == "fail"
    assert parsed.dmarc_status == "fail"
    assert set(parsed.auth_failures) == {"SPF=fail", "DKIM=fail", "DMARC=fail"}

    forensic_codes = [v.code for v in parsed.forensic_vectors]
    assert "header_spoofing" in forensic_codes
    assert "email_auth_failure" in forensic_codes

    # Feed into hybrid risk scorer
    clf = LocalPhishingClassifier(model_path=tmp_path / "model.joblib")
    extraction = extract_features(parsed.combined_text)
    assessment = calculate_hybrid_risk(
        extraction,
        clf.predict(parsed.combined_text),
        header_forensics=parsed,
    )
    assert assessment.classification == "critical"
    assert assessment.risk_score >= 85
    assert "header_spoofing" in assessment.triggered_vectors
    assert "email_auth_failure" in assessment.triggered_vectors
    assert assessment.header_forensics is parsed


def test_eml_parser_legitimate_aligned_headers() -> None:
    """Legitimate email with aligned subdomains and passing SPF/DKIM/DMARC triggers no forensics."""
    legit_eml = (
        "Return-Path: <bounces@mail.acme-corp.com.br>\r\n"
        "Authentication-Results: mx.acme-corp.com.br; spf=pass; dkim=pass; dmarc=pass\r\n"
        "From: \"Acme IT Ops\" <it-ops@acme-corp.com.br>\r\n"
        "Reply-To: \"Acme Helpdesk\" <helpdesk@support.acme-corp.com.br>\r\n"
        "To: team@acme-corp.com.br\r\n"
        "Subject: Scheduled Weekend Maintenance Window\r\n"
        "Content-Type: text/plain; charset=\"utf-8\"\r\n"
        "\r\n"
        "Hello team, routine maintenance happens Saturday at 02:00 UTC. No action is required.\r\n"
    )
    parsed = parse_eml_text(legit_eml, filename="legit_notice.eml")

    assert parsed.spoofing_detected is False
    assert parsed.reply_to_mismatch is False
    assert parsed.return_path_mismatch is False
    assert parsed.spf_status == "pass"
    assert parsed.dkim_status == "pass"
    assert parsed.dmarc_status == "pass"
    assert parsed.auth_failures == []
    assert parsed.forensic_vectors == []
    assert "Scheduled Weekend Maintenance" in parsed.combined_text


def test_eml_parser_html_only_and_received_spf_softfail() -> None:
    """HTML-only multipart .eml preserves anchor URLs and detects Received-SPF softfail."""
    html_eml = (
        "From: billing@itau.com.br\r\n"
        "Reply-To: billing@itau-cobranca-alerta.xyz\r\n"
        "Received-SPF: softfail (domain of transitioning billing@itau.com.br does not designate 198.51.100.7)\r\n"
        "Subject: Fatura pendente\r\n"
        "MIME-Version: 1.0\r\n"
        "Content-Type: text/html; charset=\"utf-8\"\r\n"
        "\r\n"
        "<html><body><p>Acesse <a href=\"https://itau-seguro-app.xyz/login\">Regularizar</a></p></body></html>\r\n"
    )
    parsed = parse_eml_text(html_eml, filename="html_phish.eml")

    assert parsed.reply_to_mismatch is True
    assert parsed.spf_status == "softfail"
    assert "SPF=softfail" in parsed.auth_failures
    assert "https://itau-seguro-app.xyz/login" in parsed.body_text

    ext = extract_features(parsed.combined_text)
    assert "https://itau-seguro-app.xyz/login" in ext.urls


# ---------------------------------------------------------------------------
# 2. PII / LGPD Masking Layer Tests
# ---------------------------------------------------------------------------


def test_pii_masker_redacts_all_supported_categories() -> None:
    """mask_pii should redact emails, CPFs, CNPJs, API keys, and IPv4 addresses into [REDACTED_*]."""
    sensitive_text = (
        "Contact finance.ops@acme-corp.com.br or cfo@company.org.\n"
        "Responsible CPF: 123.456.789-00 and secondary CPF 98765432100.\n"
        "Company CNPJ: 12.345.678/0001-95 and backup CNPJ: 98765432000110.\n"
        "Leaked keys: sk-live-aegis9876543210abcdef123456, AKIAIOSFODNN7EXAMPLE, "
        "ghp_1234567890abcdefghijklmnopqrstuvwx, and api_key=super_secret_token_99887766.\n"
        "Source relay IP: 185.220.101.45 and internal host 10.20.30.40.\n"
        "Non-IP version string should remain untouched: 999.888.777.666."
    )

    result = mask_pii(sensitive_text)

    # Ensure zero raw sensitive tokens remain
    for leaked in (
        "finance.ops@acme-corp.com.br",
        "cfo@company.org",
        "123.456.789-00",
        "98765432100",
        "12.345.678/0001-95",
        "98765432000110",
        "sk-live-aegis9876543210abcdef123456",
        "AKIAIOSFODNN7EXAMPLE",
        "ghp_1234567890abcdefghijklmnopqrstuvwx",
        "super_secret_token_99887766",
        "185.220.101.45",
        "10.20.30.40",
    ):
        assert leaked not in result.masked_text

    # Ensure canonical placeholders exist
    assert "[REDACTED_EMAIL]" in result.masked_text
    assert "[REDACTED_CPF]" in result.masked_text
    assert "[REDACTED_CNPJ]" in result.masked_text
    assert "[REDACTED_API_KEY]" in result.masked_text
    assert "[REDACTED_IPV4]" in result.masked_text
    assert "999.888.777.666" in result.masked_text

    assert result.counts["email"] == 2
    assert result.counts["cpf"] == 2
    assert result.counts["cnpj"] == 2
    assert result.counts["api_key"] == 4
    assert result.counts["ipv4"] == 2
    assert result.total_masked == 12

    # Idempotency check
    second_pass = mask_pii(result.masked_text)
    assert second_pass.total_masked == 0
    assert second_pass.masked_text == result.masked_text


def test_ollama_prompt_builder_enforces_pii_masking(tmp_path: Path) -> None:
    """_build_ollama_messages must automatically redact PII before sending prompts to Ollama."""
    raw = (
        "URGENT: Confirm account victim@corp.com.br (CPF 111.222.333-44, CNPJ 11.222.333/0001-44) "
        "from 203.0.113.55 using token sk-proj-secretvalue1234567890abcdef"
    )
    clf = LocalPhishingClassifier(model_path=tmp_path / "model.joblib")
    assessment = calculate_hybrid_risk(extract_features(raw), clf.predict(raw))
    en_locale = json.loads((LOCALES_DIR / "en.json").read_text(encoding="utf-8"))

    messages = _build_ollama_messages(raw, assessment, "en", en_locale)
    user_prompt = messages[1]["content"]

    assert "victim@corp.com.br" not in user_prompt
    assert "111.222.333-44" not in user_prompt
    assert "11.222.333/0001-44" not in user_prompt
    assert "203.0.113.55" not in user_prompt
    assert "sk-proj-secretvalue1234567890abcdef" not in user_prompt
    assert "[REDACTED_EMAIL]" in user_prompt
    assert "[REDACTED_CPF]" in user_prompt
    assert "[REDACTED_CNPJ]" in user_prompt
    assert "[REDACTED_IPV4]" in user_prompt
    assert "[REDACTED_API_KEY]" in user_prompt


# ---------------------------------------------------------------------------
# 3. Human-in-the-Loop Feedback & Report Export Tests
# ---------------------------------------------------------------------------


def test_analyst_feedback_and_model_precision_kpi(tmp_path: Path) -> None:
    """Analyst Confirm / False Positive feedback should persist and compute Model Precision KPI."""
    db_file = tmp_path / "audit_feedback.db"
    id1 = log_scan("en", 90, "critical", 1, ["typosquatting"], False, db_path=db_file)
    id2 = log_scan("pt", 82, "critical", 2, ["header_spoofing"], False, db_path=db_file)
    id3 = log_scan("en", 65, "high", 1, ["urgency_coercion"], True, db_path=db_file)

    assert get_analytics_summary(db_path=db_file)["model_precision"] is None

    record_feedback(id1, "confirmed", db_path=db_file)
    record_feedback(id2, "confirmed", db_path=db_file)
    record_feedback(id3, "false_positive", db_path=db_file)

    summary = get_analytics_summary(db_path=db_file)
    assert summary["feedback_total"] == 3
    assert summary["feedback_confirmed"] == 2
    assert summary["feedback_false_positive"] == 1
    assert summary["model_precision"] == 66.7

    # Upsert changes existing feedback cleanly
    record_feedback(id3, "confirmed", db_path=db_file)
    updated = get_analytics_summary(db_path=db_file)
    assert updated["model_precision"] == 100.0

    logs = fetch_recent_logs(limit=10, db_path=db_file)
    assert all(row["analyst_feedback"] == "confirmed" for row in logs)

    with pytest.raises(ValueError):
        record_feedback(id1, "invalid_status", db_path=db_file)

    clear_logs(db_path=db_file)
    assert get_analytics_summary(db_path=db_file)["feedback_total"] == 0


def test_incident_markdown_and_csv_exports_bilingual(tmp_path: Path) -> None:
    """Markdown incident ticket and anonymized CSV export should render cleanly in EN and PT-BR."""
    parsed = parse_eml_bytes(SAMPLE_EML_PATH.read_bytes(), filename=SAMPLE_EML_PATH.name)
    clf = LocalPhishingClassifier(model_path=tmp_path / "model.joblib")
    assessment = calculate_hybrid_risk(
        extract_features(parsed.combined_text),
        clf.predict(parsed.combined_text),
        header_forensics=parsed,
    )
    pii_res = mask_pii(parsed.combined_text)

    for lang in ("en", "pt"):
        loc = json.loads((LOCALES_DIR / f"{lang}.json").read_text(encoding="utf-8"))
        narrative = build_rule_based_fallback(assessment, loc)
        md = build_incident_report_markdown(
            assessment=assessment,
            narrative=narrative,
            locale=loc,
            used_llm=False,
            model="llama3.2",
            pii_result=pii_res,
            scan_id=7,
            analyst_feedback="confirmed",
        )
        assert "SOC-00007" in md
        assert loc["report"]["title"] in md
        assert loc["report"]["forensics_heading"] in md
        assert "hxxps://" in md
        assert "https://micros0ft-sso-verify.com" not in md

    db_file = tmp_path / "export_csv.db"
    sid = log_scan("pt", 91, "critical", 1, ["header_spoofing", "typosquatting"], False, db_path=db_file)
    record_feedback(sid, "confirmed", db_path=db_file)

    csv_text = export_audit_logs_csv(fetch_recent_logs(limit=50, db_path=db_file))
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 1
    assert rows[0]["classification"] == "critical"
    assert rows[0]["triggered_vectors"] == "header_spoofing;typosquatting"
    assert rows[0]["analyst_feedback"] == "confirmed"
