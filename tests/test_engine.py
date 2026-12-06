"""Automated test suite for the offline hybrid phishing detection & SOC triage engine."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from engine import (
    LocalPhishingClassifier,
    calculate_hybrid_risk,
    clear_logs,
    defang_url,
    extract_features,
    fetch_recent_logs,
    get_analytics_summary,
    log_scan,
    stream_soc_analysis,
)

BASE_DIR = Path(__file__).resolve().parent.parent
LOCALES_DIR = BASE_DIR / "locales"
PRESETS_PATH = BASE_DIR / "data" / "sample_emails.json"


def _flatten_keys(data: dict, prefix: str = "") -> set[str]:
    keys: set[str] = set()
    for k, v in data.items():
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            keys.update(_flatten_keys(v, full))
        else:
            keys.add(full)
    return keys


def test_locale_key_parity() -> None:
    en = json.loads((LOCALES_DIR / "en.json").read_text(encoding="utf-8"))
    pt = json.loads((LOCALES_DIR / "pt.json").read_text(encoding="utf-8"))
    assert _flatten_keys(en) == _flatten_keys(pt)


def test_presets_structure() -> None:
    presets = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    assert len(presets) == 4
    categories = [p["category"] for p in presets]
    assert categories.count("phishing") == 2
    assert categories.count("legitimate") == 2
    for p in presets:
        assert p["en"]["label"] and p["en"]["content"]
        assert p["pt"]["label"] and p["pt"]["content"]


@pytest.mark.parametrize(
    "malicious_url,expected_target",
    [
        ("https://micros0ft-sso-verify.com/login", "microsoft.com"),
        ("https://g00gle-auth-portal.com/check", "google.com"),
        ("https://linked1n-security-alert.net/verify", "linkedin.com"),
        ("https://githuub-tokens.com/reset", "github.com"),
        ("https://aws-amazon-billing.xyz/pay", "aws.amazon.com"),
        ("https://gov-br-regularizacao.com/cpf", "gov.br"),
        ("https://itau-seguranca-app.net/token", "itau.com.br"),
        ("https://nubank-atendimento-seguro.top/validar", "nubank.com.br"),
    ],
)
def test_typosquatting_watchlist_detection(malicious_url: str, expected_target: str) -> None:
    result = extract_features(f"Click here: {malicious_url}")
    assert "typosquatting" in result.vector_codes
    targets = [target for _, target in result.typosquat_matches]
    assert expected_target in targets


@pytest.mark.parametrize(
    "official_url",
    [
        "https://microsoft.com/security",
        "https://login.microsoft.com/common",
        "https://google.com/drive",
        "https://www.linkedin.com/feed",
        "https://github.com/status",
        "https://aws.amazon.com/documentation",
        "https://portal.gov.br/servicos",
        "https://www.itau.com.br/empresas",
        "https://app.nubank.com.br/ajuda",
    ],
)
def test_official_domains_not_flagged_as_typosquatting(official_url: str) -> None:
    result = extract_features(f"Official reference: {official_url}")
    assert "typosquatting" not in result.vector_codes


def test_raw_ip_shortener_and_punycode_detection() -> None:
    sample = (
        "Urgent invoice at https://bit.ly/3xTest "
        "and backup http://185.220.101.45/pay "
        "and https://xn--micrsoft-73a.com/auth"
    )
    result = extract_features(sample)
    assert "url_shortener" in result.vector_codes
    assert "raw_ip_url" in result.vector_codes
    assert "punycode_homograph" in result.vector_codes
    assert len(result.urls) == 3
    assert all("[.]" in u for u in result.defanged_urls)
    assert defang_url("https://example.com").startswith("hxxps://")


def test_negated_it_advisory_does_not_trigger_credential_harvesting() -> None:
    en_msg = "No action is required from your side, and IT will never ask for your password or MFA codes."
    pt_msg = "Nenhuma ação é necessária da sua parte e a equipe de TI nunca solicita senhas ou códigos de verificação."
    assert "credential_harvesting" not in extract_features(en_msg).vector_codes
    assert "credential_harvesting" not in extract_features(pt_msg).vector_codes


def test_ml_classifier_and_presets_hybrid_accuracy(tmp_path: Path) -> None:
    model_file = tmp_path / "phishing_model.joblib"
    clf = LocalPhishingClassifier(model_path=model_file)
    assert model_file.exists()

    # Reload from persisted disk artifact
    clf_reloaded = LocalPhishingClassifier(model_path=model_file)
    presets = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))

    for preset in presets:
        for lang in ("en", "pt"):
            content = preset[lang]["content"]
            ext = extract_features(content)
            pred = clf_reloaded.predict(content)
            assessment = calculate_hybrid_risk(ext, pred)

            if preset["category"] == "phishing":
                assert assessment.classification in {"high", "critical"}, (
                    f"Expected high/critical for {preset['id']} ({lang}), got {assessment.risk_score}"
                )
                assert assessment.risk_score >= 70
            else:
                assert assessment.classification == "low", (
                    f"Expected low for {preset['id']} ({lang}), got {assessment.risk_score}"
                )
                assert assessment.risk_score < 30


def test_ollama_offline_graceful_fallback_bilingual(tmp_path: Path) -> None:
    clf = LocalPhishingClassifier(model_path=tmp_path / "model.joblib")
    text = "URGENT: Verify your password within 24 hours at https://micros0ft-sso-verify.com/reset"
    assessment = calculate_hybrid_risk(extract_features(text), clf.predict(text))

    for lang in ("en", "pt"):
        locale = json.loads((LOCALES_DIR / f"{lang}.json").read_text(encoding="utf-8"))
        # Point at an unreachable localhost port to guarantee offline fallback path
        stream, used_llm, _ = stream_soc_analysis(
            raw_text=text,
            assessment=assessment,
            lang=lang,
            locale=locale,
            model="llama3.2",
            base_url="http://127.0.0.1:19999",
            connect_timeout=0.5,
        )
        output = "".join(stream)
        assert used_llm is False
        assert locale["fallback"]["verdict_header"] in output
        assert locale["fallback"]["actions_header"] in output


def test_privacy_first_sqlite_audit_logger(tmp_path: Path) -> None:
    db_file = tmp_path / "audit_logs.db"
    secret_body = "CONFIDENTIAL_BODY_TOKEN_987654321_DO_NOT_STORE"

    row_id_1 = log_scan(
        language="en",
        risk_score=92,
        classification="critical",
        url_count=2,
        triggered_vectors=["typosquatting", "credential_harvesting"],
        used_llm=False,
        db_path=db_file,
    )
    row_id_2 = log_scan(
        language="pt",
        risk_score=12,
        classification="low",
        url_count=1,
        triggered_vectors=[],
        used_llm=True,
        db_path=db_file,
    )

    assert row_id_1 == 1
    assert row_id_2 == 2

    logs = fetch_recent_logs(limit=10, db_path=db_file)
    assert len(logs) == 2
    assert logs[0]["id"] == 2  # newest first
    assert logs[1]["triggered_vectors"] == ["typosquatting", "credential_harvesting"]

    summary = get_analytics_summary(db_path=db_file)
    assert summary["total_scans"] == 2
    assert summary["high_risk_count"] == 1
    assert summary["high_risk_rate"] == 50.0
    assert summary["avg_risk_score"] == 52.0
    assert summary["llm_assisted_rate"] == 50.0
    assert summary["vector_counts"]["typosquatting"] == 1

    # Verify strict LGPD/GDPR schema (no body/content/email/url columns)
    with sqlite3.connect(str(db_file)) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(scan_audit_logs)").fetchall()}
    assert cols == {
        "id",
        "timestamp",
        "language",
        "risk_score",
        "classification",
        "url_count",
        "triggered_vectors",
        "used_llm",
    }
    assert secret_body.encode("utf-8") not in db_file.read_bytes()

    clear_logs(db_path=db_file)
    assert get_analytics_summary(db_path=db_file)["total_scans"] == 0
