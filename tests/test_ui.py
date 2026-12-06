"""End-to-end Streamlit UI smoke tests using Streamlit AppTest (100% offline)."""

from __future__ import annotations

import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

from engine import clear_logs, get_analytics_summary

BASE_DIR = Path(__file__).resolve().parent.parent
APP_PATH = BASE_DIR / "app.py"


def test_streamlit_app_end_to_end_bilingual_and_analytics(monkeypatch) -> None:
    """Verify dark SOC UI loads, switches EN/PT-BR, runs presets, and updates SQLite analytics."""
    # Force deterministic offline fallback path during automated UI smoke test
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:19999")
    clear_logs()
    try:
        at = AppTest.from_file(str(APP_PATH), default_timeout=20)
        at.run()
        assert not at.exception

        # Click first phishing preset button (M365 SSO)
        preset_btn = at.button(key="preset_btn_phishing_m365_sso")
        preset_btn.click().run()
        assert not at.exception
        assert "micros0ft-sso-verify.com" in at.text_area(key="scan_input").value

        # Switch language to Português (BR) and confirm loaded preset translates dynamically
        at.radio(key="lang_selector").set_value("Português (BR)").run()
        assert not at.exception
        assert "micros0ft-sso-verificacao.com" in at.text_area(key="scan_input").value

        # Run Hybrid Threat Analysis (button with primary type / analyze label)
        analyze_buttons = [
            b for b in at.button if "Executar Análise" in b.label or "Run Hybrid" in b.label
        ]
        assert len(analyze_buttons) == 1
        analyze_buttons[0].click().run()
        assert not at.exception

        # Confirm anonymized audit log recorded 1 high/critical scan
        summary = get_analytics_summary()
        assert summary["total_scans"] == 1
        assert summary["high_risk_count"] == 1

        # Switch back to English and run legitimate preset
        at.radio(key="lang_selector").set_value("English").run()
        assert not at.exception
        at.button(key="preset_btn_legit_it_maintenance").click().run()
        assert not at.exception

        analyze_buttons = [
            b for b in at.button if "Run Hybrid" in b.label
        ]
        assert len(analyze_buttons) == 1
        analyze_buttons[0].click().run()
        assert not at.exception

        summary_after = get_analytics_summary()
        assert summary_after["total_scans"] == 2
        assert summary_after["high_risk_count"] == 1
        assert summary_after["high_risk_rate"] == 50.0
    finally:
        clear_logs()


def test_v2_human_in_the_loop_feedback_ui(monkeypatch) -> None:
    """Verify Confirm Verdict and Flag False Positive buttons update Model Precision KPI in SQLite."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:19999")
    clear_logs()
    try:
        at = AppTest.from_file(str(APP_PATH), default_timeout=20)
        at.run()
        assert not at.exception

        # Run a phishing preset scan
        at.button(key="preset_btn_phishing_m365_sso").click().run()
        analyze_buttons = [b for b in at.button if "Run Hybrid" in b.label]
        analyze_buttons[0].click().run()
        assert not at.exception

        # Confirm verdict via Human-in-the-Loop button
        at.button(key="btn_feedback_confirm").click().run()
        assert not at.exception
        summary = get_analytics_summary()
        assert summary["feedback_total"] == 1
        assert summary["feedback_confirmed"] == 1
        assert summary["model_precision"] == 100.0

        # Run second scan and flag as false positive
        at.button(key="preset_btn_legit_it_maintenance").click().run()
        analyze_buttons = [b for b in at.button if "Run Hybrid" in b.label]
        analyze_buttons[0].click().run()
        assert not at.exception

        at.button(key="btn_feedback_fp").click().run()
        assert not at.exception
        summary_after = get_analytics_summary()
        assert summary_after["feedback_total"] == 2
        assert summary_after["feedback_confirmed"] == 1
        assert summary_after["feedback_false_positive"] == 1
        assert summary_after["model_precision"] == 50.0
    finally:
        clear_logs()
