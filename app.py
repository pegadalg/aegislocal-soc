"""AegisLocal SOC — 100% Offline AI Phishing Detection & Executive SOC Triage UI.

Runs strictly on localhost with zero external cloud APIs or remote CDN dependencies.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import altair as alt
import pandas as pd
import streamlit as st

from engine import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    EmlParseResult,
    LocalPhishingClassifier,
    PIIMaskResult,
    build_incident_report_markdown,
    build_rule_based_fallback,
    calculate_hybrid_risk,
    check_ollama_status,
    clear_logs,
    export_audit_logs_csv,
    extract_features,
    fetch_recent_logs,
    get_analytics_summary,
    init_db,
    log_scan,
    mask_pii,
    parse_eml_bytes,
    record_feedback,
    resolve_installed_model,
    stream_soc_analysis,
)

BASE_DIR = Path(__file__).resolve().parent
LOCALES_DIR = BASE_DIR / "locales"
PRESETS_PATH = BASE_DIR / "data" / "sample_emails.json"

SEVERITY_COLORS: Dict[str, Dict[str, str]] = {
    "low": {
        "fg": "#34D399",
        "bg": "rgba(16, 185, 129, 0.14)",
        "border": "rgba(52, 211, 153, 0.45)",
        "bar": "#10B981",
    },
    "medium": {
        "fg": "#FBBF24",
        "bg": "rgba(245, 158, 11, 0.15)",
        "border": "rgba(251, 191, 36, 0.45)",
        "bar": "#F59E0B",
    },
    "high": {
        "fg": "#FB923C",
        "bg": "rgba(249, 115, 22, 0.16)",
        "border": "rgba(251, 146, 60, 0.50)",
        "bar": "#F97316",
    },
    "critical": {
        "fg": "#F87171",
        "bg": "rgba(239, 68, 68, 0.18)",
        "border": "rgba(248, 113, 113, 0.55)",
        "bar": "#EF4444",
    },
}


@st.cache_data(show_spinner=False)
def load_locales() -> Dict[str, Dict[str, Any]]:
    locales: Dict[str, Dict[str, Any]] = {}
    for code in ("en", "pt"):
        with open(LOCALES_DIR / f"{code}.json", "r", encoding="utf-8") as fh:
            locales[code] = json.load(fh)
    return locales


@st.cache_data(show_spinner=False)
def load_presets() -> List[Dict[str, Any]]:
    with open(PRESETS_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_resource(show_spinner=False)
def get_classifier() -> LocalPhishingClassifier:
    return LocalPhishingClassifier()


def inject_executive_soc_css() -> None:
    """Inject offline dark executive SOC CSS (system typography only, zero external CDNs)."""
    st.markdown(
        """
        <style>
        :root {
            --soc-bg: #0B1120;
            --soc-surface: #111827;
            --soc-elevated: #162033;
            --soc-border: rgba(148, 163, 184, 0.18);
            --soc-text: #F1F5F9;
            --soc-muted: #94A3B8;
            --soc-accent: #38BDF8;
        }

        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at top right, #132038 0%, #0B1120 48%);
            color: var(--soc-text);
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }

        /* Executive Top Header */
        .soc-header {
            background: linear-gradient(135deg, #111C33 0%, #0F172A 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        }

        .soc-brand-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0;
        }

        .soc-brand-subtitle {
            font-size: 0.92rem;
            color: #94A3B8;
            margin: 0.2rem 0 0 0;
        }

        .soc-privacy-pill {
            font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.10);
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 0.42rem 0.8rem;
            border-radius: 999px;
            white-space: nowrap;
        }

        /* Status Badges */
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-family: "SFMono-Regular", Consolas, monospace;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 0.38rem 0.72rem;
            border-radius: 8px;
            width: 100%;
            box-sizing: border-box;
            margin-bottom: 0.65rem;
        }

        .status-online {
            color: #34D399;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(52, 211, 153, 0.40);
        }

        .status-offline {
            color: #FBBF24;
            background: rgba(245, 158, 11, 0.13);
            border: 1px solid rgba(251, 191, 36, 0.38);
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }

        /* Verdict Hero Card */
        .verdict-card {
            background: #111827;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin: 0.85rem 0 1.1rem 0;
            border: 1px solid var(--soc-border);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
        }

        .verdict-top {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.75rem;
        }

        .risk-badge {
            display: inline-block;
            font-family: "SFMono-Regular", Consolas, monospace;
            font-size: 0.82rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            text-transform: uppercase;
        }

        .risk-score-big {
            font-family: "SFMono-Regular", Consolas, monospace;
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }

        .risk-bar-track {
            width: 100%;
            height: 10px;
            background: #1E293B;
            border-radius: 999px;
            overflow: hidden;
            margin: 0.45rem 0 0.7rem 0;
        }

        .risk-bar-fill {
            height: 100%;
            border-radius: 999px;
        }

        /* Threat Vector Cards */
        .vector-card {
            background: #131C2E;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-left: 4px solid #F97316;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }

        .vector-title-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.3rem;
        }

        .vector-title {
            font-weight: 700;
            font-size: 0.94rem;
            color: #F8FAFC;
        }

        .vector-weight {
            font-family: "SFMono-Regular", Consolas, monospace;
            font-size: 0.74rem;
            font-weight: 700;
            color: #FB923C;
            background: rgba(249, 115, 22, 0.14);
            border: 1px solid rgba(251, 146, 60, 0.35);
            padding: 0.15rem 0.5rem;
            border-radius: 6px;
        }

        .vector-desc {
            font-size: 0.85rem;
            color: #CBD5E1;
            margin-bottom: 0.45rem;
            line-height: 1.45;
        }

        .evidence-chip {
            display: inline-block;
            font-family: "SFMono-Regular", Consolas, monospace;
            font-size: 0.74rem;
            color: #E2E8F0;
            background: #0F172A;
            border: 1px solid rgba(148, 163, 184, 0.28);
            padding: 0.16rem 0.48rem;
            border-radius: 6px;
            margin: 0.12rem 0.3rem 0.12rem 0;
        }

        /* Defanged URL box */
        .url-box {
            background: #0F172A;
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
            font-family: "SFMono-Regular", Consolas, monospace;
            font-size: 0.80rem;
            color: #7DD3FC;
            word-break: break-all;
            margin-bottom: 0.45rem;
        }

        /* KPI Cards */
        .kpi-card {
            background: #111827;
            border: 1px solid var(--soc-border);
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.5rem;
        }

        .kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }

        .kpi-value {
            font-family: "SFMono-Regular", Consolas, monospace;
            font-size: 1.55rem;
            font-weight: 800;
            color: #F8FAFC;
        }

        .kpi-subtext {
            font-size: 0.74rem;
            color: #94A3B8;
            margin-top: 0.22rem;
        }

        /* Copilot source & PII Guard badges */
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.65rem;
        }

        .copilot-pill {
            display: inline-block;
            font-family: "SFMono-Regular", Consolas, monospace;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 0.28rem 0.65rem;
            border-radius: 999px;
        }

        .copilot-pill-llm {
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.13);
            border: 1px solid rgba(56, 189, 248, 0.42);
        }

        .copilot-pill-fallback {
            color: #FBBF24;
            background: rgba(245, 158, 11, 0.13);
            border: 1px solid rgba(251, 191, 36, 0.40);
        }

        .pii-pill-masked {
            color: #C084FC;
            background: rgba(168, 85, 247, 0.14);
            border: 1px solid rgba(192, 132, 252, 0.42);
        }

        .pii-pill-clean {
            color: #34D399;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(52, 211, 153, 0.36);
        }

        /* Header Forensics Panel */
        .forensics-card {
            background: #111827;
            border: 1px solid rgba(56, 189, 248, 0.26);
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            margin: 0.85rem 0 1rem 0;
        }

        .forensics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.65rem;
            margin: 0.55rem 0 0.75rem 0;
        }

        .forensics-item {
            background: #0F172A;
            border: 1px solid rgba(148, 163, 184, 0.20);
            border-radius: 8px;
            padding: 0.5rem 0.7rem;
        }

        .forensics-key {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            font-weight: 700;
            margin-bottom: 0.18rem;
        }

        .forensics-val {
            font-family: "SFMono-Regular", Consolas, monospace;
            font-size: 0.79rem;
            color: #E2E8F0;
            word-break: break-all;
        }

        .auth-pill {
            display: inline-block;
            font-family: "SFMono-Regular", Consolas, monospace;
            font-size: 0.73rem;
            font-weight: 700;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            margin-right: 0.4rem;
            margin-top: 0.2rem;
        }

        .auth-pass {
            color: #34D399;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(52, 211, 153, 0.42);
        }

        .auth-fail {
            color: #F87171;
            background: rgba(239, 68, 68, 0.16);
            border: 1px solid rgba(248, 113, 113, 0.48);
        }

        .auth-warn {
            color: #FBBF24;
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(251, 191, 36, 0.42);
        }

        .auth-neutral {
            color: #CBD5E1;
            background: rgba(148, 163, 184, 0.12);
            border: 1px solid rgba(148, 163, 184, 0.32);
        }

        /* Privacy Banner */
        .privacy-banner {
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 10px;
            padding: 0.75rem 1rem;
            font-size: 0.86rem;
            color: #CBD5E1;
            margin-bottom: 1rem;
        }

        /* Sidebar refinement */
        section[data-testid="stSidebar"] {
            background-color: #0D1424;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }

        .stTabs [data-baseweb="tab"] {
            background-color: #111827;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px 10px 0 0;
            padding: 0.6rem 1.2rem;
            font-weight: 600;
            color: #CBD5E1;
        }

        .stTabs [aria-selected="true"] {
            background-color: #16243D !important;
            border-color: rgba(56, 189, 248, 0.5) !important;
            color: #38BDF8 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state(presets: List[Dict[str, Any]]) -> None:
    if "lang" not in st.session_state:
        st.session_state.lang = "en"
    if "scan_input" not in st.session_state:
        st.session_state.scan_input = ""
    if "active_preset_id" not in st.session_state:
        st.session_state.active_preset_id = None
    if "ollama_status" not in st.session_state:
        st.session_state.ollama_status = check_ollama_status()
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = DEFAULT_OLLAMA_MODEL
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "preset_lookup" not in st.session_state:
        st.session_state.preset_lookup = {p["id"]: p for p in presets}
    if "eml_forensics" not in st.session_state:
        st.session_state.eml_forensics = None
    if "eml_file_signature" not in st.session_state:
        st.session_state.eml_file_signature = None
    if "eml_uploader_nonce" not in st.session_state:
        st.session_state.eml_uploader_nonce = 0


def _on_language_change() -> None:
    new_lang = "pt" if st.session_state.lang_selector == "Português (BR)" else "en"
    st.session_state.lang = new_lang
    # If the user currently has a demo preset loaded, seamlessly translate its text too
    preset_id = st.session_state.get("active_preset_id")
    if preset_id and preset_id in st.session_state.preset_lookup:
        st.session_state.scan_input = st.session_state.preset_lookup[preset_id][new_lang]["content"]


def _load_preset_callback(preset_id: str) -> None:
    lang = st.session_state.lang
    preset = st.session_state.preset_lookup[preset_id]
    st.session_state.scan_input = preset[lang]["content"]
    st.session_state.active_preset_id = preset_id
    st.session_state.eml_forensics = None
    st.session_state.eml_file_signature = None
    st.session_state.eml_uploader_nonce += 1


def _clear_input_callback() -> None:
    st.session_state.scan_input = ""
    st.session_state.active_preset_id = None
    st.session_state.last_result = None
    st.session_state.eml_forensics = None
    st.session_state.eml_file_signature = None
    st.session_state.eml_uploader_nonce += 1


def _submit_feedback_callback(scan_id: int, feedback: str) -> None:
    record_feedback(scan_id=scan_id, feedback=feedback)
    if st.session_state.last_result and st.session_state.last_result.get("scan_id") == scan_id:
        st.session_state.last_result["analyst_feedback"] = feedback


def _render_sidebar(locales: Dict[str, Dict[str, Any]]) -> tuple[str, Dict[str, Any], str]:
    lang = st.session_state.lang
    loc = locales[lang]
    sb = loc["sidebar"]

    with st.sidebar:
        st.markdown(f"### {loc['app_title']}")
        st.radio(
            sb["language_label"],
            options=["English", "Português (BR)"],
            index=0 if lang == "en" else 1,
            key="lang_selector",
            on_change=_on_language_change,
            horizontal=True,
        )

        # Re-read locale immediately in case language changed
        lang = st.session_state.lang
        loc = locales[lang]
        sb = loc["sidebar"]

        st.divider()
        st.markdown(f"**{sb['ollama_section']}**")

        ollama_status = st.session_state.ollama_status
        if ollama_status.online:
            st.markdown(
                f"""
                <div class="status-badge status-online">
                    <span class="status-dot" style="background:#34D399;"></span>
                    {html.escape(sb["status_online"])}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="status-badge status-offline">
                    <span class="status-dot" style="background:#FBBF24;"></span>
                    {html.escape(sb["status_offline"])}
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Build model dropdown options (always include llama3.2 as default)
        model_options: List[str] = []
        if ollama_status.online and ollama_status.models:
            # Put llama3.2 variant first if installed
            resolved_default = resolve_installed_model(DEFAULT_OLLAMA_MODEL, ollama_status.models)
            if resolved_default:
                model_options.append(resolved_default)
            for m in ollama_status.models:
                if m not in model_options:
                    model_options.append(m)
            if not resolved_default and DEFAULT_OLLAMA_MODEL not in model_options:
                model_options.insert(0, DEFAULT_OLLAMA_MODEL)
        else:
            model_options = [DEFAULT_OLLAMA_MODEL, "llama3.1", "mistral", "qwen2.5:7b"]

        default_idx = (
            model_options.index(st.session_state.selected_model)
            if st.session_state.selected_model in model_options
            else 0
        )

        selected_model = st.selectbox(
            sb["model_label"],
            options=model_options,
            index=default_idx,
            help=sb["model_help"],
        )
        st.session_state.selected_model = selected_model

        if ollama_status.online and not resolve_installed_model(selected_model, ollama_status.models):
            st.caption(sb["model_not_found"].format(model=selected_model))

        if st.button(sb["refresh_ollama"], width="stretch"):
            st.session_state.ollama_status = check_ollama_status()
            st.rerun()

        st.divider()
        st.markdown(f"**{sb['engine_status_section']}**")
        st.caption(f"● {sb['ml_status_ready']}")

        st.divider()
        st.markdown(f"**{sb['privacy_section']}**")
        st.caption(sb["privacy_note"])

        st.divider()
        st.markdown(f"**{sb['audit_section']}**")
        if st.button(sb["clear_audit_btn"], width="stretch"):
            clear_logs()
            st.session_state.last_result = None
            st.success(sb["clear_audit_success"])

    return lang, loc, selected_model


def _auth_pill_class(status: str) -> str:
    st_low = status.lower()
    if st_low in {"pass", "bestguesspass"}:
        return "auth-pass"
    if st_low == "fail":
        return "auth-fail"
    if st_low in {"softfail", "permerror", "temperror", "policy"}:
        return "auth-warn"
    return "auth-neutral"


def _render_header_forensics_panel(forensics: EmlParseResult, loc: Dict[str, Any]) -> None:
    sc = loc["scanner"]
    not_present = sc["forensics_not_present"]

    def _safe_domain(dom: str) -> str:
        return dom.replace(".", "[.]") if dom else not_present

    spoof_cls = "auth-fail" if forensics.spoofing_detected else "auth-pass"
    spoof_txt = (
        sc["forensics_spoofing_alert"]
        if forensics.spoofing_detected
        else sc["forensics_spoofing_clean"]
    )

    st.markdown(
        f"""
        <div class="forensics-card">
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.5rem;">
                <strong style="color:#F8FAFC; font-size:0.95rem;">📧 {html.escape(sc['forensics_heading'])} — <code>{html.escape(forensics.filename)}</code></strong>
                <span class="auth-pill {spoof_cls}">{html.escape(spoof_txt)}</span>
            </div>
            <div class="forensics-grid">
                <div class="forensics-item">
                    <div class="forensics-key">{html.escape(sc['forensics_from'])}</div>
                    <div class="forensics-val">{html.escape(_safe_domain(forensics.from_domain))}</div>
                </div>
                <div class="forensics-item">
                    <div class="forensics-key">{html.escape(sc['forensics_reply_to'])}</div>
                    <div class="forensics-val">{html.escape(_safe_domain(forensics.reply_to_domain))}</div>
                </div>
                <div class="forensics-item">
                    <div class="forensics-key">{html.escape(sc['forensics_return_path'])}</div>
                    <div class="forensics-val">{html.escape(_safe_domain(forensics.return_path_domain))}</div>
                </div>
            </div>
            <div>
                <span class="auth-pill {_auth_pill_class(forensics.spf_status)}">SPF: {html.escape(forensics.spf_status.upper())}</span>
                <span class="auth-pill {_auth_pill_class(forensics.dkim_status)}">DKIM: {html.escape(forensics.dkim_status.upper())}</span>
                <span class="auth-pill {_auth_pill_class(forensics.dmarc_status)}">DMARC: {html.escape(forensics.dmarc_status.upper())}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_pii_badge_html(pii_result: Optional[PIIMaskResult], loc: Dict[str, Any]) -> str:
    sc = loc["scanner"]
    if pii_result is None or pii_result.total_masked == 0:
        return (
            f'<span class="copilot-pill pii-pill-clean">🛡️ {html.escape(sc["pii_badge_clean"])}</span>'
        )
    cat_labels = {
        "email": sc["pii_cat_email"],
        "cpf": sc["pii_cat_cpf"],
        "cnpj": sc["pii_cat_cnpj"],
        "api_key": sc["pii_cat_api_key"],
        "ipv4": sc["pii_cat_ipv4"],
    }
    parts = [
        f"{cat_labels[k]}: {v}"
        for k, v in pii_result.counts.items()
        if v > 0 and k in cat_labels
    ]
    breakdown = " • ".join(parts)
    badge_text = sc["pii_badge_masked"].format(
        count=pii_result.total_masked,
        breakdown=breakdown,
    )
    return f'<span class="copilot-pill pii-pill-masked">🛡️ {html.escape(badge_text)}</span>'


def _render_feedback_and_export(
    saved: Dict[str, Any],
    narrative_to_show: str,
    lang: str,
    loc: Dict[str, Any],
) -> None:
    sc = loc["scanner"]
    scan_id = saved.get("scan_id")
    current_fb = saved.get("analyst_feedback")

    st.markdown(f"##### {sc['feedback_heading']}")
    fb1, fb2, exp_col = st.columns([1.15, 1.25, 1.6], gap="small")

    with fb1:
        if scan_id is not None:
            st.button(
                f"✅ {sc['feedback_confirm_btn']}",
                key="btn_feedback_confirm",
                type="primary" if current_fb == "confirmed" else "secondary",
                width="stretch",
                on_click=_submit_feedback_callback,
                args=(scan_id, "confirmed"),
            )
    with fb2:
        if scan_id is not None:
            st.button(
                f"🚩 {sc['feedback_fp_btn']}",
                key="btn_feedback_fp",
                type="primary" if current_fb == "false_positive" else "secondary",
                width="stretch",
                on_click=_submit_feedback_callback,
                args=(scan_id, "false_positive"),
            )
    with exp_col:
        report_md = build_incident_report_markdown(
            assessment=saved["assessment"],
            narrative=narrative_to_show,
            locale=loc,
            used_llm=saved["used_llm"],
            model=saved["model"],
            pii_result=saved.get("pii_result"),
            scan_id=scan_id,
            analyst_feedback=current_fb,
            timestamp_utc=saved.get("timestamp_utc"),
        )
        file_suffix = f"scan_{scan_id}" if scan_id is not None else "local"
        st.download_button(
            label=f"⬇️ {sc['export_md_btn']}",
            data=report_md.encode("utf-8"),
            file_name=f"aegislocal_incident_{file_suffix}_{lang}.md",
            mime="text/markdown",
            key="btn_export_incident_md",
            width="stretch",
        )

    if current_fb == "confirmed":
        st.success(f"✅ {sc['feedback_confirmed_msg']}")
    elif current_fb == "false_positive":
        st.warning(f"🚩 {sc['feedback_fp_msg']}")


def _render_verdict_and_telemetry(assessment: Any, loc: Dict[str, Any]) -> None:
    sc = loc["scanner"]
    cls_key = assessment.classification
    palette = SEVERITY_COLORS[cls_key]
    cls_label = loc["classifications"][cls_key]
    cls_summary = loc["classification_summaries"][cls_key]

    st.markdown(f"#### {sc['results_heading']}")
    st.markdown(
        f"""
        <div class="verdict-card" style="border-color: {palette['border']};">
            <div class="verdict-top">
                <div>
                    <span class="risk-badge" style="color:{palette['fg']}; background:{palette['bg']}; border:1px solid {palette['border']};">
                        {html.escape(cls_label)}
                    </span>
                </div>
                <div class="risk-score-big" style="color:{palette['fg']};">
                    {assessment.risk_score}<span style="font-size:0.95rem; color:#94A3B8;"> / 100</span>
                </div>
            </div>
            <div class="risk-bar-track">
                <div class="risk-bar-fill" style="width:{assessment.risk_score}%; background:{palette['bar']};"></div>
            </div>
            <div style="color:#E2E8F0; font-size:0.93rem;">{html.escape(cls_summary)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{html.escape(sc['heuristic_score_label'])}</div>
                <div class="kpi-value">{assessment.heuristic_score}<span style="font-size:0.95rem; color:#94A3B8;">/100</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        ml_pct = assessment.ml_probability * 100.0
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{html.escape(sc['ml_score_label'])}</div>
                <div class="kpi-value">{ml_pct:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{html.escape(sc['urls_found_label'])}</div>
                <div class="kpi-value">{len(assessment.extraction.urls)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if assessment.header_forensics is not None:
        _render_header_forensics_panel(assessment.header_forensics, loc)

    left_col, right_col = st.columns([1.35, 1.0], gap="large")
    with left_col:
        st.markdown(f"##### {sc['vectors_heading']}")
        if assessment.extraction.vectors:
            for vec in assessment.extraction.vectors:
                v_loc = loc["vectors"].get(vec.code, {"name": vec.code, "description": ""})
                chips_html = "".join(
                    f'<span class="evidence-chip">{html.escape(ev)}</span>'
                    for ev in vec.evidence
                )
                border_col = (
                    "#EF4444"
                    if vec.code
                    in {
                        "raw_ip_url",
                        "typosquatting",
                        "punycode_homograph",
                        "header_spoofing",
                        "email_auth_failure",
                    }
                    else "#F97316"
                )
                st.markdown(
                    f"""
                    <div class="vector-card" style="border-left-color:{border_col};">
                        <div class="vector-title-row">
                            <span class="vector-title">{html.escape(v_loc['name'])}</span>
                            <span class="vector-weight">+{vec.weight} pts</span>
                        </div>
                        <div class="vector-desc">{html.escape(v_loc['description'])}</div>
                        <div>{chips_html}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info(sc["no_vectors_msg"])

    with right_col:
        st.markdown(f"##### {sc['extracted_urls_heading']}")
        if assessment.extraction.defanged_urls:
            for d_url in assessment.extraction.defanged_urls:
                st.markdown(
                    f'<div class="url-box">{html.escape(d_url)}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption(sc["no_urls_msg"])


def _render_scanner_tab(
    lang: str,
    loc: Dict[str, Any],
    presets: List[Dict[str, Any]],
    classifier: LocalPhishingClassifier,
    selected_model: str,
) -> None:
    sc = loc["scanner"]

    st.markdown(f"#### {sc['presets_heading']}")
    st.caption(sc["presets_caption"])

    preset_cols = st.columns(2)
    for idx, preset in enumerate(presets):
        col = preset_cols[idx % 2]
        badge = (
            sc["preset_phishing_badge"]
            if preset["category"] == "phishing"
            else sc["preset_legit_badge"]
        )
        icon = "🔴" if preset["category"] == "phishing" else "🟢"
        label = f"{icon} [{badge}] {preset[lang]['label']}"
        with col:
            st.button(
                label,
                key=f"preset_btn_{preset['id']}",
                width="stretch",
                on_click=_load_preset_callback,
                args=(preset["id"],),
            )

    st.markdown("")
    uploaded_eml = st.file_uploader(
        sc["eml_uploader_label"],
        type=["eml"],
        key=f"eml_uploader_{st.session_state.eml_uploader_nonce}",
        help=sc["eml_uploader_help"],
    )
    if uploaded_eml is not None:
        file_sig = f"{uploaded_eml.name}:{uploaded_eml.size}"
        if file_sig != st.session_state.eml_file_signature:
            try:
                parsed_eml = parse_eml_bytes(
                    uploaded_eml.getvalue(),
                    filename=uploaded_eml.name,
                )
                st.session_state.eml_forensics = parsed_eml
                st.session_state.eml_file_signature = file_sig
                st.session_state.scan_input = parsed_eml.combined_text
                st.session_state.active_preset_id = None
            except Exception as exc:
                st.error(sc["eml_parse_error"].format(error=exc))
        if st.session_state.eml_forensics is not None:
            st.caption(
                f"📎 {sc['eml_loaded_caption'].format(filename=st.session_state.eml_forensics.filename)}"
            )
    elif st.session_state.eml_file_signature is not None:
        st.session_state.eml_forensics = None
        st.session_state.eml_file_signature = None

    text_input = st.text_area(
        sc["input_label"],
        key="scan_input",
        height=210,
        placeholder=sc["input_placeholder"],
    )

    # If user manually edited away from preset text, clear active preset tracking
    active_pid = st.session_state.get("active_preset_id")
    if active_pid and active_pid in st.session_state.preset_lookup:
        expected = st.session_state.preset_lookup[active_pid][lang]["content"]
        if text_input != expected:
            st.session_state.active_preset_id = None

    b1, b2, _ = st.columns([1.6, 0.8, 2.6])
    with b1:
        run_clicked = st.button(sc["analyze_btn"], type="primary", width="stretch")
    with b2:
        st.button(sc["clear_btn"], width="stretch", on_click=_clear_input_callback)

    if run_clicked:
        active_forensics = st.session_state.eml_forensics
        if (not text_input or not text_input.strip()) and active_forensics is None:
            st.warning(sc["empty_warning"])
            return

        analysis_text = text_input or (active_forensics.combined_text if active_forensics else "")

        # 1. Run local heuristic extractor + local ML classifier + hybrid risk fusion (+ .eml forensics)
        extraction = extract_features(analysis_text)
        ml_pred = classifier.predict(analysis_text)
        assessment = calculate_hybrid_risk(
            extraction,
            ml_pred,
            header_forensics=active_forensics,
        )

        # 2. Apply LGPD PII masking before local LLM inference
        pii_result = mask_pii(analysis_text)

        # Refresh Ollama status right before streaming
        st.session_state.ollama_status = check_ollama_status()

        st.divider()
        _render_verdict_and_telemetry(assessment, loc)

        # 3. Stream local Ollama verdict (using PII-masked text) or automatic rule-based fallback
        st.markdown(f"#### {sc['copilot_heading']}")
        token_stream, used_llm, resolved_model = stream_soc_analysis(
            raw_text=pii_result.masked_text,
            assessment=assessment,
            lang=lang,
            locale=loc,
            model=selected_model,
        )

        if used_llm:
            badge_text = sc["copilot_badge_llm"].format(model=resolved_model)
            copilot_badge_html = (
                f'<span class="copilot-pill copilot-pill-llm">{html.escape(badge_text)}</span>'
            )
        else:
            copilot_badge_html = (
                f'<span class="copilot-pill copilot-pill-fallback">{html.escape(sc["copilot_badge_fallback"])}</span>'
            )

        pii_badge_html = _format_pii_badge_html(pii_result, loc)
        st.markdown(
            f'<div class="badge-row">{copilot_badge_html}{pii_badge_html}</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            final_narrative = st.write_stream(token_stream)

        # 4. Privacy-First SQLite Audit Log (strictly metadata, ZERO raw email body stored)
        scan_id = log_scan(
            language=lang,
            risk_score=assessment.risk_score,
            classification=assessment.classification,
            url_count=len(assessment.extraction.urls),
            triggered_vectors=assessment.triggered_vectors,
            used_llm=used_llm,
        )
        st.caption(f"🔒 {sc['audit_logged_caption']}")

        st.session_state.last_result = {
            "assessment": assessment,
            "narrative": str(final_narrative),
            "used_llm": used_llm,
            "model": resolved_model,
            "lang": lang,
            "pii_result": pii_result,
            "scan_id": scan_id,
            "analyst_feedback": None,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }

        _render_feedback_and_export(
            st.session_state.last_result,
            str(final_narrative),
            lang,
            loc,
        )

    elif st.session_state.last_result is not None:
        saved = st.session_state.last_result
        assessment = saved["assessment"]
        st.divider()
        _render_verdict_and_telemetry(assessment, loc)

        st.markdown(f"#### {sc['copilot_heading']}")
        if saved["used_llm"]:
            badge_text = sc["copilot_badge_llm"].format(model=saved["model"])
            copilot_badge_html = (
                f'<span class="copilot-pill copilot-pill-llm">{html.escape(badge_text)}</span>'
            )
            narrative_to_show = saved["narrative"]
        else:
            copilot_badge_html = (
                f'<span class="copilot-pill copilot-pill-fallback">{html.escape(sc["copilot_badge_fallback"])}</span>'
            )
            # Re-render deterministic fallback dynamically in the active UI language
            narrative_to_show = build_rule_based_fallback(assessment, loc)

        pii_badge_html = _format_pii_badge_html(saved.get("pii_result"), loc)
        st.markdown(
            f'<div class="badge-row">{copilot_badge_html}{pii_badge_html}</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(narrative_to_show)

        _render_feedback_and_export(saved, narrative_to_show, lang, loc)


def _render_analytics_tab(loc: Dict[str, Any]) -> None:
    an = loc["analytics"]
    vectors_loc = loc["vectors"]
    cls_loc = loc["classifications"]

    st.markdown(f"#### {an['heading']}")
    st.markdown(
        f'<div class="privacy-banner">🔒 {html.escape(an["privacy_banner"])}</div>',
        unsafe_allow_html=True,
    )

    summary = get_analytics_summary()
    if summary["total_scans"] == 0:
        st.info(an["empty_state"])
        return

    precision_val = (
        f"{summary['model_precision']:.1f}%"
        if summary.get("model_precision") is not None
        else an["kpi_precision_na"]
    )
    precision_sub = (
        an["kpi_precision_subtext"].format(
            confirmed=summary["feedback_confirmed"],
            total=summary["feedback_total"],
        )
        if summary.get("feedback_total", 0) > 0
        else an["kpi_precision_empty_subtext"]
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        (an["kpi_total_scans"], str(summary["total_scans"]), "#F8FAFC", ""),
        (an["kpi_high_risk_rate"], f"{summary['high_risk_rate']:.1f}%", "#F87171", ""),
        (an["kpi_avg_score"], f"{summary['avg_risk_score']:.1f}", "#38BDF8", ""),
        (an["kpi_llm_rate"], f"{summary['llm_assisted_rate']:.1f}%", "#34D399", ""),
        (an["kpi_model_precision"], precision_val, "#C084FC", precision_sub),
    ]
    for col, (label, val, color, sub) in zip((c1, c2, c3, c4, c5), kpis):
        sub_html = f'<div class="kpi-subtext">{html.escape(sub)}</div>' if sub else ""
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{html.escape(label)}</div>
                    <div class="kpi-value" style="color:{color};">{html.escape(val)}</div>
                    {sub_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")
    ch1, ch2 = st.columns([1.35, 1.0], gap="large")

    with ch1:
        st.markdown(f"##### {an['chart_vectors_heading']}")
        if summary["vector_counts"]:
            vec_df = pd.DataFrame(
                [
                    {
                        "vector": vectors_loc.get(code, {}).get("name", code),
                        "count": count,
                    }
                    for code, count in summary["vector_counts"].items()
                ]
            )
            vec_chart = (
                alt.Chart(vec_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#38BDF8")
                .encode(
                    x=alt.X("count:Q", title=an["chart_x_count"], axis=alt.Axis(tickMinStep=1)),
                    y=alt.Y("vector:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
                    tooltip=[
                        alt.Tooltip("vector:N", title=an["chart_y_vector"]),
                        alt.Tooltip("count:Q", title=an["chart_x_count"]),
                    ],
                )
                .properties(height=280)
                .configure_view(strokeWidth=0)
                .configure_axis(
                    labelColor="#CBD5E1",
                    titleColor="#94A3B8",
                    gridColor="rgba(148, 163, 184, 0.14)",
                )
            )
            st.altair_chart(vec_chart, width="stretch")
        else:
            st.info(an["chart_no_vectors"])

    with ch2:
        st.markdown(f"##### {an['chart_severity_heading']}")
        order = ["low", "medium", "high", "critical"]
        sev_df = pd.DataFrame(
            [
                {
                    "tier": cls_loc[k],
                    "count": summary["classification_counts"].get(k, 0),
                    "color": SEVERITY_COLORS[k]["bar"],
                }
                for k in order
            ]
        )
        sev_chart = (
            alt.Chart(sev_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("tier:N", sort=[cls_loc[k] for k in order], title=None),
                y=alt.Y("count:Q", title=an["chart_x_count"], axis=alt.Axis(tickMinStep=1)),
                color=alt.Color("color:N", scale=None, legend=None),
                tooltip=[
                    alt.Tooltip("tier:N", title=an["col_classification"]),
                    alt.Tooltip("count:Q", title=an["chart_x_count"]),
                ],
            )
            .properties(height=280)
            .configure_view(strokeWidth=0)
            .configure_axis(
                labelColor="#CBD5E1",
                titleColor="#94A3B8",
                gridColor="rgba(148, 163, 184, 0.14)",
                labelAngle=0,
            )
        )
        st.altair_chart(sev_chart, width="stretch")

    logs = fetch_recent_logs(limit=100)
    hdr_col, csv_col = st.columns([2.4, 1.0])
    with hdr_col:
        st.markdown(f"##### {an['table_heading']}")
    with csv_col:
        csv_data = export_audit_logs_csv(fetch_recent_logs(limit=10000))
        st.download_button(
            label=f"⬇️ {an['export_csv_btn']}",
            data=csv_data.encode("utf-8"),
            file_name="aegislocal_audit_log_anonymized.csv",
            mime="text/csv",
            key="btn_export_audit_csv",
            width="stretch",
        )

    fb_map = {
        "confirmed": an["feedback_confirmed"],
        "false_positive": an["feedback_false_positive"],
        None: an["feedback_pending"],
    }
    table_rows = []
    for row in logs:
        translated_vecs = [
            vectors_loc.get(code, {}).get("name", code)
            for code in row["triggered_vectors"]
        ]
        table_rows.append(
            {
                an["col_id"]: row["id"],
                an["col_timestamp"]: row["timestamp"],
                an["col_language"]: row["language"].upper(),
                an["col_score"]: row["risk_score"],
                an["col_classification"]: cls_loc.get(row["classification"], row["classification"].upper()),
                an["col_urls"]: row["url_count"],
                an["col_vectors"]: ", ".join(translated_vecs) if translated_vecs else an["none_label"],
                an["col_llm"]: an["yes"] if row["used_llm"] else an["no"],
                an["col_feedback"]: fb_map.get(row.get("analyst_feedback"), an["feedback_pending"]),
            }
        )

    st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="AegisLocal SOC v2.0 — Offline AI Phishing Triage",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_db()
    locales = load_locales()
    presets = load_presets()
    _init_session_state(presets)
    inject_executive_soc_css()

    lang, loc, selected_model = _render_sidebar(locales)
    classifier = get_classifier()

    # Executive Top Header Banner
    st.markdown(
        f"""
        <div class="soc-header">
            <div>
                <h1 class="soc-brand-title">🛡️ {html.escape(loc['app_title'])}</h1>
                <p class="soc-brand-subtitle">{html.escape(loc['app_subtitle'])}</p>
            </div>
            <div class="soc-privacy-pill">{html.escape(loc['privacy_pill'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_scanner, tab_analytics = st.tabs(
        [f"🔍 {loc['tabs']['scanner']}", f"📊 {loc['tabs']['analytics']}"]
    )

    with tab_scanner:
        _render_scanner_tab(lang, loc, presets, classifier, selected_model)

    with tab_analytics:
        _render_analytics_tab(loc)


if __name__ == "__main__":
    main()
