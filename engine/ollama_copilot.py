"""Local Ollama SOC Analyst Copilot with streaming output and deterministic fallback.

Connects strictly to http://localhost:11434 (zero external cloud APIs).
If Ollama is offline, unreachable, or the requested model is unavailable,
seamlessly falls back to localized rule-based SOC explanations and action plans.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests

from .pii_masker import mask_pii
from .risk_scorer import RiskAssessment


DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"


def get_ollama_base_url() -> str:
    """Resolve local Ollama base URL, defaulting strictly to localhost:11434."""
    return os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)


@dataclass
class OllamaStatus:
    """Connection status and available local models from Ollama."""

    online: bool
    models: List[str] = field(default_factory=list)
    error: Optional[str] = None


def check_ollama_status(
    base_url: Optional[str] = None,
    timeout: float = 1.5,
) -> OllamaStatus:
    """Ping local Ollama /api/tags endpoint to check availability and installed models."""
    resolved_url = (base_url or get_ollama_base_url()).rstrip("/")
    try:
        resp = requests.get(f"{resolved_url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        raw_models = payload.get("models", [])
        model_names: List[str] = []
        for entry in raw_models:
            name = entry.get("name") or entry.get("model")
            if name and name not in model_names:
                model_names.append(str(name))
        return OllamaStatus(online=True, models=model_names)
    except Exception as exc:
        return OllamaStatus(online=False, models=[], error=str(exc))


def resolve_installed_model(requested_model: str, installed_models: List[str]) -> Optional[str]:
    """Match requested model name (e.g. 'llama3.2') against installed tags (e.g. 'llama3.2:latest')."""
    if not requested_model or not installed_models:
        return None
    if requested_model in installed_models:
        return requested_model
    req_base = requested_model.split(":")[0].lower()
    for installed in installed_models:
        if installed.lower() == f"{req_base}:latest" or installed.split(":")[0].lower() == req_base:
            return installed
    return None


def build_rule_based_fallback(assessment: RiskAssessment, locale: Dict[str, Any]) -> str:
    """Generate a concise, structured SOC analyst verdict and action plan without an LLM."""
    fb = locale["fallback"]
    vectors_loc = locale["vectors"]

    ml_pct = round(assessment.ml_probability * 100.0, 1)
    verdict_key = f"{assessment.classification}_verdict"
    verdict_text = fb[verdict_key].format(
        score=assessment.risk_score,
        h_score=assessment.heuristic_score,
        ml_prob=ml_pct,
    )

    lines: List[str] = [
        f"### {fb['verdict_header']}",
        verdict_text,
        "",
        f"### {fb['drivers_header']}",
    ]

    if assessment.extraction.vectors:
        for vec in assessment.extraction.vectors:
            v_info = vectors_loc.get(vec.code, {"name": vec.code, "description": ""})
            evidence_str = f" (`{', '.join(vec.evidence[:3])}`)" if vec.evidence else ""
            lines.append(f"- **{v_info['name']}**{evidence_str}: {v_info['description']}")
        lines.append(f"- {fb['ml_driver'].format(ml_prob=ml_pct)}")
    else:
        lines.append(f"- {fb['no_drivers'].format(ml_prob=ml_pct)}")

    lines.append("")
    lines.append(f"### {fb['actions_header']}")

    action_items: List[str] = []
    for vec in assessment.extraction.vectors:
        v_info = vectors_loc.get(vec.code)
        if v_info and v_info.get("action") and v_info["action"] not in action_items:
            action_items.append(v_info["action"])

    defaults = (
        fb["default_low_actions"]
        if assessment.classification == "low"
        else fb["default_elevated_actions"]
    )
    for item in defaults:
        if item not in action_items:
            action_items.append(item)

    for idx, action in enumerate(action_items[:5], start=1):
        lines.append(f"{idx}. {action}")

    return "\n".join(lines)


def _build_ollama_messages(
    raw_text: str,
    assessment: RiskAssessment,
    lang: str,
    locale: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Create a grounded, concise SOC triage prompt in the selected UI language."""
    target_language = "Brazilian Portuguese (PT-BR)" if lang == "pt" else "English"
    vectors_loc = locale["vectors"]

    vector_summaries = []
    for v in assessment.extraction.vectors:
        v_name = vectors_loc.get(v.code, {}).get("name", v.code)
        ev = ", ".join(v.evidence[:3])
        vector_summaries.append(f"- {v_name} (evidence: {ev})" if ev else f"- {v_name}")

    vectors_block = "\n".join(vector_summaries) if vector_summaries else "- None triggered"
    defanged_block = (
        ", ".join(assessment.extraction.defanged_urls[:5])
        if assessment.extraction.defanged_urls
        else "None"
    )

    # Apply PII / LGPD masking strictly before sending any context to Ollama
    pii_result = mask_pii(raw_text.strip())
    excerpt = pii_result.masked_text[:1200]

    header_block = ""
    if assessment.header_forensics is not None:
        hf = assessment.header_forensics
        header_block = (
            f"\nEML Header Forensics: "
            f"SPF={hf.spf_status}, DKIM={hf.dkim_status}, DMARC={hf.dmarc_status}, "
            f"Reply-To Mismatch={hf.reply_to_mismatch}, Return-Path Mismatch={hf.return_path_mismatch}\n"
        )

    system_prompt = (
        "You are a Senior SOC (Security Operations Center) Analyst specializing in phishing triage. "
        f"You MUST write your entire response strictly in {target_language}. "
        "Be executive, concise, accurate, and grounded ONLY in the telemetry provided. "
        "Format your response with exactly three short markdown headings:\n"
        "1. Executive SOC Verdict (2-3 sentences max)\n"
        "2. Key Risk Drivers (bullet points)\n"
        "3. User & SOC Action Plan (3-4 numbered actionable steps)\n"
        "Never include clickable URLs; keep all URLs defanged."
    )

    user_prompt = (
        f"Hybrid Risk Score: {assessment.risk_score}/100 ({assessment.classification.upper()})\n"
        f"Heuristic Score: {assessment.heuristic_score}/100\n"
        f"Local NLP ML Phishing Probability: {assessment.ml_probability * 100:.1f}%\n"
        f"Defanged URLs: {defanged_block}\n"
        f"{header_block}"
        f"Triggered Threat Vectors:\n{vectors_block}\n\n"
        f"Message Excerpt Analyzed Locally (LGPD PII-Masked):\n\"\"\"\n{excerpt}\n\"\"\""
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def stream_soc_analysis(
    raw_text: str,
    assessment: RiskAssessment,
    lang: str,
    locale: Dict[str, Any],
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: Optional[str] = None,
    connect_timeout: float = 2.0,
    read_timeout: float = 60.0,
) -> Tuple[Iterator[str], bool, str]:
    """Stream SOC triage verdict from local Ollama, or gracefully fall back to rules.

    Returns:
        (token_iterator, used_llm, resolved_model_name)
    """
    resolved_url = (base_url or get_ollama_base_url()).rstrip("/")
    fallback_text = build_rule_based_fallback(assessment, locale)

    status = check_ollama_status(base_url=resolved_url, timeout=min(connect_timeout, 1.5))
    if not status.online:
        return iter([fallback_text]), False, model

    resolved_model = resolve_installed_model(model, status.models)
    if not resolved_model:
        return iter([fallback_text]), False, model

    messages = _build_ollama_messages(raw_text, assessment, lang, locale)
    payload = {
        "model": resolved_model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.2,
            "num_predict": 420,
        },
    }

    try:
        response = requests.post(
            f"{resolved_url}/api/chat",
            json=payload,
            stream=True,
            timeout=(connect_timeout, read_timeout),
        )
        response.raise_for_status()
    except Exception:
        return iter([fallback_text]), False, resolved_model

    def _token_generator() -> Iterator[str]:
        emitted_any = False
        try:
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    chunk = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                content = chunk.get("message", {}).get("content", "")
                if content:
                    emitted_any = True
                    yield content
                if chunk.get("done"):
                    break
        except Exception:
            if not emitted_any:
                yield fallback_text
        finally:
            response.close()

        if not emitted_any:
            yield fallback_text

    return _token_generator(), True, resolved_model
