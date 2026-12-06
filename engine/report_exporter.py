"""Offline SOC incident ticket (.md) and anonymized audit log (.csv) exporters."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .pii_masker import PIIMaskResult
from .risk_scorer import RiskAssessment


def build_incident_report_markdown(
    assessment: RiskAssessment,
    narrative: str,
    locale: Dict[str, Any],
    used_llm: bool,
    model: str,
    pii_result: Optional[PIIMaskResult] = None,
    scan_id: Optional[int] = None,
    analyst_feedback: Optional[str] = None,
    timestamp_utc: Optional[str] = None,
) -> str:
    """Build a clean, structured Markdown SOC incident triage ticket in the active language."""
    rep = locale["report"]
    sc = locale["scanner"]
    vectors_loc = locale["vectors"]
    cls_label = locale["classifications"].get(
        assessment.classification, assessment.classification.upper()
    )
    cls_summary = locale["classification_summaries"].get(assessment.classification, "")
    ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    ticket_id = f"SOC-{scan_id:05d}" if scan_id is not None else "SOC-LOCAL"

    engine_label = (
        sc["copilot_badge_llm"].format(model=model)
        if used_llm
        else sc["copilot_badge_fallback"]
    )

    if analyst_feedback == "confirmed":
        fb_label = rep["feedback_confirmed"]
    elif analyst_feedback == "false_positive":
        fb_label = rep["feedback_false_positive"]
    else:
        fb_label = rep["feedback_pending"]

    pii_count = pii_result.total_masked if pii_result else 0

    lines: List[str] = [
        f"# {rep['title']} — {ticket_id}",
        "",
        f"## {rep['metadata_heading']}",
        f"| {rep['field_col']} | {rep['value_col']} |",
        "| :--- | :--- |",
        f"| **{rep['ticket_id_label']}** | `{ticket_id}` |",
        f"| **{rep['timestamp_label']}** | `{ts}` |",
        f"| **{sc['classification_label']}** | **{cls_label}** |",
        f"| **{sc['risk_score_label']}** | `{assessment.risk_score} / 100` |",
        f"| **{sc['heuristic_score_label']}** | `{assessment.heuristic_score} / 100` |",
        f"| **{sc['ml_score_label']}** | `{assessment.ml_probability * 100:.1f}%` |",
        f"| **{rep['copilot_engine_label']}** | {engine_label} |",
        f"| **{rep['pii_masked_label']}** | `{pii_count}` |",
        f"| **{rep['analyst_feedback_label']}** | {fb_label} |",
        "",
        f"> **{cls_label}:** {cls_summary}",
        "",
    ]

    # Header forensics section when .eml input was analyzed
    if assessment.header_forensics is not None:
        hf = assessment.header_forensics
        def _defang(dom: str) -> str:
            return dom.replace(".", "[.]") if dom else rep["not_present"]

        lines.extend(
            [
                f"## {rep['forensics_heading']}",
                f"- **{rep['eml_file_label']}:** `{hf.filename}`",
                f"- **From Domain:** `{_defang(hf.from_domain)}`",
                f"- **Reply-To Domain:** `{_defang(hf.reply_to_domain)}`",
                f"- **Return-Path Domain:** `{_defang(hf.return_path_domain)}`",
                f"- **SPF:** `{hf.spf_status.upper()}` | **DKIM:** `{hf.dkim_status.upper()}` | **DMARC:** `{hf.dmarc_status.upper()}`",
                f"- **{rep['spoofing_label']}:** `{rep['yes'] if hf.spoofing_detected else rep['no']}`",
                "",
            ]
        )

    lines.append(f"## {sc['vectors_heading']}")
    if assessment.extraction.vectors:
        for vec in assessment.extraction.vectors:
            v_loc = vectors_loc.get(vec.code, {"name": vec.code, "description": ""})
            ev_str = ", ".join(f"`{e}`" for e in vec.evidence) if vec.evidence else rep["none_label"]
            lines.append(f"- **{v_loc['name']}** (`+{vec.weight} pts`): {v_loc['description']}")
            lines.append(f"  - *{rep['evidence_label']}:* {ev_str}")
    else:
        lines.append(f"- {sc['no_vectors_msg']}")

    lines.extend(["", f"## {sc['extracted_urls_heading']}"])
    if assessment.extraction.defanged_urls:
        for d_url in assessment.extraction.defanged_urls:
            lines.append(f"- `{d_url}`")
    else:
        lines.append(f"- {sc['no_urls_msg']}")

    lines.extend(
        [
            "",
            f"## {sc['copilot_heading']}",
            narrative.strip(),
            "",
            "---",
            f"*{rep['privacy_footer']}*",
            "",
        ]
    )

    return "\n".join(lines)


def export_audit_logs_csv(logs: List[Dict[str, Any]]) -> str:
    """Serialize strictly anonymized audit log entries to an RFC-4180 CSV string."""
    output = io.StringIO()
    fieldnames = [
        "id",
        "timestamp_utc",
        "language",
        "risk_score",
        "classification",
        "url_count",
        "triggered_vectors",
        "used_llm",
        "analyst_feedback",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for row in logs:
        writer.writerow(
            {
                "id": row["id"],
                "timestamp_utc": row["timestamp"],
                "language": row["language"],
                "risk_score": row["risk_score"],
                "classification": row["classification"],
                "url_count": row["url_count"],
                "triggered_vectors": ";".join(row.get("triggered_vectors", [])),
                "used_llm": "true" if row.get("used_llm") else "false",
                "analyst_feedback": row.get("analyst_feedback") or "pending",
            }
        )
    return output.getvalue()
