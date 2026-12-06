"""Local offline hybrid phishing detection and SOC triage engine (v2.0)."""

from .audit_logger import (
    clear_logs,
    fetch_recent_logs,
    get_analytics_summary,
    init_db,
    log_scan,
    record_feedback,
)
from .eml_parser import EmlParseResult, parse_eml_bytes, parse_eml_text
from .feature_extractor import ExtractionResult, ThreatVectorMatch, defang_url, extract_features
from .ml_classifier import LocalPhishingClassifier, MLPrediction
from .ollama_copilot import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaStatus,
    build_rule_based_fallback,
    check_ollama_status,
    resolve_installed_model,
    stream_soc_analysis,
)
from .pii_masker import PIIMaskResult, mask_pii
from .report_exporter import build_incident_report_markdown, export_audit_logs_csv
from .risk_scorer import RiskAssessment, calculate_hybrid_risk, classify_score

__all__ = [
    "EmlParseResult",
    "parse_eml_bytes",
    "parse_eml_text",
    "PIIMaskResult",
    "mask_pii",
    "ExtractionResult",
    "ThreatVectorMatch",
    "defang_url",
    "extract_features",
    "LocalPhishingClassifier",
    "MLPrediction",
    "RiskAssessment",
    "calculate_hybrid_risk",
    "classify_score",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_URL",
    "OllamaStatus",
    "check_ollama_status",
    "resolve_installed_model",
    "build_rule_based_fallback",
    "stream_soc_analysis",
    "init_db",
    "log_scan",
    "record_feedback",
    "fetch_recent_logs",
    "get_analytics_summary",
    "clear_logs",
    "build_incident_report_markdown",
    "export_audit_logs_csv",
]
