"""Hybrid risk scoring engine fusing heuristic indicators and local ML probability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .eml_parser import EmlParseResult
from .feature_extractor import ExtractionResult
from .ml_classifier import MLPrediction


HIGH_CONFIDENCE_TECHNICAL_VECTORS = {
    "raw_ip_url",
    "typosquatting",
    "punycode_homograph",
    "header_spoofing",
    "email_auth_failure",
}
HEADER_FORENSIC_VECTORS = {"header_spoofing", "email_auth_failure"}
SOCIAL_ENGINEERING_VECTORS = {"credential_harvesting", "financial_request", "urgency_coercion"}


@dataclass
class RiskAssessment:
    """Unified output of the hybrid phishing detection engine."""

    risk_score: int
    classification: str  # canonical: "low" | "medium" | "high" | "critical"
    heuristic_score: int
    ml_probability: float
    extraction: ExtractionResult
    ml_prediction: MLPrediction
    header_forensics: Optional[EmlParseResult] = None

    @property
    def triggered_vectors(self) -> List[str]:
        return self.extraction.vector_codes


def classify_score(score: int) -> str:
    """Map numeric risk score (0–100) to canonical SOC severity tier."""
    if score >= 80:
        return "critical"
    if score >= 60:
        return "high"
    if score >= 30:
        return "medium"
    return "low"


def calculate_hybrid_risk(
    extraction: ExtractionResult,
    ml_prediction: MLPrediction,
    header_forensics: Optional[EmlParseResult] = None,
) -> RiskAssessment:
    """Combine heuristic rules, optional .eml header forensics, and local ML probability."""
    merged_extraction = extraction
    if header_forensics and header_forensics.forensic_vectors:
        existing_codes = set(extraction.vector_codes)
        extra_vectors = [
            v for v in header_forensics.forensic_vectors if v.code not in existing_codes
        ]
        if extra_vectors:
            combined_vectors = list(extraction.vectors) + extra_vectors
            combined_h_score = min(100, sum(v.weight for v in combined_vectors))
            merged_extraction = ExtractionResult(
                urls=list(extraction.urls),
                defanged_urls=list(extraction.defanged_urls),
                vectors=combined_vectors,
                heuristic_score=combined_h_score,
                raw_ip_hosts=list(extraction.raw_ip_hosts),
                shortener_hosts=list(extraction.shortener_hosts),
                typosquat_matches=list(extraction.typosquat_matches),
            )

    h_score = float(merged_extraction.heuristic_score)
    ml_score = float(ml_prediction.phishing_probability * 100.0)

    # Weighted baseline fusion
    combined = (0.58 * h_score) + (0.42 * ml_score)

    vector_set = set(merged_extraction.vector_codes)
    has_high_tech = bool(vector_set & HIGH_CONFIDENCE_TECHNICAL_VECTORS)
    has_social = bool(vector_set & SOCIAL_ENGINEERING_VECTORS)
    has_full_header_compromise = HEADER_FORENSIC_VECTORS.issubset(vector_set)

    # High-confidence SOC correlation overrides
    if (has_high_tech and has_social) or has_full_header_compromise:
        combined = max(combined, 84.0)
    elif has_high_tech:
        combined = max(combined, 68.0)
    elif len(vector_set) >= 3:
        combined = max(combined, 78.0)
    elif len(vector_set) == 0 and ml_prediction.phishing_probability < 0.45:
        combined = min(combined, 25.0)

    final_score = int(round(max(0.0, min(100.0, combined))))
    classification = classify_score(final_score)

    return RiskAssessment(
        risk_score=final_score,
        classification=classification,
        heuristic_score=merged_extraction.heuristic_score,
        ml_probability=ml_prediction.phishing_probability,
        extraction=merged_extraction,
        ml_prediction=ml_prediction,
        header_forensics=header_forensics,
    )
