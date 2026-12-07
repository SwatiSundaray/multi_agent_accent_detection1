"""Pydantic models defining the Reporting Agent's input and output contracts.

The Reporting Agent explains and presents upstream results. It must never
change the Accent Classification Agent's prediction or the Critic Agent's
final decision.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from models.acoustic_models import AcousticAnalysisResult
from models.critic_models import CriticResult
from models.linguistic_models import LinguisticAnalysisResult


ReportStatus = Literal[
    "success",
    "review_required",
    "insufficient_evidence",
    "terminal_failure",
]

CriticStatus = Literal[
    "accepted",
    "review_required",
    "insufficient_evidence",
    "terminal_failure",
]

EvidenceSource = Literal["acoustic", "linguistic"]
EvidenceRole = Literal["supporting", "conflicting", "unsupported", "contextual"]


class ReportInput(BaseModel):
    """Validated upstream data supplied to the Reporting Agent."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    request_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    critic_result: CriticResult
    acoustic_analysis_result: AcousticAnalysisResult
    linguistic_analysis_result: LinguisticAnalysisResult

    @model_validator(mode="after")
    def validate_request_ids(self) -> "ReportInput":
        expected = self.request_id
        actual_ids = {
            "CriticResult": self.critic_result.request_id,
            "AcousticAnalysisResult": self.acoustic_analysis_result.request_id,
            "LinguisticAnalysisResult": self.linguistic_analysis_result.request_id,
        }
        mismatches = [name for name, value in actual_ids.items() if value != expected]
        if mismatches:
            raise ValueError(
                "All Reporting Agent inputs must have the same request_id; "
                f"mismatch in: {', '.join(mismatches)}."
            )
        return self


class ReportInputValidationResult(BaseModel):
    """Deterministic validation result produced before report generation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: Literal["success", "invalid_input", "insufficient_evidence", "terminal_failure"]
    request_id: str = Field(min_length=1, max_length=100)
    issues: list[str] = Field(default_factory=list, max_length=50)
    warnings: list[str] = Field(default_factory=list, max_length=50)
    limitations: list[str] = Field(default_factory=list, max_length=50)

    @field_validator("issues", "warnings", "limitations")
    @classmethod
    def normalize_messages(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item.strip()))

    @model_validator(mode="after")
    def validate_status(self) -> "ReportInputValidationResult":
        if self.status == "success" and self.issues:
            raise ValueError("Successful validation cannot contain issues.")
        if self.status in {"invalid_input", "terminal_failure"} and not self.issues:
            raise ValueError("Invalid input and terminal failure require at least one issue.")
        if self.status == "insufficient_evidence" and not self.limitations:
            raise ValueError("Insufficient evidence requires at least one limitation.")
        return self


class ReportFinding(BaseModel):
    """A concise, traceable finding derived from an upstream analysis."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=160)
    description: str = Field(min_length=1, max_length=1200)
    evidence_ids: list[str] = Field(default_factory=list, max_length=50)
    reliability: float | None = Field(default=None, ge=0.0, le=1.0)
    caveats: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("evidence_ids", "caveats")
    @classmethod
    def clean_string_lists(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item.strip()))


class ReportEvidenceItem(BaseModel):
    """Evidence shown in the report, retaining its original evidence ID."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    evidence_id: str = Field(min_length=1, max_length=150)
    source: EvidenceSource
    evidence_type: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=1200)
    role: EvidenceRole
    reliability: float | None = Field(default=None, ge=0.0, le=1.0)
    limitations: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("limitations")
    @classmethod
    def clean_limitations(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item.strip()))


class CriticAssessmentSummary(BaseModel):
    """Human-readable rendering of the Critic Agent's decision."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: CriticStatus
    prediction_supported: bool | None = None
    confidence_assessment: Literal[
        "appropriate", "overstated", "understated", "not_assessable"
    ] = "not_assessable"
    summary: str = Field(min_length=1, max_length=2000)
    findings: list[str] = Field(default_factory=list, max_length=20)
    concerns: list[str] = Field(default_factory=list, max_length=20)
    requires_review: bool

    @field_validator("findings", "concerns")
    @classmethod
    def clean_messages(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item.strip()))

    @model_validator(mode="after")
    def validate_status_semantics(self) -> "CriticAssessmentSummary":
        if self.status == "accepted":
            if self.prediction_supported is not True or self.requires_review:
                raise ValueError("A successful Critic assessment must support the prediction and not require review.")
        elif self.status == "review_required" and not self.requires_review:
            raise ValueError("A review_required assessment must set requires_review=True.")
        elif self.status in {"insufficient_evidence", "terminal_failure"}:
            if self.prediction_supported is not None or not self.requires_review:
                raise ValueError("Insufficient-evidence and failure assessments cannot assert prediction support and must require review.")
        return self


class ReportingResult(BaseModel):
    """Final report payload consumed by the Streamlit interface."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    request_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    report_status: ReportStatus

    # This is the reportable prediction, not a new prediction by the reporter.
    predicted_accent: str | None = Field(default=None, max_length=100)
    confidence_band: Literal["low", "medium", "high"] | None = None

    # Kept separately so a technical Critic failure does not erase what the
    # classifier originally returned or accidentally present it as validated.
    original_classifier_prediction: str | None = Field(default=None, max_length=100)

    summary: str = Field(min_length=1, max_length=3000)
    acoustic_findings: list[ReportFinding] = Field(default_factory=list, max_length=50)
    linguistic_findings: list[ReportFinding] = Field(default_factory=list, max_length=50)
    supporting_evidence: list[ReportEvidenceItem] = Field(default_factory=list, max_length=100)
    conflicting_evidence: list[ReportEvidenceItem] = Field(default_factory=list, max_length=100)
    critic_assessment: CriticAssessmentSummary
    limitations: list[str] = Field(default_factory=list, max_length=50)
    recommendations: list[str] = Field(default_factory=list, max_length=30)
    warnings: list[str] = Field(default_factory=list, max_length=50)

    @field_validator("limitations", "recommendations", "warnings")
    @classmethod
    def clean_report_messages(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item.strip()))

    @model_validator(mode="after")
    def validate_report_consistency(self) -> "ReportingResult":
        expected_report_status = (
            "success" if self.critic_assessment.status == "accepted"
            else self.critic_assessment.status
        )
        if expected_report_status != self.report_status:
            raise ValueError("report_status must correctly map the Critic Agent status (accepted -> success).")

        if self.report_status == "success":
            if not self.predicted_accent:
                raise ValueError("A successful report must include the Critic-accepted accent prediction.")
            if self.critic_assessment.prediction_supported is not True:
                raise ValueError("A successful report requires a Critic-supported prediction.")
        else:
            # Only an accepted Critic decision can be presented as the report's
            # validated prediction. Provisional/failed classifier output remains
            # available in original_classifier_prediction for transparency.
            if self.predicted_accent is not None:
                raise ValueError("Only an accepted Critic result may populate predicted_accent.")

        if self.report_status in {"insufficient_evidence", "terminal_failure"} and self.confidence_band is not None:
            raise ValueError("Do not display a confidence band when evidence is insufficient or Critic validation failed.")

        evidence_ids = [item.evidence_id for item in self.supporting_evidence + self.conflicting_evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("An evidence ID must not appear more than once across report evidence groups.")

        return self


class EvidenceAggregationResult(BaseModel):
    """Deduplicated, traceable evidence prepared for report generation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: Literal["success", "insufficient_evidence", "terminal_failure"]
    request_id: str = Field(min_length=1, max_length=100)
    acoustic_findings: list[ReportFinding] = Field(default_factory=list, max_length=50)
    linguistic_findings: list[ReportFinding] = Field(default_factory=list, max_length=50)
    supporting_evidence: list[ReportEvidenceItem] = Field(default_factory=list, max_length=100)
    conflicting_evidence: list[ReportEvidenceItem] = Field(default_factory=list, max_length=100)
    contextual_evidence: list[ReportEvidenceItem] = Field(default_factory=list, max_length=100)
    limitations: list[str] = Field(default_factory=list, max_length=50)
    warnings: list[str] = Field(default_factory=list, max_length=50)

    @field_validator("limitations", "warnings")
    @classmethod
    def clean_aggregation_messages(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in values if item.strip()))

    @model_validator(mode="after")
    def validate_evidence_ids(self) -> "EvidenceAggregationResult":
        evidence = (
            self.supporting_evidence
            + self.conflicting_evidence
            + self.contextual_evidence
        )
        ids = [item.evidence_id for item in evidence]
        if len(ids) != len(set(ids)):
            raise ValueError("An evidence ID may appear only once in an aggregation result.")
        if self.status == "insufficient_evidence" and not self.limitations:
            raise ValueError("Insufficient-evidence aggregation requires limitations.")
        return self

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ReportFormattingValidationResult(BaseModel):
    """Result returned by the report formatting and validation tool."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "invalid_report"]
    request_id: str

    formatted_report: dict[str, Any] | None = None
    json_output: str | None = None

    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
