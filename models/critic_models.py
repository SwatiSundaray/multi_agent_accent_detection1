from enum import Enum
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from models.accent_classification_models import (
    AccentClassificationResult,
    AccentEvidenceReference,
)
from models.acoustic_models import AcousticAnalysisResult
from models.linguistic_models import LinguisticAnalysisResult


# ================================================================
# Critic status and assessment literals
# ================================================================


CriticInputValidationStatus = Literal[
    "success",
    "insufficient_evidence",
    "terminal_failure",
]

CriticEvidenceAssessment = Literal[
    "supports",
    "partially_supports",
    "contradicts",
    "not_available",
    "not_assessable",
]

CriticOverallAssessment = Literal[
    "supports",
    "partially_supports",
    "contradicts",
    "not_assessable",
]

CriticConfidenceAssessment = Literal[
    "appropriate",
    "overstated",
    "understated",
    "not_assessable",
]

CriticDecisionStatus = Literal[
    "accepted",
    "review_required",
    "insufficient_evidence",
    "terminal_failure",
]

CriticResultStatus = Literal[
    "accepted",
    "review_required",
    "insufficient_evidence",
    "terminal_failure",
]


# ================================================================
# Critic input
# ================================================================


class CriticInput(BaseModel):
    """Structured input received from the Accent Classification Agent.

    The typed acoustic and linguistic results provide the structured
    evidence details for review. `available_evidence` is the shared
    evidence-ID inventory used by classification and is included so the
    Critic can verify the classifier's evidence references. The Critic
    never receives or opens the original audio.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    classification_result: AccentClassificationResult

    acoustic_analysis_result: AcousticAnalysisResult

    linguistic_analysis_result: LinguisticAnalysisResult

    available_evidence: list[AccentEvidenceReference] = Field(
        default_factory=list,
        max_length=200,
    )

    @model_validator(mode="after")
    def validate_input_consistency(self) -> "CriticInput":
        """Check request identity and evidence-inventory uniqueness.

        Missing evidence references are deliberately not rejected here.
        They are captured by CriticInputValidationResult so the agent can
        return a controlled validation outcome instead of raising during
        input construction.
        """

        if self.request_id != self.classification_result.request_id:
            raise ValueError(
                "Critic request_id must match the classification result."
            )

        if self.acoustic_analysis_result.request_id != self.request_id:
            raise ValueError(
                "Critic request_id must match the acoustic analysis result."
            )

        if self.linguistic_analysis_result.request_id != self.request_id:
            raise ValueError(
                "Critic request_id must match the linguistic analysis result."
            )

        evidence_ids = [
            evidence.evidence_id
            for evidence in self.available_evidence
        ]

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError(
                "Critic evidence inventory must not contain duplicate IDs."
            )

        return self


# ================================================================
# Tool 1: Critic Input Validation Tool output
# ================================================================


class CriticInputValidationResult(BaseModel):
    """Deterministic validation findings for the Critic input."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: CriticInputValidationStatus

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    available_evidence_ids: list[str] = Field(default_factory=list)
    referenced_evidence_ids: list[str] = Field(default_factory=list)
    missing_evidence_ids: list[str] = Field(default_factory=list)

    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)

    @field_validator(
        "available_evidence_ids",
        "referenced_evidence_ids",
        "missing_evidence_ids",
        "warnings",
        "limitations",
        "issues",
    )
    @classmethod
    def normalize_string_lists(cls, value: list[str]) -> list[str]:
        """Strip empty values and preserve first-seen order."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if isinstance(item, str) and item.strip()
            )
        )

    @model_validator(mode="after")
    def validate_validation_result(self) -> "CriticInputValidationResult":
        """Keep the status consistent with the validation findings."""

        if self.status == "success" and self.issues:
            raise ValueError(
                "A successful input validation cannot contain fatal issues."
            )

        if self.status == "terminal_failure" and not self.issues:
            raise ValueError(
                "A terminal input-validation failure must explain its issues."
            )

        if self.status == "insufficient_evidence" and not self.limitations:
            raise ValueError(
                "An insufficient-evidence validation result must explain its limitations."
            )

        available = set(self.available_evidence_ids)
        referenced = set(self.referenced_evidence_ids)
        missing = set(self.missing_evidence_ids)

        if missing != referenced - available:
            raise ValueError(
                "missing_evidence_ids must equal referenced IDs absent from the inventory."
            )

        return self


# ================================================================
# Tool 2: Gemini Critic Review Tool output
# ================================================================


class GeminiCriticReview(BaseModel):
    """Structured review returned by Gemini 2.5 Flash.

    Gemini assesses the evidence supplied to it. It must not create a new
    accent prediction or replace the classifier's original prediction.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    overall_assessment: CriticOverallAssessment

    acoustic_assessment: CriticEvidenceAssessment

    linguistic_assessment: CriticEvidenceAssessment

    confidence_assessment: CriticConfidenceAssessment

    supporting_evidence_ids: list[str] = Field(default_factory=list)
    conflicting_evidence_ids: list[str] = Field(default_factory=list)
    unsupported_evidence_ids: list[str] = Field(default_factory=list)

    findings: list[str] = Field(default_factory=list, max_length=20)
    concerns: list[str] = Field(default_factory=list, max_length=20)

    assessment_summary: str = Field(
        min_length=1,
        max_length=2000,
    )

    @field_validator(
        "supporting_evidence_ids",
        "conflicting_evidence_ids",
        "unsupported_evidence_ids",
        "findings",
        "concerns",
    )
    @classmethod
    def normalize_string_lists(cls, value: list[str]) -> list[str]:
        """Strip empty values and preserve first-seen order."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if isinstance(item, str) and item.strip()
            )
        )

    @model_validator(mode="after")
    def validate_review_consistency(self) -> "GeminiCriticReview":
        """Prevent an evidence ID being assigned conflicting review roles."""

        supporting = set(self.supporting_evidence_ids)
        conflicting = set(self.conflicting_evidence_ids)
        unsupported = set(self.unsupported_evidence_ids)

        if supporting.intersection(conflicting):
            raise ValueError(
                "An evidence ID cannot be both supporting and conflicting."
            )

        if supporting.intersection(unsupported):
            raise ValueError(
                "An evidence ID cannot be both supporting and unsupported."
            )

        if conflicting.intersection(unsupported):
            raise ValueError(
                "An evidence ID cannot be both conflicting and unsupported."
            )

        return self


# ================================================================
# Tool 3: Critic Decision Tool output
# ================================================================


class CriticDecisionResult(BaseModel):
    """Deterministic decision made from validation and Gemini review."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: CriticDecisionStatus

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    prediction_supported: bool | None = None

    confidence_assessment: CriticConfidenceAssessment = "not_assessable"

    supporting_evidence_ids: list[str] = Field(default_factory=list)
    conflicting_evidence_ids: list[str] = Field(default_factory=list)
    unsupported_evidence_ids: list[str] = Field(default_factory=list)

    findings: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)

    assessment_summary: str = Field(
        min_length=1,
        max_length=2000,
    )

    requires_review: bool = False

    @field_validator(
        "supporting_evidence_ids",
        "conflicting_evidence_ids",
        "unsupported_evidence_ids",
        "findings",
        "concerns",
    )
    @classmethod
    def normalize_string_lists(cls, value: list[str]) -> list[str]:
        """Strip empty values and preserve first-seen order."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if isinstance(item, str) and item.strip()
            )
        )

    @model_validator(mode="after")
    def validate_decision_consistency(self) -> "CriticDecisionResult":
        """Enforce basic invariants for final Critic decisions."""

        if self.status == "accepted":
            if self.prediction_supported is not True:
                raise ValueError(
                    "An accepted result must mark the prediction as supported."
                )
            if self.requires_review:
                raise ValueError(
                    "An accepted result cannot require manual review."
                )

        if self.status == "review_required" and not self.requires_review:
            raise ValueError(
                "A review-required result must set requires_review=True."
            )

        if self.status == "insufficient_evidence":
            if self.prediction_supported is not None:
                raise ValueError(
                    "Insufficient evidence must not claim the prediction is supported or unsupported."
                )
            if not self.requires_review:
                raise ValueError(
                    "Insufficient evidence must require review or an inconclusive outcome."
                )

        if self.status == "terminal_failure" and not self.requires_review:
            raise ValueError(
                "A terminal failure must be surfaced for review."
            )

        return self


# ================================================================
# Critic error model
# ================================================================


class CriticErrorCode(str, Enum):
    """Controlled error codes for the Critic Agent and its tools."""

    INVALID_INPUT = "INVALID_INPUT"
    INVALID_EVIDENCE_INVENTORY = "INVALID_EVIDENCE_INVENTORY"
    MISSING_EVIDENCE_REFERENCE = "MISSING_EVIDENCE_REFERENCE"
    GEMINI_API_KEY_MISSING = "GEMINI_API_KEY_MISSING"
    GEMINI_AUTHENTICATION_FAILED = "GEMINI_AUTHENTICATION_FAILED"
    GEMINI_PERMISSION_DENIED = "GEMINI_PERMISSION_DENIED"
    GEMINI_MODEL_UNAVAILABLE = "GEMINI_MODEL_UNAVAILABLE"
    GEMINI_RATE_LIMITED = "GEMINI_RATE_LIMITED"
    GEMINI_TIMEOUT = "GEMINI_TIMEOUT"
    GEMINI_API_FAILED = "GEMINI_API_FAILED"
    GEMINI_EMPTY_RESPONSE = "GEMINI_EMPTY_RESPONSE"
    GEMINI_INVALID_RESPONSE = "GEMINI_INVALID_RESPONSE"
    RETRY_LIMIT_REACHED = "RETRY_LIMIT_REACHED"
    UNEXPECTED_ERROR = "UNEXPECTED_ERROR"


class CriticError(BaseModel):
    """Structured error returned by the Critic Agent and its tools."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
    )

    component: str = Field(min_length=1, max_length=100)

    error_code: CriticErrorCode

    message: str = Field(min_length=1, max_length=2000)

    user_message: str = Field(min_length=1, max_length=500)

    retryable: bool = False

    details: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict,
    )


# ================================================================
# Final Critic Agent output
# ================================================================


class CriticResult(BaseModel):
    """Complete structured output returned by the Critic Agent."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: CriticResultStatus

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    # Preserve the classifier's original result for the Reporting Agent.
    classification_result: AccentClassificationResult

    input_validation: CriticInputValidationResult

    gemini_review: GeminiCriticReview | None = None

    decision: CriticDecisionResult | None = None

    attempt_count: int = Field(default=0, ge=0, le=2)

    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    error: CriticError | None = None

    @field_validator("warnings", "limitations")
    @classmethod
    def normalize_result_messages(cls, value: list[str]) -> list[str]:
        """Strip empty values and preserve first-seen order."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if isinstance(item, str) and item.strip()
            )
        )

    @model_validator(mode="after")
    def validate_final_result(self) -> "CriticResult":
        """Ensure final status agrees with the contained tool outputs."""

        if self.request_id != self.classification_result.request_id:
            raise ValueError(
                "Critic result request_id must match the classification result."
            )

        if self.request_id != self.input_validation.request_id:
            raise ValueError(
                "Critic result request_id must match input validation."
            )

        if self.gemini_review is not None:
            if self.request_id != self.gemini_review.request_id:
                raise ValueError(
                    "Critic result request_id must match Gemini review."
                )

        if self.decision is not None:
            if self.request_id != self.decision.request_id:
                raise ValueError(
                    "Critic result request_id must match the decision."
                )

        if self.status == "accepted":
            if self.decision is None or self.decision.status != "accepted":
                raise ValueError(
                    "An accepted Critic result requires an accepted decision."
                )
            if self.error is not None:
                raise ValueError(
                    "A successful Critic result cannot contain an error."
                )

        if self.status == "review_required":
            if (
                self.decision is None
                or self.decision.status != "review_required"
            ):
                raise ValueError(
                    "A review-required Critic result requires a matching decision."
                )
            if self.error is not None:
                raise ValueError(
                    "A controlled review outcome cannot contain a technical error."
                )

        if self.status == "insufficient_evidence":
            if (
                self.decision is None
                or self.decision.status != "insufficient_evidence"
            ):
                raise ValueError(
                    "An insufficient-evidence Critic result requires a matching decision."
                )
            if self.error is not None:
                raise ValueError(
                    "An insufficient-evidence result cannot contain a technical error."
                )

        if self.status == "terminal_failure":
            if self.error is None:
                raise ValueError(
                    "A terminal Critic failure requires a structured error."
                )

        return self
