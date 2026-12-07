from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from models.error_models import (
    AccentClassificationError,
)


# ================================================================
# Shared literals
# ================================================================


AccentLabel = Literal[
    "american_english",
    "british_english",
    "indian_english",
    "australian_english",
    "other",
    "uncertain",
]


AccentClassificationStatus = Literal[
    "success",
    "ambiguous",
    "insufficient_evidence",
    "retryable_failure",
    "terminal_failure",
]


AccentInputValidationStatus = Literal[
    "success",
    "insufficient_evidence",
    "terminal_failure",
]


GeminiAccentEstimationStatus = Literal[
    "success",
    "retryable_failure",
    "terminal_failure",
]


AccentEvidenceValidationStatus = Literal[
    "success",
    "retryable_failure",
    "terminal_failure",
]


AccentDecisionStatus = Literal[
    "success",
    "ambiguous",
    "insufficient_evidence",
    "terminal_failure",
]


ConfidenceBand = Literal[
    "low",
    "medium",
    "high",
]


EvidenceAgreement = Literal[
    "agreeing",
    "mixed",
    "conflicting",
    "acoustic_only",
]


SpeakerStatus = Literal[
    "single_speaker",
    "multiple_speakers",
    "uncertain",
]


EvidenceSource = Literal[
    "acoustic",
    "linguistic",
    "audio_observation",
]


# ================================================================
# Shared evidence models
# ================================================================


class AccentEvidenceReference(BaseModel):
    """
    One evidence record available to Agent 5.

    This model provides the allowed evidence-ID inventory used to
    validate Gemini's supporting and conflicting evidence links.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    evidence_id: str = Field(
        min_length=1,
        max_length=150,
        pattern=r"^[A-Za-z0-9_.:-]+$",
    )

    source: EvidenceSource

    evidence_type: str = Field(
        min_length=1,
        max_length=100,
    )

    summary: str = Field(
        min_length=1,
        max_length=1000,
    )

    reliability: float = Field(
        ge=0.0,
        le=1.0,
    )

    segment_ids: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    @field_validator(
        "segment_ids",
        "limitations",
    )
    @classmethod
    def normalize_string_lists(
        cls,
        value: list[str],
    ) -> list[str]:
        """Strip, remove empty strings, and deduplicate."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if (
                    isinstance(
                        item,
                        str,
                    )
                    and item.strip()
                )
            )
        )


class AccentHypothesis(BaseModel):
    """
    One Gemini-proposed accent hypothesis.

    support_score represents relative model support. It is not a
    calibrated probability and does not need to sum to one across
    hypotheses.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    accent: AccentLabel

    support_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    supporting_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    conflicting_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    observations: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    @field_validator(
        "supporting_evidence_ids",
        "conflicting_evidence_ids",
        "observations",
    )
    @classmethod
    def normalize_string_lists(
        cls,
        value: list[str],
    ) -> list[str]:
        """Strip, remove empty strings, and deduplicate."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if (
                    isinstance(
                        item,
                        str,
                    )
                    and item.strip()
                )
            )
        )

    @model_validator(mode="after")
    def validate_evidence_separation(
        self,
    ) -> "AccentHypothesis":
        """Prevent one evidence ID from supporting and conflicting."""

        overlapping_ids = set(
            self.supporting_evidence_ids
        ).intersection(
            self.conflicting_evidence_ids
        )

        if overlapping_ids:
            raise ValueError(
                "An evidence ID cannot be both supporting "
                "and conflicting for the same hypothesis."
            )

        return self


# ================================================================
# Accent Input Validation Tool
# ================================================================


class AccentInputValidationRequest(BaseModel):
    """Input for deterministic Agent 5 input validation."""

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

    parallel_join_complete: bool

    joined_evidence_ready: bool

    acoustic_analysis_status: str = Field(
        min_length=1,
        max_length=50,
    )

    linguistic_analysis_status: str = Field(
        min_length=1,
        max_length=50,
    )

    selected_audio_path: Path | None = None

    selected_segment_ids: list[str] = Field(
        default_factory=list,
    )

    usable_speech_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )

    audio_quality_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    acoustic_reliability: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    speaker_status: SpeakerStatus

    transcription_quality_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    linguistic_reliability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    available_evidence: list[
        AccentEvidenceReference
    ] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    minimum_usable_speech_seconds: float = Field(
        default=10.0,
        gt=0.0,
        le=600.0,
    )

    minimum_audio_quality_score: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
    )

    minimum_acoustic_reliability: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
    )

    @field_validator("selected_audio_path")
    @classmethod
    def validate_selected_audio_extension(
        cls,
        value: Path | None,
    ) -> Path | None:
        """Require WAV format when a path is supplied."""

        if (
            value is not None
            and value.suffix.lower() != ".wav"
        ):
            raise ValueError(
                "selected_audio_path must reference a WAV "
                "file."
            )

        return value

    @field_validator(
        "selected_segment_ids",
        "warnings",
        "limitations",
    )
    @classmethod
    def normalize_string_lists(
        cls,
        value: list[str],
    ) -> list[str]:
        """Strip, remove empty strings, and deduplicate."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if (
                    isinstance(
                        item,
                        str,
                    )
                    and item.strip()
                )
            )
        )

    @model_validator(mode="after")
    def validate_evidence_inventory(
        self,
    ) -> "AccentInputValidationRequest":
        """Require unique evidence IDs."""

        evidence_ids = [
            evidence.evidence_id
            for evidence in self.available_evidence
        ]

        if len(evidence_ids) != len(
            set(evidence_ids)
        ):
            raise ValueError(
                "Available Agent 5 evidence IDs must be "
                "unique."
            )

        return self


class AccentInputValidationResult(BaseModel):
    """Result from deterministic Agent 5 input validation."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: AccentInputValidationStatus

    selected_audio_path: Path | None = None

    selected_audio_duration_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )

    selected_audio_sample_rate_hz: int = Field(
    default=0,
    ge=0,
)
    selected_audio_channels: int = Field(
    default=0,
    ge=0,
)

    validated_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    acoustic_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    linguistic_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    linguistic_evidence_available: bool = False

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: AccentClassificationError | None = None

    @field_validator(
        "validated_evidence_ids",
        "acoustic_evidence_ids",
        "linguistic_evidence_ids",
        "warnings",
        "limitations",
    )
    @classmethod
    def normalize_string_lists(
        cls,
        value: list[str],
    ) -> list:
        """Strip, remove empty strings, and deduplicate."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if (
                    isinstance(
                        item,
                        str,
                    )
                    and item.strip()
                )
            )
        )

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "AccentInputValidationResult":
        """Validate successful, insufficient, and failed states."""

        if self.status == "success":
            if self.error is not None:
                raise ValueError(
                    "Successful input validation cannot "
                    "contain an error."
                )

            if self.selected_audio_path is None:
                raise ValueError(
                    "Successful input validation requires "
                    "selected audio."
                )

            if self.selected_audio_duration_seconds <= 0.0:
                raise ValueError(
                    "Successful input validation requires "
                    "positive selected-audio duration."
                )

            if self.selected_audio_sample_rate_hz <= 0:
                raise ValueError(
                    "Successful input validation requires "
                    "a valid sample rate."
                )

            if self.selected_audio_channels <= 0:
                raise ValueError(
                    "Successful input validation requires "
                    "a valid channel count."
                )

            if not self.acoustic_evidence_ids:
                raise ValueError(
                    "Successful input validation requires "
                    "acoustic evidence IDs."
                )

        elif self.status == "insufficient_evidence":
            if self.error is not None:
                raise ValueError(
                    "An insufficient-evidence input result "
                    "cannot contain an error."
                )

            if not self.limitations:
                raise ValueError(
                    "Insufficient evidence must explain "
                    "its limitations."
                )

        elif self.status == "terminal_failure":
            if self.error is None:
                raise ValueError(
                    "Failed input validation requires a "
                    "structured error."
                )

        return self


# ================================================================
# Gemini Accent Estimation Tool
# ================================================================


class GeminiAccentEstimationRequest(BaseModel):
    """Input for Gemini audio-based accent estimation."""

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

    selected_audio_path: Path

    allowed_accent_labels: list[
        AccentLabel
    ] = Field(
        min_length=1,
    )

    available_evidence: list[
        AccentEvidenceReference
    ] = Field(
        min_length=1,
    )

    audio_quality_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    acoustic_reliability: float = Field(
        ge=0.0,
        le=1.0,
    )

    usable_speech_seconds: float = Field(
        gt=0.0,
    )

    linguistic_reliability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    transcription_quality_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    attempt_number: int = Field(
        default=1,
        ge=1,
        le=2,
    )

    correction_feedback: list[str] = Field(
        default_factory=list,
    )

    @field_validator("selected_audio_path")
    @classmethod
    def validate_selected_audio_path(
        cls,
        value: Path,
    ) -> Path:
        """Require a WAV input path."""

        if value.suffix.lower() != ".wav":
            raise ValueError(
                "Gemini accent estimation requires a WAV "
                "file."
            )

        return value

    @field_validator("allowed_accent_labels")
    @classmethod
    def validate_allowed_labels(
        cls,
        value: list[AccentLabel],
    ) -> list:
        """Require unique labels and explicit abstention labels."""

        unique_labels = list(
            dict.fromkeys(
                value
            )
        )

        if "other" not in unique_labels:
            raise ValueError(
                "Allowed labels must include 'other'."
            )

        if "uncertain" not in unique_labels:
            raise ValueError(
                "Allowed labels must include 'uncertain'."
            )

        return unique_labels

    @model_validator(mode="after")
    def validate_request_consistency(
        self,
    ) -> "GeminiAccentEstimationRequest":
        """Validate evidence IDs and retry feedback."""

        evidence_ids = [
            evidence.evidence_id
            for evidence in self.available_evidence
        ]

        if len(evidence_ids) != len(
            set(evidence_ids)
        ):
            raise ValueError(
                "Gemini input evidence IDs must be unique."
            )

        if (
            self.attempt_number == 1
            and self.correction_feedback
        ):
            raise ValueError(
                "The first Gemini attempt cannot contain "
                "correction feedback."
            )

        return self


class GeminiAccentEstimate(BaseModel):
    """
    Schema-constrained content returned by Gemini.

    This model contains model-generated hypotheses only. The final
    Agent 5 status is produced by the deterministic decision tool.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    hypotheses: list[
        AccentHypothesis
    ] = Field(
        min_length=1,
        max_length=6,
    )

    evidence_agreement: EvidenceAgreement

    acoustic_observations: list[str] = Field(
        default_factory=list,
        max_length=30,
    )

    linguistic_observations: list[str] = Field(
        default_factory=list,
        max_length=30,
    )

    explanation: str = Field(
        min_length=1,
        max_length=2000,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=30,
    )

    @field_validator(
        "acoustic_observations",
        "linguistic_observations",
        "limitations",
    )
    @classmethod
    def normalize_string_lists(
        cls,
        value: list[str],
    ) -> list:
        """Strip, remove empty strings, and deduplicate."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if (
                    isinstance(
                        item,
                        str,
                    )
                    and item.strip()
                )
            )
        )

    @model_validator(mode="after")
    def validate_hypotheses(
        self,
    ) -> "GeminiAccentEstimate":
        """Require unique accent hypotheses."""

        labels = [
            hypothesis.accent
            for hypothesis in self.hypotheses
        ]

        if len(labels) != len(
            set(labels)
        ):
            raise ValueError(
                "Gemini accent hypotheses must be unique."
            )

        return self


class GeminiAccentEstimationResult(BaseModel):
    """Tool-level Gemini accent-estimation result."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: GeminiAccentEstimationStatus

    model_name: str = Field(
        min_length=1,
        max_length=200,
    )

    attempt_number: int = Field(
        ge=1,
        le=2,
    )

    estimate: GeminiAccentEstimate | None = None

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: AccentClassificationError | None = None

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "GeminiAccentEstimationResult":
        """Validate successful and failed estimation states."""

        if self.status == "success":
            if self.error is not None:
                raise ValueError(
                    "Successful Gemini estimation cannot "
                    "contain an error."
                )

            if self.estimate is None:
                raise ValueError(
                    "Successful Gemini estimation requires "
                    "a structured estimate."
                )

        elif self.status in {
            "retryable_failure",
            "terminal_failure",
        }:
            if self.error is None:
                raise ValueError(
                    "Failed Gemini estimation requires a "
                    "structured error."
                )

            if self.estimate is not None:
                raise ValueError(
                    "Failed Gemini estimation cannot "
                    "contain an accepted estimate."
                )

        return self


# ================================================================
# Accent Evidence Validation Tool
# ================================================================


class AccentEvidenceValidationRequest(BaseModel):
    """Input for deterministic Gemini-output validation."""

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

    estimate: GeminiAccentEstimate

    allowed_accent_labels: list[
        AccentLabel
    ] = Field(
        min_length=1,
    )

    available_evidence: list[
        AccentEvidenceReference
    ] = Field(
        min_length=1,
    )

    @model_validator(mode="after")
    def validate_reference_inventory(
        self,
    ) -> "AccentEvidenceValidationRequest":
        """Validate unique labels and evidence IDs."""

        if len(
            self.allowed_accent_labels
        ) != len(
            set(self.allowed_accent_labels)
        ):
            raise ValueError(
                "Allowed accent labels must be unique."
            )

        evidence_ids = [
            evidence.evidence_id
            for evidence in self.available_evidence
        ]

        if len(evidence_ids) != len(
            set(evidence_ids)
        ):
            raise ValueError(
                "Available evidence IDs must be unique."
            )

        return self


class AccentEvidenceValidationResult(BaseModel):
    """Result from deterministic evidence-reference validation."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: AccentEvidenceValidationStatus

    validated_hypotheses: list[
        AccentHypothesis
    ] = Field(
        default_factory=list,
    )

    validated_supporting_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    validated_conflicting_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    correction_feedback: list[str] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: AccentClassificationError | None = None

    @field_validator(
        "validated_supporting_evidence_ids",
        "validated_conflicting_evidence_ids",
        "correction_feedback",
        "warnings",
        "limitations",
    )
    @classmethod
    def normalize_string_lists(
        cls,
        value: list[str],
    ) -> list:
        """Strip, remove empty strings, and deduplicate."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if (
                    isinstance(
                        item,
                        str,
                    )
                    and item.strip()
                )
            )
        )

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "AccentEvidenceValidationResult":
        """Validate successful and failed evidence states."""

        if self.status == "success":
            if self.error is not None:
                raise ValueError(
                    "Successful evidence validation "
                    "cannot contain an error."
                )

            if not self.validated_hypotheses:
                raise ValueError(
                    "Successful evidence validation "
                    "requires validated hypotheses."
                )

            if self.correction_feedback:
                raise ValueError(
                    "Successful evidence validation "
                    "cannot request correction."
                )

        elif self.status == "retryable_failure":
            if self.error is None:
                raise ValueError(
                    "Retryable evidence-validation "
                    "failure requires an error."
                )

            if not self.correction_feedback:
                raise ValueError(
                    "Retryable evidence-validation "
                    "failure requires correction feedback."
                )

        elif self.status == "terminal_failure":
            if self.error is None:
                raise ValueError(
                    "Terminal evidence-validation failure "
                    "requires an error."
                )

        return self


# ================================================================
# Accent Decision Tool
# ================================================================


class AccentDecisionRequest(BaseModel):
    """Input for the deterministic accent decision tool."""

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

    hypotheses: list[
        AccentHypothesis
    ] = Field(
        min_length=1,
        max_length=6,
    )

    evidence_agreement: EvidenceAgreement

    acoustic_reliability: float = Field(
        ge=0.0,
        le=1.0,
    )

    linguistic_reliability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    audio_quality_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    usable_speech_seconds: float = Field(
        ge=0.0,
    )

    explanation: str = Field(
        min_length=1,
        max_length=2000,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    minimum_usable_speech_seconds: float = Field(
        default=10.0,
        gt=0.0,
        le=600.0,
    )

    minimum_audio_quality_score: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
    )

    minimum_acoustic_reliability: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
    )

    minimum_top_support_score: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
    )

    minimum_top_two_margin: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
    )

    @model_validator(mode="after")
    def validate_hypothesis_inventory(
        self,
    ) -> "AccentDecisionRequest":
        """Require unique hypothesis labels."""

        labels = [
            hypothesis.accent
            for hypothesis in self.hypotheses
        ]

        if len(labels) != len(
            set(labels)
        ):
            raise ValueError(
                "Decision hypotheses must have unique "
                "accent labels."
            )

        return self


class AccentDecisionResult(BaseModel):
    """Result from the deterministic accent decision tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: AccentDecisionStatus

    predicted_accent: AccentLabel | None = None

    ranked_hypotheses: list[
        AccentHypothesis
    ] = Field(
        default_factory=list,
    )

    top_support_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    second_support_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    top_two_margin: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    confidence_band: ConfidenceBand

    evidence_agreement: EvidenceAgreement

    supporting_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    conflicting_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    requires_review: bool = False

    decision_reasons: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: AccentClassificationError | None = None

    @model_validator(mode="after")
    def validate_decision_consistency(
        self,
    ) -> "AccentDecisionResult":
        """Validate deterministic decision states."""

        if self.status == "success":
            if self.error is not None:
                raise ValueError(
                    "A successful decision cannot contain "
                    "an error."
                )

            if self.predicted_accent is None:
                raise ValueError(
                    "A successful decision requires a "
                    "predicted accent."
                )

            if self.predicted_accent in {
                "other",
                "uncertain",
            }:
                raise ValueError(
                    "A successful decision cannot predict "
                    "other or uncertain."
                )

            if self.requires_review:
                raise ValueError(
                    "A successful decision cannot require "
                    "manual review."
                )

        elif self.status == "ambiguous":
            if self.error is not None:
                raise ValueError(
                    "An ambiguous decision cannot contain "
                    "an error."
                )

            if self.predicted_accent is not None:
                raise ValueError(
                    "An ambiguous decision cannot force a "
                    "predicted accent."
                )

            if not self.requires_review:
                raise ValueError(
                    "An ambiguous decision must require "
                    "review."
                )

            if not self.decision_reasons:
                raise ValueError(
                    "An ambiguous decision must explain "
                    "its reasons."
                )

        elif self.status == "insufficient_evidence":
            if self.error is not None:
                raise ValueError(
                    "An insufficient-evidence decision "
                    "cannot contain an error."
                )

            if self.predicted_accent is not None:
                raise ValueError(
                    "An insufficient-evidence decision "
                    "cannot force an accent."
                )

            if self.confidence_band != "low":
                raise ValueError(
                    "Insufficient evidence must have low "
                    "confidence."
                )

            if not self.limitations:
                raise ValueError(
                    "Insufficient evidence must explain "
                    "its limitations."
                )

        elif self.status == "terminal_failure":
            if self.error is None:
                raise ValueError(
                    "A failed decision requires a "
                    "structured error."
                )

            if self.predicted_accent is not None:
                raise ValueError(
                    "A failed decision cannot contain a "
                    "predicted accent."
                )

        if self.ranked_hypotheses:
            labels = [
                hypothesis.accent
                for hypothesis
                in self.ranked_hypotheses
            ]

            if len(labels) != len(
                set(labels)
            ):
                raise ValueError(
                    "Ranked accent hypotheses must be "
                    "unique."
                )

            scores = [
                hypothesis.support_score
                for hypothesis
                in self.ranked_hypotheses
            ]

            if scores != sorted(
                scores,
                reverse=True,
            ):
                raise ValueError(
                    "Ranked hypotheses must be ordered by "
                    "descending support score."
                )

            expected_top_score = scores[0]

            expected_second_score = (
                scores[1]
                if len(scores) > 1
                else 0.0
            )

            expected_margin = max(
                0.0,
                expected_top_score
                - expected_second_score,
            )

            if abs(
                self.top_support_score
                - expected_top_score
            ) > 0.000001:
                raise ValueError(
                    "top_support_score must match the "
                    "first ranked hypothesis."
                )

            if abs(
                self.second_support_score
                - expected_second_score
            ) > 0.000001:
                raise ValueError(
                    "second_support_score must match the "
                    "second ranked hypothesis."
                )

            if abs(
                self.top_two_margin
                - expected_margin
            ) > 0.000001:
                raise ValueError(
                    "top_two_margin must equal the "
                    "difference between the top two "
                    "support scores."
                )

        return self


# ================================================================
# Agent 5 orchestration models
# ================================================================


class AccentClassificationRequest(BaseModel):
    """Input received by the Accent Classification Agent."""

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

    parallel_join_complete: bool

    joined_evidence_ready: bool

    acoustic_analysis_status: str = Field(
        min_length=1,
        max_length=50,
    )

    linguistic_analysis_status: str = Field(
        min_length=1,
        max_length=50,
    )

    selected_audio_path: Path | None = None

    selected_segment_ids: list[str] = Field(
        default_factory=list,
    )

    usable_speech_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )

    audio_quality_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    acoustic_reliability: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    speaker_status: SpeakerStatus

    transcription_quality_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    linguistic_reliability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    available_evidence: list[
        AccentEvidenceReference
    ] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    allowed_accent_labels: list[
        AccentLabel
    ] = Field(
        default_factory=lambda: [
            "american_english",
            "british_english",
            "indian_english",
            "australian_english",
            "other",
            "uncertain",
        ]
    )

    @model_validator(mode="after")
    def validate_request_inventory(
        self,
    ) -> "AccentClassificationRequest":
        """Validate unique labels, segments, and evidence IDs."""

        if len(
            self.allowed_accent_labels
        ) != len(
            set(self.allowed_accent_labels)
        ):
            raise ValueError(
                "Allowed accent labels must be unique."
            )

        if "other" not in self.allowed_accent_labels:
            raise ValueError(
                "Allowed labels must include 'other'."
            )

        if (
            "uncertain"
            not in self.allowed_accent_labels
        ):
            raise ValueError(
                "Allowed labels must include 'uncertain'."
            )

        if len(
            self.selected_segment_ids
        ) != len(
            set(self.selected_segment_ids)
        ):
            raise ValueError(
                "Selected segment IDs must be unique."
            )

        evidence_ids = [
            evidence.evidence_id
            for evidence in self.available_evidence
        ]

        if len(evidence_ids) != len(
            set(evidence_ids)
        ):
            raise ValueError(
                "Agent 5 evidence IDs must be unique."
            )

        return self


class AccentClassificationResult(BaseModel):
    """Final structured result returned by Agent 5."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: AccentClassificationStatus

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    predicted_accent: AccentLabel | None = None

    confidence_band: ConfidenceBand

    hypotheses: list[
        AccentHypothesis
    ] = Field(
        default_factory=list,
        max_length=6,
    )

    top_support_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    second_support_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    top_two_margin: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    supporting_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    conflicting_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    acoustic_reliability: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    linguistic_reliability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    evidence_agreement: EvidenceAgreement

    explanation: str = Field(
        default="No accent decision was produced.",
        min_length=1,
        max_length=2000,
    )

    requires_review: bool = False

    attempt_count: int = Field(
        default=0,
        ge=0,
        le=2,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: AccentClassificationError | None = None

    @field_validator(
        "supporting_evidence_ids",
        "conflicting_evidence_ids",
        "warnings",
        "limitations",
    )
    @classmethod
    def normalize_string_lists(
        cls,
        value: list[str],
    ) -> list:
        """Strip, remove empty strings, and deduplicate."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if (
                    isinstance(
                        item,
                        str,
                    )
                    and item.strip()
                )
            )
        )

    @model_validator(mode="after")
    def validate_final_result(
        self,
    ) -> "AccentClassificationResult":
        """Validate final Agent 5 result consistency."""

        overlapping_ids = set(
            self.supporting_evidence_ids
        ).intersection(
            self.conflicting_evidence_ids
        )

        if overlapping_ids:
            raise ValueError(
                "Final supporting and conflicting "
                "evidence IDs cannot overlap."
            )

        if self.status in {
            "success",
            "ambiguous",
            "insufficient_evidence",
        }:
            if self.error is not None:
                raise ValueError(
                    "Controlled Agent 5 results cannot "
                    "contain an error."
                )

        if self.status == "success":
            if self.predicted_accent is None:
                raise ValueError(
                    "A successful classification requires "
                    "a predicted accent."
                )

            if self.predicted_accent in {
                "other",
                "uncertain",
            }:
                raise ValueError(
                    "A successful classification cannot "
                    "predict other or uncertain."
                )

            if not self.hypotheses:
                raise ValueError(
                    "A successful classification requires "
                    "ranked hypotheses."
                )

            if self.requires_review:
                raise ValueError(
                    "A successful classification cannot "
                    "require review."
                )

        if self.status == "ambiguous":
            if self.predicted_accent is not None:
                raise ValueError(
                    "An ambiguous result cannot force a "
                    "predicted accent."
                )

            if not self.hypotheses:
                raise ValueError(
                    "An ambiguous result requires ranked "
                    "hypotheses."
                )

            if not self.requires_review:
                raise ValueError(
                    "An ambiguous result must require "
                    "review."
                )

            if not self.limitations:
                raise ValueError(
                    "An ambiguous result must explain its "
                    "limitations."
                )

        if self.status == "insufficient_evidence":
            if self.predicted_accent is not None:
                raise ValueError(
                    "An insufficient-evidence result "
                    "cannot force a predicted accent."
                )

            if self.confidence_band != "low":
                raise ValueError(
                    "Insufficient evidence must have low "
                    "confidence."
                )

            if not self.limitations:
                raise ValueError(
                    "Insufficient evidence must explain "
                    "its limitations."
                )

        if self.status in {
            "retryable_failure",
            "terminal_failure",
        }:
            if self.error is None:
                raise ValueError(
                    "Failed Agent 5 results require a "
                    "structured error."
                )

            if self.predicted_accent is not None:
                raise ValueError(
                    "Failed Agent 5 results cannot contain "
                    "a predicted accent."
                )

        if self.hypotheses:
            labels = [
                hypothesis.accent
                for hypothesis in self.hypotheses
            ]

            if len(labels) != len(
                set(labels)
            ):
                raise ValueError(
                    "Final accent hypotheses must be "
                    "unique."
                )

            scores = [
                hypothesis.support_score
                for hypothesis in self.hypotheses
            ]

            if scores != sorted(
                scores,
                reverse=True,
            ):
                raise ValueError(
                    "Final hypotheses must be ordered by "
                    "descending support score."
                )

            expected_top_score = scores[0]

            expected_second_score = (
                scores[1]
                if len(scores) > 1
                else 0.0
            )

            expected_margin = max(
                0.0,
                expected_top_score
                - expected_second_score,
            )

            if abs(
                self.top_support_score
                - expected_top_score
            ) > 0.000001:
                raise ValueError(
                    "top_support_score must match the "
                    "highest hypothesis score."
                )

            if abs(
                self.second_support_score
                - expected_second_score
            ) > 0.000001:
                raise ValueError(
                    "second_support_score must match the "
                    "second hypothesis score."
                )

            if abs(
                self.top_two_margin
                - expected_margin
            ) > 0.000001:
                raise ValueError(
                    "top_two_margin must equal the "
                    "difference between the top two "
                    "support scores."
                )

            if (
                self.predicted_accent is not None
                and self.predicted_accent
                != self.hypotheses[0].accent
            ):
                raise ValueError(
                    "The predicted accent must match the "
                    "top-ranked hypothesis."
                )

        return self