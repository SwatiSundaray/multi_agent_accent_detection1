from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from models.error_models import (
    LinguisticAnalysisError,
)
from models.transcription_models import (
    TranscriptSegment,
)


ContentContext = Literal[
    "spontaneous",
    "interview",
    "read_speech",
    "scripted_dialogue",
    "unknown",
]

LinguisticEvidenceType = Literal[
    "vocabulary",
    "grammar",
    "regional_phrase",
    "discourse_pattern",
]

AmbiguityLevel = Literal[
    "low",
    "medium",
    "high",
]

LinguisticToolStatus = Literal[
    "success",
    "retryable_failure",
    "terminal_failure",
]

SourceVerificationStatus = Literal[
    "verified",
    "partially_verified",
    "unverified",
    "contradicted",
    "retryable_failure",
    "terminal_failure",
]

LinguisticAnalysisStatus = Literal[
    "success",
    "limited",
    "no_useful_indicators",
    "insufficient_evidence",
    "retryable_failure",
    "terminal_failure",
]


class LinguisticAnalysisRequest(BaseModel):
    """Input received by the Linguistic Analysis Agent."""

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

    transcript: str = Field(
        min_length=1,
        max_length=1_000_000,
    )

    segments: list[TranscriptSegment] = Field(
        min_length=1,
    )

    english_segment_ids: list[str] = Field(
        min_length=1,
    )

    transcription_status: Literal[
        "success",
        "limited",
    ]

    transcription_quality_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    content_context: ContentContext = "unknown"

    transcription_warnings: list[str] = Field(
        default_factory=list,
    )

    transcription_limitations: list[str] = Field(
        default_factory=list,
    )

    @field_validator("english_segment_ids")
    @classmethod
    def normalize_english_segment_ids(
        cls,
        value: list[str],
    ) -> list[str]:
        """Normalize and deduplicate eligible segment IDs."""

        normalized_ids = [
            segment_id.strip()
            for segment_id in value
            if segment_id.strip()
        ]

        unique_ids = list(
            dict.fromkeys(normalized_ids)
        )

        if not unique_ids:
            raise ValueError(
                "At least one English segment ID is required."
            )

        return unique_ids

    @model_validator(mode="after")
    def validate_segment_references(
        self,
    ) -> "LinguisticAnalysisRequest":
        """Ensure eligible IDs exist in the supplied segments."""

        available_segment_ids = {
            segment.segment_id
            for segment in self.segments
        }

        missing_segment_ids = [
            segment_id
            for segment_id
            in self.english_segment_ids
            if segment_id
            not in available_segment_ids
        ]

        if missing_segment_ids:
            raise ValueError(
                "English segment IDs are missing from the "
                f"transcript segments: {missing_segment_ids}"
            )

        return self


class LinguisticCandidate(BaseModel):
    """One linguistic candidate proposed by Gemini."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    candidate_id: str = Field(
        min_length=1,
        max_length=100,
    )

    evidence_type: LinguisticEvidenceType

    observation: str = Field(
        min_length=1,
        max_length=1000,
    )

    transcript_text: str = Field(
        min_length=1,
        max_length=5000,
    )

    segment_id: str = Field(
        min_length=1,
        max_length=100,
    )

    suggested_varieties: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    explanation: str = Field(
        min_length=1,
        max_length=2000,
    )

    is_quoted_or_scripted: bool = False

    possible_transcription_error: bool = False

    is_generic_expression: bool = False

    @field_validator("suggested_varieties")
    @classmethod
    def normalize_varieties(
        cls,
        value: list[str],
    ) -> list[str]:
        """Normalize and deduplicate variety names."""

        normalized_values = [
            variety.strip()
            for variety in value
            if variety.strip()
        ]

        return list(
            dict.fromkeys(normalized_values)
        )


class LinguisticCandidateRequest(BaseModel):
    """Input for the Gemini Linguistic Candidate Tool."""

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

    segments: list[TranscriptSegment] = Field(
        min_length=1,
    )

    content_context: ContentContext = "unknown"

    maximum_candidates: int = Field(
        default=20,
        ge=1,
        le=100,
    )


class LinguisticCandidateResult(BaseModel):
    """Result returned by the Gemini candidate tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: LinguisticToolStatus

    provider: Literal["gemini"] = "gemini"

    model_name: str = Field(
        min_length=1,
        max_length=200,
    )

    candidates: list[LinguisticCandidate] = Field(
        default_factory=list,
    )

    detected_content_context: ContentContext = (
        "unknown"
    )

    context_explanation: str | None = Field(
        default=None,
        max_length=2000,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    error: LinguisticAnalysisError | None = None

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "LinguisticCandidateResult":
        """Validate success and failure result consistency."""

        if self.status == "success":
            if self.error is not None:
                raise ValueError(
                    "Successful candidate extraction cannot "
                    "contain an error."
                )

        elif self.error is None:
            raise ValueError(
                "Failed candidate extraction must contain "
                "a structured error."
            )

        return self


class VerifiedOccurrence(BaseModel):
    """One transcript occurrence confirmed by spaCy."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    segment_id: str = Field(
        min_length=1,
        max_length=100,
    )

    matched_text: str = Field(
        min_length=1,
        max_length=5000,
    )

    normalized_text: str = Field(
        min_length=1,
        max_length=5000,
    )

    sentence_text: str = Field(
        min_length=1,
        max_length=10_000,
    )

    start_seconds: float = Field(
        ge=0.0,
    )

    end_seconds: float = Field(
        gt=0.0,
    )

    token_start_index: int = Field(
        ge=0,
    )

    token_end_index: int = Field(
        gt=0,
    )

    lemmas: list[str] = Field(
        default_factory=list,
    )

    pos_tags: list[str] = Field(
        default_factory=list,
    )
    

    dependency_labels: list[str] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_occurrence(
        self,
    ) -> "VerifiedOccurrence":
        """Validate occurrence timestamps and token indexes."""

        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                "Occurrence end_seconds must be greater "
                "than start_seconds."
            )

        if (
            self.token_end_index
            <= self.token_start_index
        ):
            raise ValueError(
                "token_end_index must be greater than "
                "token_start_index."
            )

        return self


class SpacyVerificationRequest(BaseModel):
    """Input for the spaCy Evidence Verification Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    candidates: list[LinguisticCandidate] = Field(
        min_length=1,
    )

    segments: list[TranscriptSegment] = Field(
        min_length=1,
    )
class LinguisticCandidateDiagnostic(BaseModel):
    """Processing outcome for one Agent 3 candidate."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    candidate_id: str = Field(
        min_length=1,
        max_length=100,
    )

    evidence_type: LinguisticEvidenceType

    transcript_text: str = Field(
        min_length=1,
        max_length=5000,
    )

    segment_id: str = Field(
        min_length=1,
        max_length=100,
    )

    suggested_varieties: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    spacy_verified: bool = False

    source_status: (
        SourceVerificationStatus | None
    ) = None

    verified_source_count: int = Field(
        default=0,
        ge=0,
    )

    supported_varieties: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    reliability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    ambiguity_level: (
        AmbiguityLevel | None
    ) = None

    accepted: bool = False

    rejection_reasons: list[str] = Field(
        default_factory=list,
    )

    @field_validator(
        "suggested_varieties",
        "supported_varieties",
    )
    @classmethod
    def normalize_diagnostic_varieties(
        cls,
        value: list[str],
    ) -> list[str]:
        """Normalize and deduplicate variety names."""

        normalized_values = [
            variety.strip()
            for variety in value
            if variety.strip()
        ]

        return list(
            dict.fromkeys(normalized_values)
        )

    @field_validator(
        "rejection_reasons"
    )
    @classmethod
    def normalize_rejection_reasons(
        cls,
        value: list[str],
    ) -> list[str]:
        """Normalize and deduplicate rejection reasons."""

        normalized_reasons = [
            reason.strip()
            for reason in value
            if reason.strip()
        ]

        return list(
            dict.fromkeys(normalized_reasons)
        )

    @model_validator(mode="after")
    def validate_diagnostic_consistency(
        self,
    ) -> "LinguisticCandidateDiagnostic":
        """Validate candidate diagnostic consistency."""

        if self.accepted:
            if not self.spacy_verified:
                raise ValueError(
                    "Accepted candidate diagnostics must "
                    "be verified against the transcript."
                )

            if self.source_status not in {
                "verified",
                "partially_verified",
            }:
                raise ValueError(
                    "Accepted candidate diagnostics must "
                    "have verified source support."
                )

            if self.verified_source_count < 1:
                raise ValueError(
                    "Accepted candidate diagnostics must "
                    "contain at least one verified source."
                )

            if not self.supported_varieties:
                raise ValueError(
                    "Accepted candidate diagnostics must "
                    "contain at least one supported "
                    "English variety."
                )

            if self.reliability is None:
                raise ValueError(
                    "Accepted candidate diagnostics must "
                    "contain a reliability score."
                )

            if self.ambiguity_level is None:
                raise ValueError(
                    "Accepted candidate diagnostics must "
                    "contain an ambiguity level."
                )

            if self.rejection_reasons:
                raise ValueError(
                    "Accepted candidate diagnostics cannot "
                    "contain rejection reasons."
                )

        if (
            self.source_status
            in {
                "verified",
                "partially_verified",
            }
            and self.verified_source_count < 1
        ):
            raise ValueError(
                "Verified source status requires at "
                "least one verified source."
            )

        if (
            self.source_status
            not in {
                "verified",
                "partially_verified",
            }
            and self.verified_source_count > 0
        ):
            raise ValueError(
                "Unverified or failed source status "
                "cannot contain verified sources."
            )

        return self

class VerifiedLinguisticCandidate(BaseModel):
    """Gemini candidate verified against the transcript."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    candidate: LinguisticCandidate

    verified: bool

    structure_confirmed: bool = False

    occurrences: list[VerifiedOccurrence] = Field(
        default_factory=list,
    )

    independent_occurrence_count: int = Field(
        default=0,
        ge=0,
    )

    duplicate_or_replayed_occurrences: int = Field(
        default=0,
        ge=0,
    )

    verification_warnings: list[str] = Field(
        default_factory=list,
    )

    rejection_reason: str | None = Field(
        default=None,
        max_length=1000,
    )

    @model_validator(mode="after")
    def validate_verification(
        self,
    ) -> "VerifiedLinguisticCandidate":
        """Validate verified and rejected candidate states."""

        if self.verified and not self.occurrences:
            raise ValueError(
                "A verified candidate must contain at "
                "least one occurrence."
            )

        if (
            not self.verified
            and self.rejection_reason is None
        ):
            raise ValueError(
                "A rejected candidate must contain a "
                "rejection reason."
            )

        if (
            self.independent_occurrence_count
            > len(self.occurrences)
        ):
            raise ValueError(
                "Independent occurrence count cannot "
                "exceed total occurrences."
            )

        return self


class SpacyVerificationResult(BaseModel):
    """Result from the spaCy Evidence Verification Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: LinguisticToolStatus

    model_name: str = Field(
        min_length=1,
        max_length=200,
    )

    candidates: list[
        VerifiedLinguisticCandidate
    ] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    error: LinguisticAnalysisError | None = None

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "SpacyVerificationResult":
        """Validate spaCy result consistency."""

        if self.status == "success":
            if self.error is not None:
                raise ValueError(
                    "Successful spaCy verification cannot "
                    "contain an error."
                )

        elif self.error is None:
            raise ValueError(
                "Failed spaCy verification must contain "
                "a structured error."
            )

        return self


class SourceVerificationRequest(BaseModel):
    """Restricted research request for one candidate."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    candidate_id: str = Field(
        min_length=1,
        max_length=100,
    )

    candidate_text: str = Field(
        min_length=1,
        max_length=1000,
    )

    evidence_type: LinguisticEvidenceType

    suggested_varieties: list[str] = Field(
        default_factory=list,
        max_length=20,
    )


class AuthoritativeSourceEvidence(BaseModel):
    """One authoritative source supporting a linguistic claim."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    source_id: str = Field(
        min_length=1,
        max_length=100,
    )

    source_title: str = Field(
        min_length=1,
        max_length=500,
    )

    organization: str = Field(
        min_length=1,
        max_length=300,
    )

    source_url: str = Field(
        min_length=1,
        max_length=2000,
    )

    source_domain: str = Field(
        min_length=1,
        max_length=300,
    )

    source_type: Literal[
        "dictionary",
        "corpus",
        "linguistic_atlas",
        "peer_reviewed_paper",
        "university_reference",
    ]

    supported_claim: str = Field(
        min_length=1,
        max_length=2000,
    )

    supporting_excerpt: str | None = Field(
        default=None,
        max_length=1000,
    )

    supported_varieties: list[str] = Field(
        default_factory=list,
    )

    authority_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    accessed_date: str = Field(
        min_length=10,
        max_length=40,
    )


class SourceVerificationResult(BaseModel):
    """Result from restricted source verification."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: SourceVerificationStatus

    candidate_id: str = Field(
        min_length=1,
        max_length=100,
    )

    verified_sources: list[
        AuthoritativeSourceEvidence
    ] = Field(
        default_factory=list,
    )

    supported_varieties: list[str] = Field(
        default_factory=list,
    )

    shared_across_varieties: bool = False

    verification_summary: str | None = Field(
        default=None,
        max_length=2000,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    error: LinguisticAnalysisError | None = None

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "SourceVerificationResult":
        """Validate source verification consistency."""

        verified_statuses = {
            "verified",
            "partially_verified",
        }

        failed_statuses = {
            "retryable_failure",
            "terminal_failure",
        }

        if (
            self.status in verified_statuses
            and not self.verified_sources
        ):
            raise ValueError(
                "Verified source results must contain at "
                "least one source."
            )

        if (
            self.status in failed_statuses
            and self.error is None
        ):
            raise ValueError(
                "Failed source verification must contain "
                "a structured error."
            )

        if (
            self.status not in failed_statuses
            and self.error is not None
        ):
            raise ValueError(
                "Controlled source-verification outcomes "
                "cannot contain an error."
            )

        return self


class EvidenceScoringRequest(BaseModel):
    """Input for deterministic evidence scoring."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    candidate: VerifiedLinguisticCandidate

    source_verification: SourceVerificationResult

    transcription_status: Literal[
        "success",
        "limited",
    ]

    transcription_quality_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    content_context: ContentContext

    maximum_reliability: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
    )


class EvidenceScore(BaseModel):
    """Deterministic score for one linguistic indicator."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    candidate_id: str = Field(
        min_length=1,
        max_length=100,
    )

    source_authority_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    regional_specificity_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    repetition_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    transcript_support_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    context_fit_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    raw_reliability: float = Field(
        ge=0.0,
        le=1.0,
    )

    final_reliability: float = Field(
        ge=0.0,
        le=1.0,
    )

    ambiguity_level: AmbiguityLevel

    ambiguity_points: int = Field(
        ge=0,
        le=10,
    )

    ambiguity_reasons: list[str] = Field(
        default_factory=list,
    )

    accepted: bool

    rejection_reasons: list[str] = Field(
        default_factory=list,
    )


class LinguisticEvidence(BaseModel):
    """One validated linguistic observation."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    evidence_id: str = Field(
        min_length=1,
        max_length=100,
    )

    evidence_type: LinguisticEvidenceType

    observation: str = Field(
        min_length=1,
        max_length=1000,
    )

    transcript_text: str = Field(
        min_length=1,
        max_length=5000,
    )

    segment_id: str = Field(
        min_length=1,
        max_length=100,
    )

    start_seconds: float = Field(
        ge=0.0,
    )

    end_seconds: float = Field(
        gt=0.0,
    )

    supported_varieties: list[str] = Field(
        min_length=1,
    )

    sources: list[
        AuthoritativeSourceEvidence
    ] = Field(
        min_length=1,
    )

    reliability: float = Field(
        ge=0.0,
        le=1.0,
    )

    ambiguity_level: AmbiguityLevel

    ambiguity_reasons: list[str] = Field(
        default_factory=list,
    )

    occurrence_count: int = Field(
        ge=1,
    )

    content_context: ContentContext

    possible_transcription_error: bool = False

    is_quoted_or_scripted: bool = False

    @model_validator(mode="after")
    def validate_evidence_interval(
        self,
    ) -> "LinguisticEvidence":
        """Validate the evidence timestamp interval."""

        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                "Evidence end_seconds must be greater "
                "than start_seconds."
            )

        return self


class LinguisticEvidenceValidationRequest(BaseModel):
    """Input for final evidence validation."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    evidence: list[LinguisticEvidence] = Field(
        default_factory=list,
    )

    segments: list[TranscriptSegment] = Field(
        min_length=1,
    )

    minimum_reliability: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
    )

    maximum_runtime_reliability: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
    )

    @model_validator(mode="after")
    def validate_thresholds(
        self,
    ) -> "LinguisticEvidenceValidationRequest":
        """Validate evidence reliability thresholds."""

        if (
            self.minimum_reliability
            > self.maximum_runtime_reliability
        ):
            raise ValueError(
                "minimum_reliability cannot exceed "
                "maximum_runtime_reliability."
            )

        return self


class LinguisticEvidenceValidationResult(BaseModel):
    """Final deterministic evidence-validation result."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    valid_evidence: list[
        LinguisticEvidence
    ] = Field(
        default_factory=list,
    )

    rejected_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    rejection_reasons: dict[
        str,
        list[str],
    ] = Field(
        default_factory=dict,
    )

    duplicate_evidence_ids: list[str] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )


class LinguisticAnalysisResult(BaseModel):
    """Final result returned by Agent 3."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: LinguisticAnalysisStatus

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    candidate_diagnostics: list[
        LinguisticCandidateDiagnostic
    ] = Field(
        default_factory=list,
    )

    evidence: list[LinguisticEvidence] = Field(
        default_factory=list,
    )

    overall_quality: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    content_context: ContentContext = "unknown"

    analyzed_segment_ids: list[str] = Field(
        default_factory=list,
    )

    candidate_count: int = Field(
        default=0,
        ge=0,
    )

    verified_candidate_count: int = Field(
        default=0,
        ge=0,
    )

    rejected_candidate_count: int = Field(
        default=0,
        ge=0,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: LinguisticAnalysisError | None = None

    @field_validator(
        "analyzed_segment_ids"
    )
    @classmethod
    def normalize_analyzed_segment_ids(
        cls,
        value: list[str],
    ) -> list[str]:
        """Normalize and deduplicate analyzed segment IDs."""

        normalized_ids = [
            segment_id.strip()
            for segment_id in value
            if segment_id.strip()
        ]

        return list(
            dict.fromkeys(normalized_ids)
        )

    @field_validator(
        "warnings",
        "limitations",
    )
    @classmethod
    def normalize_result_messages(
        cls,
        value: list[str],
    ) -> list[str]:
        """Normalize and deduplicate result messages."""

        normalized_messages = [
            message.strip()
            for message in value
            if message.strip()
        ]

        return list(
            dict.fromkeys(normalized_messages)
        )

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "LinguisticAnalysisResult":
        """Validate final Agent 3 status consistency."""

        controlled_statuses = {
            "no_useful_indicators",
            "insufficient_evidence",
        }

        failed_statuses = {
            "retryable_failure",
            "terminal_failure",
        }

        if self.status == "success":
            if not self.evidence:
                raise ValueError(
                    "A successful linguistic-analysis "
                    "result must contain evidence."
                )

            if self.error is not None:
                raise ValueError(
                    "A successful result cannot contain "
                    "an error."
                )

        if self.status == "limited":
            if self.error is not None:
                raise ValueError(
                    "A limited result cannot contain "
                    "an error."
                )

            if (
                not self.evidence
                and not self.limitations
            ):
                raise ValueError(
                    "A limited result without accepted "
                    "evidence must explain why analysis "
                    "was limited."
                )

        if self.status in controlled_statuses:
            if self.error is not None:
                raise ValueError(
                    "Controlled Agent 3 outcomes cannot "
                    "contain an error."
                )

        if self.status in failed_statuses:
            if self.error is None:
                raise ValueError(
                    "A failed Agent 3 result must contain "
                    "a structured error."
                )

            if self.evidence:
                raise ValueError(
                    "A failed Agent 3 result cannot "
                    "contain accepted evidence."
                )

        if (
            self.verified_candidate_count
            > self.candidate_count
        ):
            raise ValueError(
                "verified_candidate_count cannot exceed "
                "candidate_count."
            )

        if (
            self.rejected_candidate_count
            > self.candidate_count
        ):
            raise ValueError(
                "rejected_candidate_count cannot exceed "
                "candidate_count."
            )

        

        if (
            self.candidate_diagnostics
            and len(self.candidate_diagnostics)
            > self.candidate_count
        ):
            raise ValueError(
                "candidate_diagnostics cannot contain "
                "more items than candidate_count."
            )

        diagnostic_ids = [
            diagnostic.candidate_id
            for diagnostic
            in self.candidate_diagnostics
        ]

        if len(diagnostic_ids) != len(
            set(diagnostic_ids)
        ):
            raise ValueError(
                "Candidate diagnostic IDs must be unique."
            )

        evidence_ids = [
            evidence.evidence_id
            for evidence in self.evidence
        ]

        if len(evidence_ids) != len(
            set(evidence_ids)
        ):
            raise ValueError(
                "Linguistic evidence IDs must be unique."
            )

        accepted_diagnostic_count = sum(
            1
            for diagnostic
            in self.candidate_diagnostics
            if diagnostic.accepted
        )

        if (
            self.candidate_diagnostics
            and accepted_diagnostic_count
            != len(self.evidence)
        ):
            raise ValueError(
                "The number of accepted candidate "
                "diagnostics must equal the number of "
                "accepted evidence items."
            )

        if (
            self.status
            == "no_useful_indicators"
            and self.evidence
        ):
            raise ValueError(
                "A no_useful_indicators result cannot "
                "contain accepted evidence."
            )

        if (
            self.status
            == "insufficient_evidence"
            and self.evidence
        ):
            raise ValueError(
                "An insufficient_evidence result cannot "
                "contain accepted evidence."
            )

        return self