from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from models.error_models import TranscriptionError


TranscriptionToolStatus = Literal[
    "success",
    "retryable_failure",
    "terminal_failure",
]

TranscriptQualityStatus = Literal[
    "valid",
    "limited",
    "unusable",
    "invalid",
]

TranscriptionStatus = Literal[
    "success",
    "limited",
    "non_english",
    "insufficient_evidence",
    "retryable_failure",
    "terminal_failure",
]


class SpeechToTextRequest(BaseModel):
    """Input received by the Speech-to-Text Agent."""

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

    audio_path: Path

    audio_duration_seconds: float = Field(
        gt=0,
    )

    expected_language: Literal["en"] = "en"

    @field_validator("audio_path")
    @classmethod
    def validate_audio_extension(
        cls,
        value: Path,
    ) -> Path:
        """Require Agent 1's normalized WAV output."""

        if value.suffix.lower() != ".wav":
            raise ValueError(
                "Agent 2 requires a normalized WAV file."
            )

        return value


class TranscriptWord(BaseModel):
    """One timestamped word returned by Gemini."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    word_id: str = Field(
        min_length=1,
        max_length=100,
    )

    text: str = Field(
        min_length=1,
        max_length=500,
    )

    start_seconds: float = Field(
        ge=0,
    )

    end_seconds: float = Field(
        gt=0,
    )

    language_code: str | None = Field(
        default=None,
        min_length=2,
        max_length=20,
    )

    speaker_label: str | None = Field(
        default=None,
        max_length=100,
    )

    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    @field_validator("text")
    @classmethod
    def validate_word_text(
        cls,
        value: str,
    ) -> str:
        """Reject empty word content."""

        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError(
                "Transcript word text cannot be empty."
            )

        return normalized_value

    @field_validator("language_code")
    @classmethod
    def normalize_language_code(
        cls,
        value: str | None,
    ) -> str | None:
        """Normalize optional language codes."""

        if value is None:
            return None

        return value.strip().lower()

    @model_validator(mode="after")
    def validate_word_timestamps(
        self,
    ) -> "TranscriptWord":
        """Ensure word timestamps form a valid interval."""

        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                "Word end_seconds must be greater than "
                "start_seconds."
            )

        return self


class RawTranscriptSegment(BaseModel):
    """One raw timestamped segment returned by Gemini."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    segment_id: str = Field(
        min_length=1,
        max_length=100,
    )

    start_seconds: float = Field(
        ge=0,
    )

    end_seconds: float = Field(
        gt=0,
    )

    text: str = Field(
        min_length=1,
        max_length=20_000,
    )

    language_code: str | None = Field(
        default=None,
        min_length=2,
        max_length=20,
    )

    speaker_label: str | None = Field(
        default=None,
        max_length=100,
    )

    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    words: list[TranscriptWord] = Field(
        default_factory=list,
    )

    @field_validator("text")
    @classmethod
    def validate_segment_text(
        cls,
        value: str,
    ) -> str:
        """Reject empty segment content."""

        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError(
                "Transcript segment text cannot be empty."
            )

        return normalized_value

    @field_validator("language_code")
    @classmethod
    def normalize_language_code(
        cls,
        value: str | None,
    ) -> str | None:
        """Normalize optional language codes."""

        if value is None:
            return None

        return value.strip().lower()

    @model_validator(mode="after")
    def validate_segment_timestamps(
        self,
    ) -> "RawTranscriptSegment":
        """Validate segment and word timestamp boundaries."""

        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                "Segment end_seconds must be greater than "
                "start_seconds."
            )

        previous_word_end = self.start_seconds

        for word in self.words:
            if word.start_seconds < self.start_seconds:
                raise ValueError(
                    f"Word '{word.word_id}' starts before "
                    "its segment."
                )

            if word.end_seconds > self.end_seconds:
                raise ValueError(
                    f"Word '{word.word_id}' ends after "
                    "its segment."
                )

            if word.start_seconds < previous_word_end:
                raise ValueError(
                    f"Word '{word.word_id}' overlaps or is "
                    "out of order."
                )

            previous_word_end = word.end_seconds

        return self


class SpeechRecognitionRequest(BaseModel):
    """Input for the Gemini Speech Recognition Tool."""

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

    audio_path: Path

    audio_duration_seconds: float = Field(
        gt=0,
    )

    expected_language: Literal["en"] = "en"

    include_word_timestamps: bool = True
    enable_speaker_diarization: bool = False
    preserve_code_switching: bool = True

    custom_vocabulary: list[str] = Field(
        default_factory=list,
        max_length=100,
    )

    @field_validator("audio_path")
    @classmethod
    def validate_audio_extension(
        cls,
        value: Path,
    ) -> Path:
        """Require a normalized WAV file."""

        if value.suffix.lower() != ".wav":
            raise ValueError(
                "Speech recognition requires a WAV file."
            )

        return value

    @field_validator("custom_vocabulary")
    @classmethod
    def validate_custom_vocabulary(
        cls,
        value: list[str],
    ) -> list:
        """Normalize and deduplicate vocabulary hints."""

        normalized_terms: list[str] = []

        for term in value:
            normalized_term = term.strip()

            if not normalized_term:
                continue

            if len(normalized_term) > 200:
                raise ValueError(
                    "Each custom vocabulary term must be "
                    "200 characters or fewer."
                )

            normalized_terms.append(normalized_term)

        return list(
            dict.fromkeys(normalized_terms)
        )


class SpeechRecognitionResult(BaseModel):
    """Raw normalized result from the Gemini tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: TranscriptionToolStatus

    provider: Literal["gemini"] = "gemini"

    model_name: str = Field(
        min_length=1,
        max_length=200,
    )

    primary_language: str | None = Field(
        default=None,
        min_length=2,
        max_length=20,
    )

    primary_language_confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    english_probability: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    transcript: str = Field(
        default="",
        max_length=1_000_000,
    )

    segments: list[RawTranscriptSegment] = Field(
        default_factory=list,
    )

    code_switching_detected: bool = False

    detected_language_codes: list[str] = Field(
        default_factory=list,
    )

    uploaded_file_name: str | None = None

    warnings: list[str] = Field(
        default_factory=list,
    )

    error: TranscriptionError | None = None

    @field_validator("primary_language")
    @classmethod
    def normalize_primary_language(
        cls,
        value: str | None,
    ) -> str | None:
        """Normalize the primary language code."""

        if value is None:
            return None

        return value.strip().lower()

    @field_validator("detected_language_codes")
    @classmethod
    def normalize_detected_languages(
        cls,
        value: list[str],
    ) -> list:
        """Normalize and deduplicate detected languages."""

        normalized_codes = [
            code.strip().lower()
            for code in value
            if code.strip()
        ]

        return list(
            dict.fromkeys(normalized_codes)
        )

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "SpeechRecognitionResult":
        """Validate success and failure result consistency."""

        if self.status == "success":
            if not self.transcript.strip():
                raise ValueError(
                    "Successful speech recognition must "
                    "contain a transcript."
                )

            if not self.segments:
                raise ValueError(
                    "Successful speech recognition must "
                    "contain timestamped segments."
                )

            if self.primary_language is None:
                raise ValueError(
                    "Successful speech recognition must "
                    "contain a primary language."
                )

            if self.error is not None:
                raise ValueError(
                    "Successful speech recognition cannot "
                    "contain an error."
                )

        elif self.error is None:
            raise ValueError(
                "Failed speech recognition must contain "
                "a structured error."
            )

        return self


class TranscriptQualityRequest(BaseModel):
    """Input for the Transcript Quality Validation Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    audio_duration_seconds: float = Field(
        gt=0,
    )

    expected_language: Literal["en"] = "en"

    primary_language: str | None = Field(
        default=None,
        min_length=2,
        max_length=20,
    )

    transcript: str = Field(
        default="",
        max_length=1_000_000,
    )

    segments: list[RawTranscriptSegment] = Field(
        default_factory=list,
    )

    provider_code_switching_detected: bool = False

    minimum_usable_speech_seconds: float = Field(
        default=10.0,
        ge=1,
    )

    normal_english_ratio_threshold: float = Field(
        default=0.80,
        ge=0,
        le=1,
    )

    minimum_english_ratio_threshold: float = Field(
        default=0.60,
        ge=0,
        le=1,
    )

    maximum_repeated_segment_ratio: float = Field(
        default=0.30,
        ge=0,
        le=1,
    )

    @field_validator("primary_language")
    @classmethod
    def normalize_primary_language(
        cls,
        value: str | None,
    ) -> str | None:
        """Normalize the optional primary language."""

        if value is None:
            return None

        return value.strip().lower()

    @model_validator(mode="after")
    def validate_thresholds(
        self,
    ) -> "TranscriptQualityRequest":
        """Validate related transcript-quality thresholds."""

        if (
            self.minimum_english_ratio_threshold
            >= self.normal_english_ratio_threshold
        ):
            raise ValueError(
                "minimum_english_ratio_threshold must be "
                "lower than normal_english_ratio_threshold."
            )

        if (
            self.minimum_usable_speech_seconds
            > self.audio_duration_seconds
        ):
            raise ValueError(
                "minimum_usable_speech_seconds cannot exceed "
                "audio_duration_seconds."
            )

        return self


class TranscriptQualityResult(BaseModel):
    """Deterministic transcript-quality evaluation."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: TranscriptQualityStatus

    quality_score: float = Field(
        ge=0,
        le=1,
    )

    usable_speech_seconds: float = Field(
        ge=0,
    )

    english_speech_seconds: float | None = Field(
        default=None,
        ge=0,
    )

    english_speech_ratio: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    total_segment_count: int = Field(
        ge=0,
    )

    english_segment_count: int = Field(
        ge=0,
    )

    non_english_segment_count: int = Field(
        ge=0,
    )

    empty_segment_count: int = Field(
        ge=0,
    )

    repeated_segment_ratio: float = Field(
        ge=0,
        le=1,
    )

    timestamp_errors: list[str] = Field(
        default_factory=list,
    )

    english_segment_ids: list[str] = Field(
        default_factory=list,
    )

    excluded_segment_ids: list[str] = Field(
        default_factory=list,
    )

    code_switching_detected: bool = False

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_counts(
        self,
    ) -> "TranscriptQualityResult":
        """Validate segment counts and routing identifiers."""

        classified_segment_count = (
            self.english_segment_count
            + self.non_english_segment_count
            + self.empty_segment_count
        )

        if classified_segment_count > self.total_segment_count:
            raise ValueError(
                "Classified segment count cannot exceed "
                "total_segment_count."
            )

        overlapping_ids = (
            set(self.english_segment_ids)
            & set(self.excluded_segment_ids)
        )

        if overlapping_ids:
            raise ValueError(
                "A segment cannot be both included and "
                "excluded."
            )

        return self


class TranscriptSegment(BaseModel):
    """Validated segment passed to Agent 3."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    segment_id: str = Field(
        min_length=1,
        max_length=100,
    )

    start_seconds: float = Field(
        ge=0,
    )

    end_seconds: float = Field(
        gt=0,
    )

    text: str = Field(
        min_length=1,
        max_length=20_000,
    )

    language_code: str | None = Field(
        default=None,
        min_length=2,
        max_length=20,
    )

    speaker_label: str | None = Field(
        default=None,
        max_length=100,
    )

    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    words: list[TranscriptWord] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_timestamps(
        self,
    ) -> "TranscriptSegment":
        """Validate the transcript segment interval."""

        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                "Segment end_seconds must be greater than "
                "start_seconds."
            )

        return self


class TranscriptionResult(BaseModel):
    """Final structured result returned by Agent 2."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: TranscriptionStatus

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    provider: Literal["gemini"] = "gemini"

    model_name: str = Field(
        min_length=1,
        max_length=200,
    )

    language_code: str | None = Field(
        default=None,
        min_length=2,
        max_length=20,
    )

    language_confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    english_probability: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    transcript: str = Field(
        default="",
        max_length=1_000_000,
    )

    segments: list[TranscriptSegment] = Field(
        default_factory=list,
    )

    usable_speech_seconds: float = Field(
        default=0,
        ge=0,
    )

    quality_score: float = Field(
        default=0,
        ge=0,
        le=1,
    )

    code_switching_detected: bool = False

    english_segment_ids: list[str] = Field(
        default_factory=list,
    )

    excluded_segment_ids: list[str] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: TranscriptionError | None = None

    @field_validator("language_code")
    @classmethod
    def normalize_language_code(
        cls,
        value: str | None,
    ) -> str | None:
        """Normalize the final language code."""

        if value is None:
            return None

        return value.strip().lower()

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "TranscriptionResult":
        """Validate final Agent 2 result consistency."""

        usable_statuses = {
            "success",
            "limited",
        }

        failure_statuses = {
            "retryable_failure",
            "terminal_failure",
        }

        if self.status in usable_statuses:
            if not self.transcript.strip():
                raise ValueError(
                    "A usable transcription result must "
                    "contain transcript text."
                )

            if not self.segments:
                raise ValueError(
                    "A usable transcription result must "
                    "contain timestamped segments."
                )

            if not self.english_segment_ids:
                raise ValueError(
                    "A usable transcription result must "
                    "contain at least one English segment."
                )

            if self.error is not None:
                raise ValueError(
                    "A usable transcription result cannot "
                    "contain an error."
                )

        if self.status in failure_statuses:
            if self.error is None:
                raise ValueError(
                    "A failed transcription result must "
                    "contain a structured error."
                )

        if (
            self.status
            in {
                "non_english",
                "insufficient_evidence",
            }
            and self.error is not None
        ):
            raise ValueError(
                "Controlled transcription outcomes should "
                "use limitations instead of an error."
            )

        overlapping_ids = (
            set(self.english_segment_ids)
            & set(self.excluded_segment_ids)
        )

        if overlapping_ids:
            raise ValueError(
                "A segment cannot be both selected and "
                "excluded."
            )

        return self