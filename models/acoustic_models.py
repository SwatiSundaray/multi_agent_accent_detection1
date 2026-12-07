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
    AcousticAnalysisError,
)


AcousticAnalysisStatus = Literal[
    "success",
    "limited",
    "insufficient_evidence",
    "review_required",
    "retryable_failure",
    "terminal_failure",
]

AudioQualityStatus = Literal[
    "success",
    "limited",
    "insufficient_audio",
    "terminal_failure",
]

VadStatus = Literal[
    "success",
    "limited",
    "insufficient_speech",
    "retryable_failure",
    "terminal_failure",
]

SelectedAudioStatus = Literal[
    "success",
    "retryable_failure",
    "terminal_failure",
]

AcousticFeatureStatus = Literal[
    "success",
    "limited",
    "retryable_failure",
    "terminal_failure",
]

AcousticValidationStatus = Literal[
    "success",
    "limited",
    "insufficient_evidence",
    "review_required",
    "terminal_failure",
]

SpeakerStatus = Literal[
    "single_speaker",
    "multiple_speakers",
    "uncertain",
]

AcousticEvidenceType = Literal[
    "mfcc",
    "pitch",
    "energy",
    "timing",
    "spectral",
]


class AcousticAnalysisRequest(BaseModel):
    """Input received by the Acoustic Analysis Agent."""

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
        gt=0.0,
    )

    sample_rate_hz: int = Field(
        gt=0,
    )

    channels: int = Field(
        gt=0,
    )

    expected_single_speaker: bool = True

    speaker_status: SpeakerStatus = (
        "single_speaker"
    )

    minimum_usable_speech_seconds: float = Field(
        default=10.0,
        gt=0.0,
        le=600.0,
    )

    target_usable_speech_seconds: float = Field(
        default=30.0,
        gt=0.0,
        le=1800.0,
    )

    maximum_analyzed_speech_seconds: float = Field(
        default=60.0,
        gt=0.0,
        le=3600.0,
    )

    feature_schema_version: str = Field(
        default="acoustic_features_v1",
        min_length=1,
        max_length=100,
    )

    @field_validator("audio_path")
    @classmethod
    def validate_audio_path(
        cls,
        value: Path,
    ) -> Path:
        """Require a normalized WAV input path."""

        if not str(value).strip():
            raise ValueError(
                "audio_path cannot be empty."
            )

        if value.suffix.lower() != ".wav":
            raise ValueError(
                "Agent 4 requires a normalized WAV file."
            )

        return value

    @model_validator(mode="after")
    def validate_duration_thresholds(
        self,
    ) -> "AcousticAnalysisRequest":
        """Validate Agent 4 duration thresholds."""

        if (
            self.minimum_usable_speech_seconds
            > self.target_usable_speech_seconds
        ):
            raise ValueError(
                "minimum_usable_speech_seconds cannot "
                "exceed target_usable_speech_seconds."
            )

        if (
            self.target_usable_speech_seconds
            > self.maximum_analyzed_speech_seconds
        ):
            raise ValueError(
                "target_usable_speech_seconds cannot "
                "exceed "
                "maximum_analyzed_speech_seconds."
            )

        if (
            self.minimum_usable_speech_seconds
            > self.audio_duration_seconds
        ):
            raise ValueError(
                "minimum_usable_speech_seconds cannot "
                "exceed audio_duration_seconds."
            )

        return self


class AudioQualityRequest(BaseModel):
    """Input for the Audio Quality Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    audio_path: Path

    expected_sample_rate_hz: int = Field(
        default=16_000,
        gt=0,
    )

    expected_channels: int = Field(
        default=1,
        gt=0,
    )

    minimum_audio_duration_seconds: float = Field(
        default=10.0,
        gt=0.0,
    )

    clipping_amplitude_threshold: float = Field(
        default=0.99,
        gt=0.0,
        le=1.0,
    )

    maximum_clipping_ratio: float = Field(
        default=0.01,
        ge=0.0,
        le=1.0,
    )

    hard_failure_clipping_ratio: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
    )

    maximum_absolute_dc_offset: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
    )

    minimum_rms_dbfs: float = Field(
        default=-50.0,
        ge=-120.0,
        le=0.0,
    )

    @field_validator("audio_path")
    @classmethod
    def validate_audio_path(
        cls,
        value: Path,
    ) -> Path:
        """Require a WAV input path."""

        if not str(value).strip():
            raise ValueError(
                "audio_path cannot be empty."
            )

        if value.suffix.lower() != ".wav":
            raise ValueError(
                "The Audio Quality Tool requires a WAV "
                "file."
            )

        return value

    @model_validator(mode="after")
    def validate_quality_thresholds(
        self,
    ) -> "AudioQualityRequest":
        """Validate clipping thresholds."""

        if (
            self.maximum_clipping_ratio
            > self.hard_failure_clipping_ratio
        ):
            raise ValueError(
                "maximum_clipping_ratio cannot exceed "
                "hard_failure_clipping_ratio."
            )

        return self


class AudioQualityResult(BaseModel):
    """Result returned by the Audio Quality Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: AudioQualityStatus

    audio_path: Path | None = None

    duration_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )

    sample_rate_hz: int = Field(
        default=0,
        ge=0,
    )

    channels: int = Field(
        default=0,
        ge=0,
    )

    sample_count: int = Field(
        default=0,
        ge=0,
    )

    rms_dbfs: float | None = None
    peak_dbfs: float | None = None

    clipping_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    dc_offset: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
    )

    non_finite_sample_count: int = Field(
        default=0,
        ge=0,
    )

    quality_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: AcousticAnalysisError | None = None

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "AudioQualityResult":
        """Validate controlled and failed result states."""

        if self.status in {
            "success",
            "limited",
            "insufficient_audio",
        }:
            if self.error is not None:
                raise ValueError(
                    "Controlled audio-quality outcomes "
                    "cannot contain an error."
                )

        if self.status in {
            "success",
            "limited",
        }:
            if self.duration_seconds <= 0.0:
                raise ValueError(
                    "Usable audio-quality results must "
                    "contain a positive duration."
                )

            if self.sample_rate_hz <= 0:
                raise ValueError(
                    "Usable audio-quality results must "
                    "contain a valid sample rate."
                )

            if self.channels <= 0:
                raise ValueError(
                    "Usable audio-quality results must "
                    "contain a valid channel count."
                )

        if (
            self.status == "terminal_failure"
            and self.error is None
        ):
            raise ValueError(
                "Failed audio-quality results must "
                "contain a structured error."
            )

        return self


class AcousticSpeechSegment(BaseModel):
    """One timestamped speech interval produced by VAD."""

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
        ge=0.0,
    )

    end_seconds: float = Field(
        gt=0.0,
    )

    duration_seconds: float = Field(
        gt=0.0,
    )

    speech_probability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    selected: bool = True

    rejection_reasons: list[str] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_segment_interval(
        self,
    ) -> "AcousticSpeechSegment":
        """Validate timestamp and selection consistency."""

        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                "Speech segment end_seconds must be "
                "greater than start_seconds."
            )

        calculated_duration = (
            self.end_seconds
            - self.start_seconds
        )

        if abs(
            self.duration_seconds
            - calculated_duration
        ) > 0.05:
            raise ValueError(
                "Speech segment duration_seconds does "
                "not match its timestamp interval."
            )

        if (
            self.selected
            and self.rejection_reasons
        ):
            raise ValueError(
                "A selected speech segment cannot "
                "contain rejection reasons."
            )

        if (
            not self.selected
            and not self.rejection_reasons
        ):
            raise ValueError(
                "A rejected speech segment must explain "
                "why it was rejected."
            )

        return self


class VadRequest(BaseModel):
    """Input for the Silero Voice Activity Detection Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    audio_path: Path

    sample_rate_hz: int = Field(
        default=16_000,
        gt=0,
    )

    audio_duration_seconds: float = Field(
        gt=0.0,
    )

    minimum_raw_speech_seconds: float = Field(
        default=0.50,
        gt=0.0,
    )

    minimum_selected_segment_seconds: float = Field(
        default=1.50,
        gt=0.0,
    )

    maximum_selected_segment_seconds: float = Field(
        default=15.0,
        gt=0.0,
    )

    merge_gap_seconds: float = Field(
        default=0.25,
        ge=0.0,
        le=5.0,
    )

    minimum_usable_speech_seconds: float = Field(
        default=10.0,
        gt=0.0,
    )

    target_usable_speech_seconds: float = Field(
        default=30.0,
        gt=0.0,
    )

    maximum_analyzed_speech_seconds: float = Field(
        default=60.0,
        gt=0.0,
    )

    @field_validator("audio_path")
    @classmethod
    def validate_audio_path(
        cls,
        value: Path,
    ) -> Path:
        """Require a WAV input path."""

        if value.suffix.lower() != ".wav":
            raise ValueError(
                "The VAD Tool requires a WAV file."
            )

        return value

    @model_validator(mode="after")
    def validate_vad_thresholds(
        self,
    ) -> "VadRequest":
        """Validate segment and speech thresholds."""

        if (
            self.minimum_raw_speech_seconds
            > self.minimum_selected_segment_seconds
        ):
            raise ValueError(
                "minimum_raw_speech_seconds cannot "
                "exceed "
                "minimum_selected_segment_seconds."
            )

        if (
            self.minimum_selected_segment_seconds
            > self.maximum_selected_segment_seconds
        ):
            raise ValueError(
                "minimum_selected_segment_seconds cannot "
                "exceed "
                "maximum_selected_segment_seconds."
            )

        if (
            self.minimum_usable_speech_seconds
            > self.target_usable_speech_seconds
        ):
            raise ValueError(
                "minimum_usable_speech_seconds cannot "
                "exceed target_usable_speech_seconds."
            )

        if (
            self.target_usable_speech_seconds
            > self.maximum_analyzed_speech_seconds
        ):
            raise ValueError(
                "target_usable_speech_seconds cannot "
                "exceed "
                "maximum_analyzed_speech_seconds."
            )

        return self


class VadResult(BaseModel):
    """Result returned by the Silero VAD Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: VadStatus

    model_name: str = Field(
        default="silero_vad",
        min_length=1,
        max_length=200,
    )

    segments: list[
        AcousticSpeechSegment
    ] = Field(
        default_factory=list,
    )

    selected_segment_ids: list[str] = Field(
        default_factory=list,
    )

    usable_speech_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )

    speech_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: AcousticAnalysisError | None = None

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "VadResult":
        """Validate VAD output consistency."""

        segment_ids = [
            segment.segment_id
            for segment in self.segments
        ]

        if len(segment_ids) != len(
            set(segment_ids)
        ):
            raise ValueError(
                "VAD segment IDs must be unique."
            )

        selected_ids_from_segments = [
            segment.segment_id
            for segment in self.segments
            if segment.selected
        ]

        if (
            self.selected_segment_ids
            != selected_ids_from_segments
        ):
            raise ValueError(
                "selected_segment_ids must match the "
                "selected VAD segments in their original "
                "order."
            )

        selected_duration = sum(
            segment.duration_seconds
            for segment in self.segments
            if segment.selected
        )

        if abs(
            self.usable_speech_seconds
            - selected_duration
        ) > 0.10:
            raise ValueError(
                "usable_speech_seconds must match the "
                "selected segment durations."
            )

        if self.status in {
            "success",
            "limited",
        }:
            if self.error is not None:
                raise ValueError(
                    "Usable VAD results cannot contain "
                    "an error."
                )

            if not self.selected_segment_ids:
                raise ValueError(
                    "Usable VAD results must contain "
                    "selected speech segments."
                )

        if (
            self.status == "insufficient_speech"
            and self.error is not None
        ):
            raise ValueError(
                "An insufficient-speech result cannot "
                "contain an error."
            )

        if self.status in {
            "retryable_failure",
            "terminal_failure",
        }:
            if self.error is None:
                raise ValueError(
                    "Failed VAD results must contain a "
                    "structured error."
                )

        return self


class SelectedAudioRequest(BaseModel):
    """Input for creating selected_speech.wav."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    audio_path: Path

    sample_rate_hz: int = Field(
        gt=0,
    )

    audio_duration_seconds: float = Field(
        gt=0.0,
    )

    selected_segments: list[
        AcousticSpeechSegment
    ] = Field(
        min_length=1,
    )

    output_directory: Path

    separator_seconds: float = Field(
        default=0.25,
        ge=0.0,
        le=2.0,
    )

    output_filename: str = Field(
        default="selected_speech.wav",
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )

    @field_validator("audio_path")
    @classmethod
    def validate_audio_path(
        cls,
        value: Path,
    ) -> Path:
        """Require normalized WAV input."""

        if not str(value).strip():
            raise ValueError(
                "audio_path cannot be empty."
            )

        if value.suffix.lower() != ".wav":
            raise ValueError(
                "The Selected Audio Tool requires a WAV "
                "file."
            )

        return value

    @field_validator("output_filename")
    @classmethod
    def validate_output_filename(
        cls,
        value: str,
    ) -> str:
        """Require a safe WAV output filename."""

        normalized_value = value.strip()

        if not normalized_value.lower().endswith(
            ".wav"
        ):
            raise ValueError(
                "output_filename must use the WAV "
                "extension."
            )

        if Path(normalized_value).name != (
            normalized_value
        ):
            raise ValueError(
                "output_filename cannot contain a "
                "directory path."
            )

        return normalized_value

    @model_validator(mode="after")
    def validate_segments(
        self,
    ) -> "SelectedAudioRequest":
        """Validate selected segments and audio bounds."""

        segment_ids = [
            segment.segment_id
            for segment in self.selected_segments
        ]

        if len(segment_ids) != len(
            set(segment_ids)
        ):
            raise ValueError(
                "Selected segment IDs must be unique."
            )

        previous_end_seconds: float | None = None

        for segment in self.selected_segments:
            if not segment.selected:
                raise ValueError(
                    "SelectedAudioRequest can contain "
                    "only selected speech segments."
                )

            if (
                segment.end_seconds
                > self.audio_duration_seconds + 0.05
            ):
                raise ValueError(
                    "A selected segment exceeds the "
                    "audio duration."
                )

            if (
                previous_end_seconds is not None
                and segment.start_seconds
                < previous_end_seconds - 0.05
            ):
                raise ValueError(
                    "Selected speech segments cannot "
                    "overlap."
                )

            previous_end_seconds = (
                segment.end_seconds
            )

        return self


class SelectedAudioResult(BaseModel):
    """Result returned by the Selected Audio Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: SelectedAudioStatus

    selected_audio_path: Path | None = None

    selected_segment_ids: list[str] = Field(
        default_factory=list,
    )

    source_speech_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )

    separator_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )

    separator_count: int = Field(
        default=0,
        ge=0,
    )

    output_duration_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )

    sample_rate_hz: int = Field(
        default=0,
        ge=0,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: AcousticAnalysisError | None = None

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "SelectedAudioResult":
        """Validate selected-audio result consistency."""

        if self.status == "success":
            if self.error is not None:
                raise ValueError(
                    "A successful selected-audio result "
                    "cannot contain an error."
                )

            if self.selected_audio_path is None:
                raise ValueError(
                    "A successful selected-audio result "
                    "must contain an output path."
                )

            if (
                self.selected_audio_path.suffix.lower()
                != ".wav"
            ):
                raise ValueError(
                    "The selected-audio output must be "
                    "a WAV file."
                )

            if not self.selected_segment_ids:
                raise ValueError(
                    "A successful selected-audio result "
                    "must contain selected segment IDs."
                )

            if len(
                self.selected_segment_ids
            ) != len(
                set(self.selected_segment_ids)
            ):
                raise ValueError(
                    "Selected-audio segment IDs must be "
                    "unique."
                )

            if self.source_speech_seconds <= 0.0:
                raise ValueError(
                    "A successful selected-audio result "
                    "must have positive source speech."
                )

            if self.output_duration_seconds <= 0.0:
                raise ValueError(
                    "A successful selected-audio result "
                    "must have positive output duration."
                )

            if self.sample_rate_hz <= 0:
                raise ValueError(
                    "A successful selected-audio result "
                    "must contain a valid sample rate."
                )

            expected_separator_count = max(
                0,
                len(self.selected_segment_ids) - 1,
            )

            if (
                self.separator_count
                != expected_separator_count
            ):
                raise ValueError(
                    "separator_count must match the "
                    "number of gaps between segments."
                )

            expected_output_duration = (
                self.source_speech_seconds
                + (
                    self.separator_count
                    * self.separator_seconds
                )
            )

            if abs(
                self.output_duration_seconds
                - expected_output_duration
            ) > 0.10:
                raise ValueError(
                    "output_duration_seconds must match "
                    "speech duration plus separators."
                )

        if self.status in {
            "retryable_failure",
            "terminal_failure",
        }:
            if self.error is None:
                raise ValueError(
                    "A failed selected-audio result must "
                    "contain a structured error."
                )

            if self.selected_audio_path is not None:
                raise ValueError(
                    "A failed selected-audio result "
                    "cannot contain an output path."
                )

        return self


class AcousticFeatureRequest(BaseModel):
    """Input for the Acoustic Feature Tool."""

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

    sample_rate_hz: int = Field(
        gt=0,
    )

    audio_duration_seconds: float = Field(
        gt=0.0,
    )

    selected_segments: list[
        AcousticSpeechSegment
    ] = Field(
        min_length=1,
    )

    feature_schema_version: str = Field(
        default="acoustic_features_v1",
        min_length=1,
        max_length=100,
    )

    output_directory: Path

    @field_validator("audio_path")
    @classmethod
    def validate_audio_path(
        cls,
        value: Path,
    ) -> Path:
        """Require normalized WAV input."""

        if value.suffix.lower() != ".wav":
            raise ValueError(
                "The Acoustic Feature Tool requires a "
                "WAV file."
            )

        return value

    @model_validator(mode="after")
    def validate_selected_segments(
        self,
    ) -> "AcousticFeatureRequest":
        """Validate selected segment references and bounds."""

        segment_ids = [
            segment.segment_id
            for segment in self.selected_segments
        ]

        if len(segment_ids) != len(
            set(segment_ids)
        ):
            raise ValueError(
                "Selected acoustic segment IDs must be "
                "unique."
            )

        previous_end_seconds: float | None = None

        for segment in self.selected_segments:
            if not segment.selected:
                raise ValueError(
                    "AcousticFeatureRequest can contain "
                    "only selected speech segments."
                )

            if (
                segment.end_seconds
                > self.audio_duration_seconds + 0.05
            ):
                raise ValueError(
                    "A selected speech segment falls "
                    "outside the audio duration."
                )

            if (
                previous_end_seconds is not None
                and segment.start_seconds
                < previous_end_seconds - 0.05
            ):
                raise ValueError(
                    "Selected acoustic segments cannot "
                    "overlap."
                )

            previous_end_seconds = (
                segment.end_seconds
            )

        return self


class AcousticFeatureResult(BaseModel):
    """Result returned by the Acoustic Feature Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: AcousticFeatureStatus

    feature_schema_version: str = Field(
        min_length=1,
        max_length=100,
    )

    feature_names: list[str] = Field(
        default_factory=list,
    )

    feature_values: list[float] = Field(
        default_factory=list,
    )

    selected_segment_ids: list[str] = Field(
        default_factory=list,
    )

    feature_count: int = Field(
        default=0,
        ge=0,
    )

    valid_feature_count: int = Field(
        default=0,
        ge=0,
    )

    missing_feature_count: int = Field(
        default=0,
        ge=0,
    )

    feature_artifact_path: Path | None = None
    feature_metadata_path: Path | None = None

    feature_group_names: list[
        AcousticEvidenceType
    ] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: AcousticAnalysisError | None = None

    @model_validator(mode="after")
    def validate_feature_result(
        self,
    ) -> "AcousticFeatureResult":
        """Validate feature-vector consistency."""

        if len(self.feature_names) != len(
            self.feature_values
        ):
            raise ValueError(
                "Feature-name and feature-value counts "
                "must match."
            )

        if len(self.feature_names) != len(
            set(self.feature_names)
        ):
            raise ValueError(
                "Acoustic feature names must be unique."
            )

        if self.feature_count != len(
            self.feature_names
        ):
            raise ValueError(
                "feature_count must match the number of "
                "feature names."
            )

        if (
            self.valid_feature_count
            + self.missing_feature_count
            != self.feature_count
        ):
            raise ValueError(
                "Valid and missing feature counts must "
                "equal feature_count."
            )

        if self.status in {
            "success",
            "limited",
        }:
            if self.error is not None:
                raise ValueError(
                    "Usable feature results cannot "
                    "contain an error."
                )

            if not self.feature_names:
                raise ValueError(
                    "Usable feature results must contain "
                    "features."
                )

            if not self.selected_segment_ids:
                raise ValueError(
                    "Usable feature results must contain "
                    "selected segment IDs."
                )

            if self.feature_artifact_path is None:
                raise ValueError(
                    "Usable feature results must include "
                    "an artifact path."
                )

        if self.status == "limited":
            if not self.limitations:
                raise ValueError(
                    "A limited feature result must "
                    "explain its limitations."
                )

        if self.status in {
            "retryable_failure",
            "terminal_failure",
        }:
            if self.error is None:
                raise ValueError(
                    "Failed feature results must contain "
                    "a structured error."
                )

        return self


class AcousticEvidence(BaseModel):
    """One validated group of acoustic measurements."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    evidence_id: str = Field(
        min_length=1,
        max_length=100,
    )

    evidence_type: AcousticEvidenceType

    segment_ids: list[str] = Field(
        min_length=1,
    )

    feature_names: list[str] = Field(
        min_length=1,
    )

    reliability: float = Field(
        ge=0.0,
        le=1.0,
    )

    noise_affected: bool = False

    limitations: list[str] = Field(
        default_factory=list,
    )

    @field_validator(
        "segment_ids",
        "feature_names",
    )
    @classmethod
    def normalize_unique_values(
        cls,
        value: list[str],
    ) -> list:
        """Normalize and deduplicate string lists."""

        normalized_values = [
            item.strip()
            for item in value
            if item.strip()
        ]

        if not normalized_values:
            raise ValueError(
                "At least one non-empty value is required."
            )

        return list(
            dict.fromkeys(
                normalized_values
            )
        )


class AcousticEvidenceValidationRequest(BaseModel):
    """Input for final acoustic-evidence validation."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    audio_duration_seconds: float = Field(
        gt=0.0,
    )

    usable_speech_seconds: float = Field(
        ge=0.0,
    )

    minimum_usable_speech_seconds: float = Field(
        default=10.0,
        gt=0.0,
    )

    target_usable_speech_seconds: float = Field(
        default=30.0,
        gt=0.0,
    )

    audio_quality_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    speaker_status: SpeakerStatus

    expected_single_speaker: bool = True

    selected_segments: list[
        AcousticSpeechSegment
    ] = Field(
        default_factory=list,
    )

    feature_result: AcousticFeatureResult

    expected_feature_schema_version: str = Field(
        min_length=1,
        max_length=100,
    )

    expected_feature_names: list[str] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_thresholds(
        self,
    ) -> "AcousticEvidenceValidationRequest":
        """Validate evidence thresholds and bounds."""

        if (
            self.minimum_usable_speech_seconds
            > self.target_usable_speech_seconds
        ):
            raise ValueError(
                "minimum_usable_speech_seconds cannot "
                "exceed target_usable_speech_seconds."
            )

        if (
            self.usable_speech_seconds
            > self.audio_duration_seconds + 0.10
        ):
            raise ValueError(
                "usable_speech_seconds cannot exceed "
                "audio_duration_seconds."
            )

        return self


class AcousticEvidenceValidationResult(BaseModel):
    """Final deterministic acoustic validation result."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: AcousticValidationStatus

    validated_segment_ids: list[str] = Field(
        default_factory=list,
    )

    feature_schema_version: str = Field(
        min_length=1,
        max_length=100,
    )

    validated_feature_count: int = Field(
        default=0,
        ge=0,
    )

    reliability_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    acoustic_evidence: list[
        AcousticEvidence
    ] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: AcousticAnalysisError | None = None

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "AcousticEvidenceValidationResult":
        """Validate final acoustic-validation state."""

        if self.status in {
            "success",
            "limited",
            "insufficient_evidence",
            "review_required",
        }:
            if self.error is not None:
                raise ValueError(
                    "Controlled acoustic-validation "
                    "outcomes cannot contain an error."
                )

        if self.status in {
            "success",
            "limited",
        }:
            if not self.validated_segment_ids:
                raise ValueError(
                    "Usable acoustic evidence requires "
                    "validated speech segments."
                )

            if self.validated_feature_count <= 0:
                raise ValueError(
                    "Usable acoustic evidence requires "
                    "validated features."
                )

            if not self.acoustic_evidence:
                raise ValueError(
                    "Usable validation results require "
                    "acoustic evidence records."
                )

        if self.status == "limited":
            if not self.limitations:
                raise ValueError(
                    "A limited validation result must "
                    "explain its limitations."
                )

        if self.status in {
            "insufficient_evidence",
            "review_required",
        }:
            if not self.limitations:
                raise ValueError(
                    "A controlled validation outcome must "
                    "explain its limitations."
                )

            if self.acoustic_evidence:
                raise ValueError(
                    "A non-usable validation result cannot "
                    "contain accepted acoustic evidence."
                )

        if self.status == "terminal_failure":
            if self.error is None:
                raise ValueError(
                    "Failed acoustic validation must "
                    "contain a structured error."
                )

            if self.acoustic_evidence:
                raise ValueError(
                    "Failed acoustic validation cannot "
                    "contain accepted acoustic evidence."
                )

        return self


class AcousticAnalysisResult(BaseModel):
    """Final result returned by Agent 4."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: AcousticAnalysisStatus

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    total_audio_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )

    usable_speech_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )

    speech_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    audio_quality_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    expected_single_speaker: bool = True

    speaker_status: SpeakerStatus = "uncertain"

    selected_segments: list[
        AcousticSpeechSegment
    ] = Field(
        default_factory=list,
    )

    selected_segment_ids: list[str] = Field(
        default_factory=list,
    )

    # Speech-only WAV supplied to Gemini Agent 5.
    selected_audio_path: Path | None = None

    feature_schema_version: str | None = Field(
        default=None,
        max_length=100,
    )

    feature_names: list[str] = Field(
        default_factory=list,
    )

    feature_values: list[float] = Field(
        default_factory=list,
    )

    feature_artifact_path: Path | None = None
    feature_metadata_path: Path | None = None

    acoustic_evidence: list[
        AcousticEvidence
    ] = Field(
        default_factory=list,
    )

    reliability_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: AcousticAnalysisError | None = None

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "AcousticAnalysisResult":
        """Validate final Agent 4 result consistency."""

        selected_ids_from_segments = [
            segment.segment_id
            for segment in self.selected_segments
            if segment.selected
        ]

        if (
            self.selected_segment_ids
            != selected_ids_from_segments
        ):
            raise ValueError(
                "selected_segment_ids must match the "
                "selected segment records in order."
            )

        if len(self.selected_segment_ids) != len(
            set(self.selected_segment_ids)
        ):
            raise ValueError(
                "Final selected segment IDs must be unique."
            )

        if len(self.feature_names) != len(
            self.feature_values
        ):
            raise ValueError(
                "Final acoustic feature-name and value "
                "counts must match."
            )

        if len(self.feature_names) != len(
            set(self.feature_names)
        ):
            raise ValueError(
                "Final acoustic feature names must be "
                "unique."
            )

        if (
            self.usable_speech_seconds
            > self.total_audio_seconds + 0.10
        ):
            raise ValueError(
                "usable_speech_seconds cannot exceed "
                "total_audio_seconds."
            )

        if self.status == "success":
            if self.error is not None:
                raise ValueError(
                    "A successful acoustic result cannot "
                    "contain an error."
                )

            if not self.selected_segment_ids:
                raise ValueError(
                    "A successful acoustic result must "
                    "contain selected speech segments."
                )

            if self.selected_audio_path is None:
                raise ValueError(
                    "A successful acoustic result must "
                    "contain selected_speech.wav."
                )

            if (
                self.selected_audio_path.suffix.lower()
                != ".wav"
            ):
                raise ValueError(
                    "selected_audio_path must reference "
                    "a WAV file."
                )

            if not self.feature_names:
                raise ValueError(
                    "A successful acoustic result must "
                    "contain acoustic features."
                )

            if self.feature_artifact_path is None:
                raise ValueError(
                    "A successful acoustic result must "
                    "contain a feature artifact path."
                )

            if not self.acoustic_evidence:
                raise ValueError(
                    "A successful acoustic result must "
                    "contain validated acoustic evidence."
                )

        if self.status == "limited":
            if self.error is not None:
                raise ValueError(
                    "A limited acoustic result cannot "
                    "contain an error."
                )

            if not self.limitations:
                raise ValueError(
                    "A limited acoustic result must "
                    "explain its limitations."
                )

            if not self.selected_segment_ids:
                raise ValueError(
                    "A limited acoustic result must "
                    "contain selected speech segments."
                )

            if self.selected_audio_path is None:
                raise ValueError(
                    "A limited acoustic result must "
                    "contain selected_speech.wav."
                )

            if not self.feature_names:
                raise ValueError(
                    "A limited acoustic result must still "
                    "contain usable acoustic features."
                )

            if self.feature_artifact_path is None:
                raise ValueError(
                    "A limited acoustic result must "
                    "contain a feature artifact path."
                )

            if not self.acoustic_evidence:
                raise ValueError(
                    "A limited acoustic result must "
                    "contain usable acoustic evidence."
                )

        if self.status in {
            "insufficient_evidence",
            "review_required",
        }:
            if self.error is not None:
                raise ValueError(
                    "Controlled Agent 4 outcomes cannot "
                    "contain an error."
                )

            if not self.limitations:
                raise ValueError(
                    "Controlled Agent 4 outcomes must "
                    "explain their limitations."
                )

            if self.acoustic_evidence:
                raise ValueError(
                    "A non-usable Agent 4 outcome cannot "
                    "contain accepted acoustic evidence."
                )

        if self.status in {
            "retryable_failure",
            "terminal_failure",
        }:
            if self.error is None:
                raise ValueError(
                    "A failed acoustic-analysis result "
                    "must contain a structured error."
                )

            if self.acoustic_evidence:
                raise ValueError(
                    "A failed acoustic-analysis result "
                    "cannot contain accepted evidence."
                )

            if self.selected_audio_path is not None:
                raise ValueError(
                    "A failed acoustic-analysis result "
                    "cannot expose selected audio."
                )

        return self