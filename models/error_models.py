import logging
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


logger = logging.getLogger(__name__)


class VideoProcessingErrorCode(str, Enum):
    """Controlled error codes for the Video Processing Agent."""

    # Request and URL errors
    INVALID_REQUEST = "INVALID_REQUEST"
    INVALID_URL = "INVALID_URL"
    UNSUPPORTED_URL_SCHEME = "UNSUPPORTED_URL_SCHEME"
    UNSUPPORTED_SOURCE = "UNSUPPORTED_SOURCE"
    UNSUPPORTED_HOST = "UNSUPPORTED_HOST"
    UNSUPPORTED_PORT = "UNSUPPORTED_PORT"
    UNSUPPORTED_MEDIA_TYPE = "UNSUPPORTED_MEDIA_TYPE"
    EMBEDDED_CREDENTIALS = "EMBEDDED_CREDENTIALS"

    # URL security errors
    HOST_RESOLUTION_FAILED = "HOST_RESOLUTION_FAILED"
    UNSAFE_DESTINATION = "UNSAFE_DESTINATION"
    UNSAFE_REDIRECT = "UNSAFE_REDIRECT"
    TOO_MANY_REDIRECTS = "TOO_MANY_REDIRECTS"

    # Media validation errors
    MEDIA_UNAVAILABLE = "MEDIA_UNAVAILABLE"
    PRIVATE_MEDIA = "PRIVATE_MEDIA"
    PLAYLIST_NOT_SUPPORTED = "PLAYLIST_NOT_SUPPORTED"
    LIVE_STREAM_NOT_SUPPORTED = "LIVE_STREAM_NOT_SUPPORTED"
    METADATA_EXTRACTION_FAILED = (
        "METADATA_EXTRACTION_FAILED"
    )
    MEDIA_DURATION_UNKNOWN = "MEDIA_DURATION_UNKNOWN"
    MEDIA_TOO_SHORT = "MEDIA_TOO_SHORT"
    MEDIA_TOO_LONG = "MEDIA_TOO_LONG"
    NO_AUDIO_STREAM = "NO_AUDIO_STREAM"

    # Download errors
    DOWNLOAD_TIMEOUT = "DOWNLOAD_TIMEOUT"
    DOWNLOAD_SIZE_EXCEEDED = "DOWNLOAD_SIZE_EXCEEDED"
    DOWNLOAD_FAILED = "DOWNLOAD_FAILED"
    DOWNLOADED_FILE_MISSING = "DOWNLOADED_FILE_MISSING"
    DOWNLOADED_FILE_EMPTY = "DOWNLOADED_FILE_EMPTY"

    # Audio conversion errors
    FFMPEG_NOT_FOUND = "FFMPEG_NOT_FOUND"
    CONVERSION_TIMEOUT = "CONVERSION_TIMEOUT"
    CONVERSION_FAILED = "CONVERSION_FAILED"

    # Audio validation errors
    FFPROBE_NOT_FOUND = "FFPROBE_NOT_FOUND"
    AUDIO_VALIDATION_FAILED = "AUDIO_VALIDATION_FAILED"
    INVALID_AUDIO_CODEC = "INVALID_AUDIO_CODEC"
    INVALID_SAMPLE_RATE = "INVALID_SAMPLE_RATE"
    INVALID_CHANNEL_COUNT = "INVALID_CHANNEL_COUNT"
    INVALID_AUDIO_DURATION = "INVALID_AUDIO_DURATION"
    CORRUPTED_AUDIO_OUTPUT = "CORRUPTED_AUDIO_OUTPUT"

    # File-management errors
    TEMPORARY_DIRECTORY_FAILED = "TEMPORARY_DIRECTORY_FAILED"
    INVALID_TEMPORARY_PATH = "INVALID_TEMPORARY_PATH"
    FILE_CLEANUP_FAILED = "FILE_CLEANUP_FAILED"

    # Agent-level errors
    RETRY_LIMIT_REACHED = "RETRY_LIMIT_REACHED"
    UNEXPECTED_ERROR = "UNEXPECTED_ERROR"


class VideoProcessingError(BaseModel):
    """Structured error returned by Agent 1 and its tools."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
    )

    component: str = Field(
        min_length=1,
        max_length=100,
    )
    error_code: VideoProcessingErrorCode

    message: str = Field(
        min_length=1,
        max_length=1000,
    )
    user_message: str = Field(
        min_length=1,
        max_length=500,
    )

    retryable: bool = False

    details: dict[str, Any] = Field(
        default_factory=dict,
    )


class VideoProcessingException(Exception):
    """Controlled exception containing a structured Agent 1 error."""

    def __init__(
        self,
        error: VideoProcessingError,
    ) -> None:
        self.error = error

        super().__init__(error.message)


def create_video_processing_error(
    *,
    component: str,
    error_code: VideoProcessingErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> VideoProcessingError:
    """Create and log a validated video-processing error."""

    error = VideoProcessingError(
        component=component,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details or {},
    )

    logger.error(
        "%s failed with %s: %s",
        error.component,
        error.error_code,
        error.message,
    )

    return error


class TranscriptionErrorCode(str, Enum):
    """Controlled error codes for the Speech-to-Text Agent."""

    # Request and audio input errors
    INVALID_REQUEST = "INVALID_REQUEST"
    AUDIO_FILE_NOT_FOUND = "AUDIO_FILE_NOT_FOUND"
    AUDIO_FILE_EMPTY = "AUDIO_FILE_EMPTY"
    INVALID_AUDIO_PATH = "INVALID_AUDIO_PATH"
    INVALID_AUDIO_FORMAT = "INVALID_AUDIO_FORMAT"
    INVALID_AUDIO_DURATION = "INVALID_AUDIO_DURATION"

    # Gemini configuration and authentication errors
    GEMINI_API_KEY_MISSING = "GEMINI_API_KEY_MISSING"
    AUTHENTICATION_FAILED = "AUTHENTICATION_FAILED"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    TRANSCRIPTION_MODEL_UNAVAILABLE = (
        "TRANSCRIPTION_MODEL_UNAVAILABLE"
    )

    # Audio upload and remote-file errors
    AUDIO_UPLOAD_FAILED = "AUDIO_UPLOAD_FAILED"
    REMOTE_FILE_INVALID = "REMOTE_FILE_INVALID"
    REMOTE_FILE_CLEANUP_FAILED = (
        "REMOTE_FILE_CLEANUP_FAILED"
    )

    # Transcription API errors
    TRANSCRIPTION_TIMEOUT = "TRANSCRIPTION_TIMEOUT"
    TRANSCRIPTION_RATE_LIMITED = (
        "TRANSCRIPTION_RATE_LIMITED"
    )
    TRANSCRIPTION_API_FAILED = (
        "TRANSCRIPTION_API_FAILED"
    )
    INVALID_TRANSCRIPTION_RESPONSE = (
        "INVALID_TRANSCRIPTION_RESPONSE"
    )
    TRANSCRIPTION_PARSING_FAILED = (
        "TRANSCRIPTION_PARSING_FAILED"
    )

    # Transcript quality errors
    EMPTY_TRANSCRIPT = "EMPTY_TRANSCRIPT"
    INVALID_TIMESTAMPS = "INVALID_TIMESTAMPS"
    OVERLAPPING_TIMESTAMPS = (
        "OVERLAPPING_TIMESTAMPS"
    )
    INSUFFICIENT_SPEECH = "INSUFFICIENT_SPEECH"
    EXCESSIVE_REPETITION = "EXCESSIVE_REPETITION"
    LOW_QUALITY_TRANSCRIPT = "LOW_QUALITY_TRANSCRIPT"
    NON_ENGLISH_SPEECH = "NON_ENGLISH_SPEECH"

    # Agent-level errors
    RETRY_LIMIT_REACHED = "RETRY_LIMIT_REACHED"
    UNEXPECTED_TRANSCRIPTION_ERROR = (
        "UNEXPECTED_TRANSCRIPTION_ERROR"
    )


class TranscriptionError(BaseModel):
    """Structured error returned by Agent 2 and its tools."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
    )

    component: str = Field(
        min_length=1,
        max_length=100,
    )
    error_code: TranscriptionErrorCode

    message: str = Field(
        min_length=1,
        max_length=1000,
    )
    user_message: str = Field(
        min_length=1,
        max_length=500,
    )

    retryable: bool = False

    details: dict[str, Any] = Field(
        default_factory=dict,
    )


class TranscriptionException(Exception):
    """Controlled exception containing an Agent 2 error."""

    def __init__(
        self,
        error: TranscriptionError,
    ) -> None:
        self.error = error

        super().__init__(error.message)


def create_transcription_error(
    *,
    component: str,
    error_code: TranscriptionErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> TranscriptionError:
    """Create and log a validated transcription error."""

    error = TranscriptionError(
        component=component,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details or {},
    )

    logger.error(
        "%s failed with %s: %s",
        error.component,
        error.error_code,
        error.message,
    )

    return error


class LinguisticAnalysisErrorCode(str, Enum):
    """Controlled error codes for the Linguistic Analysis Agent."""

    # Request and transcript-input errors
    INVALID_REQUEST = "INVALID_REQUEST"
    TRANSCRIPT_MISSING = "TRANSCRIPT_MISSING"
    TRANSCRIPT_EMPTY = "TRANSCRIPT_EMPTY"
    TRANSCRIPT_UNUSABLE = "TRANSCRIPT_UNUSABLE"
    TRANSCRIPT_SEGMENTS_MISSING = (
        "TRANSCRIPT_SEGMENTS_MISSING"
    )
    ENGLISH_SEGMENTS_MISSING = (
        "ENGLISH_SEGMENTS_MISSING"
    )
    SEGMENT_NOT_FOUND = "SEGMENT_NOT_FOUND"
    INVALID_SEGMENT_REFERENCE = (
        "INVALID_SEGMENT_REFERENCE"
    )
    INVALID_TRANSCRIPT_TIMESTAMPS = (
        "INVALID_TRANSCRIPT_TIMESTAMPS"
    )

    # spaCy errors
    SPACY_MODEL_NOT_FOUND = "SPACY_MODEL_NOT_FOUND"
    SPACY_MODEL_LOAD_FAILED = "SPACY_MODEL_LOAD_FAILED"
    SPACY_PROCESSING_FAILED = "SPACY_PROCESSING_FAILED"
    CANDIDATE_TEXT_NOT_FOUND = (
        "CANDIDATE_TEXT_NOT_FOUND"
    )
    CANDIDATE_STRUCTURE_NOT_CONFIRMED = (
        "CANDIDATE_STRUCTURE_NOT_CONFIRMED"
    )
    TIMESTAMP_MAPPING_FAILED = (
        "TIMESTAMP_MAPPING_FAILED"
    )

    # Gemini configuration and API errors
    GEMINI_API_KEY_MISSING = "GEMINI_API_KEY_MISSING"
    AUTHENTICATION_FAILED = "AUTHENTICATION_FAILED"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    LINGUISTIC_MODEL_UNAVAILABLE = (
        "LINGUISTIC_MODEL_UNAVAILABLE"
    )
    LINGUISTIC_ANALYSIS_TIMEOUT = (
        "LINGUISTIC_ANALYSIS_TIMEOUT"
    )
    LINGUISTIC_ANALYSIS_RATE_LIMITED = (
        "LINGUISTIC_ANALYSIS_RATE_LIMITED"
    )
    LINGUISTIC_API_FAILED = "LINGUISTIC_API_FAILED"
    INVALID_LINGUISTIC_RESPONSE = (
        "INVALID_LINGUISTIC_RESPONSE"
    )
    LINGUISTIC_RESPONSE_PARSING_FAILED = (
        "LINGUISTIC_RESPONSE_PARSING_FAILED"
    )

    # Restricted-source verification errors
    RESEARCH_REQUEST_INVALID = (
        "RESEARCH_REQUEST_INVALID"
    )
    SOURCE_DOMAIN_NOT_ALLOWED = (
        "SOURCE_DOMAIN_NOT_ALLOWED"
    )
    SOURCE_RETRIEVAL_TIMEOUT = (
        "SOURCE_RETRIEVAL_TIMEOUT"
    )
    SOURCE_RETRIEVAL_FAILED = (
        "SOURCE_RETRIEVAL_FAILED"
    )
    SOURCE_CONTENT_INVALID = (
        "SOURCE_CONTENT_INVALID"
    )
    SOURCE_CLAIM_UNSUPPORTED = (
        "SOURCE_CLAIM_UNSUPPORTED"
    )
    INSUFFICIENT_AUTHORITATIVE_SOURCES = (
        "INSUFFICIENT_AUTHORITATIVE_SOURCES"
    )

    # Evidence validation and scoring errors
    INVALID_EVIDENCE_TYPE = "INVALID_EVIDENCE_TYPE"
    INVALID_RELIABILITY_SCORE = (
        "INVALID_RELIABILITY_SCORE"
    )
    INVALID_AMBIGUITY_LEVEL = (
        "INVALID_AMBIGUITY_LEVEL"
    )
    UNSUPPORTED_REGIONAL_CLAIM = (
        "UNSUPPORTED_REGIONAL_CLAIM"
    )
    DUPLICATE_EVIDENCE = "DUPLICATE_EVIDENCE"
    GENERIC_EXPRESSION = "GENERIC_EXPRESSION"
    WEAK_EVIDENCE = "WEAK_EVIDENCE"
    NO_USEFUL_INDICATORS = "NO_USEFUL_INDICATORS"

    # Agent-level errors
    RETRY_LIMIT_REACHED = "RETRY_LIMIT_REACHED"
    UNEXPECTED_LINGUISTIC_ERROR = (
        "UNEXPECTED_LINGUISTIC_ERROR"
    )


class LinguisticAnalysisError(BaseModel):
    """Structured error returned by Agent 3 and its tools."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
    )

    component: str = Field(
        min_length=1,
        max_length=100,
    )
    error_code: LinguisticAnalysisErrorCode

    message: str = Field(
        min_length=1,
        max_length=1000,
    )
    user_message: str = Field(
        min_length=1,
        max_length=500,
    )

    retryable: bool = False

    details: dict[str, Any] = Field(
        default_factory=dict,
    )


class LinguisticAnalysisException(Exception):
    """Controlled exception containing an Agent 3 error."""

    def __init__(
        self,
        error: LinguisticAnalysisError,
    ) -> None:
        self.error = error

        super().__init__(error.message)


def create_linguistic_analysis_error(
    *,
    component: str,
    error_code: LinguisticAnalysisErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> LinguisticAnalysisError:
    """Create and log a validated linguistic-analysis error."""

    error = LinguisticAnalysisError(
        component=component,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details or {},
    )

    logger.error(
        "%s failed with %s: %s",
        error.component,
        error.error_code,
        error.message,
    )

    return error

class AcousticAnalysisErrorCode(str, Enum):
    """Controlled error codes for Agent 4 and its tools."""

    # Request and audio-input errors
    INVALID_REQUEST = "INVALID_REQUEST"
    AUDIO_FILE_NOT_FOUND = "AUDIO_FILE_NOT_FOUND"
    AUDIO_FILE_EMPTY = "AUDIO_FILE_EMPTY"
    INVALID_AUDIO_PATH = "INVALID_AUDIO_PATH"
    AUDIO_DECODE_FAILED = "AUDIO_DECODE_FAILED"
    AUDIO_FORMAT_INVALID = "AUDIO_FORMAT_INVALID"
    INVALID_AUDIO_DURATION = "INVALID_AUDIO_DURATION"
    INVALID_SAMPLE_RATE = "INVALID_SAMPLE_RATE"
    INVALID_CHANNEL_COUNT = "INVALID_CHANNEL_COUNT"
    NON_FINITE_AUDIO_SAMPLES = (
        "NON_FINITE_AUDIO_SAMPLES"
    )

    # Audio-quality errors
    AUDIO_QUALITY_INSUFFICIENT = (
        "AUDIO_QUALITY_INSUFFICIENT"
    )
    AUDIO_EFFECTIVELY_SILENT = (
        "AUDIO_EFFECTIVELY_SILENT"
    )
    EXCESSIVE_CLIPPING = "EXCESSIVE_CLIPPING"
    EXCESSIVE_DC_OFFSET = "EXCESSIVE_DC_OFFSET"
    SIGNAL_LEVEL_TOO_LOW = "SIGNAL_LEVEL_TOO_LOW"

    # Voice-activity-detection errors
    VAD_MODEL_NOT_FOUND = "VAD_MODEL_NOT_FOUND"
    VAD_MODEL_LOAD_FAILED = (
        "VAD_MODEL_LOAD_FAILED"
    )
    VAD_PROCESSING_FAILED = (
        "VAD_PROCESSING_FAILED"
    )
    INVALID_SPEECH_TIMESTAMPS = (
        "INVALID_SPEECH_TIMESTAMPS"
    )
    INSUFFICIENT_SPEECH = "INSUFFICIENT_SPEECH"
    NO_SPEECH_DETECTED = "NO_SPEECH_DETECTED"

    # Speaker-readiness errors
    MULTIPLE_SPEAKERS_UNSUPPORTED = (
        "MULTIPLE_SPEAKERS_UNSUPPORTED"
    )
    SPEAKER_STATUS_UNCERTAIN = (
        "SPEAKER_STATUS_UNCERTAIN"
    )
    SPEAKER_REVIEW_REQUIRED = (
        "SPEAKER_REVIEW_REQUIRED"
    )

    # Acoustic-feature extraction errors
    AUDIO_SEGMENT_EXTRACTION_FAILED = (
        "AUDIO_SEGMENT_EXTRACTION_FAILED"
    )
    FEATURE_EXTRACTION_FAILED = (
        "FEATURE_EXTRACTION_FAILED"
    )
    MFCC_EXTRACTION_FAILED = (
        "MFCC_EXTRACTION_FAILED"
    )
    PITCH_EXTRACTION_FAILED = (
        "PITCH_EXTRACTION_FAILED"
    )
    ENERGY_EXTRACTION_FAILED = (
        "ENERGY_EXTRACTION_FAILED"
    )
    TIMING_EXTRACTION_FAILED = (
        "TIMING_EXTRACTION_FAILED"
    )
    SPECTRAL_EXTRACTION_FAILED = (
        "SPECTRAL_EXTRACTION_FAILED"
    )
    FEATURE_ARTIFACT_WRITE_FAILED = (
        "FEATURE_ARTIFACT_WRITE_FAILED"
    )
    FEATURE_ARTIFACT_MISSING = (
        "FEATURE_ARTIFACT_MISSING"
    )

    # Acoustic-evidence validation errors
    FEATURE_SCHEMA_MISMATCH = (
        "FEATURE_SCHEMA_MISMATCH"
    )
    FEATURE_COUNT_MISMATCH = (
        "FEATURE_COUNT_MISMATCH"
    )
    FEATURE_ORDER_MISMATCH = (
        "FEATURE_ORDER_MISMATCH"
    )
    INVALID_FEATURE_VALUE = (
        "INVALID_FEATURE_VALUE"
    )
    NON_FINITE_FEATURE_VALUE = (
        "NON_FINITE_FEATURE_VALUE"
    )
    DUPLICATE_FEATURE_NAME = (
        "DUPLICATE_FEATURE_NAME"
    )
    INVALID_SEGMENT_REFERENCE = (
        "INVALID_SEGMENT_REFERENCE"
    )
    SEGMENT_OUTSIDE_AUDIO = (
        "SEGMENT_OUTSIDE_AUDIO"
    )
    OVERLAPPING_SEGMENTS = (
        "OVERLAPPING_SEGMENTS"
    )
    FEATURE_VALIDATION_FAILED = (
        "FEATURE_VALIDATION_FAILED"
    )
    INVALID_RELIABILITY_SCORE = (
        "INVALID_RELIABILITY_SCORE"
    )
    INSUFFICIENT_ACOUSTIC_EVIDENCE = (
        "INSUFFICIENT_ACOUSTIC_EVIDENCE"
    )

    # Dependency and environment errors
    DEPENDENCY_NOT_AVAILABLE = (
        "DEPENDENCY_NOT_AVAILABLE"
    )
    LIBROSA_NOT_AVAILABLE = (
        "LIBROSA_NOT_AVAILABLE"
    )
    SOUNDFILE_NOT_AVAILABLE = (
        "SOUNDFILE_NOT_AVAILABLE"
    )
    SILERO_VAD_NOT_AVAILABLE = (
        "SILERO_VAD_NOT_AVAILABLE"
    )

    # Agent-level errors
    RETRY_LIMIT_REACHED = "RETRY_LIMIT_REACHED"
    UNEXPECTED_ACOUSTIC_ERROR = (
        "UNEXPECTED_ACOUSTIC_ERROR"
    )


class AcousticAnalysisError(BaseModel):
    """Structured error returned by Agent 4 and its tools."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
    )

    component: str = Field(
        min_length=1,
        max_length=100,
    )

    error_code: AcousticAnalysisErrorCode

    message: str = Field(
        min_length=1,
        max_length=2000,
    )

    user_message: str = Field(
        min_length=1,
        max_length=500,
    )

    retryable: bool = False

    details: dict[str, Any] = Field(
        default_factory=dict,
    )


class AcousticAnalysisException(Exception):
    """Controlled exception containing an Agent 4 error."""

    def __init__(
        self,
        error: AcousticAnalysisError,
    ) -> None:
        self.error = error

        super().__init__(
            error.message
        )


def create_acoustic_analysis_error(
    *,
    component: str,
    error_code: AcousticAnalysisErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> AcousticAnalysisError:
    """Create and log a validated acoustic-analysis error."""

    error = AcousticAnalysisError(
        component=component,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details or {},
    )

    logger.error(
        "%s failed with %s: %s",
        error.component,
        error.error_code,
        error.message,
    )

    return error

class AccentClassificationErrorCode(str, Enum):
    """Controlled error codes for Agent 5 and its tools."""

    # Request and joined-state errors
    INVALID_REQUEST = "INVALID_REQUEST"
    JOIN_NOT_COMPLETE = "JOIN_NOT_COMPLETE"
    JOINED_EVIDENCE_NOT_READY = (
        "JOINED_EVIDENCE_NOT_READY"
    )
    INVALID_ACOUSTIC_STATUS = (
        "INVALID_ACOUSTIC_STATUS"
    )
    INVALID_LINGUISTIC_STATUS = (
        "INVALID_LINGUISTIC_STATUS"
    )
    INVALID_EVIDENCE_INVENTORY = (
        "INVALID_EVIDENCE_INVENTORY"
    )
    DUPLICATE_EVIDENCE_ID = (
        "DUPLICATE_EVIDENCE_ID"
    )

    # Selected-audio errors
    SELECTED_AUDIO_PATH_MISSING = (
        "SELECTED_AUDIO_PATH_MISSING"
    )
    SELECTED_AUDIO_NOT_FOUND = (
        "SELECTED_AUDIO_NOT_FOUND"
    )
    SELECTED_AUDIO_PATH_INVALID = (
        "SELECTED_AUDIO_PATH_INVALID"
    )
    SELECTED_AUDIO_EMPTY = (
        "SELECTED_AUDIO_EMPTY"
    )
    SELECTED_AUDIO_FORMAT_INVALID = (
        "SELECTED_AUDIO_FORMAT_INVALID"
    )
    SELECTED_AUDIO_DECODE_FAILED = (
        "SELECTED_AUDIO_DECODE_FAILED"
    )
    SELECTED_AUDIO_DURATION_INVALID = (
        "SELECTED_AUDIO_DURATION_INVALID"
    )
    SELECTED_AUDIO_SAMPLE_RATE_INVALID = (
        "SELECTED_AUDIO_SAMPLE_RATE_INVALID"
    )
    SELECTED_AUDIO_CHANNEL_COUNT_INVALID = (
        "SELECTED_AUDIO_CHANNEL_COUNT_INVALID"
    )
    SELECTED_AUDIO_NON_FINITE = (
        "SELECTED_AUDIO_NON_FINITE"
    )

    # Evidence-sufficiency outcomes
    INSUFFICIENT_USABLE_SPEECH = (
        "INSUFFICIENT_USABLE_SPEECH"
    )
    AUDIO_QUALITY_INSUFFICIENT = (
        "AUDIO_QUALITY_INSUFFICIENT"
    )
    ACOUSTIC_RELIABILITY_INSUFFICIENT = (
        "ACOUSTIC_RELIABILITY_INSUFFICIENT"
    )
    SINGLE_SPEAKER_NOT_CONFIRMED = (
        "SINGLE_SPEAKER_NOT_CONFIRMED"
    )
    INSUFFICIENT_ACCENT_EVIDENCE = (
        "INSUFFICIENT_ACCENT_EVIDENCE"
    )

    # Gemini configuration and authentication errors
    GEMINI_API_KEY_MISSING = (
        "GEMINI_API_KEY_MISSING"
    )
    AUTHENTICATION_FAILED = (
        "AUTHENTICATION_FAILED"
    )
    PERMISSION_DENIED = "PERMISSION_DENIED"
    ACCENT_MODEL_UNAVAILABLE = (
        "ACCENT_MODEL_UNAVAILABLE"
    )

    # Gemini file and API errors
    AUDIO_UPLOAD_FAILED = (
        "AUDIO_UPLOAD_FAILED"
    )
    REMOTE_FILE_INVALID = (
        "REMOTE_FILE_INVALID"
    )
    REMOTE_FILE_CLEANUP_FAILED = (
        "REMOTE_FILE_CLEANUP_FAILED"
    )
    ACCENT_ESTIMATION_TIMEOUT = (
        "ACCENT_ESTIMATION_TIMEOUT"
    )
    ACCENT_ESTIMATION_RATE_LIMITED = (
        "ACCENT_ESTIMATION_RATE_LIMITED"
    )
    ACCENT_ESTIMATION_API_FAILED = (
        "ACCENT_ESTIMATION_API_FAILED"
    )
    ACCENT_ESTIMATION_EMPTY_RESPONSE = (
        "ACCENT_ESTIMATION_EMPTY_RESPONSE"
    )
    ACCENT_ESTIMATION_PARSING_FAILED = (
        "ACCENT_ESTIMATION_PARSING_FAILED"
    )
    INVALID_GEMINI_ACCENT_OUTPUT = (
        "INVALID_GEMINI_ACCENT_OUTPUT"
    )

    # Hypothesis and evidence-validation errors
    UNSUPPORTED_ACCENT_LABEL = (
        "UNSUPPORTED_ACCENT_LABEL"
    )
    DUPLICATE_ACCENT_HYPOTHESIS = (
        "DUPLICATE_ACCENT_HYPOTHESIS"
    )
    INVALID_SUPPORT_SCORE = (
        "INVALID_SUPPORT_SCORE"
    )
    INVALID_EVIDENCE_AGREEMENT = (
        "INVALID_EVIDENCE_AGREEMENT"
    )
    INVALID_SUPPORTING_EVIDENCE_ID = (
        "INVALID_SUPPORTING_EVIDENCE_ID"
    )
    INVALID_CONFLICTING_EVIDENCE_ID = (
        "INVALID_CONFLICTING_EVIDENCE_ID"
    )
    OVERLAPPING_EVIDENCE_REFERENCE = (
        "OVERLAPPING_EVIDENCE_REFERENCE"
    )
    UNCITED_EXPLANATION = (
        "UNCITED_EXPLANATION"
    )
    UNSUPPORTED_EXPLANATION_CLAIM = (
        "UNSUPPORTED_EXPLANATION_CLAIM"
    )
    DEMOGRAPHIC_INFERENCE_DETECTED = (
        "DEMOGRAPHIC_INFERENCE_DETECTED"
    )
    EVIDENCE_VALIDATION_FAILED = (
        "EVIDENCE_VALIDATION_FAILED"
    )

    # Deterministic decision errors
    HYPOTHESES_MISSING = (
        "HYPOTHESES_MISSING"
    )
    HYPOTHESIS_RANKING_FAILED = (
        "HYPOTHESIS_RANKING_FAILED"
    )
    INVALID_TOP_TWO_MARGIN = (
        "INVALID_TOP_TWO_MARGIN"
    )
    INVALID_CONFIDENCE_BAND = (
        "INVALID_CONFIDENCE_BAND"
    )
    ACCENT_DECISION_FAILED = (
        "ACCENT_DECISION_FAILED"
    )

    # Agent-level errors
    RETRY_LIMIT_REACHED = (
        "RETRY_LIMIT_REACHED"
    )
    UNEXPECTED_ACCENT_CLASSIFICATION_ERROR = (
        "UNEXPECTED_ACCENT_CLASSIFICATION_ERROR"
    )


class AccentClassificationError(BaseModel):
    """Structured error returned by Agent 5 and its tools."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
    )

    component: str = Field(
        min_length=1,
        max_length=100,
    )

    error_code: AccentClassificationErrorCode

    message: str = Field(
        min_length=1,
        max_length=2000,
    )

    user_message: str = Field(
        min_length=1,
        max_length=500,
    )

    retryable: bool = False

    details: dict[str, Any] = Field(
        default_factory=dict,
    )


class AccentClassificationException(Exception):
    """Controlled exception containing an Agent 5 error."""

    def __init__(
        self,
        error: AccentClassificationError,
    ) -> None:
        self.error = error

        super().__init__(
            error.message
        )


def create_accent_classification_error(
    *,
    component: str,
    error_code: AccentClassificationErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> AccentClassificationError:
    """Create and log a validated Agent 5 error."""

    error = AccentClassificationError(
        component=component,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details or {},
    )

    logger.error(
        "%s failed with %s: %s",
        error.component,
        error.error_code,
        error.message,
    )

    return error

