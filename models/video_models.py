from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from models.error_models import VideoProcessingError


class MediaSourceType(str, Enum):
    """Media sources supported by Agent 1."""

    YOUTUBE = "youtube"
    LOOM = "loom"
    DIRECT_MP4 = "direct_mp4"


class ToolStatus(str, Enum):
    """Common status returned by Agent 1 tools."""

    SUCCESS = "success"
    RETRYABLE_FAILURE = "retryable_failure"
    TERMINAL_FAILURE = "terminal_failure"


class VideoProcessingRequest(BaseModel):
    """Validated request received by the Video Processing Agent."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    request_id: str = Field(
        min_length=1,
        max_length=100,
    )
    video_url: AnyHttpUrl

    @field_validator("request_id")
    @classmethod
    def validate_request_id(
        cls,
        value: str,
    ) -> str:
        """Allow only safe request identifiers."""

        allowed_characters = set(
            "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789-_"
        )

        if any(
            character not in allowed_characters
            for character in value
        ):
            raise ValueError(
                "request_id may contain only letters, "
                "numbers, hyphens, and underscores."
            )

        return value


class URLValidationRequest(BaseModel):
    """Input for the URL Validation Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    video_url: AnyHttpUrl


class URLValidationResult(BaseModel):
    """Validated URL information returned by the URL tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
    )

    status: ToolStatus
    normalized_url: str | None = None
    source_type: MediaSourceType | None = None
    hostname: str | None = None
    resolved_ip_addresses: list[str] = Field(
        default_factory=list,
    )
    redirect_chain: list[str] = Field(
        default_factory=list,
    )
    error: VideoProcessingError | None = None

    @model_validator(mode="after")
    def validate_result(
        self,
    ) -> "URLValidationResult":
        """Validate success and failure result consistency."""

        if self.status == ToolStatus.SUCCESS:
            required_values = {
                "normalized_url": self.normalized_url,
                "source_type": self.source_type,
                "hostname": self.hostname,
            }

            missing_fields = [
                field_name
                for field_name, field_value
                in required_values.items()
                if field_value is None
            ]

            if missing_fields:
                raise ValueError(
                    "Successful URL validation is missing: "
                    f"{missing_fields}."
                )

            if self.error is not None:
                raise ValueError(
                    "A successful URL validation result "
                    "cannot contain an error."
                )

        elif self.error is None:
            raise ValueError(
                "A failed URL validation result must "
                "contain an error."
            )

        return self


class MediaMetadataRequest(BaseModel):
    """Input for the Media Metadata Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        use_enum_values=True,
    )

    media_url: str = Field(
        min_length=1,
    )
    source_type: MediaSourceType

    @field_validator("media_url")
    @classmethod
    def validate_media_url(
        cls,
        value: str,
    ) -> str:
        """Require an HTTP or HTTPS media URL."""

        if not value.lower().startswith(
            ("http://", "https://")
        ):
            raise ValueError(
                "media_url must use HTTP or HTTPS."
            )

        return value


class MediaMetadataResult(BaseModel):
    """Media metadata returned before downloading."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
    )

    status: ToolStatus
    source_type: MediaSourceType | None = None
    source_id: str | None = None
    title: str | None = None
    duration_seconds: float | None = Field(
        default=None,
        ge=0,
    )
    webpage_url: str | None = None

    has_audio: bool = False
    is_playlist: bool = False
    is_live: bool = False

    audio_format_id: str | None = None
    audio_extension: str | None = None
    estimated_size_bytes: int | None = Field(
        default=None,
        ge=0,
    )

    error: VideoProcessingError | None = None

    @model_validator(mode="after")
    def validate_result(
        self,
    ) -> "MediaMetadataResult":
        """Validate metadata result consistency."""

        if self.status == ToolStatus.SUCCESS:
            if self.source_type is None:
                raise ValueError(
                    "Successful metadata extraction must "
                    "include source_type."
                )

            if self.duration_seconds is None:
                raise ValueError(
                    "Successful metadata extraction must "
                    "include duration_seconds."
                )

            if not self.has_audio:
                raise ValueError(
                    "Successful metadata extraction must "
                    "confirm an audio stream."
                )

            if self.error is not None:
                raise ValueError(
                    "Successful metadata extraction cannot "
                    "contain an error."
                )

        elif self.error is None:
            raise ValueError(
                "Failed metadata extraction must contain "
                "an error."
            )

        return self


class MediaDownloadRequest(BaseModel):
    """Input for the Media Download Tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        use_enum_values=True,
    )

    request_id: str = Field(
        min_length=1,
        max_length=100,
    )
    media_url: str = Field(
        min_length=1,
    )
    source_type: MediaSourceType
    output_directory: Path
    maximum_size_bytes: int = Field(
        gt=0,
    )
    timeout_seconds: int = Field(
        ge=1,
    )


class MediaDownloadResult(BaseModel):
    """Downloaded media information."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        use_enum_values=True,
    )

    status: ToolStatus
    downloaded_file_path: Path | None = None
    file_size_bytes: int | None = Field(
        default=None,
        ge=0,
    )
    media_extension: str | None = None
    error: VideoProcessingError | None = None

    @model_validator(mode="after")
    def validate_result(
        self,
    ) -> "MediaDownloadResult":
        """Validate download result consistency."""

        if self.status == ToolStatus.SUCCESS:
            if self.downloaded_file_path is None:
                raise ValueError(
                    "Successful download must include "
                    "downloaded_file_path."
                )

            if (
                self.file_size_bytes is None
                or self.file_size_bytes <= 0
            ):
                raise ValueError(
                    "Successful download must include a "
                    "positive file_size_bytes value."
                )

            if self.error is not None:
                raise ValueError(
                    "Successful download cannot contain "
                    "an error."
                )

        elif self.error is None:
            raise ValueError(
                "Failed download must contain an error."
            )

        return self


class AudioConversionRequest(BaseModel):
    """Input for the Audio Conversion Tool."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    input_file_path: Path
    output_file_path: Path
    sample_rate_hz: int = Field(
        default=16000,
        gt=0,
    )
    channels: int = Field(
        default=1,
        ge=1,
    )
    codec: Literal["pcm_s16le"] = "pcm_s16le"
    timeout_seconds: int = Field(
        ge=1,
    )

    @model_validator(mode="after")
    def validate_audio_format(
        self,
    ) -> "AudioConversionRequest":
        """Enforce the standardized Agent 1 audio format."""

        if self.sample_rate_hz != 16000:
            raise ValueError(
                "Audio must be converted to 16000 Hz."
            )

        if self.channels != 1:
            raise ValueError(
                "Audio must be converted to mono."
            )

        if (
            self.output_file_path.suffix.lower()
            != ".wav"
        ):
            raise ValueError(
                "The converted audio output must use "
                "the .wav extension."
            )

        if (
            self.input_file_path.resolve()
            == self.output_file_path.resolve()
        ):
            raise ValueError(
                "Input and output file paths must differ."
            )

        return self


class AudioConversionResult(BaseModel):
    """Result returned by the Audio Conversion Tool."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        use_enum_values=True,
    )

    status: ToolStatus
    audio_file_path: Path | None = None
    file_size_bytes: int | None = Field(
        default=None,
        ge=0,
    )
    error: VideoProcessingError | None = None

    @model_validator(mode="after")
    def validate_result(
        self,
    ) -> "AudioConversionResult":
        """Validate conversion result consistency."""

        if self.status == ToolStatus.SUCCESS:
            if self.audio_file_path is None:
                raise ValueError(
                    "Successful conversion must include "
                    "audio_file_path."
                )

            if (
                self.file_size_bytes is None
                or self.file_size_bytes <= 0
            ):
                raise ValueError(
                    "Successful conversion must include "
                    "a positive file_size_bytes value."
                )

            if self.error is not None:
                raise ValueError(
                    "Successful conversion cannot contain "
                    "an error."
                )

        elif self.error is None:
            raise ValueError(
                "Failed conversion must contain an error."
            )

        return self


class AudioValidationRequest(BaseModel):
    """Input for the Audio Output Validation Tool."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    audio_file_path: Path
    expected_codec: Literal["pcm_s16le"] = "pcm_s16le"
    expected_sample_rate_hz: int = Field(
        default=16000,
        gt=0,
    )
    expected_channels: int = Field(
        default=1,
        ge=1,
    )
    minimum_duration_seconds: float = Field(
        ge=0,
    )
    maximum_duration_seconds: float = Field(
        gt=0,
    )
    timeout_seconds: int = Field(
        ge=1,
    )

    @model_validator(mode="after")
    def validate_duration_range(
        self,
    ) -> "AudioValidationRequest":
        """Validate the allowed audio-duration range."""

        if (
            self.minimum_duration_seconds
            >= self.maximum_duration_seconds
        ):
            raise ValueError(
                "minimum_duration_seconds must be lower "
                "than maximum_duration_seconds."
            )

        return self


class AudioValidationResult(BaseModel):
    """Technical metadata for the normalized audio output."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        use_enum_values=True,
    )

    status: ToolStatus
    audio_file_path: Path | None = None
    codec: str | None = None
    sample_rate_hz: int | None = Field(
        default=None,
        gt=0,
    )
    channels: int | None = Field(
        default=None,
        gt=0,
    )
    duration_seconds: float | None = Field(
        default=None,
        ge=0,
    )
    file_size_bytes: int | None = Field(
        default=None,
        ge=0,
    )
    audio_stream_count: int | None = Field(
        default=None,
        ge=0,
    )
    error: VideoProcessingError | None = None

    @model_validator(mode="after")
    def validate_result(
        self,
    ) -> "AudioValidationResult":
        """Validate audio-validation result consistency."""

        if self.status == ToolStatus.SUCCESS:
            required_values = {
                "audio_file_path": self.audio_file_path,
                "codec": self.codec,
                "sample_rate_hz": self.sample_rate_hz,
                "channels": self.channels,
                "duration_seconds": self.duration_seconds,
                "file_size_bytes": self.file_size_bytes,
                "audio_stream_count": self.audio_stream_count,
            }

            missing_fields = [
                field_name
                for field_name, field_value
                in required_values.items()
                if field_value is None
            ]

            if missing_fields:
                raise ValueError(
                    "Successful audio validation is missing: "
                    f"{missing_fields}."
                )

            if self.audio_stream_count != 1:
                raise ValueError(
                    "Normalized audio must contain exactly "
                    "one audio stream."
                )

            if self.error is not None:
                raise ValueError(
                    "Successful audio validation cannot "
                    "contain an error."
                )

        elif self.error is None:
            raise ValueError(
                "Failed audio validation must contain "
                "an error."
            )

        return self


class VideoProcessingResult(BaseModel):
    """Final structured result returned by Agent 1."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        use_enum_values=True,
    )

    status: ToolStatus
    request_id: str

    source_type: MediaSourceType | None = None
    source_id: str | None = None
    source_url: str | None = None

    audio_path: Path | None = None
    duration_seconds: float | None = Field(
        default=None,
        ge=0,
    )
    sample_rate_hz: int | None = Field(
        default=None,
        gt=0,
    )
    channels: int | None = Field(
        default=None,
        gt=0,
    )
    codec: str | None = None
    file_size_bytes: int | None = Field(
        default=None,
        ge=0,
    )

    error: VideoProcessingError | None = None

    @model_validator(mode="after")
    def validate_result(
        self,
    ) -> "VideoProcessingResult":
        """Validate final Agent 1 output consistency."""

        if self.status == ToolStatus.SUCCESS:
            required_values = {
                "source_type": self.source_type,
                "source_url": self.source_url,
                "audio_path": self.audio_path,
                "duration_seconds": self.duration_seconds,
                "sample_rate_hz": self.sample_rate_hz,
                "channels": self.channels,
                "codec": self.codec,
                "file_size_bytes": self.file_size_bytes,
            }

            missing_fields = [
                field_name
                for field_name, field_value
                in required_values.items()
                if field_value is None
            ]

            if missing_fields:
                raise ValueError(
                    "Successful video processing is missing: "
                    f"{missing_fields}."
                )

            if self.error is not None:
                raise ValueError(
                    "Successful video processing cannot "
                    "contain an error."
                )

        elif self.error is None:
            raise ValueError(
                "Failed video processing must contain "
                "an error."
            )

        return self