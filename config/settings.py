import logging
from functools import lru_cache
from pathlib import Path

from pydantic import (
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


logger = logging.getLogger(__name__)


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)


class Settings(BaseSettings):
    """Validated configuration for Agents 1, 2, 3, and 4."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------------------------------------------------------
    # Shared temporary storage
    # ---------------------------------------------------------

    temporary_storage_root: Path = (
        PROJECT_ROOT
        / "storage"
        / "temp"
    )

    verify_ssl_certificates: bool = True

    # ---------------------------------------------------------
    # Agent 1: Supported media duration
    # ---------------------------------------------------------

    minimum_media_duration_seconds: int = Field(
        default=10,
        ge=1,
        le=300,
    )

    maximum_media_duration_seconds: int = Field(
        default=900,
        ge=30,
        le=7200,
    )

    # ---------------------------------------------------------
    # Agent 1: Download restrictions
    # ---------------------------------------------------------

    maximum_download_size_mb: int = Field(
        default=500,
        ge=1,
        le=2048,
    )

    # ---------------------------------------------------------
    # Agent 1: Operation timeouts
    # ---------------------------------------------------------

    metadata_timeout_seconds: int = Field(
        default=30,
        ge=5,
        le=120,
    )

    download_timeout_seconds: int = Field(
        default=300,
        ge=30,
        le=1800,
    )

    conversion_timeout_seconds: int = Field(
        default=300,
        ge=30,
        le=1800,
    )

    probe_timeout_seconds: int = Field(
        default=30,
        ge=5,
        le=120,
    )

    # ---------------------------------------------------------
    # Agent 1: Retry limits
    # ---------------------------------------------------------

    maximum_metadata_attempts: int = Field(
        default=2,
        ge=1,
        le=3,
    )

    maximum_download_attempts: int = Field(
        default=2,
        ge=1,
        le=3,
    )

    maximum_conversion_attempts: int = Field(
        default=2,
        ge=1,
        le=3,
    )

    # ---------------------------------------------------------
    # Agent 1: Standardized audio output
    # ---------------------------------------------------------

    target_audio_format: str = "wav"
    target_audio_codec: str = "pcm_s16le"

    target_sample_rate_hz: int = 16_000
    target_channels: int = 1

    # ---------------------------------------------------------
    # Agent 1: External executables
    # ---------------------------------------------------------

    ffmpeg_executable: str = "ffmpeg"
    ffprobe_executable: str = "ffprobe"

    # ---------------------------------------------------------
    # Agent 1: URL restrictions
    # ---------------------------------------------------------

    allowed_url_schemes: tuple[str, ...] = (
        "http",
        "https",
    )

    allowed_url_ports: tuple[int, ...] = (
        80,
        443,
    )

    youtube_hosts: tuple[str, ...] = (
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
    )

    loom_hosts: tuple[str, ...] = (
        "loom.com",
        "www.loom.com",
    )

    allowed_direct_media_extensions: tuple[
        str,
        ...,
    ] = (
        ".mp4",
    )

    maximum_redirects: int = Field(
        default=5,
        ge=0,
        le=10,
    )

    # ---------------------------------------------------------
    # Agent 2: Gemini transcription
    # ---------------------------------------------------------

    gemini_api_key: SecretStr | None = None

    gemini_transcription_model: str = (
        "gemini-3.5-transcribe"
    )

    gemini_api_version: str = "v1beta"

    transcription_timeout_seconds: int = Field(
        default=300,
        ge=30,
        le=1800,
    )

    maximum_transcription_attempts: int = Field(
        default=2,
        ge=1,
        le=3,
    )

    # ---------------------------------------------------------
    # Agent 2: Transcript quality
    # ---------------------------------------------------------

    minimum_usable_speech_seconds: float = Field(
        default=10.0,
        ge=1.0,
        le=300.0,
    )

    normal_english_ratio_threshold: float = Field(
        default=0.80,
        ge=0.0,
        le=1.0,
    )

    minimum_english_ratio_threshold: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
    )

    maximum_repeated_segment_ratio: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
    )

    # ---------------------------------------------------------
    # Agent 3: Linguistic analysis
    # ---------------------------------------------------------

    spacy_model_name: str = "en_core_web_sm"

    gemini_linguistic_model: str = (
        "gemini-2.5-flash"
    )

    linguistic_analysis_timeout_seconds: int = Field(
        default=120,
        ge=10,
        le=600,
    )

    maximum_linguistic_analysis_attempts: int = Field(
        default=2,
        ge=1,
        le=3,
    )

    maximum_linguistic_candidates: int = Field(
        default=20,
        ge=1,
        le=100,
    )

    # Runtime linguistic evidence is supporting evidence only.
    minimum_linguistic_reliability: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
    )

    maximum_runtime_evidence_reliability: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
    )

    # ---------------------------------------------------------
    # Agent 3: Restricted authoritative-source research
    # ---------------------------------------------------------

    minimum_authoritative_sources: int = Field(
        default=1,
        ge=1,
        le=5,
    )

    strong_evidence_source_count: int = Field(
        default=2,
        ge=1,
        le=5,
    )

    linguistic_source_timeout_seconds: int = Field(
        default=20,
        ge=5,
        le=120,
    )

    allowed_linguistic_domains: tuple[
        str,
        ...,
    ] = (
        "oed.com",
        "ewave-atlas.org",
        "ice-corpora.net",
        "cambridge.org",
        "academic.oup.com",
        "oup.com",
        "jstor.org",
    )

    # ---------------------------------------------------------
    # Agent 3: Linguistic-evidence context multipliers
    # ---------------------------------------------------------

    spontaneous_context_multiplier: float = Field(
        default=1.00,
        ge=0.0,
        le=1.0,
    )

    interview_context_multiplier: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
    )

    read_speech_context_multiplier: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
    )

    scripted_dialogue_context_multiplier: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
    )

    unknown_context_multiplier: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
    )

    # ---------------------------------------------------------
    # Agent 4: Normalized audio contract
    # ---------------------------------------------------------

    acoustic_expected_sample_rate_hz: int = Field(
        default=16_000,
        ge=8_000,
        le=48_000,
    )

    acoustic_expected_channels: int = Field(
        default=1,
        ge=1,
        le=2,
    )

    acoustic_minimum_audio_duration_seconds: float = Field(
        default=10.0,
        ge=1.0,
        le=600.0,
    )

    # ---------------------------------------------------------
    # Agent 4: VAD and usable-speech thresholds
    # ---------------------------------------------------------

    acoustic_minimum_raw_speech_seconds: float = Field(
        default=0.50,
        gt=0.0,
        le=30.0,
    )

    acoustic_minimum_selected_segment_seconds: float = Field(
        default=1.50,
        gt=0.0,
        le=60.0,
    )

    acoustic_maximum_selected_segment_seconds: float = Field(
        default=15.0,
        gt=0.0,
        le=300.0,
    )

    acoustic_vad_merge_gap_seconds: float = Field(
        default=0.25,
        ge=0.0,
        le=5.0,
    )

    acoustic_minimum_usable_speech_seconds: float = Field(
        default=10.0,
        ge=1.0,
        le=600.0,
    )

    acoustic_target_usable_speech_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=1800.0,
    )

    acoustic_maximum_analyzed_speech_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=3600.0,
    )

    # ---------------------------------------------------------
    # Agent 4: Silero VAD configuration
    # ---------------------------------------------------------

    acoustic_vad_model_name: str = "silero_vad"

    acoustic_vad_threshold: float = Field(
        default=0.50,
        gt=0.0,
        lt=1.0,
    )

    acoustic_vad_minimum_silence_ms: int = Field(
        default=250,
        ge=50,
        le=5000,
    )

    acoustic_vad_speech_padding_ms: int = Field(
        default=100,
        ge=0,
        le=2000,
    )
    acoustic_selected_audio_separator_seconds: float = Field(
       default=0.25,
       ge=0.0,
       le=2.0,
    )
    # ---------------------------------------------------------
    # Agent 4: Audio-quality thresholds
    # ---------------------------------------------------------

    acoustic_clipping_amplitude_threshold: float = Field(
        default=0.99,
        gt=0.0,
        le=1.0,
    )

    acoustic_maximum_clipping_ratio: float = Field(
        default=0.01,
        ge=0.0,
        le=1.0,
    )

    acoustic_hard_failure_clipping_ratio: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
    )

    acoustic_maximum_absolute_dc_offset: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
    )

    acoustic_minimum_rms_dbfs: float = Field(
        default=-50.0,
        ge=-120.0,
        le=0.0,
    )

    acoustic_silence_amplitude_threshold: float = Field(
        default=0.01,
        gt=0.0,
        le=1.0,
    )

    # ---------------------------------------------------------
    # Agent 4: Acoustic-feature extraction
    # ---------------------------------------------------------

    acoustic_feature_schema_version: str = (
        "acoustic_features_v1"
    )

    acoustic_mfcc_count: int = Field(
        default=13,
        ge=1,
        le=40,
    )

    acoustic_fft_size: int = Field(
        default=512,
        ge=128,
        le=8192,
    )
    acoustic_pitch_frame_length: int = Field(
       default=1024,
       ge=512,
       le=8192,
    )
    acoustic_hop_length: int = Field(
        default=160,
        ge=16,
        le=4096,
    )

    acoustic_window_length: int = Field(
        default=400,
        ge=32,
        le=8192,
    )

    acoustic_pitch_floor_hz: float = Field(
        default=50.0,
        ge=20.0,
        le=300.0,
    )

    acoustic_pitch_ceiling_hz: float = Field(
        default=500.0,
        ge=100.0,
        le=1200.0,
    )

    acoustic_spectral_rolloff_percentage: float = Field(
        default=0.85,
        gt=0.0,
        lt=1.0,
    )

    # ---------------------------------------------------------
    # Agent 4: Retry and reliability policies
    # ---------------------------------------------------------

    maximum_acoustic_analysis_attempts: int = Field(
        default=2,
        ge=1,
        le=3,
    )

    minimum_acoustic_reliability: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
    )

    strong_acoustic_reliability: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
    )
    gemini_api_key: str | None = None

    accent_classification_model_name: str = (
       "gemini-2.5-flash"
)

    # ---------------------------------------------------------
    # Field validators
    # ---------------------------------------------------------

    @field_validator(
        "youtube_hosts",
        "loom_hosts",
    )
    @classmethod
    def normalize_hosts(
        cls,
        hosts: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Normalize and deduplicate configured hostnames."""

        normalized_hosts = tuple(
            dict.fromkeys(
                host.strip()
                .lower()
                .rstrip(".")
                for host in hosts
                if host.strip()
            )
        )

        if not normalized_hosts:
            raise ValueError(
                "At least one supported hostname is required."
            )

        return normalized_hosts

    @field_validator(
        "allowed_direct_media_extensions"
    )
    @classmethod
    def normalize_extensions(
        cls,
        extensions: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Normalize direct-media file extensions."""

        normalized_extensions: list[str] = []

        for extension in extensions:
            normalized_extension = (
                extension.strip().lower()
            )

            if not normalized_extension:
                continue

            if not normalized_extension.startswith("."):
                normalized_extension = (
                    f".{normalized_extension}"
                )

            normalized_extensions.append(
                normalized_extension
            )

        if not normalized_extensions:
            raise ValueError(
                "At least one direct-media extension "
                "is required."
            )

        return tuple(
            dict.fromkeys(
                normalized_extensions
            )
        )

    @field_validator(
        "gemini_transcription_model",
        "gemini_api_version",
    )
    @classmethod
    def validate_gemini_text_setting(
        cls,
        value: str,
    ) -> str:
        """Reject empty Gemini configuration values."""

        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError(
                "Gemini configuration values cannot be empty."
            )

        return normalized_value

    @field_validator(
        "spacy_model_name",
        "gemini_linguistic_model",
    )
    @classmethod
    def validate_linguistic_text_setting(
        cls,
        value: str,
    ) -> str:
        """Reject empty Agent 3 text settings."""

        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError(
                "Agent 3 text settings cannot be empty."
            )

        return normalized_value

    @field_validator(
        "acoustic_vad_model_name",
        "acoustic_feature_schema_version",
    )
    @classmethod
    def validate_acoustic_text_setting(
        cls,
        value: str,
    ) -> str:
        """Reject empty Agent 4 text settings."""

        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError(
                "Agent 4 text settings cannot be empty."
            )

        return normalized_value

    @field_validator(
        "allowed_linguistic_domains"
    )
    @classmethod
    def normalize_linguistic_domains(
        cls,
        domains: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Normalize authoritative linguistic domains."""

        normalized_domains: list[str] = []

        for domain in domains:
            normalized_domain = (
                domain.strip()
                .lower()
                .removeprefix("https://")
                .removeprefix("http://")
                .split("/", maxsplit=1)[0]
                .rstrip(".")
            )

            if normalized_domain:
                normalized_domains.append(
                    normalized_domain
                )

        unique_domains = tuple(
            dict.fromkeys(
                normalized_domains
            )
        )

        if not unique_domains:
            raise ValueError(
                "At least one authoritative linguistic "
                "domain is required."
            )

        return unique_domains

    # ---------------------------------------------------------
    # Cross-field validation
    # ---------------------------------------------------------

    @model_validator(mode="after")
    def validate_configuration(
        self,
    ) -> "Settings":
        """Validate related Agent 1–4 settings."""

        # Agent 1
        if (
            self.minimum_media_duration_seconds
            >= self.maximum_media_duration_seconds
        ):
            raise ValueError(
                "minimum_media_duration_seconds must be "
                "lower than maximum_media_duration_seconds."
            )

        if self.target_audio_format != "wav":
            raise ValueError(
                "Agent 1 currently supports only WAV output."
            )

        if self.target_audio_codec != "pcm_s16le":
            raise ValueError(
                "Agent 1 currently supports only PCM "
                "16-bit audio."
            )

        if self.target_sample_rate_hz != 16_000:
            raise ValueError(
                "The target sample rate must be 16000 Hz."
            )

        if self.target_channels != 1:
            raise ValueError(
                "The standardized audio output must be mono."
            )

        # Agent 2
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
            > self.maximum_media_duration_seconds
        ):
            raise ValueError(
                "minimum_usable_speech_seconds cannot exceed "
                "maximum_media_duration_seconds."
            )

        # Agent 3
        if (
            self.minimum_linguistic_reliability
            > self.maximum_runtime_evidence_reliability
        ):
            raise ValueError(
                "minimum_linguistic_reliability cannot "
                "exceed "
                "maximum_runtime_evidence_reliability."
            )

        if (
            self.minimum_authoritative_sources
            > self.strong_evidence_source_count
        ):
            raise ValueError(
                "minimum_authoritative_sources cannot "
                "exceed strong_evidence_source_count."
            )

        # Agent 4: Agent 1 audio contract
        if (
            self.acoustic_expected_sample_rate_hz
            != self.target_sample_rate_hz
        ):
            raise ValueError(
                "acoustic_expected_sample_rate_hz must "
                "match target_sample_rate_hz."
            )

        if (
            self.acoustic_expected_channels
            != self.target_channels
        ):
            raise ValueError(
                "acoustic_expected_channels must match "
                "target_channels."
            )

        if (
            self.acoustic_minimum_audio_duration_seconds
            > self.maximum_media_duration_seconds
        ):
            raise ValueError(
                "Agent 4 minimum audio duration cannot "
                "exceed maximum media duration."
            )

        # Agent 4: VAD and segment thresholds
        if (
            self.acoustic_minimum_raw_speech_seconds
            > self
            .acoustic_minimum_selected_segment_seconds
        ):
            raise ValueError(
                "acoustic_minimum_raw_speech_seconds "
                "cannot exceed "
                "acoustic_minimum_selected_segment_seconds."
            )

        if (
            self
            .acoustic_minimum_selected_segment_seconds
            > self
            .acoustic_maximum_selected_segment_seconds
        ):
            raise ValueError(
                "Agent 4 minimum selected-segment duration "
                "cannot exceed its maximum duration."
            )

        if (
            self.acoustic_minimum_usable_speech_seconds
            > self.acoustic_target_usable_speech_seconds
        ):
            raise ValueError(
                "Agent 4 minimum usable speech cannot "
                "exceed target usable speech."
            )

        if (
            self.acoustic_target_usable_speech_seconds
            > self
            .acoustic_maximum_analyzed_speech_seconds
        ):
            raise ValueError(
                "Agent 4 target usable speech cannot "
                "exceed maximum analyzed speech."
            )

        if (
            self.acoustic_maximum_analyzed_speech_seconds
            > self.maximum_media_duration_seconds
        ):
            raise ValueError(
                "Agent 4 maximum analyzed speech cannot "
                "exceed maximum media duration."
            )

        # Agent 4: Audio-quality thresholds
        if (
            self.acoustic_maximum_clipping_ratio
            > self
            .acoustic_hard_failure_clipping_ratio
        ):
            raise ValueError(
                "Agent 4 maximum clipping ratio cannot "
                "exceed the hard-failure clipping ratio."
            )

        # Agent 4: Feature configuration
        if (
            self.acoustic_pitch_floor_hz
            >= self.acoustic_pitch_ceiling_hz
        ):
            raise ValueError(
                "Agent 4 pitch floor must be lower than "
                "the pitch ceiling."
            )

        if (
            self.acoustic_window_length
            > self.acoustic_fft_size
        ):
            raise ValueError(
                "acoustic_window_length cannot exceed "
                "acoustic_fft_size."
            )

        if (
            self.acoustic_hop_length
            > self.acoustic_window_length
        ):
            raise ValueError(
                "acoustic_hop_length cannot exceed "
                "acoustic_window_length."
            )

        # Agent 4: Reliability thresholds
        if (
            self.minimum_acoustic_reliability
            > self.strong_acoustic_reliability
        ):
            raise ValueError(
                "minimum_acoustic_reliability cannot "
                "exceed strong_acoustic_reliability."
            )

        return self

    # ---------------------------------------------------------
    # Computed settings and helpers
    # ---------------------------------------------------------

    @property
    def maximum_download_size_bytes(
        self,
    ) -> int:
        """Return the maximum download size in bytes."""

        return (
            self.maximum_download_size_mb
            * 1024
            * 1024
        )

    def get_gemini_api_key(
        self,
    ) -> str:
        """Return the configured Gemini API key."""

        if self.gemini_api_key is None:
            raise ValueError(
                "GEMINI_API_KEY is not configured."
            )

        api_key = (
            self.gemini_api_key
            .get_secret_value()
            .strip()
        )

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is empty."
            )

        return api_key

    def initialize_storage(
        self,
    ) -> None:
        """Create the temporary storage directory."""

        self.temporary_storage_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info(
            "Temporary storage initialized at %s",
            self.temporary_storage_root,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return one validated settings instance."""

    settings = Settings()
    settings.initialize_storage()

    return settings