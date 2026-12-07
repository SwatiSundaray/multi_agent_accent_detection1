import logging
from typing import Any

from pydantic import ValidationError
from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from config.settings import get_settings
from models.error_models import (
    VideoProcessingErrorCode,
    create_video_processing_error,
)
from models.video_models import (
    MediaMetadataRequest,
    MediaMetadataResult,
    MediaSourceType,
    ToolStatus,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "media_metadata_tool"


def _failure_result(
    *,
    error_code: VideoProcessingErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> MediaMetadataResult:
    """Create a consistent metadata-extraction failure result."""

    status = (
        ToolStatus.RETRYABLE_FAILURE
        if retryable
        else ToolStatus.TERMINAL_FAILURE
    )

    error = create_video_processing_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return MediaMetadataResult(
        status=status,
        error=error,
    )


def _get_yt_dlp_options(
    timeout_seconds: int,
) -> dict[str, Any]:
    """Return controlled metadata-only yt-dlp settings."""

    settings = get_settings()

    return {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "extract_flat": False,
        "socket_timeout": timeout_seconds,
        "retries": 0,
        "fragment_retries": 0,
        "ignoreerrors": False,
        "nocheckcertificate": (
            not settings.verify_ssl_certificates
        ),
    }
def _is_playlist(
    metadata: dict[str, Any],
) -> bool:
    """Return whether the metadata represents a playlist."""

    metadata_type = str(
        metadata.get("_type") or ""
    ).lower()

    if metadata_type in {
        "playlist",
        "multi_video",
    }:
        return True

    entries = metadata.get("entries")

    return isinstance(entries, list)


def _is_live_stream(
    metadata: dict[str, Any],
) -> bool:
    """Return whether the media is currently live."""

    if metadata.get("is_live") is True:
        return True

    live_status = str(
        metadata.get("live_status") or ""
    ).lower()

    return live_status in {
        "is_live",
        "is_upcoming",
    }


def _has_audio_stream(
    metadata: dict[str, Any],
) -> bool:
    """Check whether metadata contains an audio stream."""

    formats = metadata.get("formats") or []

    if isinstance(formats, list):
        for media_format in formats:
            if not isinstance(media_format, dict):
                continue

            audio_codec = media_format.get("acodec")

            if (
                audio_codec
                and audio_codec != "none"
            ):
                return True

    top_level_audio_codec = metadata.get("acodec")

    return bool(
        top_level_audio_codec
        and top_level_audio_codec != "none"
    )


def _estimate_format_size(
    media_format: dict[str, Any],
) -> int | None:
    """Estimate the size of one media format."""

    exact_size = media_format.get("filesize")

    if isinstance(exact_size, (int, float)):
        if exact_size > 0:
            return int(exact_size)

    approximate_size = media_format.get(
        "filesize_approx"
    )

    if isinstance(
        approximate_size,
        (int, float),
    ):
        if approximate_size > 0:
            return int(approximate_size)

    return None


def _select_best_audio_format(
    metadata: dict[str, Any],
) -> dict[str, Any] | None:
    """
    Select the most suitable audio-containing format.

    Preference order:
    1. Audio-only formats with a known audio codec
    2. Combined audio/video formats with a known audio codec

    Formats with a higher audio bitrate are preferred.
    """

    formats = metadata.get("formats") or []

    if not isinstance(formats, list):
        return None

    audio_only_formats: list[dict[str, Any]] = []
    combined_formats: list[dict[str, Any]] = []

    for media_format in formats:
        if not isinstance(media_format, dict):
            continue

        audio_codec = media_format.get("acodec")
        video_codec = media_format.get("vcodec")

        if not audio_codec or audio_codec == "none":
            continue

        if (
            not video_codec
            or video_codec == "none"
        ):
            audio_only_formats.append(media_format)
        else:
            combined_formats.append(media_format)

    candidate_formats = (
        audio_only_formats
        if audio_only_formats
        else combined_formats
    )

    if not candidate_formats:
        return None

    def format_score(
        media_format: dict[str, Any],
    ) -> tuple[float, int]:
        audio_bitrate = media_format.get("abr")

        if not isinstance(
            audio_bitrate,
            (int, float),
        ):
            audio_bitrate = 0.0

        file_size = (
            _estimate_format_size(media_format)
            or 0
        )

        return float(audio_bitrate), file_size

    return max(
        candidate_formats,
        key=format_score,
    )


def _get_source_id(
    metadata: dict[str, Any],
) -> str | None:
    """Extract a stable source identifier when available."""

    source_id = metadata.get("id")

    if source_id is None:
        return None

    normalized_source_id = str(source_id).strip()

    return normalized_source_id or None


def _get_title(
    metadata: dict[str, Any],
) -> str | None:
    """Extract and safely limit the media title."""

    title = metadata.get("title")

    if title is None:
        return None

    normalized_title = str(title).strip()

    if not normalized_title:
        return None

    return normalized_title[:500]


def _get_duration(
    metadata: dict[str, Any],
) -> float | None:
    """Extract media duration as seconds."""

    duration = metadata.get("duration")

    if not isinstance(duration, (int, float)):
        return None

    if duration <= 0:
        return None

    return float(duration)


def _classify_download_error(
    exception: DownloadError,
) -> MediaMetadataResult:
    """Convert yt-dlp errors into controlled workflow errors."""

    error_message = str(exception)
    normalized_message = error_message.lower()

    if any(
        phrase in normalized_message
        for phrase in (
            "private video",
            "this video is private",
            "login required",
            "sign in to confirm",
            "members-only",
            "members only",
        )
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.PRIVATE_MEDIA
            ),
            message=error_message,
            user_message=(
                "The video is private or requires "
                "authentication."
            ),
            retryable=False,
        )

    if any(
        phrase in normalized_message
        for phrase in (
            "unsupported url",
            "no suitable extractor",
        )
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .UNSUPPORTED_SOURCE
            ),
            message=error_message,
            user_message=(
                "The submitted media URL is not supported."
            ),
            retryable=False,
        )

    if any(
        phrase in normalized_message
        for phrase in (
            "video unavailable",
            "not available",
            "has been removed",
            "does not exist",
        )
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .MEDIA_UNAVAILABLE
            ),
            message=error_message,
            user_message=(
                "The video is unavailable or has been removed."
            ),
            retryable=False,
        )

    if any(
        phrase in normalized_message
        for phrase in (
            "timed out",
            "timeout",
            "temporary failure",
            "connection reset",
            "connection refused",
            "unable to download webpage",
            "remote end closed connection",
            "http error 429",
            "http error 500",
            "http error 502",
            "http error 503",
            "http error 504",
        )
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .METADATA_EXTRACTION_FAILED
            ),
            message=error_message,
            user_message=(
                "Media information could not be retrieved "
                "because of a temporary network or service "
                "error. The operation can be retried."
            ),
            retryable=True,
        )

    return _failure_result(
        error_code=(
            VideoProcessingErrorCode
            .METADATA_EXTRACTION_FAILED
        ),
        message=error_message,
        user_message=(
            "Media information could not be retrieved."
        ),
        retryable=False,
    )


def get_media_metadata(
    request: MediaMetadataRequest,
) -> MediaMetadataResult:
    """
    Retrieve and validate media metadata without downloading it.

    Validations include:
    - public media accessibility
    - playlist rejection
    - live-stream rejection
    - media duration
    - audio-stream availability
    - estimated size, when provided by the source
    """

    logger.info(
        "Media metadata extraction started"
    )

    try:
        validated_request = (
            MediaMetadataRequest.model_validate(
                request
            )
        )
    except ValidationError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.INVALID_REQUEST
            ),
            message=(
                "The metadata request failed Pydantic "
                f"validation: {exc}"
            ),
            user_message=(
                "The media metadata request is invalid."
            ),
            retryable=False,
        )

    settings = get_settings()

    media_url = validated_request.media_url
    source_type = validated_request.source_type

    options = _get_yt_dlp_options(
        timeout_seconds=(
            settings.metadata_timeout_seconds
        )
    )

    try:
        with YoutubeDL(options) as downloader:
            raw_metadata = downloader.extract_info(
                media_url,
                download=False,
            )

    except DownloadError as exc:
        logger.warning(
            "yt-dlp metadata extraction failed: %s",
            exc,
        )

        return _classify_download_error(exc)

    except Exception as exc:
        logger.exception(
            "Unexpected metadata extraction failure"
        )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .METADATA_EXTRACTION_FAILED
            ),
            message=(
                "Unexpected metadata extraction failure: "
                f"{exc}"
            ),
            user_message=(
                "Media information could not be retrieved."
            ),
            retryable=False,
        )

    if not isinstance(raw_metadata, dict):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .METADATA_EXTRACTION_FAILED
            ),
            message=(
                "yt-dlp returned metadata in an unexpected "
                f"format: {type(raw_metadata).__name__}."
            ),
            user_message=(
                "The media information returned by the "
                "source was invalid."
            ),
            retryable=False,
        )

    if _is_playlist(raw_metadata):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .PLAYLIST_NOT_SUPPORTED
            ),
            message=(
                "The submitted URL represents a playlist "
                "or multi-video resource."
            ),
            user_message=(
                "Playlist and multi-video URLs are not "
                "supported. Submit one public video URL."
            ),
            retryable=False,
        )

    if _is_live_stream(raw_metadata):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .LIVE_STREAM_NOT_SUPPORTED
            ),
            message=(
                "The submitted media is live or upcoming."
            ),
            user_message=(
                "Live and upcoming streams are not supported."
            ),
            retryable=False,
        )

    duration_seconds = _get_duration(
        raw_metadata
    )

    if duration_seconds is None:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .MEDIA_DURATION_UNKNOWN
            ),
            message=(
                "The media duration could not be determined."
            ),
            user_message=(
                "The video duration could not be determined."
            ),
            retryable=False,
        )

    if (
        duration_seconds
        < settings.minimum_media_duration_seconds
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.MEDIA_TOO_SHORT
            ),
            message=(
                f"Media duration {duration_seconds:.2f} seconds "
                "is below the configured minimum of "
                f"{settings.minimum_media_duration_seconds} "
                "seconds."
            ),
            user_message=(
                "The video is too short for reliable "
                "accent analysis."
            ),
            retryable=False,
            details={
                "duration_seconds": duration_seconds,
                "minimum_duration_seconds": (
                    settings
                    .minimum_media_duration_seconds
                ),
            },
        )

    if (
        duration_seconds
        > settings.maximum_media_duration_seconds
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.MEDIA_TOO_LONG
            ),
            message=(
                f"Media duration {duration_seconds:.2f} seconds "
                "exceeds the configured maximum of "
                f"{settings.maximum_media_duration_seconds} "
                "seconds."
            ),
            user_message=(
                "The video exceeds the maximum supported "
                "duration."
            ),
            retryable=False,
            details={
                "duration_seconds": duration_seconds,
                "maximum_duration_seconds": (
                    settings
                    .maximum_media_duration_seconds
                ),
            },
        )

    if not _has_audio_stream(raw_metadata):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.NO_AUDIO_STREAM
            ),
            message=(
                "No usable audio stream was found in the "
                "media metadata."
            ),
            user_message=(
                "The video does not contain a usable "
                "audio track."
            ),
            retryable=False,
        )

    selected_audio_format = (
        _select_best_audio_format(
            raw_metadata
        )
    )

    if selected_audio_format is None:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.NO_AUDIO_STREAM
            ),
            message=(
                "The media reports audio availability, but "
                "no downloadable audio format was found."
            ),
            user_message=(
                "A downloadable audio track could not "
                "be found."
            ),
            retryable=False,
        )

    estimated_size_bytes = _estimate_format_size(
        selected_audio_format
    )

    if (
        estimated_size_bytes is not None
        and estimated_size_bytes
        > settings.maximum_download_size_bytes
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .DOWNLOAD_SIZE_EXCEEDED
            ),
            message=(
                "The estimated media size exceeds the "
                "configured download limit."
            ),
            user_message=(
                "The media file is larger than the "
                "supported download limit."
            ),
            retryable=False,
            details={
                "estimated_size_bytes": (
                    estimated_size_bytes
                ),
                "maximum_size_bytes": (
                    settings.maximum_download_size_bytes
                ),
            },
        )

    webpage_url = (
        raw_metadata.get("webpage_url")
        or raw_metadata.get("original_url")
        or media_url
    )

    format_id = selected_audio_format.get(
        "format_id"
    )
    extension = selected_audio_format.get("ext")

    logger.info(
        "Media metadata extraction completed: "
        "source=%s, duration=%.2f seconds, format=%s",
        source_type,
        duration_seconds,
        format_id,
    )

    return MediaMetadataResult(
        status=ToolStatus.SUCCESS,
        source_type=source_type,
        source_id=_get_source_id(raw_metadata),
        title=_get_title(raw_metadata),
        duration_seconds=duration_seconds,
        webpage_url=str(webpage_url),
        has_audio=True,
        is_playlist=False,
        is_live=False,
        audio_format_id=(
            str(format_id)
            if format_id is not None
            else None
        ),
        audio_extension=(
            str(extension).lower()
            if extension is not None
            else None
        ),
        estimated_size_bytes=(
            estimated_size_bytes
        ),
    )