import logging
import time
from pathlib import Path
from typing import Any
from config.settings import get_settings
import httpx
from pydantic import ValidationError
from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from models.error_models import (
    VideoProcessingErrorCode,
    create_video_processing_error,
)
from models.video_models import (
    MediaDownloadRequest,
    MediaDownloadResult,
    MediaSourceType,
    ToolStatus,
)
from services.temporary_file_service import (
    find_downloaded_media,
    validate_request_file_path,
    validate_temporary_path,
)


logger = logging.getLogger(__name__)
settings = get_settings()

COMPONENT_NAME = "media_download_tool"

STREAM_CHUNK_SIZE_BYTES = 1024 * 1024


class DownloadSizeExceededError(Exception):
    """Raised when a download exceeds its configured size limit."""


class DownloadTimeExceededError(Exception):
    """Raised when total download time exceeds the configured limit."""


def _failure_result(
    *,
    error_code: VideoProcessingErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> MediaDownloadResult:
    """Create a consistent media-download failure result."""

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

    return MediaDownloadResult(
        status=status,
        error=error,
    )


def _validate_output_directory(
    request: MediaDownloadRequest,
) -> Path:
    """Validate and create the request output directory."""

    output_directory = validate_temporary_path(
        request.output_directory
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    return output_directory


def _remove_partial_file(
    file_path: Path,
) -> None:
    """Remove a partial download without hiding the original error."""

    try:
        if file_path.exists() and file_path.is_file():
            file_path.unlink()

    except OSError:
        logger.exception(
            "Could not remove partial download: %s",
            file_path,
        )


def _validate_downloaded_file(
    *,
    request: MediaDownloadRequest,
    file_path: Path,
) -> MediaDownloadResult:
    """Validate a downloaded file before returning success."""

    try:
        validated_path = validate_request_file_path(
            request_id=request.request_id,
            file_path=file_path,
        )

    except Exception as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .INVALID_TEMPORARY_PATH
            ),
            message=(
                "The downloaded file path failed request "
                f"directory validation: {exc}"
            ),
            user_message=(
                "The downloaded media was stored at an "
                "invalid location."
            ),
            retryable=False,
        )

    if not validated_path.exists():
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .DOWNLOADED_FILE_MISSING
            ),
            message=(
                "The download operation completed, but the "
                "downloaded file does not exist."
            ),
            user_message=(
                "The downloaded media file could not be found."
            ),
            retryable=True,
        )

    if not validated_path.is_file():
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .DOWNLOADED_FILE_MISSING
            ),
            message=(
                "The downloaded media path is not a file."
            ),
            user_message=(
                "The downloaded media output is invalid."
            ),
            retryable=False,
        )

    try:
        file_size_bytes = validated_path.stat().st_size

    except OSError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.DOWNLOAD_FAILED
            ),
            message=(
                "The downloaded file size could not be "
                f"determined: {exc}"
            ),
            user_message=(
                "The downloaded media could not be validated."
            ),
            retryable=True,
        )

    if file_size_bytes <= 0:
        _remove_partial_file(validated_path)

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .DOWNLOADED_FILE_EMPTY
            ),
            message=(
                "The downloaded media file is empty."
            ),
            user_message=(
                "The downloaded media file contains no data."
            ),
            retryable=True,
        )

    if file_size_bytes > request.maximum_size_bytes:
        _remove_partial_file(validated_path)

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .DOWNLOAD_SIZE_EXCEEDED
            ),
            message=(
                "The downloaded file exceeds the configured "
                "maximum size."
            ),
            user_message=(
                "The media file exceeds the supported "
                "download size."
            ),
            retryable=False,
            details={
                "file_size_bytes": file_size_bytes,
                "maximum_size_bytes": (
                    request.maximum_size_bytes
                ),
            },
        )

    logger.info(
        "Media download completed: path=%s, size=%s bytes",
        validated_path,
        file_size_bytes,
    )

    return MediaDownloadResult(
        status=ToolStatus.SUCCESS,
        downloaded_file_path=validated_path,
        file_size_bytes=file_size_bytes,
        media_extension=validated_path.suffix.lower(),
    )


def _build_progress_hook(
    *,
    maximum_size_bytes: int,
    timeout_seconds: int,
    started_at: float,
):
    """Create a yt-dlp progress hook for limits enforcement."""

    def progress_hook(
        progress: dict[str, Any],
    ) -> None:
        status = progress.get("status")

        if status not in {
            "downloading",
            "finished",
        }:
            return

        elapsed_seconds = time.monotonic() - started_at

        if elapsed_seconds > timeout_seconds:
            raise DownloadTimeExceededError(
                "The total media download time exceeded "
                f"{timeout_seconds} seconds."
            )

        downloaded_bytes = progress.get(
            "downloaded_bytes"
        )

        if isinstance(downloaded_bytes, (int, float)):
            if downloaded_bytes > maximum_size_bytes:
                raise DownloadSizeExceededError(
                    "The media download exceeded the "
                    f"{maximum_size_bytes}-byte limit."
                )

        total_bytes = progress.get("total_bytes")

        if isinstance(total_bytes, (int, float)):
            if total_bytes > maximum_size_bytes:
                raise DownloadSizeExceededError(
                    "The media source reported a size above "
                    f"the {maximum_size_bytes}-byte limit."
                )

        estimated_total_bytes = progress.get(
            "total_bytes_estimate"
        )

        if isinstance(
            estimated_total_bytes,
            (int, float),
        ):
            if estimated_total_bytes > maximum_size_bytes:
                raise DownloadSizeExceededError(
                    "The estimated media size exceeds the "
                    f"{maximum_size_bytes}-byte limit."
                )

    return progress_hook


def _get_yt_dlp_options(
    *,
    request: MediaDownloadRequest,
    output_directory: Path,
    started_at: float,
) -> dict[str, Any]:
    """Build controlled yt-dlp download options."""

    settings = get_settings()

    output_template = str(
        output_directory / "source_media.%(ext)s"
    )

    return {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "restrictfilenames": True,
        "socket_timeout": request.timeout_seconds,
        "retries": 0,
        "fragment_retries": 0,
        "file_access_retries": 0,
        "ignoreerrors": False,
        "continuedl": False,
        "nopart": False,
        "overwrites": True,
        "nocheckcertificate": (
            not settings.verify_ssl_certificates
        ),
        "progress_hooks": [
            _build_progress_hook(
                maximum_size_bytes=(
                    request.maximum_size_bytes
                ),
                timeout_seconds=(
                    request.timeout_seconds
                ),
                started_at=started_at,
            )
        ],
    }
def _find_yt_dlp_output(
    request: MediaDownloadRequest,
    metadata: dict[str, Any],
) -> Path | None:
    """Find the actual file created by yt-dlp."""

    requested_downloads = metadata.get(
        "requested_downloads"
    )

    if isinstance(requested_downloads, list):
        for download_information in requested_downloads:
            if not isinstance(
                download_information,
                dict,
            ):
                continue

            file_path = (
                download_information.get("filepath")
                or download_information.get(
                    "_filename"
                )
            )

            if not file_path:
                continue

            candidate_path = Path(file_path)

            if candidate_path.exists():
                return candidate_path

    file_path = (
        metadata.get("filepath")
        or metadata.get("_filename")
    )

    if file_path:
        candidate_path = Path(file_path)

        if candidate_path.exists():
            return candidate_path

    return find_downloaded_media(
        request.request_id
    )


def _classify_yt_dlp_error(
    exception: Exception,
) -> MediaDownloadResult:
    """Convert yt-dlp download errors to controlled errors."""

    error_message = str(exception)
    normalized_message = error_message.lower()

    if any(
        phrase in normalized_message
        for phrase in (
            "size above",
            "size exceeds",
            "byte limit",
            "download exceeded",
        )
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .DOWNLOAD_SIZE_EXCEEDED
            ),
            message=error_message,
            user_message=(
                "The media exceeds the supported "
                "download size."
            ),
            retryable=False,
        )

    if any(
        phrase in normalized_message
        for phrase in (
            "timed out",
            "timeout",
            "total media download time exceeded",
        )
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.DOWNLOAD_TIMEOUT
            ),
            message=error_message,
            user_message=(
                "The media download timed out. "
                "The operation can be retried."
            ),
            retryable=True,
        )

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
            "video unavailable",
            "not available",
            "has been removed",
            "does not exist",
        )
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.MEDIA_UNAVAILABLE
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
            "http error 429",
            "http error 500",
            "http error 502",
            "http error 503",
            "http error 504",
            "connection reset",
            "connection refused",
            "remote end closed connection",
            "temporary failure",
        )
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.DOWNLOAD_FAILED
            ),
            message=error_message,
            user_message=(
                "The media download failed because of a "
                "temporary service or network error. "
                "The operation can be retried."
            ),
            retryable=True,
        )

    return _failure_result(
        error_code=(
            VideoProcessingErrorCode.DOWNLOAD_FAILED
        ),
        message=error_message,
        user_message=(
            "The media could not be downloaded."
        ),
        retryable=False,
    )


def _download_with_yt_dlp(
    request: MediaDownloadRequest,
    output_directory: Path,
) -> MediaDownloadResult:
    """Download YouTube or Loom audio using yt-dlp."""

    logger.info(
        "yt-dlp media download started: source=%s",
        request.source_type,
    )

    started_at = time.monotonic()

    options = _get_yt_dlp_options(
        request=request,
        output_directory=output_directory,
        started_at=started_at,
    )

    try:
        with YoutubeDL(options) as downloader:
            metadata = downloader.extract_info(
                request.media_url,
                download=True,
            )

    except (
        DownloadSizeExceededError,
        DownloadTimeExceededError,
    ) as exc:
        logger.warning(
            "Controlled yt-dlp download limit reached: %s",
            exc,
        )

        return _classify_yt_dlp_error(exc)

    except DownloadError as exc:
        logger.warning(
            "yt-dlp download failed: %s",
            exc,
        )

        return _classify_yt_dlp_error(exc)

    except Exception as exc:
        logger.exception(
            "Unexpected yt-dlp download failure"
        )

        return _classify_yt_dlp_error(exc)

    if not isinstance(metadata, dict):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.DOWNLOAD_FAILED
            ),
            message=(
                "yt-dlp returned unexpected download "
                f"metadata: {type(metadata).__name__}."
            ),
            user_message=(
                "The downloaded media information was invalid."
            ),
            retryable=False,
        )

    downloaded_file_path = _find_yt_dlp_output(
        request=request,
        metadata=metadata,
    )

    if downloaded_file_path is None:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .DOWNLOADED_FILE_MISSING
            ),
            message=(
                "yt-dlp completed without returning or "
                "creating a detectable media file."
            ),
            user_message=(
                "The downloaded media file could not be found."
            ),
            retryable=True,
        )

    return _validate_downloaded_file(
        request=request,
        file_path=downloaded_file_path,
    )


def _validate_direct_response(
    *,
    response: httpx.Response,
    request: MediaDownloadRequest,
) -> MediaDownloadResult | None:
    """Validate direct-media HTTP response headers."""

    if response.status_code in {
        301,
        302,
        303,
        307,
        308,
    }:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.UNSAFE_REDIRECT
            ),
            message=(
                "The validated direct-media URL redirected "
                "during download. The redirected destination "
                "must be validated before it can be fetched."
            ),
            user_message=(
                "The direct media URL redirected unexpectedly."
            ),
            retryable=False,
        )

    if response.status_code in {
        401,
        403,
    }:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.PRIVATE_MEDIA
            ),
            message=(
                "The direct-media server denied access with "
                f"HTTP {response.status_code}."
            ),
            user_message=(
                "The media is private or cannot be accessed "
                "publicly."
            ),
            retryable=False,
        )

    if response.status_code == 404:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.MEDIA_UNAVAILABLE
            ),
            message=(
                "The direct-media URL returned HTTP 404."
            ),
            user_message=(
                "The media file could not be found."
            ),
            retryable=False,
        )

    if response.status_code == 429:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.DOWNLOAD_FAILED
            ),
            message=(
                "The direct-media server returned HTTP 429."
            ),
            user_message=(
                "The media service is temporarily limiting "
                "access. The operation can be retried."
            ),
            retryable=True,
        )

    if response.status_code >= 500:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.DOWNLOAD_FAILED
            ),
            message=(
                "The direct-media server returned "
                f"HTTP {response.status_code}."
            ),
            user_message=(
                "The media service is temporarily unavailable. "
                "The operation can be retried."
            ),
            retryable=True,
        )

    if response.status_code >= 400:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.DOWNLOAD_FAILED
            ),
            message=(
                "The direct-media URL returned "
                f"HTTP {response.status_code}."
            ),
            user_message=(
                "The media file could not be downloaded."
            ),
            retryable=False,
        )

    content_length = response.headers.get(
        "content-length"
    )

    if content_length:
        try:
            content_length_bytes = int(content_length)

        except ValueError:
            content_length_bytes = None

        if (
            content_length_bytes is not None
            and content_length_bytes
            > request.maximum_size_bytes
        ):
            return _failure_result(
                error_code=(
                    VideoProcessingErrorCode
                    .DOWNLOAD_SIZE_EXCEEDED
                ),
                message=(
                    "The direct-media Content-Length exceeds "
                    "the configured maximum size."
                ),
                user_message=(
                    "The media file exceeds the supported "
                    "download size."
                ),
                retryable=False,
                details={
                    "content_length_bytes": (
                        content_length_bytes
                    ),
                    "maximum_size_bytes": (
                        request.maximum_size_bytes
                    ),
                },
            )

    content_type = (
        response.headers.get("content-type", "")
        .split(";", maxsplit=1)[0]
        .strip()
        .lower()
    )

    if content_type and not (
        content_type.startswith("video/")
        or content_type.startswith("audio/")
        or content_type
        == "application/octet-stream"
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .UNSUPPORTED_MEDIA_TYPE
            ),
            message=(
                "The direct-media server returned unsupported "
                f"Content-Type '{content_type}'."
            ),
            user_message=(
                "The direct URL did not return a supported "
                "audio or video file."
            ),
            retryable=False,
        )

    return None


def _download_direct_mp4(
    request: MediaDownloadRequest,
    output_directory: Path,
) -> MediaDownloadResult:
    """Stream an approved direct MP4 URL to temporary storage."""

    logger.info(
        "Direct MP4 download started"
    )

    output_file_path = validate_temporary_path(
        output_directory / "source_media.mp4"
    )

    _remove_partial_file(output_file_path)

    timeout = httpx.Timeout(
        connect=float(request.timeout_seconds),
        read=float(request.timeout_seconds),
        write=float(request.timeout_seconds),
        pool=float(request.timeout_seconds),
    )

    headers = {
        "User-Agent": (
            "MultiAgentAccentDetection/1.0"
        ),
        "Accept": (
            "video/mp4,video/*,audio/*,"
            "application/octet-stream"
        ),
    }

    started_at = time.monotonic()
    downloaded_bytes = 0

    try:
        with httpx.Client(
            timeout=timeout,
            headers=headers,
            follow_redirects=False,
            trust_env=True,
            verify=(settings.verify_ssl_certificates),
        ) as client:
            with client.stream(
                method="GET",
                url=request.media_url,
            ) as response:
                validation_failure = (
                    _validate_direct_response(
                        response=response,
                        request=request,
                    )
                )

                if validation_failure is not None:
                    return validation_failure

                with output_file_path.open("wb") as file:
                    for chunk in response.iter_bytes(
                        chunk_size=(
                            STREAM_CHUNK_SIZE_BYTES
                        )
                    ):
                        if not chunk:
                            continue

                        elapsed_seconds = (
                            time.monotonic()
                            - started_at
                        )

                        if (
                            elapsed_seconds
                            > request.timeout_seconds
                        ):
                            raise (
                                DownloadTimeExceededError(
                                    "The total direct-media "
                                    "download time exceeded "
                                    f"{request.timeout_seconds} "
                                    "seconds."
                                )
                            )

                        downloaded_bytes += len(chunk)

                        if (
                            downloaded_bytes
                            > request.maximum_size_bytes
                        ):
                            raise (
                                DownloadSizeExceededError(
                                    "The direct-media download "
                                    "exceeded the configured "
                                    "maximum size."
                                )
                            )

                        file.write(chunk)

    except DownloadSizeExceededError as exc:
        _remove_partial_file(output_file_path)

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .DOWNLOAD_SIZE_EXCEEDED
            ),
            message=str(exc),
            user_message=(
                "The media file exceeds the supported "
                "download size."
            ),
            retryable=False,
            details={
                "downloaded_bytes": downloaded_bytes,
                "maximum_size_bytes": (
                    request.maximum_size_bytes
                ),
            },
        )

    except (
        DownloadTimeExceededError,
        httpx.TimeoutException,
    ) as exc:
        _remove_partial_file(output_file_path)

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.DOWNLOAD_TIMEOUT
            ),
            message=(
                "The direct-media download timed out: "
                f"{exc}"
            ),
            user_message=(
                "The media download timed out. "
                "The operation can be retried."
            ),
            retryable=True,
        )

    except httpx.RequestError as exc:
        _remove_partial_file(output_file_path)

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.DOWNLOAD_FAILED
            ),
            message=(
                "The direct-media network request failed: "
                f"{exc}"
            ),
            user_message=(
                "The media download failed because of a "
                "network error. The operation can be retried."
            ),
            retryable=True,
        )

    except OSError as exc:
        _remove_partial_file(output_file_path)

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.DOWNLOAD_FAILED
            ),
            message=(
                "The direct-media file could not be written: "
                f"{exc}"
            ),
            user_message=(
                "The downloaded media could not be saved."
            ),
            retryable=False,
        )

    except Exception as exc:
        _remove_partial_file(output_file_path)

        logger.exception(
            "Unexpected direct-media download failure"
        )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.DOWNLOAD_FAILED
            ),
            message=(
                "Unexpected direct-media download failure: "
                f"{exc}"
            ),
            user_message=(
                "The media could not be downloaded."
            ),
            retryable=False,
        )

    return _validate_downloaded_file(
        request=request,
        file_path=output_file_path,
    )


def download_media(
    request: MediaDownloadRequest,
) -> MediaDownloadResult:
    """
    Download media for the Video Processing Agent.

    YouTube and Loom use yt-dlp. Direct MP4 URLs are
    streamed with httpx while enforcing size and timeout
    limits.
    """

    logger.info(
        "Media Download Tool started"
    )

    try:
        validated_request = (
            MediaDownloadRequest.model_validate(
                request
            )
        )

    except ValidationError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.INVALID_REQUEST
            ),
            message=(
                "The media-download request failed "
                f"Pydantic validation: {exc}"
            ),
            user_message=(
                "The media-download request is invalid."
            ),
            retryable=False,
        )

    try:
        output_directory = (
            _validate_output_directory(
                validated_request
            )
        )

    except Exception as exc:
        logger.exception(
            "Download output-directory preparation failed"
        )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .TEMPORARY_DIRECTORY_FAILED
            ),
            message=(
                "The download output directory could not "
                f"be prepared: {exc}"
            ),
            user_message=(
                "Temporary storage for the media download "
                "could not be prepared."
            ),
            retryable=False,
        )

    if (
        validated_request.source_type
        == MediaSourceType.DIRECT_MP4
    ):
        return _download_direct_mp4(
            request=validated_request,
            output_directory=output_directory,
        )

    if validated_request.source_type in {
        MediaSourceType.YOUTUBE,
        MediaSourceType.LOOM,
    }:
        return _download_with_yt_dlp(
            request=validated_request,
            output_directory=output_directory,
        )

    return _failure_result(
        error_code=(
            VideoProcessingErrorCode.UNSUPPORTED_SOURCE
        ),
        message=(
            "The media-download request contains an "
            f"unsupported source type: "
            f"{validated_request.source_type}."
        ),
        user_message=(
            "The submitted media source is not supported."
        ),
        retryable=False,
    )