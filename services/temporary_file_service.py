import logging
import re
import shutil
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from config.settings import get_settings
from models.error_models import (
    VideoProcessingErrorCode,
    VideoProcessingException,
    create_video_processing_error,
)


logger = logging.getLogger(__name__)


SAFE_REQUEST_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9_-]+$"
)


class TemporaryFilePaths(BaseModel):
    """Validated temporary paths allocated to one request."""

    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    request_directory: Path
    downloaded_media_base_path: Path
    normalized_audio_path: Path


def _validate_request_id(
    request_id: str,
) -> str:
    """Validate a request ID before using it in a path."""

    normalized_request_id = request_id.strip()

    if not normalized_request_id:
        error = create_video_processing_error(
            component="temporary_file_service",
            error_code=(
                VideoProcessingErrorCode.INVALID_REQUEST
            ),
            message="The request ID is empty.",
            user_message=(
                "A valid request identifier is required."
            ),
            retryable=False,
        )

        raise VideoProcessingException(error)

    if not SAFE_REQUEST_ID_PATTERN.fullmatch(
        normalized_request_id
    ):
        error = create_video_processing_error(
            component="temporary_file_service",
            error_code=(
                VideoProcessingErrorCode.INVALID_REQUEST
            ),
            message=(
                "The request ID contains unsupported "
                "characters."
            ),
            user_message=(
                "The request identifier is invalid."
            ),
            retryable=False,
        )

        raise VideoProcessingException(error)

    return normalized_request_id


def _temporary_root() -> Path:
    """Return the resolved temporary-storage root."""

    settings = get_settings()

    root = (
        settings.temporary_storage_root
        .expanduser()
        .resolve()
    )

    try:
        root.mkdir(
            parents=True,
            exist_ok=True,
        )
    except OSError as exc:
        error = create_video_processing_error(
            component="temporary_file_service",
            error_code=(
                VideoProcessingErrorCode
                .TEMPORARY_DIRECTORY_FAILED
            ),
            message=(
                "Could not create the temporary-storage "
                f"root: {exc}"
            ),
            user_message=(
                "Temporary storage could not be prepared."
            ),
            retryable=False,
        )

        raise VideoProcessingException(
            error
        ) from exc

    return root


def validate_temporary_path(
    file_path: Path,
) -> Path:
    """
    Ensure a path remains inside the configured temporary root.

    The file does not need to exist for this validation.
    """

    root = _temporary_root()
    resolved_path = file_path.expanduser().resolve(
        strict=False
    )

    if (
        resolved_path != root
        and root not in resolved_path.parents
    ):
        error = create_video_processing_error(
            component="temporary_file_service",
            error_code=(
                VideoProcessingErrorCode
                .INVALID_TEMPORARY_PATH
            ),
            message=(
                "A file operation attempted to access a "
                "path outside temporary storage."
            ),
            user_message=(
                "The temporary file path is invalid."
            ),
            retryable=False,
        )

        raise VideoProcessingException(error)

    return resolved_path


def get_request_directory(
    request_id: str,
) -> Path:
    """Return the safe temporary directory for a request."""

    validated_request_id = _validate_request_id(
        request_id
    )

    request_directory = validate_temporary_path(
        _temporary_root() / validated_request_id
    )

    return request_directory


def create_request_directory(
    request_id: str,
) -> Path:
    """Create and return a request-specific directory."""

    request_directory = get_request_directory(
        request_id
    )

    try:
        request_directory.mkdir(
            parents=True,
            exist_ok=True,
        )
    except OSError as exc:
        error = create_video_processing_error(
            component="temporary_file_service",
            error_code=(
                VideoProcessingErrorCode
                .TEMPORARY_DIRECTORY_FAILED
            ),
            message=(
                "Could not create the request temporary "
                f"directory: {exc}"
            ),
            user_message=(
                "Temporary storage for this analysis "
                "could not be created."
            ),
            retryable=False,
            details={
                "request_id": request_id,
            },
        )

        raise VideoProcessingException(
            error
        ) from exc

    logger.info(
        "Created temporary directory for request %s",
        request_id,
    )

    return request_directory


def get_temporary_file_paths(
    request_id: str,
) -> TemporaryFilePaths:
    """Create and return Agent 1 temporary paths."""

    request_directory = create_request_directory(
        request_id
    )

    downloaded_media_base_path = (
        validate_temporary_path(
            request_directory / "source_media"
        )
    )

    normalized_audio_path = (
        validate_temporary_path(
            request_directory / "normalized_audio.wav"
        )
    )

    return TemporaryFilePaths(
        request_directory=request_directory,
        downloaded_media_base_path=(
            downloaded_media_base_path
        ),
        normalized_audio_path=(
            normalized_audio_path
        ),
    )


def validate_request_file_path(
    request_id: str,
    file_path: Path,
) -> Path:
    """Ensure a file belongs to the specified request."""

    request_directory = get_request_directory(
        request_id
    ).resolve(strict=False)

    resolved_file_path = validate_temporary_path(
        file_path
    )

    if (
        resolved_file_path != request_directory
        and request_directory
        not in resolved_file_path.parents
    ):
        error = create_video_processing_error(
            component="temporary_file_service",
            error_code=(
                VideoProcessingErrorCode
                .INVALID_TEMPORARY_PATH
            ),
            message=(
                "The file does not belong to request "
                f"'{request_id}'."
            ),
            user_message=(
                "The temporary file does not belong to "
                "the current analysis request."
            ),
            retryable=False,
            details={
                "request_id": request_id,
            },
        )

        raise VideoProcessingException(error)

    return resolved_file_path


def find_downloaded_media(
    request_id: str,
) -> Path | None:
    """
    Find the source file downloaded by yt-dlp.

    yt-dlp determines the final extension, such as
    .webm, .m4a, or .mp4.
    """

    request_directory = get_request_directory(
        request_id
    )

    candidates = sorted(
        path
        for path in request_directory.glob(
            "source_media.*"
        )
        if (
            path.is_file()
            and path.name != "normalized_audio.wav"
        )
    )

    if not candidates:
        return None

    if len(candidates) > 1:
        logger.warning(
            "Multiple downloaded media files found for "
            "request %s; selecting the largest file.",
            request_id,
        )

        candidates.sort(
            key=lambda path: path.stat().st_size,
            reverse=True,
        )

    return validate_request_file_path(
        request_id=request_id,
        file_path=candidates[0],
    )


def delete_file(
    request_id: str,
    file_path: Path,
) -> None:
    """Safely delete one temporary file."""

    validated_path = validate_request_file_path(
        request_id=request_id,
        file_path=file_path,
    )

    if not validated_path.exists():
        return

    if not validated_path.is_file():
        error = create_video_processing_error(
            component="temporary_file_service",
            error_code=(
                VideoProcessingErrorCode
                .INVALID_TEMPORARY_PATH
            ),
            message=(
                "The requested deletion path is not a file."
            ),
            user_message=(
                "The temporary file could not be removed."
            ),
            retryable=False,
        )

        raise VideoProcessingException(error)

    try:
        validated_path.unlink()
    except OSError as exc:
        error = create_video_processing_error(
            component="temporary_file_service",
            error_code=(
                VideoProcessingErrorCode
                .FILE_CLEANUP_FAILED
            ),
            message=(
                "Could not delete the temporary file: "
                f"{exc}"
            ),
            user_message=(
                "A temporary file could not be removed."
            ),
            retryable=False,
            details={
                "request_id": request_id,
            },
        )

        raise VideoProcessingException(
            error
        ) from exc

    logger.info(
        "Deleted temporary file for request %s",
        request_id,
    )


def cleanup_request_directory(
    request_id: str,
) -> None:
    """Safely delete all temporary files for a request."""

    request_directory = get_request_directory(
        request_id
    )

    if not request_directory.exists():
        return

    if not request_directory.is_dir():
        error = create_video_processing_error(
            component="temporary_file_service",
            error_code=(
                VideoProcessingErrorCode
                .INVALID_TEMPORARY_PATH
            ),
            message=(
                "The request temporary path is not "
                "a directory."
            ),
            user_message=(
                "Temporary files could not be cleaned up."
            ),
            retryable=False,
        )

        raise VideoProcessingException(error)

    try:
        shutil.rmtree(request_directory)
    except OSError as exc:
        error = create_video_processing_error(
            component="temporary_file_service",
            error_code=(
                VideoProcessingErrorCode
                .FILE_CLEANUP_FAILED
            ),
            message=(
                "Could not remove the request temporary "
                f"directory: {exc}"
            ),
            user_message=(
                "Temporary files could not be cleaned up."
            ),
            retryable=False,
            details={
                "request_id": request_id,
            },
        )

        raise VideoProcessingException(
            error
        ) from exc

    logger.info(
        "Cleaned temporary files for request %s",
        request_id,
    )