import logging
from typing import Callable, TypeVar

from pydantic import ValidationError

from config.settings import get_settings
from models.error_models import (
    VideoProcessingError,
    VideoProcessingErrorCode,
    create_video_processing_error,
)
from models.video_models import (
    AudioConversionRequest,
    AudioValidationRequest,
    MediaDownloadRequest,
    MediaMetadataRequest,
    ToolStatus,
    URLValidationRequest,
    VideoProcessingRequest,
    VideoProcessingResult,
)
from services.temporary_file_service import (
    TemporaryFilePaths,
    delete_file,
    get_temporary_file_paths,
)
from tools.video.audio_conversion_tool import (
    convert_audio,
)
from tools.video.audio_output_validation_tool import (
    validate_audio_output,
)
from tools.video.media_download_tool import (
    download_media,
)
from tools.video.media_metadata_tool import (
    get_media_metadata,
)
from tools.video.url_validation_tool import (
    validate_media_url,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "video_processing_agent"


ToolResultType = TypeVar("ToolResultType")


def _create_failure_result(
    *,
    request_id: str,
    error: VideoProcessingError,
) -> VideoProcessingResult:
    """Create the final failed Agent 1 result."""

    status = (
        ToolStatus.RETRYABLE_FAILURE
        if error.retryable
        else ToolStatus.TERMINAL_FAILURE
    )

    return VideoProcessingResult(
        status=status,
        request_id=request_id,
        error=error,
    )


def _create_unexpected_failure(
    *,
    request_id: str,
    message: str,
) -> VideoProcessingResult:
    """Create a controlled result for an unexpected agent failure."""

    error = create_video_processing_error(
        component=COMPONENT_NAME,
        error_code=(
            VideoProcessingErrorCode.UNEXPECTED_ERROR
        ),
        message=message,
        user_message=(
            "The video could not be processed because of "
            "an unexpected error."
        ),
        retryable=False,
    )

    return _create_failure_result(
        request_id=request_id,
        error=error,
    )


def _run_with_retries(
    *,
    operation_name: str,
    operation: Callable[[], ToolResultType],
    maximum_attempts: int,
) -> ToolResultType:
    """
    Run a tool operation with controlled retries.

    The returned tool result must contain:
    - status
    - error for failed results
    """

    last_result: ToolResultType | None = None

    for attempt in range(
        1,
        maximum_attempts + 1,
    ):
        logger.info(
            "%s attempt %s of %s",
            operation_name,
            attempt,
            maximum_attempts,
        )

        result = operation()
        last_result = result

        status = getattr(
            result,
            "status",
            None,
        )

        if status == ToolStatus.SUCCESS:
            return result

        error = getattr(
            result,
            "error",
            None,
        )

        retryable = bool(
            error is not None
            and error.retryable
        )

        if not retryable:
            return result

        if attempt >= maximum_attempts:
            logger.warning(
                "%s reached its retry limit",
                operation_name,
            )

            return result

        logger.warning(
            "%s failed with a retryable error. "
            "Retrying operation.",
            operation_name,
        )

    if last_result is None:
        raise RuntimeError(
            f"{operation_name} produced no result."
        )

    return last_result


def _prepare_temporary_paths(
    request_id: str,
) -> TemporaryFilePaths | VideoProcessingResult:
    """Create request-specific temporary file paths."""

    try:
        return get_temporary_file_paths(
            request_id
        )

    except Exception as exc:
        logger.exception(
            "Temporary file preparation failed"
        )

        error = create_video_processing_error(
            component=COMPONENT_NAME,
            error_code=(
                VideoProcessingErrorCode
                .TEMPORARY_DIRECTORY_FAILED
            ),
            message=(
                "Agent 1 could not prepare temporary "
                f"storage: {exc}"
            ),
            user_message=(
                "Temporary storage for the video analysis "
                "could not be prepared."
            ),
            retryable=False,
        )

        return _create_failure_result(
            request_id=request_id,
            error=error,
        )


def _delete_downloaded_source(
    *,
    request_id: str,
    downloaded_file_path,
) -> None:
    """
    Delete the source media after successful conversion.

    Cleanup failure is logged but does not invalidate the
    successfully converted and validated audio.
    """

    try:
        delete_file(
            request_id=request_id,
            file_path=downloaded_file_path,
        )

    except Exception:
        logger.exception(
            "The downloaded source media could not be "
            "deleted for request %s",
            request_id,
        )


def run_video_processing_agent(
    request: VideoProcessingRequest,
) -> VideoProcessingResult:
    """
    Run the complete Video Processing Agent.

    Processing order:
    1. Validate the Agent 1 request.
    2. Validate and secure the media URL.
    3. Retrieve and validate media metadata.
    4. Prepare request-specific temporary paths.
    5. Download the media or best audio stream.
    6. Extract and normalize audio using FFmpeg.
    7. Validate the normalized audio using ffprobe.
    8. Delete the original downloaded media.
    9. Return the validated normalized-audio result.
    """

    logger.info(
        "Video Processing Agent started"
    )

    try:
        validated_request = (
            VideoProcessingRequest.model_validate(
                request
            )
        )

    except ValidationError as exc:
        request_id = getattr(
            request,
            "request_id",
            "unknown_request",
        )

        error = create_video_processing_error(
            component=COMPONENT_NAME,
            error_code=(
                VideoProcessingErrorCode.INVALID_REQUEST
            ),
            message=(
                "The Video Processing Agent request failed "
                f"Pydantic validation: {exc}"
            ),
            user_message=(
                "The video-processing request is invalid."
            ),
            retryable=False,
        )

        return _create_failure_result(
            request_id=request_id,
            error=error,
        )

    request_id = validated_request.request_id
    settings = get_settings()

    try:
        # Step 1: URL validation and source identification
        url_result = validate_media_url(
            URLValidationRequest(
                video_url=validated_request.video_url,
            )
        )

        if url_result.status != ToolStatus.SUCCESS:
            return _create_failure_result(
                request_id=request_id,
                error=url_result.error,
            )

        if (
            url_result.normalized_url is None
            or url_result.source_type is None
        ):
            return _create_unexpected_failure(
                request_id=request_id,
                message=(
                    "URL validation succeeded without a "
                    "normalized URL or source type."
                ),
            )

        # Step 2: Metadata retrieval with controlled retries
        metadata_result = _run_with_retries(
            operation_name="media_metadata",
            maximum_attempts=(
                settings.maximum_metadata_attempts
            ),
            operation=lambda: get_media_metadata(
                MediaMetadataRequest(
                    media_url=(
                        url_result.normalized_url
                    ),
                    source_type=(
                        url_result.source_type
                    ),
                )
            ),
        )

        if (
            metadata_result.status
            != ToolStatus.SUCCESS
        ):
            return _create_failure_result(
                request_id=request_id,
                error=metadata_result.error,
            )

        # Step 3: Temporary file preparation
        temporary_paths = (
            _prepare_temporary_paths(
                request_id
            )
        )

        if isinstance(
            temporary_paths,
            VideoProcessingResult,
        ):
            return temporary_paths

        # Step 4: Media download with controlled retries
        download_result = _run_with_retries(
            operation_name="media_download",
            maximum_attempts=(
                settings.maximum_download_attempts
            ),
            operation=lambda: download_media(
                MediaDownloadRequest(
                    request_id=request_id,
                    media_url=(
                        url_result.normalized_url
                    ),
                    source_type=(
                        url_result.source_type
                    ),
                    output_directory=(
                        temporary_paths
                        .request_directory
                    ),
                    maximum_size_bytes=(
                        settings
                        .maximum_download_size_bytes
                    ),
                    timeout_seconds=(
                        settings
                        .download_timeout_seconds
                    ),
                )
            ),
        )

        if (
            download_result.status
            != ToolStatus.SUCCESS
        ):
            return _create_failure_result(
                request_id=request_id,
                error=download_result.error,
            )

        downloaded_file_path = (
            download_result.downloaded_file_path
        )

        if downloaded_file_path is None:
            return _create_unexpected_failure(
                request_id=request_id,
                message=(
                    "Media download succeeded without a "
                    "downloaded file path."
                ),
            )

        # Step 5: Conversion and output validation
        #
        # Validation is included inside the conversion retry
        # loop. If ffprobe finds the wrong format, Agent 1
        # repeats the conversion instead of retrying ffprobe
        # against the same invalid file.
        last_conversion_error: (
            VideoProcessingError | None
        ) = None

        last_validation_error: (
            VideoProcessingError | None
        ) = None

        validated_audio_result = None

        for conversion_attempt in range(
            1,
            settings.maximum_conversion_attempts
            + 1,
        ):
            logger.info(
                "Audio conversion attempt %s of %s",
                conversion_attempt,
                settings.maximum_conversion_attempts,
            )

            conversion_result = convert_audio(
                AudioConversionRequest(
                    input_file_path=(
                        downloaded_file_path
                    ),
                    output_file_path=(
                        temporary_paths
                        .normalized_audio_path
                    ),
                    sample_rate_hz=(
                        settings
                        .target_sample_rate_hz
                    ),
                    channels=(
                        settings.target_channels
                    ),
                    codec=(
                        settings.target_audio_codec
                    ),
                    timeout_seconds=(
                        settings
                        .conversion_timeout_seconds
                    ),
                )
            )

            if (
                conversion_result.status
                != ToolStatus.SUCCESS
            ):
                last_conversion_error = (
                    conversion_result.error
                )

                should_retry = bool(
                    last_conversion_error is not None
                    and last_conversion_error.retryable
                    and conversion_attempt
                    < settings
                    .maximum_conversion_attempts
                )

                if should_retry:
                    logger.warning(
                        "Audio conversion failed with a "
                        "retryable error. Retrying."
                    )
                    continue

                return _create_failure_result(
                    request_id=request_id,
                    error=last_conversion_error,
                )

            converted_audio_path = (
                conversion_result.audio_file_path
            )

            if converted_audio_path is None:
                return _create_unexpected_failure(
                    request_id=request_id,
                    message=(
                        "Audio conversion succeeded without "
                        "an output audio path."
                    ),
                )

            validation_result = (
                validate_audio_output(
                    AudioValidationRequest(
                        audio_file_path=(
                            converted_audio_path
                        ),
                        expected_codec=(
                            settings
                            .target_audio_codec
                        ),
                        expected_sample_rate_hz=(
                            settings
                            .target_sample_rate_hz
                        ),
                        expected_channels=(
                            settings.target_channels
                        ),
                        minimum_duration_seconds=(
                            settings
                            .minimum_media_duration_seconds
                        ),
                        maximum_duration_seconds=(
                            settings
                            .maximum_media_duration_seconds
                        ),
                        timeout_seconds=(
                            settings
                            .probe_timeout_seconds
                        ),
                    )
                )
            )

            if (
                validation_result.status
                == ToolStatus.SUCCESS
            ):
                validated_audio_result = (
                    validation_result
                )
                break

            last_validation_error = (
                validation_result.error
            )

            should_retry = bool(
                last_validation_error is not None
                and last_validation_error.retryable
                and conversion_attempt
                < settings.maximum_conversion_attempts
            )

            if should_retry:
                logger.warning(
                    "Audio output validation failed with "
                    "a retryable error. Repeating audio "
                    "conversion."
                )
                continue

            return _create_failure_result(
                request_id=request_id,
                error=last_validation_error,
            )

        if validated_audio_result is None:
            final_error = (
                last_validation_error
                or last_conversion_error
            )

            if final_error is not None:
                return _create_failure_result(
                    request_id=request_id,
                    error=final_error,
                )

            return _create_unexpected_failure(
                request_id=request_id,
                message=(
                    "Audio conversion ended without a "
                    "validated result."
                ),
            )

        # The normalized audio is retained because downstream
        # agents require it. Only the original source is removed.
        _delete_downloaded_source(
            request_id=request_id,
            downloaded_file_path=(
                downloaded_file_path
            ),
        )

        logger.info(
            "Video Processing Agent completed successfully "
            "for request %s",
            request_id,
        )

        return VideoProcessingResult(
            status=ToolStatus.SUCCESS,
            request_id=request_id,
            source_type=url_result.source_type,
            source_id=metadata_result.source_id,
            source_url=url_result.normalized_url,
            audio_path=(
                validated_audio_result
                .audio_file_path
            ),
            duration_seconds=(
                validated_audio_result
                .duration_seconds
            ),
            sample_rate_hz=(
                validated_audio_result
                .sample_rate_hz
            ),
            channels=(
                validated_audio_result.channels
            ),
            codec=validated_audio_result.codec,
            file_size_bytes=(
                validated_audio_result
                .file_size_bytes
            ),
        )

    except Exception as exc:
        logger.exception(
            "Unexpected Video Processing Agent failure"
        )

        return _create_unexpected_failure(
            request_id=request_id,
            message=(
                "Unexpected Video Processing Agent "
                f"failure: {exc}"
            ),
        )