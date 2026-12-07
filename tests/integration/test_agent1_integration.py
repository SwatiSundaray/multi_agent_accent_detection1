import shutil
from pathlib import Path
from uuid import uuid4

import pytest
import truststore


truststore.inject_into_ssl()


from agents.video_processing_agent import (
    run_video_processing_agent,
)
from models.video_models import (
    ToolStatus,
    VideoProcessingRequest,
)
from services.temporary_file_service import (
    cleanup_request_directory,
)


def _get_test_video_url() -> str:
    """Return the public URL used for Agent 1 integration testing."""

    return (
        "https://www.youtube.com/watch?v=ppf9j8x0LA8"
    )


def _check_system_dependencies() -> None:
    """Skip the test when FFmpeg dependencies are unavailable."""

    missing_dependencies: list[str] = []

    if shutil.which("ffmpeg") is None:
        missing_dependencies.append("ffmpeg")

    if shutil.which("ffprobe") is None:
        missing_dependencies.append("ffprobe")

    if missing_dependencies:
        pytest.skip(
            "Missing required system dependencies: "
            f"{', '.join(missing_dependencies)}."
        )


@pytest.mark.integration
def test_real_video_processing_agent() -> None:
    """
    Process one real public video through Agent 1.

    This test performs real network and file operations.
    """

    _check_system_dependencies()

    video_url = _get_test_video_url()

    request_id = (
        f"integration_{uuid4().hex}"
    )

    request = VideoProcessingRequest(
        request_id=request_id,
        video_url=video_url,
    )

    try:
        result = run_video_processing_agent(
            request
        )

        if result.status != ToolStatus.SUCCESS.value:
            error_details = (
                result.error.model_dump(mode="json")
                if result.error is not None
                else None
            )

            pytest.fail(
                "Agent 1 integration test failed.\n"
                f"Status: {result.status}\n"
                f"Error: {error_details}"
            )

        assert result.status == ToolStatus.SUCCESS.value
        assert result.request_id == request_id
        assert result.source_type in {
            "youtube",
            "loom",
            "direct_mp4",
        }
        assert result.source_url is not None

        assert result.audio_path is not None

        audio_path = Path(
            result.audio_path
        )

        assert audio_path.exists()
        assert audio_path.is_file()
        assert audio_path.suffix.lower() == ".wav"
        assert audio_path.stat().st_size > 0

        assert result.file_size_bytes is not None
        assert result.file_size_bytes > 0
        assert (
            result.file_size_bytes
            == audio_path.stat().st_size
        )

        assert result.codec == "pcm_s16le"
        assert result.sample_rate_hz == 16000
        assert result.channels == 1

        assert result.duration_seconds is not None
        assert result.duration_seconds >= 10
        assert result.duration_seconds <= 900

        assert result.error is None

        # Agent 1 should remove the downloaded source after
        # successfully creating normalized_audio.wav.
        request_directory = audio_path.parent

        remaining_source_files = [
            file_path
            for file_path in request_directory.glob(
                "source_media.*"
            )
            if file_path.is_file()
        ]

        assert remaining_source_files == []

    finally:
        # cleanup_request_directory(
        #     request_id
        # )
        print(
        f"Test audio retained for inspection: "
        f"storage/temp/{request_id}/normalized_audio.wav"
        )