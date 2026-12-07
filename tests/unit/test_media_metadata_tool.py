from typing import Any

import pytest
from yt_dlp.utils import DownloadError

from models.video_models import (
    MediaMetadataRequest,
    MediaSourceType,
    ToolStatus,
)
from tools.video import media_metadata_tool


VALID_VIDEO_METADATA: dict[str, Any] = {
    "_type": "video",
    "id": "test_video_123",
    "title": "Public Accent Test Video",
    "duration": 120.5,
    "webpage_url": (
        "https://www.youtube.com/watch?v=test_video_123"
    ),
    "is_live": False,
    "live_status": "not_live",
    "formats": [
        {
            "format_id": "audio_low",
            "ext": "m4a",
            "acodec": "mp4a.40.2",
            "vcodec": "none",
            "abr": 64,
            "filesize": 1_000_000,
        },
        {
            "format_id": "audio_high",
            "ext": "webm",
            "acodec": "opus",
            "vcodec": "none",
            "abr": 128,
            "filesize": 2_000_000,
        },
        {
            "format_id": "video_audio",
            "ext": "mp4",
            "acodec": "mp4a.40.2",
            "vcodec": "avc1",
            "abr": 96,
            "filesize": 8_000_000,
        },
    ],
}


class FakeYoutubeDL:
    """Mock yt-dlp downloader returning controlled metadata."""

    metadata: dict[str, Any] = VALID_VIDEO_METADATA

    def __init__(
        self,
        options: dict[str, Any],
    ) -> None:
        self.options = options

    def __enter__(self) -> "FakeYoutubeDL":
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: object | None,
    ) -> None:
        return None

    def extract_info(
        self,
        url: str,
        download: bool,
    ) -> dict[str, Any]:
        assert download is False

        return self.metadata


def _mock_metadata(
    monkeypatch: pytest.MonkeyPatch,
    metadata: dict[str, Any],
) -> None:
    """Configure FakeYoutubeDL with metadata for one test."""

    FakeYoutubeDL.metadata = metadata

    monkeypatch.setattr(
        media_metadata_tool,
        "YoutubeDL",
        FakeYoutubeDL,
    )


def _create_request() -> MediaMetadataRequest:
    """Return a valid metadata request."""

    return MediaMetadataRequest(
        media_url=(
            "https://www.youtube.com/"
            "watch?v=test_video_123"
        ),
        source_type=MediaSourceType.YOUTUBE,
    )


def test_valid_video_metadata_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid non-live media with audio should succeed."""

    _mock_metadata(
        monkeypatch=monkeypatch,
        metadata=VALID_VIDEO_METADATA,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.SUCCESS
    assert result.source_type == MediaSourceType.YOUTUBE
    assert result.source_id == "test_video_123"
    assert result.title == "Public Accent Test Video"
    assert result.duration_seconds == 120.5
    assert result.has_audio is True
    assert result.is_playlist is False
    assert result.is_live is False
    assert result.error is None


def test_best_audio_only_format_is_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The highest-bitrate audio-only format should be selected.

    The combined video/audio format must not be preferred while
    an audio-only format is available.
    """

    _mock_metadata(
        monkeypatch=monkeypatch,
        metadata=VALID_VIDEO_METADATA,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.SUCCESS
    assert result.audio_format_id == "audio_high"
    assert result.audio_extension == "webm"
    assert result.estimated_size_bytes == 2_000_000


def test_playlist_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Playlist URLs should produce terminal failure."""

    playlist_metadata = {
        "_type": "playlist",
        "id": "playlist_123",
        "title": "Test Playlist",
        "entries": [
            {
                "id": "video_1",
            }
        ],
    }

    _mock_metadata(
        monkeypatch=monkeypatch,
        metadata=playlist_metadata,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "PLAYLIST_NOT_SUPPORTED"
    )
    assert result.error.retryable is False


@pytest.mark.parametrize(
    "live_metadata",
    [
        {
            **VALID_VIDEO_METADATA,
            "is_live": True,
        },
        {
            **VALID_VIDEO_METADATA,
            "live_status": "is_live",
        },
        {
            **VALID_VIDEO_METADATA,
            "live_status": "is_upcoming",
        },
    ],
)
def test_live_or_upcoming_media_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    live_metadata: dict[str, Any],
) -> None:
    """Live and upcoming streams should be rejected."""

    _mock_metadata(
        monkeypatch=monkeypatch,
        metadata=live_metadata,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "LIVE_STREAM_NOT_SUPPORTED"
    )
    assert result.error.retryable is False


def test_unknown_duration_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Media with no valid duration should be rejected."""

    metadata = {
        **VALID_VIDEO_METADATA,
        "duration": None,
    }

    _mock_metadata(
        monkeypatch=monkeypatch,
        metadata=metadata,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "MEDIA_DURATION_UNKNOWN"
    )


def test_media_below_minimum_duration_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Media shorter than the configured minimum should fail."""

    metadata = {
        **VALID_VIDEO_METADATA,
        "duration": 5.0,
    }

    _mock_metadata(
        monkeypatch=monkeypatch,
        metadata=metadata,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == "MEDIA_TOO_SHORT"
    assert result.error.retryable is False


def test_media_above_maximum_duration_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Media longer than the configured maximum should fail."""

    metadata = {
        **VALID_VIDEO_METADATA,
        "duration": 1000.0,
    }

    _mock_metadata(
        monkeypatch=monkeypatch,
        metadata=metadata,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == "MEDIA_TOO_LONG"
    assert result.error.retryable is False


def test_media_without_audio_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Video-only media should be rejected."""

    metadata = {
        **VALID_VIDEO_METADATA,
        "formats": [
            {
                "format_id": "video_only",
                "ext": "mp4",
                "acodec": "none",
                "vcodec": "avc1",
                "filesize": 5_000_000,
            }
        ],
    }

    _mock_metadata(
        monkeypatch=monkeypatch,
        metadata=metadata,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == "NO_AUDIO_STREAM"
    assert result.error.retryable is False


def test_estimated_size_above_limit_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized audio should be rejected before downloading."""

    oversized_audio_bytes = 600 * 1024 * 1024

    metadata = {
        **VALID_VIDEO_METADATA,
        "formats": [
            {
                "format_id": "oversized_audio",
                "ext": "webm",
                "acodec": "opus",
                "vcodec": "none",
                "abr": 128,
                "filesize": oversized_audio_bytes,
            }
        ],
    }

    _mock_metadata(
        monkeypatch=monkeypatch,
        metadata=metadata,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "DOWNLOAD_SIZE_EXCEEDED"
    )
    assert result.error.retryable is False


def test_missing_size_metadata_is_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Missing size metadata should not fail metadata extraction.

    The Download Tool will enforce the actual size while
    downloading.
    """

    metadata = {
        **VALID_VIDEO_METADATA,
        "formats": [
            {
                "format_id": "audio_unknown_size",
                "ext": "webm",
                "acodec": "opus",
                "vcodec": "none",
                "abr": 128,
                "filesize": None,
                "filesize_approx": None,
            }
        ],
    }

    _mock_metadata(
        monkeypatch=monkeypatch,
        metadata=metadata,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.SUCCESS
    assert result.estimated_size_bytes is None
    assert result.audio_format_id == "audio_unknown_size"


def test_private_media_error_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Private media errors should not be retried."""

    class PrivateVideoYoutubeDL(FakeYoutubeDL):
        def extract_info(
            self,
            url: str,
            download: bool,
        ) -> dict[str, Any]:
            raise DownloadError(
                "ERROR: This video is private"
            )

    monkeypatch.setattr(
        media_metadata_tool,
        "YoutubeDL",
        PrivateVideoYoutubeDL,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == "PRIVATE_MEDIA"
    assert result.error.retryable is False


def test_temporary_metadata_failure_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Temporary network errors should permit an agent retry."""

    class TimeoutYoutubeDL(FakeYoutubeDL):
        def extract_info(
            self,
            url: str,
            download: bool,
        ) -> dict[str, Any]:
            raise DownloadError(
                "ERROR: Unable to download webpage: "
                "The operation timed out"
            )

    monkeypatch.setattr(
        media_metadata_tool,
        "YoutubeDL",
        TimeoutYoutubeDL,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.RETRYABLE_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "METADATA_EXTRACTION_FAILED"
    )
    assert result.error.retryable is True


def test_unsupported_url_error_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unsupported yt-dlp source should not be retried."""

    class UnsupportedYoutubeDL(FakeYoutubeDL):
        def extract_info(
            self,
            url: str,
            download: bool,
        ) -> dict[str, Any]:
            raise DownloadError(
                "ERROR: Unsupported URL"
            )

    monkeypatch.setattr(
        media_metadata_tool,
        "YoutubeDL",
        UnsupportedYoutubeDL,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "UNSUPPORTED_SOURCE"
    )
    assert result.error.retryable is False


def test_unexpected_metadata_type_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """yt-dlp must return a metadata dictionary."""

    class InvalidMetadataYoutubeDL(FakeYoutubeDL):
        def extract_info(
            self,
            url: str,
            download: bool,
        ) -> Any:
            return ["invalid", "metadata"]

    monkeypatch.setattr(
        media_metadata_tool,
        "YoutubeDL",
        InvalidMetadataYoutubeDL,
    )

    result = media_metadata_tool.get_media_metadata(
        _create_request()
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "METADATA_EXTRACTION_FAILED"
    )