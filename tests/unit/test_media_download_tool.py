from pathlib import Path
from typing import Any

import httpx
import pytest
from yt_dlp.utils import DownloadError

from models.video_models import (
    MediaDownloadRequest,
    MediaSourceType,
    ToolStatus,
)
from tools.video import media_download_tool


def _create_request(
    *,
    output_directory: Path,
    source_type: MediaSourceType = (
        MediaSourceType.YOUTUBE
    ),
    media_url: str = (
        "https://www.youtube.com/watch?v=test123"
    ),
    maximum_size_bytes: int = 10_000_000,
    timeout_seconds: int = 30,
) -> MediaDownloadRequest:
    """Create a valid Media Download Tool request."""

    return MediaDownloadRequest(
        request_id="request_123",
        media_url=media_url,
        source_type=source_type,
        output_directory=output_directory,
        maximum_size_bytes=maximum_size_bytes,
        timeout_seconds=timeout_seconds,
    )


def _allow_test_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Replace temporary-path validation for isolated unit tests.

    Temporary-path security is tested separately in tests for
    temporary_file_service.py.
    """

    monkeypatch.setattr(
        media_download_tool,
        "validate_temporary_path",
        lambda path: Path(path).resolve(),
    )

    monkeypatch.setattr(
        media_download_tool,
        "validate_request_file_path",
        lambda request_id, file_path: (
            Path(file_path).resolve()
        ),
    )


def test_youtube_audio_download_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A valid yt-dlp audio download should return success."""

    _allow_test_paths(monkeypatch)

    downloaded_file = (
        tmp_path / "source_media.webm"
    )

    class FakeYoutubeDL:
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
            assert download is True

            downloaded_file.write_bytes(
                b"valid audio content"
            )

            return {
                "id": "test123",
                "requested_downloads": [
                    {
                        "filepath": str(
                            downloaded_file
                        ),
                    }
                ],
            }

    monkeypatch.setattr(
        media_download_tool,
        "YoutubeDL",
        FakeYoutubeDL,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
        )
    )

    assert result.status == ToolStatus.SUCCESS
    assert result.downloaded_file_path == (
        downloaded_file.resolve()
    )
    assert result.file_size_bytes == len(
        b"valid audio content"
    )
    assert result.media_extension == ".webm"
    assert result.error is None


def test_loom_audio_download_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Loom should use the same yt-dlp download path."""

    _allow_test_paths(monkeypatch)

    downloaded_file = (
        tmp_path / "source_media.m4a"
    )

    class FakeYoutubeDL:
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
            downloaded_file.write_bytes(
                b"loom audio"
            )

            return {
                "requested_downloads": [
                    {
                        "filepath": str(
                            downloaded_file
                        ),
                    }
                ],
            }

    monkeypatch.setattr(
        media_download_tool,
        "YoutubeDL",
        FakeYoutubeDL,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
            source_type=MediaSourceType.LOOM,
            media_url=(
                "https://www.loom.com/share/test123"
            ),
        )
    )

    assert result.status == ToolStatus.SUCCESS
    assert result.media_extension == ".m4a"
    assert result.error is None


def test_yt_dlp_download_selects_audio_only_format(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """yt-dlp must be configured for best available audio."""

    _allow_test_paths(monkeypatch)

    captured_options: dict[str, Any] = {}
    downloaded_file = (
        tmp_path / "source_media.webm"
    )

    class FakeYoutubeDL:
        def __init__(
            self,
            options: dict[str, Any],
        ) -> None:
            captured_options.update(options)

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
            downloaded_file.write_bytes(
                b"audio"
            )

            return {
                "filepath": str(downloaded_file),
            }

    monkeypatch.setattr(
        media_download_tool,
        "YoutubeDL",
        FakeYoutubeDL,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
        )
    )

    assert result.status == ToolStatus.SUCCESS
    assert captured_options["format"] == (
        "bestaudio/best"
    )
    assert captured_options["noplaylist"] is True
    assert captured_options["retries"] == 0


def test_downloaded_file_missing_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing output after yt-dlp execution should be retryable."""

    _allow_test_paths(monkeypatch)

    class FakeYoutubeDL:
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
            return {
                "id": "test123",
            }

    monkeypatch.setattr(
        media_download_tool,
        "YoutubeDL",
        FakeYoutubeDL,
    )

    monkeypatch.setattr(
        media_download_tool,
        "find_downloaded_media",
        lambda request_id: None,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
        )
    )

    assert result.status == ToolStatus.RETRYABLE_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "DOWNLOADED_FILE_MISSING"
    )
    assert result.error.retryable is True


def test_empty_downloaded_file_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An empty downloaded file should be removed and retried."""

    _allow_test_paths(monkeypatch)

    downloaded_file = (
        tmp_path / "source_media.webm"
    )
    downloaded_file.touch()

    request = _create_request(
        output_directory=tmp_path,
    )

    result = (
        media_download_tool
        ._validate_downloaded_file(
            request=request,
            file_path=downloaded_file,
        )
    )

    assert result.status == ToolStatus.RETRYABLE_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "DOWNLOADED_FILE_EMPTY"
    )
    assert result.error.retryable is True
    assert downloaded_file.exists() is False


def test_downloaded_file_above_limit_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A file larger than the configured limit must fail."""

    _allow_test_paths(monkeypatch)

    downloaded_file = (
        tmp_path / "source_media.webm"
    )
    downloaded_file.write_bytes(
        b"1234567890"
    )

    request = _create_request(
        output_directory=tmp_path,
        maximum_size_bytes=5,
    )

    result = (
        media_download_tool
        ._validate_downloaded_file(
            request=request,
            file_path=downloaded_file,
        )
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "DOWNLOAD_SIZE_EXCEEDED"
    )
    assert result.error.retryable is False
    assert downloaded_file.exists() is False


def test_private_yt_dlp_media_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Private media should not be retried."""

    _allow_test_paths(monkeypatch)

    class PrivateVideoYoutubeDL:
        def __init__(
            self,
            options: dict[str, Any],
        ) -> None:
            self.options = options

        def __enter__(
            self,
        ) -> "PrivateVideoYoutubeDL":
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
            raise DownloadError(
                "ERROR: This video is private"
            )

    monkeypatch.setattr(
        media_download_tool,
        "YoutubeDL",
        PrivateVideoYoutubeDL,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
        )
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == "PRIVATE_MEDIA"
    assert result.error.retryable is False


def test_temporary_yt_dlp_failure_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Temporary server errors should permit a retry."""

    _allow_test_paths(monkeypatch)

    class TemporaryFailureYoutubeDL:
        def __init__(
            self,
            options: dict[str, Any],
        ) -> None:
            self.options = options

        def __enter__(
            self,
        ) -> "TemporaryFailureYoutubeDL":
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
            raise DownloadError(
                "ERROR: HTTP Error 503: "
                "Service Unavailable"
            )

    monkeypatch.setattr(
        media_download_tool,
        "YoutubeDL",
        TemporaryFailureYoutubeDL,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
        )
    )

    assert result.status == ToolStatus.RETRYABLE_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "DOWNLOAD_FAILED"
    )
    assert result.error.retryable is True


def test_yt_dlp_timeout_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A yt-dlp timeout should return retryable failure."""

    _allow_test_paths(monkeypatch)

    class TimeoutYoutubeDL:
        def __init__(
            self,
            options: dict[str, Any],
        ) -> None:
            self.options = options

        def __enter__(
            self,
        ) -> "TimeoutYoutubeDL":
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
            raise DownloadError(
                "ERROR: The operation timed out"
            )

    monkeypatch.setattr(
        media_download_tool,
        "YoutubeDL",
        TimeoutYoutubeDL,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
        )
    )

    assert result.status == ToolStatus.RETRYABLE_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "DOWNLOAD_TIMEOUT"
    )
    assert result.error.retryable is True


def test_progress_hook_rejects_oversized_download() -> None:
    """The yt-dlp progress hook must enforce size limits."""

    hook = media_download_tool._build_progress_hook(
        maximum_size_bytes=100,
        timeout_seconds=30,
        started_at=(
            media_download_tool.time.monotonic()
        ),
    )

    with pytest.raises(
        media_download_tool.DownloadSizeExceededError
    ):
        hook(
            {
                "status": "downloading",
                "downloaded_bytes": 101,
            }
        )


def test_progress_hook_rejects_reported_total_size() -> None:
    """A reported total size above the limit must fail early."""

    hook = media_download_tool._build_progress_hook(
        maximum_size_bytes=100,
        timeout_seconds=30,
        started_at=(
            media_download_tool.time.monotonic()
        ),
    )

    with pytest.raises(
        media_download_tool.DownloadSizeExceededError
    ):
        hook(
            {
                "status": "downloading",
                "downloaded_bytes": 10,
                "total_bytes": 500,
            }
        )


def test_direct_mp4_download_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A valid direct MP4 stream should be saved successfully."""

    _allow_test_paths(monkeypatch)

    media_content = b"direct mp4 content"

    def request_handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={
                "Content-Type": "video/mp4",
                "Content-Length": str(
                    len(media_content)
                ),
            },
            content=media_content,
            request=request,
        )

    transport = httpx.MockTransport(
        request_handler
    )

    original_client = httpx.Client

    def fake_client(
        *args: Any,
        **kwargs: Any,
    ) -> httpx.Client:
        kwargs["transport"] = transport

        return original_client(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        media_download_tool.httpx,
        "Client",
        fake_client,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
            source_type=(
                MediaSourceType.DIRECT_MP4
            ),
            media_url=(
                "https://media.example.com/video.mp4"
            ),
        )
    )

    assert result.status == ToolStatus.SUCCESS
    assert result.downloaded_file_path is not None
    assert result.downloaded_file_path.exists()
    assert (
        result.downloaded_file_path.read_bytes()
        == media_content
    )
    assert result.file_size_bytes == len(
        media_content
    )
    assert result.media_extension == ".mp4"
    assert result.error is None


def test_direct_mp4_content_length_above_limit_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An oversized direct MP4 should fail before streaming."""

    _allow_test_paths(monkeypatch)

    def request_handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={
                "Content-Type": "video/mp4",
                "Content-Length": "5000",
            },
            content=b"",
            request=request,
        )

    transport = httpx.MockTransport(
        request_handler
    )

    original_client = httpx.Client

    def fake_client(
        *args: Any,
        **kwargs: Any,
    ) -> httpx.Client:
        kwargs["transport"] = transport

        return original_client(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        media_download_tool.httpx,
        "Client",
        fake_client,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
            source_type=(
                MediaSourceType.DIRECT_MP4
            ),
            media_url=(
                "https://media.example.com/video.mp4"
            ),
            maximum_size_bytes=100,
        )
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "DOWNLOAD_SIZE_EXCEEDED"
    )


def test_direct_mp4_unsupported_content_type_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A direct URL returning HTML must be rejected."""

    _allow_test_paths(monkeypatch)

    def request_handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={
                "Content-Type": "text/html",
            },
            content=b"<html>not media</html>",
            request=request,
        )

    transport = httpx.MockTransport(
        request_handler
    )

    original_client = httpx.Client

    def fake_client(
        *args: Any,
        **kwargs: Any,
    ) -> httpx.Client:
        kwargs["transport"] = transport

        return original_client(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        media_download_tool.httpx,
        "Client",
        fake_client,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
            source_type=(
                MediaSourceType.DIRECT_MP4
            ),
            media_url=(
                "https://media.example.com/video.mp4"
            ),
        )
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "UNSUPPORTED_MEDIA_TYPE"
    )


def test_direct_mp4_redirect_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The downloader must not follow an unvalidated redirect."""

    _allow_test_paths(monkeypatch)

    def request_handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=302,
            headers={
                "Location": (
                    "https://other.example.com/video.mp4"
                ),
            },
            request=request,
        )

    transport = httpx.MockTransport(
        request_handler
    )

    original_client = httpx.Client

    def fake_client(
        *args: Any,
        **kwargs: Any,
    ) -> httpx.Client:
        kwargs["transport"] = transport

        return original_client(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        media_download_tool.httpx,
        "Client",
        fake_client,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
            source_type=(
                MediaSourceType.DIRECT_MP4
            ),
            media_url=(
                "https://media.example.com/video.mp4"
            ),
        )
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "UNSAFE_REDIRECT"
    )


def test_direct_mp4_server_error_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A direct-media HTTP 503 should be retryable."""

    _allow_test_paths(monkeypatch)

    def request_handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=503,
            request=request,
        )

    transport = httpx.MockTransport(
        request_handler
    )

    original_client = httpx.Client

    def fake_client(
        *args: Any,
        **kwargs: Any,
    ) -> httpx.Client:
        kwargs["transport"] = transport

        return original_client(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        media_download_tool.httpx,
        "Client",
        fake_client,
    )

    result = media_download_tool.download_media(
        _create_request(
            output_directory=tmp_path,
            source_type=(
                MediaSourceType.DIRECT_MP4
            ),
            media_url=(
                "https://media.example.com/video.mp4"
            ),
        )
    )

    assert result.status == ToolStatus.RETRYABLE_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "DOWNLOAD_FAILED"
    )
    assert result.error.retryable is True

