import socket

import pytest

from models.video_models import (
    MediaSourceType,
    ToolStatus,
    URLValidationRequest,
    URLValidationResult,
)
from tools.video import url_validation_tool


def test_valid_youtube_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid public YouTube URL should succeed."""

    submitted_url = (
        "https://www.youtube.com/watch?v=test123"
    )

    monkeypatch.setattr(
        url_validation_tool,
        "_validate_redirect_chain",
        lambda url: (
            submitted_url,
            "www.youtube.com",
            ["142.250.183.206"],
            [],
        ),
    )

    result = url_validation_tool.validate_media_url(
        URLValidationRequest(
            video_url=submitted_url,
        )
    )

    assert result.status == ToolStatus.SUCCESS
    assert result.source_type == MediaSourceType.YOUTUBE
    assert result.normalized_url == submitted_url
    assert result.hostname == "www.youtube.com"
    assert result.resolved_ip_addresses == [
        "142.250.183.206"
    ]
    assert result.redirect_chain == []
    assert result.error is None


def test_valid_loom_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid public Loom URL should succeed."""

    submitted_url = (
        "https://www.loom.com/share/test-video-id"
    )

    monkeypatch.setattr(
        url_validation_tool,
        "_validate_redirect_chain",
        lambda url: (
            submitted_url,
            "www.loom.com",
            ["104.18.35.48"],
            [],
        ),
    )

    result = url_validation_tool.validate_media_url(
        URLValidationRequest(
            video_url=submitted_url,
        )
    )

    assert result.status == ToolStatus.SUCCESS
    assert result.source_type == MediaSourceType.LOOM
    assert result.hostname == "www.loom.com"
    assert result.error is None


def test_valid_direct_mp4_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A direct public MP4 URL should succeed."""

    submitted_url = (
        "https://media.example.com/videos/sample.mp4"
    )

    monkeypatch.setattr(
        url_validation_tool,
        "_validate_redirect_chain",
        lambda url: (
            submitted_url,
            "media.example.com",
            ["93.184.216.34"],
            [],
        ),
    )

    result = url_validation_tool.validate_media_url(
        URLValidationRequest(
            video_url=submitted_url,
        )
    )

    assert result.status == ToolStatus.SUCCESS
    assert (
        result.source_type
        == MediaSourceType.DIRECT_MP4
    )
    assert result.hostname == "media.example.com"
    assert result.error is None


@pytest.mark.parametrize(
    "unsupported_url",
    [
        "https://example.com/video",
        "https://example.com/video.mov",
        "https://example.com/video.mkv",
        "https://example.com/video.webm",
    ],
)
def test_unsupported_source_is_rejected(
    unsupported_url: str,
) -> None:
    """Unsupported sites and file types should be rejected."""

    result = url_validation_tool.validate_media_url(
        URLValidationRequest(
            video_url=unsupported_url,
        )
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "UNSUPPORTED_SOURCE"
    )
    assert result.error.retryable is False


def test_url_with_embedded_credentials_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """URLs containing credentials must be rejected."""

    submitted_url = (
        "https://username:password@example.com/video.mp4"
    )

    result = (
        url_validation_tool._validate_url_structure(
            submitted_url
        )
    )

    assert isinstance(
        result,
        URLValidationResult,
    )
    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "EMBEDDED_CREDENTIALS"
    )


def test_unsupported_port_is_rejected() -> None:
    """Only configured HTTP and HTTPS ports are allowed."""

    submitted_url = (
        "https://example.com:8080/video.mp4"
    )

    result = (
        url_validation_tool._validate_url_structure(
            submitted_url
        )
    )

    assert isinstance(
        result,
        URLValidationResult,
    )
    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "UNSUPPORTED_PORT"
    )


@pytest.mark.parametrize(
    "unsafe_hostname",
    [
        "127.0.0.1",
        "10.0.0.15",
        "192.168.1.10",
        "169.254.169.254",
        "::1",
    ],
)
def test_direct_unsafe_ip_is_rejected(
    unsafe_hostname: str,
) -> None:
    """Private, loopback and link-local IPs are blocked."""

    result = (
        url_validation_tool
        ._resolve_and_validate_host(
            hostname=unsafe_hostname,
            port=443,
        )
    )

    assert isinstance(
        result,
        URLValidationResult,
    )
    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "UNSAFE_DESTINATION"
    )
    assert result.error.retryable is False


def test_hostname_resolving_to_private_ip_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A public-looking hostname resolving privately is blocked."""

    def fake_getaddrinfo(
        host: str,
        port: int,
        type: int,
    ) -> list:
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("192.168.1.25", port),
            )
        ]

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        fake_getaddrinfo,
    )

    result = (
        url_validation_tool
        ._resolve_and_validate_host(
            hostname="media.example.com",
            port=443,
        )
    )

    assert isinstance(
        result,
        URLValidationResult,
    )
    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "UNSAFE_DESTINATION"
    )


def test_public_dns_resolution_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hostname resolving only to public IPs should pass."""

    def fake_getaddrinfo(
        host: str,
        port: int,
        type: int,
    ) -> list:
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("93.184.216.34", port),
            )
        ]

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        fake_getaddrinfo,
    )

    result = (
        url_validation_tool
        ._resolve_and_validate_host(
            hostname="media.example.com",
            port=443,
        )
    )

    assert result == ["93.184.216.34"]


def test_dns_resolution_failure_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Temporary DNS resolution failure should be retryable."""

    def fake_getaddrinfo(
        host: str,
        port: int,
        type: int,
    ) -> list:
        raise socket.gaierror(
            "Temporary DNS resolution failure"
        )

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        fake_getaddrinfo,
    )

    result = (
        url_validation_tool
        ._resolve_and_validate_host(
            hostname="media.example.com",
            port=443,
        )
    )

    assert isinstance(
        result,
        URLValidationResult,
    )
    assert result.status == ToolStatus.RETRYABLE_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "HOST_RESOLUTION_FAILED"
    )
    assert result.error.retryable is True


def test_unsafe_redirect_result_is_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unsafe redirect should cause terminal failure."""

    submitted_url = (
        "https://media.example.com/video.mp4"
    )

    unsafe_result = URLValidationResult(
        status=ToolStatus.TERMINAL_FAILURE,
        error=(
            url_validation_tool
            .create_video_processing_error(
                component="url_validation_tool",
                error_code=(
                    url_validation_tool
                    .VideoProcessingErrorCode
                    .UNSAFE_REDIRECT
                ),
                message=(
                    "Redirect destination is unsafe."
                ),
                user_message=(
                    "The URL redirected to an unsafe "
                    "destination."
                ),
                retryable=False,
            )
        ),
    )

    monkeypatch.setattr(
        url_validation_tool,
        "_validate_redirect_chain",
        lambda url: unsafe_result,
    )

    result = url_validation_tool.validate_media_url(
        URLValidationRequest(
            video_url=submitted_url,
        )
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "UNSAFE_REDIRECT"
    )


def test_redirect_to_different_source_type_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """YouTube must not unexpectedly redirect to direct MP4."""

    submitted_url = (
        "https://www.youtube.com/watch?v=test123"
    )

    redirected_url = (
        "https://media.example.com/video.mp4"
    )

    monkeypatch.setattr(
        url_validation_tool,
        "_validate_redirect_chain",
        lambda url: (
            redirected_url,
            "media.example.com",
            ["93.184.216.34"],
            [redirected_url],
        ),
    )

    result = url_validation_tool.validate_media_url(
        URLValidationRequest(
            video_url=submitted_url,
        )
    )

    assert result.status == ToolStatus.TERMINAL_FAILURE
    assert result.error is not None
    assert result.error.error_code == (
        "UNSAFE_REDIRECT"
    )