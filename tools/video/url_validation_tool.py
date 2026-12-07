import ipaddress
import logging
import socket
from pathlib import PurePosixPath
from urllib.parse import urljoin, urlparse, urlunparse

import httpx
from pydantic import ValidationError

from config.settings import get_settings
from models.error_models import (
    VideoProcessingErrorCode,
    create_video_processing_error,
)
from models.video_models import (
    MediaSourceType,
    ToolStatus,
    URLValidationRequest,
    URLValidationResult,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "url_validation_tool"

REDIRECT_STATUS_CODES = {
    301,
    302,
    303,
    307,
    308,
}


def _failure_result(
    *,
    error_code: VideoProcessingErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict | None = None,
) -> URLValidationResult:
    """Create a consistent URL-validation failure result."""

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

    return URLValidationResult(
        status=status,
        error=error,
    )


def _normalize_hostname(
    hostname: str | None,
) -> str:
    """Normalize a hostname for safe comparison."""

    if not hostname:
        return ""

    return hostname.strip().lower().rstrip(".")


def _normalize_url(
    url: str,
) -> str:
    """Normalize the URL without changing its resource path."""

    parsed = urlparse(url)

    normalized_scheme = parsed.scheme.lower()
    normalized_hostname = _normalize_hostname(
        parsed.hostname
    )

    if not normalized_hostname:
        return url

    try:
        normalized_hostname = normalized_hostname.encode(
            "idna"
        ).decode("ascii")
    except UnicodeError:
        return url

    netloc = normalized_hostname

    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"

    normalized = parsed._replace(
        scheme=normalized_scheme,
        netloc=netloc,
        fragment="",
    )

    return urlunparse(normalized)


def _identify_source_type(
    url: str,
) -> MediaSourceType | None:
    """Identify whether the URL is YouTube, Loom, or direct MP4."""

    settings = get_settings()
    parsed = urlparse(url)

    hostname = _normalize_hostname(
        parsed.hostname
    )

    if hostname in settings.youtube_hosts:
        return MediaSourceType.YOUTUBE

    if hostname in settings.loom_hosts:
        return MediaSourceType.LOOM

    path_suffix = PurePosixPath(
        parsed.path
    ).suffix.lower()

    if (
        path_suffix
        in settings.allowed_direct_media_extensions
    ):
        return MediaSourceType.DIRECT_MP4

    return None


def _validate_url_structure(
    url: str,
) -> tuple[
    str,
    str,
    int,
] | URLValidationResult:
    """
    Validate the URL structure.

    Returns normalized URL, hostname, and effective port
    when successful.
    """

    settings = get_settings()

    try:
        parsed = urlparse(url)

        scheme = parsed.scheme.lower()
        hostname = _normalize_hostname(
            parsed.hostname
        )

        if scheme not in settings.allowed_url_schemes:
            return _failure_result(
                error_code=(
                    VideoProcessingErrorCode
                    .UNSUPPORTED_URL_SCHEME
                ),
                message=(
                    f"Unsupported URL scheme: "
                    f"{scheme or 'missing'}."
                ),
                user_message=(
                    "Only HTTP and HTTPS video URLs "
                    "are supported."
                ),
            )

        if not hostname:
            return _failure_result(
                error_code=(
                    VideoProcessingErrorCode.INVALID_URL
                ),
                message=(
                    "The submitted URL does not contain "
                    "a valid hostname."
                ),
                user_message=(
                    "The submitted video URL is invalid."
                ),
            )

        if parsed.username or parsed.password:
            return _failure_result(
                error_code=(
                    VideoProcessingErrorCode
                    .EMBEDDED_CREDENTIALS
                ),
                message=(
                    "The submitted URL contains embedded "
                    "credentials."
                ),
                user_message=(
                    "URLs containing usernames or "
                    "passwords are not allowed."
                ),
            )

        try:
            configured_port = parsed.port
        except ValueError as exc:
            return _failure_result(
                error_code=(
                    VideoProcessingErrorCode
                    .UNSUPPORTED_PORT
                ),
                message=(
                    "The submitted URL contains an invalid "
                    f"port: {exc}"
                ),
                user_message=(
                    "The submitted URL contains an invalid "
                    "network port."
                ),
            )

        effective_port = (
            configured_port
            if configured_port is not None
            else 443
            if scheme == "https"
            else 80
        )

        if (
            effective_port
            not in settings.allowed_url_ports
        ):
            return _failure_result(
                error_code=(
                    VideoProcessingErrorCode
                    .UNSUPPORTED_PORT
                ),
                message=(
                    "The submitted URL uses unsupported "
                    f"port {effective_port}."
                ),
                user_message=(
                    "Only standard HTTP and HTTPS ports "
                    "are supported."
                ),
                details={
                    "port": effective_port,
                },
            )

        normalized_url = _normalize_url(url)

        return (
            normalized_url,
            hostname,
            effective_port,
        )

    except Exception as exc:
        logger.exception(
            "Unexpected URL-structure validation failure"
        )

        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.INVALID_URL
            ),
            message=(
                "The submitted URL could not be parsed: "
                f"{exc}"
            ),
            user_message=(
                "The submitted video URL is invalid."
            ),
        )


def _is_unsafe_ip_address(
    ip_address: ipaddress.IPv4Address
    | ipaddress.IPv6Address,
) -> bool:
    """Return whether an IP address is unsafe for remote fetching."""

    return any(
        (
            ip_address.is_private,
            ip_address.is_loopback,
            ip_address.is_link_local,
            ip_address.is_reserved,
            ip_address.is_multicast,
            ip_address.is_unspecified,
        )
    )


def _resolve_and_validate_host(
    hostname: str,
    port: int,
) -> list[str] | URLValidationResult:
    """Resolve a hostname and reject unsafe IP destinations."""

    try:
        direct_ip = ipaddress.ip_address(
            hostname
        )

        if _is_unsafe_ip_address(direct_ip):
            return _failure_result(
                error_code=(
                    VideoProcessingErrorCode
                    .UNSAFE_DESTINATION
                ),
                message=(
                    "The URL points to a blocked IP "
                    f"address: {direct_ip}."
                ),
                user_message=(
                    "The video URL points to an unsafe "
                    "network destination."
                ),
            )

        return [str(direct_ip)]

    except ValueError:
        pass

    try:
        address_information = socket.getaddrinfo(
            hostname,
            port,
            type=socket.SOCK_STREAM,
        )

    except socket.gaierror as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .HOST_RESOLUTION_FAILED
            ),
            message=(
                f"Could not resolve hostname "
                f"'{hostname}': {exc}"
            ),
            user_message=(
                "The video host could not be reached. "
                "The operation can be retried."
            ),
            retryable=True,
            details={
                "hostname": hostname,
            },
        )

    resolved_addresses = {
        address_info[4][0]
        for address_info in address_information
        if address_info[4]
    }

    if not resolved_addresses:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .HOST_RESOLUTION_FAILED
            ),
            message=(
                f"Hostname '{hostname}' resolved to no "
                "usable IP addresses."
            ),
            user_message=(
                "The video host could not be resolved."
            ),
            retryable=True,
        )

    for address in resolved_addresses:
        try:
            parsed_address = ipaddress.ip_address(
                address
            )
        except ValueError:
            return _failure_result(
                error_code=(
                    VideoProcessingErrorCode
                    .HOST_RESOLUTION_FAILED
                ),
                message=(
                    "DNS returned an invalid IP address "
                    f"for '{hostname}': {address}."
                ),
                user_message=(
                    "The video host returned an invalid "
                    "network address."
                ),
                retryable=True,
            )

        if _is_unsafe_ip_address(parsed_address):
            return _failure_result(
                error_code=(
                    VideoProcessingErrorCode
                    .UNSAFE_DESTINATION
                ),
                message=(
                    f"Hostname '{hostname}' resolved to "
                    f"blocked address '{address}'."
                ),
                user_message=(
                    "The video URL points to an unsafe "
                    "network destination."
                ),
                details={
                    "hostname": hostname,
                    "blocked_address": address,
                },
            )

    return sorted(resolved_addresses)


def _request_without_body(
    client: httpx.Client,
    url: str,
) -> httpx.Response:
    """
    Request URL headers without downloading the complete media.

    HEAD is attempted first. Some servers reject HEAD, so a
    streamed GET request is used as a fallback.
    """

    response = client.request(
        method="HEAD",
        url=url,
        follow_redirects=False,
    )

    if response.status_code not in {
        405,
        501,
    }:
        return response

    response.close()

    request = client.build_request(
        method="GET",
        url=url,
        headers={
            "Range": "bytes=0-0",
        },
    )

    return client.send(
        request,
        stream=True,
        follow_redirects=False,
    )


def _validate_redirect_chain(
    initial_url: str,
) -> tuple[
    str,
    str,
    list[str],
    list[str],
] | URLValidationResult:
    """
    Validate URL accessibility and every redirect destination.

    Returns:
        final URL,
        final hostname,
        all resolved IP addresses,
        redirect chain.
    """

    settings = get_settings()

    current_url = initial_url
    redirect_chain: list[str] = []
    resolved_addresses: set[str] = set()

    timeout = httpx.Timeout(
        connect=float(
            settings.metadata_timeout_seconds
        ),
        read=float(
            settings.metadata_timeout_seconds
        ),
        write=float(
            settings.metadata_timeout_seconds
        ),
        pool=float(
            settings.metadata_timeout_seconds
        ),
    )

    headers = {
        "User-Agent": (
            "MultiAgentAccentDetection/1.0"
        ),
        "Accept": "*/*",
    }

    try:
        with httpx.Client(
            timeout=timeout,
            headers=headers,
            follow_redirects=False,
            trust_env=True,
            verify=(settings.verify_ssl_certificates),
        ) as client:
            for redirect_number in range(
                settings.maximum_redirects + 1
            ):
                structure_result = (
                    _validate_url_structure(
                        current_url
                    )
                )

                if isinstance(
                    structure_result,
                    URLValidationResult,
                ):
                    if redirect_chain:
                        return _failure_result(
                            error_code=(
                                VideoProcessingErrorCode
                                .UNSAFE_REDIRECT
                            ),
                            message=(
                                "A redirect destination "
                                "failed URL validation."
                            ),
                            user_message=(
                                "The video URL redirected "
                                "to an unsupported or unsafe "
                                "destination."
                            ),
                        )

                    return structure_result

                (
                    normalized_url,
                    hostname,
                    port,
                ) = structure_result

                resolution_result = (
                    _resolve_and_validate_host(
                        hostname=hostname,
                        port=port,
                    )
                )

                if isinstance(
                    resolution_result,
                    URLValidationResult,
                ):
                    if redirect_chain:
                        return _failure_result(
                            error_code=(
                                VideoProcessingErrorCode
                                .UNSAFE_REDIRECT
                            ),
                            message=(
                                "A redirect destination "
                                "resolved to an unsafe or "
                                "unavailable host."
                            ),
                            user_message=(
                                "The video URL redirected "
                                "to an unsafe destination."
                            ),
                        )

                    return resolution_result

                resolved_addresses.update(
                    resolution_result
                )

                response = _request_without_body(
                    client=client,
                    url=normalized_url,
                )

                try:
                    status_code = response.status_code

                    if (
                        status_code
                        in REDIRECT_STATUS_CODES
                    ):
                        location = response.headers.get(
                            "location"
                        )

                        if not location:
                            return _failure_result(
                                error_code=(
                                    VideoProcessingErrorCode
                                    .UNSAFE_REDIRECT
                                ),
                                message=(
                                    "The server returned a "
                                    "redirect without a "
                                    "Location header."
                                ),
                                user_message=(
                                    "The video URL returned "
                                    "an invalid redirect."
                                ),
                            )

                        if (
                            redirect_number
                            >= settings.maximum_redirects
                        ):
                            return _failure_result(
                                error_code=(
                                    VideoProcessingErrorCode
                                    .TOO_MANY_REDIRECTS
                                ),
                                message=(
                                    "The URL exceeded the "
                                    "configured redirect limit."
                                ),
                                user_message=(
                                    "The video URL redirected "
                                    "too many times."
                                ),
                            )

                        next_url = urljoin(
                            normalized_url,
                            location,
                        )

                        redirect_chain.append(next_url)
                        current_url = next_url
                        continue

                    if status_code in {
                        401,
                        403,
                    }:
                        return _failure_result(
                            error_code=(
                                VideoProcessingErrorCode
                                .PRIVATE_MEDIA
                            ),
                            message=(
                                "The media server denied "
                                f"public access with HTTP "
                                f"{status_code}."
                            ),
                            user_message=(
                                "The video is private or "
                                "cannot be accessed publicly."
                            ),
                        )

                    if status_code == 404:
                        return _failure_result(
                            error_code=(
                                VideoProcessingErrorCode
                                .MEDIA_UNAVAILABLE
                            ),
                            message=(
                                "The media URL returned "
                                "HTTP 404."
                            ),
                            user_message=(
                                "The video could not be found."
                            ),
                        )

                    if status_code == 429:
                        return _failure_result(
                            error_code=(
                                VideoProcessingErrorCode
                                .MEDIA_UNAVAILABLE
                            ),
                            message=(
                                "The media server returned "
                                "HTTP 429."
                            ),
                            user_message=(
                                "The video service is "
                                "temporarily limiting access. "
                                "The operation can be retried."
                            ),
                            retryable=True,
                        )

                    if status_code >= 500:
                        return _failure_result(
                            error_code=(
                                VideoProcessingErrorCode
                                .MEDIA_UNAVAILABLE
                            ),
                            message=(
                                "The media server returned "
                                f"HTTP {status_code}."
                            ),
                            user_message=(
                                "The video service is "
                                "temporarily unavailable. "
                                "The operation can be retried."
                            ),
                            retryable=True,
                        )

                    if status_code >= 400:
                        return _failure_result(
                            error_code=(
                                VideoProcessingErrorCode
                                .MEDIA_UNAVAILABLE
                            ),
                            message=(
                                "The media URL returned "
                                f"HTTP {status_code}."
                            ),
                            user_message=(
                                "The video could not be "
                                "accessed."
                            ),
                        )

                    return (
                        normalized_url,
                        hostname,
                        sorted(resolved_addresses),
                        redirect_chain,
                    )

                finally:
                    response.close()

    except httpx.TimeoutException as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .MEDIA_UNAVAILABLE
            ),
            message=(
                "The URL accessibility request timed out: "
                f"{exc}"
            ),
            user_message=(
                "The video URL could not be reached in "
                "time. The operation can be retried."
            ),
            retryable=True,
        )

    except httpx.RequestError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .MEDIA_UNAVAILABLE
            ),
            message=(
                "The URL accessibility request failed: "
                f"{exc}"
            ),
            user_message=(
                "The video URL could not be reached. "
                "The operation can be retried."
            ),
            retryable=True,
        )

    return _failure_result(
        error_code=(
            VideoProcessingErrorCode
            .TOO_MANY_REDIRECTS
        ),
        message=(
            "The URL redirect validation ended without "
            "a final destination."
        ),
        user_message=(
            "The video URL redirected too many times."
        ),
    )


def validate_media_url(
    request: URLValidationRequest,
) -> URLValidationResult:
    """
    Validate a public YouTube, Loom, or direct MP4 URL.

    The function validates:
    - URL structure
    - scheme and port
    - embedded credentials
    - supported source type
    - DNS resolution
    - public IP destinations
    - redirect destinations
    - basic public accessibility
    """

    logger.info(
        "URL validation started"
    )

    try:
        validated_request = (
            URLValidationRequest.model_validate(
                request
            )
        )

        submitted_url = str(
            validated_request.video_url
        )

    except ValidationError as exc:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode.INVALID_URL
            ),
            message=(
                "The URL request failed Pydantic "
                f"validation: {exc}"
            ),
            user_message=(
                "The submitted video URL is invalid."
            ),
        )

    source_type = _identify_source_type(
        submitted_url
    )

    if source_type is None:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .UNSUPPORTED_SOURCE
            ),
            message=(
                "The URL is not a supported YouTube, "
                "Loom, or direct MP4 URL."
            ),
            user_message=(
                "Provide a supported YouTube, Loom, "
                "or direct MP4 URL."
            ),
        )

    redirect_result = _validate_redirect_chain(
        submitted_url
    )

    if isinstance(
        redirect_result,
        URLValidationResult,
    ):
        return redirect_result

    (
        final_url,
        final_hostname,
        resolved_addresses,
        redirect_chain,
    ) = redirect_result

    final_source_type = _identify_source_type(
        final_url
    )

    if final_source_type is None:
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .UNSUPPORTED_MEDIA_TYPE
            ),
            message=(
                "The final URL does not represent a "
                "supported media source."
            ),
            user_message=(
                "The URL redirected to an unsupported "
                "media type."
            ),
        )

    if (
        source_type != final_source_type
        and source_type
        != MediaSourceType.DIRECT_MP4
    ):
        return _failure_result(
            error_code=(
                VideoProcessingErrorCode
                .UNSAFE_REDIRECT
            ),
            message=(
                "The media URL redirected to a different "
                "source type."
            ),
            user_message=(
                "The video URL redirected to an "
                "unexpected destination."
            ),
        )

    logger.info(
        "URL validation completed for source type %s",
        final_source_type,
    )

    return URLValidationResult(
        status=ToolStatus.SUCCESS,
        normalized_url=final_url,
        source_type=final_source_type,
        hostname=final_hostname,
        resolved_ip_addresses=resolved_addresses,
        redirect_chain=redirect_chain,
    )