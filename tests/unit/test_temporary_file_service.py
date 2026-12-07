from pathlib import Path
from types import SimpleNamespace

import pytest

from models.error_models import (
    VideoProcessingException,
)
from services import temporary_file_service


def _configure_test_storage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Path:
    """Configure a temporary storage root for the test."""

    storage_root = tmp_path / "storage" / "temp"

    fake_settings = SimpleNamespace(
        temporary_storage_root=storage_root,
    )

    monkeypatch.setattr(
        temporary_file_service,
        "get_settings",
        lambda: fake_settings,
    )

    return storage_root


def test_create_request_directory_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A request-specific directory should be created."""

    storage_root = _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    request_directory = (
        temporary_file_service
        .create_request_directory(
            "request_123"
        )
    )

    assert request_directory.exists()
    assert request_directory.is_dir()
    assert request_directory == (
        storage_root / "request_123"
    ).resolve()


def test_create_request_directory_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Creating the same request directory twice should work."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    first_result = (
        temporary_file_service
        .create_request_directory(
            "request_123"
        )
    )

    second_result = (
        temporary_file_service
        .create_request_directory(
            "request_123"
        )
    )

    assert first_result == second_result
    assert second_result.exists()
    assert second_result.is_dir()


@pytest.mark.parametrize(
    "request_id",
    [
        "",
        "   ",
        "../request_123",
        "..\\request_123",
        "request/123",
        "request\\123",
        "request 123",
        "request:123",
        "request@123",
    ],
)
def test_invalid_request_id_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    request_id: str,
) -> None:
    """Unsafe request identifiers should be rejected."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    with pytest.raises(
        VideoProcessingException
    ) as exception_info:
        temporary_file_service.create_request_directory(
            request_id
        )

    error = exception_info.value.error

    assert error.error_code == "INVALID_REQUEST"
    assert error.retryable is False


@pytest.mark.parametrize(
    "request_id",
    [
        "request_123",
        "request-123",
        "RequestABC",
        "123456",
        "request_ABC-123",
    ],
)
def test_valid_request_id_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    request_id: str,
) -> None:
    """Supported request identifiers should be accepted."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    request_directory = (
        temporary_file_service
        .create_request_directory(
            request_id
        )
    )

    assert request_directory.exists()
    assert request_directory.name == request_id


def test_get_temporary_file_paths_returns_expected_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Agent 1 should receive predictable managed paths."""

    storage_root = _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    paths = (
        temporary_file_service
        .get_temporary_file_paths(
            "request_123"
        )
    )

    expected_request_directory = (
        storage_root / "request_123"
    ).resolve()

    assert (
        paths.request_directory
        == expected_request_directory
    )

    assert (
        paths.downloaded_media_base_path
        == expected_request_directory
        / "source_media"
    )

    assert (
        paths.normalized_audio_path
        == expected_request_directory
        / "normalized_audio.wav"
    )

    assert paths.request_directory.exists()


def test_path_inside_temporary_root_is_allowed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Paths inside temporary storage should pass validation."""

    storage_root = _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    file_path = (
        storage_root
        / "request_123"
        / "normalized_audio.wav"
    )

    validated_path = (
        temporary_file_service
        .validate_temporary_path(
            file_path
        )
    )

    assert validated_path == file_path.resolve(
        strict=False
    )


def test_path_outside_temporary_root_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Paths outside managed storage must be rejected."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    outside_path = (
        tmp_path
        / "outside"
        / "sensitive_file.txt"
    )

    with pytest.raises(
        VideoProcessingException
    ) as exception_info:
        temporary_file_service.validate_temporary_path(
            outside_path
        )

    error = exception_info.value.error

    assert (
        error.error_code
        == "INVALID_TEMPORARY_PATH"
    )
    assert error.retryable is False


def test_validate_request_file_path_accepts_owned_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A file inside its request directory should be accepted."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    request_directory = (
        temporary_file_service
        .create_request_directory(
            "request_123"
        )
    )

    file_path = (
        request_directory / "source_media.webm"
    )
    file_path.write_bytes(
        b"mock media"
    )

    validated_path = (
        temporary_file_service
        .validate_request_file_path(
            request_id="request_123",
            file_path=file_path,
        )
    )

    assert validated_path == file_path.resolve()


def test_validate_request_file_path_rejects_other_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One request must not access another request's files."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    first_directory = (
        temporary_file_service
        .create_request_directory(
            "request_123"
        )
    )

    temporary_file_service.create_request_directory(
        "request_456"
    )

    first_request_file = (
        first_directory / "source_media.webm"
    )
    first_request_file.write_bytes(
        b"mock media"
    )

    with pytest.raises(
        VideoProcessingException
    ) as exception_info:
        (
            temporary_file_service
            .validate_request_file_path(
                request_id="request_456",
                file_path=first_request_file,
            )
        )

    error = exception_info.value.error

    assert (
        error.error_code
        == "INVALID_TEMPORARY_PATH"
    )


def test_find_downloaded_media_returns_source_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The service should locate the downloaded source media."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    request_directory = (
        temporary_file_service
        .create_request_directory(
            "request_123"
        )
    )

    source_file = (
        request_directory / "source_media.webm"
    )
    source_file.write_bytes(
        b"downloaded media"
    )

    normalized_file = (
        request_directory / "normalized_audio.wav"
    )
    normalized_file.write_bytes(
        b"normalized audio"
    )

    result = (
        temporary_file_service
        .find_downloaded_media(
            "request_123"
        )
    )

    assert result == source_file.resolve()


def test_find_downloaded_media_returns_none(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """No source file should return None."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    temporary_file_service.create_request_directory(
        "request_123"
    )

    result = (
        temporary_file_service
        .find_downloaded_media(
            "request_123"
        )
    )

    assert result is None


def test_find_downloaded_media_selects_largest_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """If several source files exist, select the largest."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    request_directory = (
        temporary_file_service
        .create_request_directory(
            "request_123"
        )
    )

    smaller_file = (
        request_directory / "source_media.part"
    )
    smaller_file.write_bytes(
        b"small"
    )

    larger_file = (
        request_directory / "source_media.webm"
    )
    larger_file.write_bytes(
        b"larger downloaded media content"
    )

    result = (
        temporary_file_service
        .find_downloaded_media(
            "request_123"
        )
    )

    assert result == larger_file.resolve()


def test_delete_file_removes_owned_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An owned temporary file should be deleted."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    request_directory = (
        temporary_file_service
        .create_request_directory(
            "request_123"
        )
    )

    file_path = (
        request_directory / "source_media.webm"
    )
    file_path.write_bytes(
        b"mock media"
    )

    temporary_file_service.delete_file(
        request_id="request_123",
        file_path=file_path,
    )

    assert file_path.exists() is False


def test_delete_missing_file_does_not_fail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Deleting a missing owned file should be idempotent."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    request_directory = (
        temporary_file_service
        .create_request_directory(
            "request_123"
        )
    )

    missing_file = (
        request_directory / "missing.webm"
    )

    temporary_file_service.delete_file(
        request_id="request_123",
        file_path=missing_file,
    )

    assert missing_file.exists() is False


def test_delete_file_rejects_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """delete_file must not delete directories."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    request_directory = (
        temporary_file_service
        .create_request_directory(
            "request_123"
        )
    )

    child_directory = (
        request_directory / "child"
    )
    child_directory.mkdir()

    with pytest.raises(
        VideoProcessingException
    ) as exception_info:
        temporary_file_service.delete_file(
            request_id="request_123",
            file_path=child_directory,
        )

    error = exception_info.value.error

    assert (
        error.error_code
        == "INVALID_TEMPORARY_PATH"
    )


def test_cleanup_request_directory_removes_all_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Request cleanup should remove its complete directory."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    request_directory = (
        temporary_file_service
        .create_request_directory(
            "request_123"
        )
    )

    (request_directory / "source_media.webm").write_bytes(
        b"source"
    )

    (request_directory / "normalized_audio.wav").write_bytes(
        b"audio"
    )

    nested_directory = (
        request_directory / "nested"
    )
    nested_directory.mkdir()

    (nested_directory / "temporary.txt").write_text(
        "temporary",
        encoding="utf-8",
    )

    temporary_file_service.cleanup_request_directory(
        "request_123"
    )

    assert request_directory.exists() is False


def test_cleanup_missing_request_directory_does_not_fail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cleanup should be safe when the directory is absent."""

    _configure_test_storage(
        monkeypatch,
        tmp_path,
    )

    request_directory = (
        temporary_file_service
        .get_request_directory(
            "request_123"
        )
    )

    temporary_file_service.cleanup_request_directory(
        "request_123"
    )

    assert request_directory.exists() is False