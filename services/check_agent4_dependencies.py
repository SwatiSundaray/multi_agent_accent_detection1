import importlib
import json
import platform
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "agent4_dependency_check.json"
)

XLSR_MODEL_NAME = (
    "facebook/wav2vec2-xls-r-300m"
)


def _success(
    *,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a successful check result."""

    return {
        "status": "success",
        "details": details or {},
        "error": None,
    }


def _failure(
    *,
    message: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a failed check result."""

    return {
        "status": "failed",
        "details": details or {},
        "error": message,
    }


def _check_import(
    import_name: str,
) -> dict[str, Any]:
    """Check whether one Python package can be imported."""

    try:
        module = importlib.import_module(
            import_name
        )

        version = getattr(
            module,
            "__version__",
            "unknown",
        )

        return _success(
            details={
                "import_name": import_name,
                "version": str(version),
                "module_path": str(
                    getattr(
                        module,
                        "__file__",
                        "built-in",
                    )
                ),
            }
        )

    except Exception as exc:
        return _failure(
            message=(
                f"{type(exc).__name__}: {exc}"
            ),
            details={
                "import_name": import_name,
            },
        )


def _check_system() -> dict[str, Any]:
    """Return Python and operating-system information."""

    return _success(
        details={
            "python_version": (
                sys.version
            ),
            "python_executable": (
                sys.executable
            ),
            "platform": (
                platform.platform()
            ),
            "machine": (
                platform.machine()
            ),
            "processor": (
                platform.processor()
            ),
        }
    )


def _check_ffmpeg() -> dict[str, Any]:
    """Check whether FFmpeg and ffprobe are available."""

    ffmpeg_path = shutil.which(
        "ffmpeg"
    )

    ffprobe_path = shutil.which(
        "ffprobe"
    )

    if not ffmpeg_path or not ffprobe_path:
        return _failure(
            message=(
                "FFmpeg or ffprobe is not available "
                "in PATH."
            ),
            details={
                "ffmpeg_path": ffmpeg_path,
                "ffprobe_path": ffprobe_path,
            },
        )

    return _success(
        details={
            "ffmpeg_path": ffmpeg_path,
            "ffprobe_path": ffprobe_path,
        }
    )


def _check_torch() -> dict[str, Any]:
    """Check PyTorch and available compute devices."""

    try:
        import torch

        cuda_available = (
            torch.cuda.is_available()
        )

        cuda_device_count = (
            torch.cuda.device_count()
            if cuda_available
            else 0
        )

        cuda_devices = [
            torch.cuda.get_device_name(
                index
            )
            for index in range(
                cuda_device_count
            )
        ]

        return _success(
            details={
                "version": torch.__version__,
                "cuda_available": (
                    cuda_available
                ),
                "cuda_version": (
                    torch.version.cuda
                ),
                "cuda_device_count": (
                    cuda_device_count
                ),
                "cuda_devices": (
                    cuda_devices
                ),
                "default_device": (
                    "cuda"
                    if cuda_available
                    else "cpu"
                ),
            }
        )

    except Exception as exc:
        return _failure(
            message=(
                f"{type(exc).__name__}: {exc}"
            ),
        )


def _check_soundfile() -> dict[str, Any]:
    """Check whether SoundFile can write and read WAV audio."""

    try:
        import numpy as np
        import soundfile as sf

        temporary_path = (
            PROJECT_ROOT
            / ".agent4_test_audio.wav"
        )

        sample_rate = 16_000

        test_audio = np.zeros(
            sample_rate,
            dtype=np.float32,
        )

        sf.write(
            temporary_path,
            test_audio,
            sample_rate,
        )

        loaded_audio, loaded_rate = (
            sf.read(
                temporary_path,
                dtype="float32",
            )
        )

        temporary_path.unlink(
            missing_ok=True
        )

        if loaded_rate != sample_rate:
            return _failure(
                message=(
                    "SoundFile returned an unexpected "
                    "sample rate."
                ),
                details={
                    "expected_sample_rate": (
                        sample_rate
                    ),
                    "actual_sample_rate": (
                        loaded_rate
                    ),
                },
            )

        if len(loaded_audio) != len(
            test_audio
        ):
            return _failure(
                message=(
                    "SoundFile returned an unexpected "
                    "number of audio samples."
                ),
            )

        return _success(
            details={
                "version": sf.__version__,
                "wav_read_write": True,
                "sample_rate_hz": (
                    loaded_rate
                ),
                "sample_count": len(
                    loaded_audio
                ),
            }
        )

    except Exception as exc:
        return _failure(
            message=(
                f"{type(exc).__name__}: {exc}"
            ),
        )


def _check_silero_vad() -> dict[str, Any]:
    """
    Check Silero VAD installation and model access.

    This call may download the model on the first run.
    """

    try:
        import torch
        from silero_vad import (
            get_speech_timestamps,
            load_silero_vad,
        )

        model = load_silero_vad()

        test_audio = torch.zeros(
            16_000,
            dtype=torch.float32,
        )

        timestamps = (
            get_speech_timestamps(
                test_audio,
                model,
                sampling_rate=16_000,
                return_seconds=True,
            )
        )

        if not isinstance(
            timestamps,
            list,
        ):
            return _failure(
                message=(
                    "Silero VAD returned an unexpected "
                    "timestamp structure."
                ),
                details={
                    "returned_type": (
                        type(timestamps).__name__
                    ),
                },
            )

        return _success(
            details={
                "model_loaded": True,
                "inference_completed": True,
                "silent_audio_segments": (
                    timestamps
                ),
                "expected_silent_result": [],
            }
        )

    except Exception as exc:
        return _failure(
            message=(
                f"{type(exc).__name__}: {exc}"
            ),
            details={
                "traceback": (
                    traceback.format_exc()
                ),
            },
        )


def _check_xlsr_config_access() -> dict[str, Any]:
    """
    Check Hugging Face access without loading model weights.

    This confirms model metadata access and is the lightweight
    test. It may download only configuration files.
    """

    try:
        from transformers import (
            AutoConfig,
        )

        config = AutoConfig.from_pretrained(
            XLSR_MODEL_NAME
        )

        return _success(
            details={
                "model_name": (
                    XLSR_MODEL_NAME
                ),
                "model_type": (
                    config.model_type
                ),
                "hidden_size": getattr(
                    config,
                    "hidden_size",
                    None,
                ),
                "num_hidden_layers": getattr(
                    config,
                    "num_hidden_layers",
                    None,
                ),
                "expected_sampling_rate_hz": (
                    16_000
                ),
                "config_accessible": True,
            }
        )

    except Exception as exc:
        return _failure(
            message=(
                f"{type(exc).__name__}: {exc}"
            ),
            details={
                "model_name": (
                    XLSR_MODEL_NAME
                ),
                "traceback": (
                    traceback.format_exc()
                ),
            },
        )


def _check_xlsr_full_model() -> dict[str, Any]:
    """
    Download and load the complete XLS-R model.

    The first run downloads a large 300M-parameter checkpoint.
    This check can require substantial RAM, disk space, and time.
    """

    try:
        import torch
        from transformers import (
            AutoFeatureExtractor,
            Wav2Vec2Model,
        )

        feature_extractor = (
            AutoFeatureExtractor
            .from_pretrained(
                XLSR_MODEL_NAME
            )
        )

        model = (
            Wav2Vec2Model
            .from_pretrained(
                XLSR_MODEL_NAME
            )
        )

        model.eval()

        test_audio = torch.zeros(
            1,
            16_000,
            dtype=torch.float32,
        )

        with torch.inference_mode():
            output = model(
                test_audio
            )

        hidden_state = (
            output.last_hidden_state
        )

        parameter_count = sum(
            parameter.numel()
            for parameter
            in model.parameters()
        )

        return _success(
            details={
                "model_name": (
                    XLSR_MODEL_NAME
                ),
                "model_loaded": True,
                "inference_completed": True,
                "sampling_rate_hz": (
                    feature_extractor
                    .sampling_rate
                ),
                "parameter_count": (
                    parameter_count
                ),
                "parameter_count_millions": round(
                    parameter_count
                    / 1_000_000,
                    2,
                ),
                "output_shape": list(
                    hidden_state.shape
                ),
                "embedding_dimension": (
                    hidden_state.shape[-1]
                ),
            }
        )

    except Exception as exc:
        return _failure(
            message=(
                f"{type(exc).__name__}: {exc}"
            ),
            details={
                "model_name": (
                    XLSR_MODEL_NAME
                ),
                "traceback": (
                    traceback.format_exc()
                ),
            },
        )


def main() -> int:
    """Run all Agent 4 dependency and model checks."""

    print(
        "\nChecking Agent 4 dependencies..."
    )

    results: dict[str, Any] = {
        "checked_at": (
            datetime.now().isoformat()
        ),
        "system": _check_system(),
        "libraries": {},
        "runtime": {},
        "models": {},
    }

    library_names = [
        "numpy",
        "scipy",
        "soundfile",
        "torch",
        "torchaudio",
        "transformers",
        "huggingface_hub",
        "silero_vad",
    ]

    for library_name in library_names:
        print(
            f"Checking library: {library_name}"
        )

        results["libraries"][
            library_name
        ] = _check_import(
            library_name
        )

    print(
        "Checking FFmpeg..."
    )

    results["runtime"]["ffmpeg"] = (
        _check_ffmpeg()
    )

    print(
        "Checking PyTorch devices..."
    )

    results["runtime"]["torch"] = (
        _check_torch()
    )

    print(
        "Checking SoundFile WAV support..."
    )

    results["runtime"]["soundfile"] = (
        _check_soundfile()
    )

    print(
        "Checking Silero VAD model..."
    )

    results["models"]["silero_vad"] = (
        _check_silero_vad()
    )

    print(
        "Checking XLS-R configuration access..."
    )

    results["models"]["xlsr_config"] = (
        _check_xlsr_config_access()
    )

    full_model_answer = input(
        "\nDownload and load the full XLS-R 300M model? "
        "This is a large download [y/N]: "
    ).strip().lower()

    if full_model_answer in {
        "y",
        "yes",
    }:
        print(
            "Downloading/loading XLS-R 300M..."
        )

        results["models"]["xlsr_full"] = (
            _check_xlsr_full_model()
        )

    else:
        results["models"]["xlsr_full"] = {
            "status": "skipped",
            "details": {
                "reason": (
                    "User skipped the large model check."
                ),
            },
            "error": None,
        }

    all_statuses: list[str] = []

    for section_name in (
        "libraries",
        "runtime",
        "models",
    ):
        for result in (
            results[section_name].values()
        ):
            all_statuses.append(
                result["status"]
            )

    required_failures = [
        name
        for name, result
        in results["libraries"].items()
        if (
            name
            in {
                "numpy",
                "scipy",
                "soundfile",
                "torch",
                "transformers",
                "huggingface_hub",
                "silero_vad",
            }
            and result["status"]
            == "failed"
        )
    ]

    model_failures = [
        name
        for name, result
        in results["models"].items()
        if result["status"] == "failed"
    ]

    results["summary"] = {
        "ready_for_agent4_development": (
            not required_failures
            and not model_failures
        ),
        "failed_required_libraries": (
            required_failures
        ),
        "failed_model_checks": (
            model_failures
        ),
        "note": (
            "XLS-R configuration access confirms that "
            "Hugging Face is reachable. Full model access "
            "is confirmed only when xlsr_full succeeds."
        ),
    }

    _write_result = json.dumps(
        results,
        indent=2,
        ensure_ascii=False,
        default=str,
    )

    OUTPUT_PATH.write_text(
        _write_result,
        encoding="utf-8",
    )

    print(
        "\nAgent 4 dependency check completed."
    )

    print(
        "\nJSON report:"
    )

    print(
        OUTPUT_PATH.resolve()
    )

    print(
        "\nReady for Agent 4 development:"
    )

    print(
        results["summary"][
            "ready_for_agent4_development"
        ]
    )

    if required_failures:
        print(
            "\nMissing or broken required libraries:"
        )

        for failure_name in (
            required_failures
        ):
            print(
                f"- {failure_name}"
            )

    if model_failures:
        print(
            "\nFailed model checks:"
        )

        for failure_name in model_failures:
            print(
                f"- {failure_name}"
            )

    return (
        0
        if (
            not required_failures
            and not model_failures
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(
        main()
    )