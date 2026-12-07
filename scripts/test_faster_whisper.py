import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMP_ROOT = PROJECT_ROOT / "storage" / "temp"

load_dotenv(PROJECT_ROOT / ".env")


def find_latest_audio() -> Path:
    """Return the newest normalized audio from Agent 1."""

    audio_files = list(
        TEMP_ROOT.glob(
            "integration_*/normalized_audio.wav"
        )
    )

    if not audio_files:
        raise FileNotFoundError(
            "No normalized Agent 1 audio was found. "
            "Run Agent 1 with cleanup temporarily disabled."
        )

    return max(
        audio_files,
        key=lambda path: path.stat().st_mtime,
    )


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing from the "
            "project-root .env file."
        )

    audio_path = find_latest_audio()

    print(f"Using audio: {audio_path}")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            api_version="v1beta",
        ),
    )

    uploaded_audio = client.files.upload(
        file=str(audio_path),
    )

    try:
        response = client.interactions.create(
            model="gemini-3.5-transcribe",
            input=[
                {
                    "type": "audio",
                    "uri": uploaded_audio.uri,
                    "mime_type": uploaded_audio.mime_type,
                }
            ],
        )

        print("\nTranscription:")
        print(response.output_text)

    finally:
        if uploaded_audio.name:
            client.files.delete(
                name=uploaded_audio.name
            )


if __name__ == "__main__":
    main()