#!/usr/bin/env python3
"""Drive the OpenAI-compatible endpoint with the official `openai` SDK.

    pip install -r examples/requirements.txt
    python examples/openai_client.py "Drop-in OpenAI speech." --voice F1 --out openai.wav

The service implements POST /v1/audio/speech, so point the SDK's base_url at it.
The api_key is ignored by the service but the SDK requires a non-empty value.
"""
import argparse
from pathlib import Path

from openai import OpenAI


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize speech via the OpenAI-compatible endpoint.")
    parser.add_argument("text")
    parser.add_argument("--base-url", default="http://localhost:8088/v1")
    parser.add_argument("--voice", default="M4")
    parser.add_argument("--format", default="wav", choices=["wav", "mp3", "flac", "opus", "ogg"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="not-needed")
    response = client.audio.speech.create(
        model="supertonic-3",
        voice=args.voice,
        input=args.text,
        response_format=args.format,
    )

    out = args.out or Path(f"openai.{args.format}")
    response.stream_to_file(out)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
