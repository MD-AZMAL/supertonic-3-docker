#!/usr/bin/env python3
"""Synthesize one line of text and save the returned audio.

    python examples/synthesize.py "Hello from Supertonic three." --voice F2 --out hello.wav
"""
import argparse
import json
from pathlib import Path
from urllib import error, request


def main() -> None:
    parser = argparse.ArgumentParser(description="Send text to the Supertonic-3 TTS endpoint.")
    parser.add_argument("text")
    parser.add_argument("--url", default="http://localhost:8088/v1/speech")
    parser.add_argument("--voice", default="M4")
    parser.add_argument("--language", default="en")
    parser.add_argument("--speed", type=float, default=1.05)
    parser.add_argument("--total-steps", type=int, default=8)
    parser.add_argument("--silence-duration", type=float, default=0.3)
    parser.add_argument("--format", default="wav", choices=["wav", "mp3", "flac", "opus", "ogg", "pcm"])
    parser.add_argument("--out", type=Path, default=None, help="Output path (default: speech.<format>)")
    args = parser.parse_args()

    payload = json.dumps(
        {
            "text": args.text,
            "voice": args.voice,
            "language": args.language,
            "speed": args.speed,
            "total_steps": args.total_steps,
            "silence_duration": args.silence_duration,
            "format": args.format,
        }
    ).encode("utf-8")

    req = request.Request(args.url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with request.urlopen(req, timeout=300) as response:
            audio = response.read()
            sample_rate = response.headers.get("X-Sample-Rate")
            audio_seconds = response.headers.get("X-Audio-Seconds")
            wall_seconds = response.headers.get("X-Wall-Seconds")
            rtf = response.headers.get("X-RTF")
    except error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')}")
        raise SystemExit(1) from exc

    out = args.out or Path(f"speech.{args.format}")
    out.write_bytes(audio)
    print(f"Saved {len(audio)} bytes -> {out}")
    print(f"sample_rate={sample_rate} audio={audio_seconds}s wall={wall_seconds}s rtf={rtf}x")


if __name__ == "__main__":
    main()
