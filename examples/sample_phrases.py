#!/usr/bin/env python3
"""Batch-synthesize the bundled English + Hindi sample phrases to test the service.

    python examples/sample_phrases.py                      # every sample -> results/
    python examples/sample_phrases.py --lang hi --voice F2 # only the Hindi ones
    python examples/sample_phrases.py --format mp3

Expression tags (<laugh>, <sad>, ...) are tuned for English / Korean / Japanese, so the
Hindi tag sample mostly tests that the tag does not break plain Hindi synthesis.
"""
import argparse
import json
from pathlib import Path
from urllib import error, request

# (id, language, text)
SAMPLES = [
    ("en_pangram", "en", "The quick brown fox jumps over the lazy dog."),
    ("en_intro", "en", "Welcome to Supertonic three — high quality speech, running entirely on your device."),
    ("en_laugh", "en", "<laugh> <laugh> That was not what I expected at all. <laugh> <laugh>"),
    ("en_surprise", "en", "<surprise> Wait... you finished the whole project in one night?"),
    ("en_sad", "en", "<sad> I really thought this time would be different. <sad>"),
    ("en_breath", "en", "Give me a second <breath> okay, I am ready now."),
    ("hi_greeting", "hi", "नमस्ते! आज आप कैसे हैं?"),
    ("hi_intro", "hi", "सुपरटॉनिक तीन आपके डिवाइस पर ही उच्च गुणवत्ता वाली आवाज़ बनाता है।"),
    ("hi_numbers", "hi", "मेरे पास तीन किताबें, दो कलम और एक बैग है।"),
    ("hi_laugh", "hi", "<laugh> यह तो बहुत मज़ेदार था! <laugh>"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize the bundled English + Hindi sample phrases.")
    parser.add_argument("--url", default="http://localhost:8088/v1/speech")
    parser.add_argument("--voice", default="M4")
    parser.add_argument("--lang", choices=["all", "en", "hi"], default="all", help="Filter samples by language")
    parser.add_argument("--format", default="wav", choices=["wav", "mp3", "flac", "opus", "ogg"])
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples = [s for s in SAMPLES if args.lang in ("all", s[1])]
    print(f"Synthesizing {len(samples)} sample(s) with voice={args.voice} -> {args.out_dir}/\n")

    for sample_id, lang, text in samples:
        payload = json.dumps(
            {"text": text, "voice": args.voice, "language": lang, "format": args.format}
        ).encode("utf-8")
        req = request.Request(args.url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with request.urlopen(req, timeout=300) as response:
                audio = response.read()
                rtf = response.headers.get("X-RTF", "?")
        except error.HTTPError as exc:
            print(f"  {sample_id:<12} HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')}")
            continue
        except OSError as exc:
            print(f"  {sample_id:<12} connection error: {exc} (is the server running at {args.url}?)")
            break

        out = args.out_dir / f"{sample_id}.{args.format}"
        out.write_bytes(audio)
        print(f"  {sample_id:<12} {lang}  rtf={rtf}x  {len(audio) / 1024:6.1f} KB  -> {out}")


if __name__ == "__main__":
    main()
