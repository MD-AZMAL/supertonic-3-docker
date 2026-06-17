import asyncio
import io
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# Built-in voice styles shipped inside the supertonic-3 snapshot (voice_styles/*.json).
BUILTIN_VOICES: tuple[str, ...] = (
    "F1", "F2", "F3", "F4", "F5",
    "M1", "M2", "M3", "M4", "M5",
)

VOICE_LABELS: dict[str, str] = {name: f"{'Female' if name[0] == 'F' else 'Male'} {name[1:]}" for name in BUILTIN_VOICES}

# 31 languages supported by supertonic-3 plus the "na" unknown/fallback bucket.
LANGUAGES: dict[str, str] = {
    "en": "English",
    "ko": "Korean",
    "ja": "Japanese",
    "ar": "Arabic",
    "bg": "Bulgarian",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "es": "Spanish",
    "et": "Estonian",
    "fi": "Finnish",
    "fr": "French",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sv": "Swedish",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "na": "Auto / unknown (fallback)",
}

# Inline expression tags recognised by supertonic-3. Embed them literally in the input text
# (e.g. "That's hilarious <laugh>"); they survive text preprocessing and reach the model as-is.
# Source: HF model card + community discussion #6 / GitHub issue #155. Tagged training data is
# mostly Korean / English / Japanese, so recognition is best-effort: <laugh> is the most reliable,
# placing a tag at a sentence edge and repeating it 2-3x improves the odds, and <angry>/<yawn>
# are recognised poorly.
EXPRESSION_TAGS: dict[str, str] = {
    "<laugh>": "Laughter (most reliable)",
    "<breath>": "Audible breath",
    "<sigh>": "Sigh",
    "<surprise>": "Surprised reaction",
    "<scream>": "Scream",
    "<throatclear>": "Throat clearing",
    "<sad>": "Sad tone",
    "<angry>": "Angry tone",
    "<cough>": "Cough",
    "<yawn>": "Yawn",
}

# Output container -> (mime type, ffmpeg output args). "wav"/"pcm" never touch ffmpeg.
AUDIO_FORMATS: dict[str, tuple[str, list[str]]] = {
    "wav": ("audio/wav", []),
    "pcm": ("audio/L16", []),
    "mp3": ("audio/mpeg", ["-f", "mp3", "-b:a", "192k"]),
    "flac": ("audio/flac", ["-f", "flac"]),
    "opus": ("audio/ogg", ["-f", "ogg", "-c:a", "libopus", "-b:a", "96k"]),
    "ogg": ("audio/ogg", ["-f", "ogg", "-c:a", "libvorbis"]),
}


@dataclass(frozen=True)
class SynthesisResult:
    audio: bytes
    content_type: str
    format: str
    sample_rate: int
    audio_seconds: float
    wall_seconds: float
    rtf: float | None
    voice: str
    language: str
    speed: float
    total_steps: int


class ModelNotReadyError(RuntimeError):
    pass


class UnknownVoiceError(ValueError):
    pass


class UnsupportedLanguageError(ValueError):
    pass


class UnsupportedFormatError(ValueError):
    pass


class SupertonicTTS:
    def __init__(
        self,
        model_name: str,
        model_dir: str | Path,
        voices_dir: str | Path | None = None,
        intra_op_threads: int | None = None,
        inter_op_threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_dir = Path(model_dir)
        self.voices_dir = Path(voices_dir) if voices_dir else None
        self.intra_op_threads = intra_op_threads
        self.inter_op_threads = inter_op_threads
        self.tts: Any = None
        self.sample_rate: int | None = None
        self._styles: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    @property
    def ready(self) -> bool:
        return self.tts is not None and self.sample_rate is not None

    def load(self) -> None:
        """Download (first run only) and load the supertonic-3 ONNX modules.

        Passing ``model_dir`` pins the snapshot to a fixed path. supertonic checks for
        the four ONNX modules there and skips the download when they already exist, so a
        mounted volume turns the first boot into a one-time fetch.
        """
        from supertonic import TTS

        self.model_dir.mkdir(parents=True, exist_ok=True)
        if self.voices_dir:
            self.voices_dir.mkdir(parents=True, exist_ok=True)

        self.tts = TTS(
            model=self.model_name,
            model_dir=str(self.model_dir),
            auto_download=True,
            intra_op_num_threads=self.intra_op_threads,
            inter_op_num_threads=self.inter_op_threads,
        )
        self.sample_rate = int(self.tts.sample_rate)

    def list_voices(self) -> list[dict[str, str]]:
        voices = [
            {"name": name, "label": VOICE_LABELS[name], "type": "builtin"}
            for name in BUILTIN_VOICES
        ]
        for path in self._custom_voice_paths():
            name = path.stem
            if name not in VOICE_LABELS:
                voices.append({"name": name, "label": name, "type": "custom"})
        return voices

    def _custom_voice_paths(self) -> list[Path]:
        if not self.voices_dir or not self.voices_dir.is_dir():
            return []
        return sorted(self.voices_dir.glob("*.json"))

    def _resolve_style(self, voice: str) -> Any:
        if voice in self._styles:
            return self._styles[voice]

        if voice in BUILTIN_VOICES:
            style = self.tts.get_voice_style(voice_name=voice)
        else:
            custom_path = self.voices_dir / f"{voice}.json" if self.voices_dir else None
            if custom_path and custom_path.exists():
                style = self.tts.get_voice_style_from_path(str(custom_path))
            else:
                available = ", ".join(v["name"] for v in self.list_voices())
                raise UnknownVoiceError(f"Unknown voice: {voice}. Available voices: {available}")

        self._styles[voice] = style
        return style

    async def synthesize(
        self,
        text: str,
        voice: str,
        language: str,
        speed: float,
        total_steps: int,
        silence_duration: float,
        fmt: str = "wav",
        max_chunk_length: int | None = None,
    ) -> SynthesisResult:
        self._assert_ready()
        if not text or not text.strip():
            raise ValueError("text must not be empty")
        fmt = fmt.lower()
        if fmt not in AUDIO_FORMATS:
            supported = ", ".join(AUDIO_FORMATS)
            raise UnsupportedFormatError(f"Unsupported format: {fmt}. Supported formats: {supported}")
        if language not in LANGUAGES:
            raise UnsupportedLanguageError(f"Unsupported language: {language}")

        async with self._lock:
            return await asyncio.to_thread(
                self._synthesize,
                text,
                voice,
                language,
                speed,
                total_steps,
                silence_duration,
                fmt,
                max_chunk_length,
            )

    def _synthesize(
        self,
        text: str,
        voice: str,
        language: str,
        speed: float,
        total_steps: int,
        silence_duration: float,
        fmt: str,
        max_chunk_length: int | None,
    ) -> SynthesisResult:
        assert self.sample_rate is not None
        style = self._resolve_style(voice)

        start = time.perf_counter()
        wav, duration = self.tts.synthesize(
            text,
            voice_style=style,
            total_steps=total_steps,
            speed=speed,
            silence_duration=silence_duration,
            lang=language,
            max_chunk_length=max_chunk_length,
        )
        wall = time.perf_counter() - start

        samples = self._trim(wav, duration)
        audio_seconds = len(samples) / self.sample_rate
        audio, content_type = self._encode(samples, fmt)

        return SynthesisResult(
            audio=audio,
            content_type=content_type,
            format=fmt,
            sample_rate=self.sample_rate,
            audio_seconds=audio_seconds,
            wall_seconds=wall,
            rtf=audio_seconds / wall if wall > 0 else None,
            voice=voice,
            language=language,
            speed=speed,
            total_steps=total_steps,
        )

    def _trim(self, wav: np.ndarray, duration: Any) -> np.ndarray:
        assert self.sample_rate is not None
        audio = np.asarray(wav, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio[0]
        seconds = self._duration_seconds(duration)
        if seconds is not None:
            limit = int(self.sample_rate * seconds)
            if 0 < limit <= len(audio):
                audio = audio[:limit]
        return np.ascontiguousarray(audio, dtype=np.float32)

    @staticmethod
    def _duration_seconds(duration: Any) -> float | None:
        if duration is None:
            return None
        arr = np.asarray(duration, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return None
        return float(arr[0])

    def _encode(self, samples: np.ndarray, fmt: str) -> tuple[bytes, str]:
        assert self.sample_rate is not None
        content_type, ffmpeg_args = AUDIO_FORMATS[fmt]

        if fmt == "pcm":
            pcm = np.clip(samples, -1.0, 1.0)
            return (pcm * 32767.0).astype("<i2").tobytes(), content_type

        buffer = io.BytesIO()
        sf.write(buffer, samples, self.sample_rate, format="WAV", subtype="PCM_16")
        wav_bytes = buffer.getvalue()
        if fmt == "wav":
            return wav_bytes, content_type
        return self._ffmpeg(wav_bytes, ffmpeg_args), content_type

    @staticmethod
    def _ffmpeg(wav_bytes: bytes, output_args: list[str]) -> bytes:
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", *output_args, "pipe:1"]
        completed = subprocess.run(command, input=wav_bytes, capture_output=True, check=True)
        return completed.stdout

    def _assert_ready(self) -> None:
        if not self.ready:
            raise ModelNotReadyError("TTS model is not loaded")


def build_engine(
    model_name: str,
    model_dir: str | Path,
    voices_dir: str | Path | None = None,
    intra_op_threads: int | None = None,
    inter_op_threads: int | None = None,
) -> SupertonicTTS:
    return SupertonicTTS(
        model_name=model_name,
        model_dir=model_dir,
        voices_dir=voices_dir,
        intra_op_threads=intra_op_threads,
        inter_op_threads=inter_op_threads,
    )
