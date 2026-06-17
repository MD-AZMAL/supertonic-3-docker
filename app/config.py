import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Mirrors supertonic.config: synthesis defaults shipped by the package.
DEFAULT_TOTAL_STEPS = 8
DEFAULT_SPEED = 1.05
DEFAULT_SILENCE_DURATION = 0.3
SUPPORTED_FORMATS = ("wav", "mp3", "flac", "opus", "ogg", "pcm")


@dataclass(frozen=True)
class AppConfig:
    model_name: str
    model_dir: Path
    voices_dir: Path | None
    intra_op_threads: int | None
    inter_op_threads: int | None
    default_voice: str
    default_language: str
    default_speed: float
    default_total_steps: int
    default_silence_duration: float
    default_format: str
    startup_self_test: bool
    self_test_text: str


def load_config(path: str | Path | None = None) -> AppConfig:
    config_path = Path(path or os.getenv("CONFIG_PATH", "config.yaml"))
    data: dict[str, Any] = {}
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{config_path} must contain a YAML object")
        data = loaded

    model_name = str(os.getenv("MODEL_NAME", data.get("model_name", "supertonic-3")))
    model_dir = Path(os.getenv("MODEL_DIR", data.get("model_dir", "/models/supertonic-3")))

    voices_dir_raw = os.getenv("VOICES_DIR", data.get("voices_dir"))
    voices_dir = Path(voices_dir_raw) if voices_dir_raw else None

    intra_op_threads = _as_optional_int(os.getenv("INTRA_OP_THREADS", data.get("intra_op_threads")))
    inter_op_threads = _as_optional_int(os.getenv("INTER_OP_THREADS", data.get("inter_op_threads")))

    default_voice = str(os.getenv("DEFAULT_VOICE", data.get("default_voice", "M4")))
    default_language = str(os.getenv("DEFAULT_LANGUAGE", data.get("default_language", "en")))
    default_speed = float(os.getenv("DEFAULT_SPEED", data.get("default_speed", DEFAULT_SPEED)))
    default_total_steps = int(os.getenv("DEFAULT_TOTAL_STEPS", data.get("default_total_steps", DEFAULT_TOTAL_STEPS)))
    default_silence_duration = float(
        os.getenv("DEFAULT_SILENCE_DURATION", data.get("default_silence_duration", DEFAULT_SILENCE_DURATION))
    )
    default_format = str(os.getenv("DEFAULT_FORMAT", data.get("default_format", "wav"))).lower()
    if default_format not in SUPPORTED_FORMATS:
        supported = ", ".join(SUPPORTED_FORMATS)
        raise ValueError(f"default_format must be one of: {supported}")

    startup_self_test = _as_bool(os.getenv("STARTUP_SELF_TEST", data.get("startup_self_test", True)))
    self_test_text = str(
        os.getenv(
            "SELF_TEST_TEXT",
            data.get("self_test_text", "Supertonic three is online and ready to synthesize speech."),
        )
    )

    return AppConfig(
        model_name=model_name,
        model_dir=model_dir,
        voices_dir=voices_dir,
        intra_op_threads=intra_op_threads,
        inter_op_threads=inter_op_threads,
        default_voice=default_voice,
        default_language=default_language,
        default_speed=default_speed,
        default_total_steps=default_total_steps,
        default_silence_duration=default_silence_duration,
        default_format=default_format,
        startup_self_test=startup_self_test,
        self_test_text=self_test_text,
    )


def _as_optional_int(value: Any) -> int | None:
    if value is None or value == "" or (isinstance(value, str) and value.strip().lower() in {"null", "none", "auto"}):
        return None
    return int(value)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}
