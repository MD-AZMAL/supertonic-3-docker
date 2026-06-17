import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.config import AppConfig, load_config
from app.tts import (
    AUDIO_FORMATS,
    EXPRESSION_TAGS,
    LANGUAGES,
    ModelNotReadyError,
    SupertonicTTS,
    SynthesisResult,
    UnknownVoiceError,
    UnsupportedFormatError,
    UnsupportedLanguageError,
    build_engine,
)

logger = logging.getLogger("uvicorn.error")
settings: AppConfig = load_config()
engine: SupertonicTTS = build_engine(
    model_name=settings.model_name,
    model_dir=settings.model_dir,
    voices_dir=settings.voices_dir,
    intra_op_threads=settings.intra_op_threads,
    inter_op_threads=settings.inter_op_threads,
)
load_error: str | None = None

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class SpeechRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to synthesize.")
    voice: str = Field(default_factory=lambda: settings.default_voice)
    language: str = Field(default_factory=lambda: settings.default_language)
    speed: float = Field(default_factory=lambda: settings.default_speed, ge=0.5, le=2.0)
    total_steps: int = Field(default_factory=lambda: settings.default_total_steps, ge=1, le=32)
    silence_duration: float = Field(default_factory=lambda: settings.default_silence_duration, ge=0.0, le=2.0)
    max_chunk_length: int | None = Field(default=None, ge=1)
    format: str = Field(default_factory=lambda: settings.default_format)


class OpenAISpeechRequest(BaseModel):
    """OpenAI /v1/audio/speech compatible body so existing TTS clients work unchanged."""

    model: str = "supertonic-3"
    input: str = Field(..., min_length=1)
    voice: str = Field(default_factory=lambda: settings.default_voice)
    response_format: str = "wav"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    language: str = Field(default_factory=lambda: settings.default_language)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global load_error
    try:
        logger.info("TTS startup: loading model=%s dir=%s", engine.model_name, engine.model_dir)
        await asyncio.to_thread(engine.load)
        logger.info(
            "TTS ready: model=%s sample_rate=%s voices=%s",
            engine.model_name,
            engine.sample_rate,
            len(engine.list_voices()),
        )
        if settings.startup_self_test:
            await _run_startup_self_test(settings)
    except Exception as exc:
        load_error = str(exc)
        logger.exception("TTS startup failed: %s", exc)
    yield


app = FastAPI(title="Supertonic-3 TTS", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


@app.get("/", include_in_schema=False)
async def index() -> Response:
    tester = WEB_DIR / "tester.html"
    if tester.exists():
        return FileResponse(tester)
    return JSONResponse({"service": "supertonic-3-tts", "docs": "/docs"})


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
async def ready() -> JSONResponse:
    if engine.ready:
        return JSONResponse(
            {
                "status": "ready",
                "model_name": engine.model_name,
                "model_dir": str(engine.model_dir),
                "sample_rate": engine.sample_rate,
                "voices": [v["name"] for v in engine.list_voices()],
                "formats": list(AUDIO_FORMATS),
                "expression_tags": list(EXPRESSION_TAGS),
                "defaults": {
                    "voice": settings.default_voice,
                    "language": settings.default_language,
                    "speed": settings.default_speed,
                    "total_steps": settings.default_total_steps,
                    "silence_duration": settings.default_silence_duration,
                    "format": settings.default_format,
                },
            }
        )
    return JSONResponse({"status": "not_ready", "error": load_error}, status_code=503)


@app.get("/v1/voices")
async def voices() -> dict[str, Any]:
    return {"voices": engine.list_voices()}


@app.get("/v1/languages")
async def languages() -> dict[str, Any]:
    return {"languages": [{"code": code, "name": name} for code, name in sorted(LANGUAGES.items())]}


@app.get("/v1/expression-tags")
async def expression_tags() -> dict[str, Any]:
    """Inline non-verbal / emotion tags. Embed them literally in the request `text`."""
    return {"expression_tags": [{"tag": tag, "description": desc} for tag, desc in EXPRESSION_TAGS.items()]}


@app.post("/v1/speech")
async def speech(request: SpeechRequest) -> Response:
    result = await _synthesize(
        text=request.text,
        voice=request.voice,
        language=request.language,
        speed=request.speed,
        total_steps=request.total_steps,
        silence_duration=request.silence_duration,
        fmt=request.format,
        max_chunk_length=request.max_chunk_length,
    )
    return _audio_response(result)


@app.post("/v1/audio/speech")
async def openai_speech(request: OpenAISpeechRequest) -> Response:
    result = await _synthesize(
        text=request.input,
        voice=request.voice,
        language=request.language,
        speed=request.speed,
        total_steps=settings.default_total_steps,
        silence_duration=settings.default_silence_duration,
        fmt=request.response_format,
        max_chunk_length=None,
    )
    return _audio_response(result)


async def _synthesize(
    text: str,
    voice: str,
    language: str,
    speed: float,
    total_steps: int,
    silence_duration: float,
    fmt: str,
    max_chunk_length: int | None,
) -> SynthesisResult:
    try:
        return await engine.synthesize(
            text=text,
            voice=voice,
            language=language,
            speed=speed,
            total_steps=total_steps,
            silence_duration=silence_duration,
            fmt=fmt,
            max_chunk_length=max_chunk_length,
        )
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except UnknownVoiceError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message": str(exc), "voices": [v["name"] for v in engine.list_voices()]},
        ) from exc
    except UnsupportedLanguageError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message": str(exc), "languages": sorted(LANGUAGES)},
        ) from exc
    except UnsupportedFormatError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message": str(exc), "formats": list(AUDIO_FORMATS)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {exc}") from exc


def _audio_response(result: SynthesisResult) -> Response:
    filename = f"speech.{ 'pcm' if result.format == 'pcm' else result.format }"
    headers = {
        "Content-Disposition": f'inline; filename="{filename}"',
        "X-Sample-Rate": str(result.sample_rate),
        "X-Audio-Seconds": f"{result.audio_seconds:.3f}",
        "X-Wall-Seconds": f"{result.wall_seconds:.3f}",
        "X-RTF": f"{result.rtf:.2f}" if result.rtf is not None else "n/a",
        "X-Voice": result.voice,
        "X-Language": result.language,
    }
    return Response(content=result.audio, media_type=result.content_type, headers=headers)


async def _run_startup_self_test(config: AppConfig) -> None:
    try:
        result = await engine.synthesize(
            text=config.self_test_text,
            voice=config.default_voice,
            language=config.default_language,
            speed=config.default_speed,
            total_steps=config.default_total_steps,
            silence_duration=config.default_silence_duration,
            fmt="wav",
        )
        logger.info(
            "TTS self-test ok: voice=%s audio=%.2fs wall=%.2fs rtf=%s",
            result.voice,
            result.audio_seconds,
            result.wall_seconds,
            f"{result.rtf:.2f}" if result.rtf is not None else "n/a",
        )
    except Exception as exc:
        logger.exception("TTS self-test failed: %s", exc)
