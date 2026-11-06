"""
Voice AI Backend — FastAPI application
======================================

Endpoints:
    POST /tts             Text-to-speech with zero-shot voice cloning (XTTS-v2)
    POST /v2v             Voice-to-voice conversion (RVC)
    POST /v2v/register    Upload & register a new RVC voice model at runtime
    GET  /health          Module readiness and registered model list

Device layout:
    cuda:0  →  XTTS-v2 TTS  (GTX TITAN X,  12 GB VRAM)
    cuda:1  →  RVC V2V      (RTX 2080 Ti,  11 GB VRAM)

Run:
    uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1

    ⚠  Use --workers 1 only. Both modules hold GPU state that cannot be
       safely forked across multiple OS processes. Use async concurrency
       (FastAPI's default) within a single process instead.

Asset setup (before first run):
    mkdir -p models
    # HuBERT checkpoint — ~360 MB
    wget -P models https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt
    # Place your RVC .pth and .index files in models/ as well.

Environment variables (override defaults):
    HUBERT_MODEL_PATH   Path to hubert_base.pt          (default: models/hubert_base.pt)
    TTS_DEVICE          CUDA device for TTS module       (default: cuda:0)
    V2V_DEVICE          CUDA device for V2V module       (default: cuda:1)
"""

import io
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Optional

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response

from tts_module import TTSModule
from v2v_module import V2VModule

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HUBERT_MODEL_PATH = os.getenv("HUBERT_MODEL_PATH", "models/hubert_base.pt")
TTS_DEVICE = os.getenv("TTS_DEVICE", "cuda:0")
V2V_DEVICE  = os.getenv("V2V_DEVICE",  "cuda:1")
MODELS_DIR  = Path(os.getenv("MODELS_DIR", "models"))

# Pre-register RVC models at startup.
# Format: { "model_id": {"pth": "models/foo.pth", "index": "models/foo.index"} }
# The "index" key is optional.
RVC_PRELOAD: dict[str, dict] = {
    # Uncomment and edit to pre-load voices on startup:
    # "my_voice": {
    #     "pth":   "models/my_voice.pth",
    #     "index": "models/my_voice.index",
    # },
}

# ---------------------------------------------------------------------------
# Module singletons — populated in lifespan()
# ---------------------------------------------------------------------------

tts_module: Optional[TTSModule] = None
v2v_module: Optional[V2VModule] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load GPU modules once on startup; release on shutdown."""
    global tts_module, v2v_module

    logger.info("=" * 60)
    logger.info("  Voice AI Backend — starting up")
    logger.info("=" * 60)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # TTS on cuda:0
    tts_module = TTSModule(device=TTS_DEVICE)
    tts_module.initialize()

    # V2V on cuda:1
    v2v_module = V2VModule(hubert_path=HUBERT_MODEL_PATH, device=V2V_DEVICE)
    v2v_module.initialize()

    # Pre-register configured RVC models
    for model_id, cfg in RVC_PRELOAD.items():
        try:
            v2v_module.register_model(
                model_id,
                model_path=cfg["pth"],
                index_path=cfg.get("index"),
            )
        except Exception as exc:
            logger.error(f"Failed to pre-load RVC model '{model_id}': {exc}")

    logger.info("=" * 60)
    logger.info("  All modules ready.  Listening for requests.")
    logger.info("=" * 60)

    yield   # ← server is running while execution is suspended here

    # Shutdown — free GPU memory
    logger.info("Shutting down — releasing GPU resources.")
    import torch
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Voice AI Backend",
    description=(
        "Zero-shot TTS via XTTS-v2 (cuda:0) + "
        "RVC voice conversion via HuBERT + FAISS (cuda:1)"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

async def _upload_to_numpy(
    upload: UploadFile,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Read an UploadFile into a float32 numpy array.

    Accepts any format that libsndfile / soundfile supports
    (WAV, FLAC, OGG, AIFF, etc.). MP3 requires libsndfile with MP3 support
    or fall back to librosa.load().

    Returns:
        (float32_audio, sample_rate)
    """
    raw = await upload.read()
    buf = io.BytesIO(raw)

    try:
        audio, sr = sf.read(buf, dtype="float32", always_2d=True)
    except Exception:
        # libsndfile couldn't decode (e.g. MP3) — try librosa as fallback
        try:
            import librosa
            buf.seek(0)
            audio_1d, sr = librosa.load(buf, sr=None, mono=False)
            audio = audio_1d[np.newaxis, :] if audio_1d.ndim == 1 else audio_1d.T
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Cannot decode audio '{upload.filename}': {exc}",
            )

    if mono:
        audio = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
    else:
        audio = audio[:, 0] if audio.ndim > 1 else audio

    return audio.astype(np.float32), int(sr)


def _to_wav_response(audio: np.ndarray, sr: int, filename: str = "output.wav") -> Response:
    """Encode float32 audio as 16-bit PCM WAV and return an HTTP Response."""
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return Response(
        content=buf.read(),
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _require_tts() -> TTSModule:
    if not tts_module or not tts_module.is_ready:
        raise HTTPException(status_code=503, detail="TTS module not ready.")
    return tts_module


def _require_v2v() -> V2VModule:
    if not v2v_module or not v2v_module.is_ready:
        raise HTTPException(status_code=503, detail="V2V module not ready.")
    return v2v_module


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@app.get("/health", tags=["Utility"], summary="Health check")
async def health_check():
    """Returns readiness status and registered model list for both GPU modules."""
    return {
        "status": "ok",
        "tts": {
            "ready":  tts_module.is_ready if tts_module else False,
            "device": TTS_DEVICE,
            "model":  "xtts_v2",
        },
        "v2v": {
            "ready":             v2v_module.is_ready if v2v_module else False,
            "device":            V2V_DEVICE,
            "registered_models": v2v_module.registered_models if v2v_module else [],
        },
    }


# ---------------------------------------------------------------------------
# POST /tts
# ---------------------------------------------------------------------------

@app.post(
    "/tts",
    tags=["TTS"],
    summary="Text-to-speech with zero-shot voice cloning",
    response_class=Response,
    responses={
        200: {"content": {"audio/wav": {}}, "description": "24 kHz PCM WAV"},
        422: {"description": "Invalid input (empty text, unsupported language, bad audio)"},
        500: {"description": "Synthesis error (CUDA OOM, model failure)"},
        503: {"description": "TTS module not ready"},
    },
)
async def text_to_speech(
    text: Annotated[
        str,
        Form(description="Text to synthesize. Maximum ~4 000 characters."),
    ],
    language: Annotated[
        str,
        Form(
            description=(
                "ISO 639-1 language code for the text content. "
                "Supported: en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, "
                "zh-cn, hu, ko, ja, hi"
            )
        ),
    ] = "en",
    speed: Annotated[
        float,
        Form(description="Speech-rate factor: 1.0 normal, below 1.0 slower, above 1.0 faster; range 0.5–2.0."),
    ] = 1.0,
    reference_audio: Annotated[
        UploadFile,
        File(
            description=(
                "3–22 second audio clip of the target speaker voice. "
                "Accepted formats: WAV, MP3, FLAC, OGG, AIFF."
            )
        ),
    ] = ...,
) -> Response:
    """
    Generate speech in the target speaker's voice using XTTS-v2 zero-shot cloning.

    The reference audio clip is used **only** to extract speaker characteristics —
    it is not concatenated or echoed in the output.

    **Returns** a 24 kHz 16-bit mono WAV file.
    """
    tts = _require_tts()

    if not text.strip():
        raise HTTPException(status_code=422, detail="Text cannot be empty.")

    # XTTS-v2 is token-limited; very long inputs should be chunked externally.
    if len(text) > 4_000:
        raise HTTPException(
            status_code=422,
            detail=f"Text too long ({len(text)} chars). Split into ≤ 4 000 character chunks.",
        )

    if not 0.5 <= speed <= 2.0:
        raise HTTPException(status_code=422, detail="speed must be in [0.5, 2.0].")

    # Save the uploaded reference audio to a temp file on disk.
    # The TTS library requires a file path (not a bytes buffer).
    suffix = Path(reference_audio.filename or "ref.wav").suffix or ".wav"
    ref_bytes = await reference_audio.read()

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(ref_bytes)
        tmp_path = tmp.name

    try:
        audio, sr = tts.synthesize(
            text=text,
            reference_audio_path=tmp_path,
            language=language,
            speed=speed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        os.unlink(tmp_path)

    return _to_wav_response(audio, sr, filename="tts_output.wav")


# ---------------------------------------------------------------------------
# POST /v2v
# ---------------------------------------------------------------------------

@app.post(
    "/v2v",
    tags=["Voice Conversion"],
    summary="Voice-to-voice conversion using RVC",
    response_class=Response,
    responses={
        200: {"content": {"audio/wav": {}}, "description": "Converted audio WAV"},
        404: {"description": "model_id not registered"},
        422: {"description": "Invalid input"},
        500: {"description": "Conversion error (CUDA OOM, model failure)"},
        503: {"description": "V2V module not ready"},
    },
)
async def voice_to_voice(
    source_audio: Annotated[
        UploadFile,
        File(description="Source audio to convert (WAV, FLAC, MP3, OGG, …)."),
    ],
    model_id: Annotated[
        str,
        Form(description="ID of the registered RVC model to apply."),
    ],
    pitch_shift: Annotated[
        float,
        Form(
            description=(
                "Semitones to shift pitch. Positive = higher, negative = lower. "
                "Range: [-24, 24]. Male→Female typically needs +12; Female→Male −12."
            )
        ),
    ] = 0.0,
    index_ratio: Annotated[
        float,
        Form(
            description=(
                "FAISS feature retrieval blend [0.0–1.0]. "
                "Higher = more target-speaker similarity; 0 = disabled."
            )
        ),
    ] = 0.75,
) -> Response:
    """
    Convert the voice characteristics in the source audio to the target speaker's voice.

    Requires the target model to be registered via **POST /v2v/register** or
    pre-loaded at startup via `RVC_PRELOAD` in main.py.

    **Returns** a mono WAV at the model's native sample rate (typically 40 kHz).
    """
    v2v = _require_v2v()

    if not (-24.0 <= pitch_shift <= 24.0):
        raise HTTPException(
            status_code=422,
            detail="pitch_shift must be in [-24, 24] semitones.",
        )

    if not (0.0 <= index_ratio <= 1.0):
        raise HTTPException(
            status_code=422,
            detail="index_ratio must be in [0.0, 1.0].",
        )

    if model_id not in v2v.registered_models:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Model '{model_id}' not registered. "
                f"Available: {v2v.registered_models}"
            ),
        )

    audio, sr = await _upload_to_numpy(source_audio, mono=True)

    if len(audio) / sr < 0.5:
        raise HTTPException(
            status_code=422,
            detail="Audio too short. Minimum input length is 0.5 seconds.",
        )

    try:
        audio_out, out_sr = v2v.convert(
            audio=audio,
            sr=sr,
            model_id=model_id,
            pitch_shift=pitch_shift,
            index_ratio=index_ratio,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return _to_wav_response(audio_out, out_sr, filename="v2v_output.wav")


# ---------------------------------------------------------------------------
# POST /v2v/register
# ---------------------------------------------------------------------------

@app.post(
    "/v2v/register",
    tags=["Voice Conversion"],
    summary="Upload and register a new RVC voice model",
    status_code=201,
)
async def register_rvc_model(
    model_id: Annotated[
        str,
        Form(description="Unique name/ID for this voice model."),
    ],
    model_file: Annotated[
        UploadFile,
        File(description="RVC checkpoint file (.pth)."),
    ],
    index_file: Annotated[
        Optional[UploadFile],
        File(description="FAISS index file (.index). Optional but strongly recommended."),
    ] = None,
):
    """
    Upload an RVC .pth model (and optionally its .index) and register it for inference.

    Files are saved to the `models/` directory and the model is loaded into GPU memory
    immediately. The `model_id` can then be used in **POST /v2v** requests.
    """
    v2v = _require_v2v()

    if not model_id.strip():
        raise HTTPException(status_code=422, detail="model_id cannot be empty.")

    # Sanitize model_id to avoid path traversal
    safe_id = "".join(c for c in model_id if c.isalnum() or c in ("-", "_"))
    if not safe_id:
        raise HTTPException(status_code=422, detail="model_id contains no valid characters.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    pth_path = MODELS_DIR / f"{safe_id}.pth"
    index_path: Optional[Path] = None

    # Write .pth
    with open(pth_path, "wb") as f:
        f.write(await model_file.read())

    # Write .index if provided
    if index_file and index_file.filename:
        index_path = MODELS_DIR / f"{safe_id}.index"
        with open(index_path, "wb") as f:
            f.write(await index_file.read())

    try:
        v2v.register_model(
            model_id=safe_id,
            model_path=pth_path,
            index_path=index_path,
        )
    except Exception as exc:
        # Clean up uploaded files if loading fails
        pth_path.unlink(missing_ok=True)
        if index_path:
            index_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Model loading failed: {exc}",
        )

    return {
        "status":    "registered",
        "model_id":  safe_id,
        "has_index": index_path is not None,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,       # GPU state cannot be forked — single process only
        log_level="info",
        reload=False,
    )
