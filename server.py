"""
ChatTTS4TalkServer — HTTP API wrapper for 2noise/ChatTTS.

Wraps the official ChatTTS model (https://github.com/2noise/ChatTTS)
behind a lightweight FastAPI server. Designed as the TTS backend for
talk2anything and other voice-conversation frontends.

Start:
  pip install -r requirements.txt
  pip install git+https://github.com/2noise/ChatTTS.git
  pip install torch
  python server.py

Endpoints:
  GET  /health       → {"ok": true, "model": "ChatTTS", "ready": true}
  POST /synthesize   → {"ok": true, "audio_base64": "...", "format": "wav", "sample_rate": 24000}
"""
import base64
import io
import os
import sys
import warnings
import logging

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[ChatTTS4Talk] %(message)s")
log = logging.getLogger(__name__)

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ── Request / Response Models ─────────────────────

class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000,
                      description="Text to synthesize")
    language: str = Field(default="zh", pattern=r"^(zh|en)$",
                          description="Language code: zh or en")


class SynthesizeResponse(BaseModel):
    ok: bool
    audio_base64: Optional[str] = None
    format: str = "wav"
    sample_rate: int = 24000
    error: Optional[str] = None


class HealthResponse(BaseModel):
    ok: bool
    model: str = "ChatTTS"
    ready: bool


# ── ChatTTS Singleton ─────────────────────────────

_chat = None
_chat_version = "unknown"
_sample_rate = 24000


def _load_model():
    """Load ChatTTS once at startup. Exits if dependencies are missing."""
    global _chat, _chat_version

    try:
        import torch  # noqa: F401
    except ImportError:
        log.error("PyTorch not installed. Run: pip install torch")
        sys.exit(1)

    try:
        import ChatTTS
    except ImportError:
        log.error(
            "ChatTTS not installed.\n"
            "Install from GitHub:\n"
            "  pip install git+https://github.com/2noise/ChatTTS.git\n"
            "Or from local clone:\n"
            "  pip install -e /path/to/ChatTTS"
        )
        sys.exit(1)

    try:
        _chat_version = getattr(ChatTTS, "__version__", "unknown")
    except Exception:
        pass

    log.info(f"Loading ChatTTS (version: {_chat_version})...")
    _chat = ChatTTS.Chat()
    _chat.load(compile=False)
    log.info("ChatTTS model loaded successfully")


def _synthesize(text: str, language: str) -> bytes:
    """Returns WAV bytes (PCM 16-bit, mono)."""
    import numpy as np

    rand_spk = _chat.sample_random_speaker()

    params_infer_code = _chat.InferCodeParams(
        spk_emb=rand_spk,
        temperature=0.3,
        top_P=0.7,
        top_K=20,
    )

    params_refine_text = _chat.RefineTextParams(
        prompt="[oral_2][laugh_0][break_4]",
    )

    wavs = _chat.infer(
        [text],
        params_refine_text=params_refine_text,
        params_infer_code=params_infer_code,
        use_decoder=True,
        skip_refine_text=False,
    )

    audio = wavs[0]
    if len(audio) == 0:
        raise RuntimeError("ChatTTS returned empty audio")

    peak = max(abs(audio.max()), abs(audio.min()))
    if peak > 0:
        audio = audio / peak
    audio = (audio * 32767).astype(np.int16)

    buf = io.BytesIO()
    import scipy.io.wavfile as wavfile
    wavfile.write(buf, _sample_rate, audio)
    return buf.getvalue()


# ── App Lifecycle ─────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield


app = FastAPI(
    title="ChatTTS4TalkServer",
    description="HTTP API wrapper for 2noise/ChatTTS — TTS backend for talk2anything",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(ok=True, ready=_chat is not None)


@app.post("/synthesize", response_model=SynthesizeResponse)
def synthesize(req: SynthesizeRequest):
    if _chat is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    try:
        wav_bytes = _synthesize(req.text, req.language)
        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
        return SynthesizeResponse(ok=True, audio_base64=audio_b64)
    except Exception as e:
        log.exception("Synthesis failed")
        return SynthesizeResponse(ok=False, error=str(e))


# ── Entrypoint ────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    log.info(f"Starting server on http://0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
