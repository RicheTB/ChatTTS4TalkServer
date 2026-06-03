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
  GET  /health       → {"ok": true, "model": "ChatTTS", "ready": true, "voices": [...]}
  POST /synthesize   → {"ok": true, "audio_base64": "...", "format": "wav", "sample_rate": 24000}
"""
import base64
import io
import json
import os
import sys
import warnings
import logging
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[ChatTTS4Talk] %(message)s")
log = logging.getLogger(__name__)

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ── Voice Presets ─────────────────────────────────

VOICES_FILE = Path(__file__).parent / "voices.json"

# Default presets using fixed seeds. ChatTTS samples speakers from a
# Gaussian distribution; fixing the seed gives a deterministic voice.
# Users can customize by editing voices.json or calling sample_random_speaker()
# with their own seeds and saving the embedding.
DEFAULT_VOICES = {
    "warm_male": {
        "name": "温和男声",
        "name_en": "Warm Male",
        "seed": 2,
        "description": "沉稳温和的男性声音，适合叙述和对话"
    },
    "clear_female": {
        "name": "清亮女声",
        "name_en": "Clear Female",
        "seed": 42,
        "description": "清晰明亮的女性声音，适合助手和客服"
    },
    "calm_neutral": {
        "name": "沉稳中性",
        "name_en": "Calm Neutral",
        "seed": 111,
        "description": "中性沉稳的声音，适合播报和通知"
    }
}


def _load_or_create_voices() -> dict:
    """Load voice presets from voices.json, or create from defaults."""
    if VOICES_FILE.exists():
        try:
            with open(VOICES_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if saved:
                log.info(f"Loaded {len(saved)} voices from voices.json")
                return saved
        except Exception as e:
            log.warning(f"Failed to load voices.json: {e}")

    log.info("Creating default voice presets (seeds will be sampled at model load)")
    # Deep copy defaults
    import copy
    return copy.deepcopy(DEFAULT_VOICES)


# ── Request / Response Models ─────────────────────

class VoiceInfo(BaseModel):
    id: str
    name: str
    name_en: str
    description: str


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000,
                      description="Text to synthesize")
    language: str = Field(default="zh", pattern=r"^(zh|en)$",
                          description="Language code: zh or en")
    voice: str = Field(default="warm_male",
                       description="Voice preset ID to use")


class SynthesizeResponse(BaseModel):
    ok: bool
    audio_base64: Optional[str] = None
    format: str = "wav"
    sample_rate: int = 24000
    voice: Optional[str] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    ok: bool
    model: str = "ChatTTS"
    ready: bool
    voices: list[VoiceInfo] = []


# ── ChatTTS Singleton ─────────────────────────────

_chat = None
_chat_version = "unknown"
_sample_rate = 24000
_voices: dict = {}
_speakers: dict = {}  # voice_id → spk_emb tensor


def _load_model():
    """Load ChatTTS once, then sample speaker embeddings for each voice preset."""
    global _chat, _chat_version, _voices, _speakers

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
            "  pip install git+https://github.com/2noise/ChatTTS.git"
        )
        sys.exit(1)

    try:
        _chat_version = getattr(ChatTTS, "__version__", "unknown")
    except Exception:
        pass

    log.info(f"Loading ChatTTS (version: {_chat_version})...")
    _chat = ChatTTS.Chat()
    _chat.load(compile=False)
    log.info("ChatTTS model loaded")

    # Load voice presets and sample speakers
    _voices = _load_or_create_voices()
    _speakers = {}

    for voice_id, cfg in _voices.items():
        seed = cfg.get("seed", 0)
        spk = _chat.sample_random_speaker(seed=seed)
        _speakers[voice_id] = spk
        name = cfg.get("name", voice_id)
        log.info(f"  Voice [{voice_id}] {name} (seed={seed}) — ready")

    # Save voices.json with the generated config for user reference
    try:
        with open(VOICES_FILE, "w", encoding="utf-8") as f:
            json.dump(_voices, f, ensure_ascii=False, indent=2)
        log.info(f"Voice presets saved to {VOICES_FILE}")
    except Exception as e:
        log.warning(f"Could not save voices.json: {e}")


def _get_voice_list() -> list[VoiceInfo]:
    return [
        VoiceInfo(
            id=vid,
            name=cfg.get("name", vid),
            name_en=cfg.get("name_en", vid),
            description=cfg.get("description", "")
        )
        for vid, cfg in _voices.items()
    ]


def _synthesize(text: str, language: str, voice_id: str) -> bytes:
    """Returns WAV bytes (PCM 16-bit, mono) using the specified voice."""
    import numpy as np

    spk = _speakers.get(voice_id)
    if spk is None:
        # Fall back to first available voice
        fallback = next(iter(_speakers.keys()), None)
        if fallback is None:
            raise RuntimeError("No voice presets available")
        voice_id = fallback
        spk = _speakers[voice_id]

    params_infer_code = _chat.InferCodeParams(
        spk_emb=spk,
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
    version="0.3.0",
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
    return HealthResponse(
        ok=True,
        ready=_chat is not None,
        voices=_get_voice_list() if _chat else []
    )


@app.get("/voices", response_model=list[VoiceInfo])
def list_voices():
    """Return all available voice presets."""
    if _chat is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return _get_voice_list()


@app.post("/synthesize", response_model=SynthesizeResponse)
def synthesize(req: SynthesizeRequest):
    if _chat is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    voice_id = req.voice
    if voice_id not in _speakers:
        available = ", ".join(_speakers.keys())
        log.warning(f"Unknown voice '{voice_id}', available: {available}")
        voice_id = next(iter(_speakers.keys()), voice_id)

    try:
        wav_bytes = _synthesize(req.text, req.language, voice_id)
        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
        return SynthesizeResponse(ok=True, audio_base64=audio_b64, voice=voice_id)
    except Exception as e:
        log.exception("Synthesis failed")
        return SynthesizeResponse(ok=False, error=str(e))


# ── Entrypoint ────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    log.info(f"Starting server on http://0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
