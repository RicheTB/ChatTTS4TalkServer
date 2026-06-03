import json, os, sys, warnings, logging, copy
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[ChatTTS4Talk] %(message)s")
log = logging.getLogger(__name__)

import base64, io
import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# -- Voice Presets --
VOICES_FILE = Path(__file__).parent / "voices.json"
SPEAKERS_DIR = Path(__file__).parent / "speakers"

DEFAULT_VOICES = {
    "warm_male": {
        "name": "温和男声",
        "name_en": "Warm Male",
        "seed": 2,
        "description": "沉稳温和的男性声音，适合叙述和对话"
    },
    "lively_female": {
        "name": "活泼女声",
        "name_en": "Lively Female",
        "seed": 37,
        "description": "活泼开朗的女性声音，适合闲聊和互动"
    },
    "deep_male": {
        "name": "低沉男声",
        "name_en": "Deep Male",
        "seed": 88,
        "description": "低沉有力的男性声音，适合播报和讲解"
    }
}

def _load_or_create_voices() -> dict:
    if VOICES_FILE.exists():
        try:
            with open(VOICES_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if saved:
                log.info(f"Loaded {len(saved)} voices from voices.json")
                return saved
        except Exception as e:
            log.warning(f"Failed to load voices.json: {e}")
    log.info("Creating default voice presets")
    return copy.deepcopy(DEFAULT_VOICES)

# -- Models --
class VoiceInfo(BaseModel):
    id: str; name: str; name_en: str; description: str

class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    language: str = Field(default="zh", pattern=r"^(zh|en)$")
    voice: str = Field(default="warm_male")

class SynthesizeResponse(BaseModel):
    ok: bool
    audio_base64: Optional[str] = None
    format: str = "wav"
    sample_rate: int = 24000
    voice: Optional[str] = None
    error: Optional[str] = None

class HealthResponse(BaseModel):
    ok: bool; model: str = "ChatTTS"; ready: bool
    voices: list[VoiceInfo] = []

# -- ChatTTS Singleton --
_chat = None
_sample_rate = 24000
_voices: dict = {}
_speakers: dict = {}

def _load_model():
    global _chat, _voices, _speakers

    try:
        import torch
    except ImportError:
        log.error("PyTorch not installed.")
        sys.exit(1)

    try:
        import ChatTTS
    except ImportError:
        log.error("ChatTTS not installed.")
        sys.exit(1)

    log.info("Loading ChatTTS from HuggingFace cache...")
    _chat = ChatTTS.Chat()
    _chat.load(source="huggingface", compile=False)
    log.info("ChatTTS model loaded")

    _voices = _load_or_create_voices()
    _speakers = {}
    SPEAKERS_DIR.mkdir(parents=True, exist_ok=True)

    for voice_id, cfg in _voices.items():
        seed = cfg.get("seed", 0)
        spk_file = SPEAKERS_DIR / f"{voice_id}.txt"
        name = cfg.get("name", voice_id)

        if spk_file.exists():
            spk = spk_file.read_text(encoding="utf-8").strip()
            log.info(f"  Voice [{voice_id}] {name} -- loaded from speakers/{voice_id}.txt")
        else:
            import torch
            torch.manual_seed(seed)
            spk = _chat.sample_random_speaker()
            spk_file.write_text(spk, encoding="utf-8")
            log.info(f"  Voice [{voice_id}] {name} (seed={seed}) -- sampled and saved")

        _speakers[voice_id] = spk

    try:
        with open(VOICES_FILE, "w", encoding="utf-8") as f:
            json.dump(_voices, f, ensure_ascii=False, indent=2)
        log.info(f"Voice presets saved to {VOICES_FILE}")
    except Exception as e:
        log.warning(f"Could not save voices.json: {e}")

def _get_voice_list() -> list[VoiceInfo]:
    return [VoiceInfo(id=vid, name=cfg.get("name", vid),
            name_en=cfg.get("name_en", vid),
            description=cfg.get("description", ""))
            for vid, cfg in _voices.items()]

def _synthesize(text: str, language: str, voice_id: str) -> bytes:
    spk = _speakers.get(voice_id)
    if spk is None:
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

# -- HTML Page --
STATUS_PAGE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ChatTTS4Talk Server</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0; min-height: 100vh; display: flex; justify-content: center; padding: 40px 20px; }
.container { max-width: 720px; width: 100%; }
h1 { font-size: 1.8rem; color: #38bdf8; margin-bottom: 8px; }
.subtitle { color: #94a3b8; margin-bottom: 32px; font-size: 0.95rem; }
.card { background: #1e293b; border-radius: 12px; padding: 24px; margin-bottom: 20px; border: 1px solid #334155; }
.card h2 { font-size: 1.1rem; color: #e2e8f0; margin-bottom: 16px; }
.status-row { display: flex; align-items: center; gap: 10px; margin-bottom: 12px; }
.dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.dot.on { background: #22c55e; box-shadow: 0 0 8px #22c55e66; }
.dot.off { background: #ef4444; }
.tag { display: inline-block; padding: 2px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600; }
.tag.on { background: #166534; color: #86efac; }
.tag.off { background: #7f1d1d; color: #fca5a5; }
.voice-list { display: flex; flex-wrap: wrap; gap: 10px; }
.voice-card { background: #0f172a; border-radius: 8px; padding: 14px; flex: 1; min-width: 180px; border: 1px solid #334155; }
.voice-card h3 { font-size: 0.95rem; color: #f1f5f9; }
.voice-card .id { font-size: 0.75rem; color: #64748b; font-family: monospace; }
.voice-card .desc { font-size: 0.8rem; color: #94a3b8; margin-top: 4px; }
.voice-card .seed { font-size: 0.7rem; color: #475569; margin-top: 2px; }
textarea { width: 100%; background: #0f172a; border: 1px solid #334155; border-radius: 8px; color: #e2e8f0; padding: 12px; font-size: 0.95rem; resize: vertical; min-height: 60px; }
select, button { padding: 10px 16px; border-radius: 8px; font-size: 0.9rem; border: none; cursor: pointer; }
select { background: #0f172a; color: #e2e8f0; border: 1px solid #334155; }
button { background: #38bdf8; color: #0f172a; font-weight: 600; }
button:hover { background: #7dd3fc; }
button.stop { background: #ef4444; color: #fff; }
button.stop:hover { background: #f87171; }
.controls { display: flex; gap: 10px; margin-top: 12px; align-items: center; }
.audio-result { margin-top: 16px; display: none; }
.audio-result.show { display: block; }
.audio-result audio { width: 100%; margin-top: 8px; }
.info { font-size: 0.8rem; color: #64748b; margin-top: 6px; }
.spinner { display: none; width: 20px; height: 20px; border: 2px solid #334155; border-top-color: #38bdf8; border-radius: 50%; animation: spin 0.8s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<div class="container">
<h1>ChatTTS4Talk Server</h1>
<p class="subtitle">HTTP API wrapper for 2noise/ChatTTS</p>

<div class="card">
<h2>服务状态</h2>
<div class="status-row">
<span class="dot on" id="statusDot"></span>
<span id="statusText">运行中</span>
<span class="tag on" id="statusTag">READY</span>
</div>
<p class="info">模型: ChatTTS | 采样率: 24000 Hz | 格式: WAV/PCM 16-bit</p>
</div>

<div class="card">
<h2>可用音色 (<span id="voiceCount">3</span>)</h2>
<div class="voice-list" id="voiceList"></div>
</div>

<div class="card">
<h2>语音合成测试</h2>
<textarea id="textInput" placeholder="输入要合成的文本...">你好，欢迎使用 ChatTTS 语音合成服务。</textarea>
<div class="controls">
<select id="voiceSelect"></select>
<button onclick="synthesize()">合成语音</button>
<div class="spinner" id="spinner"></div>
</div>
<div class="audio-result" id="audioResult">
<audio id="audioPlayer" controls></audio>
</div>
</div>

<div class="card">
<h2>服务控制</h2>
<div class="controls">
<button class="stop" onclick="shutdown()">关闭服务</button>
</div>
</div>
</div>

<script>
async function loadStatus() {
try {
const r = await fetch('/health');
const d = await r.json();
document.getElementById('statusDot').className = 'dot ' + (d.ready ? 'on' : 'off');
document.getElementById('statusText').textContent = d.ready ? '运行中' : '未就绪';
const tag = document.getElementById('statusTag');
tag.textContent = d.ready ? 'READY' : 'LOADING';
tag.className = 'tag ' + (d.ready ? 'on' : 'off');

// Render voices
const list = document.getElementById('voiceList');
const sel = document.getElementById('voiceSelect');
list.innerHTML = '';
sel.innerHTML = '';
d.voices.forEach(v => {
list.innerHTML += '<div class="voice-card"><h3>' + v.name + '</h3><div class="id">' + v.id + '</div><div class="desc">' + v.description + '</div></div>';
sel.innerHTML += '<option value="' + v.id + '">' + v.name + '</option>';
});
document.getElementById('voiceCount').textContent = d.voices.length;
} catch(e) {
document.getElementById('statusDot').className = 'dot off';
document.getElementById('statusText').textContent = '无法连接';
const tag = document.getElementById('statusTag');
tag.textContent = 'OFFLINE';
tag.className = 'tag off';
}
}

async function synthesize() {
const text = document.getElementById('textInput').value.trim();
if (!text) return;
const voice = document.getElementById('voiceSelect').value;
const btn = event.target;
const spinner = document.getElementById('spinner');
btn.disabled = true;
spinner.style.display = 'inline-block';
document.getElementById('audioResult').classList.remove('show');

try {
const r = await fetch('/synthesize', {
method: 'POST',
headers: {'Content-Type': 'application/json'},
body: JSON.stringify({text, voice})
});
const d = await r.json();
if (d.ok && d.audio_base64) {
const audio = document.getElementById('audioPlayer');
audio.src = 'data:audio/wav;base64,' + d.audio_base64;
document.getElementById('audioResult').classList.add('show');
audio.play();
}
} catch(e) {
alert('合成失败: ' + e.message);
} finally {
btn.disabled = false;
spinner.style.display = 'none';
}
}

async function shutdown() {
if (!confirm('确定要关闭 ChatTTS4Talk 服务吗？')) return;
try {
await fetch('/shutdown', {method: 'POST'});
setTimeout(loadStatus, 2000);
} catch(e) {
loadStatus();
}
}

loadStatus();
</script>
</body>
</html>"""

# -- App --
@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield

app = FastAPI(
    title="ChatTTS4TalkServer",
    description="HTTP API wrapper for 2noise/ChatTTS",
    version="0.4.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(content=STATUS_PAGE)

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(ok=True, ready=_chat is not None,
                          voices=_get_voice_list() if _chat else [])

@app.get("/voices", response_model=list[VoiceInfo])
def list_voices():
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

@app.post("/shutdown")
def shutdown():
    log.info("Shutdown requested via API")
    os._exit(0)

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    log.info(f"Starting server on http://0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
