# ChatTTS4TalkServer

HTTP API wrapper for [2noise/ChatTTS](https://github.com/2noise/ChatTTS). Lightweight REST interface for text-to-speech — designed as the TTS backend for [talk2anything](https://github.com/RicheTB/talk2anything).

## Quickstart

```bash
pip install torch
pip install git+https://github.com/2noise/ChatTTS.git
pip install -r requirements.txt
python server.py
```

First run downloads ~2 GB model weights. Server listens on `http://localhost:8000`.

## API

### `GET /health`

```json
{ "ok": true, "model": "ChatTTS", "ready": true }
```

### `POST /synthesize`

```json
{ "text": "你好，欢迎使用语音对话。", "language": "zh" }
```

→ `{ "ok": true, "audio_base64": "...", "format": "wav", "sample_rate": 24000 }`

| Field | Notes |
|---|---|
| `text` | 1–2000 characters |
| `language` | `"zh"` or `"en"` |
| `audio_base64` | PCM 16-bit, 24000 Hz, mono WAV |

## Config

| Variable | Default |
|---|---|
| `PORT` | `8000` |
