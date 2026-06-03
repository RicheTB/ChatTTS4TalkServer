# AGENTS.md — ChatTTS4TalkServer

## Project

对 [2noise/ChatTTS](https://github.com/2noise/ChatTTS) 的 FastAPI HTTP 封装。ChatTTS 作为 pip 依赖安装，本仓库仅包含封装层。对接 talk2anything 的 TTS 需求。

技术栈：Python 3.9+ / FastAPI / ChatTTS (PyTorch) / uvicorn。

## Commands

```bash
pip install -r requirements.txt
pip install torch
pip install git+https://github.com/2noise/ChatTTS.git
python server.py              # :8000
```

## Structure

| 文件 | 职责 |
|---|---|
| `server.py` | FastAPI 路由、ChatTTS 模型管理、WAV/base64 编码 |
| `requirements.txt` | fastapi, uvicorn, numpy, scipy |
| `.env.example` | PORT=8000 |
| `.gitignore` | pycache, .env, *.wav |

## Rules

1. 修改前搜索相关代码，不猜测路径
2. 只改与任务直接相关的文件
3. 不顺手重构无关逻辑
4. 新增依赖前说明必要性与替代方案
5. 完成后说明验证结果与剩余风险
