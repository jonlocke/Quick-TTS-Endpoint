#!/bin/bash
python3 -m venv ~/qwen-tts-venv
source ~/qwen-tts-venv/bin/activate
export FLASK_DEBUG=1
export QWEN_SPEAKER="Sohee"
uvicorn qwen_speak_server:app --host 0.0.0.0 --port 8765

