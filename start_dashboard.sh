#!/bin/zsh
source .venv/bin/activate
echo "[SYSTEM] Initializing JuniorQuant API Gateway on 127.0.0.1:8000"
uvicorn src.jc_quant.ui.api_gateway:app --host 127.0.0.1 --port 8000
