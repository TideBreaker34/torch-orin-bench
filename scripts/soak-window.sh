#!/bin/bash
# Soak window: run torch-server as the API surface for 30 min (streaming, tool calls,
# multi-turn, tok/s via the OpenAI-compatible API), then restore the original model
# server UNCONDITIONALLY (EXIT trap). Edit SERVICE / PORT to match your own setup.
# Planned harness; the soak had not been run when this repo was published.
set -u
cd "$(dirname "$0")"
SERVICE="${SERVICE:-llm-server.service}"
PORT="${PORT:-11522}"
LOG=soak-window.log
say(){ echo "[$(date -u +%H:%M:%S)] $*" >> "$LOG"; }

restore(){
  say "restoring $SERVICE"
  pkill -f "torch_server" 2>/dev/null
  systemctl --user start "$SERVICE"
  for i in $(seq 1 60); do
    ss -tln 2>/dev/null | grep -q ":$PORT " && { say "model server back on :$PORT"; return 0; }
    sleep 2
  done
  say "WARNING: model server not back after 120s"
}
trap restore EXIT

say "soak start"
if [ ! -x .venv-server/bin/python ]; then
  python3 -m venv .venv-server
  .venv-server/bin/pip install -q tokenizers==0.23.3 jinja2==3.1.6 markupsafe==3.0.4 pillow==13.0.0
fi

say "stopping $SERVICE"
systemctl --user stop "$SERVICE"
for i in $(seq 1 30); do
  ss -tln 2>/dev/null | grep -q ":$PORT " || { say "model server stopped"; break; }
  sleep 1
done

say "starting torch-server on :8080"
PYTHONPATH=torch/server .venv-server/bin/python -m torch_server \
  --library build/libtorch_engine.so --torch-bin build/torch \
  --model models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --draft models/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --context 16384 --port 8080 >> soak-server.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do
  curl -s -o /dev/null http://127.0.0.1:8080/v1/models && { say "torch-server up"; break; }
  sleep 2
done

.venv-server/bin/python soak_client.py >> "$LOG" 2>&1
say "client loop done"

kill $SRV 2>/dev/null
wait $SRV 2>/dev/null
say "soak end; results in soak-results.json"