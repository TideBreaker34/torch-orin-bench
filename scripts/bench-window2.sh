#!/bin/bash
# Benchmark window 2 (speculative decoding): stop the model server, run the same protocol
# as window 1 plus --draft (MTP, sha256-verified) --spec 5 --spec-policy adaptive-stop
# --swap 32 --swap-prompt 0. Draft variants/vocab left at Torch defaults (stream:full);
# caveat noted in the README. Restore the server UNCONDITIONALLY (EXIT trap).
# Edit SERVICE / PORT to match your own model server unit and port.
set -u
cd "$(dirname "$0")"
SERVICE="${SERVICE:-llm-server.service}"
PORT="${PORT:-11522}"
LOG=bench-window2.log
say(){ echo "[$(date -u +%H:%M:%S)] $*" >> "$LOG"; }

restart_server(){
  say "restarting $SERVICE"
  systemctl --user start "$SERVICE"
  for i in $(seq 1 60); do
    ss -tln 2>/dev/null | grep -q ":$PORT " && { say "server back on :$PORT"; return 0; }
    sleep 2
  done
  say "WARNING: server not back after 120s"
}
trap restart_server EXIT

say "window 2 start (spec-enabled)"
free -g | head -2 | tail -1 >> "$LOG"
say "stopping $SERVICE"
systemctl --user stop "$SERVICE"
for i in $(seq 1 30); do
  ss -tln 2>/dev/null | grep -q ":$PORT " || { say "server stopped"; break; }
  sleep 1
done

say "running bench WITH speculative decoding"
timeout 2400 python3 torch/bench/run_workloads.py \
  --torch build/torch \
  --model models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --spec-args "--draft models/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec 5 --spec-policy adaptive-stop --swap 32 --swap-prompt 0" \
  --out bench-results-spec-20261214.json >> "$LOG" 2>&1
say "bench exit=$?"

say "window 2 end"