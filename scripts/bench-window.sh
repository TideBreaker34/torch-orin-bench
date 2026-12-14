#!/bin/bash
# Benchmark window 1 (plain decode): stop the model server running on this board,
# run Torch's official workload protocol, restore the server UNCONDITIONALLY (EXIT trap).
# Edit SERVICE / PORT to match your own model server unit and port.
set -u
cd "$(dirname "$0")"
SERVICE="${SERVICE:-llm-server.service}"
PORT="${PORT:-11522}"
LOG=bench-window.log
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

say "window start; free before stop:"; free -g | head -2 | tail -1 >> "$LOG"
say "stopping $SERVICE"
systemctl --user stop "$SERVICE"
for i in $(seq 1 30); do
  ss -tln 2>/dev/null | grep -q ":$PORT " || { say "server stopped"; break; }
  sleep 1
done
free -g | head -2 | tail -1 >> "$LOG"

say "running bench: 3 workloads x 3 prompts, greedy, 256 tokens"
timeout 2400 python3 torch/bench/run_workloads.py \
  --torch build/torch \
  --model models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --out bench-results-20261213.json >> "$LOG" 2>&1
BENCH_EXIT=$?
say "bench exit=$BENCH_EXIT"

say "window end"