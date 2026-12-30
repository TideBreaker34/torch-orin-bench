# Torch V4 LoRA delta kernels — matched task battery

Benchmark results for the native fused/parallel LoRA **delta** kernels added in Torch V4,
measured on a NVIDIA Jetson AGX Orin 64 GB (50W power mode). This is a companion to the
engine source published at:

- Torch commit: [`99a0031aa09e0d89fa7720636d25fefa9bf7b3d2`](https://github.com/TideBreaker34/torch/commit/99a0031aa09e0d89fa7720636d25fefa9bf7b3d2)
- Branch: [`v4-lora-delta-kernels`](https://github.com/TideBreaker34/torch/tree/v4-lora-delta-kernels)
- Upstream base: `skipauthenticate/torch` @ `8aad1bdb8182f167c8c4a7ef4d6129039ca7cce1` (MIT)

Raw data: [`v4-lora-delta-task-battery-20261229.json`](v4-lora-delta-task-battery-20261229.json).

## What was measured

V4 adds native fused/parallel LoRA delta kernels (CUDA + CPU reference) to recover the
LoRA decode overhead measured in V3. The goal was to keep task wall-time overhead at or
below 5% while preserving exact output on the adapter-disabled path.

Method: a **matched 3-config task battery** — adapter **off / V3 / V4**, 5 deterministic
QA tasks × 2 runs each (30 runs total). Each task is scored first-attempt and all-runs.
Tasks: `fib_even_sum`, `collatz_length`, `plate_area`, `cantilever_deflection`,
`primes_below_12`.

## Results

| Config | Tasks (first-attempt) | Tasks (all-runs) | Mean wall (s) | Reasoning tokens (total) |
| :--- | :--- | :--- | :--- | :--- |
| off  | 5/5 | 10/10 | 1.332 | 532 |
| V3   | 5/5 | 10/10 | 1.449 | 532 |
| V4   | 5/5 | 10/10 | **1.371** | **510** |

**Task wall-time overhead** (vs the adapter-off baseline):

- V3 reference: **8.78%**
- V4: **2.93%** — meets the ≤5% target.

V4 also reduces total reasoning tokens from 532 (off/V3) to 510 while keeping every task
passing, i.e. it is both faster and more token-efficient than V3 on this battery.

## Context

- Configured context: **262144** tokens.
- Validated prompt length in this battery: **24065** prompt tokens.
- This is **not** a full-context claim; the battery exercises a ~24k-token prompt, not the
  full 262144-token window.

## Limitations (stated up front)

- **No raw-decode speedup claim.** The raw matched decode baseline (base tok/s) was not
  captured in the final run, so the throughput gate is recorded REVIEW. The supported
  claims are the task-battery results above only.
- **No rerun / binary-parity claim.** The benchmark ran on the accepted V4 runtime *before*
  release-only sanitation of the source package. The published source candidate has not been
  re-benchmarked, so no claim is made that the public candidate binaries are byte-identical
  to the benchmarked runtime.
- **Two focused CPU tests are unresolved environment-dependent failures** (recorded, not
  PASS): `test_thinking` and `test_race_shape_render`. Both depend on the external
  tokenizer chat template rendering the think block without the newlines those tests
  expect; the server delegates rendering entirely to that template, so the mismatch is
  environmental, not a code defect.

## Reproducing it

The battery is driven by the Torch server's OpenAI-compatible API with a deterministic QA
harness. With the V4 engine built and the exported tokenizer available:

```sh
# 1. Build the V4 engine (CUDA) and the CPU-side tests
cmake -S . -B build && cmake --build build -j

# 2. Start the server with the adapter configuration under test
#    (off / V3 / V4 selects the LoRA delta path); point at the exported tokenizer.
TORCH_TOKENIZER_DIR=<tokenizer-export dir> \
  ./build/torch-server --model <model.gguf> --port 8080 &

# 3. Run the matched task battery for each config and collect per-task metrics
#    (wall_s, prompt_s, decode_s, tok/s, reasoning_tokens, completion_tokens, qa).
#    The harness scores first-attempt and all-runs and emits the TSV/JSON used here.
```

The per-run numbers behind the tables above are in
[`v4-lora-delta-task-battery-20261229.json`](v4-lora-delta-task-battery-20261229.json)
(`results[]`, one row per config × task × run).

## Provenance

- Engine source: `TideBreaker34/torch` branch `v4-lora-delta-kernels`, commit
  `99a0031aa09e0d89fa7720636d25fefa9bf7b3d2` (signed).
- Board: NVIDIA Jetson AGX Orin 64 GB, 50W power mode.
- License: MIT (see repo `LICENSE`); upstream `skipauthenticate/torch` attribution preserved.
