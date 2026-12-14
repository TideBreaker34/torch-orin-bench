![Torch on Orin — TideBreaker34 independent benchmark on a Jetson AGX Orin 64 GB](preview.png)

# I benchmarked skipauthenticate/torch on a Jetson AGX Orin 64 GB — the 60–70 tok/s claim did not reproduce

Independent benchmark of [skipauthenticate/torch](https://github.com/skipauthenticate/torch) (a Jetson-only LLM engine for Qwen4-35B-A3B / Qwen3.8-Flash-Next) on my Jetson AGX Orin 64 GB developer kit, using the project's own benchmark protocol, on a non-stock JetPack.

**TL;DR — medians, measured on my board (JetPack 6 / CUDA 12.6 / MODE_50W), project's own protocol:**

| Workload | Plain | With spec (MTP draft) | Project's headline |
|---|---|---|---|
| Code review | 38.2 | **47.2** | 73.6 |
| Prose | 38.2 | **46.3** | 69.7 |
| Repetition | 38.2 | **95.9** | 395.1 |

The 60–70 tok/s claim did not reproduce on my board. Everything here was measured on the board; numbers that were not measured are marked as such. Raw result JSONs from both runs: [`results/`](results/). The scripts that produced them: [`scripts/`](scripts/).

---

## Why I ran this

A commenter on r/NvidiaJetson reported that vLLM gives ~25 tok/s with Qwen4 at Q4, while Torch gives 60–70 tok/s with Q6. I have an AGX Orin 64 GB, so I built Torch, ran its official benchmark protocol, and checked the claim against my own board.

Short version: **the claim did not reproduce on mine.** With speculative decoding I measured 47.2 / 46.3 tok/s on the two realistic workloads — about 2x the vLLM figure the commenter quoted, but well below the 60–70 claim and below the project's own headline numbers on the same engine version. Full numbers, method and caveats below.

## The box

| | |
|---|---|
| Board | NVIDIA Jetson AGX Orin Developer Kit, 64 GB unified memory |
| Software | L4T R36.5.0 (JetPack 6), CUDA 12.6 (nvcc V12.6.68) |
| Power mode | `MODE_50W` (`nvpmodel -q`); GPU max 816 MHz. Every number below is at 50 W |
| Engine under test | skipauthenticate/torch 0.8.15, commit `9381d89` — the same version as the project's README headline measurements |
| Model | Qwen4-35B-A3B UD-Q6_K_XL (revision `85a51187`), 2 shards, ~52 GB on disk; shard sha256s verified against the project's `docs/model-files.md` |
| Draft model | `mtp-Qwen4-35B-A3B-Q8_0.gguf` (revision `400b9113`), sha256-verified — for the speculative-decoding run |

## Building Torch on JetPack 6

The project's README requires JetPack 7 (CUDA 13), and its installer hard-refuses other versions. My board is on JetPack 6 / CUDA 12.6, so I built the engine manually as a workaround:

- cmake 3.24 via a project-local venv (the system cmake is 3.22, too old for the build files).
- The engine and CLI compiled clean on CUDA 12.6. `torch inspect --header-only` parsed the real model header (`qwen4exp`, 41 blocks, `apache-2.0`), so the engine does run on this board.
- Six parity **test** files fail to compile on GCC/aarch64 because they use `_Float16`, which GCC does not provide on arm (a clang-ism). This is a portability bug in the test code, not the engine; I reported it and offered a fix PR in [skipauthenticate/torch#41](https://github.com/skipauthenticate/torch/issues/41).

Whether CUDA 13 changes the benchmark numbers is unknown — it is the first caveat below.

## Method

The project's own protocol, from `docs/benchmarking.md`:

- 3 workloads (code review / prose / repetition), 3 fresh prompts each.
- Greedy decoding (temperature 0, seed recorded), 256 generated tokens per request, medians of three.
- This build is pre-M6, so prompts are 1,491–1,493 tokens rather than 4,096. The project's docs document this (prompts are 1,455–1,529 tokens until sparse attention / prefill lands, and decode numbers carry over within ~1% per their `benchmarking.md`).

Two runs:

1. **Plain decode** — no speculative decoding.
2. **Speculative decoding** — same protocol plus `--draft` (the MTP layer above), `--spec 5`, `--spec-policy adaptive-stop`, `--swap 32`, `--swap-prompt 0`. Draft variants and vocab left at Torch defaults (`stream:full`), not the tuned `stream:40960` from the docs example — a stated caveat, not a hidden difference.

Between runs I stopped the one model server running on the board so nothing else touched the GPU, and restored it unconditionally (the scripts do this with an `EXIT` trap).

## Results

Median decode tok/s, measured on my board, 2026-12-13/14:

| Workload | Plain | With spec (`--spec 5`, MTP draft) | Project's headline (0.8.15, with spec) |
|---|---|---|---|
| Code review | 38.24 | **47.19** | 73.6 |
| Prose | 38.22 | **46.25** | 69.7 |
| Repetition | 38.17 | **95.91** | 395.1 |

Raw JSONs: [`results/bench-results-20261213.json`](results/bench-results-20261213.json) (plain) and [`results/bench-results-spec-20261214.json`](results/bench-results-spec-20261214.json) (spec). Each records the engine commit, model sha256, board identity, power mode and per-request stats.

### Run quality

From the result JSONs, both runs were clean:

- All 10,240 experts resident; 0 misses, 0 hedged reads, 0 swaps.
- Lowest `MemAvailable` during a run: 26.2 GiB — no memory pressure, no throttling.
- The model server was stopped during measurement; nothing else used the GPU.

## Verdict on the claim

The claim was "60–70 tok/s with Q6, vs ~25 on vLLM." On my board:

- **Not reproduced.** With speculative decoding I get 47.2 / 46.3 tok/s on the two realistic workloads. That is above the ~25 vLLM figure the commenter quoted — so Torch is clearly faster than vLLM here — but well below the 60–70 claim, and below the project's own 73.6 / 69.7 headline on the same engine version (`9381d89`). The repetition workload: 95.9 vs their 395.1.
- The claim may well reproduce on a stock JetPack 7 board. If you have one, running the project's bench and comparing would be genuinely useful — that comparison is the missing data point.

## Caveats (stated up front)

1. **CUDA 12.6 vs the required 13.** The engine compiled and ran correctly on this board, but whether CUDA 13 changes the numbers is unknown.
2. **Untuned draft variants.** The spec run used Torch defaults (`stream:full`) for draft-variants/vocab, not the tuned `stream:40960` from the docs example. This may cost some of the spec-mode speedup.
3. **Pre-M6 prompt length.** Prompts are ~1.5k tokens, not 4,096, per the project's own documented limitation of this build.
4. **One board, one power mode.** 64 GB AGX Orin at `MODE_50W`. Results are not a general claim about all Orin boards or power modes.

## What's in this repo

| Path | What it is |
|---|---|
| `README.md` | This write-up |
| `ENVIRONMENT.md` | Verified environment details (versions, sha256s, build notes) |
| `results/bench-results-20261213.json` | Raw results, plain decode run |
| `results/bench-results-spec-20261214.json` | Raw results, spec-enabled run |
| `scripts/bench-window.sh` | Window 1: stop model server → plain bench → restore server unconditionally |
| `scripts/bench-window2.sh` | Window 2: same, spec-enabled |
| `scripts/download-models.sh` | Model + draft download with sha256 verification |
| `scripts/soak-window.sh`, `scripts/soak_client.py` | A 30-minute soak harness (torch-server as the API surface, then auto-restore) — planned, results not yet in |

No model files and no third-party code are included; the scripts reference paths relative to a local checkout of the Torch repo and its model downloads.

## Reproducing it

1. Build Torch per the project's instructions (on JetPack 6 you will need the CUDA 12.6 workaround described above).
2. Download the model shards and draft file, verifying sha256s against the project's `docs/model-files.md` (`scripts/download-models.sh` does this).
3. Run `scripts/bench-window.sh` (plain) and `scripts/bench-window2.sh` (spec). Each stops any model server listening on port 11522, runs the bench, and restores the server on exit — edit the `SERVICE` variable at the top of each script to match your own server unit.

## The portability bug I found

Six parity test files (`gemv`, `gemm`, `attention`, `bounded_argmax`, `indexer`, `vision`) fail to compile on GCC/aarch64 because they use `_Float16`, which GCC does not provide on arm. A small fix — replacing it with `__fp16` or including `cuda_fp16.h` — would make the test suite build on GCC toolchains. I offered this as a PR in [issue #41](https://github.com/skipauthenticate/torch/issues/41).

---

Numbers in this repo come from my board only. If you reproduce them on different hardware or a stock JetPack 7, I would genuinely like to see the comparison — open an issue.

Licence: code and scripts under [MIT](LICENSE).