# Environment (verified)

- NVIDIA Jetson AGX Orin 64 GB developer kit
- JetPack R36 (JetPack 6), CUDA 12.6 (nvcc V12.6.68), MODE_50W
- NOTE: skipauthenticate/torch requires JetPack 7 (CUDA 13); built here with CUDA 12.6 as a workaround
- cmake 3.24+ via project-local venv (system cmake 3.22)
- Engine: torch 0.8.15, commit 9381d89
- Model: Qwen4-35B-A3B UD-Q6_K_XL (revision 85a51187), shards sha256-verified against the repo's docs/model-files.md
- Draft: mtp-Qwen4-35B-A3B-Q8_0.gguf (revision 400b9113), sha256-verified
- Benchmark window: the model server normally running on the board was stopped during measurement; nothing else used the GPU
