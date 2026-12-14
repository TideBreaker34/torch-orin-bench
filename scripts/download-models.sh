#!/bin/bash
set -u
cd "$(dirname "$0")"
R="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c"
declare -A H=(
 ["UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"]="078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d"
 ["UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"]="537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"
 ["MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"]="09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6"
)
for f in "${!H[@]}"; do
  out="models/$(basename "$f")"
  [ -f "$out" ] && continue
  echo "downloading $f"
  curl -sL -C - -o "$out" "$R/$f" || { echo "FAIL $f"; exit 1; }
  got=$(sha256sum "$out" | cut -d' ' -f1)
  if [ "$got" != "${H[$f]}" ]; then echo "SHA MISMATCH $f got=$got"; exit 1; fi
  echo "OK $f sha256 verified"
done
echo ALL_MODELS_VERIFIED
