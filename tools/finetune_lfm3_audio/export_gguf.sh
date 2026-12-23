#!/usr/bin/env bash
# Convert a merged BF16 LFM3-Audio-2B directory to GGUF (F16) and quantize to
# BOTH Q4_0 and IQ4_XS, printing exact byte sizes and SHA-256 hashes ready for
# app/src/main/java/dev/offlineflow/model/ModelManager.kt.
#
# Because LoRA fine-tuning keeps the audio encoder & projector frozen, only the
# text LM GGUF is rebuilt (`convert_hf_to_gguf.py` skips `_media_prefixes` via
# `third_party/llama.cpp/conversion/lfm3.py`); pair with stock mmproj-LFM3-Audio-2B-Q4_K_M.gguf.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: export_gguf.sh <merged_bf16_dir> <out_dir> [model_prefix] [--keep-f16]

Examples:
  ./export_gguf.sh ./runs/v1/merged_bf16 ./runs/v1/gguf
  ./export_gguf.sh ./runs/v1/merged_bf16 ./runs/v1/gguf LFM3-Audio-2B-Hearsay-v1 --keep-f16

Environment overrides:
  LLAMA_CPP_DIR    Path to llama.cpp checkout (default: <repo>/third_party/llama.cpp)
  LLAMA_QUANTIZE   Path to llama-quantize binary
  PYTHON_BIN       Python interpreter with torch + gguf installed (default: python3)
EOF
}

if [[ $# -lt 2 ]]; then
  usage
  exit 1
fi

MERGED_DIR="$1"
OUT_DIR="$2"
MODEL_PREFIX="${3:-LFM3-Audio-2B-Hearsay}"
KEEP_F16=0
for arg in "$@"; do
  if [[ "$arg" == "--keep-f16" ]]; then
    KEEP_F16=1
  fi
done
if [[ "$MODEL_PREFIX" == "--keep-f16" ]]; then
  MODEL_PREFIX="LFM3-Audio-2B-Hearsay"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$REPO_ROOT/third_party/llama.cpp}"
CONVERT_SCRIPT="$LLAMA_CPP_DIR/convert_hf_to_gguf.py"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -d "$MERGED_DIR" ]]; then
  echo "ERROR: merged BF16 directory not found: $MERGED_DIR" >&2
  exit 1
fi
if [[ ! -f "$CONVERT_SCRIPT" ]]; then
  echo "ERROR: convert_hf_to_gguf.py not found at $CONVERT_SCRIPT" >&2
  exit 1
fi

# Locate llama-quantize
if [[ -z "${LLAMA_QUANTIZE:-}" ]]; then
  for cand in \
    "$(command -v llama-quantize 2>/dev/null || true)" \
    "$LLAMA_CPP_DIR/build/bin/llama-quantize" \
    "/Users/kushagrakshatri/hearsay-shootout/llama-bin/llama-b13597/llama-quantize"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      LLAMA_QUANTIZE="$cand"
      break
    fi
  done
fi
if [[ -z "${LLAMA_QUANTIZE:-}" || ! -x "$LLAMA_QUANTIZE" ]]; then
  echo "ERROR: llama-quantize not found. Set LLAMA_QUANTIZE=/path/to/llama-quantize." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

F16_GGUF="$OUT_DIR/${MODEL_PREFIX}-F16.gguf"
Q4_0_GGUF="$OUT_DIR/${MODEL_PREFIX}-Q4_0.gguf"
IQ4_XS_GGUF="$OUT_DIR/${MODEL_PREFIX}-IQ4_XS.gguf"

echo "==> [1/3] Converting merged BF16 -> F16 GGUF (skipping media prefixes via conversion/lfm3.py)..."
"$PYTHON_BIN" "$CONVERT_SCRIPT" "$MERGED_DIR" \
  --outfile "$F16_GGUF" \
  --outtype f16

echo "==> [2/3] Quantizing F16 -> Q4_0..."
"$LLAMA_QUANTIZE" "$F16_GGUF" "$Q4_0_GGUF" Q4_0

echo "==> [3/3] Quantizing F16 -> IQ4_XS..."
"$LLAMA_QUANTIZE" "$F16_GGUF" "$IQ4_XS_GGUF" IQ4_XS

if [[ "$KEEP_F16" -eq 0 ]]; then
  echo "==> Removing intermediate F16 GGUF ($F16_GGUF)..."
  rm -f "$F16_GGUF"
fi

hash_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

size_file() {
  wc -c < "$1" | tr -d '[:space:]'
}

echo ""
echo "================================================================================"
echo "GGUF EXPORT COMPLETE — Ready for ModelManager.kt"
echo "================================================================================"
for f in "$Q4_0_GGUF" "$IQ4_XS_GGUF"; do
  fname="$(basename "$f")"
  fbytes="$(size_file "$f")"
  fsha="$(hash_file "$f")"
  fmb="$(awk "BEGIN { printf \"%.1f\", $fbytes / (1024*1024) }")"
  echo "File:   $f ($fmb MB)"
  echo "Bytes:  $fbytes"
  echo "SHA256: $fsha"
  echo "Kotlin Asset snippet:"
  echo "    Asset("
  echo "        \"$fname\","
  echo "        \"\$LFM3_AUDIO_REPO/$fname\","
  echo "        ${fbytes}L, \"$fsha\","
  echo "    ),"
  echo "--------------------------------------------------------------------------------"
done
