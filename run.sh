#!/usr/bin/env bash
# Start glimmer-turbo-4090: OpenAI-compatible API and web UI on http://127.0.0.1:8080
# Works both from a source checkout and from a prebuilt GitHub Release tarball.
#
# Common env overrides:
#   MODELS=<folder>         folder containing target & draft GGUFs (default: ./models)
#   CTX=524288              total context length (524288 fits full q8_0 in 24 GB)
#   NP=2                    concurrent slots (1 = single-slot, 2 = unified KV + tree at N=1 + 2-way conc)
#   KV_MODE=q8              q8 (lossless full q8_0) or hybrid (q4_1 global + q8_0 SWA, saves ~1.4 GiB)
#   LOAD_MODE=dio           dio (single-pass O_DIRECT + DMA Q4_U, ~12s cold load) or mmap
#   TREE=1                  1 = RTX 4090 tuned draft tree, 0 = plain chain drafts
#   PORT=8080               listen port
# Further llama-server flags can be appended, e.g. ./run.sh --host 0.0.0.0 --lora my-adapter.gguf
set -euo pipefail
ROOT=$(dirname "$(readlink -f "$0")"); . "$ROOT/versions.env"; MODELS=${MODELS:-$ROOT/models}

if [[ -n ${LLAMA_BIN:-} ]]; then
  BIN="$LLAMA_BIN"
elif [[ -x "$ROOT/llama-server" ]]; then
  BIN="$ROOT/llama-server"
else
  BIN="$ROOT/llama.cpp/build/bin/llama-server"
fi
[[ -x $BIN && -f $MODELS/$TARGET && -f $MODELS/$DRAFT ]] || { echo "missing binary ($BIN) or models in $MODELS" >&2; exit 1; }

BIN_DIR=$(dirname "$BIN")
export LD_LIBRARY_PATH="${BIN_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# RTX 4090 (sm_89) tuned defaults:
# - LLAMA_Q4U=force keeps Q4_U active with --load-mode dio (via glimmer-dio-q4u.patch)
# - SPEC_TREE_GROW=0.01,0.03,0.06 unlocks n=24/n=32 on 4090 (3090's 0.01,0.5,0.8 pins 98% at n=16)
export LLAMA_Q4U=${LLAMA_Q4U:-force}
export GLIMMER_MASK_FREE=${GLIMMER_MASK_FREE:-1}
export LLAMA_ARG_BATCH=${LLAMA_ARG_BATCH:-1536}
if [[ ${TREE:-1} != 0 ]]; then
  export SPEC_TREE_N=${SPEC_TREE_N:-32}
  export SPEC_TREE_GROW=${SPEC_TREE_GROW:-0.01,0.03,0.06}
fi

NP=${NP:-2}
CTX=${CTX:-524288}
LOAD_MODE=${LOAD_MODE:-dio}
KV_MODE=${KV_MODE:-q8}

KV_FLAGS=(-ctk q8_0 -ctv q8_0)
if [[ $KV_MODE == hybrid ]]; then
  KV_FLAGS=(-ctk q4_1 -ctv q4_1 -ctks q8_0 -ctvs q8_0)
fi

NP_FLAGS=(-np "$NP")
if (( NP > 1 )); then
  DRAFT_NP=${DRAFT_NP:-$NP}
  SPEC_BUSY_MAX=${SPEC_BUSY_MAX:-$NP}
  NP_FLAGS+=(--kv-unified --spec-draft-n-parallel "$DRAFT_NP" --spec-busy-max "$SPEC_BUSY_MAX")
fi

# Pin the date at startup so open chats keep KV cache reuse across midnight
DATE_KW="{\"current_date\":\"$(date +%F)\"}"

exec "$BIN" \
  -m "$MODELS/$TARGET" \
  -ngl 999 -fa on "${NP_FLAGS[@]}" -c "$CTX" "${KV_FLAGS[@]}" \
  --load-mode "$LOAD_MODE" \
  --model-draft "$MODELS/$DRAFT" -ngld 999 --spec-type draft-dflash --spec-draft-n-max "${DMAX:-15}" \
  --jinja --temp 1.0 --top-p 0.95 --top-k 64 \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" --alias muse-glimmer-1.5-30b \
  --chat-template-kwargs "$DATE_KW" "$@"
