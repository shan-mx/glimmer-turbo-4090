#!/usr/bin/env bash
# Build glimmer-turbo-4090 (patched llama.cpp for RTX 4090 sm_89) and optionally download the model.
# Safe to run again: finished steps are skipped.
#   ./install.sh               build + download models
#   ./install.sh --build-only  build only
# env: MODELS=<folder for the two model files>  JOBS=<build jobs>  NVCC=<path to nvcc>  CUDA_ARCH=<e.g. 89>
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"; . ./versions.env
MODELS=${MODELS:-$PWD/models}; JOBS=${JOBS:-$(( $(nproc) > 8 ? 8 : $(nproc) ))}
die() { echo "error: $*" >&2; exit 1; }

for c in git cmake curl sha256sum c++ nvidia-smi; do command -v "$c" >/dev/null || die "'$c' is missing, install it first"; done
NVCC=${NVCC:-$(command -v nvcc || ls /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc /usr/local/cuda-13*/bin/nvcc 2>/dev/null | head -1 || true)}
[[ -x $NVCC ]] || die "nvcc not found: install the CUDA 13.x toolkit, or set NVCC=/path/to/nvcc"
IFS=', ' read -r cap mem < <(nvidia-smi --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits | head -1)
arch=${CUDA_ARCH:-${cap/./}}
(( arch >= 80 )) || die "this GPU is compute capability $cap; the kernels need 8.0 or newer (RTX 30 series and up)"
(( arch == 89 )) || echo "note: glimmer-turbo-4090 defaults are tuned for compute capability 8.9 (RTX 4090), detected $cap (building sm_$arch)"
(( mem >= 23000 )) || echo "warning: the GPU has $mem MiB, 512K q8_0 needs ~21.8-22.9 GiB (use KV_MODE=hybrid or lower CTX if tight)."

if [[ ! -d llama.cpp/.git ]]; then
  echo "== fetching llama.cpp ${LLAMA_COMMIT:0:9}"
  rm -rf llama.cpp.tmp; git init -q llama.cpp.tmp
  git -C llama.cpp.tmp fetch -q --depth 1 "$LLAMA_REPO" "$LLAMA_COMMIT"
  git -C llama.cpp.tmp -c advice.detachedHead=false -c core.autocrlf=false checkout -q FETCH_HEAD
  mv llama.cpp.tmp llama.cpp
fi

PATCHES=(
  patches/v041/glimmer-turbo.patch
  patches/v041/glimmer-w8-attn.patch
  patches/v041/glimmer-v030-longctx.patch
  patches/v041/glimmer-nothink-parser.patch
  patches/v041/glimmer-v040-1m-concurrency-sm86.patch
  patches/v041/glimmer-v041-compact-mask-guards.patch
  patches/v041/glimmer-dio-q4u.patch
  patches/v041/glimmer-sm89-4090.patch
  patches/v041/glimmer-opt2-4090.patch
  patches/v041/glimmer-q4u-unsloth.patch
  patches/v041/glimmer-opt3-prefill-4090.patch
)
sum=$(cat "${PATCHES[@]}" | sha256sum | cut -d' ' -f1)
if [[ $(cat llama.cpp/.glimmer-turbo-4090 2>/dev/null) != "$sum" ]]; then
  echo "== applying glimmer-turbo-4090 patches (${#PATCHES[@]} patches)"
  git -C llama.cpp reset -q --hard "$LLAMA_COMMIT"; git -C llama.cpp clean -fdq -e build
  for p in "${PATCHES[@]}"; do
    git -C llama.cpp apply --whitespace=nowarn "../$p"
  done
  echo "$sum" > llama.cpp/.glimmer-turbo-4090
fi

echo "== building sm_${arch} with $JOBS jobs (the CUDA kernels take 5 to 15 minutes the first time)"
cmake -S llama.cpp -B llama.cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$arch" \
  -DCMAKE_CUDA_COMPILER="$NVCC" \
  -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q8_0-q8_0;q4_1-q4_1;q4_0-q4_0" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF > build.log 2>&1 || { tail -20 build.log; die "configure failed, see build.log"; }
cmake --build llama.cpp/build -j "$JOBS" --target llama-server >> build.log 2>&1 || { grep -iE 'error' build.log | tail -20; die "build failed, see build.log"; }

get() { # <file> <sha256>
  if [[ ! -f $MODELS/$1 ]]; then
    echo "== downloading $1"
    curl -fL --retry 5 -C - -o "$MODELS/$1.part" "$HF_BASE/$1"
    echo "== checking $1"; echo "$2  $MODELS/$1.part" | sha256sum -c --quiet || die "$1.part is damaged, delete it and run this again"
    mv "$MODELS/$1.part" "$MODELS/$1"
  fi
}
if [[ ${1:-} != --build-only ]]; then
  mkdir -p "$MODELS"; echo "== model files in $MODELS (17.6 GB; license and usage policy: huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)"
  get "$TARGET" "$TARGET_SHA"; get "$DRAFT" "$DRAFT_SHA"
fi
echo "done. Start it with ./run.sh"
