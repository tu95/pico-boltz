#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="${PICO_BOLTZ2_ARCH:-sm_110a}"
NVCC="${NVCC:-nvcc}"
if [ -n "${PICO_BOLTZ2_CXX:-}" ]; then
  CXXBIN="${PICO_BOLTZ2_CXX}"
else
  CXXBIN=""
  for cand in g++ g++-14 g++-13 g++-12 c++ clang++; do
    if command -v "${cand}" >/dev/null 2>&1; then
      CXXBIN="$(command -v "${cand}")"
      break
    fi
  done
  if [ -z "${CXXBIN}" ]; then
    echo "[pico-boltz2] ERROR: no C++ host compiler found (set PICO_BOLTZ2_CXX)." >&2
    exit 1
  fi
fi
OUT="${ROOT}/pico_boltz2/libpico_boltz2.so"

CUDA_INC_FLAGS=""
CUDA_LIB_FLAGS=""
if [ -n "${CUDA_INC_DIR:-}" ]; then
  CUDA_INC_FLAGS="-I${CUDA_INC_DIR}"
fi
if [ -n "${CUDA_LIB_DIR:-}" ]; then
  CUDA_LIB_FLAGS="-L${CUDA_LIB_DIR}"
fi

echo "[pico-boltz2] Building ${OUT} for ${ARCH} with ${NVCC} (ccbin=${CXXBIN})..."
"${NVCC}" -O3 -std=c++17 -arch="${ARCH}" \
  -ccbin "${CXXBIN}" \
  -Xcompiler -fPIC -shared \
  -I"${ROOT}/csrc" ${CUDA_INC_FLAGS} ${CUDA_LIB_FLAGS} \
  "${ROOT}/csrc/flash_attn_pair_bias.cu" \
  "${ROOT}/csrc/diffusion_kernels.cu" \
  "${ROOT}/csrc/pairformer_kernels.cu" \
  "${ROOT}/csrc/triangle_attention.cu" \
  "${ROOT}/csrc/pico_boltz2_capi.cu" \
  -lcublas -o "${OUT}"
ls -lh "${OUT}"
echo "[pico-boltz2] Build complete!"
