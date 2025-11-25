#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MAMBA_DIR="$ROOT_DIR/.micromamba"
BIN_DIR="$ROOT_DIR/.tools"
MICROMAMBA="$BIN_DIR/micromamba"

echo "[setup] ROOT_DIR=$ROOT_DIR"
mkdir -p "$MAMBA_DIR" "$BIN_DIR"

if [[ ! -x "$MICROMAMBA" ]]; then
  echo "[setup] downloading micromamba"
  OS=$(uname | tr '[:upper:]' '[:lower:]')
  ARCH=$(uname -m)
  if [[ "$OS" != linux ]]; then
    echo "[setup] Only Linux is supported in this script" >&2; exit 1
  fi
  curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$BIN_DIR" bin/micromamba --strip-components=1
fi

eval "$("$MICROMAMBA" shell hook -s bash)"

# Use TUNA for PyPI and HF mirror by default
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
echo "[setup] PIP_INDEX_URL=$PIP_INDEX_URL"
echo "[setup] HF_ENDPOINT=$HF_ENDPOINT"

if ! micromamba env list | grep -q "^cd4mt\b"; then
  echo "[setup] creating env cd4mt"
  micromamba create -y -n cd4mt python=3.10 -c conda-forge
  micromamba run -n cd4mt pip install --upgrade pip
  micromamba run -n cd4mt pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
  micromamba run -n cd4mt pip install pytorch-lightning==2.2.5 einops librosa soundfile omegaconf transformers==4.40.0 importlib_resources huggingface_hub==0.20.2
fi

echo "[setup] downloading cd4mt assets"
micromamba run -n cd4mt python "$ROOT_DIR/scripts/download_cd4mt_assets.py" --mirror "$HF_ENDPOINT" --cd4mt-root "$ROOT_DIR"

echo "[setup] done"

