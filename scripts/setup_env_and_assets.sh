#!/usr/bin/env bash
set -euo pipefail

# Repo roots
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CD4MT_ROOT="/data1/yuchen/cd4mt_a800"
ALCM_ROOT="$ROOT_DIR/AudioLCM"

# Micromamba
MAMBA_DIR="$ROOT_DIR/.micromamba"
BIN_DIR="$ROOT_DIR/.tools"
MICROMAMBA="$BIN_DIR/micromamba"

echo "[setup] ROOT_DIR=$ROOT_DIR"
echo "[setup] CD4MT_ROOT=$CD4MT_ROOT"
echo "[setup] ALCM_ROOT=$ALCM_ROOT"

mkdir -p "$MAMBA_DIR" "$BIN_DIR"

if [[ ! -x "$MICROMAMBA" ]]; then
  echo "[setup] downloading micromamba"
  OS=$(uname | tr '[:upper:]' '[:lower:]')
  ARCH=$(uname -m)
  if [[ "$OS" != linux ]]; then
    echo "[setup] Only Linux is supported in this script" >&2; exit 1
  fi
  # linux-64 binary
  curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$BIN_DIR" bin/micromamba --strip-components=1
fi

eval "$("$MICROMAMBA" shell hook -s bash)"

# Use TUNA mirrors for PyPI (pip) and conda-forge mirrors are managed by micromamba
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
echo "[setup] PIP_INDEX_URL=$PIP_INDEX_URL"
echo "[setup] HF_ENDPOINT=$HF_ENDPOINT"

# Create env for cd4mt
if ! micromamba env list | grep -q "^cd4mt\b"; then
  echo "[setup] creating env cd4mt"
  micromamba create -y -n cd4mt python=3.10 -c conda-forge
  micromamba run -n cd4mt pip install --upgrade pip
  micromamba run -n cd4mt pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
  micromamba run -n cd4mt pip install pytorch-lightning==2.2.5 einops librosa soundfile omegaconf transformers==4.40.0 importlib_resources huggingface_hub==0.20.2
fi

# Create env for AudioLCM (older lightning)
if ! micromamba env list | grep -q "^audiolcm\b"; then
  echo "[setup] creating env audiolcm"
  micromamba create -y -n audiolcm python=3.10 -c conda-forge
  micromamba run -n audiolcm pip install --upgrade pip
  micromamba run -n audiolcm pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
  micromamba run -n audiolcm pip install pytorch-lightning==1.7.0 einops librosa==0.9.2 soundfile omegaconf transformers==4.31.0 importlib_resources huggingface_hub==0.20.2
fi

# Download assets for both projects
echo "[setup] downloading assets (cd4mt + audiolcm)"
micromamba run -n cd4mt python "$ROOT_DIR/scripts/download_assets.py" \
  --mirror "$HF_ENDPOINT" \
  --cd4mt-root "$CD4MT_ROOT" \
  --audiolcm-root "$ALCM_ROOT" \
  --which cd4mt audiolcm

echo "[setup] done"

cat <<NOTE
Next steps:
- cd $CD4MT_ROOT && micromamba run -n cd4mt python train.py --help
- cd $ALCM_ROOT && micromamba run -n audiolcm python scripts/txt2audio_for_lcm.py --help

If you plan to enable CLAP+FiLM in cd4mt:
- Place clap-ckpt.pt at $CD4MT_ROOT/checkpoints/clap-ckpt.pt (or pass --cd4mt-clap-url to the downloader)
- In your cd4mt yaml, set:
    model:
      params:
        use_clap: true
        clap_pretrained_path: checkpoints/clap-ckpt.pt
        # and set UNet params.extra_film_condition_dim: 512, extra_film_use_concat: true
NOTE

