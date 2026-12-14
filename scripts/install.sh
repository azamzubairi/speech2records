#!/usr/bin/env bash
# Install everything the evaluation runs on, at the exact versions it was
# developed with, on Ubuntu 22.04 or 24.04 (native or WSL2) with an NVIDIA GPU.
#
#     tar -xzf BUNDLE/project.tar.gz -C ~ && cd ~/PROJECT
#     bash scripts/install.sh BUNDLE          # BUNDLE made by scripts/make_bundle.sh
#
# Without a bundle the models are downloaded instead and their versions checked;
# the script stops if the registry now serves different weights.
#
# What it installs, and why at this version:
#   cuBLAS 12.6.4.1   the GPU math library faster-whisper loads at run time
#   uv 0.9.26         installs Python and the packages pinned in uv.lock
#   Python 3.12.12    with every package at its uv.lock version (uv sync --frozen)
#   Ollama 0.30.9     serves the language model
#   qwen3.5:9b        manifest digest 6488c96f…, the weights every run used
#   Whisper           mobiuslabsgmbh/faster-whisper-large-v3-turbo @ 0a363e91…
# The NVIDIA driver is not installed: on WSL2 it comes from Windows, on native
# Linux install a driver that supports CUDA 12.6 (560 or newer) first.
set -euo pipefail

BUNDLE=${1:-}
AUDIO_PARENT=${AUDIO_PARENT:-$HOME/s2r-audio}   # where a bundle's recordings are unpacked

UV_VERSION=0.9.26
PYTHON_VERSION=3.12.12
OLLAMA_VERSION=0.30.9
LLM=qwen3.5:9b
LLM_DIGEST=6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7
WHISPER_REPO=mobiuslabsgmbh/faster-whisper-large-v3-turbo
WHISPER_CACHE=models--mobiuslabsgmbh--faster-whisper-large-v3-turbo
WHISPER_REVISION=0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf
CUBLAS_PACKAGE=libcublas-12-6
CUBLAS_VERSION=12.6.4.1-1
MIN_GPU_MIB=11500

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

PROJECT=$(cd "$(dirname "$0")/.." && pwd)
cd "$PROJECT"
[ -f uv.lock ] || die "run this from the project: no uv.lock in $PROJECT"

# --- 0. checks before anything is changed ------------------------------------
say "Checking the machine"
. /etc/os-release
case "$VERSION_ID" in
    22.04) CUDA_REPO=ubuntu2204 ;;
    24.04) CUDA_REPO=ubuntu2404 ;;
    *) die "Ubuntu 22.04 or 24.04 needed, found $PRETTY_NAME" ;;
esac
[ "$(uname -m)" = x86_64 ] || die "x86_64 needed, found $(uname -m)"
if grep -qi microsoft /proc/version; then CUDA_REPO=wsl-ubuntu; WSL=1; else WSL=0; fi
command -v nvidia-smi >/dev/null || die "no NVIDIA driver (nvidia-smi not found)"
GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
[ "${GPU_MIB%%.*}" -ge "$MIN_GPU_MIB" ] || die "the GPU has ${GPU_MIB} MiB; ${MIN_GPU_MIB} needed"
echo "Ubuntu $VERSION_ID, WSL=$WSL, $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
if [ -n "$BUNDLE" ]; then
    [ -f "$BUNDLE/SHA256SUMS" ] || die "no SHA256SUMS in $BUNDLE"
    echo "Checking the bundle's checksums (takes a minute)"
    (cd "$BUNDLE" && sha256sum --quiet -c SHA256SUMS) || die "the bundle is damaged"
    cat "$BUNDLE/versions.txt"
fi

# --- 1. system packages and cuBLAS -------------------------------------------
say "System packages and cuBLAS $CUBLAS_VERSION"
sudo apt-get update -q
sudo apt-get install -y -q curl git make ca-certificates zstd python3
if ! dpkg -s "$CUBLAS_PACKAGE" 2>/dev/null | grep -q "^Version: $CUBLAS_VERSION$"; then
    KEYRING=$(mktemp --suffix=.deb)
    curl -fsSLo "$KEYRING" \
        "https://developer.download.nvidia.com/compute/cuda/repos/$CUDA_REPO/x86_64/cuda-keyring_1.1-1_all.deb"
    sudo dpkg -i "$KEYRING" && rm -f "$KEYRING"
    sudo apt-get update -q
    sudo apt-get install -y -q --no-install-recommends "$CUBLAS_PACKAGE=$CUBLAS_VERSION"
fi
sudo ldconfig
ldconfig -p | grep -q 'libcublas.so.12 ' || die "libcublas.so.12 is not on the library path"

# --- 2. uv, Python and the pinned packages -----------------------------------
say "uv $UV_VERSION, Python $PYTHON_VERSION and the packages in uv.lock"
export PATH="$HOME/.local/bin:$PATH"
if [ "$(uv --version 2>/dev/null | cut -d' ' -f2)" != "$UV_VERSION" ]; then
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | sh
fi
uv python install "$PYTHON_VERSION"
uv sync --frozen --extra ui --python "$PYTHON_VERSION"

# --- 3. Ollama and the language model ----------------------------------------
say "Ollama $OLLAMA_VERSION"
if ! ollama --version 2>/dev/null | grep -q "$OLLAMA_VERSION"; then
    curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=$OLLAMA_VERSION sh
fi
ollama_up() { curl -fs localhost:11434/api/version >/dev/null; }
if ! ollama_up; then
    if command -v systemctl >/dev/null && systemctl list-unit-files ollama.service >/dev/null 2>&1; then
        sudo systemctl enable --now ollama
    else
        nohup ollama serve >/tmp/ollama.log 2>&1 &
    fi
fi
for _ in $(seq 60); do ollama_up && break; sleep 1; done
ollama_up || die "Ollama does not answer on localhost:11434"
curl -fs localhost:11434/api/version | grep -q "\"$OLLAMA_VERSION\"" \
    || die "Ollama answers but is not version $OLLAMA_VERSION"

say "Language model $LLM"
if [ -n "$BUNDLE" ]; then
    if id ollama >/dev/null 2>&1; then
        MODELS=/usr/share/ollama/.ollama/models
        sudo mkdir -p "$MODELS"
        sudo cp -r "$BUNDLE/ollama/." "$MODELS/"
        sudo chown -R ollama:ollama "$MODELS"
        sudo systemctl restart ollama
    else
        MODELS=${OLLAMA_MODELS:-$HOME/.ollama/models}
        mkdir -p "$MODELS" && cp -r "$BUNDLE/ollama/." "$MODELS/"
    fi
    for _ in $(seq 60); do ollama_up && break; sleep 1; done
else
    ollama pull "$LLM"
fi
DIGEST=$(curl -fs localhost:11434/api/tags | python3 -c '
import json, sys
tags = {m["name"]: m["digest"] for m in json.load(sys.stdin)["models"]}
print(tags.get(sys.argv[1], "missing"))' "$LLM")
[ "$DIGEST" = "$LLM_DIGEST" ] || die "$LLM has digest $DIGEST, not $LLM_DIGEST.
The registry serves different weights now; use a bundle made by make_bundle.sh."

# --- 4. Whisper ----------------------------------------------------------------
say "Whisper $WHISPER_REPO @ $WHISPER_REVISION"
HUB=${HF_HOME:-$HOME/.cache/huggingface}/hub
mkdir -p "$HUB"
if [ -n "$BUNDLE" ]; then
    cp -a "$BUNDLE/whisper/$WHISPER_CACHE" "$HUB/"
else
    uv run python -c "from huggingface_hub import snapshot_download as d; \
d('$WHISPER_REPO', revision='$WHISPER_REVISION')"
fi
# faster-whisper asks for the repository's "main"; pin it to this snapshot.
mkdir -p "$HUB/$WHISPER_CACHE/refs"
printf '%s' "$WHISPER_REVISION" > "$HUB/$WHISPER_CACHE/refs/main"
[ -d "$HUB/$WHISPER_CACHE/snapshots/$WHISPER_REVISION" ] || die "Whisper snapshot missing"

# --- 5. Audio --------------------------------------------------------------------
if [ -n "$BUNDLE" ] && [ -f "$BUNDLE/audio.tar" ]; then
    say "Audio into $AUDIO_PARENT"
    mkdir -p "$AUDIO_PARENT"
    tar -xf "$BUNDLE/audio.tar" -C "$AUDIO_PARENT"
fi

# --- 6. Checks -------------------------------------------------------------------
say "Checks"
# shellcheck source=scripts/eval-env.sh
source scripts/eval-env.sh
uv run s2r doctor
make check
for manifest in "$AUDIO_PARENT"/*/manifest.csv; do
    [ -f "$manifest" ] && uv run python eval/validate_gold.py --manifest "$manifest"
done

REPORT=install-report.txt
{
    echo "installed   $(date -Iseconds) on $(hostname)"
    echo "system      $PRETTY_NAME, WSL=$WSL, kernel $(uname -r)"
    echo "gpu         $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
    echo "cublas      $(dpkg -s "$CUBLAS_PACKAGE" | sed -n 's/^Version: //p')"
    echo "commit      $(git rev-parse HEAD 2>/dev/null) $(git describe --tags --always 2>/dev/null)"
    echo "uv          $(uv --version)"
    echo "python      $(uv run python -c 'import platform; print(platform.python_version())')"
    uv run python -c '
from importlib.metadata import version
for name in ("faster-whisper", "ctranslate2", "pydantic", "pydantic-ai-slim", "jiwer", "num2words", "numpy"):
    print(f"{name:<12}{version(name)}")'
    echo "ollama      $(curl -fs localhost:11434/api/version)"
    echo "llm         $LLM $DIGEST"
    echo "whisper     $WHISPER_REPO $(cat "$HUB/$WHISPER_CACHE/refs/main")"
} | tee "$REPORT"

say "Installed. Before every evaluation run:"
echo "  source scripts/eval-env.sh"
echo "Then the live-model tests (about 2.5 minutes):  make test-llm"
echo "The report is in $PROJECT/$REPORT; put it in the experiment file."
