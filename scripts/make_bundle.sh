#!/usr/bin/env bash
# Pack everything a second machine needs to reproduce the evaluation exactly.
#
# Run on the machine the evaluation was developed on:
#     bash scripts/make_bundle.sh /media/usb/s2r-bundle path/to/audio
#
# The bundle holds what a fresh install cannot fetch at a fixed version:
#   project.tar.gz  this repository with its git history and the files git
#                   ignores (gold labels, docs, results, master data); no
#                   virtualenv, no caches
#   audio.tar       the recordings folder (manifest.csv and one folder per voice)
#   ollama/         the language model's manifest and blobs, byte for byte
#   whisper/        the Whisper model at its pinned snapshot
#   versions.txt    what was packed, and from which commit
#   SHA256SUMS      checked by scripts/install.sh before anything is installed
# A model tag on the Ollama registry or a model on Hugging Face can be updated
# at any time; copying them is the only way to be sure the weights are the same.
set -euo pipefail

OUT=${1:?usage: make_bundle.sh OUTPUT_DIR AUDIO_DIR}
AUDIO=${2:?usage: make_bundle.sh OUTPUT_DIR AUDIO_DIR (the folder holding manifest.csv)}

LLM_NAME=qwen3.5
LLM_TAG=9b
LLM_DIGEST=6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7
WHISPER_CACHE=models--mobiuslabsgmbh--faster-whisper-large-v3-turbo
WHISPER_REVISION=0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf

say() { printf '\n== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

REPO=$(git rev-parse --show-toplevel)
[ -f "$AUDIO/manifest.csv" ] || die "no manifest.csv in $AUDIO"
if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
    echo "WARNING: the working tree has uncommitted changes; they are packed as they are."
fi
mkdir -p "$OUT"

say "Project ($REPO)"
tar -C "$(dirname "$REPO")" \
    --exclude=.venv --exclude=__pycache__ --exclude=.mypy_cache \
    --exclude=.ruff_cache --exclude=.pytest_cache \
    -czf "$OUT/project.tar.gz" "$(basename "$REPO")"

say "Audio ($AUDIO)"
tar -C "$(dirname "$AUDIO")" -cf "$OUT/audio.tar" "$(basename "$AUDIO")"

say "Language model $LLM_NAME:$LLM_TAG"
MODELS=${OLLAMA_MODELS:-/usr/share/ollama/.ollama/models}
[ -d "$MODELS" ] || MODELS=$HOME/.ollama/models
MANIFEST=$MODELS/manifests/registry.ollama.ai/library/$LLM_NAME/$LLM_TAG
[ -f "$MANIFEST" ] || die "no manifest at $MANIFEST"
[ "$(sha256sum "$MANIFEST" | cut -d' ' -f1)" = "$LLM_DIGEST" ] \
    || die "$LLM_NAME:$LLM_TAG here is not digest $LLM_DIGEST"
mkdir -p "$OUT/ollama/manifests/registry.ollama.ai/library/$LLM_NAME" "$OUT/ollama/blobs"
cp "$MANIFEST" "$OUT/ollama/manifests/registry.ollama.ai/library/$LLM_NAME/$LLM_TAG"
for digest in $(python3 -c '
import json, sys
m = json.load(open(sys.argv[1]))
print(" ".join([m["config"]["digest"]] + [layer["digest"] for layer in m["layers"]]))
' "$MANIFEST"); do
    cp "$MODELS/blobs/${digest/:/-}" "$OUT/ollama/blobs/"
done

say "Whisper model (snapshot $WHISPER_REVISION)"
HUB=${HF_HOME:-$HOME/.cache/huggingface}/hub
[ -d "$HUB/$WHISPER_CACHE/snapshots/$WHISPER_REVISION" ] \
    || die "Whisper snapshot $WHISPER_REVISION not in $HUB"
mkdir -p "$OUT/whisper"
cp -a "$HUB/$WHISPER_CACHE" "$OUT/whisper/"

say "Versions and checksums"
{
    echo "packed      $(date -Iseconds) on $(hostname)"
    echo "commit      $(git -C "$REPO" rev-parse HEAD) $(git -C "$REPO" describe --tags --always 2>/dev/null)"
    echo "llm         $LLM_NAME:$LLM_TAG $LLM_DIGEST"
    echo "whisper     $WHISPER_CACHE $WHISPER_REVISION"
    echo "audio       $AUDIO ($(find "$AUDIO" -name '*.wav' -not -path '*/_*' | wc -l) wav files)"
} > "$OUT/versions.txt"
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
du -sh "$OUT"
say "Done. On the new machine:"
echo "  tar -xzf $OUT/project.tar.gz -C ~ && cd ~/$(basename "$REPO") && bash scripts/install.sh $OUT"
