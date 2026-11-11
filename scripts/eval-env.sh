# Environment for an evaluation run. Source it, do not run it:
#     source scripts/eval-env.sh
# uv lives in ~/.local/bin after scripts/install.sh.
export PATH="$HOME/.local/bin:$PATH"
# Use the Whisper snapshot in the local cache; never fetch a newer one quietly.
export HF_HUB_OFFLINE=1
