#!/usr/bin/env bash
# MOSS-SoundEffect v2.0 (OpenMOSS, Apache-2.0, not gated), ~11 GB:
#   https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0 -> $WEIGHTS_DIR/MOSS-SoundEffect-v2.0
#   (1.3B DiT 5.7 GB, Qwen3 text encoder 4.1 GB, DAC VAE 1.5 GB)
set -euo pipefail
source "$(dirname "$0")/../../scripts/lib/hf.sh"

hf_fetch OpenMOSS-Team/MOSS-SoundEffect-v2.0 517659da401f2702565ddafda9379efc7ccfc6ab \
  "$WEIGHTS_DIR/MOSS-SoundEffect-v2.0" --exclude README.md --exclude .gitattributes
