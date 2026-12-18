#!/usr/bin/env bash
# Stop the K9 Ollama system units that AetherMesh's launcher cannot control.
#
# The launcher runs as a user service and has no sudo, so the two Ollama
# units (aiih-ollama-gpu0 on :11434, aiih-ollama-gpu1 on :11435) have to be
# stopped here. Pass --disable to also keep them off across reboots.
set -euo pipefail

UNITS=(aiih-ollama-gpu0.service aiih-ollama-gpu1.service)
ACTION=stop
[[ "${1:-}" == "--disable" ]] && ACTION=disable

if ! command -v systemctl >/dev/null 2>&1; then
  echo "systemctl not found; nothing to stop" >&2
  exit 0
fi

if sudo -n true 2>/dev/null; then
  sudo systemctl "$ACTION" "${UNITS[@]}"
  echo "stopped: ${UNITS[*]} ($ACTION)"
else
  echo "passwordless sudo unavailable - run these yourself:"
  echo "  sudo systemctl $ACTION ${UNITS[*]}"
fi