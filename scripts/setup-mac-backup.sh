#!/usr/bin/env bash
set -euo pipefail

# AetherMesh macOS backup router installer.
#
# Installs a SECOND, STATELESS AetherMesh router on a Mac so clients keep
# working when the K9 control-plane host is down. No second control plane,
# no redis, no node agent: the backup runs only the two routers. Cluster
# models are dispatched through K9's control plane while it is alive; when
# K9 is down those requests fail and the custom providers (Mac ollama,
# UM890/VN7 Strata, AMD, ...) still answer.
#
# Run on the Mac, from the repo:
#   git pull && bash scripts/setup-mac-backup.sh
#
# Idempotent: re-running repairs the install. Uninstall with --remove.
# Nothing here touches the Mac's existing node agents (they keep their own
# launchd job and their own .env control-plane target).

REPO="${AETHERMESH_DIR:-$HOME/AetherMesh}"
LABEL="dev.aethermesh.backup-router"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
CONTROL_URL="${AIIH_BACKUP_CONTROL_URL:-http://192.168.1.210:9200}"
MAC_OLLAMA_PROVIDER="Mac-Ollama"
MAC_OLLAMA_URL="http://127.0.0.1:11434/v1"
SERVICES="openai_router anthropic_router"

die() { echo "ERROR: $*" >&2; exit 1; }
info() { echo "  $*"; }

remove() {
  if launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1; then
    launchctl bootout "gui/$(id -u)/$LABEL" && info "booted out $LABEL"
  else
    info "$LABEL not loaded"
  fi
  rm -f "$PLIST" && info "removed $PLIST"
  echo "Uninstalled. The $MAC_OLLAMA_PROVIDER custom provider entry was left in config/custom_providers.json."
  exit 0
}

[[ "${1:-}" == "--remove" ]] && remove

echo "== AetherMesh backup router → $REPO =="
[[ -f "$REPO/config/cluster.yaml" ]] || die "repo not found at $REPO (set AETHERMESH_DIR=/path/to/AetherMesh)"
cd "$REPO"

# --- interpreter -----------------------------------------------------------
if [[ -x .venv/bin/python ]]; then
  PY="$REPO/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import fastapi, uvicorn" 2>/dev/null; then
  PY="$(command -v python3)"
  info "no .venv - using the python on PATH"
else
  die "no usable python. Create one: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
fi
"$PY" -c "import fastapi, uvicorn" 2>/dev/null || die "$PY cannot import fastapi/uvicorn - run: $PY -m pip install -r requirements.txt"
info "python: $PY"

# --- .env (read-only check) ------------------------------------------------
[[ -f .env ]] || die "no .env in $REPO - copy .env.example and fill in AIIH_API_KEY"
KEY=$("$PY" - <<'PY'
import pathlib
for line in pathlib.Path(".env").read_text(encoding="utf-8-sig").splitlines():
    if line.startswith("AIIH_API_KEY="):
        print(line.split("=", 1)[1].strip().strip("'\"").split(",")[0])
        break
PY
)
[[ -n "$KEY" ]] || die "AIIH_API_KEY is not set in $REPO/.env (clients authenticate with it)"
info "AIIH_API_KEY present"
info "backup control plane: $CONTROL_URL (passed to the job only; .env untouched)"

# --- Mac ollama as a custom provider ---------------------------------------
# Cluster-bound models need the control plane; when K9 is down only custom
# providers answer, so the Mac's own ollama has to be one of them.
"$PY" - "$MAC_OLLAMA_PROVIDER" "$MAC_OLLAMA_URL" <<'PY'
import json, pathlib, sys
name, url = sys.argv[1], sys.argv[2]
path = pathlib.Path("config/custom_providers.json")
data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
if not isinstance(data, dict):
    raise SystemExit("config/custom_providers.json is not a JSON object")
entry = data.get(name) or {}
if entry.get("base_url") != url:
    data[name] = {**entry, "api_type": "openai", "base_url": url, "api_key": entry.get("api_key") or "ollama"}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  added custom provider {name} -> {url}")
else:
    print(f"  custom provider {name} already present")
PY

# --- launchd ---------------------------------------------------------------
mkdir -p "$HOME/Library/LaunchAgents" logs
cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PY</string>
    <string>-m</string>
    <string>runtime.launcher</string>
    <string>start</string>
$(for s in $SERVICES; do printf '    <string>%s</string>\n' "$s"; done)
  </array>
  <key>WorkingDirectory</key><string>$REPO</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>AIIH_CONTROL_URL</key><string>$CONTROL_URL</string>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>$REPO/logs/backup-router.log</string>
  <key>StandardErrorPath</key><string>$REPO/logs/backup-router.log</string>
</dict>
</plist>
PLIST
info "wrote $PLIST (services: $SERVICES)"

if launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1; then
  launchctl kickstart -k "gui/$(id -u)/$LABEL" && info "restarted $LABEL"
else
  launchctl bootstrap "gui/$(id -u)" "$PLIST" && info "bootstrapped $LABEL"
fi

# --- verify ----------------------------------------------------------------
echo "== waiting for the routers =="
code=000
for _ in $(seq 1 30); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8001/health || true)
  [[ "$code" == "200" ]] && break
  sleep 2
done
if [[ "$code" != "200" ]]; then
  tail -20 logs/backup-router.log >&2 || true
  die "router did not come up (see logs/backup-router.log)"
fi

models=$(curl -s --max-time 10 -H "Authorization: Bearer $KEY" http://127.0.0.1:8001/v1/models \
  | "$PY" -c "import json,sys;print(len(json.load(sys.stdin).get('data',[])))" 2>/dev/null || echo "?")

echo
echo "== installed =="
echo "  backup router : http://192.168.1.100:8001  (models visible: $models)"
echo "  control plane : $CONTROL_URL (K9 - cluster models work only while it is up)"
echo "  logs          : $REPO/logs/backup-router.log, $REPO/logs/openai_router.log"
echo "  remove        : bash scripts/setup-mac-backup.sh --remove"
echo
echo "Point Chatbox / Cherry Studio at http://192.168.1.100:8001 when K9 is down."