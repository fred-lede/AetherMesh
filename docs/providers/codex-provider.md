# AetherMesh as a Custom Codex Provider

AetherMesh exposes the **OpenAI-compatible `/v1/responses` endpoint**, which is exactly
what Codex (both the desktop app and the CLI) speaks natively via
`model_providers.<id>.wire_api = "responses"`. No protocol translation layer is needed
on either side.

This document covers:

1. What AetherMesh supports of the Responses API (and what it doesn't)
2. How to configure Codex CLI to point at AetherMesh, including the
   model catalog (`model_catalog_url`) that feeds its model picker
3. How to configure the Codex desktop app
4. Using Ollama directly instead of through AetherMesh
5. Known limitations and workarounds
6. Verifying the connection

---

## 1. AetherMesh `/v1/responses` Support

### Supported

| Feature | Status |
|---|---|
| `POST /v1/responses` (sync) | ✅ |
| `POST /v1/responses` with `"stream": true` | ✅ (SSE, `text/event-stream`) |
| `GET /v1/responses/{id}` | ✅ (stored responses only; `store: true`) |
| `DELETE /v1/responses/{id}` | ✅ |
| `PATCH /v1/responses/{id}` | ✅ |
| `input` as string | ✅ |
| `input` as message array (`[{"role":"user","content":"..."}]`) | ✅ |
| `instructions` field | ✅ |
| `previous_response_id` (chained sessions) | ✅ |
| `metadata` passthrough | ✅ |
| `max_output_tokens` | ✅ |
| `temperature`, `top_p` | ✅ (forwarded to provider) |
| `tools` (OpenAI function tools) | ✅ |
| `tool_choice` | ✅ |
| `parallel_tool_calls` | ✅ |
| `stream: true` SSE events (`response.created`, `response.output_text.delta`, `response.completed`) | ✅ |
| Provider failover (`provider_fallbacks` in `models.yaml`) | ✅ — if the primary cloud provider fails, AetherMesh retries via `provider_fallbacks` before falling back to local ollama |

### Not Supported (Codex will tolerate these omissions)

| Feature | Status | Workaround |
|---|---|---|
| WebSocket transport (`supports_websockets = true`) | ❌ | Set `supports_websockets = false` in the provider config (default is fine) |
| Standalone web search endpoint | ❌ | Set `supports_standalone_web_search = false` (default) |
| `response.reasoning` items (reasoning tokens) | ❌ | Set `model_reasoning_summary = "none"` in Codex config |
| `response.file` items (file inputs) | ❌ | Not applicable for coding agents |
| `response.code_interpreter` | ❌ | Not needed for Codex |
| `store: false` (ephemeral responses) | ⚠️ | `GET /v1/responses/{id}` will return 404 if `store: false`; Codex uses `store: true` by default, so this is fine |

### Authentication

AetherMesh expects **Bearer token** auth. Use one of the `AIIH_API_KEY` values from
`.env` (comma-separated list; any value works). In the Codex provider config, set:

```toml
env_key = "AIIH_API_KEY"
```

Codex only reads the catalog when `model_catalog_url` is set explicitly — it does not
probe `/v1/models` for a custom provider, and `/v1/models` uses the OpenAI list shape
Codex cannot decode anyway (section 2.1).

and export the key in the shell before launching Codex, or use `experimental_bearer_token`:

```toml
[model_providers.aiih]
experimental_bearer_token = "ak_aiih_your_key_here"
```

---

## 2. Codex CLI Configuration

### `~/.codex/config.toml`

```toml
# ── AetherMesh provider ────────────────────────────────────────────────
model = "gemma4:e2b"          # must be a slug offered by the catalog (section 2.1)
model_provider = "aiih"

[model_providers.aiih]
name = "AetherMesh"
base_url = "http://192.168.1.210:8001/v1"   # K9 control host
model_catalog_url = "http://192.168.1.210:8001/codex/models"
env_key = "AIIH_API_KEY"
# wire_api defaults to "responses" — the only value Codex supports
# supports_websockets = false               # default, no need to set
# supports_standalone_web_search = false   # default, no need to set

# ── Reasoning settings (AetherMesh does not emit reasoning items) ────
model_reasoning_summary = "none"

# ── Optional: context window hint ────────────────────────────────────
# model_context_window = 64000

# ── Optional: retry tuning ───────────────────────────────────────────
# [model_providers.aiih]
# request_max_retries = 4
# stream_max_retries = 5
# stream_idle_timeout_ms = 300000
```

### Launch

```bash
export AIIH_API_KEY="ak_aiih_your_key_here"
codex                          # interactive TUI
codex exec "your prompt"       # one-shot
```

### Point at a different AetherMesh instance

Change `base_url`. For the K9 host on LAN:

```
http://192.168.1.210:8001/v1
```

For a Mac instance:

```
http://192.168.1.100:8001/v1
```

> **Note:** the `base_url` must end with `/v1`. Codex appends `/responses` to it.

### Using `provider_fallbacks` for HA

If you have two AetherMesh instances (e.g., K9 + Mac), you can configure a primary
and a fallback in AetherMesh's `config/models.yaml`:

```yaml
- name: gemma4:e4b
  provider: ollama
  provider_fallbacks:
    - K9-Strata    # custom provider name from custom_providers.json
```

When the primary provider returns a 5xx, AetherMesh automatically retries the
fallback before escalating to the local ollama worker. This is transparent to Codex.

---

## 2.1 Model Catalog (`model_catalog_url`)

Codex reads its model picker from `model_catalog_url` instead of `/v1/models`. The two
payload shapes are different, so AetherMesh serves them from different routes:

| Route | Shape | Used by |
|---|---|---|
| `GET /v1/models` | OpenAI list (`{"object":"list","data":[…]}`) | generic OpenAI clients, dashboard |
| `GET /codex/models` | Codex catalog (`{"models":[…]}`) | Codex CLI + desktop app |

Codex requests `GET <model_catalog_url>?client_version=<ver>` with the provider's bearer
token and decodes the body as `{"models": [ModelInfo, …]}`. It rejects a body that is not
in that shape and rejects slugs that are empty or duplicated. The response is cached in
`~/.codex/models_cache.json` (delete that file to force a refresh).

The catalog is **live, not static**: it is rebuilt per request from the model registry
plus the current cluster state.

**Which models appear**

| Provider kind | Rule |
|---|---|
| `ollama` | at least one *healthy* worker currently claims the model **and** that worker has room for it (`gpu_memory_free_mb ≥ settings.model_vram_estimate_mb()`; workers without a VRAM reading — Apple MPS, CPU — admit the model) |
| custom / cloud providers (`*-Strata`, `AMD`, `agnes`, `nvidia_nim`, …) | the provider has a credential configured (`config/custom_providers.json` or `config/credentials.json`) and is not fully in credential-pool cooldown |
| any provider | embedding / tts / rerank / image_gen models are always hidden — Codex only lists chat models |

Practical consequence: a model that would 503 for lack of VRAM (for example a 12B model
while both 24 GB GPUs are full) is **not offered at all**, and a model pulled on the Mac
appears as soon as the Mac's `node_agent` reports it in `/api/tags`.

**Context window**

`context_window` is the registry value capped by `AIIH_CODEX_CONTEXT_WINDOW`
(default **65536**, `config/settings.py`). The cap exists because a model may advertise
262144 tokens while the Ollama workers run `OLLAMA_CONTEXT_LENGTH=64000`
(`/etc/default/aiih-ollama-gpu*`) — advertising the larger number would push Codex into
silent context truncation. The uncapped registry value is still reported as
`max_context_window`, so raising `OLLAMA_CONTEXT_LENGTH` on the workers and
`AIIH_CODEX_CONTEXT_WINDOW` on the router is all that is needed to widen it.

**Instructions template**

Every entry carries `model_messages.instructions_template`. AetherMesh supplies its own
short, model-agnostic text (keep working until the task is resolved, prefer small
verifiable steps, follow surrounding conventions) — it is deliberately **not** a copy of
the vendor template shipped for hosted OpenAI models. Codex fills the remaining
`model_messages` sections from its own defaults. To replace the text client-side, set
`model_instructions_file = "/path/to/instructions.md"` in your `config.toml`.

**Reasoning levels**

Models whose registry capabilities include `thinking` are advertised with
`supported_reasoning_levels` (low / medium / high) so the Codex picker can show them.
AetherMesh does not currently translate `reasoning.effort` into a provider-specific
thinking budget, so leaving `model_reasoning_summary = "none"` is still recommended.

**Verifying the catalog without Codex**

```bash
curl -s -H "Authorization: Bearer $AIIH_API_KEY" \
     "http://192.168.1.210:8001/codex/models?client_version=0.174.0" \
  | python3 -c 'import json,sys; ms=json.load(sys.stdin)["models"]; print(len(ms)); print("\n".join(m["slug"] for m in ms[:20]))'
```

**End-to-end check in an isolated Codex home** (leaves your real `~/.codex` untouched):

```bash
export CODEX_HOME=/tmp/codex-home AIIH_API_KEY="ak_aiih_your_key_here"
mkdir -p "$CODEX_HOME"
cat > "$CODEX_HOME/config.toml" <<'TOML'
model = "gemma4:e2b"
model_provider = "aiih"

[model_providers.aiih]
name = "AetherMesh"
base_url = "http://192.168.1.210:8001/v1"
model_catalog_url = "http://192.168.1.210:8001/codex/models"
env_key = "AIIH_API_KEY"
wire_api = "responses"
TOML
codex exec --skip-git-repo-check "Reply with exactly: AETHER_OK"
```

If `$CODEX_HOME/models_cache.json` contains the AetherMesh slugs, the catalog decoded
correctly; the reply confirms `/v1/responses` works end to end.

---

## 3. Codex Desktop App

The desktop app reads the **same** `~/.codex/config.toml` (Linux) or
`~/.codex/config.toml` (macOS/Windows). There is no separate GUI config for
providers.

On macOS, the desktop app's config lives at:

```
~/Library/Application Support/Codex/config.toml
# or
~/.codex/config.toml
```

Use the same `model_providers.aiih` block as above. The desktop app will pick it up
on next launch.

### Linux desktop app

```bash
# Install Codex CLI (the desktop app is a wrapper around it)
curl -fsSL https://openai.com/codex-install.sh | bash

# Then use the same config.toml as the CLI
```

---

## 4. Using Ollama Directly (Bypassing AetherMesh)

If you don't need AetherMesh's routing / multi-GPU / fallback features and just want
Codex to talk to a local Ollama instance, the built-in `ollama` provider works:

```toml
model = "gemma4:e4b"
model_provider = "ollama"

[model_providers.ollama]
name = "Ollama"
base_url = "http://127.0.0.1:11434/v1"
```

This is the simplest path. Use AetherMesh when you need:

- Multi-node GPU routing
- Provider failover / `provider_fallbacks`
- VRAM-aware dispatch
- Cloud + local unified model catalog
- Tool loop execution (AetherMesh runs the tools server-side)

---

## 5. Known Limitations

### 5.1 `gemma4:e4b` currently 503s on K9

As of 2026-12-06, the learned VRAM profile for `gemma4:e4b` is
`vram_mb=11090 + device_delta_mb=7713 = 18803 MB`, which exceeds the free VRAM on
both P40 GPUs. This is a **VRAM admission** issue, not a protocol issue.

Fix: increase `AIIH_VRAM_RESERVE_MB` downward, or reduce the profile's
`device_delta_mb` by running the model and letting node_agent re-observe it:

```bash
# On K9, after loading gemma4:e4b on 11434:
curl -s http://127.0.0.1:11434/api/ps | python3 -c "import json,sys; [print(m['name'], m['size_vram']) for m in json.load(sys.stdin)]"
```

Once the profile is corrected, `gemma4:e4b` will dispatch normally and Codex will
see a 200 response.

### 5.2 `AIIH_DEBUG_RESPONSES` slows startup

`.env` has `AIIH_DEBUG_RESPONSES=true`, which enables per-request trace logging to
`logs/openai_router.log`. This is useful for debugging but adds I/O per request.
Set it to `false` in production.

### 5.3 Long prompts: the Ollama read budget

A Codex turn carries the whole session, so a single request can easily be 30–60K
tokens. A local worker has to prefill all of it before the first token, which
takes minutes on consumer hardware — measured: a 30,133-token prompt to
`qwen3.8:27b-mlx` on an Apple Silicon node answered in **520 s**.

`AIIH_REQUEST_TIMEOUT` (default 120) is the **connect** budget. The **read**
budget is `AIIH_OLLAMA_READ_TIMEOUT` (default 600) for a non-streaming Ollama
request. Ollama sends nothing until the prompt has been prefilled, so a streamed
request needs the same patience before its first chunk: it gets the **larger** of
`AIIH_OLLAMA_READ_TIMEOUT` and `AIIH_STREAM_READ_TIMEOUT`, and that same value
then applies to the gap between chunks. A request that exceeds the read budget is
retried **once** — a second prefill of the same prompt would cost the same minutes
again — and then fails with `504 provider_timeout`. The error text names the
budget that was actually in force. Raise the value if your sessions outgrow it:

```
AIIH_OLLAMA_READ_TIMEOUT=900
```

### 5.4 `model/list failed … provider "aiih" is no longer configured`

Symptom (Codex 0.174 TUI):

```
Error: model/list failed during TUI bootstrap: model/list failed: This chat uses
model provider “aiih”, which is no longer configured. …
data: {"type":"modelProviderNotConfigured","modelProvider":"aiih"}
```

The provider table is correct and `codex doctor` reports the env var as present.
The reason is that the TUI does not read `config.toml` itself for this call — it
attaches to a long-lived `codex app-server` daemon over a unix socket
(`~/.codex/app-server-control/app-server-control.sock`), and that daemon checks
`env_key` in **its own** environment. A daemon that was started before the key
existed in your shell keeps failing even after you export it.

Fix: drop the daemon so the next `codex` run respawns it with the current
environment.

```bash
pkill -f 'app-server-daemon' ; codex
```

Durable form — export the key from the shell profile so any daemon started from
that shell inherits it:

```bash
# ~/.bashrc
export AIIH_API_KEY="$(grep -m1 'AIIH_API_KEY=' ~/ai/AetherMesh/.env | sed 's/^\xEF\xBB\xBF//; s/^AIIH_API_KEY=//; s/\r$//')"
```

A missing key on a freshly started process produces a different, clearer message:
`ERROR: Missing environment variable: \`AIIH_API_KEY\`.`

### 5.5 `model` must be a slug from the catalog

`model` has to name a slug that `model_catalog_url` serves. An OpenAI-hosted slug
(`gpt-6-sol`, `gpt-5.4`, …) makes Codex fall back to the built-in `openai`
provider even when `model_provider = "aiih"` is set:

```
warning: Model metadata for `gpt-6-sol` not found. Defaulting to fallback metadata
ERROR: stream disconnected before completion: OPENAI_API_KEY is not configured.
```

`[notice.model_migrations]` in `config.toml` is Codex's own rename ledger; it can
rewrite a model name you never chose, so re-check `model =` after an upgrade.
List what the gateway actually offers:

```bash
curl -s -H "Authorization: Bearer $AIIH_API_KEY" \
  http://127.0.0.1:8001/codex/models | python3 -c "import json,sys; [print(m['slug']) for m in json.load(sys.stdin)['models']]"
```

Models the gateway cannot serve (no worker with enough free VRAM, or an
unconfigured provider) are omitted from that list, so a slug that disappears from
it will also stop working in Codex.

### 5.6 `previous_response_id` session chaining

Codex uses `previous_response_id` to continue a multi-turn session. AetherMesh's
response runtime is **in-memory** — restarting `aiih-launcher.service` loses all
stored responses. For sessions that must survive restarts, use `store: false` and
manage conversation state on the Codex side (or use Redis-backed sessions in a
future release).

---

## 6. Verifying the Connection

```bash
# Quick health check
curl -s http://192.168.1.210:8001/health
# → {"status":"ok","service":"router"}

# Test /v1/responses without Codex
export AIIH_API_KEY="ak_aiih_your_key_here"
curl -s -H "Authorization: Bearer $AIIH_API_KEY" \
     -H "Content-Type: application/json" \
     -d '{"model":"gemma4:e4b","input":"Say OK","stream":false}' \
     http://192.168.1.210:8001/v1/responses | python3 -m json.tool
```

Expected response (200):

```json
{
  "id": "resp_abc123...",
  "object": "response",
  "status": "completed",
  "output": [
    {"type": "message", "role": "assistant", "content": [...]}
  ],
  "model": "gemma4:e4b",
  ...
}
```

If you get a 503 `worker_unavailable`, check the VRAM situation (section 5.1).
