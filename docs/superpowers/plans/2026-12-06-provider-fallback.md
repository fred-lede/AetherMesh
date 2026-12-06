# Inter-Provider Failover Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** When a cloud/custom provider serving a model returns a retryable error, transparently fail over to other configured providers offering the same model before escalating to the local ollama fallback.

**Architecture:** Add an optional `provider_fallbacks: [str, ...]` field to `models.yaml` model entries. The `openai_handler`'s `except ProviderError` handler resolves each fallback provider name to its `CredentialPool` (or single custom-provider endpoint), tries them in order, and only falls through to `_local_ollama_fallback` if all fail. Fallback substitutions are recorded in `model_fallback_recorder` with `reason="provider_fallback"`.

**Tech Stack:** Python, existing `CredentialPool`, `routing_engine`, `openai_handler` infrastructure.

**Spec:** This plan. No separate spec file.

## Global Constraints

- `models.yaml` is runtime-auto-synced — changes to it are NOT committed to git.
- `config/routing_rules.yaml` holds user's own tier edits — never overwrite.
- `Settings` is `@dataclass(slots=True)` (config/settings.py:53) — patch methods at class level in tests.
- `model_fallback_recorder` reasons: add `REASON_PROVIDER_FALLBACK = "provider_fallback"` to `runtime/observability/model_fallbacks.py`.
- All new test files go in `tests/test_provider_fallback.py`.
- No new external dependencies.

## Review Focus

- A model with `provider_fallbacks: [strata-um890, strata-mac]` where BOTH endpoints are down → must fall through to `_local_ollama_fallback` (not raise or hang).
- A model with `provider_fallbacks` but the primary provider succeeds → no fallback should be attempted.
- `provider_fallbacks` entry that is not in `custom_providers.json` → must be skipped silently (logged at debug level), not raise.
- Fallback substitution must appear in `GET /api/model-fallbacks` with the correct `requested_model` / `served_model` pair and `reason="provider_fallback"`.
- Streaming path: if the primary provider fails mid-stream, the fallback retry is best-effort (only before any data is yielded); mid-stream failures propagate.

---

### Task 1: Add `REASON_PROVIDER_FALLBACK` to model_fallbacks

**Files:**
- Modify: `runtime/observability/model_fallbacks.py:14-17`
- Test: `tests/test_provider_fallback.py`

**Interfaces:**
- Produces: `REASON_PROVIDER_FALLBACK = "provider_fallback"` constant.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_provider_fallback.py
from runtime.observability.model_fallbacks import REASON_PROVIDER_FALLBACK, ModelFallbackRecorder

def test_provider_fallback_reason_constant():
    assert REASON_PROVIDER_FALLBACK == "provider_fallback"

def test_recorder_tracks_provider_fallback():
    r = ModelFallbackRecorder()
    r.record(
        requested_model="my-model",
        served_model="my-model",
        reason=REASON_PROVIDER_FALLBACK,
        provider="strata-mac",
        worker="http://192.168.1.100:47832",
        detail="primary strata-um890 failed: 503",
    )
    events = r.recent()
    assert len(events) == 1
    assert events[0]["reason"] == "provider_fallback"
    assert events[0]["provider"] == "strata-mac"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_provider_fallback.py -v`
Expected: `ImportError: cannot import name 'REASON_PROVIDER_FALLBACK'`

- [ ] **Step 3: Add the constant**

In `runtime/observability/model_fallbacks.py`, add after `REASON_REGISTRY_FALLBACK = "registry_fallback"`:

```python
REASON_PROVIDER_FALLBACK = "provider_fallback"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_provider_fallback.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add runtime/observability/model_fallbacks.py tests/test_provider_fallback.py
git commit -m "feat(fallback): add REASON_PROVIDER_FALLBACK to model_fallbacks"
```

---

### Task 2: Resolve provider_fallbacks from models.yaml

**Files:**
- Modify: `config/settings.py` (add `provider_fallbacks_for(model_name) -> list[str]`)
- Test: `tests/test_provider_fallback.py`

**Interfaces:**
- Consumes: `settings.model_registry()` (existing), `settings.load_custom_providers()` (existing).
- Produces: `settings.provider_fallbacks_for(model_name: str) -> list[str]` — reads the `provider_fallbacks` key from the model entry in `models.yaml`, returns an empty list if absent.

- [ ] **Step 1: Write the failing test**

```python
def test_provider_fallbacks_for_returns_empty_when_absent(monkeypatch):
    monkeypatch.setattr(type(settings), "model_registry", lambda self: {"models": [{"name": "m1", "provider": "openai"}]})
    assert settings.provider_fallbacks_for("m1") == []

def test_provider_fallbacks_for_returns_list_when_present(monkeypatch):
    monkeypatch.setattr(type(settings), "model_registry", lambda self: {"models": [
        {"name": "m1", "provider": "strata-um890", "provider_fallbacks": ["strata-mac"]},
    ]})
    assert settings.provider_fallbacks_for("m1") == ["strata-mac"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_provider_fallback.py::test_provider_fallbacks_for_returns_empty_when_absent -v`
Expected: `AttributeError: 'Settings' object has no attribute 'provider_fallbacks_for'`

- [ ] **Step 3: Implement `provider_fallbacks_for`**

In `config/settings.py`, add to the `Settings` class:

```python
def provider_fallbacks_for(self, model_name: str) -> list[str]:
    entry = self._find_model_in_registry(model_name)
    if entry is None:
        return []
    raw = entry.get("provider_fallbacks") or []
    return [str(n).strip() for n in raw if str(n).strip()]
```

(Use the existing `_find_model_in_registry` helper if it exists; otherwise iterate `self.model_registry()["models"]` and match on `name`.)

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_provider_fallback.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add config/settings.py tests/test_provider_fallback.py
git commit -m "feat(fallback): add Settings.provider_fallbacks_for to read provider_fallbacks from models.yaml"
```

---

### Task 3: Provider failover in openai_handler

**Files:**
- Modify: `runtime/orchestration/openai_handler.py:266-323` (the `except ProviderError` block in `handle_chat`)
- Modify: `runtime/orchestration/openai_handler.py:324-400` (the streaming `except ProviderError` block)
- Test: `tests/test_provider_fallback.py`

**Interfaces:**
- Consumes: `settings.provider_fallbacks_for(model_name)` (Task 2), `settings._cloud_pool(provider)` or `provider_router._cloud_pool(provider)` (existing), `model_fallback_recorder` (Task 1).
- Produces: When primary custom provider fails, try each `provider_fallbacks` entry in order; record `REASON_PROVIDER_FALLBACK` for each successful substitution; only fall through to `_local_ollama_fallback` if all custom fallbacks fail.

- [ ] **Step 1: Write the failing test**

```python
def test_provider_fallback_tries_next_provider_on_503(monkeypatch):
    """Primary provider 503 → try provider_fallbacks[0] → succeed."""
    # Stub the cloud pool for the primary to raise ProviderError(503)
    # Stub the cloud pool for the fallback to return a valid response
    # Assert the response came from the fallback provider
    # Assert model_fallback_recorder captured the substitution
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_provider_fallback.py::test_provider_fallback_tries_next_provider_on_503 -v`
Expected: FAIL (no provider fallback logic in `openai_handler`)

- [ ] **Step 3: Implement provider failover in `handle_chat`**

In `openai_handler.py`, in the `except ProviderError` block (`:266`), BEFORE the `_local_ollama_fallback` check, add:

```python
# Try inter-provider failover before local ollama fallback
provider_fallbacks = settings.provider_fallbacks_for(payload.get("model", ""))
for fb_provider in provider_fallbacks:
    fb_pool = provider_router._cloud_pool(fb_provider)
    if fb_pool is None:
        logger.debug("provider_fallback %s has no credential pool; skipping", fb_provider)
        continue
    fb_payload = dict(effective_payload)
    fb_payload["model"] = fb_payload.get("model", payload.get("model"))
    try:
        fb_response = fb_pool.chat(fb_payload)
        self._record_model_fallback(
            requested_model=payload.get("model", ""),
            served_model=fb_payload.get("model", ""),
            reason=REASON_PROVIDER_FALLBACK,
            provider=fb_provider,
            worker=str(fb_pool.get("base_url", "") if isinstance(fb_pool, dict) else ""),
            detail=f"primary {provider} failed: {error_code}",
        )
        return fb_response
    except ProviderError as fb_exc:
        logger.warning(
            "provider_fallback %s failed: %s; trying next",
            fb_provider, fb_exc,
        )
        # continue to next fallback
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_provider_fallback.py::test_provider_fallback_tries_next_provider_on_503 -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add runtime/orchestration/openai_handler.py tests/test_provider_fallback.py
git commit -m "feat(fallback): add inter-provider failover to handle_chat"
```

---

### Task 4: Extend to streaming path

**Files:**
- Modify: `runtime/orchestration/openai_handler.py` (streaming `except ProviderError` block, `:324-400`)
- Test: `tests/test_provider_fallback.py`

**Interfaces:**
- Consumes: Same as Task 3, but the fallback is a `CredentialPool.stream()` call.

- [ ] **Step 1: Write the failing test**

```python
def test_streaming_provider_fallback_retries_before_first_yield(monkeypatch):
    """Primary stream fails before yielding → fallback stream succeeds."""
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_provider_fallback.py::test_streaming_provider_fallback_retries_before_first_yield -v`
Expected: FAIL

- [ ] **Step 3: Implement streaming provider failover**

In the streaming `except ProviderError` block, before `_local_ollama_fallback`, iterate `provider_fallbacks` and call `fb_pool.stream(fb_payload)` — yield from it if successful. Mid-stream failures propagate (same as `CredentialPool.stream` behavior).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_provider_fallback.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add runtime/orchestration/openai_handler.py tests/test_provider_fallback.py
git commit -m "feat(fallback): add inter-provider failover to streaming path"
```

---

### Task 5: Expose provider_fallbacks in dashboard model list

**Files:**
- Modify: `dashboard/dashboard_server.py` (model list endpoint)
- Modify: `dashboard/templates/index.html` or `dashboard/static/dashboard.js` (optional: show fallback badges)
- Test: `tests/test_provider_fallback.py`

**Interfaces:**
- Consumes: `settings.provider_fallbacks_for(model_name)` (Task 2).
- Produces: The `/api/models` or equivalent dashboard endpoint includes a `provider_fallbacks` key per model entry.

- [ ] **Step 1: Write the failing test**

```python
def test_dashboard_model_list_includes_provider_fallbacks(monkeypatch):
    monkeypatch.setattr(type(settings), "provider_fallbacks_for", lambda self, name: ["strata-mac"] if name == "my-model" else [])
    # Call the dashboard model-list handler, assert "provider_fallbacks" key present
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_provider_fallback.py::test_dashboard_model_list_includes_provider_fallbacks -v`
Expected: FAIL

- [ ] **Step 3: Add `provider_fallbacks` to dashboard model list**

In the dashboard model-list handler, add `entry["provider_fallbacks"] = settings.provider_fallbacks_for(entry["name"])` for each model.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_provider_fallback.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dashboard/dashboard_server.py tests/test_provider_fallback.py
git commit -m "feat(dashboard): expose provider_fallbacks in model list"
```

---

### Task 6: Integration test — end-to-end failover

**Files:**
- Test: `tests/test_provider_fallback.py`

**Interfaces:**
- Consumes: All of Tasks 1-5.

- [ ] **Step 1: Write the integration test**

```python
def test_e2e_provider_fallback_all_down_falls_to_local_ollama(monkeypatch):
    """Primary + all provider_fallbacks fail → _local_ollama_fallback is called."""
    ...

def test_e2e_provider_fallback_success_no_local_fallback(monkeypatch):
    """Primary fails, fallback[0] succeeds → local_ollama_fallback NOT called."""
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_provider_fallback.py -v`
Expected: FAIL (integration wiring not complete)

- [ ] **Step 3: Wire up the full failover chain**

Ensure the `except ProviderError` handler in `openai_handler.py` tries `provider_fallbacks` in order BEFORE calling `_local_ollama_fallback`. The flow should be:

1. Primary provider raises `ProviderError`
2. For each `provider_fallbacks[i]`: try `credential_pool.chat()` → success → return, record fallback
3. If all custom fallbacks fail → call `_local_ollama_fallback()` as before

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_provider_fallback.py -v`
Expected: PASS

- [ ] **Step 5: Run full provider_fallback test file**

Run: `pytest tests/test_provider_fallback.py -v`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add tests/test_provider_fallback.py
git commit -m "test(fallback): add integration tests for provider failover chain"
```

---

### Task 7: Update models.yaml with example provider_fallbacks

**Files:**
- Modify: `config/models.yaml` (add `provider_fallbacks` to one or two model entries as examples — NOT committed)

**Interfaces:**
- Consumes: Task 2's `provider_fallbacks_for`.

- [ ] **Step 1: Add example entries to models.yaml**

```yaml
# Example: a model offered by two Strata endpoints
- name: "iq3_xxs"
  provider: "UM890-Strata"
  provider_fallbacks:
    - "M4-Strata"
  capabilities: ["chat"]
```

- [ ] **Step 2: Verify the config is readable**

Run: `cd /home/fred/ai/AetherMesh && .venv/bin/python -c "from config.settings import Settings; s=Settings(); print(s.provider_fallbacks_for('iq3_xxs'))"`
Expected: `['M4-Strata']`

- [ ] **Step 3: Restart launcher and verify**

Run: `export XDG_RUNTIME_DIR=/run/user/1000 && systemctl --user restart aiih-launcher.service && sleep 5 && curl -s http://127.0.0.1:9200/cluster/workers | .venv/bin/python -c "import json,sys; print(len(json.load(sys.stdin)['workers']),'workers')"`
Expected: workers count unchanged, no errors
