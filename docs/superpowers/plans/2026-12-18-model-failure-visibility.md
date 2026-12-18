# 模型层失败可见性 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让每个模型层失败都回传稳定的 `code` + 人话 `message` + 候选清单，并移除所有静默换模型的路径。

**Architecture:** 新增一个共用的 failure-report 模块（code 表、status/type 映射、候选清单、下架负面缓存），所有 router/adapter 的失败点都通过它产生错误；同模型换 worker 的自动路径保留不动。移除阶段分三层：settings/dashboard、openai_handler、anthropic 路径。

**Tech Stack:** Python 3.14、FastAPI（`HTTPException` + `detail` dict）、pytest（`asyncio_mode=auto`）、redis（`settings.redis_url`，`ai_queue/redis_queue.py` 已用 `import redis`）。

**Spec:** `docs/superpowers/specs/2026-12-18-model-failure-visibility-design.md`

## Global Constraints

- 单一主机入口，不做主机备援、不做跨机共享健康账本。
- `code` 稳定不翻译；人话可中英夹杂。
- `tokens_exhausted` → HTTP 200 + `finish_reason=length`；`queue_full` → 429 + `Retry-After`。
- client 自己的 400 验证错误维持原形状，不套新 envelope。
- 负面缓存 TTL 15 分钟，key 为 `(model, provider)`，存 redis；redis 以 `--save ""` 运行。
- 冷却中的 worker 要列出并标注 `cooldown_remaining_s`，不要排除。
- 不得覆写 `config/models.yaml` 与 `config/routing_rules.yaml` 的未 commit 本地变更。
- 测试基线：约 32 个环境相关失败 + ~1432 passed / 7 skipped；实作后不得增加新失败。
- Python 风格：4 空格、`from __future__ import annotations` 置顶、公开 API 带 type hints、不加 docstring/comment 除非任务要求。

## Review Focus

- 上游回 404 但模型其实只是暂时 unload（`/api/ps` 没有、`/api/tags` 有）→ 应判 `model_delisted` 且进 15 分钟负面缓存，不能把暂时 unload 当成永久下架而永久拒绝。
- 候选清单为空时（模型只绑一个 worker 且它正在冷却）→ 回错时 `alternatives` 必须是 `[]` 而不是 key 缺失，且 message 要说明「没有其它 worker」。
- redis 不可用时（我们刚装、可能没起）→ 负面缓存必须降级成「不缓存」，不能让请求失败。
- 串流中途失败（已送出 `response.created` 之后）→ client 必须收到错误 event，不能只看到连线结束。
- `tokens_exhausted` 走 200 时，串流 client 不会把它当错误 → 必须在 chunk 里带可判断的标记，不能只靠 `finish_reason`。

---

### Task 1: Failure report 模块

**Files:**
- Create: `runtime/errors/__init__.py`
- Create: `runtime/errors/failure_report.py`
- Test: `tests/test_failure_report.py`

**Interfaces:**
- Consumes: 无（最早的任务）
- Produces:
  - `FailureCode(str, Enum)`：`MODEL_DELISTED`、`MODEL_NOT_IN_REGISTRY`、`UNSUPPORTED_CAPABILITIES`、`PROVIDER_DISABLED`、`AUTH_ERROR`、`NO_CAPACITY`、`QUEUE_FULL`、`WORKER_UNAVAILABLE`、`TIMEOUT`、`TOKENS_EXHAUSTED`、`UNCLASSIFIED_ERROR`
  - `FAILURE_STATUS: dict[str, int]`、`FAILURE_TYPE: dict[str, str]`（值抄自 spec §2.1 的表）
  - `build_failure(code: str, *, message: str, model: str | None = None, provider: str | None = None, worker: str | None = None, retry_after_s: float | None = None, alternatives: list[dict[str, Any]] | None = None, raw: str | None = None) -> dict[str, Any]` → `{"code", "type", "message", "details"}`，`details` 含 `model/provider/worker/retry_after_s/alternatives`（`raw` 仅 `unclassified_error`）
  - `failure_http_error(code: str, *, message: str, **kw) -> HTTPException` → `HTTPException(status_code=FAILURE_STATUS[code], detail=build_failure(...), headers={"Retry-After": str(int(retry_after_s))} if 429 else None)`

- [ ] **Step 1: Write the failing test**

```python
def test_every_code_has_status_and_type():
    for code in FailureCode:
        assert code.value in FAILURE_STATUS
        assert code.value in FAILURE_TYPE

def test_queue_full_is_429_with_retry_after():
    exc = failure_http_error("queue_full", message="排队中", retry_after_s=12)
    assert exc.status_code == 429
    assert exc.headers == {"Retry-After": "12"}

def test_tokens_exhausted_is_200():
    assert FAILURE_STATUS["tokens_exhausted"] == 200

def test_build_failure_always_has_alternatives_list():
    body = build_failure("model_delisted", message="x", alternatives=[])
    assert body["details"]["alternatives"] == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_failure_report.py -q`
Expected: FAIL with `ModuleNotFoundError: runtime.errors`

- [ ] **Step 3: Implement `runtime/errors/failure_report.py`**

`FAILURE_STATUS` / `FAILURE_TYPE` 的值逐条抄 spec §2.1 的表。`build_failure` 回 dict，`alternatives` 缺省为 `[]`。

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_failure_report.py -q`
Expected: PASS（4 passed）

- [ ] **Step 5: Commit**

```bash
git add runtime/errors/ tests/test_failure_report.py
git commit -m "feat(errors): shared model failure report with stable codes"
```

---

### Task 2: 候选清单 + 下架负面缓存

**Files:**
- Create: `runtime/errors/candidates.py`
- Create: `runtime/errors/delist_cache.py`
- Test: `tests/test_failure_candidates.py`

**Interfaces:**
- Consumes: `runtime/orchestration/model_registry_store.get_models()`、`control_plane/worker_registry.WorkerRegistry`（`degraded_until`）、`config/settings.py:67 settings.redis_url`
- Produces:
  - `alternatives_for(model: str, *, exclude_worker: str | None = None) -> list[dict[str, Any]]` → `[{"model", "provider", "worker", "cooldown_remaining_s": float | None}]`
  - `class DelistCache`：`remember(model: str, provider: str, ttl_s: int = 900) -> None`、`is_delisted(model: str, provider: str) -> bool`；redis key `aiih:delist:<model>:<provider>`；redis 连线失败时 `remember` 变 no-op、`is_delisted` 回 `False`

- [ ] **Step 1: Write the failing test**

```python
def test_alternatives_exclude_the_failed_worker(monkeypatch):
    monkeypatch.setattr(candidates, "get_models", lambda: [
        {"name": "m", "worker_bindings": [{"node_id": "n1", "port": 11434}, {"node_id": "n1", "port": 11435}]}])
    out = candidates.alternatives_for("m", exclude_worker="n1:11434")
    assert [a["worker"] for a in out] == ["n1:11435"]

def test_delist_cache_degrades_when_redis_is_down(monkeypatch):
    cache = DelistCache(redis_url="redis://127.0.0.1:1/0")
    cache.remember("m", "p")
    assert cache.is_delisted("m", "p") is False

def test_temporarily_unloaded_model_is_not_permanently_delisted(monkeypatch):
    # 上游 /api/tags 有、/api/ps 没有 → 只是 unload，不能进负面缓存
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_failure_candidates.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement both modules**

`alternatives_for` 从 `get_models()` 找同名模型的 `worker_bindings`（没有 bindings 时改用 capability 相符的模型），排除 `exclude_worker`，`cooldown_remaining_s` 从 worker registry 的 `degraded_until` 与 routing engine 的 provider cooldown 推导（两者都拿不到就 `None`）。`DelistCache` 用 `redis.Redis.from_url(...)`，所有方法包 `try/except redis.RedisError`。

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_failure_candidates.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add runtime/errors/ tests/test_failure_candidates.py
git commit -m "feat(errors): candidate list and 15-minute delist cache"
```

---

### Task 3: 让 `_as_http_error` 产出完整 failure report

**Files:**
- Modify: `runtime/orchestration/openai_handler.py`（`_as_http_error`，约 `:451` 附近的定义处）
- Modify: `router/anthropic_router.py:140`（`http_exception_handler`，把 `code`/`details` 透传进 Anthropic envelope）
- Test: `tests/test_failure_report.py`（追加）

**Interfaces:**
- Consumes: Task 1 的 `failure_http_error`
- Produces: `_as_http_error(self, *, status_code: int, code: str, message: str, details: dict[str, Any] | None = None) -> HTTPException`（新增 optional `details`，旧呼叫点不变）

- [ ] **Step 1: Write the failing test**

```python
def test_as_http_error_carries_details():
    exc = RouterService()._as_http_error(status_code=404, code="model_delisted",
                                         message="x", details={"alternatives": []})
    assert exc.detail["details"]["alternatives"] == []

def test_anthropic_envelope_keeps_code_and_details():
    # HTTPException with detail {"code","type","message","details"} →
    # {"type":"error","error":{...同 content...}}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_failure_report.py -q`
Expected: FAIL（`details` 不在 detail 里）

- [ ] **Step 3: Implement**

`_as_http_error` 组 `detail={"code", "type", "message", "details"}`；`http_exception_handler` 在既有 `error_type` 推导后，把 `detail` 里的 `code` 与 `details` 一并放进 Anthropic 的 `error` 物件（保留既有 `type` 推导逻辑）。

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_failure_report.py tests/test_anthropic_router.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add runtime/orchestration/openai_handler.py router/anthropic_router.py tests/test_failure_report.py
git commit -m "feat(errors): route failures through the shared report shape"
```

---

### Task 4: 移除静默替换 — settings / dashboard / observability

**Files:**
- Modify: `config/settings.py`（删 `ollama_fallback_model`、`ollama_fallback_base_url`、`default_fallback_model`、`default_fallback_provider`、`provider_fallbacks_for`、`save_default_fallback_model`、`_fallback_block_start`）
- Modify: `dashboard/dashboard_server.py:1622-1682`（删 `/api/model-fallbacks` 与 `ollama_default_model` 栏位）
- Delete: `runtime/observability/model_fallbacks.py` 及其 import（`runtime/orchestration/routing_engine.py:20`、`runtime/orchestration/openai_handler.py:41`）
- Modify: `runtime/orchestration/routing_engine.py:767`
- Test: 删除 `tests/test_dashboard_fallback_ui.py`、`tests/test_dashboard_model_fallbacks.py`、`tests/test_default_model_fallback.py`、`tests/test_provider_fallback.py`；改 `tests/test_routing_engine.py:662`、`tests/test_model_fallbacks.py`

**Interfaces:**
- Consumes: 无
- Produces: `grep -rn "ollama_fallback_model|default_model_fallback|provider_fallbacks_for|save_default_fallback_model|model_fallback_recorder" --include='*.py'` 只剩 Task 5/6 待删的呼叫点

- [ ] **Step 1: Write the failing test**

```python
def test_fallback_settings_are_gone():
    assert not hasattr(Settings, "ollama_fallback_model")
    assert not hasattr(Settings, "default_fallback_model")
    assert not hasattr(Settings, "provider_fallbacks_for")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_routing_engine.py -q -k fallback`
Expected: FAIL

- [ ] **Step 3: Implement**

删除上述符号与 dashboard 端点/UI；`routing_engine.py:767` 的 `ollama_default_model` 栏位移除。注意 `config/routing_rules.yaml` 的 `fallback:` 区块**不要动**（使用者有未 commit 的变更），只删程式读它的程式码。

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_routing_engine.py tests/test_dashboard_server.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A config/settings.py dashboard/ runtime/observability/ runtime/orchestration/routing_engine.py tests/
git commit -m "refactor!: remove default-model fallback settings and dashboard UI"
```

---

### Task 5: 移除静默替换 — openai_handler

**Files:**
- Modify: `runtime/orchestration/openai_handler.py`（删 `_local_ollama_fallback:1509` 及 8 个呼叫点 `:337,:396,:562,:624,:931,:984,:1200,:1263`；`_alternate_ollama_fallback:1543` 及 `:498,:1226`；`C_FALLBACK_MAP:1682` 及 `:1764`；`_configured_ollama_fallback`、`_first_ollama_fallback`；capability 替换 `:1737-1761`）
- Modify: `runtime/orchestration/provider_router.py:418`（删 `default_model_fallback`）
- Test: 改 `tests/test_model_fallbacks.py`、`tests/test_responses_tool_loop.py:153-172`、`tests/test_responses_fallback_capabilities.py`

**Interfaces:**
- Consumes: Task 1-3 的 `failure_http_error`、Task 2 的 `alternatives_for`
- Produces: 任何无法服务的模型都会 raise 带 `code` + `details.alternatives` 的 HTTPException；同模型换 worker 的行为不变

- [ ] **Step 1: Write the failing test**

```python
def test_capability_mismatch_raises_instead_of_substituting():
    # registry 模型缺 tools capability + 请求带 tools → 400 unsupported_capabilities，
    # 且 payload["model"] 没有被改写
def test_no_model_is_swapped_when_primary_fails():
    # provider 回 500 → 错误 code 是分类后的值，回应里的 model 仍是请求的模型
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_model_fallbacks.py -q`
Expected: FAIL

- [ ] **Step 3: Implement**

删除候选链与 `C_FALLBACK_MAP`；capability 不符直接 raise `unsupported_capabilities`；`try_models` 只剩 `[original_model]`（同模型换 worker 仍由 dispatch/load balancer 处理）。每个失败点改用 `failure_http_error(...)` 并带 `alternatives_for(model, exclude_worker=...)`。

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_model_fallbacks.py tests/test_responses_tool_loop.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add runtime/orchestration/openai_handler.py runtime/orchestration/provider_router.py tests/
git commit -m "refactor!: delete silent model substitution from the chat/responses path"
```

---

### Task 6: 移除静默替换 — Anthropic 路径

**Files:**
- Modify: `runtime/orchestration/anthropic_converter.py:543`
- Modify: `router/anthropic/messages_adapter.py:244,:343`（含 `X-AIIH-Fallback` header）
- Test: `tests/test_anthropic_router.py`、`tests/test_messages_adapter.py`（若有）

**Interfaces:**
- Consumes: Task 1 的 `failure_http_error`
- Produces: `grep -rn "X-AIIH-Fallback" --include='*.py'` 无结果

- [ ] **Step 1: Write the failing test**

```python
def test_anthropic_path_never_substitutes_model():
    # 上游失败 → 500/503 + code，response headers 没有 X-AIIH-Fallback
```

- [ ] **Step 2-4: Run（fail）→ Implement → Run（pass）**

移除 `_local_ollama_fallback` 的 Anthropic 版本与 header；失败点改用共用 helper。

- [ ] **Step 5: Commit**

```bash
git commit -am "refactor!: delete silent model substitution from the Anthropic path"
```

---

### Task 7: 串流与 batch 的错误形状

**Files:**
- Modify: `runtime/responses/response_stream.py`（新增 `response.failed` event builder）
- Modify: `router/openai/responses_adapter.py`（串流失败时发 `response.failed`）
- Modify: `runtime/orchestration/openai_handler.py`（Chat 串流失败发 `{"error": {...}}` SSE event）
- Modify: `runtime/orchestration/batch_manager.py:158-168`（item `error` 带完整 `{message,type,code,details}`，保留 `message` 为纯字串）
- Test: `tests/test_responses_sse_schema.py`、`tests/test_batches.py`

**Interfaces:**
- Consumes: Task 1 的 `build_failure`
- Produces: `response_failed_event(response_id: str, failure: dict[str, Any]) -> dict[str, Any]`

- [ ] **Step 1: Write the failing test**

```python
def test_stream_failure_emits_response_failed():
    # 串流中途 provider 失败 → 最后一个 event 是 response.failed，带 code + details
def test_batch_item_error_carries_code_and_details():
```

- [ ] **Step 2-4: Run（fail）→ Implement → Run（pass）**

`tokens_exhausted` 在串流里要用可判断的标记（例如 chunk 的 `finish_reason=length` + 一个非错误栏位带 code），不能只靠 `finish_reason`（Review Focus 第 5 条）。

- [ ] **Step 5: Commit**

```bash
git commit -am "feat(errors): surface failures in streams and batch items"
```

---

### Task 8: 其余端点套用同一份错误

**Files:**
- Modify: embeddings / rerank / ASR / TTS / image_gen 的 router 与 handler（先 `grep -rn "HTTPException" router/ runtime/ | grep -v test` 找出失败点）
- Test: 每个端点一个契约测试，断言 `detail` 里有 `code` 与 `details`

**Interfaces:**
- Consumes: Task 1 的 `failure_http_error`、Task 3 的 `_as_http_error`

- [ ] **Step 1: Write the failing test**（每端点一个）
- [ ] **Step 2-4: Run（fail）→ Implement → Run（pass）**
- [ ] **Step 5: Commit**

```bash
git commit -am "feat(errors): apply the failure contract to the remaining endpoints"
```

---

### Task 9: 本机 Ollama / rerank 关进程

**Files:**
- Modify: `runtime/launcher/launcher.py`（确认 `services.json` 的 `enabled:false` 会停掉已跑的服务；`:382-404` 已有此逻辑，验证即可）
- Create: `scripts/stop-local-ollama.sh`（K9 的 ollama 是 system unit，launcher 无 sudo → 脚本印出需要使用者执行的 `sudo systemctl stop/disable aiih-ollama-gpu0 aiih-ollama-gpu1`，并在有 sudo 时直接执行）
- Test: `tests/test_launcher.py`（`services.json` 关闭 rerank 后 `_service_commands()` 不含 rerank）

**Interfaces:**
- Consumes: 无
- Produces: `config/services.json` 可关闭 launcher 管理的服务；脚本处理 system unit

- [ ] **Step 1: Write the failing test** → **Step 2: fail** → **Step 3: implement** → **Step 4: pass** → **Step 5: commit**

---

### Task 10: 验收

- [ ] **Step 1:** `grep -rn "C_FALLBACK_MAP\|_alternate_ollama_fallback\|_local_ollama_fallback\|ollama_fallback_model\|provider_fallbacks_for\|default_model_fallback\|X-AIIH-Fallback" --include='*.py' .` 无结果
- [ ] **Step 2:** 全量测试 `.venv/bin/python -m pytest tests/ -q` → 失败数 ≤ 32（环境基线），passed 数不减少
- [ ] **Step 3:** `systemctl --user restart aiih-launcher.service` 后 8 个埠都 200
- [ ] **Step 4:** 手动验证：请求一个上游已下架的模型 → `model_delisted` + 候选清单；15 分钟内第二次请求不再打上游
- [ ] **Step 5:** commit + push

---

## 未决（实作时由 builder 决定）

- 负面缓存在 dispatch 前的读取位置（`RouterService.handle_chat` 最前面？还是 routing engine 内？）
- `unclassified_error` 的 catch-all 层级（建议 router 最外层的 exception handler）
- Task 8 各端点的具体失败点位置