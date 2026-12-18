# 模型层失败可见性设计（Model failure visibility）

日期：2026-12-18　状态：待 builder 检阅

## Intent / Why

实际发生的故障几乎都不是「整台电脑或 AetherMesh 挂掉」，而是**单一模型呼叫失败**：调度失败、等待、没有回应、token 用完、provider 把模型下架。

现在 AetherMesh 对这类失败有两个问题：

1. **不记忆。** 失败处理全部是 request-scoped：一次请求内会重试、会走 `C_FALLBACK_MAP`、会掉到 `fallback.ollama_default_model`、provider 有 circuit breaker、worker 有 free-VRAM 闸口——全部在这一则讯息的生命周期内结束。redis 的 TTL 过期后，下一次同样的请求会**重新踩同一个洞**：provider 下架的模型每次都要重新发现一次；某个 worker 冷载入要 90 秒，下次还是等 90 秒。
2. **静默换模型。** `C_FALLBACK_MAP`、`fallback.ollama_default_model`、`_alternate_ollama_fallback` 会在 client 不知情的情况下换成另一个模型。使用者因此看不到「哪个模型在哪台、什么状态」，也无法针对机台维护模型。

所以这份设计的重点不是主机备援，而是**让模型层的失败说清楚**：错误同时给机器读（稳定的 `code`）跟人读（人话 + 候选清单），由 client 决定要不要换模型，由使用者决定要维护哪台机器的哪些模型。

## Goals

- 每个模型层失败点都回传结构化错误：`code` + 人话 `message` + `details`（含候选清单）。
- 移除所有静默模型替换路径；同模型换 worker 保留自动。
- 记住「这个模型在这个 provider 上已经不存在」，避免每次请求重复踩。
- 错误形状在所有出口一致：`/v1/chat/completions`（含串流）、`/v1/responses`（含串流）、`/v1/messages`（Anthropic）、batches，以及 embeddings、rerank、ASR、TTS、image_gen（使用者决定：全部端点一起做）。
- 每台机器可以关掉本机 Ollama / rerank 的**进程**（释出显存），不只是关路由。

## Non-goals

- 主机之间的备援、故障转移、共识或共享健康账本（使用者明确选择单一主机入口）。
- AetherMesh 自动挑选替代模型。
- 跨机器的模型健康同步。

## Anti-goals

- 静默降级（换成另一个模型而不告知）。
- 把上游错误吞掉或包装成 200。
- 为了「相容旧行为」而保留任何 fallback 开关。

## Constraints

- 单一主机入口：client 只连一台 AetherMesh，不做主机备援。
- redis 已存在且以 `--save ""` 启动（重启即清空）——负面缓存不需要额外持久化设计。
- K9 的 Ollama 是 **system** unit（`aiih-ollama-gpu0/gpu1`），launcher 无 sudo 权限停止它；rerank 则由 launcher 管理。
- `config/models.yaml` 与 `config/routing_rules.yaml` 有未 commit 的本地变更，实作时不可覆写。
- 测试基线：约 32 个环境相关失败（mlx_whisper、custom_providers 顺序、rerank_gpu_config Windows、dashboard_auth、security、image_gen、execution_environment）+ ~1432 passed / 7 skipped。实作后不得增加新的失败。
- `model_registry_store.get_models()` 每次比对 `models.yaml` 的 mtime（`runtime/orchestration/model_registry_store.py:60-64`），改模型设定不需要重启。

## 已决定的做法（使用者拍板）

### 1. 错误分类（`code`）

| code | 触发 | 人话内容 |
|---|---|---|
| `model_delisted` | 上游 404 `model_not_found`，或 registry 有但上游已下架 | 模型 X 在 provider Y 已不存在 |
| `no_capacity` | 上游 429 `model_concurrency_rate_limit_exceeded` | 模型 X 容量已满，建议 N 秒后重试 |
| `worker_unavailable` | dispatch 503、free-VRAM 闸口拒绝 | 模型 X 没有足够显存的 worker |
| `queue_full` | worker 队列超过 `max_worker_queue_size` | 模型 X 的 worker 排队中 |
| `timeout` | 冷载入超过 read timeout、串流中断 | 模型 X 载入/响应超时 |
| `tokens_exhausted` | `finish=length` 且内容为空（推理吃光预算） | 模型 X 的输出预算被推理用尽 |
| `provider_disabled` | provider 被关掉 | provider Y 已停用 |
| `auth_error` | 上游 401/403（例如 OpenCode `api_key_expired`） | provider Y 的 key 失效 |
| `unclassified_error` | 其它任何失败（兜底） | 未分类的错误 — 请告诉我发生了什么，我会新增一个分类 |

`unclassified_error` 必须在 `details.raw` 保留上游原始错误，并且**主动提醒**使用者补分类。

### 2. 错误物件形状

同时满足两种 envelope，内容同一份：

- OpenAI：`{"error": {"message": <人话>, "type": <type>, "code": <code>, "details": {...}}}`
- Anthropic：`{"type": "error", "error": {"type": <type>, "message": <人话>, "code": <code>, "details": {...}}}`

`details` 至少包含：`model`、`provider`、`worker`（可空）、`retry_after_s`（可空）、`alternatives`、`raw`（仅 `unclassified_error`）。

### 2.1 HTTP status 与 `type`（使用者决定）

`type` 用 OpenAI 的词表（`invalid_request_error` / `rate_limit_error` / `server_error` / `not_found_error`）；Anthropic envelope 用它的受限集合（`invalid_request_error` / `rate_limit_error` / `overloaded_error` / `api_error` / `not_found_error`），同一份内容填进两种形状。

| code | HTTP status | 备注 |
|---|---|---|
| `model_delisted` / `model_not_in_registry` | 404 | |
| `unsupported_capabilities` | 400 | client 自己的问题 |
| `provider_disabled` | 400 | |
| `auth_error` | 401 / 403 | 沿用上游 |
| `no_capacity` | 429 | 带 `Retry-After` |
| `queue_full` | **429** | 带 `Retry-After`（使用者决定，不用 503） |
| `worker_unavailable` | 503 | |
| `timeout` | 504 | |
| `tokens_exhausted` | **200** + `finish_reason=length` | 使用者决定：不破坏串流 client，OpenAI 自己也是这样；错误资讯放在非错误栏位 |
| `unclassified_error` | 500 | `details.raw` 保留上游原文 |

client 自己的验证错误（400 `bad_request`）维持原形状，不套新 envelope。`code` 保持稳定、不翻译；人话可中英夹杂。

Batches（builder 决定，已标注）：batch item 的 `error` 物件带完整 `{message, type, code, details}`，同时保留 `message` 为纯人话字串以相容现有格式（`runtime/orchestration/batch_manager.py:158-168` 现在把它压成 `{"message": str(exc), "code": "batch_request_failed"}`）；batch 层失败（`batch["error"]`、`errors[]`）同样带 code；负面缓存套用于 batch item dispatch。

分类边界（builder 决定，已标注）：

- registry 里**根本没有**这个模型（打错字、未登记）→ 新 code `model_not_in_registry`，不复用 `model_delisted`（「已不存在」对从未存在的模型不贴切，且候选清单会是空的）。
- 模型在 registry 但 capability 不符 → 新 code `unsupported_capabilities`。
- client 自己的验证错误（400 `bad_request`，例如 `runtime/orchestration/openai_handler.py:1704`）**维持原形状**，不套 `unclassified_error` 的提醒——那不是系统的问题。

### 3. 候选清单（`details.alternatives`）

- 来源：`config/models.yaml` 的 `worker_bindings` —— 哪些 `node:port` 绑了这个模型（或这个 capability），**减去刚刚失败的那个 worker**。改 `models.yaml` 就等于改候选，不需重启。
- 冷却中的 worker **要列出来并标注** `cooldown_remaining_s`，不要排除。理由：worker 冷却只有 30 秒（`AIIH_WORKER_DEGRADE_COOLDOWN=30`，连续 2 次错误触发，且需 `queue_size == 0` 才恢复 — `control_plane/worker_registry.py:86`）、provider 冷却 180 秒（`AIIH_PROVIDER_COOLDOWN=180`，只有 `model_not_found`/`provider_overloaded`/`provider_rate_limited`/`provider_timeout`/`provider_unreachable` 这 5 个 code 会进冷却 — `runtime/orchestration/routing_engine.py:235-247`），而单一主机下每个模型通常只绑 1–2 个 worker，直接排除会让清单瞬间变空。

### 4. 移除静默替换（使用者决定：全部删掉）

所有会在使用者不知情的情况下换成另一个模型的路径都移除，包括使用者自己在设定档里写的那些：

- `config/settings.py:401-402` 的 `ollama_fallback_model()`（含 `AIIH_OLLAMA_FALLBACK_MODEL` 与 `routing_rules.yaml` 的 `fallback.ollama_default_model`）、`config/settings.py:469` 的 `save_default_fallback_model`
- `runtime/orchestration/openai_handler.py:1543` 的 `_alternate_ollama_fallback` 及两个调用点（`:498`、`:1226`）
- `runtime/orchestration/openai_handler.py:1682` 的 `C_FALLBACK_MAP`
- `runtime/orchestration/openai_handler.py:1509` 的 `_local_ollama_fallback()` 及其 8 个调用点（`:337`、`:396`、`:562`、`:624`、`:931`、`:984`、`:1200`、`:1263`）；Anthropic 版本 `runtime/orchestration/anthropic_converter.py:543` 及 `router/anthropic/messages_adapter.py:244`、`:343`（含 `X-AIIH-Fallback` header）。这条链会自动挑「任何一个本机 ollama 模型」，是最严重的静默替换。
- capability 不符时的替换：`runtime/orchestration/openai_handler.py:1737-1761`（`REASON_CAPABILITY`，走同一条候选链）→ 改成 `unsupported_capabilities` 错误
- 跨 provider failover：`settings.provider_fallbacks_for()`（`config/settings.py:220`，来自 `models.yaml` 每个模型的 `provider_fallbacks`）及其使用点 `runtime/orchestration/openai_handler.py:299-336`
- `model_fallback_recorder` 与 dashboard 的 fallback 设定页：`dashboard/dashboard_server.py:1622-1682`（`/api/model-fallbacks`）、`runtime/orchestration/routing_engine.py:767`
- 会随之删除或改写的测试：`tests/test_provider_fallback.py`、`tests/test_model_fallbacks.py`、`tests/test_dashboard_fallback_ui.py`、`tests/test_dashboard_model_fallbacks.py`、`tests/test_unconfigured_provider_*_fallback*.py`、`tests/test_responses_fallback_capabilities.py` 的相关部分、`tests/test_default_model_fallback.py`、`tests/test_routing_engine.py:662`、`tests/test_responses_tool_loop.py:153-172`

保留自动的只有**同模型的其它 worker**（load balancer / dispatch 层）。

### 5. 负面缓存

`model_delisted` 这类「上游已经没有这个模型」的事实，以 `(model, provider)` 为 key、**15 分钟 TTL** 存 redis。15 分钟内不再重复踩，过期后自动重试一次。redis 以 `--save ""` 运行，重启即清空，不会留下过期知识。

### 6. 串流中的失败

- Responses：发 `response.failed`，带同一份 error 物件。
- Chat Completions：SSE 里发一个 `{"error": {...}}` event。

内容与对应非串流回应完全一致，client 不会只看到连线结束。

### 7. 本机 Ollama / rerank 开关：关进程

采「关进程」而非「只关路由」，目的是真的释出显存（P40 只有 24 GB，Strata 常驻时曾只剩 971 MiB）。

- launcher 管理的服务（rerank）：`config/services.json` 的 `{"rerank": {"enabled": false}}` 已支援跳过并停掉（`runtime/launcher/launcher.py:382-404`）。
- K9 的 Ollama 是 system unit，launcher 无法停止 —— 需要另一种方式（见「留给 builder」）。

## 留给 builder 决定

- 负面缓存的写入点、key 格式与读取位置。
- error 物件在四个 adapter 的组装位置：是否抽一个共用 helper（建议抽，避免四份实作漂移）。
- `unclassified_error` 的 catch-all 放在哪一层（router 最外层？adapter？）。
- K9 Ollama 的「关进程」方式：脚本、文件标记、还是文件 + 手动 `sudo systemctl` 的组合。
- 测试策略：错误形状的契约测试要覆盖哪几个端点与串流/非串流组合。

## 验收条件

- 请求一个上游已下架的模型 → 得到 `model_delisted` + 人话 + 候选清单；15 分钟内第二次请求不再打到上游。
- 请求一个所有 worker 都失败/冷却的模型 → 得到对应 code + 标注 cooldown 的候选清单。
- 任何静默替换路径都不存在：grep 不到 `C_FALLBACK_MAP` / `_alternate_ollama_fallback` / `_local_ollama_fallback` / `ollama_fallback_model` / `provider_fallbacks_for` / `default_model_fallback` / `X-AIIH-Fallback`。
- 串流失败时 client 收到错误 event 而非静默断线。
- `config/services.json` 关掉 rerank 后，launcher 不启动它、显存释出。
- 测试基线不增加新的失败。