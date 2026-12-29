# Batch API Plane Plugin (`busbar-plane-batch`) on Busbar 1.6.0 ABI

Tracking issue: `GetBusbar/busbar#490` (out of scope for 1.6.0; side-track prototype evaluating a 5th plane on the frozen 1.6.0 plugin ABI).

## Goal

Prove whether Busbar's frozen 1.6.0 plugin ABI (`kind: plane`, ABI 1) can host a complete 5th plane implementing the **OpenAI Batch API (`/v1/batches`) + Files API (`/v1/files`)** with cross-provider translation (**OpenAI**, **Anthropic Message Batches**, **Google Gemini Batch API**, **AWS Bedrock Batch**), virtual key authentication and tenant isolation, pre-flight batch budget caps, PII/guardrails screening on JSONL batch items, durable recovery, run-once billing, and compliance auditing, with **zero changes to Busbar core engine crates**.

## Architecture Summary

`plane-batch` and `plane-batch-plugin` export a single `typed_plugin!(Plane, BatchPlane, former_names: "batches,batch")` using only `busbar-plugin-sdk` (`features = ["json", "codec", "date"]`) and `serde`. No crypto crates, no `unsafe`, and no changes to `crates/busbar-plugin-sdk`, `crates/busbar-engine`, `crates/busbar-host`, `crates/busbar-config`, or `dist/default`.

### Declared 1.6.0 Plane Surface

- `D_ROOT_TERM`: `"batches"`
- `D_UPSTREAM_PATH`: `"/models/*"`
- `D_GROUP_PATH`: `"/pools/*"`
- `D_REQUIRES_SECTION`: `"providers"`
- `D_PROVIDER_PROTOCOL`: `openai`, `anthropic`, `gemini`, `bedrock`
- `D_PROTOCOL_AUTH`:
  - `openai`: `bearer`
  - `anthropic`: `api-key` (`x-api-key`)
  - `gemini`: `api-key` (`x-goog-api-key`)
  - `bedrock`: `sigv4` (`service: bedrock`)
- `D_LEDGER` / `D_LEDGER_SUM`: `input`, `output`, `cache_read`, `cache_write`, `batch_requests`, `per_request` (only `input`, `output`, `cache_read`, and `cache_write` are summed into `tokens`).
- `D_RETAIN_MAX`: `10_000` terminal batch records.
- `D_PROJECT_KEY`: `batch_item_count`, `batch_estimated_input_tokens`, `batch_estimated_output_tokens`, `batch_endpoint`, `batch_purpose`, `batch_file_bytes`, `batch_model`.
- `D_REWRITE_KEY`: `messages` (enables PII redaction hooks to rewrite JSONL prompts via `Plane::rewrite`).
- `D_OUTPUT_CONTENT_TYPE`: `batch.output+ndjson` (enables `RQ_OUTPUT` output gating on `/v1/files/{file_id}/content`).

### Route & Admission Matrix

| Route ID | Method & Path | Flags | Caller Class | Scope | Money | Callers |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `POST /v1/files` | data | `CALLER_HOLDER` | `SCOPE_WALK("batch_pool")` | `MONEY_NONE` | `CALLERS_DISTINCT` |
| 2 | `GET /v1/files` | data | `CALLER_HOLDER` | `SCOPE_NONE` | `MONEY_NONE` | `CALLERS_DISTINCT` |
| 3 | `GET /v1/files/{file_id}` | data | `CALLER_HOLDER` | `SCOPE_WALK("batch_pool")` | `MONEY_NONE` | `CALLERS_DISTINCT` |
| 4 | `DELETE /v1/files/{file_id}` | data | `CALLER_HOLDER` | `SCOPE_WALK("batch_pool")` | `MONEY_NONE` | `CALLERS_DISTINCT` |
| 5 | `GET /v1/files/{file_id}/content` | data | `CALLER_HOLDER` | `SCOPE_WALK("batch_pool")` | `MONEY_NONE` | `CALLERS_DISTINCT` |
| 6 | `POST /v1/batches` | data | `CALLER_HOLDER` | `SCOPE_WALK("batch_pool")` | `MONEY_UNIT` | `CALLERS_DISTINCT` |
| 7 | `GET /v1/batches` | data | `CALLER_HOLDER` | `SCOPE_NONE` | `MONEY_NONE` | `CALLERS_DISTINCT` |
| 8 | `GET /v1/batches/{batch_id}` | data | `CALLER_HOLDER` | `SCOPE_WALK("batch_pool")` | `MONEY_NONE` | `CALLERS_DISTINCT` |
| 9 | `POST /v1/batches/{batch_id}/cancel` | data | `CALLER_HOLDER` | `SCOPE_WALK("batch_pool")` | `MONEY_NONE` | `CALLERS_DISTINCT` |
| 10 | `GET /_internal/batches/recover` | `ROUTE_RECOVERY` | `CALLER_HOLDER` | `SCOPE_WALK("batch_pool")` | `MONEY_NONE` | `CALLERS_DISTINCT` |

Every route declares `D_REFUSAL_ENVELOPE`, so core auth/budget/policy refusals render as OpenAI `{"error": {"message", "type", "param", "code"}}` JSON.

### Cross-Provider Translation Matrix

| Operation | OpenAI (`openai`) | Anthropic (`anthropic`) | Google Gemini (`gemini`) | AWS Bedrock (`bedrock`) |
| --- | --- | --- | --- | --- |
| Upload JSONL | `POST /v1/files` (multipart passthrough with fresh boundary) | Caller-scoped chunk staging (`LK_CALLER` `STORE`) | `POST /upload/v1beta/files` (translated Gemini JSONL) | Caller-scoped metadata staging (inputs must be pre-staged in S3 under `s3_input_prefix`) |
| Create Batch | `POST /v1/batches` | `POST /v1/messages/batches` (`requests[]` inline translation) | `POST /v1beta/models/{model}:batchGenerateContent` | `POST /model-invocation-job` (S3 input/output config) |
| Retrieve Batch | `GET /v1/batches/{id}` | `GET /v1/messages/batches/{id}` | `GET /v1beta/{name}` | `GET /model-invocation-job/{arn}` |
| Cancel Batch | `POST /v1/batches/{id}/cancel` | `POST /v1/messages/batches/{id}/cancel` | `POST /v1beta/{name}:cancel` | `POST /model-invocation-job/{arn}/stop` |
| Output JSONL | `GET /v1/files/{out}/content` | `GET {results_url}` -> OpenAI `BatchRequestOutput` JSONL | `GET /download/v1beta/{name}:download?alt=media` -> OpenAI `BatchRequestOutput` JSONL | Pre-configured S3 `s3_output_prefix` (outputs & token manifests written directly to S3) |

### Governance Controls

1. **Virtual Key Auth & Tenant Isolation**: Every route requires `CALLER_HOLDER` and `CALLERS_DISTINCT`. All file metadata (`file:<id>`), staged chunks (`file_chunk:<id>:<idx>`), and batch metadata (`batch:<id>`) live under `LK_CALLER` core records. Any lookup for another tenant's `file_id` or `batch_id` misses and returns HTTP `404` with `AUDIT_REJECTED`, preventing ID enumeration across virtual keys.
2. **Pre-Flight Budget Admission & Run-Once Billing**: `POST /v1/batches` declares `MONEY_UNIT` and `D_ROUTE_CHARGES`, enforces `limits.max_estimated_tokens_per_batch` before dispatch, opens durable paid work (`WORK_OPEN`, `WK_LIFETIME = 86_400`, `ROUTE_RECOVERY`), and settles terminal token usage exactly once via `RUN_USAGE` (`WK_REF` + host SHA-256 `RU_EVIDENCE` digest) + `LEDGER` rows.
3. **PII & Guardrails Screening**: JSONL files uploaded with `purpose=batch` are validated line-by-line, screened by the deterministic built-in PII scanner (`off` / `audit` / `redact` / `block` for SSN, email, Luhn PAN, `sk-` keys, `AKIA` keys), and projected via `RQ_PROJECT` (`CONVERSATION` + `PROJECT_FIELD`s) for Busbar guardrail hooks (with `Plane::rewrite` splicing redacted text back into JSONL before upstream forwarding). Downloads emit `OUTPUT` when `RQ_OUTPUT` is active.
4. **Compliance Audit Trail**: Emits `AUDIT_APPLIED` / `AUDIT_REJECTED` rows for `file.upload`, `file.upload.staged`, `file.list`, `file.retrieve`, `file.delete`, `file.content`, `batch.create`, `batch.list`, `batch.retrieve`, `batch.cancel`, `batch.recover`, `batch.pii.*`, and `batch.guardrail.rewrite`.

## 1.6.0 ABI Verdict & Identified Gaps

**Verdict: Zero core engine changes held.** The entire 5th plane compiles, admits against `busbar_host::admit`, passes `vocab::route1::check_caller`, opens via `busbar_host::kinds::Plane::open`, and executes full file/batch lifecycles, tenant isolation, PII screening, cross-provider translation, durable recovery, `RUN_USAGE` billing, and OpenAI error rendering on the frozen 1.6.0 ABI.

Four concrete **post-1.6.0 additive ABI gaps** were identified during implementation for large-scale production Batch workloads:

1. **Streaming Large Request Bodies (>32 MiB up to OpenAI's 200 MiB JSONL ceiling)**: `Plane::request` receives the full buffered request body bounded by `limits.request_body_max_bytes` (default/ceiling 32 MiB). Native OpenAI `/v1/files` uploads above 32 MiB would benefit from a future streaming request-body mode (`FROM_CLIENT` `P_BODY` chunks) so 200 MiB JSONL files can stream through without full in-memory buffering.
2. **Caller-Scoped Blob Store (>64 KiB `MAX_RECORD_VALUE`) & Bedrock S3 Custody**: Core's `STORE` enforces `MAX_RECORD_VALUE = 64 KiB` per record. Native OpenAI passthrough only stores compact (~1 KiB) metadata records and is unaffected, while cross-provider file-to-inline translation (OpenAI `/v1/files` -> Anthropic `/v1/messages/batches`) stages up to `max_inline_stage_chunks * 56 KiB` (~1.8 MiB default, ~3.5 MiB max). AWS Bedrock `sigv4` auth in 1.6.0 targets `service: "bedrock"` rather than `service: "s3"`, so Bedrock jobs require pre-staged JSONL inputs under `s3_input_prefix` and write outputs and token manifests directly to `s3_output_prefix`. Supporting 100+ MiB cross-provider staging and S3 upload/manifest reading cleanly warrants a dedicated streaming blob-store `NEED` or external object-storage seam. Note also that `batch_discount_percent` is a validated operator metadata hint (`0..=100`) and is not applied to token unit counts.
3. **Explicit Monetary Pre-Hold Reservation on `WORK_OPEN`**: In 1.6.0, `MONEY_UNIT` checks current budget exhaustion before dispatch (`reserve_budget`) and settles exact spend on `RUN_USAGE`, while `limits.max_estimated_tokens_per_batch` caps per-batch exposure inside the plane. An additive `WORK_RESERVE` (or estimated-cost hold attached to `WORK_OPEN` and released on `RUN_USAGE` / `WORK_SETTLE`) would prevent concurrent in-flight 24-hour batches from overshooting a virtual key's dollar budget before completion.
4. **Chunked Multi-Item Hook Projection (>4 MiB `CONVERSATION` Cap)**: Core caps `CONVERSATION`/`CONTENT` under `RQ_PROJECT` at 4 MiB per request. Today `busbar-plane-batch` truncates the projection cleanly at 4 MiB and sets `PJ_TEXT_COMPLETE = 0` (so fail-closed hooks can reject) while running its built-in O(n) PII scanner across every line. A future iterative batch-item hook projection seam would allow external guardrail hooks to screen arbitrarily large JSONL files item-by-item.

## Third-Party Conformance

Pinned official OpenAI OpenAPI 3.1 schema (`openai/openai-openapi` commit `62d7cac5fbb5ed2cc44ebe113812ed4b490a18a4`) is extracted in `testing/conformance/spec/openai-batch-files-openapi.json` and validated by both:
- `plane-batch-plugin/tests/openapi_schema_contract.rs` (in-process JSON Schema 2020-12 verification via `busbar_plugin_sdk::json::SchemaCheck` in Rust CI), and
- `testing/conformance/batch_conformance.py` (HTTP contract + official OpenAI Python SDK `client.files` & `client.batches` conformance harness with positive and negative control legs).
