# busbar-plane-batch

Batch API (`/v1/batches` and `/v1/files`) plane plugin for Busbar (`module: batches`, `kind: plane`).

## Capabilities

- **OpenAI Batch and Files API**: implements `POST/GET /v1/files`, `GET/DELETE /v1/files/{file_id}`, `GET /v1/files/{file_id}/content`, `POST/GET /v1/batches`, `GET /v1/batches/{batch_id}`, `POST /v1/batches/{batch_id}/cancel`, and durable recovery (`GET /_internal/batches/recover`).
- **Cross-provider translation**: translates OpenAI-shaped batch and file workflows onto `openai`, `anthropic` (Message Batches), `gemini` (Gemini Batch API), and `bedrock` (AWS Bedrock Batch) upstreams while normalizing status, output JSONL, and error envelopes back to OpenAI schemas.
- **Tenant isolation**: stores all file metadata, staged JSONL chunks, and batch records under `LK_CALLER` caller-scoped records with `CALLER_HOLDER` and `CALLERS_DISTINCT` admission.
- **Governance, PII screening, and billing**: enforces pre-flight token caps, runs deterministic JSONL PII screening (`off`, `audit`, `redact`, `block`) plus `RQ_PROJECT` / `Plane::rewrite` guardrail hooks, opens durable paid work (`WORK_OPEN`), and settles terminal usage once via `RUN_USAGE` + `LEDGER`.
- **OpenAI error envelopes**: declares `D_REFUSAL_ENVELOPE` on every route so auth, budget, and policy refusals render as OpenAI `ErrorResponse` JSON.

## Architecture and Design

See [docs/design/batch-api-plane.md](docs/design/batch-api-plane.md).

## Conformance

Pins the official OpenAI OpenAPI 3.1 Batch and Files schemas (`openai/openai-openapi` commit `62d7cac5fbb5ed2cc44ebe113812ed4b490a18a4`), validated in `plane-batch-plugin/tests/openapi_schema_contract.rs` and `testing/conformance/batch_conformance.py`. See [testing/conformance/README.md](testing/conformance/README.md).

## License

Licensed under Apache-2.0. See [LICENSE](LICENSE).
