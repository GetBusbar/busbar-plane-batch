# Batch API Third-Party Conformance Kit

Validates Busbar's standalone `busbar-plane-batch` plane plugin (`/v1/batches` and `/v1/files`) against the pinned official OpenAI OpenAPI 3.1 specification and OpenAI SDK wire contracts.

## Pinned Upstream Specification

- Repository: `https://github.com/openai/openai-openapi`
- Commit: `62d7cac5fbb5ed2cc44ebe113812ed4b490a18a4`
- File: `openapi.yaml` (SHA-256: `4025c898ced72b216471519e2fd09f6f8df4efbf9390096124fe0cdf9b2a4da7`)
- Extracted JSON Schema 2020-12 subset: `spec/openai-batch-files-openapi.json`

## Suites

1. **Rust CI Schema & ABI Contract (`plane-batch-plugin/tests/`)**:
   - `plane_abi_conformance.rs`: Admits `&PLUGIN` through `busbar_plugin_sdk` (`host_side`), validates all 10 routes against `busbar_plugin_sdk::vocab::route1::check_caller`, and drives full OpenAI, Anthropic, Gemini, Bedrock, tenant-isolation, PII screening, `RQ_PROJECT`/`rewrite`, `WORK_OPEN`/`ROUTE_RECOVERY`/`RUN_USAGE`, and `RENDER_REFUSAL` flows.
   - `openapi_schema_contract.rs`: Compiles every schema in `spec/openai-batch-files-openapi.json` with `busbar_plugin_sdk::json::SchemaCheck` and verifies both positive wire outputs from `busbar-plane-batch` and negative controls.
2. **Python OpenAPI + Official OpenAI SDK Contract (`batch_conformance.py`)**:
   - Run with `python3 -I testing/conformance/batch_conformance.py`.
   - Verifies positive control, negative control, loopback HTTP contract, and (when `openai` is installed) official `openai.OpenAI` `client.files` & `client.batches` wire deserialization.
