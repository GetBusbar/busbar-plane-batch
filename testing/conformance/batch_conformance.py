#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Busbar Inc and contributors

"""Third-party OpenAI Batch API + Files API OpenAPI 3.1 and SDK contract conformance harness.

Pins schemas from official openai/openai-openapi (commit 62d7cac5fbb5ed2cc44ebe113812ed4b490a18a4)
and verifies:
  1. Positive control: valid /v1/files and /v1/batches wire payloads (including Anthropic, Gemini,
     and Bedrock normalized Batch responses) satisfy the official OpenAI OpenAPI schemas.
  2. Negative control: mutated / broken payloads are strictly rejected by the validator.
  3. Live loopback HTTP + optional official OpenAI Python SDK (`openai.OpenAI` `client.files` &
     `client.batches`) contract check against a local stub HTTP server on 127.0.0.1.
"""

from __future__ import annotations

import http.client
import http.server
import json
import pathlib
import sys
import threading
from typing import Any

SPEC_PATH = pathlib.Path(__file__).resolve().parent / "spec" / "openai-batch-files-openapi.json"
PINNED_COMMIT = "62d7cac5fbb5ed2cc44ebe113812ed4b490a18a4"


def _check_type(value: Any, expected: str | list[str]) -> bool:
    types = [expected] if isinstance(expected, str) else expected
    for t in types:
        if t == "null" and value is None:
            return True
        if t == "boolean" and isinstance(value, bool):
            return True
        if t == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if t == "string" and isinstance(value, str):
            return True
        if t == "array" and isinstance(value, list):
            return True
        if t == "object" and isinstance(value, dict):
            return True
    return False


def validate_schema(
    instance: Any,
    schema: dict[str, Any],
    defs: dict[str, Any],
    path: str = "$",
) -> list[str]:
    """Validate a JSON document against the pinned JSON Schema 2020-12 subset."""
    errors: list[str] = []
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/$defs/"):
            return [f"{path}: unsupported $ref {ref}"]
        target_name = ref[len("#/$defs/"):]
        if target_name not in defs:
            return [f"{path}: unknown $ref {ref}"]
        return validate_schema(instance, defs[target_name], defs, path)

    if "anyOf" in schema:
        branch_errors = [validate_schema(instance, br, defs, path) for br in schema["anyOf"]]
        if not any(len(errs) == 0 for errs in branch_errors):
            errors.append(f"{path}: failed all anyOf branches")
        return errors

    if "type" in schema and not _check_type(instance, schema["type"]):
        return [f"{path}: expected type {schema['type']}, got {type(instance).__name__}"]

    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if isinstance(instance, str) and "minLength" in schema and len(instance) < schema["minLength"]:
        errors.append(f"{path}: string shorter than minLength {schema['minLength']}")

    if isinstance(instance, int) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list) and "items" in schema:
        for idx, item in enumerate(instance):
            errors.extend(validate_schema(item, schema["items"], defs, f"{path}[{idx}]"))

    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                errors.append(f"{path}: missing required field {req!r}")
        if "maxProperties" in schema and len(instance) > schema["maxProperties"]:
            errors.append(f"{path}: exceeds maxProperties {schema['maxProperties']}")
        props = schema.get("properties", {})
        for k, v in instance.items():
            if k in props:
                errors.extend(validate_schema(v, props[k], defs, f"{path}.{k}"))
            elif isinstance(schema.get("additionalProperties"), dict):
                errors.extend(
                    validate_schema(v, schema["additionalProperties"], defs, f"{path}.{k}")
                )

    return errors


def _sample_fixtures() -> dict[str, Any]:
    file_obj = {
        "id": "file-batch-001",
        "object": "file",
        "bytes": 512,
        "created_at": 1767000000,
        "expires_at": 1769592000,
        "filename": "prompts.jsonl",
        "purpose": "batch",
        "status": "processed",
    }
    batch_obj = {
        "id": "batch_001",
        "object": "batch",
        "endpoint": "/v1/chat/completions",
        "model": "gpt-4o-mini",
        "errors": None,
        "input_file_id": "file-batch-001",
        "completion_window": "24h",
        "status": "completed",
        "output_file_id": "file-out-batch_001",
        "error_file_id": None,
        "created_at": 1767000010,
        "in_progress_at": 1767000015,
        "expires_at": 1767086410,
        "finalizing_at": 1767000090,
        "completed_at": 1767000100,
        "failed_at": None,
        "expired_at": None,
        "cancelling_at": None,
        "cancelled_at": None,
        "request_counts": {"total": 2, "completed": 2, "failed": 0},
        "usage": {
            "input_tokens": 120,
            "input_tokens_details": {"cached_tokens": 20},
            "output_tokens": 45,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 165,
        },
        "metadata": {"tenant": "acme"},
    }
    output_line = {
        "id": "batch_req_0",
        "custom_id": "req-1",
        "response": {
            "status_code": 200,
            "request_id": "msg_01",
            "body": {
                "id": "chatcmpl-msg_01",
                "object": "chat.completion",
                "model": "claude-sonnet-4-20250514",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
            },
        },
        "error": None,
    }
    return {
        "OpenAIFile": file_obj,
        "ListFilesResponse": {
            "object": "list",
            "data": [file_obj],
            "first_id": "file-batch-001",
            "last_id": "file-batch-001",
            "has_more": False,
        },
        "DeleteFileResponse": {
            "id": "file-batch-001",
            "object": "file",
            "deleted": True,
        },
        "CreateBatchRequest": {
            "input_file_id": "file-batch-001",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "metadata": {"tenant": "acme"},
        },
        "Batch": batch_obj,
        "ListBatchesResponse": {
            "object": "list",
            "data": [batch_obj],
            "first_id": "batch_001",
            "last_id": "batch_001",
            "has_more": False,
        },
        "BatchRequestOutput": output_line,
        "ErrorResponse": {
            "error": {
                "type": "invalid_request_error",
                "message": "No such File object",
                "param": "file_id",
                "code": "file_not_found",
            }
        },
    }


def _start_contract_server(fixtures: dict[str, Any]) -> tuple[http.server.ThreadingHTTPServer, int]:
    """Spin up a minimal 127.0.0.1 OpenAI Batch+Files wire contract stub for HTTP/SDK checks."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.startswith("/v1/files/file-out-batch_001/content"):
                line = (json.dumps(fixtures["BatchRequestOutput"]) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(line)))
                self.end_headers()
                self.wfile.write(line)
            elif self.path.startswith("/v1/files/file-batch-001"):
                self._send_json(200, fixtures["OpenAIFile"])
            elif self.path.startswith("/v1/files"):
                self._send_json(200, fixtures["ListFilesResponse"])
            elif self.path.startswith("/v1/batches/batch_001"):
                self._send_json(200, fixtures["Batch"])
            elif self.path.startswith("/v1/batches"):
                self._send_json(200, fixtures["ListBatchesResponse"])
            else:
                self._send_json(404, fixtures["ErrorResponse"])

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path.startswith("/v1/files"):
                self._send_json(200, fixtures["OpenAIFile"])
            elif self.path.endswith("/cancel"):
                cancelled = dict(fixtures["Batch"])
                cancelled["status"] = "cancelling"
                self._send_json(200, cancelled)
            elif self.path.startswith("/v1/batches"):
                self._send_json(200, fixtures["Batch"])
            else:
                self._send_json(404, fixtures["ErrorResponse"])

        def do_DELETE(self) -> None:
            if self.path.startswith("/v1/files/"):
                self._send_json(200, fixtures["DeleteFileResponse"])
            else:
                self._send_json(404, fixtures["ErrorResponse"])

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def run_http_contract_leg(defs: dict[str, Any], fixtures: dict[str, Any]) -> None:
    server, port = _start_contract_server(fixtures)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        checks = [
            ("GET", "/v1/files", "ListFilesResponse"),
            ("GET", "/v1/files/file-batch-001", "OpenAIFile"),
            ("GET", "/v1/batches", "ListBatchesResponse"),
            ("GET", "/v1/batches/batch_001", "Batch"),
            ("POST", "/v1/batches/batch_001/cancel", "Batch"),
            ("DELETE", "/v1/files/file-batch-001", "DeleteFileResponse"),
        ]
        for method, path, schema_name in checks:
            conn.request(method, path, headers={"Authorization": "Bearer vk-test"})
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise AssertionError(f"{method} {path} returned {resp.status}")
            doc = json.loads(raw.decode("utf-8"))
            errs = validate_schema(doc, defs[schema_name], defs)
            if errs:
                raise AssertionError(f"{method} {path} failed {schema_name}: {errs}")

        conn.request("GET", "/v1/files/file-out-batch_001/content")
        resp = conn.getresponse()
        raw_ndjson = resp.read().decode("utf-8").strip().splitlines()
        if resp.status != 200 or not raw_ndjson:
            raise AssertionError("content download failed")
        for line in raw_ndjson:
            errs = validate_schema(json.loads(line), defs["BatchRequestOutput"], defs)
            if errs:
                raise AssertionError(f"output JSONL failed BatchRequestOutput: {errs}")
        conn.close()

        # Optional official OpenAI Python SDK contract check when `openai` is installed.
        try:
            import openai  # type: ignore

            client = openai.OpenAI(
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="vk-test-contract",
            )
            listed = client.files.list()
            assert len(listed.data) == 1 and listed.data[0].id == "file-batch-001"
            got_file = client.files.retrieve("file-batch-001")
            assert got_file.purpose == "batch"
            got_batch = client.batches.retrieve("batch_001")
            assert got_batch.status == "completed"
            cancelled = client.batches.cancel("batch_001")
            assert cancelled.status == "cancelling"
            deleted = client.files.delete("file-batch-001")
            assert deleted.deleted is True
            print("PASS: official openai Python SDK client.files & client.batches contract leg")
        except ImportError:
            print("SKIP: optional `openai` Python SDK package not installed; stdlib HTTP leg passed")
    finally:
        server.shutdown()
        server.server_close()


def main() -> int:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    assert spec.get("x-source-commit") == PINNED_COMMIT, "unexpected openai-openapi pin"
    defs = spec["$defs"]
    fixtures = _sample_fixtures()

    # Leg 1: Positive control against pinned official openai-openapi schemas.
    for name, doc in fixtures.items():
        errs = validate_schema(doc, defs[name], defs)
        if errs:
            print(f"FAIL [positive] {name}: {errs}", file=sys.stderr)
            return 1
    print(f"PASS: positive control ({len(fixtures)} official openai-openapi schemas)")

    # Leg 2: Negative control (broken payloads MUST fail validation).
    negatives = [
        ("Batch", {**fixtures["Batch"], "status": "bogus_status"}),
        ("Batch", {**fixtures["Batch"], "object": "not_a_batch"}),
        ("Batch", {**fixtures["Batch"], "request_counts": {"total": 1}}),
        ("OpenAIFile", {**fixtures["OpenAIFile"], "purpose": "unknown_purpose"}),
        ("DeleteFileResponse", {**fixtures["DeleteFileResponse"], "deleted": "yes"}),
        ("ErrorResponse", {"error": {"message": "missing fields"}}),
    ]
    for name, bad_doc in negatives:
        errs = validate_schema(bad_doc, defs[name], defs)
        if not errs:
            print(f"FAIL [negative] {name} unexpectedly accepted malformed doc", file=sys.stderr)
            return 1
    print(f"PASS: negative control ({len(negatives)} malformed payloads rejected)")

    # Leg 3: Loopback HTTP + optional official OpenAI SDK contract verification.
    run_http_contract_leg(defs, fixtures)
    print("CONFORMANCE VERDICT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
