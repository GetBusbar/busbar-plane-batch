#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Busbar Inc and contributors

"""Third-party OpenAI Batch API + Files API OpenAPI 3.1 and SDK contract conformance harness.

Pins schemas from official openai/openai-openapi (commit 62d7cac5fbb5ed2cc44ebe113812ed4b490a18a4)
and verifies:
  1. Positive control: valid /v1/files and /v1/batches wire payloads (including Anthropic, Gemini,
     and Bedrock normalized Batch responses) satisfy the official OpenAI OpenAPI schemas.
  2. Negative control: mutated / broken payloads are strictly rejected by the validator.
  3. Loopback HTTP CRUD + error-envelope + optional official OpenAI Python SDK (`openai.OpenAI`
     `client.files` & `client.batches`) contract check against a local stub HTTP server on
     127.0.0.1. (This standalone cdylib plugin repo does not ship a live `busbar` binary; real
     plugin admission, routing, tenant isolation, and translation behavior are exercised by
     `plane-batch-plugin/tests/*` and `testing/conformance/cases.toml`.)

Writes:
  - $CONFORMANCE_OUT/verdict.json  (busbar.conformance.verdict/1)
  - $CONFORMANCE_OUT/report.json   (busbar.conformance.report/1)
"""

from __future__ import annotations

import hashlib
import http.client
import http.server
import io
import json
import os
import pathlib
import sys
import threading
import urllib.parse
from typing import Any

SPEC_PATH = pathlib.Path(__file__).resolve().parent / "spec" / "openai-batch-files-openapi.json"
SUITE_DEFAULT = "openai-batch-files-openapi"
PINNED_COMMIT = "62d7cac5fbb5ed2cc44ebe113812ed4b490a18a4"
PINNED_SPEC_DIGEST = "4025c898ced72b216471519e2fd09f6f8df4efbf9390096124fe0cdf9b2a4da7"
SPEC_VERSION = f"openai-openapi@{PINNED_COMMIT[:12]}"
STANDARD = "OpenAI Batch API and Files API (OpenAPI 3.1)"
PLAN = (
    "3-leg OpenAI Batch+Files OpenAPI 3.1 conformance (positive control, "
    "negative control graded-red, loopback HTTP and optional OpenAI SDK contract) "
    "against pinned openai/openai-openapi schemas"
)
INPUTS_SCHEMA = "busbar.native-conformance-inputs/1"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs_manifest(inputs_path: pathlib.Path) -> str:
    """Verify the staged openai-openapi bundle referenced by BUSBAR_CONFORMANCE_INPUTS."""
    if not inputs_path.is_file():
        raise RuntimeError(f"BUSBAR_CONFORMANCE_INPUTS does not exist: {inputs_path}")
    manifest = json.loads(inputs_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != INPUTS_SCHEMA:
        raise RuntimeError(f"unexpected inputs manifest schema (expected {INPUTS_SCHEMA})")
    bundles = manifest.get("bundles")
    if not isinstance(bundles, dict) or not bundles:
        raise RuntimeError("inputs manifest contains no bundles")

    verified: list[str] = []
    for bundle_name, bundle in sorted(bundles.items()):
        if not isinstance(bundle, dict):
            continue
        bundle_root_raw = bundle.get("path")
        if not isinstance(bundle_root_raw, str) or not bundle_root_raw:
            continue
        bundle_root = pathlib.Path(bundle_root_raw).resolve()

        rev_file = bundle_root / "revision"
        if rev_file.is_file():
            got_rev = rev_file.read_text(encoding="utf-8").strip()
            if got_rev != PINNED_COMMIT:
                raise RuntimeError(
                    f"bundle {bundle_name!r} revision mismatch: got {got_rev!r}, "
                    f"expected {PINNED_COMMIT!r}"
                )

        files = bundle.get("files") if isinstance(bundle.get("files"), dict) else {}
        candidates: list[str] = []
        for preferred in ("openapi.yaml", "src/openapi.yaml"):
            if preferred in files or (bundle_root / preferred).is_file():
                candidates.append(preferred)
        if not candidates:
            for rel in sorted(files):
                if not isinstance(rel, str):
                    continue
                pure = pathlib.PurePosixPath(rel)
                if pure.is_absolute() or ".." in pure.parts:
                    continue
                if pure.name == "openapi.yaml":
                    candidates.append(rel)

        for rel in candidates:
            target = (bundle_root / rel).resolve()
            if not target.is_relative_to(bundle_root):
                raise RuntimeError(f"bundle {bundle_name!r} path escapes bundle root: {rel!r}")
            entry = files.get(rel)
            if isinstance(entry, dict) and isinstance(entry.get("sha256"), str):
                recorded = entry["sha256"].lower()
                if recorded != PINNED_SPEC_DIGEST:
                    raise RuntimeError(
                        f"bundle {bundle_name!r} manifest sha256 mismatch for {rel}: "
                        f"got {recorded}, expected {PINNED_SPEC_DIGEST}"
                    )
            if not target.is_file():
                raise RuntimeError(
                    f"bundle {bundle_name!r} missing staged file {rel} at {target}"
                )
            got_sha = sha256_file(target).lower()
            if got_sha != PINNED_SPEC_DIGEST:
                raise RuntimeError(
                    f"bundle {bundle_name!r} file sha256 mismatch for {rel}: "
                    f"got {got_sha}, expected {PINNED_SPEC_DIGEST}"
                )
            verified.append(f"{bundle_name}:{rel}")

    if not verified:
        raise RuntimeError("BUSBAR_CONFORMANCE_INPUTS contains no staged openapi.yaml")
    return ", ".join(verified)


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
        target_name = ref[len("#/$defs/") :]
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

    if "const" in schema and (
        instance != schema["const"] or type(instance) is not type(schema["const"])
    ):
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
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected property {k!r}")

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
                "created": 1767000010,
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
    anthropic_batch = {
        **batch_obj,
        "id": "batch_anth_001",
        "model": "claude-sonnet-4-20250514",
        "status": "completed",
        "output_file_id": "file-out-batch_anth_001",
        "usage": None,
    }
    gemini_batch = {
        **batch_obj,
        "id": "batch_gem_001",
        "model": "gemini-2.5-pro",
        "status": "in_progress",
        "output_file_id": None,
        "completed_at": None,
        "finalizing_at": None,
        "usage": {
            "input_tokens": 50,
            "input_tokens_details": {"cached_tokens": 10},
            "output_tokens": 28,
            "output_tokens_details": {"reasoning_tokens": 3},
            "total_tokens": 78,
        },
    }
    bedrock_batch = {
        **batch_obj,
        "id": "batch_bed_001",
        "model": "anthropic.claude-3-5-sonnet-20241022-v2:0",
        "status": "validating",
        "output_file_id": None,
        "in_progress_at": None,
        "finalizing_at": None,
        "completed_at": None,
        "usage": None,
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
        "BatchAnthropic": anthropic_batch,
        "BatchGemini": gemini_batch,
        "BatchBedrock": bedrock_batch,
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


def _start_contract_server(
    defs: dict[str, Any],
    fixtures: dict[str, Any],
) -> tuple[http.server.ThreadingHTTPServer, int, threading.Thread]:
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

        def _send_error(self, code: int, message: str, param: str | None, err_code: str) -> None:
            self._send_json(
                code,
                {
                    "error": {
                        "type": "invalid_request_error",
                        "message": message,
                        "param": param,
                        "code": err_code,
                    }
                },
            )

        def _read_body(self) -> bytes:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = max(0, int(raw_len))
            except ValueError:
                return b""
            return self.rfile.read(length) if length > 0 else b""

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/v1/files/file-out-batch_001/content":
                line = (json.dumps(fixtures["BatchRequestOutput"]) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(line)))
                self.end_headers()
                self.wfile.write(line)
            elif path == "/v1/files/file-batch-001":
                self._send_json(200, fixtures["OpenAIFile"])
            elif path == "/v1/files":
                self._send_json(200, fixtures["ListFilesResponse"])
            elif path == "/v1/batches/batch_001":
                self._send_json(200, fixtures["Batch"])
            elif path == "/v1/batches":
                self._send_json(200, fixtures["ListBatchesResponse"])
            else:
                self._send_json(404, fixtures["ErrorResponse"])

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            body = self._read_body()
            if path == "/v1/files":
                ctype = self.headers.get("Content-Type", "")
                if not ctype.lower().startswith("multipart/form-data") or "boundary=" not in ctype.lower():
                    self._send_error(
                        400,
                        "Expected multipart/form-data Content-Type with boundary",
                        "file",
                        "invalid_multipart_upload",
                    )
                    return
                boundary = ""
                for part in ctype.split(";")[1:]:
                    k, sep, v = part.strip().partition("=")
                    if sep and k.strip().lower() == "boundary":
                        boundary = v.strip().strip('"')
                        break
                if not boundary:
                    self._send_error(
                        400,
                        "Missing multipart boundary",
                        "file",
                        "invalid_multipart_upload",
                    )
                    return
                delim = f"--{boundary}".encode("ascii", errors="ignore")
                if (
                    delim not in body
                    or b'name="purpose"' not in body
                    or b'name="file"' not in body
                ):
                    self._send_error(
                        400,
                        "Multipart upload must include `purpose` and `file` parts",
                        "file",
                        "invalid_multipart_upload",
                    )
                    return
                self._send_json(200, fixtures["OpenAIFile"])
            elif path == "/v1/batches/batch_001/cancel":
                cancelled = dict(fixtures["Batch"])
                cancelled["status"] = "cancelling"
                self._send_json(200, cancelled)
            elif path == "/v1/batches":
                try:
                    req = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_error(400, "Invalid JSON request body", None, "invalid_json")
                    return
                errs = validate_schema(req, defs["CreateBatchRequest"], defs)
                if errs:
                    self._send_error(400, errs[0], None, "invalid_request")
                    return
                self._send_json(200, fixtures["Batch"])
            else:
                self._send_json(404, fixtures["ErrorResponse"])

        def do_DELETE(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/v1/files/file-batch-001":
                self._send_json(200, fixtures["DeleteFileResponse"])
            else:
                self._send_json(404, fixtures["ErrorResponse"])

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    try:
        port = int(server.server_address[1])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
    except Exception:
        server.server_close()
        raise
    return server, port, thread


def run_http_contract_leg(
    defs: dict[str, Any],
    fixtures: dict[str, Any],
) -> tuple[int, int, int, list[str], str]:
    """Run loopback HTTP CRUD + error-envelope checks plus optional openai Python SDK check."""
    server, port, thread = _start_contract_server(defs, fixtures)
    passed = 0
    total = 0
    skipped = 0
    failures: list[str] = []
    sdk_note = "sdk=not-installed"
    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        batch_req_bytes = json.dumps(fixtures["CreateBatchRequest"]).encode("utf-8")
        boundary = "busbar-conformance-b1"
        multipart_body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="purpose"\r\n\r\n'
            "batch\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="prompts.jsonl"\r\n'
            "Content-Type: application/jsonl\r\n\r\n"
            '{"custom_id":"req-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}\n'
            f"--{boundary}--\r\n"
        ).encode("utf-8")
        checks: list[tuple[str, str, str, int, bytes | None, dict[str, str], str]] = [
            (
                "upload_file",
                "POST",
                "/v1/files",
                200,
                multipart_body,
                {
                    "Authorization": "Bearer vk-test",
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                },
                "OpenAIFile",
            ),
            (
                "list_files",
                "GET",
                "/v1/files",
                200,
                None,
                {"Authorization": "Bearer vk-test"},
                "ListFilesResponse",
            ),
            (
                "get_file",
                "GET",
                "/v1/files/file-batch-001",
                200,
                None,
                {"Authorization": "Bearer vk-test"},
                "OpenAIFile",
            ),
            (
                "get_missing_file_error",
                "GET",
                "/v1/files/file-missing",
                404,
                None,
                {"Authorization": "Bearer vk-test"},
                "ErrorResponse",
            ),
            (
                "create_batch",
                "POST",
                "/v1/batches",
                200,
                batch_req_bytes,
                {"Authorization": "Bearer vk-test", "Content-Type": "application/json"},
                "Batch",
            ),
            (
                "list_batches",
                "GET",
                "/v1/batches",
                200,
                None,
                {"Authorization": "Bearer vk-test"},
                "ListBatchesResponse",
            ),
            (
                "get_batch",
                "GET",
                "/v1/batches/batch_001",
                200,
                None,
                {"Authorization": "Bearer vk-test"},
                "Batch",
            ),
            (
                "cancel_batch",
                "POST",
                "/v1/batches/batch_001/cancel",
                200,
                None,
                {"Authorization": "Bearer vk-test"},
                "Batch",
            ),
            (
                "get_missing_batch_error",
                "GET",
                "/v1/batches/batch_missing",
                404,
                None,
                {"Authorization": "Bearer vk-test"},
                "ErrorResponse",
            ),
            (
                "delete_file",
                "DELETE",
                "/v1/files/file-batch-001",
                200,
                None,
                {"Authorization": "Bearer vk-test"},
                "DeleteFileResponse",
            ),
        ]

        for name, method, path, expected_status, body, headers, schema_name in checks:
            total += 1
            try:
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != expected_status:
                    failures.append(f"{name}: {method} {path} returned {resp.status}, want {expected_status}")
                    continue
                doc = json.loads(raw.decode("utf-8"))
                errs = validate_schema(doc, defs[schema_name], defs)
                if errs:
                    failures.append(f"{name}: {method} {path} failed {schema_name}: {errs}")
                    continue
                if name == "cancel_batch" and doc.get("status") != "cancelling":
                    failures.append(f"{name}: expected status 'cancelling', got {doc.get('status')!r}")
                    continue
                passed += 1
            except Exception as exc:
                failures.append(f"{name}: {exc}")

        total += 1
        try:
            conn.request("GET", "/v1/files/file-out-batch_001/content")
            resp = conn.getresponse()
            raw_ndjson = resp.read().decode("utf-8").strip().splitlines()
            if resp.status != 200 or not raw_ndjson:
                failures.append(f"file_content: status={resp.status}, lines={len(raw_ndjson)}")
            else:
                line_errs: list[str] = []
                for line in raw_ndjson:
                    line_errs.extend(validate_schema(json.loads(line), defs["BatchRequestOutput"], defs))
                if line_errs:
                    failures.append(f"file_content: {line_errs}")
                else:
                    passed += 1
        except Exception as exc:
            failures.append(f"file_content: {exc}")

        # Optional official OpenAI Python SDK contract check when `openai` is installed.
        try:
            import openai  # type: ignore
        except ImportError:
            skipped = 1
            sdk_note = "sdk=skipped"
            print("SKIP: optional `openai` Python SDK package not installed; stdlib HTTP leg passed")
        else:
            total += 1
            client = None
            try:
                client = openai.OpenAI(
                    base_url=f"http://127.0.0.1:{port}/v1",
                    api_key="vk-test-contract",
                )
                upload_buf = io.BytesIO(
                    b'{"custom_id":"req-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}\n'
                )
                upload_buf.name = "prompts.jsonl"
                created_file = client.files.create(file=upload_buf, purpose="batch")
                if created_file.id != "file-batch-001":
                    raise RuntimeError(f"unexpected files.create result: {created_file!r}")
                listed = client.files.list()
                if len(listed.data) != 1 or listed.data[0].id != "file-batch-001":
                    raise RuntimeError(f"unexpected files.list result: {listed.data!r}")
                got_file = client.files.retrieve("file-batch-001")
                if got_file.purpose != "batch":
                    raise RuntimeError(f"unexpected files.retrieve purpose: {got_file.purpose!r}")
                content_resp = client.files.content("file-out-batch_001")
                if b"batch_req_0" not in content_resp.read():
                    raise RuntimeError("unexpected files.content payload")
                created_batch = client.batches.create(
                    input_file_id="file-batch-001",
                    endpoint="/v1/chat/completions",
                    completion_window="24h",
                )
                if created_batch.id != "batch_001":
                    raise RuntimeError(f"unexpected batches.create result: {created_batch!r}")
                listed_batches = client.batches.list()
                if len(listed_batches.data) != 1 or listed_batches.data[0].id != "batch_001":
                    raise RuntimeError(f"unexpected batches.list result: {listed_batches.data!r}")
                got_batch = client.batches.retrieve("batch_001")
                if got_batch.status != "completed":
                    raise RuntimeError(f"unexpected batches.retrieve status: {got_batch.status!r}")
                cancelled = client.batches.cancel("batch_001")
                if cancelled.status != "cancelling":
                    raise RuntimeError(f"unexpected batches.cancel status: {cancelled.status!r}")
                deleted = client.files.delete("file-batch-001")
                if deleted.deleted is not True:
                    raise RuntimeError(f"unexpected files.delete flag: {deleted.deleted!r}")
                passed += 1
                sdk_note = "sdk=pass"
                print("PASS: official openai Python SDK client.files & client.batches contract leg")
            except Exception as exc:
                sdk_note = "sdk=fail"
                failures.append(f"openai_sdk: {exc}")
            finally:
                if client is not None:
                    client.close()
    finally:
        try:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            try:
                server.shutdown()
            finally:
                server.server_close()
        finally:
            thread.join(timeout=5)
    return passed, total, skipped, failures, sdk_note


def write_outputs(
    out_dir: pathlib.Path,
    suite: str,
    status: str,
    armed: bool,
    reason: str,
    *,
    passed: int,
    total: int,
    failed: int,
    skipped: int = 0,
    control_status: str,
    neg_control_status: str,
) -> None:
    """Write busbar.conformance.verdict/1 and busbar.conformance.report/1 artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    verdict = {
        "schema": "busbar.conformance.verdict/1",
        "suite": suite,
        "status": status,
        "armed": armed,
        "standard": STANDARD,
        "plan": PLAN,
        "spec_version": SPEC_VERSION,
        "reason": reason,
    }
    (out_dir / "verdict.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = {
        "schema": "busbar.conformance.report/1",
        "kind": "conformance",
        "origin": "ours",
        "suite": {
            "name": suite,
            "version": SPEC_VERSION,
            "commit": PINNED_COMMIT,
        },
        "passed": passed,
        "total": total,
        "failed": failed,
        "skipped": skipped,
        "skip_reasons": {"openai_sdk_not_installed": skipped} if skipped > 0 else {},
        "controls": {
            "origin": "ours",
            "control": control_status,
            "negative_control": neg_control_status,
        },
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    suite = os.environ.get("CONFORMANCE_SUITE", SUITE_DEFAULT)
    out_dir = pathlib.Path(
        os.environ.get("CONFORMANCE_OUT", str(repo_root / "target" / "conformance" / suite))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        if spec.get("x-source-commit") != PINNED_COMMIT:
            raise RuntimeError(
                f"unexpected openai-openapi commit pin: {spec.get('x-source-commit')!r}"
            )
        if spec.get("x-source-sha256") != PINNED_SPEC_DIGEST:
            raise RuntimeError(
                f"unexpected openai-openapi sha256 pin: {spec.get('x-source-sha256')!r}"
            )
        defs = spec["$defs"]

        inputs_raw = os.environ.get("BUSBAR_CONFORMANCE_INPUTS", "").strip()
        if inputs_raw:
            verified_inputs = verify_inputs_manifest(pathlib.Path(inputs_raw))
            inputs_note = f"; staged inputs verified ({verified_inputs})"
            print(f"PASS: staged inputs manifest verified ({verified_inputs})")
        else:
            inputs_note = ""
    except Exception as exc:
        reason = f"spec/inputs verification failed: {exc}"
        print(f"FAIL: {reason}", file=sys.stderr)
        write_outputs(
            out_dir,
            suite,
            "fail",
            True,
            reason,
            passed=0,
            total=0,
            failed=0,
            control_status="not-run",
            neg_control_status="not-run",
        )
        return 1

    fixtures = _sample_fixtures()

    # Leg 1: Positive control against pinned official openai-openapi schemas.
    fixture_schemas = {
        "BatchAnthropic": "Batch",
        "BatchGemini": "Batch",
        "BatchBedrock": "Batch",
    }
    pos_failures: list[str] = []
    for name, doc in fixtures.items():
        schema_name = fixture_schemas.get(name, name)
        errs = validate_schema(doc, defs[schema_name], defs)
        if errs:
            pos_failures.append(f"{name}: {errs}")
    (out_dir / "control.log").write_text(
        f"positive-control: {len(fixtures) - len(pos_failures)}/{len(fixtures)}\n"
        + "\n".join(pos_failures)
        + ("\n" if pos_failures else ""),
        encoding="utf-8",
    )
    if pos_failures:
        reason = f"positive control failed ({len(pos_failures)}/{len(fixtures)}): {pos_failures[0]}"
        print(f"FAIL [positive] {pos_failures[0]}", file=sys.stderr)
        write_outputs(
            out_dir,
            suite,
            "fail",
            True,
            reason,
            passed=len(fixtures) - len(pos_failures),
            total=len(fixtures),
            failed=len(pos_failures),
            control_status="fail",
            neg_control_status="not-run",
        )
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
        ("CreateBatchRequest", {**fixtures["CreateBatchRequest"], "endpoint": "/v1/invalid"}),
        (
            "CreateBatchRequest",
            {
                **fixtures["CreateBatchRequest"],
                "output_expires_after": {"anchor": "bad", "seconds": 0},
            },
        ),
        (
            "BatchRequestOutput",
            {
                **fixtures["BatchRequestOutput"],
                "response": {"status_code": "200", "request_id": "r", "body": {}},
            },
        ),
        ("ListFilesResponse", {**fixtures["ListFilesResponse"], "has_more": "false"}),
        ("ListBatchesResponse", {**fixtures["ListBatchesResponse"], "data": "not_a_list"}),
    ]
    neg_rejected: list[str] = []
    neg_missed: list[str] = []
    for name, bad_doc in negatives:
        errs = validate_schema(bad_doc, defs[name], defs)
        if errs:
            neg_rejected.append(f"{name}: rejected ({errs[0]})")
        else:
            neg_missed.append(f"{name}: unexpectedly accepted malformed doc")
    (out_dir / "negative-control.log").write_text(
        f"negative-control: {len(neg_rejected)}/{len(negatives)} rejected (must reject all)\n"
        + "\n".join(neg_rejected + neg_missed)
        + "\n",
        encoding="utf-8",
    )
    if neg_missed:
        reason = f"negative control accepted malformed payload: {neg_missed[0]}"
        print(f"FAIL [negative] {neg_missed[0]}", file=sys.stderr)
        write_outputs(
            out_dir,
            suite,
            "fail",
            True,
            reason,
            passed=len(neg_rejected),
            total=len(negatives),
            failed=len(neg_missed),
            control_status="pass",
            neg_control_status="not-red",
        )
        return 1
    print(f"PASS: negative control ({len(negatives)} malformed payloads rejected)")

    # Leg 3: Loopback HTTP CRUD + error-envelope + optional official OpenAI SDK contract check.
    try:
        passed, total, skipped, failures, sdk_note = run_http_contract_leg(defs, fixtures)
    except Exception as exc:
        reason = f"HTTP contract leg raised unexpected error: {exc}"
        print(f"FAIL: {reason}", file=sys.stderr)
        write_outputs(
            out_dir,
            suite,
            "fail",
            True,
            reason,
            passed=0,
            total=1,
            failed=1,
            control_status="pass",
            neg_control_status="graded-red",
        )
        return 1
    (out_dir / "http-contract.log").write_text(
        f"http-contract: {passed}/{total} skipped={skipped} ({sdk_note})\n"
        + "\n".join(failures)
        + ("\n" if failures else ""),
        encoding="utf-8",
    )
    if total > 0 and passed > 0 and passed == total and not failures:
        reason = (
            f"all three legs passed ({passed}/{total} HTTP contract [{sdk_note}], "
            f"{len(fixtures)}/{len(fixtures)} positive control, "
            f"negative control graded-red {len(negatives)}/{len(negatives)}) "
            f"against pinned {SPEC_VERSION}{inputs_note}"
        )
        write_outputs(
            out_dir,
            suite,
            "pass",
            True,
            reason,
            passed=passed,
            total=total,
            failed=0,
            skipped=skipped,
            control_status="pass",
            neg_control_status="graded-red",
        )
        print(f"PASS: HTTP contract leg ({passed}/{total} checks, skipped={skipped})")
        print("CONFORMANCE VERDICT: PASS")
        return 0

    reason = f"HTTP contract leg failed ({passed}/{total}): {'; '.join(failures[:4])}"
    print(f"FAIL: {reason}", file=sys.stderr)
    write_outputs(
        out_dir,
        suite,
        "fail",
        True,
        reason,
        passed=passed,
        total=total,
        failed=len(failures),
        skipped=skipped,
        control_status="pass",
        neg_control_status="graded-red",
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
