// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Busbar Inc and contributors

//! Third-party OpenAI OpenAPI 3.1 schema contract tests (`openai/openai-openapi` pinned at
//! `62d7cac5fbb5ed2cc44ebe113812ed4b490a18a4`), validated in-process with
//! `busbar_plugin_sdk::json::SchemaCheck`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use busbar_plane_batch::settings::{
    parse as parse_settings, PROVIDER_SCHEMA, SCHEMA as SETTINGS_SCHEMA,
};
use busbar_plane_batch::translate::{
    translate_anthropic_results_jsonl, translate_batch_response, translate_gemini_results_jsonl,
    translate_openai_jsonl_to_gemini_jsonl, BatchResponseCtx,
};
use busbar_plane_batch::wire::{
    error_body, Batch, BatchOutputLine, BatchRequestCounts, BatchStatus, BatchUsage,
    DeleteFileResponse, InputTokensDetails, ListBatchesResponse, ListFilesResponse, OpenAIFile,
    OutputTokensDetails,
};
use busbar_plugin_sdk::json::{self, SchemaCheck, Value};

const PINNED_SPEC: &[u8] =
    include_bytes!("../../testing/conformance/spec/openai-batch-files-openapi.json");

fn compile_def(def_name: &str) -> SchemaCheck {
    let root: Value = json::parse(PINNED_SPEC).expect("valid pinned OpenAPI JSON Schema");
    assert_eq!(
        root.get("x-source-commit").and_then(Value::as_str),
        Some("62d7cac5fbb5ed2cc44ebe113812ed4b490a18a4")
    );
    let defs = root.get("$defs").expect("$defs present");
    let wrapper = json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": defs,
        "$ref": format!("#/$defs/{def_name}"),
    });
    let bytes = json::to_vec(&wrapper).expect("encode schema wrapper");
    SchemaCheck::new(&bytes).unwrap_or_else(|e| panic!("compile schema {def_name}: {e}"))
}

#[test]
fn all_emitted_openai_file_and_batch_payloads_conform_to_official_openapi_schema() {
    let file_schema = compile_def("OpenAIFile");
    let list_files_schema = compile_def("ListFilesResponse");
    let delete_file_schema = compile_def("DeleteFileResponse");
    let batch_schema = compile_def("Batch");
    let list_batches_schema = compile_def("ListBatchesResponse");
    let output_line_schema = compile_def("BatchRequestOutput");
    let error_schema = compile_def("ErrorResponse");

    let file = OpenAIFile {
        id: String::from("file-batch-001"),
        object: String::from("file"),
        bytes: Some(256),
        created_at: 1767000000,
        expires_at: Some(1769592000),
        filename: String::from("prompts.jsonl"),
        purpose: String::from("batch"),
        status: String::from("processed"),
        status_details: None,
    };
    file_schema
        .validate(&json::to_vec(&file).expect("json"))
        .expect("OpenAIFile must match official OpenAPI schema");

    let list_files = ListFilesResponse {
        object: String::from("list"),
        data: vec![file],
        first_id: String::from("file-batch-001"),
        last_id: String::from("file-batch-001"),
        has_more: false,
    };
    list_files_schema
        .validate(&json::to_vec(&list_files).expect("json"))
        .expect("ListFilesResponse must match official OpenAPI schema");

    let deleted = DeleteFileResponse {
        id: String::from("file-batch-001"),
        object: String::from("file"),
        deleted: true,
    };
    delete_file_schema
        .validate(&json::to_vec(&deleted).expect("json"))
        .expect("DeleteFileResponse must match official OpenAPI schema");

    let mut metadata = BTreeMap::new();
    metadata.insert(String::from("env"), String::from("staging"));
    let batch = Batch {
        id: String::from("batch_001"),
        object: String::from("batch"),
        endpoint: String::from("/v1/chat/completions"),
        model: Some(String::from("gpt-4o-mini")),
        errors: None,
        input_file_id: String::from("file-batch-001"),
        completion_window: String::from("24h"),
        status: BatchStatus::Completed,
        output_file_id: Some(String::from("file-out-001")),
        error_file_id: None,
        created_at: 1767000010,
        in_progress_at: Some(1767000015),
        expires_at: Some(1767086410),
        finalizing_at: Some(1767000090),
        completed_at: Some(1767000100),
        failed_at: None,
        expired_at: None,
        cancelling_at: None,
        cancelled_at: None,
        request_counts: BatchRequestCounts {
            total: 2,
            completed: 2,
            failed: 0,
        },
        usage: Some(BatchUsage {
            input_tokens: 120,
            input_tokens_details: InputTokensDetails { cached_tokens: 20 },
            output_tokens: 45,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: 0,
            },
            total_tokens: 165,
        }),
        metadata: Some(metadata),
    };
    batch_schema
        .validate(&json::to_vec(&batch).expect("json"))
        .expect("Batch must match official OpenAPI schema");

    let list_batches = ListBatchesResponse {
        object: String::from("list"),
        data: vec![batch],
        first_id: Some(String::from("batch_001")),
        last_id: Some(String::from("batch_001")),
        has_more: false,
    };
    list_batches_schema
        .validate(&json::to_vec(&list_batches).expect("json"))
        .expect("ListBatchesResponse must match official OpenAPI schema");

    // Cross-provider translated Batch objects (Anthropic, Gemini, Bedrock) must also satisfy OpenAI Batch schema.
    for (proto, raw) in [
        (
            "anthropic",
            &br#"{"id":"msgbatch_1","processing_status":"ended","request_counts":{"processing":0,"succeeded":2,"errored":1,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","expires_at":"2026-12-29T00:00:00Z","ended_at":"2026-12-28T01:00:00Z"}"#[..],
        ),
        (
            "gemini",
            &br#"{"name":"batches/gem1","metadata":{"state":"JOB_STATE_RUNNING","createTime":"2026-12-28T00:00:00Z","batchStats":{"requestCount":"5","successfulRequestCount":"2","failedRequestCount":"0"}}}"#[..],
        ),
        (
            "bedrock",
            &br#"{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/x","status":"Completed","modelId":"anthropic.claude-3-5-sonnet-20241022-v2:0","submitTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:30:00Z"}"#[..],
        ),
    ] {
        let tr = translate_batch_response(
            proto,
            &BatchResponseCtx {
                busbar_batch_id: "batch_xprov_1",
                input_file_id: "file-1",
                endpoint: "/v1/chat/completions",
                model: Some("test-model"),
                completion_window: "24h",
                metadata: None,
                now_s: 1767000000,
            },
            raw,
        )
        .unwrap_or_else(|e| panic!("translate {proto}: {e}"));
        batch_schema
            .validate(&json::to_vec(&tr.batch).expect("json"))
            .unwrap_or_else(|e| panic!("translated {proto} Batch failed OpenAPI schema: {e}"));
    }

    // Translated Anthropic results JSONL must satisfy OpenAI BatchRequestOutput schema.
    let anth_results = concat!(
        r#"{"custom_id":"req-ok","result":{"type":"succeeded","message":{"id":"msg_1","model":"claude-sonnet-4-20250514","content":[{"type":"text","text":"Done."}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":4}}}}"#,
        "\n",
        r#"{"custom_id":"req-err","result":{"type":"errored","error":{"type":"error","error":{"type":"invalid_request_error","message":"bad input"}}}}"#,
        "\n"
    );
    let (ok_jsonl, err_jsonl, usage) =
        translate_anthropic_results_jsonl(anth_results.as_bytes(), "claude-sonnet-4-20250514")
            .expect("translate results");
    assert_eq!(usage.input_tokens, 10);
    assert_eq!(usage.output_tokens, 4);
    let ok_lines: Vec<&str> = std::str::from_utf8(&ok_jsonl)
        .expect("utf8")
        .lines()
        .collect();
    let err_lines: Vec<&str> = std::str::from_utf8(&err_jsonl)
        .expect("utf8")
        .lines()
        .collect();
    assert_eq!(ok_lines.len(), 1);
    assert_eq!(err_lines.len(), 1);
    let ok_parsed: BatchOutputLine =
        json::parse_str(ok_lines[0]).expect("parse BatchOutputLine ok");
    assert_eq!(ok_parsed.custom_id, "req-ok");
    assert!(ok_parsed.response.is_some());
    assert!(ok_parsed.error.is_none());
    let err_parsed: BatchOutputLine =
        json::parse_str(err_lines[0]).expect("parse BatchOutputLine err");
    assert_eq!(err_parsed.custom_id, "req-err");
    assert!(err_parsed.response.is_none());
    assert!(err_parsed.error.is_some());
    for line in ok_lines.into_iter().chain(err_lines) {
        output_line_schema
            .validate(line.as_bytes())
            .unwrap_or_else(|e| panic!("translated output line failed BatchRequestOutput: {e}"));
    }

    // Error envelope must satisfy official OpenAI ErrorResponse schema.
    let err_bytes = error_body(
        "No batch found with that ID",
        "invalid_request_error",
        Some("batch_id"),
        Some("batch_not_found"),
    );
    error_schema
        .validate(&err_bytes)
        .expect("ErrorResponse must match official OpenAPI schema");

    // Negative controls: malformed payloads MUST be rejected.
    assert!(batch_schema
        .validate(br#"{"id":"b1","object":"batch","endpoint":"/v1/chat/completions","input_file_id":"f1","completion_window":"24h","status":"bogus","created_at":1,"request_counts":{"total":1,"completed":0,"failed":0}}"#)
        .is_err());
    assert!(file_schema
        .validate(br#"{"id":"f1","object":"not_a_file","bytes":1,"created_at":1,"filename":"a.jsonl","purpose":"batch","status":"processed"}"#)
        .is_err());
    assert!(error_schema
        .validate(br#"{"error":{"message":"missing type and code"}}"#)
        .is_err());

    // Round 1 regressions: Anthropic cache_read included in total input_tokens,
    // Gemini BATCH_STATE_SUCCEEDED + usageMetadata, Bedrock record counts, and
    // Anthropic partially-cancelled batches all validate against OpenAI Batch schema.
    let cached_anth = concat!(
        r#"{"custom_id":"req-c","result":{"type":"succeeded","message":{"id":"msg_c","model":"claude-sonnet-4-20250514","content":[{"type":"text","text":"Cached."}],"stop_reason":"end_turn","usage":{"input_tokens":10,"cache_read_input_tokens":40,"output_tokens":5}}}}"#,
        "\n"
    );
    let (ok_c, _, usage_c) =
        translate_anthropic_results_jsonl(cached_anth.as_bytes(), "claude-sonnet-4-20250514")
            .expect("translate cached results");
    assert_eq!(usage_c.input_tokens, 50);
    assert_eq!(usage_c.input_tokens_details.cached_tokens, 40);
    assert_eq!(usage_c.total_tokens, 55);
    let ok_c_lines: Vec<&str> = std::str::from_utf8(&ok_c).expect("utf8").lines().collect();
    assert_eq!(ok_c_lines.len(), 1);
    for line in ok_c_lines {
        output_line_schema
            .validate(line.as_bytes())
            .expect("cached Anthropic output line must match BatchRequestOutput");
    }

    for (proto, raw) in [
        (
            "anthropic",
            &br#"{"id":"msgbatch_pc","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":2,"expired":0},"created_at":"2026-12-28T00:00:00Z","cancel_initiated_at":"2026-12-28T00:10:00Z","ended_at":"2026-12-28T00:20:00Z"}"#[..],
        ),
        (
            "gemini",
            &br#"{"name":"batches/gem2","metadata":{"state":"BATCH_STATE_SUCCEEDED","createTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:00:00Z","batchStats":{"requestCount":"2","successfulRequestCount":"2","failedRequestCount":"0"}},"response":{"responsesFile":"files/gem_out_2"},"usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":10,"cachedContentTokenCount":5,"totalTokenCount":30}}"#[..],
        ),
        (
            "bedrock",
            &br#"{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/y","status":"PartiallyCompleted","modelId":"anthropic.claude-3-5-sonnet-20241022-v2:0","totalRecordCount":4,"successRecordCount":3,"errorRecordCount":1,"submitTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:30:00Z"}"#[..],
        ),
    ] {
        let tr = translate_batch_response(
            proto,
            &BatchResponseCtx {
                busbar_batch_id: "batch_xprov_r1",
                input_file_id: "file-1",
                endpoint: "/v1/chat/completions",
                model: Some("test-model"),
                completion_window: "24h",
                metadata: None,
                now_s: 1767000000,
            },
            raw,
        )
        .unwrap_or_else(|e| panic!("translate {proto}: {e}"));
        batch_schema
            .validate(&json::to_vec(&tr.batch).expect("json"))
            .unwrap_or_else(|e| panic!("translated {proto} Batch failed OpenAPI schema: {e}"));
    }
}

#[test]
fn r2_anthropic_results_created_tool_use_and_cache_write_contract() {
    let output_line_schema = compile_def("BatchRequestOutput");
    let anth_results = concat!(
        r#"{"custom_id":"req-tu","result":{"type":"succeeded","message":{"id":"msg_tu","model":"claude-sonnet-4-20250514","content":[{"type":"tool_use","id":"tu_1","name":"get_weather","input":{"city":"Boston"}}],"stop_reason":"tool_use","usage":{"input_tokens":10,"cache_read_input_tokens":20,"cache_creation_input_tokens":30,"output_tokens":15}}}}"#,
        "\n"
    );
    let (ok_jsonl, _, usage) =
        translate_anthropic_results_jsonl(anth_results.as_bytes(), "claude-sonnet-4-20250514")
            .expect("translate tool_use results");
    assert_eq!(usage.input_tokens, 60);
    assert_eq!(usage.input_tokens_details.cached_tokens, 20);
    assert_eq!(usage.output_tokens, 15);
    assert_eq!(usage.total_tokens, 75);

    let line_str = std::str::from_utf8(&ok_jsonl)
        .expect("utf8")
        .lines()
        .next()
        .expect("non-empty output line");
    output_line_schema
        .validate(line_str.as_bytes())
        .expect("tool_use output line must satisfy BatchRequestOutput schema");

    let parsed: Value = json::parse_str(line_str).expect("parse output line");
    let body = parsed
        .get("response")
        .and_then(|r| r.get("body"))
        .expect("response.body");
    assert!(
        body.get("created").is_some_and(Value::is_u64),
        "chat.completion body must include integer `created`"
    );
    let msg = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .expect("choice.message");
    assert!(
        msg.get("content").is_some_and(Value::is_null),
        "tool_use-only assistant message must emit content: null"
    );
    let tool_calls = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .expect("tool_calls array");
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(
        tool_calls[0].get("id").and_then(Value::as_str),
        Some("tu_1")
    );
    assert_eq!(
        tool_calls[0]
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str),
        Some("get_weather")
    );
}

#[test]
fn r2_gemini_jsonl_input_and_results_contract() {
    let output_line_schema = compile_def("BatchRequestOutput");
    let oai_jsonl = concat!(
        r#"{"custom_id":"g1","method":"POST","url":"/v1/chat/completions","body":{"model":"gemini-2.5-pro","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]}}"#,
        "\n"
    );
    let gem_in = translate_openai_jsonl_to_gemini_jsonl(oai_jsonl.as_bytes())
        .expect("translate openai jsonl to gemini");
    let gem_in_lines: Vec<&str> = std::str::from_utf8(&gem_in)
        .expect("utf8")
        .lines()
        .collect();
    assert_eq!(gem_in_lines.len(), 1);
    let gem_req: Value = json::parse_str(gem_in_lines[0]).expect("parse gemini req line");
    assert_eq!(gem_req.get("key").and_then(Value::as_str), Some("g1"));
    assert!(gem_req
        .get("request")
        .and_then(|r| r.get("system_instruction"))
        .is_some());

    let gem_results = concat!(
        r#"{"key":"g-ok","response":{"responseId":"r1","modelVersion":"gemini-2.5-pro","candidates":[{"content":{"parts":[{"text":"World"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":8,"candidatesTokenCount":4,"thoughtsTokenCount":2,"cachedContentTokenCount":3}}}"#,
        "\n",
        r#"{"key":"g-err","status":{"code":3,"message":"invalid argument"}}"#,
        "\n"
    );
    let (ok_jsonl, err_jsonl, usage) =
        translate_gemini_results_jsonl(gem_results.as_bytes(), "gemini-2.5-pro")
            .expect("translate gemini results");
    assert_eq!(usage.input_tokens, 8);
    assert_eq!(usage.input_tokens_details.cached_tokens, 3);
    assert_eq!(usage.output_tokens, 6);
    assert_eq!(usage.output_tokens_details.reasoning_tokens, 2);
    assert_eq!(usage.total_tokens, 14);

    let ok_lines: Vec<&str> = std::str::from_utf8(&ok_jsonl)
        .expect("utf8")
        .lines()
        .collect();
    let err_lines: Vec<&str> = std::str::from_utf8(&err_jsonl)
        .expect("utf8")
        .lines()
        .collect();
    assert_eq!(ok_lines.len(), 1);
    assert_eq!(err_lines.len(), 1);
    let ok_parsed: BatchOutputLine =
        json::parse_str(ok_lines[0]).expect("parse BatchOutputLine ok");
    assert_eq!(ok_parsed.custom_id, "g-ok");
    assert!(ok_parsed.response.is_some());
    assert!(ok_parsed.error.is_none());
    let err_parsed: BatchOutputLine =
        json::parse_str(err_lines[0]).expect("parse BatchOutputLine err");
    assert_eq!(err_parsed.custom_id, "g-err");
    assert!(err_parsed.response.is_none());
    assert!(err_parsed.error.is_some());
    for line in ok_lines.into_iter().chain(err_lines) {
        output_line_schema
            .validate(line.as_bytes())
            .expect("translated Gemini line must match BatchRequestOutput schema");
    }
}

#[test]
fn r3_red_create_batch_request_validates_output_expires_after() {
    let create_schema = compile_def("CreateBatchRequest");
    create_schema
        .validate(
            br#"{"input_file_id":"file-1","endpoint":"/v1/chat/completions","completion_window":"24h","output_expires_after":{"anchor":"created_at","seconds":3600}}"#,
        )
        .expect("valid output_expires_after must satisfy CreateBatchRequest schema");
    assert!(
        create_schema
            .validate(
                br#"{"input_file_id":"file-1","endpoint":"/v1/chat/completions","completion_window":"24h","output_expires_after":{"anchor":"bad","seconds":0}}"#,
            )
            .is_err(),
        "invalid output_expires_after must fail CreateBatchRequest schema"
    );
}

#[test]
fn r3_cov_provider_schema_constraints_and_anthropic_terminal_error_lines() {
    let provider_schema =
        SchemaCheck::new(PROVIDER_SCHEMA.as_bytes()).expect("compile PROVIDER_SCHEMA");
    provider_schema
        .validate(
            br#"{"anthropic_version":"2023-06-01","gemini_api_version":"v1beta","s3_input_prefix":"s3://bkt/in","s3_output_prefix":"s3://bkt/out","bedrock_role_arn":"arn:aws:iam::123456789012:role/BatchRole","batch_discount_percent":50}"#,
        )
        .expect("valid provider options must satisfy PROVIDER_SCHEMA");
    assert!(provider_schema
        .validate(br#"{"anthropic_version":"2023\n06"}"#)
        .is_err());
    assert!(provider_schema
        .validate(br#"{"gemini_api_version":"v1beta/../admin"}"#)
        .is_err());
    assert!(provider_schema
        .validate(br#"{"gemini_api_version":"."}"#)
        .is_err());
    assert!(provider_schema
        .validate(br#"{"s3_output_prefix":"http://not-s3/out"}"#)
        .is_err());

    let output_line_schema = compile_def("BatchRequestOutput");
    let anth_err_lines = concat!(
        r#"{"custom_id":"c1","result":{"type":"canceled"}}"#,
        "\n",
        r#"{"custom_id":"e1","result":{"type":"expired"}}"#,
        "\n"
    );
    let (ok_jsonl, err_jsonl, _) =
        translate_anthropic_results_jsonl(anth_err_lines.as_bytes(), "claude-sonnet-4-20250514")
            .expect("translate canceled/expired lines");
    assert!(ok_jsonl.is_empty());
    let lines: Vec<&str> = std::str::from_utf8(&err_jsonl)
        .expect("utf8")
        .lines()
        .collect();
    assert_eq!(lines.len(), 2);
    for line in lines {
        output_line_schema
            .validate(line.as_bytes())
            .expect("canceled/expired Anthropic line must match BatchRequestOutput schema");
    }
}

#[test]
fn r4_red_provider_schema_rejects_empty_s3_bucket_and_bad_gemini_version() {
    let provider_schema =
        SchemaCheck::new(PROVIDER_SCHEMA.as_bytes()).expect("compile PROVIDER_SCHEMA");
    for bad in [
        &br#"{"s3_input_prefix":"s3://"}"#[..],
        &br#"{"s3_output_prefix":"s3:///"}"#[..],
        &br#"{"s3_output_prefix":"s3:///prefix"}"#[..],
        &br#"{"gemini_api_version":"v1..beta"}"#[..],
        &br#"{"gemini_api_version":"-v1"}"#[..],
        &br#"{"gemini_api_version":"v1."}"#[..],
        &br#"{"gemini_api_version":"v1@beta"}"#[..],
    ] {
        assert!(
            provider_schema.validate(bad).is_err(),
            "PROVIDER_SCHEMA must reject {}",
            String::from_utf8_lossy(bad)
        );
    }
    provider_schema
        .validate(br#"{"gemini_api_version":"v1_beta.2-rc1","s3_input_prefix":"s3://bucket/in"}"#)
        .expect("valid gemini_api_version and s3_input_prefix must pass PROVIDER_SCHEMA");
}

#[test]
fn r4_cov_f60_batch_errors_schema_for_gemini_and_bedrock() {
    let batch_schema = compile_def("Batch");
    for (proto, raw) in [
        (
            "gemini",
            &br#"{"name":"batches/gem_err","metadata":{"state":"BATCH_STATE_FAILED","createTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:00:00Z"},"error":{"code":13,"message":"internal failure"}}"#[..],
        ),
        (
            "bedrock",
            &br#"{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/fail1","status":"Failed","modelId":"anthropic.claude-3-5-sonnet-20241022-v2:0","message":"input prefix missing","submitTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:00:00Z"}"#[..],
        ),
    ] {
        let tr = translate_batch_response(
            proto,
            &BatchResponseCtx {
                busbar_batch_id: "batch_err_schema",
                input_file_id: "file-1",
                endpoint: "/v1/chat/completions",
                model: Some("test-model"),
                completion_window: "24h",
                metadata: None,
                now_s: 1767000000,
            },
            raw,
        )
        .unwrap_or_else(|e| panic!("translate {proto}: {e}"));
        assert!(tr.batch.errors.is_some(), "{proto} must populate Batch.errors");
        batch_schema
            .validate(&json::to_vec(&tr.batch).expect("json"))
            .unwrap_or_else(|e| panic!("{proto} error-bearing Batch failed schema: {e}"));
    }
}

#[test]
fn r4_cov_f61_settings_schema_and_parse_bounds_agree() {
    let schema = SchemaCheck::new(SETTINGS_SCHEMA.as_bytes()).expect("compile settings SCHEMA");
    for valid in [
        &br#"{}"#[..],
        &br#"{"models":{"gpt":{"x":1}},"pools":{"p":{"y":2}},"limits":{"max_file_bytes":1024,"max_requests_per_batch":1,"max_estimated_tokens_per_batch":0,"max_inline_stage_chunks":1,"default_completion_window":"24h","default_file_ttl_secs":60,"pii_screening_mode":"redact","allowed_endpoints":["/v1/chat/completions"]}}"#[..],
        &br#"{"limits":{"max_file_bytes":209715200,"max_requests_per_batch":50000,"max_inline_stage_chunks":64,"default_file_ttl_secs":2592000}}"#[..],
    ] {
        assert!(
            schema.validate(valid).is_ok(),
            "settings schema must accept {}",
            String::from_utf8_lossy(valid)
        );
        assert!(
            parse_settings(valid).is_ok(),
            "settings::parse must accept {}",
            String::from_utf8_lossy(valid)
        );
    }
    for invalid in [
        &br#"[] "#[..],
        &br#"{"unknown":1}"#[..],
        &br#"{"limits":{"max_file_bytes":1023}}"#[..],
        &br#"{"limits":{"max_file_bytes":209715201}}"#[..],
        &br#"{"limits":{"max_requests_per_batch":0}}"#[..],
        &br#"{"limits":{"max_requests_per_batch":50001}}"#[..],
        &br#"{"limits":{"max_inline_stage_chunks":0}}"#[..],
        &br#"{"limits":{"max_inline_stage_chunks":65}}"#[..],
        &br#"{"limits":{"default_file_ttl_secs":59}}"#[..],
        &br#"{"limits":{"default_file_ttl_secs":2592001}}"#[..],
        &br#"{"limits":{"default_completion_window":"1h"}}"#[..],
        &br#"{"limits":{"allowed_endpoints":[]}}"#[..],
        &br#"{"limits":{"allowed_endpoints":["/chat/completions"]}}"#[..],
        &br#"{"limits":{"unknown_limit":1}}"#[..],
    ] {
        assert!(
            schema.validate(invalid).is_err(),
            "settings schema must reject {}",
            String::from_utf8_lossy(invalid)
        );
        assert!(
            parse_settings(invalid).is_err(),
            "settings::parse must reject {}",
            String::from_utf8_lossy(invalid)
        );
    }
}
