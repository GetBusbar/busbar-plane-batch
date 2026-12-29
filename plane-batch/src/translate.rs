// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Busbar Inc and contributors

//! Cross-provider batch translation between the OpenAI Batch API caller contract and:
//! - `openai` (native `/v1/files` + `/v1/batches`)
//! - `anthropic` (Anthropic Message Batches `/v1/messages/batches`)
//! - `gemini` (Google Gemini Batch API `/v1beta/models/{model}:batchGenerateContent` + `/v1beta/{name}`)
//! - `bedrock` (AWS Bedrock Batch Inference `/model-invocation-job`)

use std::collections::BTreeMap;

use busbar_plugin_sdk::json::{self, Value};
use serde::{Deserialize, Serialize};

use crate::settings::ProviderOptions;
use crate::wire::{
    extract_message_text, parse_rfc3339_to_unix, Batch, BatchError, BatchErrors, BatchInputLine,
    BatchOutputError, BatchOutputLine, BatchOutputResponse, BatchRequestCounts, BatchStatus,
    BatchUsage,
};

/// Supported upstream provider protocol words declared via `D_PROVIDER_PROTOCOL`.
pub const PROTOCOLS: &[&str] = &["openai", "anthropic", "gemini", "bedrock"];

/// Prepared upstream HTTP request produced by a provider translator.
#[derive(Clone, Debug)]
pub struct TranslatedRequest {
    /// HTTP verb (`POST`, `GET`, `DELETE`).
    pub method: &'static str,
    /// Relative path (joined against `Target::base_path()`).
    pub path: String,
    /// Additional protocol-specific headers (never credential headers).
    pub headers: Vec<(&'static str, String)>,
    /// Encoded request body bytes.
    pub body: Vec<u8>,
}

/// Normalized batch response parsed from any supported provider.
#[derive(Clone, Debug)]
pub struct TranslatedBatch {
    /// Upstream provider's native batch/job identifier.
    pub upstream_id: String,
    /// OpenAI-compatible `Batch` wire object.
    pub batch: Batch,
    /// Optional provider-specific results download path (e.g. Anthropic `results_url` path).
    pub results_path: Option<String>,
}

/// Normalize a joined upstream path cleanly without double slashes.
#[must_use]
pub fn join_path(base_path: &str, suffix: &str) -> String {
    let base = base_path.trim_end_matches('/');
    if base.is_empty() {
        return suffix.to_owned();
    }
    if suffix.starts_with('/') {
        format!("{base}{suffix}")
    } else {
        format!("{base}/{suffix}")
    }
}

/// Inputs for translating an OpenAI batch creation request to a target provider wire format.
pub struct CreateBatchInput<'a> {
    /// Target provider protocol word (`openai`, `anthropic`, `gemini`, `bedrock`).
    pub protocol: &'a str,
    /// Resolved target model name.
    pub model: &'a str,
    /// OpenAI batch endpoint path (e.g. `/v1/chat/completions`).
    pub endpoint: &'a str,
    /// Busbar caller-visible input file ID.
    pub input_file_id: &'a str,
    /// Upstream provider's native file ID.
    pub upstream_file_id: &'a str,
    /// Requested completion window (e.g. `24h`).
    pub completion_window: &'a str,
    /// Optional caller metadata map.
    pub metadata: Option<&'a BTreeMap<String, String>>,
    /// Parsed JSONL batch items.
    pub items: &'a [BatchInputLine],
    /// Provider-level batch options.
    pub opts: &'a ProviderOptions,
    /// Current Unix timestamp in seconds.
    pub now_s: u64,
}

/// Translate an OpenAI batch creation request + JSONL items into the target provider's wire format.
pub fn translate_create_batch(input: &CreateBatchInput<'_>) -> Result<TranslatedRequest, String> {
    match input.protocol {
        "openai" => {
            #[derive(Serialize)]
            struct OpenAICreate<'a> {
                input_file_id: &'a str,
                endpoint: &'a str,
                completion_window: &'a str,
                #[serde(skip_serializing_if = "Option::is_none")]
                metadata: Option<&'a BTreeMap<String, String>>,
            }
            let body = json::to_vec(&OpenAICreate {
                input_file_id: input.upstream_file_id,
                endpoint: input.endpoint,
                completion_window: input.completion_window,
                metadata: input.metadata,
            })
            .map_err(|_| String::from("failed to encode OpenAI batch create request"))?;
            Ok(TranslatedRequest {
                method: "POST",
                path: String::from("/v1/batches"),
                headers: vec![("content-type", String::from("application/json"))],
                body,
            })
        }
        "anthropic" => translate_anthropic_create(input.model, input.items, input.opts),
        "gemini" => {
            translate_gemini_create(input.model, input.input_file_id, input.items, input.opts)
        }
        "bedrock" => {
            translate_bedrock_create(input.model, input.input_file_id, input.opts, input.now_s)
        }
        other => Err(format!("unsupported batch provider protocol `{other}`")),
    }
}

/// Translate a batch status retrieve request for the given provider protocol.
pub fn translate_get_batch(
    protocol: &str,
    upstream_id: &str,
    opts: &ProviderOptions,
) -> Result<TranslatedRequest, String> {
    match protocol {
        "openai" => Ok(TranslatedRequest {
            method: "GET",
            path: format!("/v1/batches/{upstream_id}"),
            headers: Vec::new(),
            body: Vec::new(),
        }),
        "anthropic" => Ok(TranslatedRequest {
            method: "GET",
            path: format!("/v1/messages/batches/{upstream_id}"),
            headers: vec![("anthropic-version", opts.anthropic_version().to_owned())],
            body: Vec::new(),
        }),
        "gemini" => {
            let ver = opts.gemini_api_version();
            let path = if upstream_id.starts_with("batches/") {
                format!("/{ver}/{upstream_id}")
            } else {
                format!("/{ver}/batches/{upstream_id}")
            };
            Ok(TranslatedRequest {
                method: "GET",
                path,
                headers: Vec::new(),
                body: Vec::new(),
            })
        }
        "bedrock" => Ok(TranslatedRequest {
            method: "GET",
            path: format!("/model-invocation-job/{upstream_id}"),
            headers: Vec::new(),
            body: Vec::new(),
        }),
        other => Err(format!("unsupported batch provider protocol `{other}`")),
    }
}

/// Translate a batch cancel request for the given provider protocol.
pub fn translate_cancel_batch(
    protocol: &str,
    upstream_id: &str,
    opts: &ProviderOptions,
) -> Result<TranslatedRequest, String> {
    match protocol {
        "openai" => Ok(TranslatedRequest {
            method: "POST",
            path: format!("/v1/batches/{upstream_id}/cancel"),
            headers: Vec::new(),
            body: Vec::new(),
        }),
        "anthropic" => Ok(TranslatedRequest {
            method: "POST",
            path: format!("/v1/messages/batches/{upstream_id}/cancel"),
            headers: vec![("anthropic-version", opts.anthropic_version().to_owned())],
            body: Vec::new(),
        }),
        "gemini" => {
            let ver = opts.gemini_api_version();
            let path = if upstream_id.starts_with("batches/") {
                format!("/{ver}/{upstream_id}:cancel")
            } else {
                format!("/{ver}/batches/{upstream_id}:cancel")
            };
            Ok(TranslatedRequest {
                method: "POST",
                path,
                headers: vec![("content-type", String::from("application/json"))],
                body: b"{}".to_vec(),
            })
        }
        "bedrock" => Ok(TranslatedRequest {
            method: "POST",
            path: format!("/model-invocation-job/{upstream_id}/stop"),
            headers: Vec::new(),
            body: Vec::new(),
        }),
        other => Err(format!("unsupported batch provider protocol `{other}`")),
    }
}

/// Context for normalizing a provider batch response into a canonical OpenAI `Batch` object.
pub struct BatchResponseCtx<'a> {
    /// Busbar caller-visible batch identifier.
    pub busbar_batch_id: &'a str,
    /// Busbar caller-visible input file identifier.
    pub input_file_id: &'a str,
    /// OpenAI batch endpoint path.
    pub endpoint: &'a str,
    /// Optional resolved model name.
    pub model: Option<&'a str>,
    /// Batch completion window (e.g. `24h`).
    pub completion_window: &'a str,
    /// Optional caller metadata map.
    pub metadata: Option<&'a BTreeMap<String, String>>,
    /// Current Unix timestamp in seconds.
    pub now_s: u64,
}

/// Translate a provider's batch JSON response back into a canonical OpenAI `Batch` object.
pub fn translate_batch_response(
    protocol: &str,
    ctx: &BatchResponseCtx<'_>,
    raw_body: &[u8],
) -> Result<TranslatedBatch, String> {
    match protocol {
        "openai" => {
            let mut batch: Batch = json::parse(raw_body)
                .map_err(|e| format!("failed to parse OpenAI Batch response: {e}"))?;
            let upstream_id = batch.id.clone();
            ctx.input_file_id.clone_into(&mut batch.input_file_id);
            if batch.model.is_none() {
                batch.model = ctx.model.map(str::to_owned);
            }
            if batch.metadata.is_none() {
                batch.metadata = ctx.metadata.cloned();
            }
            Ok(TranslatedBatch {
                upstream_id,
                batch,
                results_path: None,
            })
        }
        "anthropic" => translate_anthropic_response(ctx, raw_body),
        "gemini" => translate_gemini_response(ctx, raw_body),
        "bedrock" => translate_bedrock_response(ctx, raw_body),
        other => Err(format!("unsupported batch provider protocol `{other}`")),
    }
}

/// Translate Anthropic Message Batches `results_url` JSONL into OpenAI `BatchRequestOutput` JSONL.
/// Returns `(output_jsonl_bytes, error_jsonl_bytes, aggregated_usage)`.
pub fn translate_anthropic_results_jsonl(
    raw_jsonl: &[u8],
    default_model: &str,
) -> Result<(Vec<u8>, Vec<u8>, BatchUsage), String> {
    let text = std::str::from_utf8(raw_jsonl)
        .map_err(|_| String::from("Anthropic results JSONL is not valid UTF-8"))?;
    let mut ok_out = Vec::new();
    let mut err_out = Vec::new();
    let mut total_usage = BatchUsage::default();

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = json::parse_str(trimmed)
            .map_err(|e| format!("invalid Anthropic result JSONL on line {}: {e}", idx + 1))?;
        let custom_id = val
            .get("custom_id")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let result = val.get("result");
        let rtype = result
            .and_then(|r| r.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("errored");

        if rtype == "succeeded" {
            let msg = result.and_then(|r| r.get("message"));
            let msg_id = msg
                .and_then(|m| m.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or("msg_batch")
                .to_owned();
            let model_name = msg
                .and_then(|m| m.get("model"))
                .and_then(|v| v.as_str())
                .unwrap_or(default_model);
            let content_text = extract_message_text(msg.and_then(|m| m.get("content")));
            let stop_reason = msg
                .and_then(|m| m.get("stop_reason"))
                .and_then(|v| v.as_str())
                .unwrap_or("end_turn");
            let finish_reason = match stop_reason {
                "max_tokens" => "length",
                "tool_use" => "tool_calls",
                _ => "stop",
            };
            let in_tok = msg
                .and_then(|m| m.get("usage"))
                .and_then(|u| u.get("input_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let out_tok = msg
                .and_then(|m| m.get("usage"))
                .and_then(|u| u.get("output_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let cache_read = msg
                .and_then(|m| m.get("usage"))
                .and_then(|u| u.get("cache_read_input_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);

            total_usage.input_tokens = total_usage.input_tokens.saturating_add(in_tok);
            total_usage.output_tokens = total_usage.output_tokens.saturating_add(out_tok);
            total_usage.input_tokens_details.cached_tokens = total_usage
                .input_tokens_details
                .cached_tokens
                .saturating_add(cache_read);
            total_usage.total_tokens = total_usage
                .input_tokens
                .saturating_add(total_usage.output_tokens);

            let chat_body = json::json!({
                "id": format!("chatcmpl-{msg_id}"),
                "object": "chat.completion",
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content_text,
                    },
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "total_tokens": in_tok.saturating_add(out_tok),
                },
            });

            let out_line = BatchOutputLine {
                id: format!("batch_req_{idx}"),
                custom_id,
                response: Some(BatchOutputResponse {
                    status_code: 200,
                    request_id: msg_id,
                    body: chat_body,
                }),
                error: None,
            };
            let encoded = json::to_vec(&out_line)
                .map_err(|_| String::from("failed to encode translated OpenAI output line"))?;
            ok_out.extend_from_slice(&encoded);
            ok_out.push(b'\n');
        } else {
            let err_msg = result
                .and_then(|r| r.get("error"))
                .and_then(|e| e.get("error").or(Some(e)))
                .and_then(|e| e.get("message"))
                .and_then(|v| v.as_str())
                .unwrap_or(rtype)
                .to_owned();
            let err_code = result
                .and_then(|r| r.get("error"))
                .and_then(|e| e.get("error").or(Some(e)))
                .and_then(|e| e.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or(rtype)
                .to_owned();
            let err_line = BatchOutputLine {
                id: format!("batch_req_{idx}"),
                custom_id,
                response: None,
                error: Some(BatchOutputError {
                    code: err_code,
                    message: err_msg,
                }),
            };
            let encoded = json::to_vec(&err_line)
                .map_err(|_| String::from("failed to encode translated OpenAI error line"))?;
            err_out.extend_from_slice(&encoded);
            err_out.push(b'\n');
        }
    }

    Ok((ok_out, err_out, total_usage))
}

fn translate_anthropic_create(
    default_model: &str,
    items: &[BatchInputLine],
    opts: &ProviderOptions,
) -> Result<TranslatedRequest, String> {
    #[derive(Serialize)]
    struct AnthMsg {
        role: String,
        content: String,
    }
    #[derive(Serialize)]
    struct AnthParams {
        model: String,
        max_tokens: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        system: Option<String>,
        messages: Vec<AnthMsg>,
        #[serde(skip_serializing_if = "Option::is_none")]
        temperature: Option<f64>,
    }
    #[derive(Serialize)]
    struct AnthItem {
        custom_id: String,
        params: AnthParams,
    }
    #[derive(Serialize)]
    struct AnthReq {
        requests: Vec<AnthItem>,
    }

    let mut requests = Vec::with_capacity(items.len());
    for item in items {
        let model = item
            .body
            .get("model")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(default_model)
            .to_owned();
        let max_tokens = item
            .body
            .get("max_completion_tokens")
            .or_else(|| item.body.get("max_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(1024);
        let temperature = item.body.get("temperature").and_then(|v| v.as_f64());

        let mut system_parts = Vec::new();
        let mut messages = Vec::new();
        if let Some(arr) = item.body.get("messages").and_then(|v| v.as_array()) {
            for m in arr {
                let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                let content = extract_message_text(m.get("content"));
                if role == "system" || role == "developer" {
                    if !content.is_empty() {
                        system_parts.push(content);
                    }
                } else {
                    let mapped_role = if role == "assistant" {
                        "assistant"
                    } else {
                        "user"
                    };
                    messages.push(AnthMsg {
                        role: mapped_role.to_owned(),
                        content,
                    });
                }
            }
        }
        if messages.is_empty() {
            let fallback =
                extract_message_text(item.body.get("input").or_else(|| item.body.get("prompt")));
            messages.push(AnthMsg {
                role: String::from("user"),
                content: fallback,
            });
        }
        let system = (!system_parts.is_empty()).then(|| system_parts.join("\n\n"));

        requests.push(AnthItem {
            custom_id: item.custom_id.clone(),
            params: AnthParams {
                model,
                max_tokens,
                system,
                messages,
                temperature,
            },
        });
    }

    let body = json::to_vec(&AnthReq { requests })
        .map_err(|_| String::from("failed to encode Anthropic Message Batches payload"))?;
    Ok(TranslatedRequest {
        method: "POST",
        path: String::from("/v1/messages/batches"),
        headers: vec![
            ("content-type", String::from("application/json")),
            ("anthropic-version", opts.anthropic_version().to_owned()),
        ],
        body,
    })
}

#[derive(Deserialize)]
struct AnthropicBatchCounts {
    #[serde(default)]
    processing: u64,
    #[serde(default)]
    succeeded: u64,
    #[serde(default)]
    errored: u64,
    #[serde(default)]
    canceled: u64,
    #[serde(default)]
    expired: u64,
}

#[derive(Deserialize)]
struct AnthropicMessageBatch {
    id: String,
    processing_status: String,
    request_counts: AnthropicBatchCounts,
    #[serde(default)]
    created_at: Option<String>,
    #[serde(default)]
    expires_at: Option<String>,
    #[serde(default)]
    ended_at: Option<String>,
    #[serde(default)]
    cancel_initiated_at: Option<String>,
    #[serde(default)]
    results_url: Option<String>,
}

fn translate_anthropic_response(
    ctx: &BatchResponseCtx<'_>,
    raw_body: &[u8],
) -> Result<TranslatedBatch, String> {
    let anth: AnthropicMessageBatch = json::parse(raw_body)
        .map_err(|e| format!("failed to parse Anthropic MessageBatch response: {e}"))?;

    let c = &anth.request_counts;
    let total = c.processing + c.succeeded + c.errored + c.canceled + c.expired;
    let failed = c.errored + c.canceled + c.expired;

    let status = match anth.processing_status.as_str() {
        "in_progress" => BatchStatus::InProgress,
        "canceling" => BatchStatus::Cancelling,
        "ended" => {
            if c.canceled > 0 && c.succeeded == 0 {
                BatchStatus::Cancelled
            } else if c.expired > 0 && c.succeeded == 0 {
                BatchStatus::Expired
            } else if c.errored > 0 && c.succeeded == 0 {
                BatchStatus::Failed
            } else {
                BatchStatus::Completed
            }
        }
        _ => BatchStatus::InProgress,
    };

    let created_at = anth
        .created_at
        .as_deref()
        .and_then(parse_rfc3339_to_unix)
        .unwrap_or(ctx.now_s);
    let expires_at = anth
        .expires_at
        .as_deref()
        .and_then(parse_rfc3339_to_unix)
        .or(Some(created_at.saturating_add(86_400)));
    let ended_at = anth.ended_at.as_deref().and_then(parse_rfc3339_to_unix);
    let cancelling_at = anth
        .cancel_initiated_at
        .as_deref()
        .and_then(parse_rfc3339_to_unix);

    let results_path = anth
        .results_url
        .as_deref()
        .map(extract_path_and_query)
        .or_else(|| {
            (status == BatchStatus::Completed)
                .then(|| format!("/v1/messages/batches/{}/results", anth.id))
        });

    let output_file_id = (status == BatchStatus::Completed && c.succeeded > 0)
        .then(|| format!("file-out-{}", ctx.busbar_batch_id));
    let error_file_id =
        (status.is_terminal() && failed > 0).then(|| format!("file-err-{}", ctx.busbar_batch_id));

    let batch = Batch {
        id: ctx.busbar_batch_id.to_owned(),
        object: String::from("batch"),
        endpoint: ctx.endpoint.to_owned(),
        model: ctx.model.map(str::to_owned),
        errors: None,
        input_file_id: ctx.input_file_id.to_owned(),
        completion_window: ctx.completion_window.to_owned(),
        status,
        output_file_id,
        error_file_id,
        created_at,
        in_progress_at: Some(created_at),
        expires_at,
        finalizing_at: None,
        completed_at: (status == BatchStatus::Completed).then_some(ended_at.unwrap_or(ctx.now_s)),
        failed_at: (status == BatchStatus::Failed).then_some(ended_at.unwrap_or(ctx.now_s)),
        expired_at: (status == BatchStatus::Expired).then_some(ended_at.unwrap_or(ctx.now_s)),
        cancelling_at,
        cancelled_at: (status == BatchStatus::Cancelled).then_some(ended_at.unwrap_or(ctx.now_s)),
        request_counts: BatchRequestCounts {
            total,
            completed: c.succeeded,
            failed,
        },
        usage: None,
        metadata: ctx.metadata.cloned(),
    };

    Ok(TranslatedBatch {
        upstream_id: anth.id,
        batch,
        results_path,
    })
}

fn translate_gemini_create(
    default_model: &str,
    input_file_id: &str,
    items: &[BatchInputLine],
    opts: &ProviderOptions,
) -> Result<TranslatedRequest, String> {
    #[derive(Serialize)]
    struct GemPart {
        text: String,
    }
    #[derive(Serialize)]
    struct GemContent {
        role: String,
        parts: Vec<GemPart>,
    }
    #[derive(Serialize)]
    struct GemGenReq {
        contents: Vec<GemContent>,
    }
    #[derive(Serialize)]
    struct GemMeta {
        key: String,
    }
    #[derive(Serialize)]
    struct GemInlined {
        request: GemGenReq,
        metadata: GemMeta,
    }
    #[derive(Serialize)]
    struct GemRequestsWrap {
        requests: Vec<GemInlined>,
    }
    #[derive(Serialize)]
    struct GemInputConfig {
        requests: GemRequestsWrap,
    }
    #[derive(Serialize)]
    struct GemBatchBody {
        display_name: String,
        input_config: GemInputConfig,
    }
    #[derive(Serialize)]
    struct GemEnvelope {
        batch: GemBatchBody,
    }

    let mut reqs = Vec::with_capacity(items.len());
    for item in items {
        let mut contents = Vec::new();
        if let Some(arr) = item.body.get("messages").and_then(|v| v.as_array()) {
            for m in arr {
                let role = match m.get("role").and_then(|v| v.as_str()).unwrap_or("user") {
                    "assistant" => "model",
                    _ => "user",
                };
                let text = extract_message_text(m.get("content"));
                contents.push(GemContent {
                    role: role.to_owned(),
                    parts: vec![GemPart { text }],
                });
            }
        }
        if contents.is_empty() {
            let text =
                extract_message_text(item.body.get("input").or_else(|| item.body.get("prompt")));
            contents.push(GemContent {
                role: String::from("user"),
                parts: vec![GemPart { text }],
            });
        }
        reqs.push(GemInlined {
            request: GemGenReq { contents },
            metadata: GemMeta {
                key: item.custom_id.clone(),
            },
        });
    }

    let ver = opts.gemini_api_version();
    let model_seg = default_model
        .strip_prefix("models/")
        .unwrap_or(default_model);
    let body = json::to_vec(&GemEnvelope {
        batch: GemBatchBody {
            display_name: format!("busbar-{input_file_id}"),
            input_config: GemInputConfig {
                requests: GemRequestsWrap { requests: reqs },
            },
        },
    })
    .map_err(|_| String::from("failed to encode Gemini batchGenerateContent payload"))?;

    Ok(TranslatedRequest {
        method: "POST",
        path: format!("/{ver}/models/{model_seg}:batchGenerateContent"),
        headers: vec![("content-type", String::from("application/json"))],
        body,
    })
}

fn translate_gemini_response(
    ctx: &BatchResponseCtx<'_>,
    raw_body: &[u8],
) -> Result<TranslatedBatch, String> {
    let val: Value =
        json::parse(raw_body).map_err(|e| format!("failed to parse Gemini batch response: {e}"))?;
    let upstream_id = val
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or(ctx.busbar_batch_id)
        .to_owned();
    let meta = val.get("metadata");
    let state = meta
        .and_then(|m| m.get("state"))
        .or_else(|| val.get("state"))
        .and_then(|v| v.as_str())
        .unwrap_or("JOB_STATE_PENDING");

    let status = match state {
        "JOB_STATE_PENDING" | "JOB_STATE_QUEUED" => BatchStatus::Validating,
        "JOB_STATE_RUNNING" => BatchStatus::InProgress,
        "JOB_STATE_SUCCEEDED" => BatchStatus::Completed,
        "JOB_STATE_FAILED" => BatchStatus::Failed,
        "JOB_STATE_CANCELLING" => BatchStatus::Cancelling,
        "JOB_STATE_CANCELLED" => BatchStatus::Cancelled,
        "JOB_STATE_EXPIRED" => BatchStatus::Expired,
        _ => BatchStatus::InProgress,
    };

    let stats = meta.and_then(|m| m.get("batchStats"));
    let total = stats
        .and_then(|s| s.get("requestCount"))
        .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
        .unwrap_or(0);
    let completed = stats
        .and_then(|s| s.get("successfulRequestCount"))
        .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
        .unwrap_or(0);
    let failed = stats
        .and_then(|s| s.get("failedRequestCount"))
        .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
        .unwrap_or(0);

    let created_at = meta
        .and_then(|m| m.get("createTime"))
        .and_then(|v| v.as_str())
        .and_then(parse_rfc3339_to_unix)
        .unwrap_or(ctx.now_s);
    let end_time = meta
        .and_then(|m| m.get("endTime"))
        .and_then(|v| v.as_str())
        .and_then(parse_rfc3339_to_unix);

    let batch = Batch {
        id: ctx.busbar_batch_id.to_owned(),
        object: String::from("batch"),
        endpoint: ctx.endpoint.to_owned(),
        model: ctx.model.map(str::to_owned),
        errors: None,
        input_file_id: ctx.input_file_id.to_owned(),
        completion_window: ctx.completion_window.to_owned(),
        status,
        output_file_id: (status == BatchStatus::Completed)
            .then(|| format!("file-out-{}", ctx.busbar_batch_id)),
        error_file_id: (status.is_terminal() && failed > 0)
            .then(|| format!("file-err-{}", ctx.busbar_batch_id)),
        created_at,
        in_progress_at: Some(created_at),
        expires_at: Some(created_at.saturating_add(86_400)),
        finalizing_at: None,
        completed_at: (status == BatchStatus::Completed).then_some(end_time.unwrap_or(ctx.now_s)),
        failed_at: (status == BatchStatus::Failed).then_some(end_time.unwrap_or(ctx.now_s)),
        expired_at: (status == BatchStatus::Expired).then_some(end_time.unwrap_or(ctx.now_s)),
        cancelling_at: None,
        cancelled_at: (status == BatchStatus::Cancelled).then_some(end_time.unwrap_or(ctx.now_s)),
        request_counts: BatchRequestCounts {
            total,
            completed,
            failed,
        },
        usage: None,
        metadata: ctx.metadata.cloned(),
    };

    Ok(TranslatedBatch {
        upstream_id,
        batch,
        results_path: None,
    })
}

fn translate_bedrock_create(
    model: &str,
    input_file_id: &str,
    opts: &ProviderOptions,
    now_s: u64,
) -> Result<TranslatedRequest, String> {
    let s3_in = opts.s3_input_prefix.as_deref().ok_or_else(|| {
        String::from("Bedrock batch provider requires `s3_input_prefix` in provider options")
    })?;
    let s3_out = opts.s3_output_prefix.as_deref().ok_or_else(|| {
        String::from("Bedrock batch provider requires `s3_output_prefix` in provider options")
    })?;
    let role_arn = opts.bedrock_role_arn.as_deref().ok_or_else(|| {
        String::from("Bedrock batch provider requires `bedrock_role_arn` in provider options")
    })?;

    let input_uri = format!("{}/{input_file_id}.jsonl", s3_in.trim_end_matches('/'));
    let output_uri = format!("{}/{input_file_id}/", s3_out.trim_end_matches('/'));

    let payload = json::json!({
        "jobName": format!("busbar-{input_file_id}-{now_s}"),
        "modelId": model,
        "roleArn": role_arn,
        "inputDataConfig": {
            "s3InputDataConfig": {
                "s3Uri": input_uri,
            }
        },
        "outputDataConfig": {
            "s3OutputDataConfig": {
                "s3Uri": output_uri,
            }
        },
        "timeoutDurationInHours": 24,
    });
    let body = json::to_vec(&payload)
        .map_err(|_| String::from("failed to encode Bedrock CreateModelInvocationJob payload"))?;

    Ok(TranslatedRequest {
        method: "POST",
        path: String::from("/model-invocation-job"),
        headers: vec![("content-type", String::from("application/json"))],
        body,
    })
}

fn translate_bedrock_response(
    ctx: &BatchResponseCtx<'_>,
    raw_body: &[u8],
) -> Result<TranslatedBatch, String> {
    let val: Value = json::parse(raw_body)
        .map_err(|e| format!("failed to parse Bedrock batch response: {e}"))?;
    let upstream_id = val
        .get("jobArn")
        .and_then(|v| v.as_str())
        .unwrap_or(ctx.busbar_batch_id)
        .to_owned();
    let raw_status = val
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("Submitted");

    let status = match raw_status {
        "Submitted" | "Validating" | "Scheduled" => BatchStatus::Validating,
        "InProgress" => BatchStatus::InProgress,
        "Completed" | "PartiallyCompleted" => BatchStatus::Completed,
        "Failed" => BatchStatus::Failed,
        "Stopping" => BatchStatus::Cancelling,
        "Stopped" => BatchStatus::Cancelled,
        "Expired" => BatchStatus::Expired,
        _ => BatchStatus::InProgress,
    };

    let created_at = val
        .get("submitTime")
        .and_then(|v| v.as_str())
        .and_then(parse_rfc3339_to_unix)
        .unwrap_or(ctx.now_s);
    let end_time = val
        .get("endTime")
        .and_then(|v| v.as_str())
        .and_then(parse_rfc3339_to_unix);
    let errors = val
        .get("message")
        .and_then(|v| v.as_str())
        .filter(|m| !m.is_empty() && status == BatchStatus::Failed)
        .map(|msg| BatchErrors {
            object: String::from("list"),
            data: vec![BatchError {
                code: String::from("bedrock_job_failed"),
                message: msg.to_owned(),
                param: None,
                line: None,
            }],
        });

    let batch = Batch {
        id: ctx.busbar_batch_id.to_owned(),
        object: String::from("batch"),
        endpoint: ctx.endpoint.to_owned(),
        model: val
            .get("modelId")
            .and_then(|v| v.as_str())
            .map(str::to_owned)
            .or_else(|| ctx.model.map(str::to_owned)),
        errors,
        input_file_id: ctx.input_file_id.to_owned(),
        completion_window: ctx.completion_window.to_owned(),
        status,
        output_file_id: (status == BatchStatus::Completed)
            .then(|| format!("file-out-{}", ctx.busbar_batch_id)),
        error_file_id: None,
        created_at,
        in_progress_at: Some(created_at),
        expires_at: Some(created_at.saturating_add(86_400)),
        finalizing_at: None,
        completed_at: (status == BatchStatus::Completed).then_some(end_time.unwrap_or(ctx.now_s)),
        failed_at: (status == BatchStatus::Failed).then_some(end_time.unwrap_or(ctx.now_s)),
        expired_at: (status == BatchStatus::Expired).then_some(end_time.unwrap_or(ctx.now_s)),
        cancelling_at: None,
        cancelled_at: (status == BatchStatus::Cancelled).then_some(end_time.unwrap_or(ctx.now_s)),
        request_counts: BatchRequestCounts::default(),
        usage: None,
        metadata: ctx.metadata.cloned(),
    };

    Ok(TranslatedBatch {
        upstream_id,
        batch,
        results_path: None,
    })
}

fn extract_path_and_query(url: &str) -> String {
    if url.starts_with('/') {
        return url.to_owned();
    }
    url.split_once("://")
        .and_then(|(_, rest)| rest.find('/').map(|idx| rest[idx..].to_owned()))
        .unwrap_or_else(|| String::from("/"))
}
