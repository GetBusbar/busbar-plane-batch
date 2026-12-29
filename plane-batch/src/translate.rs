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

use crate::settings::{ProviderOptions, DEFAULT_COMPLETION_WINDOW_SECS};
use crate::wire::{
    extract_message_text, parse_rfc3339_to_unix, Batch, BatchError, BatchErrors,
    BatchFileExpirationAfter, BatchInputLine, BatchOutputError, BatchRequestCounts, BatchStatus,
    BatchUsage, InputTokensDetails, OutputTokensDetails,
};

/// Supported upstream provider protocol words declared via `D_PROVIDER_PROTOCOL`.
pub const PROTOCOLS: &[&str] = &["openai", "anthropic", "gemini", "bedrock"];

/// Typed error returned when translating a batch request to an upstream provider format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranslateError {
    /// Provider configuration is missing or protocol is unsupported (decline attempt).
    Config(String),
    /// Request payload or endpoint is incompatible with the target provider.
    Invalid(String),
}

impl std::fmt::Display for TranslateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(msg) | Self::Invalid(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for TranslateError {}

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
    /// Busbar caller-visible batch identifier.
    pub busbar_batch_id: &'a str,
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
    /// Optional output file expiration policy.
    pub output_expires_after: Option<&'a BatchFileExpirationAfter>,
    /// Parsed JSONL batch items.
    pub items: &'a [BatchInputLine],
    /// Provider-level batch options.
    pub opts: &'a ProviderOptions,
}

/// Translate an OpenAI batch creation request + JSONL items into the target provider's wire format.
pub fn translate_create_batch(
    input: &CreateBatchInput<'_>,
) -> Result<TranslatedRequest, TranslateError> {
    match input.protocol {
        "openai" => {
            #[derive(Serialize)]
            struct OpenAICreate<'a> {
                input_file_id: &'a str,
                endpoint: &'a str,
                completion_window: &'a str,
                #[serde(skip_serializing_if = "Option::is_none")]
                metadata: Option<&'a BTreeMap<String, String>>,
                #[serde(skip_serializing_if = "Option::is_none")]
                output_expires_after: Option<&'a BatchFileExpirationAfter>,
            }
            let body = json::to_vec(&OpenAICreate {
                input_file_id: input.upstream_file_id,
                endpoint: input.endpoint,
                completion_window: input.completion_window,
                metadata: input.metadata,
                output_expires_after: input.output_expires_after,
            })
            .map_err(|_| {
                TranslateError::Invalid(String::from(
                    "failed to encode OpenAI batch create request",
                ))
            })?;
            Ok(TranslatedRequest {
                method: "POST",
                path: String::from("/v1/batches"),
                headers: vec![("content-type", String::from("application/json"))],
                body,
            })
        }
        "anthropic" => {
            translate_anthropic_create(input.model, input.endpoint, input.items, input.opts)
        }
        "gemini" => translate_gemini_create(
            input.model,
            input.endpoint,
            input.input_file_id,
            input.upstream_file_id,
            input.items,
            input.opts,
        ),
        "bedrock" => translate_bedrock_create(
            input.model,
            input.busbar_batch_id,
            input.input_file_id,
            input.opts,
        ),
        other => Err(TranslateError::Config(format!(
            "unsupported batch provider protocol `{other}`"
        ))),
    }
}

/// Translate a batch status retrieve request for the given provider protocol.
pub fn translate_get_batch(
    protocol: &str,
    upstream_id: &str,
    opts: &ProviderOptions,
) -> Result<TranslatedRequest, TranslateError> {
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
            path: format!(
                "/model-invocation-job/{}",
                percent_encode_unreserved(upstream_id)
            ),
            headers: Vec::new(),
            body: Vec::new(),
        }),
        other => Err(TranslateError::Config(format!(
            "unsupported batch provider protocol `{other}`"
        ))),
    }
}

/// Translate a batch cancel request for the given provider protocol.
pub fn translate_cancel_batch(
    protocol: &str,
    upstream_id: &str,
    opts: &ProviderOptions,
) -> Result<TranslatedRequest, TranslateError> {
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
            path: format!(
                "/model-invocation-job/{}/stop",
                percent_encode_unreserved(upstream_id)
            ),
            headers: Vec::new(),
            body: Vec::new(),
        }),
        other => Err(TranslateError::Config(format!(
            "unsupported batch provider protocol `{other}`"
        ))),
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
    let mut tr = match protocol {
        "openai" => {
            let mut batch: Batch = json::parse(raw_body)
                .map_err(|e| format!("failed to parse OpenAI Batch response: {e}"))?;
            if !is_safe_path_id(&batch.id) {
                return Err(String::from("OpenAI Batch response contained invalid `id`"));
            }
            if let Some(oid) = batch.output_file_id.as_deref() {
                if !is_safe_path_id(oid) || oid == ctx.input_file_id {
                    return Err(String::from(
                        "OpenAI Batch response contained invalid `output_file_id`",
                    ));
                }
            }
            if let Some(eid) = batch.error_file_id.as_deref() {
                if !is_safe_path_id(eid) || eid == ctx.input_file_id {
                    return Err(String::from(
                        "OpenAI Batch response contained invalid `error_file_id`",
                    ));
                }
            }
            let upstream_id = batch.id.clone();
            ctx.busbar_batch_id.clone_into(&mut batch.id);
            ctx.input_file_id.clone_into(&mut batch.input_file_id);
            if batch.model.is_none() {
                batch.model = ctx.model.map(str::to_owned);
            }
            if batch.metadata.is_none() {
                batch.metadata = ctx.metadata.cloned();
            }
            TranslatedBatch {
                upstream_id,
                batch,
                results_path: None,
            }
        }
        "anthropic" => translate_anthropic_response(ctx, raw_body)?,
        "gemini" => translate_gemini_response(ctx, raw_body)?,
        "bedrock" => translate_bedrock_response(ctx, raw_body)?,
        other => return Err(format!("unsupported batch provider protocol `{other}`")),
    };
    bound_batch_errors(&mut tr.batch.errors);
    Ok(tr)
}

#[derive(Serialize)]
struct OpenAIToolCallFn {
    name: String,
    arguments: String,
}

#[derive(Serialize)]
struct OpenAIToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAIToolCallFn,
}

#[derive(Serialize)]
struct ChatMessage {
    role: &'static str,
    content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<OpenAIToolCall>,
}

#[derive(Serialize)]
struct ChatChoice {
    index: u32,
    message: ChatMessage,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct ChatUsage {
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
}

#[derive(Serialize)]
struct ChatCompletionBody<'a> {
    id: String,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [ChatChoice; 1],
    usage: ChatUsage,
}

#[derive(Serialize)]
struct TypedBatchOutputResponse<'a> {
    status_code: u16,
    request_id: &'a str,
    body: ChatCompletionBody<'a>,
}

#[derive(Serialize)]
struct TypedBatchOutputLine<'a> {
    id: String,
    custom_id: String,
    response: Option<TypedBatchOutputResponse<'a>>,
    error: Option<BatchOutputError>,
}

fn encode_json_args_string(val: Option<&Value>) -> String {
    let Some(v) = val else {
        return String::from("{}");
    };
    json::to_vec(v)
        .ok()
        .and_then(|b| String::from_utf8(b).ok())
        .unwrap_or_else(|| String::from("{}"))
}

/// Translate Anthropic Message Batches `results_url` JSONL into OpenAI `BatchRequestOutput` JSONL.
/// Returns `(output_jsonl_bytes, error_jsonl_bytes, aggregated_usage)`.
pub fn translate_anthropic_results_jsonl(
    raw_jsonl: &[u8],
    default_model: &str,
) -> Result<(Vec<u8>, Vec<u8>, BatchUsage), String> {
    let (ok_out, err_out, usage, _) =
        translate_anthropic_results_inner(raw_jsonl, default_model, 0, true, true)?;
    Ok((ok_out, err_out, usage))
}

/// Translate Anthropic Message Batches `results_url` JSONL into only the requested projection
/// (`output` or `error` JSONL) along with aggregated token usage and `cache_write` tokens.
pub(crate) fn translate_anthropic_results_projection(
    raw_jsonl: &[u8],
    default_model: &str,
    created_at: u64,
    is_error_projection: bool,
) -> Result<(Vec<u8>, BatchUsage, u64), String> {
    let (ok_out, err_out, usage, cache_write) = translate_anthropic_results_inner(
        raw_jsonl,
        default_model,
        created_at,
        !is_error_projection,
        is_error_projection,
    )?;
    if is_error_projection {
        Ok((err_out, usage, cache_write))
    } else {
        Ok((ok_out, usage, cache_write))
    }
}

#[derive(Deserialize)]
struct AnthResultLine {
    #[serde(default)]
    custom_id: Option<String>,
    #[serde(default)]
    result: Option<AnthResult>,
}

#[derive(Deserialize)]
struct AnthResult {
    #[serde(default, rename = "type")]
    rtype: Option<String>,
    #[serde(default)]
    message: Option<AnthMessage>,
    #[serde(default)]
    error: Option<AnthErrorWrap>,
}

#[derive(Deserialize)]
struct AnthMessage {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    content: Vec<AnthContentBlock>,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    usage: Option<AnthUsage>,
}

#[derive(Deserialize)]
struct AnthContentBlock {
    #[serde(default, rename = "type")]
    btype: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    input: Option<Value>,
}

#[derive(Deserialize)]
struct AnthUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    cache_read_input_tokens: u64,
    #[serde(default)]
    cache_creation_input_tokens: u64,
}

#[derive(Deserialize)]
struct AnthErrorWrap {
    #[serde(default, rename = "type")]
    etype: Option<String>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    error: Option<AnthErrorInner>,
}

#[derive(Deserialize)]
struct AnthErrorInner {
    #[serde(default, rename = "type")]
    etype: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

fn translate_anthropic_results_inner(
    raw_jsonl: &[u8],
    default_model: &str,
    created_at: u64,
    build_ok: bool,
    build_err: bool,
) -> Result<(Vec<u8>, Vec<u8>, BatchUsage, u64), String> {
    let text = std::str::from_utf8(raw_jsonl)
        .map_err(|_| String::from("Anthropic results JSONL is not valid UTF-8"))?;
    let mut ok_out = if build_ok {
        Vec::with_capacity(raw_jsonl.len())
    } else {
        Vec::new()
    };
    let mut err_out = if build_err {
        Vec::with_capacity(raw_jsonl.len() / 8 + 64)
    } else {
        Vec::new()
    };
    let mut total_usage = BatchUsage::default();
    let mut total_cache_write = 0u64;

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: AnthResultLine = json::parse_str(trimmed)
            .map_err(|e| format!("invalid Anthropic result JSONL on line {}: {e}", idx + 1))?;
        let custom_id = parsed
            .custom_id
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| String::from("unknown"));
        let result = parsed.result;
        let rtype = result
            .as_ref()
            .and_then(|r| r.rtype.as_deref())
            .unwrap_or("errored");

        if rtype == "succeeded" {
            let msg = result.and_then(|r| r.message);
            let usage = msg.as_ref().and_then(|m| m.usage.as_ref());
            let in_tok = usage.map_or(0, |u| u.input_tokens);
            let out_tok = usage.map_or(0, |u| u.output_tokens);
            let cache_read = usage.map_or(0, |u| u.cache_read_input_tokens);
            let cache_write = usage.map_or(0, |u| u.cache_creation_input_tokens);

            let total_in_tok = in_tok
                .saturating_add(cache_read)
                .saturating_add(cache_write);
            total_usage.input_tokens = total_usage.input_tokens.saturating_add(total_in_tok);
            total_usage.output_tokens = total_usage.output_tokens.saturating_add(out_tok);
            total_usage.input_tokens_details.cached_tokens = total_usage
                .input_tokens_details
                .cached_tokens
                .saturating_add(cache_read);
            total_cache_write = total_cache_write.saturating_add(cache_write);
            total_usage.total_tokens = total_usage
                .input_tokens
                .saturating_add(total_usage.output_tokens);

            if build_ok {
                let msg_id = msg
                    .as_ref()
                    .and_then(|m| m.id.as_deref())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("msg_batch");
                let model_name = msg
                    .as_ref()
                    .and_then(|m| m.model.as_deref())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(default_model);
                let stop_reason = msg
                    .as_ref()
                    .and_then(|m| m.stop_reason.as_deref())
                    .unwrap_or("end_turn");

                let mut content_text = String::new();
                let mut tool_calls = Vec::new();
                if let Some(m) = msg.as_ref() {
                    for (tc_idx, block) in m.content.iter().enumerate() {
                        if block.btype.as_deref() == Some("tool_use") {
                            let id = block
                                .id
                                .clone()
                                .filter(|s| !s.is_empty())
                                .unwrap_or_else(|| format!("call_{idx}_{tc_idx}"));
                            let name = block.name.clone().unwrap_or_default();
                            let arguments = encode_json_args_string(block.input.as_ref());
                            tool_calls.push(OpenAIToolCall {
                                id,
                                kind: "function",
                                function: OpenAIToolCallFn { name, arguments },
                            });
                        } else if matches!(block.btype.as_deref(), None | Some("text")) {
                            if let Some(t) = block.text.as_deref() {
                                if !content_text.is_empty() {
                                    content_text.push('\n');
                                }
                                content_text.push_str(t);
                            }
                        }
                    }
                }
                let finish_reason = match stop_reason {
                    "max_tokens" => "length",
                    "tool_use" => "tool_calls",
                    _ => "stop",
                };
                let content = if content_text.is_empty() && !tool_calls.is_empty() {
                    None
                } else {
                    Some(content_text)
                };

                let out_line = TypedBatchOutputLine {
                    id: format!("batch_req_{idx}"),
                    custom_id,
                    response: Some(TypedBatchOutputResponse {
                        status_code: 200,
                        request_id: msg_id,
                        body: ChatCompletionBody {
                            id: format!("chatcmpl-{msg_id}"),
                            object: "chat.completion",
                            created: created_at,
                            model: model_name,
                            choices: [ChatChoice {
                                index: 0,
                                message: ChatMessage {
                                    role: "assistant",
                                    content,
                                    tool_calls,
                                },
                                finish_reason,
                            }],
                            usage: ChatUsage {
                                prompt_tokens: total_in_tok,
                                completion_tokens: out_tok,
                                total_tokens: total_in_tok.saturating_add(out_tok),
                            },
                        },
                    }),
                    error: None,
                };
                let encoded = json::to_vec(&out_line)
                    .map_err(|_| String::from("failed to encode translated OpenAI output line"))?;
                ok_out.extend_from_slice(&encoded);
                ok_out.push(b'\n');
            }
        } else if build_err {
            let err_wrap = result.as_ref().and_then(|r| r.error.as_ref());
            let err_msg = err_wrap
                .and_then(|e| {
                    e.error
                        .as_ref()
                        .and_then(|inner| inner.message.as_deref())
                        .or(e.message.as_deref())
                })
                .unwrap_or(rtype)
                .to_owned();
            let err_code = err_wrap
                .and_then(|e| {
                    e.error
                        .as_ref()
                        .and_then(|inner| inner.etype.as_deref())
                        .or(e.etype.as_deref())
                })
                .unwrap_or(rtype)
                .to_owned();
            let err_line = TypedBatchOutputLine {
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

    Ok((ok_out, err_out, total_usage, total_cache_write))
}

fn is_supported_text_endpoint(endpoint: &str) -> bool {
    matches!(
        endpoint,
        "/v1/chat/completions" | "/v1/completions" | "/v1/responses"
    )
}

fn read_max_output_tokens(body: &Value) -> Option<u64> {
    body.get("max_completion_tokens")
        .and_then(Value::as_u64)
        .filter(|&v| v > 0)
        .or_else(|| {
            body.get("max_output_tokens")
                .and_then(Value::as_u64)
                .filter(|&v| v > 0)
        })
        .or_else(|| {
            body.get("max_tokens")
                .and_then(Value::as_u64)
                .filter(|&v| v > 0)
        })
}

fn extract_openai_chat_parts(body: &Value) -> (Vec<String>, Vec<(&'static str, String)>) {
    let mut system_parts = Vec::new();
    let mut turns = Vec::new();

    if let Some(inst) = body.get("instructions").and_then(Value::as_str) {
        if !inst.is_empty() {
            system_parts.push(inst.to_owned());
        }
    }

    if let Some(arr) = body.get("messages").and_then(Value::as_array) {
        for m in arr {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            let content = extract_message_text(m.get("content"));
            if role == "system" || role == "developer" {
                if !content.is_empty() {
                    system_parts.push(content);
                }
            } else if role == "assistant" {
                turns.push(("assistant", content));
            } else {
                turns.push(("user", content));
            }
        }
    }

    if let Some(input) = body.get("input") {
        if let Some(s) = input.as_str() {
            turns.push(("user", s.to_owned()));
        } else if let Some(arr) = input.as_array() {
            for el in arr {
                if let Some(s) = el.as_str() {
                    turns.push(("user", s.to_owned()));
                } else if let Some(obj) = el.as_object() {
                    if obj.contains_key("content") {
                        let role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
                        let content = extract_message_text(obj.get("content"));
                        if role == "system" || role == "developer" {
                            if !content.is_empty() {
                                system_parts.push(content);
                            }
                        } else if role == "assistant" {
                            turns.push(("assistant", content));
                        } else {
                            turns.push(("user", content));
                        }
                    } else if let Some(t) = obj.get("text").and_then(Value::as_str) {
                        turns.push(("user", t.to_owned()));
                    }
                }
            }
        }
    }

    if turns.is_empty() {
        let fallback = extract_message_text(body.get("prompt"));
        turns.push(("user", fallback));
    }

    (system_parts, turns)
}

fn translate_anthropic_create(
    default_model: &str,
    endpoint: &str,
    items: &[BatchInputLine],
    opts: &ProviderOptions,
) -> Result<TranslatedRequest, TranslateError> {
    if !is_supported_text_endpoint(endpoint) {
        return Err(TranslateError::Invalid(format!(
            "endpoint `{endpoint}` is not supported for provider `anthropic`"
        )));
    }
    #[derive(Serialize)]
    struct AnthMsg {
        role: &'static str,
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
        let max_tokens = read_max_output_tokens(&item.body).unwrap_or(1024);
        let temperature = item.body.get("temperature").and_then(|v| v.as_f64());

        let (system_parts, turns) = extract_openai_chat_parts(&item.body);
        let messages = turns
            .into_iter()
            .map(|(role, content)| AnthMsg { role, content })
            .collect();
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

    let body = json::to_vec(&AnthReq { requests }).map_err(|_| {
        TranslateError::Invalid(String::from(
            "failed to encode Anthropic Message Batches payload",
        ))
    })?;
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
    if !is_safe_path_id(&anth.id) {
        return Err(String::from(
            "Anthropic MessageBatch response contained invalid `id`",
        ));
    }

    let c = &anth.request_counts;
    let total = c
        .processing
        .saturating_add(c.succeeded)
        .saturating_add(c.errored)
        .saturating_add(c.canceled)
        .saturating_add(c.expired);
    let failed = c
        .errored
        .saturating_add(c.canceled)
        .saturating_add(c.expired);

    let created_at = anth
        .created_at
        .as_deref()
        .and_then(parse_rfc3339_to_unix)
        .unwrap_or(ctx.now_s);
    let expires_at = anth
        .expires_at
        .as_deref()
        .and_then(parse_rfc3339_to_unix)
        .or(Some(
            created_at.saturating_add(u64::from(DEFAULT_COMPLETION_WINDOW_SECS)),
        ));
    let ended_at = anth.ended_at.as_deref().and_then(parse_rfc3339_to_unix);
    let cancelling_at = anth
        .cancel_initiated_at
        .as_deref()
        .and_then(parse_rfc3339_to_unix);

    let status = match anth.processing_status.as_str() {
        "in_progress" => BatchStatus::InProgress,
        "canceling" => BatchStatus::Cancelling,
        "ended" => {
            if c.canceled > 0 && (cancelling_at.is_some() || c.succeeded == 0) {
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

    let results_path = anth
        .results_url
        .as_deref()
        .and_then(extract_path_and_query)
        .or_else(|| {
            status
                .is_terminal()
                .then(|| format!("/v1/messages/batches/{}/results", anth.id))
        });

    let output_file_id = (status.is_terminal() && c.succeeded > 0)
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

#[derive(Serialize)]
struct GemPart {
    text: String,
}

#[derive(Serialize)]
struct GemContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    parts: Vec<GemPart>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GemGenConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
}

#[derive(Serialize)]
struct GemGenReq {
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<GemContent>,
    contents: Vec<GemContent>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "generationConfig")]
    generation_config: Option<GemGenConfig>,
}

fn build_gemini_generate_request(body: &Value) -> GemGenReq {
    let (system_parts, turns) = extract_openai_chat_parts(body);
    let system_instruction = (!system_parts.is_empty()).then(|| GemContent {
        role: None,
        parts: vec![GemPart {
            text: system_parts.join("\n\n"),
        }],
    });
    let contents = turns
        .into_iter()
        .map(|(role, text)| GemContent {
            role: Some(if role == "assistant" { "model" } else { "user" }),
            parts: vec![GemPart { text }],
        })
        .collect();
    let max_output_tokens = read_max_output_tokens(body);
    let temperature = body.get("temperature").and_then(Value::as_f64);
    let generation_config =
        (max_output_tokens.is_some() || temperature.is_some()).then_some(GemGenConfig {
            max_output_tokens,
            temperature,
        });
    GemGenReq {
        system_instruction,
        contents,
        generation_config,
    }
}

/// Stream-translate an OpenAI Batch JSONL file into Gemini `batchGenerateContent` JSONL lines.
pub fn translate_openai_jsonl_to_gemini_jsonl(raw_jsonl: &[u8]) -> Result<Vec<u8>, String> {
    #[derive(Serialize)]
    struct GemJsonlLine {
        key: String,
        request: GemGenReq,
    }

    let text = std::str::from_utf8(raw_jsonl)
        .map_err(|_| String::from("batch input file must be valid UTF-8 JSONL"))?;
    let mut out = Vec::with_capacity(raw_jsonl.len());
    let mut count = 0u64;

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: BatchInputLine = json::parse_str(trimmed)
            .map_err(|e| format!("invalid JSONL item on line {}: {e}", idx + 1))?;
        if !is_supported_text_endpoint(&item.url) {
            return Err(format!(
                "endpoint `{}` is not supported for provider `gemini`",
                item.url
            ));
        }
        let translated = GemJsonlLine {
            key: item.custom_id,
            request: build_gemini_generate_request(&item.body),
        };
        let encoded = json::to_vec(&translated)
            .map_err(|_| String::from("failed to encode Gemini JSONL request line"))?;
        out.extend_from_slice(&encoded);
        out.push(b'\n');
        count += 1;
    }

    if count == 0 {
        return Err(String::from("batch JSONL file contains zero requests"));
    }
    Ok(out)
}

/// Translate Gemini batch results JSONL into OpenAI `BatchRequestOutput` JSONL.
/// Returns `(output_jsonl_bytes, error_jsonl_bytes, aggregated_usage)`.
pub fn translate_gemini_results_jsonl(
    raw_jsonl: &[u8],
    default_model: &str,
) -> Result<(Vec<u8>, Vec<u8>, BatchUsage), String> {
    translate_gemini_results_inner(raw_jsonl, default_model, 0, true, true)
}

/// Translate Gemini batch results JSONL into only the requested projection (`output` or `error`).
pub(crate) fn translate_gemini_results_projection(
    raw_jsonl: &[u8],
    default_model: &str,
    created_at: u64,
    is_error_projection: bool,
) -> Result<(Vec<u8>, BatchUsage), String> {
    let (ok_out, err_out, usage) = translate_gemini_results_inner(
        raw_jsonl,
        default_model,
        created_at,
        !is_error_projection,
        is_error_projection,
    )?;
    if is_error_projection {
        Ok((err_out, usage))
    } else {
        Ok((ok_out, usage))
    }
}

#[derive(Deserialize)]
struct GemResultLine {
    #[serde(default)]
    key: Option<String>,
    #[serde(default)]
    response: Option<GemResultResponse>,
    #[serde(default)]
    status: Option<GemResultStatus>,
    #[serde(default)]
    error: Option<GemResultStatus>,
}

#[derive(Deserialize)]
struct GemResultStatus {
    #[serde(default)]
    code: Option<i64>,
    #[serde(default)]
    message: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GemResultResponse {
    #[serde(default)]
    response_id: Option<String>,
    #[serde(default)]
    model_version: Option<String>,
    #[serde(default)]
    candidates: Vec<GemCandidate>,
    #[serde(default)]
    usage_metadata: Option<GemUsageMeta>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GemCandidate {
    #[serde(default)]
    content: Option<GemCandidateContent>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct GemCandidateContent {
    #[serde(default)]
    parts: Vec<GemCandidatePart>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GemCandidatePart {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    function_call: Option<GemFunctionCall>,
}

#[derive(Deserialize)]
struct GemFunctionCall {
    name: String,
    #[serde(default)]
    args: Option<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GemUsageMeta {
    #[serde(default)]
    prompt_token_count: u64,
    #[serde(default)]
    candidates_token_count: u64,
    #[serde(default)]
    thoughts_token_count: u64,
    #[serde(default)]
    cached_content_token_count: u64,
}

fn translate_gemini_results_inner(
    raw_jsonl: &[u8],
    default_model: &str,
    created_at: u64,
    build_ok: bool,
    build_err: bool,
) -> Result<(Vec<u8>, Vec<u8>, BatchUsage), String> {
    let text = std::str::from_utf8(raw_jsonl)
        .map_err(|_| String::from("Gemini results JSONL is not valid UTF-8"))?;
    let mut ok_out = if build_ok {
        Vec::with_capacity(raw_jsonl.len())
    } else {
        Vec::new()
    };
    let mut err_out = if build_err {
        Vec::with_capacity(raw_jsonl.len() / 8 + 64)
    } else {
        Vec::new()
    };
    let mut total_usage = BatchUsage::default();

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: GemResultLine = json::parse_str(trimmed)
            .map_err(|e| format!("invalid Gemini result JSONL on line {}: {e}", idx + 1))?;
        let custom_id = parsed
            .key
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| String::from("unknown"));
        let status_obj = parsed.error.as_ref().or(parsed.status.as_ref());
        let is_err = parsed.error.is_some()
            || parsed
                .status
                .as_ref()
                .is_some_and(|s| s.code.is_some_and(|c| c != 0))
            || parsed.response.is_none();

        if !is_err {
            if let Some(resp) = parsed.response {
                let um = resp.usage_metadata.as_ref();
                let in_tok = um.map_or(0, |u| u.prompt_token_count);
                let cand_tok = um.map_or(0, |u| u.candidates_token_count);
                let thought_tok = um.map_or(0, |u| u.thoughts_token_count);
                let out_tok = cand_tok.saturating_add(thought_tok);
                let cached_tok = um.map_or(0, |u| u.cached_content_token_count);

                total_usage.input_tokens = total_usage.input_tokens.saturating_add(in_tok);
                total_usage.input_tokens_details.cached_tokens = total_usage
                    .input_tokens_details
                    .cached_tokens
                    .saturating_add(cached_tok);
                total_usage.output_tokens = total_usage.output_tokens.saturating_add(out_tok);
                total_usage.output_tokens_details.reasoning_tokens = total_usage
                    .output_tokens_details
                    .reasoning_tokens
                    .saturating_add(thought_tok);
                total_usage.total_tokens = total_usage
                    .input_tokens
                    .saturating_add(total_usage.output_tokens);

                if build_ok {
                    let req_id = resp
                        .response_id
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("gem_batch");
                    let model_name = resp
                        .model_version
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or(default_model);
                    let mut content_text = String::new();
                    let mut tool_calls = Vec::new();
                    let mut raw_finish = "";
                    if let Some(cand) = resp.candidates.first() {
                        raw_finish = cand.finish_reason.as_deref().unwrap_or("");
                        if let Some(c) = cand.content.as_ref() {
                            for (tc_idx, part) in c.parts.iter().enumerate() {
                                if let Some(t) = part.text.as_deref() {
                                    if !content_text.is_empty() {
                                        content_text.push('\n');
                                    }
                                    content_text.push_str(t);
                                }
                                if let Some(fc) = part.function_call.as_ref() {
                                    let arguments = encode_json_args_string(fc.args.as_ref());
                                    tool_calls.push(OpenAIToolCall {
                                        id: format!("call_{idx}_{tc_idx}"),
                                        kind: "function",
                                        function: OpenAIToolCallFn {
                                            name: fc.name.clone(),
                                            arguments,
                                        },
                                    });
                                }
                            }
                        }
                    }
                    let finish_reason = match raw_finish {
                        "MAX_TOKENS" => "length",
                        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" => {
                            "content_filter"
                        }
                        _ if !tool_calls.is_empty() => "tool_calls",
                        _ => "stop",
                    };
                    let content = if content_text.is_empty() && !tool_calls.is_empty() {
                        None
                    } else {
                        Some(content_text)
                    };
                    let out_line = TypedBatchOutputLine {
                        id: format!("batch_req_{idx}"),
                        custom_id,
                        response: Some(TypedBatchOutputResponse {
                            status_code: 200,
                            request_id: req_id,
                            body: ChatCompletionBody {
                                id: format!("chatcmpl-{req_id}"),
                                object: "chat.completion",
                                created: created_at,
                                model: model_name,
                                choices: [ChatChoice {
                                    index: 0,
                                    message: ChatMessage {
                                        role: "assistant",
                                        content,
                                        tool_calls,
                                    },
                                    finish_reason,
                                }],
                                usage: ChatUsage {
                                    prompt_tokens: in_tok,
                                    completion_tokens: out_tok,
                                    total_tokens: in_tok.saturating_add(out_tok),
                                },
                            },
                        }),
                        error: None,
                    };
                    let encoded = json::to_vec(&out_line).map_err(|_| {
                        String::from("failed to encode translated Gemini output line")
                    })?;
                    ok_out.extend_from_slice(&encoded);
                    ok_out.push(b'\n');
                }
            }
        } else if build_err {
            let err_code = status_obj
                .and_then(|s| s.code)
                .map_or_else(|| String::from("gemini_batch_error"), |c| c.to_string());
            let err_msg = status_obj
                .and_then(|s| s.message.clone())
                .filter(|m| !m.is_empty())
                .unwrap_or_else(|| String::from("Gemini batch request failed"));
            let err_line = TypedBatchOutputLine {
                id: format!("batch_req_{idx}"),
                custom_id,
                response: None,
                error: Some(BatchOutputError {
                    code: err_code,
                    message: err_msg,
                }),
            };
            let encoded = json::to_vec(&err_line)
                .map_err(|_| String::from("failed to encode translated Gemini error line"))?;
            err_out.extend_from_slice(&encoded);
            err_out.push(b'\n');
        }
    }

    Ok((ok_out, err_out, total_usage))
}

fn translate_gemini_create(
    default_model: &str,
    endpoint: &str,
    input_file_id: &str,
    upstream_file_id: &str,
    items: &[BatchInputLine],
    opts: &ProviderOptions,
) -> Result<TranslatedRequest, TranslateError> {
    if !is_supported_text_endpoint(endpoint) {
        return Err(TranslateError::Invalid(format!(
            "endpoint `{endpoint}` is not supported for provider `gemini`"
        )));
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
    struct GemInputConfig<'a> {
        #[serde(skip_serializing_if = "Option::is_none")]
        file_name: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        requests: Option<GemRequestsWrap>,
    }
    #[derive(Serialize)]
    struct GemBatchBody<'a> {
        display_name: String,
        input_config: GemInputConfig<'a>,
    }
    #[derive(Serialize)]
    struct GemEnvelope<'a> {
        batch: GemBatchBody<'a>,
    }

    let input_config = if items.is_empty() && !upstream_file_id.is_empty() {
        GemInputConfig {
            file_name: Some(upstream_file_id),
            requests: None,
        }
    } else if !items.is_empty() {
        let mut reqs = Vec::with_capacity(items.len());
        for item in items {
            reqs.push(GemInlined {
                request: build_gemini_generate_request(&item.body),
                metadata: GemMeta {
                    key: item.custom_id.clone(),
                },
            });
        }
        GemInputConfig {
            file_name: None,
            requests: Some(GemRequestsWrap { requests: reqs }),
        }
    } else {
        return Err(TranslateError::Invalid(String::from(
            "Gemini batch requires either inline items or an upstream file_name",
        )));
    };

    let ver = opts.gemini_api_version();
    let model_seg = default_model
        .strip_prefix("models/")
        .unwrap_or(default_model);
    if !is_safe_path_id(model_seg) {
        return Err(TranslateError::Invalid(String::from(
            "invalid Gemini model identifier",
        )));
    }
    let body = json::to_vec(&GemEnvelope {
        batch: GemBatchBody {
            display_name: format!("busbar-{input_file_id}"),
            input_config,
        },
    })
    .map_err(|_| {
        TranslateError::Invalid(String::from(
            "failed to encode Gemini batchGenerateContent payload",
        ))
    })?;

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
        .and_then(Value::as_str)
        .filter(|s| is_safe_resource_ref(s))
        .ok_or_else(|| String::from("Gemini batch response missing valid `name`"))?
        .to_owned();
    let meta = val.get("metadata");
    let state = meta
        .and_then(|m| m.get("state"))
        .or_else(|| val.get("state"))
        .and_then(Value::as_str)
        .unwrap_or("JOB_STATE_PENDING");

    let status = match state {
        "BATCH_STATE_PENDING" | "BATCH_STATE_QUEUED" | "JOB_STATE_PENDING" | "JOB_STATE_QUEUED" => {
            BatchStatus::Validating
        }
        "BATCH_STATE_RUNNING" | "JOB_STATE_RUNNING" => BatchStatus::InProgress,
        "BATCH_STATE_SUCCEEDED" | "JOB_STATE_SUCCEEDED" => BatchStatus::Completed,
        "BATCH_STATE_FAILED" | "JOB_STATE_FAILED" => BatchStatus::Failed,
        "BATCH_STATE_CANCELLING" | "JOB_STATE_CANCELLING" => BatchStatus::Cancelling,
        "BATCH_STATE_CANCELLED" | "JOB_STATE_CANCELLED" => BatchStatus::Cancelled,
        "BATCH_STATE_EXPIRED" | "JOB_STATE_EXPIRED" => BatchStatus::Expired,
        _ => BatchStatus::InProgress,
    };

    let stats = meta
        .and_then(|m| m.get("batchStats"))
        .or_else(|| val.get("batchStats"));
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
        .or_else(|| val.get("createTime"))
        .and_then(Value::as_str)
        .and_then(parse_rfc3339_to_unix)
        .unwrap_or(ctx.now_s);
    let end_time = meta
        .and_then(|m| m.get("endTime"))
        .or_else(|| val.get("endTime"))
        .and_then(Value::as_str)
        .and_then(parse_rfc3339_to_unix);

    let raw_results_file = val
        .get("response")
        .and_then(|r| r.get("responsesFile"))
        .or_else(|| val.get("dest").and_then(|d| d.get("fileName")))
        .or_else(|| {
            meta.and_then(|m| m.get("output"))
                .and_then(|o| o.get("responsesFile"))
        })
        .or_else(|| {
            meta.and_then(|m| m.get("dest"))
                .and_then(|d| d.get("fileName"))
        })
        .and_then(Value::as_str);
    let results_path = raw_results_file
        .filter(|rp| rp.starts_with("files/") && is_safe_resource_ref(rp))
        .map(str::to_owned);

    let usage = val
        .get("usageMetadata")
        .or_else(|| val.get("response").and_then(|r| r.get("usageMetadata")))
        .or_else(|| meta.and_then(|m| m.get("usageMetadata")))
        .map(|um| {
            let prompt_tokens = um
                .get("promptTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let candidates_tokens = um
                .get("candidatesTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let thoughts_tokens = um
                .get("thoughtsTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let output_tokens = candidates_tokens.saturating_add(thoughts_tokens);
            let cached_tokens = um
                .get("cachedContentTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let total_tokens = um
                .get("totalTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or_else(|| prompt_tokens.saturating_add(output_tokens));
            BatchUsage {
                input_tokens: prompt_tokens,
                input_tokens_details: InputTokensDetails { cached_tokens },
                output_tokens,
                output_tokens_details: OutputTokensDetails {
                    reasoning_tokens: thoughts_tokens,
                },
                total_tokens,
            }
        });

    let batch = Batch {
        id: ctx.busbar_batch_id.to_owned(),
        object: String::from("batch"),
        endpoint: ctx.endpoint.to_owned(),
        model: ctx.model.map(str::to_owned),
        errors: None,
        input_file_id: ctx.input_file_id.to_owned(),
        completion_window: ctx.completion_window.to_owned(),
        status,
        output_file_id: (status == BatchStatus::Completed && results_path.is_some())
            .then(|| format!("file-out-{}", ctx.busbar_batch_id)),
        error_file_id: (status.is_terminal() && failed > 0 && results_path.is_some())
            .then(|| format!("file-err-{}", ctx.busbar_batch_id)),
        created_at,
        in_progress_at: (status != BatchStatus::Validating).then_some(created_at),
        expires_at: Some(created_at.saturating_add(u64::from(DEFAULT_COMPLETION_WINDOW_SECS))),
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
        usage,
        metadata: ctx.metadata.cloned(),
    };

    Ok(TranslatedBatch {
        upstream_id,
        batch,
        results_path,
    })
}

fn translate_bedrock_create(
    model: &str,
    busbar_batch_id: &str,
    input_file_id: &str,
    opts: &ProviderOptions,
) -> Result<TranslatedRequest, TranslateError> {
    let s3_in = opts.s3_input_prefix.as_deref().ok_or_else(|| {
        TranslateError::Config(String::from(
            "Bedrock batch provider requires `s3_input_prefix` in provider options",
        ))
    })?;
    let s3_out = opts.s3_output_prefix.as_deref().ok_or_else(|| {
        TranslateError::Config(String::from(
            "Bedrock batch provider requires `s3_output_prefix` in provider options",
        ))
    })?;
    let role_arn = opts.bedrock_role_arn.as_deref().ok_or_else(|| {
        TranslateError::Config(String::from(
            "Bedrock batch provider requires `bedrock_role_arn` in provider options",
        ))
    })?;

    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct S3Config {
        s3_uri: String,
    }
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct InputCfg {
        s3_input_data_config: S3Config,
    }
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct OutputCfg {
        s3_output_data_config: S3Config,
    }
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct BedrockReq<'a> {
        job_name: String,
        model_id: &'a str,
        role_arn: &'a str,
        input_data_config: InputCfg,
        output_data_config: OutputCfg,
        timeout_duration_in_hours: u32,
    }

    let input_uri = format!("{}/{input_file_id}.jsonl", s3_in.trim_end_matches('/'));
    let output_uri = format!("{}/{busbar_batch_id}/", s3_out.trim_end_matches('/'));
    let raw_job_name = format!("busbar-{}", busbar_batch_id.replace('_', "-"));
    let job_name: String = raw_job_name.chars().take(63).collect();

    let payload = BedrockReq {
        job_name,
        model_id: model,
        role_arn,
        input_data_config: InputCfg {
            s3_input_data_config: S3Config { s3_uri: input_uri },
        },
        output_data_config: OutputCfg {
            s3_output_data_config: S3Config { s3_uri: output_uri },
        },
        timeout_duration_in_hours: 24,
    };
    let body = json::to_vec(&payload).map_err(|_| {
        TranslateError::Invalid(String::from(
            "failed to encode Bedrock CreateModelInvocationJob payload",
        ))
    })?;

    Ok(TranslatedRequest {
        method: "POST",
        path: String::from("/model-invocation-job"),
        headers: vec![("content-type", String::from("application/json"))],
        body,
    })
}

fn find_bedrock_count(val: &Value, key: &str) -> Option<u64> {
    val.get(key)
        .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
        .or_else(|| {
            val.get("inputDataConfig")
                .and_then(|c| c.get(key))
                .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
        })
        .or_else(|| {
            val.get("stats")
                .and_then(|s| s.get(key))
                .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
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
        .and_then(Value::as_str)
        .filter(|s| is_safe_resource_ref(s))
        .ok_or_else(|| String::from("Bedrock batch response missing valid `jobArn`"))?
        .to_owned();
    let raw_status = val
        .get("status")
        .and_then(Value::as_str)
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

    let total = find_bedrock_count(&val, "totalRecordCount").unwrap_or(0);
    let completed = find_bedrock_count(&val, "successRecordCount").unwrap_or(0);
    let failed = find_bedrock_count(&val, "errorRecordCount").unwrap_or(0);

    let created_at = val
        .get("submitTime")
        .and_then(Value::as_str)
        .and_then(parse_rfc3339_to_unix)
        .unwrap_or(ctx.now_s);
    let end_time = val
        .get("endTime")
        .and_then(Value::as_str)
        .and_then(parse_rfc3339_to_unix);
    let errors = val
        .get("message")
        .and_then(Value::as_str)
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
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| ctx.model.map(str::to_owned)),
        errors,
        input_file_id: ctx.input_file_id.to_owned(),
        completion_window: ctx.completion_window.to_owned(),
        status,
        output_file_id: (status == BatchStatus::Completed)
            .then(|| format!("file-out-{}", ctx.busbar_batch_id)),
        error_file_id: (status.is_terminal() && failed > 0)
            .then(|| format!("file-err-{}", ctx.busbar_batch_id)),
        created_at,
        in_progress_at: (status != BatchStatus::Validating).then_some(created_at),
        expires_at: Some(created_at.saturating_add(u64::from(DEFAULT_COMPLETION_WINDOW_SECS))),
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

fn truncate_utf8(s: &mut String, max_bytes: usize) {
    if s.len() <= max_bytes {
        return;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
}

pub(crate) fn bound_batch_errors(errors: &mut Option<BatchErrors>) {
    let Some(errs) = errors.as_mut() else {
        return;
    };
    errs.data.truncate(32);
    for entry in &mut errs.data {
        truncate_utf8(&mut entry.code, 128);
        truncate_utf8(&mut entry.message, 1024);
        if let Some(param) = entry.param.as_mut() {
            truncate_utf8(param, 128);
        }
    }
}

pub(crate) fn is_safe_path_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 256
        && !id.contains('/')
        && !id.contains('\\')
        && !id.contains("..")
        && !id.contains('%')
        && !id.contains('?')
        && !id.contains('#')
        && !id
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
}

pub(crate) fn is_safe_resource_ref(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 512
        && !id.starts_with('/')
        && !id.contains("//")
        && !id.contains('\\')
        && !id.contains("..")
        && !id.contains('?')
        && !id.contains('#')
        && !id
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
}

fn percent_encode_unreserved(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len().saturating_mul(3));
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    out
}

fn extract_path_and_query(url: &str) -> Option<String> {
    if url.is_empty() {
        return None;
    }
    let path = if url.starts_with('/') {
        url
    } else {
        let (_, rest) = url.split_once("://")?;
        let idx = rest.find('/')?;
        &rest[idx..]
    };
    if path.is_empty()
        || !path.starts_with("/v1/messages/batches/")
        || path.contains("//")
        || path.contains("..")
        || path.contains('\\')
        || path
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return None;
    }
    Some(path.to_owned())
}
