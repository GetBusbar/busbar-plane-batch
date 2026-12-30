// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Busbar Inc and contributors

//! Cross-provider batch translation between the OpenAI Batch API caller contract and:
//! - `openai` (native `/v1/files` + `/v1/batches`)
//! - `anthropic` (Anthropic Message Batches `/v1/messages/batches`)
//! - `gemini` (Google Gemini Batch API `/v1beta/models/{model}:batchGenerateContent` + `/v1beta/{name}`)
//! - `bedrock` (AWS Bedrock Batch Inference `/model-invocation-job`)

use std::collections::BTreeMap;
use std::fmt;
use std::io;

use busbar_plugin_sdk::json::{self, RawValue, Value};
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::settings::{
    ProviderOptions, DEFAULT_COMPLETION_WINDOW_SECS, DEFAULT_MAX_REQUESTS_PER_BATCH,
    OPENAI_MAX_FILE_BYTES,
};
use crate::wire::{
    extract_message_text, f64_to_pos_u64, json_escaped_str_len, parse_rfc3339_to_unix,
    read_max_output_tokens, Batch, BatchError, BatchErrors, BatchFileExpirationAfter,
    BatchInputLine, BatchOutputError, BatchRequestCounts, BatchStatus, BatchUsage, CowKeySeed,
    CowKeyToken, CowLiteralKeySeed, InputTokensDetails, OutputTokensDetails,
    DEFAULT_MAX_OUTPUT_TOKENS,
};

/// Supported upstream provider protocol words declared via `D_PROVIDER_PROTOCOL`.
pub const PROTOCOLS: &[&str] = &["openai", "anthropic", "gemini", "bedrock"];

/// Closed internal enum over the four supported upstream batch protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Protocol {
    OpenAi,
    Anthropic,
    Gemini,
    Bedrock,
}

impl Protocol {
    pub(crate) fn parse(word: &str) -> Option<Self> {
        match word {
            "openai" => Some(Self::OpenAi),
            "anthropic" => Some(Self::Anthropic),
            "gemini" => Some(Self::Gemini),
            "bedrock" => Some(Self::Bedrock),
            _ => None,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::Gemini => "gemini",
            Self::Bedrock => "bedrock",
        }
    }
}

/// Limits applied while translating upstream batch result JSONL streams.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResultsLimits {
    pub(crate) max_output_bytes: usize,
    pub(crate) max_lines: usize,
}

/// Typed error returned by bounded provider results translators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ResultsError {
    Malformed(String),
    OutputLimitExceeded,
    LineLimitExceeded,
}

impl ResultsError {
    fn into_message(self) -> String {
        match self {
            Self::Malformed(msg) => msg,
            Self::OutputLimitExceeded => {
                String::from("translated batch results exceed configured output size limit")
            }
            Self::LineLimitExceeded => String::from(
                "upstream batch results exceed configured max_requests_per_batch limit",
            ),
        }
    }
}

const GEM_TURN_MIN_BYTES: usize = 37;
const TOOL_CALL_MIN_BYTES: usize = 65;

struct ByteBudget {
    remaining: usize,
    exceeded: bool,
}

impl ByteBudget {
    const fn new(remaining: usize) -> Self {
        Self {
            remaining,
            exceeded: false,
        }
    }

    fn spend(&mut self, cost: usize) -> bool {
        if self.exceeded {
            return false;
        }
        if let Some(left) = self.remaining.checked_sub(cost) {
            self.remaining = left;
            true
        } else {
            self.exceeded = true;
            false
        }
    }
}

fn push_text_budgeted(out: &mut String, text: &str, budget: &mut ByteBudget) -> bool {
    let sep = usize::from(!out.is_empty());
    if text.len().saturating_add(sep) > budget.remaining {
        budget.exceeded = true;
        return false;
    }
    let cost = sep.saturating_add(json_escaped_str_len(text));
    if !budget.spend(cost) {
        return false;
    }
    if !out.is_empty() {
        out.push('\n');
    }
    out.push_str(text);
    true
}

fn spend_tool_call_budget(id: &str, name: &str, args: &str, budget: &mut ByteBudget) -> bool {
    let min_len = TOOL_CALL_MIN_BYTES
        .saturating_add(id.len())
        .saturating_add(name.len())
        .saturating_add(args.len());
    if min_len > budget.remaining {
        budget.exceeded = true;
        return false;
    }
    let cost = TOOL_CALL_MIN_BYTES
        .saturating_add(json_escaped_str_len(id))
        .saturating_add(json_escaped_str_len(name))
        .saturating_add(json_escaped_str_len(args));
    budget.spend(cost)
}

struct BoundedVecWriter<'a> {
    out: &'a mut Vec<u8>,
    max_bytes: usize,
    exceeded: bool,
}

impl io::Write for BoundedVecWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.exceeded || self.out.len().saturating_add(buf.len()) > self.max_bytes {
            self.exceeded = true;
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "output byte limit exceeded",
            ));
        }
        self.out.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct OptSeed<S>(S);

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for OptSeed<S> {
    type Value = Option<S::Value>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_option(OptVisitor(self.0))
    }
}

struct OptVisitor<S>(S);

impl<'de, S: DeserializeSeed<'de>> Visitor<'de> for OptVisitor<S> {
    type Value = Option<S::Value>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an optional value")
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        self.0.deserialize(d).map(Some)
    }
}

/// Typed error returned by bounded OpenAI-to-Gemini JSONL translation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum GeminiTranslateError {
    TooLarge(String),
    Invalid(String),
}

impl GeminiTranslateError {
    fn into_message(self) -> String {
        match self {
            Self::TooLarge(m) | Self::Invalid(m) => m,
        }
    }
}

/// Typed error returned when translating a batch request to an upstream provider format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranslateError {
    /// Provider configuration is missing or protocol is unsupported (decline attempt).
    Config(String),
    /// Request payload or endpoint is incompatible with the target provider.
    Invalid(String),
    /// Translated payload exceeds the configured maximum file size limit.
    TooLarge(String),
}

impl std::fmt::Display for TranslateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(msg) | Self::Invalid(msg) | Self::TooLarge(msg) => f.write_str(msg),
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
    translate_create_batch_bounded(input, OPENAI_MAX_FILE_BYTES)
}

/// Internal bounded variant of [`translate_create_batch`] capping serialized body bytes at `max_file_bytes`.
pub(crate) fn translate_create_batch_bounded(
    input: &CreateBatchInput<'_>,
    max_file_bytes: usize,
) -> Result<TranslatedRequest, TranslateError> {
    let Some(proto) = Protocol::parse(input.protocol) else {
        return Err(TranslateError::Config(format!(
            "unsupported batch provider protocol `{}`",
            input.protocol
        )));
    };
    match proto {
        Protocol::OpenAi => {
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
            if body.len() > max_file_bytes {
                return Err(TranslateError::TooLarge(format!(
                    "OpenAI batch create payload exceeds max_file_bytes ({} > {max_file_bytes})",
                    body.len()
                )));
            }
            Ok(TranslatedRequest {
                method: "POST",
                path: String::from("/v1/batches"),
                headers: vec![("content-type", String::from("application/json"))],
                body,
            })
        }
        Protocol::Anthropic => translate_anthropic_create(
            input.model,
            input.endpoint,
            input.items,
            input.opts,
            max_file_bytes,
        ),
        Protocol::Gemini => translate_gemini_create(
            input.model,
            input.endpoint,
            input.input_file_id,
            input.upstream_file_id,
            input.items,
            input.opts,
            max_file_bytes,
        ),
        Protocol::Bedrock => {
            let tr = translate_bedrock_create(
                input.model,
                input.busbar_batch_id,
                input.input_file_id,
                input.opts,
            )?;
            if tr.body.len() > max_file_bytes {
                return Err(TranslateError::TooLarge(format!(
                    "Bedrock batch create payload exceeds max_file_bytes ({} > {max_file_bytes})",
                    tr.body.len()
                )));
            }
            Ok(tr)
        }
    }
}

/// Translate a batch status retrieve request for the given provider protocol.
pub fn translate_get_batch(
    protocol: &str,
    upstream_id: &str,
    opts: &ProviderOptions,
) -> Result<TranslatedRequest, TranslateError> {
    match protocol {
        "openai" => {
            if !is_safe_path_id(upstream_id) {
                return Err(TranslateError::Invalid(String::from(
                    "invalid OpenAI upstream batch id",
                )));
            }
            Ok(TranslatedRequest {
                method: "GET",
                path: format!("/v1/batches/{upstream_id}"),
                headers: Vec::new(),
                body: Vec::new(),
            })
        }
        "anthropic" => {
            if !is_safe_path_id(upstream_id) {
                return Err(TranslateError::Invalid(String::from(
                    "invalid Anthropic upstream batch id",
                )));
            }
            Ok(TranslatedRequest {
                method: "GET",
                path: format!("/v1/messages/batches/{upstream_id}"),
                headers: vec![("anthropic-version", opts.anthropic_version().to_owned())],
                body: Vec::new(),
            })
        }
        "gemini" => {
            let ver = opts.gemini_api_version();
            let path = if upstream_id.starts_with("batches/") {
                if !is_safe_gemini_resource(upstream_id, "batches/") {
                    return Err(TranslateError::Invalid(String::from(
                        "invalid Gemini upstream batch resource name",
                    )));
                }
                format!("/{ver}/{upstream_id}")
            } else {
                if !is_safe_path_id(upstream_id) || upstream_id.contains(':') {
                    return Err(TranslateError::Invalid(String::from(
                        "invalid Gemini upstream batch id",
                    )));
                }
                format!("/{ver}/batches/{upstream_id}")
            };
            Ok(TranslatedRequest {
                method: "GET",
                path,
                headers: Vec::new(),
                body: Vec::new(),
            })
        }
        "bedrock" => {
            if upstream_id.is_empty()
                || matches!(upstream_id, "." | "..")
                || upstream_id
                    .bytes()
                    .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
            {
                return Err(TranslateError::Invalid(String::from(
                    "invalid Bedrock upstream job id",
                )));
            }
            Ok(TranslatedRequest {
                method: "GET",
                path: format!(
                    "/model-invocation-job/{}",
                    percent_encode_unreserved(upstream_id)
                ),
                headers: Vec::new(),
                body: Vec::new(),
            })
        }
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
        "openai" => {
            if !is_safe_path_id(upstream_id) {
                return Err(TranslateError::Invalid(String::from(
                    "invalid OpenAI upstream batch id",
                )));
            }
            Ok(TranslatedRequest {
                method: "POST",
                path: format!("/v1/batches/{upstream_id}/cancel"),
                headers: Vec::new(),
                body: Vec::new(),
            })
        }
        "anthropic" => {
            if !is_safe_path_id(upstream_id) {
                return Err(TranslateError::Invalid(String::from(
                    "invalid Anthropic upstream batch id",
                )));
            }
            Ok(TranslatedRequest {
                method: "POST",
                path: format!("/v1/messages/batches/{upstream_id}/cancel"),
                headers: vec![("anthropic-version", opts.anthropic_version().to_owned())],
                body: Vec::new(),
            })
        }
        "gemini" => {
            let ver = opts.gemini_api_version();
            let path = if upstream_id.starts_with("batches/") {
                if !is_safe_gemini_resource(upstream_id, "batches/") {
                    return Err(TranslateError::Invalid(String::from(
                        "invalid Gemini upstream batch resource name",
                    )));
                }
                format!("/{ver}/{upstream_id}:cancel")
            } else {
                if !is_safe_path_id(upstream_id) || upstream_id.contains(':') {
                    return Err(TranslateError::Invalid(String::from(
                        "invalid Gemini upstream batch id",
                    )));
                }
                format!("/{ver}/batches/{upstream_id}:cancel")
            };
            Ok(TranslatedRequest {
                method: "POST",
                path,
                headers: vec![("content-type", String::from("application/json"))],
                body: b"{}".to_vec(),
            })
        }
        "bedrock" => {
            if upstream_id.is_empty()
                || matches!(upstream_id, "." | "..")
                || upstream_id
                    .bytes()
                    .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
            {
                return Err(TranslateError::Invalid(String::from(
                    "invalid Bedrock upstream job id",
                )));
            }
            Ok(TranslatedRequest {
                method: "POST",
                path: format!(
                    "/model-invocation-job/{}/stop",
                    percent_encode_unreserved(upstream_id)
                ),
                headers: Vec::new(),
                body: Vec::new(),
            })
        }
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
                if batch.output_file_id.as_deref() == Some(eid) {
                    return Err(String::from(
                        "OpenAI Batch response returned identical `output_file_id` and `error_file_id`",
                    ));
                }
            }
            let upstream_id = batch.id.clone();
            ctx.busbar_batch_id.clone_into(&mut batch.id);
            ctx.input_file_id.clone_into(&mut batch.input_file_id);
            ctx.endpoint.clone_into(&mut batch.endpoint);
            ctx.completion_window
                .clone_into(&mut batch.completion_window);
            if let Some(m) = batch.model.as_mut() {
                truncate_utf8(m, 256);
            } else {
                batch.model = ctx.model.map(str::to_owned);
            }
            if let Some(meta) = batch.metadata.as_ref() {
                let bad_meta = meta.len() > 16
                    || meta
                        .iter()
                        .any(|(k, v)| k.is_empty() || k.len() > 64 || v.len() > 512)
                    || json::to_vec(meta).map_or(usize::MAX, |b| b.len()) > 16 * 1024;
                if bad_meta {
                    return Err(String::from(
                        "OpenAI Batch response contained invalid or oversized `metadata`",
                    ));
                }
            } else {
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
struct TextChoice {
    text: String,
    index: u32,
    logprobs: Option<()>,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct TextCompletionBody<'a> {
    id: String,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [TextChoice; 1],
    usage: ChatUsage,
}

#[derive(Serialize)]
struct ResponseTextPart {
    #[serde(rename = "type")]
    ptype: &'static str,
    text: String,
    annotations: [(); 0],
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponsesOutputItem {
    Message {
        id: String,
        status: &'static str,
        role: &'static str,
        content: [ResponseTextPart; 1],
    },
    FunctionCall {
        id: String,
        call_id: String,
        name: String,
        arguments: String,
        status: &'static str,
    },
}

#[derive(Serialize)]
struct IncompleteDetails {
    reason: &'static str,
}

#[derive(Serialize)]
struct ResponsesBody<'a> {
    id: String,
    object: &'static str,
    created_at: u64,
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    incomplete_details: Option<IncompleteDetails>,
    model: &'a str,
    output: Vec<ResponsesOutputItem>,
    usage: BatchUsage,
}

#[derive(Serialize)]
#[serde(untagged)]
enum EndpointOutputBody<'a> {
    Chat(ChatCompletionBody<'a>),
    Text(TextCompletionBody<'a>),
    Responses(ResponsesBody<'a>),
}

#[derive(Serialize)]
struct TypedBatchOutputResponse<'a> {
    status_code: u16,
    request_id: &'a str,
    body: EndpointOutputBody<'a>,
}

#[derive(Serialize)]
struct TypedBatchOutputLine<'a> {
    id: String,
    custom_id: String,
    response: Option<TypedBatchOutputResponse<'a>>,
    error: Option<BatchOutputError>,
}

struct SuccessLineArgs<'a> {
    idx: usize,
    custom_id: String,
    endpoint: &'a str,
    req_id: &'a str,
    created_at: u64,
    model: &'a str,
    content_text: String,
    tool_calls: Vec<OpenAIToolCall>,
    finish_reason: &'static str,
    in_tok: u64,
    out_tok: u64,
    cached_tok: u64,
    reasoning_tok: u64,
}

fn push_success_output_line(
    out: &mut Vec<u8>,
    max_output_bytes: usize,
    args: SuccessLineArgs<'_>,
) -> Result<(), ResultsError> {
    let total_tokens = args.in_tok.saturating_add(args.out_tok);
    let body = match args.endpoint {
        "/v1/completions" => EndpointOutputBody::Text(TextCompletionBody {
            id: format!("cmpl-{}", args.req_id),
            object: "text_completion",
            created: args.created_at,
            model: args.model,
            choices: [TextChoice {
                text: args.content_text,
                index: 0,
                logprobs: None,
                finish_reason: args.finish_reason,
            }],
            usage: ChatUsage {
                prompt_tokens: args.in_tok,
                completion_tokens: args.out_tok,
                total_tokens,
            },
        }),
        "/v1/responses" => {
            let mut output = Vec::with_capacity(1 + args.tool_calls.len());
            if !args.content_text.is_empty() || args.tool_calls.is_empty() {
                output.push(ResponsesOutputItem::Message {
                    id: format!("msg_{}", args.req_id),
                    status: "completed",
                    role: "assistant",
                    content: [ResponseTextPart {
                        ptype: "output_text",
                        text: args.content_text,
                        annotations: [],
                    }],
                });
            }
            for tc in args.tool_calls {
                output.push(ResponsesOutputItem::FunctionCall {
                    id: format!("fc_{}", tc.id),
                    call_id: tc.id,
                    name: tc.function.name,
                    arguments: tc.function.arguments,
                    status: "completed",
                });
            }
            let (resp_status, incomplete_details) = match args.finish_reason {
                "length" => (
                    "incomplete",
                    Some(IncompleteDetails {
                        reason: "max_output_tokens",
                    }),
                ),
                "content_filter" => (
                    "incomplete",
                    Some(IncompleteDetails {
                        reason: "content_filter",
                    }),
                ),
                _ => ("completed", None),
            };
            EndpointOutputBody::Responses(ResponsesBody {
                id: format!("resp_{}", args.req_id),
                object: "response",
                created_at: args.created_at,
                status: resp_status,
                incomplete_details,
                model: args.model,
                output,
                usage: BatchUsage {
                    input_tokens: args.in_tok,
                    input_tokens_details: InputTokensDetails {
                        cached_tokens: args.cached_tok,
                    },
                    output_tokens: args.out_tok,
                    output_tokens_details: OutputTokensDetails {
                        reasoning_tokens: args.reasoning_tok,
                    },
                    total_tokens,
                },
            })
        }
        _ => {
            let content = if args.content_text.is_empty() && !args.tool_calls.is_empty() {
                None
            } else {
                Some(args.content_text)
            };
            EndpointOutputBody::Chat(ChatCompletionBody {
                id: format!("chatcmpl-{}", args.req_id),
                object: "chat.completion",
                created: args.created_at,
                model: args.model,
                choices: [ChatChoice {
                    index: 0,
                    message: ChatMessage {
                        role: "assistant",
                        content,
                        tool_calls: args.tool_calls,
                    },
                    finish_reason: args.finish_reason,
                }],
                usage: ChatUsage {
                    prompt_tokens: args.in_tok,
                    completion_tokens: args.out_tok,
                    total_tokens,
                },
            })
        }
    };

    let out_line = TypedBatchOutputLine {
        id: format!("batch_req_{}", args.idx),
        custom_id: args.custom_id,
        response: Some(TypedBatchOutputResponse {
            status_code: 200,
            request_id: args.req_id,
            body,
        }),
        error: None,
    };
    let encoded = json::to_vec(&out_line)
        .map_err(|_| ResultsError::Malformed(String::from("failed to encode output line")))?;
    if out.len().saturating_add(encoded.len()).saturating_add(1) > max_output_bytes {
        return Err(ResultsError::OutputLimitExceeded);
    }
    out.extend_from_slice(&encoded);
    out.push(b'\n');
    Ok(())
}

fn push_error_output_line(
    out: &mut Vec<u8>,
    max_output_bytes: usize,
    idx: usize,
    custom_id: String,
    code: String,
    message: String,
) -> Result<(), ResultsError> {
    let err_line = TypedBatchOutputLine {
        id: format!("batch_req_{idx}"),
        custom_id,
        response: None,
        error: Some(BatchOutputError { code, message }),
    };
    let encoded = json::to_vec(&err_line)
        .map_err(|_| ResultsError::Malformed(String::from("failed to encode error line")))?;
    if out.len().saturating_add(encoded.len()).saturating_add(1) > max_output_bytes {
        return Err(ResultsError::OutputLimitExceeded);
    }
    out.extend_from_slice(&encoded);
    out.push(b'\n');
    Ok(())
}

/// Translate Anthropic Message Batches `results_url` JSONL into OpenAI `BatchRequestOutput` JSONL.
/// Returns `(output_jsonl_bytes, error_jsonl_bytes, aggregated_usage)`.
pub fn translate_anthropic_results_jsonl(
    raw_jsonl: &[u8],
    default_model: &str,
) -> Result<(Vec<u8>, Vec<u8>, BatchUsage), String> {
    let limits = ResultsLimits {
        max_output_bytes: OPENAI_MAX_FILE_BYTES,
        max_lines: DEFAULT_MAX_REQUESTS_PER_BATCH,
    };
    let (ok_out, err_out, usage, _, _) = translate_anthropic_results_inner(
        raw_jsonl,
        default_model,
        "/v1/chat/completions",
        0,
        true,
        true,
        limits,
    )
    .map_err(ResultsError::into_message)?;
    Ok((ok_out, err_out, usage))
}

/// Translate Anthropic Message Batches `results_url` JSONL into only the requested projection
/// (`output` or `error` JSONL) along with aggregated token usage, `cache_write` tokens, and `succeeded_count`.
/// Usage is aggregated only when `is_error_projection` is `false`.
pub(crate) fn translate_anthropic_results_projection(
    raw_jsonl: &[u8],
    default_model: &str,
    endpoint: &str,
    created_at: u64,
    is_error_projection: bool,
    limits: ResultsLimits,
) -> Result<(Vec<u8>, BatchUsage, u64, u64), ResultsError> {
    let (ok_out, err_out, usage, cache_write, succeeded_count) = translate_anthropic_results_inner(
        raw_jsonl,
        default_model,
        endpoint,
        created_at,
        !is_error_projection,
        is_error_projection,
        limits,
    )?;
    if is_error_projection {
        Ok((err_out, usage, cache_write, succeeded_count))
    } else {
        Ok((ok_out, usage, cache_write, succeeded_count))
    }
}

/// Validate Anthropic results JSONL and aggregate usage without allocating or serializing output lines.
pub(crate) fn aggregate_anthropic_results_usage(
    raw_jsonl: &[u8],
    max_lines: usize,
) -> Result<(BatchUsage, u64, u64), String> {
    #[derive(Deserialize)]
    struct UsageMessage {
        #[serde(default)]
        usage: Option<AnthUsage>,
    }
    #[derive(Deserialize)]
    struct UsageResult {
        #[serde(default, rename = "type")]
        rtype: Option<String>,
        #[serde(default)]
        message: Option<UsageMessage>,
    }
    #[derive(Deserialize)]
    struct UsageLine {
        #[serde(default)]
        custom_id: Option<String>,
        #[serde(default)]
        result: Option<UsageResult>,
    }

    let text = std::str::from_utf8(raw_jsonl)
        .map_err(|_| String::from("Anthropic results JSONL is not valid UTF-8"))?;
    let mut total_usage = BatchUsage::default();
    let mut total_cache_write = 0u64;
    let mut succeeded_count = 0u64;
    let mut total_lines = 0usize;

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if total_lines >= max_lines {
            return Err(String::from(
                "Anthropic results JSONL exceeds max_requests_per_batch",
            ));
        }
        total_lines += 1;
        let parsed: UsageLine = json::parse_str(trimmed)
            .map_err(|e| format!("invalid Anthropic result JSONL on line {}: {e}", idx + 1))?;
        let Some(cid) = parsed.custom_id.as_deref() else {
            return Err(format!(
                "Anthropic result line {} missing `custom_id`",
                idx + 1
            ));
        };
        if cid.is_empty() {
            return Err(format!(
                "Anthropic result line {} has empty `custom_id`",
                idx + 1
            ));
        }
        let Some(result) = parsed.result else {
            return Err(format!(
                "Anthropic result line {} missing `result`",
                idx + 1
            ));
        };
        let rtype = result
            .rtype
            .as_deref()
            .ok_or_else(|| format!("Anthropic result line {} missing `result.type`", idx + 1))?;
        match rtype {
            "succeeded" => {
                let Some(msg) = result.message else {
                    return Err(format!(
                        "Anthropic succeeded line {} missing `result.message`",
                        idx + 1
                    ));
                };
                succeeded_count = succeeded_count.saturating_add(1);
                if let Some(usage) = msg.usage.as_ref() {
                    accumulate_anthropic_usage(usage, &mut total_usage, &mut total_cache_write);
                }
            }
            "errored" | "canceled" | "expired" => {}
            other => {
                return Err(format!(
                    "Anthropic result line {} has unknown `result.type` `{other}`",
                    idx + 1
                ));
            }
        }
    }

    Ok((total_usage, total_cache_write, succeeded_count))
}

fn accumulate_anthropic_usage(
    usage: &AnthUsage,
    total_usage: &mut BatchUsage,
    total_cache_write: &mut u64,
) -> (u64, u64) {
    let total_in_tok = usage
        .input_tokens
        .saturating_add(usage.cache_read_input_tokens)
        .saturating_add(usage.cache_creation_input_tokens);
    total_usage.input_tokens = total_usage.input_tokens.saturating_add(total_in_tok);
    total_usage.output_tokens = total_usage
        .output_tokens
        .saturating_add(usage.output_tokens);
    total_usage.input_tokens_details.cached_tokens = total_usage
        .input_tokens_details
        .cached_tokens
        .saturating_add(usage.cache_read_input_tokens);
    *total_cache_write = total_cache_write.saturating_add(usage.cache_creation_input_tokens);
    total_usage.total_tokens = total_usage
        .input_tokens
        .saturating_add(total_usage.output_tokens);
    (total_in_tok, usage.output_tokens)
}

#[derive(Default)]
struct AnthFoldedContent {
    content_text: String,
    tool_calls: Vec<OpenAIToolCall>,
}

struct AnthParsedMessage {
    id: Option<String>,
    model: Option<String>,
    content: AnthFoldedContent,
    stop_reason: Option<String>,
    usage: Option<AnthUsage>,
}

struct AnthParsedResult {
    rtype: Option<String>,
    message: Option<AnthParsedMessage>,
    error: Option<AnthErrorWrap>,
}

struct AnthParsedLine {
    custom_id: Option<String>,
    result: Option<AnthParsedResult>,
}

struct AnthBlockSeed<'b> {
    line_idx: usize,
    block_idx: usize,
    folded: &'b mut AnthFoldedContent,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for AnthBlockSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_map(AnthBlockVisitor {
            line_idx: self.line_idx,
            block_idx: self.block_idx,
            folded: self.folded,
            budget: self.budget,
        })
    }
}

struct AnthBlockVisitor<'b> {
    line_idx: usize,
    block_idx: usize,
    folded: &'b mut AnthFoldedContent,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for AnthBlockVisitor<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an Anthropic content block object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut btype = None::<String>;
        let mut text = None::<String>;
        let mut id = None::<String>;
        let mut name = None::<String>;
        let mut input = None::<&'de RawValue>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected Anthropic content block object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "type" => btype = map.next_value()?,
                "text" => text = map.next_value()?,
                "id" => id = map.next_value()?,
                "name" => name = map.next_value()?,
                "input" => input = map.next_value()?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        if btype.as_deref() == Some("tool_use") {
            let fn_name = name.filter(|s| !s.is_empty()).ok_or_else(|| {
                de::Error::custom("Anthropic tool_use block missing non-empty `name`")
            })?;
            let call_id = id
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("call_{}_{}", self.line_idx, self.block_idx));
            let args = input.map_or("{}", RawValue::get);
            if !spend_tool_call_budget(&call_id, &fn_name, args, self.budget) {
                return Err(de::Error::custom("output limit exceeded"));
            }
            self.folded.tool_calls.push(OpenAIToolCall {
                id: call_id,
                kind: "function",
                function: OpenAIToolCallFn {
                    name: fn_name,
                    arguments: args.to_owned(),
                },
            });
        } else if matches!(btype.as_deref(), None | Some("text")) {
            if let Some(t) = text {
                if !push_text_budgeted(&mut self.folded.content_text, &t, self.budget) {
                    return Err(de::Error::custom("output limit exceeded"));
                }
            }
        }
        Ok(())
    }
}

struct AnthContentSeed<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for AnthContentSeed<'_> {
    type Value = AnthFoldedContent;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(AnthContentVisitor {
            line_idx: self.line_idx,
            budget: self.budget,
        })
    }
}

struct AnthContentVisitor<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for AnthContentVisitor<'_> {
    type Value = AnthFoldedContent;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a sequence of Anthropic content blocks")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut folded = AnthFoldedContent::default();
        let mut block_idx = 0usize;
        while seq
            .next_element_seed(AnthBlockSeed {
                line_idx: self.line_idx,
                block_idx,
                folded: &mut folded,
                budget: &mut *self.budget,
            })?
            .is_some()
        {
            block_idx = block_idx.saturating_add(1);
        }
        Ok(folded)
    }
}

struct AnthMessageSeed<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for AnthMessageSeed<'_> {
    type Value = AnthParsedMessage;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(AnthMessageVisitor {
            line_idx: self.line_idx,
            budget: self.budget,
        })
    }
}

struct AnthMessageVisitor<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for AnthMessageVisitor<'_> {
    type Value = AnthParsedMessage;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an Anthropic message object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut id = None::<String>;
        let mut model = None::<String>;
        let mut content = AnthFoldedContent::default();
        let mut stop_reason = None::<String>;
        let mut usage = None::<AnthUsage>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected Anthropic message object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "id" => id = map.next_value()?,
                "model" => model = map.next_value()?,
                "content" => {
                    content = map.next_value_seed(AnthContentSeed {
                        line_idx: self.line_idx,
                        budget: &mut *self.budget,
                    })?;
                }
                "stop_reason" => stop_reason = map.next_value()?,
                "usage" => usage = map.next_value()?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        Ok(AnthParsedMessage {
            id,
            model,
            content,
            stop_reason,
            usage,
        })
    }
}

struct AnthResultSeed<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for AnthResultSeed<'_> {
    type Value = AnthParsedResult;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(AnthResultVisitor {
            line_idx: self.line_idx,
            budget: self.budget,
        })
    }
}

struct AnthResultVisitor<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for AnthResultVisitor<'_> {
    type Value = AnthParsedResult;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an Anthropic result object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut rtype = None::<String>;
        let mut message = None::<AnthParsedMessage>;
        let mut error = None::<AnthErrorWrap>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected Anthropic result object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "type" => rtype = map.next_value()?,
                "message" => {
                    if matches!(rtype.as_deref(), Some("errored" | "canceled" | "expired")) {
                        map.next_value::<IgnoredAny>()?;
                    } else {
                        message = map.next_value_seed(OptSeed(AnthMessageSeed {
                            line_idx: self.line_idx,
                            budget: &mut *self.budget,
                        }))?;
                    }
                }
                "error" => error = map.next_value()?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        Ok(AnthParsedResult {
            rtype,
            message,
            error,
        })
    }
}

struct AnthResultLineSeed<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for AnthResultLineSeed<'_> {
    type Value = AnthParsedLine;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(AnthResultLineVisitor {
            line_idx: self.line_idx,
            budget: self.budget,
        })
    }
}

struct AnthResultLineVisitor<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for AnthResultLineVisitor<'_> {
    type Value = AnthParsedLine;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an Anthropic batch result JSONL object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut custom_id = None::<String>;
        let mut result = None::<AnthParsedResult>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected Anthropic result object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "custom_id" => custom_id = map.next_value()?,
                "result" => {
                    result = map.next_value_seed(OptSeed(AnthResultSeed {
                        line_idx: self.line_idx,
                        budget: &mut *self.budget,
                    }))?;
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        Ok(AnthParsedLine { custom_id, result })
    }
}

fn parse_anthropic_result_line(
    trimmed: &str,
    idx: usize,
    remaining_bytes: usize,
) -> Result<AnthParsedLine, ResultsError> {
    if json::exceeds_max_depth(trimmed.as_bytes(), json::MAX_JSON_DEPTH) {
        return Err(ResultsError::Malformed(format!(
            "Anthropic result line {} exceeds maximum JSON depth",
            idx + 1
        )));
    }
    let mut budget = ByteBudget::new(remaining_bytes);
    let mut de = json::Deserializer::from_str(trimmed);
    de.disable_recursion_limit();
    let parsed = match (AnthResultLineSeed {
        line_idx: idx,
        budget: &mut budget,
    })
    .deserialize(&mut de)
    {
        Ok(p) => p,
        Err(e) => {
            if budget.exceeded {
                return Err(ResultsError::OutputLimitExceeded);
            }
            return Err(ResultsError::Malformed(format!(
                "invalid Anthropic result JSONL on line {}: {e}",
                idx + 1
            )));
        }
    };
    de.end().map_err(|e| {
        ResultsError::Malformed(format!(
            "invalid Anthropic result JSONL on line {}: {e}",
            idx + 1
        ))
    })?;
    Ok(parsed)
}

fn deser_null_default_u64<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    Ok(Option::<u64>::deserialize(d)?.unwrap_or(0))
}

#[derive(Deserialize)]
struct AnthUsage {
    #[serde(default, deserialize_with = "deser_null_default_u64")]
    input_tokens: u64,
    #[serde(default, deserialize_with = "deser_null_default_u64")]
    output_tokens: u64,
    #[serde(default, deserialize_with = "deser_null_default_u64")]
    cache_read_input_tokens: u64,
    #[serde(default, deserialize_with = "deser_null_default_u64")]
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

type TranslatedResults = (Vec<u8>, Vec<u8>, BatchUsage, u64, u64);

fn translate_anthropic_results_inner(
    raw_jsonl: &[u8],
    default_model: &str,
    endpoint: &str,
    created_at: u64,
    build_ok: bool,
    build_err: bool,
    limits: ResultsLimits,
) -> Result<TranslatedResults, ResultsError> {
    #[derive(Deserialize)]
    struct AnthResultErrOnly {
        #[serde(default, rename = "type")]
        rtype: Option<String>,
        #[serde(default)]
        message: Option<IgnoredAny>,
        #[serde(default)]
        error: Option<AnthErrorWrap>,
    }
    #[derive(Deserialize)]
    struct AnthResultLineErrOnly {
        #[serde(default)]
        custom_id: Option<String>,
        #[serde(default)]
        result: Option<AnthResultErrOnly>,
    }

    let text = std::str::from_utf8(raw_jsonl).map_err(|_| {
        ResultsError::Malformed(String::from("Anthropic results JSONL is not valid UTF-8"))
    })?;
    let mut ok_out = if build_ok {
        Vec::with_capacity(raw_jsonl.len().min(limits.max_output_bytes))
    } else {
        Vec::new()
    };
    let mut err_out = if build_err {
        Vec::with_capacity((raw_jsonl.len() / 8 + 64).min(limits.max_output_bytes))
    } else {
        Vec::new()
    };
    let mut total_usage = BatchUsage::default();
    let mut total_cache_write = 0u64;
    let mut succeeded_count = 0u64;
    let mut total_lines = 0usize;

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if total_lines >= limits.max_lines {
            return Err(ResultsError::LineLimitExceeded);
        }
        total_lines += 1;

        if !build_ok {
            let parsed: AnthResultLineErrOnly = json::parse_str(trimmed).map_err(|e| {
                ResultsError::Malformed(format!(
                    "invalid Anthropic result JSONL on line {}: {e}",
                    idx + 1
                ))
            })?;
            let custom_id = parsed.custom_id.filter(|s| !s.is_empty()).ok_or_else(|| {
                ResultsError::Malformed(format!(
                    "Anthropic result line {} missing non-empty `custom_id`",
                    idx + 1
                ))
            })?;
            let result = parsed.result.ok_or_else(|| {
                ResultsError::Malformed(format!(
                    "Anthropic result line {} missing `result`",
                    idx + 1
                ))
            })?;
            let rtype = result.rtype.as_deref().ok_or_else(|| {
                ResultsError::Malformed(format!(
                    "Anthropic result line {} missing `result.type`",
                    idx + 1
                ))
            })?;
            match rtype {
                "succeeded" => {
                    if result.message.is_none() {
                        return Err(ResultsError::Malformed(format!(
                            "Anthropic succeeded line {} missing `result.message`",
                            idx + 1
                        )));
                    }
                    succeeded_count = succeeded_count.saturating_add(1);
                }
                "errored" | "canceled" | "expired" => {
                    if build_err {
                        let err_wrap = result.error.as_ref();
                        let err_msg = err_wrap
                            .and_then(|e| {
                                e.error
                                    .as_ref()
                                    .and_then(|inner| inner.message.as_deref())
                                    .filter(|s| !s.is_empty())
                                    .or_else(|| e.message.as_deref().filter(|s| !s.is_empty()))
                            })
                            .unwrap_or(rtype)
                            .to_owned();
                        let err_code = err_wrap
                            .and_then(|e| {
                                e.error
                                    .as_ref()
                                    .and_then(|inner| inner.etype.as_deref())
                                    .filter(|s| !s.is_empty())
                                    .or_else(|| e.etype.as_deref().filter(|s| !s.is_empty()))
                            })
                            .unwrap_or(rtype)
                            .to_owned();
                        push_error_output_line(
                            &mut err_out,
                            limits.max_output_bytes,
                            idx,
                            custom_id,
                            err_code,
                            err_msg,
                        )?;
                    }
                }
                other => {
                    return Err(ResultsError::Malformed(format!(
                        "Anthropic result line {} has unknown `result.type` `{other}`",
                        idx + 1
                    )));
                }
            }
            continue;
        }

        let parsed = parse_anthropic_result_line(
            trimmed,
            idx,
            limits.max_output_bytes.saturating_sub(ok_out.len()),
        )?;
        let custom_id = parsed.custom_id.filter(|s| !s.is_empty()).ok_or_else(|| {
            ResultsError::Malformed(format!(
                "Anthropic result line {} missing non-empty `custom_id`",
                idx + 1
            ))
        })?;
        let result = parsed.result.ok_or_else(|| {
            ResultsError::Malformed(format!(
                "Anthropic result line {} missing `result`",
                idx + 1
            ))
        })?;
        let rtype = result.rtype.as_deref().ok_or_else(|| {
            ResultsError::Malformed(format!(
                "Anthropic result line {} missing `result.type`",
                idx + 1
            ))
        })?;

        match rtype {
            "succeeded" => {
                let Some(msg) = result.message else {
                    return Err(ResultsError::Malformed(format!(
                        "Anthropic succeeded line {} missing `result.message`",
                        idx + 1
                    )));
                };
                succeeded_count = succeeded_count.saturating_add(1);
                let (total_in_tok, out_tok, cached_tok) =
                    msg.usage.as_ref().map_or((0, 0, 0), |u| {
                        let (i_tok, o_tok) =
                            accumulate_anthropic_usage(u, &mut total_usage, &mut total_cache_write);
                        (i_tok, o_tok, u.cache_read_input_tokens)
                    });
                let msg_id = msg
                    .id
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("msg_batch");
                let model_name = msg
                    .model
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or(default_model);
                let stop_reason = msg.stop_reason.as_deref();

                let content_text = msg.content.content_text;
                let tool_calls = msg.content.tool_calls;
                let finish_reason = match stop_reason {
                    Some("max_tokens" | "model_context_window_exceeded") => "length",
                    Some("tool_use") => "tool_calls",
                    Some("refusal") => "content_filter",
                    None if !tool_calls.is_empty() => "tool_calls",
                    _ => "stop",
                };
                push_success_output_line(
                    &mut ok_out,
                    limits.max_output_bytes,
                    SuccessLineArgs {
                        idx,
                        custom_id,
                        endpoint,
                        req_id: msg_id,
                        created_at,
                        model: model_name,
                        content_text,
                        tool_calls,
                        finish_reason,
                        in_tok: total_in_tok,
                        out_tok,
                        cached_tok,
                        reasoning_tok: 0,
                    },
                )?;
            }
            "errored" | "canceled" | "expired" => {
                if build_err {
                    let err_wrap = result.error.as_ref();
                    let err_msg = err_wrap
                        .and_then(|e| {
                            e.error
                                .as_ref()
                                .and_then(|inner| inner.message.as_deref())
                                .filter(|s| !s.is_empty())
                                .or_else(|| e.message.as_deref().filter(|s| !s.is_empty()))
                        })
                        .unwrap_or(rtype)
                        .to_owned();
                    let err_code = err_wrap
                        .and_then(|e| {
                            e.error
                                .as_ref()
                                .and_then(|inner| inner.etype.as_deref())
                                .filter(|s| !s.is_empty())
                                .or_else(|| e.etype.as_deref().filter(|s| !s.is_empty()))
                        })
                        .unwrap_or(rtype)
                        .to_owned();
                    push_error_output_line(
                        &mut err_out,
                        limits.max_output_bytes,
                        idx,
                        custom_id,
                        err_code,
                        err_msg,
                    )?;
                }
            }
            other => {
                return Err(ResultsError::Malformed(format!(
                    "Anthropic result line {} has unknown `result.type` `{other}`",
                    idx + 1
                )));
            }
        }
    }

    Ok((
        ok_out,
        err_out,
        total_usage,
        total_cache_write,
        succeeded_count,
    ))
}

pub(crate) fn is_supported_text_endpoint(endpoint: &str) -> bool {
    matches!(
        endpoint,
        "/v1/chat/completions" | "/v1/completions" | "/v1/responses"
    )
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

fn build_anthropic_requests(
    default_model: &str,
    items: &[BatchInputLine],
) -> Result<Vec<AnthItem>, String> {
    if items.is_empty() {
        return Err(String::from(
            "Anthropic batch requires at least one request item",
        ));
    }
    let mut requests = Vec::with_capacity(items.len());
    for item in items {
        if !(1..=64).contains(&item.custom_id.len())
            || !item
                .custom_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(format!(
                "Anthropic custom_id `{}` must match ^[a-zA-Z0-9_-]{{1,64}}$",
                item.custom_id
            ));
        }
        let model = item
            .body
            .get("model")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(default_model)
            .to_owned();
        let max_tokens = read_max_output_tokens(&item.body).unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS);
        let temperature = item.body.get("temperature").and_then(|v| v.as_f64());

        let (system_parts, raw_turns) = extract_openai_chat_parts(&item.body);
        let mut messages: Vec<AnthMsg> = Vec::with_capacity(raw_turns.len());
        for (role, content) in raw_turns {
            if content.is_empty() {
                return Err(String::from("Anthropic message content must not be empty"));
            }
            if let Some(last) = messages.last_mut().filter(|m| m.role == role) {
                last.content.push_str("\n\n");
                last.content.push_str(&content);
            } else {
                messages.push(AnthMsg { role, content });
            }
        }
        if messages.first().is_none_or(|m| m.role != "user") {
            return Err(String::from(
                "Anthropic messages must be non-empty and start with role `user`",
            ));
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
    Ok(requests)
}

/// Validate Anthropic inline batch items before emitting durable `WORK_OPEN`.
pub(crate) fn validate_anthropic_items(
    default_model: &str,
    items: &[BatchInputLine],
) -> Result<(), String> {
    build_anthropic_requests(default_model, items).map(drop)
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
            let Some(obj) = m.as_object() else {
                continue;
            };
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
    max_file_bytes: usize,
) -> Result<TranslatedRequest, TranslateError> {
    if !is_supported_text_endpoint(endpoint) {
        return Err(TranslateError::Invalid(format!(
            "endpoint `{endpoint}` is not supported for provider `anthropic`"
        )));
    }
    #[derive(Serialize)]
    struct AnthReq {
        requests: Vec<AnthItem>,
    }

    let requests =
        build_anthropic_requests(default_model, items).map_err(TranslateError::Invalid)?;
    let body = json::to_vec(&AnthReq { requests }).map_err(|_| {
        TranslateError::Invalid(String::from(
            "failed to encode Anthropic Message Batches payload",
        ))
    })?;
    if body.len() > max_file_bytes {
        return Err(TranslateError::TooLarge(String::from(
            "translated Anthropic batch payload exceeds max_file_bytes",
        )));
    }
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
        other => {
            return Err(format!(
                "unknown Anthropic batch processing_status `{other}`"
            ));
        }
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

struct OptStrSeed;

impl<'de> DeserializeSeed<'de> for OptStrSeed {
    type Value = Option<String>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(OptStrVisitor)
    }
}

struct OptStrVisitor;

impl<'de> Visitor<'de> for OptStrVisitor {
    type Value = Option<String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Some(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
        Ok(Some(v))
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        OptStrSeed.deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

struct OptPosU64Seed;

impl<'de> DeserializeSeed<'de> for OptPosU64Seed {
    type Value = Option<u64>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(OptPosU64Visitor)
    }
}

struct OptPosU64Visitor;

impl<'de> Visitor<'de> for OptPosU64Visitor {
    type Value = Option<u64>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
        Ok((v > 0).then_some(v))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> {
        Ok(f64_to_pos_u64(v))
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        OptPosU64Seed.deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        match map.next_key_seed(CowKeySeed)? {
            None => Ok(None),
            Some(CowKeyToken::NumberToken) => {
                let lexeme = map.next_value_seed(CowLiteralKeySeed)?;
                if let Ok(v) = lexeme.parse::<u64>() {
                    Ok((v > 0).then_some(v))
                } else {
                    Ok(lexeme.parse::<f64>().ok().and_then(f64_to_pos_u64))
                }
            }
            Some(CowKeyToken::Literal(_)) => {
                map.next_value::<IgnoredAny>()?;
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(None)
            }
        }
    }
}

struct OptF64Seed;

impl<'de> DeserializeSeed<'de> for OptF64Seed {
    type Value = Option<f64>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(OptF64Visitor)
    }
}

struct OptF64Visitor;

impl<'de> Visitor<'de> for OptF64Visitor {
    type Value = Option<f64>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Some(v as f64))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
        Ok(Some(v as f64))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> {
        Ok(v.is_finite().then_some(v))
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        OptF64Seed.deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        match map.next_key_seed(CowKeySeed)? {
            None => Ok(None),
            Some(CowKeyToken::NumberToken) => {
                let lexeme = map.next_value_seed(CowLiteralKeySeed)?;
                Ok(lexeme.parse::<f64>().ok().filter(|f| f.is_finite()))
            }
            Some(CowKeyToken::Literal(_)) => {
                map.next_value::<IgnoredAny>()?;
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(None)
            }
        }
    }
}

struct ContentPartSeed;

impl<'de> DeserializeSeed<'de> for ContentPartSeed {
    type Value = Option<String>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(ContentPartVisitor)
    }
}

struct ContentPartVisitor;

impl<'de> Visitor<'de> for ContentPartVisitor {
    type Value = Option<String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a content part string or object")
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Some(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
        Ok(Some(v))
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        ContentPartSeed.deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PartType {
            AbsentOrNull,
            Text,
            Other,
        }
        struct PartTypeSeed;
        impl<'de> DeserializeSeed<'de> for PartTypeSeed {
            type Value = PartType;
            fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
                struct PartTypeVisitor;
                impl<'de> Visitor<'de> for PartTypeVisitor {
                    type Value = PartType;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("any JSON value")
                    }
                    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                        if matches!(v, "text" | "input_text" | "output_text") {
                            Ok(PartType::Text)
                        } else {
                            Ok(PartType::Other)
                        }
                    }
                    fn visit_unit<E>(self) -> Result<Self::Value, E> {
                        Ok(PartType::AbsentOrNull)
                    }
                    fn visit_none<E>(self) -> Result<Self::Value, E> {
                        Ok(PartType::AbsentOrNull)
                    }
                    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                        Ok(PartType::Other)
                    }
                    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                        Ok(PartType::Other)
                    }
                    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                        Ok(PartType::Other)
                    }
                    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                        Ok(PartType::Other)
                    }
                    fn visit_seq<S: SeqAccess<'de>>(
                        self,
                        mut seq: S,
                    ) -> Result<Self::Value, S::Error> {
                        while seq.next_element::<IgnoredAny>()?.is_some() {}
                        Ok(PartType::Other)
                    }
                    fn visit_map<M: MapAccess<'de>>(
                        self,
                        mut map: M,
                    ) -> Result<Self::Value, M::Error> {
                        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                        Ok(PartType::Other)
                    }
                }
                d.deserialize_any(PartTypeVisitor)
            }
        }

        let mut ptype = PartType::AbsentOrNull;
        let mut text = None::<String>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => return Ok(None),
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Ok(None);
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "type" => {
                    ptype = map.next_value_seed(PartTypeSeed)?;
                }
                "text" if ptype != PartType::Other => {
                    text = map.next_value_seed(OptStrSeed)?;
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        if ptype != PartType::Other {
            Ok(text)
        } else {
            Ok(None)
        }
    }
}

struct ContentExtractSeed<'b> {
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for ContentExtractSeed<'_> {
    type Value = String;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(ContentExtractVisitor {
            budget: self.budget,
        })
    }
}

struct ContentExtractVisitor<'b> {
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for ContentExtractVisitor<'_> {
    type Value = String;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("message content")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        let mut out = String::new();
        if !push_text_budgeted(&mut out, v, self.budget) {
            return Err(de::Error::custom("translated Gemini JSONL too large"));
        }
        Ok(out)
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        self.visit_str(&v)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(String::new())
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(String::new())
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(String::new())
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(String::new())
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(String::new())
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(String::new())
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        ContentExtractSeed {
            budget: self.budget,
        }
        .deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut out = String::new();
        while let Some(part) = seq.next_element_seed(ContentPartSeed)? {
            if let Some(t) = part {
                if !push_text_budgeted(&mut out, &t, &mut *self.budget) {
                    return Err(de::Error::custom("translated Gemini JSONL too large"));
                }
            }
        }
        Ok(out)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(String::new())
    }
}

fn push_gem_role_slot<E: de::Error>(
    role: Option<String>,
    content: String,
    system_parts: &mut Vec<String>,
    turns: &mut Vec<(&'static str, String)>,
    budget: &mut ByteBudget,
) -> Result<(), E> {
    let role_str = role.as_deref().unwrap_or("user");
    if role_str == "system" || role_str == "developer" {
        if !content.is_empty() {
            system_parts.push(content);
        }
    } else {
        let cost = GEM_TURN_MIN_BYTES.saturating_add(usize::from(!turns.is_empty()));
        if !budget.spend(cost) {
            return Err(de::Error::custom("translated Gemini JSONL too large"));
        }
        if role_str == "assistant" {
            turns.push(("assistant", content));
        } else {
            turns.push(("user", content));
        }
    }
    Ok(())
}

struct GemMsgElemSeed<'b> {
    system_parts: &'b mut Vec<String>,
    turns: &'b mut Vec<(&'static str, String)>,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for GemMsgElemSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(GemMsgElemVisitor {
            system_parts: self.system_parts,
            turns: self.turns,
            budget: self.budget,
        })
    }
}

struct GemMsgElemVisitor<'b> {
    system_parts: &'b mut Vec<String>,
    turns: &'b mut Vec<(&'static str, String)>,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for GemMsgElemVisitor<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a message element")
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        GemMsgElemSeed {
            system_parts: self.system_parts,
            turns: self.turns,
            budget: self.budget,
        }
        .deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut role = None::<String>;
        let mut content = String::new();
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Ok(());
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "role" => role = map.next_value_seed(OptStrSeed)?,
                "content" => {
                    content = map.next_value_seed(ContentExtractSeed {
                        budget: &mut *self.budget,
                    })?;
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        push_gem_role_slot(role, content, self.system_parts, self.turns, self.budget)
    }
}

struct GemMessagesFieldSeed<'b> {
    system_parts: &'b mut Vec<String>,
    turns: &'b mut Vec<(&'static str, String)>,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for GemMessagesFieldSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(GemMessagesFieldVisitor {
            system_parts: self.system_parts,
            turns: self.turns,
            budget: self.budget,
        })
    }
}

struct GemMessagesFieldVisitor<'b> {
    system_parts: &'b mut Vec<String>,
    turns: &'b mut Vec<(&'static str, String)>,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for GemMessagesFieldVisitor<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a messages array")
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        GemMessagesFieldSeed {
            system_parts: self.system_parts,
            turns: self.turns,
            budget: self.budget,
        }
        .deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq
            .next_element_seed(GemMsgElemSeed {
                system_parts: &mut *self.system_parts,
                turns: &mut *self.turns,
                budget: &mut *self.budget,
            })?
            .is_some()
        {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(())
    }
}

struct GemInputElemSeed<'b> {
    system_parts: &'b mut Vec<String>,
    turns: &'b mut Vec<(&'static str, String)>,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for GemInputElemSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(GemInputElemVisitor {
            system_parts: self.system_parts,
            turns: self.turns,
            budget: self.budget,
        })
    }
}

struct GemInputElemVisitor<'b> {
    system_parts: &'b mut Vec<String>,
    turns: &'b mut Vec<(&'static str, String)>,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for GemInputElemVisitor<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an input array element")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<(), E> {
        let mut s = String::new();
        if !push_text_budgeted(&mut s, v, self.budget) {
            return Err(de::Error::custom("translated Gemini JSONL too large"));
        }
        let cost = GEM_TURN_MIN_BYTES.saturating_add(usize::from(!self.turns.is_empty()));
        if !self.budget.spend(cost) {
            return Err(de::Error::custom("translated Gemini JSONL too large"));
        }
        self.turns.push(("user", s));
        Ok(())
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<(), E> {
        self.visit_str(&v)
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        GemInputElemSeed {
            system_parts: self.system_parts,
            turns: self.turns,
            budget: self.budget,
        }
        .deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut has_content = false;
        let mut role = None::<String>;
        let mut content = String::new();
        let mut text = None::<String>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => return Ok(()),
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Ok(());
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "role" => role = map.next_value_seed(OptStrSeed)?,
                "content" => {
                    has_content = true;
                    content = map.next_value_seed(ContentExtractSeed {
                        budget: &mut *self.budget,
                    })?;
                }
                "text" => text = map.next_value_seed(OptStrSeed)?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        if has_content {
            push_gem_role_slot(role, content, self.system_parts, self.turns, self.budget)?;
        } else if let Some(t) = text {
            let mut s = String::new();
            if !push_text_budgeted(&mut s, &t, self.budget) {
                return Err(de::Error::custom("translated Gemini JSONL too large"));
            }
            let cost = GEM_TURN_MIN_BYTES.saturating_add(usize::from(!self.turns.is_empty()));
            if !self.budget.spend(cost) {
                return Err(de::Error::custom("translated Gemini JSONL too large"));
            }
            self.turns.push(("user", s));
        }
        Ok(())
    }
}

struct GemInputFieldSeed<'b> {
    system_parts: &'b mut Vec<String>,
    turns: &'b mut Vec<(&'static str, String)>,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for GemInputFieldSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(GemInputFieldVisitor {
            system_parts: self.system_parts,
            turns: self.turns,
            budget: self.budget,
        })
    }
}

struct GemInputFieldVisitor<'b> {
    system_parts: &'b mut Vec<String>,
    turns: &'b mut Vec<(&'static str, String)>,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for GemInputFieldVisitor<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an input string or array")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<(), E> {
        let mut s = String::new();
        if !push_text_budgeted(&mut s, v, self.budget) {
            return Err(de::Error::custom("translated Gemini JSONL too large"));
        }
        let cost = GEM_TURN_MIN_BYTES.saturating_add(usize::from(!self.turns.is_empty()));
        if !self.budget.spend(cost) {
            return Err(de::Error::custom("translated Gemini JSONL too large"));
        }
        self.turns.push(("user", s));
        Ok(())
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<(), E> {
        self.visit_str(&v)
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        GemInputFieldSeed {
            system_parts: self.system_parts,
            turns: self.turns,
            budget: self.budget,
        }
        .deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq
            .next_element_seed(GemInputElemSeed {
                system_parts: &mut *self.system_parts,
                turns: &mut *self.turns,
                budget: &mut *self.budget,
            })?
            .is_some()
        {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(())
    }
}

struct GemInputBodySeed<'b> {
    budget: &'b mut ByteBudget,
    prompt_cap: usize,
}

impl<'de> DeserializeSeed<'de> for GemInputBodySeed<'_> {
    type Value = GemGenReq;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(GemInputBodyVisitor {
            budget: self.budget,
            prompt_cap: self.prompt_cap,
        })
    }
}

struct GemInputBodyVisitor<'b> {
    budget: &'b mut ByteBudget,
    prompt_cap: usize,
}

impl<'de> Visitor<'de> for GemInputBodyVisitor<'_> {
    type Value = GemGenReq;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a batch request body object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut system_inst = None::<String>;
        let mut system_msgs = Vec::new();
        let mut turns_msgs = Vec::new();
        let mut system_input = Vec::new();
        let mut turns_input = Vec::new();
        let mut prompt = None::<String>;
        let mut max_completion_tokens = None::<u64>;
        let mut max_output_tokens = None::<u64>;
        let mut max_tokens = None::<u64>;
        let mut temperature = None::<f64>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected request body object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "instructions" => {
                    if let Some(inst) = map.next_value_seed(OptStrSeed)? {
                        if !inst.is_empty() {
                            let mut s = String::new();
                            if !push_text_budgeted(&mut s, &inst, self.budget) {
                                return Err(de::Error::custom("translated Gemini JSONL too large"));
                            }
                            system_inst = Some(s);
                        }
                    }
                }
                "messages" => {
                    map.next_value_seed(GemMessagesFieldSeed {
                        system_parts: &mut system_msgs,
                        turns: &mut turns_msgs,
                        budget: &mut *self.budget,
                    })?;
                }
                "input" => {
                    map.next_value_seed(GemInputFieldSeed {
                        system_parts: &mut system_input,
                        turns: &mut turns_input,
                        budget: &mut *self.budget,
                    })?;
                }
                "prompt" => {
                    let mut pbudget = ByteBudget::new(self.budget.remaining.min(self.prompt_cap));
                    let p = map.next_value_seed(ContentExtractSeed {
                        budget: &mut pbudget,
                    });
                    if pbudget.exceeded {
                        self.budget.exceeded = true;
                    }
                    prompt = Some(p?);
                }
                "max_completion_tokens" => {
                    max_completion_tokens = map.next_value_seed(OptPosU64Seed)?;
                }
                "max_output_tokens" => {
                    max_output_tokens = map.next_value_seed(OptPosU64Seed)?;
                }
                "max_tokens" => {
                    max_tokens = map.next_value_seed(OptPosU64Seed)?;
                }
                "temperature" => {
                    temperature = map.next_value_seed(OptF64Seed)?;
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        let mut system_parts = Vec::with_capacity(
            usize::from(system_inst.is_some()) + system_msgs.len() + system_input.len(),
        );
        if let Some(inst) = system_inst {
            system_parts.push(inst);
        }
        system_parts.extend(system_msgs);
        system_parts.extend(system_input);

        let mut turns = Vec::with_capacity(turns_msgs.len() + turns_input.len());
        turns.extend(turns_msgs);
        turns.extend(turns_input);
        if turns.is_empty() {
            turns.push(("user", prompt.unwrap_or_default()));
        }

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
        let out_cap = [max_completion_tokens, max_output_tokens, max_tokens]
            .into_iter()
            .flatten()
            .max();
        let generation_config =
            (out_cap.is_some() || temperature.is_some()).then_some(GemGenConfig {
                max_output_tokens: out_cap,
                temperature,
            });
        Ok(GemGenReq {
            system_instruction,
            contents,
            generation_config,
        })
    }
}

struct GemParsedInputLine {
    custom_id: String,
    url: String,
    request: GemGenReq,
}

struct GemInputLineSeed<'b> {
    budget: &'b mut ByteBudget,
    prompt_cap: usize,
}

impl<'de> DeserializeSeed<'de> for GemInputLineSeed<'_> {
    type Value = GemParsedInputLine;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(GemInputLineVisitor {
            budget: self.budget,
            prompt_cap: self.prompt_cap,
        })
    }
}

struct GemInputLineVisitor<'b> {
    budget: &'b mut ByteBudget,
    prompt_cap: usize,
}

impl<'de> Visitor<'de> for GemInputLineVisitor<'_> {
    type Value = GemParsedInputLine;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a batch JSONL input object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut custom_id = None::<String>;
        let mut has_method = false;
        let mut url = None::<String>;
        let mut request = None::<GemGenReq>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected batch JSONL input object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "custom_id" => {
                    if custom_id.is_some() {
                        return Err(de::Error::duplicate_field("custom_id"));
                    }
                    custom_id = Some(map.next_value()?);
                }
                "method" => {
                    if has_method {
                        return Err(de::Error::duplicate_field("method"));
                    }
                    map.next_value::<IgnoredAny>()?;
                    has_method = true;
                }
                "url" => {
                    if url.is_some() {
                        return Err(de::Error::duplicate_field("url"));
                    }
                    url = Some(map.next_value()?);
                }
                "body" => {
                    if request.is_some() {
                        return Err(de::Error::duplicate_field("body"));
                    }
                    request = Some(map.next_value_seed(GemInputBodySeed {
                        budget: &mut *self.budget,
                        prompt_cap: self.prompt_cap,
                    })?);
                }
                other => {
                    return Err(de::Error::unknown_field(
                        other,
                        &["custom_id", "method", "url", "body"],
                    ));
                }
            }
        }

        if !has_method {
            return Err(de::Error::missing_field("method"));
        }
        Ok(GemParsedInputLine {
            custom_id: custom_id.ok_or_else(|| de::Error::missing_field("custom_id"))?,
            url: url.ok_or_else(|| de::Error::missing_field("url"))?,
            request: request.ok_or_else(|| de::Error::missing_field("body"))?,
        })
    }
}

fn parse_gemini_input_line(
    trimmed: &str,
    idx: usize,
    remaining_bytes: usize,
    max_bytes: usize,
) -> Result<GemParsedInputLine, GeminiTranslateError> {
    if json::exceeds_max_depth(trimmed.as_bytes(), json::MAX_JSON_DEPTH) {
        return Err(GeminiTranslateError::Invalid(format!(
            "invalid JSONL item on line {}: JSON nesting exceeds maximum depth",
            idx + 1
        )));
    }
    let mut budget = ByteBudget::new(remaining_bytes);
    let mut de = json::Deserializer::from_str(trimmed);
    de.disable_recursion_limit();
    let parsed = match (GemInputLineSeed {
        budget: &mut budget,
        prompt_cap: max_bytes,
    })
    .deserialize(&mut de)
    {
        Ok(p) => p,
        Err(e) => {
            if budget.exceeded {
                return Err(GeminiTranslateError::TooLarge(format!(
                    "translated Gemini JSONL exceeds max_file_bytes (> {max_bytes})"
                )));
            }
            return Err(GeminiTranslateError::Invalid(format!(
                "invalid JSONL item on line {}: {e}",
                idx + 1
            )));
        }
    };
    de.end().map_err(|e| {
        GeminiTranslateError::Invalid(format!("invalid JSONL item on line {}: {e}", idx + 1))
    })?;
    Ok(parsed)
}

fn push_gemini_jsonl_line<T: Serialize>(
    out: &mut Vec<u8>,
    max_bytes: usize,
    translated: &T,
) -> Result<(), GeminiTranslateError> {
    let mut writer = BoundedVecWriter {
        out,
        max_bytes: max_bytes.saturating_sub(1),
        exceeded: false,
    };
    let res = json::to_writer(&mut writer, translated);
    let exceeded = writer.exceeded;
    if exceeded {
        return Err(GeminiTranslateError::TooLarge(format!(
            "translated Gemini JSONL exceeds max_file_bytes (> {max_bytes})"
        )));
    }
    res.map_err(|_| {
        GeminiTranslateError::Invalid(String::from("failed to encode Gemini JSONL request line"))
    })?;
    if out.len().saturating_add(1) > max_bytes {
        return Err(GeminiTranslateError::TooLarge(format!(
            "translated Gemini JSONL exceeds max_file_bytes (> {max_bytes})"
        )));
    }
    out.push(b'\n');
    Ok(())
}

/// Stream-translate an OpenAI Batch JSONL file into Gemini `batchGenerateContent` JSONL lines.
pub fn translate_openai_jsonl_to_gemini_jsonl(raw_jsonl: &[u8]) -> Result<Vec<u8>, String> {
    translate_openai_jsonl_to_gemini_jsonl_bounded(raw_jsonl, OPENAI_MAX_FILE_BYTES)
        .map_err(GeminiTranslateError::into_message)
}

/// Bounded variant of [`translate_openai_jsonl_to_gemini_jsonl`] enforcing `max_bytes`.
pub(crate) fn translate_openai_jsonl_to_gemini_jsonl_bounded(
    raw_jsonl: &[u8],
    max_bytes: usize,
) -> Result<Vec<u8>, GeminiTranslateError> {
    translate_openai_items_and_suffix_to_gemini_jsonl_bounded(&[], raw_jsonl, max_bytes)
}

/// Translate already-parsed OpenAI Batch items followed by a raw JSONL suffix into Gemini JSONL.
pub(crate) fn translate_openai_items_and_suffix_to_gemini_jsonl_bounded(
    items: &[BatchInputLine],
    suffix: &[u8],
    max_bytes: usize,
) -> Result<Vec<u8>, GeminiTranslateError> {
    #[derive(Serialize)]
    struct GemJsonlLine<'a> {
        key: &'a str,
        request: GemGenReq,
    }

    let text = std::str::from_utf8(suffix).map_err(|_| {
        GeminiTranslateError::Invalid(String::from("batch input file must be valid UTF-8 JSONL"))
    })?;
    let est = items
        .len()
        .saturating_mul(256)
        .saturating_add(suffix.len())
        .min(max_bytes);
    let mut out = Vec::with_capacity(est);
    let mut count = 0u64;

    for item in items {
        if !is_supported_text_endpoint(&item.url) {
            return Err(GeminiTranslateError::Invalid(format!(
                "endpoint `{}` is not supported for provider `gemini`",
                item.url
            )));
        }
        let translated = GemJsonlLine {
            key: &item.custom_id,
            request: build_gemini_generate_request(&item.body),
        };
        push_gemini_jsonl_line(&mut out, max_bytes, &translated)?;
        count += 1;
    }

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item =
            parse_gemini_input_line(trimmed, idx, max_bytes.saturating_sub(out.len()), max_bytes)?;
        if !is_supported_text_endpoint(&item.url) {
            return Err(GeminiTranslateError::Invalid(format!(
                "endpoint `{}` is not supported for provider `gemini`",
                item.url
            )));
        }
        let translated = GemJsonlLine {
            key: &item.custom_id,
            request: item.request,
        };
        push_gemini_jsonl_line(&mut out, max_bytes, &translated)?;
        count += 1;
    }

    if count == 0 {
        return Err(GeminiTranslateError::Invalid(String::from(
            "batch JSONL file contains zero requests",
        )));
    }
    Ok(out)
}

/// Translate already-parsed OpenAI Batch items into Gemini JSONL without re-parsing raw JSONL.
pub(crate) fn translate_openai_items_to_gemini_jsonl_bounded(
    items: &[BatchInputLine],
    max_bytes: usize,
) -> Result<Vec<u8>, GeminiTranslateError> {
    translate_openai_items_and_suffix_to_gemini_jsonl_bounded(items, b"", max_bytes)
}

/// Translate Gemini batch results JSONL into OpenAI `BatchRequestOutput` JSONL.
/// Returns `(output_jsonl_bytes, error_jsonl_bytes, aggregated_usage)`.
pub fn translate_gemini_results_jsonl(
    raw_jsonl: &[u8],
    default_model: &str,
) -> Result<(Vec<u8>, Vec<u8>, BatchUsage), String> {
    let limits = ResultsLimits {
        max_output_bytes: OPENAI_MAX_FILE_BYTES,
        max_lines: DEFAULT_MAX_REQUESTS_PER_BATCH,
    };
    let (ok_out, err_out, usage, _) = translate_gemini_results_inner(
        raw_jsonl,
        default_model,
        "/v1/chat/completions",
        0,
        true,
        true,
        limits,
    )
    .map_err(ResultsError::into_message)?;
    Ok((ok_out, err_out, usage))
}

/// Translate Gemini batch results JSONL into only the requested projection (`output` or `error`),
/// along with aggregated token usage and `succeeded_count`.
/// Usage is aggregated only when `is_error_projection` is `false`.
pub(crate) fn translate_gemini_results_projection(
    raw_jsonl: &[u8],
    default_model: &str,
    endpoint: &str,
    created_at: u64,
    is_error_projection: bool,
    limits: ResultsLimits,
) -> Result<(Vec<u8>, BatchUsage, u64), ResultsError> {
    let (ok_out, err_out, usage, succeeded_count) = translate_gemini_results_inner(
        raw_jsonl,
        default_model,
        endpoint,
        created_at,
        !is_error_projection,
        is_error_projection,
        limits,
    )?;
    if is_error_projection {
        Ok((err_out, usage, succeeded_count))
    } else {
        Ok((ok_out, usage, succeeded_count))
    }
}

/// Validate Gemini results JSONL and aggregate usage without allocating or serializing output lines.
pub(crate) fn aggregate_gemini_results_usage(
    raw_jsonl: &[u8],
    max_lines: usize,
) -> Result<(BatchUsage, u64), String> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct GemUsageResponse {
        #[serde(default)]
        usage_metadata: Option<GemUsageMeta>,
    }
    #[derive(Deserialize)]
    struct GemUsageLine {
        #[serde(default)]
        key: Option<String>,
        #[serde(default)]
        response: Option<GemUsageResponse>,
        #[serde(default)]
        status: Option<GemResultStatus>,
        #[serde(default)]
        error: Option<GemResultStatus>,
    }

    let text = std::str::from_utf8(raw_jsonl)
        .map_err(|_| String::from("Gemini results JSONL is not valid UTF-8"))?;
    let mut total_usage = BatchUsage::default();
    let mut succeeded_count = 0u64;
    let mut total_lines = 0usize;

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if total_lines >= max_lines {
            return Err(String::from(
                "Gemini results JSONL exceeds max_requests_per_batch",
            ));
        }
        total_lines += 1;
        let parsed: GemUsageLine = json::parse_str(trimmed)
            .map_err(|e| format!("invalid Gemini result JSONL on line {}: {e}", idx + 1))?;
        if parsed.key.as_deref().is_none_or(str::is_empty) {
            return Err(format!(
                "Gemini result line {} missing non-empty `key`",
                idx + 1
            ));
        }
        if parsed.response.is_none() && parsed.error.is_none() && parsed.status.is_none() {
            return Err(format!(
                "Gemini result line {} missing `response`, `error`, and `status`",
                idx + 1
            ));
        }
        let is_err = parsed.error.is_some()
            || parsed
                .status
                .as_ref()
                .is_some_and(|s| s.code.is_some_and(|c| c != 0))
            || parsed.response.is_none();
        if !is_err {
            if let Some(resp) = parsed.response {
                succeeded_count = succeeded_count.saturating_add(1);
                if let Some(um) = resp.usage_metadata.as_ref() {
                    accumulate_gemini_usage(um, &mut total_usage);
                }
            }
        }
    }

    Ok((total_usage, succeeded_count))
}

fn accumulate_gemini_usage(
    um: &GemUsageMeta,
    total_usage: &mut BatchUsage,
) -> (u64, u64, u64, u64) {
    let in_tok = um.prompt_token_count;
    let thought_tok = um.thoughts_token_count;
    let out_tok = um.candidates_token_count.saturating_add(thought_tok);
    let cached_tok = um.cached_content_token_count;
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
    (in_tok, out_tok, cached_tok, thought_tok)
}

#[derive(Default)]
struct GemFoldedParts {
    content_text: String,
    tool_calls: Vec<OpenAIToolCall>,
}

struct GemParsedCandidate {
    content: Option<GemFoldedParts>,
    finish_reason: Option<String>,
}

struct GemParsedResponse {
    response_id: Option<String>,
    model_version: Option<String>,
    first_candidate: Option<GemParsedCandidate>,
    prompt_block_reason: Option<String>,
    usage_metadata: Option<GemUsageMeta>,
}

struct GemParsedLine {
    key: Option<String>,
    response: Option<GemParsedResponse>,
    status: Option<GemResultStatus>,
    error: Option<GemResultStatus>,
}

struct GemFnCallSeed;

impl<'de> DeserializeSeed<'de> for GemFnCallSeed {
    type Value = (String, Option<&'de RawValue>);

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(GemFnCallVisitor)
    }
}

struct GemFnCallVisitor;

impl<'de> Visitor<'de> for GemFnCallVisitor {
    type Value = (String, Option<&'de RawValue>);

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Gemini functionCall object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut name = None::<String>;
        let mut args = None::<&'de RawValue>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected Gemini functionCall object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "name" => name = Some(map.next_value()?),
                "args" => args = map.next_value()?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        let name = name.ok_or_else(|| de::Error::missing_field("name"))?;
        Ok((name, args))
    }
}

struct GemPartSeed<'b> {
    line_idx: usize,
    part_idx: usize,
    folded: &'b mut GemFoldedParts,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for GemPartSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_map(GemPartVisitor {
            line_idx: self.line_idx,
            part_idx: self.part_idx,
            folded: self.folded,
            budget: self.budget,
        })
    }
}

struct GemPartVisitor<'b> {
    line_idx: usize,
    part_idx: usize,
    folded: &'b mut GemFoldedParts,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for GemPartVisitor<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Gemini candidate part object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut thought = false;
        let mut text = None::<String>;
        let mut function_call = None::<(String, Option<&'de RawValue>)>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected Gemini candidate part object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "thought" => thought = map.next_value()?,
                "text" => text = map.next_value()?,
                "functionCall" => function_call = map.next_value_seed(OptSeed(GemFnCallSeed))?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        if !thought {
            if let Some(t) = text {
                if !push_text_budgeted(&mut self.folded.content_text, &t, self.budget) {
                    return Err(de::Error::custom("output limit exceeded"));
                }
            }
        }
        if let Some((name, raw_args)) = function_call {
            let call_id = format!("call_{}_{}", self.line_idx, self.part_idx);
            let args = raw_args.map_or("{}", RawValue::get);
            if !spend_tool_call_budget(&call_id, &name, args, self.budget) {
                return Err(de::Error::custom("output limit exceeded"));
            }
            self.folded.tool_calls.push(OpenAIToolCall {
                id: call_id,
                kind: "function",
                function: OpenAIToolCallFn {
                    name,
                    arguments: args.to_owned(),
                },
            });
        }
        Ok(())
    }
}

struct GemPartsSeed<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for GemPartsSeed<'_> {
    type Value = GemFoldedParts;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(GemPartsVisitor {
            line_idx: self.line_idx,
            budget: self.budget,
        })
    }
}

struct GemPartsVisitor<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for GemPartsVisitor<'_> {
    type Value = GemFoldedParts;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a sequence of Gemini candidate parts")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut folded = GemFoldedParts::default();
        let mut part_idx = 0usize;
        while seq
            .next_element_seed(GemPartSeed {
                line_idx: self.line_idx,
                part_idx,
                folded: &mut folded,
                budget: &mut *self.budget,
            })?
            .is_some()
        {
            part_idx = part_idx.saturating_add(1);
        }
        Ok(folded)
    }
}

struct GemCandContentSeed<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for GemCandContentSeed<'_> {
    type Value = GemFoldedParts;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(GemCandContentVisitor {
            line_idx: self.line_idx,
            budget: self.budget,
        })
    }
}

struct GemCandContentVisitor<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for GemCandContentVisitor<'_> {
    type Value = GemFoldedParts;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Gemini candidate content object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut parts = GemFoldedParts::default();
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected Gemini content object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            if key.as_ref() == "parts" {
                parts = map.next_value_seed(GemPartsSeed {
                    line_idx: self.line_idx,
                    budget: &mut *self.budget,
                })?;
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }

        Ok(parts)
    }
}

struct GemCandidateSeed<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for GemCandidateSeed<'_> {
    type Value = GemParsedCandidate;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(GemCandidateVisitor {
            line_idx: self.line_idx,
            budget: self.budget,
        })
    }
}

struct GemCandidateVisitor<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for GemCandidateVisitor<'_> {
    type Value = GemParsedCandidate;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Gemini candidate object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut content = None::<GemFoldedParts>;
        let mut finish_reason = None::<String>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected Gemini candidate object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "content" => {
                    content = map.next_value_seed(OptSeed(GemCandContentSeed {
                        line_idx: self.line_idx,
                        budget: &mut *self.budget,
                    }))?;
                }
                "finishReason" => finish_reason = map.next_value()?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        Ok(GemParsedCandidate {
            content,
            finish_reason,
        })
    }
}

struct GemFirstCandidateSeed<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for GemFirstCandidateSeed<'_> {
    type Value = Option<GemParsedCandidate>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(GemFirstCandidateVisitor {
            line_idx: self.line_idx,
            budget: self.budget,
        })
    }
}

struct GemFirstCandidateVisitor<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for GemFirstCandidateVisitor<'_> {
    type Value = Option<GemParsedCandidate>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a sequence of Gemini candidates")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let first = seq.next_element_seed(GemCandidateSeed {
            line_idx: self.line_idx,
            budget: &mut *self.budget,
        })?;
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(first)
    }
}

struct GemResponseSeed<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for GemResponseSeed<'_> {
    type Value = GemParsedResponse;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(GemResponseVisitor {
            line_idx: self.line_idx,
            budget: self.budget,
        })
    }
}

struct GemResponseVisitor<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for GemResponseVisitor<'_> {
    type Value = GemParsedResponse;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Gemini response object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut response_id = None::<String>;
        let mut model_version = None::<String>;
        let mut first_candidate = None::<GemParsedCandidate>;
        let mut prompt_block_reason = None::<String>;
        let mut usage_metadata = None::<GemUsageMeta>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected Gemini response object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "responseId" => response_id = map.next_value()?,
                "modelVersion" => model_version = map.next_value()?,
                "candidates" => {
                    first_candidate = map.next_value_seed(GemFirstCandidateSeed {
                        line_idx: self.line_idx,
                        budget: &mut *self.budget,
                    })?;
                }
                "promptFeedback" => {
                    #[derive(Deserialize)]
                    #[serde(rename_all = "camelCase")]
                    struct PromptFeedback {
                        #[serde(default)]
                        block_reason: Option<String>,
                    }
                    let pf: Option<PromptFeedback> = map.next_value()?;
                    prompt_block_reason = pf.and_then(|p| p.block_reason).filter(|s| !s.is_empty());
                }
                "usageMetadata" => usage_metadata = map.next_value()?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        Ok(GemParsedResponse {
            response_id,
            model_version,
            first_candidate,
            prompt_block_reason,
            usage_metadata,
        })
    }
}

struct GemResultLineSeed<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> DeserializeSeed<'de> for GemResultLineSeed<'_> {
    type Value = GemParsedLine;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(GemResultLineVisitor {
            line_idx: self.line_idx,
            budget: self.budget,
        })
    }
}

struct GemResultLineVisitor<'b> {
    line_idx: usize,
    budget: &'b mut ByteBudget,
}

impl<'de> Visitor<'de> for GemResultLineVisitor<'_> {
    type Value = GemParsedLine;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Gemini batch result JSONL object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut key_val = None::<String>;
        let mut response = None::<GemParsedResponse>;
        let mut status = None::<GemResultStatus>;
        let mut error = None::<GemResultStatus>;
        let mut first = true;

        loop {
            let key = if first {
                first = false;
                match map.next_key_seed(CowKeySeed)? {
                    None => break,
                    Some(CowKeyToken::NumberToken) => {
                        map.next_value::<IgnoredAny>()?;
                        return Err(de::Error::custom("expected Gemini result object"));
                    }
                    Some(CowKeyToken::Literal(k)) => k,
                }
            } else {
                match map.next_key_seed(CowLiteralKeySeed)? {
                    None => break,
                    Some(k) => k,
                }
            };
            match key.as_ref() {
                "key" => key_val = map.next_value()?,
                "response" => {
                    response = map.next_value_seed(OptSeed(GemResponseSeed {
                        line_idx: self.line_idx,
                        budget: &mut *self.budget,
                    }))?;
                }
                "status" => status = map.next_value()?,
                "error" => error = map.next_value()?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }

        Ok(GemParsedLine {
            key: key_val,
            response,
            status,
            error,
        })
    }
}

fn parse_gemini_result_line(
    trimmed: &str,
    idx: usize,
    remaining_bytes: usize,
) -> Result<GemParsedLine, ResultsError> {
    if json::exceeds_max_depth(trimmed.as_bytes(), json::MAX_JSON_DEPTH) {
        return Err(ResultsError::Malformed(format!(
            "Gemini result line {} exceeds maximum JSON depth",
            idx + 1
        )));
    }
    let mut budget = ByteBudget::new(remaining_bytes);
    let mut de = json::Deserializer::from_str(trimmed);
    de.disable_recursion_limit();
    let parsed = match (GemResultLineSeed {
        line_idx: idx,
        budget: &mut budget,
    })
    .deserialize(&mut de)
    {
        Ok(p) => p,
        Err(e) => {
            if budget.exceeded {
                return Err(ResultsError::OutputLimitExceeded);
            }
            return Err(ResultsError::Malformed(format!(
                "invalid Gemini result JSONL on line {}: {e}",
                idx + 1
            )));
        }
    };
    de.end().map_err(|e| {
        ResultsError::Malformed(format!(
            "invalid Gemini result JSONL on line {}: {e}",
            idx + 1
        ))
    })?;
    Ok(parsed)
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
struct GemUsageMeta {
    #[serde(default, deserialize_with = "deser_null_default_u64")]
    prompt_token_count: u64,
    #[serde(default, deserialize_with = "deser_null_default_u64")]
    candidates_token_count: u64,
    #[serde(default, deserialize_with = "deser_null_default_u64")]
    thoughts_token_count: u64,
    #[serde(default, deserialize_with = "deser_null_default_u64")]
    cached_content_token_count: u64,
}

type GemTranslatedResults = (Vec<u8>, Vec<u8>, BatchUsage, u64);

fn translate_gemini_results_inner(
    raw_jsonl: &[u8],
    default_model: &str,
    endpoint: &str,
    created_at: u64,
    build_ok: bool,
    build_err: bool,
    limits: ResultsLimits,
) -> Result<GemTranslatedResults, ResultsError> {
    #[derive(Deserialize)]
    struct GemResultLineErrOnly {
        #[serde(default)]
        key: Option<String>,
        #[serde(default)]
        response: Option<IgnoredAny>,
        #[serde(default)]
        status: Option<GemResultStatus>,
        #[serde(default)]
        error: Option<GemResultStatus>,
    }

    let text = std::str::from_utf8(raw_jsonl).map_err(|_| {
        ResultsError::Malformed(String::from("Gemini results JSONL is not valid UTF-8"))
    })?;
    let mut ok_out = if build_ok {
        Vec::with_capacity(raw_jsonl.len().min(limits.max_output_bytes))
    } else {
        Vec::new()
    };
    let mut err_out = if build_err {
        Vec::with_capacity((raw_jsonl.len() / 8 + 64).min(limits.max_output_bytes))
    } else {
        Vec::new()
    };
    let mut total_usage = BatchUsage::default();
    let mut succeeded_count = 0u64;
    let mut total_lines = 0usize;

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if total_lines >= limits.max_lines {
            return Err(ResultsError::LineLimitExceeded);
        }
        total_lines += 1;

        if !build_ok {
            let parsed: GemResultLineErrOnly = json::parse_str(trimmed).map_err(|e| {
                ResultsError::Malformed(format!(
                    "invalid Gemini result JSONL on line {}: {e}",
                    idx + 1
                ))
            })?;
            let custom_id = parsed.key.filter(|s| !s.is_empty()).ok_or_else(|| {
                ResultsError::Malformed(format!(
                    "Gemini result line {} missing non-empty `key`",
                    idx + 1
                ))
            })?;
            if parsed.response.is_none() && parsed.error.is_none() && parsed.status.is_none() {
                return Err(ResultsError::Malformed(format!(
                    "Gemini result line {} missing `response`, `error`, and `status`",
                    idx + 1
                )));
            }
            let is_err = parsed.error.is_some()
                || parsed
                    .status
                    .as_ref()
                    .is_some_and(|s| s.code.is_some_and(|c| c != 0))
                || parsed.response.is_none();
            if is_err {
                if build_err {
                    let status_obj = parsed.error.as_ref().or(parsed.status.as_ref());
                    let err_code = status_obj
                        .and_then(|s| s.code)
                        .map_or_else(|| String::from("gemini_batch_error"), |c| c.to_string());
                    let err_msg = status_obj
                        .and_then(|s| s.message.clone())
                        .filter(|m| !m.is_empty())
                        .unwrap_or_else(|| String::from("Gemini batch request failed"));
                    push_error_output_line(
                        &mut err_out,
                        limits.max_output_bytes,
                        idx,
                        custom_id,
                        err_code,
                        err_msg,
                    )?;
                }
            } else {
                succeeded_count = succeeded_count.saturating_add(1);
            }
            continue;
        }

        let parsed = parse_gemini_result_line(
            trimmed,
            idx,
            limits.max_output_bytes.saturating_sub(ok_out.len()),
        )?;
        let custom_id = parsed.key.filter(|s| !s.is_empty()).ok_or_else(|| {
            ResultsError::Malformed(format!(
                "Gemini result line {} missing non-empty `key`",
                idx + 1
            ))
        })?;
        if parsed.response.is_none() && parsed.error.is_none() && parsed.status.is_none() {
            return Err(ResultsError::Malformed(format!(
                "Gemini result line {} missing `response`, `error`, and `status`",
                idx + 1
            )));
        }
        let status_obj = parsed.error.as_ref().or(parsed.status.as_ref());
        let is_err = parsed.error.is_some()
            || parsed
                .status
                .as_ref()
                .is_some_and(|s| s.code.is_some_and(|c| c != 0))
            || parsed.response.is_none();

        if !is_err {
            if let Some(resp) = parsed.response {
                succeeded_count = succeeded_count.saturating_add(1);
                let (in_tok, out_tok, cached_tok, thought_tok) =
                    resp.usage_metadata.as_ref().map_or((0, 0, 0, 0), |um| {
                        accumulate_gemini_usage(um, &mut total_usage)
                    });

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
                let mut raw_finish = String::new();
                if let Some(cand) = resp.first_candidate {
                    if let Some(fr) = cand.finish_reason {
                        raw_finish = fr;
                    }
                    if let Some(parts) = cand.content {
                        content_text = parts.content_text;
                        tool_calls = parts.tool_calls;
                    }
                }
                let finish_reason = match raw_finish.as_str() {
                    "MAX_TOKENS" => "length",
                    "SAFETY"
                    | "RECITATION"
                    | "BLOCKLIST"
                    | "PROHIBITED_CONTENT"
                    | "SPII"
                    | "IMAGE_SAFETY"
                    | "MALFORMED_FUNCTION_CALL" => "content_filter",
                    "" if resp.prompt_block_reason.is_some() => "content_filter",
                    _ if !tool_calls.is_empty() => "tool_calls",
                    _ => "stop",
                };
                push_success_output_line(
                    &mut ok_out,
                    limits.max_output_bytes,
                    SuccessLineArgs {
                        idx,
                        custom_id,
                        endpoint,
                        req_id,
                        created_at,
                        model: model_name,
                        content_text,
                        tool_calls,
                        finish_reason,
                        in_tok,
                        out_tok,
                        cached_tok,
                        reasoning_tok: thought_tok,
                    },
                )?;
            }
        } else if build_err {
            let err_code = status_obj
                .and_then(|s| s.code)
                .map_or_else(|| String::from("gemini_batch_error"), |c| c.to_string());
            let err_msg = status_obj
                .and_then(|s| s.message.clone())
                .filter(|m| !m.is_empty())
                .unwrap_or_else(|| String::from("Gemini batch request failed"));
            push_error_output_line(
                &mut err_out,
                limits.max_output_bytes,
                idx,
                custom_id,
                err_code,
                err_msg,
            )?;
        }
    }

    Ok((ok_out, err_out, total_usage, succeeded_count))
}

fn translate_gemini_create(
    default_model: &str,
    endpoint: &str,
    input_file_id: &str,
    upstream_file_id: &str,
    items: &[BatchInputLine],
    opts: &ProviderOptions,
    max_file_bytes: usize,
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
    if !is_safe_path_id(model_seg) || model_seg.contains(':') {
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
    if body.len() > max_file_bytes {
        return Err(TranslateError::TooLarge(String::from(
            "translated Gemini batch payload exceeds max_file_bytes",
        )));
    }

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
        .filter(|s| is_safe_gemini_resource(s, "batches/"))
        .ok_or_else(|| String::from("Gemini batch response missing valid `name`"))?
        .to_owned();
    let meta = val.get("metadata").filter(|v| v.is_object());
    let errors = val
        .get("error")
        .filter(|v| v.is_object())
        .or_else(|| meta.and_then(|m| m.get("error")).filter(|v| v.is_object()))
        .map(|err_obj| {
            let code = err_obj
                .get("code")
                .and_then(|c| {
                    c.as_i64()
                        .map(|n| n.to_string())
                        .or_else(|| c.as_u64().map(|n| n.to_string()))
                        .or_else(|| c.as_str().map(str::to_owned))
                })
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| String::from("gemini_batch_error"));
            let message = sanitize_provider_error(
                err_obj
                    .get("message")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Gemini batch failed"),
            );
            BatchErrors {
                object: String::from("list"),
                data: vec![BatchError {
                    code,
                    message,
                    param: None,
                    line: None,
                }],
            }
        });
    let raw_state = meta
        .and_then(|m| m.get("state"))
        .and_then(Value::as_str)
        .or_else(|| val.get("state").and_then(Value::as_str));

    let status = match raw_state {
        Some(
            "BATCH_STATE_PENDING" | "BATCH_STATE_QUEUED" | "JOB_STATE_PENDING" | "JOB_STATE_QUEUED",
        ) => BatchStatus::Validating,
        Some("BATCH_STATE_RUNNING" | "JOB_STATE_RUNNING") => BatchStatus::InProgress,
        Some(
            "BATCH_STATE_SUCCEEDED"
            | "JOB_STATE_SUCCEEDED"
            | "BATCH_STATE_PARTIALLY_SUCCEEDED"
            | "JOB_STATE_PARTIALLY_SUCCEEDED",
        ) => BatchStatus::Completed,
        Some("BATCH_STATE_FAILED" | "JOB_STATE_FAILED") => BatchStatus::Failed,
        Some("BATCH_STATE_CANCELLING" | "JOB_STATE_CANCELLING") => BatchStatus::Cancelling,
        Some("BATCH_STATE_CANCELLED" | "JOB_STATE_CANCELLED") => BatchStatus::Cancelled,
        Some("BATCH_STATE_EXPIRED" | "JOB_STATE_EXPIRED") => BatchStatus::Expired,
        Some(other) => return Err(format!("unknown Gemini batch state `{other}`")),
        None if errors.is_some() => BatchStatus::Failed,
        None if val.get("done").and_then(Value::as_bool) == Some(true)
            && val.get("response").is_some_and(Value::is_object) =>
        {
            BatchStatus::Completed
        }
        None => return Err(String::from("Gemini batch response missing `state`")),
    };

    let stats = meta
        .and_then(|m| m.get("batchStats"))
        .filter(|v| v.is_object())
        .or_else(|| val.get("batchStats").filter(|v| v.is_object()));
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
        .and_then(Value::as_str)
        .or_else(|| val.get("createTime").and_then(Value::as_str))
        .and_then(parse_rfc3339_to_unix)
        .unwrap_or(ctx.now_s);
    let end_time = meta
        .and_then(|m| m.get("endTime"))
        .and_then(Value::as_str)
        .or_else(|| val.get("endTime").and_then(Value::as_str))
        .and_then(parse_rfc3339_to_unix);

    let raw_results_file = val
        .get("response")
        .and_then(|r| r.get("responsesFile"))
        .and_then(Value::as_str)
        .or_else(|| {
            val.get("dest")
                .and_then(|d| d.get("fileName"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            meta.and_then(|m| m.get("output"))
                .and_then(|o| o.get("responsesFile"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            meta.and_then(|m| m.get("dest"))
                .and_then(|d| d.get("fileName"))
                .and_then(Value::as_str)
        });
    let results_path = raw_results_file
        .filter(|rp| is_safe_gemini_resource(rp, "files/"))
        .map(str::to_owned);

    let usage = val
        .get("usageMetadata")
        .filter(|v| v.is_object())
        .or_else(|| {
            val.get("response")
                .and_then(|r| r.get("usageMetadata"))
                .filter(|v| v.is_object())
        })
        .or_else(|| {
            meta.and_then(|m| m.get("usageMetadata"))
                .filter(|v| v.is_object())
        })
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
        errors,
        input_file_id: ctx.input_file_id.to_owned(),
        completion_window: ctx.completion_window.to_owned(),
        status,
        output_file_id: ((status == BatchStatus::Completed
            || (status.is_terminal() && completed > 0))
            && results_path.is_some())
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
    let raw_status = match val.get("status") {
        None => "Submitted",
        Some(v) => v
            .as_str()
            .ok_or_else(|| String::from("Bedrock batch response `status` must be a string"))?,
    };

    let status = match raw_status {
        "Submitted" | "Validating" | "Scheduled" => BatchStatus::Validating,
        "InProgress" => BatchStatus::InProgress,
        "Completed" | "PartiallyCompleted" => BatchStatus::Completed,
        "Failed" => BatchStatus::Failed,
        "Stopping" => BatchStatus::Cancelling,
        "Stopped" => BatchStatus::Cancelled,
        "Expired" => BatchStatus::Expired,
        other => return Err(format!("unknown Bedrock batch status `{other}`")),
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
                message: sanitize_provider_error(msg),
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
            .map(|s| {
                let mut m = s.to_owned();
                truncate_utf8(&mut m, 256);
                m
            })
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

pub(crate) fn sanitize_provider_error(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(1024));
    let mut i = 0usize;
    while i < raw.len() {
        let rest = &raw[i..];
        let is_arn =
            rest.starts_with("arn:") && (i == 0 || !raw.as_bytes()[i - 1].is_ascii_alphanumeric());
        let is_s3 = rest.starts_with("s3://");
        if is_arn || is_s3 {
            out.push_str("[redacted]");
            let mut end = i;
            while end < raw.len() {
                let b = raw.as_bytes()[end];
                if b.is_ascii_whitespace()
                    || matches!(b, b'"' | b'\'' | b',' | b';' | b']' | b'}' | b')')
                {
                    break;
                }
                end += 1;
            }
            i = end;
        } else {
            let ch = rest.chars().next().unwrap_or('\0');
            out.push(ch);
            i += ch.len_utf8();
        }
        if out.len() >= 1024 {
            break;
        }
    }
    truncate_utf8(&mut out, 1024);
    out
}

pub(crate) fn truncate_utf8(s: &mut String, max_bytes: usize) {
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
    if errs.object != "list" {
        errs.object.clear();
        errs.object.push_str("list");
    }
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
        && id != "."
        && id.len() <= 256
        && !id.contains('/')
        && !id.contains('\\')
        && !id.contains("..")
        && !id.contains('%')
        && !id.contains('?')
        && !id.contains('#')
        && id.bytes().all(|b| b.is_ascii_graphic())
}

pub(crate) fn is_safe_resource_ref(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 512
        && !id.starts_with('/')
        && !id.ends_with('/')
        && !id.contains('\\')
        && !id.contains('%')
        && !id.contains('?')
        && !id.contains('#')
        && id.bytes().all(|b| b.is_ascii_graphic())
        && id
            .split('/')
            .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

pub(crate) fn is_safe_gemini_resource(id: &str, prefix: &str) -> bool {
    id.strip_prefix(prefix)
        .is_some_and(|seg| is_safe_path_id(seg) && !seg.contains(':'))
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
        || path.len() > 2048
        || path.contains('#')
        || !path.bytes().all(|b| b.is_ascii_graphic())
    {
        return None;
    }
    let path_part = path.split_once('?').map_or(path, |(p, _)| p);
    let id = path_part
        .strip_prefix("/v1/messages/batches/")?
        .strip_suffix("/results")?;
    is_safe_path_id(id).then(|| path.to_owned())
}
