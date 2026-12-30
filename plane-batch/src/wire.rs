// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Busbar Inc and contributors

//! OpenAI Batch API (`/v1/batches`) and Files API (`/v1/files`) wire models,
//! multipart/form-data parser, JSONL batch validator, deterministic PII screener,
//! and `RQ_PROJECT` conversation projection/rewrite helpers.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use busbar_plugin_sdk::date::{days_from_civil, days_in_month, SECS_PER_DAY};
use busbar_plugin_sdk::json::{self, Value};
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::settings::{Limits, PiiMode, MAX_RECORD_TTL_SECS};
use crate::translate::is_safe_resource_ref;

/// Maximum bytes for a `CONVERSATION` projection emitted under `RQ_PROJECT` (core caps at 4 MiB).
pub const MAX_PROJECTION_BYTES: usize = 4 * 1024 * 1024 - 4096;
/// Fixed JSON wrapper byte budget for `{"messages":[...]}` projections.
const PROJECTION_DOC_OVERHEAD: usize = 16;
/// Fixed per-slot JSON overhead (`{"role":"","content":""},`) for projection budgets.
const PROJECTION_SLOT_OVERHEAD: usize = 25;
/// Default maximum output tokens used when a request omits explicit output caps.
pub(crate) const DEFAULT_MAX_OUTPUT_TOKENS: u64 = 1024;
/// Minimum allowed `expires_after[seconds]` / `output_expires_after.seconds` (1 hour).
pub(crate) const MIN_EXPIRES_AFTER_SECS: u64 = 3600;

/// OpenAI File object (`OpenAIFile` in `openai/openai-openapi`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAIFile {
    /// File identifier (`file-...`).
    pub id: String,
    /// Always `"file"`.
    pub object: String,
    /// File size in bytes.
    pub bytes: Option<u64>,
    /// Unix timestamp in seconds when the file was created.
    pub created_at: u64,
    /// Optional Unix timestamp in seconds when the file expires.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<u64>,
    /// Original filename.
    pub filename: String,
    /// File purpose (`batch`, `batch_output`, `assistants`, etc.).
    pub purpose: String,
    /// Deprecated status field still required by the OpenAI OpenAPI schema (`processed`, `uploaded`, `error`).
    pub status: String,
    /// Optional status details.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_details: Option<String>,
}

/// OpenAI `ListFilesResponse` (`GET /v1/files`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListFilesResponse {
    /// Always `"list"`.
    pub object: String,
    /// Files owned by the authenticated caller.
    pub data: Vec<OpenAIFile>,
    /// First file ID in `data` (empty string when `data` is empty).
    pub first_id: String,
    /// Last file ID in `data` (empty string when `data` is empty).
    pub last_id: String,
    /// Whether additional pages exist.
    pub has_more: bool,
}

/// OpenAI `DeleteFileResponse` (`DELETE /v1/files/{file_id}`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeleteFileResponse {
    /// Deleted file identifier.
    pub id: String,
    /// Always `"file"`.
    pub object: String,
    /// Always `true` on deletion.
    pub deleted: bool,
}

/// OpenAI `CreateBatchRequest` (`POST /v1/batches`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateBatchRequest {
    /// ID of a previously uploaded `purpose=batch` JSONL file.
    pub input_file_id: String,
    /// Target endpoint for every request in the JSONL file.
    pub endpoint: String,
    /// Completion window (`"24h"`).
    pub completion_window: String,
    /// Optional user metadata map (up to 16 key/value string pairs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, String>>,
    /// Optional output file expiration policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_expires_after: Option<BatchFileExpirationAfter>,
}

/// Output file expiration policy on `CreateBatchRequest`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchFileExpirationAfter {
    /// Anchor timestamp (`"created_at"`).
    pub anchor: String,
    /// Expiration duration in seconds.
    pub seconds: u64,
}

/// OpenAI Batch lifecycle status enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchStatus {
    /// Input file is being validated.
    Validating,
    /// Batch failed validation or setup.
    Failed,
    /// Batch requests are running.
    InProgress,
    /// Batch outputs are being finalized.
    Finalizing,
    /// Batch completed and output/error files are ready.
    Completed,
    /// Batch did not complete within `completion_window`.
    Expired,
    /// Cancellation has been initiated.
    Cancelling,
    /// Batch was cancelled.
    Cancelled,
}

impl BatchStatus {
    /// Whether this lifecycle status is terminal.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Expired | Self::Cancelled
        )
    }

    /// Wire string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Validating => "validating",
            Self::Failed => "failed",
            Self::InProgress => "in_progress",
            Self::Finalizing => "finalizing",
            Self::Completed => "completed",
            Self::Expired => "expired",
            Self::Cancelling => "cancelling",
            Self::Cancelled => "cancelled",
        }
    }
}

/// OpenAI `BatchRequestCounts`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchRequestCounts {
    /// Total requests in the batch.
    pub total: u64,
    /// Requests completed successfully.
    pub completed: u64,
    /// Requests that failed.
    pub failed: u64,
}

/// OpenAI `Batch.usage.input_tokens_details`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputTokensDetails {
    /// Input tokens served from prompt cache.
    pub cached_tokens: u64,
}

/// OpenAI `Batch.usage.output_tokens_details`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputTokensDetails {
    /// Reasoning tokens within output tokens.
    pub reasoning_tokens: u64,
}

/// OpenAI `Batch.usage` token breakdown.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchUsage {
    /// Total input tokens consumed by the batch.
    pub input_tokens: u64,
    /// Detailed breakdown of input tokens.
    #[serde(default)]
    pub input_tokens_details: InputTokensDetails,
    /// Total output tokens produced by the batch.
    pub output_tokens: u64,
    /// Detailed breakdown of output tokens.
    #[serde(default)]
    pub output_tokens_details: OutputTokensDetails,
    /// Sum of input and output tokens.
    pub total_tokens: u64,
}

/// OpenAI `BatchError` item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchError {
    /// Machine-readable error code.
    pub code: String,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional offending parameter name.
    pub param: Option<String>,
    /// Optional 1-based JSONL line number.
    pub line: Option<u64>,
}

/// OpenAI `Batch.errors` list wrapper.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchErrors {
    /// Always `"list"`.
    pub object: String,
    /// Error entries.
    pub data: Vec<BatchError>,
}

/// OpenAI `Batch` object (`openai/openai-openapi`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Batch {
    /// Batch identifier (`batch_...`).
    pub id: String,
    /// Always `"batch"`.
    pub object: String,
    /// Target endpoint (e.g. `/v1/chat/completions`).
    pub endpoint: String,
    /// Model ID used to process the batch, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Batch-level validation errors, if any.
    pub errors: Option<BatchErrors>,
    /// Input file ID.
    pub input_file_id: String,
    /// Completion window (`"24h"`).
    pub completion_window: String,
    /// Current batch lifecycle status.
    pub status: BatchStatus,
    /// Output JSONL file ID once completed.
    pub output_file_id: Option<String>,
    /// Error JSONL file ID once failed items are compiled.
    pub error_file_id: Option<String>,
    /// Creation timestamp (Unix seconds).
    pub created_at: u64,
    /// Processing start timestamp (Unix seconds).
    pub in_progress_at: Option<u64>,
    /// Expiration timestamp (Unix seconds).
    pub expires_at: Option<u64>,
    /// Finalizing start timestamp (Unix seconds).
    pub finalizing_at: Option<u64>,
    /// Completion timestamp (Unix seconds).
    pub completed_at: Option<u64>,
    /// Failure timestamp (Unix seconds).
    pub failed_at: Option<u64>,
    /// Expiration completion timestamp (Unix seconds).
    pub expired_at: Option<u64>,
    /// Cancellation request timestamp (Unix seconds).
    pub cancelling_at: Option<u64>,
    /// Cancellation completion timestamp (Unix seconds).
    pub cancelled_at: Option<u64>,
    /// Per-request progress counts.
    #[serde(default)]
    pub request_counts: BatchRequestCounts,
    /// Token usage summary (populated when terminal or reported by provider).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<BatchUsage>,
    /// Caller metadata.
    pub metadata: Option<BTreeMap<String, String>>,
}

/// OpenAI `ListBatchesResponse` (`GET /v1/batches`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListBatchesResponse {
    /// Always `"list"`.
    pub object: String,
    /// Batches owned by the authenticated caller.
    pub data: Vec<Batch>,
    /// First batch ID in `data`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_id: Option<String>,
    /// Last batch ID in `data`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_id: Option<String>,
    /// Whether additional pages exist.
    pub has_more: bool,
}

/// Single OpenAI Batch JSONL input line (`BatchRequestInput`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchInputLine {
    /// Developer-supplied per-request correlation ID (unique within a batch).
    pub custom_id: String,
    /// HTTP method (must be `"POST"`).
    pub method: String,
    /// OpenAI API endpoint (e.g. `"/v1/chat/completions"`).
    pub url: String,
    /// Endpoint-specific JSON request body.
    pub body: Value,
}

/// Single OpenAI Batch JSONL output line (`BatchRequestOutput`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchOutputLine {
    /// Batch request output identifier (`batch_req_...`).
    pub id: String,
    /// Correlation ID copied from the input line.
    pub custom_id: String,
    /// Successful HTTP response envelope, if the request succeeded.
    pub response: Option<BatchOutputResponse>,
    /// Error object, if the request failed before an HTTP response was produced.
    pub error: Option<BatchOutputError>,
}

/// Response wrapper inside [`BatchOutputLine`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchOutputResponse {
    /// HTTP status code (e.g. `200`).
    pub status_code: u16,
    /// Upstream or gateway request identifier.
    pub request_id: String,
    /// Endpoint response JSON body.
    pub body: Value,
}

/// Error wrapper inside [`BatchOutputLine`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchOutputError {
    /// Machine-readable error code.
    pub code: String,
    /// Error message.
    pub message: String,
}

/// OpenAI `ErrorResponse` body.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorResponse {
    /// Inner error object.
    pub error: OpenAIError,
}

/// OpenAI `Error` object inside [`ErrorResponse`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAIError {
    /// Human-readable error message.
    pub message: String,
    /// Error category (`invalid_request_error`, `authentication_error`, etc.).
    #[serde(rename = "type")]
    pub error_type: String,
    /// Optional offending parameter.
    pub param: Option<String>,
    /// Optional machine-readable error code.
    pub code: Option<String>,
}

/// Build a serialized OpenAI error envelope JSON document.
#[must_use]
pub fn error_body(
    message: &str,
    error_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> Vec<u8> {
    let env = ErrorResponse {
        error: OpenAIError {
            message: message.to_owned(),
            error_type: error_type.to_owned(),
            param: param.map(str::to_owned),
            code: code.map(str::to_owned),
        },
    };
    json::to_vec(&env).unwrap_or_else(|_| {
        br#"{"error":{"code":"internal_error","message":"internal error","param":null,"type":"server_error"}}"#
            .to_vec()
    })
}

/// Parsed multipart/form-data upload from `POST /v1/files`.
#[derive(Clone, Debug)]
pub struct UploadedFile {
    /// Original filename from `Content-Disposition`.
    pub filename: String,
    /// MIME content type of the file part.
    pub content_type: String,
    /// Required `purpose` form field (`batch`, `assistants`, etc.).
    pub purpose: String,
    /// Optional `expires_after[seconds]` value.
    pub expires_after_seconds: Option<u64>,
    /// Raw uploaded file payload bytes.
    pub content: Vec<u8>,
    /// Original multipart boundary (diagnostic/inspection only; re-encoding always mints a fresh collision-free boundary).
    pub boundary: String,
}

/// Extract the multipart boundary from a `Content-Type` header value.
#[must_use]
fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    let mut parts = content_type.split(';');
    let media = parts.next()?.trim();
    if !media.eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    let mut found = None::<String>;
    for param in parts {
        let trimmed = param.trim();
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        if k.trim().eq_ignore_ascii_case("boundary") {
            if found.is_some() {
                return None;
            }
            let raw_v = v.trim();
            let unquoted = if let Some(after_open) = raw_v.strip_prefix('"') {
                after_open.strip_suffix('"')?
            } else {
                raw_v
            };
            if (1..=128).contains(&unquoted.len()) && unquoted.bytes().all(is_rfc2046_boundary_byte)
            {
                found = Some(unquoted.to_owned());
            } else {
                return None;
            }
        }
    }
    found
}

fn is_rfc2046_boundary_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'\'' | b'(' | b')' | b'+' | b'_' | b',' | b'-' | b'.' | b'/' | b':' | b'=' | b'?'
        )
}

fn is_valid_upload_purpose(purpose: &str) -> bool {
    matches!(
        purpose,
        "assistants" | "batch" | "fine-tune" | "vision" | "user_data" | "evals"
    )
}

fn parse_disposition_params(hval: &str) -> Vec<(String, String)> {
    let mut params = Vec::new();
    let bytes = hval.as_bytes();
    let mut i = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
        } else if b == b'"' {
            in_quotes = true;
        } else if b == b';' {
            i += 1;
            break;
        }
        i += 1;
    }

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key_start = i;
        while i < bytes.len() && !matches!(bytes[i], b'=' | b';') {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b';' {
            if i < bytes.len() {
                i += 1;
            }
            continue;
        }
        let key = hval[key_start..i].trim().to_owned();
        i += 1; // skip '='
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let val = if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let mut out = String::new();
            let mut esc = false;
            while i < bytes.len() {
                let ch_start = i;
                let ch = hval[ch_start..].chars().next().unwrap_or('\0');
                i += ch.len_utf8();
                if esc {
                    out.push(ch);
                    esc = false;
                } else if ch == '\\' {
                    esc = true;
                } else if ch == '"' {
                    break;
                } else {
                    out.push(ch);
                }
            }
            while i < bytes.len() && bytes[i] != b';' {
                i += 1;
            }
            out
        } else {
            let val_start = i;
            while i < bytes.len() && bytes[i] != b';' {
                i += 1;
            }
            hval[val_start..i].trim().to_owned()
        };
        if i < bytes.len() && bytes[i] == b';' {
            i += 1;
        }
        if !key.is_empty() {
            params.push((key, val));
        }
    }
    params
}

fn is_http_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn is_http_token(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(is_http_token_byte)
}

fn is_valid_upload_content_type(ct: &str) -> bool {
    if ct.is_empty() || ct.len() > 128 || ct.bytes().any(|b| b.is_ascii_control()) {
        return false;
    }
    let mut parts = ct.split(';');
    let Some(media) = parts.next().map(str::trim) else {
        return false;
    };
    let Some((ty, sub)) = media.split_once('/') else {
        return false;
    };
    if !is_http_token(ty) || !is_http_token(sub) {
        return false;
    }
    match (parts.next(), parts.next()) {
        (None, _) => true,
        (Some(param), None) => {
            let Some((k, v)) = param.trim().split_once('=') else {
                return false;
            };
            if !k.trim().eq_ignore_ascii_case("charset") {
                return false;
            }
            let v = v.trim();
            let unquoted = v
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or(v);
            is_http_token(unquoted)
        }
        (Some(_), Some(_)) => false,
    }
}

/// Parse a `multipart/form-data` request body for `POST /v1/files`.
pub fn parse_file_upload(content_type: &str, body: &[u8]) -> Result<UploadedFile, String> {
    let boundary = extract_multipart_boundary(content_type)
        .ok_or_else(|| String::from("expected multipart/form-data Content-Type with boundary"))?;
    let delim = format!("--{boundary}");
    let delim_pat = KmpPattern::new(delim.as_bytes())
        .ok_or_else(|| String::from("multipart boundary exceeds supported length"))?;

    let mut filename = None::<String>;
    let mut file_ct = String::from("application/jsonl");
    let mut file_bytes = None::<Vec<u8>>;
    let mut purpose = None::<String>;
    let mut expires_after_anchor = None::<String>;
    let mut expires_after_seconds = None::<u64>;

    let (_, mut cursor, mut is_closing) = find_boundary_line(body, &delim_pat, 0, true)
        .ok_or_else(|| String::from("multipart boundary not found in request body"))?;

    while !is_closing {
        if cursor >= body.len() {
            return Err(String::from("unterminated multipart part"));
        }
        let (part_end, after_delim, closing) = find_boundary_line(body, &delim_pat, cursor, false)
            .ok_or_else(|| String::from("unterminated multipart part"))?;
        let mut raw_part = &body[cursor..part_end];
        if let Some(stripped) = raw_part.strip_suffix(b"\r\n") {
            raw_part = stripped;
        } else if let Some(stripped) = raw_part.strip_suffix(b"\n") {
            raw_part = stripped;
        }

        let (hdr_bytes, data) = split_headers_body(raw_part)
            .ok_or_else(|| String::from("multipart part missing header/body separator"))?;
        let hdr_text = std::str::from_utf8(hdr_bytes)
            .map_err(|_| String::from("multipart headers must be valid UTF-8"))?;

        let mut part_name = None::<String>;
        let mut part_filename = None::<String>;
        let mut part_ct = None::<String>;
        for line in hdr_text.lines() {
            let line = line.trim_end_matches('\r');
            let Some((hname, hval)) = line.split_once(':') else {
                continue;
            };
            if hname.trim().eq_ignore_ascii_case("content-disposition") {
                for (k, val) in parse_disposition_params(hval) {
                    if k.eq_ignore_ascii_case("name") {
                        part_name = Some(val);
                    } else if k.eq_ignore_ascii_case("filename") {
                        part_filename = Some(val);
                    }
                }
            } else if hname.trim().eq_ignore_ascii_case("content-type") {
                part_ct = Some(hval.trim().to_owned());
            }
        }

        match part_name.as_deref() {
            Some("file") => {
                if file_bytes.is_some() {
                    return Err(String::from("duplicate `file` form field"));
                }
                let fname = match part_filename {
                    Some(f) if !f.trim().is_empty() => {
                        if f.len() > 255 || f.bytes().any(|b| b.is_ascii_control()) {
                            return Err(String::from(
                                "filename must be <= 255 bytes with no control characters",
                            ));
                        }
                        f
                    }
                    _ => String::from("batch.jsonl"),
                };
                filename = Some(fname);
                if let Some(ct) = part_ct {
                    if !is_valid_upload_content_type(&ct) {
                        return Err(String::from("invalid part Content-Type"));
                    }
                    file_ct = ct;
                }
                file_bytes = Some(data.to_vec());
            }
            Some("purpose") => {
                if purpose.is_some() {
                    return Err(String::from("duplicate `purpose` form field"));
                }
                let p = std::str::from_utf8(data)
                    .map_err(|_| String::from("purpose field must be UTF-8"))?
                    .trim()
                    .to_owned();
                if p.is_empty() || p.len() > 64 || p.bytes().any(|b| b.is_ascii_control()) {
                    return Err(String::from("invalid purpose field"));
                }
                if !is_valid_upload_purpose(&p) {
                    return Err(format!("unsupported file purpose `{p}`"));
                }
                purpose = Some(p);
            }
            Some("expires_after[anchor]") => {
                if expires_after_anchor.is_some() {
                    return Err(String::from("duplicate `expires_after[anchor]` form field"));
                }
                let a = std::str::from_utf8(data)
                    .map_err(|_| String::from("expires_after[anchor] must be UTF-8"))?
                    .trim();
                if a != "created_at" {
                    return Err(String::from("expires_after[anchor] must be `created_at`"));
                }
                expires_after_anchor = Some(a.to_owned());
            }
            Some("expires_after[seconds]") => {
                if expires_after_seconds.is_some() {
                    return Err(String::from(
                        "duplicate `expires_after[seconds]` form field",
                    ));
                }
                let s = std::str::from_utf8(data)
                    .map_err(|_| String::from("expires_after[seconds] must be UTF-8"))?
                    .trim();
                let secs = s.parse::<u64>().map_err(|_| {
                    String::from("expires_after[seconds] must be a positive integer")
                })?;
                if !(MIN_EXPIRES_AFTER_SECS..=MAX_RECORD_TTL_SECS).contains(&secs) {
                    return Err(String::from(
                        "expires_after[seconds] must be between 3600 and 2592000",
                    ));
                }
                expires_after_seconds = Some(secs);
            }
            _ => {}
        }

        cursor = after_delim;
        is_closing = closing;
    }

    if expires_after_anchor.is_some() && expires_after_seconds.is_none() {
        return Err(String::from(
            "expires_after[anchor] requires expires_after[seconds]",
        ));
    }
    let purpose = purpose.ok_or_else(|| String::from("missing required form field `purpose`"))?;
    let content = file_bytes.ok_or_else(|| String::from("missing required form field `file`"))?;
    let filename = filename.unwrap_or_else(|| String::from("batch.jsonl"));

    Ok(UploadedFile {
        filename,
        content_type: file_ct,
        purpose,
        expires_after_seconds,
        content,
        boundary,
    })
}

fn push_sanitized_header_value(out: &mut Vec<u8>, s: &str) {
    for b in s.bytes() {
        if !matches!(b, b'"' | b'\\' | b'\r' | b'\n') && !b.is_ascii_control() {
            out.push(b);
        }
    }
}

fn choose_fresh_boundary(upload: &UploadedFile, seed_hex: &str) -> String {
    let mut base = String::from("busbar-mp-");
    for ch in seed_hex
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .take(32)
    {
        base.push(ch);
    }
    if base.len() == "busbar-mp-".len() {
        base.push('0');
    }

    let base_delim = format!("--{base}");
    let mut base_used = false;
    let mut used_suffixes: BTreeSet<u64> = BTreeSet::new();
    if let Some(pat) = KmpPattern::new(base_delim.as_bytes()) {
        for haystack in [
            upload.content.as_slice(),
            upload.filename.as_bytes(),
            upload.purpose.as_bytes(),
            upload.content_type.as_bytes(),
        ] {
            pat.for_each_match(haystack, |pos| {
                base_used = true;
                let after = &haystack[pos + base_delim.len()..];
                if let Some(digits) = after.strip_prefix(b"-") {
                    if let Some(&first) = digits.first() {
                        if first.is_ascii_digit() && first != b'0' {
                            let mut acc = 0u64;
                            for &b in digits {
                                if !b.is_ascii_digit() {
                                    break;
                                }
                                let d = u64::from(b - b'0');
                                match acc.checked_mul(10).and_then(|v| v.checked_add(d)) {
                                    Some(next) => {
                                        acc = next;
                                        used_suffixes.insert(acc);
                                    }
                                    None => break,
                                }
                            }
                        }
                    }
                }
            });
        }
    }
    if !base_used {
        return base;
    }
    let mut suffix = 1u64;
    while used_suffixes.contains(&suffix) {
        suffix = suffix.saturating_add(1);
    }
    format!("{base}-{suffix}")
}

/// Build fresh, collision-free `multipart/form-data` `(content_type, prefix, suffix)` framing
/// around `upload.content` without copying the payload body.
#[must_use]
pub fn encode_multipart_framing(
    upload: &UploadedFile,
    seed_hex: &str,
) -> (String, Vec<u8>, Vec<u8>) {
    let b = choose_fresh_boundary(upload, seed_hex);
    let mut prefix = Vec::with_capacity(
        b.len() * 2
            + upload.purpose.len()
            + upload.filename.len()
            + upload.content_type.len()
            + 192,
    );
    prefix.extend_from_slice(b"--");
    prefix.extend_from_slice(b.as_bytes());
    prefix.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\n");
    prefix.extend_from_slice(upload.purpose.as_bytes());
    prefix.extend_from_slice(b"\r\n--");
    prefix.extend_from_slice(b.as_bytes());
    prefix.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"file\"; filename=\"");
    push_sanitized_header_value(&mut prefix, &upload.filename);
    prefix.extend_from_slice(b"\"\r\nContent-Type: ");
    push_sanitized_header_value(&mut prefix, &upload.content_type);
    prefix.extend_from_slice(b"\r\n\r\n");

    let mut suffix = Vec::with_capacity(b.len() * 3 + 224);
    if let Some(secs) = upload.expires_after_seconds {
        suffix.extend_from_slice(b"\r\n--");
        suffix.extend_from_slice(b.as_bytes());
        suffix.extend_from_slice(
            b"\r\nContent-Disposition: form-data; name=\"expires_after[anchor]\"\r\n\r\ncreated_at",
        );
        suffix.extend_from_slice(b"\r\n--");
        suffix.extend_from_slice(b.as_bytes());
        suffix.extend_from_slice(
            b"\r\nContent-Disposition: form-data; name=\"expires_after[seconds]\"\r\n\r\n",
        );
        suffix.extend_from_slice(secs.to_string().as_bytes());
    }
    suffix.extend_from_slice(b"\r\n--");
    suffix.extend_from_slice(b.as_bytes());
    suffix.extend_from_slice(b"--\r\n");
    (format!("multipart/form-data; boundary={b}"), prefix, suffix)
}

/// Re-encode an [`UploadedFile`] back into a valid `multipart/form-data` payload with a fresh
/// collision-free boundary.
#[must_use]
pub fn encode_multipart_upload(upload: &UploadedFile) -> (String, Vec<u8>) {
    let (ct, prefix, suffix) = encode_multipart_framing(upload, "0");
    let mut out = Vec::with_capacity(prefix.len() + upload.content.len() + suffix.len());
    out.extend_from_slice(&prefix);
    out.extend_from_slice(&upload.content);
    out.extend_from_slice(&suffix);
    (ct, out)
}

/// Summary extracted by validating and screening a `purpose=batch` JSONL file.
#[derive(Clone, Debug)]
pub struct BatchJsonlAnalysis {
    /// Parsed JSONL items in line order (populated only when `retain_items` is `true`).
    pub items: Vec<BatchInputLine>,
    /// Total number of non-empty JSONL items validated.
    pub item_count: u64,
    /// Primary model referenced in item bodies.
    pub primary_model: Option<String>,
    /// Common endpoint path (`url`) across items.
    pub endpoint: Option<String>,
    /// Deterministic estimate of input tokens across all lines.
    pub estimated_input_tokens: u64,
    /// Deterministic estimate of maximum output tokens across all lines.
    pub estimated_output_tokens: u64,
    /// Number of PII matches found by built-in screening.
    pub pii_findings: u32,
    /// Redacted JSONL bytes when `PiiMode::Redact` modified one or more items.
    pub screened_bytes: Option<Vec<u8>>,
}

/// Typed error returned by [`analyze_batch_jsonl_typed`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum JsonlError {
    /// Raw or redacted JSONL payload exceeded `limits.max_file_bytes`.
    TooLarge(String),
    /// Built-in PII screening blocked an item under `PiiMode::Block` or redacted `custom_id` overflow.
    PiiBlocked(String),
    /// Structural, JSON, duplicate-key, endpoint, model, count, or token-cap validation failed.
    Invalid(String),
}

impl JsonlError {
    fn into_message(self) -> String {
        match self {
            Self::TooLarge(m) | Self::PiiBlocked(m) | Self::Invalid(m) => m,
        }
    }
}

/// Internal result from [`analyze_batch_jsonl_typed`] carrying the retained projection prefix offset.
pub(crate) struct TypedBatchJsonlAnalysis {
    pub(crate) analysis: BatchJsonlAnalysis,
    pub(crate) retained_prefix_end: usize,
}

enum KeyToken {
    Literal(String),
    NumberToken,
}

struct KeySeed;

impl<'de> DeserializeSeed<'de> for KeySeed {
    type Value = KeyToken;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<KeyToken, D::Error> {
        d.deserialize_newtype_struct("busbar::batch::json::Key", KeyVisitor)
    }
}

struct KeyVisitor;

impl<'de> Visitor<'de> for KeyVisitor {
    type Value = KeyToken;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object key")
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, d: D) -> Result<KeyToken, D::Error> {
        LiteralKeySeed.deserialize(d).map(KeyToken::Literal)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<KeyToken, E> {
        if v == json::NUMBER_TOKEN {
            Ok(KeyToken::NumberToken)
        } else {
            Ok(KeyToken::Literal(v.to_owned()))
        }
    }
}

struct LiteralKeySeed;

impl<'de> DeserializeSeed<'de> for LiteralKeySeed {
    type Value = String;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<String, D::Error> {
        <String as Deserialize>::deserialize(d)
    }
}

struct NoDupValue(Value);

impl<'de> Deserialize<'de> for NoDupValue {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        NoDupSeed.deserialize(d).map(Self)
    }
}

struct NoDupSeed;

impl<'de> DeserializeSeed<'de> for NoDupSeed {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        d.deserialize_any(NoDupVisitor)
    }
}

struct NoDupVisitor;

impl<'de> Visitor<'de> for NoDupVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any valid JSON value with unique object keys")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
        Ok(json::Number::from_f64(v).map_or(Value::Null, Value::Number))
    }

    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Value, E> {
        Ok(Value::String(v))
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_none<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        NoDupSeed.deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        while let Some(item) = seq.next_element_seed(NoDupSeed)? {
            items.push(item);
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut object = json::Map::new();
        match map.next_key_seed(KeySeed)? {
            None => return Ok(Value::Object(object)),
            Some(KeyToken::NumberToken) => {
                let lexeme: String = map.next_value()?;
                return lexeme
                    .parse::<json::Number>()
                    .map(Value::Number)
                    .map_err(de::Error::custom);
            }
            Some(KeyToken::Literal(key)) => {
                let value = map.next_value_seed(NoDupSeed)?;
                object.insert(key, value);
            }
        }
        while let Some(key) = map.next_key_seed(LiteralKeySeed)? {
            if object.contains_key(&key) {
                return Err(de::Error::custom("duplicate JSON object key"));
            }
            let value = map.next_value_seed(NoDupSeed)?;
            object.insert(key, value);
        }
        Ok(Value::Object(object))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictBatchInputLine {
    custom_id: String,
    method: String,
    url: String,
    body: NoDupValue,
}

pub(crate) fn f64_to_pos_u64(v: f64) -> Option<u64> {
    if !v.is_finite() || v <= 0.0 {
        return None;
    }
    if v >= u64::MAX as f64 {
        Some(u64::MAX)
    } else {
        Some(v.ceil() as u64)
    }
}

pub(crate) fn value_to_pos_u64(v: &Value) -> Option<u64> {
    v.as_u64()
        .filter(|&n| n > 0)
        .or_else(|| v.as_f64().and_then(f64_to_pos_u64))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TopKey {
    Model,
    MaxCompletionTokens,
    MaxOutputTokens,
    MaxTokens,
    N,
    BestOf,
    Other,
}

impl TopKey {
    fn from_key(key: &str) -> Self {
        match key {
            "model" => Self::Model,
            "max_completion_tokens" => Self::MaxCompletionTokens,
            "max_output_tokens" => Self::MaxOutputTokens,
            "max_tokens" => Self::MaxTokens,
            "n" => Self::N,
            "best_of" => Self::BestOf,
            _ => Self::Other,
        }
    }
}

pub(crate) enum CowKeyToken<'de> {
    Literal(Cow<'de, str>),
    NumberToken,
}

pub(crate) struct CowKeySeed;

impl<'de> DeserializeSeed<'de> for CowKeySeed {
    type Value = CowKeyToken<'de>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<CowKeyToken<'de>, D::Error> {
        d.deserialize_newtype_struct("busbar::batch::json::Key", CowKeyVisitor)
    }
}

struct CowKeyVisitor;

impl<'de> Visitor<'de> for CowKeyVisitor {
    type Value = CowKeyToken<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object key")
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(
        self,
        d: D,
    ) -> Result<CowKeyToken<'de>, D::Error> {
        CowLiteralKeySeed.deserialize(d).map(CowKeyToken::Literal)
    }

    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<CowKeyToken<'de>, E> {
        if v == json::NUMBER_TOKEN {
            Ok(CowKeyToken::NumberToken)
        } else {
            Ok(CowKeyToken::Literal(Cow::Borrowed(v)))
        }
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<CowKeyToken<'de>, E> {
        if v == json::NUMBER_TOKEN {
            Ok(CowKeyToken::NumberToken)
        } else {
            Ok(CowKeyToken::Literal(Cow::Owned(v.to_owned())))
        }
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<CowKeyToken<'de>, E> {
        if v == json::NUMBER_TOKEN {
            Ok(CowKeyToken::NumberToken)
        } else {
            Ok(CowKeyToken::Literal(Cow::Owned(v)))
        }
    }
}

pub(crate) struct CowLiteralKeySeed;

impl<'de> DeserializeSeed<'de> for CowLiteralKeySeed {
    type Value = Cow<'de, str>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Cow<'de, str>, D::Error> {
        d.deserialize_str(CowLiteralKeyVisitor)
    }
}

struct CowLiteralKeyVisitor;

impl<'de> Visitor<'de> for CowLiteralKeyVisitor {
    type Value = Cow<'de, str>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object key string")
    }

    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Cow<'de, str>, E> {
        Ok(Cow::Borrowed(v))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Cow<'de, str>, E> {
        Ok(Cow::Owned(v.to_owned()))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Cow<'de, str>, E> {
        Ok(Cow::Owned(v))
    }
}

enum SmallKeySet<'de> {
    Inline {
        items: [Cow<'de, str>; 8],
        len: usize,
    },
    Spilled(BTreeSet<Cow<'de, str>>),
}

impl<'de> SmallKeySet<'de> {
    fn new() -> Self {
        Self::Inline {
            items: std::array::from_fn(|_| Cow::Borrowed("")),
            len: 0,
        }
    }

    fn insert_unique(&mut self, key: Cow<'de, str>) -> bool {
        match self {
            Self::Inline { items, len } => {
                if items[..*len].iter().any(|existing| existing == &key) {
                    return false;
                }
                if *len < items.len() {
                    items[*len] = key;
                    *len += 1;
                    return true;
                }
                let mut set = BTreeSet::new();
                for slot in items.iter_mut() {
                    set.insert(std::mem::replace(slot, Cow::Borrowed("")));
                }
                set.insert(key);
                *self = Self::Spilled(set);
                true
            }
            Self::Spilled(set) => set.insert(key),
        }
    }
}

#[derive(Default)]
struct StreamingBodyStats {
    is_object: bool,
    model: Option<String>,
    max_completion_tokens: Option<u64>,
    max_output_tokens: Option<u64>,
    max_tokens: Option<u64>,
    n: Option<u64>,
    best_of: Option<u64>,
    pii_findings: u32,
}

impl StreamingBodyStats {
    fn record_u64(&mut self, top_key: TopKey, v: u64) {
        match top_key {
            TopKey::MaxCompletionTokens if v > 0 => self.max_completion_tokens = Some(v),
            TopKey::MaxOutputTokens if v > 0 => self.max_output_tokens = Some(v),
            TopKey::MaxTokens if v > 0 => self.max_tokens = Some(v),
            TopKey::N => self.n = Some(v),
            TopKey::BestOf => self.best_of = Some(v),
            _ => {}
        }
    }

    fn record_f64(&mut self, top_key: TopKey, v: f64) {
        if let Some(u) = f64_to_pos_u64(v) {
            self.record_u64(top_key, u);
        }
    }

    fn per_choice_out(&self) -> Option<u64> {
        [
            self.max_completion_tokens,
            self.max_output_tokens,
            self.max_tokens,
        ]
        .into_iter()
        .flatten()
        .max()
    }
}

struct StreamBodyLineSeed<'a> {
    screen_pii: bool,
    stats: &'a mut StreamingBodyStats,
}

impl<'de> DeserializeSeed<'de> for StreamBodyLineSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(StreamValVisitor {
            screen_pii: self.screen_pii,
            stats: self.stats,
            depth: 1,
            top_key: TopKey::Other,
        })
    }
}

struct StreamValSeed<'s> {
    screen_pii: bool,
    stats: &'s mut StreamingBodyStats,
    depth: usize,
    top_key: TopKey,
}

impl<'de> DeserializeSeed<'de> for StreamValSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(StreamValVisitor {
            screen_pii: self.screen_pii,
            stats: self.stats,
            depth: self.depth,
            top_key: self.top_key,
        })
    }
}

struct StreamValVisitor<'s> {
    screen_pii: bool,
    stats: &'s mut StreamingBodyStats,
    depth: usize,
    top_key: TopKey,
}

impl<'de> Visitor<'de> for StreamValVisitor<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any valid JSON value with unique object keys")
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, v: u64) -> Result<(), E> {
        if self.depth == 2 {
            self.stats.record_u64(self.top_key, v);
        }
        Ok(())
    }

    fn visit_f64<E>(self, v: f64) -> Result<(), E> {
        if self.depth == 2 {
            self.stats.record_f64(self.top_key, v);
        }
        Ok(())
    }

    fn visit_str<E>(self, v: &str) -> Result<(), E> {
        if self.depth == 2 && self.top_key == TopKey::Model {
            self.stats.model = Some(v.to_owned());
            return Ok(());
        }
        if self.screen_pii {
            self.stats.pii_findings = self
                .stats
                .pii_findings
                .saturating_add(count_pii_findings(v));
        }
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        StreamValSeed {
            screen_pii: self.screen_pii,
            stats: self.stats,
            depth: self.depth,
            top_key: self.top_key,
        }
        .deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        if self.depth >= json::MAX_JSON_DEPTH {
            return Err(de::Error::custom("JSON nesting exceeds maximum depth"));
        }
        while seq
            .next_element_seed(StreamValSeed {
                screen_pii: self.screen_pii,
                stats: &mut *self.stats,
                depth: self.depth + 1,
                top_key: TopKey::Other,
            })?
            .is_some()
        {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut seen = SmallKeySet::new();
        match map.next_key_seed(CowKeySeed)? {
            None => {
                if self.depth >= json::MAX_JSON_DEPTH {
                    return Err(de::Error::custom("JSON nesting exceeds maximum depth"));
                }
                if self.depth == 1 {
                    self.stats.is_object = true;
                }
                return Ok(());
            }
            Some(CowKeyToken::NumberToken) => {
                let lexeme: Cow<'de, str> = map.next_value_seed(CowLiteralKeySeed)?;
                if self.depth == 2 {
                    if let Ok(v) = lexeme.parse::<u64>() {
                        self.stats.record_u64(self.top_key, v);
                    } else if let Some(v) = lexeme.parse::<f64>().ok().and_then(f64_to_pos_u64) {
                        self.stats.record_u64(self.top_key, v);
                    }
                }
                return Ok(());
            }
            Some(CowKeyToken::Literal(key)) => {
                if self.depth >= json::MAX_JSON_DEPTH {
                    return Err(de::Error::custom("JSON nesting exceeds maximum depth"));
                }
                if self.depth == 1 {
                    self.stats.is_object = true;
                }
                let tk = if self.depth == 1 {
                    TopKey::from_key(&key)
                } else {
                    TopKey::Other
                };
                if self.screen_pii && !(self.depth == 1 && tk == TopKey::Model) {
                    self.stats.pii_findings = self
                        .stats
                        .pii_findings
                        .saturating_add(count_pii_findings(&key));
                }
                seen.insert_unique(key);
                map.next_value_seed(StreamValSeed {
                    screen_pii: self.screen_pii,
                    stats: &mut *self.stats,
                    depth: self.depth + 1,
                    top_key: tk,
                })?;
            }
        }
        while let Some(key) = map.next_key_seed(CowLiteralKeySeed)? {
            let tk = if self.depth == 1 {
                TopKey::from_key(&key)
            } else {
                TopKey::Other
            };
            let key_pii = if self.screen_pii && !(self.depth == 1 && tk == TopKey::Model) {
                count_pii_findings(&key)
            } else {
                0
            };
            if !seen.insert_unique(key) {
                return Err(de::Error::custom("duplicate JSON object key"));
            }
            self.stats.pii_findings = self.stats.pii_findings.saturating_add(key_pii);
            map.next_value_seed(StreamValSeed {
                screen_pii: self.screen_pii,
                stats: &mut *self.stats,
                depth: self.depth + 1,
                top_key: tk,
            })?;
        }
        Ok(())
    }
}

struct StreamingBatchInputLine {
    custom_id: String,
    method: String,
    url: String,
    body: StreamingBodyStats,
}

fn parse_streaming_batch_line(
    trimmed: &str,
    screen_pii: bool,
) -> Result<StreamingBatchInputLine, String> {
    struct LineSeed {
        screen_pii: bool,
    }
    impl<'de> DeserializeSeed<'de> for LineSeed {
        type Value = StreamingBatchInputLine;
        fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
            d.deserialize_map(LineVisitor {
                screen_pii: self.screen_pii,
            })
        }
    }
    struct LineVisitor {
        screen_pii: bool,
    }
    impl<'de> Visitor<'de> for LineVisitor {
        type Value = StreamingBatchInputLine;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a batch JSONL input object")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut custom_id = None::<String>;
            let mut method = None::<String>;
            let mut url = None::<String>;
            let mut body = None::<StreamingBodyStats>;
            while let Some(key) = map.next_key_seed(CowLiteralKeySeed)? {
                match key.as_ref() {
                    "custom_id" => {
                        if custom_id.is_some() {
                            return Err(de::Error::duplicate_field("custom_id"));
                        }
                        custom_id = Some(map.next_value()?);
                    }
                    "method" => {
                        if method.is_some() {
                            return Err(de::Error::duplicate_field("method"));
                        }
                        method = Some(map.next_value()?);
                    }
                    "url" => {
                        if url.is_some() {
                            return Err(de::Error::duplicate_field("url"));
                        }
                        url = Some(map.next_value()?);
                    }
                    "body" => {
                        if body.is_some() {
                            return Err(de::Error::duplicate_field("body"));
                        }
                        let mut stats = StreamingBodyStats::default();
                        map.next_value_seed(StreamBodyLineSeed {
                            screen_pii: self.screen_pii,
                            stats: &mut stats,
                        })?;
                        body = Some(stats);
                    }
                    other => {
                        return Err(de::Error::unknown_field(
                            other,
                            &["custom_id", "method", "url", "body"],
                        ));
                    }
                }
            }
            Ok(StreamingBatchInputLine {
                custom_id: custom_id.ok_or_else(|| de::Error::missing_field("custom_id"))?,
                method: method.ok_or_else(|| de::Error::missing_field("method"))?,
                url: url.ok_or_else(|| de::Error::missing_field("url"))?,
                body: body.ok_or_else(|| de::Error::missing_field("body"))?,
            })
        }
    }

    let mut de = json::Deserializer::from_str(trimmed);
    de.disable_recursion_limit();
    let line = LineSeed { screen_pii }
        .deserialize(&mut de)
        .map_err(|e| e.to_string())?;
    de.end().map_err(|e| e.to_string())?;
    Ok(line)
}

/// Read the maximum positive output-token cap across `max_completion_tokens`, `max_output_tokens`, and `max_tokens`.
pub(crate) fn read_max_output_tokens(body: &Value) -> Option<u64> {
    [
        body.get("max_completion_tokens").and_then(value_to_pos_u64),
        body.get("max_output_tokens").and_then(value_to_pos_u64),
        body.get("max_tokens").and_then(value_to_pos_u64),
    ]
    .into_iter()
    .flatten()
    .max()
}

/// Validate, analyze, and optionally PII-screen a `purpose=batch` JSONL payload, retaining all
/// parsed items in memory.
pub fn analyze_batch_jsonl(raw: &[u8], limits: &Limits) -> Result<BatchJsonlAnalysis, String> {
    analyze_batch_jsonl_opts(raw, limits, true)
}

/// Validate, analyze, and optionally PII-screen a `purpose=batch` JSONL payload, retaining parsed
/// DOM items only when `retain_items` is `true`.
pub fn analyze_batch_jsonl_opts(
    raw: &[u8],
    limits: &Limits,
    retain_items: bool,
) -> Result<BatchJsonlAnalysis, String> {
    analyze_batch_jsonl_typed(raw, limits, retain_items, false)
        .map(|res| res.analysis)
        .map_err(JsonlError::into_message)
}

/// Typed internal variant of [`analyze_batch_jsonl_opts`] returning [`JsonlError`] and the
/// byte offset of the retained `RQ_PROJECT` prefix.
pub(crate) fn analyze_batch_jsonl_typed(
    raw: &[u8],
    limits: &Limits,
    retain_items: bool,
    cap_for_projection: bool,
) -> Result<TypedBatchJsonlAnalysis, JsonlError> {
    if raw.len() > limits.max_file_bytes {
        return Err(JsonlError::TooLarge(format!(
            "batch input file exceeds max_file_bytes ({} > {})",
            raw.len(),
            limits.max_file_bytes
        )));
    }
    let text = std::str::from_utf8(raw).map_err(|_| {
        JsonlError::Invalid(String::from("batch input file must be valid UTF-8 JSONL"))
    })?;

    let screen_pii = limits.pii_screening_mode != PiiMode::Off;

    let mut items = Vec::new();
    let mut item_count = 0u64;
    let mut seen_ids = BTreeSet::new();
    let mut primary_model = None::<String>;
    let mut common_endpoint = None::<String>;
    let mut estimated_input_tokens = 0u64;
    let mut estimated_output_tokens = 0u64;
    let mut pii_findings = 0u32;
    let mut redacted_buf = None::<Vec<u8>>;
    let mut retain_open = retain_items;
    let mut retain_proj_bytes = PROJECTION_DOC_OVERHEAD;
    let mut retain_raw_bytes = 0usize;
    let mut retained_prefix_end = 0usize;
    let mut byte_offset = 0usize;

    for (idx, raw_line) in text.split_inclusive('\n').enumerate() {
        let line_start = byte_offset;
        byte_offset += raw_line.len();
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if let Some(buf) = redacted_buf.as_mut() {
                if buf.len().saturating_add(raw_line.len()) > limits.max_file_bytes {
                    return Err(JsonlError::TooLarge(format!(
                        "redacted batch input file exceeds max_file_bytes (>{})",
                        limits.max_file_bytes
                    )));
                }
                buf.extend_from_slice(raw_line.as_bytes());
            }
            continue;
        }
        let line_no = idx + 1;
        if item_count >= limits.max_requests_per_batch as u64 {
            return Err(JsonlError::Invalid(format!(
                "batch file exceeds max_requests_per_batch ({})",
                limits.max_requests_per_batch
            )));
        }

        if retain_open
            && cap_for_projection
            && retain_raw_bytes.saturating_add(raw_line.len()) > MAX_PROJECTION_BYTES
        {
            retain_open = false;
        }

        let in_est = ((trimmed.len() as u64) / 4).max(1);
        let streamed_done = if !retain_open {
            let parsed = parse_streaming_batch_line(trimmed, screen_pii).map_err(|e| {
                JsonlError::Invalid(format!("invalid JSONL item on line {line_no}: {e}"))
            })?;

            if parsed.custom_id.trim().is_empty() || parsed.custom_id.len() > 256 {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: custom_id must be 1..=256 non-empty characters"
                )));
            }
            if parsed.method != "POST" {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: unsupported method `{}`, expected `POST`",
                    parsed.method
                )));
            }
            if !limits.allowed_endpoints.iter().any(|e| e == &parsed.url) {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: endpoint `{}` is not in allowed_endpoints",
                    parsed.url
                )));
            }
            match &common_endpoint {
                None => common_endpoint = Some(parsed.url),
                Some(ep) if ep != &parsed.url => {
                    return Err(JsonlError::Invalid(format!(
                        "line {line_no}: mixed batch endpoints (`{ep}` vs `{}`)",
                        parsed.url
                    )));
                }
                Some(_) => {}
            }
            if !parsed.body.is_object {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: `body` must be a JSON object"
                )));
            }
            let Some(model) = parsed.body.model.as_deref() else {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: `body.model` must be a string"
                )));
            };
            if model.is_empty() || model.len() > 256 || !is_safe_resource_ref(model) {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: invalid `body.model` identifier"
                )));
            }
            match &primary_model {
                None => primary_model = Some(model.to_owned()),
                Some(pm) if pm != model => {
                    return Err(JsonlError::Invalid(format!(
                        "line {line_no}: mixed batch models (`{pm}` vs `{model}`)"
                    )));
                }
                Some(_) => {}
            }
            let cid_pii = if screen_pii {
                count_pii_findings(&parsed.custom_id)
            } else {
                0
            };
            let total_found = parsed.body.pii_findings.saturating_add(cid_pii);
            if limits.pii_screening_mode == PiiMode::Redact && total_found > 0 {
                None
            } else {
                if limits.pii_screening_mode == PiiMode::Block && total_found > 0 {
                    return Err(JsonlError::PiiBlocked(format!(
                        "PII screening blocked batch item on line {line_no} ({total_found} finding(s))"
                    )));
                }
                if let Some(dup) = seen_ids.replace(parsed.custom_id) {
                    return Err(JsonlError::Invalid(format!(
                        "line {line_no}: duplicate custom_id `{dup}`"
                    )));
                }
                if let Some(buf) = redacted_buf.as_mut() {
                    if buf.len().saturating_add(raw_line.len()) > limits.max_file_bytes {
                        return Err(JsonlError::TooLarge(format!(
                            "redacted batch input file exceeds max_file_bytes (>{})",
                            limits.max_file_bytes
                        )));
                    }
                    buf.extend_from_slice(raw_line.as_bytes());
                }
                let out_cap = parsed
                    .body
                    .per_choice_out()
                    .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS);
                let n = parsed
                    .body
                    .n
                    .unwrap_or(1)
                    .max(parsed.body.best_of.unwrap_or(1))
                    .clamp(1, 128);
                Some((total_found, out_cap, n))
            }
        } else {
            None
        };

        let (found, per_choice_out, n_choices) = if let Some(done) = streamed_done {
            done
        } else {
            let strict: StrictBatchInputLine = json::parse_str(trimmed).map_err(|e| {
                JsonlError::Invalid(format!("invalid JSONL item on line {line_no}: {e}"))
            })?;
            let mut parsed = BatchInputLine {
                custom_id: strict.custom_id,
                method: strict.method,
                url: strict.url,
                body: strict.body.0,
            };

            if parsed.custom_id.trim().is_empty() || parsed.custom_id.len() > 256 {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: custom_id must be 1..=256 non-empty characters"
                )));
            }
            if parsed.method != "POST" {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: unsupported method `{}`, expected `POST`",
                    parsed.method
                )));
            }
            if !limits.allowed_endpoints.iter().any(|e| e == &parsed.url) {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: endpoint `{}` is not in allowed_endpoints",
                    parsed.url
                )));
            }
            match &common_endpoint {
                None => common_endpoint = Some(parsed.url.clone()),
                Some(ep) if ep != &parsed.url => {
                    return Err(JsonlError::Invalid(format!(
                        "line {line_no}: mixed batch endpoints (`{ep}` vs `{}`)",
                        parsed.url
                    )));
                }
                Some(_) => {}
            }
            if !parsed.body.is_object() {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: `body` must be a JSON object"
                )));
            }
            let Some(model) = parsed.body.get("model").and_then(Value::as_str) else {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: `body.model` must be a string"
                )));
            };
            if model.is_empty() || model.len() > 256 || !is_safe_resource_ref(model) {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: invalid `body.model` identifier"
                )));
            }
            match &primary_model {
                None => primary_model = Some(model.to_owned()),
                Some(pm) if pm != model => {
                    return Err(JsonlError::Invalid(format!(
                        "line {line_no}: mixed batch models (`{pm}` vs `{model}`)"
                    )));
                }
                Some(_) => {}
            }

            let found = match limits.pii_screening_mode {
                PiiMode::Off => 0u32,
                PiiMode::Audit => count_pii_findings(&parsed.custom_id)
                    .saturating_add(count_body_pii(&parsed.body)),
                PiiMode::Block => {
                    let n = count_pii_findings(&parsed.custom_id)
                        .saturating_add(count_body_pii(&parsed.body));
                    if n > 0 {
                        return Err(JsonlError::PiiBlocked(format!(
                            "PII screening blocked batch item on line {line_no} ({n} finding(s))"
                        )));
                    }
                    0
                }
                PiiMode::Redact => {
                    let mut n = 0u32;
                    if let Some((redacted_id, cid_n)) = redact_pii_text_if_needed(&parsed.custom_id)
                    {
                        if redacted_id.len() > 256 {
                            return Err(JsonlError::PiiBlocked(format!(
                                "line {line_no}: redacted custom_id exceeds 256 bytes"
                            )));
                        }
                        parsed.custom_id = redacted_id;
                        n = n.saturating_add(cid_n);
                    }
                    n = n.saturating_add(redact_body_pii(&mut parsed.body));
                    if n > 0 {
                        let buf = redacted_buf.get_or_insert_with(|| {
                            let mut b = Vec::with_capacity(raw.len());
                            b.extend_from_slice(&raw[..line_start]);
                            b
                        });
                        let encoded = json::to_vec(&parsed).map_err(|_| {
                            JsonlError::Invalid(String::from(
                                "failed to serialize redacted batch item",
                            ))
                        })?;
                        if buf.len().saturating_add(encoded.len()).saturating_add(1)
                            > limits.max_file_bytes
                        {
                            return Err(JsonlError::TooLarge(format!(
                                "redacted batch input file exceeds max_file_bytes ({} > {})",
                                buf.len().saturating_add(encoded.len()).saturating_add(1),
                                limits.max_file_bytes
                            )));
                        }
                        buf.extend_from_slice(&encoded);
                        buf.push(b'\n');
                    } else if let Some(buf) = redacted_buf.as_mut() {
                        if buf.len().saturating_add(raw_line.len()) > limits.max_file_bytes {
                            return Err(JsonlError::TooLarge(format!(
                                "redacted batch input file exceeds max_file_bytes (>{})",
                                limits.max_file_bytes
                            )));
                        }
                        buf.extend_from_slice(raw_line.as_bytes());
                    }
                    n
                }
            };

            if !seen_ids.insert(parsed.custom_id.clone()) {
                return Err(JsonlError::Invalid(format!(
                    "line {line_no}: duplicate custom_id `{}`",
                    parsed.custom_id
                )));
            }

            let out_cap = read_max_output_tokens(&parsed.body).unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS);
            let n = parsed
                .body
                .get("n")
                .and_then(value_to_pos_u64)
                .unwrap_or(1)
                .max(
                    parsed
                        .body
                        .get("best_of")
                        .and_then(value_to_pos_u64)
                        .unwrap_or(1),
                )
                .clamp(1, 128);

            if retain_open {
                if cap_for_projection {
                    let mut item_bytes = 0usize;
                    let (_, exhausted) =
                        walk_item_projection_slots(&parsed, &mut |role, content| {
                            let add = PROJECTION_SLOT_OVERHEAD
                                .saturating_add(json_escaped_str_len(role))
                                .saturating_add(json_escaped_str_len(&content));
                            if retain_proj_bytes
                                .saturating_add(item_bytes)
                                .saturating_add(add)
                                > MAX_PROJECTION_BYTES
                            {
                                return false;
                            }
                            item_bytes = item_bytes.saturating_add(add);
                            true
                        });
                    if exhausted {
                        retain_open = false;
                    } else {
                        retain_proj_bytes = retain_proj_bytes.saturating_add(item_bytes);
                        retain_raw_bytes = retain_raw_bytes.saturating_add(raw_line.len());
                        items.push(parsed);
                        retained_prefix_end = redacted_buf.as_ref().map_or(byte_offset, Vec::len);
                    }
                } else {
                    items.push(parsed);
                    retained_prefix_end = redacted_buf.as_ref().map_or(byte_offset, Vec::len);
                }
            }

            (found, out_cap, n)
        };

        pii_findings = pii_findings.saturating_add(found);
        let out_est = per_choice_out.saturating_mul(n_choices);
        estimated_input_tokens = estimated_input_tokens.saturating_add(in_est);
        estimated_output_tokens = estimated_output_tokens.saturating_add(out_est);
        item_count = item_count.saturating_add(1);
    }

    if item_count == 0 {
        return Err(JsonlError::Invalid(String::from(
            "batch JSONL file contains zero requests",
        )));
    }

    if limits.max_estimated_tokens_per_batch > 0 {
        let total_est = estimated_input_tokens.saturating_add(estimated_output_tokens);
        if total_est > limits.max_estimated_tokens_per_batch {
            return Err(JsonlError::Invalid(format!(
                "estimated batch tokens ({total_est}) exceed max_estimated_tokens_per_batch ({})",
                limits.max_estimated_tokens_per_batch
            )));
        }
    }

    if retain_open {
        retained_prefix_end = redacted_buf.as_ref().map_or(raw.len(), Vec::len);
    }

    Ok(TypedBatchJsonlAnalysis {
        analysis: BatchJsonlAnalysis {
            items,
            item_count,
            primary_model,
            endpoint: common_endpoint,
            estimated_input_tokens,
            estimated_output_tokens,
            pii_findings,
            screened_bytes: redacted_buf,
        },
        retained_prefix_end,
    })
}

pub(crate) fn json_escaped_str_len(s: &str) -> usize {
    let mut len = 0usize;
    for b in s.bytes() {
        len += match b {
            b'"' | b'\\' | b'\n' | b'\r' | b'\t' | 0x08 | 0x0c => 2,
            0x00..=0x1f => 6,
            _ => 1,
        };
    }
    len
}

fn is_finite_json_number(v: &Value) -> bool {
    v.as_number().is_some_and(|n| n.as_str().len() <= 64)
        && (v.as_i64().is_some() || v.as_u64().is_some() || v.as_f64().is_some_and(f64::is_finite))
}

fn is_allowlisted_body_entry(key: &str, v: &Value) -> bool {
    match key {
        "instructions" | "messages" | "input" | "prompt" => true,
        "model" => v
            .as_str()
            .is_some_and(|s| !s.is_empty() && s.len() <= 256 && is_safe_resource_ref(s)),
        "temperature"
        | "top_p"
        | "max_tokens"
        | "max_completion_tokens"
        | "max_output_tokens"
        | "n"
        | "seed"
        | "presence_penalty"
        | "frequency_penalty"
        | "top_logprobs"
        | "best_of"
        | "dimensions" => is_finite_json_number(v),
        "logprobs" => v.is_boolean() || is_finite_json_number(v),
        "echo" | "stream" | "store" | "parallel_tool_calls" | "background" => v.is_boolean(),
        "service_tier" => v
            .as_str()
            .is_some_and(|s| matches!(s, "auto" | "default" | "flex" | "priority" | "scale")),
        "reasoning_effort" => v
            .as_str()
            .is_some_and(|s| matches!(s, "none" | "minimal" | "low" | "medium" | "high" | "xhigh")),
        "encoding_format" => v.as_str().is_some_and(|s| matches!(s, "float" | "base64")),
        "truncation" => v.as_str().is_some_and(|s| matches!(s, "auto" | "disabled")),
        "verbosity" => v
            .as_str()
            .is_some_and(|s| matches!(s, "low" | "medium" | "high")),
        "modalities" => v.as_array().is_some_and(|arr| {
            arr.len() <= 4
                && arr.iter().all(|el| {
                    el.as_str()
                        .is_some_and(|s| matches!(s, "text" | "audio" | "image"))
                })
        }),
        _ => false,
    }
}

fn extract_role_checked(obj: &json::Map) -> (&str, bool) {
    match obj.get("role") {
        None => ("user", true),
        Some(v) if v.is_null() => ("user", true),
        Some(v) => match v.as_str() {
            Some(s) => (s, true),
            None => ("user", false),
        },
    }
}

fn has_unprojected_msg_fields(obj: &json::Map) -> bool {
    obj.iter()
        .any(|(k, v)| !v.is_null() && !matches!(k.as_str(), "role" | "content"))
}

fn walk_item_projection_slots<'a>(
    item: &'a BatchInputLine,
    emit: &mut impl FnMut(&'a str, Cow<'a, str>) -> bool,
) -> (bool, bool) {
    let mut complete = true;
    let mut exhausted = false;

    if let Some(body_obj) = item.body.as_object() {
        if body_obj
            .iter()
            .any(|(k, v)| !v.is_null() && !is_allowlisted_body_entry(k, v))
        {
            complete = false;
        }
    }

    if let Some(inst) = item.body.get("instructions") {
        if let Some(s) = inst.as_str() {
            if !emit("system", Cow::Borrowed(s)) {
                return (false, true);
            }
        } else if !inst.is_null() {
            complete = false;
        }
    }

    if let Some(msgs) = item.body.get("messages") {
        if let Some(arr) = msgs.as_array() {
            for m in arr {
                if let Some(obj) = m.as_object() {
                    if has_unprojected_msg_fields(obj) {
                        complete = false;
                    }
                    let (role, role_ok) = extract_role_checked(obj);
                    if !role_ok {
                        complete = false;
                    }
                    let (content, ok) = extract_message_text_checked(obj.get("content"));
                    if !ok {
                        complete = false;
                    }
                    if !emit(role, content) {
                        exhausted = true;
                        break;
                    }
                } else {
                    complete = false;
                }
            }
            if exhausted {
                return (false, true);
            }
        } else if !msgs.is_null() {
            complete = false;
        }
    }

    if let Some(input) = item.body.get("input") {
        if let Some(s) = input.as_str() {
            if !emit("user", Cow::Borrowed(s)) {
                return (false, true);
            }
        } else if let Some(arr) = input.as_array() {
            for el in arr {
                if let Some(s) = el.as_str() {
                    if !emit("user", Cow::Borrowed(s)) {
                        exhausted = true;
                        break;
                    }
                } else if let Some(obj) = el.as_object() {
                    if has_unprojected_msg_fields(obj) {
                        complete = false;
                    }
                    if obj.contains_key("content") {
                        let (role, role_ok) = extract_role_checked(obj);
                        if !role_ok {
                            complete = false;
                        }
                        let (content, ok) = extract_message_text_checked(obj.get("content"));
                        if !ok {
                            complete = false;
                        }
                        if !emit(role, content) {
                            exhausted = true;
                            break;
                        }
                    } else {
                        complete = false;
                    }
                } else {
                    complete = false;
                }
            }
            if exhausted {
                return (false, true);
            }
        } else if !input.is_null() {
            complete = false;
        }
    }

    if let Some(prompt) = item.body.get("prompt") {
        if let Some(s) = prompt.as_str() {
            if !emit("user", Cow::Borrowed(s)) {
                return (false, true);
            }
        } else if let Some(arr) = prompt.as_array() {
            for el in arr {
                if let Some(s) = el.as_str() {
                    if !emit("user", Cow::Borrowed(s)) {
                        exhausted = true;
                        break;
                    }
                } else {
                    complete = false;
                }
            }
            if exhausted {
                return (false, true);
            }
        } else if !prompt.is_null() {
            complete = false;
        }
    }

    (complete, false)
}

/// Build the `CONVERSATION` JSON document for `RQ_PROJECT` guardrail/PII hooks, capped at
/// [`MAX_PROJECTION_BYTES`]. Returns `(conversation_json, is_complete)`.
#[must_use]
pub fn build_conversation_projection(items: &[BatchInputLine]) -> (Vec<u8>, bool) {
    #[derive(Serialize)]
    struct ProjMsg<'a> {
        role: &'a str,
        content: Cow<'a, str>,
    }
    #[derive(Serialize)]
    struct ProjDoc<'a> {
        messages: Vec<ProjMsg<'a>>,
    }

    let mut msgs = Vec::new();
    let mut approx_bytes = PROJECTION_DOC_OVERHEAD;
    let mut complete = true;

    for item in items {
        let (item_complete, exhausted) = walk_item_projection_slots(item, &mut |role, content| {
            let add = PROJECTION_SLOT_OVERHEAD
                .saturating_add(json_escaped_str_len(role))
                .saturating_add(json_escaped_str_len(&content));
            if approx_bytes.saturating_add(add) > MAX_PROJECTION_BYTES {
                return false;
            }
            approx_bytes = approx_bytes.saturating_add(add);
            msgs.push(ProjMsg { role, content });
            true
        });
        if !item_complete {
            complete = false;
        }
        if exhausted {
            complete = false;
            break;
        }
    }

    let doc = ProjDoc { messages: msgs };
    let Ok(bytes) = json::to_vec(&doc) else {
        return (br#"{"messages":[]}"#.to_vec(), false);
    };
    if bytes.len() > MAX_PROJECTION_BYTES {
        return (br#"{"messages":[]}"#.to_vec(), false);
    }
    (bytes, complete)
}

fn projected_slot_count(items: &[BatchInputLine]) -> usize {
    let mut count = 0usize;
    let mut approx_bytes = PROJECTION_DOC_OVERHEAD;

    for item in items {
        let (_, exhausted) = walk_item_projection_slots(item, &mut |role, content| {
            let add = PROJECTION_SLOT_OVERHEAD
                .saturating_add(json_escaped_str_len(role))
                .saturating_add(json_escaped_str_len(&content));
            if approx_bytes.saturating_add(add) > MAX_PROJECTION_BYTES {
                return false;
            }
            approx_bytes = approx_bytes.saturating_add(add);
            count += 1;
            true
        });
        if exhausted {
            break;
        }
    }

    count
}

fn apply_text_to_content_field(val: &mut Value, key: &str, new_text: &str) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    match obj.get_mut(key) {
        None => {
            if new_text.is_empty() {
                return;
            }
        }
        Some(existing) => {
            if existing.as_str() == Some(new_text) {
                return;
            }
            if !existing.is_string() && extract_message_text(Some(existing)) == new_text {
                return;
            }
            if let Some(arr) = existing.as_array_mut() {
                let mut replaced = false;
                arr.retain_mut(|part| {
                    if part.is_string() {
                        if !replaced {
                            *part = Value::String(new_text.to_owned());
                            replaced = true;
                            return true;
                        }
                        return false;
                    }
                    let is_text_part = part.as_object().is_some_and(|pobj| {
                        let type_ok = match pobj.get("type") {
                            None | Some(Value::Null) => true,
                            Some(Value::String(t)) => {
                                matches!(t.as_str(), "text" | "input_text" | "output_text")
                            }
                            Some(_) => false,
                        };
                        type_ok && pobj.get("text").and_then(Value::as_str).is_some()
                    });
                    if is_text_part {
                        if !replaced {
                            if let Some(pobj) = part.as_object_mut() {
                                pobj.insert(
                                    String::from("text"),
                                    Value::String(new_text.to_owned()),
                                );
                            }
                            replaced = true;
                            true
                        } else {
                            false
                        }
                    } else {
                        true
                    }
                });
                if replaced {
                    return;
                }
            }
        }
    }
    obj.insert(String::from(key), Value::String(new_text.to_owned()));
}

fn apply_string_slot(val: &mut Value, new_text: Option<&str>) {
    if let Some(text) = new_text {
        if val.as_str() != Some(text) {
            *val = Value::String(text.to_owned());
        }
    }
}

/// Apply a hook's `REWRITE` conversation JSON (`{"messages":[{"role":...,"content":...}]}`) back
/// into the parsed JSONL batch items and re-serialize as JSONL bytes.
pub fn apply_conversation_rewrite(
    items: &mut [BatchInputLine],
    rewrite_json: &[u8],
) -> Result<Vec<u8>, String> {
    #[derive(Deserialize)]
    struct RewriteMsg {
        content: Option<String>,
    }
    #[derive(Deserialize)]
    struct RewriteDoc {
        messages: Vec<RewriteMsg>,
    }

    let doc: RewriteDoc =
        json::parse(rewrite_json).map_err(|_| String::from("invalid rewrite conversation JSON"))?;
    let expected_slots = projected_slot_count(items);
    if doc.messages.len() != expected_slots {
        return Err(format!(
            "rewrite message count mismatch: expected {expected_slots}, got {}",
            doc.messages.len()
        ));
    }

    let mut cursor = 0usize;
    'items: for item in items.iter_mut() {
        let Some(body_obj) = item.body.as_object_mut() else {
            continue;
        };
        if let Some(inst_val) = body_obj.get_mut("instructions") {
            if inst_val.is_string() {
                let Some(rw) = doc.messages.get(cursor) else {
                    break 'items;
                };
                cursor += 1;
                apply_string_slot(inst_val, rw.content.as_deref());
            }
        }
        if let Some(msgs_arr) = body_obj.get_mut("messages").and_then(Value::as_array_mut) {
            for m in msgs_arr.iter_mut() {
                if !m.is_object() {
                    continue;
                }
                let Some(rw) = doc.messages.get(cursor) else {
                    break 'items;
                };
                cursor += 1;
                if let Some(text) = rw.content.as_deref() {
                    apply_text_to_content_field(m, "content", text);
                }
            }
        }
        if let Some(input_val) = body_obj.get_mut("input") {
            if input_val.is_string() {
                let Some(rw) = doc.messages.get(cursor) else {
                    break 'items;
                };
                cursor += 1;
                apply_string_slot(input_val, rw.content.as_deref());
            } else if let Some(arr) = input_val.as_array_mut() {
                for el in arr.iter_mut() {
                    if el.is_string() {
                        let Some(rw) = doc.messages.get(cursor) else {
                            break 'items;
                        };
                        cursor += 1;
                        apply_string_slot(el, rw.content.as_deref());
                    } else if el.as_object().is_some_and(|o| o.contains_key("content")) {
                        let Some(rw) = doc.messages.get(cursor) else {
                            break 'items;
                        };
                        cursor += 1;
                        if let Some(text) = rw.content.as_deref() {
                            apply_text_to_content_field(el, "content", text);
                        }
                    }
                }
            }
        }
        if let Some(prompt_val) = body_obj.get_mut("prompt") {
            if prompt_val.is_string() {
                let Some(rw) = doc.messages.get(cursor) else {
                    break 'items;
                };
                cursor += 1;
                apply_string_slot(prompt_val, rw.content.as_deref());
            } else if let Some(arr) = prompt_val.as_array_mut() {
                for el in arr.iter_mut() {
                    if el.is_string() {
                        let Some(rw) = doc.messages.get(cursor) else {
                            break 'items;
                        };
                        cursor += 1;
                        apply_string_slot(el, rw.content.as_deref());
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(items.len().saturating_mul(256));
    for item in items.iter() {
        let encoded = json::to_vec(item)
            .map_err(|_| String::from("failed to serialize rewritten batch item"))?;
        out.extend_from_slice(&encoded);
        out.push(b'\n');
    }
    Ok(out)
}

/// Extract plain text from a message content field (string or content-part array).
#[must_use]
pub fn extract_message_text(val: Option<&Value>) -> String {
    extract_message_text_checked(val).0.into_owned()
}

fn extract_message_text_checked(val: Option<&Value>) -> (Cow<'_, str>, bool) {
    let Some(v) = val else {
        return (Cow::Borrowed(""), true);
    };
    if v.is_null() {
        return (Cow::Borrowed(""), true);
    }
    if let Some(s) = v.as_str() {
        return (Cow::Borrowed(s), true);
    }
    if let Some(arr) = v.as_array() {
        let mut out = String::new();
        let mut all_text = true;
        for part in arr {
            if let Some(s) = part.as_str() {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(s);
            } else if let Some(obj) = part.as_object() {
                let is_text_type = match obj.get("type") {
                    None => true,
                    Some(tv) if tv.is_null() => true,
                    Some(tv) => matches!(tv.as_str(), Some("text" | "input_text" | "output_text")),
                };
                if is_text_type {
                    if obj
                        .iter()
                        .any(|(k, pv)| !pv.is_null() && !matches!(k.as_str(), "type" | "text"))
                    {
                        all_text = false;
                    }
                    if let Some(t) = obj.get("text").and_then(Value::as_str) {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(t);
                    } else {
                        all_text = false;
                    }
                } else {
                    all_text = false;
                }
            } else {
                all_text = false;
            }
        }
        return (Cow::Owned(out), all_text);
    }
    (Cow::Borrowed(""), false)
}

/// Screen `CreateBatchRequest.metadata` keys and values under `mode`.
pub(crate) fn screen_metadata_pii(
    meta: &mut BTreeMap<String, String>,
    mode: PiiMode,
) -> Result<u32, String> {
    match mode {
        PiiMode::Off => Ok(0),
        PiiMode::Audit => Ok(meta.iter().fold(0u32, |acc, (k, v)| {
            acc.saturating_add(count_pii_findings(k))
                .saturating_add(count_pii_findings(v))
        })),
        PiiMode::Block => {
            let n = meta.iter().fold(0u32, |acc, (k, v)| {
                acc.saturating_add(count_pii_findings(k))
                    .saturating_add(count_pii_findings(v))
            });
            if n > 0 {
                return Err(format!(
                    "PII screening blocked batch metadata ({n} finding(s))"
                ));
            }
            Ok(0)
        }
        PiiMode::Redact => {
            let any_key_pii = meta.keys().any(|k| count_pii_findings(k) > 0);
            if !any_key_pii {
                let mut total = 0u32;
                for v in meta.values_mut() {
                    if let Some((redacted, n)) = redact_pii_text_if_needed(v) {
                        *v = redacted;
                        total = total.saturating_add(n);
                    }
                }
                return Ok(total);
            }
            let old = std::mem::take(meta);
            let mut total = 0u32;
            for (k, v) in old {
                let (new_k, kn) = redact_pii_text_if_needed(&k).unwrap_or((k, 0));
                let (new_v, vn) = redact_pii_text_if_needed(&v).unwrap_or((v, 0));
                total = total.saturating_add(kn).saturating_add(vn);
                if meta.insert(new_k, new_v).is_some() {
                    return Err(String::from("PII redaction caused duplicate metadata keys"));
                }
            }
            Ok(total)
        }
    }
}

fn count_body_pii(body: &Value) -> u32 {
    let Some(obj) = body.as_object() else {
        return 0;
    };
    let mut total = 0u32;
    for (k, v) in obj {
        if k == "model" && v.is_string() {
            continue;
        }
        total = total.saturating_add(count_pii_findings(k));
        total = total.saturating_add(count_value_pii(v));
    }
    total
}

fn count_value_pii(val: &Value) -> u32 {
    match val {
        Value::String(s) => count_pii_findings(s),
        Value::Array(arr) => arr
            .iter()
            .fold(0u32, |acc, v| acc.saturating_add(count_value_pii(v))),
        Value::Object(obj) => obj.iter().fold(0u32, |acc, (k, v)| {
            acc.saturating_add(count_pii_findings(k))
                .saturating_add(count_value_pii(v))
        }),
        _ => 0,
    }
}

fn redact_body_pii(body: &mut Value) -> u32 {
    let Some(obj) = body.as_object_mut() else {
        return 0;
    };
    redact_object_pii(obj, true)
}

fn redact_object_pii(obj: &mut json::Map, skip_model_str: bool) -> u32 {
    let any_key_pii = obj.iter().any(|(k, v)| {
        !(skip_model_str && k == "model" && v.is_string()) && count_pii_findings(k) > 0
    });
    if !any_key_pii {
        let mut total = 0u32;
        for (k, v) in obj.iter_mut() {
            if skip_model_str && k == "model" && v.is_string() {
                continue;
            }
            total = total.saturating_add(redact_value_pii(v));
        }
        return total;
    }
    let old = std::mem::take(obj);
    let mut total = 0u32;
    let mut next_suffix: BTreeMap<String, usize> = BTreeMap::new();
    for (k, mut v) in old {
        if skip_model_str && k == "model" && v.is_string() {
            obj.insert(k, v);
            continue;
        }
        let (mut new_k, kn) = redact_pii_text_if_needed(&k).unwrap_or((k, 0));
        total = total.saturating_add(kn);
        total = total.saturating_add(redact_value_pii(&mut v));
        if obj.contains_key(&new_k) {
            let base = new_k;
            let n = next_suffix.entry(base.clone()).or_insert(2);
            loop {
                let candidate = format!("{base}_{n}");
                *n = n.saturating_add(1);
                if !obj.contains_key(&candidate) {
                    new_k = candidate;
                    break;
                }
            }
        }
        obj.insert(new_k, v);
    }
    total
}

fn redact_value_pii(val: &mut Value) -> u32 {
    match val {
        Value::String(s) => {
            if let Some((redacted, n)) = redact_pii_text_if_needed(s) {
                *s = redacted;
                return n;
            }
            0
        }
        Value::Array(arr) => arr
            .iter_mut()
            .fold(0u32, |acc, v| acc.saturating_add(redact_value_pii(v))),
        Value::Object(obj) => redact_object_pii(obj, false),
        _ => 0,
    }
}

/// Zero-allocation scanner returning the number of PII findings in `text`.
#[must_use]
pub(crate) fn count_pii_findings(text: &str) -> u32 {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut boundary = 0usize;
    let mut findings = 0u32;

    while i < bytes.len() {
        if let Some((_, end)) = next_pii_match(bytes, i, boundary) {
            findings = findings.saturating_add(1);
            i = end;
            boundary = end;
            continue;
        }
        if bytes[i] < 0x80 {
            i += 1;
        } else {
            let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
            i += ch_len;
        }
    }

    findings
}

/// Single-pass deterministic PII redactor. Returns `None` without allocating when no PII matches.
#[must_use]
pub(crate) fn redact_pii_text_if_needed(text: &str) -> Option<(String, u32)> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut last_copy = 0usize;
    let mut findings = 0u32;
    let mut out = None::<String>;

    while i < bytes.len() {
        if let Some((tag, end)) = next_pii_match(bytes, i, last_copy) {
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last_copy..i]);
            buf.push_str(tag);
            last_copy = end;
            i = end;
            findings = findings.saturating_add(1);
            continue;
        }
        if bytes[i] < 0x80 {
            i += 1;
        } else {
            let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
            i += ch_len;
        }
    }

    out.map(|mut buf| {
        buf.push_str(&text[last_copy..]);
        (buf, findings)
    })
}

fn next_pii_match(bytes: &[u8], i: usize, boundary: usize) -> Option<(&'static str, usize)> {
    // US SSN: NNN-NN-NNNN bounded by non-digits.
    if i + 11 <= bytes.len()
        && is_ssn_at(bytes, i)
        && (i == boundary || !bytes[i - 1].is_ascii_digit())
        && (i + 11 == bytes.len() || !bytes[i + 11].is_ascii_digit())
    {
        return Some(("[REDACTED:SSN]", i + 11));
    }

    // OpenAI-style secret key (`sk-...` of length >= 20).
    if bytes[i..].starts_with(b"sk-") && (i == boundary || !is_token_char(bytes[i - 1])) {
        let mut end = i + 3;
        while end < bytes.len() && is_token_char(bytes[end]) {
            end += 1;
        }
        if end - i >= 20 {
            return Some(("[REDACTED:API_KEY]", end));
        }
    }

    // AWS access key (`AKIA` + 16 uppercase alphanumeric chars).
    if i + 20 <= bytes.len()
        && bytes[i..i + 4] == *b"AKIA"
        && (i == boundary || !bytes[i - 1].is_ascii_alphanumeric())
        && bytes[i + 4..i + 20]
            .iter()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        && (i + 20 == bytes.len() || !bytes[i + 20].is_ascii_alphanumeric())
    {
        return Some(("[REDACTED:AWS_KEY]", i + 20));
    }

    // Luhn-validated 16-digit PAN (contiguous or 4x4 with '-' or ' ').
    if bytes[i].is_ascii_digit() && (i == boundary || !bytes[i - 1].is_ascii_digit()) {
        if let Some(end) = match_luhn_pan_at(bytes, i) {
            return Some(("[REDACTED:PAN]", end));
        }
    }

    // Email address (`local@domain.tld`).
    if is_email_local(bytes[i]) && (i == boundary || !is_email_local(bytes[i - 1])) {
        if let Some(end) = match_email_at(bytes, i) {
            return Some(("[REDACTED:EMAIL]", end));
        }
    }

    None
}

fn is_ssn_at(b: &[u8], i: usize) -> bool {
    b[i].is_ascii_digit()
        && b[i + 1].is_ascii_digit()
        && b[i + 2].is_ascii_digit()
        && b[i + 3] == b'-'
        && b[i + 4].is_ascii_digit()
        && b[i + 5].is_ascii_digit()
        && b[i + 6] == b'-'
        && b[i + 7].is_ascii_digit()
        && b[i + 8].is_ascii_digit()
        && b[i + 9].is_ascii_digit()
        && b[i + 10].is_ascii_digit()
}

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn is_email_local(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-')
}

fn is_email_domain(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'.' || b == b'-'
}

fn match_email_at(b: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    while i < b.len() && is_email_local(b[i]) {
        i += 1;
    }
    if i == start || i >= b.len() || b[i] != b'@' {
        return None;
    }
    i += 1;
    let dom_start = i;
    while i < b.len() && is_email_domain(b[i]) {
        i += 1;
    }
    let mut trimmed_domain = &b[dom_start..i];
    while let Some(&last) = trimmed_domain.last() {
        if last == b'.' || last == b'-' {
            trimmed_domain = &trimmed_domain[..trimmed_domain.len() - 1];
        } else {
            break;
        }
    }
    let dot = trimmed_domain.iter().rposition(|&c| c == b'.')?;
    if dot == 0 || trimmed_domain.len() - dot - 1 < 2 {
        return None;
    }
    let tld = &trimmed_domain[dot + 1..];
    if !tld.iter().all(u8::is_ascii_alphabetic) {
        return None;
    }
    Some(dom_start + trimmed_domain.len())
}

fn match_luhn_pan_at(b: &[u8], start: usize) -> Option<usize> {
    let mut digits = [0u8; 16];
    let mut count = 0usize;
    let mut i = start;
    while i < b.len() && count < 16 {
        let c = b[i];
        if c.is_ascii_digit() {
            digits[count] = c - b'0';
            count += 1;
            i += 1;
        } else if (c == b'-' || c == b' ') && count > 0 && count.is_multiple_of(4) {
            i += 1;
        } else {
            break;
        }
    }
    if count != 16 {
        return None;
    }
    if i < b.len() && b[i].is_ascii_digit() {
        return None;
    }
    let mut sum = 0u32;
    for (idx, &d) in digits.iter().enumerate() {
        let mut v = u32::from(d);
        if idx.is_multiple_of(2) {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
    }
    sum.is_multiple_of(10).then_some(i)
}

/// Parse an RFC 3339 timestamp (`YYYY-MM-DDTHH:MM:SS[.frac](Z|±HH:MM)`) into Unix epoch seconds.
#[must_use]
pub fn parse_rfc3339_to_unix(s: &str) -> Option<u64> {
    let bytes = s.as_bytes();
    if bytes.len() < 20 || bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    if !matches!(bytes[10], b'T' | b't' | b' ') || bytes[13] != b':' || bytes[16] != b':' {
        return None;
    }
    if !bytes[0..4].iter().all(u8::is_ascii_digit)
        || !bytes[5..7].iter().all(u8::is_ascii_digit)
        || !bytes[8..10].iter().all(u8::is_ascii_digit)
        || !bytes[11..13].iter().all(u8::is_ascii_digit)
        || !bytes[14..16].iter().all(u8::is_ascii_digit)
        || !bytes[17..19].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: u32 = s.get(5..7)?.parse().ok()?;
    let day: u32 = s.get(8..10)?.parse().ok()?;
    let hour: u32 = s.get(11..13)?.parse().ok()?;
    let min: u32 = s.get(14..16)?.parse().ok()?;
    let sec: u32 = s.get(17..19)?.parse().ok()?;
    let max_day = days_in_month(year, month)?;
    if day < 1 || day > max_day || hour > 23 || min > 59 || sec > 60 {
        return None;
    }

    let mut rest = s.get(19..)?;
    if let Some(after_dot) = rest.strip_prefix('.') {
        let frac_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if frac_len == 0 {
            return None;
        }
        rest = &after_dot[frac_len..];
    }

    let offset_secs: i64 = if rest == "Z" || rest == "z" {
        0
    } else if rest.len() == 6 {
        let rb = rest.as_bytes();
        let sign: i64 = match rb[0] {
            b'+' => 1,
            b'-' => -1,
            _ => return None,
        };
        if rb[3] != b':'
            || !rb[1..3].iter().all(u8::is_ascii_digit)
            || !rb[4..6].iter().all(u8::is_ascii_digit)
        {
            return None;
        }
        let off_h: i64 = rest[1..3].parse().ok()?;
        let off_m: i64 = rest[4..6].parse().ok()?;
        if off_h > 23 || off_m > 59 {
            return None;
        }
        sign * (off_h * 3600 + off_m * 60)
    } else {
        return None;
    };

    let days = days_from_civil(year, month, day);
    let local_secs = days
        .checked_mul(SECS_PER_DAY)?
        .checked_add(i64::from(hour) * 3600 + i64::from(min) * 60 + i64::from(sec))?;
    let utc_secs = local_secs.checked_sub(offset_secs)?;
    u64::try_from(utc_secs).ok()
}

struct KmpPattern<'a> {
    needle: &'a [u8],
    lps: [u16; 132],
}

impl<'a> KmpPattern<'a> {
    fn new(needle: &'a [u8]) -> Option<Self> {
        if needle.is_empty() || needle.len() > 132 {
            return None;
        }
        let mut lps = [0u16; 132];
        let mut len = 0usize;
        let mut i = 1usize;
        while i < needle.len() {
            if needle[i] == needle[len] {
                len += 1;
                lps[i] = len as u16;
                i += 1;
            } else if len != 0 {
                len = usize::from(lps[len - 1]);
            } else {
                lps[i] = 0;
                i += 1;
            }
        }
        Some(Self { needle, lps })
    }

    fn for_each_match(&self, haystack: &[u8], mut on_match: impl FnMut(usize)) {
        if self.needle.len() > haystack.len() {
            return;
        }
        let mut hi = 0usize;
        let mut ni = 0usize;
        while hi < haystack.len() {
            if haystack[hi] == self.needle[ni] {
                hi += 1;
                ni += 1;
                if ni == self.needle.len() {
                    on_match(hi - ni);
                    ni = usize::from(self.lps[ni - 1]);
                }
            } else if ni != 0 {
                ni = usize::from(self.lps[ni - 1]);
            } else {
                hi += 1;
            }
        }
    }
}

fn find_boundary_line(
    body: &[u8],
    pattern: &KmpPattern<'_>,
    from: usize,
    is_first: bool,
) -> Option<(usize, usize, bool)> {
    let needle = pattern.needle;
    if needle.len() > body.len().saturating_sub(from) {
        return None;
    }
    let mut hi = from;
    let mut ni = 0usize;
    while hi < body.len() {
        if body[hi] == needle[ni] {
            hi += 1;
            ni += 1;
            if ni == needle.len() {
                let cand = hi - ni;
                let preceded_ok = if cand == 0 {
                    is_first
                } else {
                    body[cand - 1] == b'\n'
                };
                if preceded_ok {
                    let mut after = hi;
                    let is_closing = body.get(after..after + 2) == Some(b"--");
                    if is_closing {
                        after += 2;
                    }
                    while body.get(after).is_some_and(|&b| b == b' ' || b == b'\t') {
                        after += 1;
                    }
                    if body.get(after..after + 2) == Some(b"\r\n") {
                        return Some((cand, after + 2, is_closing));
                    }
                    if body.get(after) == Some(&b'\n') {
                        return Some((cand, after + 1, is_closing));
                    }
                    if is_closing && after == body.len() {
                        return Some((cand, after, true));
                    }
                }
                ni = usize::from(pattern.lps[ni - 1]);
            }
        } else if ni != 0 {
            ni = usize::from(pattern.lps[ni - 1]);
        } else {
            hi += 1;
        }
    }
    None
}

fn split_headers_body(part: &[u8]) -> Option<(&[u8], &[u8])> {
    let limit = part.len().min(64 * 1024);
    let head = &part[..limit];
    let mut i = 0usize;
    while i + 1 < head.len() {
        if head[i] == b'\n' && head[i + 1] == b'\n' {
            return Some((&part[..i], &part[i + 2..]));
        }
        if head[i] == b'\r' && head[i + 1] == b'\n' {
            if i + 3 < head.len() && head[i + 2] == b'\r' && head[i + 3] == b'\n' {
                return Some((&part[..i], &part[i + 4..]));
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    None
}
