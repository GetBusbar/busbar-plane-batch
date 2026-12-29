// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Busbar Inc and contributors

//! Configuration parsing and validation for the Batch API plane (`batches:` section).

use busbar_plugin_sdk::fail::{refused, Fail};
use busbar_plugin_sdk::json;
use serde::Deserialize;

use crate::translate::is_safe_path_id;

/// JSON Schema for the `batches:` instance settings block.
pub const SCHEMA: &str = include_str!("../settings.schema.json");

/// JSON Schema for provider-level batch keys owned by this plane (`D_PROVIDER_SCHEMA`).
pub const PROVIDER_SCHEMA: &str = r#"{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "anthropic_version": { "type": "string", "minLength": 1, "maxLength": 64, "pattern": "^[^\\u0000-\\u001f\\u007f]+$" },
    "gemini_api_version": { "type": "string", "minLength": 1, "maxLength": 32, "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$" },
    "s3_input_prefix": { "type": "string", "minLength": 5, "maxLength": 512, "pattern": "^s3://[^\\u0000-\\u0020\\u007f]+$" },
    "s3_output_prefix": { "type": "string", "minLength": 5, "maxLength": 512, "pattern": "^s3://[^\\u0000-\\u0020\\u007f]+$" },
    "bedrock_role_arn": { "type": "string", "minLength": 10, "maxLength": 512, "pattern": "^arn:[^\\u0000-\\u0020\\u007f]+$" },
    "batch_discount_percent": { "type": "integer", "minimum": 0, "maximum": 100 }
  }
}"#;

/// Default maximum batch input file size (32 MiB, matching Busbar 1.6.0 `request_body_max_bytes`).
const DEFAULT_MAX_FILE_BYTES: usize = 32 * 1024 * 1024;
/// OpenAI Batch API documented hard ceiling for batch JSONL files (200 MiB).
pub(crate) const OPENAI_MAX_FILE_BYTES: usize = 200 * 1024 * 1024;
/// OpenAI Batch API maximum requests per single batch file.
pub(crate) const DEFAULT_MAX_REQUESTS_PER_BATCH: usize = 50_000;
/// Maximum number of 56 KiB staging chunks stored in core `LK_CALLER` records for inline-batch providers.
const DEFAULT_MAX_INLINE_STAGE_CHUNKS: usize = 32;
/// Maximum record TTL enforced by core (30 days in seconds).
pub(crate) const MAX_RECORD_TTL_SECS: u64 = 30 * 24 * 3600;
/// Default OpenAI batch completion window in seconds (24 hours).
pub const DEFAULT_COMPLETION_WINDOW_SECS: u32 = 86_400;

/// Built-in deterministic PII screening behavior on JSONL batch items.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PiiMode {
    /// Skip built-in pattern screening (external `RQ_PROJECT` guardrail hooks still run when configured).
    Off,
    /// Emit audit rows when PII patterns are detected, but allow submission.
    #[default]
    Audit,
    /// Redact detected PII tokens in-place before forwarding upstream and emit an audit row.
    Redact,
    /// Reject the upload or batch submission with HTTP 400 and `AUDIT_REJECTED`.
    Block,
}

/// Validated operational limits for the Batch API plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Maximum accepted file upload size in bytes.
    pub max_file_bytes: usize,
    /// Maximum JSONL request lines allowed in one batch input file.
    pub max_requests_per_batch: usize,
    /// Optional pre-flight cap on estimated total tokens per batch (0 disables).
    pub max_estimated_tokens_per_batch: u64,
    /// Maximum number of core record chunks used when staging files for inline-batch providers.
    pub max_inline_stage_chunks: usize,
    /// Default completion window string (currently `"24h"`).
    pub default_completion_window: String,
    /// Default file metadata TTL in seconds.
    pub default_file_ttl_secs: u64,
    /// Built-in PII screening mode for JSONL items.
    pub pii_screening_mode: PiiMode,
    /// Permitted OpenAI Batch API target endpoints.
    pub allowed_endpoints: Vec<String>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_requests_per_batch: DEFAULT_MAX_REQUESTS_PER_BATCH,
            max_estimated_tokens_per_batch: 0,
            max_inline_stage_chunks: DEFAULT_MAX_INLINE_STAGE_CHUNKS,
            default_completion_window: String::from("24h"),
            default_file_ttl_secs: MAX_RECORD_TTL_SECS,
            pii_screening_mode: PiiMode::Audit,
            allowed_endpoints: vec![
                String::from("/v1/chat/completions"),
                String::from("/v1/embeddings"),
                String::from("/v1/completions"),
                String::from("/v1/responses"),
            ],
        }
    }
}

/// Parsed instance settings for [`crate::BatchPlane`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Settings {
    /// Operational limits and screening policy.
    pub limits: Limits,
}

/// Provider-entry keys parsed from `Target::provider()` JSON.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderOptions {
    /// Optional `anthropic-version` header override (default `"2023-06-01"`).
    #[serde(default)]
    pub anthropic_version: Option<String>,
    /// Optional Gemini API version path prefix (default `"v1beta"`).
    #[serde(default)]
    pub gemini_api_version: Option<String>,
    /// Optional S3 URI prefix for Bedrock batch input files (e.g. `s3://bucket/in/`).
    #[serde(default)]
    pub s3_input_prefix: Option<String>,
    /// Optional S3 URI prefix for Bedrock batch output files (e.g. `s3://bucket/out/`).
    #[serde(default)]
    pub s3_output_prefix: Option<String>,
    /// Optional IAM role ARN for AWS Bedrock `CreateModelInvocationJob`.
    #[serde(default)]
    pub bedrock_role_arn: Option<String>,
    /// Validated operator metadata hint (0..=100; not applied to token unit counts).
    #[serde(default)]
    pub batch_discount_percent: Option<u8>,
}

impl ProviderOptions {
    /// Parse `Target::provider()` JSON, defaulting cleanly on `{}` or empty text.
    pub fn parse(raw: &str) -> Result<Self, Fail> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "{}" {
            return Ok(Self::default());
        }
        let val: json::Value = json::parse_str(trimmed).map_err(|_| {
            Fail::refused_because(refused::R_CONFIG, "invalid batch provider options")
        })?;
        let json::Value::Object(map) = val else {
            return Err(Fail::refused_because(
                refused::R_CONFIG,
                "batch provider options must be a JSON object",
            ));
        };
        let mut opts = Self::default();
        for (key, value) in map {
            if value.is_null() {
                return Err(Fail::refused_because(
                    refused::R_CONFIG,
                    "batch provider options must not contain null values",
                ));
            }
            match key.as_str() {
                "anthropic_version" => {
                    let ver = value.as_str().ok_or_else(|| {
                        Fail::refused_because(
                            refused::R_CONFIG,
                            "invalid provider option `anthropic_version`",
                        )
                    })?;
                    if !(1..=64).contains(&ver.len()) || ver.bytes().any(|b| b.is_ascii_control()) {
                        return Err(Fail::refused_because(
                            refused::R_CONFIG,
                            "invalid provider option `anthropic_version`",
                        ));
                    }
                    opts.anthropic_version = Some(ver.to_owned());
                }
                "gemini_api_version" => {
                    let ver = value.as_str().ok_or_else(|| {
                        Fail::refused_because(
                            refused::R_CONFIG,
                            "invalid provider option `gemini_api_version`",
                        )
                    })?;
                    if !(1..=32).contains(&ver.len()) || !is_safe_path_id(ver) || ver.contains(':')
                    {
                        return Err(Fail::refused_because(
                            refused::R_CONFIG,
                            "invalid provider option `gemini_api_version`",
                        ));
                    }
                    opts.gemini_api_version = Some(ver.to_owned());
                }
                "s3_input_prefix" | "s3_output_prefix" => {
                    let prefix = value.as_str().ok_or_else(|| {
                        Fail::refused_because(
                            refused::R_CONFIG,
                            format!("invalid provider option `{key}`"),
                        )
                    })?;
                    if !(5..=512).contains(&prefix.len())
                        || !prefix.starts_with("s3://")
                        || prefix
                            .bytes()
                            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
                    {
                        return Err(Fail::refused_because(
                            refused::R_CONFIG,
                            format!("invalid provider option `{key}`"),
                        ));
                    }
                    if key == "s3_input_prefix" {
                        opts.s3_input_prefix = Some(prefix.to_owned());
                    } else {
                        opts.s3_output_prefix = Some(prefix.to_owned());
                    }
                }
                "bedrock_role_arn" => {
                    let arn = value.as_str().ok_or_else(|| {
                        Fail::refused_because(
                            refused::R_CONFIG,
                            "invalid provider option `bedrock_role_arn`",
                        )
                    })?;
                    if !(10..=512).contains(&arn.len())
                        || !arn.starts_with("arn:")
                        || arn
                            .bytes()
                            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
                    {
                        return Err(Fail::refused_because(
                            refused::R_CONFIG,
                            "invalid provider option `bedrock_role_arn`",
                        ));
                    }
                    opts.bedrock_role_arn = Some(arn.to_owned());
                }
                "batch_discount_percent" => {
                    let pct = value
                        .as_u64()
                        .and_then(|n| u8::try_from(n).ok())
                        .ok_or_else(|| {
                            Fail::refused_because(
                                refused::R_CONFIG,
                                "provider option `batch_discount_percent` must be between 0 and 100",
                            )
                        })?;
                    if pct > 100 {
                        return Err(Fail::refused_because(
                            refused::R_CONFIG,
                            "provider option `batch_discount_percent` must be between 0 and 100",
                        ));
                    }
                    opts.batch_discount_percent = Some(pct);
                }
                _ => {
                    return Err(Fail::refused_because(
                        refused::R_CONFIG,
                        "invalid batch provider options",
                    ));
                }
            }
        }
        Ok(opts)
    }

    /// Return the Anthropic API version header value.
    #[must_use]
    pub fn anthropic_version(&self) -> &str {
        self.anthropic_version.as_deref().unwrap_or("2023-06-01")
    }

    /// Return the Gemini API version path segment.
    #[must_use]
    pub fn gemini_api_version(&self) -> &str {
        self.gemini_api_version.as_deref().unwrap_or("v1beta")
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSettings {
    #[serde(default)]
    models: Option<json::Value>,
    #[serde(default)]
    pools: Option<json::Value>,
    #[serde(default)]
    limits: Option<RawLimits>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLimits {
    max_file_bytes: Option<usize>,
    max_requests_per_batch: Option<usize>,
    max_estimated_tokens_per_batch: Option<u64>,
    max_inline_stage_chunks: Option<usize>,
    default_completion_window: Option<String>,
    default_file_ttl_secs: Option<u64>,
    pii_screening_mode: Option<PiiMode>,
    allowed_endpoints: Option<Vec<String>>,
}

/// Validate and parse raw JSON settings delivered to `Plugin::check` or `Plugin::open`.
pub fn parse(raw: &[u8]) -> Result<Settings, Fail> {
    if raw.is_empty() {
        return Ok(Settings::default());
    }
    let val: json::Value = json::parse(raw).map_err(|_| {
        Fail::refused_because(refused::R_CONFIG, "batches settings must be a JSON object")
    })?;
    let json::Value::Object(root) = val else {
        return Err(Fail::refused_because(
            refused::R_CONFIG,
            "batches settings must be a JSON object",
        ));
    };
    for key in ["models", "pools"] {
        if let Some(section) = root.get(key) {
            let json::Value::Object(map) = section else {
                return Err(Fail::refused_because(
                    refused::R_CONFIG,
                    format!("batches.{key} must be a JSON object"),
                ));
            };
            if !map.values().all(json::Value::is_object) {
                return Err(Fail::refused_because(
                    refused::R_CONFIG,
                    format!("batches.{key} entries must be JSON objects"),
                ));
            }
        }
    }
    if let Some(limits_val) = root.get("limits") {
        let json::Value::Object(map) = limits_val else {
            return Err(Fail::refused_because(
                refused::R_CONFIG,
                "batches.limits must be a JSON object",
            ));
        };
        if map.values().any(json::Value::is_null) {
            return Err(Fail::refused_because(
                refused::R_CONFIG,
                "batches.limits must not contain null values",
            ));
        }
    }
    let parsed: RawSettings = json::parse(raw)
        .map_err(|_| Fail::refused_because(refused::R_CONFIG, "invalid batches settings"))?;
    let _ = (&parsed.models, &parsed.pools);

    let mut limits = Limits::default();
    if let Some(rl) = parsed.limits {
        if let Some(v) = rl.max_file_bytes {
            if !(1024..=OPENAI_MAX_FILE_BYTES).contains(&v) {
                return Err(Fail::refused_because(
                    refused::R_CONFIG,
                    "limits.max_file_bytes must be between 1024 and 209715200",
                ));
            }
            limits.max_file_bytes = v;
        }
        if let Some(v) = rl.max_requests_per_batch {
            if !(1..=DEFAULT_MAX_REQUESTS_PER_BATCH).contains(&v) {
                return Err(Fail::refused_because(
                    refused::R_CONFIG,
                    "limits.max_requests_per_batch must be between 1 and 50000",
                ));
            }
            limits.max_requests_per_batch = v;
        }
        if let Some(v) = rl.max_estimated_tokens_per_batch {
            limits.max_estimated_tokens_per_batch = v;
        }
        if let Some(v) = rl.max_inline_stage_chunks {
            if !(1..=64).contains(&v) {
                return Err(Fail::refused_because(
                    refused::R_CONFIG,
                    "limits.max_inline_stage_chunks must be between 1 and 64",
                ));
            }
            limits.max_inline_stage_chunks = v;
        }
        if let Some(v) = rl.default_completion_window {
            if v != "24h" {
                return Err(Fail::refused_because(
                    refused::R_CONFIG,
                    "limits.default_completion_window must be \"24h\"",
                ));
            }
            limits.default_completion_window = v;
        }
        if let Some(v) = rl.default_file_ttl_secs {
            if !(60..=MAX_RECORD_TTL_SECS).contains(&v) {
                return Err(Fail::refused_because(
                    refused::R_CONFIG,
                    "limits.default_file_ttl_secs must be between 60 and 2592000",
                ));
            }
            limits.default_file_ttl_secs = v;
        }
        if let Some(v) = rl.pii_screening_mode {
            limits.pii_screening_mode = v;
        }
        if let Some(v) = rl.allowed_endpoints {
            if v.is_empty() || v.iter().any(|e| !e.starts_with("/v1/")) {
                return Err(Fail::refused_because(
                    refused::R_CONFIG,
                    "limits.allowed_endpoints must be a non-empty list of /v1/* paths",
                ));
            }
            limits.allowed_endpoints = v;
        }
    }

    Ok(Settings { limits })
}
