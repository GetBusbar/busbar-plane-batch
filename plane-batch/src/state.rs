// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Busbar Inc and contributors

//! Caller-scoped (`LK_CALLER`) metadata records stored in core's record store.
//!
//! Every record stays well below core's `MAX_RECORD_VALUE` (64 KiB) ceiling. Large raw JSONL
//! payloads for native OpenAI upstreams are forwarded directly without persisting their bytes in
//! core records; for Anthropic inline-batch staging, JSONL payloads up to
//! `max_inline_stage_chunks * INLINE_CHUNK_BYTES` are chunked across caller-scoped keys (Bedrock
//! stores metadata only for pre-staged S3 inputs).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::wire::{BatchErrors, BatchRequestCounts, BatchStatus, BatchUsage, OpenAIFile};

/// Record key prefix for caller-owned file metadata records.
pub const FILE_KEY_PREFIX: &[u8] = b"file:";
/// Record key prefix for caller-owned batch metadata records.
pub const BATCH_KEY_PREFIX: &[u8] = b"batch:";
/// Maximum raw bytes stored per `file_chunk:*` record (leaves headroom under core's 64 KiB cap).
pub const INLINE_CHUNK_BYTES: usize = 56 * 1024;

/// Format the caller-scoped store key for a file record.
#[must_use]
pub fn file_key(file_id: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(FILE_KEY_PREFIX.len() + file_id.len());
    k.extend_from_slice(FILE_KEY_PREFIX);
    k.extend_from_slice(file_id.as_bytes());
    k
}

/// Format the caller-scoped store key for a batch record.
#[must_use]
pub fn batch_key(batch_id: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(BATCH_KEY_PREFIX.len() + batch_id.len());
    k.extend_from_slice(BATCH_KEY_PREFIX);
    k.extend_from_slice(batch_id.as_bytes());
    k
}

/// Format the caller-scoped store key for chunk `index` of a staged inline file.
#[must_use]
pub fn chunk_key(file_id: &str, index: u32) -> Vec<u8> {
    format!("file_chunk:{file_id}:{index:04}").into_bytes()
}

/// Format the caller-scoped prefix covering all staged chunks of `file_id`.
#[must_use]
pub fn chunk_prefix(file_id: &str) -> Vec<u8> {
    format!("file_chunk:{file_id}:").into_bytes()
}

/// Caller-scoped file ownership and pre-flight metadata persisted under `file:<id>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRecord {
    /// File identifier returned to the caller (`file-...`).
    pub id: String,
    /// Upstream provider's native file or result identifier (same as `id` for OpenAI).
    pub upstream_id: String,
    /// Owning Busbar upstream member name (used with `W_UPSTREAM` on subsequent DELETE, `/content`, and `POST /v1/batches`).
    pub upstream_name: String,
    /// Provider protocol word (`openai`, `anthropic`, `gemini`, `bedrock`).
    pub protocol: String,
    /// Original uploaded filename.
    pub filename: String,
    /// OpenAI file purpose (`batch`, `batch_output`, `assistants`, etc.).
    pub purpose: String,
    /// File size in bytes.
    pub bytes: u64,
    /// Lowercase hex SHA-256 digest of the stored or forwarded file content.
    pub sha256_hex: String,
    /// Creation timestamp (Unix seconds).
    pub created_at: u64,
    /// Optional expiration timestamp (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<u64>,
    /// Number of JSONL items parsed for `purpose=batch`.
    #[serde(default)]
    pub item_count: u64,
    /// Primary model name detected in JSONL items (drives `W_MEMBER` on batch creation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_model: Option<String>,
    /// Target endpoint detected in JSONL items (e.g. `/v1/chat/completions`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// Deterministic pre-flight estimate of input tokens across all JSONL items.
    #[serde(default)]
    pub estimated_input_tokens: u64,
    /// Deterministic pre-flight estimate of maximum output tokens across all JSONL items.
    #[serde(default)]
    pub estimated_output_tokens: u64,
    /// Number of staged `file_chunk:*` records when held inline for non-Files-API providers.
    #[serde(default)]
    pub chunk_count: u32,
    /// True when the file exists only in caller-scoped staged chunks (not uploaded upstream yet).
    #[serde(default)]
    pub inline_only: bool,
    /// True when this synthetic file record exists only in caller-scoped store (no upstream file).
    #[serde(default)]
    pub local_delete_only: bool,
    /// Number of PII pattern findings detected during upload screening.
    #[serde(default)]
    pub pii_findings: u32,
    /// Optional upstream results path/resource (Anthropic `results_url` path or Gemini `files/...`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub results_path: Option<String>,
    /// True if this file represents an error JSONL projection derived from a provider results stream.
    #[serde(default)]
    pub is_error_projection: bool,
    /// Owning Busbar batch ID (populated on `batch_output` files to sync deferred settlement).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_id: Option<String>,
    /// Durable work reference copied from the owning batch for deferred token settlement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub work_ref: Option<String>,
    /// True once `RUN_USAGE` has been settled via this result file.
    #[serde(default)]
    pub usage_settled: bool,
}

impl FileRecord {
    /// Convert this persisted record into the wire-compatible OpenAI `OpenAIFile` JSON object.
    #[must_use]
    pub fn to_wire(&self) -> OpenAIFile {
        OpenAIFile {
            id: self.id.clone(),
            object: String::from("file"),
            bytes: Some(self.bytes),
            created_at: self.created_at,
            expires_at: self.expires_at,
            filename: self.filename.clone(),
            purpose: self.purpose.clone(),
            status: String::from("processed"),
            status_details: None,
        }
    }
}

/// Caller-scoped batch job ownership and billing state persisted under `batch:<id>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchRecord {
    /// Batch identifier returned to the caller (`batch_...`).
    pub id: String,
    /// Upstream provider's native batch/job identifier (e.g. `batch_...`, `msgbatch_...`, `batches/...`, ARN).
    pub upstream_id: String,
    /// Owning Busbar upstream member name (used with `W_UPSTREAM` for poll/cancel/recovery).
    pub upstream_name: String,
    /// Provider protocol word (`openai`, `anthropic`, `gemini`, `bedrock`).
    pub protocol: String,
    /// Durable work reference returned by core's `WORK_OPEN` (used for `RUN_USAGE` settlement).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub work_ref: Option<String>,
    /// Input file ID owned by the caller.
    pub input_file_id: String,
    /// Output file ID (populated once completed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_file_id: Option<String>,
    /// Error file ID (populated when failed items exist).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_file_id: Option<String>,
    /// Batch target endpoint (e.g. `/v1/chat/completions`).
    pub endpoint: String,
    /// Primary model identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Completion window (currently `"24h"`).
    pub completion_window: String,
    /// Last observed lifecycle status.
    pub status: BatchStatus,
    /// Creation timestamp (Unix seconds).
    pub created_at: u64,
    /// In-progress timestamp (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_progress_at: Option<u64>,
    /// Expiration timestamp (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<u64>,
    /// Finalizing timestamp (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finalizing_at: Option<u64>,
    /// Completed timestamp (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<u64>,
    /// Failed timestamp (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_at: Option<u64>,
    /// Expired timestamp (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expired_at: Option<u64>,
    /// Cancelling timestamp (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancelling_at: Option<u64>,
    /// Cancelled timestamp (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancelled_at: Option<u64>,
    /// Request progress counters.
    pub request_counts: BatchRequestCounts,
    /// Last observed token usage summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<BatchUsage>,
    /// Validation or batch-level errors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub errors: Option<BatchErrors>,
    /// True once `RUN_USAGE` has been emitted for this batch's terminal state.
    #[serde(default)]
    pub usage_settled: bool,
    /// Caller-supplied key/value metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, String>>,
    /// Optional provider results path (e.g. Anthropic `results_url` path or Gemini `files/...`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub results_path: Option<String>,
}

impl BatchRecord {
    /// Convert this persisted record into the wire-compatible OpenAI `Batch` JSON object.
    #[must_use]
    pub fn to_wire(&self) -> crate::wire::Batch {
        crate::wire::Batch {
            id: self.id.clone(),
            object: String::from("batch"),
            endpoint: self.endpoint.clone(),
            model: self.model.clone(),
            errors: self.errors.clone(),
            input_file_id: self.input_file_id.clone(),
            completion_window: self.completion_window.clone(),
            status: self.status,
            output_file_id: self.output_file_id.clone(),
            error_file_id: self.error_file_id.clone(),
            created_at: self.created_at,
            in_progress_at: self.in_progress_at,
            expires_at: self.expires_at,
            finalizing_at: self.finalizing_at,
            completed_at: self.completed_at,
            failed_at: self.failed_at,
            expired_at: self.expired_at,
            cancelling_at: self.cancelling_at,
            cancelled_at: self.cancelled_at,
            request_counts: self.request_counts.clone(),
            usage: self.usage.clone(),
            metadata: self.metadata.clone(),
        }
    }
}
