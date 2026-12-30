// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Busbar Inc and contributors

//! Standalone 1.6.0-ABI `Plane` implementation for OpenAI Batch API (`/v1/batches`, `/v1/files`)
//! with cross-provider translation (OpenAI, Anthropic Message Batches, Google Gemini Batch API,
//! AWS Bedrock Batch), caller-scoped tenant isolation, PII/guardrails screening, pre-flight
//! batch limits, durable recovery (`WORK_OPEN` + `ROUTE_RECOVERY`), run-once billing (`RUN_USAGE`),
//! and compliance auditing (`AUDIT`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use busbar_plugin_sdk::codec::hex_lower;
use busbar_plugin_sdk::codes::route::{METHOD_DELETE, METHOD_GET, METHOD_POST};
use busbar_plugin_sdk::fail::{fact, failed, refused, Fail};
use busbar_plugin_sdk::host::{Digest, Hash, HostExt};
use busbar_plugin_sdk::json;
use busbar_plugin_sdk::plane;
use busbar_plugin_sdk::typed::plane::{
    Answer as Rec, Answers, Body, Items, Out, Piece, Plane, Req, Res, Sink, Staged, Target, MICROS,
    PRED_PRESENT, REC_CALLER,
};
use busbar_plugin_sdk::typed::{Ctx, Describe, Endpoints, Plugin};
use serde::{Deserialize, Serialize};

use crate::settings::{
    self, PiiMode, ProviderOptions, Settings, DEFAULT_COMPLETION_WINDOW_SECS, MAX_RECORD_TTL_SECS,
};
use crate::state::{
    batch_key, chunk_key, chunk_prefix, file_key, BatchRecord, FileRecord, BATCH_KEY_PREFIX,
    FILE_KEY_PREFIX, INLINE_CHUNK_BYTES,
};
use crate::translate::{
    aggregate_anthropic_results_usage, aggregate_gemini_results_usage, is_safe_gemini_resource,
    is_safe_path_id, is_supported_text_endpoint, join_path, sanitize_provider_error,
    translate_anthropic_results_projection, translate_batch_response, translate_cancel_batch,
    translate_create_batch_bounded, translate_gemini_results_projection, translate_get_batch,
    translate_openai_items_and_suffix_to_gemini_jsonl_bounded,
    translate_openai_items_to_gemini_jsonl_bounded, translate_openai_jsonl_to_gemini_jsonl_bounded,
    truncate_utf8, validate_anthropic_items, BatchResponseCtx, CreateBatchInput,
    GeminiTranslateError, Protocol, ResultsError, ResultsLimits, TranslateError, PROTOCOLS,
};
use crate::wire::{
    analyze_batch_jsonl_typed, apply_conversation_rewrite, build_conversation_projection,
    count_pii_findings, encode_multipart_framing, error_body, parse_file_upload,
    parse_rfc3339_to_unix, redact_pii_text_if_needed, screen_metadata_pii, BatchInputLine,
    BatchStatus, BatchUsage, CreateBatchRequest, DeleteFileResponse, ErrorResponse, JsonlError,
    ListBatchesResponse, ListFilesResponse, OpenAIFile, UploadedFile, MAX_PROJECTION_BYTES,
    MIN_EXPIRES_AFTER_SECS,
};

/// Root configuration section owned by this plane (`D_ROOT_TERM`).
const ROOT_TERM: &str = "batches";
/// Walk scope kind for batch routing pools (`D_ROUTE_ADMISSION`).
const WALK_KIND: &str = "batch_pool";
/// Path to model registrations in `batches:` (`D_UPSTREAM_PATH`).
const MEMBER_PATH: &str = "/models/*";
/// Path to pool groups in `batches:` (`D_GROUP_PATH`).
const GROUP_PATH: &str = "/pools/*";

/// Route ID: `POST /v1/files`.
pub const ROUTE_FILES_UPLOAD: u32 = 1;
/// Route ID: `GET /v1/files`.
pub const ROUTE_FILES_LIST: u32 = 2;
/// Route ID: `GET /v1/files/{file_id}`.
pub const ROUTE_FILES_GET: u32 = 3;
/// Route ID: `DELETE /v1/files/{file_id}`.
pub const ROUTE_FILES_DELETE: u32 = 4;
/// Route ID: `GET /v1/files/{file_id}/content`.
pub const ROUTE_FILES_CONTENT: u32 = 5;
/// Route ID: `POST /v1/batches`.
pub const ROUTE_BATCHES_CREATE: u32 = 6;
/// Route ID: `GET /v1/batches`.
pub const ROUTE_BATCHES_LIST: u32 = 7;
/// Route ID: `GET /v1/batches/{batch_id}`.
pub const ROUTE_BATCHES_GET: u32 = 8;
/// Route ID: `POST /v1/batches/{batch_id}/cancel`.
pub const ROUTE_BATCHES_CANCEL: u32 = 9;
/// Route ID: `GET /_internal/batches/recover` (`ROUTE_RECOVERY`).
pub const ROUTE_RECOVERY: u32 = 10;

/// Diagnostic error numbers declared via `D_ERRORS` (strictly ascending).
const ERRORS: &[u16] = &[7301, 7302, 7303, 7304, 7305, 7306];

/// Methods implemented by [`BatchPlane`].
const METHODS: u64 = plane::M_REQUEST
    | plane::M_UPSTREAM
    | plane::M_PIECE
    | plane::M_END
    | plane::M_REWRITE
    | plane::M_RENDER;

/// Billable ledger classes declared via `D_LEDGER`.
pub const BILLABLE_CLASSES: &[&str] = &[
    "input",
    "output",
    "cache_read",
    "cache_write",
    "batch_requests",
    "per_request",
];

/// Token ledger classes summed into `"tokens"` via `D_LEDGER_SUM`.
const TOKEN_CLASSES: [&str; 4] = ["input", "output", "cache_read", "cache_write"];

/// Client request header names read by this plane (`D_HEAD_READ`).
const HEAD_READ: &[&str] = &["content-type"];

/// Projection keys declared via `D_PROJECT_KEY`.
const PROJECT_KEYS: &[&str] = &[
    "batch_item_count",
    "batch_estimated_input_tokens",
    "batch_estimated_output_tokens",
    "batch_endpoint",
    "batch_purpose",
    "batch_file_bytes",
    "batch_model",
];

const FACT_OP: u32 = plane::FACT_KEY_FIRST;
const FACT_ENDPOINT: u32 = plane::FACT_KEY_FIRST + 1;
const FACT_PROVIDER: u32 = plane::FACT_KEY_FIRST + 2;
const FACT_MODEL: u32 = plane::FACT_KEY_FIRST + 3;
const FACT_POOL: u32 = plane::FACT_KEY_FIRST + 4;

const METRIC_WORDS: &[(&str, &str)] = &[
    ("member_set_label", "pool"),
    ("member_label", "model"),
    ("noun.member_set", "pool"),
    ("noun.member_sets", "pools"),
    ("noun.member", "model"),
    ("noun.members", "models"),
];

const CHECK_WORK_OPEN: u32 = 1;
const CHECK_FILE_UPDATE: u32 = 2;
const RETAIN_MAX: u64 = 10_000;
const CONTENT_TYPE_JSON: &[u8] = b"application/json";
const CONTENT_TYPE_NDJSON: &[u8] = b"application/x-ndjson";

/// Opened Batch API plane instance.
#[derive(Clone, Debug, Default)]
pub struct BatchPlane {
    settings: Settings,
}

impl BatchPlane {
    /// Return the validated plane settings.
    #[must_use]
    pub fn settings(&self) -> &Settings {
        &self.settings
    }
}

/// Per-request session state driven across `request`, `upstream`, `piece`, `rewrite`, and `end`.
#[derive(Debug, Default)]
pub struct Session {
    route: u32,
    is_recovery: bool,
    want_output_gate: bool,
    query: String,
    resource_id: String,
    phase: Phase,
    upload: Option<UploadedFile>,
    items: Vec<BatchInputLine>,
    items_suffix_offset: usize,
    upload_primary_model: Option<String>,
    upload_endpoint: Option<String>,
    upload_item_count: u64,
    upload_est_in: u64,
    upload_est_out: u64,
    upload_pii_findings: u32,
    create_req: Option<CreateBatchRequest>,
    file_rec: Option<FileRecord>,
    batch_rec: Option<StoredBatchRecord>,
    sync_file_settled: bool,
    work_ref: Option<String>,
    work_failed: bool,
    batch_created: bool,
    pending_busbar_id: String,
    target_upstream: String,
    target_protocol: Option<Protocol>,
    target_base_path: String,
    target_anthropic_version: String,
    target_gemini_api_version: String,
    upstream_status: u32,
    upstream_body: Vec<u8>,
    upstream_overflow: bool,
    upstream_output_gate_overflow: bool,
    upstream_truncated_err: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Phase {
    #[default]
    Done,
    UploadForward,
    ListFiles,
    GetFile,
    DeleteFileLookup,
    DeleteFileUpstream,
    FileContentLookup,
    FileContentLookupBatch,
    FileContentLookupChunks,
    FileContentUpstream,
    CreateBatchLookupFile,
    CreateBatchLookupChunks,
    CreateBatchUpstream,
    ListBatches,
    GetBatchLookup,
    GetBatchUpstream,
    CancelBatchLookup,
    CancelBatchUpstream,
    RecoverLookup,
    RecoverUpstream,
    RecoverResults,
}

impl Plugin for BatchPlane {
    const SCHEMA: &'static str = settings::SCHEMA;

    fn open(_cx: Ctx<'static>, raw_settings: &[u8]) -> Result<Self, Fail> {
        let settings = settings::parse(raw_settings)?;
        Ok(Self { settings })
    }

    fn check(
        _cx: Ctx<'static>,
        raw_settings: &[u8],
        _ends: &mut Endpoints<'_>,
    ) -> Result<(), Fail> {
        settings::parse(raw_settings).map(drop)
    }

    fn describe(d: &mut Describe<'_>) {
        d.errors(ERRORS);
        d.root_term(ROOT_TERM);
        d.upstream_path(MEMBER_PATH);
        d.group_path(GROUP_PATH);
        d.requires_section("providers");
        d.retain_max(RETAIN_MAX);
        d.output_content_type("batch.output+ndjson");
        plane::rewrite_key(d, "messages");
        for name in HEAD_READ {
            plane::head_read(d, name);
        }
        for key in PROJECT_KEYS {
            d.project_key(key);
        }
        for &(slot, word) in METRIC_WORDS {
            d.metric_label(slot, word);
        }
        d.fact_key(FACT_OP, plane::FK_TEXT | plane::FK_LABEL, "op");
        d.fact_key(
            FACT_ENDPOINT,
            plane::FK_TEXT | plane::FK_LABEL,
            "batch_endpoint",
        );
        d.fact_key(
            FACT_PROVIDER,
            plane::FK_TEXT | plane::FK_LABEL,
            "provider_protocol",
        );
        d.fact_key(FACT_MODEL, plane::FK_TEXT | plane::FK_CORE_SERVED, "model");
        d.fact_key(FACT_POOL, plane::FK_TEXT | plane::FK_CORE_NAMED, "pool");

        for class in BILLABLE_CLASSES {
            d.ledger(class);
        }
        d.ledger_sum("tokens", &TOKEN_CLASSES);

        // Files API routes
        declare_route(
            d,
            RouteSpec {
                id: ROUTE_FILES_UPLOAD,
                methods: METHOD_POST,
                flags: 0,
                path: "/v1/files",
                scope: plane::SCOPE_WALK,
                money: plane::MONEY_NONE,
                walk_kind: WALK_KIND,
            },
        );
        declare_route(
            d,
            RouteSpec {
                id: ROUTE_FILES_LIST,
                methods: METHOD_GET,
                flags: 0,
                path: "/v1/files",
                scope: plane::SCOPE_NONE,
                money: plane::MONEY_NONE,
                walk_kind: "",
            },
        );
        declare_route(
            d,
            RouteSpec {
                id: ROUTE_FILES_GET,
                methods: METHOD_GET,
                flags: 0,
                path: "/v1/files/{file_id}",
                scope: plane::SCOPE_WALK,
                money: plane::MONEY_NONE,
                walk_kind: WALK_KIND,
            },
        );
        declare_route(
            d,
            RouteSpec {
                id: ROUTE_FILES_DELETE,
                methods: METHOD_DELETE,
                flags: 0,
                path: "/v1/files/{file_id}",
                scope: plane::SCOPE_WALK,
                money: plane::MONEY_NONE,
                walk_kind: WALK_KIND,
            },
        );
        declare_route(
            d,
            RouteSpec {
                id: ROUTE_FILES_CONTENT,
                methods: METHOD_GET,
                flags: 0,
                path: "/v1/files/{file_id}/content",
                scope: plane::SCOPE_WALK,
                money: plane::MONEY_NONE,
                walk_kind: WALK_KIND,
            },
        );

        // Batches API routes
        declare_route(
            d,
            RouteSpec {
                id: ROUTE_BATCHES_CREATE,
                methods: METHOD_POST,
                flags: 0,
                path: "/v1/batches",
                scope: plane::SCOPE_WALK,
                money: plane::MONEY_UNIT,
                walk_kind: WALK_KIND,
            },
        );
        d.route_charges(ROUTE_BATCHES_CREATE, BILLABLE_CLASSES);

        declare_route(
            d,
            RouteSpec {
                id: ROUTE_BATCHES_LIST,
                methods: METHOD_GET,
                flags: 0,
                path: "/v1/batches",
                scope: plane::SCOPE_NONE,
                money: plane::MONEY_NONE,
                walk_kind: "",
            },
        );
        declare_route(
            d,
            RouteSpec {
                id: ROUTE_BATCHES_GET,
                methods: METHOD_GET,
                flags: 0,
                path: "/v1/batches/{batch_id}",
                scope: plane::SCOPE_WALK,
                money: plane::MONEY_NONE,
                walk_kind: WALK_KIND,
            },
        );
        declare_route(
            d,
            RouteSpec {
                id: ROUTE_BATCHES_CANCEL,
                methods: METHOD_POST,
                flags: 0,
                path: "/v1/batches/{batch_id}/cancel",
                scope: plane::SCOPE_WALK,
                money: plane::MONEY_NONE,
                walk_kind: WALK_KIND,
            },
        );

        // Durable recovery route for WORK_OPEN polls
        declare_route(
            d,
            RouteSpec {
                id: ROUTE_RECOVERY,
                methods: METHOD_GET,
                flags: plane::ROUTE_RECOVERY,
                path: "/_internal/batches/recover",
                scope: plane::SCOPE_WALK,
                money: plane::MONEY_NONE,
                walk_kind: WALK_KIND,
            },
        );

        for &word in PROTOCOLS {
            let Some(proto) = Protocol::parse(word) else {
                continue;
            };
            d.provider_protocol(word);
            let (style, cfg) = default_protocol_auth(proto);
            d.protocol_auth(word, style, cfg);
        }
        d.provider_schema(settings::PROVIDER_SCHEMA);
    }
}

struct RouteSpec<'a> {
    id: u32,
    methods: u32,
    flags: u32,
    path: &'a str,
    scope: u32,
    money: u32,
    walk_kind: &'a str,
}

fn declare_route(d: &mut Describe<'_>, spec: RouteSpec<'_>) {
    d.route(
        spec.id,
        spec.methods,
        spec.flags,
        spec.path,
        plane::CALLER_HOLDER,
    );
    d.route_admission(
        spec.id,
        spec.scope,
        spec.money,
        plane::CALLERS_DISTINCT,
        spec.walk_kind,
    );
    d.refusal_envelope(spec.id);
}

fn default_protocol_auth(proto: Protocol) -> (&'static str, &'static str) {
    match proto {
        Protocol::OpenAi => (
            "bearer",
            r#"{"own":{},"passthrough":{},"families":[],"protocol":"openai"}"#,
        ),
        Protocol::Anthropic => (
            "api-key",
            r#"{"header":"x-api-key","own":{},"passthrough":{},"families":[],"protocol":"anthropic"}"#,
        ),
        Protocol::Gemini => (
            "api-key",
            r#"{"header":"x-goog-api-key","own":{},"passthrough":{},"families":[],"protocol":"gemini"}"#,
        ),
        Protocol::Bedrock => (
            "sigv4",
            r#"{"service":"bedrock","region_after":["bedrock","bedrock-runtime"],"region_default":"us-east-1"}"#,
        ),
    }
}

impl Plane for BatchPlane {
    type Session = Session;
    const METHODS: u64 = METHODS;

    fn request(&self, cx: Ctx, req: &Req, body: Body, out: &mut Out) -> Res<Session> {
        let mut s = Session {
            route: req.route(),
            is_recovery: req.flags() & plane::RQ_RECOVERY != 0,
            want_output_gate: req.flags() & plane::RQ_OUTPUT != 0,
            query: req.query().to_owned(),
            ..Session::default()
        };

        match req.route() {
            ROUTE_FILES_UPLOAD => self.handle_files_upload(req, body.get(), &mut s, out)?,
            ROUTE_FILES_LIST => {
                out.fact_text(FACT_OP, "files.list")?;
                s.phase = Phase::ListFiles;
                out.lookup(plane::LK_CALLER | plane::LK_PREFIX, 1000, FILE_KEY_PREFIX)?;
            }
            ROUTE_FILES_GET => {
                out.fact_text(FACT_OP, "files.retrieve")?;
                let Some(fid) = extract_path_id(req.path(), "/v1/files/", None) else {
                    respond_openai_error(
                        out,
                        400,
                        "invalid file_id in path",
                        "invalid_request_error",
                        Some("file_id"),
                        Some("invalid_file_id"),
                    )?;
                    return Ok(s);
                };
                s.resource_id = fid;
                s.phase = Phase::GetFile;
                out.lookup(plane::LK_CALLER, 1, &file_key(&s.resource_id))?;
            }
            ROUTE_FILES_DELETE => {
                out.fact_text(FACT_OP, "files.delete")?;
                let Some(fid) = extract_path_id(req.path(), "/v1/files/", None) else {
                    respond_openai_error(
                        out,
                        400,
                        "invalid file_id in path",
                        "invalid_request_error",
                        Some("file_id"),
                        Some("invalid_file_id"),
                    )?;
                    return Ok(s);
                };
                s.resource_id = fid;
                s.phase = Phase::DeleteFileLookup;
                out.lookup(plane::LK_CALLER, 1, &file_key(&s.resource_id))?;
            }
            ROUTE_FILES_CONTENT => {
                out.fact_text(FACT_OP, "files.content")?;
                let Some(fid) = extract_path_id(req.path(), "/v1/files/", Some("/content")) else {
                    respond_openai_error(
                        out,
                        400,
                        "invalid file_id in path",
                        "invalid_request_error",
                        Some("file_id"),
                        Some("invalid_file_id"),
                    )?;
                    return Ok(s);
                };
                s.resource_id = fid;
                s.phase = Phase::FileContentLookup;
                out.lookup(plane::LK_CALLER, 1, &file_key(&s.resource_id))?;
            }
            ROUTE_BATCHES_CREATE => self.handle_batches_create(cx, body.get(), &mut s, out)?,
            ROUTE_BATCHES_LIST => {
                out.fact_text(FACT_OP, "batches.list")?;
                s.phase = Phase::ListBatches;
                out.lookup(plane::LK_CALLER | plane::LK_PREFIX, 1000, BATCH_KEY_PREFIX)?;
            }
            ROUTE_BATCHES_GET => {
                out.fact_text(FACT_OP, "batches.retrieve")?;
                let Some(bid) = extract_path_id(req.path(), "/v1/batches/", None) else {
                    respond_openai_error(
                        out,
                        400,
                        "invalid batch_id in path",
                        "invalid_request_error",
                        Some("batch_id"),
                        Some("invalid_batch_id"),
                    )?;
                    return Ok(s);
                };
                s.resource_id = bid;
                s.phase = Phase::GetBatchLookup;
                out.lookup(plane::LK_CALLER, 1, &batch_key(&s.resource_id))?;
            }
            ROUTE_BATCHES_CANCEL => {
                out.fact_text(FACT_OP, "batches.cancel")?;
                let Some(bid) = extract_path_id(req.path(), "/v1/batches/", Some("/cancel")) else {
                    respond_openai_error(
                        out,
                        400,
                        "invalid batch_id in path",
                        "invalid_request_error",
                        Some("batch_id"),
                        Some("invalid_batch_id"),
                    )?;
                    return Ok(s);
                };
                s.resource_id = bid;
                s.phase = Phase::CancelBatchLookup;
                out.lookup(plane::LK_CALLER, 1, &batch_key(&s.resource_id))?;
            }
            ROUTE_RECOVERY => {
                if !s.is_recovery {
                    return Err(Fail::refused_because(
                        refused::R_DENIED,
                        "recovery route requires RQ_RECOVERY",
                    ));
                }
                out.fact_text(FACT_OP, "batches.recover")?;
                let Some(bid) =
                    parse_query_param(req.query(), "batch_id").filter(|id| is_safe_path_id(id))
                else {
                    out.finish()?;
                    return Ok(s);
                };
                s.resource_id = bid;
                s.work_ref = (!req.work().is_empty()).then(|| req.work().to_owned());
                s.phase = Phase::RecoverLookup;
                out.lookup(plane::LK_CALLER, 1, &batch_key(&s.resource_id))?;
            }
            _ => {
                return Err(Fail::refused_because(
                    refused::R_NOT_FOUND,
                    "unknown batch plane route",
                ));
            }
        }

        Ok(s)
    }

    fn upstream(&self, cx: Ctx, s: &mut Session, target: &Target, out: &mut Out) -> Res {
        let Some(proto) = Protocol::parse(target.protocol()) else {
            out.attempt(
                plane::ATT_DECLINE,
                plane::FC_RETRY_ELSEWHERE,
                0,
                "upstream protocol is not served by busbar-plane-batch",
            )?;
            return Ok(());
        };

        target.upstream().clone_into(&mut s.target_upstream);
        s.target_protocol = Some(proto);
        target.base_path().clone_into(&mut s.target_base_path);
        s.upstream_status = 0;
        s.upstream_body = Vec::new();
        s.upstream_overflow = false;
        s.upstream_output_gate_overflow = false;
        s.upstream_truncated_err = false;

        let Ok(opts) = ProviderOptions::parse(target.provider()) else {
            out.attempt(
                plane::ATT_DECLINE,
                plane::FC_RETRY_ELSEWHERE,
                0,
                "invalid batch provider options",
            )?;
            return Ok(());
        };
        opts.anthropic_version()
            .clone_into(&mut s.target_anthropic_version);
        opts.gemini_api_version()
            .clone_into(&mut s.target_gemini_api_version);

        match s.phase {
            Phase::UploadForward => {
                self.dispatch_upload_forward(cx, s, proto, target, &opts, out)?;
            }
            Phase::DeleteFileUpstream => {
                let Some(rec) = s.file_rec.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let path = match proto {
                    Protocol::OpenAi => format!("/v1/files/{}", rec.upstream_id),
                    Protocol::Gemini => {
                        format!("/{}/{}", opts.gemini_api_version(), rec.upstream_id)
                    }
                    Protocol::Anthropic | Protocol::Bedrock => {
                        return Err(Fail::failed(failed::F_INTERNAL));
                    }
                };
                out.method("DELETE")?;
                out.path(&join_path(target.base_path(), &path))?;
                out.up_end()?;
            }
            Phase::FileContentUpstream => {
                let Some(rec) = s.file_rec.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let path = match proto {
                    Protocol::OpenAi => format!("/v1/files/{}/content", rec.upstream_id),
                    Protocol::Anthropic => rec.results_path.clone().unwrap_or_else(|| {
                        format!("/v1/messages/batches/{}/results", rec.upstream_id)
                    }),
                    Protocol::Gemini => {
                        let raw = rec.results_path.as_deref().unwrap_or(&rec.upstream_id);
                        let Some(dl_path) = gemini_download_path(opts.gemini_api_version(), raw)
                        else {
                            out.audit(plane::AUDIT_REJECTED, "file.content.not_found", &rec.id)?;
                            respond_openai_error(
                                out,
                                404,
                                "Gemini batch results file is unavailable",
                                "invalid_request_error",
                                Some("file_id"),
                                Some("file_not_found"),
                            )?;
                            s.phase = Phase::Done;
                            return Ok(());
                        };
                        dl_path
                    }
                    Protocol::Bedrock => {
                        out.audit(plane::AUDIT_REJECTED, "file.content.unsupported", &rec.id)?;
                        let (msg, code) = if rec.purpose == "batch_output" {
                            (
                                "Bedrock batch outputs are delivered to S3 and cannot be downloaded via /v1/files/{file_id}/content",
                                "bedrock_s3_output_only",
                            )
                        } else {
                            (
                                "Bedrock batch input files are stored in S3 and cannot be downloaded via /v1/files/{file_id}/content",
                                "bedrock_s3_input_only",
                            )
                        };
                        respond_openai_error(
                            out,
                            501,
                            msg,
                            "invalid_request_error",
                            Some("file_id"),
                            Some(code),
                        )?;
                        s.phase = Phase::Done;
                        return Ok(());
                    }
                };
                out.method("GET")?;
                out.path(&join_path(target.base_path(), &path))?;
                if proto == Protocol::Anthropic {
                    out.pair("anthropic-version", opts.anthropic_version().as_bytes())?;
                }
                out.up_end()?;
            }
            Phase::CreateBatchUpstream => {
                if s.work_failed {
                    respond_openai_error(
                        out,
                        503,
                        "durable batch work registration failed",
                        "server_error",
                        None,
                        Some("work_open_failed"),
                    )?;
                    s.phase = Phase::Done;
                    return Ok(());
                }
                let Some(creq) = s.create_req.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let Some(frec) = s.file_rec.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let model = frec.primary_model.as_deref().unwrap_or(target.member());
                let tr = match translate_create_batch_bounded(
                    &CreateBatchInput {
                        protocol: proto.as_str(),
                        busbar_batch_id: &s.pending_busbar_id,
                        model,
                        endpoint: &creq.endpoint,
                        input_file_id: &creq.input_file_id,
                        upstream_file_id: &frec.upstream_id,
                        completion_window: &creq.completion_window,
                        metadata: creq.metadata.as_ref(),
                        output_expires_after: creq.output_expires_after.as_ref(),
                        items: &s.items,
                        opts: &opts,
                    },
                    self.settings.limits.max_file_bytes,
                ) {
                    Ok(tr) => tr,
                    Err(TranslateError::Config(msg)) => {
                        out.attempt(plane::ATT_DECLINE, plane::FC_RETRY_ELSEWHERE, 0, &msg)?;
                        return Ok(());
                    }
                    Err(TranslateError::Invalid(msg)) => {
                        return Err(Fail::refused_because(refused::R_INVALID, msg));
                    }
                    Err(TranslateError::TooLarge(msg)) => {
                        respond_openai_error(
                            out,
                            413,
                            &msg,
                            "invalid_request_error",
                            Some("input_file_id"),
                            Some("file_too_large"),
                        )?;
                        s.phase = Phase::Done;
                        return Ok(());
                    }
                };
                if proto != Protocol::OpenAi {
                    out.fact_text(plane::F_TRANSLATION_FROM, "openai")?;
                    out.fact_text(plane::F_TRANSLATION_TO, proto.as_str())?;
                }
                out.method(tr.method)?;
                out.path(&join_path(target.base_path(), &tr.path))?;
                for (k, v) in &tr.headers {
                    out.pair(k, v.as_bytes())?;
                }
                out.up_body(&tr.body)?;
                out.up_end()?;
            }
            Phase::GetBatchUpstream | Phase::RecoverUpstream => {
                let Some(brec) = s.batch_rec.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let tr = match translate_get_batch(proto.as_str(), &brec.batch.upstream_id, &opts) {
                    Ok(tr) => tr,
                    Err(TranslateError::Config(msg)) => {
                        out.attempt(plane::ATT_DECLINE, plane::FC_RETRY_ELSEWHERE, 0, &msg)?;
                        return Ok(());
                    }
                    Err(TranslateError::Invalid(msg)) => {
                        return Err(Fail::refused_because(refused::R_INVALID, msg));
                    }
                    Err(TranslateError::TooLarge(msg)) => {
                        fail_bad_gateway(out, s.is_recovery, &msg)?;
                        s.phase = Phase::Done;
                        return Ok(());
                    }
                };
                out.method(tr.method)?;
                out.path(&join_path(target.base_path(), &tr.path))?;
                for (k, v) in &tr.headers {
                    out.pair(k, v.as_bytes())?;
                }
                out.up_end()?;
            }
            Phase::CancelBatchUpstream => {
                let Some(brec) = s.batch_rec.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let tr =
                    match translate_cancel_batch(proto.as_str(), &brec.batch.upstream_id, &opts) {
                        Ok(tr) => tr,
                        Err(TranslateError::Config(msg)) => {
                            out.attempt(plane::ATT_DECLINE, plane::FC_RETRY_ELSEWHERE, 0, &msg)?;
                            return Ok(());
                        }
                        Err(TranslateError::Invalid(msg)) => {
                            return Err(Fail::refused_because(refused::R_INVALID, msg));
                        }
                        Err(TranslateError::TooLarge(msg)) => {
                            fail_bad_gateway(out, s.is_recovery, &msg)?;
                            s.phase = Phase::Done;
                            return Ok(());
                        }
                    };
                out.method(tr.method)?;
                out.path(&join_path(target.base_path(), &tr.path))?;
                for (k, v) in &tr.headers {
                    out.pair(k, v.as_bytes())?;
                }
                if !tr.body.is_empty() {
                    out.up_body(&tr.body)?;
                }
                out.up_end()?;
            }
            Phase::RecoverResults => {
                let Some(brec) = s.batch_rec.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let Some(results_path) = brec.batch.results_path.as_deref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                match proto {
                    Protocol::Anthropic => {
                        out.method("GET")?;
                        out.path(&join_path(target.base_path(), results_path))?;
                        out.pair("anthropic-version", opts.anthropic_version().as_bytes())?;
                        out.up_end()?;
                    }
                    Protocol::Gemini => {
                        let Some(dl_path) =
                            gemini_download_path(opts.gemini_api_version(), results_path)
                        else {
                            return Err(Fail::failed(failed::F_INTERNAL));
                        };
                        out.method("GET")?;
                        out.path(&join_path(target.base_path(), &dl_path))?;
                        out.up_end()?;
                    }
                    Protocol::OpenAi | Protocol::Bedrock => {
                        return Err(Fail::failed(failed::F_INTERNAL));
                    }
                }
            }
            Phase::Done
            | Phase::ListFiles
            | Phase::GetFile
            | Phase::DeleteFileLookup
            | Phase::FileContentLookup
            | Phase::FileContentLookupBatch
            | Phase::FileContentLookupChunks
            | Phase::CreateBatchLookupFile
            | Phase::CreateBatchLookupChunks
            | Phase::ListBatches
            | Phase::GetBatchLookup
            | Phase::CancelBatchLookup
            | Phase::RecoverLookup => {
                return Err(Fail::failed(failed::F_INTERNAL));
            }
        }

        Ok(())
    }

    fn piece(&self, cx: Ctx, s: &mut Session, p: Piece, out: &mut Out) -> Res {
        if p.from == plane::FROM_CORE {
            return self.handle_core_piece(cx, s, p, out);
        }
        if p.from == plane::FROM_UPSTREAM {
            return self.handle_upstream_piece(cx, s, p, out);
        }
        Ok(())
    }

    fn rewrite(&self, _cx: Ctx, s: &mut Session, conversation: &[u8], out: &mut Out) -> Res {
        if s.items.is_empty() {
            apply_conversation_rewrite(&mut [], conversation)
                .map_err(|_| Fail::refused_because(refused::R_INVALID, "invalid batch rewrite"))?;
            return Ok(());
        }
        let mut rewritten = apply_conversation_rewrite(&mut s.items, conversation)
            .map_err(|_| Fail::refused_because(refused::R_INVALID, "invalid batch rewrite"))?;
        if let Some(upload) = s.upload.as_mut() {
            let new_prefix_end = rewritten.len();
            if s.items_suffix_offset < upload.content.len() {
                let suffix = &upload.content[s.items_suffix_offset..];
                if new_prefix_end.saturating_add(suffix.len()) > self.settings.limits.max_file_bytes
                {
                    return Err(Fail::refused_because(
                        refused::R_INVALID,
                        "rewritten batch file exceeds max_file_bytes",
                    ));
                }
                rewritten.extend_from_slice(suffix);
            } else if new_prefix_end > self.settings.limits.max_file_bytes {
                return Err(Fail::refused_because(
                    refused::R_INVALID,
                    "rewritten batch file exceeds max_file_bytes",
                ));
            }
            s.items_suffix_offset = new_prefix_end;
            upload.content = rewritten;
        }
        out.audit(
            plane::AUDIT_APPLIED,
            "batch.guardrail.rewrite",
            "files.upload",
        )?;
        Ok(())
    }

    fn render(&self, _cx: Ctx, _req: &Req, what: u32, arg: &[u8], out: &mut Out) -> Res {
        if what != plane::RENDER_REFUSAL {
            return Err(Fail::unsupported());
        }
        let mut status = 500u32;
        let mut code = 0u32;
        let mut msg = String::from("request refused by gateway");
        for rec in Answers::new(arg) {
            if let Ok(Rec::Refusal {
                status: st,
                code: c,
                text,
            }) = rec
            {
                status = st;
                code = c;
                if let Some(t) = std::str::from_utf8(text).ok().filter(|t| !t.is_empty()) {
                    t.clone_into(&mut msg);
                }
            }
        }
        let (err_type, err_code) = map_refusal_envelope(status, code);
        let body = error_body(&msg, err_type, None, Some(err_code));
        out.respond(status, 0)?;
        out.pair("content-type", CONTENT_TYPE_JSON)?;
        out.body(&body)?;
        out.end()?;
        Ok(())
    }

    fn end(&self, _cx: Ctx, s: Session, out: &mut Out) -> Res {
        if s.route == ROUTE_BATCHES_CREATE && !s.is_recovery && s.batch_created {
            out.ledger("per_request", MICROS)?;
        }
        Ok(())
    }
}

impl BatchPlane {
    fn dispatch_upload_forward(
        &self,
        cx: Ctx,
        s: &mut Session,
        proto: Protocol,
        target: &Target,
        opts: &ProviderOptions,
        out: &mut Out,
    ) -> Res {
        let Some(upload) = s.upload.as_ref() else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        match proto {
            Protocol::OpenAi => {
                s.items = Vec::new();
                let seed = cx
                    .services()
                    .random::<8>()
                    .map(|b| hex_lower(&b))
                    .unwrap_or_else(|_| format!("{:016x}", cx.services().mono_ns()));
                let (ct, prefix, suffix) = encode_multipart_framing(upload, &seed);
                out.method("POST")?;
                out.path(&join_path(target.base_path(), "/v1/files"))?;
                out.pair("content-type", ct.as_bytes())?;
                out.up_body_parts(&[&prefix, &upload.content, &suffix])?;
                out.up_end()?;
            }
            Protocol::Gemini => {
                let ver = opts.gemini_api_version();
                let gem_body;
                let payload: &[u8] = if upload.purpose == "batch" {
                    let translated = if !s.items.is_empty() {
                        let items = std::mem::take(&mut s.items);
                        if s.items_suffix_offset >= upload.content.len() {
                            translate_openai_items_to_gemini_jsonl_bounded(
                                &items,
                                self.settings.limits.max_file_bytes,
                            )
                        } else {
                            translate_openai_items_and_suffix_to_gemini_jsonl_bounded(
                                &items,
                                &upload.content[s.items_suffix_offset..],
                                self.settings.limits.max_file_bytes,
                            )
                        }
                    } else {
                        translate_openai_jsonl_to_gemini_jsonl_bounded(
                            &upload.content,
                            self.settings.limits.max_file_bytes,
                        )
                    };
                    gem_body = match translated {
                        Ok(b) => b,
                        Err(GeminiTranslateError::TooLarge(why)) => {
                            respond_openai_error(
                                out,
                                413,
                                &why,
                                "invalid_request_error",
                                Some("file"),
                                Some("file_too_large"),
                            )?;
                            s.phase = Phase::Done;
                            return Ok(());
                        }
                        Err(GeminiTranslateError::Invalid(why)) => {
                            respond_openai_error(
                                out,
                                400,
                                &why,
                                "invalid_request_error",
                                Some("file"),
                                Some("invalid_jsonl"),
                            )?;
                            s.phase = Phase::Done;
                            return Ok(());
                        }
                    };
                    &gem_body
                } else {
                    s.items = Vec::new();
                    &upload.content
                };
                out.method("POST")?;
                out.path(&join_path(
                    target.base_path(),
                    &format!("/upload/{ver}/files"),
                ))?;
                let ct_bytes = if upload.purpose == "batch" {
                    b"application/jsonl".as_slice()
                } else {
                    upload.content_type.as_bytes()
                };
                out.pair("content-type", ct_bytes)?;
                out.pair("x-goog-upload-protocol", b"raw")?;
                out.up_body(payload)?;
                out.up_end()?;
            }
            Protocol::Anthropic => {
                s.items = Vec::new();
                let fid = mint_id(cx, "file-");
                let now = cx.services().now_s();
                let ttl = upload
                    .expires_after_seconds
                    .map(|secs| secs.clamp(MIN_EXPIRES_AFTER_SECS, MAX_RECORD_TTL_SECS))
                    .unwrap_or(self.settings.limits.default_file_ttl_secs);
                let expires_at = Some(now.saturating_add(ttl));
                let chunks: Vec<&[u8]> = upload.content.chunks(INLINE_CHUNK_BYTES).collect();
                if chunks.len() > self.settings.limits.max_inline_stage_chunks {
                    respond_openai_error(
                        out,
                        413,
                        "batch input file exceeds max_inline_stage_chunks for cross-provider inline staging",
                        "invalid_request_error",
                        Some("file"),
                        Some("file_too_large_for_inline_staging"),
                    )?;
                    s.phase = Phase::Done;
                    return Ok(());
                }
                let rec = FileRecord {
                    id: fid.clone(),
                    upstream_id: fid.clone(),
                    upstream_name: s.target_upstream.clone(),
                    protocol: proto.as_str().to_owned(),
                    filename: upload.filename.clone(),
                    purpose: upload.purpose.clone(),
                    bytes: upload.content.len() as u64,
                    sha256_hex: sha256_hex(cx, &upload.content)?,
                    created_at: now,
                    expires_at,
                    item_count: s.upload_item_count,
                    primary_model: s.upload_primary_model.clone(),
                    endpoint: s.upload_endpoint.clone(),
                    estimated_input_tokens: s.upload_est_in,
                    estimated_output_tokens: s.upload_est_out,
                    chunk_count: chunks.len() as u32,
                    inline_only: true,
                    local_delete_only: false,
                    pii_findings: s.upload_pii_findings,
                    results_path: None,
                    is_error_projection: false,
                    batch_id: None,
                    work_ref: None,
                    usage_settled: false,
                };
                let rec_json = json::to_vec(&rec).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                if rec_json.len() > INLINE_CHUNK_BYTES {
                    return Err(Fail::failed(failed::F_INTERNAL));
                }
                for (idx, chunk) in chunks.iter().enumerate() {
                    out.store(plane::LK_CALLER, ttl, &chunk_key(&fid, idx as u32), chunk)?;
                }
                out.store(plane::LK_CALLER, ttl, &file_key(&fid), &rec_json)?;
                out.fact_text(FACT_PROVIDER, proto.as_str())?;
                out.audit(plane::AUDIT_APPLIED, "file.upload.staged", &fid)?;
                respond_json(out, 200, &rec.to_wire())?;
                s.phase = Phase::Done;
            }
            Protocol::Bedrock => {
                // Bedrock batch jobs read pre-staged S3 inputs under `s3_input_prefix`, so stage
                // caller-scoped metadata only without storing `file_chunk:*` records.
                s.items = Vec::new();
                let fid = mint_id(cx, "file-");
                let now = cx.services().now_s();
                let ttl = upload
                    .expires_after_seconds
                    .map(|secs| secs.clamp(MIN_EXPIRES_AFTER_SECS, MAX_RECORD_TTL_SECS))
                    .unwrap_or(self.settings.limits.default_file_ttl_secs);
                let rec = FileRecord {
                    id: fid.clone(),
                    upstream_id: fid.clone(),
                    upstream_name: s.target_upstream.clone(),
                    protocol: proto.as_str().to_owned(),
                    filename: upload.filename.clone(),
                    purpose: upload.purpose.clone(),
                    bytes: upload.content.len() as u64,
                    sha256_hex: sha256_hex(cx, &upload.content)?,
                    created_at: now,
                    expires_at: Some(now.saturating_add(ttl)),
                    item_count: s.upload_item_count,
                    primary_model: s.upload_primary_model.clone(),
                    endpoint: s.upload_endpoint.clone(),
                    estimated_input_tokens: s.upload_est_in,
                    estimated_output_tokens: s.upload_est_out,
                    chunk_count: 0,
                    inline_only: false,
                    local_delete_only: true,
                    pii_findings: s.upload_pii_findings,
                    results_path: None,
                    is_error_projection: false,
                    batch_id: None,
                    work_ref: None,
                    usage_settled: false,
                };
                let rec_json = json::to_vec(&rec).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                if rec_json.len() > INLINE_CHUNK_BYTES {
                    return Err(Fail::failed(failed::F_INTERNAL));
                }
                out.store(plane::LK_CALLER, ttl, &file_key(&fid), &rec_json)?;
                out.fact_text(FACT_PROVIDER, proto.as_str())?;
                out.audit(plane::AUDIT_APPLIED, "file.upload.staged", &fid)?;
                respond_json(out, 200, &rec.to_wire())?;
                s.phase = Phase::Done;
            }
        }
        Ok(())
    }

    fn handle_files_upload(
        &self,
        req: &Req,
        raw_body: &[u8],
        s: &mut Session,
        out: &mut Out,
    ) -> Res {
        out.fact_text(FACT_OP, "files.upload")?;
        let max_raw = self
            .settings
            .limits
            .max_file_bytes
            .saturating_add(16 * 1024);
        if raw_body.len() > max_raw {
            respond_openai_error(
                out,
                413,
                "uploaded file exceeds configured max_file_bytes",
                "invalid_request_error",
                Some("file"),
                Some("file_too_large"),
            )?;
            return Ok(());
        }

        let content_type = req
            .headers()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            .and_then(|(_, v)| std::str::from_utf8(v).ok())
            .unwrap_or("");

        let mut upload = match parse_file_upload(content_type, raw_body) {
            Ok(u) => u,
            Err(why) => {
                respond_openai_error(
                    out,
                    400,
                    &why,
                    "invalid_request_error",
                    Some("file"),
                    Some("invalid_multipart_upload"),
                )?;
                return Ok(());
            }
        };
        if upload.content.len() > self.settings.limits.max_file_bytes {
            respond_openai_error(
                out,
                413,
                "uploaded file exceeds configured max_file_bytes",
                "invalid_request_error",
                Some("file"),
                Some("file_too_large"),
            )?;
            return Ok(());
        }

        let mut primary_model = None::<String>;
        let mut endpoint = None::<String>;
        let mut est_in = 0u64;
        let mut est_out = 0u64;
        let mut pii_findings = 0u32;
        let retain_items = req.flags() & plane::RQ_PROJECT != 0;

        match self.settings.limits.pii_screening_mode {
            PiiMode::Off => {}
            PiiMode::Audit => {
                pii_findings = pii_findings.saturating_add(count_pii_findings(&upload.filename));
            }
            PiiMode::Block => {
                let n = count_pii_findings(&upload.filename);
                if n > 0 {
                    out.audit(plane::AUDIT_REJECTED, "batch.pii.blocked", "files.upload")?;
                    respond_openai_error(
                        out,
                        400,
                        "PII screening blocked uploaded filename",
                        "invalid_request_error",
                        Some("file"),
                        Some("pii_policy_violation"),
                    )?;
                    return Ok(());
                }
            }
            PiiMode::Redact => {
                if let Some((mut redacted, n)) = redact_pii_text_if_needed(&upload.filename) {
                    truncate_utf8(&mut redacted, 255);
                    upload.filename = redacted;
                    pii_findings = pii_findings.saturating_add(n);
                }
            }
        }

        if upload.purpose == "batch" {
            let typed = match analyze_batch_jsonl_typed(
                &upload.content,
                &self.settings.limits,
                retain_items,
                true,
            ) {
                Ok(a) => a,
                Err(JsonlError::TooLarge(why)) => {
                    respond_openai_error(
                        out,
                        413,
                        &why,
                        "invalid_request_error",
                        Some("file"),
                        Some("file_too_large"),
                    )?;
                    return Ok(());
                }
                Err(JsonlError::PiiBlocked(why)) => {
                    out.audit(plane::AUDIT_REJECTED, "batch.pii.blocked", "files.upload")?;
                    respond_openai_error(
                        out,
                        400,
                        &why,
                        "invalid_request_error",
                        Some("file"),
                        Some("pii_policy_violation"),
                    )?;
                    return Ok(());
                }
                Err(JsonlError::Invalid(why)) => {
                    respond_openai_error(
                        out,
                        400,
                        &why,
                        "invalid_request_error",
                        Some("file"),
                        Some("invalid_jsonl"),
                    )?;
                    return Ok(());
                }
            };
            let analysis = typed.analysis;
            if let Some(redacted) = analysis.screened_bytes {
                upload.content = redacted;
            }
            primary_model = analysis.primary_model;
            endpoint = analysis.endpoint;
            est_in = analysis.estimated_input_tokens;
            est_out = analysis.estimated_output_tokens;
            pii_findings = pii_findings.saturating_add(analysis.pii_findings);
            s.upload_item_count = analysis.item_count;
            s.items_suffix_offset = typed.retained_prefix_end;
            if retain_items {
                s.items = analysis.items;
            }
        } else if self.settings.limits.pii_screening_mode != PiiMode::Off {
            match std::str::from_utf8(&upload.content) {
                Ok(text) => match self.settings.limits.pii_screening_mode {
                    PiiMode::Off => {}
                    PiiMode::Audit => {
                        pii_findings = pii_findings.saturating_add(count_pii_findings(text));
                    }
                    PiiMode::Block => {
                        let n = count_pii_findings(text);
                        if n > 0 {
                            out.audit(plane::AUDIT_REJECTED, "batch.pii.blocked", "files.upload")?;
                            respond_openai_error(
                                out,
                                400,
                                "PII screening blocked uploaded file content",
                                "invalid_request_error",
                                Some("file"),
                                Some("pii_policy_violation"),
                            )?;
                            return Ok(());
                        }
                    }
                    PiiMode::Redact => {
                        if let Some((redacted, n)) = redact_pii_text_if_needed(text) {
                            if redacted.len() > self.settings.limits.max_file_bytes {
                                respond_openai_error(
                                    out,
                                    413,
                                    "redacted uploaded file exceeds max_file_bytes",
                                    "invalid_request_error",
                                    Some("file"),
                                    Some("file_too_large"),
                                )?;
                                return Ok(());
                            }
                            upload.content = redacted.into_bytes();
                            pii_findings = pii_findings.saturating_add(n);
                        }
                    }
                },
                Err(_) => {
                    if matches!(
                        self.settings.limits.pii_screening_mode,
                        PiiMode::Block | PiiMode::Redact
                    ) {
                        out.audit(plane::AUDIT_REJECTED, "batch.pii.blocked", "files.upload")?;
                        respond_openai_error(
                            out,
                            400,
                            "binary non-UTF-8 uploads cannot be screened for PII",
                            "invalid_request_error",
                            Some("file"),
                            Some("pii_policy_violation"),
                        )?;
                        return Ok(());
                    }
                }
            }
        }

        if pii_findings > 0 {
            let action = match self.settings.limits.pii_screening_mode {
                PiiMode::Redact => "batch.pii.redacted",
                _ => "batch.pii.audited",
            };
            out.audit(plane::AUDIT_APPLIED, action, "files.upload")?;
        }

        s.upload_primary_model.clone_from(&primary_model);
        s.upload_endpoint.clone_from(&endpoint);
        s.upload_est_in = est_in;
        s.upload_est_out = est_out;
        s.upload_pii_findings = pii_findings;

        if retain_items {
            let (conv, mut complete) = build_conversation_projection(&s.items);
            if upload.purpose != "batch" && !upload.content.is_empty() {
                complete = false;
            }
            if upload.purpose == "batch" && s.items_suffix_offset < upload.content.len() {
                complete = false;
            }
            out.conversation(&conv)?;
            out.fact(fact::PJ_TOTAL_CHARS, upload.content.len() as u64)?;
            out.fact(fact::PJ_TEXT_COMPLETE, u64::from(complete))?;
            if let Some(m) = primary_model.as_deref() {
                out.fact_text(fact::PJ_MEMBER, m)?;
                out.project_field("batch_model", m.as_bytes())?;
            }
            out.project_field(
                "batch_item_count",
                s.upload_item_count.to_string().as_bytes(),
            )?;
            out.project_field(
                "batch_estimated_input_tokens",
                est_in.to_string().as_bytes(),
            )?;
            out.project_field(
                "batch_estimated_output_tokens",
                est_out.to_string().as_bytes(),
            )?;
            if let Some(ep) = endpoint.as_deref() {
                out.project_field("batch_endpoint", ep.as_bytes())?;
            }
            out.project_field("batch_purpose", upload.purpose.as_bytes())?;
            out.project_field(
                "batch_file_bytes",
                upload.content.len().to_string().as_bytes(),
            )?;
        }

        if let Some(ep) = endpoint.as_deref() {
            out.fact_text(FACT_ENDPOINT, ep)?;
        }

        s.upload = Some(upload);
        s.phase = Phase::UploadForward;

        out.forward(0)?;
        if let Some(m) = primary_model.as_deref() {
            out.fact_text(plane::W_MEMBER, m)?;
        }
        Ok(())
    }

    fn handle_batches_create(
        &self,
        cx: Ctx,
        raw_body: &[u8],
        s: &mut Session,
        out: &mut Out,
    ) -> Res {
        out.fact_text(FACT_OP, "batches.create")?;
        if raw_body.len() > 64 * 1024 {
            respond_openai_error(
                out,
                413,
                "POST /v1/batches body exceeds 64 KiB limit",
                "invalid_request_error",
                None,
                Some("request_too_large"),
            )?;
            return Ok(());
        }
        let mut creq: CreateBatchRequest = match json::parse(raw_body) {
            Ok(v) => v,
            Err(_) => {
                respond_openai_error(
                    out,
                    400,
                    "invalid JSON body for POST /v1/batches",
                    "invalid_request_error",
                    None,
                    Some("invalid_json"),
                )?;
                return Ok(());
            }
        };

        if creq.input_file_id.trim().is_empty() {
            respond_openai_error(
                out,
                400,
                "input_file_id is required",
                "invalid_request_error",
                Some("input_file_id"),
                Some("missing_required_parameter"),
            )?;
            return Ok(());
        }
        if creq.input_file_id.len() > 256 || !is_safe_path_id(&creq.input_file_id) {
            respond_openai_error(
                out,
                400,
                "invalid input_file_id",
                "invalid_request_error",
                Some("input_file_id"),
                Some("invalid_file_id"),
            )?;
            return Ok(());
        }
        if creq.completion_window != self.settings.limits.default_completion_window {
            respond_openai_error(
                out,
                400,
                "only configured default completion_window is supported",
                "invalid_request_error",
                Some("completion_window"),
                Some("invalid_value"),
            )?;
            return Ok(());
        }
        if let Some(exp) = creq.output_expires_after.as_ref() {
            if exp.anchor != "created_at"
                || !(MIN_EXPIRES_AFTER_SECS..=MAX_RECORD_TTL_SECS).contains(&exp.seconds)
            {
                respond_openai_error(
                    out,
                    400,
                    "output_expires_after must use anchor `created_at` and seconds between 3600 and 2592000",
                    "invalid_request_error",
                    Some("output_expires_after"),
                    Some("invalid_value"),
                )?;
                return Ok(());
            }
        }
        if !self
            .settings
            .limits
            .allowed_endpoints
            .iter()
            .any(|e| e == &creq.endpoint)
        {
            respond_openai_error(
                out,
                400,
                "endpoint is not allowed by gateway batch configuration",
                "invalid_request_error",
                Some("endpoint"),
                Some("unsupported_endpoint"),
            )?;
            return Ok(());
        }
        if let Some(meta) = creq.metadata.as_mut() {
            let meta_too_big = |m: &BTreeMap<String, String>| {
                m.len() > 16
                    || m.iter()
                        .any(|(k, v)| k.is_empty() || k.len() > 64 || v.len() > 512)
                    || json::to_vec(m).map_or(usize::MAX, |b| b.len()) > 16 * 1024
            };
            if meta_too_big(meta) {
                respond_openai_error(
                    out,
                    400,
                    "metadata must have at most 16 pairs, keys of 1..=64 bytes, values of at most 512 bytes, and fit within 16 KiB serialized",
                    "invalid_request_error",
                    Some("metadata"),
                    Some("invalid_metadata"),
                )?;
                return Ok(());
            }
            match screen_metadata_pii(meta, self.settings.limits.pii_screening_mode) {
                Ok(n) if n > 0 => {
                    if self.settings.limits.pii_screening_mode == PiiMode::Redact
                        && meta_too_big(meta)
                    {
                        out.audit(plane::AUDIT_REJECTED, "batch.pii.blocked", "metadata")?;
                        respond_openai_error(
                            out,
                            400,
                            "redacted metadata exceeds OpenAI metadata size limits",
                            "invalid_request_error",
                            Some("metadata"),
                            Some("pii_policy_violation"),
                        )?;
                        return Ok(());
                    }
                    let action = match self.settings.limits.pii_screening_mode {
                        PiiMode::Redact => "batch.pii.redacted",
                        _ => "batch.pii.audited",
                    };
                    out.audit(plane::AUDIT_APPLIED, action, "metadata")?;
                }
                Ok(_) => {}
                Err(why) => {
                    out.audit(plane::AUDIT_REJECTED, "batch.pii.blocked", "metadata")?;
                    respond_openai_error(
                        out,
                        400,
                        &why,
                        "invalid_request_error",
                        Some("metadata"),
                        Some("pii_policy_violation"),
                    )?;
                    return Ok(());
                }
            }
        }

        out.fact_text(FACT_ENDPOINT, &creq.endpoint)?;
        s.pending_busbar_id = mint_id(cx, "batch_");
        let input_id = creq.input_file_id.clone();
        s.create_req = Some(creq);
        s.phase = Phase::CreateBatchLookupFile;
        out.lookup(plane::LK_CALLER, 1, &file_key(&input_id))?;
        Ok(())
    }

    fn handle_core_piece(&self, cx: Ctx, s: &mut Session, p: Piece, out: &mut Out) -> Res {
        if p.flags & plane::P_EXHAUSTED != 0 {
            if s.is_recovery {
                out.finish()?;
                s.phase = Phase::Done;
                return Ok(());
            }
            let mut status = 502u32;
            let mut code = 0u32;
            let mut msg = String::from("no upstream batch provider could serve the request");
            for rec in Answers::new(p.bytes) {
                if let Ok(Rec::Refusal {
                    status: st,
                    code: c,
                    text,
                }) = rec
                {
                    status = st;
                    code = c;
                    if let Some(t) = std::str::from_utf8(text).ok().filter(|t| !t.is_empty()) {
                        t.clone_into(&mut msg);
                    }
                }
            }
            let (err_type, err_code) = map_refusal_envelope(status, code);
            respond_openai_error(out, status, &msg, err_type, None, Some(err_code))?;
            s.phase = Phase::Done;
            return Ok(());
        }

        if p.flags & plane::P_WORK != 0 {
            let mut got_ref = false;
            let mut failed_work = p.flags & plane::P_ERROR != 0;
            for rec in Answers::new(p.bytes) {
                if let Ok(Rec::WorkAns { status, nested, .. }) = rec {
                    if status == 0 {
                        for sub in nested {
                            if let Ok(Rec::WkRef(wref)) = sub {
                                if !wref.is_empty() {
                                    s.work_ref = Some(wref.to_owned());
                                    got_ref = true;
                                }
                            }
                        }
                    } else {
                        failed_work = true;
                    }
                }
            }
            if failed_work || !got_ref {
                s.work_failed = true;
                out.audit(
                    plane::AUDIT_REJECTED,
                    "batch.work_open.failed",
                    &s.pending_busbar_id,
                )?;
            }
            return Ok(());
        }

        if p.flags & plane::P_ERROR != 0 {
            if s.is_recovery {
                out.finish()?;
            } else {
                respond_openai_error(
                    out,
                    503,
                    "record store temporarily unavailable",
                    "server_error",
                    None,
                    Some("store_unavailable"),
                )?;
            }
            s.phase = Phase::Done;
            return Ok(());
        }

        if p.flags & plane::P_LOOKUP == 0 {
            return Ok(());
        }

        let mut hits: Vec<(&[u8], &[u8])> = Vec::new();
        for rec in Answers::new(p.bytes) {
            if let Ok(Rec::LookupHit { key, value, .. }) = rec {
                hits.push((key, value));
            }
        }
        let now = cx.services().now_s();

        match s.phase {
            Phase::ListFiles => self.handle_list_files(s, &hits, now, out),
            Phase::GetFile => handle_get_file(s, &hits, now, out),
            Phase::DeleteFileLookup => handle_delete_file_lookup(s, &hits, now, out),
            Phase::FileContentLookup => handle_file_content_lookup(s, &hits, now, out),
            Phase::FileContentLookupBatch => handle_file_content_lookup_batch(s, &hits, out),
            Phase::FileContentLookupChunks => handle_file_content_lookup_chunks(s, &hits, out),
            Phase::CreateBatchLookupFile => {
                self.handle_create_batch_lookup_file(s, &hits, now, out)
            }
            Phase::CreateBatchLookupChunks => self.handle_create_batch_lookup_chunks(s, &hits, out),
            Phase::ListBatches => handle_list_batches(s, &hits, out),
            Phase::GetBatchLookup => handle_get_batch_lookup(s, &hits, out),
            Phase::CancelBatchLookup => handle_cancel_batch_lookup(s, &hits, out),
            Phase::RecoverLookup => handle_recover_lookup(s, &hits, out),
            Phase::Done
            | Phase::UploadForward
            | Phase::DeleteFileUpstream
            | Phase::FileContentUpstream
            | Phase::CreateBatchUpstream
            | Phase::GetBatchUpstream
            | Phase::CancelBatchUpstream
            | Phase::RecoverUpstream
            | Phase::RecoverResults => Ok(()),
        }
    }

    fn handle_list_files(
        &self,
        s: &mut Session,
        hits: &[(&[u8], &[u8])],
        now: u64,
        out: &mut Out,
    ) -> Res {
        let _ = self;
        let purpose_filter = parse_query_param(&s.query, "purpose");
        let after = parse_query_param(&s.query, "after");
        let order_asc = parse_query_param(&s.query, "order").as_deref() == Some("asc");
        let limit = parse_query_param(&s.query, "limit")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(100)
            .clamp(1, 1000);

        let mut files: Vec<FileRecord> = Vec::new();
        for &(_, val) in hits {
            let rec: FileRecord = json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
            if rec.expires_at.is_some_and(|exp| exp <= now) {
                continue;
            }
            if purpose_filter.as_deref().is_none_or(|pf| pf == rec.purpose) {
                files.push(rec);
            }
        }
        files.sort_by(|a, b| {
            let ord = if order_asc {
                a.created_at.cmp(&b.created_at)
            } else {
                b.created_at.cmp(&a.created_at)
            };
            ord.then_with(|| a.id.cmp(&b.id))
        });
        let start = match after.as_deref() {
            None => 0,
            Some(aid) => match files.iter().position(|f| f.id == aid) {
                Some(i) => i + 1,
                None => files.len(),
            },
        };
        let slice = files.get(start..).unwrap_or(&[]);
        let has_more = slice.len() > limit;
        let page: Vec<OpenAIFile> = slice.iter().take(limit).map(FileRecord::to_wire).collect();
        let first_id = page.first().map(|f| f.id.clone()).unwrap_or_default();
        let last_id = page.last().map(|f| f.id.clone()).unwrap_or_default();
        let resp = ListFilesResponse {
            object: String::from("list"),
            data: page,
            first_id,
            last_id,
            has_more,
        };
        out.audit(plane::AUDIT_APPLIED, "file.list", "caller_scope")?;
        respond_json(out, 200, &resp)?;
        s.phase = Phase::Done;
        Ok(())
    }

    fn handle_create_batch_lookup_file(
        &self,
        s: &mut Session,
        hits: &[(&[u8], &[u8])],
        now: u64,
        out: &mut Out,
    ) -> Res {
        let Some(&(_, val)) = hits.first() else {
            let fid = s
                .create_req
                .as_ref()
                .map(|r| r.input_file_id.as_str())
                .unwrap_or("");
            out.audit(plane::AUDIT_REJECTED, "batch.create.file_not_found", fid)?;
            respond_openai_error(
                out,
                404,
                "input_file_id was not found for this API key",
                "invalid_request_error",
                Some("input_file_id"),
                Some("file_not_found"),
            )?;
            s.phase = Phase::Done;
            return Ok(());
        };
        let frec: FileRecord = json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
        if frec.expires_at.is_some_and(|exp| exp <= now) {
            out.audit(
                plane::AUDIT_REJECTED,
                "batch.create.file_not_found",
                &frec.id,
            )?;
            respond_openai_error(
                out,
                404,
                "input_file_id was not found for this API key",
                "invalid_request_error",
                Some("input_file_id"),
                Some("file_not_found"),
            )?;
            s.phase = Phase::Done;
            return Ok(());
        }
        if frec.purpose != "batch" {
            respond_openai_error(
                out,
                400,
                "input_file_id must have purpose `batch`",
                "invalid_request_error",
                Some("input_file_id"),
                Some("invalid_file_purpose"),
            )?;
            s.phase = Phase::Done;
            return Ok(());
        }
        if let Some(creq) = s.create_req.as_ref() {
            if frec
                .endpoint
                .as_deref()
                .is_some_and(|ep| ep != creq.endpoint)
            {
                respond_openai_error(
                    out,
                    400,
                    "input_file_id endpoint does not match batch endpoint",
                    "invalid_request_error",
                    Some("endpoint"),
                    Some("endpoint_mismatch"),
                )?;
                s.phase = Phase::Done;
                return Ok(());
            }
            if matches!(
                Protocol::parse(&frec.protocol),
                Some(Protocol::Anthropic | Protocol::Gemini)
            ) && !is_supported_text_endpoint(&creq.endpoint)
            {
                respond_openai_error(
                    out,
                    400,
                    "endpoint is not supported for target batch provider",
                    "invalid_request_error",
                    Some("endpoint"),
                    Some("unsupported_endpoint"),
                )?;
                s.phase = Phase::Done;
                return Ok(());
            }
        }
        if self.settings.limits.max_estimated_tokens_per_batch > 0 {
            let est_total = frec
                .estimated_input_tokens
                .saturating_add(frec.estimated_output_tokens);
            if est_total > self.settings.limits.max_estimated_tokens_per_batch {
                out.audit(plane::AUDIT_REJECTED, "batch.create.budget_cap", &frec.id)?;
                respond_openai_error(
                    out,
                    400,
                    "estimated batch tokens exceed gateway per-batch budget cap",
                    "invalid_request_error",
                    Some("input_file_id"),
                    Some("batch_token_limit_exceeded"),
                )?;
                s.phase = Phase::Done;
                return Ok(());
            }
        }
        let chunks = if Protocol::parse(&frec.protocol) == Some(Protocol::Bedrock) {
            0
        } else {
            frec.chunk_count
        };
        let fid = frec.id.clone();
        s.file_rec = Some(frec);
        if chunks > 0 {
            s.phase = Phase::CreateBatchLookupChunks;
            out.lookup(
                plane::LK_CALLER | plane::LK_PREFIX,
                chunks,
                &chunk_prefix(&fid),
            )?;
        } else {
            self.dispatch_create_batch(s, out)?;
        }
        Ok(())
    }

    fn handle_create_batch_lookup_chunks(
        &self,
        s: &mut Session,
        hits: &[(&[u8], &[u8])],
        out: &mut Out,
    ) -> Res {
        let Some(frec) = s.file_rec.as_ref() else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        let assembled = match assemble_staged_chunks(hits, &frec.id, frec.chunk_count, frec.bytes) {
            Ok(buf) => buf,
            Err(_) => {
                respond_openai_error(
                    out,
                    404,
                    "staged input file chunks are incomplete or expired",
                    "invalid_request_error",
                    Some("input_file_id"),
                    Some("file_not_found"),
                )?;
                s.phase = Phase::Done;
                return Ok(());
            }
        };
        let Ok(text) = std::str::from_utf8(&assembled) else {
            respond_openai_error(
                out,
                400,
                "staged batch input file must be valid UTF-8 JSONL",
                "invalid_request_error",
                Some("input_file_id"),
                Some("invalid_jsonl"),
            )?;
            s.phase = Phase::Done;
            return Ok(());
        };
        let cap = usize::try_from(frec.item_count)
            .unwrap_or(0)
            .min(self.settings.limits.max_requests_per_batch);
        let mut items = Vec::with_capacity(cap);
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match json::parse_str::<BatchInputLine>(trimmed) {
                Ok(item) => items.push(item),
                Err(e) => {
                    respond_openai_error(
                        out,
                        400,
                        &format!("invalid JSONL item on line {}: {e}", idx + 1),
                        "invalid_request_error",
                        Some("input_file_id"),
                        Some("invalid_jsonl"),
                    )?;
                    s.phase = Phase::Done;
                    return Ok(());
                }
            }
        }
        if Protocol::parse(&frec.protocol) == Some(Protocol::Anthropic) {
            let default_model = frec.primary_model.as_deref().unwrap_or("");
            if let Err(msg) = validate_anthropic_items(default_model, &items) {
                respond_openai_error(
                    out,
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("input_file_id"),
                    Some("invalid_jsonl"),
                )?;
                s.phase = Phase::Done;
                return Ok(());
            }
        }
        s.items = items;
        self.dispatch_create_batch(s, out)
    }

    fn dispatch_create_batch(&self, s: &mut Session, out: &mut Out) -> Res {
        let Some(frec) = s.file_rec.as_ref() else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        let up = frec.upstream_name.clone();
        let model = frec.primary_model.clone();
        let recover_target = format!(
            "/_internal/batches/recover?batch_id={}",
            s.pending_busbar_id
        );

        s.phase = Phase::CreateBatchUpstream;
        out.forward(0)?;
        if !up.is_empty() {
            out.fact_text(plane::W_UPSTREAM, &up)?;
        } else if let Some(m) = model.as_deref() {
            out.fact_text(plane::W_MEMBER, m)?;
        }

        let mut work_tail = Staged::new();
        work_tail.wk_target(&recover_target)?;
        work_tail.wk_lifetime(DEFAULT_COMPLETION_WINDOW_SECS)?;
        out.work(CHECK_WORK_OPEN, plane::WORK_OPEN, &work_tail)?;
        Ok(())
    }

    fn handle_upstream_piece(&self, cx: Ctx, s: &mut Session, p: Piece, out: &mut Out) -> Res {
        if p.flags & plane::P_ERROR != 0 {
            s.upstream_body = Vec::new();
            s.upstream_overflow = false;
            s.upstream_output_gate_overflow = false;
            out.attempt(
                plane::ATT_RETRY,
                plane::FC_SERVER,
                0,
                "upstream transport error",
            )?;
            return Ok(());
        }
        if p.flags & plane::P_HEAD != 0 {
            for rec in Answers::new(p.bytes) {
                if let Ok(Rec::HeadStatus(st)) = rec {
                    s.upstream_status = st;
                }
            }
        }
        if p.flags & plane::P_BODY != 0 && !p.bytes.is_empty() {
            let status = s.upstream_status;
            let skip = (s.phase == Phase::DeleteFileUpstream
                && (200..300).contains(&status)
                && s.target_protocol != Some(Protocol::OpenAi))
                || matches!(status, 0 | 300..=399 | 401 | 403 | 429 | 500..);
            if !skip {
                if (400..500).contains(&status) {
                    const ERR_CAP: usize = 64 * 1024;
                    if !s.upstream_truncated_err {
                        let rem = ERR_CAP.saturating_sub(s.upstream_body.len());
                        if p.bytes.len() <= rem {
                            s.upstream_body.extend_from_slice(p.bytes);
                        } else {
                            s.upstream_body.extend_from_slice(&p.bytes[..rem]);
                            s.upstream_truncated_err = true;
                        }
                    }
                } else {
                    let raw_passthrough_gate = s.phase == Phase::FileContentUpstream
                        && s.want_output_gate
                        && s.file_rec.as_ref().is_some_and(|f| {
                            Protocol::parse(&f.protocol) == Some(Protocol::OpenAi)
                                || f.purpose != "batch_output"
                        });
                    if raw_passthrough_gate {
                        let next_len = s.upstream_body.len().saturating_add(p.bytes.len());
                        let file_cap = self.settings.limits.max_file_bytes;
                        if s.upstream_overflow || next_len > file_cap {
                            s.upstream_body = Vec::new();
                            s.upstream_overflow = true;
                        } else if s.upstream_output_gate_overflow || next_len > MAX_PROJECTION_BYTES
                        {
                            s.upstream_body = Vec::new();
                            s.upstream_output_gate_overflow = true;
                        } else {
                            s.upstream_body.extend_from_slice(p.bytes);
                        }
                    } else {
                        let cap = match s.phase {
                            Phase::FileContentUpstream | Phase::RecoverResults => {
                                self.settings.limits.max_file_bytes
                            }
                            _ => 4 * 1024 * 1024,
                        };
                        if s.upstream_overflow
                            || s.upstream_body.len().saturating_add(p.bytes.len()) > cap
                        {
                            s.upstream_body = Vec::new();
                            s.upstream_overflow = true;
                        } else {
                            s.upstream_body.extend_from_slice(p.bytes);
                        }
                    }
                }
            }
        }
        if p.flags & plane::P_END == 0 {
            return Ok(());
        }

        let status = s.upstream_status;
        if status == 0 {
            out.attempt(
                plane::ATT_RETRY,
                plane::FC_SERVER,
                0,
                "missing upstream HTTP status",
            )?;
            return Ok(());
        }
        if status >= 500 || status == 429 {
            let class = if status == 429 {
                plane::FC_RATE_LIMIT
            } else {
                plane::FC_SERVER
            };
            out.attempt(plane::ATT_RETRY, class, 0, "upstream transient batch error")?;
            return Ok(());
        }
        if status == 401 || status == 403 {
            out.attempt(plane::ATT_HARD, plane::FC_AUTH, 0, "upstream auth failure")?;
            return Ok(());
        }
        if status >= 400 {
            out.attempt(
                plane::ATT_RELAY,
                plane::FC_CLIENT,
                0,
                "upstream client error",
            )?;
            if s.phase == Phase::DeleteFileUpstream && status == 404 {
                out.delete(plane::LK_CALLER, &file_key(&s.resource_id))?;
                out.audit(
                    plane::AUDIT_REJECTED,
                    "file.delete.not_found",
                    &s.resource_id,
                )?;
            }
            if s.is_recovery {
                out.finish()?;
            } else {
                let err_bytes = normalize_upstream_error(s.target_protocol, &s.upstream_body);
                out.respond(status, 0)?;
                out.pair("content-type", CONTENT_TYPE_JSON)?;
                out.body(&err_bytes)?;
                out.end()?;
            }
            s.phase = Phase::Done;
            return Ok(());
        }
        if !(200..300).contains(&status) {
            out.attempt(
                plane::ATT_RELAY,
                plane::FC_SERVER,
                0,
                "unexpected upstream status",
            )?;
            if s.is_recovery {
                out.finish()?;
            } else {
                respond_openai_error(
                    out,
                    502,
                    "unexpected non-2xx response from upstream batch provider",
                    "server_error",
                    None,
                    Some("upstream_bad_gateway"),
                )?;
            }
            s.phase = Phase::Done;
            return Ok(());
        }
        if s.upstream_overflow {
            s.upstream_body = Vec::new();
            out.attempt(
                plane::ATT_RELAY,
                plane::FC_SERVER,
                0,
                "upstream response exceeded buffer limit",
            )?;
            if s.is_recovery {
                out.finish()?;
            } else {
                respond_openai_error(
                    out,
                    502,
                    "upstream batch response exceeded gateway size limit",
                    "server_error",
                    None,
                    Some("upstream_response_too_large"),
                )?;
            }
            s.phase = Phase::Done;
            return Ok(());
        }
        if s.upstream_output_gate_overflow {
            s.upstream_body = Vec::new();
            let fid = s
                .file_rec
                .as_ref()
                .map(|f| f.id.as_str())
                .unwrap_or(&s.resource_id);
            respond_output_gate_limit(out, fid)?;
            s.phase = Phase::Done;
            return Ok(());
        }

        let ttl = self.settings.limits.default_file_ttl_secs;
        let active_batch_ttl = ttl.max(u64::from(DEFAULT_COMPLETION_WINDOW_SECS));
        let now = cx.services().now_s();

        match s.phase {
            Phase::UploadForward => self.handle_upload_response(cx, s, out, ttl),
            Phase::DeleteFileUpstream => handle_delete_file_response(s, out),
            Phase::FileContentUpstream => {
                self.handle_file_content_response(cx, s, out, ttl, active_batch_ttl)
            }
            Phase::CreateBatchUpstream => {
                self.handle_create_batch_response(cx, s, out, now, ttl, active_batch_ttl)
            }
            Phase::GetBatchUpstream | Phase::CancelBatchUpstream | Phase::RecoverUpstream => {
                self.handle_poll_or_cancel_response(cx, s, out, now, ttl, active_batch_ttl)
            }
            Phase::RecoverResults => self.handle_recover_results_response(cx, s, out, ttl),
            Phase::Done
            | Phase::ListFiles
            | Phase::GetFile
            | Phase::DeleteFileLookup
            | Phase::FileContentLookup
            | Phase::FileContentLookupBatch
            | Phase::FileContentLookupChunks
            | Phase::CreateBatchLookupFile
            | Phase::CreateBatchLookupChunks
            | Phase::ListBatches
            | Phase::GetBatchLookup
            | Phase::CancelBatchLookup
            | Phase::RecoverLookup => Ok(()),
        }
    }

    fn handle_upload_response(&self, cx: Ctx, s: &mut Session, out: &mut Out, ttl: u64) -> Res {
        let _ = self;
        let Some(upload) = s.upload.as_ref() else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        let Some(proto) = s.target_protocol else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        let now = cx.services().now_s();
        let upload_ttl = upload
            .expires_after_seconds
            .map(|secs| secs.clamp(MIN_EXPIRES_AFTER_SECS, MAX_RECORD_TTL_SECS))
            .unwrap_or(ttl);
        let (file_id, upstream_id, wire_file) = match proto {
            Protocol::OpenAi => {
                let mut parsed: OpenAIFile = match json::parse(&s.upstream_body) {
                    Ok(p) => p,
                    Err(_) => {
                        fail_bad_gateway(
                            out,
                            s.is_recovery,
                            "upstream returned malformed file object",
                        )?;
                        s.phase = Phase::Done;
                        return Ok(());
                    }
                };
                if !is_safe_path_id(&parsed.id) {
                    fail_bad_gateway(
                        out,
                        s.is_recovery,
                        "upstream returned invalid file identifier",
                    )?;
                    s.phase = Phase::Done;
                    return Ok(());
                }
                if parsed.purpose != upload.purpose {
                    fail_bad_gateway(
                        out,
                        s.is_recovery,
                        "upstream returned mismatched file purpose",
                    )?;
                    s.phase = Phase::Done;
                    return Ok(());
                }
                truncate_utf8(&mut parsed.filename, 255);
                (parsed.id.clone(), parsed.id.clone(), parsed)
            }
            Protocol::Gemini => {
                let val: json::Value = match json::parse(&s.upstream_body) {
                    Ok(v) => v,
                    Err(_) => {
                        fail_bad_gateway(
                            out,
                            s.is_recovery,
                            "upstream returned malformed Gemini file object",
                        )?;
                        s.phase = Phase::Done;
                        return Ok(());
                    }
                };
                let Some(up_id) = val
                    .get("file")
                    .and_then(|f| f.get("name"))
                    .and_then(json::Value::as_str)
                    .filter(|name| is_safe_gemini_resource(name, "files/"))
                    .map(str::to_owned)
                else {
                    fail_bad_gateway(
                        out,
                        s.is_recovery,
                        "upstream returned invalid Gemini file name",
                    )?;
                    s.phase = Phase::Done;
                    return Ok(());
                };
                let fid = mint_id(cx, "file-");
                let gem_exp = val
                    .get("file")
                    .and_then(|f| f.get("expirationTime"))
                    .and_then(json::Value::as_str)
                    .and_then(parse_rfc3339_to_unix);
                let default_exp = now.saturating_add(upload_ttl);
                let wf = OpenAIFile {
                    id: fid.clone(),
                    object: String::from("file"),
                    bytes: Some(upload.content.len() as u64),
                    created_at: now,
                    expires_at: Some(gem_exp.map_or(default_exp, |g| g.min(default_exp))),
                    filename: upload.filename.clone(),
                    purpose: upload.purpose.clone(),
                    status: String::from("processed"),
                    status_details: None,
                };
                (fid, up_id, wf)
            }
            Protocol::Anthropic | Protocol::Bedrock => {
                return Err(Fail::failed(failed::F_INTERNAL));
            }
        };

        let rec = FileRecord {
            id: file_id.clone(),
            upstream_id,
            upstream_name: s.target_upstream.clone(),
            protocol: proto.as_str().to_owned(),
            filename: wire_file.filename.clone(),
            purpose: upload.purpose.clone(),
            bytes: wire_file.bytes.unwrap_or(upload.content.len() as u64),
            sha256_hex: sha256_hex(cx, &upload.content)?,
            created_at: wire_file.created_at,
            expires_at: wire_file.expires_at,
            item_count: s.upload_item_count,
            primary_model: s.upload_primary_model.clone(),
            endpoint: s.upload_endpoint.clone(),
            estimated_input_tokens: s.upload_est_in,
            estimated_output_tokens: s.upload_est_out,
            chunk_count: 0,
            inline_only: false,
            local_delete_only: false,
            pii_findings: s.upload_pii_findings,
            results_path: None,
            is_error_projection: false,
            batch_id: None,
            work_ref: None,
            usage_settled: false,
        };
        let rec_json = json::to_vec(&rec).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
        if rec_json.len() > INLINE_CHUNK_BYTES {
            fail_bad_gateway(
                out,
                s.is_recovery,
                "file metadata record exceeds store limit",
            )?;
            s.phase = Phase::Done;
            return Ok(());
        }
        let store_ttl = wire_file
            .expires_at
            .map(|exp| upload_ttl.min(exp.saturating_sub(now).max(60)))
            .unwrap_or(upload_ttl);
        out.store(plane::LK_CALLER, store_ttl, &file_key(&file_id), &rec_json)?;
        out.fact_text(FACT_PROVIDER, proto.as_str())?;
        out.audit(plane::AUDIT_APPLIED, "file.upload", &file_id)?;
        respond_json(out, 200, &wire_file)?;
        s.phase = Phase::Done;
        Ok(())
    }

    fn handle_file_content_response(
        &self,
        cx: Ctx,
        s: &mut Session,
        out: &mut Out,
        ttl: u64,
        active_batch_ttl: u64,
    ) -> Res {
        let Some(frec) = s.file_rec.clone() else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        let raw_body = std::mem::take(&mut s.upstream_body);
        let now = cx.services().now_s();
        let gate_cap_is_stricter =
            s.want_output_gate && MAX_PROJECTION_BYTES < self.settings.limits.max_file_bytes;
        let max_output_bytes = if s.want_output_gate {
            MAX_PROJECTION_BYTES.min(self.settings.limits.max_file_bytes)
        } else {
            self.settings.limits.max_file_bytes
        };
        let limits = ResultsLimits {
            max_output_bytes,
            max_lines: self.settings.limits.max_requests_per_batch,
        };
        let endpoint = frec.endpoint.as_deref().unwrap_or("/v1/chat/completions");

        let mut settled_now = false;
        let mut settled_usage = None::<BatchUsage>;
        let mut settled_completed = 0u64;
        let body_bytes = if frec.purpose == "batch_output" {
            match Protocol::parse(&frec.protocol) {
                Some(Protocol::Anthropic) => {
                    let model = frec.primary_model.as_deref().unwrap_or("claude");
                    let (projected, usage, cache_write_tokens, succeeded_count) =
                        match translate_anthropic_results_projection(
                            &raw_body,
                            model,
                            endpoint,
                            frec.created_at,
                            frec.is_error_projection,
                            limits,
                        ) {
                            Ok(res) => res,
                            Err(ResultsError::OutputLimitExceeded) => {
                                if gate_cap_is_stricter {
                                    respond_output_gate_limit(out, &frec.id)?;
                                } else {
                                    fail_bad_gateway_code(
                                        out,
                                        s.is_recovery,
                                        "upstream batch response exceeded gateway size limit",
                                        "upstream_response_too_large",
                                    )?;
                                }
                                s.phase = Phase::Done;
                                return Ok(());
                            }
                            Err(ResultsError::LineLimitExceeded) => {
                                fail_bad_gateway_code(
                                    out,
                                    s.is_recovery,
                                    "upstream batch response exceeded gateway line limit",
                                    "upstream_response_too_large",
                                )?;
                                s.phase = Phase::Done;
                                return Ok(());
                            }
                            Err(ResultsError::Malformed(_)) => {
                                fail_bad_gateway(
                                    out,
                                    s.is_recovery,
                                    "upstream returned malformed Anthropic results JSONL",
                                )?;
                                s.phase = Phase::Done;
                                return Ok(());
                            }
                        };
                    if !frec.is_error_projection && frec.item_count > 0 && succeeded_count == 0 {
                        fail_bad_gateway(
                            out,
                            s.is_recovery,
                            "Anthropic results JSONL contained no succeeded items",
                        )?;
                        s.phase = Phase::Done;
                        return Ok(());
                    }
                    if !frec.is_error_projection && !frec.usage_settled {
                        if let Some(wref) = frec.work_ref.as_deref() {
                            let completed_requests = frec.item_count.max(succeeded_count);
                            emit_run_usage(
                                cx,
                                out,
                                &UsageSettlement {
                                    work_ref: wref,
                                    evidence_bytes: &raw_body,
                                    usage: Some(&usage),
                                    cache_write_tokens,
                                    completed_requests,
                                },
                            )?;
                            settled_now = true;
                            settled_usage = Some(usage);
                            settled_completed = completed_requests;
                        }
                    }
                    drop(raw_body);
                    projected
                }
                Some(Protocol::Gemini) => {
                    let model = frec.primary_model.as_deref().unwrap_or("gemini");
                    let (projected, usage, succeeded_count) =
                        match translate_gemini_results_projection(
                            &raw_body,
                            model,
                            endpoint,
                            frec.created_at,
                            frec.is_error_projection,
                            limits,
                        ) {
                            Ok(res) => res,
                            Err(ResultsError::OutputLimitExceeded) => {
                                if gate_cap_is_stricter {
                                    respond_output_gate_limit(out, &frec.id)?;
                                } else {
                                    fail_bad_gateway_code(
                                        out,
                                        s.is_recovery,
                                        "upstream batch response exceeded gateway size limit",
                                        "upstream_response_too_large",
                                    )?;
                                }
                                s.phase = Phase::Done;
                                return Ok(());
                            }
                            Err(ResultsError::LineLimitExceeded) => {
                                fail_bad_gateway_code(
                                    out,
                                    s.is_recovery,
                                    "upstream batch response exceeded gateway line limit",
                                    "upstream_response_too_large",
                                )?;
                                s.phase = Phase::Done;
                                return Ok(());
                            }
                            Err(ResultsError::Malformed(_)) => {
                                fail_bad_gateway(
                                    out,
                                    s.is_recovery,
                                    "upstream returned malformed Gemini results JSONL",
                                )?;
                                s.phase = Phase::Done;
                                return Ok(());
                            }
                        };
                    if !frec.is_error_projection && frec.item_count > 0 && succeeded_count == 0 {
                        fail_bad_gateway(
                            out,
                            s.is_recovery,
                            "Gemini results JSONL contained no succeeded items",
                        )?;
                        s.phase = Phase::Done;
                        return Ok(());
                    }
                    if !frec.is_error_projection && !frec.usage_settled {
                        if let Some(wref) = frec.work_ref.as_deref() {
                            let completed_requests = frec.item_count.max(succeeded_count);
                            emit_run_usage(
                                cx,
                                out,
                                &UsageSettlement {
                                    work_ref: wref,
                                    evidence_bytes: &raw_body,
                                    usage: Some(&usage),
                                    cache_write_tokens: 0,
                                    completed_requests,
                                },
                            )?;
                            settled_now = true;
                            settled_usage = Some(usage);
                            settled_completed = completed_requests;
                        }
                    }
                    drop(raw_body);
                    projected
                }
                Some(Protocol::OpenAi | Protocol::Bedrock) | None => raw_body,
            }
        } else {
            raw_body
        };

        if settled_now {
            if let Some(mut brec) = s.batch_rec.take() {
                brec.batch.usage = settled_usage;
                brec.batch.usage_settled = true;
                if settled_completed > brec.batch.request_counts.completed {
                    brec.batch.request_counts.completed = settled_completed;
                    let floor = brec
                        .batch
                        .request_counts
                        .completed
                        .saturating_add(brec.batch.request_counts.failed);
                    brec.batch.request_counts.total = brec.batch.request_counts.total.max(floor);
                }
                let rec_json =
                    encode_batch_record(&mut brec).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                persist_batch_record(out, &brec, &rec_json, ttl, active_batch_ttl)?;
            }
        }

        let update_bytes =
            frec.purpose == "batch_output" && frec.bytes == 0 && !body_bytes.is_empty();
        let update_item_count = settled_now && settled_completed > frec.item_count;
        if settled_now || update_bytes || update_item_count || s.sync_file_settled {
            let mut updated_frec = frec.clone();
            if update_bytes {
                updated_frec.bytes = body_bytes.len() as u64;
            }
            if update_item_count {
                updated_frec.item_count = settled_completed;
            }
            if settled_now || s.sync_file_settled {
                updated_frec.usage_settled = true;
            }
            let rem_ttl = updated_frec
                .expires_at
                .map(|exp| exp.saturating_sub(now).max(60))
                .unwrap_or(ttl);
            commit_file_update_if_present(out, &updated_frec, rem_ttl)?;
        }

        respond_file_content(out, &frec.id, s.want_output_gate, &body_bytes)?;
        s.phase = Phase::Done;
        Ok(())
    }

    fn handle_create_batch_response(
        &self,
        cx: Ctx,
        s: &mut Session,
        out: &mut Out,
        now: u64,
        ttl: u64,
        active_batch_ttl: u64,
    ) -> Res {
        let _ = self;
        let Some(creq) = s.create_req.as_ref() else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        let Some(frec) = s.file_rec.as_ref() else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        let Some(proto) = s.target_protocol else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        let tr = match translate_batch_response(
            proto.as_str(),
            &BatchResponseCtx {
                busbar_batch_id: &s.pending_busbar_id,
                input_file_id: &creq.input_file_id,
                endpoint: &creq.endpoint,
                model: frec.primary_model.as_deref(),
                completion_window: &creq.completion_window,
                metadata: creq.metadata.as_ref(),
                now_s: now,
            },
            &s.upstream_body,
        ) {
            Ok(tr) => tr,
            Err(_) => {
                fail_bad_gateway(
                    out,
                    s.is_recovery,
                    "upstream returned malformed batch response",
                )?;
                s.phase = Phase::Done;
                return Ok(());
            }
        };

        let mut brec = batch_record_from_wire(
            &tr.batch,
            &tr.upstream_id,
            &s.target_upstream,
            proto.as_str(),
            s.work_ref.clone(),
            tr.results_path.clone(),
            false,
        );
        brec.output_expires_after_secs = creq.output_expires_after.as_ref().map(|e| e.seconds);
        if brec.batch.request_counts.total == 0 && frec.item_count > 0 {
            let floor = brec
                .batch
                .request_counts
                .completed
                .saturating_add(brec.batch.request_counts.failed);
            brec.batch.request_counts.total = frec.item_count.max(floor);
        }
        let defer_results_usage = should_defer_results_usage(&brec.batch);
        let should_settle =
            brec.batch.status.is_terminal() && !brec.batch.usage_settled && !defer_results_usage;
        let settle_wref = should_settle.then(|| brec.batch.work_ref.clone()).flatten();
        if settle_wref.is_some() {
            brec.batch.usage_settled = true;
        }
        let rec_json = match encode_batch_record(&mut brec) {
            Ok(bytes) => bytes,
            Err(RecordEncodeError::TooLarge) => {
                fail_bad_gateway(
                    out,
                    s.is_recovery,
                    "batch metadata record exceeds store limit",
                )?;
                s.phase = Phase::Done;
                return Ok(());
            }
            Err(RecordEncodeError::Internal) => return Err(Fail::failed(failed::F_INTERNAL)),
        };
        if let Err(err) = register_new_result_files(out, None, &brec, now, ttl) {
            match err {
                RecordEncodeError::TooLarge => {
                    fail_bad_gateway(
                        out,
                        s.is_recovery,
                        "result file metadata record exceeds store limit",
                    )?;
                    s.phase = Phase::Done;
                    return Ok(());
                }
                RecordEncodeError::Internal => return Err(Fail::failed(failed::F_INTERNAL)),
            }
        }
        if let Some(wref) = settle_wref.as_deref() {
            emit_run_usage(
                cx,
                out,
                &UsageSettlement {
                    work_ref: wref,
                    evidence_bytes: &s.upstream_body,
                    usage: brec.batch.usage.as_ref(),
                    cache_write_tokens: 0,
                    completed_requests: brec.batch.request_counts.completed,
                },
            )?;
        }
        persist_batch_record(out, &brec, &rec_json, ttl, active_batch_ttl)?;
        out.fact_text(FACT_PROVIDER, proto.as_str())?;
        out.audit(plane::AUDIT_APPLIED, "batch.create", &brec.batch.id)?;
        respond_json(out, 200, &brec.batch.to_wire())?;
        s.batch_created = true;
        s.phase = Phase::Done;
        Ok(())
    }

    fn handle_poll_or_cancel_response(
        &self,
        cx: Ctx,
        s: &mut Session,
        out: &mut Out,
        now: u64,
        ttl: u64,
        active_batch_ttl: u64,
    ) -> Res {
        let _ = self;
        let Some(prev) = s.batch_rec.clone() else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        if s.phase == Phase::CancelBatchUpstream
            && is_empty_provider_cancel_ack(&prev.batch.protocol, &s.upstream_body)
        {
            let mut updated = prev.clone();
            if !updated.batch.status.is_terminal() {
                updated.batch.status = BatchStatus::Cancelling;
                updated.batch.cancelling_at = updated.batch.cancelling_at.or(Some(now));
            }
            if updated != prev {
                let rec_json = encode_batch_record(&mut updated)
                    .map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                persist_batch_record(out, &updated, &rec_json, ttl, active_batch_ttl)?;
            }
            out.audit(plane::AUDIT_APPLIED, "batch.cancel", &updated.batch.id)?;
            respond_json(out, 200, &updated.batch.to_wire())?;
            s.phase = Phase::Done;
            return Ok(());
        }
        let tr = match translate_batch_response(
            &prev.batch.protocol,
            &BatchResponseCtx {
                busbar_batch_id: &prev.batch.id,
                input_file_id: &prev.batch.input_file_id,
                endpoint: &prev.batch.endpoint,
                model: prev.batch.model.as_deref(),
                completion_window: &prev.batch.completion_window,
                metadata: prev.batch.metadata.as_ref(),
                now_s: now,
            },
            &s.upstream_body,
        ) {
            Ok(tr) => tr,
            Err(_) => {
                fail_bad_gateway(
                    out,
                    s.is_recovery,
                    "upstream returned malformed batch response",
                )?;
                s.phase = Phase::Done;
                return Ok(());
            }
        };

        let mut updated = batch_record_from_wire(
            &tr.batch,
            &tr.upstream_id,
            &prev.batch.upstream_name,
            &prev.batch.protocol,
            prev.batch.work_ref.clone().or_else(|| s.work_ref.clone()),
            tr.results_path.or_else(|| prev.batch.results_path.clone()),
            prev.batch.usage_settled,
        );
        apply_monotonic_prev(&prev, &mut updated);

        let defer_results_usage = should_defer_results_usage(&updated.batch);

        if s.phase == Phase::RecoverUpstream && defer_results_usage {
            let proto = Protocol::parse(&updated.batch.protocol);
            let raw_results = updated.batch.results_path.as_deref().unwrap_or("");
            let follow_up_path = match proto {
                Some(Protocol::Anthropic) => raw_results.to_owned(),
                Some(Protocol::Gemini) => {
                    let Some(dl_path) =
                        gemini_download_path(&s.target_gemini_api_version, raw_results)
                    else {
                        fail_bad_gateway(
                            out,
                            s.is_recovery,
                            "Gemini batch results file path is invalid",
                        )?;
                        s.phase = Phase::Done;
                        return Ok(());
                    };
                    dl_path
                }
                _ => return Err(Fail::failed(failed::F_INTERNAL)),
            };
            let changed = updated != prev;
            let rec_json = if changed {
                match encode_batch_record(&mut updated) {
                    Ok(bytes) => Some(bytes),
                    Err(RecordEncodeError::TooLarge) => {
                        fail_bad_gateway(
                            out,
                            s.is_recovery,
                            "batch metadata record exceeds store limit",
                        )?;
                        s.phase = Phase::Done;
                        return Ok(());
                    }
                    Err(RecordEncodeError::Internal) => {
                        return Err(Fail::failed(failed::F_INTERNAL));
                    }
                }
            } else {
                None
            };
            if let Err(err) = register_new_result_files(out, Some(&prev), &updated, now, ttl) {
                match err {
                    RecordEncodeError::TooLarge => {
                        fail_bad_gateway(
                            out,
                            s.is_recovery,
                            "result file metadata record exceeds store limit",
                        )?;
                        s.phase = Phase::Done;
                        return Ok(());
                    }
                    RecordEncodeError::Internal => return Err(Fail::failed(failed::F_INTERNAL)),
                }
            }
            if let Some(bytes) = rec_json.as_deref() {
                persist_batch_record(out, &updated, bytes, ttl, active_batch_ttl)?;
            }
            s.batch_rec = Some(updated);
            s.upstream_status = 0;
            s.upstream_body = Vec::new();
            s.upstream_overflow = false;
            s.upstream_output_gate_overflow = false;
            s.upstream_truncated_err = false;
            s.phase = Phase::RecoverResults;
            out.up_new(1, plane::CARRIER_DEFAULT, plane::OUTBOUND_DEFAULT)?;
            out.method("GET")?;
            out.path(&join_path(&s.target_base_path, &follow_up_path))?;
            if proto == Some(Protocol::Anthropic) {
                out.pair("anthropic-version", s.target_anthropic_version.as_bytes())?;
            }
            out.up_end()?;
            return Ok(());
        }

        let should_settle = updated.batch.status.is_terminal()
            && !updated.batch.usage_settled
            && !defer_results_usage;
        let settle_wref = should_settle
            .then(|| updated.batch.work_ref.clone())
            .flatten();
        if settle_wref.is_some() {
            updated.batch.usage_settled = true;
        }
        let changed = updated != prev;

        // Encode before registering result files or emitting RUN_USAGE so oversized records fail
        // cleanly without side effects.
        let rec_json = if changed {
            match encode_batch_record(&mut updated) {
                Ok(bytes) => Some(bytes),
                Err(RecordEncodeError::TooLarge) => {
                    fail_bad_gateway(
                        out,
                        s.is_recovery,
                        "batch metadata record exceeds store limit",
                    )?;
                    s.phase = Phase::Done;
                    return Ok(());
                }
                Err(RecordEncodeError::Internal) => return Err(Fail::failed(failed::F_INTERNAL)),
            }
        } else {
            None
        };

        // Register ownership of output/error files only when newly populated so deleted
        // files are never resurrected and `created_at` is never overwritten.
        if let Err(err) = register_new_result_files(out, Some(&prev), &updated, now, ttl) {
            match err {
                RecordEncodeError::TooLarge => {
                    fail_bad_gateway(
                        out,
                        s.is_recovery,
                        "result file metadata record exceeds store limit",
                    )?;
                    s.phase = Phase::Done;
                    return Ok(());
                }
                RecordEncodeError::Internal => return Err(Fail::failed(failed::F_INTERNAL)),
            }
        }

        // Settle durable work usage ONCE when entering a terminal state.
        if let Some(wref) = settle_wref.as_deref() {
            emit_run_usage(
                cx,
                out,
                &UsageSettlement {
                    work_ref: wref,
                    evidence_bytes: &s.upstream_body,
                    usage: updated.batch.usage.as_ref(),
                    cache_write_tokens: 0,
                    completed_requests: updated.batch.request_counts.completed,
                },
            )?;
        }

        // Skip redundant `batch:<id>` overwrites when nothing changed. Note: cross-replica
        // terminal CAS requires `LK_RETAIN`, which frozen 1.6.0 `COMMIT` (`RecPutRec`) forbids.
        if let Some(bytes) = rec_json.as_deref() {
            persist_batch_record(out, &updated, bytes, ttl, active_batch_ttl)?;
        }

        let action = match s.phase {
            Phase::CancelBatchUpstream => "batch.cancel",
            Phase::RecoverUpstream => "batch.recover",
            _ => "batch.retrieve",
        };
        out.audit(plane::AUDIT_APPLIED, action, &updated.batch.id)?;

        if s.is_recovery {
            out.finish()?;
        } else {
            respond_json(out, 200, &updated.batch.to_wire())?;
        }
        s.phase = Phase::Done;
        Ok(())
    }

    fn handle_recover_results_response(
        &self,
        cx: Ctx,
        s: &mut Session,
        out: &mut Out,
        ttl: u64,
    ) -> Res {
        let Some(mut updated) = s.batch_rec.clone() else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        let raw_body = std::mem::take(&mut s.upstream_body);
        let max_lines = self.settings.limits.max_requests_per_batch;
        let (usage, cache_write_tokens, succeeded_count) =
            match Protocol::parse(&updated.batch.protocol) {
                Some(Protocol::Anthropic) => {
                    match aggregate_anthropic_results_usage(&raw_body, max_lines) {
                        Ok(res) => res,
                        Err(_) => {
                            fail_bad_gateway(
                                out,
                                true,
                                "upstream returned malformed Anthropic results JSONL",
                            )?;
                            s.phase = Phase::Done;
                            return Ok(());
                        }
                    }
                }
                Some(Protocol::Gemini) => {
                    match aggregate_gemini_results_usage(&raw_body, max_lines) {
                        Ok((usage, count)) => (usage, 0, count),
                        Err(_) => {
                            fail_bad_gateway(
                                out,
                                true,
                                "upstream returned malformed Gemini results JSONL",
                            )?;
                            s.phase = Phase::Done;
                            return Ok(());
                        }
                    }
                }
                _ => return Err(Fail::failed(failed::F_INTERNAL)),
            };
        if updated.batch.request_counts.completed > 0 && succeeded_count == 0 {
            fail_bad_gateway(
                out,
                true,
                "batch results JSONL contained no succeeded items",
            )?;
            s.phase = Phase::Done;
            return Ok(());
        }
        let completed_requests = updated.batch.request_counts.completed.max(succeeded_count);
        if completed_requests > updated.batch.request_counts.completed {
            updated.batch.request_counts.completed = completed_requests;
            let floor = updated
                .batch
                .request_counts
                .completed
                .saturating_add(updated.batch.request_counts.failed);
            updated.batch.request_counts.total = updated.batch.request_counts.total.max(floor);
        }
        updated.batch.usage = Some(usage);
        let settle_wref = (!updated.batch.usage_settled)
            .then(|| updated.batch.work_ref.clone())
            .flatten();
        if settle_wref.is_some() {
            updated.batch.usage_settled = true;
        }
        let rec_json =
            encode_batch_record(&mut updated).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
        if let Some(wref) = settle_wref.as_deref() {
            emit_run_usage(
                cx,
                out,
                &UsageSettlement {
                    work_ref: wref,
                    evidence_bytes: &raw_body,
                    usage: updated.batch.usage.as_ref(),
                    cache_write_tokens,
                    completed_requests,
                },
            )?;
        }
        let terminal_ttl = terminal_batch_ttl(&updated, ttl);
        out.store(
            plane::LK_CALLER | plane::LK_RETAIN,
            terminal_ttl,
            &batch_key(&updated.batch.id),
            &rec_json,
        )?;
        out.audit(plane::AUDIT_APPLIED, "batch.recover", &updated.batch.id)?;
        out.finish()?;
        s.phase = Phase::Done;
        Ok(())
    }
}

fn handle_get_file(s: &mut Session, hits: &[(&[u8], &[u8])], now: u64, out: &mut Out) -> Res {
    let Some(&(_, val)) = hits.first() else {
        out.audit(
            plane::AUDIT_REJECTED,
            "file.retrieve.not_found",
            &s.resource_id,
        )?;
        respond_openai_error(
            out,
            404,
            "No such File object",
            "invalid_request_error",
            Some("file_id"),
            Some("file_not_found"),
        )?;
        s.phase = Phase::Done;
        return Ok(());
    };
    let rec: FileRecord = json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
    if rec.expires_at.is_some_and(|exp| exp <= now) {
        out.audit(plane::AUDIT_REJECTED, "file.retrieve.not_found", &rec.id)?;
        respond_openai_error(
            out,
            404,
            "No such File object",
            "invalid_request_error",
            Some("file_id"),
            Some("file_not_found"),
        )?;
        s.phase = Phase::Done;
        return Ok(());
    }
    out.audit(plane::AUDIT_APPLIED, "file.retrieve", &rec.id)?;
    respond_json(out, 200, &rec.to_wire())?;
    s.phase = Phase::Done;
    Ok(())
}

fn handle_delete_file_lookup(
    s: &mut Session,
    hits: &[(&[u8], &[u8])],
    now: u64,
    out: &mut Out,
) -> Res {
    let Some(&(_, val)) = hits.first() else {
        out.audit(
            plane::AUDIT_REJECTED,
            "file.delete.not_found",
            &s.resource_id,
        )?;
        respond_openai_error(
            out,
            404,
            "No such File object",
            "invalid_request_error",
            Some("file_id"),
            Some("file_not_found"),
        )?;
        s.phase = Phase::Done;
        return Ok(());
    };
    let rec: FileRecord = json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
    if rec.expires_at.is_some_and(|exp| exp <= now) {
        out.delete(plane::LK_CALLER, &file_key(&rec.id))?;
        if rec.inline_only {
            for idx in 0..rec.chunk_count {
                out.delete(plane::LK_CALLER, &chunk_key(&rec.id, idx))?;
            }
        }
        out.audit(plane::AUDIT_REJECTED, "file.delete.not_found", &rec.id)?;
        respond_openai_error(
            out,
            404,
            "No such File object",
            "invalid_request_error",
            Some("file_id"),
            Some("file_not_found"),
        )?;
        s.phase = Phase::Done;
        return Ok(());
    }
    if rec.inline_only || rec.local_delete_only {
        out.delete(plane::LK_CALLER, &file_key(&rec.id))?;
        if rec.inline_only {
            for idx in 0..rec.chunk_count {
                out.delete(plane::LK_CALLER, &chunk_key(&rec.id, idx))?;
            }
        }
        out.audit(plane::AUDIT_APPLIED, "file.delete", &rec.id)?;
        respond_json(
            out,
            200,
            &DeleteFileResponse {
                id: rec.id,
                object: String::from("file"),
                deleted: true,
            },
        )?;
        s.phase = Phase::Done;
    } else {
        let up = rec.upstream_name.clone();
        s.file_rec = Some(rec);
        s.phase = Phase::DeleteFileUpstream;
        out.forward(0)?;
        out.fact_text(plane::W_UPSTREAM, &up)?;
    }
    Ok(())
}

fn handle_file_content_lookup(
    s: &mut Session,
    hits: &[(&[u8], &[u8])],
    now: u64,
    out: &mut Out,
) -> Res {
    let Some(&(_, val)) = hits.first() else {
        out.audit(
            plane::AUDIT_REJECTED,
            "file.content.not_found",
            &s.resource_id,
        )?;
        respond_openai_error(
            out,
            404,
            "No such File object",
            "invalid_request_error",
            Some("file_id"),
            Some("file_not_found"),
        )?;
        s.phase = Phase::Done;
        return Ok(());
    };
    let rec: FileRecord = json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
    if rec.expires_at.is_some_and(|exp| exp <= now) {
        out.audit(plane::AUDIT_REJECTED, "file.content.not_found", &rec.id)?;
        respond_openai_error(
            out,
            404,
            "No such File object",
            "invalid_request_error",
            Some("file_id"),
            Some("file_not_found"),
        )?;
        s.phase = Phase::Done;
        return Ok(());
    }
    if rec.inline_only {
        if rec.chunk_count == 0 {
            respond_file_content(out, &rec.id, s.want_output_gate, b"")?;
            s.phase = Phase::Done;
        } else {
            let chunks = rec.chunk_count;
            let fid = rec.id.clone();
            s.file_rec = Some(rec);
            s.phase = Phase::FileContentLookupChunks;
            out.lookup(
                plane::LK_CALLER | plane::LK_PREFIX,
                chunks,
                &chunk_prefix(&fid),
            )?;
        }
    } else if should_check_deferred_batch(&rec) {
        let Some(bid) = rec.batch_id.clone() else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        s.file_rec = Some(rec);
        s.phase = Phase::FileContentLookupBatch;
        out.lookup(plane::LK_CALLER, 1, &batch_key(&bid))?;
    } else {
        let up = rec.upstream_name.clone();
        s.file_rec = Some(rec);
        s.phase = Phase::FileContentUpstream;
        out.forward(0)?;
        out.fact_text(plane::W_UPSTREAM, &up)?;
    }
    Ok(())
}

fn handle_file_content_lookup_batch(
    s: &mut Session,
    hits: &[(&[u8], &[u8])],
    out: &mut Out,
) -> Res {
    let Some(frec) = s.file_rec.as_mut() else {
        return Err(Fail::failed(failed::F_INTERNAL));
    };
    if let Some(&(_, val)) = hits.first() {
        let brec = parse_batch_record(val)?;
        if brec.batch.usage_settled {
            frec.usage_settled = true;
            s.sync_file_settled = true;
        } else {
            s.batch_rec = Some(brec);
        }
    }
    let up = frec.upstream_name.clone();
    s.phase = Phase::FileContentUpstream;
    out.forward(0)?;
    out.fact_text(plane::W_UPSTREAM, &up)?;
    Ok(())
}

fn handle_file_content_lookup_chunks(
    s: &mut Session,
    hits: &[(&[u8], &[u8])],
    out: &mut Out,
) -> Res {
    let Some(frec) = s.file_rec.as_ref() else {
        return Err(Fail::failed(failed::F_INTERNAL));
    };
    let assembled = match assemble_staged_chunks(hits, &frec.id, frec.chunk_count, frec.bytes) {
        Ok(buf) => buf,
        Err(_) => {
            out.audit(plane::AUDIT_REJECTED, "file.content.not_found", &frec.id)?;
            respond_openai_error(
                out,
                404,
                "staged file chunks are incomplete or expired",
                "invalid_request_error",
                Some("file_id"),
                Some("file_not_found"),
            )?;
            s.phase = Phase::Done;
            return Ok(());
        }
    };
    respond_file_content(out, &frec.id, s.want_output_gate, &assembled)?;
    s.phase = Phase::Done;
    Ok(())
}

fn handle_list_batches(s: &mut Session, hits: &[(&[u8], &[u8])], out: &mut Out) -> Res {
    let after = parse_query_param(&s.query, "after");
    let limit = parse_query_param(&s.query, "limit")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(20)
        .clamp(1, 100);

    let mut batches: Vec<BatchRecord> = Vec::new();
    for &(_, val) in hits {
        let rec: BatchRecord = json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
        batches.push(rec);
    }
    batches.sort_by(|a, b| {
        b.created_at
            .cmp(&a.created_at)
            .then_with(|| a.id.cmp(&b.id))
    });
    let start = match after.as_deref() {
        None => 0,
        Some(aid) => match batches.iter().position(|b| b.id == aid) {
            Some(i) => i + 1,
            None => batches.len(),
        },
    };
    let slice = batches.get(start..).unwrap_or(&[]);
    let has_more = slice.len() > limit;
    let page: Vec<_> = slice.iter().take(limit).map(BatchRecord::to_wire).collect();
    let resp = ListBatchesResponse {
        object: String::from("list"),
        first_id: page.first().map(|b| b.id.clone()),
        last_id: page.last().map(|b| b.id.clone()),
        data: page,
        has_more,
    };
    out.audit(plane::AUDIT_APPLIED, "batch.list", "caller_scope")?;
    respond_json(out, 200, &resp)?;
    s.phase = Phase::Done;
    Ok(())
}

fn handle_get_batch_lookup(s: &mut Session, hits: &[(&[u8], &[u8])], out: &mut Out) -> Res {
    let Some(&(_, val)) = hits.first() else {
        out.audit(
            plane::AUDIT_REJECTED,
            "batch.retrieve.not_found",
            &s.resource_id,
        )?;
        respond_openai_error(
            out,
            404,
            "No batch found with that ID",
            "invalid_request_error",
            Some("batch_id"),
            Some("batch_not_found"),
        )?;
        s.phase = Phase::Done;
        return Ok(());
    };
    let brec = parse_batch_record(val)?;
    if brec.batch.status.is_terminal() && brec.batch.usage_settled {
        out.audit(plane::AUDIT_APPLIED, "batch.retrieve", &brec.batch.id)?;
        respond_json(out, 200, &brec.batch.to_wire())?;
        s.phase = Phase::Done;
        return Ok(());
    }
    let up = brec.batch.upstream_name.clone();
    s.batch_rec = Some(brec);
    s.phase = Phase::GetBatchUpstream;
    out.forward(0)?;
    out.fact_text(plane::W_UPSTREAM, &up)?;
    Ok(())
}

fn handle_cancel_batch_lookup(s: &mut Session, hits: &[(&[u8], &[u8])], out: &mut Out) -> Res {
    let Some(&(_, val)) = hits.first() else {
        out.audit(
            plane::AUDIT_REJECTED,
            "batch.cancel.not_found",
            &s.resource_id,
        )?;
        respond_openai_error(
            out,
            404,
            "No batch found with that ID",
            "invalid_request_error",
            Some("batch_id"),
            Some("batch_not_found"),
        )?;
        s.phase = Phase::Done;
        return Ok(());
    };
    let brec = parse_batch_record(val)?;
    if brec.batch.status.is_terminal() {
        respond_openai_error(
            out,
            409,
            "Cannot cancel a batch that has already reached a terminal state",
            "invalid_request_error",
            Some("batch_id"),
            Some("batch_already_terminal"),
        )?;
        s.phase = Phase::Done;
        return Ok(());
    }
    let up = brec.batch.upstream_name.clone();
    s.batch_rec = Some(brec);
    s.phase = Phase::CancelBatchUpstream;
    out.forward(0)?;
    out.fact_text(plane::W_UPSTREAM, &up)?;
    Ok(())
}

fn handle_recover_lookup(s: &mut Session, hits: &[(&[u8], &[u8])], out: &mut Out) -> Res {
    let Some(&(_, val)) = hits.first() else {
        out.finish()?;
        s.phase = Phase::Done;
        return Ok(());
    };
    let brec = parse_batch_record(val)?;
    if brec.batch.usage_settled {
        out.finish()?;
        s.phase = Phase::Done;
        return Ok(());
    }
    let up = brec.batch.upstream_name.clone();
    s.batch_rec = Some(brec);
    s.phase = Phase::RecoverUpstream;
    out.forward(0)?;
    out.fact_text(plane::W_UPSTREAM, &up)?;
    Ok(())
}

fn handle_delete_file_response(s: &mut Session, out: &mut Out) -> Res {
    let fid = s.resource_id.clone();
    if s.target_protocol == Some(Protocol::OpenAi)
        && (s.upstream_status != 204 || !s.upstream_body.is_empty())
    {
        let parsed: DeleteFileResponse = match json::parse(&s.upstream_body) {
            Ok(p) => p,
            Err(_) => {
                fail_bad_gateway(
                    out,
                    s.is_recovery,
                    "upstream returned malformed delete file response",
                )?;
                s.phase = Phase::Done;
                return Ok(());
            }
        };
        if !parsed.deleted {
            out.audit(plane::AUDIT_REJECTED, "file.delete", &fid)?;
            respond_json(out, 200, &parsed)?;
            s.phase = Phase::Done;
            return Ok(());
        }
    }
    out.delete(plane::LK_CALLER, &file_key(&fid))?;
    out.audit(plane::AUDIT_APPLIED, "file.delete", &fid)?;
    respond_json(
        out,
        200,
        &DeleteFileResponse {
            id: fid,
            object: String::from("file"),
            deleted: true,
        },
    )?;
    s.phase = Phase::Done;
    Ok(())
}

struct UsageSettlement<'a> {
    work_ref: &'a str,
    evidence_bytes: &'a [u8],
    usage: Option<&'a BatchUsage>,
    cache_write_tokens: u64,
    completed_requests: u64,
}

struct ResultFileCtx<'a> {
    fid: &'a str,
    is_err: bool,
    now: u64,
    ttl: u64,
}

fn gemini_download_path(ver: &str, raw_path: &str) -> Option<String> {
    let ver_prefix = format!("/{ver}/");
    let trimmed = raw_path
        .strip_prefix(&ver_prefix)
        .or_else(|| raw_path.strip_prefix('/'))
        .unwrap_or(raw_path);
    is_safe_gemini_resource(trimmed, "files/")
        .then(|| format!("/download/{ver}/{trimmed}:download?alt=media"))
}

fn should_defer_results_usage(brec: &BatchRecord) -> bool {
    let proto = Protocol::parse(&brec.protocol);
    matches!(proto, Some(Protocol::Anthropic | Protocol::Gemini))
        && brec.status.is_terminal()
        && !brec.usage_settled
        && (brec.request_counts.completed > 0
            || (proto == Some(Protocol::Gemini) && brec.output_file_id.is_some()))
        && brec.usage.is_none()
        && brec.results_path.is_some()
}

fn should_check_deferred_batch(rec: &FileRecord) -> bool {
    matches!(
        Protocol::parse(&rec.protocol),
        Some(Protocol::Anthropic | Protocol::Gemini)
    ) && rec.purpose == "batch_output"
        && !rec.is_error_projection
        && !rec.usage_settled
        && rec.work_ref.is_some()
        && rec.batch_id.is_some()
}

fn is_empty_provider_cancel_ack(protocol: &str, raw_body: &[u8]) -> bool {
    if !matches!(
        Protocol::parse(protocol),
        Some(Protocol::Gemini | Protocol::Bedrock)
    ) {
        return false;
    }
    let trimmed = raw_body.trim_ascii();
    if trimmed.is_empty() {
        return true;
    }
    matches!(
        json::parse::<json::Value>(trimmed),
        Ok(json::Value::Object(map)) if map.is_empty()
    )
}

const fn phase_rank(s: BatchStatus) -> u8 {
    match s {
        BatchStatus::Validating => 0,
        BatchStatus::InProgress => 1,
        BatchStatus::Finalizing => 2,
        BatchStatus::Cancelling => 3,
        BatchStatus::Completed
        | BatchStatus::Failed
        | BatchStatus::Expired
        | BatchStatus::Cancelled => 4,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StoredBatchRecord {
    #[serde(flatten)]
    batch: BatchRecord,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    output_expires_after_secs: Option<u64>,
}

fn parse_batch_record(val: &[u8]) -> Result<StoredBatchRecord, Fail> {
    json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))
}

fn apply_monotonic_prev(prev: &StoredBatchRecord, updated: &mut StoredBatchRecord) {
    let prev_b = &prev.batch;
    let upd_b = &mut updated.batch;
    upd_b.in_progress_at = prev_b.in_progress_at.or(upd_b.in_progress_at);
    upd_b.finalizing_at = prev_b.finalizing_at.or(upd_b.finalizing_at);
    upd_b.cancelling_at = prev_b.cancelling_at.or(upd_b.cancelling_at);

    if upd_b.request_counts.completed < prev_b.request_counts.completed {
        upd_b.request_counts.completed = prev_b.request_counts.completed;
    }
    if upd_b.request_counts.failed < prev_b.request_counts.failed {
        upd_b.request_counts.failed = prev_b.request_counts.failed;
    }
    let floor_total = upd_b
        .request_counts
        .completed
        .saturating_add(upd_b.request_counts.failed);
    upd_b.request_counts.total = upd_b
        .request_counts
        .total
        .max(prev_b.request_counts.total)
        .max(floor_total);

    if prev_b.status.is_terminal() {
        upd_b.status = prev_b.status;
        match prev_b.status {
            BatchStatus::Completed => {
                upd_b.completed_at = prev_b.completed_at.or(upd_b.completed_at);
                upd_b.failed_at = None;
                upd_b.expired_at = None;
                upd_b.cancelled_at = None;
            }
            BatchStatus::Failed => {
                upd_b.completed_at = None;
                upd_b.failed_at = prev_b.failed_at.or(upd_b.failed_at);
                upd_b.expired_at = None;
                upd_b.cancelled_at = None;
            }
            BatchStatus::Expired => {
                upd_b.completed_at = None;
                upd_b.failed_at = None;
                upd_b.expired_at = prev_b.expired_at.or(upd_b.expired_at);
                upd_b.cancelled_at = None;
            }
            BatchStatus::Cancelled => {
                upd_b.completed_at = None;
                upd_b.failed_at = None;
                upd_b.expired_at = None;
                upd_b.cancelled_at = prev_b.cancelled_at.or(upd_b.cancelled_at);
            }
            BatchStatus::Validating
            | BatchStatus::InProgress
            | BatchStatus::Finalizing
            | BatchStatus::Cancelling => {}
        }
    } else if !upd_b.status.is_terminal() && phase_rank(upd_b.status) < phase_rank(prev_b.status) {
        upd_b.status = prev_b.status;
    }

    upd_b.output_file_id = upd_b
        .output_file_id
        .take()
        .or_else(|| prev_b.output_file_id.clone());
    upd_b.error_file_id = upd_b
        .error_file_id
        .take()
        .or_else(|| prev_b.error_file_id.clone());
    upd_b.usage = upd_b.usage.take().or_else(|| prev_b.usage.clone());
    if updated.output_expires_after_secs.is_none() {
        updated.output_expires_after_secs = prev.output_expires_after_secs;
    }
    if prev_b.usage_settled {
        upd_b.usage_settled = true;
    }
}

fn terminal_batch_ttl(brec: &StoredBatchRecord, default_ttl: u64) -> u64 {
    let result_ttl = brec
        .output_expires_after_secs
        .map(|secs| secs.clamp(MIN_EXPIRES_AFTER_SECS, MAX_RECORD_TTL_SECS))
        .unwrap_or(default_ttl);
    default_ttl.max(result_ttl).min(MAX_RECORD_TTL_SECS)
}

fn persist_batch_record(
    out: &mut Out,
    brec: &StoredBatchRecord,
    rec_json: &[u8],
    ttl: u64,
    active_batch_ttl: u64,
) -> Res {
    let (flags, store_ttl) = if brec.batch.status.is_terminal() {
        (
            plane::LK_CALLER | plane::LK_RETAIN,
            terminal_batch_ttl(brec, ttl),
        )
    } else {
        (plane::LK_CALLER, active_batch_ttl)
    };
    out.store(flags, store_ttl, &batch_key(&brec.batch.id), rec_json)?;
    Ok(())
}

enum RecordEncodeError {
    Internal,
    TooLarge,
}

fn commit_file_update_if_present(out: &mut Out, frec: &FileRecord, ttl: u64) -> Res {
    let fjson = json::to_vec(frec).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
    if fjson.len() > INLINE_CHUNK_BYTES {
        return Err(Fail::failed(failed::F_INTERNAL));
    }
    let key = file_key(&frec.id);
    let mut ops = Staged::new();
    ops.rec_pred(REC_CALLER | PRED_PRESENT, &key, b"")?;
    ops.rec_put(REC_CALLER, ttl, &key, &fjson)?;
    out.commit(CHECK_FILE_UPDATE, &ops)?;
    Ok(())
}

fn encode_batch_record(brec: &mut StoredBatchRecord) -> Result<Vec<u8>, RecordEncodeError> {
    crate::translate::bound_batch_errors(&mut brec.batch.errors);
    let mut bytes = json::to_vec(brec).map_err(|_| RecordEncodeError::Internal)?;
    while bytes.len() > INLINE_CHUNK_BYTES {
        let Some(errs) = brec.batch.errors.as_mut() else {
            return Err(RecordEncodeError::TooLarge);
        };
        if errs.data.is_empty() {
            brec.batch.errors = None;
            bytes = json::to_vec(brec).map_err(|_| RecordEncodeError::Internal)?;
            break;
        }
        let next_len = errs.data.len() / 2;
        errs.data.truncate(next_len);
        if errs.data.is_empty() {
            brec.batch.errors = None;
        }
        bytes = json::to_vec(brec).map_err(|_| RecordEncodeError::Internal)?;
    }
    if bytes.len() > INLINE_CHUNK_BYTES {
        return Err(RecordEncodeError::TooLarge);
    }
    Ok(bytes)
}

fn respond_output_gate_limit(out: &mut Out, file_id: &str) -> Res {
    out.audit(
        plane::AUDIT_REJECTED,
        "file.content.output_gate_limit",
        file_id,
    )?;
    let err_bytes = error_body(
        "output file exceeds maximum size permitted for output gating",
        "invalid_request_error",
        Some("file_id"),
        Some("output_too_large_for_output_gate"),
    );
    out.respond(413, 0)?;
    out.pair("content-type", CONTENT_TYPE_JSON)?;
    out.output(&err_bytes)?;
    out.body(&err_bytes)?;
    out.end()?;
    Ok(())
}

fn respond_file_content(
    out: &mut Out,
    file_id: &str,
    want_output_gate: bool,
    body_bytes: &[u8],
) -> Res {
    if want_output_gate && body_bytes.len() > MAX_PROJECTION_BYTES {
        return respond_output_gate_limit(out, file_id);
    }
    out.audit(plane::AUDIT_APPLIED, "file.content", file_id)?;
    out.respond(200, 0)?;
    out.pair("content-type", CONTENT_TYPE_NDJSON)?;
    if want_output_gate {
        out.output(body_bytes)?;
    }
    out.body(body_bytes)?;
    out.end()?;
    Ok(())
}

fn fail_bad_gateway(out: &mut Out, is_recovery: bool, reason: &str) -> Res {
    fail_bad_gateway_code(out, is_recovery, reason, "upstream_bad_gateway")
}

fn fail_bad_gateway_code(out: &mut Out, is_recovery: bool, reason: &str, code: &str) -> Res {
    out.attempt(plane::ATT_RELAY, plane::FC_SERVER, 0, reason)?;
    if is_recovery {
        out.finish()?;
    } else {
        respond_openai_error(out, 502, reason, "server_error", None, Some(code))?;
    }
    Ok(())
}

fn assemble_staged_chunks(
    hits: &[(&[u8], &[u8])],
    file_id: &str,
    expected_chunks: u32,
    expected_bytes: u64,
) -> Result<Vec<u8>, Fail> {
    if hits.len() != expected_chunks as usize {
        return Err(Fail::failed(failed::F_INTERNAL));
    }
    let mut by_key: BTreeMap<&[u8], &[u8]> = BTreeMap::new();
    let mut total_bytes = 0u64;
    for &(k, v) in hits {
        by_key.insert(k, v);
        total_bytes = total_bytes.saturating_add(v.len() as u64);
    }
    if total_bytes != expected_bytes {
        return Err(Fail::failed(failed::F_INTERNAL));
    }
    let cap = usize::try_from(total_bytes).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
    let mut assembled = Vec::with_capacity(cap);
    for idx in 0..expected_chunks {
        let key = chunk_key(file_id, idx);
        let Some(&chunk) = by_key.get(key.as_slice()) else {
            return Err(Fail::failed(failed::F_INTERNAL));
        };
        assembled.extend_from_slice(chunk);
    }
    if assembled.len() as u64 != expected_bytes {
        return Err(Fail::failed(failed::F_INTERNAL));
    }
    Ok(assembled)
}

fn make_result_file_record(brec: &BatchRecord, ctx: ResultFileCtx<'_>) -> FileRecord {
    FileRecord {
        id: ctx.fid.to_owned(),
        upstream_id: if Protocol::parse(&brec.protocol) == Some(Protocol::OpenAi) {
            ctx.fid.to_owned()
        } else {
            brec.upstream_id.clone()
        },
        upstream_name: brec.upstream_name.clone(),
        protocol: brec.protocol.clone(),
        filename: if ctx.is_err {
            format!("{}-errors.jsonl", brec.id)
        } else {
            format!("{}-output.jsonl", brec.id)
        },
        purpose: String::from("batch_output"),
        bytes: 0,
        sha256_hex: String::new(),
        created_at: ctx.now,
        expires_at: Some(ctx.now.saturating_add(ctx.ttl)),
        item_count: if ctx.is_err {
            brec.request_counts.failed
        } else {
            brec.request_counts.completed
        },
        primary_model: brec.model.clone(),
        endpoint: Some(brec.endpoint.clone()),
        estimated_input_tokens: 0,
        estimated_output_tokens: 0,
        chunk_count: 0,
        inline_only: false,
        local_delete_only: Protocol::parse(&brec.protocol) != Some(Protocol::OpenAi),
        pii_findings: 0,
        results_path: brec.results_path.clone(),
        is_error_projection: ctx.is_err,
        batch_id: Some(brec.id.clone()),
        work_ref: brec.work_ref.clone(),
        usage_settled: brec.usage_settled,
    }
}

fn register_new_result_files(
    out: &mut Out,
    prev: Option<&StoredBatchRecord>,
    updated: &StoredBatchRecord,
    now: u64,
    ttl: u64,
) -> Result<(), RecordEncodeError> {
    let result_ttl = updated
        .output_expires_after_secs
        .map(|secs| secs.clamp(MIN_EXPIRES_AFTER_SECS, MAX_RECORD_TTL_SECS))
        .unwrap_or(ttl);
    let mut pending: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    if prev.is_none_or(|p| p.batch.output_file_id != updated.batch.output_file_id) {
        if let Some(fid) = updated.batch.output_file_id.as_deref() {
            let frec = make_result_file_record(
                &updated.batch,
                ResultFileCtx {
                    fid,
                    is_err: false,
                    now,
                    ttl: result_ttl,
                },
            );
            let bytes = json::to_vec(&frec).map_err(|_| RecordEncodeError::Internal)?;
            if bytes.len() > INLINE_CHUNK_BYTES {
                return Err(RecordEncodeError::TooLarge);
            }
            pending.push((file_key(fid), bytes));
        }
    }
    if prev.is_none_or(|p| p.batch.error_file_id != updated.batch.error_file_id) {
        if let Some(fid) = updated.batch.error_file_id.as_deref() {
            let frec = make_result_file_record(
                &updated.batch,
                ResultFileCtx {
                    fid,
                    is_err: true,
                    now,
                    ttl: result_ttl,
                },
            );
            let bytes = json::to_vec(&frec).map_err(|_| RecordEncodeError::Internal)?;
            if bytes.len() > INLINE_CHUNK_BYTES {
                return Err(RecordEncodeError::TooLarge);
            }
            pending.push((file_key(fid), bytes));
        }
    }
    for (key, bytes) in pending {
        out.store(plane::LK_CALLER, result_ttl, &key, &bytes)
            .map_err(|_| RecordEncodeError::Internal)?;
    }
    Ok(())
}

fn normalize_upstream_error(protocol: Option<Protocol>, raw_body: &[u8]) -> Vec<u8> {
    if protocol == Some(Protocol::OpenAi) {
        if let Ok(parsed) = json::parse::<ErrorResponse>(raw_body) {
            if !parsed.error.error_type.is_empty() && !parsed.error.message.is_empty() {
                if let Ok(bytes) = json::to_vec(&parsed) {
                    return bytes;
                }
            }
        }
    }
    let sanitized = extract_provider_error_message(raw_body).map(|m| sanitize_provider_error(&m));
    let msg = sanitized
        .as_deref()
        .unwrap_or("upstream provider rejected batch request");
    error_body(
        msg,
        "invalid_request_error",
        None,
        Some("upstream_rejected"),
    )
}

fn extract_provider_error_message(raw_body: &[u8]) -> Option<String> {
    let val: json::Value = json::parse(raw_body).ok()?;
    val.get("error")
        .and_then(|e| e.get("message"))
        .and_then(json::Value::as_str)
        .or_else(|| val.get("message").and_then(json::Value::as_str))
        .or_else(|| val.get("Message").and_then(json::Value::as_str))
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn emit_run_usage(cx: Ctx, out: &mut Out, s: &UsageSettlement<'_>) -> Res {
    let mut digest = Digest::empty();
    cx.services()
        .digest_into(Hash::Sha256, s.evidence_bytes, &mut digest)
        .map_err(|_| Fail::failed(failed::F_INTERNAL))?;

    let mut ru = Staged::new();
    ru.wk_ref(s.work_ref)?;
    ru.ru_evidence(digest.as_slice())?;
    out.run_usage(&ru)?;

    if let Some(u) = s.usage {
        let cached = u.input_tokens_details.cached_tokens;
        let non_cached_input = u
            .input_tokens
            .saturating_sub(cached)
            .saturating_sub(s.cache_write_tokens);
        if non_cached_input > 0 {
            out.ledger("input", non_cached_input.saturating_mul(MICROS))?;
        }
        if cached > 0 {
            out.ledger("cache_read", cached.saturating_mul(MICROS))?;
        }
        if s.cache_write_tokens > 0 {
            out.ledger("cache_write", s.cache_write_tokens.saturating_mul(MICROS))?;
        }
        if u.output_tokens > 0 {
            out.ledger("output", u.output_tokens.saturating_mul(MICROS))?;
        }
    }
    if s.completed_requests > 0 {
        out.ledger(
            "batch_requests",
            s.completed_requests.saturating_mul(MICROS),
        )?;
    }
    Ok(())
}

fn batch_record_from_wire(
    b: &crate::wire::Batch,
    upstream_id: &str,
    upstream_name: &str,
    protocol: &str,
    work_ref: Option<String>,
    results_path: Option<String>,
    usage_settled: bool,
) -> StoredBatchRecord {
    StoredBatchRecord {
        batch: BatchRecord {
            id: b.id.clone(),
            upstream_id: upstream_id.to_owned(),
            upstream_name: upstream_name.to_owned(),
            protocol: protocol.to_owned(),
            work_ref,
            input_file_id: b.input_file_id.clone(),
            output_file_id: b.output_file_id.clone(),
            error_file_id: b.error_file_id.clone(),
            endpoint: b.endpoint.clone(),
            model: b.model.clone(),
            completion_window: b.completion_window.clone(),
            status: b.status,
            created_at: b.created_at,
            in_progress_at: b.in_progress_at,
            expires_at: b.expires_at,
            finalizing_at: b.finalizing_at,
            completed_at: b.completed_at,
            failed_at: b.failed_at,
            expired_at: b.expired_at,
            cancelling_at: b.cancelling_at,
            cancelled_at: b.cancelled_at,
            request_counts: b.request_counts.clone(),
            usage: b.usage.clone(),
            errors: b.errors.clone(),
            usage_settled,
            metadata: b.metadata.clone(),
            results_path,
        },
        output_expires_after_secs: None,
    }
}

fn mint_id(cx: Ctx, prefix: &str) -> String {
    static FALLBACK_SEQ: AtomicU64 = AtomicU64::new(1);
    match cx.services().random::<12>() {
        Ok(bytes) => format!("{prefix}{}", hex_lower(&bytes)),
        Err(_) => {
            let seq = FALLBACK_SEQ.fetch_add(1, Ordering::Relaxed);
            format!("{prefix}{:016x}{:08x}", cx.services().mono_ns(), seq)
        }
    }
}

fn sha256_hex(cx: Ctx, data: &[u8]) -> Result<String, Fail> {
    let mut d = Digest::empty();
    cx.services()
        .digest_into(Hash::Sha256, data, &mut d)
        .map_err(|_| Fail::failed(failed::F_INTERNAL))?;
    Ok(hex_lower(d.as_slice()))
}

fn respond_json<T: serde::Serialize>(out: &mut Out, status: u32, payload: &T) -> Res {
    let bytes = json::to_vec(payload).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
    out.respond(status, 0)?;
    out.pair("content-type", CONTENT_TYPE_JSON)?;
    out.body(&bytes)?;
    out.end()?;
    Ok(())
}

fn respond_openai_error(
    out: &mut Out,
    status: u32,
    message: &str,
    error_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> Res {
    let bytes = error_body(message, error_type, param, code);
    out.respond(status, 0)?;
    out.pair("content-type", CONTENT_TYPE_JSON)?;
    out.body(&bytes)?;
    out.end()?;
    Ok(())
}

fn extract_path_id(path: &str, prefix: &str, suffix: Option<&str>) -> Option<String> {
    let rest = path.strip_prefix(prefix)?;
    let mid = match suffix {
        Some(suf) => rest.strip_suffix(suf)?,
        None => rest,
    };
    is_safe_path_id(mid).then(|| mid.to_owned())
}

fn parse_query_param(query: &str, key: &str) -> Option<String> {
    let q = query.strip_prefix('?').unwrap_or(query);
    for pair in q.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        if k == key && !v.is_empty() {
            return Some(v.to_owned());
        }
    }
    None
}

fn map_refusal_envelope(status: u32, code: u32) -> (&'static str, &'static str) {
    if code == refused::R_BUDGET {
        return ("insufficient_quota", "budget_exceeded");
    }
    if code == refused::R_RATE_LIMITED || status == 429 {
        return ("rate_limit_error", "rate_limit_exceeded");
    }
    if code == refused::R_AUTH_REQUIRED || status == 401 {
        return ("authentication_error", "invalid_api_key");
    }
    if code == refused::R_DENIED || status == 403 {
        return ("permission_error", "insufficient_permissions");
    }
    if code == refused::R_NOT_FOUND || status == 404 {
        return ("invalid_request_error", "not_found");
    }
    if (400..500).contains(&status) {
        return ("invalid_request_error", "invalid_request");
    }
    ("server_error", "gateway_refusal")
}
