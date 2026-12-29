// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Busbar Inc and contributors

//! Standalone 1.6.0-ABI `Plane` implementation for OpenAI Batch API (`/v1/batches`, `/v1/files`)
//! with cross-provider translation (OpenAI, Anthropic Message Batches, Google Gemini Batch API,
//! AWS Bedrock Batch), caller-scoped tenant isolation, PII/guardrails screening, pre-flight
//! batch limits, durable recovery (`WORK_OPEN` + `ROUTE_RECOVERY`), run-once billing (`RUN_USAGE`),
//! and compliance auditing (`AUDIT`).

use std::collections::BTreeMap;

use busbar_plugin_sdk::codec::hex_lower;
use busbar_plugin_sdk::codes::route::{METHOD_DELETE, METHOD_GET, METHOD_POST};
use busbar_plugin_sdk::fail::{fact, failed, refused, Fail};
use busbar_plugin_sdk::host::{Digest, Hash, HostExt};
use busbar_plugin_sdk::json;
use busbar_plugin_sdk::plane;
use busbar_plugin_sdk::typed::plane::{
    Answer as Rec, Answers, Body, Items, Out, Piece, Plane, Req, Res, Sink, Staged, Target, MICROS,
};
use busbar_plugin_sdk::typed::{Ctx, Describe, Endpoints, Plugin};

use crate::settings::{self, PiiMode, ProviderOptions, Settings, DEFAULT_COMPLETION_WINDOW_SECS};
use crate::state::{
    batch_key, chunk_key, chunk_prefix, file_key, BatchRecord, FileRecord, BATCH_KEY_PREFIX,
    FILE_KEY_PREFIX, INLINE_CHUNK_BYTES,
};
use crate::translate::{
    join_path, translate_anthropic_results_jsonl, translate_batch_response, translate_cancel_batch,
    translate_create_batch, translate_get_batch, BatchResponseCtx, CreateBatchInput, PROTOCOLS,
};
use crate::wire::{
    analyze_batch_jsonl, apply_conversation_rewrite, build_conversation_projection,
    encode_multipart_upload, error_body, parse_file_upload, BatchInputLine, BatchRequestCounts,
    BatchUsage, CreateBatchRequest, DeleteFileResponse, ListBatchesResponse, ListFilesResponse,
    OpenAIFile, UploadedFile,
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
const HEAD_READ: &[&str] = &[
    "content-type",
    "user-agent",
    "openai-*",
    "anthropic-*",
    "x-stainless-*",
    "x-goog-*",
    "x-busbar-*",
];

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
    upload_primary_model: Option<String>,
    upload_endpoint: Option<String>,
    upload_est_in: u64,
    upload_est_out: u64,
    upload_pii_findings: u32,
    upload_sha256_hex: String,
    create_req: Option<CreateBatchRequest>,
    file_rec: Option<FileRecord>,
    batch_rec: Option<BatchRecord>,
    staged_chunks: BTreeMap<Vec<u8>, Vec<u8>>,
    work_ref: Option<String>,
    pending_busbar_id: String,
    target_upstream: String,
    target_protocol: String,
    target_member: String,
    upstream_status: u32,
    upstream_body: Vec<u8>,
    client_responded: bool,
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
            d.provider_protocol(word);
            let (style, cfg) = default_protocol_auth(word);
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

fn default_protocol_auth(word: &str) -> (&'static str, &'static str) {
    match word {
        "openai" => (
            "bearer",
            r#"{"own":{},"passthrough":{},"families":[],"protocol":"openai"}"#,
        ),
        "anthropic" => (
            "api-key",
            r#"{"header":"x-api-key","own":{},"passthrough":{},"families":[],"protocol":"anthropic"}"#,
        ),
        "gemini" => (
            "api-key",
            r#"{"header":"x-goog-api-key","own":{},"passthrough":{},"families":[],"protocol":"gemini"}"#,
        ),
        "bedrock" => (
            "sigv4",
            r#"{"service":"bedrock","region_after":["bedrock","bedrock-runtime"],"region_default":"us-east-1"}"#,
        ),
        _ => (
            "bearer",
            r#"{"own":{},"passthrough":{},"families":[],"protocol":"openai"}"#,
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
            ROUTE_FILES_UPLOAD => self.handle_files_upload(cx, req, body.get(), &mut s, out)?,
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
                    s.client_responded = true;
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
                    s.client_responded = true;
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
                    s.client_responded = true;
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
                    s.client_responded = true;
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
                    s.client_responded = true;
                    return Ok(s);
                };
                s.resource_id = bid;
                s.phase = Phase::CancelBatchLookup;
                out.lookup(plane::LK_CALLER, 1, &batch_key(&s.resource_id))?;
            }
            ROUTE_RECOVERY => {
                out.fact_text(FACT_OP, "batches.recover")?;
                let bid = parse_query_param(req.query(), "batch_id")
                    .or_else(|| (!req.work().is_empty()).then(|| req.work().to_owned()));
                let Some(bid) = bid else {
                    out.finish()?;
                    s.client_responded = true;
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
        let proto = target.protocol();
        if !PROTOCOLS.contains(&proto) {
            out.attempt(
                plane::ATT_DECLINE,
                plane::FC_RETRY_ELSEWHERE,
                0,
                "upstream protocol is not served by busbar-plane-batch",
            )?;
            return Ok(());
        }

        target.upstream().clone_into(&mut s.target_upstream);
        proto.clone_into(&mut s.target_protocol);
        target.member().clone_into(&mut s.target_member);
        s.upstream_status = 0;
        s.upstream_body.clear();

        let opts = ProviderOptions::parse(target.provider())?;

        match s.phase {
            Phase::UploadForward => {
                let Some(upload) = s.upload.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                if proto == "openai" {
                    let (ct, encoded) = encode_multipart_upload(upload);
                    out.method("POST")?;
                    out.path(&join_path(target.base_path(), "/v1/files"))?;
                    out.pair("content-type", ct.as_bytes())?;
                    out.up_body(&encoded)?;
                    out.up_end()?;
                } else {
                    // Anthropic, Gemini inline, and Bedrock do not accept OpenAI multipart `/v1/files`.
                    // Stage the file locally in caller-scoped chunks for cross-provider translation on
                    // `POST /v1/batches`, and decline the upstream dial cleanly? Wait: core expects
                    // either upstream records or DECLINE; here we stage directly if requested via
                    // local staging or encode Gemini file upload for Gemini.
                    if proto == "gemini" {
                        let ver = opts.gemini_api_version();
                        out.method("POST")?;
                        out.path(&join_path(
                            target.base_path(),
                            &format!("/upload/{ver}/files"),
                        ))?;
                        out.pair("content-type", b"application/jsonl")?;
                        out.pair("x-goog-upload-protocol", b"raw")?;
                        out.up_body(&upload.content)?;
                        out.up_end()?;
                    } else {
                        // Anthropic / Bedrock: stage inline chunks in caller-scoped records when
                        // `POST /v1/files` targets an inline-batch provider.
                        let fid = mint_id(cx, "file-");
                        let now = cx.services().now_s();
                        let expires_at = upload
                            .expires_after_seconds
                            .map(|secs| now.saturating_add(secs))
                            .or_else(|| {
                                Some(now.saturating_add(self.settings.limits.default_file_ttl_secs))
                            });
                        let chunks: Vec<&[u8]> =
                            upload.content.chunks(INLINE_CHUNK_BYTES).collect();
                        if chunks.len() > self.settings.limits.max_inline_stage_chunks {
                            respond_openai_error(
                                out,
                                413,
                                "batch input file exceeds max_inline_stage_chunks for cross-provider inline staging",
                                "invalid_request_error",
                                Some("file"),
                                Some("file_too_large_for_inline_staging"),
                            )?;
                            s.client_responded = true;
                            s.phase = Phase::Done;
                            return Ok(());
                        }
                        let ttl = self.settings.limits.default_file_ttl_secs;
                        for (idx, chunk) in chunks.iter().enumerate() {
                            out.store(plane::LK_CALLER, ttl, &chunk_key(&fid, idx as u32), chunk)?;
                        }
                        let rec = FileRecord {
                            id: fid.clone(),
                            upstream_id: fid.clone(),
                            upstream_name: s.target_upstream.clone(),
                            protocol: proto.to_owned(),
                            filename: upload.filename.clone(),
                            purpose: upload.purpose.clone(),
                            bytes: upload.content.len() as u64,
                            sha256_hex: s.upload_sha256_hex.clone(),
                            created_at: now,
                            expires_at,
                            item_count: s.items.len() as u64,
                            primary_model: s.upload_primary_model.clone(),
                            endpoint: s.upload_endpoint.clone(),
                            estimated_input_tokens: s.upload_est_in,
                            estimated_output_tokens: s.upload_est_out,
                            chunk_count: chunks.len() as u32,
                            inline_only: true,
                            pii_findings: s.upload_pii_findings,
                            results_path: None,
                            is_error_projection: false,
                        };
                        let rec_json =
                            json::to_vec(&rec).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                        out.store(plane::LK_CALLER, ttl, &file_key(&fid), &rec_json)?;
                        out.audit(plane::AUDIT_APPLIED, "file.upload.staged", &fid)?;
                        respond_json(out, 200, &rec.to_wire())?;
                        s.client_responded = true;
                        s.phase = Phase::Done;
                    }
                }
            }
            Phase::DeleteFileUpstream => {
                let Some(rec) = s.file_rec.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                out.method("DELETE")?;
                let path = match proto {
                    "gemini" => format!("/{}/{}", opts.gemini_api_version(), rec.upstream_id),
                    _ => format!("/v1/files/{}", rec.upstream_id),
                };
                out.path(&join_path(target.base_path(), &path))?;
                out.up_end()?;
            }
            Phase::FileContentUpstream => {
                let Some(rec) = s.file_rec.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                out.method("GET")?;
                let path = match proto {
                    "anthropic" => rec.results_path.clone().unwrap_or_else(|| {
                        format!("/v1/messages/batches/{}/results", rec.upstream_id)
                    }),
                    "gemini" => format!(
                        "/{}/{}:download",
                        opts.gemini_api_version(),
                        rec.upstream_id
                    ),
                    _ => format!("/v1/files/{}/content", rec.upstream_id),
                };
                out.path(&join_path(target.base_path(), &path))?;
                if proto == "anthropic" {
                    out.pair("anthropic-version", opts.anthropic_version().as_bytes())?;
                }
                out.up_end()?;
            }
            Phase::CreateBatchUpstream => {
                let Some(creq) = s.create_req.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let Some(frec) = s.file_rec.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let model = frec.primary_model.as_deref().unwrap_or(target.member());
                let tr = translate_create_batch(&CreateBatchInput {
                    protocol: proto,
                    model,
                    endpoint: &creq.endpoint,
                    input_file_id: &creq.input_file_id,
                    upstream_file_id: &frec.upstream_id,
                    completion_window: &creq.completion_window,
                    metadata: creq.metadata.as_ref(),
                    items: &s.items,
                    opts: &opts,
                    now_s: cx.services().now_s(),
                })
                .map_err(|msg| Fail::refused_because(refused::R_INVALID, msg))?;
                if proto != "openai" {
                    out.fact_text(plane::F_TRANSLATION_FROM, "openai")?;
                    out.fact_text(plane::F_TRANSLATION_TO, proto)?;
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
                let tr = translate_get_batch(proto, &brec.upstream_id, &opts)
                    .map_err(|msg| Fail::refused_because(refused::R_INVALID, msg))?;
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
                let tr = translate_cancel_batch(proto, &brec.upstream_id, &opts)
                    .map_err(|msg| Fail::refused_because(refused::R_INVALID, msg))?;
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
            _ => {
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

    fn rewrite(&self, cx: Ctx, s: &mut Session, conversation: &[u8], out: &mut Out) -> Res {
        if s.items.is_empty() {
            return Ok(());
        }
        let rewritten = apply_conversation_rewrite(&mut s.items, conversation)
            .map_err(|_| Fail::refused_because(refused::R_INVALID, "invalid batch rewrite"))?;
        if let Some(upload) = s.upload.as_mut() {
            upload.content = rewritten;
            s.upload_sha256_hex = sha256_hex(cx, &upload.content);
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
        if s.route == ROUTE_BATCHES_CREATE && !s.is_recovery && s.client_responded {
            out.ledger("per_request", MICROS)?;
        }
        Ok(())
    }
}

impl BatchPlane {
    fn handle_files_upload(
        &self,
        cx: Ctx,
        req: &Req,
        raw_body: &[u8],
        s: &mut Session,
        out: &mut Out,
    ) -> Res {
        out.fact_text(FACT_OP, "files.upload")?;
        if raw_body.len() > self.settings.limits.max_file_bytes {
            respond_openai_error(
                out,
                413,
                "uploaded file exceeds configured max_file_bytes",
                "invalid_request_error",
                Some("file"),
                Some("file_too_large"),
            )?;
            s.client_responded = true;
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
                s.client_responded = true;
                return Ok(());
            }
        };

        let mut primary_model = None::<String>;
        let mut endpoint = None::<String>;
        let mut est_in = 0u64;
        let mut est_out = 0u64;
        let mut pii_findings = 0u32;

        if upload.purpose == "batch" {
            let analysis = match analyze_batch_jsonl(&upload.content, &self.settings.limits) {
                Ok(a) => a,
                Err(why) => {
                    let is_pii = why.starts_with("PII screening blocked");
                    if is_pii {
                        out.audit(plane::AUDIT_REJECTED, "batch.pii.blocked", &upload.filename)?;
                    }
                    respond_openai_error(
                        out,
                        400,
                        &why,
                        "invalid_request_error",
                        Some("file"),
                        Some(if is_pii {
                            "pii_policy_violation"
                        } else {
                            "invalid_jsonl"
                        }),
                    )?;
                    s.client_responded = true;
                    return Ok(());
                }
            };
            upload.content = analysis.screened_bytes;
            primary_model = analysis.primary_model;
            endpoint = analysis.endpoint;
            est_in = analysis.estimated_input_tokens;
            est_out = analysis.estimated_output_tokens;
            pii_findings = analysis.pii_findings;
            s.items = analysis.items;

            if pii_findings > 0 {
                let action = match self.settings.limits.pii_screening_mode {
                    PiiMode::Redact => "batch.pii.redacted",
                    _ => "batch.pii.audited",
                };
                out.audit(plane::AUDIT_APPLIED, action, &upload.filename)?;
            }
        }

        s.upload_sha256_hex = sha256_hex(cx, &upload.content);
        s.upload_primary_model.clone_from(&primary_model);
        s.upload_endpoint.clone_from(&endpoint);
        s.upload_est_in = est_in;
        s.upload_est_out = est_out;
        s.upload_pii_findings = pii_findings;

        if req.flags() & plane::RQ_PROJECT != 0 {
            let (conv, complete) = build_conversation_projection(&s.items);
            out.conversation(&conv)?;
            out.fact(fact::PJ_TOTAL_CHARS, upload.content.len() as u64)?;
            out.fact(fact::PJ_TEXT_COMPLETE, u64::from(complete))?;
            if let Some(m) = primary_model.as_deref() {
                out.fact_text(fact::PJ_MEMBER, m)?;
                out.project_field("batch_model", m.as_bytes())?;
            }
            out.project_field("batch_item_count", s.items.len().to_string().as_bytes())?;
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
        let creq: CreateBatchRequest = match json::parse(raw_body) {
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
                s.client_responded = true;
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
            s.client_responded = true;
            return Ok(());
        }
        if creq.completion_window != "24h" {
            respond_openai_error(
                out,
                400,
                "only completion_window `24h` is supported",
                "invalid_request_error",
                Some("completion_window"),
                Some("invalid_value"),
            )?;
            s.client_responded = true;
            return Ok(());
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
            s.client_responded = true;
            return Ok(());
        }
        if creq.metadata.as_ref().is_some_and(|meta| meta.len() > 16) {
            respond_openai_error(
                out,
                400,
                "metadata may contain at most 16 key-value pairs",
                "invalid_request_error",
                Some("metadata"),
                Some("invalid_metadata"),
            )?;
            s.client_responded = true;
            return Ok(());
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
            let mut status = 502u32;
            let mut msg = String::from("no upstream batch provider could serve the request");
            for rec in Answers::new(p.bytes) {
                if let Ok(Rec::Refusal {
                    status: st, text, ..
                }) = rec
                {
                    status = st;
                    if let Some(t) = std::str::from_utf8(text).ok().filter(|t| !t.is_empty()) {
                        t.clone_into(&mut msg);
                    }
                }
            }
            respond_openai_error(
                out,
                status,
                &msg,
                "server_error",
                None,
                Some("upstream_exhausted"),
            )?;
            s.client_responded = true;
            s.phase = Phase::Done;
            return Ok(());
        }

        if p.flags & plane::P_WORK != 0 {
            for rec in Answers::new(p.bytes) {
                if let Ok(Rec::WorkAns {
                    status: 0, nested, ..
                }) = rec
                {
                    for sub in nested {
                        if let Ok(Rec::WkRef(wref)) = sub {
                            s.work_ref = Some(wref.to_owned());
                        }
                    }
                }
            }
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

        match s.phase {
            Phase::ListFiles => {
                let purpose_filter = parse_query_param(&s.query, "purpose");
                let after = parse_query_param(&s.query, "after");
                let limit = parse_query_param(&s.query, "limit")
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(100)
                    .clamp(1, 10_000);

                let mut files: Vec<OpenAIFile> = Vec::new();
                for (_, val) in hits {
                    if let Ok(rec) = json::parse::<FileRecord>(val) {
                        if purpose_filter.as_deref().is_none_or(|pf| pf == rec.purpose) {
                            files.push(rec.to_wire());
                        }
                    }
                }
                files.sort_by(|a, b| {
                    b.created_at
                        .cmp(&a.created_at)
                        .then_with(|| a.id.cmp(&b.id))
                });
                let start = after
                    .as_deref()
                    .and_then(|aid| files.iter().position(|f| f.id == aid).map(|i| i + 1))
                    .unwrap_or(0);
                let slice = files.get(start..).unwrap_or(&[]);
                let has_more = slice.len() > limit;
                let page: Vec<OpenAIFile> = slice.iter().take(limit).cloned().collect();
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
                s.client_responded = true;
                s.phase = Phase::Done;
            }
            Phase::GetFile => {
                let Some((_, val)) = hits.first() else {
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
                    s.client_responded = true;
                    s.phase = Phase::Done;
                    return Ok(());
                };
                let rec: FileRecord =
                    json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                out.audit(plane::AUDIT_APPLIED, "file.retrieve", &rec.id)?;
                respond_json(out, 200, &rec.to_wire())?;
                s.client_responded = true;
                s.phase = Phase::Done;
            }
            Phase::DeleteFileLookup => {
                let Some((_, val)) = hits.first() else {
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
                    s.client_responded = true;
                    s.phase = Phase::Done;
                    return Ok(());
                };
                let rec: FileRecord =
                    json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                if rec.inline_only {
                    for idx in 0..rec.chunk_count {
                        out.delete(plane::LK_CALLER, &chunk_key(&rec.id, idx))?;
                    }
                    out.delete(plane::LK_CALLER, &file_key(&rec.id))?;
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
                    s.client_responded = true;
                    s.phase = Phase::Done;
                } else {
                    let up = rec.upstream_name.clone();
                    s.file_rec = Some(rec);
                    s.phase = Phase::DeleteFileUpstream;
                    out.forward(0)?;
                    out.fact_text(plane::W_UPSTREAM, &up)?;
                }
            }
            Phase::FileContentLookup => {
                let Some((_, val)) = hits.first() else {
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
                    s.client_responded = true;
                    s.phase = Phase::Done;
                    return Ok(());
                };
                let rec: FileRecord =
                    json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                let up = rec.upstream_name.clone();
                s.file_rec = Some(rec);
                s.phase = Phase::FileContentUpstream;
                out.forward(0)?;
                out.fact_text(plane::W_UPSTREAM, &up)?;
            }
            Phase::CreateBatchLookupFile => {
                let Some((_, val)) = hits.first() else {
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
                    s.client_responded = true;
                    s.phase = Phase::Done;
                    return Ok(());
                };
                let frec: FileRecord =
                    json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                if frec.purpose != "batch" {
                    respond_openai_error(
                        out,
                        400,
                        "input_file_id must have purpose `batch`",
                        "invalid_request_error",
                        Some("input_file_id"),
                        Some("invalid_file_purpose"),
                    )?;
                    s.client_responded = true;
                    s.phase = Phase::Done;
                    return Ok(());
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
                        s.client_responded = true;
                        s.phase = Phase::Done;
                        return Ok(());
                    }
                }
                let chunks = frec.chunk_count;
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
            }
            Phase::CreateBatchLookupChunks => {
                for (k, v) in hits {
                    s.staged_chunks.insert(k.to_vec(), v.to_vec());
                }
                let mut assembled = Vec::new();
                for chunk in s.staged_chunks.values() {
                    assembled.extend_from_slice(chunk);
                }
                match analyze_batch_jsonl(&assembled, &self.settings.limits) {
                    Ok(a) => s.items = a.items,
                    Err(why) => {
                        respond_openai_error(
                            out,
                            400,
                            &why,
                            "invalid_request_error",
                            Some("input_file_id"),
                            Some("invalid_jsonl"),
                        )?;
                        s.client_responded = true;
                        s.phase = Phase::Done;
                        return Ok(());
                    }
                }
                self.dispatch_create_batch(s, out)?;
            }
            Phase::ListBatches => {
                let after = parse_query_param(&s.query, "after");
                let limit = parse_query_param(&s.query, "limit")
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(20)
                    .clamp(1, 100);

                let mut batches = Vec::new();
                for (_, val) in hits {
                    if let Ok(rec) = json::parse::<BatchRecord>(val) {
                        batches.push(rec.to_wire());
                    }
                }
                batches.sort_by(|a, b| {
                    b.created_at
                        .cmp(&a.created_at)
                        .then_with(|| a.id.cmp(&b.id))
                });
                let start = after
                    .as_deref()
                    .and_then(|aid| batches.iter().position(|b| b.id == aid).map(|i| i + 1))
                    .unwrap_or(0);
                let slice = batches.get(start..).unwrap_or(&[]);
                let has_more = slice.len() > limit;
                let page: Vec<_> = slice.iter().take(limit).cloned().collect();
                let resp = ListBatchesResponse {
                    object: String::from("list"),
                    first_id: page.first().map(|b| b.id.clone()),
                    last_id: page.last().map(|b| b.id.clone()),
                    data: page,
                    has_more,
                };
                out.audit(plane::AUDIT_APPLIED, "batch.list", "caller_scope")?;
                respond_json(out, 200, &resp)?;
                s.client_responded = true;
                s.phase = Phase::Done;
            }
            Phase::GetBatchLookup => {
                let Some((_, val)) = hits.first() else {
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
                    s.client_responded = true;
                    s.phase = Phase::Done;
                    return Ok(());
                };
                let brec: BatchRecord =
                    json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                let up = brec.upstream_name.clone();
                s.batch_rec = Some(brec);
                s.phase = Phase::GetBatchUpstream;
                out.forward(0)?;
                out.fact_text(plane::W_UPSTREAM, &up)?;
            }
            Phase::CancelBatchLookup => {
                let Some((_, val)) = hits.first() else {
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
                    s.client_responded = true;
                    s.phase = Phase::Done;
                    return Ok(());
                };
                let brec: BatchRecord =
                    json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                if brec.status.is_terminal() {
                    respond_openai_error(
                        out,
                        409,
                        "Cannot cancel a batch that has already reached a terminal state",
                        "invalid_request_error",
                        Some("batch_id"),
                        Some("batch_already_terminal"),
                    )?;
                    s.client_responded = true;
                    s.phase = Phase::Done;
                    return Ok(());
                }
                let up = brec.upstream_name.clone();
                s.batch_rec = Some(brec);
                s.phase = Phase::CancelBatchUpstream;
                out.forward(0)?;
                out.fact_text(plane::W_UPSTREAM, &up)?;
            }
            Phase::RecoverLookup => {
                let Some((_, val)) = hits.first() else {
                    out.finish()?;
                    s.client_responded = true;
                    s.phase = Phase::Done;
                    return Ok(());
                };
                let brec: BatchRecord =
                    json::parse(val).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                if brec.usage_settled {
                    out.finish()?;
                    s.client_responded = true;
                    s.phase = Phase::Done;
                    return Ok(());
                }
                let up = brec.upstream_name.clone();
                s.batch_rec = Some(brec);
                s.phase = Phase::RecoverUpstream;
                out.forward(0)?;
                out.fact_text(plane::W_UPSTREAM, &up)?;
            }
            _ => {
                let _ = cx;
            }
        }

        Ok(())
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
        if p.flags & plane::P_HEAD != 0 {
            for rec in Answers::new(p.bytes) {
                if let Ok(Rec::HeadStatus(st)) = rec {
                    s.upstream_status = st;
                }
            }
        }
        if p.flags & plane::P_BODY != 0 {
            s.upstream_body.extend_from_slice(p.bytes);
        }
        if p.flags & plane::P_END == 0 {
            return Ok(());
        }

        let status = s.upstream_status;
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
            if s.is_recovery {
                out.finish()?;
            } else {
                out.respond(status, 0)?;
                out.pair("content-type", CONTENT_TYPE_JSON)?;
                if json::is_document(&s.upstream_body) {
                    out.body(&s.upstream_body)?;
                } else {
                    let fallback = error_body(
                        "upstream provider rejected batch request",
                        "invalid_request_error",
                        None,
                        Some("upstream_rejected"),
                    );
                    out.body(&fallback)?;
                }
                out.end()?;
            }
            s.client_responded = true;
            s.phase = Phase::Done;
            return Ok(());
        }

        let ttl = self.settings.limits.default_file_ttl_secs;
        let now = cx.services().now_s();

        match s.phase {
            Phase::UploadForward => {
                let Some(upload) = s.upload.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let (file_id, upstream_id, wire_file) = if s.target_protocol == "openai" {
                    let parsed: OpenAIFile = json::parse(&s.upstream_body)
                        .map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                    (parsed.id.clone(), parsed.id.clone(), parsed)
                } else {
                    // Gemini Files API returns `{"file":{"name":"files/abc", ...}}`.
                    let val: json::Value = json::parse(&s.upstream_body)
                        .map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                    let up_id = val
                        .get("file")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("files/unknown")
                        .to_owned();
                    let fid = mint_id(cx, "file-");
                    let wf = OpenAIFile {
                        id: fid.clone(),
                        object: String::from("file"),
                        bytes: Some(upload.content.len() as u64),
                        created_at: now,
                        expires_at: Some(now.saturating_add(ttl)),
                        filename: upload.filename.clone(),
                        purpose: upload.purpose.clone(),
                        status: String::from("processed"),
                        status_details: None,
                    };
                    (fid, up_id, wf)
                };

                let rec = FileRecord {
                    id: file_id.clone(),
                    upstream_id,
                    upstream_name: s.target_upstream.clone(),
                    protocol: s.target_protocol.clone(),
                    filename: wire_file.filename.clone(),
                    purpose: wire_file.purpose.clone(),
                    bytes: wire_file.bytes.unwrap_or(upload.content.len() as u64),
                    sha256_hex: s.upload_sha256_hex.clone(),
                    created_at: wire_file.created_at,
                    expires_at: wire_file.expires_at,
                    item_count: s.items.len() as u64,
                    primary_model: s.upload_primary_model.clone(),
                    endpoint: s.upload_endpoint.clone(),
                    estimated_input_tokens: s.upload_est_in,
                    estimated_output_tokens: s.upload_est_out,
                    chunk_count: 0,
                    inline_only: false,
                    pii_findings: s.upload_pii_findings,
                    results_path: None,
                    is_error_projection: false,
                };
                let rec_json = json::to_vec(&rec).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                out.store(plane::LK_CALLER, ttl, &file_key(&file_id), &rec_json)?;
                out.fact_text(FACT_PROVIDER, &s.target_protocol)?;
                out.audit(plane::AUDIT_APPLIED, "file.upload", &file_id)?;
                respond_json(out, 200, &wire_file)?;
                s.client_responded = true;
                s.phase = Phase::Done;
            }
            Phase::DeleteFileUpstream => {
                let fid = s.resource_id.clone();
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
                s.client_responded = true;
                s.phase = Phase::Done;
            }
            Phase::FileContentUpstream => {
                let Some(frec) = s.file_rec.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let body_bytes = if frec.protocol == "anthropic" {
                    let model = frec.primary_model.as_deref().unwrap_or("claude");
                    let (ok_jsonl, err_jsonl, _usage) =
                        translate_anthropic_results_jsonl(&s.upstream_body, model)
                            .map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                    if frec.is_error_projection {
                        err_jsonl
                    } else {
                        ok_jsonl
                    }
                } else {
                    s.upstream_body.clone()
                };

                out.audit(plane::AUDIT_APPLIED, "file.content", &frec.id)?;
                out.respond(200, 0)?;
                out.pair("content-type", CONTENT_TYPE_NDJSON)?;
                if s.want_output_gate {
                    let cap = body_bytes.len().min(crate::wire::MAX_PROJECTION_BYTES);
                    out.output(&body_bytes[..cap])?;
                }
                out.body(&body_bytes)?;
                out.end()?;
                s.client_responded = true;
                s.phase = Phase::Done;
            }
            Phase::CreateBatchUpstream => {
                let Some(creq) = s.create_req.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let Some(frec) = s.file_rec.as_ref() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let tr = translate_batch_response(
                    &s.target_protocol,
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
                )
                .map_err(|_| Fail::failed(failed::F_INTERNAL))?;

                let batch_id = tr.batch.id.clone();
                let mut brec = batch_record_from_wire(
                    &tr.batch,
                    &tr.upstream_id,
                    &s.target_upstream,
                    &s.target_protocol,
                    s.work_ref.clone(),
                    tr.results_path.clone(),
                    false,
                );
                if brec.request_counts.total == 0 && frec.item_count > 0 {
                    brec.request_counts = BatchRequestCounts {
                        total: frec.item_count,
                        completed: 0,
                        failed: 0,
                    };
                }
                let rec_json = json::to_vec(&brec).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                out.store(plane::LK_CALLER, 0, &batch_key(&batch_id), &rec_json)?;
                out.fact_text(FACT_PROVIDER, &s.target_protocol)?;
                out.audit(plane::AUDIT_APPLIED, "batch.create", &batch_id)?;
                respond_json(out, 200, &brec.to_wire())?;
                s.client_responded = true;
                s.phase = Phase::Done;
            }
            Phase::GetBatchUpstream | Phase::CancelBatchUpstream | Phase::RecoverUpstream => {
                let Some(prev) = s.batch_rec.clone() else {
                    return Err(Fail::failed(failed::F_INTERNAL));
                };
                let tr = translate_batch_response(
                    &prev.protocol,
                    &BatchResponseCtx {
                        busbar_batch_id: &prev.id,
                        input_file_id: &prev.input_file_id,
                        endpoint: &prev.endpoint,
                        model: prev.model.as_deref(),
                        completion_window: &prev.completion_window,
                        metadata: prev.metadata.as_ref(),
                        now_s: now,
                    },
                    &s.upstream_body,
                )
                .map_err(|_| Fail::failed(failed::F_INTERNAL))?;

                let mut updated = batch_record_from_wire(
                    &tr.batch,
                    &tr.upstream_id,
                    &prev.upstream_name,
                    &prev.protocol,
                    prev.work_ref.clone().or_else(|| s.work_ref.clone()),
                    tr.results_path.or(prev.results_path),
                    prev.usage_settled,
                );

                // Register ownership of output/error files in caller scope so the tenant can
                // download them via `GET /v1/files/{id}/content` without cross-tenant leakage.
                for (maybe_fid, is_err) in [
                    (updated.output_file_id.as_deref(), false),
                    (updated.error_file_id.as_deref(), true),
                ] {
                    if let Some(fid) = maybe_fid {
                        let out_frec = FileRecord {
                            id: fid.to_owned(),
                            upstream_id: if updated.protocol == "openai" {
                                fid.to_owned()
                            } else {
                                updated.upstream_id.clone()
                            },
                            upstream_name: updated.upstream_name.clone(),
                            protocol: updated.protocol.clone(),
                            filename: if is_err {
                                format!("{}-errors.jsonl", updated.id)
                            } else {
                                format!("{}-output.jsonl", updated.id)
                            },
                            purpose: String::from("batch_output"),
                            bytes: 0,
                            sha256_hex: String::new(),
                            created_at: now,
                            expires_at: Some(now.saturating_add(ttl)),
                            item_count: if is_err {
                                updated.request_counts.failed
                            } else {
                                updated.request_counts.completed
                            },
                            primary_model: updated.model.clone(),
                            endpoint: Some(updated.endpoint.clone()),
                            estimated_input_tokens: 0,
                            estimated_output_tokens: 0,
                            chunk_count: 0,
                            inline_only: false,
                            pii_findings: 0,
                            results_path: updated.results_path.clone(),
                            is_error_projection: is_err,
                        };
                        if let Ok(bytes) = json::to_vec(&out_frec) {
                            out.store(plane::LK_CALLER, ttl, &file_key(fid), &bytes)?;
                        }
                    }
                }

                // Settle durable work usage ONCE when entering a terminal state.
                if updated.status.is_terminal() && !updated.usage_settled {
                    if let Some(wref) = updated.work_ref.as_deref() {
                        emit_run_usage(
                            cx,
                            out,
                            wref,
                            &s.upstream_body,
                            updated.usage.as_ref(),
                            updated.request_counts.completed,
                        )?;
                        updated.usage_settled = true;
                    }
                }

                let store_flags = if updated.status.is_terminal() {
                    plane::LK_CALLER | plane::LK_RETAIN
                } else {
                    plane::LK_CALLER
                };
                let store_ttl = if updated.status.is_terminal() { ttl } else { 0 };
                let rec_json =
                    json::to_vec(&updated).map_err(|_| Fail::failed(failed::F_INTERNAL))?;
                out.store(store_flags, store_ttl, &batch_key(&updated.id), &rec_json)?;

                let action = match s.phase {
                    Phase::CancelBatchUpstream => "batch.cancel",
                    Phase::RecoverUpstream => "batch.recover",
                    _ => "batch.retrieve",
                };
                out.audit(plane::AUDIT_APPLIED, action, &updated.id)?;

                if s.is_recovery {
                    out.finish()?;
                } else {
                    respond_json(out, 200, &updated.to_wire())?;
                }
                s.client_responded = true;
                s.phase = Phase::Done;
            }
            _ => {}
        }

        Ok(())
    }
}

fn emit_run_usage(
    cx: Ctx,
    out: &mut Out,
    work_ref: &str,
    evidence_bytes: &[u8],
    usage: Option<&BatchUsage>,
    completed_requests: u64,
) -> Res {
    let mut digest = Digest::empty();
    cx.services()
        .digest_into(Hash::Sha256, evidence_bytes, &mut digest)
        .map_err(|_| Fail::failed(failed::F_INTERNAL))?;

    let mut ru = Staged::new();
    ru.wk_ref(work_ref)?;
    ru.ru_evidence(digest.as_slice())?;
    out.run_usage(&ru)?;

    if let Some(u) = usage {
        let cached = u.input_tokens_details.cached_tokens;
        let non_cached_input = u.input_tokens.saturating_sub(cached);
        if non_cached_input > 0 {
            out.ledger("input", non_cached_input.saturating_mul(MICROS))?;
        }
        if cached > 0 {
            out.ledger("cache_read", cached.saturating_mul(MICROS))?;
        }
        if u.output_tokens > 0 {
            out.ledger("output", u.output_tokens.saturating_mul(MICROS))?;
        }
    }
    if completed_requests > 0 {
        out.ledger("batch_requests", completed_requests.saturating_mul(MICROS))?;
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
) -> BatchRecord {
    BatchRecord {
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
    }
}

fn mint_id(cx: Ctx, prefix: &str) -> String {
    match cx.services().random::<12>() {
        Ok(bytes) => format!("{prefix}{}", hex_lower(&bytes)),
        Err(_) => format!("{prefix}{:016x}", cx.services().mono_ns()),
    }
}

fn sha256_hex(cx: Ctx, data: &[u8]) -> String {
    let mut d = Digest::empty();
    if cx
        .services()
        .digest_into(Hash::Sha256, data, &mut d)
        .is_ok()
    {
        hex_lower(d.as_slice())
    } else {
        String::new()
    }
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
    if mid.is_empty() || mid.contains('/') || mid.contains("..") || mid.len() > 256 {
        return None;
    }
    Some(mid.to_owned())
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
    if code == refused::R_RATE_LIMITED {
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
    if status == 400 || status == 422 {
        return ("invalid_request_error", "invalid_request");
    }
    ("server_error", "gateway_refusal")
}
