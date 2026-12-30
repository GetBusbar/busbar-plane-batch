// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Busbar Inc and contributors

//! End-to-end 1.6.0-ABI integration tests for `busbar-plane-batch`, exercising the real
//! `busbar-plugin-sdk` (`host_side`) runtime boundary directly against `&PLUGIN`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use busbar_plane_batch::plane::{
    BILLABLE_CLASSES, ROUTE_BATCHES_CANCEL, ROUTE_BATCHES_CREATE, ROUTE_BATCHES_GET,
    ROUTE_BATCHES_LIST, ROUTE_FILES_CONTENT, ROUTE_FILES_DELETE, ROUTE_FILES_GET, ROUTE_FILES_LIST,
    ROUTE_FILES_UPLOAD, ROUTE_RECOVERY,
};
use busbar_plane_batch::settings::{
    parse as parse_settings, Limits, PiiMode, ProviderOptions, PROVIDER_SCHEMA,
};
use busbar_plane_batch::state::{batch_key, file_key, BatchRecord, FileRecord};
use busbar_plane_batch::translate::{
    join_path, translate_anthropic_results_jsonl, translate_batch_response, translate_create_batch,
    translate_gemini_results_jsonl, translate_get_batch, BatchResponseCtx, CreateBatchInput,
    TranslateError,
};
use busbar_plane_batch::wire::{
    analyze_batch_jsonl, analyze_batch_jsonl_opts, apply_conversation_rewrite,
    build_conversation_projection, encode_multipart_upload, parse_file_upload,
    parse_rfc3339_to_unix, Batch, BatchInputLine, BatchRequestCounts, BatchStatus,
    DeleteFileResponse, ErrorResponse, ListBatchesResponse, ListFilesResponse, OpenAIFile,
    MAX_PROJECTION_BYTES,
};
use busbar_plane_batch::PLUGIN;
use busbar_plugin_sdk::codes::route::METHOD_GET;
use busbar_plugin_sdk::fail::{fact, refused};
use busbar_plugin_sdk::ffi::host::OpenAnswer;
use busbar_plugin_sdk::ffi::image::Admitted;
use busbar_plugin_sdk::ffi::{Host, Status};
use busbar_plugin_sdk::host::{alg, crypto_status};
use busbar_plugin_sdk::host_side::answer::{decode_ledger_row, Answer};
use busbar_plugin_sdk::host_side::caller::InstanceLimits;
use busbar_plugin_sdk::host_side::codec::plane::describe as plane_desc;
use busbar_plugin_sdk::host_side::driver::{Image, Instance, InstanceParts, SlotCell};
use busbar_plugin_sdk::host_side::entry::guard_fixed;
use busbar_plugin_sdk::host_side::host_vt::{
    host, CryptoOut, HostCrypto, Req as CryptoReq, StreamDigest,
};
use busbar_plugin_sdk::host_side::out_bufs::{BufQueues, HostOut};
use busbar_plugin_sdk::host_side::scrub::Scrub;
use busbar_plugin_sdk::json::{self, SchemaCheck};
use busbar_plugin_sdk::plane::{self as p, tag as pt, PlaneReq, Target};
use busbar_plugin_sdk::records::{
    commit, tag as rtag, FactRec, FactTextRec, Rec, RecPredRec, RecPutRec, Records, Reply, U32Rec,
    U64Rec, Writer as _,
};
use busbar_plugin_sdk::types::{Bytes, Pair, Slice, Str};
use busbar_plugin_sdk::vocab::route1::{check_caller, Has};

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hmac_sha256_parts_bytes(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        key_block[..32].copy_from_slice(&sha256_bytes(key));
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }
    let inner_len: usize = 64 + parts.iter().map(|p| p.len()).sum::<usize>();
    let mut inner = Vec::with_capacity(inner_len);
    inner.extend_from_slice(&ipad);
    for part in parts {
        inner.extend_from_slice(part);
    }
    let inner_hash = sha256_bytes(&inner);
    let mut outer = [0u8; 96];
    outer[..64].copy_from_slice(&opad);
    outer[64..].copy_from_slice(&inner_hash);
    sha256_bytes(&outer)
}

struct TestCrypto;

impl HostCrypto for TestCrypto {
    fn crypto(r: &CryptoReq<'_>) -> CryptoOut {
        match r.alg {
            alg::SHA256 => {
                let d = sha256_bytes(r.data);
                CryptoOut::written(32, |buf| {
                    buf.copy_from_slice(&d);
                    Ok(())
                })
            }
            alg::HMAC_SHA256 => {
                let mac = hmac_sha256_parts_bytes(r.key, &[r.data]);
                CryptoOut::written(32, |buf| {
                    buf.copy_from_slice(&mac);
                    Ok(())
                })
            }
            _ => CryptoOut::status(crypto_status::INVALID),
        }
    }

    fn random(out: &mut [u8]) -> Result<(), u32> {
        static CALLS: AtomicU32 = AtomicU32::new(1);
        let seed = CALLS.fetch_add(1, Ordering::Relaxed);
        for (i, b) in out.iter_mut().enumerate() {
            *b = ((i as u32)
                .wrapping_mul(31)
                .wrapping_add(seed.wrapping_mul(17))) as u8;
        }
        Ok(())
    }

    fn hmac_sha256_parts(key: &[u8], parts: &[&[u8]]) -> Result<[u8; 32], u32> {
        Ok(hmac_sha256_parts_bytes(key, parts))
    }

    fn digest_stream(_digest: u32) -> Result<Box<dyn StreamDigest>, u32> {
        Err(crypto_status::INVALID)
    }
}

static TEST_HOST: Host = host::<TestCrypto>();
static NEXT_SLOT: AtomicU32 = AtomicU32::new(1);
const TEST_OUT_MAX: usize = 16 << 20;

struct HostPlane {
    proxy: p::Proxy,
    describe: Vec<u8>,
    output_content_type: Option<Box<str>>,
}

impl HostPlane {
    fn buffer() -> HostOut {
        BufQueues::global().acquire(TEST_OUT_MAX)
    }

    fn describe(&self) -> Records<'_> {
        Records::new(&self.describe)
    }

    fn output_content_type(&self) -> Option<&str> {
        self.output_content_type.as_deref()
    }

    fn request<'o>(
        &self,
        buf: &'o mut HostOut,
        req: &PlaneReq<'_>,
        body: &[u8],
    ) -> Result<(Option<p::SessionHandle>, Answer<'o>), String> {
        if !buf.is_held() {
            *buf = Self::buffer();
        }
        self.proxy
            .request(buf, req, body)
            .map_err(|e| format!("request: {e:?}"))
    }

    fn render<'o>(
        &self,
        buf: &'o mut HostOut,
        req: &PlaneReq<'_>,
        what: u32,
        arg: &[u8],
    ) -> Result<Answer<'o>, String> {
        if !buf.is_held() {
            *buf = Self::buffer();
        }
        self.proxy
            .render(buf, req, what, arg)
            .map_err(|e| format!("render: {e:?}"))
    }

    fn upstream<'o>(
        sess: &mut p::SessionHandle,
        buf: &'o mut HostOut,
        target: &Target<'_>,
    ) -> Result<Answer<'o>, String> {
        if !buf.is_held() {
            *buf = Self::buffer();
        }
        sess.upstream(buf, target)
            .map_err(|e| format!("upstream: {e:?}"))
    }

    fn rewrite<'o>(
        sess: &mut p::SessionHandle,
        buf: &'o mut HostOut,
        conversation: &[u8],
    ) -> Result<Answer<'o>, String> {
        if !buf.is_held() {
            *buf = Self::buffer();
        }
        sess.rewrite(buf, conversation)
            .map_err(|e| format!("rewrite: {e:?}"))
    }

    fn piece<'o>(
        sess: &mut p::SessionHandle,
        buf: &'o mut HostOut,
        from: u32,
        flags: u32,
        bytes: &[u8],
    ) -> Result<Answer<'o>, String> {
        if !buf.is_held() {
            *buf = Self::buffer();
        }
        sess.piece(buf, from, 0, flags, bytes)
            .map_err(|e| format!("piece: {e:?}"))
    }

    fn end(sess: p::SessionHandle, buf: &mut HostOut) -> Result<Answer<'_>, String> {
        if !buf.is_held() {
            *buf = Self::buffer();
        }
        sess.end(buf).map_err(|e| format!("end: {e:?}"))
    }
}

fn open_plane(settings: &[u8]) -> Arc<HostPlane> {
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let admitted = Admitted::linked(&PLUGIN)
        .expect("1.6.0 host must admit busbar-plane-batch without engine changes");
    let mut desc_buf = vec![0u8; 1 << 20];
    let (desc_status, describe) = guard_fixed(slot, 0, &mut desc_buf, |lease| {
        let st = admitted.describe(&TEST_HOST, lease);
        let bytes = lease.with_answer(|b| b.to_vec());
        (st, bytes)
    })
    .expect("describe guard");
    assert_eq!(desc_status, Status::OK, "batch describe must succeed");

    let mut methods = 0u64;
    let mut facts = 0u64;
    let mut output_content_type = None;
    for rec in Records::new(&describe).flatten() {
        match rec.tag {
            rtag::D_METHODS => {
                if let Ok(m) = rec.pod::<U64Rec>() {
                    methods = m.value;
                }
            }
            rtag::D_FACTS => {
                if let Ok(f) = rec.pod::<U64Rec>() {
                    facts = f.value;
                }
            }
            pt::D_OUTPUT_CONTENT_TYPE => {
                output_content_type = rec.text().ok().map(Box::from).or(output_content_type);
            }
            _ => {}
        }
    }

    let mut open_buf = vec![0u8; 1 << 20];
    let open_ans = guard_fixed(slot, 1, &mut open_buf, |lease| {
        admitted.open::<p::Marker>(&TEST_HOST, settings.to_vec(), 0, lease)
    })
    .expect("open guard");
    let live = match open_ans {
        OpenAnswer::Done(Status::OK, Some(inst)) => inst,
        OpenAnswer::Done(st, _) => panic!("busbar-plane-batch open failed with status {st:?}"),
        OpenAnswer::Chain(_) => panic!("unexpected open NEED chain"),
    };

    let ceilings = [5_000_000u32; 64];
    let parts = InstanceParts {
        image: Arc::new(Image::Linked),
        identity: Arc::from("busbar-plane-batch"),
        name: Arc::from("batches"),
        id: u64::from(slot),
        slot,
        cell: Arc::new(SlotCell::new(1, &ceilings)),
        epoch: 1,
        limits: InstanceLimits {
            timeout_ms: 5_000,
            connect_timeout_ms: 2_000,
            max_inflight: 64,
            accept: Default::default(),
        },
        max_out: TEST_OUT_MAX,
        methods,
        facts,
        scrub: Arc::new(Scrub::new()),
        tether: Box::new(()),
    };
    let instance = Instance::new::<p::Marker>(parts, live);
    let proxy = p::Proxy::bind(instance).expect("bind batch plane Proxy");
    Arc::new(HostPlane {
        proxy,
        describe,
        output_content_type,
    })
}

fn make_req<'a>(
    route: u32,
    flags: u32,
    method: &'a str,
    path: &'a str,
    query: &'a str,
    headers: &'a [Pair<'a>],
    work: &'a str,
) -> PlaneReq<'a> {
    PlaneReq {
        route,
        flags,
        auth: p::CALLER_HOLDER,
        _r: 0,
        method: Str::new(method),
        path: Str::new(path),
        query: Str::new(query),
        headers: Slice::new(headers),
        identity: Bytes::EMPTY,
        request_id: 42,
        carrier: 0,
        work: Str::new(work),
        ticket_record: Bytes::EMPTY,
    }
}

fn make_target<'a>(
    protocol: &'a str,
    member: &'a str,
    upstream: &'a str,
    provider: &'a str,
) -> Target<'a> {
    Target {
        attempt: 1,
        flags: 0,
        protocol: Str::new(protocol),
        member: Str::new(member),
        base_path: Str::new(""),
        upstream: Str::new(upstream),
        provider: Str::new(provider),
        params: Slice::EMPTY,
        admission: Bytes::EMPTY,
    }
}

fn build_multipart(boundary: &str, filename: &str, purpose: &str, content: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    out.extend_from_slice(b"Content-Disposition: form-data; name=\"purpose\"\r\n\r\n");
    out.extend_from_slice(purpose.as_bytes());
    out.extend_from_slice(format!("\r\n--{boundary}\r\n").as_bytes());
    out.extend_from_slice(
        format!(
            "Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: application/jsonl\r\n\r\n"
        )
        .as_bytes(),
    );
    out.extend_from_slice(content);
    out.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    out
}

fn encode_lookup_hits(hits: &[(&[u8], &[u8])]) -> Vec<u8> {
    let mut reply = Reply::new();
    for (k, v) in hits {
        let lookup_le = 0u32.to_le_bytes();
        let klen_le = (k.len() as u32).to_le_bytes();
        reply
            .put_parts(pt::LOOKUP_HIT, &[&lookup_le, &klen_le, k, v])
            .expect("fit");
    }
    reply.as_bytes().to_vec()
}

fn encode_work_ans(check: u32, work_ref: &str) -> Vec<u8> {
    let mut reply = Reply::new();
    let head = p::WorkAns {
        check,
        status: 0,
        state: p::WORK_LIVE,
        _r: 0,
    };
    reply
        .put_pod_nested(pt::WORK_ANS, &head, |n| n.put_text(pt::WK_REF, work_ref))
        .expect("fit");
    reply.as_bytes().to_vec()
}

fn encode_up_head(status: u32) -> Vec<u8> {
    let mut reply = Reply::new();
    reply
        .put_pod(
            rtag::H_STATUS,
            &U32Rec {
                value: status,
                _r: 0,
            },
        )
        .expect("fit");
    reply.as_bytes().to_vec()
}

fn extract_response(recs: Records<'_>) -> (Option<u32>, Vec<u8>) {
    let mut status = None;
    let mut body = Vec::new();
    for rec in recs.flatten() {
        match rec.tag {
            pt::RESPOND => {
                if let Ok(r) = rec.pod::<p::Respond>() {
                    status = Some(r.status);
                }
            }
            pt::BODY => body.extend_from_slice(rec.body),
            _ => {}
        }
    }
    (status, body)
}

fn extract_stores(recs: Records<'_>) -> BTreeMap<Vec<u8>, Vec<u8>> {
    let mut map = BTreeMap::new();
    for rec in recs.flatten() {
        if rec.tag == pt::STORE {
            if let Ok((head, tail)) = rec.pod_tail::<p::StoreRec>() {
                let klen = head.key_len as usize;
                if let Some((k, v)) = tail.split_at_checked(klen) {
                    map.insert(k.to_vec(), v.to_vec());
                }
            }
        }
    }
    map
}

fn has_audit(recs: Records<'_>, expected_verdict: u32, expected_action: &str) -> bool {
    recs.flatten().any(|rec: Rec<'_>| {
        if rec.tag != pt::AUDIT {
            return false;
        }
        let Ok((head, tail)) = rec.pod_tail::<p::AuditRec>() else {
            return false;
        };
        let alen = head.action_len as usize;
        head.verdict == expected_verdict
            && tail.get(..alen).and_then(|b| std::str::from_utf8(b).ok()) == Some(expected_action)
    })
}

#[test]
fn admits_describes_and_validates_all_ten_routes_on_160_abi() {
    let plane = open_plane(b"{}");
    let mut routes: BTreeMap<u32, (p::RouteRec, String)> = BTreeMap::new();
    let mut callers: BTreeMap<u32, u32> = BTreeMap::new();
    let mut admissions: BTreeMap<u32, (p::RouteAdmissionRec, String)> = BTreeMap::new();
    let mut protocols = Vec::new();
    let mut root_term = None::<String>;
    let mut ledger_things = Vec::new();
    let mut retain_max = None::<u64>;

    for rec in plane.describe().flatten() {
        match rec.tag {
            pt::D_ROOT_TERM => root_term = rec.text().ok().map(str::to_owned),
            pt::D_PROVIDER_PROTOCOL => {
                if let Ok(w) = rec.text() {
                    protocols.push(w.to_owned());
                }
            }
            rtag::D_LEDGER => {
                if let Ok(t) = rec.text() {
                    ledger_things.push(t.to_owned());
                }
            }
            pt::D_RETAIN_MAX => {
                if let Ok(u) = rec.pod::<busbar_plugin_sdk::records::U64Rec>() {
                    retain_max = Some(u.value);
                }
            }
            pt::D_ROUTE => {
                let (r, tail) = rec.pod_tail::<p::RouteRec>().expect("valid D_ROUTE");
                plane_desc::route_rules(&r).expect("route_rules must accept every batch route");
                let path = std::str::from_utf8(tail).expect("utf8 path").to_owned();
                routes.insert(r.route, (r, path));
            }
            pt::D_ROUTE_CALLER => {
                let c = rec
                    .pod::<p::RouteCallerRec>()
                    .expect("valid D_ROUTE_CALLER");
                callers.insert(c.route, c.class);
            }
            pt::D_ROUTE_ADMISSION => {
                let (adm, tail) = rec
                    .pod_tail::<p::RouteAdmissionRec>()
                    .expect("valid D_ROUTE_ADMISSION");
                let kind = std::str::from_utf8(tail).expect("utf8 kind").to_owned();
                admissions.insert(adm.route, (adm, kind));
            }
            _ => {}
        }
    }

    assert_eq!(root_term.as_deref(), Some("batches"));
    assert_eq!(protocols, vec!["openai", "anthropic", "gemini", "bedrock"]);
    assert_eq!(retain_max, Some(10_000));
    assert_eq!(plane.output_content_type(), Some("batch.output+ndjson"));
    assert_eq!(
        routes.len(),
        10,
        "expected 10 batch + file + recovery routes"
    );
    assert_eq!(
        ledger_things,
        vec![
            "input".to_owned(),
            "output".to_owned(),
            "cache_read".to_owned(),
            "cache_write".to_owned(),
            "batch_requests".to_owned(),
            "per_request".to_owned(),
        ]
    );
    assert_eq!(ledger_things.len(), BILLABLE_CLASSES.len());

    for (id, (route_rec, path)) in &routes {
        let caller = *callers
            .get(id)
            .unwrap_or_else(|| panic!("route {id} ({path}) missing D_ROUTE_CALLER"));
        let (adm, kind) = admissions
            .get(id)
            .unwrap_or_else(|| panic!("route {id} ({path}) missing D_ROUTE_ADMISSION"));
        plane_desc::caller_rules(route_rec.flags, caller)
            .unwrap_or_else(|e| panic!("route {id} failed caller_rules: {e}"));
        let has = Has {
            render: true,
            select_resources: false,
            upstream: true,
            selected_kinds: 0,
            walk_kind: !kind.is_empty(),
            method_get: METHOD_GET,
        };
        check_caller(route_rec, Some(adm), caller, has).unwrap_or_else(|e| {
            panic!("route {id} ({path}) failed vocab::route1::check_caller: {e:?}")
        });
    }
}

#[test]
fn openai_full_files_and_batches_lifecycle_with_work_open_and_run_usage() {
    let plane = open_plane(b"{}");
    let mut store: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();

    // 1. POST /v1/files with purpose=batch JSONL
    let jsonl = concat!(
        r#"{"custom_id":"req-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Summarize quarterly revenue."}]}}"#,
        "\n",
        r#"{"custom_id":"req-2","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Classify support ticket."}]}}"#,
        "\n"
    );
    let mp = build_multipart("busbar-b1", "jobs.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=busbar-b1"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let mut buf = HostPlane::buffer();
    let (sess, ans) = plane.request(&mut buf, &req, &mp).expect("request");
    assert!(ans.is_ok());
    assert!(ans.records().flatten().any(|r| r.tag == pt::FORWARD));
    let mut sess = sess.expect("session");

    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("upstream");
    assert!(ans.is_ok());
    assert!(ans
        .records()
        .flatten()
        .any(|r| r.tag == rtag::H_PATH && r.text().ok() == Some("/v1/files")));

    let head = encode_up_head(200);
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("head");
    let up_file = br#"{"id":"file-oai-100","object":"file","bytes":312,"created_at":1767000000,"filename":"jobs.jsonl","purpose":"batch","status":"processed"}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        up_file,
    )
    .expect("body");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let fobj: OpenAIFile = json::parse(&body).expect("OpenAIFile");
    assert_eq!(fobj.id, "file-oai-100");
    assert!(has_audit(ans.records(), p::AUDIT_APPLIED, "file.upload"));
    store.extend(extract_stores(ans.records()));
    assert!(store.contains_key(&file_key("file-oai-100")));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. GET /v1/files (caller-scoped list)
    let req = make_req(
        ROUTE_FILES_LIST,
        0,
        "GET",
        "/v1/files",
        "purpose=batch",
        &[],
        "",
    );
    let (sess, _ans) = plane.request(&mut buf, &req, b"").expect("list req");
    let mut sess = sess.expect("session");
    let hits: Vec<(&[u8], &[u8])> = store
        .iter()
        .filter(|(k, _)| k.starts_with(b"file:"))
        .map(|(k, v)| (k.as_slice(), v.as_slice()))
        .collect();
    let payload = encode_lookup_hits(&hits);
    let ans =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &payload).expect("lookup");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let listed: ListFilesResponse = json::parse(&body).expect("ListFilesResponse");
    assert_eq!(listed.data.len(), 1);
    assert_eq!(listed.first_id, "file-oai-100");
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 3. POST /v1/batches -> LOOKUP file -> FORWARD + WORK_OPEN -> upstream -> STORE batch
    let create_body = br#"{"input_file_id":"file-oai-100","endpoint":"/v1/chat/completions","completion_window":"24h","metadata":{"team":"finops"}}"#;
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let (sess, _ans) = plane
        .request(&mut buf, &req, create_body)
        .expect("batch create");
    let mut sess = sess.expect("session");

    let fval = store.get(&file_key("file-oai-100")).expect("file stored");
    let lookup_payload = encode_lookup_hits(&[(&file_key("file-oai-100"), fval)]);
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_CORE,
        p::P_LOOKUP,
        &lookup_payload,
    )
    .expect("file lookup");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FORWARD));
    assert!(
        ans.records().flatten().any(|r| r.tag == pt::WORK),
        "POST /v1/batches must emit WORK_OPEN for durable recovery and run-once billing"
    );

    let work_ans = encode_work_ans(1, "wk_batch_001");
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_WORK, &work_ans).expect("p_work");

    let ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("batch upstream");
    assert!(ans
        .records()
        .flatten()
        .any(|r| r.tag == rtag::H_PATH && r.text().ok() == Some("/v1/batches")));

    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("head");
    let up_batch = br#"{"id":"batch_oai_99","object":"batch","endpoint":"/v1/chat/completions","errors":null,"input_file_id":"file-oai-100","completion_window":"24h","status":"validating","output_file_id":null,"error_file_id":null,"created_at":1767000010,"in_progress_at":null,"expires_at":1767086410,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":2,"completed":0,"failed":0},"metadata":{"team":"finops"}}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        up_batch,
    )
    .expect("batch body");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let batch: Batch = json::parse(&body).expect("Batch");
    assert!(batch.id.starts_with("batch_"));
    assert_ne!(batch.id, "batch_oai_99");
    assert_eq!(batch.status, BatchStatus::Validating);
    store.extend(extract_stores(ans.records()));
    let stored_bbytes = store
        .get(&batch_key(&batch.id))
        .expect("busbar batch key stored");
    let stored_brec: BatchRecord = json::parse(stored_bbytes).expect("BatchRecord");
    assert_eq!(stored_brec.upstream_id, "batch_oai_99");
    let end_ans = HostPlane::end(sess, &mut buf).expect("end");
    assert!(
        end_ans.records().flatten().any(|r| r.tag == rtag::LEDGER),
        "POST /v1/batches end emits per_request ledger row"
    );

    // 4. GET /v1/batches/{batch.id} (terminal completed -> RUN_USAGE + LEDGER + output_file_id stored)
    let get_path = format!("/v1/batches/{}", batch.id);
    let req = make_req(ROUTE_BATCHES_GET, 0, "GET", &get_path, "", &[], "");
    let (sess, _ans) = plane.request(&mut buf, &req, b"").expect("get batch");
    let mut sess = sess.expect("session");
    let bval = store.get(&batch_key(&batch.id)).expect("batch stored");
    let lp = encode_lookup_hits(&[(&batch_key(&batch.id), bval)]);
    let ans =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lookup");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FORWARD));

    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("get upstream");
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("head");
    let completed_batch = br#"{"id":"batch_oai_99","object":"batch","endpoint":"/v1/chat/completions","model":"gpt-4o-mini","errors":null,"input_file_id":"file-oai-100","completion_window":"24h","status":"completed","output_file_id":"file-out-99","error_file_id":null,"created_at":1767000010,"in_progress_at":1767000020,"expires_at":1767086410,"finalizing_at":1767000080,"completed_at":1767000090,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":2,"completed":2,"failed":0},"usage":{"input_tokens":500,"input_tokens_details":{"cached_tokens":100},"output_tokens":200,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":700},"metadata":{"team":"finops"}}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        completed_batch,
    )
    .expect("completed body");
    assert!(
        ans.records().flatten().any(|r| r.tag == pt::RUN_USAGE),
        "terminal batch must emit RUN_USAGE once"
    );
    let mut ledgers = BTreeMap::new();
    for rec in ans.records().flatten() {
        if rec.tag == rtag::LEDGER {
            if let Ok(l) = decode_ledger_row(rec.body) {
                ledgers.insert(l.thing.to_owned(), l.total_micros);
            }
        }
    }
    assert_eq!(ledgers.get("input").copied(), Some(400 * 1_000_000));
    assert_eq!(ledgers.get("cache_read").copied(), Some(100 * 1_000_000));
    assert_eq!(ledgers.get("output").copied(), Some(200 * 1_000_000));
    assert_eq!(ledgers.get("batch_requests").copied(), Some(2 * 1_000_000));
    store.extend(extract_stores(ans.records()));
    assert!(
        store.contains_key(&file_key("file-out-99")),
        "output_file_id ownership must be registered in caller scope"
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 5. GET /v1/files/file-out-99/content with RQ_OUTPUT -> emits OUTPUT for output gating
    let req = make_req(
        ROUTE_FILES_CONTENT,
        p::RQ_OUTPUT,
        "GET",
        "/v1/files/file-out-99/content",
        "",
        &[],
        "",
    );
    let (sess, _ans) = plane.request(&mut buf, &req, b"").expect("content req");
    let mut sess = sess.expect("session");
    let out_fval = store.get(&file_key("file-out-99")).expect("out file");
    let lp = encode_lookup_hits(&[(&file_key("file-out-99"), out_fval)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lookup");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("upstream");
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("head");
    let out_jsonl = br#"{"id":"batch_req_1","custom_id":"req-1","response":{"status_code":200,"request_id":"r1","body":{"choices":[]}},"error":null}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        out_jsonl,
    )
    .expect("content body");
    assert!(
        ans.records().flatten().any(|r| r.tag == pt::OUTPUT),
        "RQ_OUTPUT must emit OUTPUT record on /v1/files/{{id}}/content"
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 6. DELETE /v1/files/file-oai-100
    let req = make_req(
        ROUTE_FILES_DELETE,
        0,
        "DELETE",
        "/v1/files/file-oai-100",
        "",
        &[],
        "",
    );
    let (sess, _ans) = plane.request(&mut buf, &req, b"").expect("delete req");
    let mut sess = sess.expect("session");
    let fval = store.get(&file_key("file-oai-100")).expect("file");
    let lp = encode_lookup_hits(&[(&file_key("file-oai-100"), fval)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lookup");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("upstream");
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("head");
    let del_up = br#"{"id":"file-oai-100","object":"file","deleted":true}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        del_up,
    )
    .expect("del body");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let del: DeleteFileResponse = json::parse(&body).expect("DeleteFileResponse");
    assert!(del.deleted);
    assert!(ans.records().flatten().any(|r| r.tag == pt::DELETE));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn cross_tenant_virtual_key_isolation_denies_unowned_file_and_batch() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let empty_lookup = encode_lookup_hits(&[]);

    for (route, method, path, body, expected_audit) in [
        (ROUTE_FILES_GET, "GET", "/v1/files/file-tenant-a", &b""[..], "file.retrieve.not_found"),
        (ROUTE_FILES_DELETE, "DELETE", "/v1/files/file-tenant-a", &b""[..], "file.delete.not_found"),
        (ROUTE_FILES_CONTENT, "GET", "/v1/files/file-tenant-a/content", &b""[..], "file.content.not_found"),
        (
            ROUTE_BATCHES_CREATE,
            "POST",
            "/v1/batches",
            &br#"{"input_file_id":"file-tenant-a","endpoint":"/v1/chat/completions","completion_window":"24h"}"#[..],
            "batch.create.file_not_found",
        ),
        (ROUTE_BATCHES_GET, "GET", "/v1/batches/batch_tenant_a", &b""[..], "batch.retrieve.not_found"),
        (ROUTE_BATCHES_CANCEL, "POST", "/v1/batches/batch_tenant_a/cancel", &b""[..], "batch.cancel.not_found"),
    ] {
        let req = make_req(route, 0, method, path, "", &[], "");
        let (sess, _ans) = plane.request(&mut buf, &req, body).expect("req");
        let mut sess = sess.expect("session");
        let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &empty_lookup)
            .expect("empty lookup");
        let (st, rbody) = extract_response(ans.records());
        assert_eq!(st, Some(404), "tenant B must receive 404 on {method} {path}");
        assert!(has_audit(ans.records(), p::AUDIT_REJECTED, expected_audit));
        let err: ErrorResponse = json::parse(&rbody).expect("ErrorResponse");
        assert_eq!(err.error.error_type, "invalid_request_error");
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }
}

#[test]
fn pii_screening_block_redact_and_rq_project_hook_rewrite() {
    let jsonl_with_pii = concat!(
        r#"{"custom_id":"pii-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"My SSN is 123-45-6789 and email alice@example.com"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-pii", "pii.jsonl", "batch", jsonl_with_pii.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-pii"),
    }];

    // Mode 1: Block rejects immediately with 400 + AUDIT_REJECTED
    let blocker = open_plane(br#"{"limits":{"pii_screening_mode":"block"}}"#);
    let mut buf = HostPlane::buffer();
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, ans) = blocker.request(&mut buf, &req, &mp).expect("block req");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    assert!(has_audit(
        ans.records(),
        p::AUDIT_REJECTED,
        "batch.pii.blocked"
    ));
    let err: ErrorResponse = json::parse(&body).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("pii_policy_violation"));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // Mode 2: Redact strips SSN & email before upstream + RQ_PROJECT projects CONVERSATION + rewrite works
    let redactor = open_plane(br#"{"limits":{"pii_screening_mode":"redact"}}"#);
    let req = make_req(
        ROUTE_FILES_UPLOAD,
        p::RQ_PROJECT,
        "POST",
        "/v1/files",
        "",
        &hdrs,
        "",
    );
    let (sess, ans) = redactor.request(&mut buf, &req, &mp).expect("redact req");
    assert!(ans.records().flatten().any(|r| r.tag == rtag::CONVERSATION));
    assert!(ans.records().flatten().any(|r| r.tag == pt::PROJECT_FIELD));
    assert!(has_audit(
        ans.records(),
        p::AUDIT_APPLIED,
        "batch.pii.redacted"
    ));
    let mut sess = sess.expect("session");

    // Simulate external guardrail hook rewriting message content via Plane::rewrite
    let rewrite_doc = br#"{"messages":[{"role":"user","content":"[HOOK_REDACTED_PROMPT]"}]}"#;
    let rw_ans = HostPlane::rewrite(&mut sess, &mut buf, rewrite_doc).expect("rewrite");
    assert!(rw_ans.is_ok());

    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("upstream");
    let mut sent = Vec::new();
    for rec in up_ans.records().flatten() {
        if rec.tag == pt::UP_BODY {
            sent.extend_from_slice(rec.body);
        }
    }
    let sent_str = String::from_utf8_lossy(&sent);
    assert!(!sent_str.contains("123-45-6789"));
    assert!(!sent_str.contains("alice@example.com"));
    assert!(sent_str.contains("[HOOK_REDACTED_PROMPT]"));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn preflight_budget_and_jsonl_validation_enforced() {
    let plane = open_plane(br#"{"limits":{"max_estimated_tokens_per_batch":50}}"#);
    let mut buf = HostPlane::buffer();

    // Token cap exceeded on upload
    let jsonl = concat!(
        r#"{"custom_id":"r1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","max_tokens":500,"messages":[{"role":"user","content":"Hello"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-cap", "big.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-cap"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, ans) = plane.request(&mut buf, &req, &mp).expect("cap req");
    let (st, _) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // Invalid completion_window rejected on POST /v1/batches
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let bad = br#"{"input_file_id":"file-1","endpoint":"/v1/chat/completions","completion_window":"48h"}"#;
    let (sess, ans) = plane.request(&mut buf, &req, bad).expect("bad window");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&body).expect("err");
    assert_eq!(err.error.param.as_deref(), Some("completion_window"));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn cross_provider_translation_anthropic_gemini_and_bedrock() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);

    // --- Anthropic: inline stage on POST /v1/files -> translate to /v1/messages/batches ---
    let jsonl = concat!(
        r#"{"custom_id":"anth-1","method":"POST","url":"/v1/chat/completions","body":{"model":"claude-sonnet-4-20250514","max_tokens":256,"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hi"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-anth", "anth.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-anth"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("upload");
    let mut sess = sess.expect("session");
    let anth_target = make_target(
        "anthropic",
        "claude-sonnet-4-20250514",
        "anthropic-main",
        r#"{"anthropic_version":"2023-06-01"}"#,
    );
    let ans = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("stage");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let staged_file: OpenAIFile = json::parse(&body).expect("OpenAIFile");
    let stores = extract_stores(ans.records());
    let fbytes = stores.get(&file_key(&staged_file.id)).expect("file rec");
    let frec: FileRecord = json::parse(fbytes).expect("FileRecord");
    assert!(frec.inline_only && frec.chunk_count == 1);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Create batch routed to Anthropic
    let create_req = format!(
        r#"{{"input_file_id":"{}","endpoint":"/v1/chat/completions","completion_window":"24h"}}"#,
        staged_file.id
    );
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let (sess, _) = plane
        .request(&mut buf, &req, create_req.as_bytes())
        .expect("create");
    let mut sess = sess.expect("session");
    let lp1 = encode_lookup_hits(&[(&file_key(&staged_file.id), fbytes)]);
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp1).expect("f lookup");
    let chunk_hits: Vec<(&[u8], &[u8])> = stores
        .iter()
        .filter(|(k, _)| k.starts_with(b"file_chunk:"))
        .map(|(k, v)| (k.as_slice(), v.as_slice()))
        .collect();
    let lp2 = encode_lookup_hits(&chunk_hits);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp2)
        .expect("chunk lookup");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FORWARD));

    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("anth upstream");
    assert!(up_ans
        .records()
        .flatten()
        .any(|r| r.tag == rtag::H_PATH && r.text().ok() == Some("/v1/messages/batches")));
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("head");
    let anth_resp = br#"{"id":"msgbatch_01abc","type":"message_batch","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","expires_at":"2026-12-29T00:00:00Z","ended_at":"2026-12-28T01:00:00Z","results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_01abc/results"}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        anth_resp,
    )
    .expect("anth body");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let batch: Batch = json::parse(&body).expect("Batch");
    assert_eq!(batch.status, BatchStatus::Completed);
    assert_eq!(batch.request_counts.completed, 1);
    assert!(batch.output_file_id.is_some());
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // --- Gemini & Bedrock response normalization ---
    let gem_batch = busbar_plane_batch::translate::translate_batch_response(
        "gemini",
        &busbar_plane_batch::translate::BatchResponseCtx {
            busbar_batch_id: "batch_gem_1",
            input_file_id: "file-gem-1",
            endpoint: "/v1/chat/completions",
            model: Some("gemini-2.5-pro"),
            completion_window: "24h",
            metadata: None,
            now_s: 1767000000,
        },
        br#"{"name":"batches/gem123","metadata":{"state":"JOB_STATE_SUCCEEDED","createTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T02:00:00Z","batchStats":{"requestCount":"10","successfulRequestCount":"9","failedRequestCount":"1"}}}"#,
    )
    .expect("gemini translate");
    assert_eq!(gem_batch.batch.status, BatchStatus::Completed);
    assert_eq!(gem_batch.batch.request_counts.total, 10);
    assert_eq!(gem_batch.batch.request_counts.completed, 9);
    assert_eq!(gem_batch.batch.request_counts.failed, 1);

    let bed_batch = busbar_plane_batch::translate::translate_batch_response(
        "bedrock",
        &busbar_plane_batch::translate::BatchResponseCtx {
            busbar_batch_id: "batch_bed_1",
            input_file_id: "file-bed-1",
            endpoint: "/v1/chat/completions",
            model: Some("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            completion_window: "24h",
            metadata: None,
            now_s: 1767000000,
        },
        br#"{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/abc","status":"InProgress","modelId":"anthropic.claude-3-5-sonnet-20241022-v2:0","submitTime":"2026-12-28T00:00:00Z"}"#,
    )
    .expect("bedrock translate");
    assert_eq!(bed_batch.batch.status, BatchStatus::InProgress);
    assert_eq!(
        bed_batch.upstream_id,
        "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/abc"
    );
}

#[test]
fn durable_recovery_route_settles_run_usage_without_fee_row() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let brec = BatchRecord {
        id: String::from("batch_rec_1"),
        upstream_id: String::from("batch_rec_1"),
        upstream_name: String::from("openai-primary"),
        protocol: String::from("openai"),
        work_ref: Some(String::from("wk_rec_1")),
        input_file_id: String::from("file-1"),
        output_file_id: None,
        error_file_id: None,
        endpoint: String::from("/v1/chat/completions"),
        model: Some(String::from("gpt-4o-mini")),
        completion_window: String::from("24h"),
        status: BatchStatus::InProgress,
        created_at: 1767000000,
        in_progress_at: Some(1767000005),
        expires_at: Some(1767086400),
        finalizing_at: None,
        completed_at: None,
        failed_at: None,
        expired_at: None,
        cancelling_at: None,
        cancelled_at: None,
        request_counts: BatchRequestCounts {
            total: 3,
            completed: 0,
            failed: 0,
        },
        usage: None,
        errors: None,
        usage_settled: false,
        metadata: None,
        results_path: None,
    };
    let bjson = json::to_vec(&brec).expect("json");
    let req = make_req(
        ROUTE_RECOVERY,
        p::RQ_RECOVERY,
        "GET",
        "/_internal/batches/recover",
        "batch_id=batch_rec_1",
        &[],
        "wk_rec_1",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("recover req");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_rec_1"), &bjson)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lookup");
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("upstream");
    let head = encode_up_head(200);
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("head");
    let done = br#"{"id":"batch_rec_1","object":"batch","endpoint":"/v1/chat/completions","errors":null,"input_file_id":"file-1","completion_window":"24h","status":"completed","output_file_id":"file-out-rec-1","error_file_id":null,"created_at":1767000000,"in_progress_at":1767000005,"expires_at":1767086400,"finalizing_at":1767000050,"completed_at":1767000060,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":3,"completed":3,"failed":0},"usage":{"input_tokens":300,"input_tokens_details":{"cached_tokens":0},"output_tokens":150,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":450},"metadata":null}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        done,
    )
    .expect("recover body");
    assert!(ans.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    assert!(ans.records().flatten().any(|r| r.tag == pt::FINISH));
    let end_ans = HostPlane::end(sess, &mut buf).expect("end");
    assert!(
        !end_ans.records().flatten().any(|r| r.tag == rtag::LEDGER),
        "RQ_RECOVERY must never emit a per_request fee row"
    );
}

#[test]
fn render_refusal_formats_openai_error_envelopes() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");

    for (status, code, expected_type, expected_code) in [
        (
            401,
            refused::R_AUTH_REQUIRED,
            "authentication_error",
            "invalid_api_key",
        ),
        (
            402,
            refused::R_BUDGET,
            "insufficient_quota",
            "budget_exceeded",
        ),
        (
            403,
            refused::R_DENIED,
            "permission_error",
            "insufficient_permissions",
        ),
        (
            429,
            refused::R_RATE_LIMITED,
            "rate_limit_error",
            "rate_limit_exceeded",
        ),
    ] {
        let mut arg = Reply::new();
        arg.put_pod_tail(
            pt::REFUSAL,
            &p::RefusalRec { status, code },
            b"denied by policy",
        )
        .expect("fit");
        let ans = plane
            .render(&mut buf, &req, p::RENDER_REFUSAL, arg.as_bytes())
            .expect("render");
        let (st, body) = extract_response(ans.records());
        assert_eq!(st, Some(status));
        let err: ErrorResponse = json::parse(&body).expect("ErrorResponse");
        assert_eq!(err.error.error_type, expected_type);
        assert_eq!(err.error.code.as_deref(), Some(expected_code));
    }

    // Also verify ListBatchesResponse pagination serialization via ROUTE_BATCHES_LIST
    let list_req = make_req(
        ROUTE_BATCHES_LIST,
        0,
        "GET",
        "/v1/batches",
        "limit=1",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &list_req, b"").expect("list");
    let mut sess = sess.expect("session");
    let empty_lp = encode_lookup_hits(&[]);
    let ans =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &empty_lp).expect("lp");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let listed: ListBatchesResponse = json::parse(&body).expect("ListBatchesResponse");
    assert_eq!(listed.object, "list");
    assert!(!listed.has_more);
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn pii_redact_preserves_clean_lines_handles_unicode_escapes_and_skips_custom_id() {
    let jsonl = concat!(
        r#"{"custom_id":"clean-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Hello world."}]}}"#,
        "\n",
        r#"{"custom_id":"user@customid.example.com","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"SSN 123\u002d45\u002d6789 and email alice@example.com."}]}}"#,
        "\n",
        r#"{"custom_id":"clean-3","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Goodbye."}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-multi", "multi.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-multi"),
    }];

    // Redact must keep all 3 lines, redact \u002d-escaped SSN, keep trailing '.' on email, and screen custom_id (SEC-2).
    let redactor = open_plane(br#"{"limits":{"pii_screening_mode":"redact"}}"#);
    let mut buf = HostPlane::buffer();
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, _) = redactor.request(&mut buf, &req, &mp).expect("redact req");
    let mut sess = sess.expect("session");
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("upstream");
    let mut sent = Vec::new();
    for rec in up_ans.records().flatten() {
        if rec.tag == pt::UP_BODY {
            sent.extend_from_slice(rec.body);
        }
    }
    let sent_str = String::from_utf8_lossy(&sent);
    assert!(
        sent_str.contains("clean-1"),
        "clean line 1 must not be dropped"
    );
    assert!(
        sent_str.contains("clean-3"),
        "clean line 3 must be preserved"
    );
    assert!(
        !sent_str.contains("user@customid.example.com"),
        "email in custom_id must be redacted under PiiMode::Redact (SEC-2)"
    );
    assert!(
        sent_str.contains("\"custom_id\":\"[REDACTED:EMAIL]\""),
        "custom_id email must become [REDACTED:EMAIL]"
    );
    assert!(!sent_str.contains("123-45-6789"));
    assert!(!sent_str.contains("alice@example.com"));
    assert!(
        sent_str.contains("[REDACTED:EMAIL]."),
        "sentence-ending period must not be eaten by email redactor"
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Block must detect \u002d-escaped SSN in body and email in custom_id (SEC-2).
    let blocker = open_plane(br#"{"limits":{"pii_screening_mode":"block"}}"#);
    let (sess, ans) = blocker.request(&mut buf, &req, &mp).expect("block req");
    let (st, _) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    let custom_id_only_email = concat!(
        r#"{"custom_id":"ops@company.example.com","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"All clear."}]}}"#,
        "\n"
    );
    let mp_clean = build_multipart(
        "b-cid",
        "cid.jsonl",
        "batch",
        custom_id_only_email.as_bytes(),
    );
    let hdrs_clean = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-cid"),
    }];
    let req_clean = make_req(
        ROUTE_FILES_UPLOAD,
        0,
        "POST",
        "/v1/files",
        "",
        &hdrs_clean,
        "",
    );
    let (sess, ans) = blocker
        .request(&mut buf, &req_clean, &mp_clean)
        .expect("custom_id pii block req");
    let (st, body) = extract_response(ans.records());
    assert_eq!(
        st,
        Some(400),
        "email in custom_id must be blocked under PiiMode::Block (SEC-2)"
    );
    let err: ErrorResponse = json::parse(&body).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("pii_policy_violation"));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn responses_projection_rewrite_and_max_output_tokens_budget_cap() {
    let mut items: Vec<BatchInputLine> = vec![
        json::parse_str(
            r#"{"custom_id":"resp-1","method":"POST","url":"/v1/responses","body":{"model":"gpt-4o-mini","instructions":"Be terse.","input":[{"role":"user","content":[{"type":"text","text":"Describe this"},{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]},{"type":"function_call_output","call_id":"c1","output":"ok"}],"max_completion_tokens":null,"max_output_tokens":100,"n":4}}"#,
        )
        .expect("parse item"),
    ];
    let (proj_bytes, complete) = build_conversation_projection(&items);
    assert!(
        !complete,
        "function_call_output element must mark projection incomplete"
    );
    let proj_val: json::Value = json::parse(&proj_bytes).expect("proj json");
    let msgs = proj_val
        .get("messages")
        .and_then(json::Value::as_array)
        .expect("messages array");
    assert_eq!(msgs.len(), 2);
    assert_eq!(
        msgs[0].get("role").and_then(json::Value::as_str),
        Some("system")
    );
    assert_eq!(
        msgs[0].get("content").and_then(json::Value::as_str),
        Some("Be terse.")
    );
    assert_eq!(
        msgs[1].get("role").and_then(json::Value::as_str),
        Some("user")
    );
    assert_eq!(
        msgs[1].get("content").and_then(json::Value::as_str),
        Some("Describe this")
    );

    // Mismatched message count in rewrite must fail before mutating items.
    let bad_rw = br#"{"messages":[{"role":"system","content":"Only one"}]}"#;
    assert!(apply_conversation_rewrite(&mut items, bad_rw).is_err());

    // Valid rewrite must preserve input array shape and multimodal content array when text is unchanged.
    let ok_rw = br#"{"messages":[{"role":"system","content":"[SAFE_SYS]"},{"role":"user","content":"Describe this"}]}"#;
    let rewritten = apply_conversation_rewrite(&mut items, ok_rw).expect("rewrite");
    let rw_str = String::from_utf8(rewritten).expect("utf8");
    assert!(rw_str.contains("[SAFE_SYS]"));
    assert!(
        rw_str.contains("image_url"),
        "unchanged multimodal content array must not be overwritten"
    );
    assert!(
        items[0]
            .body
            .get("input")
            .is_some_and(json::Value::is_array),
        "input array shape must be preserved"
    );

    // max_completion_tokens: null + max_output_tokens: 100 + n: 4 => 400+ est tokens > cap 200.
    let cap_plane = open_plane(br#"{"limits":{"max_estimated_tokens_per_batch":200}}"#);
    let jsonl = concat!(
        r#"{"custom_id":"cap-resp","method":"POST","url":"/v1/responses","body":{"model":"gpt-4o-mini","input":"Hi","max_completion_tokens":null,"max_output_tokens":100,"n":4}}"#,
        "\n"
    );
    let mp = build_multipart("b-resp", "resp.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-resp"),
    }];
    let mut buf = HostPlane::buffer();
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, ans) = cap_plane.request(&mut buf, &req, &mp).expect("cap req");
    let (st, _) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn failed_batch_create_emits_zero_per_request_ledger_rows() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();

    // 400 invalid completion_window
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let bad = br#"{"input_file_id":"file-1","endpoint":"/v1/chat/completions","completion_window":"48h"}"#;
    let (sess, ans) = plane.request(&mut buf, &req, bad).expect("400 req");
    assert_eq!(extract_response(ans.records()).0, Some(400));
    if let Some(s) = sess {
        let end_ans = HostPlane::end(s, &mut buf).expect("end");
        assert!(
            !end_ans.records().flatten().any(|r| r.tag == rtag::LEDGER),
            "400 POST /v1/batches must never emit per_request ledger row"
        );
    }

    // 404 file_not_found
    let not_found = br#"{"input_file_id":"file-missing","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, not_found).expect("404 req");
    let mut sess = sess.expect("session");
    let empty_lp = encode_lookup_hits(&[]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &empty_lp)
        .expect("lookup");
    assert_eq!(extract_response(ans.records()).0, Some(404));
    let end_ans = HostPlane::end(sess, &mut buf).expect("end");
    assert!(
        !end_ans.records().flatten().any(|r| r.tag == rtag::LEDGER),
        "404 POST /v1/batches must never emit per_request ledger row"
    );
}

#[test]
fn gemini_end_to_end_files_to_batch_uses_file_name_and_downloads_responses_file() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let mut store: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let head = encode_up_head(200);

    let jsonl = concat!(
        r#"{"custom_id":"gem-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gemini-2.5-pro","messages":[{"role":"user","content":"Hi Gemini"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-gem", "gem.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-gem"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("upload");
    let mut sess = sess.expect("session");
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gemini-main", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("gem up");
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("head");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        br#"{"file":{"name":"files/gem_in_1"}}"#,
    )
    .expect("gem file body");
    let (st, fbody) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let fobj: OpenAIFile = json::parse(&fbody).expect("OpenAIFile");
    store.extend(extract_stores(ans.records()));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Create batch -> must send input_config.file_name = "files/gem_in_1"
    let create_req = format!(
        r#"{{"input_file_id":"{}","endpoint":"/v1/chat/completions","completion_window":"24h"}}"#,
        fobj.id
    );
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let (sess, _) = plane
        .request(&mut buf, &req, create_req.as_bytes())
        .expect("create");
    let mut sess = sess.expect("session");
    let fval = store.get(&file_key(&fobj.id)).expect("file stored");
    let lp = encode_lookup_hits(&[(&file_key(&fobj.id), fval)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let mut sent = Vec::new();
    for rec in up_ans.records().flatten() {
        if rec.tag == pt::UP_BODY {
            sent.extend_from_slice(rec.body);
        }
    }
    let sent_val: json::Value = json::parse(&sent).expect("gem create body");
    assert_eq!(
        sent_val
            .get("batch")
            .and_then(|b| b.get("input_config"))
            .and_then(|c| c.get("file_name"))
            .and_then(json::Value::as_str),
        Some("files/gem_in_1")
    );

    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("head");
    let gem_batch_resp = br#"{"name":"batches/gem_job_1","metadata":{"state":"BATCH_STATE_SUCCEEDED","createTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:00:00Z","batchStats":{"requestCount":"1","successfulRequestCount":"1","failedRequestCount":"0"}},"response":{"responsesFile":"files/gem_out_1"},"usageMetadata":{"promptTokenCount":50,"candidatesTokenCount":25,"cachedContentTokenCount":10,"totalTokenCount":75}}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gem_batch_resp,
    )
    .expect("gem batch resp");
    let (st, bbody) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let batch: Batch = json::parse(&bbody).expect("Batch");
    assert_eq!(batch.status, BatchStatus::Completed);
    let out_id = batch.output_file_id.expect("output_file_id");
    assert_eq!(batch.usage.as_ref().map(|u| u.input_tokens), Some(50));
    store.extend(extract_stores(ans.records()));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // GET /v1/files/{out_id}/content -> dials /download/v1beta/files/gem_out_1:download?alt=media
    let content_path = format!("/v1/files/{out_id}/content");
    let req = make_req(ROUTE_FILES_CONTENT, 0, "GET", &content_path, "", &[], "");
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("content req");
    let mut sess = sess.expect("session");
    let out_val = store.get(&file_key(&out_id)).expect("out file stored");
    let lp = encode_lookup_hits(&[(&file_key(&out_id), out_val)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    assert!(up_ans.records().flatten().any(|r| r.tag == rtag::H_PATH
        && r.text().ok() == Some("/download/v1beta/files/gem_out_1:download?alt=media")));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn anthropic_staged_content_partial_cancel_and_results_url_traversal() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();

    let jsonl = concat!(
        r#"{"custom_id":"anth-1","method":"POST","url":"/v1/chat/completions","body":{"model":"claude-sonnet-4-20250514","messages":[{"role":"user","content":"Hi"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-anth-c", "anth.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-anth-c"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("upload");
    let mut sess = sess.expect("session");
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let ans = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("stage");
    let (_, fbody) = extract_response(ans.records());
    let fobj: OpenAIFile = json::parse(&fbody).expect("OpenAIFile");
    let stores = extract_stores(ans.records());
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // GET /v1/files/{id}/content must serve inline-staged chunks directly without dialing upstream.
    let content_path = format!("/v1/files/{}/content", fobj.id);
    let req = make_req(ROUTE_FILES_CONTENT, 0, "GET", &content_path, "", &[], "");
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("content req");
    let mut sess = sess.expect("session");
    let fbytes = stores.get(&file_key(&fobj.id)).expect("file rec");
    let lp1 = encode_lookup_hits(&[(&file_key(&fobj.id), fbytes)]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp1)
        .expect("file lookup");
    assert!(!ans.records().flatten().any(|r| r.tag == pt::FORWARD));
    let chunk_hits: Vec<(&[u8], &[u8])> = stores
        .iter()
        .filter(|(k, _)| k.starts_with(b"file_chunk:"))
        .map(|(k, v)| (k.as_slice(), v.as_slice()))
        .collect();
    let lp2 = encode_lookup_hits(&chunk_hits);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp2)
        .expect("chunk lookup");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    assert_eq!(body, jsonl.as_bytes());
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Partially-cancelled Anthropic batch + traversal results_url rejected in favor of safe fallback.
    let tr = translate_batch_response(
        "anthropic",
        &BatchResponseCtx {
            busbar_batch_id: "batch_anth_pc",
            input_file_id: "file-1",
            endpoint: "/v1/chat/completions",
            model: Some("claude-sonnet-4-20250514"),
            completion_window: "24h",
            metadata: None,
            now_s: 1767000000,
        },
        br#"{"id":"msgbatch_pc","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":2,"expired":0},"created_at":"2026-12-28T00:00:00Z","cancel_initiated_at":"2026-12-28T00:10:00Z","ended_at":"2026-12-28T00:15:00Z","results_url":"https://api.anthropic.com/v1/messages/batches/../../etc/passwd"}"#,
    )
    .expect("partial cancel");
    assert_eq!(tr.batch.status, BatchStatus::Cancelled);
    assert!(
        tr.batch.output_file_id.is_some(),
        "partially-cancelled batch with succeeded>0 must keep output_file_id"
    );
    assert_eq!(
        tr.results_path.as_deref(),
        Some("/v1/messages/batches/msgbatch_pc/results")
    );
}

#[test]
fn bedrock_job_name_percent_encoding_and_record_counts() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);

    let jsonl = concat!(
        r#"{"custom_id":"bed-1","method":"POST","url":"/v1/chat/completions","body":{"model":"anthropic.claude-3-5-sonnet-20241022-v2:0","messages":[{"role":"user","content":"Hi"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-bed", "bed.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-bed"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("upload");
    let mut sess = sess.expect("session");
    let bed_target = make_target(
        "bedrock",
        "anthropic.claude-3-5-sonnet-20241022-v2:0",
        "bedrock-main",
        r#"{"s3_input_prefix":"s3://bkt/in","s3_output_prefix":"s3://bkt/out","bedrock_role_arn":"arn:aws:iam::123456789012:role/BedrockBatch"}"#,
    );
    let ans = HostPlane::upstream(&mut sess, &mut buf, &bed_target).expect("stage");
    let (_, fbody) = extract_response(ans.records());
    let fobj: OpenAIFile = json::parse(&fbody).expect("OpenAIFile");
    let stores = extract_stores(ans.records());
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    let create_req = format!(
        r#"{{"input_file_id":"{}","endpoint":"/v1/chat/completions","completion_window":"24h"}}"#,
        fobj.id
    );
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let (sess, _) = plane
        .request(&mut buf, &req, create_req.as_bytes())
        .expect("create");
    let mut sess = sess.expect("session");
    let fbytes = stores.get(&file_key(&fobj.id)).expect("file rec");
    let lp1 = encode_lookup_hits(&[(&file_key(&fobj.id), fbytes)]);
    let ans_lp1 =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp1).expect("lp1");
    assert!(
        ans_lp1.records().flatten().any(|r| r.tag == pt::FORWARD),
        "Bedrock CreateBatchLookupFile must FORWARD directly after lp1"
    );
    assert!(
        ans_lp1.records().flatten().any(|r| r.tag == pt::WORK),
        "Bedrock CreateBatchLookupFile must emit WORK_OPEN after lp1"
    );
    assert!(
        !ans_lp1.records().flatten().any(|r| r.tag == pt::LOOKUP),
        "Bedrock CreateBatchLookupFile must NOT issue a chunk LOOKUP"
    );
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &bed_target).expect("up");
    let mut sent = Vec::new();
    for rec in up_ans.records().flatten() {
        if rec.tag == pt::UP_BODY {
            sent.extend_from_slice(rec.body);
        }
    }
    let payload: json::Value = json::parse(&sent).expect("bedrock payload");
    let job_name = payload
        .get("jobName")
        .and_then(json::Value::as_str)
        .expect("jobName");
    assert!(
        !job_name.contains('_'),
        "Bedrock jobName must not contain '_'"
    );
    assert!(job_name.len() <= 63);
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("head");
    let ans_done = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        br#"{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/xyz","status":"Submitted"}"#,
    )
    .expect("body");
    assert_eq!(extract_response(ans_done.records()).0, Some(200));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Verify percent-encoding of jobArn and record count / error_file_id / in_progress_at parsing
    let get_req = translate_get_batch(
        "bedrock",
        "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/xyz",
        &ProviderOptions::default(),
    )
    .expect("get req");
    assert_eq!(
        get_req.path,
        "/model-invocation-job/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Amodel-invocation-job%2Fxyz"
    );

    let tr_sub = translate_batch_response(
        "bedrock",
        &BatchResponseCtx {
            busbar_batch_id: "batch_bed_sub",
            input_file_id: "file-1",
            endpoint: "/v1/chat/completions",
            model: Some("claude"),
            completion_window: "24h",
            metadata: None,
            now_s: 1767000000,
        },
        br#"{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/sub","status":"Submitted","submitTime":"2026-12-28T00:00:00Z"}"#,
    )
    .expect("submitted");
    assert_eq!(tr_sub.batch.status, BatchStatus::Validating);
    assert_eq!(tr_sub.batch.in_progress_at, None);

    let tr_done = translate_batch_response(
        "bedrock",
        &BatchResponseCtx {
            busbar_batch_id: "batch_bed_done",
            input_file_id: "file-1",
            endpoint: "/v1/chat/completions",
            model: Some("claude"),
            completion_window: "24h",
            metadata: None,
            now_s: 1767000000,
        },
        br#"{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/done","status":"PartiallyCompleted","totalRecordCount":10,"successRecordCount":8,"errorRecordCount":2,"submitTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:00:00Z"}"#,
    )
    .expect("partially completed");
    assert_eq!(tr_done.batch.request_counts.total, 10);
    assert_eq!(tr_done.batch.request_counts.completed, 8);
    assert_eq!(tr_done.batch.request_counts.failed, 2);
    assert!(tr_done.batch.error_file_id.is_some());
}

#[test]
fn upstream_error_normalization_and_status_0_302_guards() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-err"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");

    let valid_jsonl = concat!(
        r#"{"custom_id":"e1","method":"POST","url":"/v1/chat/completions","body":{"model":"gemini-2.5-pro","messages":[{"role":"user","content":"Hi"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-err", "ok.jsonl", "batch", valid_jsonl.as_bytes());
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gem-main", "{}");

    // 1. Non-OpenAI 400 normalized to OpenAI ErrorResponse
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("req");
    let mut sess = sess.expect("session");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_HEAD,
        &encode_up_head(400),
    )
    .expect("head");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        br#"{"error":{"code":400,"message":"Gemini rejected payload","status":"INVALID_ARGUMENT"}}"#,
    )
    .expect("400 body");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("OpenAI ErrorResponse");
    assert_eq!(err.error.message, "Gemini rejected payload");
    assert_eq!(err.error.error_type, "invalid_request_error");
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. Upstream status 0 -> ATT_RETRY (never falls into 2xx)
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("req");
    let mut sess = sess.expect("session");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_END, b"").expect("end");
    assert!(ans.records().flatten().any(|r| r.tag == pt::ATTEMPT));
    assert_eq!(extract_response(ans.records()).0, None);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 3. Upstream status 302 -> ATT_RELAY + 502 ErrorResponse (never falls into 2xx)
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("req");
    let mut sess = sess.expect("session");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_HEAD,
        &encode_up_head(302),
    )
    .expect("head");
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_END, b"").expect("end");
    assert!(ans.records().flatten().any(|r| r.tag == pt::ATTEMPT));
    assert_eq!(extract_response(ans.records()).0, Some(502));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn wire_rfc3339_offsets_split_headers_body_and_settings_validation() {
    assert_eq!(
        parse_rfc3339_to_unix("2026-12-28T02:00:00+02:00"),
        parse_rfc3339_to_unix("2026-12-28T00:00:00Z")
    );
    assert_eq!(
        parse_rfc3339_to_unix("2026-12-28T00:00:00.123-05:00"),
        parse_rfc3339_to_unix("2026-12-28T05:00:00Z")
    );
    assert_eq!(parse_rfc3339_to_unix("2026-12-28T-1:00:00Z"), None);
    assert_eq!(parse_rfc3339_to_unix("2026-12-28T00:00:00+24:00"), None);

    // LF-only multipart headers followed by a body containing \r\n\r\n must split at \n\n.
    let raw_mp = concat!(
        "--b-lf\n",
        "Content-Disposition: form-data; name=\"purpose\"\n\n",
        "assistants\n",
        "--b-lf\n",
        "Content-Disposition: form-data; name=\"file\"; filename=\"\"\n\n",
        "line1\r\n\r\nline2\n",
        "--b-lf--\n"
    );
    let parsed = parse_file_upload("multipart/form-data; boundary=b-lf", raw_mp.as_bytes())
        .expect("LF headers with CRLFCRLF in body");
    assert_eq!(parsed.filename, "batch.jsonl");
    assert_eq!(parsed.purpose, "assistants");
    assert_eq!(parsed.content, b"line1\r\n\r\nline2");

    // Non-numeric or 0 expires_after[seconds] rejected.
    let bad_exp = concat!(
        "--b-exp\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nassistants\r\n",
        "--b-exp\r\nContent-Disposition: form-data; name=\"expires_after[seconds]\"\r\n\r\n0\r\n",
        "--b-exp\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.txt\"\r\n\r\nhi\r\n",
        "--b-exp--\r\n"
    );
    assert!(parse_file_upload("multipart/form-data; boundary=b-exp", bad_exp.as_bytes()).is_err());

    // Non-object models/pools in settings rejected.
    assert!(parse_settings(br#"{"models":[1,2]}"#).is_err());
    assert!(parse_settings(br#"{"pools":"bad"}"#).is_err());
}

struct FileRecSpec<'a> {
    id: &'a str,
    upstream_id: &'a str,
    upstream_name: &'a str,
    protocol: &'a str,
    purpose: &'a str,
    endpoint: &'a str,
    expires_at: Option<u64>,
    chunk_count: u32,
    bytes: u64,
    inline_only: bool,
    results_path: Option<&'a str>,
}

impl Default for FileRecSpec<'_> {
    fn default() -> Self {
        Self {
            id: "file-1",
            upstream_id: "file-1",
            upstream_name: "openai-primary",
            protocol: "openai",
            purpose: "batch",
            endpoint: "/v1/chat/completions",
            expires_at: None,
            chunk_count: 0,
            bytes: 100,
            inline_only: false,
            results_path: None,
        }
    }
}

fn make_file_rec_json(spec: FileRecSpec<'_>) -> Vec<u8> {
    let val = json::json!({
        "id": spec.id,
        "upstream_id": spec.upstream_id,
        "upstream_name": spec.upstream_name,
        "protocol": spec.protocol,
        "filename": "test.jsonl",
        "purpose": spec.purpose,
        "bytes": spec.bytes,
        "sha256_hex": "",
        "created_at": 1767000000u64,
        "expires_at": spec.expires_at,
        "item_count": 1u64,
        "primary_model": "gpt-4o-mini",
        "endpoint": spec.endpoint,
        "estimated_input_tokens": 10u64,
        "estimated_output_tokens": 10u64,
        "chunk_count": spec.chunk_count,
        "inline_only": spec.inline_only,
        "local_delete_only": false,
        "pii_findings": 0u32,
        "results_path": spec.results_path,
        "is_error_projection": false
    });
    json::to_vec(&val).expect("file rec json")
}

#[test]
fn r2_multipart_smuggling_purpose_enum_and_upstream_purpose_mismatch() {
    let body = build_multipart("b-ok", "a.jsonl", "batch", b"{}\n");
    assert!(
        parse_file_upload("multipart/form-data; boundary=bad boundary", &body).is_err(),
        "RFC 2046 boundary with space must be rejected"
    );
    assert!(
        parse_file_upload("multipart/form-data; boundary=\"b-ok", &body).is_err(),
        "mismatched quoted boundary must be rejected"
    );
    assert!(
        parse_file_upload(
            "multipart/form-data; boundary=b-ok; boundary=b-other",
            &body
        )
        .is_err(),
        "duplicate boundary parameter must be rejected"
    );

    let dup_purpose = concat!(
        "--b-dup\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n",
        "--b-dup\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nassistants\r\n",
        "--b-dup\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.jsonl\"\r\n\r\nhi\r\n",
        "--b-dup--\r\n"
    );
    assert!(
        parse_file_upload(
            "multipart/form-data; boundary=b-dup",
            dup_purpose.as_bytes()
        )
        .is_err(),
        "duplicate purpose part must be rejected"
    );

    let bogus_purpose = build_multipart("b-bogus", "a.txt", "bogus_purpose", b"hello");
    assert!(
        parse_file_upload("multipart/form-data; boundary=b-bogus", &bogus_purpose).is_err(),
        "purpose outside OpenAI upload enum must be rejected"
    );

    let parsed = parse_file_upload("multipart/form-data; boundary=b-ok", &body).expect("valid mp");
    let (ct, _) = busbar_plane_batch::wire::encode_multipart_upload(&parsed);
    assert!(
        !ct.contains("boundary=b-ok"),
        "re-encoded multipart upload must not reuse caller boundary"
    );

    // Upstream returning mismatched purpose must fail with 502.
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let jsonl = concat!(
        r#"{"custom_id":"p1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-pm", "pm.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-pm"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("req");
    let mut sess = sess.expect("session");
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_HEAD,
        &encode_up_head(200),
    )
    .expect("head");
    let mismatch = br#"{"id":"file-mm-1","object":"file","bytes":100,"created_at":1767000000,"filename":"pm.jsonl","purpose":"assistants","status":"processed"}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        mismatch,
    )
    .expect("body");
    assert_eq!(extract_response(ans.records()).0, Some(502));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r2_mixed_model_jsonl_and_unsafe_model_path_rejected() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-mm"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");

    let mixed = concat!(
        r#"{"custom_id":"m1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"a"}]}}"#,
        "\n",
        r#"{"custom_id":"m2","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o","messages":[{"role":"user","content":"b"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-mm", "mixed.jsonl", "batch", mixed.as_bytes());
    let (sess, ans) = plane.request(&mut buf, &req, &mp).expect("mixed req");
    assert_eq!(extract_response(ans.records()).0, Some(400));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    let unsafe_model = concat!(
        r#"{"custom_id":"u1","method":"POST","url":"/v1/chat/completions","body":{"model":"gemini-2.5-pro/../../evil","messages":[{"role":"user","content":"a"}]}}"#,
        "\n"
    );
    let mp_u = build_multipart("b-mm", "unsafe.jsonl", "batch", unsafe_model.as_bytes());
    let (sess, ans) = plane.request(&mut buf, &req, &mp_u).expect("unsafe req");
    assert_eq!(extract_response(ans.records()).0, Some(400));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn r2_projection_empty_messages_bypass_multimodal_incomplete_and_truncated_rewrite() {
    let bypass_items: [BatchInputLine; 1] = [json::parse_str(
        r#"{"custom_id":"by-1","method":"POST","url":"/v1/responses","body":{"model":"gpt-4o-mini","messages":[],"input":"secret prompt"}}"#,
    )
    .expect("parse")];
    let (proj, _) = build_conversation_projection(&bypass_items);
    let pv: json::Value = json::parse(&proj).expect("json");
    let msgs = pv
        .get("messages")
        .and_then(json::Value::as_array)
        .expect("msgs");
    assert_eq!(msgs.len(), 1, "empty messages array must not hide input");
    assert_eq!(
        msgs[0].get("content").and_then(json::Value::as_str),
        Some("secret prompt")
    );

    let tool_items: [BatchInputLine; 1] = [json::parse_str(
        r#"{"custom_id":"tc-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]}}"#,
    )
    .expect("parse")];
    let (_, tool_complete) = build_conversation_projection(&tool_items);
    assert!(
        !tool_complete,
        "tool_calls message must mark projection incomplete"
    );

    let mm_items: [BatchInputLine; 1] = [json::parse_str(
        r#"{"custom_id":"mm-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/x.png"}}]}]}}"#,
    )
    .expect("parse")];
    let (_, mm_complete) = build_conversation_projection(&mm_items);
    assert!(
        !mm_complete,
        "image_url content part must mark projection incomplete"
    );

    // Truncated >4 MiB rewrite must accept the projected prefix count (4 of 5 items).
    let big_text = "a".repeat(1_000_000);
    let mut big_items: Vec<BatchInputLine> = (0..5)
        .map(|i| {
            let line = json::json!({
                "custom_id": format!("big-{i}"),
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": big_text}]
                }
            });
            json::parse(&json::to_vec(&line).expect("enc")).expect("dec")
        })
        .collect();
    let (_, big_complete) = build_conversation_projection(&big_items);
    assert!(!big_complete);
    let rw_prefix = br#"{"messages":[{"role":"user","content":"r0"},{"role":"user","content":"r1"},{"role":"user","content":"r2"},{"role":"user","content":"r3"}]}"#;
    let rw_bytes = apply_conversation_rewrite(&mut big_items, rw_prefix)
        .expect("truncated >4 MiB rewrite covering projected prefix must succeed");
    assert!(String::from_utf8_lossy(&rw_bytes).contains("\"r3\""));
}

#[test]
fn r2_pii_screens_body_object_keys_and_create_batch_metadata() {
    let blocker = open_plane(br#"{"limits":{"pii_screening_mode":"block"}}"#);
    let mut buf = HostPlane::buffer();

    let key_pii_jsonl = concat!(
        r#"{"custom_id":"kp-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","metadata":{"alice@example.com":"val"},"messages":[{"role":"user","content":"clean"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-kp", "kp.jsonl", "batch", key_pii_jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-kp"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, ans) = blocker.request(&mut buf, &req, &mp).expect("key pii req");
    assert_eq!(extract_response(ans.records()).0, Some(400));
    assert!(has_audit(
        ans.records(),
        p::AUDIT_REJECTED,
        "batch.pii.blocked"
    ));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let meta_pii = br#"{"input_file_id":"file-1","endpoint":"/v1/chat/completions","completion_window":"24h","metadata":{"note":"123-45-6789"}}"#;
    let (sess, ans) = blocker
        .request(&mut buf, &req, meta_pii)
        .expect("meta pii req");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    assert!(has_audit(
        ans.records(),
        p::AUDIT_REJECTED,
        "batch.pii.blocked"
    ));
    let err: ErrorResponse = json::parse(&body).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("pii_policy_violation"));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn r2_core_and_upstream_p_error_handling() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();

    // P_LOOKUP | P_ERROR -> 503 store_unavailable
    let req = make_req(ROUTE_FILES_GET, 0, "GET", "/v1/files/file-1", "", &[], "");
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
    let mut sess = sess.expect("session");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_CORE,
        p::P_LOOKUP | p::P_ERROR,
        b"",
    )
    .expect("p_lookup p_error");
    assert_eq!(extract_response(ans.records()).0, Some(503));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Bare P_ERROR from core -> 503 store_unavailable
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
    let mut sess = sess.expect("session");
    let ans =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_ERROR, b"").expect("bare p_error");
    assert_eq!(extract_response(ans.records()).0, Some(503));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // P_WORK | P_ERROR -> work_open_failed 503
    let fjson = make_file_rec_json(FileRecSpec {
        id: "file-w1",
        upstream_id: "file-w1",
        ..FileRecSpec::default()
    });
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let body =
        br#"{"input_file_id":"file-w1","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, body).expect("create");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-w1"), &fjson)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_CORE,
        p::P_WORK | p::P_ERROR,
        b"",
    )
    .expect("p_work p_error");
    assert!(has_audit(
        ans.records(),
        p::AUDIT_REJECTED,
        "batch.work_open.failed"
    ));
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    assert_eq!(extract_response(up_ans.records()).0, Some(503));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Mid-stream P_ERROR | P_END after 200 P_HEAD -> ATT_RETRY (not 500 F_INTERNAL)
    let brec = json::to_vec(&json::json!({
        "id": "batch_pe_1",
        "upstream_id": "batch_pe_1",
        "upstream_name": "openai-primary",
        "protocol": "openai",
        "work_ref": null,
        "input_file_id": "file-1",
        "output_file_id": null,
        "error_file_id": null,
        "endpoint": "/v1/chat/completions",
        "model": "gpt-4o-mini",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("brec");
    let req = make_req(
        ROUTE_BATCHES_GET,
        0,
        "GET",
        "/v1/batches/batch_pe_1",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("get");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_pe_1"), &brec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_HEAD,
        &encode_up_head(200),
    )
    .expect("head");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_ERROR | p::P_END,
        b"",
    )
    .expect("upstream p_error must return Ok with ATT_RETRY");
    assert!(ans.records().flatten().any(|r| {
        r.tag == pt::ATTEMPT
            && r.pod_tail::<p::AttemptRec>()
                .is_ok_and(|(a, _)| a.verdict == p::ATT_RETRY)
    }));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r2_upstream_body_cap_overflow_returns_502_and_att_relay() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let fjson = make_file_rec_json(FileRecSpec {
        id: "file-ov-1",
        upstream_id: "file-ov-1",
        ..FileRecSpec::default()
    });
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let body = br#"{"input_file_id":"file-ov-1","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, body).expect("create");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-ov-1"), &fjson)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_HEAD,
        &encode_up_head(200),
    )
    .expect("head");
    let oversized = vec![b'x'; 5 * 1024 * 1024];
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        &oversized,
    )
    .expect("overflow must return 502 instead of F_INTERNAL");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(502));
    let err: ErrorResponse = json::parse(&rbody).expect("ErrorResponse");
    assert_eq!(
        err.error.code.as_deref(),
        Some("upstream_response_too_large")
    );
    assert!(ans.records().flatten().any(|r| {
        r.tag == pt::ATTEMPT
            && r.pod_tail::<p::AttemptRec>()
                .is_ok_and(|(a, _)| a.verdict == p::ATT_RELAY)
    }));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r2_rq_output_over_4mib_fails_closed_with_413() {
    let plane = open_plane(br#"{"limits":{"max_file_bytes":6291456}}"#);
    let mut buf = HostPlane::buffer();
    let fjson = make_file_rec_json(FileRecSpec {
        id: "file-big-out",
        upstream_id: "file-big-out",
        purpose: "batch_output",
        bytes: 0,
        ..FileRecSpec::default()
    });
    let req = make_req(
        ROUTE_FILES_CONTENT,
        p::RQ_OUTPUT,
        "GET",
        "/v1/files/file-big-out/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-big-out"), &fjson)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_HEAD,
        &encode_up_head(200),
    )
    .expect("head");
    let mut big = b"SECRET_UNSCREENED_SENTINEL ".to_vec();
    big.resize(4_500_000, b'z');
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        &big,
    )
    .expect("output gate limit");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(413));
    assert!(ans.records().flatten().any(|r| r.tag == pt::OUTPUT));
    assert!(has_audit(
        ans.records(),
        p::AUDIT_REJECTED,
        "file.content.output_gate_limit"
    ));
    assert!(!String::from_utf8_lossy(&rbody).contains("SECRET_UNSCREENED_SENTINEL"));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r2_batches_create_caps_body_and_input_file_id() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");

    let huge_body = vec![b' '; 65 * 1024];
    let (sess, ans) = plane.request(&mut buf, &req, &huge_body).expect("huge");
    assert_eq!(extract_response(ans.records()).0, Some(413));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    let long_id = "f".repeat(300);
    let bad_id_req = format!(
        r#"{{"input_file_id":"{long_id}","endpoint":"/v1/chat/completions","completion_window":"24h"}}"#
    );
    let (sess, ans) = plane
        .request(&mut buf, &req, bad_id_req.as_bytes())
        .expect("long id");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&body).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("invalid_file_id"));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn r2_list_files_filters_expired_and_missing_chunk_returns_404() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();

    let expired = make_file_rec_json(FileRecSpec {
        id: "file-exp",
        upstream_id: "file-exp",
        expires_at: Some(1),
        bytes: 10,
        ..FileRecSpec::default()
    });
    let active = make_file_rec_json(FileRecSpec {
        id: "file-act",
        upstream_id: "file-act",
        expires_at: Some(4_000_000_000),
        bytes: 10,
        ..FileRecSpec::default()
    });
    let req = make_req(ROUTE_FILES_LIST, 0, "GET", "/v1/files", "", &[], "");
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("list");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[
        (&file_key("file-exp"), &expired),
        (&file_key("file-act"), &active),
    ]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let listed: ListFilesResponse = json::parse(&body).expect("list");
    assert_eq!(listed.data.len(), 1);
    assert_eq!(listed.data[0].id, "file-act");
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Missing inline chunk returns 404 (not 500 F_INTERNAL)
    let inline_rec = make_file_rec_json(FileRecSpec {
        id: "file-miss-c",
        upstream_id: "file-miss-c",
        upstream_name: "anth-main",
        protocol: "anthropic",
        chunk_count: 2,
        bytes: 10,
        inline_only: true,
        ..FileRecSpec::default()
    });
    let req = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-miss-c/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("content");
    let mut sess = sess.expect("session");
    let lp1 = encode_lookup_hits(&[(&file_key("file-miss-c"), &inline_rec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp1).expect("lp1");
    let lp2 = encode_lookup_hits(&[(b"file_chunk:file-miss-c:0000", b"hello")]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp2)
        .expect("missing chunk must return 404 instead of F_INTERNAL");
    assert_eq!(extract_response(ans.records()).0, Some(404));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r2_gemini_upload_and_results_translation_and_missing_responses_file() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);

    // 1. Gemini UploadForward translates OpenAI JSONL -> Gemini JSONL
    let jsonl = concat!(
        r#"{"custom_id":"gem-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gemini-2.5-pro","messages":[{"role":"user","content":"Hi Gemini"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-gem2", "gem.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-gem2"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("upload");
    let mut sess = sess.expect("session");
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gemini-main", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("gem up");
    let mut sent = Vec::new();
    for rec in up_ans.records().flatten() {
        if rec.tag == pt::UP_BODY {
            sent.extend_from_slice(rec.body);
        }
    }
    let sent_str = String::from_utf8_lossy(&sent);
    assert!(
        sent_str.contains("\"key\":\"gem-1\"") && sent_str.contains("\"contents\""),
        "Gemini UploadForward must translate OpenAI JSONL to Gemini JSONL, got: {sent_str}"
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. Gemini FileContentUpstream translates Gemini JSONL -> OpenAI BatchRequestOutput
    let out_frec = make_file_rec_json(FileRecSpec {
        id: "file-out-gem",
        upstream_id: "batches/gem_job_1",
        upstream_name: "gemini-main",
        protocol: "gemini",
        purpose: "batch_output",
        bytes: 0,
        results_path: Some("files/gem_out_1"),
        ..FileRecSpec::default()
    });
    let req = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-out-gem/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("content");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-out-gem"), &out_frec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let gem_out = concat!(
        r#"{"key":"gem-1","response":{"responseId":"gr-1","modelVersion":"gemini-2.5-pro","candidates":[{"content":{"parts":[{"text":"Hello"},{"functionCall":{"name":"get_w","args":{"city":"NYC"}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":3}}}"#,
        "\n"
    );
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gem_out.as_bytes(),
    )
    .expect("body");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let line: json::Value = json::parse_str(std::str::from_utf8(&rbody).expect("utf8").trim())
        .expect("BatchRequestOutput JSON");
    assert_eq!(
        line.get("custom_id").and_then(json::Value::as_str),
        Some("gem-1")
    );
    assert_eq!(
        line.get("response")
            .and_then(|r| r.get("body"))
            .and_then(|b| b.get("created"))
            .and_then(json::Value::as_u64),
        Some(1767000000)
    );
    assert_eq!(
        line.get("response")
            .and_then(|r| r.get("body"))
            .and_then(|b| b.get("usage"))
            .and_then(|u| u.get("completion_tokens"))
            .and_then(json::Value::as_u64),
        Some(8)
    );
    assert!(line
        .get("response")
        .and_then(|r| r.get("body"))
        .and_then(|b| b.get("choices"))
        .and_then(json::Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("tool_calls"))
        .is_some_and(json::Value::is_array));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 3. Gemini completed batch without responsesFile must NOT fabricate output_file_id
    let no_file = translate_batch_response(
        "gemini",
        &BatchResponseCtx {
            busbar_batch_id: "batch_gem_nf",
            input_file_id: "file-1",
            endpoint: "/v1/chat/completions",
            model: Some("gemini-2.5-pro"),
            completion_window: "24h",
            metadata: None,
            now_s: 1767000000,
        },
        br#"{"name":"batches/gem_nf","metadata":{"state":"BATCH_STATE_SUCCEEDED"}}"#,
    )
    .expect("translate");
    assert!(no_file.batch.output_file_id.is_none());
}

#[test]
fn r2_gemini_and_bedrock_empty_200_cancel_transitions_to_cancelling() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);

    for (proto, up_id, up_name, cancel_body) in [
        ("gemini", "batches/gem_c1", "gem-main", &b"{}"[..]),
        (
            "bedrock",
            "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/c1",
            "bed-main",
            &b""[..],
        ),
    ] {
        let bid = format!("batch_cancel_{proto}");
        let brec = json::to_vec(&json::json!({
            "id": bid,
            "upstream_id": up_id,
            "upstream_name": up_name,
            "protocol": proto,
            "work_ref": null,
            "input_file_id": "file-1",
            "endpoint": "/v1/chat/completions",
            "model": "test-model",
            "completion_window": "24h",
            "status": "in_progress",
            "created_at": 1767000000u64,
            "request_counts": {"total": 2, "completed": 0, "failed": 0},
            "usage_settled": false
        }))
        .expect("brec");
        let path = format!("/v1/batches/{bid}/cancel");
        let req = make_req(ROUTE_BATCHES_CANCEL, 0, "POST", &path, "", &[], "");
        let (sess, _) = plane.request(&mut buf, &req, b"").expect("cancel");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&batch_key(&bid), &brec)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let target = make_target(proto, "test-model", up_name, "{}");
        let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            cancel_body,
        )
        .expect("empty 200 cancel must transition to cancelling");
        let (st, rbody) = extract_response(ans.records());
        assert_eq!(st, Some(200));
        let batch: Batch = json::parse(&rbody).expect("Batch");
        assert_eq!(batch.status, BatchStatus::Cancelling);
        assert!(batch.cancelling_at.is_some());
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }
}

#[test]
fn r2_anthropic_recovery_settles_real_tokens_and_results_fields() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let brec = json::to_vec(&json::json!({
        "id": "batch_anth_rec",
        "upstream_id": "msgbatch_r2",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "work_ref": "wk_anth_1",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "claude-sonnet-4-20250514",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("brec");

    let req = make_req(
        ROUTE_RECOVERY,
        p::RQ_RECOVERY,
        "GET",
        "/_internal/batches/recover",
        "batch_id=batch_anth_rec",
        &[],
        "wk_anth_1",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("recover");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_anth_rec"), &brec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ended = br#"{"id":"msgbatch_r2","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","ended_at":"2026-12-28T01:00:00Z","results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_r2/results"}"#;
    let ans1 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        ended,
    )
    .expect("ended");
    assert!(
        !ans1.records().flatten().any(|r| r.tag == pt::RUN_USAGE),
        "Anthropic recovery must defer RUN_USAGE until results JSONL is fetched"
    );
    assert!(
        ans1.records().flatten().any(|r| r.tag == pt::UP_NEW),
        "Anthropic recovery must open follow-up UP_NEW exchange to fetch results_url"
    );

    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd2");
    let results = concat!(
        r#"{"custom_id":"a1","result":{"type":"succeeded","message":{"id":"msg_r2","model":"claude-sonnet-4-20250514","content":[{"type":"tool_use","id":"tu_1","name":"lookup","input":{"q":"x"}}],"stop_reason":"tool_use","usage":{"input_tokens":10,"cache_read_input_tokens":20,"cache_creation_input_tokens":30,"output_tokens":15}}}}"#,
        "\n"
    );
    let ans2 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        results.as_bytes(),
    )
    .expect("results");
    assert!(ans2.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    assert!(ans2.records().flatten().any(|r| r.tag == pt::FINISH));
    let mut ledgers = BTreeMap::new();
    for rec in ans2.records().flatten() {
        if rec.tag == rtag::LEDGER {
            if let Ok(l) = decode_ledger_row(rec.body) {
                ledgers.insert(l.thing.to_owned(), l.total_micros);
            }
        }
    }
    assert_eq!(ledgers.get("input").copied(), Some(10 * 1_000_000));
    assert_eq!(ledgers.get("cache_read").copied(), Some(20 * 1_000_000));
    assert_eq!(ledgers.get("cache_write").copied(), Some(30 * 1_000_000));
    assert_eq!(ledgers.get("output").copied(), Some(15 * 1_000_000));
    assert_eq!(ledgers.get("batch_requests").copied(), Some(1_000_000));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r2_anthropic_and_gemini_endpoints_responses_fidelity_and_gemini_metadata() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();

    // 1. Refuse /v1/embeddings on Anthropic and Gemini locally before WORK_OPEN / chunk lookup
    for (proto, up_name, _model) in [
        ("anthropic", "anth-main", "claude-sonnet-4-20250514"),
        ("gemini", "gem-main", "gemini-2.5-pro"),
    ] {
        let fjson = make_file_rec_json(FileRecSpec {
            id: "file-emb",
            upstream_id: "file-emb",
            upstream_name: up_name,
            protocol: proto,
            endpoint: "/v1/embeddings",
            chunk_count: 1,
            bytes: 64,
            inline_only: true,
            ..FileRecSpec::default()
        });
        let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
        let body = br#"{"input_file_id":"file-emb","endpoint":"/v1/embeddings","completion_window":"24h"}"#;
        let (sess, _) = plane.request(&mut buf, &req, body).expect("create");
        let mut sess = sess.expect("session");
        let lp1 = encode_lookup_hits(&[(&file_key("file-emb"), &fjson)]);
        let ans =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp1).expect("lp1");
        let (st, rbody) = extract_response(ans.records());
        assert_eq!(
            st,
            Some(400),
            "{proto} must return HTTP 400 for /v1/embeddings before WORK_OPEN"
        );
        let err: ErrorResponse = json::parse(&rbody).expect("err");
        assert_eq!(err.error.code.as_deref(), Some("unsupported_endpoint"));
        assert!(!ans.records().flatten().any(|r| r.tag == pt::WORK));
        assert!(!ans.records().flatten().any(|r| r.tag == pt::FORWARD));
        assert!(!ans.records().flatten().any(|r| r.tag == pt::LOOKUP));
        let _ = HostPlane::end(sess, &mut buf);
    }

    // 2. /v1/responses instructions + input array + max_output_tokens preserved on Anthropic & Gemini
    let resp_jsonl = concat!(
        r#"{"custom_id":"r1","method":"POST","url":"/v1/responses","body":{"model":"claude-sonnet-4-20250514","instructions":"Sys.","input":[{"role":"developer","content":"Dev."},{"role":"user","content":"Hi"}],"max_output_tokens":321}}"#,
        "\n"
    );
    let fjson = make_file_rec_json(FileRecSpec {
        id: "file-resp-r2",
        upstream_id: "file-resp-r2",
        upstream_name: "anth-main",
        protocol: "anthropic",
        endpoint: "/v1/responses",
        chunk_count: 1,
        bytes: resp_jsonl.len() as u64,
        inline_only: true,
        ..FileRecSpec::default()
    });
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let body =
        br#"{"input_file_id":"file-resp-r2","endpoint":"/v1/responses","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, body).expect("create");
    let mut sess = sess.expect("session");
    let lp1 = encode_lookup_hits(&[(&file_key("file-resp-r2"), &fjson)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp1).expect("lp1");
    let lp2 = encode_lookup_hits(&[(b"file_chunk:file-resp-r2:0000", resp_jsonl.as_bytes())]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp2).expect("lp2");
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("anth up");
    let mut sent = Vec::new();
    for rec in up_ans.records().flatten() {
        if rec.tag == pt::UP_BODY {
            sent.extend_from_slice(rec.body);
        }
    }
    let sv: json::Value = json::parse(&sent).expect("anth json");
    let params = sv
        .get("requests")
        .and_then(json::Value::as_array)
        .and_then(|a| a.first())
        .and_then(|r| r.get("params"))
        .expect("params");
    assert_eq!(
        params.get("max_tokens").and_then(json::Value::as_u64),
        Some(321)
    );
    assert_eq!(
        params.get("system").and_then(json::Value::as_str),
        Some("Sys.\n\nDev.")
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Gemini /v1/responses inline fidelity
    let (sess, _) = plane.request(&mut buf, &req, body).expect("create gem");
    let mut sess = sess.expect("session");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp1).expect("lp1");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp2).expect("lp2");
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gem-main", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("gem up");
    let mut sent = Vec::new();
    for rec in up_ans.records().flatten() {
        if rec.tag == pt::UP_BODY {
            sent.extend_from_slice(rec.body);
        }
    }
    let gv: json::Value = json::parse(&sent).expect("gem json");
    let greq = gv
        .get("batch")
        .and_then(|b| b.get("input_config"))
        .and_then(|c| c.get("requests"))
        .and_then(|r| r.get("requests"))
        .and_then(json::Value::as_array)
        .and_then(|a| a.first())
        .and_then(|r| r.get("request"))
        .expect("gem req");
    assert_eq!(
        greq.get("generationConfig")
            .and_then(|g| g.get("maxOutputTokens"))
            .and_then(json::Value::as_u64),
        Some(321)
    );
    assert!(greq.get("system_instruction").is_some());
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 3. Gemini top-level batchStats/createTime/endTime + thoughtsTokenCount
    let tr = translate_batch_response(
        "gemini",
        &BatchResponseCtx {
            busbar_batch_id: "batch_gem_tl",
            input_file_id: "file-1",
            endpoint: "/v1/chat/completions",
            model: Some("gemini-2.5-pro"),
            completion_window: "24h",
            metadata: None,
            now_s: 1767000000,
        },
        br#"{"name":"batches/gem_tl","state":"BATCH_STATE_SUCCEEDED","createTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:00:00Z","batchStats":{"requestCount":"4","successfulRequestCount":"4","failedRequestCount":"0"},"response":{"responsesFile":"files/gem_out_tl"},"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":20,"thoughtsTokenCount":7}}"#,
    )
    .expect("gem top level");
    assert_eq!(tr.batch.request_counts.total, 4);
    assert_eq!(
        tr.batch.created_at,
        parse_rfc3339_to_unix("2026-12-28T00:00:00Z").expect("ts")
    );
    let usage = tr.batch.usage.expect("usage");
    assert_eq!(usage.output_tokens, 27);
    assert_eq!(usage.output_tokens_details.reasoning_tokens, 7);
    assert_eq!(usage.total_tokens, 37);
}

#[test]
fn r2_settings_and_provider_options_strictness() {
    assert!(ProviderOptions::parse(r#"{"anthropic_version":null}"#).is_err());
    assert!(ProviderOptions::parse(r#"{"gemini_api_version":"v1beta/../admin"}"#).is_err());
    assert!(ProviderOptions::parse(r#"{"s3_input_prefix":"https://not-s3/in"}"#).is_err());
    assert!(ProviderOptions::parse(r#"{"bedrock_role_arn":"not-an-arn-at-all"}"#).is_err());
    assert!(ProviderOptions::parse(r#"{"batch_discount_percent":101}"#).is_err());

    assert!(parse_settings(br#"{"models":{"m1":"not_an_object"}}"#).is_err());
    assert!(parse_settings(br#"{"pools":{"p1":42}}"#).is_err());
    assert!(parse_settings(br#"{"limits":null}"#).is_err());
    assert!(parse_settings(br#"{"limits":{"max_file_bytes":null}}"#).is_err());
}

#[test]
fn r2_malformed_2xx_502_refusal_429_framing_headroom_bedrock_decline_and_monotonic_poll() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);

    // 1. Malformed 2xx upstream JSON -> 502 + ATT_RELAY (not 500 F_INTERNAL)
    let fjson = make_file_rec_json(FileRecSpec {
        id: "file-bad2",
        upstream_id: "file-bad2",
        ..FileRecSpec::default()
    });
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let cbody = br#"{"input_file_id":"file-bad2","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, cbody).expect("create");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-bad2"), &fjson)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        b"not-json",
    )
    .expect("malformed 2xx must return 502");
    assert_eq!(extract_response(ans.records()).0, Some(502));
    assert!(ans.records().flatten().any(|r| r.tag == pt::ATTEMPT));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. render_refusal 429 with code 0 -> rate_limit_error
    let mut arg = Reply::new();
    arg.put_pod_tail(
        pt::REFUSAL,
        &p::RefusalRec {
            status: 429,
            code: 0,
        },
        b"slow down",
    )
    .expect("fit");
    let ans = plane
        .render(&mut buf, &req, p::RENDER_REFUSAL, arg.as_bytes())
        .expect("render");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(429));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.error_type, "rate_limit_error");
    assert_eq!(err.error.code.as_deref(), Some("rate_limit_exceeded"));

    // 3. max_file_bytes multipart framing headroom & 413 on redacted overflow
    let small_plane = open_plane(br#"{"limits":{"max_file_bytes":1024}}"#);
    let prefix = r#"{"custom_id":"h1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":""#;
    let suffix = r#""}]}}"#;
    let pad = "x".repeat(1000 - prefix.len() - suffix.len() - 1);
    let content = format!("{prefix}{pad}{suffix}\n");
    assert!(content.len() <= 1024);
    let mp = build_multipart("b-hd", "hd.jsonl", "batch", content.as_bytes());
    assert!(mp.len() > 1024);
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-hd"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, ans) = small_plane
        .request(&mut buf, &ureq, &mp)
        .expect("headroom upload");
    assert!(
        ans.records().flatten().any(|r| r.tag == pt::FORWARD),
        "framing overhead past max_file_bytes must be accepted when file content fits"
    );
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    let redact_plane =
        open_plane(br#"{"limits":{"max_file_bytes":1024,"pii_screening_mode":"redact"}}"#);
    let emails = ["a@b.co"; 20].join(" ");
    let pad2 = "x".repeat(930 - prefix.len() - suffix.len() - emails.len() - 2);
    let rcontent = format!("{prefix}{emails} {pad2}{suffix}\n");
    assert!(rcontent.len() <= 1024);
    let mp_r = build_multipart("b-hd", "rd.jsonl", "batch", rcontent.as_bytes());
    let (sess, ans) = redact_plane
        .request(&mut buf, &ureq, &mp_r)
        .expect("redact overflow");
    assert_eq!(extract_response(ans.records()).0, Some(413));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // 4. Bedrock missing provider options -> ATT_DECLINE (not 400 R_INVALID)
    let bed_file = make_file_rec_json(FileRecSpec {
        id: "file-bed-cfg",
        upstream_id: "file-bed-cfg",
        upstream_name: "bed-main",
        protocol: "bedrock",
        inline_only: true,
        ..FileRecSpec::default()
    });
    let bbody = br#"{"input_file_id":"file-bed-cfg","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, bbody).expect("create");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-bed-cfg"), &bed_file)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let bed_target = make_target("bedrock", "claude", "bed-main", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &bed_target)
        .expect("missing Bedrock config must emit ATT_DECLINE");
    assert!(up_ans.records().flatten().any(|r| {
        r.tag == pt::ATTEMPT
            && r.pod_tail::<p::AttemptRec>()
                .is_ok_and(|(a, _)| a.verdict == p::ATT_DECLINE)
    }));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 5. GetBatchUpstream monotonic non-regression against prev
    let prev_brec = json::to_vec(&json::json!({
        "id": "batch_mono",
        "upstream_id": "batch_mono_up",
        "upstream_name": "openai-primary",
        "protocol": "openai",
        "work_ref": null,
        "input_file_id": "file-1",
        "output_file_id": "file-out-keep",
        "error_file_id": null,
        "endpoint": "/v1/chat/completions",
        "model": "gpt-4o-mini",
        "completion_window": "24h",
        "status": "completed",
        "created_at": 1767000000u64,
        "completed_at": 1767000090u64,
        "request_counts": {"total": 5, "completed": 5, "failed": 0},
        "usage_settled": false
    }))
    .expect("prev");
    let greq = make_req(
        ROUTE_BATCHES_GET,
        0,
        "GET",
        "/v1/batches/batch_mono",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &greq, b"").expect("get");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_mono"), &prev_brec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let regressed = br#"{"id":"batch_mono_up","object":"batch","endpoint":"/v1/chat/completions","errors":null,"input_file_id":"file-1","completion_window":"24h","status":"in_progress","output_file_id":null,"error_file_id":null,"created_at":1767000000,"in_progress_at":1767000010,"expires_at":1767086400,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":0,"completed":0,"failed":0},"metadata":null}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        regressed,
    )
    .expect("poll");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let batch: Batch = json::parse(&rbody).expect("Batch");
    assert_eq!(batch.status, BatchStatus::Completed);
    assert_eq!(batch.output_file_id.as_deref(), Some("file-out-keep"));
    assert_eq!(batch.request_counts.total, 5);
    assert_eq!(batch.completed_at, Some(1767000090));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r2_cov_work_open_errors_upstream_statuses_exhausted_and_decline() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let fjson = make_file_rec_json(FileRecSpec {
        id: "file-cov-1",
        upstream_id: "file-cov-1",
        ..FileRecSpec::default()
    });
    let cbody = br#"{"input_file_id":"file-cov-1","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");

    // WORK_OPEN status != 0 -> 503 work_open_failed
    {
        let (sess, _) = plane.request(&mut buf, &req, cbody).expect("create");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&file_key("file-cov-1"), &fjson)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let mut reply = Reply::new();
        let head = p::WorkAns {
            check: 1,
            status: 1,
            state: 0,
            _r: 0,
        };
        reply.put_pod(pt::WORK_ANS, &head).expect("fit");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_CORE,
            p::P_WORK,
            reply.as_bytes(),
        )
        .expect("work err");
        assert!(has_audit(
            ans.records(),
            p::AUDIT_REJECTED,
            "batch.work_open.failed"
        ));
        let up_ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
        let (st, rbody) = extract_response(up_ans.records());
        assert_eq!(st, Some(503));
        let err: ErrorResponse = json::parse(&rbody).expect("err");
        assert_eq!(err.error.code.as_deref(), Some("work_open_failed"));
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    // WORK_OPEN status == 0 with missing WkRef -> 503 work_open_failed
    {
        let (sess, _) = plane.request(&mut buf, &req, cbody).expect("create");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&file_key("file-cov-1"), &fjson)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let mut reply = Reply::new();
        let head = p::WorkAns {
            check: 1,
            status: 0,
            state: p::WORK_LIVE,
            _r: 0,
        };
        reply
            .put_pod_nested(pt::WORK_ANS, &head, |_| Ok(()))
            .expect("fit");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_CORE,
            p::P_WORK,
            reply.as_bytes(),
        )
        .expect("work empty ref");
        assert!(has_audit(
            ans.records(),
            p::AUDIT_REJECTED,
            "batch.work_open.failed"
        ));
        let up_ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
        assert_eq!(extract_response(up_ans.records()).0, Some(503));
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    // 429, 503, 401, 403 -> exact decoded AttemptRec verdict + class
    for (status, want_verdict, want_class) in [
        (429, p::ATT_RETRY, p::FC_RATE_LIMIT),
        (503, p::ATT_RETRY, p::FC_SERVER),
        (401, p::ATT_HARD, p::FC_AUTH),
        (403, p::ATT_HARD, p::FC_AUTH),
    ] {
        let (sess, _) = plane.request(&mut buf, &req, cbody).expect("create");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&file_key("file-cov-1"), &fjson)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
        let _ = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_HEAD,
            &encode_up_head(status),
        )
        .expect("head");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            b"ignored",
        )
        .expect("body");
        let rec = ans
            .records()
            .flatten()
            .find_map(|r| (r.tag == pt::ATTEMPT).then(|| r.pod_tail::<p::AttemptRec>().ok()))
            .flatten()
            .expect("AttemptRec");
        assert_eq!(rec.0.verdict, want_verdict, "status {status}");
        assert_eq!(rec.0.class, want_class, "status {status}");
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    // P_EXHAUSTED -> OpenAI error envelope with refusal status
    {
        let (sess, _) = plane.request(&mut buf, &req, cbody).expect("create");
        let mut sess = sess.expect("session");
        let mut ex = Reply::new();
        ex.put_pod_tail(
            pt::REFUSAL,
            &p::RefusalRec {
                status: 429,
                code: 0,
            },
            b"all providers throttled",
        )
        .expect("fit");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_CORE,
            p::P_EXHAUSTED,
            ex.as_bytes(),
        )
        .expect("exhausted");
        let (st, rbody) = extract_response(ans.records());
        assert_eq!(st, Some(429));
        let err: ErrorResponse = json::parse(&rbody).expect("err");
        assert_eq!(err.error.error_type, "rate_limit_error");
        assert_eq!(err.error.message, "all providers throttled");
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    // Unsupported target protocol -> ATT_DECLINE + FC_RETRY_ELSEWHERE
    {
        let (sess, _) = plane.request(&mut buf, &req, cbody).expect("create");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&file_key("file-cov-1"), &fjson)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let unknown_target = make_target("unknownproto", "m1", "u1", "{}");
        let ans = HostPlane::upstream(&mut sess, &mut buf, &unknown_target).expect("decline");
        let rec = ans
            .records()
            .flatten()
            .find_map(|r| (r.tag == pt::ATTEMPT).then(|| r.pod_tail::<p::AttemptRec>().ok()))
            .flatten()
            .expect("AttemptRec");
        assert_eq!(rec.0.verdict, p::ATT_DECLINE);
        assert_eq!(rec.0.class, p::FC_RETRY_ELSEWHERE);
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }
}

#[test]
fn r2_cov_path_id_guards_expired_files_get_delete_and_bedrock_501() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();

    // Path traversal / injection / control chars / oversized IDs -> 400
    let long_seg = format!("/v1/files/{}", "a".repeat(260));
    for (route, method, path) in [
        (ROUTE_FILES_GET, "GET", "/v1/files/.."),
        (ROUTE_FILES_DELETE, "DELETE", "/v1/files/bad%2fid"),
        (ROUTE_FILES_CONTENT, "GET", "/v1/files/has space/content"),
        (ROUTE_BATCHES_GET, "GET", "/v1/batches/bad\x01id"),
        (ROUTE_BATCHES_CANCEL, "POST", "/v1/batches/a?b/cancel"),
        (ROUTE_FILES_GET, "GET", long_seg.as_str()),
    ] {
        let req = make_req(route, 0, method, path, "", &[], "");
        let (sess, ans) = plane.request(&mut buf, &req, b"").expect("bad id");
        assert_eq!(extract_response(ans.records()).0, Some(400), "path={path}");
        if let Some(s) = sess {
            let _ = HostPlane::end(s, &mut buf);
        }
    }

    // Expired file returns 404 on Get / Content / Create
    let expired = make_file_rec_json(FileRecSpec {
        id: "file-gone",
        upstream_id: "file-gone",
        expires_at: Some(1),
        ..FileRecSpec::default()
    });
    let lp = encode_lookup_hits(&[(&file_key("file-gone"), &expired)]);
    for (route, method, path, body) in [
        (ROUTE_FILES_GET, "GET", "/v1/files/file-gone", &b""[..]),
        (
            ROUTE_FILES_CONTENT,
            "GET",
            "/v1/files/file-gone/content",
            &b""[..],
        ),
        (
            ROUTE_BATCHES_CREATE,
            "POST",
            "/v1/batches",
            &br#"{"input_file_id":"file-gone","endpoint":"/v1/chat/completions","completion_window":"24h"}"#[..],
        ),
    ] {
        let req = make_req(route, 0, method, path, "", &[], "");
        let (sess, _) = plane.request(&mut buf, &req, body).expect("req");
        let mut sess = sess.expect("session");
        let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        assert_eq!(extract_response(ans.records()).0, Some(404));
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    // ROUTE_FILES_GET 200 on active file
    let active = make_file_rec_json(FileRecSpec {
        id: "file-live",
        upstream_id: "file-live",
        expires_at: Some(4_000_000_000),
        bytes: 42,
        ..FileRecSpec::default()
    });
    let req = make_req(
        ROUTE_FILES_GET,
        0,
        "GET",
        "/v1/files/file-live",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("get");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-live"), &active)]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let fobj: OpenAIFile = json::parse(&rbody).expect("OpenAIFile");
    assert_eq!(fobj.id, "file-live");
    assert_eq!(fobj.bytes, Some(42));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Local inline delete removes file:<id> BEFORE file_chunk:<id>:*
    let inline = make_file_rec_json(FileRecSpec {
        id: "file-inl-del",
        upstream_id: "file-inl-del",
        upstream_name: "anth-main",
        protocol: "anthropic",
        chunk_count: 2,
        bytes: 20,
        inline_only: true,
        ..FileRecSpec::default()
    });
    let req = make_req(
        ROUTE_FILES_DELETE,
        0,
        "DELETE",
        "/v1/files/file-inl-del",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("del");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-inl-del"), &inline)]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let (st, _) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let deleted_keys: Vec<Vec<u8>> = ans
        .records()
        .flatten()
        .filter_map(|r| {
            if r.tag != pt::DELETE {
                return None;
            }
            r.pod_tail::<U32Rec>().ok().map(|(_, k)| k.to_vec())
        })
        .collect();
    assert_eq!(
        deleted_keys,
        vec![
            file_key("file-inl-del"),
            b"file_chunk:file-inl-del:0000".to_vec(),
            b"file_chunk:file-inl-del:0001".to_vec(),
        ]
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Bedrock GET /v1/files/{id}/content -> 501 bedrock_s3_output_only
    let bed_out = make_file_rec_json(FileRecSpec {
        id: "file-bed-out",
        upstream_id: "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/j1",
        upstream_name: "bed-main",
        protocol: "bedrock",
        purpose: "batch_output",
        bytes: 0,
        ..FileRecSpec::default()
    });
    let req = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-bed-out/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("content");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-bed-out"), &bed_out)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let bed_target = make_target("bedrock", "claude", "bed-main", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &bed_target).expect("501");
    let (st, rbody) = extract_response(up_ans.records());
    assert_eq!(st, Some(501));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("bedrock_s3_output_only"));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r2_cov_pagination_cancel_idempotency_and_pii_detectors() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();

    // ListFiles multi-record asc/desc, purpose filter, after, limit, has_more
    let mk_file = |id: &str, purpose: &str, created_at: u64| -> Vec<u8> {
        json::to_vec(&json::json!({
            "id": id,
            "upstream_id": id,
            "upstream_name": "openai-primary",
            "protocol": "openai",
            "filename": "f.jsonl",
            "purpose": purpose,
            "bytes": 10u64,
            "sha256_hex": "",
            "created_at": created_at,
            "item_count": 1u64,
            "chunk_count": 0u32,
            "inline_only": false,
            "local_delete_only": false,
            "pii_findings": 0u32,
            "is_error_projection": false
        }))
        .expect("file")
    };
    let f1 = mk_file("file-1", "batch", 100);
    let f2 = mk_file("file-2", "batch", 200);
    let f3 = mk_file("file-3", "assistants", 300);
    let f4 = mk_file("file-4", "batch", 400);
    let fhits = encode_lookup_hits(&[
        (&file_key("file-1"), &f1),
        (&file_key("file-2"), &f2),
        (&file_key("file-3"), &f3),
        (&file_key("file-4"), &f4),
    ]);
    let req = make_req(
        ROUTE_FILES_LIST,
        0,
        "GET",
        "/v1/files",
        "purpose=batch&order=asc&after=file-1&limit=1",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("list");
    let mut sess = sess.expect("session");
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &fhits).expect("lp");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let listed: ListFilesResponse = json::parse(&rbody).expect("list");
    assert!(listed.has_more);
    assert_eq!(listed.data.len(), 1);
    assert_eq!(listed.data[0].id, "file-2");
    assert_eq!(listed.first_id, "file-2");
    assert_eq!(listed.last_id, "file-2");
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // ListBatches multi-record desc, after, limit, has_more
    let mk_batch = |id: &str, created_at: u64, status: &str, settled: bool| -> Vec<u8> {
        json::to_vec(&json::json!({
            "id": id,
            "upstream_id": id,
            "upstream_name": "openai-primary",
            "protocol": "openai",
            "input_file_id": "file-1",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "status": status,
            "created_at": created_at,
            "request_counts": {"total": 1, "completed": 0, "failed": 0},
            "usage_settled": settled
        }))
        .expect("batch")
    };
    let b1 = mk_batch("batch_1", 100, "in_progress", false);
    let b2 = mk_batch("batch_2", 200, "in_progress", false);
    let b3 = mk_batch("batch_3", 300, "completed", true);
    let bhits = encode_lookup_hits(&[
        (&batch_key("batch_1"), &b1),
        (&batch_key("batch_2"), &b2),
        (&batch_key("batch_3"), &b3),
    ]);
    let req = make_req(
        ROUTE_BATCHES_LIST,
        0,
        "GET",
        "/v1/batches",
        "after=batch_3&limit=1",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("list");
    let mut sess = sess.expect("session");
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &bhits).expect("lp");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let blist: ListBatchesResponse = json::parse(&rbody).expect("list");
    assert!(blist.has_more);
    assert_eq!(blist.data.len(), 1);
    assert_eq!(blist.first_id.as_deref(), Some("batch_2"));
    assert_eq!(blist.last_id.as_deref(), Some("batch_2"));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Second-poll idempotency when terminal && usage_settled -> 200 without FORWARD
    let req = make_req(
        ROUTE_BATCHES_GET,
        0,
        "GET",
        "/v1/batches/batch_3",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("get");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_3"), &b3)]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    assert_eq!(extract_response(ans.records()).0, Some(200));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::FORWARD));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Terminal cancel -> 409 batch_already_terminal
    let req = make_req(
        ROUTE_BATCHES_CANCEL,
        0,
        "POST",
        "/v1/batches/batch_3/cancel",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("cancel");
    let mut sess = sess.expect("session");
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(409));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("batch_already_terminal"));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // OpenAI & Anthropic cancel 200
    let head = encode_up_head(200);
    for (proto, up_id, up_name, resp_body) in [
        (
            "openai",
            "batch_oai_c",
            "openai-primary",
            &br#"{"id":"batch_oai_c","object":"batch","endpoint":"/v1/chat/completions","errors":null,"input_file_id":"file-1","completion_window":"24h","status":"cancelling","output_file_id":null,"error_file_id":null,"created_at":1767000000,"in_progress_at":1767000010,"expires_at":1767086400,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":1767000020,"cancelled_at":null,"request_counts":{"total":1,"completed":0,"failed":0},"metadata":null}"#[..],
        ),
        (
            "anthropic",
            "msgbatch_c1",
            "anth-main",
            &br#"{"id":"msgbatch_c1","processing_status":"canceling","request_counts":{"processing":1,"succeeded":0,"errored":0,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","cancel_initiated_at":"2026-12-28T00:10:00Z"}"#[..],
        ),
    ] {
        let bid = format!("batch_c_{proto}");
        let rec = json::to_vec(&json::json!({
            "id": bid,
            "upstream_id": up_id,
            "upstream_name": up_name,
            "protocol": proto,
            "input_file_id": "file-1",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "status": "in_progress",
            "created_at": 1767000000u64,
            "request_counts": {"total": 1, "completed": 0, "failed": 0},
            "usage_settled": false
        }))
        .expect("rec");
        let path = format!("/v1/batches/{bid}/cancel");
        let req = make_req(ROUTE_BATCHES_CANCEL, 0, "POST", &path, "", &[], "");
        let (sess, _) = plane.request(&mut buf, &req, b"").expect("cancel");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&batch_key(&bid), &rec)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let target = make_target(proto, "test-model", up_name, "{}");
        let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            resp_body,
        )
        .expect("cancel resp");
        let (st, rbody) = extract_response(ans.records());
        assert_eq!(st, Some(200));
        let batch: Batch = json::parse(&rbody).expect("Batch");
        assert_eq!(batch.status, BatchStatus::Cancelling);
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    // Dynamic low-entropy synthetic tokens for PII detectors (never literal secret prefixes).
    let fake_tok = format!("{}-{}", "sk", "a".repeat(20));
    let fake_aws = format!("{}{}", "AKIA", "A".repeat(16));
    let fake_pan = format!("{}{}{}{}", "4111", "1111", "1111", "1111");
    let jsonl = format!(
        r#"{{"custom_id":"p1","method":"POST","url":"/v1/chat/completions","body":{{"model":"gpt-4o-mini","messages":[{{"role":"user","content":"k={fake_tok} aws={fake_aws} pan={fake_pan}"}}]}}}}"#
    ) + "\n";
    let mp = build_multipart("b-det", "det.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-det"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");

    // Audit mode allows FORWARD and emits batch.pii.audited
    let auditor = open_plane(br#"{"limits":{"pii_screening_mode":"audit"}}"#);
    let (sess, ans) = auditor.request(&mut buf, &ureq, &mp).expect("audit");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FORWARD));
    assert!(has_audit(
        ans.records(),
        p::AUDIT_APPLIED,
        "batch.pii.audited"
    ));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // Off mode allows FORWARD without PII audit rows
    let off = open_plane(br#"{"limits":{"pii_screening_mode":"off"}}"#);
    let (sess, ans) = off.request(&mut buf, &ureq, &mp).expect("off");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FORWARD));
    assert!(!has_audit(
        ans.records(),
        p::AUDIT_APPLIED,
        "batch.pii.audited"
    ));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // Redact mode masks all three detectors
    let redactor = open_plane(br#"{"limits":{"pii_screening_mode":"redact"}}"#);
    let (sess, ans) = redactor.request(&mut buf, &ureq, &mp).expect("redact");
    assert!(has_audit(
        ans.records(),
        p::AUDIT_APPLIED,
        "batch.pii.redacted"
    ));
    let mut sess = sess.expect("session");
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let mut sent = Vec::new();
    for rec in up_ans.records().flatten() {
        if rec.tag == pt::UP_BODY {
            sent.extend_from_slice(rec.body);
        }
    }
    let sent_str = String::from_utf8_lossy(&sent);
    assert!(sent_str.contains("[REDACTED:API_KEY]"));
    assert!(sent_str.contains("[REDACTED:AWS_KEY]"));
    assert!(sent_str.contains("[REDACTED:PAN]"));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    let clean_jsonl = concat!(
        r#"{"custom_id":"c1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}"#,
        "\n"
    );
    let analysis =
        analyze_batch_jsonl(clean_jsonl.as_bytes(), &Limits::default()).expect("analyze");
    assert_eq!(analysis.item_count, 1);
    assert_eq!(analysis.items.len(), 1);
}

type CommitPuts = (Vec<(Vec<u8>, u32)>, BTreeMap<Vec<u8>, Vec<u8>>);

fn extract_commit_puts(recs: Records<'_>) -> CommitPuts {
    let mut preds = Vec::new();
    let mut puts = BTreeMap::new();
    for rec in recs.flatten() {
        if rec.tag != pt::COMMIT {
            continue;
        }
        let Ok((_head, tail)) = rec.pod_tail::<p::CommitRec>() else {
            continue;
        };
        for op in Records::new(tail).flatten() {
            match op.tag {
                rtag::REC_PRED => {
                    if let Ok((pr, ptail)) = op.pod_tail::<RecPredRec>() {
                        if let Some((k, _)) = ptail.split_at_checked(pr.key_len as usize) {
                            preds.push((k.to_vec(), pr.flags));
                        }
                    }
                }
                rtag::REC_PUT => {
                    if let Ok((put, ptail)) = op.pod_tail::<RecPutRec>() {
                        if let Some((k, v)) = ptail.split_at_checked(put.key_len as usize) {
                            puts.insert(k.to_vec(), v.to_vec());
                        }
                    }
                }
                _ => {}
            }
        }
    }
    (preds, puts)
}

fn apply_stores_and_commits(store: &mut BTreeMap<Vec<u8>, Vec<u8>>, recs: Records<'_>) {
    store.extend(extract_stores(recs));
    let (preds, puts) = extract_commit_puts(recs);
    let ok = preds.iter().all(|(k, flags)| {
        if flags & commit::PRED_MASK == commit::PRED_PRESENT {
            store.contains_key(k)
        } else {
            true
        }
    });
    if ok {
        store.extend(puts);
    }
}

#[test]
fn r3_red_anthropic_usage_settlement_no_split_brain() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let ended_rf = br#"{"id":"msgbatch_rf","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","ended_at":"2026-12-28T01:00:00Z","results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_rf/results"}"#;
    let results_line = concat!(
        r#"{"custom_id":"a1","result":{"type":"succeeded","message":{"id":"msg_sb","model":"claude-sonnet-4-20250514","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5}}}}"#,
        "\n"
    );

    // 1. Recovery-first: ROUTE_RECOVERY settles batch + output file so later download emits zero RUN_USAGE.
    let mut store: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let brec_rf = json::to_vec(&json::json!({
        "id": "batch_anth_rf",
        "upstream_id": "msgbatch_rf",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "work_ref": "wk_rf_1",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "claude-sonnet-4-20250514",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("brec_rf");
    store.insert(batch_key("batch_anth_rf"), brec_rf.clone());

    let rreq = make_req(
        ROUTE_RECOVERY,
        p::RQ_RECOVERY,
        "GET",
        "/_internal/batches/recover",
        "batch_id=batch_anth_rf",
        &[],
        "wk_rf_1",
    );
    let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("recover");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_anth_rf"), &brec_rf)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans1 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        ended_rf,
    )
    .expect("ended");
    apply_stores_and_commits(&mut store, ans1.records());
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd2");
    let ans2 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        results_line.as_bytes(),
    )
    .expect("results");
    assert!(ans2.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    apply_stores_and_commits(&mut store, ans2.records());
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    let out_id = "file-out-batch_anth_rf";
    let creq = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-out-batch_anth_rf/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &creq, b"").expect("content");
    let mut sess = sess.expect("session");
    let fval = store.get(&file_key(out_id)).expect("out file stored");
    let lp_f = encode_lookup_hits(&[(&file_key(out_id), fval)]);
    let ans_f =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f).expect("lp_f");
    assert!(
        ans_f.records().flatten().any(|r| r.tag == pt::LOOKUP),
        "stale file:<out_id> after recovery must look up batch:<id>"
    );
    let bval = store
        .get(&batch_key("batch_anth_rf"))
        .expect("batch stored");
    let lp_b = encode_lookup_hits(&[(&batch_key("batch_anth_rf"), bval)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_b).expect("lp_b");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_dl = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        results_line.as_bytes(),
    )
    .expect("dl");
    let (st_dl, body_dl) = extract_response(ans_dl.records());
    assert_eq!(st_dl, Some(200), "post-recovery download must return 200");
    assert!(
        !body_dl.is_empty(),
        "post-recovery download body must be non-empty"
    );
    assert!(
        !ans_dl.records().flatten().any(|r| r.tag == pt::RUN_USAGE),
        "download after recovery must not emit a second RUN_USAGE"
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. Download-first: GET batch registers output file, then GET content settles batch:<id>.
    let mut store2: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let brec_df = json::to_vec(&json::json!({
        "id": "batch_anth_df",
        "upstream_id": "msgbatch_df",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "work_ref": "wk_df_1",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "claude-sonnet-4-20250514",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("brec_df");
    store2.insert(batch_key("batch_anth_df"), brec_df.clone());
    let ended_df = br#"{"id":"msgbatch_df","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","ended_at":"2026-12-28T01:00:00Z","results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_df/results"}"#;

    let greq = make_req(
        ROUTE_BATCHES_GET,
        0,
        "GET",
        "/v1/batches/batch_anth_df",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &greq, b"").expect("get");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_anth_df"), &brec_df)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_g = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        ended_df,
    )
    .expect("get body");
    apply_stores_and_commits(&mut store2, ans_g.records());
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    let out_df = "file-out-batch_anth_df";
    let creq2 = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-out-batch_anth_df/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &creq2, b"").expect("content2");
    let mut sess = sess.expect("session");
    let fval2 = store2.get(&file_key(out_df)).expect("out df stored");
    let lp_f2 = encode_lookup_hits(&[(&file_key(out_df), fval2)]);
    let ans_f2 =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f2).expect("lp_f2");
    if ans_f2.records().flatten().any(|r| r.tag == pt::LOOKUP) {
        let bval2 = store2
            .get(&batch_key("batch_anth_df"))
            .expect("batch df stored");
        let lp_b2 = encode_lookup_hits(&[(&batch_key("batch_anth_df"), bval2)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_b2)
            .expect("lp_b2");
    }
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_dl2 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        results_line.as_bytes(),
    )
    .expect("dl2");
    assert!(ans_dl2.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    apply_stores_and_commits(&mut store2, ans_dl2.records());
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    let settled_brec: BatchRecord =
        json::parse(store2.get(&batch_key("batch_anth_df")).expect("batch df"))
            .expect("parse BatchRecord");
    assert!(
        settled_brec.usage_settled,
        "download-first must mark batch:<id> usage_settled=true"
    );
    assert!(
        settled_brec.usage.is_some(),
        "download-first must persist aggregated usage on batch:<id>"
    );
}

#[test]
fn r3_red_monotonic_non_terminal_and_terminal_timestamps_and_noop_store() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");

    // A. Non-terminal Cancelling must not regress to InProgress or lose cancelling_at / counts.
    let prev_c = json::to_vec(&json::json!({
        "id": "batch_nt",
        "upstream_id": "batch_nt_up",
        "upstream_name": "openai-primary",
        "protocol": "openai",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "gpt-4o-mini",
        "completion_window": "24h",
        "status": "cancelling",
        "created_at": 1767000000u64,
        "in_progress_at": 1767000010u64,
        "expires_at": 1767086400u64,
        "cancelling_at": 1767000050u64,
        "request_counts": {"total": 5, "completed": 2, "failed": 1},
        "usage_settled": false
    }))
    .expect("prev_c");
    let greq = make_req(
        ROUTE_BATCHES_GET,
        0,
        "GET",
        "/v1/batches/batch_nt",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &greq, b"").expect("get");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_nt"), &prev_c)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let reg_nt = br#"{"id":"batch_nt_up","object":"batch","endpoint":"/v1/chat/completions","model":"gpt-4o-mini","errors":null,"input_file_id":"file-1","completion_window":"24h","status":"in_progress","output_file_id":null,"error_file_id":null,"created_at":1767000000,"in_progress_at":1767000010,"expires_at":1767086400,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":5,"completed":1,"failed":0},"metadata":null}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        reg_nt,
    )
    .expect("nt poll");
    let (_, body) = extract_response(ans.records());
    let b: Batch = json::parse(&body).expect("Batch");
    assert_eq!(b.status, BatchStatus::Cancelling);
    assert_eq!(b.cancelling_at, Some(1767000050));
    assert_eq!(b.request_counts.completed, 2);
    assert_eq!(b.request_counts.failed, 1);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // B. Terminal Completed must not absorb conflicting failed_at from a stale Failed response.
    let prev_done = json::to_vec(&json::json!({
        "id": "batch_term",
        "upstream_id": "batch_term_up",
        "upstream_name": "openai-primary",
        "protocol": "openai",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "gpt-4o-mini",
        "completion_window": "24h",
        "status": "completed",
        "created_at": 1767000000u64,
        "in_progress_at": 1767000010u64,
        "expires_at": 1767086400u64,
        "completed_at": 1767000090u64,
        "request_counts": {"total": 5, "completed": 5, "failed": 0},
        "usage_settled": false
    }))
    .expect("prev_done");
    let greq2 = make_req(
        ROUTE_BATCHES_GET,
        0,
        "GET",
        "/v1/batches/batch_term",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &greq2, b"").expect("get2");
    let mut sess = sess.expect("session");
    let lp2 = encode_lookup_hits(&[(&batch_key("batch_term"), &prev_done)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp2).expect("lp2");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let conflict = br#"{"id":"batch_term_up","object":"batch","endpoint":"/v1/chat/completions","model":"gpt-4o-mini","errors":null,"input_file_id":"file-1","completion_window":"24h","status":"failed","output_file_id":null,"error_file_id":null,"created_at":1767000000,"in_progress_at":1767000010,"expires_at":1767086400,"finalizing_at":null,"completed_at":null,"failed_at":1767000099,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":5,"completed":5,"failed":0},"metadata":null}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        conflict,
    )
    .expect("conflict poll");
    let (_, body) = extract_response(ans.records());
    let b: Batch = json::parse(&body).expect("Batch");
    assert_eq!(b.status, BatchStatus::Completed);
    assert_eq!(b.completed_at, Some(1767000090));
    assert_eq!(b.failed_at, None);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // C. Unchanged poll (updated == prev) must skip redundant pt::STORE.
    let prev_same = json::to_vec(&json::json!({
        "id": "batch_same",
        "upstream_id": "batch_same_up",
        "upstream_name": "openai-primary",
        "protocol": "openai",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "gpt-4o-mini",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "in_progress_at": 1767000010u64,
        "expires_at": 1767086400u64,
        "request_counts": {"total": 5, "completed": 2, "failed": 0},
        "usage_settled": false
    }))
    .expect("prev_same");
    let greq3 = make_req(
        ROUTE_BATCHES_GET,
        0,
        "GET",
        "/v1/batches/batch_same",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &greq3, b"").expect("get3");
    let mut sess = sess.expect("session");
    let lp3 = encode_lookup_hits(&[(&batch_key("batch_same"), &prev_same)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp3).expect("lp3");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let same_resp = br#"{"id":"batch_same_up","object":"batch","endpoint":"/v1/chat/completions","model":"gpt-4o-mini","errors":null,"input_file_id":"file-1","completion_window":"24h","status":"in_progress","output_file_id":null,"error_file_id":null,"created_at":1767000000,"in_progress_at":1767000010,"expires_at":1767086400,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":5,"completed":2,"failed":0},"metadata":null}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        same_resp,
    )
    .expect("same poll");
    let (st_same, _) = extract_response(ans.records());
    assert_eq!(st_same, Some(200), "unchanged poll must return 200");
    assert!(
        !extract_stores(ans.records()).contains_key(&batch_key("batch_same")),
        "unchanged poll must not emit redundant STORE"
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r3_red_file_content_update_uses_conditional_commit_no_resurrection() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let fjson = make_file_rec_json(FileRecSpec {
        id: "file-out-1",
        upstream_id: "file-out-1",
        purpose: "batch_output",
        bytes: 0,
        ..FileRecSpec::default()
    });
    let req = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-out-1/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-out-1"), &fjson)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        b"{\"id\":\"r1\"}\n",
    )
    .expect("body");
    assert!(
        !extract_stores(ans.records()).contains_key(&file_key("file-out-1")),
        "FileContentUpstream must not emit unconditional STORE for file:<id>"
    );
    let (preds, puts) = extract_commit_puts(ans.records());
    assert!(
        preds.iter().any(|(k, flags)| k == &file_key("file-out-1")
            && *flags == (commit::REC_CALLER | commit::PRED_PRESENT)),
        "FileContentUpstream must guard file:<id> update with REC_CALLER | PRED_PRESENT"
    );
    assert!(puts.contains_key(&file_key("file-out-1")));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r3_red_gemini_uploaded_file_content_not_translated_as_results() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gemini-main", "{}");

    // 1. purpose=user_data plain text returned verbatim
    let ud_rec = make_file_rec_json(FileRecSpec {
        id: "file-gem-ud",
        upstream_id: "files/gem_ud_1",
        upstream_name: "gemini-main",
        protocol: "gemini",
        purpose: "user_data",
        ..FileRecSpec::default()
    });
    let req = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-gem-ud/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-gem-ud"), &ud_rec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        b"hello plain text",
    )
    .expect("body");
    let (st, body) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    assert_eq!(body, b"hello plain text");
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. purpose=batch request JSONL returned verbatim
    let batch_rec = make_file_rec_json(FileRecSpec {
        id: "file-gem-in",
        upstream_id: "files/gem_in_raw",
        upstream_name: "gemini-main",
        protocol: "gemini",
        purpose: "batch",
        ..FileRecSpec::default()
    });
    let raw_req_jsonl =
        br#"{"key":"r1","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}}"#;
    let req2 = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-gem-in/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req2, b"").expect("req2");
    let mut sess = sess.expect("session");
    let lp2 = encode_lookup_hits(&[(&file_key("file-gem-in"), &batch_rec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp2).expect("lp2");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans2 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        raw_req_jsonl,
    )
    .expect("body2");
    let (st2, body2) = extract_response(ans2.records());
    assert_eq!(st2, Some(200));
    assert_eq!(body2, raw_req_jsonl);
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r3_red_memory_amplification_caps_and_kmp_linear_time() {
    let small_plane = open_plane(br#"{"limits":{"max_file_bytes":1024}}"#);
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-amp"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gem-main", "{}");

    // 1. Gemini upload with non-object messages: [0,0,...] must not amplify output past 1024 bytes.
    let zeros = ["0"; 200].join(",");
    let amp_jsonl = format!(
        r#"{{"custom_id":"z1","method":"POST","url":"/v1/chat/completions","body":{{"model":"gemini-2.5-pro","messages":[{zeros}]}}}}"#
    ) + "\n";
    assert!(amp_jsonl.len() <= 1024);
    let mp = build_multipart("b-amp", "amp.jsonl", "batch", amp_jsonl.as_bytes());
    let (sess, _) = small_plane.request(&mut buf, &ureq, &mp).expect("amp req");
    let mut sess = sess.expect("session");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("gem up");
    let mut sent = Vec::new();
    for rec in up_ans.records().flatten() {
        if rec.tag == pt::UP_BODY {
            sent.extend_from_slice(rec.body);
        }
    }
    assert!(
        !sent.is_empty() && sent.len() <= 1024,
        "Gemini translation must forward bounded UP_BODY ignoring non-object messages (got {} bytes)",
        sent.len()
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. Results translation expanding beyond max_file_bytes (1024) must fail with 502.
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let anth_out_rec = make_file_rec_json(FileRecSpec {
        id: "file-anth-amp",
        upstream_id: "msgbatch_amp",
        upstream_name: "anth-main",
        protocol: "anthropic",
        purpose: "batch_output",
        bytes: 0,
        results_path: Some("/v1/messages/batches/msgbatch_amp/results"),
        ..FileRecSpec::default()
    });
    let mut anth_lines = String::new();
    for i in 0..6 {
        anth_lines.push_str(&format!(
            r#"{{"custom_id":"k{i}","result":{{"type":"succeeded","message":{{"content":[{{"type":"text","text":"x"}}],"usage":{{"input_tokens":1,"output_tokens":1}}}}}}}}"#
        ));
        anth_lines.push('\n');
    }
    assert!(anth_lines.len() <= 1024);
    let creq = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-anth-amp/content",
        "",
        &[],
        "",
    );
    let (sess, _) = small_plane.request(&mut buf, &creq, b"").expect("anth amp");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-anth-amp"), &anth_out_rec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        anth_lines.as_bytes(),
    )
    .expect("anth body");
    assert_eq!(extract_response(ans.records()).0, Some(502));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 3. RQ_OUTPUT Anthropic download expanding > MAX_PROJECTION_BYTES returns 413 without RUN_USAGE.
    let big_plane = open_plane(br#"{"limits":{"max_file_bytes":8388608}}"#);
    let gate_rec = json::to_vec(&json::json!({
        "id": "file-anth-gate",
        "upstream_id": "msgbatch_gate",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "filename": "out.jsonl",
        "purpose": "batch_output",
        "bytes": 0u64,
        "sha256_hex": "",
        "created_at": 1767000000u64,
        "item_count": 2000u64,
        "primary_model": "claude-sonnet-4-20250514",
        "endpoint": "/v1/chat/completions",
        "estimated_input_tokens": 0u64,
        "estimated_output_tokens": 0u64,
        "chunk_count": 0u32,
        "inline_only": false,
        "local_delete_only": true,
        "pii_findings": 0u32,
        "results_path": "/v1/messages/batches/msgbatch_gate/results",
        "is_error_projection": false,
        "work_ref": "wk_gate_1",
        "usage_settled": false
    }))
    .expect("gate_rec");
    let pad = "a".repeat(2000);
    let mut big_anth = String::new();
    for i in 0..2000 {
        big_anth.push_str(&format!(
            r#"{{"custom_id":"k{i}","result":{{"type":"succeeded","message":{{"id":"m","model":"c","content":[{{"type":"text","text":"{pad}"}}],"stop_reason":"end_turn","usage":{{"input_tokens":1,"output_tokens":1}}}}}}}}"#
        ));
        big_anth.push('\n');
    }
    assert!(big_anth.len() > MAX_PROJECTION_BYTES);
    let greq = make_req(
        ROUTE_FILES_CONTENT,
        p::RQ_OUTPUT,
        "GET",
        "/v1/files/file-anth-gate/content",
        "",
        &[],
        "",
    );
    let (sess, _) = big_plane.request(&mut buf, &greq, b"").expect("gate req");
    let mut sess = sess.expect("session");
    let lp_g = encode_lookup_hits(&[(&file_key("file-anth-gate"), &gate_rec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_g).expect("lp_g");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_g = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        big_anth.as_bytes(),
    )
    .expect("gate body");
    assert_eq!(extract_response(ans_g.records()).0, Some(413));
    assert!(ans_g.records().flatten().any(|r| r.tag == pt::OUTPUT));
    assert!(
        !ans_g.records().flatten().any(|r| r.tag == pt::RUN_USAGE),
        "413 output gate overflow must not emit RUN_USAGE"
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r3_red_strict_anthropic_gemini_results_and_gemini_lro_errors() {
    assert!(
        translate_anthropic_results_jsonl(
            br#"{"type":"error","error":{"message":"expired"}}
"#,
            "claude",
        )
        .is_err(),
        "Anthropic error envelope without custom_id/result must fail"
    );
    assert!(
        translate_anthropic_results_jsonl(
            br#"{"custom_id":"r1","result":{"type":"succeeded"}}
"#,
            "claude",
        )
        .is_err(),
        "Anthropic succeeded result without message must fail"
    );
    assert!(
        translate_gemini_results_jsonl(b"{}\n", "gemini").is_err(),
        "empty Gemini result line must fail"
    );

    let ctx = BatchResponseCtx {
        busbar_batch_id: "batch_gem_err",
        input_file_id: "file-1",
        endpoint: "/v1/chat/completions",
        model: Some("gemini-2.5-pro"),
        completion_window: "24h",
        metadata: None,
        now_s: 1767000000,
    };
    let lro_err = translate_batch_response(
        "gemini",
        &ctx,
        br#"{"name":"batches/g1","done":true,"error":{"code":3,"message":"bad input"}}"#,
    )
    .expect("gemini lro error");
    assert_eq!(lro_err.batch.status, BatchStatus::Failed);
    assert!(lro_err.batch.errors.is_some());

    let partial = translate_batch_response(
        "gemini",
        &ctx,
        br#"{"name":"batches/g2","metadata":{"state":"BATCH_STATE_PARTIALLY_SUCCEEDED"}}"#,
    )
    .expect("gemini partial");
    assert_eq!(partial.batch.status, BatchStatus::Completed);

    assert!(
        translate_batch_response(
            "gemini",
            &ctx,
            br#"{"name":"batches/g3","metadata":{"state":"BATCH_STATE_MYSTERY"}}"#,
        )
        .is_err(),
        "unknown Gemini state must fail instead of returning InProgress"
    );
}

#[test]
fn r3_red_security_jsonl_bypass_custom_id_pii_and_expiration_validation() {
    let extra_key = br#"{"custom_id":"c1","method":"POST","url":"/v1/chat/completions","extra":"123-45-6789","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}
"#;
    assert!(
        analyze_batch_jsonl(extra_key, &Limits::default()).is_err(),
        "unknown top-level JSONL field must be rejected"
    );

    let dup_key = br#"{"custom_id":"c1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","model":"evil-model","messages":[{"role":"user","content":"hi"}]}}
"#;
    assert!(
        analyze_batch_jsonl(dup_key, &Limits::default()).is_err(),
        "duplicate JSON keys inside body must be rejected"
    );

    let block_limits = Limits {
        pii_screening_mode: PiiMode::Block,
        ..Limits::default()
    };
    let cid_pii = br#"{"custom_id":"alice@example.com","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}
"#;
    assert!(
        analyze_batch_jsonl(cid_pii, &block_limits).is_err(),
        "email in custom_id must be blocked under PiiMode::Block"
    );

    let bad_exp = concat!(
        "--b-exp2\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n",
        "--b-exp2\r\nContent-Disposition: form-data; name=\"expires_after[anchor]\"\r\n\r\nnever\r\n",
        "--b-exp2\r\nContent-Disposition: form-data; name=\"expires_after[seconds]\"\r\n\r\n10\r\n",
        "--b-exp2\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.jsonl\"\r\n\r\n{}\r\n",
        "--b-exp2--\r\n"
    );
    assert!(
        parse_file_upload("multipart/form-data; boundary=b-exp2", bad_exp.as_bytes()).is_err(),
        "invalid expires_after anchor/seconds must be rejected"
    );

    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let bad_out_exp = br#"{"input_file_id":"file-1","endpoint":"/v1/chat/completions","completion_window":"24h","output_expires_after":{"anchor":"bad","seconds":0}}"#;
    let (sess, ans) = plane
        .request(&mut buf, &req, bad_out_exp)
        .expect("bad output_expires_after");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.param.as_deref(), Some("output_expires_after"));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn r3_red_path_and_url_injection_hardening() {
    let ctx = BatchResponseCtx {
        busbar_batch_id: "batch_inj",
        input_file_id: "file-1",
        endpoint: "/v1/chat/completions",
        model: Some("test"),
        completion_window: "24h",
        metadata: None,
        now_s: 1767000000,
    };
    assert!(
        translate_batch_response(
            "openai",
            &ctx,
            br#"{"id":".","object":"batch","endpoint":"/v1/chat/completions","errors":null,"input_file_id":"file-1","completion_window":"24h","status":"validating","output_file_id":null,"error_file_id":null,"created_at":1,"in_progress_at":null,"expires_at":null,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":0,"completed":0,"failed":0},"metadata":null}"#,
        )
        .is_err(),
        "id == '.' must be rejected"
    );
    assert!(
        translate_batch_response(
            "gemini",
            &ctx,
            br#"{"name":"batches/%2e%2e/x","metadata":{"state":"BATCH_STATE_RUNNING"}}"#,
        )
        .is_err(),
        "percent-encoded Gemini batch name must be rejected"
    );
    let gem_bad_file = translate_batch_response(
        "gemini",
        &ctx,
        br#"{"name":"batches/ok1","metadata":{"state":"BATCH_STATE_SUCCEEDED"},"response":{"responsesFile":"files/%2e%2e"}}"#,
    )
    .expect("gem bad file");
    assert!(gem_bad_file.batch.output_file_id.is_none());
    assert!(gem_bad_file.results_path.is_none());

    let anth_trav = translate_batch_response(
        "anthropic",
        &ctx,
        br#"{"id":"msgbatch_ok","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":0,"expired":0},"results_url":"https://api.anthropic.com/v1/messages/batches/%2e%2e/keys#frag"}"#,
    )
    .expect("anth trav");
    assert_eq!(
        anth_trav.results_path.as_deref(),
        Some("/v1/messages/batches/msgbatch_ok/results")
    );

    let item: BatchInputLine = json::parse_str(
        r#"{"custom_id":"g1","method":"POST","url":"/v1/chat/completions","body":{"model":"gemini-2.5-pro:generateContent","messages":[{"role":"user","content":"hi"}]}}"#,
    )
    .expect("item");
    let opts = ProviderOptions::default();
    let res = translate_create_batch(&CreateBatchInput {
        protocol: "gemini",
        busbar_batch_id: "batch_g",
        model: "gemini-2.5-pro:generateContent",
        endpoint: "/v1/chat/completions",
        input_file_id: "file-1",
        upstream_file_id: "",
        completion_window: "24h",
        metadata: None,
        output_expires_after: None,
        items: &[item],
        opts: &opts,
    });
    assert!(matches!(res, Err(TranslateError::Invalid(_))));
}

#[test]
fn r3_red_endpoint_aware_results_and_anthropic_create_validation() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);

    for (proto, up_name, ep, want_obj, raw_res) in [
        (
            "anthropic",
            "anth-main",
            "/v1/completions",
            "text_completion",
            concat!(
                r#"{"custom_id":"c1","result":{"type":"succeeded","message":{"id":"m1","model":"claude","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":2,"output_tokens":3}}}}"#,
                "\n"
            ),
        ),
        (
            "gemini",
            "gem-main",
            "/v1/responses",
            "response",
            concat!(
                r#"{"key":"g1","response":{"responseId":"r1","modelVersion":"gemini-2.5-pro","candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":3}}}"#,
                "\n"
            ),
        ),
    ] {
        let fid = format!("file-out-ep-{proto}");
        let frec = json::to_vec(&json::json!({
            "id": fid,
            "upstream_id": if proto == "gemini" { "batches/g1" } else { "msgbatch_1" },
            "upstream_name": up_name,
            "protocol": proto,
            "filename": "out.jsonl",
            "purpose": "batch_output",
            "bytes": 0u64,
            "sha256_hex": "",
            "created_at": 1767000000u64,
            "item_count": 1u64,
            "primary_model": "test-model",
            "endpoint": ep,
            "estimated_input_tokens": 0u64,
            "estimated_output_tokens": 0u64,
            "chunk_count": 0u32,
            "inline_only": false,
            "local_delete_only": true,
            "pii_findings": 0u32,
            "results_path": if proto == "gemini" { "files/g_out" } else { "/v1/messages/batches/msgbatch_1/results" },
            "is_error_projection": false,
            "usage_settled": true
        }))
        .expect("frec");
        let path = format!("/v1/files/{fid}/content");
        let req = make_req(ROUTE_FILES_CONTENT, 0, "GET", &path, "", &[], "");
        let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&file_key(&fid), &frec)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let target = make_target(proto, "test-model", up_name, "{}");
        let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            raw_res.as_bytes(),
        )
        .expect("body");
        let (st, rbody) = extract_response(ans.records());
        assert_eq!(st, Some(200));
        let line: json::Value =
            json::parse_str(std::str::from_utf8(&rbody).expect("utf8").trim()).expect("json");
        assert_eq!(
            line.get("response")
                .and_then(|r| r.get("body"))
                .and_then(|b| b.get("object"))
                .and_then(json::Value::as_str),
            Some(want_obj),
            "{proto} {ep} must emit object={want_obj}"
        );
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    let opts = ProviderOptions::default();
    let bad_cid: BatchInputLine = json::parse_str(
        r#"{"custom_id":"bad.id:1","method":"POST","url":"/v1/chat/completions","body":{"model":"claude","messages":[{"role":"user","content":"hi"}]}}"#,
    )
    .expect("bad_cid");
    assert!(matches!(
        translate_create_batch(&CreateBatchInput {
            protocol: "anthropic",
            busbar_batch_id: "batch_a1",
            model: "claude",
            endpoint: "/v1/chat/completions",
            input_file_id: "file-1",
            upstream_file_id: "",
            completion_window: "24h",
            metadata: None,
            output_expires_after: None,
            items: &[bad_cid],
            opts: &opts,
        }),
        Err(TranslateError::Invalid(_))
    ));

    let merge_item: BatchInputLine = json::parse_str(
        r#"{"custom_id":"ok_1","method":"POST","url":"/v1/chat/completions","body":{"model":"claude","messages":[{"role":"user","content":"step1"},{"role":"tool","content":"result1"}]}}"#,
    )
    .expect("merge_item");
    let tr = translate_create_batch(&CreateBatchInput {
        protocol: "anthropic",
        busbar_batch_id: "batch_a2",
        model: "claude",
        endpoint: "/v1/chat/completions",
        input_file_id: "file-1",
        upstream_file_id: "",
        completion_window: "24h",
        metadata: None,
        output_expires_after: None,
        items: &[merge_item],
        opts: &opts,
    })
    .expect("merged anthropic request");
    let val: json::Value = json::parse(&tr.body).expect("json");
    let msgs = val
        .get("requests")
        .and_then(json::Value::as_array)
        .and_then(|a| a.first())
        .and_then(|r| r.get("params"))
        .and_then(|p| p.get("messages"))
        .and_then(json::Value::as_array)
        .expect("messages");
    assert_eq!(msgs.len(), 1);
    assert_eq!(
        msgs[0].get("content").and_then(json::Value::as_str),
        Some("step1\n\nresult1")
    );
}

#[test]
fn r3_red_delete_file_4xx_body_deleted_false_expiry_and_404_cleanup() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");

    // 1. Upstream 409 preserves real OpenAI error message.
    let f_live = make_file_rec_json(FileRecSpec {
        id: "file-del-409",
        upstream_id: "file-del-409",
        ..FileRecSpec::default()
    });
    let dreq = make_req(
        ROUTE_FILES_DELETE,
        0,
        "DELETE",
        "/v1/files/file-del-409",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &dreq, b"").expect("del");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-del-409"), &f_live)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_HEAD,
        &encode_up_head(409),
    )
    .expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        br#"{"error":{"message":"file is attached to active batch","type":"invalid_request_error","param":null,"code":"file_in_use"}}"#,
    )
    .expect("409 body");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(409));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.message, "file is attached to active batch");
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. OpenAI 200 deleted: false skips local pt::DELETE and returns deleted: false.
    let f_df = make_file_rec_json(FileRecSpec {
        id: "file-del-f",
        upstream_id: "file-del-f",
        ..FileRecSpec::default()
    });
    let dreq2 = make_req(
        ROUTE_FILES_DELETE,
        0,
        "DELETE",
        "/v1/files/file-del-f",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &dreq2, b"").expect("del2");
    let mut sess = sess.expect("session");
    let lp2 = encode_lookup_hits(&[(&file_key("file-del-f"), &f_df)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp2).expect("lp2");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_HEAD,
        &encode_up_head(200),
    )
    .expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        br#"{"id":"file-del-f","object":"file","deleted":false}"#,
    )
    .expect("del false");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let resp: DeleteFileResponse = json::parse(&rbody).expect("del resp");
    assert!(!resp.deleted);
    assert!(!ans.records().flatten().any(|r| r.tag == pt::DELETE));
    assert!(has_audit(ans.records(), p::AUDIT_REJECTED, "file.delete"));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 3. Expired FileRecord on DELETE returns 404 and cleans up locally.
    let f_exp = make_file_rec_json(FileRecSpec {
        id: "file-del-exp",
        upstream_id: "file-del-exp",
        expires_at: Some(1),
        ..FileRecSpec::default()
    });
    let dreq3 = make_req(
        ROUTE_FILES_DELETE,
        0,
        "DELETE",
        "/v1/files/file-del-exp",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &dreq3, b"").expect("del3");
    let mut sess = sess.expect("session");
    let lp3 = encode_lookup_hits(&[(&file_key("file-del-exp"), &f_exp)]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp3).expect("lp3");
    assert_eq!(extract_response(ans.records()).0, Some(404));
    assert!(ans.records().flatten().any(|r| r.tag == pt::DELETE));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 4. Upstream 404 on DELETE removes stale local record.
    let f_404 = make_file_rec_json(FileRecSpec {
        id: "file-del-404",
        upstream_id: "file-del-404",
        ..FileRecSpec::default()
    });
    let dreq4 = make_req(
        ROUTE_FILES_DELETE,
        0,
        "DELETE",
        "/v1/files/file-del-404",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &dreq4, b"").expect("del4");
    let mut sess = sess.expect("session");
    let lp4 = encode_lookup_hits(&[(&file_key("file-del-404"), &f_404)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp4).expect("lp4");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_HEAD,
        &encode_up_head(404),
    )
    .expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        br#"{"error":{"message":"not found"}}"#,
    )
    .expect("404 body");
    assert_eq!(extract_response(ans.records()).0, Some(404));
    assert!(ans.records().flatten().any(|r| r.tag == pt::DELETE));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r3_red_bedrock_metadata_only_optional_counts_cancel_ack_jsonl_err_and_schema() {
    let plane = open_plane(br#"{"limits":{"max_inline_stage_chunks":1}}"#);
    let mut buf = HostPlane::buffer();

    // 1. Bedrock POST /v1/files > max_inline_stage_chunks * 56 KiB succeeds metadata-only.
    let pad = "a".repeat(70 * 1024);
    let big_jsonl = format!(
        r#"{{"custom_id":"b1","method":"POST","url":"/v1/chat/completions","body":{{"model":"anthropic.claude-3-5-sonnet-20241022-v2:0","messages":[{{"role":"user","content":"{pad}"}}]}}}}"#
    ) + "\n";
    let mp = build_multipart("b-bedbig", "bed.jsonl", "batch", big_jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-bedbig"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, _) = plane.request(&mut buf, &ureq, &mp).expect("upload");
    let mut sess = sess.expect("session");
    let bed_target = make_target(
        "bedrock",
        "anthropic.claude-3-5-sonnet-20241022-v2:0",
        "bed-main",
        "{}",
    );
    let ans = HostPlane::upstream(&mut sess, &mut buf, &bed_target).expect("stage");
    let (st, fbody) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    let fobj: OpenAIFile = json::parse(&fbody).expect("OpenAIFile");
    let stores = extract_stores(ans.records());
    assert!(!stores.keys().any(|k| k.starts_with(b"file_chunk:")));
    let frec: FileRecord =
        json::parse(stores.get(&file_key(&fobj.id)).expect("file rec")).expect("FileRecord");
    assert!(!frec.inline_only && frec.local_delete_only && frec.chunk_count == 0);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. OpenAI Batch response without request_counts parses cleanly.
    let ctx = BatchResponseCtx {
        busbar_batch_id: "batch_oc",
        input_file_id: "file-1",
        endpoint: "/v1/chat/completions",
        model: Some("gpt-4o-mini"),
        completion_window: "24h",
        metadata: None,
        now_s: 1767000000,
    };
    let oc = translate_batch_response(
        "openai",
        &ctx,
        br#"{"id":"batch_oc_up","object":"batch","endpoint":"/v1/chat/completions","errors":null,"input_file_id":"file-1","completion_window":"24h","status":"validating","output_file_id":null,"error_file_id":null,"created_at":1,"in_progress_at":null,"expires_at":null,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"metadata":null}"#,
    )
    .expect("optional request_counts");
    assert_eq!(oc.batch.request_counts.total, 0);

    // 3. Gemini/Bedrock cancel 200 with non-empty error object must return 502.
    let head = encode_up_head(200);
    for (proto, up_id, up_name) in [
        ("gemini", "batches/gem_ce", "gem-main"),
        (
            "bedrock",
            "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/ce",
            "bed-main",
        ),
    ] {
        let bid = format!("batch_ce_{proto}");
        let brec = json::to_vec(&json::json!({
            "id": bid,
            "upstream_id": up_id,
            "upstream_name": up_name,
            "protocol": proto,
            "input_file_id": "file-1",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "status": "in_progress",
            "created_at": 1767000000u64,
            "request_counts": {"total": 1, "completed": 0, "failed": 0},
            "usage_settled": false
        }))
        .expect("brec");
        let path = format!("/v1/batches/{bid}/cancel");
        let creq = make_req(ROUTE_BATCHES_CANCEL, 0, "POST", &path, "", &[], "");
        let (sess, _) = plane.request(&mut buf, &creq, b"").expect("cancel");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&batch_key(&bid), &brec)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let t = make_target(proto, "test", up_name, "{}");
        let _ = HostPlane::upstream(&mut sess, &mut buf, &t).expect("up");
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            br#"{"error":{"code":9,"message":"FAILED_PRECONDITION"}}"#,
        )
        .expect("cancel error body");
        assert_eq!(extract_response(ans.records()).0, Some(502));
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    // 4. Duplicate custom_id containing "exceeds max_file_bytes" returns 400 invalid_jsonl, not 413.
    let dup_jsonl = concat!(
        r#"{"custom_id":"exceeds max_file_bytes","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"a"}]}}"#,
        "\n",
        r#"{"custom_id":"exceeds max_file_bytes","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"b"}]}}"#,
        "\n"
    );
    let mp_dup = build_multipart("b-duperr", "dup.jsonl", "batch", dup_jsonl.as_bytes());
    let hdrs_dup = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-duperr"),
    }];
    let ureq_dup = make_req(
        ROUTE_FILES_UPLOAD,
        0,
        "POST",
        "/v1/files",
        "",
        &hdrs_dup,
        "",
    );
    let (sess, ans) = plane.request(&mut buf, &ureq_dup, &mp_dup).expect("dup");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("invalid_jsonl"));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // 5. PROVIDER_SCHEMA rejects malformed S3 prefix and Bedrock role ARN.
    let check = SchemaCheck::new(PROVIDER_SCHEMA.as_bytes()).expect("compile PROVIDER_SCHEMA");
    assert!(check
        .validate(br#"{"s3_input_prefix":"https://not-s3"}"#)
        .is_err());
    assert!(check
        .validate(br#"{"bedrock_role_arn":"1234567890"}"#)
        .is_err());
}

#[test]
fn r3_cov_tenant_security_flags_and_retain_on_records() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");

    // LOOKUP emits LK_CALLER
    let req = make_req(ROUTE_FILES_GET, 0, "GET", "/v1/files/file-sec", "", &[], "");
    let (sess, ans) = plane.request(&mut buf, &req, b"").expect("get req");
    let mut saw_lookup = false;
    for rec in ans.records().flatten() {
        if rec.tag == pt::LOOKUP {
            saw_lookup = true;
            let (lk, _) = rec.pod_tail::<p::LookupRec>().expect("LookupRec");
            assert_ne!(lk.flags & p::LK_CALLER, 0, "LOOKUP must carry LK_CALLER");
        }
    }
    assert!(saw_lookup, "ROUTE_FILES_GET must emit pt::LOOKUP");
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // Non-terminal batch STORE carries LK_CALLER without LK_RETAIN; terminal carries LK_CALLER | LK_RETAIN.
    let fjson = make_file_rec_json(FileRecSpec {
        id: "file-sec-1",
        upstream_id: "file-sec-1",
        ..FileRecSpec::default()
    });
    let cbody = br#"{"input_file_id":"file-sec-1","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let creq = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let (sess, _) = plane.request(&mut buf, &creq, cbody).expect("create");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-sec-1"), &fjson)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let active_resp = br#"{"id":"batch_sec_act","object":"batch","endpoint":"/v1/chat/completions","errors":null,"input_file_id":"file-sec-1","completion_window":"24h","status":"in_progress","output_file_id":null,"error_file_id":null,"created_at":1767000000,"in_progress_at":1767000001,"expires_at":1767086400,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":1,"completed":0,"failed":0},"metadata":null}"#;
    let ans_act = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        active_resp,
    )
    .expect("active");
    let mut saw_active_batch_store = false;
    for rec in ans_act.records().flatten() {
        if rec.tag == pt::STORE {
            let (st, tail) = rec.pod_tail::<p::StoreRec>().expect("StoreRec");
            assert_ne!(st.flags & p::LK_CALLER, 0, "STORE must carry LK_CALLER");
            if let Some((k, _)) = tail.split_at_checked(st.key_len as usize) {
                if k.starts_with(b"batch:") {
                    saw_active_batch_store = true;
                    assert_eq!(
                        st.flags & p::LK_RETAIN,
                        0,
                        "non-terminal batch STORE must not set LK_RETAIN"
                    );
                }
            }
        }
    }
    assert!(saw_active_batch_store);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    let (sess, _) = plane.request(&mut buf, &creq, cbody).expect("create term");
    let mut sess = sess.expect("session");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let term_resp = br#"{"id":"batch_sec_done","object":"batch","endpoint":"/v1/chat/completions","errors":null,"input_file_id":"file-sec-1","completion_window":"24h","status":"completed","output_file_id":"file-sec-out","error_file_id":null,"created_at":1767000000,"in_progress_at":1767000001,"expires_at":1767086400,"finalizing_at":null,"completed_at":1767000010,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":1,"completed":1,"failed":0},"metadata":null}"#;
    let ans_term = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        term_resp,
    )
    .expect("term");
    let mut saw_term_batch_store = false;
    for rec in ans_term.records().flatten() {
        if rec.tag == pt::STORE {
            let (st, tail) = rec.pod_tail::<p::StoreRec>().expect("StoreRec");
            assert_ne!(st.flags & p::LK_CALLER, 0, "STORE must carry LK_CALLER");
            if let Some((k, _)) = tail.split_at_checked(st.key_len as usize) {
                if k.starts_with(b"batch:") {
                    saw_term_batch_store = true;
                    assert_ne!(
                        st.flags & p::LK_RETAIN,
                        0,
                        "terminal batch STORE must set LK_RETAIN"
                    );
                }
            }
        }
    }
    assert!(saw_term_batch_store);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // DELETE emits LK_CALLER
    let dreq = make_req(
        ROUTE_FILES_DELETE,
        0,
        "DELETE",
        "/v1/files/file-sec-1",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &dreq, b"").expect("del");
    let mut sess = sess.expect("session");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_del = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        br#"{"id":"file-sec-1","object":"file","deleted":true}"#,
    )
    .expect("del body");
    let mut saw_del = false;
    for rec in ans_del.records().flatten() {
        if rec.tag == pt::DELETE {
            saw_del = true;
            let (del, _) = rec.pod_tail::<U32Rec>().expect("DeleteRec");
            assert_ne!(del.value & p::LK_CALLER, 0, "DELETE must carry LK_CALLER");
        }
    }
    assert!(saw_del);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // COMMIT emits REC_CALLER on both REC_PRED and REC_PUT
    let out_fjson = make_file_rec_json(FileRecSpec {
        id: "file-sec-out",
        upstream_id: "file-sec-out",
        purpose: "batch_output",
        bytes: 0,
        ..FileRecSpec::default()
    });
    let fcreq = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-sec-out/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &fcreq, b"").expect("content");
    let mut sess = sess.expect("session");
    let lp_o = encode_lookup_hits(&[(&file_key("file-sec-out"), &out_fjson)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_o).expect("lp_o");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_c = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        b"{\"id\":\"r1\"}\n",
    )
    .expect("content body");
    let mut saw_commit = false;
    for rec in ans_c.records().flatten() {
        if rec.tag != pt::COMMIT {
            continue;
        }
        saw_commit = true;
        let (_head, tail) = rec.pod_tail::<p::CommitRec>().expect("CommitRec");
        for op in Records::new(tail).flatten() {
            match op.tag {
                rtag::REC_PRED => {
                    let (pr, _) = op.pod_tail::<RecPredRec>().expect("RecPredRec");
                    assert_ne!(
                        pr.flags & commit::REC_CALLER,
                        0,
                        "REC_PRED must carry REC_CALLER"
                    );
                }
                rtag::REC_PUT => {
                    let (put, _) = op.pod_tail::<RecPutRec>().expect("RecPutRec");
                    assert_ne!(
                        put.flags & commit::REC_CALLER,
                        0,
                        "REC_PUT must carry REC_CALLER"
                    );
                }
                _ => {}
            }
        }
    }
    assert!(saw_commit);
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r3_cov_anthropic_defer_download_and_error_projections() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let anth_target = make_target(
        "anthropic",
        "claude-sonnet-4-20250514",
        "anth-main",
        r#"{"anthropic_version":"2024-01-01"}"#,
    );
    let mut store: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();

    // 1. Non-recovery GET batch defers Anthropic usage and registers output/error files with batch_id.
    let brec = json::to_vec(&json::json!({
        "id": "batch_anth_defer",
        "upstream_id": "msgbatch_def",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "work_ref": "wk_def_1",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "claude-sonnet-4-20250514",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 2, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("brec");
    store.insert(batch_key("batch_anth_defer"), brec.clone());
    let ended = br#"{"id":"msgbatch_def","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":1,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","ended_at":"2026-12-28T01:00:00Z","results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_def/results"}"#;
    let greq = make_req(
        ROUTE_BATCHES_GET,
        0,
        "GET",
        "/v1/batches/batch_anth_defer",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &greq, b"").expect("get");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_anth_defer"), &brec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_g = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        ended,
    )
    .expect("ended");
    assert!(
        !ans_g.records().flatten().any(|r| r.tag == pt::RUN_USAGE),
        "non-recovery Anthropic GET must defer RUN_USAGE until download"
    );
    apply_stores_and_commits(&mut store, ans_g.records());
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    let out_id = "file-out-batch_anth_defer";
    let err_id = "file-err-batch_anth_defer";
    let out_frec: FileRecord =
        json::parse(store.get(&file_key(out_id)).expect("out file")).expect("FileRecord");
    assert_eq!(out_frec.batch_id.as_deref(), Some("batch_anth_defer"));

    // 2. Output download sends anthropic-version, returns created, emits RUN_USAGE + all 5 ledgers + COMMIT.
    let results_raw = concat!(
        r#"{"custom_id":"ok1","result":{"type":"succeeded","message":{"id":"msg_d1","model":"claude-sonnet-4-20250514","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"cache_read_input_tokens":20,"cache_creation_input_tokens":30,"output_tokens":15}}}}"#,
        "\n",
        r#"{"custom_id":"er1","result":{"type":"errored","error":{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}}}"#,
        "\n"
    );
    let creq = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-out-batch_anth_defer/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &creq, b"").expect("dl");
    let mut sess = sess.expect("session");
    let lp_f = encode_lookup_hits(&[(
        &file_key(out_id),
        store.get(&file_key(out_id)).expect("out file"),
    )]);
    let ans_f =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f).expect("lp_f");
    assert!(ans_f.records().flatten().any(|r| r.tag == pt::LOOKUP));
    let lp_b = encode_lookup_hits(&[(
        &batch_key("batch_anth_defer"),
        store.get(&batch_key("batch_anth_defer")).expect("batch"),
    )]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_b).expect("lp_b");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    assert!(up_ans.records().flatten().any(|r| {
        r.tag == rtag::PAIR
            && r.pair()
                .is_ok_and(|(k, v)| k == "anthropic-version" && v == b"2024-01-01")
    }));
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_dl = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        results_raw.as_bytes(),
    )
    .expect("dl body");
    let (st, rbody) = extract_response(ans_dl.records());
    assert_eq!(st, Some(200));
    let line: json::Value =
        json::parse_str(std::str::from_utf8(&rbody).expect("utf8").trim()).expect("json");
    assert!(line
        .get("response")
        .and_then(|r| r.get("body"))
        .and_then(|b| b.get("created"))
        .is_some_and(json::Value::is_u64));
    assert!(ans_dl.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    let mut ledgers = BTreeMap::new();
    for rec in ans_dl.records().flatten() {
        if rec.tag == rtag::LEDGER {
            if let Ok(l) = decode_ledger_row(rec.body) {
                ledgers.insert(l.thing.to_owned(), l.total_micros);
            }
        }
    }
    assert_eq!(ledgers.get("input").copied(), Some(10 * 1_000_000));
    assert_eq!(ledgers.get("cache_read").copied(), Some(20 * 1_000_000));
    assert_eq!(ledgers.get("cache_write").copied(), Some(30 * 1_000_000));
    assert_eq!(ledgers.get("output").copied(), Some(15 * 1_000_000));
    assert_eq!(ledgers.get("batch_requests").copied(), Some(1_000_000));
    let (_, puts) = extract_commit_puts(ans_dl.records());
    assert!(puts.contains_key(&file_key(out_id)));
    apply_stores_and_commits(&mut store, ans_dl.records());
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Second download emits ZERO RUN_USAGE
    let (sess, _) = plane.request(&mut buf, &creq, b"").expect("dl2");
    let mut sess = sess.expect("session");
    let lp_f2 = encode_lookup_hits(&[(
        &file_key(out_id),
        store.get(&file_key(out_id)).expect("out file"),
    )]);
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f2).expect("lp_f2");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_dl2 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        results_raw.as_bytes(),
    )
    .expect("dl2 body");
    assert!(!ans_dl2.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 3. is_error_projection: true for Anthropic and Gemini
    let ereq_a = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-err-batch_anth_defer/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &ereq_a, b"").expect("anth err");
    let mut sess = sess.expect("session");
    let lp_ea = encode_lookup_hits(&[(
        &file_key(err_id),
        store.get(&file_key(err_id)).expect("err file"),
    )]);
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_ea).expect("lp_ea");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_ea = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        results_raw.as_bytes(),
    )
    .expect("anth err body");
    let (st, rbody) = extract_response(ans_ea.records());
    assert_eq!(st, Some(200));
    assert!(!ans_ea.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    let eline: json::Value =
        json::parse_str(std::str::from_utf8(&rbody).expect("utf8").trim()).expect("json");
    assert_eq!(
        eline.get("custom_id").and_then(json::Value::as_str),
        Some("er1")
    );
    assert!(eline.get("response").is_some_and(json::Value::is_null));
    assert!(eline.get("error").is_some_and(json::Value::is_object));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    let gem_err_frec = json::to_vec(&json::json!({
        "id": "file-err-gem-p",
        "upstream_id": "batches/gem_ep",
        "upstream_name": "gem-main",
        "protocol": "gemini",
        "filename": "err.jsonl",
        "purpose": "batch_output",
        "bytes": 0u64,
        "sha256_hex": "",
        "created_at": 1767000000u64,
        "item_count": 1u64,
        "primary_model": "gemini-2.5-pro",
        "endpoint": "/v1/chat/completions",
        "estimated_input_tokens": 0u64,
        "estimated_output_tokens": 0u64,
        "chunk_count": 0u32,
        "inline_only": false,
        "local_delete_only": true,
        "pii_findings": 0u32,
        "results_path": "files/gem_ep_out",
        "is_error_projection": true,
        "usage_settled": true
    }))
    .expect("gem_err_frec");
    let gem_raw = concat!(
        r#"{"key":"g-ok","response":{"responseId":"r1","candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}}"#,
        "\n",
        r#"{"key":"g-err","status":{"code":3,"message":"invalid argument"}}"#,
        "\n"
    );
    let ereq_g = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-err-gem-p/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &ereq_g, b"").expect("gem err");
    let mut sess = sess.expect("session");
    let lp_eg = encode_lookup_hits(&[(&file_key("file-err-gem-p"), &gem_err_frec)]);
    let _ =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_eg).expect("lp_eg");
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gem-main", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_eg = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gem_raw.as_bytes(),
    )
    .expect("gem err body");
    let (st, rbody) = extract_response(ans_eg.records());
    assert_eq!(st, Some(200));
    let gline: json::Value =
        json::parse_str(std::str::from_utf8(&rbody).expect("utf8").trim()).expect("json");
    assert_eq!(
        gline.get("custom_id").and_then(json::Value::as_str),
        Some("g-err")
    );
    assert!(gline.get("response").is_some_and(json::Value::is_null));
    assert!(gline.get("error").is_some_and(json::Value::is_object));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r3_cov_create_batch_lookup_file_gates() {
    let plane = open_plane(br#"{"limits":{"max_estimated_tokens_per_batch":100}}"#);
    let mut buf = HostPlane::buffer();
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");

    // 1. Non-batch purpose -> 400 invalid_file_purpose
    let f_purpose = make_file_rec_json(FileRecSpec {
        id: "file-gate-p",
        upstream_id: "file-gate-p",
        purpose: "assistants",
        ..FileRecSpec::default()
    });
    let body_p = br#"{"input_file_id":"file-gate-p","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, body_p).expect("purpose");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-gate-p"), &f_purpose)]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("invalid_file_purpose"));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. Endpoint mismatch -> 400 endpoint_mismatch
    let f_ep = make_file_rec_json(FileRecSpec {
        id: "file-gate-ep",
        upstream_id: "file-gate-ep",
        endpoint: "/v1/embeddings",
        ..FileRecSpec::default()
    });
    let body_ep = br#"{"input_file_id":"file-gate-ep","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, body_ep).expect("ep");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-gate-ep"), &f_ep)]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("endpoint_mismatch"));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 3. Create-time batch_token_limit_exceeded -> 400 + AUDIT_REJECTED batch.create.budget_cap
    let f_cap = json::to_vec(&json::json!({
        "id": "file-gate-cap",
        "upstream_id": "file-gate-cap",
        "upstream_name": "openai-primary",
        "protocol": "openai",
        "filename": "big.jsonl",
        "purpose": "batch",
        "bytes": 100u64,
        "sha256_hex": "",
        "created_at": 1767000000u64,
        "item_count": 1u64,
        "primary_model": "gpt-4o-mini",
        "endpoint": "/v1/chat/completions",
        "estimated_input_tokens": 80u64,
        "estimated_output_tokens": 50u64,
        "chunk_count": 0u32,
        "inline_only": false,
        "local_delete_only": false,
        "pii_findings": 0u32,
        "is_error_projection": false
    }))
    .expect("f_cap");
    let body_cap = br#"{"input_file_id":"file-gate-cap","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, body_cap).expect("cap");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-gate-cap"), &f_cap)]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    assert!(has_audit(
        ans.records(),
        p::AUDIT_REJECTED,
        "batch.create.budget_cap"
    ));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(
        err.error.code.as_deref(),
        Some("batch_token_limit_exceeded")
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r3_cov_openai_translate_batch_response_id_guards() {
    let ctx = BatchResponseCtx {
        busbar_batch_id: "batch_oai_g",
        input_file_id: "file-in-1",
        endpoint: "/v1/chat/completions",
        model: Some("gpt-4o-mini"),
        completion_window: "24h",
        metadata: None,
        now_s: 1767000000,
    };
    let make_doc = |id: &str, out_id: Option<&str>, err_id: Option<&str>| -> Vec<u8> {
        json::to_vec(&json::json!({
            "id": id,
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "errors": null,
            "input_file_id": "file-in-1",
            "completion_window": "24h",
            "status": "completed",
            "output_file_id": out_id,
            "error_file_id": err_id,
            "created_at": 1u64,
            "in_progress_at": null,
            "expires_at": null,
            "finalizing_at": null,
            "completed_at": 2u64,
            "failed_at": null,
            "expired_at": null,
            "cancelling_at": null,
            "cancelled_at": null,
            "request_counts": {"total": 1, "completed": 1, "failed": 0},
            "metadata": null
        }))
        .expect("doc")
    };

    for bad_id in ["../x", "a%2fb", "bad/id"] {
        assert!(
            translate_batch_response("openai", &ctx, &make_doc(bad_id, None, None)).is_err(),
            "unsafe id {bad_id:?} must fail"
        );
    }
    for bad_out in ["file-in-1", "a/b", "."] {
        assert!(
            translate_batch_response("openai", &ctx, &make_doc("batch_ok", Some(bad_out), None))
                .is_err(),
            "unsafe/colliding output_file_id {bad_out:?} must fail"
        );
    }
    for bad_err in ["file-in-1", "a\\b", "."] {
        assert!(
            translate_batch_response("openai", &ctx, &make_doc("batch_ok", None, Some(bad_err)))
                .is_err(),
            "unsafe/colliding error_file_id {bad_err:?} must fail"
        );
    }
}

#[test]
fn r3_cov_cancel_upstream_method_path_headers_and_body_all_providers() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();

    let cases = [
        (
            "openai",
            "batch_oai_9",
            "openai-primary",
            "{}",
            "/v1/batches/batch_oai_9/cancel",
            None,
            None,
            &b""[..],
        ),
        (
            "anthropic",
            "msgbatch_9",
            "anth-main",
            r#"{"anthropic_version":"2024-02-01"}"#,
            "/v1/messages/batches/msgbatch_9/cancel",
            Some(("anthropic-version", b"2024-02-01".as_slice())),
            None,
            &b""[..],
        ),
        (
            "gemini",
            "batches/gem_9",
            "gem-main",
            r#"{"gemini_api_version":"v1"}"#,
            "/v1/batches/gem_9:cancel",
            None,
            Some(("content-type", b"application/json".as_slice())),
            &b"{}"[..],
        ),
        (
            "bedrock",
            "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/j9",
            "bed-main",
            "{}",
            "/model-invocation-job/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Amodel-invocation-job%2Fj9/stop",
            None,
            None,
            &b""[..],
        ),
    ];

    for (proto, up_id, up_name, provider_json, want_path, want_hdr1, want_hdr2, want_body) in cases
    {
        let bid = format!("batch_cu_{proto}");
        let brec = json::to_vec(&json::json!({
            "id": bid,
            "upstream_id": up_id,
            "upstream_name": up_name,
            "protocol": proto,
            "input_file_id": "file-1",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "status": "in_progress",
            "created_at": 1767000000u64,
            "request_counts": {"total": 1, "completed": 0, "failed": 0},
            "usage_settled": false
        }))
        .expect("brec");
        let path = format!("/v1/batches/{bid}/cancel");
        let req = make_req(ROUTE_BATCHES_CANCEL, 0, "POST", &path, "", &[], "");
        let (sess, _) = plane.request(&mut buf, &req, b"").expect("cancel");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&batch_key(&bid), &brec)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let target = make_target(proto, "test-model", up_name, provider_json);
        let up_ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
        let mut method = None::<String>;
        let mut up_path = None::<String>;
        let mut headers = Vec::new();
        let mut body = Vec::new();
        for rec in up_ans.records().flatten() {
            match rec.tag {
                rtag::H_METHOD => method = rec.text().ok().map(str::to_owned),
                rtag::H_PATH => up_path = rec.text().ok().map(str::to_owned),
                rtag::PAIR => {
                    if let Ok((k, v)) = rec.pair() {
                        headers.push((k.to_owned(), v.to_vec()));
                    }
                }
                pt::UP_BODY => body.extend_from_slice(rec.body),
                _ => {}
            }
        }
        assert_eq!(method.as_deref(), Some("POST"), "{proto} cancel method");
        assert_eq!(up_path.as_deref(), Some(want_path), "{proto} cancel path");
        if let Some((hk, hv)) = want_hdr1 {
            assert!(
                headers.iter().any(|(k, v)| k == hk && v.as_slice() == hv),
                "{proto} missing header {hk}"
            );
        }
        if let Some((hk, hv)) = want_hdr2 {
            assert!(
                headers.iter().any(|(k, v)| k == hk && v.as_slice() == hv),
                "{proto} missing header {hk}"
            );
        }
        assert_eq!(body.as_slice(), want_body, "{proto} cancel body");
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }
}

#[test]
fn r3_cov_recovery_short_circuit_missing_exhausted_4xx_and_malformed_2xx() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let rreq = make_req(
        ROUTE_RECOVERY,
        p::RQ_RECOVERY,
        "GET",
        "/_internal/batches/recover",
        "batch_id=batch_rc_1",
        &[],
        "wk_rc_1",
    );

    // 1. usage_settled: true short-circuits with FINISH and no FORWARD
    let settled = json::to_vec(&json::json!({
        "id": "batch_rc_1",
        "upstream_id": "batch_rc_1",
        "upstream_name": "openai-primary",
        "protocol": "openai",
        "work_ref": "wk_rc_1",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
        "status": "completed",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 1, "failed": 0},
        "usage_settled": true
    }))
    .expect("settled");
    let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("rec1");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_rc_1"), &settled)]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FINISH));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::FORWARD));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::RESPOND));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. Missing record -> FINISH without RESPOND
    let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("rec2");
    let mut sess = sess.expect("session");
    let empty_lp = encode_lookup_hits(&[]);
    let ans =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &empty_lp).expect("lp");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FINISH));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::RESPOND));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 3. P_EXHAUSTED -> FINISH without RESPOND
    let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("rec3");
    let mut sess = sess.expect("session");
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_EXHAUSTED, b"")
        .expect("exhausted");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FINISH));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::RESPOND));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 4. Upstream 4xx -> FINISH without RESPOND
    let live = json::to_vec(&json::json!({
        "id": "batch_rc_1",
        "upstream_id": "batch_rc_1",
        "upstream_name": "openai-primary",
        "protocol": "openai",
        "work_ref": "wk_rc_1",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("live");
    let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("rec4");
    let mut sess = sess.expect("session");
    let lp_l = encode_lookup_hits(&[(&batch_key("batch_rc_1"), &live)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_l).expect("lp_l");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_HEAD,
        &encode_up_head(404),
    )
    .expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        br#"{"error":{"message":"gone"}}"#,
    )
    .expect("404");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FINISH));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::RESPOND));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 5. Malformed 2xx -> FINISH without RESPOND
    let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("rec5");
    let mut sess = sess.expect("session");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_l).expect("lp_l");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_HEAD,
        &encode_up_head(200),
    )
    .expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        b"not-json",
    )
    .expect("bad 2xx");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FINISH));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::RESPOND));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r3_cov_fact_provider_staged_kmp_128_dashes_and_provider_opts_single_pass() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let jsonl = concat!(
        r#"{"custom_id":"fp1","method":"POST","url":"/v1/chat/completions","body":{"model":"claude-sonnet-4-20250514","messages":[{"role":"user","content":"hi"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-fp", "fp.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-fp"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");

    for (proto, up_name) in [("anthropic", "anth-main"), ("bedrock", "bed-main")] {
        let (sess, _) = plane.request(&mut buf, &ureq, &mp).expect("upload");
        let mut sess = sess.expect("session");
        let target = make_target(proto, "claude-sonnet-4-20250514", up_name, "{}");
        let ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("stage");
        let saw_provider_fact = ans.records().flatten().any(|rec| {
            if rec.tag != rtag::FACT_TEXT {
                return false;
            }
            rec.pod_tail::<FactTextRec>()
                .is_ok_and(|(h, v)| h.key == p::FACT_KEY_FIRST + 2 && v == proto.as_bytes())
        });
        assert!(
            saw_provider_fact,
            "staged {proto} upload must emit FACT_PROVIDER={proto}"
        );
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    // KMP pathological 128-dash boundary parses cleanly without backtracking blowup.
    let dash_boundary = "-".repeat(128);
    let near_miss = "-".repeat(127);
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{dash_boundary}\r\n").as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n");
    body.extend_from_slice(format!("--{dash_boundary}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"kmp.jsonl\"\r\n\r\n",
    );
    for _ in 0..32 {
        body.extend_from_slice(near_miss.as_bytes());
        body.extend_from_slice(b"x\n");
    }
    body.extend_from_slice(format!("\r\n--{dash_boundary}--\r\n").as_bytes());
    let ct = format!("multipart/form-data; boundary={dash_boundary}");
    let parsed = parse_file_upload(&ct, &body).expect("128-dash multipart parse");
    assert_eq!(parsed.purpose, "batch");
    assert_eq!(parsed.filename, "kmp.jsonl");
    assert_eq!(parsed.content.len(), 32 * 129);

    // Single-pass ProviderOptions::parse rejects unknown keys, explicit nulls, wrong types, and ".".
    assert!(ProviderOptions::parse(r#"{"unknown_key":"x"}"#).is_err());
    assert!(ProviderOptions::parse(r#"{"gemini_api_version":null}"#).is_err());
    assert!(ProviderOptions::parse(r#"{"gemini_api_version":"."}"#).is_err());
    assert!(ProviderOptions::parse(r#"{"batch_discount_percent":"10"}"#).is_err());
    assert!(ProviderOptions::parse(
        r#"{"s3_output_prefix":"s3://valid/out","batch_discount_percent":50}"#
    )
    .is_ok());
}

#[test]
fn r3_cov_analyze_batch_jsonl_opts_streaming_and_strict_gates() {
    let valid = br#"{"custom_id":"stream-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hello"}]}}
"#;
    let analysis =
        analyze_batch_jsonl_opts(valid, &Limits::default(), false).expect("valid streaming JSONL");
    assert!(
        analysis.items.is_empty(),
        "retain_items=false must not retain parsed DOM items"
    );
    assert_eq!(analysis.item_count, 1);
    assert_eq!(analysis.primary_model.as_deref(), Some("gpt-4o-mini"));
    assert_eq!(analysis.endpoint.as_deref(), Some("/v1/chat/completions"));

    let extra_key = br#"{"custom_id":"stream-2","method":"POST","url":"/v1/chat/completions","unexpected":true,"body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}
"#;
    assert!(
        analyze_batch_jsonl_opts(extra_key, &Limits::default(), false).is_err(),
        "streaming parser must reject unknown top-level JSONL fields"
    );

    let dup_key = br#"{"custom_id":"stream-3","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","model":"evil-model","messages":[{"role":"user","content":"hi"}]}}
"#;
    assert!(
        analyze_batch_jsonl_opts(dup_key, &Limits::default(), false).is_err(),
        "streaming parser must reject duplicate JSON keys"
    );

    let cid_pii = br#"{"custom_id":"bob@example.com","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}
"#;
    let block_limits = Limits {
        pii_screening_mode: PiiMode::Block,
        ..Limits::default()
    };
    assert!(
        analyze_batch_jsonl_opts(cid_pii, &block_limits, false).is_err(),
        "streaming parser must reject custom_id PII under PiiMode::Block"
    );

    let audit_limits = Limits {
        pii_screening_mode: PiiMode::Audit,
        ..Limits::default()
    };
    let audited =
        analyze_batch_jsonl_opts(cid_pii, &audit_limits, false).expect("audit mode passes");
    assert!(
        audited.pii_findings > 0,
        "streaming parser must count custom_id PII findings under PiiMode::Audit"
    );
}

fn unix_to_rfc3339(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    // Howard Hinnant civil_from_days
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

fn extract_fact_u64(recs: Records<'_>, key: u32) -> Option<u64> {
    for rec in recs.flatten() {
        if rec.tag == rtag::FACT {
            if let Ok(f) = rec.pod::<FactRec>() {
                if f.key == key {
                    return Some(f.value);
                }
            }
        }
    }
    None
}

fn collect_up_body(recs: Records<'_>) -> Vec<u8> {
    let mut out = Vec::new();
    for rec in recs.flatten() {
        if rec.tag == pt::UP_BODY {
            out.extend_from_slice(rec.body);
        }
    }
    out
}

fn collect_ledgers(recs: Records<'_>) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for rec in recs.flatten() {
        if rec.tag == rtag::LEDGER {
            if let Ok(l) = decode_ledger_row(rec.body) {
                out.insert(l.thing.to_owned(), l.total_micros);
            }
        }
    }
    out
}

fn extract_audit_resource(recs: Records<'_>, verdict: u32, action: &str) -> Option<String> {
    for rec in recs.flatten() {
        if rec.tag != pt::AUDIT {
            continue;
        }
        let Ok((head, tail)) = rec.pod_tail::<p::AuditRec>() else {
            continue;
        };
        let alen = head.action_len as usize;
        if head.verdict == verdict
            && tail.get(..alen).and_then(|b| std::str::from_utf8(b).ok()) == Some(action)
        {
            return tail
                .get(alen..)
                .and_then(|b| std::str::from_utf8(b).ok())
                .map(str::to_owned);
        }
    }
    None
}

#[test]
fn r4_red_f01_gemini_deferred_results_usage_settlement() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let gem_target = make_target(
        "gemini",
        "gemini-2.5-pro",
        "gem-main",
        r#"{"gemini_api_version":"v1"}"#,
    );
    let gem_results = concat!(
        r#"{"key":"g1","response":{"responseId":"gr_def","modelVersion":"gemini-2.5-pro","candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":8,"thoughtsTokenCount":4,"cachedContentTokenCount":5}}}"#,
        "\n"
    );

    // (a) Recovery-first: Gemini batch without top-level usageMetadata must defer via UP_NEW.
    let brec_r = json::to_vec(&json::json!({
        "id": "batch_gem_def_r",
        "upstream_id": "batches/gem_def_r",
        "upstream_name": "gem-main",
        "protocol": "gemini",
        "work_ref": "wk_gem_def_r",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "gemini-2.5-pro",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("brec_r");
    let rreq = make_req(
        ROUTE_RECOVERY,
        p::RQ_RECOVERY,
        "GET",
        "/_internal/batches/recover",
        "batch_id=batch_gem_def_r",
        &[],
        "wk_gem_def_r",
    );
    let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("recover");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_gem_def_r"), &brec_r)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let gem_done = br#"{"name":"batches/gem_def_r","metadata":{"state":"BATCH_STATE_SUCCEEDED","createTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:00:00Z","batchStats":{"requestCount":"1","successfulRequestCount":"1","failedRequestCount":"0"}},"response":{"responsesFile":"files/gem_out_def_r"}}"#;
    let ans1 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gem_done,
    )
    .expect("gem done");
    assert!(
        !ans1.records().flatten().any(|r| r.tag == pt::RUN_USAGE),
        "Gemini recovery without top-level usageMetadata must defer RUN_USAGE"
    );
    assert!(
        ans1.records().flatten().any(|r| r.tag == pt::UP_NEW),
        "Gemini recovery must emit UP_NEW to fetch responsesFile"
    );
    assert!(
        ans1.records().flatten().any(|r| r.tag == rtag::H_PATH
            && r.text().ok() == Some("/download/v1/files/gem_out_def_r:download?alt=media")),
        "Gemini recovery UP_NEW must use target gemini_api_version download path"
    );
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd2");
    let ans2 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gem_results.as_bytes(),
    )
    .expect("gem results");
    assert!(ans2.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    let ledgers = collect_ledgers(ans2.records());
    assert_eq!(ledgers.get("input").copied(), Some(15 * 1_000_000));
    assert_eq!(ledgers.get("cache_read").copied(), Some(5 * 1_000_000));
    assert_eq!(ledgers.get("output").copied(), Some(12 * 1_000_000));
    assert_eq!(ledgers.get("batch_requests").copied(), Some(1_000_000));
    let stored = extract_stores(ans2.records());
    let settled: BatchRecord = json::parse(
        stored
            .get(&batch_key("batch_gem_def_r"))
            .expect("batch stored"),
    )
    .expect("parse");
    assert!(settled.usage_settled);
    assert!(settled.usage.is_some());
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // (b) Download-first: Gemini batch_output download must check batch:<id> and settle RUN_USAGE.
    let mut store: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let brec_df = json::to_vec(&json::json!({
        "id": "batch_gem_df",
        "upstream_id": "batches/gem_df",
        "upstream_name": "gem-main",
        "protocol": "gemini",
        "work_ref": "wk_gem_df",
        "input_file_id": "file-1",
        "output_file_id": "file-out-batch_gem_df",
        "endpoint": "/v1/chat/completions",
        "model": "gemini-2.5-pro",
        "completion_window": "24h",
        "status": "completed",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 1, "failed": 0},
        "results_path": "files/gem_out_df",
        "usage_settled": false
    }))
    .expect("brec_df");
    let frec_df = json::to_vec(&json::json!({
        "id": "file-out-batch_gem_df",
        "upstream_id": "batches/gem_df",
        "upstream_name": "gem-main",
        "protocol": "gemini",
        "filename": "batch_gem_df-output.jsonl",
        "purpose": "batch_output",
        "bytes": 0u64,
        "sha256_hex": "",
        "created_at": 1767000000u64,
        "item_count": 1u64,
        "primary_model": "gemini-2.5-pro",
        "endpoint": "/v1/chat/completions",
        "results_path": "files/gem_out_df",
        "is_error_projection": false,
        "batch_id": "batch_gem_df",
        "work_ref": "wk_gem_df",
        "usage_settled": false
    }))
    .expect("frec_df");
    store.insert(batch_key("batch_gem_df"), brec_df.clone());
    store.insert(file_key("file-out-batch_gem_df"), frec_df.clone());

    let creq = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-out-batch_gem_df/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &creq, b"").expect("content");
    let mut sess = sess.expect("session");
    let lp_f = encode_lookup_hits(&[(&file_key("file-out-batch_gem_df"), &frec_df)]);
    let ans_f =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f).expect("lp_f");
    assert!(
        ans_f.records().flatten().any(|r| r.tag == pt::LOOKUP),
        "Gemini download-first must look up batch:<id>"
    );
    let lp_b = encode_lookup_hits(&[(&batch_key("batch_gem_df"), &brec_df)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_b).expect("lp_b");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_dl = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gem_results.as_bytes(),
    )
    .expect("dl");
    assert!(
        ans_dl.records().flatten().any(|r| r.tag == pt::RUN_USAGE),
        "Gemini download-first must settle RUN_USAGE"
    );
    apply_stores_and_commits(&mut store, ans_dl.records());
    let settled_df: BatchRecord =
        json::parse(store.get(&batch_key("batch_gem_df")).expect("batch df")).expect("parse");
    assert!(settled_df.usage_settled);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // (c) Zero-succeeded Gemini results must fail 502 with zero RUN_USAGE.
    let (sess, _) = plane.request(&mut buf, &creq, b"").expect("content err");
    let mut sess = sess.expect("session");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f).expect("lp_f");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_b).expect("lp_b");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let err_only = b"{\"key\":\"g1\",\"status\":{\"code\":3,\"message\":\"bad\"}}\n";
    let ans_err = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        err_only,
    )
    .expect("dl err");
    let (st, _) = extract_response(ans_err.records());
    assert_eq!(st, Some(502));
    assert!(!ans_err.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_red_f02_corrupt_batch_record_in_file_content_lookup_fails_closed() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let frec = json::to_vec(&json::json!({
        "id": "file-out-corrupt",
        "upstream_id": "msgbatch_c",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "filename": "out.jsonl",
        "purpose": "batch_output",
        "bytes": 0u64,
        "sha256_hex": "",
        "created_at": 1767000000u64,
        "item_count": 1u64,
        "primary_model": "claude-sonnet-4-20250514",
        "endpoint": "/v1/chat/completions",
        "results_path": "/v1/messages/batches/msgbatch_c/results",
        "is_error_projection": false,
        "batch_id": "batch_corrupt",
        "work_ref": "wk_corrupt",
        "usage_settled": false
    }))
    .expect("frec");
    let req = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-out-corrupt/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
    let mut sess = sess.expect("session");
    let lp_f = encode_lookup_hits(&[(&file_key("file-out-corrupt"), &frec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f).expect("lp_f");
    let lp_b = encode_lookup_hits(&[(&batch_key("batch_corrupt"), b"{corrupt-json")]);
    let ans_b =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_b).expect("lp_b");
    assert_eq!(
        ans_b.status,
        Status::FAILED,
        "corrupt batch:<id> JSON during file content lookup must fail closed"
    );
    let _ = HostPlane::end(sess, &mut buf);
}

#[test]
fn r4_red_f03_float_and_shadowed_output_token_caps_enforced() {
    let limits = Limits {
        max_estimated_tokens_per_batch: 500,
        ..Limits::default()
    };
    let cases = [
        br#"{"custom_id":"c1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":1e5}}"#.as_slice(),
        br#"{"custom_id":"c2","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":100000.0}}"#.as_slice(),
        br#"{"custom_id":"c3","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":1,"max_output_tokens":100000}}"#.as_slice(),
        br#"{"custom_id":"c4","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"max_output_tokens":10,"n":1e2}}"#.as_slice(),
    ];
    for (idx, line) in cases.iter().enumerate() {
        let mut payload = line.to_vec();
        payload.push(b'\n');
        assert!(
            analyze_batch_jsonl_opts(&payload, &limits, false).is_err(),
            "streaming case {idx} must exceed max_estimated_tokens_per_batch"
        );
        assert!(
            analyze_batch_jsonl_opts(&payload, &limits, true).is_err(),
            "DOM case {idx} must exceed max_estimated_tokens_per_batch"
        );
    }
}

#[test]
fn r4_red_f04_projection_incomplete_for_unprojected_fields() {
    for (label, raw) in [
        (
            "tools",
            r#"{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","tools":[{"type":"function","function":{"name":"f","description":"secret"}}],"messages":[{"role":"user","content":"hi"}]}}"#,
        ),
        (
            "body_metadata",
            r#"{"custom_id":"2","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","metadata":{"note":"secret"},"messages":[{"role":"user","content":"hi"}]}}"#,
        ),
        (
            "body_unknown",
            r#"{"custom_id":"3","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","custom_extra":"secret","messages":[{"role":"user","content":"hi"}]}}"#,
        ),
        (
            "msg_name",
            r#"{"custom_id":"4","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","name":"alice@example.com","content":"hi"}]}}"#,
        ),
        (
            "msg_refusal",
            r#"{"custom_id":"5","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"assistant","content":"ok","refusal":"secret"}]}}"#,
        ),
    ] {
        let item: BatchInputLine = json::parse_str(raw).expect(label);
        let (_, complete) = build_conversation_projection(&[item]);
        assert!(!complete, "{label} must mark projection incomplete");
    }

    let clean: BatchInputLine = json::parse_str(
        r#"{"custom_id":"ok","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","temperature":0.2,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]}}"#,
    )
    .expect("clean");
    let (_, complete) = build_conversation_projection(&[clean]);
    assert!(complete, "allowlisted clean item must remain complete");
}

#[test]
fn r4_red_f05_non_batch_upload_enforces_pii_screening() {
    let mut buf = HostPlane::buffer();
    let blocker = open_plane(br#"{"limits":{"pii_screening_mode":"block"}}"#);
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-nb"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");

    // Filename PII blocked on user_data
    let mp_fn = build_multipart("b-nb", "alice@example.com.txt", "user_data", b"clean");
    let (sess, ans) = blocker.request(&mut buf, &ureq, &mp_fn).expect("fn block");
    assert_eq!(extract_response(ans.records()).0, Some(400));
    assert!(has_audit(
        ans.records(),
        p::AUDIT_REJECTED,
        "batch.pii.blocked"
    ));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // Content PII blocked on assistants
    let mp_ct = build_multipart("b-nb", "notes.txt", "assistants", b"ssn 123-45-6789");
    let (sess, ans) = blocker.request(&mut buf, &ureq, &mp_ct).expect("ct block");
    assert_eq!(extract_response(ans.records()).0, Some(400));
    assert!(has_audit(
        ans.records(),
        p::AUDIT_REJECTED,
        "batch.pii.blocked"
    ));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // Non-UTF-8 binary blocked under Block and Redact
    let mp_bin = build_multipart("b-nb", "img.bin", "vision", b"\xff\xfe\x00\x01");
    let (sess, ans) = blocker
        .request(&mut buf, &ureq, &mp_bin)
        .expect("bin block");
    assert_eq!(extract_response(ans.records()).0, Some(400));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    let redactor = open_plane(br#"{"limits":{"pii_screening_mode":"redact"}}"#);
    let (sess, ans) = redactor.request(&mut buf, &ureq, &mp_bin).expect("bin red");
    assert_eq!(extract_response(ans.records()).0, Some(400));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // Redact mode redacts UTF-8 non-batch content before forwarding
    let mp_red = build_multipart("b-nb", "notes.txt", "user_data", b"mail alice@example.com");
    let (sess, ans) = redactor.request(&mut buf, &ureq, &mp_red).expect("red");
    assert!(has_audit(
        ans.records(),
        p::AUDIT_APPLIED,
        "batch.pii.redacted"
    ));
    let mut sess = sess.expect("session");
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let sent = String::from_utf8_lossy(&collect_up_body(up_ans.records())).into_owned();
    assert!(sent.contains("[REDACTED:EMAIL]"));
    assert!(!sent.contains("alice@example.com"));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Audit mode emits batch.pii.audited on non-batch upload
    let auditor = open_plane(br#"{"limits":{"pii_screening_mode":"audit"}}"#);
    let (sess, ans) = auditor.request(&mut buf, &ureq, &mp_ct).expect("audit");
    assert!(has_audit(
        ans.records(),
        p::AUDIT_APPLIED,
        "batch.pii.audited"
    ));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn r4_red_f06_unknown_anthropic_and_bedrock_status_fail_closed() {
    let ctx = BatchResponseCtx {
        busbar_batch_id: "batch_st",
        input_file_id: "file-1",
        endpoint: "/v1/chat/completions",
        model: Some("m"),
        completion_window: "24h",
        metadata: None,
        now_s: 1767000000,
    };
    assert!(
        translate_batch_response(
            "anthropic",
            &ctx,
            br#"{"id":"msgbatch_u","processing_status":"mystery_state","request_counts":{}}"#,
        )
        .is_err(),
        "unknown Anthropic processing_status must fail closed"
    );
    assert!(
        translate_batch_response(
            "bedrock",
            &ctx,
            br#"{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/u","status":"MysteryState"}"#,
        )
        .is_err(),
        "unknown Bedrock status must fail closed"
    );
    assert!(
        translate_batch_response(
            "bedrock",
            &ctx,
            br#"{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/u","status":42}"#,
        )
        .is_err(),
        "non-string Bedrock status must fail closed"
    );
    let omitted = translate_batch_response(
        "bedrock",
        &ctx,
        br#"{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/u"}"#,
    )
    .expect("absent status defaults to Submitted");
    assert_eq!(omitted.batch.status, BatchStatus::Validating);
}

#[test]
fn r4_red_f08_gemini_rq_project_prefix_plus_suffix_and_raw_cap() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f08"),
    }];
    let req = make_req(
        ROUTE_FILES_UPLOAD,
        p::RQ_PROJECT,
        "POST",
        "/v1/files",
        "",
        &hdrs,
        "",
    );

    // 1. Line 0 small + line 1 > MAX_PROJECTION_BYTES: Gemini must translate both prefix and suffix.
    let big_msg = "x".repeat(MAX_PROJECTION_BYTES + 4096);
    let jsonl = format!(
        "{}\n{{\"custom_id\":\"p2\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{{\"model\":\"gemini-2.5-pro\",\"messages\":[{{\"role\":\"user\",\"content\":\"{big_msg}\"}}]}}}}\n",
        r#"{"custom_id":"p1","method":"POST","url":"/v1/chat/completions","body":{"model":"gemini-2.5-pro","messages":[{"role":"user","content":"small"}]}}"#,
    );
    let mp = build_multipart("b-f08", "g.jsonl", "batch", jsonl.as_bytes());
    let (sess, ans) = plane.request(&mut buf, &req, &mp).expect("upload");
    assert_eq!(
        extract_fact_u64(ans.records(), fact::PJ_TEXT_COMPLETE),
        Some(0)
    );
    let mut sess = sess.expect("session");
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gem-main", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("gem up");
    let sent = collect_up_body(up_ans.records());
    let sent_str = String::from_utf8(sent).expect("utf8");
    let lines: Vec<&str> = sent_str.lines().collect();
    assert_eq!(lines.len(), 2, "both prefix and suffix must be translated");
    assert!(lines[0].contains("\"key\":\"p1\""));
    assert!(lines[1].contains("\"key\":\"p2\""));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. Huge non-projected raw field (> MAX_PROJECTION_BYTES) flips PJ_TEXT_COMPLETE to 0
    // and emits empty CONVERSATION (proving retain_open=false, not merely F04 allowlist).
    let pad = "z".repeat(MAX_PROJECTION_BYTES + 4096);
    let pad_jsonl = format!(
        r#"{{"custom_id":"pad1","method":"POST","url":"/v1/chat/completions","body":{{"model":"gpt-4o-mini","pad":"{pad}","messages":[{{"role":"user","content":"hi"}}]}}}}"#,
    ) + "\n";
    let mp_pad = build_multipart("b-f08", "pad.jsonl", "batch", pad_jsonl.as_bytes());
    let (sess, ans) = plane.request(&mut buf, &req, &mp_pad).expect("pad upload");
    assert_eq!(
        extract_fact_u64(ans.records(), fact::PJ_TEXT_COMPLETE),
        Some(0),
        "raw bytes exceeding MAX_PROJECTION_BYTES must flip retain_open=false and complete=0"
    );
    let pad_conv = ans
        .records()
        .flatten()
        .find(|r| r.tag == rtag::CONVERSATION)
        .map(|r| r.body);
    assert_eq!(
        pad_conv,
        Some(br#"{"messages":[]}"#.as_slice()),
        "raw-cap overflow must not retain or project pad1"
    );
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // 3. Whitespace-padded allowlisted line (> MAX_PROJECTION_BYTES) where F04 cannot clear complete.
    let ws = " ".repeat(MAX_PROJECTION_BYTES + 4096);
    let ws_jsonl = format!(
        r#"{{"custom_id":"ws1","method":"POST","url":"/v1/chat/completions","body":{{"model":"gpt-4o-mini",{ws}"messages":[{{"role":"user","content":"hi"}}]}}}}"#,
    ) + "\n";
    let mp_ws = build_multipart("b-f08", "ws.jsonl", "batch", ws_jsonl.as_bytes());
    let (sess, ans) = plane.request(&mut buf, &req, &mp_ws).expect("ws upload");
    assert_eq!(
        extract_fact_u64(ans.records(), fact::PJ_TEXT_COMPLETE),
        Some(0),
        "whitespace-padded allowlisted line exceeding MAX_PROJECTION_BYTES must flip complete=0"
    );
    let ws_conv = ans
        .records()
        .flatten()
        .find(|r| r.tag == rtag::CONVERSATION)
        .map(|r| r.body);
    assert_eq!(
        ws_conv,
        Some(br#"{"messages":[]}"#.as_slice()),
        "whitespace-padded allowlisted line exceeding MAX_PROJECTION_BYTES must emit empty CONVERSATION"
    );
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn r4_red_f09_openai_response_bounds_and_bedrock_model_bound() {
    let ctx = BatchResponseCtx {
        busbar_batch_id: "batch_b",
        input_file_id: "file-1",
        endpoint: "/v1/chat/completions",
        model: Some("gpt-4o-mini"),
        completion_window: "24h",
        metadata: None,
        now_s: 1767000000,
    };
    let long_model = "m".repeat(1000);
    let tampered = format!(
        r#"{{"id":"batch_up","object":"batch","endpoint":"/v1/evil","model":"{long_model}","errors":null,"input_file_id":"file-1","completion_window":"99h","status":"validating","output_file_id":null,"error_file_id":null,"created_at":1,"in_progress_at":null,"expires_at":null,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{{"total":1,"completed":0,"failed":0}},"metadata":null}}"#
    );
    let tr = translate_batch_response("openai", &ctx, tampered.as_bytes()).expect("translate");
    assert_eq!(tr.batch.endpoint, "/v1/chat/completions");
    assert_eq!(tr.batch.completion_window, "24h");
    assert!(tr.batch.model.as_deref().is_some_and(|m| m.len() <= 256));

    let mut meta = BTreeMap::new();
    for i in 0..17 {
        meta.insert(format!("k{i}"), String::from("v"));
    }
    let bad_meta = json::to_vec(&json::json!({
        "id": "batch_up2",
        "object": "batch",
        "endpoint": "/v1/chat/completions",
        "errors": null,
        "input_file_id": "file-1",
        "completion_window": "24h",
        "status": "validating",
        "output_file_id": null,
        "error_file_id": null,
        "created_at": 1,
        "in_progress_at": null,
        "expires_at": null,
        "finalizing_at": null,
        "completed_at": null,
        "failed_at": null,
        "expired_at": null,
        "cancelling_at": null,
        "cancelled_at": null,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "metadata": meta
    }))
    .expect("bad_meta");
    assert!(
        translate_batch_response("openai", &ctx, &bad_meta).is_err(),
        "oversized upstream metadata (>16 pairs) must fail"
    );

    let bed_long = format!(
        r#"{{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/b1","status":"Submitted","modelId":"{long_model}"}}"#
    );
    let bed_tr = translate_batch_response("bedrock", &ctx, bed_long.as_bytes()).expect("bed");
    assert!(bed_tr
        .batch
        .model
        .as_deref()
        .is_some_and(|m| m.len() <= 256));
}

#[test]
fn r4_red_f10_recover_results_does_not_overwrite_file_record() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let brec = json::to_vec(&json::json!({
        "id": "batch_f10",
        "upstream_id": "msgbatch_f10",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "work_ref": "wk_f10",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "claude-sonnet-4-20250514",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("brec");
    let rreq = make_req(
        ROUTE_RECOVERY,
        p::RQ_RECOVERY,
        "GET",
        "/_internal/batches/recover",
        "batch_id=batch_f10",
        &[],
        "wk_f10",
    );
    let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("recover");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_f10"), &brec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ended = br#"{"id":"msgbatch_f10","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","ended_at":"2026-12-28T01:00:00Z","results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_f10/results"}"#;
    let _ = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        ended,
    )
    .expect("ended");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd2");
    let res_line = concat!(
        r#"{"custom_id":"a1","result":{"type":"succeeded","message":{"id":"msg_10","model":"claude-sonnet-4-20250514","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":5,"output_tokens":3}}}}"#,
        "\n"
    );
    let ans2 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        res_line.as_bytes(),
    )
    .expect("results");
    assert!(
        !ans2.records().flatten().any(|r| r.tag == pt::COMMIT),
        "handle_recover_results_response must not blindly overwrite file:<out_id> via COMMIT"
    );
    assert!(
        !extract_stores(ans2.records()).contains_key(&file_key("file-out-batch_f10")),
        "handle_recover_results_response must not overwrite file:<out_id> via STORE"
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_red_f11_recover_upstream_deferred_skips_redundant_batch_store() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let created = parse_rfc3339_to_unix("2026-12-28T00:00:00Z").expect("created");
    let expires = parse_rfc3339_to_unix("2026-12-29T00:00:00Z").expect("expires");
    let ended_at = parse_rfc3339_to_unix("2026-12-28T01:00:00Z").expect("ended");
    let brec = json::to_vec(&json::json!({
        "id": "batch_f11",
        "upstream_id": "msgbatch_f11",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "work_ref": "wk_f11",
        "input_file_id": "file-1",
        "output_file_id": "file-out-batch_f11",
        "endpoint": "/v1/chat/completions",
        "model": "claude-sonnet-4-20250514",
        "completion_window": "24h",
        "status": "completed",
        "created_at": created,
        "in_progress_at": created,
        "expires_at": expires,
        "completed_at": ended_at,
        "request_counts": {"total": 1, "completed": 1, "failed": 0},
        "results_path": "/v1/messages/batches/msgbatch_f11/results",
        "usage_settled": false
    }))
    .expect("brec");
    let rreq = make_req(
        ROUTE_RECOVERY,
        p::RQ_RECOVERY,
        "GET",
        "/_internal/batches/recover",
        "batch_id=batch_f11",
        &[],
        "wk_f11",
    );
    let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("recover");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_f11"), &brec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ended = br#"{"id":"msgbatch_f11","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","expires_at":"2026-12-29T00:00:00Z","ended_at":"2026-12-28T01:00:00Z","results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_f11/results"}"#;
    let ans1 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        ended,
    )
    .expect("ended");
    assert!(ans1.records().flatten().any(|r| r.tag == pt::UP_NEW));
    assert!(
        !extract_stores(ans1.records()).contains_key(&batch_key("batch_f11")),
        "unchanged batch:<id> must not be overwritten during deferred RecoverUpstream"
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_red_f12_gemini_thought_parts_excluded_from_content() {
    let gem = concat!(
        r#"{"key":"t1","response":{"responseId":"r1","modelVersion":"gemini-2.5-pro","candidates":[{"content":{"parts":[{"thought":true,"text":"internal scratch"},{"text":"final answer"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":4,"thoughtsTokenCount":2}}}"#,
        "\n"
    );
    let (ok_jsonl, _, _) =
        translate_gemini_results_jsonl(gem.as_bytes(), "gemini-2.5-pro").expect("translate");
    let val: json::Value =
        json::parse_str(std::str::from_utf8(&ok_jsonl).expect("utf8").trim()).expect("json");
    let content = val
        .get("response")
        .and_then(|r| r.get("body"))
        .and_then(|b| b.get("choices"))
        .and_then(json::Value::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(json::Value::as_str);
    assert_eq!(content, Some("final answer"));
}

#[test]
fn r4_red_f13_responses_endpoint_usage_includes_token_details() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);

    for (proto, up_name, model, raw, want_cached, want_reason) in [
        (
            "anthropic",
            "anth-main",
            "claude-sonnet-4-20250514",
            concat!(
                r#"{"custom_id":"r1","result":{"type":"succeeded","message":{"id":"msg_u","model":"claude-sonnet-4-20250514","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"cache_read_input_tokens":4,"output_tokens":6}}}}"#,
                "\n"
            ),
            4u64,
            0u64,
        ),
        (
            "gemini",
            "gem-main",
            "gemini-2.5-pro",
            concat!(
                r#"{"key":"r1","response":{"responseId":"g_u","modelVersion":"gemini-2.5-pro","candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"cachedContentTokenCount":3,"candidatesTokenCount":4,"thoughtsTokenCount":2}}}"#,
                "\n"
            ),
            3u64,
            2u64,
        ),
    ] {
        let fid = format!("file-resp-{proto}");
        let frec = make_file_rec_json(FileRecSpec {
            id: &fid,
            upstream_id: if proto == "gemini" {
                "files/g_u"
            } else {
                "msgbatch_u"
            },
            upstream_name: up_name,
            protocol: proto,
            purpose: "batch_output",
            endpoint: "/v1/responses",
            bytes: 0,
            results_path: if proto == "gemini" {
                Some("files/g_u")
            } else {
                Some("/v1/messages/batches/msgbatch_u/results")
            },
            ..FileRecSpec::default()
        });
        let path = format!("/v1/files/{fid}/content");
        let req = make_req(ROUTE_FILES_CONTENT, 0, "GET", &path, "", &[], "");
        let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&file_key(&fid), &frec)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let target = make_target(proto, model, up_name, "{}");
        let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            raw.as_bytes(),
        )
        .expect("body");
        let (st, rbody) = extract_response(ans.records());
        assert_eq!(st, Some(200));
        let line: json::Value =
            json::parse_str(std::str::from_utf8(&rbody).expect("utf8").trim()).expect("line");
        let usage = line
            .get("response")
            .and_then(|r| r.get("body"))
            .and_then(|b| b.get("usage"))
            .expect("usage");
        assert_eq!(
            usage
                .get("input_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(json::Value::as_u64),
            Some(want_cached),
            "{proto} responses cached_tokens"
        );
        assert_eq!(
            usage
                .get("output_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(json::Value::as_u64),
            Some(want_reason),
            "{proto} responses reasoning_tokens"
        );
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }
}

#[test]
fn r4_red_f14_jsonl_accepts_bedrock_arn_model_id() {
    let arn_jsonl = br#"{"custom_id":"b1","method":"POST","url":"/v1/chat/completions","body":{"model":"arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-3-5-sonnet-20241022-v2:0","messages":[{"role":"user","content":"hi"}]}}
"#;
    assert!(
        analyze_batch_jsonl_opts(arn_jsonl, &Limits::default(), false).is_ok(),
        "streaming parser must accept Bedrock ARN modelId"
    );
    assert!(
        analyze_batch_jsonl_opts(arn_jsonl, &Limits::default(), true).is_ok(),
        "DOM parser must accept Bedrock ARN modelId"
    );
    let bad = br#"{"custom_id":"b2","method":"POST","url":"/v1/chat/completions","body":{"model":"arn:aws/../bad","messages":[{"role":"user","content":"hi"}]}}
"#;
    assert!(analyze_batch_jsonl_opts(bad, &Limits::default(), false).is_err());
    assert!(analyze_batch_jsonl_opts(bad, &Limits::default(), true).is_err());
}

#[test]
fn r4_red_f15_provider_options_rejects_empty_s3_bucket_and_bad_gemini_version() {
    for raw in [
        r#"{"s3_input_prefix":"s3://"}"#,
        r#"{"s3_output_prefix":"s3:///"}"#,
        r#"{"s3_output_prefix":"s3:///prefix"}"#,
        r#"{"gemini_api_version":"v1..beta"}"#,
        r#"{"gemini_api_version":"-v1"}"#,
        r#"{"gemini_api_version":"v1."}"#,
    ] {
        assert!(
            ProviderOptions::parse(raw).is_err(),
            "ProviderOptions::parse must reject {raw}"
        );
    }
    assert!(ProviderOptions::parse(
        r#"{"gemini_api_version":"v1_beta.2-rc1","s3_input_prefix":"s3://bkt/in"}"#
    )
    .is_ok());
}

#[test]
fn r4_red_f16_output_expires_after_applied_to_result_files() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let frec = make_file_rec_json(FileRecSpec {
        id: "file-exp16",
        upstream_id: "file-exp16",
        ..FileRecSpec::default()
    });
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let body = br#"{"input_file_id":"file-exp16","endpoint":"/v1/chat/completions","completion_window":"24h","output_expires_after":{"anchor":"created_at","seconds":7200}}"#;
    let (sess, _) = plane.request(&mut buf, &req, body).expect("req");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-exp16"), &frec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let resp = br#"{"id":"batch_exp16_up","object":"batch","endpoint":"/v1/chat/completions","model":"gpt-4o-mini","errors":null,"input_file_id":"file-exp16","completion_window":"24h","status":"completed","output_file_id":"file-out-16","error_file_id":"file-err-16","created_at":1767000000,"in_progress_at":1767000001,"expires_at":1767086400,"finalizing_at":null,"completed_at":1767000010,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":2,"completed":1,"failed":1},"metadata":null}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        resp,
    )
    .expect("resp");
    let stores = extract_stores(ans.records());
    let store_ttls = |recs: Records<'_>| -> BTreeMap<Vec<u8>, u64> {
        let mut map = BTreeMap::new();
        for rec in recs.flatten() {
            if rec.tag == pt::STORE {
                if let Ok((head, tail)) = rec.pod_tail::<p::StoreRec>() {
                    let klen = head.key_len as usize;
                    if let Some((k, _)) = tail.split_at_checked(klen) {
                        map.insert(k.to_vec(), head.ttl_s);
                    }
                }
            }
        }
        map
    };
    let ttls = store_ttls(ans.records());
    for fid in ["file-out-16", "file-err-16"] {
        let fr: FileRecord = json::parse(stores.get(&file_key(fid)).expect(fid)).expect("parse");
        let exp = fr.expires_at.expect("expires_at");
        assert_eq!(
            exp - fr.created_at,
            7200,
            "{fid} must use output_expires_after seconds"
        );
        assert_eq!(
            ttls.get(&file_key(fid)).copied(),
            Some(7200),
            "{fid} StoreRec.ttl_s must equal output_expires_after seconds"
        );
    }
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Async create -> stored validating BatchRecord -> GET poll -> completed with result files.
    let (sess, _) = plane.request(&mut buf, &req, body).expect("async req");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-exp16"), &frec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let validating = br#"{"id":"batch_exp16_async_up","object":"batch","endpoint":"/v1/chat/completions","model":"gpt-4o-mini","errors":null,"input_file_id":"file-exp16","completion_window":"24h","status":"validating","output_file_id":null,"error_file_id":null,"created_at":1767000000,"in_progress_at":null,"expires_at":1767086400,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":2,"completed":0,"failed":0},"metadata":null}"#;
    let create_ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        validating,
    )
    .expect("create resp");
    let (cst, cbody) = extract_response(create_ans.records());
    assert_eq!(cst, Some(200));
    let created: Batch = json::parse(&cbody).expect("created batch");
    let create_stores = extract_stores(create_ans.records());
    let persisted_batch = create_stores
        .get(&batch_key(&created.id))
        .expect("persisted batch")
        .clone();
    let _ = HostPlane::end(sess, &mut buf).expect("end create");

    let gpath = format!("/v1/batches/{}", created.id);
    let greq = make_req(ROUTE_BATCHES_GET, 0, "GET", &gpath, "", &[], "");
    let (sess, _) = plane.request(&mut buf, &greq, b"").expect("poll req");
    let mut sess = sess.expect("poll session");
    let glp = encode_lookup_hits(&[(&batch_key(&created.id), &persisted_batch)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &glp).expect("glp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("gup");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("ghd");
    let completed = br#"{"id":"batch_exp16_async_up","object":"batch","endpoint":"/v1/chat/completions","model":"gpt-4o-mini","errors":null,"input_file_id":"file-exp16","completion_window":"24h","status":"completed","output_file_id":"file-out-16a","error_file_id":"file-err-16a","created_at":1767000000,"in_progress_at":1767000001,"expires_at":1767086400,"finalizing_at":null,"completed_at":1767000010,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":2,"completed":1,"failed":1},"metadata":null}"#;
    let poll_ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        completed,
    )
    .expect("poll resp");
    let poll_stores = extract_stores(poll_ans.records());
    let poll_ttls = store_ttls(poll_ans.records());
    for fid in ["file-out-16a", "file-err-16a"] {
        let fr: FileRecord =
            json::parse(poll_stores.get(&file_key(fid)).expect(fid)).expect("parse async");
        let exp = fr.expires_at.expect("expires_at");
        assert_eq!(
            exp - fr.created_at,
            7200,
            "async {fid} must carry forward output_expires_after seconds"
        );
        assert_eq!(
            poll_ttls.get(&file_key(fid)).copied(),
            Some(7200),
            "async {fid} StoreRec.ttl_s must equal output_expires_after seconds"
        );
    }
    let _ = HostPlane::end(sess, &mut buf).expect("end poll");
}

#[test]
fn r4_red_f17_upload_clamps_store_ttl_and_gemini_expiration_time() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f17"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");

    // Capture current plugin clock via a baseline Gemini upload.
    let mp = build_multipart("b-f17", "a.txt", "user_data", b"hello");
    let (sess, _) = plane.request(&mut buf, &ureq, &mp).expect("base");
    let mut sess = sess.expect("session");
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gem-main", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans0 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        br#"{"file":{"name":"files/g0"}}"#,
    )
    .expect("ans0");
    let (_, b0) = extract_response(ans0.records());
    let f0: OpenAIFile = json::parse(&b0).expect("f0");
    let now = f0.created_at;
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    let target_exp = now + 7200;
    let exp_rfc = unix_to_rfc3339(target_exp);
    let (sess, _) = plane.request(&mut buf, &ureq, &mp).expect("gem exp");
    let mut sess = sess.expect("session");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let gem_body = format!(r#"{{"file":{{"name":"files/g1","expirationTime":"{exp_rfc}"}}}}"#);
    let ans1 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gem_body.as_bytes(),
    )
    .expect("ans1");
    let (_, b1) = extract_response(ans1.records());
    let f1: OpenAIFile = json::parse(&b1).expect("f1");
    assert_eq!(f1.expires_at, Some(target_exp));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // OpenAI upload with shorter expires_at clamps STORE ttl_s.
    let (sess, _) = plane.request(&mut buf, &ureq, &mp).expect("oai exp");
    let mut sess = sess.expect("session");
    let oai_target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &oai_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let oai_body = format!(
        r#"{{"id":"file-oai-exp","object":"file","bytes":5,"created_at":{now},"expires_at":{target_exp},"filename":"a.txt","purpose":"user_data","status":"processed"}}"#
    );
    let ans2 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        oai_body.as_bytes(),
    )
    .expect("ans2");
    let ttl_s = ans2.records().flatten().find_map(|rec| {
        if rec.tag == pt::STORE {
            rec.pod_tail::<p::StoreRec>().ok().map(|(h, _)| h.ttl_s)
        } else {
            None
        }
    });
    assert!(
        ttl_s.is_some_and(|t| (3600..=7200).contains(&t)),
        "OpenAI upload STORE TTL must clamp near upstream expires_at (~7200s), got {ttl_s:?}"
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_red_f18_metadata_redact_collision_and_post_redaction_size_limit() {
    let redactor = open_plane(br#"{"limits":{"pii_screening_mode":"redact"}}"#);
    let mut buf = HostPlane::buffer();
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");

    let collide = br#"{"input_file_id":"file-1","endpoint":"/v1/chat/completions","completion_window":"24h","metadata":{"a@example.com":"1","b@example.com":"2"}}"#;
    let (sess, ans) = redactor.request(&mut buf, &req, collide).expect("collide");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("pii_policy_violation"));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    let long_val = format!("{} a@b.co", "v".repeat(504));
    let overflow = json::to_vec(&json::json!({
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
        "metadata": {"note": long_val}
    }))
    .expect("overflow");
    let (sess, ans) = redactor
        .request(&mut buf, &req, &overflow)
        .expect("overflow");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("pii_policy_violation"));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn r4_red_f19_multipart_part_content_type_strict_rfc9110() {
    for bad_ct in [
        "notamimetype".to_owned(),
        format!("application/{}", "a".repeat(120)),
        "application/json; name=evil".to_owned(),
        "application/json; charset=utf-8; extra=1".to_owned(),
    ] {
        let body = format!(
            "--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n\
             --b1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.jsonl\"\r\nContent-Type: {bad_ct}\r\n\r\n{{}}\r\n\
             --b1--\r\n"
        );
        assert!(
            parse_file_upload("multipart/form-data; boundary=b1", body.as_bytes()).is_err(),
            "part Content-Type `{bad_ct}` must be rejected"
        );
    }
    for good_ct in [
        "application/jsonl",
        "text/plain; charset=utf-8",
        "application/json; charset=\"UTF-8\"",
    ] {
        let body = format!(
            "--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n\
             --b1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.jsonl\"\r\nContent-Type: {good_ct}\r\n\r\n{{}}\r\n\
             --b1--\r\n"
        );
        assert!(
            parse_file_upload("multipart/form-data; boundary=b1", body.as_bytes()).is_ok(),
            "valid part Content-Type `{good_ct}` must pass"
        );
    }
}

#[test]
fn r4_red_f20_upstream_invalid_provider_options_declines_attempt() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let mp = build_multipart("b-f20", "a.txt", "user_data", b"hi");
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f20"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("req");
    let mut sess = sess.expect("session");
    let bad_target = make_target(
        "bedrock",
        "claude",
        "bed-bad",
        r#"{"bedrock_role_arn":"not-valid"}"#,
    );
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &bad_target).expect("decline");
    assert_eq!(
        up_ans.status,
        Status::OK,
        "invalid ProviderOptions must decline attempt rather than aborting failover with R_CONFIG"
    );
    let declined = up_ans.records().flatten().any(|rec| {
        if rec.tag == pt::ATTEMPT {
            rec.pod_tail::<p::AttemptRec>()
                .is_ok_and(|(h, _)| h.verdict == p::ATT_DECLINE && h.class == p::FC_RETRY_ELSEWHERE)
        } else {
            false
        }
    });
    assert!(declined, "must emit ATT_DECLINE with FC_RETRY_ELSEWHERE");
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_red_f21_normalize_upstream_error_redacts_arn_s3_and_truncates() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let mp = build_multipart("b-f21", "a.txt", "user_data", b"hi");
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f21"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("req");
    let mut sess = sess.expect("session");
    let target = make_target("gemini", "gemini-2.5-pro", "gem-main", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let head = encode_up_head(400);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let raw_msg = format!(
        "denied role arn:aws:iam::123456789012:role/SecretRole bucket s3://secret-bkt/key.jsonl {}",
        "x".repeat(2048)
    );
    let err_json = json::to_vec(&json::json!({"error": {"message": raw_msg}})).expect("err");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        &err_json,
    )
    .expect("err body");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert!(err.error.message.contains("[redacted]"));
    assert!(!err.error.message.contains("arn:"));
    assert!(!err.error.message.contains("s3://"));
    assert!(err.error.message.len() <= 1024);
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_red_f22_rewrite_empty_items_rejects_invalid_conversation() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let mp = build_multipart("b-f22", "a.txt", "user_data", b"hi");
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f22"),
    }];
    let req = make_req(
        ROUTE_FILES_UPLOAD,
        p::RQ_PROJECT,
        "POST",
        "/v1/files",
        "",
        &hdrs,
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, &mp).expect("req");
    let mut sess = sess.expect("session");
    let bad = HostPlane::rewrite(&mut sess, &mut buf, b"not json").expect("rw bad");
    assert_eq!(bad.status, Status::REFUSED);
    let mismatch = HostPlane::rewrite(
        &mut sess,
        &mut buf,
        br#"{"messages":[{"role":"user","content":"injected"}]}"#,
    )
    .expect("rw mismatch");
    assert_eq!(mismatch.status, Status::REFUSED);
    let ok = HostPlane::rewrite(&mut sess, &mut buf, br#"{"messages":[]}"#).expect("rw ok");
    assert_eq!(ok.status, Status::OK);
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_red_f23_encode_batch_record_keeps_prefix_of_large_errors() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let prev = json::to_vec(&json::json!({
        "id": "batch_f23",
        "upstream_id": "batch_f23_up",
        "upstream_name": "openai-primary",
        "protocol": "openai",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
        "status": "validating",
        "created_at": 1767000000u64,
        "request_counts": {"total": 32, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("prev");
    let ctrl_msg = "\x01".repeat(1024);
    let errors_data: Vec<json::Value> = (0..32)
        .map(|i| {
            json::json!({
                "code": "invalid_request",
                "message": ctrl_msg,
                "param": "body",
                "line": i + 1
            })
        })
        .collect();
    let resp = json::to_vec(&json::json!({
        "id": "batch_f23_up",
        "object": "batch",
        "endpoint": "/v1/chat/completions",
        "errors": {"object": "list", "data": errors_data},
        "input_file_id": "file-1",
        "completion_window": "24h",
        "status": "failed",
        "output_file_id": null,
        "error_file_id": null,
        "created_at": 1767000000u64,
        "in_progress_at": null,
        "expires_at": null,
        "finalizing_at": null,
        "completed_at": null,
        "failed_at": 1767000010u64,
        "expired_at": null,
        "cancelling_at": null,
        "cancelled_at": null,
        "request_counts": {"total": 32, "completed": 0, "failed": 32},
        "metadata": null
    }))
    .expect("resp");

    let req = make_req(
        ROUTE_BATCHES_GET,
        0,
        "GET",
        "/v1/batches/batch_f23",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("get");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_f23"), &prev)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        &resp,
    )
    .expect("poll");
    let stores = extract_stores(ans.records());
    let bbytes = stores.get(&batch_key("batch_f23")).expect("batch stored");
    assert!(bbytes.len() <= 56 * 1024);
    let brec: BatchRecord = json::parse(bbytes).expect("BatchRecord");
    let errs = brec
        .errors
        .expect("errors prefix must be retained instead of wiped to None");
    assert!(!errs.data.is_empty() && errs.data.len() < 32);
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_red_f24_gemini_results_missing_or_empty_key_rejected() {
    assert!(
        translate_gemini_results_jsonl(
            br#"{"response":{"candidates":[]}}
"#,
            "gemini-2.5-pro",
        )
        .is_err(),
        "Gemini result line missing `key` must fail closed"
    );
    assert!(
        translate_gemini_results_jsonl(
            br#"{"key":"","status":{"code":3,"message":"err"}}
"#,
            "gemini-2.5-pro",
        )
        .is_err(),
        "Gemini result line with empty `key` must fail closed"
    );
}

#[test]
fn r4_red_f25_anthropic_invalid_items_rejected_before_work_open() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let bad_jsonl = br#"{"custom_id":"bad id!","method":"POST","url":"/v1/chat/completions","body":{"model":"claude-sonnet-4-20250514","messages":[{"role":"user","content":"hi"}]}}
"#;
    let fjson = make_file_rec_json(FileRecSpec {
        id: "file-anth-bad",
        upstream_id: "file-anth-bad",
        upstream_name: "anth-main",
        protocol: "anthropic",
        chunk_count: 1,
        bytes: bad_jsonl.len() as u64,
        inline_only: true,
        ..FileRecSpec::default()
    });
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let body = br#"{"input_file_id":"file-anth-bad","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, body).expect("create");
    let mut sess = sess.expect("session");
    let lp1 = encode_lookup_hits(&[(&file_key("file-anth-bad"), &fjson)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp1).expect("lp1");
    let lp2 = encode_lookup_hits(&[(b"file_chunk:file-anth-bad:0000", bad_jsonl.as_slice())]);
    let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp2).expect("lp2");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("invalid_jsonl"));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::WORK));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::FORWARD));
    let _ = HostPlane::end(sess, &mut buf);
}

#[test]
fn r4_red_f28_recovery_route_requires_rq_recovery_and_safe_batch_id() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let no_flag = make_req(
        ROUTE_RECOVERY,
        0,
        "GET",
        "/_internal/batches/recover",
        "batch_id=batch_1",
        &[],
        "wk_1",
    );
    let (_, ans) = plane.request(&mut buf, &no_flag, b"").expect("no flag");
    assert_eq!(ans.status, Status::REFUSED);
    assert_eq!(ans.fail().map(|(c, _)| c), Some(refused::R_DENIED));

    let bad_bid = make_req(
        ROUTE_RECOVERY,
        p::RQ_RECOVERY,
        "GET",
        "/_internal/batches/recover",
        "batch_id=../etc",
        &[],
        "wk_1",
    );
    let (sess, ans) = plane.request(&mut buf, &bad_bid, b"").expect("bad bid");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FINISH));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::LOOKUP));
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn r4_red_f29_filename_control_chars_rejected_and_audit_redacts_filename() {
    let ctrl_mp = build_multipart("b-ctrl", "bad\x07name.jsonl", "batch", b"{}\n");
    assert!(
        parse_file_upload("multipart/form-data; boundary=b-ctrl", &ctrl_mp).is_err(),
        "ASCII control bytes in filename must be rejected"
    );

    let mut buf = HostPlane::buffer();
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f29"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let mp = build_multipart("b-f29", "alice@example.com.txt", "user_data", b"clean");

    let blocker = open_plane(br#"{"limits":{"pii_screening_mode":"block"}}"#);
    let (sess, ans) = blocker.request(&mut buf, &ureq, &mp).expect("block");
    assert_eq!(
        extract_audit_resource(ans.records(), p::AUDIT_REJECTED, "batch.pii.blocked").as_deref(),
        Some("files.upload")
    );
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    let auditor = open_plane(br#"{"limits":{"pii_screening_mode":"audit"}}"#);
    let (sess, ans) = auditor.request(&mut buf, &ureq, &mp).expect("audit");
    assert_eq!(
        extract_audit_resource(ans.records(), p::AUDIT_APPLIED, "batch.pii.audited").as_deref(),
        Some("files.upload")
    );
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn r4_red_f30_gemini_non_batch_upload_preserves_content_type() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let mp = concat!(
        "--b-f30\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nuser_data\r\n",
        "--b-f30\r\nContent-Disposition: form-data; name=\"file\"; filename=\"note.txt\"\r\nContent-Type: text/plain\r\n\r\nhello\r\n",
        "--b-f30--\r\n"
    );
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f30"),
    }];
    let req = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, _) = plane.request(&mut buf, &req, mp.as_bytes()).expect("req");
    let mut sess = sess.expect("session");
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gem-main", "{}");
    let up_ans = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let sent_ct = up_ans.records().flatten().find_map(|rec| {
        if rec.tag == rtag::PAIR {
            rec.pair().ok().and_then(|(k, v)| {
                k.eq_ignore_ascii_case("content-type")
                    .then_some(v)
                    .and_then(|b| std::str::from_utf8(b).ok())
            })
        } else {
            None
        }
    });
    assert_eq!(sent_ct, Some("text/plain"));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_red_f31_create_batch_preserves_counts_when_total_zero() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let frec = make_file_rec_json(FileRecSpec {
        id: "file-f31",
        upstream_id: "file-f31",
        ..FileRecSpec::default()
    });
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let body = br#"{"input_file_id":"file-f31","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, body).expect("create");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-f31"), &frec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let resp = br#"{"id":"batch_f31_up","object":"batch","endpoint":"/v1/chat/completions","model":"gpt-4o-mini","errors":null,"input_file_id":"file-f31","completion_window":"24h","status":"in_progress","output_file_id":null,"error_file_id":null,"created_at":1767000000,"in_progress_at":1767000001,"expires_at":1767086400,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":0,"completed":2,"failed":1},"metadata":null}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        resp,
    )
    .expect("resp");
    let (_, bbody) = extract_response(ans.records());
    let b: Batch = json::parse(&bbody).expect("Batch");
    assert_eq!(b.request_counts.total, 3);
    assert_eq!(b.request_counts.completed, 2);
    assert_eq!(b.request_counts.failed, 1);
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_red_f32_content_disposition_quote_aware_parsing() {
    let mp = concat!(
        "--b-q\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n",
        "--b-q\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a;name=purpose;b.jsonl\"\r\nContent-Type: application/jsonl\r\n\r\n{}\r\n",
        "--b-q--\r\n"
    );
    let parsed = parse_file_upload("multipart/form-data; boundary=b-q", mp.as_bytes())
        .expect("semicolon in quoted filename");
    assert_eq!(parsed.filename, "a;name=purpose;b.jsonl");
    assert_eq!(parsed.purpose, "batch");

    let esc = concat!(
        "--b-q\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n",
        "--b-q\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a\\\"b.jsonl\"\r\nContent-Type: application/jsonl\r\n\r\n{}\r\n",
        "--b-q--\r\n"
    );
    let parsed_esc = parse_file_upload("multipart/form-data; boundary=b-q", esc.as_bytes())
        .expect("escaped quote in filename");
    assert_eq!(parsed_esc.filename, "a\"b.jsonl");
}

#[test]
fn r4_red_f33_oversized_translated_anthropic_gemini_payload_returns_413() {
    let plane = open_plane(br#"{"limits":{"max_file_bytes":1024}}"#);
    let mut buf = HostPlane::buffer();
    let mut jsonl = String::new();
    for i in 0..10 {
        jsonl.push_str(&format!(
            r#"{{"custom_id":"r{i}","method":"POST","url":"/v1/completions","body":{{"model":"m","prompt":"hello"}}}}"#
        ));
        jsonl.push('\n');
    }
    assert!(jsonl.len() < 1024);

    for (proto, up_name, model) in [
        ("anthropic", "anth-main", "claude-sonnet-4-20250514"),
        ("gemini", "gem-main", "gemini-2.5-pro"),
    ] {
        let fid = format!("file-413-{proto}");
        let fjson = make_file_rec_json(FileRecSpec {
            id: &fid,
            upstream_id: if proto == "gemini" { "" } else { &fid },
            upstream_name: up_name,
            protocol: proto,
            endpoint: "/v1/completions",
            chunk_count: 1,
            bytes: jsonl.len() as u64,
            inline_only: proto == "anthropic",
            ..FileRecSpec::default()
        });
        let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
        let body = format!(
            r#"{{"input_file_id":"{fid}","endpoint":"/v1/completions","completion_window":"24h"}}"#
        );
        let (sess, _) = plane
            .request(&mut buf, &req, body.as_bytes())
            .expect("create");
        let mut sess = sess.expect("session");
        let lp1 = encode_lookup_hits(&[(&file_key(&fid), &fjson)]);
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp1).expect("lp1");
        let ckey = format!("file_chunk:{fid}:0000");
        let lp2 = encode_lookup_hits(&[(ckey.as_bytes(), jsonl.as_bytes())]);
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp2).expect("lp2");
        let target = make_target(proto, model, up_name, "{}");
        let up_ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("413");
        let (st, rbody) = extract_response(up_ans.records());
        assert_eq!(
            st,
            Some(413),
            "{proto} oversized translation must return 413"
        );
        let err: ErrorResponse = json::parse(&rbody).expect("err");
        assert_eq!(err.error.code.as_deref(), Some("file_too_large"));
        let _ = HostPlane::end(sess, &mut buf);
    }
}

#[test]
fn r4_red_f34_bedrock_file_content_501_audits_and_distinguishes_input() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let bed_target = make_target("bedrock", "claude", "bed-main", "{}");

    for (purpose, want_code) in [
        ("batch", "bedrock_s3_input_only"),
        ("batch_output", "bedrock_s3_output_only"),
    ] {
        let fid = format!("file-bed-{purpose}");
        let frec = make_file_rec_json(FileRecSpec {
            id: &fid,
            upstream_id: "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/j1",
            upstream_name: "bed-main",
            protocol: "bedrock",
            purpose,
            ..FileRecSpec::default()
        });
        let path = format!("/v1/files/{fid}/content");
        let req = make_req(ROUTE_FILES_CONTENT, 0, "GET", &path, "", &[], "");
        let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&file_key(&fid), &frec)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let up_ans = HostPlane::upstream(&mut sess, &mut buf, &bed_target).expect("501");
        let (st, rbody) = extract_response(up_ans.records());
        assert_eq!(st, Some(501));
        assert!(has_audit(
            up_ans.records(),
            p::AUDIT_REJECTED,
            "file.content.unsupported"
        ));
        let err: ErrorResponse = json::parse(&rbody).expect("err");
        assert_eq!(err.error.code.as_deref(), Some(want_code));
        assert!(!err.error.message.contains("s3_output_prefix"));
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }
}

#[test]
fn r4_red_f35_list_files_and_batches_fail_closed_on_corrupt_record() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();

    let freq = make_req(ROUTE_FILES_LIST, 0, "GET", "/v1/files", "", &[], "");
    let (sess, _) = plane.request(&mut buf, &freq, b"").expect("list files");
    let mut sess = sess.expect("session");
    let lp_f = encode_lookup_hits(&[(&file_key("corrupt"), b"{not-json")]);
    let ans_f =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f).expect("lp_f");
    assert_eq!(ans_f.status, Status::FAILED);
    let _ = HostPlane::end(sess, &mut buf);

    let breq = make_req(ROUTE_BATCHES_LIST, 0, "GET", "/v1/batches", "", &[], "");
    let (sess, _) = plane.request(&mut buf, &breq, b"").expect("list batches");
    let mut sess = sess.expect("session");
    let lp_b = encode_lookup_hits(&[(&batch_key("corrupt"), b"{not-json")]);
    let ans_b =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_b).expect("lp_b");
    assert_eq!(ans_b.status, Status::FAILED);
    let _ = HostPlane::end(sess, &mut buf);
}

#[test]
fn r4_red_f36_openai_delete_file_200_empty_body_rejected_204_allowed() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let frec = make_file_rec_json(FileRecSpec {
        id: "file-del36",
        upstream_id: "file-del36",
        ..FileRecSpec::default()
    });
    let req = make_req(
        ROUTE_FILES_DELETE,
        0,
        "DELETE",
        "/v1/files/file-del36",
        "",
        &[],
        "",
    );

    // 200 with empty body -> 502, no pt::DELETE
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("del 200");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-del36"), &frec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let h200 = encode_up_head(200);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &h200).expect("h");
    let ans200 =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_END, b"").expect("empty 200");
    assert_eq!(extract_response(ans200.records()).0, Some(502));
    assert!(!ans200.records().flatten().any(|r| r.tag == pt::DELETE));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 204 with empty body -> 200 deleted: true + pt::DELETE
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("del 204");
    let mut sess = sess.expect("session");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let h204 = encode_up_head(204);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &h204).expect("h");
    let ans204 =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_END, b"").expect("empty 204");
    let (st, rbody) = extract_response(ans204.records());
    assert_eq!(st, Some(200));
    let del: DeleteFileResponse = json::parse(&rbody).expect("del");
    assert!(del.deleted);
    assert!(ans204.records().flatten().any(|r| r.tag == pt::DELETE));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_red_f37_commit_file_update_overflow_fails_closed() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let huge_name = "f".repeat(57 * 1024);
    let frec = json::to_vec(&json::json!({
        "id": "file-out-ovf",
        "upstream_id": "msgbatch_ovf",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "filename": huge_name,
        "purpose": "batch_output",
        "bytes": 0u64,
        "sha256_hex": "",
        "created_at": 1767000000u64,
        "item_count": 1u64,
        "primary_model": "claude-sonnet-4-20250514",
        "endpoint": "/v1/chat/completions",
        "results_path": "/v1/messages/batches/msgbatch_ovf/results",
        "is_error_projection": false
    }))
    .expect("frec");
    let req = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-out-ovf/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-out-ovf"), &frec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let res_line = concat!(
        r#"{"custom_id":"a1","result":{"type":"succeeded","message":{"id":"msg_o","model":"claude-sonnet-4-20250514","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}}}"#,
        "\n"
    );
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        res_line.as_bytes(),
    )
    .expect("body");
    assert_eq!(
        ans.status,
        Status::FAILED,
        "oversized FileRecord update in commit_file_update_if_present must fail closed"
    );
    let _ = HostPlane::end(sess, &mut buf);
}

#[test]
fn r4_red_f39_translate_anthropic_create_rejects_empty_items() {
    let err = translate_create_batch(&CreateBatchInput {
        protocol: "anthropic",
        busbar_batch_id: "batch_empty",
        model: "claude-sonnet-4-20250514",
        endpoint: "/v1/chat/completions",
        input_file_id: "file-1",
        upstream_file_id: "file-1",
        completion_window: "24h",
        metadata: None,
        output_expires_after: None,
        items: &[],
        opts: &ProviderOptions::default(),
    });
    assert!(matches!(err, Err(TranslateError::Invalid(_))));
}

#[test]
fn r4_red_f40_public_analyze_batch_jsonl_retains_all_items_past_4mib() {
    let big = "a".repeat(1_000_000);
    let mut jsonl = String::new();
    for i in 0..5 {
        jsonl.push_str(&format!(
            r#"{{"custom_id":"big-{i}","method":"POST","url":"/v1/chat/completions","body":{{"model":"gpt-4o-mini","messages":[{{"role":"user","content":"{big}"}}]}}}}"#
        ));
        jsonl.push('\n');
    }
    let analysis =
        analyze_batch_jsonl(jsonl.as_bytes(), &Limits::default()).expect("analyze >4 MiB");
    assert_eq!(analysis.items.len(), 5);
}

#[test]
fn r4_red_f41_provider_options_serde_deserialize_validates() {
    assert!(json::parse_str::<ProviderOptions>(r#"{"s3_input_prefix":"http://bad"}"#).is_err());
    assert!(json::parse_str::<ProviderOptions>(r#"{"gemini_api_version":".."}"#).is_err());
    assert!(json::parse_str::<ProviderOptions>(r#"{"batch_discount_percent":101}"#).is_err());
    let ok: ProviderOptions =
        json::parse_str(r#"{"gemini_api_version":"v1beta","s3_input_prefix":"s3://bkt/in"}"#)
            .expect("valid ProviderOptions");
    assert_eq!(ok.gemini_api_version(), "v1beta");
}

#[test]
fn r4_red_f42_head_read_minimal_content_type_only() {
    let plane = open_plane(b"{}");
    let head_reads: Vec<String> = plane
        .describe()
        .flatten()
        .filter(|rec| rec.tag == pt::D_HEAD_READ)
        .filter_map(|rec| rec.text().ok().map(str::to_owned))
        .collect();
    assert_eq!(head_reads, vec!["content-type"]);
}

fn extract_fact_text(recs: Records<'_>, key: u32) -> Option<String> {
    for rec in recs.flatten() {
        if rec.tag == rtag::FACT_TEXT {
            if let Ok((hdr, tail)) = rec.pod_tail::<FactTextRec>() {
                if hdr.key == key {
                    return std::str::from_utf8(tail).ok().map(str::to_owned);
                }
            }
        }
    }
    None
}

fn decode_run_usage(recs: Records<'_>) -> Option<(String, Vec<u8>)> {
    for rec in recs.flatten() {
        if rec.tag == pt::RUN_USAGE {
            let mut wref = None;
            let mut evidence = None;
            for sub in rec.nested().flatten() {
                match sub.tag {
                    pt::WK_REF => wref = sub.text().ok().map(str::to_owned),
                    pt::RU_EVIDENCE => evidence = Some(sub.body.to_vec()),
                    _ => {}
                }
            }
            if let (Some(w), Some(e)) = (wref, evidence) {
                return Some((w, e));
            }
        }
    }
    None
}

fn decode_work_open(recs: Records<'_>) -> Option<(u32, String, u32)> {
    for rec in recs.flatten() {
        if rec.tag == pt::WORK {
            if let Ok((hdr, tail)) = rec.pod_tail::<p::WorkRec>() {
                let mut target = None;
                let mut lifetime = None;
                for sub in Records::new(tail).flatten() {
                    match sub.tag {
                        pt::WK_TARGET => target = sub.text().ok().map(str::to_owned),
                        pt::WK_LIFETIME => lifetime = sub.pod::<U32Rec>().ok().map(|u| u.value),
                        _ => {}
                    }
                }
                if let (Some(t), Some(l)) = (target, lifetime) {
                    return Some((hdr.op, t, l));
                }
            }
        }
    }
    None
}

fn compile_openapi_def(def_name: &str) -> SchemaCheck {
    const PINNED_SPEC: &[u8] =
        include_bytes!("../../testing/conformance/spec/openai-batch-files-openapi.json");
    let root: json::Value = json::parse(PINNED_SPEC).expect("spec json");
    let defs = root.get("$defs").expect("$defs");
    let wrapper = json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": defs,
        "$ref": format!("#/$defs/{def_name}"),
    });
    SchemaCheck::new(&json::to_vec(&wrapper).expect("wrapper")).expect("compile schema")
}

#[test]
fn r4_cov_f47_json_max_depth_guard_streaming_and_dom() {
    let ok_open = "[".repeat(json::MAX_JSON_DEPTH - 2);
    let ok_close = "]".repeat(json::MAX_JSON_DEPTH - 2);
    let ok_line = format!(
        r#"{{"custom_id":"d-ok","method":"POST","url":"/v1/chat/completions","body":{{"model":"gpt-4o-mini","a":{ok_open}1{ok_close}}}}}"#
    ) + "\n";
    assert!(analyze_batch_jsonl_opts(ok_line.as_bytes(), &Limits::default(), false).is_ok());
    assert!(analyze_batch_jsonl_opts(ok_line.as_bytes(), &Limits::default(), true).is_ok());

    let bad_open = "[".repeat(json::MAX_JSON_DEPTH - 1);
    let bad_close = "]".repeat(json::MAX_JSON_DEPTH - 1);
    let bad_arr = format!(
        r#"{{"custom_id":"d-bad","method":"POST","url":"/v1/chat/completions","body":{{"model":"gpt-4o-mini","a":{bad_open}1{bad_close}}}}}"#
    ) + "\n";
    let bad_obj_open = "{\"a\":".repeat(json::MAX_JSON_DEPTH - 1);
    let bad_obj_close = "}".repeat(json::MAX_JSON_DEPTH - 1);
    let bad_obj = format!(
        r#"{{"custom_id":"d-obj","method":"POST","url":"/v1/chat/completions","body":{{"model":"gpt-4o-mini","a":{bad_obj_open}1{bad_obj_close}}}}}"#
    ) + "\n";

    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f47"),
    }];
    for payload in [&bad_arr, &bad_obj] {
        assert!(analyze_batch_jsonl_opts(payload.as_bytes(), &Limits::default(), false).is_err());
        assert!(analyze_batch_jsonl_opts(payload.as_bytes(), &Limits::default(), true).is_err());
        let mp = build_multipart("b-f47", "deep.jsonl", "batch", payload.as_bytes());
        for flags in [0u32, p::RQ_PROJECT] {
            let req = make_req(
                ROUTE_FILES_UPLOAD,
                flags,
                "POST",
                "/v1/files",
                "",
                &hdrs,
                "",
            );
            let (sess, ans) = plane.request(&mut buf, &req, &mp).expect("deep upload");
            let (st, rbody) = extract_response(ans.records());
            assert_eq!(st, Some(400));
            let err: ErrorResponse = json::parse(&rbody).expect("err");
            assert_eq!(err.error.code.as_deref(), Some("invalid_jsonl"));
            if let Some(s) = sess {
                let _ = HostPlane::end(s, &mut buf);
            }
        }
    }
}

#[test]
fn r4_cov_f48_anthropic_split_brain_stale_file_record_and_post_dl_recovery() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let res_line = concat!(
        r#"{"custom_id":"a1","result":{"type":"succeeded","message":{"id":"msg_48","model":"claude-sonnet-4-20250514","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":8,"output_tokens":4}}}}"#,
        "\n"
    );

    let mut store: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let brec_settled = json::to_vec(&json::json!({
        "id": "batch_f48",
        "upstream_id": "msgbatch_f48",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "work_ref": "wk_f48",
        "input_file_id": "file-1",
        "output_file_id": "file-out-batch_f48",
        "endpoint": "/v1/chat/completions",
        "model": "claude-sonnet-4-20250514",
        "completion_window": "24h",
        "status": "completed",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 1, "failed": 0},
        "results_path": "/v1/messages/batches/msgbatch_f48/results",
        "usage_settled": true
    }))
    .expect("brec");
    let frec_stale = json::to_vec(&json::json!({
        "id": "file-out-batch_f48",
        "upstream_id": "msgbatch_f48",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "filename": "batch_f48-output.jsonl",
        "purpose": "batch_output",
        "bytes": 0u64,
        "sha256_hex": "",
        "created_at": 1767000000u64,
        "item_count": 1u64,
        "primary_model": "claude-sonnet-4-20250514",
        "endpoint": "/v1/chat/completions",
        "results_path": "/v1/messages/batches/msgbatch_f48/results",
        "is_error_projection": false,
        "batch_id": "batch_f48",
        "work_ref": "wk_f48",
        "usage_settled": false
    }))
    .expect("frec");
    store.insert(batch_key("batch_f48"), brec_settled.clone());
    store.insert(file_key("file-out-batch_f48"), frec_stale.clone());

    let creq = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-out-batch_f48/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &creq, b"").expect("content");
    let mut sess = sess.expect("session");
    let lp_f = encode_lookup_hits(&[(&file_key("file-out-batch_f48"), &frec_stale)]);
    let ans_f =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f).expect("lp_f");
    assert!(ans_f.records().flatten().any(|r| r.tag == pt::LOOKUP));
    let lp_b = encode_lookup_hits(&[(&batch_key("batch_f48"), &brec_settled)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_b).expect("lp_b");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans_dl = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        res_line.as_bytes(),
    )
    .expect("dl");
    assert!(!ans_dl.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    let (preds, puts) = extract_commit_puts(ans_dl.records());
    assert!(preds
        .iter()
        .any(|(k, f)| k == &file_key("file-out-batch_f48")
            && *f == (commit::REC_CALLER | commit::PRED_PRESENT)));
    let repaired: FileRecord =
        json::parse(puts.get(&file_key("file-out-batch_f48")).expect("repaired")).expect("parse");
    assert!(repaired.usage_settled);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Post-download ROUTE_RECOVERY short-circuits with FINISH and zero RUN_USAGE.
    let rreq = make_req(
        ROUTE_RECOVERY,
        p::RQ_RECOVERY,
        "GET",
        "/_internal/batches/recover",
        "batch_id=batch_f48",
        &[],
        "wk_f48",
    );
    let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("recover");
    let mut sess = sess.expect("session");
    let ans_r =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_b).expect("lp_b");
    assert!(ans_r.records().flatten().any(|r| r.tag == pt::FINISH));
    assert!(!ans_r.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_cov_f49_decode_run_usage_work_open_and_routing_facts() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);

    // W_MEMBER on upload forward
    let jsonl = concat!(
        r#"{"custom_id":"w1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}"#,
        "\n"
    );
    let mp = build_multipart("b-f49", "w.jsonl", "batch", jsonl.as_bytes());
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f49"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (sess, ans_u) = plane.request(&mut buf, &ureq, &mp).expect("upload");
    assert_eq!(
        extract_fact_text(ans_u.records(), p::W_MEMBER).as_deref(),
        Some("gpt-4o-mini")
    );
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }

    // CreateBatch emits W_UPSTREAM + decoded WORK_OPEN
    let frec = make_file_rec_json(FileRecSpec {
        id: "file-f49",
        upstream_id: "file-f49",
        upstream_name: "openai-f49",
        ..FileRecSpec::default()
    });
    let creq = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let cbody = br#"{"input_file_id":"file-f49","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &creq, cbody).expect("create");
    let mut sess = sess.expect("session");
    let lp_f = encode_lookup_hits(&[(&file_key("file-f49"), &frec)]);
    let ans_c =
        HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f).expect("lp");
    assert_eq!(
        extract_fact_text(ans_c.records(), p::W_UPSTREAM).as_deref(),
        Some("openai-f49")
    );
    let (wop, wtarget, wlife) = decode_work_open(ans_c.records()).expect("WORK_OPEN");
    assert_eq!(wop, p::WORK_OPEN);
    assert!(wtarget.starts_with("/_internal/batches/recover?batch_id=batch_"));
    assert_eq!(wlife, 86_400);
    let _ = HostPlane::end(sess, &mut buf);

    // W_UPSTREAM on GetBatch, CancelBatch, DeleteFile, FileContent, Recovery + decoded RUN_USAGE
    let brec = json::to_vec(&json::json!({
        "id": "batch_f49",
        "upstream_id": "batch_f49_up",
        "upstream_name": "openai-f49",
        "protocol": "openai",
        "work_ref": "wk_f49",
        "input_file_id": "file-f49",
        "endpoint": "/v1/chat/completions",
        "model": "gpt-4o-mini",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("brec");
    let lp_b = encode_lookup_hits(&[(&batch_key("batch_f49"), &brec)]);
    for (route, flags, method, path, query, lp, want_up) in [
        (
            ROUTE_BATCHES_GET,
            0,
            "GET",
            "/v1/batches/batch_f49",
            "",
            &lp_b,
            "openai-f49",
        ),
        (
            ROUTE_BATCHES_CANCEL,
            0,
            "POST",
            "/v1/batches/batch_f49/cancel",
            "",
            &lp_b,
            "openai-f49",
        ),
        (
            ROUTE_FILES_DELETE,
            0,
            "DELETE",
            "/v1/files/file-f49",
            "",
            &lp_f,
            "openai-f49",
        ),
        (
            ROUTE_FILES_CONTENT,
            0,
            "GET",
            "/v1/files/file-f49/content",
            "",
            &lp_f,
            "openai-f49",
        ),
        (
            ROUTE_RECOVERY,
            p::RQ_RECOVERY,
            "GET",
            "/_internal/batches/recover",
            "batch_id=batch_f49",
            &lp_b,
            "openai-f49",
        ),
    ] {
        let r = make_req(route, flags, method, path, query, &[], "wk_f49");
        let (sess, _) = plane.request(&mut buf, &r, b"").expect(path);
        let mut sess = sess.expect("session");
        let ans = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, lp).expect("lp");
        assert_eq!(
            extract_fact_text(ans.records(), p::W_UPSTREAM).as_deref(),
            Some(want_up),
            "W_UPSTREAM on {path}"
        );
        if route == ROUTE_RECOVERY {
            let target = make_target("openai", "gpt-4o-mini", "openai-f49", "{}");
            let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
            let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head)
                .expect("hd");
            let done = br#"{"id":"batch_f49_up","object":"batch","endpoint":"/v1/chat/completions","errors":null,"input_file_id":"file-f49","completion_window":"24h","status":"completed","output_file_id":null,"error_file_id":null,"created_at":1767000000,"in_progress_at":1767000001,"expires_at":1767086400,"finalizing_at":null,"completed_at":1767000010,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":1,"completed":1,"failed":0},"usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":15},"metadata":null}"#;
            let ans_d = HostPlane::piece(
                &mut sess,
                &mut buf,
                p::FROM_UPSTREAM,
                p::P_BODY | p::P_END,
                done,
            )
            .expect("done");
            let (wref, ev) = decode_run_usage(ans_d.records()).expect("RUN_USAGE");
            assert_eq!(wref, "wk_f49");
            assert_eq!(ev.as_slice(), sha256_bytes(done).as_slice());
        }
        let _ = HostPlane::end(sess, &mut buf);
    }
}

#[test]
fn r4_cov_f50_immediate_terminal_create_with_p_work_gemini_and_anthropic() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);

    // Gemini immediate terminal with P_WORK settles RUN_USAGE + LEDGER including thoughtsTokenCount.
    let gf = make_file_rec_json(FileRecSpec {
        id: "file-gem-imm",
        upstream_id: "files/gem_in_imm",
        upstream_name: "gem-main",
        protocol: "gemini",
        ..FileRecSpec::default()
    });
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let gbody = br#"{"input_file_id":"file-gem-imm","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, gbody).expect("gcreate");
    let mut sess = sess.expect("session");
    let lpg = encode_lookup_hits(&[(&file_key("file-gem-imm"), &gf)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lpg).expect("lpg");
    let gw = encode_work_ans(1, "wk_gem_imm");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_WORK, &gw).expect("gw");
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gem-main", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("gup");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let gdone = br#"{"name":"batches/gem_imm","metadata":{"state":"BATCH_STATE_SUCCEEDED","createTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:00:00Z","batchStats":{"requestCount":"1","successfulRequestCount":"1","failedRequestCount":"0"}},"response":{"responsesFile":"files/gem_out_imm"},"usageMetadata":{"promptTokenCount":50,"candidatesTokenCount":25,"thoughtsTokenCount":5,"cachedContentTokenCount":10}}"#;
    let ans_g = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gdone,
    )
    .expect("gdone");
    let (wref, ev) = decode_run_usage(ans_g.records()).expect("Gemini RUN_USAGE");
    assert_eq!(wref, "wk_gem_imm");
    assert_eq!(ev.as_slice(), sha256_bytes(gdone).as_slice());
    let ledgers = collect_ledgers(ans_g.records());
    assert_eq!(ledgers.get("input").copied(), Some(40 * 1_000_000));
    assert_eq!(ledgers.get("cache_read").copied(), Some(10 * 1_000_000));
    assert_eq!(ledgers.get("output").copied(), Some(30 * 1_000_000));
    assert_eq!(ledgers.get("batch_requests").copied(), Some(1_000_000));
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // Anthropic immediate terminal with P_WORK defers RUN_USAGE and leaves usage_settled=false.
    let ajsonl = concat!(
        r#"{"custom_id":"a1","method":"POST","url":"/v1/chat/completions","body":{"model":"claude-sonnet-4-20250514","messages":[{"role":"user","content":"hi"}]}}"#,
        "\n"
    );
    let af = make_file_rec_json(FileRecSpec {
        id: "file-anth-imm",
        upstream_id: "file-anth-imm",
        upstream_name: "anth-main",
        protocol: "anthropic",
        chunk_count: 1,
        bytes: ajsonl.len() as u64,
        inline_only: true,
        ..FileRecSpec::default()
    });
    let abody = br#"{"input_file_id":"file-anth-imm","endpoint":"/v1/chat/completions","completion_window":"24h"}"#;
    let (sess, _) = plane.request(&mut buf, &req, abody).expect("acreate");
    let mut sess = sess.expect("session");
    let lpa = encode_lookup_hits(&[(&file_key("file-anth-imm"), &af)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lpa).expect("lpa");
    let lpc = encode_lookup_hits(&[(b"file_chunk:file-anth-imm:0000", ajsonl.as_bytes())]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lpc).expect("lpc");
    let aw = encode_work_ans(1, "wk_anth_imm");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_WORK, &aw).expect("aw");
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("aup");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let adone = br#"{"id":"msgbatch_imm","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","ended_at":"2026-12-28T01:00:00Z","results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_imm/results"}"#;
    let ans_a = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        adone,
    )
    .expect("adone");
    assert!(!ans_a.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    let stored = extract_stores(ans_a.records());
    let (_, bval) = stored
        .iter()
        .find(|(k, _)| k.starts_with(b"batch:"))
        .expect("batch stored");
    let brec: BatchRecord = json::parse(bval).expect("brec");
    assert!(!brec.usage_settled);
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r4_cov_f51_anthropic_zero_succeeded_and_recover_results_error_paths() {
    let plane = open_plane(br#"{"limits":{"max_file_bytes":1024}}"#);
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");

    let err_only = concat!(
        r#"{"custom_id":"e1","result":{"type":"errored","error":{"type":"error","error":{"type":"invalid_request_error","message":"bad"}}}}"#,
        "\n"
    );
    let frec = make_file_rec_json(FileRecSpec {
        id: "file-anth-51",
        upstream_id: "msgbatch_51",
        upstream_name: "anth-main",
        protocol: "anthropic",
        purpose: "batch_output",
        bytes: 0,
        results_path: Some("/v1/messages/batches/msgbatch_51/results"),
        ..FileRecSpec::default()
    });
    for payload in [b"".as_slice(), err_only.as_bytes(), b"{corrupt"] {
        let req = make_req(
            ROUTE_FILES_CONTENT,
            0,
            "GET",
            "/v1/files/file-anth-51/content",
            "",
            &[],
            "",
        );
        let (sess, _) = plane.request(&mut buf, &req, b"").expect("content");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&file_key("file-anth-51"), &frec)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            payload,
        )
        .expect("body");
        assert_eq!(extract_response(ans.records()).0, Some(502));
        assert!(!ans.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    let brec = json::to_vec(&json::json!({
        "id": "batch_f51",
        "upstream_id": "msgbatch_51",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "work_ref": "wk_f51",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "claude-sonnet-4-20250514",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("brec");
    let ended = br#"{"id":"msgbatch_51","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","ended_at":"2026-12-28T01:00:00Z","results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_51/results"}"#;
    let huge = vec![b'x'; 2048];
    for payload in [
        b"".as_slice(),
        err_only.as_bytes(),
        b"{bad",
        huge.as_slice(),
    ] {
        let rreq = make_req(
            ROUTE_RECOVERY,
            p::RQ_RECOVERY,
            "GET",
            "/_internal/batches/recover",
            "batch_id=batch_f51",
            &[],
            "wk_f51",
        );
        let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("recover");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&batch_key("batch_f51"), &brec)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
        let _ = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            ended,
        )
        .expect("ended");
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd2");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            payload,
        )
        .expect("res");
        assert!(ans.records().flatten().any(|r| r.tag == pt::FINISH));
        assert!(ans.records().flatten().any(|r| r.tag == pt::ATTEMPT));
        assert!(!ans.records().flatten().any(|r| r.tag == pt::RESPOND));
        assert!(!ans.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    // Gemini RecoverResults fail-closed branches (aggregate_gemini_results_usage).
    let gem_plane = open_plane(br#"{"limits":{"max_file_bytes":1024,"max_requests_per_batch":2}}"#);
    let gem_target = make_target(
        "gemini",
        "gemini-2.5-pro",
        "gem-main",
        r#"{"gemini_api_version":"v1"}"#,
    );
    let gem_brec = json::to_vec(&json::json!({
        "id": "batch_f51_gem",
        "upstream_id": "batches/f51_gem",
        "upstream_name": "gem-main",
        "protocol": "gemini",
        "work_ref": "wk_f51_gem",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "gemini-2.5-pro",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("gem_brec");
    let gem_done = br#"{"name":"batches/f51_gem","metadata":{"state":"BATCH_STATE_SUCCEEDED","createTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:00:00Z","batchStats":{"requestCount":"1","successfulRequestCount":"1","failedRequestCount":"0"}},"response":{"responsesFile":"files/gem_f51_out"}}"#;
    let gem_err_only = concat!(
        r#"{"key":"g1","status":{"code":3,"message":"invalid"}}"#,
        "\n"
    );
    let gem_missing_key = concat!(
        r#"{"response":{"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}}"#,
        "\n"
    );
    let gem_missing_fields = concat!(r#"{"key":"g1"}"#, "\n");
    let gem_three_lines = concat!(
        r#"{"key":"1","response":{}}"#,
        "\n",
        r#"{"key":"2","response":{}}"#,
        "\n",
        r#"{"key":"3","response":{}}"#,
        "\n"
    );
    for payload in [
        b"".as_slice(),
        gem_err_only.as_bytes(),
        gem_missing_key.as_bytes(),
        gem_missing_fields.as_bytes(),
        b"{bad",
        gem_three_lines.as_bytes(),
    ] {
        let rreq = make_req(
            ROUTE_RECOVERY,
            p::RQ_RECOVERY,
            "GET",
            "/_internal/batches/recover",
            "batch_id=batch_f51_gem",
            &[],
            "wk_f51_gem",
        );
        let (sess, _) = gem_plane
            .request(&mut buf, &rreq, b"")
            .expect("gem recover");
        let mut sess = sess.expect("gem session");
        let lp = encode_lookup_hits(&[(&batch_key("batch_f51_gem"), &gem_brec)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
        let _ = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            gem_done,
        )
        .expect("gem done");
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd2");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            payload,
        )
        .expect("gem res");
        assert!(ans.records().flatten().any(|r| r.tag == pt::FINISH));
        assert!(ans.records().flatten().any(|r| r.tag == pt::ATTEMPT));
        assert!(!ans.records().flatten().any(|r| r.tag == pt::RESPOND));
        assert!(!ans.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }
}

#[test]
fn r4_cov_f52_rewrite_suffix_preservation_overflow_and_non_batch_project() {
    let mut buf = HostPlane::buffer();
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f52"),
    }];
    let req = make_req(
        ROUTE_FILES_UPLOAD,
        p::RQ_PROJECT,
        "POST",
        "/v1/files",
        "",
        &hdrs,
        "",
    );
    let big = "y".repeat(MAX_PROJECTION_BYTES + 2048);

    // Without Redact and with Redact: >4 MiB suffix preserved verbatim across two rewrites.
    for cfg in [
        b"{}".as_slice(),
        br#"{"limits":{"pii_screening_mode":"redact"}}"#.as_slice(),
    ] {
        let plane = open_plane(cfg);
        let jsonl = format!(
            "{}\n{{\"custom_id\":\"r1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{{\"model\":\"gpt-4o-mini\",\"messages\":[{{\"role\":\"user\",\"content\":\"{big}\"}}]}}}}\n",
            r#"{"custom_id":"r0","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"mail a@b.co"}]}}"#,
        );
        let mp = build_multipart("b-f52", "rw.jsonl", "batch", jsonl.as_bytes());
        let (sess, ans) = plane.request(&mut buf, &req, &mp).expect("upload");
        assert_eq!(
            extract_fact_u64(ans.records(), fact::PJ_TEXT_COMPLETE),
            Some(0)
        );
        let mut sess = sess.expect("session");
        let rw1 = HostPlane::rewrite(
            &mut sess,
            &mut buf,
            br#"{"messages":[{"role":"user","content":"FIRST"}]}"#,
        )
        .expect("rw1");
        assert!(rw1.is_ok(), "rw1 must succeed");
        let rw2 = HostPlane::rewrite(
            &mut sess,
            &mut buf,
            br#"{"messages":[{"role":"user","content":"SECOND"}]}"#,
        )
        .expect("rw2");
        assert!(rw2.is_ok(), "rw2 must succeed");
        let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
        let up_ans = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
        let ct = up_ans
            .records()
            .flatten()
            .find_map(|r| {
                if r.tag == rtag::PAIR {
                    let (k, v) = r.pair().ok()?;
                    if k.eq_ignore_ascii_case("content-type") {
                        return std::str::from_utf8(v).ok().map(str::to_owned);
                    }
                }
                None
            })
            .expect("upstream content-type header");
        let up_body = collect_up_body(up_ans.records());
        let uploaded = parse_file_upload(&ct, &up_body).expect("parse forwarded multipart");
        let file_text = String::from_utf8(uploaded.content).expect("utf8 jsonl");
        let lines: Vec<&str> = file_text.lines().collect();
        assert_eq!(lines.len(), 2, "must preserve exactly 2 valid JSONL lines");
        let line0: BatchInputLine = json::parse_str(lines[0]).expect("parse line 0");
        let line1: BatchInputLine = json::parse_str(lines[1]).expect("parse line 1");
        assert_eq!(line0.custom_id, "r0");
        assert_eq!(
            line0.body["messages"][0]["content"].as_str(),
            Some("SECOND")
        );
        assert_eq!(line1.custom_id, "r1");
        assert_eq!(
            line1.body["messages"][0]["content"].as_str(),
            Some(big.as_str())
        );
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }

    // Rewrite overflow past max_file_bytes + malformed rewrite JSON refused.
    let small_plane = open_plane(br#"{"limits":{"max_file_bytes":1024}}"#);
    let line = br#"{"custom_id":"s1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}
"#;
    let mp = build_multipart("b-f52", "s.jsonl", "batch", line);
    let (sess, _) = small_plane.request(&mut buf, &req, &mp).expect("upload");
    let mut sess = sess.expect("session");
    let big_rw = format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}]}}"#,
        "z".repeat(2048)
    );
    let ovf = HostPlane::rewrite(&mut sess, &mut buf, big_rw.as_bytes()).expect("ovf");
    assert_eq!(ovf.status, Status::REFUSED);
    assert_eq!(ovf.fail().map(|(c, _)| c), Some(refused::R_INVALID));
    let bad = HostPlane::rewrite(&mut sess, &mut buf, b"{bad").expect("bad");
    assert_eq!(bad.status, Status::REFUSED);
    let _ = HostPlane::end(sess, &mut buf);

    // Non-batch RQ_PROJECT upload marks PJ_TEXT_COMPLETE == 0.
    let mp_nb = build_multipart("b-f52", "u.txt", "user_data", b"raw text");
    let (sess, ans) = small_plane.request(&mut buf, &req, &mp_nb).expect("nb");
    assert_eq!(
        extract_fact_u64(ans.records(), fact::PJ_TEXT_COMPLETE),
        Some(0)
    );
    if let Some(s) = sess {
        let _ = HostPlane::end(s, &mut buf);
    }
}

#[test]
fn r4_cov_f53_pii_filename_metadata_body_keys_and_custom_id_edges() {
    let mut buf = HostPlane::buffer();
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f53"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let clean_jsonl = br#"{"custom_id":"c1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}
"#;

    // Filename Block / Audit / Redact with 255B UTF-8 truncation
    let blocker = open_plane(br#"{"limits":{"pii_screening_mode":"block"}}"#);
    let auditor = open_plane(br#"{"limits":{"pii_screening_mode":"audit"}}"#);
    let redactor = open_plane(br#"{"limits":{"pii_screening_mode":"redact"}}"#);
    let mp_fn = build_multipart("b-f53", "alice@example.com.jsonl", "batch", clean_jsonl);
    let (s, a) = blocker.request(&mut buf, &ureq, &mp_fn).expect("fn block");
    assert_eq!(extract_response(a.records()).0, Some(400));
    if let Some(s) = s {
        let _ = HostPlane::end(s, &mut buf);
    }
    let (s, a) = auditor.request(&mut buf, &ureq, &mp_fn).expect("fn audit");
    assert!(has_audit(
        a.records(),
        p::AUDIT_APPLIED,
        "batch.pii.audited"
    ));
    if let Some(s) = s {
        let _ = HostPlane::end(s, &mut buf);
    }
    let long_fn = format!("{}é a@b.co", "f".repeat(246));
    assert_eq!(long_fn.len(), 255);
    let mp_red_fn = build_multipart("b-f53", &long_fn, "batch", clean_jsonl);
    let (s, a) = redactor
        .request(&mut buf, &ureq, &mp_red_fn)
        .expect("fn red");
    assert!(has_audit(
        a.records(),
        p::AUDIT_APPLIED,
        "batch.pii.redacted"
    ));
    if let Some(s) = s {
        let _ = HostPlane::end(s, &mut buf);
    }

    // Body object-key redaction
    let key_pii = br#"{"custom_id":"k1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","metadata":{"alice@example.com":"v"},"messages":[{"role":"user","content":"hi"}]}}
"#;
    let mp_kp = build_multipart("b-f53", "kp.jsonl", "batch", key_pii);
    let (s, _) = redactor.request(&mut buf, &ureq, &mp_kp).expect("kp");
    let mut s = s.expect("session");
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let up = HostPlane::upstream(&mut s, &mut buf, &target).expect("up");
    let sent = String::from_utf8_lossy(&collect_up_body(up.records())).into_owned();
    assert!(sent.contains("[REDACTED:EMAIL]"));
    assert!(!sent.contains("alice@example.com"));
    let _ = HostPlane::end(s, &mut buf);

    // Redacted custom_id >256B -> 400 pii_policy_violation; colliding custom_ids -> 400 invalid_jsonl
    let long_cid = format!("{} a@b.co", "c".repeat(245));
    let cid_ovf = format!(
        r#"{{"custom_id":"{long_cid}","method":"POST","url":"/v1/chat/completions","body":{{"model":"gpt-4o-mini","messages":[{{"role":"user","content":"hi"}}]}}}}"#,
    ) + "\n";
    let mp_ovf = build_multipart("b-f53", "ovf.jsonl", "batch", cid_ovf.as_bytes());
    let (s, a) = redactor.request(&mut buf, &ureq, &mp_ovf).expect("ovf");
    let (st, rbody) = extract_response(a.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("pii_policy_violation"));
    assert!(has_audit(
        a.records(),
        p::AUDIT_REJECTED,
        "batch.pii.blocked"
    ));
    if let Some(s) = s {
        let _ = HostPlane::end(s, &mut buf);
    }

    let cid_coll = concat!(
        r#"{"custom_id":"a@example.com","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"1"}]}}"#,
        "\n",
        r#"{"custom_id":"b@example.com","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"2"}]}}"#,
        "\n"
    );
    let mp_col = build_multipart("b-f53", "col.jsonl", "batch", cid_coll.as_bytes());
    let (s, a) = redactor.request(&mut buf, &ureq, &mp_col).expect("col");
    let (st, rbody) = extract_response(a.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("invalid_jsonl"));
    if let Some(s) = s {
        let _ = HostPlane::end(s, &mut buf);
    }

    // Metadata key Block / Audit / Redact forwarded upstream
    let breq = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    let m_key = br#"{"input_file_id":"file-m","endpoint":"/v1/chat/completions","completion_window":"24h","metadata":{"alice@example.com":"123-45-6789"}}"#;
    let (s, a) = blocker.request(&mut buf, &breq, m_key).expect("mb");
    assert_eq!(extract_response(a.records()).0, Some(400));
    if let Some(s) = s {
        let _ = HostPlane::end(s, &mut buf);
    }
    let (s, a) = auditor.request(&mut buf, &breq, m_key).expect("ma");
    assert!(has_audit(
        a.records(),
        p::AUDIT_APPLIED,
        "batch.pii.audited"
    ));
    if let Some(s) = s {
        let _ = HostPlane::end(s, &mut buf);
    }
    let (s, a) = redactor.request(&mut buf, &breq, m_key).expect("mr");
    assert!(has_audit(
        a.records(),
        p::AUDIT_APPLIED,
        "batch.pii.redacted"
    ));
    let mut s = s.expect("session");
    let mf = make_file_rec_json(FileRecSpec {
        id: "file-m",
        upstream_id: "file-m",
        ..FileRecSpec::default()
    });
    let lp = encode_lookup_hits(&[(&file_key("file-m"), &mf)]);
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let up = HostPlane::upstream(&mut s, &mut buf, &target).expect("up");
    let sent = String::from_utf8_lossy(&collect_up_body(up.records())).into_owned();
    assert!(sent.contains("[REDACTED:EMAIL]"));
    assert!(sent.contains("[REDACTED:SSN]"));
    let _ = HostPlane::end(s, &mut buf);
}

#[test]
fn r4_cov_f54_single_predicate_expiration_bounds_and_valid_forwarding() {
    for bad in [
        "--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n--b1\r\nContent-Disposition: form-data; name=\"expires_after[anchor]\"\r\n\r\nbad\r\n--b1\r\nContent-Disposition: form-data; name=\"expires_after[seconds]\"\r\n\r\n3600\r\n--b1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.jsonl\"\r\n\r\n{}\r\n--b1--\r\n",
        "--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n--b1\r\nContent-Disposition: form-data; name=\"expires_after[anchor]\"\r\n\r\ncreated_at\r\n--b1\r\nContent-Disposition: form-data; name=\"expires_after[seconds]\"\r\n\r\n3599\r\n--b1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.jsonl\"\r\n\r\n{}\r\n--b1--\r\n",
        "--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n--b1\r\nContent-Disposition: form-data; name=\"expires_after[anchor]\"\r\n\r\ncreated_at\r\n--b1\r\nContent-Disposition: form-data; name=\"expires_after[seconds]\"\r\n\r\n2592001\r\n--b1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.jsonl\"\r\n\r\n{}\r\n--b1--\r\n",
        "--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n--b1\r\nContent-Disposition: form-data; name=\"expires_after[anchor]\"\r\n\r\ncreated_at\r\n--b1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.jsonl\"\r\n\r\n{}\r\n--b1--\r\n",
    ] {
        assert!(parse_file_upload("multipart/form-data; boundary=b1", bad.as_bytes()).is_err());
    }

    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");
    for bad in [
        br#"{"input_file_id":"file-1","endpoint":"/v1/chat/completions","completion_window":"24h","output_expires_after":{"anchor":"bad","seconds":3600}}"#.as_slice(),
        br#"{"input_file_id":"file-1","endpoint":"/v1/chat/completions","completion_window":"24h","output_expires_after":{"anchor":"created_at","seconds":3599}}"#.as_slice(),
        br#"{"input_file_id":"file-1","endpoint":"/v1/chat/completions","completion_window":"24h","output_expires_after":{"anchor":"created_at","seconds":2592001}}"#.as_slice(),
    ] {
        let (s, a) = plane.request(&mut buf, &req, bad).expect("bad exp");
        assert_eq!(extract_response(a.records()).0, Some(400));
        if let Some(s) = s {
            let _ = HostPlane::end(s, &mut buf);
        }
    }

    // Positive upload expires_after re-encoding and valid output_expires_after forwarding.
    let valid_mp = "--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nuser_data\r\n--b1\r\nContent-Disposition: form-data; name=\"expires_after[anchor]\"\r\n\r\ncreated_at\r\n--b1\r\nContent-Disposition: form-data; name=\"expires_after[seconds]\"\r\n\r\n7200\r\n--b1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.txt\"\r\n\r\nhi\r\n--b1--\r\n";
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b1"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (s, _) = plane
        .request(&mut buf, &ureq, valid_mp.as_bytes())
        .expect("up");
    let mut s = s.expect("session");
    let target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let up = HostPlane::upstream(&mut s, &mut buf, &target).expect("oai");
    let sent = String::from_utf8_lossy(&collect_up_body(up.records())).into_owned();
    assert!(sent.contains("expires_after[seconds]"));
    assert!(sent.contains("7200"));
    let _ = HostPlane::end(s, &mut buf);

    let good_out = br#"{"input_file_id":"file-o54","endpoint":"/v1/chat/completions","completion_window":"24h","output_expires_after":{"anchor":"created_at","seconds":7200}}"#;
    let mf = make_file_rec_json(FileRecSpec {
        id: "file-o54",
        upstream_id: "file-o54",
        ..FileRecSpec::default()
    });
    let (s, _) = plane.request(&mut buf, &req, good_out).expect("good out");
    let mut s = s.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-o54"), &mf)]);
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let up = HostPlane::upstream(&mut s, &mut buf, &target).expect("up");
    let sent = String::from_utf8_lossy(&collect_up_body(up.records())).into_owned();
    assert!(sent.contains("\"output_expires_after\""));
    assert!(sent.contains("7200"));
    let _ = HostPlane::end(s, &mut buf);
}

#[test]
fn r4_red_f07_multipart_boundary_collision_and_prefix_avoidance() {
    let mut content = String::from("--busbar-mp-0\n--busbar-mp-0-12\n");
    for i in 0..200 {
        content.push_str(&format!("--busbar-mp-0-{i}\n"));
    }
    let mp = build_multipart("in-b", "coll.jsonl", "batch", content.as_bytes());
    let parsed = parse_file_upload("multipart/form-data; boundary=in-b", &mp).expect("parse");
    let (ct, encoded) = encode_multipart_upload(&parsed);
    let reparsed = parse_file_upload(&ct, &encoded).expect("reparse");
    assert_eq!(reparsed.content, content.as_bytes());

    // Dedicated digit-prefix check: `--busbar-mp-0-12` alone must block `-1` and select `-2`.
    let prefix_content = b"--busbar-mp-0\n--busbar-mp-0-12\n";
    let mp_prefix = build_multipart("in-p", "prefix.jsonl", "batch", prefix_content);
    let parsed_prefix =
        parse_file_upload("multipart/form-data; boundary=in-p", &mp_prefix).expect("parse prefix");
    let (ct_prefix, enc_prefix) = encode_multipart_upload(&parsed_prefix);
    assert_eq!(ct_prefix, "multipart/form-data; boundary=busbar-mp-0-2");
    let chosen_boundary = ct_prefix
        .strip_prefix("multipart/form-data; boundary=")
        .expect("boundary prefix");
    assert!(
        !String::from_utf8_lossy(prefix_content).contains(&format!("--{chosen_boundary}")),
        "chosen boundary must not be a substring of content"
    );
    let reparsed_prefix = parse_file_upload(&ct_prefix, &enc_prefix).expect("reparse prefix");
    assert_eq!(reparsed_prefix.content, prefix_content);
}

#[test]
fn r4_cov_f55_multipart_header_sanitization_and_boundary_fallback() {
    let mp = build_multipart("b-s", "ok.jsonl", "batch", b"--busbar-mp-0\n");
    let mut parsed = parse_file_upload("multipart/form-data; boundary=b-s", &mp).expect("parse");
    parsed.filename = String::from("evil\"\\\r\nInjected: 1");
    let (ct, encoded) = encode_multipart_upload(&parsed);
    let text = String::from_utf8_lossy(&encoded);
    assert!(ct.contains("boundary=busbar-mp-0-1"));
    assert!(!text.contains("\r\nInjected: 1"));
    let reparsed = parse_file_upload(&ct, &encoded).expect("reparse");
    assert_eq!(reparsed.content, b"--busbar-mp-0\n");
}

#[test]
fn r4_cov_f56_anthropic_inline_stage_chunks_and_gemini_upload_branches() {
    let plane = open_plane(br#"{"limits":{"max_inline_stage_chunks":1}}"#);
    let mut buf = HostPlane::buffer();
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-f56"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");

    // Anthropic > max_inline_stage_chunks -> 413 file_too_large_for_inline_staging
    let big_content = "x".repeat(60 * 1024);
    let big_jsonl = format!(
        r#"{{"custom_id":"c1","method":"POST","url":"/v1/chat/completions","body":{{"model":"claude-sonnet-4-20250514","messages":[{{"role":"user","content":"{big_content}"}}]}}}}"#,
    ) + "\n";
    let mp_big = build_multipart("b-f56", "big.jsonl", "batch", big_jsonl.as_bytes());
    let (s, _) = plane.request(&mut buf, &ureq, &mp_big).expect("big");
    let mut s = s.expect("session");
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let up = HostPlane::upstream(&mut s, &mut buf, &anth_target).expect("413");
    let (st, rbody) = extract_response(up.records());
    assert_eq!(st, Some(413));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(
        err.error.code.as_deref(),
        Some("file_too_large_for_inline_staging")
    );
    let _ = HostPlane::end(s, &mut buf);

    // 2-chunk out-of-order reassembly + byte-mismatch 404
    let two_plane = open_plane(br#"{"limits":{"max_inline_stage_chunks":4}}"#);
    let (s, _) = two_plane.request(&mut buf, &ureq, &mp_big).expect("2ch");
    let mut s = s.expect("session");
    let up = HostPlane::upstream(&mut s, &mut buf, &anth_target).expect("stage");
    let stores = extract_stores(up.records());
    let (_, fbody) = extract_response(up.records());
    let fobj: OpenAIFile = json::parse(&fbody).expect("fobj");
    let _ = HostPlane::end(s, &mut buf);
    let k0 = format!("file_chunk:{}:0000", fobj.id).into_bytes();
    let k1 = format!("file_chunk:{}:0001", fobj.id).into_bytes();
    let c0 = stores.get(&k0).expect("c0");
    let c1 = stores.get(&k1).expect("c1");
    let fbytes = stores.get(&file_key(&fobj.id)).expect("frec");

    let cpath = format!("/v1/files/{}/content", fobj.id);
    let creq = make_req(ROUTE_FILES_CONTENT, 0, "GET", &cpath, "", &[], "");
    let (s, _) = two_plane.request(&mut buf, &creq, b"").expect("content");
    let mut s = s.expect("session");
    let lp_f = encode_lookup_hits(&[(&file_key(&fobj.id), fbytes)]);
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f).expect("lpf");
    let lp_rev = encode_lookup_hits(&[(&k1, c1), (&k0, c0)]);
    let ans = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_rev).expect("rev");
    let (st, got) = extract_response(ans.records());
    assert_eq!(st, Some(200));
    assert_eq!(got, big_jsonl.as_bytes());
    let _ = HostPlane::end(s, &mut buf);

    let (s, _) = two_plane.request(&mut buf, &creq, b"").expect("mismatch");
    let mut s = s.expect("session");
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_f).expect("lpf");
    let lp_bad = encode_lookup_hits(&[(&k1, &c1[..c1.len() - 1]), (&k0, c0)]);
    let ans = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp_bad).expect("bad");
    assert_eq!(extract_response(ans.records()).0, Some(404));
    let _ = HostPlane::end(s, &mut buf);

    // Gemini user_data passthrough, /v1/embeddings 400, expanded > max_file_bytes 413, RQ_PROJECT fast path
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gem-main", "{}");
    let mp_ud = build_multipart("b-f56", "raw.txt", "user_data", b"verbatim");
    let (s, _) = two_plane.request(&mut buf, &ureq, &mp_ud).expect("ud");
    let mut s = s.expect("session");
    let up = HostPlane::upstream(&mut s, &mut buf, &gem_target).expect("up");
    assert_eq!(collect_up_body(up.records()), b"verbatim");
    let _ = HostPlane::end(s, &mut buf);

    let emb = br#"{"custom_id":"e1","method":"POST","url":"/v1/embeddings","body":{"model":"gemini-2.5-pro","input":"hi"}}
"#;
    let mp_emb = build_multipart("b-f56", "e.jsonl", "batch", emb);
    let (s, _) = two_plane.request(&mut buf, &ureq, &mp_emb).expect("emb");
    let mut s = s.expect("session");
    let up = HostPlane::upstream(&mut s, &mut buf, &gem_target).expect("400");
    assert_eq!(extract_response(up.records()).0, Some(400));
    let _ = HostPlane::end(s, &mut buf);

    let tight = open_plane(br#"{"limits":{"max_file_bytes":1024}}"#);
    let msgs = [r#"{"role":"user","content":"a"}"#; 28].join(",");
    let exp_jsonl = format!(
        "{{\"custom_id\":\"g0\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{{\"model\":\"m\",\"messages\":[{msgs}]}}}}\n"
    );
    let mp_exp = build_multipart("b-f56", "g.jsonl", "batch", exp_jsonl.as_bytes());
    let (s, _) = tight.request(&mut buf, &ureq, &mp_exp).expect("exp");
    let mut s = s.expect("session");
    let up = HostPlane::upstream(&mut s, &mut buf, &gem_target).expect("413");
    assert_eq!(extract_response(up.records()).0, Some(413));
    let _ = HostPlane::end(s, &mut buf);

    let fast_req = make_req(
        ROUTE_FILES_UPLOAD,
        p::RQ_PROJECT,
        "POST",
        "/v1/files",
        "",
        &hdrs,
        "",
    );
    let chat = br#"{"custom_id":"f1","method":"POST","url":"/v1/chat/completions","body":{"model":"gemini-2.5-pro","messages":[{"role":"user","content":"old"}]}}
"#;
    let mp_fast = build_multipart("b-f56", "f.jsonl", "batch", chat);
    let (s, _) = two_plane
        .request(&mut buf, &fast_req, &mp_fast)
        .expect("fast");
    let mut s = s.expect("session");
    let _ = HostPlane::rewrite(
        &mut s,
        &mut buf,
        br#"{"messages":[{"role":"user","content":"new"}]}"#,
    )
    .expect("rw");
    let up = HostPlane::upstream(&mut s, &mut buf, &gem_target).expect("up");
    assert!(String::from_utf8_lossy(&collect_up_body(up.records())).contains("new"));
    let _ = HostPlane::end(s, &mut buf);
}

#[test]
fn r4_cov_f57_gemini_unsafe_content_delete_and_local_delete_only() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let gem_target = make_target(
        "gemini",
        "gemini-2.5-pro",
        "gem-main",
        r#"{"gemini_api_version":"v1"}"#,
    );

    for bad_rp in ["../etc/passwd", "batches/not_files"] {
        let frec = make_file_rec_json(FileRecSpec {
            id: "file-gu",
            upstream_id: "files/ok",
            upstream_name: "gem-main",
            protocol: "gemini",
            purpose: "batch_output",
            results_path: Some(bad_rp),
            ..FileRecSpec::default()
        });
        let req = make_req(
            ROUTE_FILES_CONTENT,
            0,
            "GET",
            "/v1/files/file-gu/content",
            "",
            &[],
            "",
        );
        let (s, _) = plane.request(&mut buf, &req, b"").expect("req");
        let mut s = s.expect("session");
        let lp = encode_lookup_hits(&[(&file_key("file-gu"), &frec)]);
        let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let up = HostPlane::upstream(&mut s, &mut buf, &gem_target).expect("404");
        assert_eq!(extract_response(up.records()).0, Some(404));
        assert!(has_audit(
            up.records(),
            p::AUDIT_REJECTED,
            "file.content.not_found"
        ));
        let _ = HostPlane::end(s, &mut buf);
    }

    // Gemini DELETE /v1/files/{id} with custom version and empty 200 body
    let gdel = make_file_rec_json(FileRecSpec {
        id: "file-gd",
        upstream_id: "files/gd1",
        upstream_name: "gem-main",
        protocol: "gemini",
        ..FileRecSpec::default()
    });
    let dreq = make_req(
        ROUTE_FILES_DELETE,
        0,
        "DELETE",
        "/v1/files/file-gd",
        "",
        &[],
        "",
    );
    let (s, _) = plane.request(&mut buf, &dreq, b"").expect("dreq");
    let mut s = s.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-gd"), &gdel)]);
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let up = HostPlane::upstream(&mut s, &mut buf, &gem_target).expect("up");
    assert!(up
        .records()
        .flatten()
        .any(|r| r.tag == rtag::H_PATH && r.text().ok() == Some("/v1/files/gd1")));
    let h200 = encode_up_head(200);
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &h200).expect("h");
    let ans = HostPlane::piece(&mut s, &mut buf, p::FROM_UPSTREAM, p::P_END, b"").expect("end");
    assert_eq!(extract_response(ans.records()).0, Some(200));
    assert!(ans.records().flatten().any(|r| r.tag == pt::DELETE));
    let _ = HostPlane::end(s, &mut buf);

    // local_delete_only: true, inline_only: false deletes locally without FORWARD
    let ldo = json::to_vec(&json::json!({
        "id": "file-ldo",
        "upstream_id": "file-ldo",
        "upstream_name": "bed-main",
        "protocol": "bedrock",
        "filename": "b.jsonl",
        "purpose": "batch",
        "bytes": 10u64,
        "sha256_hex": "",
        "created_at": 1767000000u64,
        "chunk_count": 0u32,
        "inline_only": false,
        "local_delete_only": true,
        "pii_findings": 0u32,
        "is_error_projection": false
    }))
    .expect("ldo");
    let lreq = make_req(
        ROUTE_FILES_DELETE,
        0,
        "DELETE",
        "/v1/files/file-ldo",
        "",
        &[],
        "",
    );
    let (s, _) = plane.request(&mut buf, &lreq, b"").expect("lreq");
    let mut s = s.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-ldo"), &ldo)]);
    let ans = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    assert!(ans.records().flatten().any(|r| r.tag == pt::DELETE));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::FORWARD));
    let _ = HostPlane::end(s, &mut buf);
}

#[test]
fn r4_cov_f58_no_result_file_resurrection_and_non_terminal_recovery() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");

    // 1. Re-poll unsettled Anthropic batch with existing output/error IDs emits no file:<id> STORE.
    let prev = json::to_vec(&json::json!({
        "id": "batch_f58",
        "upstream_id": "msgbatch_58",
        "upstream_name": "anth-main",
        "protocol": "anthropic",
        "work_ref": "wk_f58",
        "input_file_id": "file-1",
        "output_file_id": "file-out-batch_f58",
        "error_file_id": "file-err-batch_f58",
        "endpoint": "/v1/chat/completions",
        "model": "claude-sonnet-4-20250514",
        "completion_window": "24h",
        "status": "completed",
        "created_at": 1767000000u64,
        "request_counts": {"total": 2, "completed": 1, "failed": 1},
        "results_path": "/v1/messages/batches/msgbatch_58/results",
        "usage_settled": false
    }))
    .expect("prev");
    let greq = make_req(
        ROUTE_BATCHES_GET,
        0,
        "GET",
        "/v1/batches/batch_f58",
        "",
        &[],
        "",
    );
    let (s, _) = plane.request(&mut buf, &greq, b"").expect("get");
    let mut s = s.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_f58"), &prev)]);
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut s, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ended = br#"{"id":"msgbatch_58","processing_status":"ended","request_counts":{"processing":0,"succeeded":1,"errored":1,"canceled":0,"expired":0},"created_at":"2026-12-28T00:00:00Z","ended_at":"2026-12-28T01:00:00Z","results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_58/results"}"#;
    let ans = HostPlane::piece(
        &mut s,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        ended,
    )
    .expect("poll");
    let stores = extract_stores(ans.records());
    assert!(!stores.contains_key(&file_key("file-out-batch_f58")));
    assert!(!stores.contains_key(&file_key("file-err-batch_f58")));
    let _ = HostPlane::end(s, &mut buf).expect("end");

    // 2. Non-terminal ROUTE_RECOVERY emits FINISH, zero RUN_USAGE, no RESPOND, no LK_RETAIN.
    let live = json::to_vec(&json::json!({
        "id": "batch_f58_live",
        "upstream_id": "batch_f58_up",
        "upstream_name": "openai-primary",
        "protocol": "openai",
        "work_ref": "wk_f58_l",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
        "status": "validating",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("live");
    let rreq = make_req(
        ROUTE_RECOVERY,
        p::RQ_RECOVERY,
        "GET",
        "/_internal/batches/recover",
        "batch_id=batch_f58_live",
        &[],
        "wk_f58_l",
    );
    let (s, _) = plane.request(&mut buf, &rreq, b"").expect("rec");
    let mut s = s.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_f58_live"), &live)]);
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let oai = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let _ = HostPlane::upstream(&mut s, &mut buf, &oai).expect("up");
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let in_prog = br#"{"id":"batch_f58_up","object":"batch","endpoint":"/v1/chat/completions","errors":null,"input_file_id":"file-1","completion_window":"24h","status":"in_progress","output_file_id":null,"error_file_id":null,"created_at":1767000000,"in_progress_at":1767000005,"expires_at":1767086400,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":1,"completed":0,"failed":0},"metadata":null}"#;
    let ans = HostPlane::piece(
        &mut s,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        in_prog,
    )
    .expect("in_prog");
    assert!(ans.records().flatten().any(|r| r.tag == pt::FINISH));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    assert!(!ans.records().flatten().any(|r| r.tag == pt::RESPOND));
    let retained = ans.records().flatten().any(|r| {
        r.tag == pt::STORE
            && r.pod_tail::<p::StoreRec>()
                .is_ok_and(|(h, _)| h.flags & p::LK_RETAIN != 0)
    });
    assert!(!retained, "non-terminal recovery must not set LK_RETAIN");
    let _ = HostPlane::end(s, &mut buf).expect("end");
}

#[test]
fn r4_cov_f59_batch_create_metadata_endpoint_limits_and_join_path() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let req = make_req(ROUTE_BATCHES_CREATE, 0, "POST", "/v1/batches", "", &[], "");

    let mut meta17 = BTreeMap::new();
    for i in 0..17 {
        meta17.insert(format!("k{i}"), String::from("v"));
    }
    let mut long_k = BTreeMap::new();
    long_k.insert("k".repeat(65), String::from("v"));
    let mut long_v = BTreeMap::new();
    long_v.insert(String::from("k"), "v".repeat(513));
    let bad_meta_cases = [
        json::to_vec(&json::json!({"input_file_id":"f1","endpoint":"/v1/chat/completions","completion_window":"24h","metadata":meta17})).expect("17"),
        json::to_vec(&json::json!({"input_file_id":"f1","endpoint":"/v1/chat/completions","completion_window":"24h","metadata":{"":"v"}})).expect("emptyk"),
        json::to_vec(&json::json!({"input_file_id":"f1","endpoint":"/v1/chat/completions","completion_window":"24h","metadata":long_k})).expect("longk"),
        json::to_vec(&json::json!({"input_file_id":"f1","endpoint":"/v1/chat/completions","completion_window":"24h","metadata":long_v})).expect("longv"),
    ];
    for body in &bad_meta_cases {
        let (s, a) = plane.request(&mut buf, &req, body).expect("bad meta");
        let (st, rbody) = extract_response(a.records());
        assert_eq!(st, Some(400));
        let err: ErrorResponse = json::parse(&rbody).expect("err");
        assert_eq!(err.error.code.as_deref(), Some("invalid_metadata"));
        if let Some(s) = s {
            let _ = HostPlane::end(s, &mut buf);
        }
    }

    let bad_ep =
        br#"{"input_file_id":"f1","endpoint":"/v1/moderations","completion_window":"24h"}"#;
    let (s, a) = plane.request(&mut buf, &req, bad_ep).expect("bad ep");
    let (st, rbody) = extract_response(a.records());
    assert_eq!(st, Some(400));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(err.error.code.as_deref(), Some("unsupported_endpoint"));
    if let Some(s) = s {
        let _ = HostPlane::end(s, &mut buf);
    }

    // bound_batch_errors truncates >32 errors and >1024B multi-byte UTF-8 message cleanly.
    let utf8_msg = "é".repeat(700);
    let errs: Vec<json::Value> = (0..40)
        .map(|i| json::json!({"code":"c","message":utf8_msg,"param":null,"line":i+1}))
        .collect();
    let raw = json::to_vec(&json::json!({
        "id": "batch_e59",
        "object": "batch",
        "endpoint": "/v1/chat/completions",
        "errors": {"object": "list", "data": errs},
        "input_file_id": "f1",
        "completion_window": "24h",
        "status": "failed",
        "output_file_id": null,
        "error_file_id": null,
        "created_at": 1,
        "in_progress_at": null,
        "expires_at": null,
        "finalizing_at": null,
        "completed_at": null,
        "failed_at": 2,
        "expired_at": null,
        "cancelling_at": null,
        "cancelled_at": null,
        "request_counts": {"total": 40, "completed": 0, "failed": 40},
        "metadata": null
    }))
    .expect("raw");
    let ctx = BatchResponseCtx {
        busbar_batch_id: "batch_e59",
        input_file_id: "f1",
        endpoint: "/v1/chat/completions",
        model: None,
        completion_window: "24h",
        metadata: None,
        now_s: 1,
    };
    let tr = translate_batch_response("openai", &ctx, &raw).expect("tr");
    let e = tr.batch.errors.expect("errors");
    assert_eq!(e.data.len(), 32);
    assert!(e.data[0].message.len() <= 1024);

    // join_path with and without trailing slash + upstream dispatch with base_path
    assert_eq!(join_path("/proxy", "/v1/files"), "/proxy/v1/files");
    assert_eq!(join_path("/proxy/", "/v1/files"), "/proxy/v1/files");
    assert_eq!(join_path("/proxy/", "v1/files"), "/proxy/v1/files");
    let mp = build_multipart("b-bp", "a.txt", "user_data", b"hi");
    let hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b-bp"),
    }];
    let ureq = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &hdrs, "");
    let (s, _) = plane.request(&mut buf, &ureq, &mp).expect("up");
    let mut s = s.expect("session");
    let mut target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    target.base_path = Str::new("/proxy/");
    let up = HostPlane::upstream(&mut s, &mut buf, &target).expect("dispatch");
    assert!(up
        .records()
        .flatten()
        .any(|r| r.tag == rtag::H_PATH && r.text().ok() == Some("/proxy/v1/files")));
    let _ = HostPlane::end(s, &mut buf).expect("end");
}

#[test]
fn r4_cov_f60_provider_translation_edge_cases() {
    let opts = ProviderOptions::default();
    let long_cid = "a".repeat(65);
    let make_item = |cid: &str, body: json::Value| BatchInputLine {
        custom_id: cid.to_owned(),
        method: String::from("POST"),
        url: String::from("/v1/chat/completions"),
        body,
    };
    for bad_item in [
        make_item(
            &long_cid,
            json::json!({"model":"c","messages":[{"role":"user","content":"hi"}]}),
        ),
        make_item(
            "ok1",
            json::json!({"model":"c","messages":[{"role":"user","content":""}]}),
        ),
        make_item(
            "ok2",
            json::json!({"model":"c","messages":[{"role":"assistant","content":"hi"}]}),
        ),
    ] {
        assert!(translate_create_batch(&CreateBatchInput {
            protocol: "anthropic",
            busbar_batch_id: "b1",
            model: "c",
            endpoint: "/v1/chat/completions",
            input_file_id: "f1",
            upstream_file_id: "f1",
            completion_window: "24h",
            metadata: None,
            output_expires_after: None,
            items: &[bad_item],
            opts: &opts,
        })
        .is_err());
    }

    let ctx = BatchResponseCtx {
        busbar_batch_id: "b60",
        input_file_id: "f1",
        endpoint: "/v1/chat/completions",
        model: Some("m"),
        completion_window: "24h",
        metadata: None,
        now_s: 1767000000,
    };
    // Anthropic Expired / Failed / invalid id
    assert_eq!(
        translate_batch_response(
            "anthropic",
            &ctx,
            br#"{"id":"msgbatch_e","processing_status":"ended","request_counts":{"expired":1}}"#
        )
        .expect("exp")
        .batch
        .status,
        BatchStatus::Expired
    );
    assert_eq!(
        translate_batch_response(
            "anthropic",
            &ctx,
            br#"{"id":"msgbatch_f","processing_status":"ended","request_counts":{"errored":1}}"#
        )
        .expect("fail")
        .batch
        .status,
        BatchStatus::Failed
    );
    assert!(translate_batch_response(
        "anthropic",
        &ctx,
        br#"{"id":"../bad","processing_status":"ended","request_counts":{}}"#
    )
    .is_err());
    // Gemini Failed / Cancelled / Expired / done:true / missing state
    for (raw, want) in [
        (
            br#"{"name":"batches/g1","state":"BATCH_STATE_FAILED"}"#.as_slice(),
            BatchStatus::Failed,
        ),
        (
            br#"{"name":"batches/g2","state":"BATCH_STATE_CANCELLED"}"#.as_slice(),
            BatchStatus::Cancelled,
        ),
        (
            br#"{"name":"batches/g3","state":"BATCH_STATE_EXPIRED"}"#.as_slice(),
            BatchStatus::Expired,
        ),
        (
            br#"{"name":"batches/g4","done":true,"response":{}}"#.as_slice(),
            BatchStatus::Completed,
        ),
    ] {
        assert_eq!(
            translate_batch_response("gemini", &ctx, raw)
                .expect("gem")
                .batch
                .status,
            want
        );
    }
    assert!(translate_batch_response("gemini", &ctx, br#"{"name":"batches/g5"}"#).is_err());
    assert!(translate_batch_response("bedrock", &ctx, br#"{"jobArn":"../bad"}"#).is_err());

    // Anthropic max_tokens -> length, Gemini MAX_TOKENS/SAFETY/functionCall-only/status code 0
    let anth_len = concat!(
        r#"{"custom_id":"l1","result":{"type":"succeeded","message":{"id":"m1","model":"c","content":[{"type":"text","text":"cut"}],"stop_reason":"max_tokens","usage":{"input_tokens":1,"output_tokens":2}}}}"#,
        "\n"
    );
    let (ok_a, _, _) = translate_anthropic_results_jsonl(anth_len.as_bytes(), "c").expect("a");
    assert!(String::from_utf8_lossy(&ok_a).contains("\"finish_reason\":\"length\""));

    let gem_mix = concat!(
        r#"{"key":"s1","status":{"code":0},"response":{"responseId":"r1","modelVersion":"g","candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"MAX_TOKENS"}]}}"#,
        "\n",
        r#"{"key":"s2","response":{"responseId":"r2","modelVersion":"g","candidates":[{"content":{"parts":[{"text":""}]},"finishReason":"SAFETY"}]}}"#,
        "\n",
        r#"{"key":"s3","response":{"responseId":"r3","modelVersion":"g","candidates":[{"content":{"parts":[{"functionCall":{"name":"fn","args":{"a":1}}}]},"finishReason":"STOP"}]}}"#,
        "\n"
    );
    let (ok_g, _, _) = translate_gemini_results_jsonl(gem_mix.as_bytes(), "g").expect("g");
    let gtext = String::from_utf8(ok_g).expect("utf8");
    assert!(gtext.contains("\"finish_reason\":\"length\""));
    assert!(gtext.contains("\"finish_reason\":\"content_filter\""));
    assert!(gtext.contains("\"finish_reason\":\"tool_calls\""));
    assert!(gtext.contains("\"content\":null"));

    // OpenAPI BatchRequestOutput validation for /v1/completions and /v1/responses (+ tool_use)
    let out_schema = compile_openapi_def("BatchRequestOutput");
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let anth_tu = concat!(
        r#"{"custom_id":"tu1","result":{"type":"succeeded","message":{"id":"mtu","model":"claude-sonnet-4-20250514","content":[{"type":"tool_use","id":"c1","name":"lookup","input":{"k":"v"}}],"stop_reason":"tool_use","usage":{"input_tokens":2,"output_tokens":3}}}}"#,
        "\n"
    );
    for ep in ["/v1/completions", "/v1/responses"] {
        let fid = format!("file-ep-{}", ep.trim_start_matches("/v1/"));
        let frec = make_file_rec_json(FileRecSpec {
            id: &fid,
            upstream_id: "msgbatch_ep",
            upstream_name: "anth-main",
            protocol: "anthropic",
            purpose: "batch_output",
            endpoint: ep,
            bytes: 0,
            results_path: Some("/v1/messages/batches/msgbatch_ep/results"),
            ..FileRecSpec::default()
        });
        let path = format!("/v1/files/{fid}/content");
        let req = make_req(ROUTE_FILES_CONTENT, 0, "GET", &path, "", &[], "");
        let (s, _) = plane.request(&mut buf, &req, b"").expect("req");
        let mut s = s.expect("session");
        let lp = encode_lookup_hits(&[(&file_key(&fid), &frec)]);
        let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let _ = HostPlane::upstream(&mut s, &mut buf, &anth_target).expect("up");
        let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
        let ans = HostPlane::piece(
            &mut s,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            anth_tu.as_bytes(),
        )
        .expect("body");
        let (_, rbody) = extract_response(ans.records());
        let line = std::str::from_utf8(&rbody).expect("utf8").trim();
        out_schema
            .validate(line.as_bytes())
            .unwrap_or_else(|e| panic!("{ep} failed BatchRequestOutput: {e}"));
        if ep == "/v1/responses" {
            assert!(line.contains("\"function_call\""));
        }
        let _ = HostPlane::end(s, &mut buf).expect("end");
    }

    // max_lines overflow on results translator
    let small = open_plane(br#"{"limits":{"max_requests_per_batch":1}}"#);
    let two_lines = format!("{anth_len}{anth_len}");
    let mf = make_file_rec_json(FileRecSpec {
        id: "file-ml",
        upstream_id: "msgbatch_ml",
        upstream_name: "anth-main",
        protocol: "anthropic",
        purpose: "batch_output",
        results_path: Some("/v1/messages/batches/msgbatch_ml/results"),
        ..FileRecSpec::default()
    });
    let req = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-ml/content",
        "",
        &[],
        "",
    );
    let (s, _) = small.request(&mut buf, &req, b"").expect("ml");
    let mut s = s.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-ml"), &mf)]);
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut s, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut s, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans = HostPlane::piece(
        &mut s,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        two_lines.as_bytes(),
    )
    .expect("ml body");
    assert_eq!(extract_response(ans.records()).0, Some(502));
    let _ = HostPlane::end(s, &mut buf).expect("end");
}

#[test]
fn r4_cov_f62_wire_jsonl_multipart_pii_prompt_list_and_rfc3339_boundaries() {
    let lim = Limits {
        max_requests_per_batch: 1,
        ..Limits::default()
    };
    for bad in [
        b"".as_slice(),
        b"\xff\xfe",
        br#"{"custom_id":"1","method":"GET","url":"/v1/chat/completions","body":{"model":"m"}}
"#,
        br#"{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":"str"}
"#,
        br#"{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":{}}
"#,
        br#"{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":{"model":"m"}}
{"custom_id":"2","method":"POST","url":"/v1/embeddings","body":{"model":"m"}}
"#,
        br#"{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":{"model":"m"}}
{"custom_id":"2","method":"POST","url":"/v1/chat/completions","body":{"model":"m"}}
"#,
    ] {
        assert!(analyze_batch_jsonl_opts(bad, &lim, false).is_err());
    }
    let long_cid = format!(
        r#"{{"custom_id":"{}","method":"POST","url":"/v1/chat/completions","body":{{"model":"m"}}}}"#,
        "c".repeat(257)
    ) + "\n";
    assert!(analyze_batch_jsonl_opts(long_cid.as_bytes(), &Limits::default(), false).is_err());

    // Multipart boundaries
    let dup_file = b"--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n--b1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a\"\r\n\r\n1\r\n--b1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"b\"\r\n\r\n2\r\n--b1--\r\n";
    let dup_exp = b"--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n--b1\r\nContent-Disposition: form-data; name=\"expires_after[seconds]\"\r\n\r\n3600\r\n--b1\r\nContent-Disposition: form-data; name=\"expires_after[seconds]\"\r\n\r\n7200\r\n--b1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a\"\r\n\r\n1\r\n--b1--\r\n";
    let long_fn = build_multipart("b1", &"n".repeat(256), "batch", b"{}\n");
    let ctrl_ct = b"--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n--b1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a\"\r\nContent-Type: text/plain\x07\r\n\r\nhi\r\n--b1--\r\n";
    let missing_file =
        b"--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n--b1--\r\n";
    let unterminated = b"--b1\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n";
    for bad in [
        dup_file.as_slice(),
        dup_exp.as_slice(),
        long_fn.as_slice(),
        ctrl_ct.as_slice(),
        missing_file.as_slice(),
        unterminated.as_slice(),
    ] {
        assert!(parse_file_upload("multipart/form-data; boundary=b1", bad).is_err());
    }
    let quoted_mp = build_multipart("q-1", "a.jsonl", "batch", b"{}\n");
    assert!(parse_file_upload("multipart/form-data; boundary=\"q-1\"", &quoted_mp).is_ok());

    // PII false-positive boundaries (synthetic tokens built dynamically)
    let audit = Limits {
        pii_screening_mode: PiiMode::Audit,
        ..Limits::default()
    };
    let short_sk = format!("{}-{}", "sk", "a".repeat(5));
    let clean_pan = "4111111111111112";
    let pan17 = "41111111111111110";
    let fp_jsonl = format!(
        r#"{{"custom_id":"fp1","method":"POST","url":"/v1/chat/completions","body":{{"model":"m","messages":[{{"role":"user","content":"{clean_pan} {pan17} {short_sk} 9123-45-6789"}}]}}}}"#,
    ) + "\n";
    assert_eq!(
        analyze_batch_jsonl_opts(fp_jsonl.as_bytes(), &audit, false)
            .expect("fp")
            .pii_findings,
        0
    );
    let spaced_pan = format!("{} {} {} {}", "4111", "1111", "1111", "1111");
    let tp_jsonl = format!(
        r#"{{"custom_id":"tp1","method":"POST","url":"/v1/chat/completions","body":{{"model":"m","messages":[{{"role":"user","content":"é {spaced_pan} é"}}]}}}}"#,
    ) + "\n";
    assert_eq!(
        analyze_batch_jsonl_opts(tp_jsonl.as_bytes(), &audit, false)
            .expect("tp")
            .pii_findings,
        1
    );

    // /v1/completions prompt string/array projection and rewrite
    let mut prompt_items: Vec<BatchInputLine> = vec![
        json::parse_str(r#"{"custom_id":"p1","method":"POST","url":"/v1/completions","body":{"model":"m","prompt":"one"}}"#).expect("p1"),
        json::parse_str(r#"{"custom_id":"p2","method":"POST","url":"/v1/completions","body":{"model":"m","prompt":["two","three"]}}"#).expect("p2"),
    ];
    let (proj, complete) = build_conversation_projection(&prompt_items);
    assert!(complete);
    assert!(String::from_utf8_lossy(&proj).contains("three"));
    let rw = apply_conversation_rewrite(
        &mut prompt_items,
        br#"{"messages":[{"role":"user","content":"ONE"},{"role":"user","content":"TWO"},{"role":"user","content":"THREE"}]}"#,
    )
    .expect("rw");
    let rw_str = String::from_utf8(rw).expect("utf8");
    assert!(rw_str.contains("ONE") && rw_str.contains("THREE"));

    // ListFiles / ListBatches unknown after cursor and limit=0 / huge clamping
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let f1 = make_file_rec_json(FileRecSpec {
        id: "file-p1",
        ..FileRecSpec::default()
    });
    for (query, want_len) in [
        ("after=unknown", 0usize),
        ("limit=0", 1),
        ("limit=99999", 1),
    ] {
        let req = make_req(ROUTE_FILES_LIST, 0, "GET", "/v1/files", query, &[], "");
        let (s, _) = plane.request(&mut buf, &req, b"").expect("lf");
        let mut s = s.expect("session");
        let lp = encode_lookup_hits(&[(&file_key("file-p1"), &f1)]);
        let ans = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let (_, rbody) = extract_response(ans.records());
        let list: ListFilesResponse = json::parse(&rbody).expect("list");
        assert_eq!(list.data.len(), want_len);
        let _ = HostPlane::end(s, &mut buf).expect("end");
    }
    let b1 = json::to_vec(&json::json!({
        "id": "batch_p1",
        "upstream_id": "batch_p1",
        "upstream_name": "openai-primary",
        "protocol": "openai",
        "input_file_id": "file-p1",
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
        "status": "validating",
        "created_at": 1767000000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("b1");
    for (query, want_len) in [
        ("after=unknown", 0usize),
        ("limit=0", 1),
        ("limit=99999", 1),
    ] {
        let req = make_req(ROUTE_BATCHES_LIST, 0, "GET", "/v1/batches", query, &[], "");
        let (s, _) = plane.request(&mut buf, &req, b"").expect("lb");
        let mut s = s.expect("session");
        let lp = encode_lookup_hits(&[(&batch_key("batch_p1"), &b1)]);
        let ans = HostPlane::piece(&mut s, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let (_, rbody) = extract_response(ans.records());
        let list: ListBatchesResponse = json::parse(&rbody).expect("list");
        assert_eq!(list.data.len(), want_len);
        let _ = HostPlane::end(s, &mut buf).expect("end");
    }

    // RFC 3339 leap day, pre-1970, and empty fractional seconds
    assert!(parse_rfc3339_to_unix("2024-02-29T12:00:00Z").is_some());
    assert!(parse_rfc3339_to_unix("2025-02-29T12:00:00Z").is_none());
    assert!(parse_rfc3339_to_unix("1969-12-31T23:59:59Z").is_none());
    assert!(parse_rfc3339_to_unix("2026-01-01T00:00:00.Z").is_none());
}

#[test]
fn r5_red_01_gemini_omitted_batch_stats_defers_usage_and_partial_output_id() {
    let plane = open_plane(b"{}");
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);
    let gem_target = make_target(
        "gemini",
        "gemini-2.5-pro",
        "gem-main",
        r#"{"gemini_api_version":"v1"}"#,
    );
    let gem_results = concat!(
        r#"{"key":"g1","response":{"responseId":"gr_ns","modelVersion":"gemini-2.5-pro","candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}}}"#,
        "\n"
    );

    // (a) Recovery-first: completed Gemini LRO omitting batchStats must defer RUN_USAGE
    // and backfill request_counts.completed / batch_requests ledger from actual results.
    let brec_r = json::to_vec(&json::json!({
        "id": "batch_gem_ns_r",
        "upstream_id": "batches/gem_ns_r",
        "upstream_name": "gem-main",
        "protocol": "gemini",
        "work_ref": "wk_gem_ns_r",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "gemini-2.5-pro",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1767000000u64,
        "request_counts": {"total": 0, "completed": 0, "failed": 0},
        "usage_settled": false
    }))
    .expect("brec_r");
    let rreq = make_req(
        ROUTE_RECOVERY,
        p::RQ_RECOVERY,
        "GET",
        "/_internal/batches/recover",
        "batch_id=batch_gem_ns_r",
        &[],
        "wk_gem_ns_r",
    );
    let (sess, _) = plane.request(&mut buf, &rreq, b"").expect("recover");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&batch_key("batch_gem_ns_r"), &brec_r)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let gem_done =
        br#"{"name":"batches/gem_ns_r","done":true,"response":{"responsesFile":"files/gem_ns_out"}}"#;
    let ans1 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gem_done,
    )
    .expect("gem done");
    assert!(
        !ans1.records().flatten().any(|r| r.tag == pt::RUN_USAGE),
        "Gemini completed LRO omitting batchStats must defer RUN_USAGE"
    );
    assert!(
        ans1.records().flatten().any(|r| r.tag == pt::UP_NEW),
        "Gemini recovery must emit UP_NEW to fetch responsesFile"
    );
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd2");
    let ans2 = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gem_results.as_bytes(),
    )
    .expect("gem results");
    assert!(ans2.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    let ledgers = collect_ledgers(ans2.records());
    assert_eq!(ledgers.get("input").copied(), Some(10 * 1_000_000));
    assert_eq!(ledgers.get("output").copied(), Some(5 * 1_000_000));
    assert_eq!(ledgers.get("batch_requests").copied(), Some(1_000_000));
    let stored = extract_stores(ans2.records());
    let settled: BatchRecord = json::parse(
        stored
            .get(&batch_key("batch_gem_ns_r"))
            .expect("batch stored"),
    )
    .expect("parse");
    assert_eq!(settled.request_counts.completed, 1);
    assert_eq!(settled.request_counts.total, 1);
    assert!(settled.usage_settled);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // (b) Download-first: backfills completed count and batch_requests ledger when initially 0.
    let brec_df = json::to_vec(&json::json!({
        "id": "batch_gem_ns_df",
        "upstream_id": "batches/gem_ns_df",
        "upstream_name": "gem-main",
        "protocol": "gemini",
        "work_ref": "wk_gem_ns_df",
        "input_file_id": "file-1",
        "output_file_id": "file-out-batch_gem_ns_df",
        "endpoint": "/v1/chat/completions",
        "model": "gemini-2.5-pro",
        "completion_window": "24h",
        "status": "completed",
        "created_at": 1767000000u64,
        "request_counts": {"total": 0, "completed": 0, "failed": 0},
        "results_path": "files/gem_ns_df_out",
        "usage_settled": false
    }))
    .expect("brec_df");
    let frec_df = json::to_vec(&json::json!({
        "id": "file-out-batch_gem_ns_df",
        "upstream_id": "batches/gem_ns_df",
        "upstream_name": "gem-main",
        "protocol": "gemini",
        "filename": "batch_gem_ns_df-output.jsonl",
        "purpose": "batch_output",
        "bytes": 0u64,
        "sha256_hex": "",
        "created_at": 1767000000u64,
        "item_count": 0u64,
        "primary_model": "gemini-2.5-pro",
        "endpoint": "/v1/chat/completions",
        "results_path": "files/gem_ns_df_out",
        "is_error_projection": false,
        "batch_id": "batch_gem_ns_df",
        "work_ref": "wk_gem_ns_df",
        "usage_settled": false
    }))
    .expect("frec_df");
    let creq = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-out-batch_gem_ns_df/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &creq, b"").expect("content");
    let mut sess = sess.expect("session");
    let lp1 = encode_lookup_hits(&[(&file_key("file-out-batch_gem_ns_df"), &frec_df)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp1).expect("lp1");
    let lp2 = encode_lookup_hits(&[(&batch_key("batch_gem_ns_df"), &brec_df)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp2).expect("lp2");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &gem_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gem_results.as_bytes(),
    )
    .expect("body");
    assert!(ans.records().flatten().any(|r| r.tag == pt::RUN_USAGE));
    let ledgers = collect_ledgers(ans.records());
    assert_eq!(ledgers.get("batch_requests").copied(), Some(1_000_000));
    let stored = extract_stores(ans.records());
    let settled: BatchRecord = json::parse(
        stored
            .get(&batch_key("batch_gem_ns_df"))
            .expect("batch stored"),
    )
    .expect("parse");
    assert_eq!(settled.request_counts.completed, 1);
    assert_eq!(settled.request_counts.total, 1);
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // (c) Non-Completed terminal Gemini batch with partial successes emits output_file_id.
    let partial = br#"{"name":"batches/gem_partial","metadata":{"state":"BATCH_STATE_CANCELLED","createTime":"2026-12-28T00:00:00Z","endTime":"2026-12-28T01:00:00Z","batchStats":{"requestCount":"2","successfulRequestCount":"1","failedRequestCount":"1"}},"response":{"responsesFile":"files/gem_partial_out"}}"#;
    let ctx = BatchResponseCtx {
        busbar_batch_id: "batch_gem_partial",
        input_file_id: "file-1",
        endpoint: "/v1/chat/completions",
        model: Some("gemini-2.5-pro"),
        completion_window: "24h",
        metadata: None,
        now_s: 1767000000,
    };
    let tr = translate_batch_response("gemini", &ctx, partial).expect("partial");
    assert_eq!(tr.batch.status, BatchStatus::Cancelled);
    assert_eq!(
        tr.batch.output_file_id.as_deref(),
        Some("file-out-batch_gem_partial")
    );
}

#[test]
fn r5_red_02_projection_allowlist_validates_value_shapes_and_part_keys() {
    for (label, raw) in [
        (
            "temp_str",
            r#"{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","temperature":"secret","messages":[{"role":"user","content":"hi"}]}}"#,
        ),
        (
            "seed_obj",
            r#"{"custom_id":"2","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","seed":{"secret":"x"},"messages":[{"role":"user","content":"hi"}]}}"#,
        ),
        (
            "stream_str",
            r#"{"custom_id":"3","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","stream":"secret","messages":[{"role":"user","content":"hi"}]}}"#,
        ),
        (
            "logprobs_str",
            r#"{"custom_id":"4","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","logprobs":"secret","messages":[{"role":"user","content":"hi"}]}}"#,
        ),
        (
            "service_tier_secret",
            r#"{"custom_id":"5","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","service_tier":"confidential-data","messages":[{"role":"user","content":"hi"}]}}"#,
        ),
        (
            "reasoning_effort_secret",
            r#"{"custom_id":"6","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","reasoning_effort":"confidential-data","messages":[{"role":"user","content":"hi"}]}}"#,
        ),
        (
            "encoding_format_secret",
            r#"{"custom_id":"7","method":"POST","url":"/v1/embeddings","body":{"model":"text-embedding-3-small","encoding_format":"confidential-data","input":"hi"}}"#,
        ),
        (
            "truncation_secret",
            r#"{"custom_id":"8","method":"POST","url":"/v1/responses","body":{"model":"gpt-4o-mini","truncation":"confidential-data","input":"hi"}}"#,
        ),
        (
            "verbosity_secret",
            r#"{"custom_id":"9","method":"POST","url":"/v1/responses","body":{"model":"gpt-4o-mini","verbosity":"confidential-data","input":"hi"}}"#,
        ),
        (
            "modalities_secret",
            r#"{"custom_id":"10","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","modalities":["confidential-data"],"messages":[{"role":"user","content":"hi"}]}}"#,
        ),
        (
            "msg_role_obj",
            r#"{"custom_id":"11","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":{"secret":"x"},"content":"hi"}]}}"#,
        ),
        (
            "input_role_obj",
            r#"{"custom_id":"12","method":"POST","url":"/v1/responses","body":{"model":"gpt-4o-mini","input":[{"role":{"secret":"x"},"content":"hi"}]}}"#,
        ),
        (
            "part_extra_key",
            r#"{"custom_id":"13","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":[{"type":"text","text":"ok","extra":"secret"}]}]}}"#,
        ),
        (
            "part_type_obj",
            r#"{"custom_id":"14","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":[{"type":{"secret":"x"},"text":"ok"}]}]}}"#,
        ),
    ] {
        let item: BatchInputLine = json::parse_str(raw).expect(label);
        let (_, complete) = build_conversation_projection(&[item]);
        assert!(!complete, "{label} must mark PJ_TEXT_COMPLETE=0");
    }

    let clean: BatchInputLine = json::parse_str(
        r#"{"custom_id":"ok","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","temperature":0.5,"seed":42,"logprobs":true,"service_tier":"auto","modalities":["text"],"messages":[{"role":"user","content":[{"type":"text","text":"ok"}]}]}}"#,
    )
    .expect("clean");
    let (_, complete) = build_conversation_projection(&[clean]);
    assert!(complete, "valid allowlisted shapes must remain complete");
}

#[test]
fn r5_red_04_batch_errors_sanitize_arn_s3_and_normalize_object() {
    let ctx = BatchResponseCtx {
        busbar_batch_id: "batch_r5_err",
        input_file_id: "file-1",
        endpoint: "/v1/chat/completions",
        model: Some("anthropic.claude-3-5-sonnet"),
        completion_window: "24h",
        metadata: None,
        now_s: 1767000000,
    };
    let br_raw = br#"{"jobArn":"arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/abc","status":"Failed","message":"Unable to access s3://internal-bucket/in/file-1.jsonl with role arn:aws:iam::123456789012:role/BusbarBatch"}"#;
    let br_tr = translate_batch_response("bedrock", &ctx, br_raw).expect("bedrock");
    let br_msg = &br_tr.batch.errors.expect("errors").data[0].message;
    assert!(!br_msg.contains("s3://"), "leaked s3 URI: {br_msg}");
    assert!(!br_msg.contains("arn:"), "leaked ARN: {br_msg}");
    assert!(
        !br_msg.contains("internal-bucket"),
        "leaked bucket: {br_msg}"
    );
    assert!(
        !br_msg.contains("123456789012"),
        "leaked account ID: {br_msg}"
    );

    let gem_raw = br#"{"name":"batches/gem_err","error":{"code":7,"message":"Denied arn:aws:iam::999999999999:role/Secret on s3://priv/out"}}"#;
    let gem_tr = translate_batch_response("gemini", &ctx, gem_raw).expect("gemini");
    let gem_msg = &gem_tr.batch.errors.expect("errors").data[0].message;
    assert!(!gem_msg.contains("arn:"), "leaked ARN: {gem_msg}");
    assert!(!gem_msg.contains("s3://"), "leaked s3 URI: {gem_msg}");
    assert!(!gem_msg.contains("priv"), "leaked bucket: {gem_msg}");

    let oai_raw = br#"{"id":"batch_o5","object":"batch","endpoint":"/v1/chat/completions","errors":{"object":"not-list","data":[]},"input_file_id":"f1","completion_window":"24h","status":"failed","output_file_id":null,"error_file_id":null,"created_at":1,"in_progress_at":null,"expires_at":null,"finalizing_at":null,"completed_at":null,"failed_at":2,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":1,"completed":0,"failed":1},"metadata":null}"#;
    let oai_tr = translate_batch_response("openai", &ctx, oai_raw).expect("openai");
    assert_eq!(oai_tr.batch.errors.expect("errors").object, "list");
}

#[test]
fn r5_red_05_adjacent_pii_after_redacted_token_is_caught() {
    let audit_limits = Limits {
        pii_screening_mode: PiiMode::Audit,
        ..Limits::default()
    };
    let redact_limits = Limits {
        pii_screening_mode: PiiMode::Redact,
        ..Limits::default()
    };
    let fake_sk = format!("{}{}", "sk-proj-", "secretkey1234567890");
    let fake_aws = format!("{}{}", "AKIA", "A".repeat(16));
    let ssn_sk = format!("000-00-0000{fake_sk}");
    let ssn_aws = format!("000-00-0000{fake_aws}");
    for (sample, secret) in [
        (ssn_sk.as_str(), fake_sk.as_str()),
        (ssn_aws.as_str(), fake_aws.as_str()),
        ("000-00-0000victim@corp.com", "victim@corp.com"),
    ] {
        let jsonl = format!(
            r#"{{"custom_id":"p1","method":"POST","url":"/v1/chat/completions","body":{{"model":"gpt-4o-mini","messages":[{{"role":"user","content":"{sample}"}}]}}}}"#
        ) + "\n";
        let audit = analyze_batch_jsonl(jsonl.as_bytes(), &audit_limits).expect("audit");
        assert_eq!(
            audit.pii_findings, 2,
            "must count both PII tokens in {sample}"
        );
        let redacted = analyze_batch_jsonl(jsonl.as_bytes(), &redact_limits).expect("redact");
        let text = String::from_utf8(redacted.screened_bytes.expect("screened")).expect("utf8");
        assert!(text.contains("[REDACTED:SSN]"), "missing SSN tag in {text}");
        assert!(
            !text.contains(secret),
            "leaked adjacent secret {secret}: {text}"
        );
    }
}

#[test]
fn r5_red_06_best_of_enforced_in_token_estimate() {
    let limits = Limits {
        max_estimated_tokens_per_batch: 10_000,
        ..Limits::default()
    };
    let raw = br#"{"custom_id":"b1","method":"POST","url":"/v1/completions","body":{"model":"gpt-3.5-turbo-instruct","prompt":"hi","max_tokens":4096,"best_of":20}}
"#;
    for retain in [true, false] {
        let err = analyze_batch_jsonl_opts(raw, &limits, retain)
            .expect_err("best_of must multiply estimated output tokens");
        assert!(
            err.contains("max_estimated_tokens_per_batch"),
            "unexpected error for retain={retain}: {err}"
        );
    }
}

#[test]
fn r5_red_07_output_gate_respects_max_file_bytes_below_projection_cap() {
    let plane = open_plane(br#"{"limits":{"max_file_bytes":65536}}"#);
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);

    // (a) OpenAI raw passthrough under RQ_OUTPUT exceeding max_file_bytes (< MAX_PROJECTION_BYTES).
    let oai_target = make_target("openai", "gpt-4o-mini", "openai-primary", "{}");
    let oai_frec = make_file_rec_json(FileRecSpec {
        id: "file-oai-r57",
        upstream_id: "file-oai-r57",
        purpose: "batch_output",
        ..FileRecSpec::default()
    });
    let req = make_req(
        ROUTE_FILES_CONTENT,
        p::RQ_OUTPUT,
        "GET",
        "/v1/files/file-oai-r57/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("oai req");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-oai-r57"), &oai_frec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &oai_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let big_oai = vec![b'a'; 100 * 1024];
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        &big_oai,
    )
    .expect("body");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(502));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(
        err.error.code.as_deref(),
        Some("upstream_response_too_large")
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // (b) Anthropic translated output under RQ_OUTPUT exceeding max_file_bytes (< MAX_PROJECTION_BYTES).
    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let anth_frec = make_file_rec_json(FileRecSpec {
        id: "file-anth-r57",
        upstream_id: "msgbatch_r57",
        upstream_name: "anth-main",
        protocol: "anthropic",
        purpose: "batch_output",
        bytes: 0,
        results_path: Some("/v1/messages/batches/msgbatch_r57/results"),
        ..FileRecSpec::default()
    });
    let mut anth_raw = String::new();
    for i in 0..250 {
        anth_raw.push_str(&format!(
            r#"{{"custom_id":"r{i:03}","result":{{"type":"succeeded","message":{{"id":"m","model":"c","content":[{{"type":"text","text":"x"}}],"stop_reason":"end_turn","usage":{{"input_tokens":1,"output_tokens":1}}}}}}}}"#,
        ));
        anth_raw.push('\n');
    }
    assert!(anth_raw.len() < 65536);
    let areq = make_req(
        ROUTE_FILES_CONTENT,
        p::RQ_OUTPUT,
        "GET",
        "/v1/files/file-anth-r57/content",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &areq, b"").expect("anth req");
    let mut sess = sess.expect("session");
    let lp = encode_lookup_hits(&[(&file_key("file-anth-r57"), &anth_frec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &anth_target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        anth_raw.as_bytes(),
    )
    .expect("body");
    let (st, rbody) = extract_response(ans.records());
    assert_eq!(st, Some(502));
    let err: ErrorResponse = json::parse(&rbody).expect("err");
    assert_eq!(
        err.error.code.as_deref(),
        Some("upstream_response_too_large")
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");
}

#[test]
fn r5_red_08_results_line_limit_returns_502_under_output_gate() {
    let plane = open_plane(br#"{"limits":{"max_requests_per_batch":2}}"#);
    let mut buf = HostPlane::buffer();
    let head = encode_up_head(200);

    let anth_target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-main", "{}");
    let anth_frec = make_file_rec_json(FileRecSpec {
        id: "file-anth-r58",
        upstream_id: "msgbatch_r58",
        upstream_name: "anth-main",
        protocol: "anthropic",
        purpose: "batch_output",
        bytes: 0,
        results_path: Some("/v1/messages/batches/msgbatch_r58/results"),
        ..FileRecSpec::default()
    });
    let anth_3 = concat!(
        r#"{"custom_id":"1","result":{"type":"succeeded","message":{"id":"m1","model":"c","content":[{"type":"text","text":"a"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}}}"#,
        "\n",
        r#"{"custom_id":"2","result":{"type":"succeeded","message":{"id":"m2","model":"c","content":[{"type":"text","text":"b"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}}}"#,
        "\n",
        r#"{"custom_id":"3","result":{"type":"succeeded","message":{"id":"m3","model":"c","content":[{"type":"text","text":"c"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}}}"#,
        "\n"
    );

    let gem_target = make_target("gemini", "gemini-2.5-pro", "gem-main", "{}");
    let gem_frec = make_file_rec_json(FileRecSpec {
        id: "file-gem-r58",
        upstream_id: "batches/gem_r58",
        upstream_name: "gem-main",
        protocol: "gemini",
        purpose: "batch_output",
        bytes: 0,
        results_path: Some("files/gem_r58_out"),
        ..FileRecSpec::default()
    });
    let gem_3 = concat!(
        r#"{"key":"1","response":{"responseId":"g1","candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":"STOP"}]}}"#,
        "\n",
        r#"{"key":"2","response":{"responseId":"g2","candidates":[{"content":{"parts":[{"text":"b"}]},"finishReason":"STOP"}]}}"#,
        "\n",
        r#"{"key":"3","response":{"responseId":"g3","candidates":[{"content":{"parts":[{"text":"c"}]},"finishReason":"STOP"}]}}"#,
        "\n"
    );

    for (fid, frec, target, payload) in [
        ("file-anth-r58", anth_frec, anth_target, anth_3.as_bytes()),
        ("file-gem-r58", gem_frec, gem_target, gem_3.as_bytes()),
    ] {
        let path = format!("/v1/files/{fid}/content");
        let req = make_req(ROUTE_FILES_CONTENT, p::RQ_OUTPUT, "GET", &path, "", &[], "");
        let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
        let mut sess = sess.expect("session");
        let lp = encode_lookup_hits(&[(&file_key(fid), &frec)]);
        let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
        let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
        let _ =
            HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
        let ans = HostPlane::piece(
            &mut sess,
            &mut buf,
            p::FROM_UPSTREAM,
            p::P_BODY | p::P_END,
            payload,
        )
        .expect("body");
        let (st, rbody) = extract_response(ans.records());
        assert_eq!(st, Some(502), "{fid} must return 502 on max_lines overflow");
        let err: ErrorResponse = json::parse(&rbody).expect("err");
        assert_eq!(
            err.error.code.as_deref(),
            Some("upstream_response_too_large")
        );
        assert!(ans.records().flatten().any(|r| r.tag == pt::ATTEMPT));
        let _ = HostPlane::end(sess, &mut buf).expect("end");
    }
}

#[test]
fn r5_cov_small_key_set_spill_and_duplicate_rejection() {
    let limits = Limits::default();

    // (a) 10 unique body keys trigger inline(8) -> Spilled(BTreeSet) and pass.
    let ok_10 = br#"{"custom_id":"s1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","k1":1,"k2":2,"k3":3,"k4":4,"k5":5,"k6":6,"k7":7,"k8":8,"k9":9}}
"#;
    assert!(analyze_batch_jsonl_opts(ok_10, &limits, false).is_ok());

    // (b) 10th key duplicating one of the first 8 inline keys is rejected after spill.
    let dup_inline = br#"{"custom_id":"s2","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","k1":1,"k2":2,"k3":3,"k4":4,"k5":5,"k6":6,"k7":7,"k8":8,"k2":9}}
"#;
    let err_inline = analyze_batch_jsonl_opts(dup_inline, &limits, false)
        .expect_err("duplicate of pre-spill inline key must fail");
    assert!(
        err_inline.contains("duplicate"),
        "unexpected error: {err_inline}"
    );

    // (c) 11th key duplicating the 9th post-spill key is rejected.
    let dup_spilled = br#"{"custom_id":"s3","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","k1":1,"k2":2,"k3":3,"k4":4,"k5":5,"k6":6,"k7":7,"k8":8,"k9":9,"k8":10}}
"#;
    let err_spilled = analyze_batch_jsonl_opts(dup_spilled, &limits, false)
        .expect_err("duplicate of post-spill key must fail");
    assert!(
        err_spilled.contains("duplicate"),
        "unexpected error: {err_spilled}"
    );
}

#[test]
fn r5_cov_03_gemini_jsonl_ignores_numeric_message_element() {
    let raw = br#"{"custom_id":"r1","method":"POST","url":"/v1/chat/completions","body":{"model":"gemini-2.5-pro","messages":[123],"prompt":"hello"}}
"#;
    let out = busbar_plane_batch::translate::translate_openai_jsonl_to_gemini_jsonl(raw)
        .expect("translate");
    let line: json::Value = json::parse(out.trim_ascii()).expect("parse");
    let contents = line["request"]["contents"].as_array().expect("contents");
    assert_eq!(contents.len(), 1);
    assert_eq!(contents[0]["parts"][0]["text"].as_str(), Some("hello"));
}

#[test]
fn r6_red_gemini_null_usage_metadata_does_not_synthesize_zero_usage_or_shadow_nested() {
    let ctx = BatchResponseCtx {
        busbar_batch_id: "batch_gem_null",
        input_file_id: "file-1",
        endpoint: "/v1/chat/completions",
        model: Some("gemini-2.5-pro"),
        completion_window: "24h",
        metadata: None,
        now_s: 1_767_000_000,
    };

    // 1. Explicit `"usageMetadata": null` with no nested usage must yield `usage == None`
    //    so deferred results usage settlement is NOT skipped.
    let raw_null = br#"{"name":"batches/gem-null-1","metadata":{"state":"BATCH_STATE_SUCCEEDED","output":{"responsesFile":"files/gem-out-1"}},"usageMetadata":null}"#;
    let tr_null = translate_batch_response("gemini", &ctx, raw_null).expect("parse null usage");
    assert!(
        tr_null.batch.usage.is_none(),
        "explicit JSON null usageMetadata must yield None, got {:?}",
        tr_null.batch.usage
    );

    // 2. Root `"usageMetadata": null` must NOT shadow valid nested `response.usageMetadata`.
    let raw_shadow = br#"{"name":"batches/gem-null-2","usageMetadata":null,"response":{"responsesFile":"files/gem-out-2","usageMetadata":{"promptTokenCount":120,"candidatesTokenCount":45,"totalTokenCount":165}},"metadata":{"state":"BATCH_STATE_SUCCEEDED"}}"#;
    let tr_shadow = translate_batch_response("gemini", &ctx, raw_shadow).expect("parse nested");
    let u = tr_shadow
        .batch
        .usage
        .expect("nested response.usageMetadata must not be shadowed by root null");
    assert_eq!(u.input_tokens, 120);
    assert_eq!(u.output_tokens, 45);
    assert_eq!(u.total_tokens, 165);
}

#[test]
fn r6_red_anthropic_and_gemini_nullable_usage_counters_parse_cleanly() {
    let anth_jsonl = br#"{"custom_id":"a-null","result":{"type":"succeeded","message":{"id":"msg_n1","model":"claude-sonnet-4-20250514","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5,"cache_read_input_tokens":null,"cache_creation_input_tokens":null}}}}
"#;
    let (ok_a, _, usage_a) =
        translate_anthropic_results_jsonl(anth_jsonl, "claude-sonnet-4-20250514")
            .expect("Anthropic nullable cache_*_input_tokens must parse cleanly");
    assert_eq!(usage_a.input_tokens, 10);
    assert_eq!(usage_a.output_tokens, 5);
    assert!(!ok_a.is_empty());

    let gem_jsonl = br#"{"key":"g-null","response":{"responseId":"r1","modelVersion":"gemini-2.5-pro","candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":6,"thoughtsTokenCount":null,"cachedContentTokenCount":null}}}
"#;
    let (ok_g, _, usage_g) = translate_gemini_results_jsonl(gem_jsonl, "gemini-2.5-pro")
        .expect("Gemini nullable usageMetadata counters must parse cleanly");
    assert_eq!(usage_g.input_tokens, 12);
    assert_eq!(usage_g.output_tokens, 6);
    assert!(!ok_g.is_empty());
}

#[test]
fn r6_red_finish_reasons_responses_incomplete_and_empty_inner_error() {
    // 1. Anthropic stop_reason="refusal" -> finish_reason="content_filter",
    //    "model_context_window_exceeded" -> "length", and empty inner error falls back to outer.
    let anth = concat!(
        r#"{"custom_id":"r-ref","result":{"type":"succeeded","message":{"id":"m1","model":"claude-sonnet-4-20250514","content":[{"type":"text","text":""}],"stop_reason":"refusal","usage":{"input_tokens":5,"output_tokens":1}}}}"#,
        "\n",
        r#"{"custom_id":"r-ctx","result":{"type":"succeeded","message":{"id":"m2","model":"claude-sonnet-4-20250514","content":[{"type":"text","text":"cut"}],"stop_reason":"model_context_window_exceeded","usage":{"input_tokens":5,"output_tokens":2}}}}"#,
        "\n",
        r#"{"custom_id":"r-err","result":{"type":"errored","error":{"type":"api_error","message":"outer diag","error":{"type":"","message":""}}}}"#,
        "\n"
    );
    let (ok_a, err_a, _) =
        translate_anthropic_results_jsonl(anth.as_bytes(), "claude-sonnet-4-20250514")
            .expect("translate anth");
    let ok_lines: Vec<json::Value> = std::str::from_utf8(&ok_a)
        .expect("utf8")
        .lines()
        .map(|l| json::parse_str(l).expect("json"))
        .collect();
    assert_eq!(
        ok_lines[0]["response"]["body"]["choices"][0]["finish_reason"].as_str(),
        Some("content_filter")
    );
    assert_eq!(
        ok_lines[1]["response"]["body"]["choices"][0]["finish_reason"].as_str(),
        Some("length")
    );
    let err_line: json::Value =
        json::parse_str(std::str::from_utf8(&err_a).expect("utf8").trim()).expect("err json");
    assert_eq!(err_line["error"]["code"].as_str(), Some("api_error"));
    assert_eq!(err_line["error"]["message"].as_str(), Some("outer diag"));

    // 2. Gemini promptFeedback.blockReason without candidates -> finish_reason="content_filter"
    //    and /v1/responses truncated/filtered outputs -> status="incomplete".
    let gem = br#"{"key":"g-blk","response":{"responseId":"rblk","modelVersion":"gemini-2.5-pro","promptFeedback":{"blockReason":"SAFETY"}}}
"#;
    let (ok_g_chat, _, _) =
        translate_gemini_results_jsonl(gem, "gemini-2.5-pro").expect("translate gem chat");
    let g_chat: json::Value =
        json::parse_str(std::str::from_utf8(&ok_g_chat).expect("utf8").trim()).expect("json");
    assert_eq!(
        g_chat["response"]["body"]["choices"][0]["finish_reason"].as_str(),
        Some("content_filter")
    );

    let plane_r = open_plane(b"{}");
    let mut rbuf = HostPlane::buffer();
    let rhead = encode_up_head(200);
    let gem_target = make_target("gemini", "gemini-2.5-pro", "gem-resp", "{}");
    let gem_frec = json::to_vec(&json::json!({
        "id": "file-gem-r6-resp",
        "upstream_id": "batches/gem-r6-resp",
        "upstream_name": "gem-resp",
        "protocol": "gemini",
        "filename": "batch_r6-output.jsonl",
        "purpose": "batch_output",
        "bytes": 0u64,
        "sha256_hex": "",
        "created_at": 1_767_000_000u64,
        "item_count": 1u64,
        "primary_model": "gemini-2.5-pro",
        "endpoint": "/v1/responses",
        "results_path": "files/gem-out-r6-resp",
        "is_error_projection": false,
        "batch_id": "batch_r6_resp",
        "work_ref": null,
        "usage_settled": true
    }))
    .expect("frec");
    let rreq = make_req(
        ROUTE_FILES_CONTENT,
        0,
        "GET",
        "/v1/files/file-gem-r6-resp/content",
        "",
        &[],
        "",
    );
    let (rsess, _) = plane_r.request(&mut rbuf, &rreq, b"").expect("req");
    let mut rsess = rsess.expect("sess");
    let rlp = encode_lookup_hits(&[(&file_key("file-gem-r6-resp"), &gem_frec)]);
    let _ = HostPlane::piece(&mut rsess, &mut rbuf, p::FROM_CORE, p::P_LOOKUP, &rlp).expect("lp");
    let _ = HostPlane::upstream(&mut rsess, &mut rbuf, &gem_target).expect("up");
    let _ =
        HostPlane::piece(&mut rsess, &mut rbuf, p::FROM_UPSTREAM, p::P_HEAD, &rhead).expect("hd");
    let rans = HostPlane::piece(
        &mut rsess,
        &mut rbuf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        gem,
    )
    .expect("body");
    let (rst, rbody) = extract_response(rans.records());
    assert_eq!(rst, Some(200));
    let _ = HostPlane::end(rsess, &mut rbuf).expect("end");
    let g_resp: json::Value =
        json::parse_str(std::str::from_utf8(&rbody).expect("utf8").trim()).expect("json");
    assert_eq!(
        g_resp["response"]["body"]["status"].as_str(),
        Some("incomplete")
    );
    assert_eq!(
        g_resp["response"]["body"]["incomplete_details"]["reason"].as_str(),
        Some("content_filter")
    );
}

#[test]
fn r6_red_openai_batch_rejects_same_output_and_error_file_id_and_unsafe_get_cancel_ids() {
    let ctx = BatchResponseCtx {
        busbar_batch_id: "batch_same_fe",
        input_file_id: "file-in-1",
        endpoint: "/v1/chat/completions",
        model: Some("gpt-4o-mini"),
        completion_window: "24h",
        metadata: None,
        now_s: 1_767_000_000,
    };
    let same_fe = br#"{"id":"batch_oai_same","object":"batch","endpoint":"/v1/chat/completions","input_file_id":"file-in-1","completion_window":"24h","status":"completed","output_file_id":"file-dup-1","error_file_id":"file-dup-1","created_at":1767000000,"request_counts":{"total":1,"completed":1,"failed":0}}"#;
    assert!(
        translate_batch_response("openai", &ctx, same_fe).is_err(),
        "output_file_id == error_file_id must be rejected"
    );

    let opts = ProviderOptions::default();
    assert!(translate_get_batch("openai", "../admin?x=1", &opts).is_err());
    assert!(translate_get_batch("anthropic", "msgbatch/../../x", &opts).is_err());
    assert!(translate_get_batch("gemini", "files/not-a-batch", &opts).is_err());
    assert!(translate_get_batch("gemini", "abc:cancel", &opts).is_err());
    assert!(translate_get_batch("bedrock", "..", &opts).is_err());
    assert!(
        busbar_plane_batch::translate::translate_cancel_batch("openai", "b1/../../x", &opts)
            .is_err()
    );
    assert!(
        busbar_plane_batch::translate::translate_cancel_batch("gemini", "abc:delete", &opts)
            .is_err()
    );
    assert!(busbar_plane_batch::translate::translate_cancel_batch("bedrock", "..", &opts).is_err());
}

#[test]
fn r6_red_rewrite_preserves_multimodal_parts_and_omitted_content() {
    let raw = concat!(
        r#"{"custom_id":"mm1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"text","text":"Call 123-45-6789"},{"type":"image_url","image_url":{"url":"https://img.example/a.png"}}]},{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]}}"#,
        "\n"
    );
    let mut analysis = analyze_batch_jsonl(raw.as_bytes(), &Limits::default()).expect("analyze");
    let rewrite = br#"{"messages":[{"role":"user","content":"Call [REDACTED]"},{"role":"assistant","content":""}]}"#;
    let rewritten =
        apply_conversation_rewrite(&mut analysis.items, rewrite).expect("apply rewrite");
    let line: json::Value =
        json::parse_str(std::str::from_utf8(&rewritten).expect("utf8").trim()).expect("json");
    let msgs = line["body"]["messages"].as_array().expect("messages");
    let user_parts = msgs[0]["content"]
        .as_array()
        .expect("multimodal content array must be preserved on rewrite");
    assert_eq!(user_parts.len(), 2);
    assert_eq!(user_parts[0]["text"].as_str(), Some("Call [REDACTED]"));
    assert_eq!(user_parts[1]["type"].as_str(), Some("image_url"));
    assert!(
        msgs[1].get("content").is_none(),
        "omitted assistant content must not gain empty string on no-op rewrite"
    );

    // Mixed bare string + object text part + image_url must redact bare string too.
    let raw_mixed = concat!(
        r#"{"custom_id":"mm2","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o","messages":[{"role":"user","content":["SECRET_SSN_123",{"type":"text","text":"hello"},{"type":"image_url","image_url":{"url":"https://img.example/b.png"}}]}]}}"#,
        "
"
    );
    let mut analysis2 =
        analyze_batch_jsonl(raw_mixed.as_bytes(), &Limits::default()).expect("analyze mixed");
    let rewritten2 = apply_conversation_rewrite(
        &mut analysis2.items,
        br#"{"messages":[{"role":"user","content":"[REDACTED]\nhello"}]}"#,
    )
    .expect("apply mixed rewrite");
    let line2: json::Value =
        json::parse_str(std::str::from_utf8(&rewritten2).expect("utf8").trim()).expect("json");
    let parts2 = line2["body"]["messages"][0]["content"]
        .as_array()
        .expect("mixed content array preserved");
    assert_eq!(parts2.len(), 2);
    assert!(!std::str::from_utf8(&rewritten2)
        .expect("utf8")
        .contains("SECRET_SSN_123"));
    assert_eq!(parts2[1]["type"].as_str(), Some("image_url"));
}

#[test]
fn r6_red_streaming_pii_block_precedes_dup_id_and_redact_preserves_key_collisions() {
    // 1. Streaming path under PiiMode::Block must emit PiiBlocked (not Invalid duplicate custom_id)
    //    when a duplicate custom_id line also contains PII.
    let raw_dup_pii = concat!(
        r#"{"custom_id":"dup-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o","messages":[{"role":"user","content":"ok"}]}}"#,
        "\n",
        r#"{"custom_id":"dup-1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o","messages":[{"role":"user","content":"contact user@example.com"}]}}"#,
        "\n"
    );
    let block_limits = Limits {
        pii_screening_mode: PiiMode::Block,
        ..Limits::default()
    };
    let err = analyze_batch_jsonl_opts(raw_dup_pii.as_bytes(), &block_limits, false)
        .expect_err("must block PII");
    assert!(
        err.contains("PII screening blocked"),
        "streaming path must check PiiMode::Block before duplicate custom_id, got {err:?}"
    );

    // 2. Redacting two distinct PII keys in body must not silently drop one via key collision.
    let raw_col = concat!(
        r#"{"custom_id":"kcol","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o","a@example.com":"v1","b@example.com":"v2","messages":[{"role":"user","content":"hi"}]}}"#,
        "\n"
    );
    let redact_limits = Limits {
        pii_screening_mode: PiiMode::Redact,
        ..Limits::default()
    };
    let res = analyze_batch_jsonl_opts(raw_col.as_bytes(), &redact_limits, true).expect("redact");
    let red_bytes = res.screened_bytes.expect("redacted bytes");
    let line: json::Value =
        json::parse_str(std::str::from_utf8(&red_bytes).expect("utf8").trim()).expect("json");
    let body_obj = line["body"].as_object().expect("body object");
    assert_eq!(
        body_obj.len(),
        4,
        "redacted PII keys must be disambiguated instead of overwriting: {body_obj:?}"
    );
}

#[test]
fn r6_red_terminal_batch_ttl_covers_output_expires_after_and_upload_truncates_stored_filename() {
    // 1. Terminal batch TTL must be at least output_expires_after.seconds (e.g. 86400 > default 3600)
    //    so batch:<id> never expires before file:<output_file_id>.
    let plane = open_plane(br#"{"limits":{"default_file_ttl_secs":3600}}"#);
    let mut buf = HostPlane::buffer();
    let target = make_target("anthropic", "claude-sonnet-4-20250514", "anth-ttl", "{}");
    let head = encode_up_head(200);
    let stored_brec = json::to_vec(&json::json!({
        "id": "batch_ttl_r6",
        "upstream_id": "msgbatch_ttl_r6",
        "upstream_name": "anth-ttl",
        "protocol": "anthropic",
        "work_ref": "wk_ttl_r6",
        "input_file_id": "file-1",
        "endpoint": "/v1/chat/completions",
        "model": "claude-sonnet-4-20250514",
        "completion_window": "24h",
        "status": "in_progress",
        "created_at": 1_767_000_000u64,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
        "usage_settled": false,
        "output_expires_after_secs": 86_400u64
    }))
    .expect("brec");
    let req = make_req(
        ROUTE_BATCHES_GET,
        0,
        "GET",
        "/v1/batches/batch_ttl_r6",
        "",
        &[],
        "",
    );
    let (sess, _) = plane.request(&mut buf, &req, b"").expect("req");
    let mut sess = sess.expect("sess");
    let lp = encode_lookup_hits(&[(&batch_key("batch_ttl_r6"), &stored_brec)]);
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_CORE, p::P_LOOKUP, &lp).expect("lp");
    let _ = HostPlane::upstream(&mut sess, &mut buf, &target).expect("up");
    let _ = HostPlane::piece(&mut sess, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let ended = br#"{"id":"msgbatch_ttl_r6","processing_status":"ended","results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_ttl_r6/results","request_counts":{"processing":0,"succeeded":1,"errored":0,"canceled":0,"expired":0}}"#;
    let ans = HostPlane::piece(
        &mut sess,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        ended,
    )
    .expect("body");
    let bkey = batch_key("batch_ttl_r6");
    let batch_ttl = ans
        .records()
        .flatten()
        .find_map(|r| {
            if r.tag == pt::STORE {
                let (st, tail) = r.pod_tail::<p::StoreRec>().ok()?;
                let (k, _) = tail.split_at_checked(st.key_len as usize)?;
                if k == bkey.as_slice() {
                    return Some(st.ttl_s);
                }
            }
            None
        })
        .expect("batch STORE record");
    assert!(
        batch_ttl >= 86_400,
        "terminal batch TTL ({batch_ttl}) must be >= output_expires_after_secs (86400)"
    );
    let _ = HostPlane::end(sess, &mut buf).expect("end");

    // 2. OpenAI upload whose upstream response returns a >255-byte filename must persist the
    //    truncated filename matching the POST response.
    let long_name = format!("{}.jsonl", "f".repeat(300));
    let mut mp = Vec::new();
    mp.extend_from_slice(
        b"--b6\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n--b6\r\nContent-Disposition: form-data; name=\"file\"; filename=\"short.jsonl\"\r\nContent-Type: application/jsonl\r\n\r\n",
    );
    mp.extend_from_slice(
        br#"{"custom_id":"u1","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}}"#,
    );
    mp.extend_from_slice(b"\n--b6--\r\n");
    let oai_target = make_target("openai", "gpt-4o-mini", "oai-fn", "{}");
    let up_hdrs = [Pair {
        name: Str::new("content-type"),
        value: Bytes::new(b"multipart/form-data; boundary=b6"),
    }];
    let req_up = make_req(ROUTE_FILES_UPLOAD, 0, "POST", "/v1/files", "", &up_hdrs, "");
    let (sess_u, _) = plane.request(&mut buf, &req_up, &mp).expect("upload req");
    let mut sess_u = sess_u.expect("sess_u");
    let _ = HostPlane::upstream(&mut sess_u, &mut buf, &oai_target).expect("up");
    let _ =
        HostPlane::piece(&mut sess_u, &mut buf, p::FROM_UPSTREAM, p::P_HEAD, &head).expect("hd");
    let up_file = json::to_vec(&json::json!({
        "id": "file-oai-long",
        "object": "file",
        "bytes": 120,
        "created_at": 1_767_000_000u64,
        "filename": long_name,
        "purpose": "batch",
        "status": "processed"
    }))
    .expect("up file");
    let ans_u = HostPlane::piece(
        &mut sess_u,
        &mut buf,
        p::FROM_UPSTREAM,
        p::P_BODY | p::P_END,
        &up_file,
    )
    .expect("body");
    let (st_u, body_u) = extract_response(ans_u.records());
    assert_eq!(st_u, Some(200));
    let wire_f: OpenAIFile = json::parse(&body_u).expect("OpenAIFile");
    let stores_u = extract_stores(ans_u.records());
    let stored_f: FileRecord =
        json::parse(stores_u.get(&file_key(&wire_f.id)).expect("file store")).expect("FileRecord");
    assert_eq!(
        stored_f.filename, wire_f.filename,
        "stored FileRecord.filename must match truncated POST wire filename"
    );
    assert!(stored_f.filename.len() <= 255);
    let _ = HostPlane::end(sess_u, &mut buf).expect("end");
}
