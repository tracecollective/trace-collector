//! Comprehensive mock-HTTP integration tests for Gate 4a:
//! - Trace Collective Tier 1 (`multipart/related`), Tier 2a (single-part presigned PUT),
//!   and Tier 2b (multipart `UploadPart` with resume, abort, and R2 501 header guard).
//! - Dual-surface Hugging Face delivery (Buckets `/tree/` + Datasets `preupload` + atomic
//!   `commit` `/blob/`), 64 KiB / 8-line sniff preflight, STS/Pi derivatives, private default,
//!   HF-only isolation (zero TC calls, zero receipt leakage), and partial-success exit code `2`.
//! - `submit --dry-run [--json]` without reading credentials or making network calls.

use async_trait::async_trait;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tempfile::tempdir;
use trace_collector::detector::RulesOnlyDetector;
use trace_collector::envelope::{
    PackageOptions, VerifiedEnvelope, VerifiedMember, inspect_envelope_archive, package_envelope_v1,
};
use trace_collector::error::{CollectorError, ExitCode};
use trace_collector::gitleaks::probe_gitleaks;
use trace_collector::http_transport::{
    HttpMethod, HttpRequest, HttpResponse, HttpTransport, read_private_token_file,
};
use trace_collector::provenance::AllowRoots;
use trace_collector::redactor::{OpaqueCiphertextPolicy, RedactOptions, redact_jsonl};
use trace_collector::submit::{
    DeliveryState, HfSubmitTarget, SubmitMode, SubmitReport, SubmitRequest, TcSubmitTarget,
    execute_submit,
};
use trace_collector::trufflehog::{CredentialProfile, TrufflehogScanStatus};
use trace_collector::upload_hf::{
    HF_SNIFF_MAX_BYTES, HfDerivativeFormat, HfSurface, HfTarget, HfUploadConfig, HfVisibility,
    plan_hf_upload, preflight_hf_jsonl, upload_to_hf,
};
use trace_collector::upload_tc::{
    TcUploadConfig, UploadFailurePolicy, UploadTier, compute_idempotency_key, resume_state_path,
    upload_to_tc,
};

type Responder = Box<dyn Fn(&HttpRequest) -> Result<HttpResponse, CollectorError> + Send + Sync>;

struct MockTransport {
    requests: Mutex<Vec<HttpRequest>>,
    responder: Responder,
}

impl std::fmt::Debug for MockTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockTransport").finish()
    }
}

impl MockTransport {
    fn new<F>(f: F) -> Arc<Self>
    where
        F: Fn(&HttpRequest) -> Result<HttpResponse, CollectorError> + Send + Sync + 'static,
    {
        Arc::new(Self {
            requests: Mutex::new(Vec::new()),
            responder: Box::new(f),
        })
    }

    fn recorded(&self) -> Vec<HttpRequest> {
        self.requests.lock().expect("lock").clone()
    }
}

#[async_trait]
impl HttpTransport for MockTransport {
    async fn send(&self, request: HttpRequest) -> Result<HttpResponse, CollectorError> {
        self.requests.lock().expect("lock").push(request.clone());
        (self.responder)(&request)
    }
}

fn json_resp(status: u16, body: &Value) -> HttpResponse {
    HttpResponse {
        status,
        headers: BTreeMap::new(),
        body: serde_json::to_vec(body).expect("serialize mock json"),
    }
}

/// Build a real, Gitleaks-verified `.tc.tar.zst` archive in `out_dir` using synthetic fixtures.
fn build_synthetic_envelope(root: &Path, repeat_lines: usize) -> VerifiedEnvelope {
    let proj = root.join("repo");
    let out_dir = root.join("out");
    fs::create_dir_all(&proj).expect("mkdir proj");

    let trace_path = proj.join("session.jsonl");
    let mut raw = format!(
        "{{\"type\":\"session_meta\",\"payload\":{{\"cwd\":\"{}\"}}}}\n",
        proj.display()
    );
    for i in 0..repeat_lines {
        raw.push_str(&format!(
            "{{\"type\":\"response_item\",\"payload\":{{\"role\":\"assistant\",\"turn\":{i},\"text\":\"Synthetic turn {i} verifying streaming zstd framing and chunk boundaries cleanly.\"}}}}\n"
        ));
    }

    let allow = AllowRoots::try_new(&[proj]).expect("allow roots");
    let redacted = redact_jsonl(
        &raw,
        &trace_path,
        &allow,
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect("redact");

    let prepared = package_envelope_v1(
        &redacted,
        &out_dir,
        PackageOptions {
            emit_atif: false,
            credential_profile: CredentialProfile::Core,
        },
    )
    .expect("package envelope");

    inspect_envelope_archive(&prepared.archive_path, CredentialProfile::Core, &[])
        .expect("verify envelope")
}

#[tokio::test]
async fn tc_tier1_direct_multipart_related_streaming_upload() {
    if !probe_gitleaks().available {
        return;
    }
    let dir = tempdir().expect("tempdir");
    let env = build_synthetic_envelope(dir.path(), 4);
    let expected_idem = compute_idempotency_key(&env.envelope_canonical_sha256);

    let env_sha = env.envelope_canonical_sha256.clone();
    let transport = MockTransport::new(move |req| {
        assert_eq!(req.method, HttpMethod::Post);
        assert_eq!(req.url, "https://tc.example.test/v1/submissions/envelope");
        assert_eq!(req.header("Authorization"), Some("Bearer tc-secret-token"));
        assert_eq!(req.header("Idempotency-Key"), Some(expected_idem.as_str()));
        let ct = req.header("Content-Type").expect("content-type");
        assert!(ct.starts_with("multipart/related; boundary=\"tc-env-"));
        assert!(ct.contains("type=\"application/json\""));

        let body = req.body.materialize_bytes().expect("materialize");
        let cl: usize = req
            .header("Content-Length")
            .expect("content-length")
            .parse()
            .expect("parse cl");
        assert_eq!(body.len(), cl);
        assert!(
            String::from_utf8_lossy(&body).contains("trace-collective/envelope-v1"),
            "part 1 must carry envelope-v1 JSON metadata"
        );

        Ok(json_resp(
            202,
            &json!({
                "submission_id": "sub-tier1-001",
                "status": "received",
                "revision": 1,
                "envelope_canonical_sha256": env_sha,
                "expires_at": 1797780000000u64,
            }),
        ))
    });

    let cfg = TcUploadConfig::new("https://tc.example.test", dir.path().join("ws"));
    let receipt = upload_to_tc(
        &env,
        "tc-secret-token",
        Some(&json!({"format": "tc-client-pipeline-manifest/1"})),
        &cfg,
        transport.clone(),
    )
    .await
    .expect("tier1 upload succeeds");

    assert_eq!(receipt.submission_id, "sub-tier1-001");
    assert_eq!(receipt.tier, Some(UploadTier::Tier1Direct));
    assert_eq!(transport.recorded().len(), 1);
}

#[tokio::test]
async fn tc_tier2a_single_part_presigned_put_and_no_auth_leak() {
    if !probe_gitleaks().available {
        return;
    }
    let dir = tempdir().expect("tempdir");
    let env = build_synthetic_envelope(dir.path(), 8);
    let env_sha = env.envelope_canonical_sha256.clone();
    let expected_len = env.compressed_bytes.to_string();

    let transport = MockTransport::new(move |req| {
        if req.url == "https://tc.example.test/v1/submissions/uploads" {
            assert_eq!(req.header("Authorization"), Some("Bearer tc-token-2a"));
            let init_json: Value =
                serde_json::from_slice(&req.body.materialize_bytes().expect("body")).expect("json");
            assert!(
                init_json.get("part_sha256s").is_none(),
                "Tier 2a must omit part_sha256s"
            );
            return Ok(json_resp(
                201,
                &json!({
                    "upload_id": "up-2a-1",
                    "submission_id": "sub-2a-1",
                    "mode": "single_part",
                    "part_size": env.compressed_bytes,
                    "total_parts": 1,
                    "upload_expires_at": 9999999999999u64,
                    "parts": [{
                        "part_number": 1,
                        "url": "https://r2.example.test/single-put-presigned",
                        "method": "PUT",
                        "required_headers": {
                            "Content-Length": expected_len,
                            "x-amz-checksum-sha256": "fakeBase64Sha256=="
                        }
                    }]
                }),
            ));
        }
        if req.url == "https://r2.example.test/single-put-presigned" {
            assert_eq!(req.method, HttpMethod::Put);
            assert!(
                req.header("Authorization").is_none(),
                "Bearer token MUST NEVER be sent to presigned R2 URL"
            );
            assert_eq!(req.header("Content-Length"), Some(expected_len.as_str()));
            assert_eq!(
                req.header("x-amz-checksum-sha256"),
                Some("fakeBase64Sha256==")
            );
            return Ok(HttpResponse {
                status: 200,
                headers: BTreeMap::new(),
                body: Vec::new(),
            });
        }
        if req.url == "https://tc.example.test/v1/submissions/uploads/up-2a-1/complete" {
            let body: Value =
                serde_json::from_slice(&req.body.materialize_bytes().expect("body")).expect("json");
            assert_eq!(body["parts"], json!([]));
            return Ok(json_resp(
                202,
                &json!({
                    "submission_id": "sub-2a-1",
                    "status": "received",
                    "revision": 1,
                    "envelope_canonical_sha256": env_sha,
                    "expires_at": 1797780000000u64,
                }),
            ));
        }
        panic!("unexpected request URL: {}", req.url);
    });

    let mut cfg = TcUploadConfig::new("https://tc.example.test", dir.path().join("ws"));
    cfg.tier1_max_bytes = 16; // force Tier 2a on small synthetic archive
    cfg.tier2a_max_bytes = 10 * 1024 * 1024;

    let receipt = upload_to_tc(&env, "tc-token-2a", None, &cfg, transport.clone())
        .await
        .expect("tier 2a succeeds");
    assert_eq!(receipt.tier, Some(UploadTier::Tier2aSinglePart));
    assert_eq!(receipt.upload_id.as_deref(), Some("up-2a-1"));
    assert_eq!(transport.recorded().len(), 3);
}

#[tokio::test]
async fn tc_tier2b_multipart_resume_r2_header_contract_and_abort() {
    if !probe_gitleaks().available {
        return;
    }
    let dir = tempdir().expect("tempdir");
    // Generate enough synthetic records so the compressed archive spans >= 4 small parts.
    let env = build_synthetic_envelope(dir.path(), 120);
    let part_size = (env.compressed_bytes / 4).max(64);
    let total_parts = env.compressed_bytes.div_ceil(part_size) as usize;
    assert!(total_parts >= 3, "need at least 3 parts for resume test");

    let ws_dir = dir.path().join("ws");
    let env_sha = env.envelope_canonical_sha256.clone();

    // Phase 1: Fail part 3 with HTTP 503 so parts 1..2 complete and resume state is saved.
    let fail_part_3 = Arc::new(Mutex::new(true));
    let fail_flag = Arc::clone(&fail_part_3);
    let env_sha_c = env_sha.clone();
    let total_bytes = env.compressed_bytes;
    let transport = MockTransport::new(move |req| {
        if req.url == "https://tc.example.test/v1/submissions/uploads" {
            let init_json: Value =
                serde_json::from_slice(&req.body.materialize_bytes().expect("body")).expect("json");
            let shas = init_json["part_sha256s"]
                .as_array()
                .expect("Tier 2b must send part_sha256s");
            assert_eq!(shas.len(), total_parts);

            let parts: Vec<Value> = (1..=total_parts)
                .map(|n| {
                    let offset = (n - 1) as u64 * part_size;
                    let len = (total_bytes - offset).min(part_size);
                    json!({
                        "part_number": n,
                        "url": format!("https://r2.example.test/part/{n}?sig=ephemeral"),
                        "method": "PUT",
                        "required_headers": {
                            "Content-Length": len.to_string(),
                            "x-amz-content-sha256": shas[n - 1].as_str().expect("sha")
                        }
                    })
                })
                .collect();
            return Ok(json_resp(
                201,
                &json!({
                    "upload_id": "up-2b-resume",
                    "submission_id": "sub-2b-resume",
                    "mode": "multipart",
                    "part_size": part_size,
                    "total_parts": total_parts,
                    "upload_expires_at": 9999999999999u64,
                    "parts": parts,
                }),
            ));
        }

        if req.url == "https://tc.example.test/v1/submissions/uploads/up-2b-resume/parts" {
            let body: Value =
                serde_json::from_slice(&req.body.materialize_bytes().expect("body")).expect("json");
            let requested: Vec<usize> = body["part_numbers"]
                .as_array()
                .expect("part_numbers")
                .iter()
                .map(|v| v.as_u64().expect("u64") as usize)
                .collect();
            assert!(
                !requested.contains(&1),
                "resumed upload must NOT re-request already-completed part 1"
            );
            let parts: Vec<Value> = requested
                .iter()
                .map(|&n| {
                    let offset = (n - 1) as u64 * part_size;
                    let len = (total_bytes - offset).min(part_size);
                    json!({
                        "part_number": n,
                        "url": format!("https://r2.example.test/part/{n}?sig=refreshed"),
                        "method": "PUT",
                        "required_headers": {
                            "Content-Length": len.to_string(),
                            "x-amz-content-sha256": "0".repeat(64)
                        }
                    })
                })
                .collect();
            return Ok(json_resp(200, &json!({ "parts": parts })));
        }

        if let Some(rest) = req.url.strip_prefix("https://r2.example.test/part/") {
            let part_num: usize = rest
                .split('?')
                .next()
                .expect("part")
                .parse()
                .expect("usize");
            // Critical R2 invariants:
            assert!(req.header("Authorization").is_none());
            assert!(
                req.header("x-amz-checksum-sha256").is_none(),
                "UploadPart MUST NEVER send x-amz-checksum-sha256 (R2 501)"
            );
            assert!(req.header("x-amz-content-sha256").is_some());
            assert!(req.header("Content-Length").is_some());

            if part_num == 3 && *fail_flag.lock().expect("lock") {
                return Ok(HttpResponse {
                    status: 503,
                    headers: BTreeMap::from([("retry-after".to_owned(), "0".to_owned())]),
                    body: b"transient R2 outage".to_vec(),
                });
            }
            return Ok(HttpResponse {
                status: 200,
                headers: BTreeMap::from([("etag".to_owned(), format!("\"etag-part-{part_num}\""))]),
                body: Vec::new(),
            });
        }

        if req.url == "https://tc.example.test/v1/submissions/uploads/up-2b-resume/complete" {
            let body: Value =
                serde_json::from_slice(&req.body.materialize_bytes().expect("body")).expect("json");
            assert_eq!(body["parts"].as_array().expect("parts").len(), total_parts);
            return Ok(json_resp(
                202,
                &json!({
                    "submission_id": "sub-2b-resume",
                    "status": "received",
                    "revision": 1,
                    "envelope_canonical_sha256": env_sha_c,
                    "expires_at": 1797780000000u64,
                }),
            ));
        }

        panic!("unexpected URL: {}", req.url);
    });

    let mut cfg = TcUploadConfig::new("https://tc.example.test", &ws_dir);
    cfg.tier1_max_bytes = 8;
    cfg.tier2a_max_bytes = 16;
    cfg.multipart_part_size = part_size;
    cfg.max_retries = 1;
    cfg.retry_base_delay = Duration::ZERO;
    cfg.max_concurrent_parts = 1; // deterministic part 1..2 complete before part 3 fails

    let err = upload_to_tc(
        &env,
        "super-secret-tc-bearer",
        None,
        &cfg,
        transport.clone(),
    )
    .await
    .expect_err("part 3 should fail transiently");
    assert_eq!(err.exit_code(), ExitCode::NetworkFailure);

    // Verify local 0600 resume state contains completed ETags and NEVER tokens or presigned URLs.
    let state_file = resume_state_path(&ws_dir, &env.envelope_canonical_sha256);
    assert!(state_file.is_file(), "resume state must be persisted");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&state_file)
            .expect("meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "resume state must have mode 0600");
    }
    let state_text = fs::read_to_string(&state_file).expect("read state");
    assert!(state_text.contains("etag-part-1"));
    assert!(
        !state_text.contains("super-secret-tc-bearer"),
        "resume state must NEVER persist bearer tokens"
    );
    assert!(
        !state_text.contains("r2.example.test"),
        "resume state must NEVER persist presigned URLs"
    );

    // Phase 2: Clear transient fault and resume — completes cleanly and removes resume file.
    *fail_part_3.lock().expect("lock") = false;
    let receipt = upload_to_tc(
        &env,
        "super-secret-tc-bearer",
        None,
        &cfg,
        transport.clone(),
    )
    .await
    .expect("resumed upload succeeds");
    assert_eq!(receipt.tier, Some(UploadTier::Tier2bMultipart));
    assert!(receipt.resumed_parts >= 2, "must have resumed >= 2 parts");
    assert!(
        !state_file.exists(),
        "resume state must be deleted after complete"
    );

    // Phase 3: Verify AbortOnFailure calls /abort and removes resume state.
    let abort_seen = Arc::new(Mutex::new(false));
    let abort_seen_c = Arc::clone(&abort_seen);
    let abort_transport = MockTransport::new(move |req| {
        if req.url == "https://tc.example.test/v1/submissions/uploads" {
            return Ok(json_resp(
                201,
                &json!({
                    "upload_id": "up-2b-abort",
                    "submission_id": "sub-2b-abort",
                    "mode": "multipart",
                    "part_size": part_size,
                    "total_parts": total_parts,
                    "upload_expires_at": 9999999999999u64,
                    "parts": [{
                        "part_number": 1,
                        "url": "https://r2.example.test/abort-part/1",
                        "method": "PUT",
                        "required_headers": {
                            "Content-Length": part_size.to_string(),
                            "x-amz-content-sha256": "0".repeat(64)
                        }
                    }]
                }),
            ));
        }
        if req.url.contains("/abort-part/") {
            return Ok(HttpResponse {
                status: 400,
                headers: BTreeMap::new(),
                body: b"BadDigest".to_vec(),
            });
        }
        if req.url == "https://tc.example.test/v1/submissions/uploads/up-2b-abort/abort" {
            *abort_seen_c.lock().expect("lock") = true;
            return Ok(json_resp(200, &json!({ "status": "aborted" })));
        }
        panic!("unexpected URL: {}", req.url);
    });

    cfg.failure_policy = UploadFailurePolicy::AbortOnFailure;
    let _ = upload_to_tc(&env, "tc-tok", None, &cfg, abort_transport)
        .await
        .expect_err("abort test fails");
    assert!(
        *abort_seen.lock().expect("lock"),
        "must call /abort on failure"
    );
    assert!(!state_file.exists(), "abort must delete resume state");
}

#[tokio::test]
async fn hf_buckets_and_datasets_sniff_preflight_private_default_and_zero_tc_leakage() {
    if !probe_gitleaks().available {
        return;
    }
    let dir = tempdir().expect("tempdir");
    let env = build_synthetic_envelope(dir.path(), 3);

    // 1. Offline 64 KiB / 8-line sniff preflight edge cases:
    let oversized_line = format!(
        "{{\"type\":\"session_meta\",\"payload\":{{\"pad\":\"{}\"}}}}\n",
        "x".repeat(HF_SNIFF_MAX_BYTES + 128)
    );
    let err = preflight_hf_jsonl(oversized_line.as_bytes(), "codex")
        .expect_err("must reject >64 KiB leading sniff window");
    assert!(
        err.to_string()
            .contains("hf_preflight_sniff_window_exceeded")
    );

    let sentinel_first = "{\"__tc_omitted__\":true,\"category\":\"manual_removal\",\"count\":1}\n{\"type\":\"session_meta\",\"payload\":{}}\n";
    let err = preflight_hf_jsonl(sentinel_first.as_bytes(), "codex")
        .expect_err("must reject sentinel at line 1");
    assert!(err.to_string().contains("hf_preflight_sentinel_at_line_1"));

    // 2. Non-native harness emits disclosed STS-Format or Pi fallback derivative:
    let mut non_native_env = env.clone();
    non_native_env.primary_harness = "cursor".to_owned();
    non_native_env.members = vec![VerifiedMember {
        member_id: "m001".to_owned(),
        path: "data/m001-primary.jsonl".to_owned(),
        role: "primary_session".to_owned(),
        harness: "cursor".to_owned(),
        source_format: "cursor-jsonl".to_owned(),
        media_type: "application/x-ndjson".to_owned(),
        sha256: "0".repeat(64),
        uncompressed_bytes: 32,
        record_count: 1,
        lossless_except_privacy: true,
        disclosed_losses: Vec::new(),
        bytes: b"{\"role\":\"user\",\"content\":\"hi\"}\n".to_vec(),
    }];
    let bucket_target: HfTarget = "hf://buckets/alice/traces/demo".parse().expect("target");
    let mut sts_cfg = HfUploadConfig::new(bucket_target.clone());
    sts_cfg.derivative_format = HfDerivativeFormat::Auto;
    let (sts_plan, _) = plan_hf_upload(&non_native_env, &sts_cfg).expect("sts plan");
    assert_eq!(sts_plan.files[0].strategy, "derivative_sts");
    assert!(!sts_plan.files[0].lossless_except_privacy);
    assert!(!sts_plan.files[0].disclosed_losses.is_empty());

    let mut pi_cfg = HfUploadConfig::new(bucket_target.clone());
    pi_cfg.derivative_format = HfDerivativeFormat::Pi;
    let (pi_plan, _) = plan_hf_upload(&non_native_env, &pi_cfg).expect("pi plan");
    assert_eq!(pi_plan.files[0].strategy, "derivative_pi");

    // 3. HF Storage Bucket upload: defaults private=true, returns /tree/ URL (never /blob/).
    let bucket_transport = MockTransport::new(|req| {
        if req.method == HttpMethod::Get && req.url.ends_with("/api/buckets/alice/traces") {
            return Ok(json_resp(404, &json!({ "error": "not found" })));
        }
        if req.method == HttpMethod::Post && req.url.ends_with("/api/buckets") {
            let body: Value =
                serde_json::from_slice(&req.body.materialize_bytes().expect("body")).expect("json");
            assert_eq!(body["private"], json!(true), "must default to private=true");
            return Ok(json_resp(201, &json!({ "ok": true })));
        }
        if req.method == HttpMethod::Put && req.url.contains("/api/buckets/alice/traces/files/") {
            let raw =
                String::from_utf8_lossy(&req.body.materialize_bytes().expect("body")).into_owned();
            assert!(!raw.contains("tc-client-pipeline-manifest"));
            return Ok(json_resp(200, &json!({ "ok": true })));
        }
        panic!(
            "unexpected bucket request: {} {}",
            req.method.as_str(),
            req.url
        );
    });

    let mut bucket_cfg = HfUploadConfig::new(bucket_target);
    bucket_cfg.hub_origin = "https://hf.example.test".to_owned();
    bucket_cfg.allow_hf_upload = true;
    let bucket_receipt = upload_to_hf(&env, &bucket_cfg, "hf-tok", bucket_transport)
        .await
        .expect("bucket upload succeeds");
    assert_eq!(bucket_receipt.surface, HfSurface::Bucket);
    assert_eq!(bucket_receipt.visibility, HfVisibility::Private);
    assert!(
        bucket_receipt.uploaded_files[0]
            .viewer_url
            .contains("/buckets/alice/traces/tree/"),
        "bucket viewer URL must use /tree/, not /blob/"
    );
    assert!(
        !bucket_receipt.uploaded_files[0]
            .viewer_url
            .contains("/blob/")
    );

    // 4. Public HF dataset without --allow-public-hf is refused with SafetyBlock.
    let dataset_target: HfTarget = "hf://datasets/alice/agent-traces".parse().expect("ds");
    let public_transport = MockTransport::new(|req| {
        assert_eq!(req.method, HttpMethod::Get);
        Ok(json_resp(200, &json!({ "private": false })))
    });
    let mut ds_cfg = HfUploadConfig::new(dataset_target.clone());
    ds_cfg.hub_origin = "https://hf.example.test".to_owned();
    ds_cfg.allow_hf_upload = true;
    let err = upload_to_hf(&env, &ds_cfg, "hf-tok", public_transport)
        .await
        .expect_err("public dataset without --allow-public-hf must be blocked");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);
    assert!(err.to_string().contains("hf_public_consent_required"));

    // 5. HF Dataset upload uses preupload + single atomic commit (with create_pr=1) and /blob/ URL.
    let ds_transport = MockTransport::new(|req| {
        if req.method == HttpMethod::Get {
            return Ok(json_resp(200, &json!({ "private": true })));
        }
        if req
            .url
            .ends_with("/api/datasets/alice/agent-traces/preupload/main")
        {
            return Ok(json_resp(200, &json!({ "files": [] })));
        }
        if req
            .url
            .ends_with("/api/datasets/alice/agent-traces/commit/main?create_pr=1")
        {
            return Ok(json_resp(
                200,
                &json!({
                    "commitOid": "deadbeef1234",
                    "pullRequestUrl": "https://hf.example.test/datasets/alice/agent-traces/discussions/1"
                }),
            ));
        }
        panic!("unexpected dataset request: {}", req.url);
    });
    ds_cfg.create_pr = true;
    let ds_receipt = upload_to_hf(&env, &ds_cfg, "hf-tok", ds_transport.clone())
        .await
        .expect("dataset upload succeeds");
    assert_eq!(ds_receipt.commit_oid.as_deref(), Some("deadbeef1234"));
    assert!(
        ds_receipt.uploaded_files[0]
            .viewer_url
            .contains("/datasets/alice/agent-traces/blob/main/")
    );
    assert_eq!(ds_transport.recorded().len(), 3);
}

#[tokio::test]
async fn submit_dry_run_hf_only_isolation_and_partial_success_exit_code_2() {
    if !probe_gitleaks().available {
        return;
    }
    let dir = tempdir().expect("tempdir");
    let env = build_synthetic_envelope(dir.path(), 3);
    let ws = dir.path().join("ws");

    // 1. --dry-run validates envelope + mandatory Gitleaks without tokens or network calls.
    let ds_target: HfTarget = "hf://datasets/alice/agent-traces".parse().expect("target");
    let mut hf_cfg = HfUploadConfig::new(ds_target);
    hf_cfg.hub_origin = "https://hf.example.test".to_owned();

    let dry_req = SubmitRequest {
        archive_path: env.archive_path.clone(),
        workspace_dir: ws.clone(),
        mode: SubmitMode::DryRun,
        credential_profile: CredentialProfile::Core,
        tc: Some(TcSubmitTarget {
            config: TcUploadConfig::new("https://tc.example.test", &ws),
            allow_tc_upload: false,
            bearer_token: None,
            client_pipeline_manifest: None,
        }),
        hf: Some(HfSubmitTarget {
            config: hf_cfg.clone(),
            hf_token: None,
        }),
    };
    let (code, report) = execute_submit(&dry_req, None, None)
        .await
        .expect("dry-run succeeds");
    assert_eq!(code, ExitCode::Success);
    match report {
        SubmitReport::DryRun(d) => {
            assert!(d.dry_run);
            assert_eq!(d.gitleaks_findings, 0);
            assert_eq!(d.trufflehog_status, TrufflehogScanStatus::Skipped);
            assert!(d.tc_plan.is_some());
            assert!(d.hf_plan.is_some());
        }
        SubmitReport::Live(_) => panic!("expected dry-run report"),
    }

    // 2. HF-only isolation: zero TC calls and zero TC receipt leakage.
    let tc_spy = MockTransport::new(|req| {
        panic!("HF-only submit must make ZERO TC requests, got {}", req.url);
    });
    let hf_ok = MockTransport::new(|req| {
        if req.method == HttpMethod::Get {
            Ok(json_resp(200, &json!({ "private": true })))
        } else if req.url.contains("/preupload/") {
            Ok(json_resp(200, &json!({ "files": [] })))
        } else {
            Ok(json_resp(200, &json!({ "commitOid": "abc123" })))
        }
    });
    hf_cfg.allow_hf_upload = true;
    let hf_only_req = SubmitRequest {
        archive_path: env.archive_path.clone(),
        workspace_dir: dir.path().join("ws-hf-only"),
        mode: SubmitMode::Live,
        credential_profile: CredentialProfile::Core,
        tc: None,
        hf: Some(HfSubmitTarget {
            config: hf_cfg.clone(),
            hf_token: Some("hf-only-token".to_owned()),
        }),
    };
    let (code, _) = execute_submit(&hf_only_req, Some(tc_spy.clone()), Some(hf_ok.clone()))
        .await
        .expect("hf-only succeeds");
    assert_eq!(code, ExitCode::Success);
    assert!(tc_spy.recorded().is_empty());

    // 3. Multi-target partial success: HF succeeds, TC fails -> exit code 2, and retry skips HF.
    let tc_fail = MockTransport::new(|_| {
        Err(CollectorError::Network {
            code: "simulated_timeout",
            message: "simulated TC timeout".to_owned(),
            hint: "retry".to_owned(),
        })
    });
    let both_ws = dir.path().join("ws-both");
    let both_req = SubmitRequest {
        archive_path: env.archive_path.clone(),
        workspace_dir: both_ws.clone(),
        mode: SubmitMode::Live,
        credential_profile: CredentialProfile::Core,
        tc: Some(TcSubmitTarget {
            config: TcUploadConfig::new("https://tc.example.test", &both_ws),
            allow_tc_upload: true,
            bearer_token: Some("tc-tok".to_owned()),
            client_pipeline_manifest: Some(json!({"format": "tc-client-pipeline-manifest/1"})),
        }),
        hf: Some(HfSubmitTarget {
            config: hf_cfg,
            hf_token: Some("hf-tok".to_owned()),
        }),
    };
    let (code, report) = execute_submit(&both_req, Some(tc_fail), Some(hf_ok.clone()))
        .await
        .expect("partial success returns report");
    assert_eq!(code, ExitCode::PartialSuccess);
    assert_eq!(code.as_u8(), 6);
    match report {
        SubmitReport::Live(live) => {
            assert!(live.partial_success);
            assert_eq!(live.outcomes[0].target, "tc");
            assert_eq!(live.outcomes[0].state, DeliveryState::Failed);
            assert_eq!(live.outcomes[1].target, "hf");
            assert_eq!(live.outcomes[1].state, DeliveryState::Uploaded);
        }
        SubmitReport::DryRun(_) => panic!("expected live report"),
    }

    // Retry with TC succeeding: HF must NOT be called again (skipped_already_uploaded = true).
    let hf_call_count_before = hf_ok.recorded().len();
    let env_sha = env.envelope_canonical_sha256.clone();
    let tc_ok = MockTransport::new(move |_| {
        Ok(json_resp(
            202,
            &json!({
                "submission_id": "sub-retry-ok",
                "status": "received",
                "revision": 1,
                "envelope_canonical_sha256": env_sha,
            }),
        ))
    });
    let (code2, report2) = execute_submit(&both_req, Some(tc_ok), Some(hf_ok.clone()))
        .await
        .expect("retry succeeds");
    assert_eq!(code2, ExitCode::Success);
    assert_eq!(
        hf_ok.recorded().len(),
        hf_call_count_before,
        "retry must NEVER re-upload already-delivered HF target"
    );
    if let SubmitReport::Live(live) = report2 {
        assert!(live.outcomes[1].skipped_already_uploaded);
    }
}

#[test]
fn private_token_file_rejects_world_readable_permissions_and_cli_dry_run_works() {
    if !probe_gitleaks().available {
        return;
    }
    let dir = tempdir().expect("tempdir");
    let bad_tok = dir.path().join("open.token");
    fs::write(&bad_tok, "secret\n").expect("write");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&bad_tok, fs::Permissions::from_mode(0o644)).expect("chmod");
        let err =
            read_private_token_file(&bad_tok, "HF").expect_err("must reject non-0600 token file");
        assert_eq!(err.exit_code(), ExitCode::SafetyBlock);
    }

    // Verify CLI binary `submit --target tc` without `--experimental-tc-server` fails cleanly with coming-soon message.
    let env = build_synthetic_envelope(dir.path(), 2);
    let bin = env!("CARGO_BIN_EXE_trace-collector");
    let gated = std::process::Command::new(bin)
        .args([
            "submit",
            "--envelope",
            env.archive_path.to_str().expect("path"),
            "--target",
            "tc",
            "--dry-run",
        ])
        .env_remove("TC_ENABLE_HOSTED_TARGET")
        .output()
        .expect("run gated submit");
    assert_eq!(gated.status.code(), Some(1));
    let gated_stderr = String::from_utf8_lossy(&gated.stderr);
    assert!(
        gated_stderr.contains("not live yet"),
        "expected coming-soon message, got: {gated_stderr}"
    );
    assert!(
        gated_stderr.contains("--experimental-tc-server"),
        "expected opt-in flag hint, got: {gated_stderr}"
    );

    // Verify CLI binary `submit --dry-run --json` end-to-end without credentials when opting into experimental TC server.
    let out = std::process::Command::new(bin)
        .args([
            "submit",
            "--envelope",
            env.archive_path.to_str().expect("path"),
            "--target",
            "both",
            "--experimental-tc-server",
            "--hf-target",
            "hf://buckets/alice/traces",
            "--dry-run",
            "--json",
        ])
        .output()
        .expect("run submit --dry-run");
    assert!(
        out.status.success(),
        "submit --dry-run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&out.stdout).expect("parse dry-run json");
    assert_eq!(parsed["dry_run"], json!(true));
    assert_eq!(parsed["gitleaks_findings"], json!(0));
    assert_eq!(parsed["tc_plan"]["tier"], json!("tier1_direct"));
    assert_eq!(parsed["hf_plan"]["surface"], json!("bucket"));
    assert_eq!(parsed["hf_plan"]["requested_visibility"], json!("private"));
}

#[test]
fn hf_visibility_check_fails_closed_on_malformed_or_missing_private_field() {
    if !probe_gitleaks().available {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let env = build_synthetic_envelope(dir.path(), 1);
    let verified = inspect_envelope_archive(&env.archive_path, CredentialProfile::Core, &[])
        .expect("inspect envelope");

    // Mock HF API returning HTTP 200 with malformed JSON (previously failed open as private=true!).
    let transport: Arc<dyn HttpTransport> = MockTransport::new(|req| {
        if req.method == HttpMethod::Get && req.url.contains("/api/buckets/") {
            return Ok(HttpResponse {
                status: 200,
                headers: BTreeMap::new(),
                body: b"not valid json".to_vec(),
            });
        }
        Ok(HttpResponse {
            status: 500,
            headers: BTreeMap::new(),
            body: Vec::new(),
        })
    });

    let mut cfg = HfUploadConfig::new(
        "hf://buckets/alice/traces"
            .parse::<HfTarget>()
            .expect("parse target"),
    );
    cfg.allow_hf_upload = true;
    cfg.allow_public_hf = false;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");
    let err = rt
        .block_on(upload_to_hf(&verified, &cfg, "hf_test_token", transport))
        .expect_err("malformed HF visibility JSON must fail closed");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);
}
