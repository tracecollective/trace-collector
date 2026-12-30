//! Trace Collective two-tier presigned R2 upload client (`TC-SPEC-002 §2`).
//!
//! Supports:
//! - **Tier 1 (`<= 8 MiB` compressed):** Direct streaming `POST /v1/submissions/envelope`
//!   (`multipart/related` metadata + `application/zstd` payload).
//! - **Tier 2a (`> 8 MiB .. <= tier2a_max_bytes`):** `POST /v1/submissions/uploads` → presigned
//!   single-part `PUT` (`Content-Length` + `x-amz-checksum-sha256`) → `complete`.
//! - **Tier 2b (`> tier2a_max_bytes`, when advertised by `/v1/capabilities`):** `16 MiB` multipart
//!   `UploadPart` signing `Content-Length` + `x-amz-content-sha256` (strictly omitting
//!   `x-amz-checksum-sha256` to avoid Cloudflare R2's `501 NotImplemented`), bounded concurrency
//!   (`<= 3` parts), local `0600` resume state (ETags only; never bearer tokens or presigned URLs),
//!   and `abort` on unrecoverable failure.

use crate::envelope::{VerifiedEnvelope, sha256_hex};
use crate::error::CollectorError;
use crate::http_transport::{
    HttpBody, HttpMethod, HttpRequest, HttpResponse, HttpTransport, write_atomic_private_json,
};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex, Semaphore};
use tokio::task::JoinSet;

/// Tier 1 direct-stream threshold (`8 MiB`) per `TC-SPEC-002 §2.1`.
pub const TIER1_MAX_BYTES: u64 = 8 * 1024 * 1024;
/// Tier 2a single-part presigned PUT threshold (`100 MiB`) per `TC-SPEC-002 §2.1`.
pub const TIER2A_MAX_BYTES: u64 = 100 * 1024 * 1024;
/// Default safe compressed archive cap (`64 MiB`) when `/v1/capabilities` is not fetched
/// or does not advertise a higher limit.
pub const MAX_COMPRESSED_BYTES: u64 = 64 * 1024 * 1024;
/// Default safe uncompressed cap (`256 MiB`) when `/v1/capabilities` is not fetched
/// or does not advertise a higher limit.
pub const MAX_UNCOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;
/// Default Tier 2b multipart part size (`16 MiB`) per `TC-SPEC-002 §2.1`.
pub const MULTIPART_PART_SIZE: u64 = 16 * 1024 * 1024;
/// Maximum concurrent R2 `UploadPart` requests in flight (`TC-SPEC-002 §2.3 B.3`).
pub const MAX_CONCURRENT_PARTS: usize = 3;
/// Maximum metadata JSON part size for Tier 1 `multipart/related` (`32 KiB`).
pub const MAX_TIER1_METADATA_BYTES: usize = 32 * 1024;
/// Default Trace Collective API origin.
pub const DEFAULT_TC_SERVER_ORIGIN: &str = "https://api.tracecollective.org";
/// Default consent policy version.
pub const DEFAULT_POLICY_VERSION: &str = "2026-11-14.v2";

/// Selected upload tier per `TC-SPEC-002 §2.1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UploadTier {
    Tier1Direct,
    Tier2aSinglePart,
    Tier2bMultipart,
}

impl UploadTier {
    /// Human-readable tier name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier1Direct => "tier1_direct",
            Self::Tier2aSinglePart => "tier2a_single_part",
            Self::Tier2bMultipart => "tier2b_multipart",
        }
    }
}

/// Behavior when a Tier 2b multipart upload encounters a part failure.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UploadFailurePolicy {
    /// Keep local `0600` resume state so a subsequent invocation resumes missing parts.
    #[default]
    KeepResumeState,
    /// Immediately call `/abort` on the server and remove local resume state.
    AbortOnFailure,
}

/// Donor consent payload transmitted to Trace Collective intake (`TC-SPEC-002 §2.3`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TcConsent {
    pub policy_version: String,
    pub processing_allowed: bool,
}

impl Default for TcConsent {
    fn default() -> Self {
        Self {
            policy_version: DEFAULT_POLICY_VERSION.to_owned(),
            processing_allowed: true,
        }
    }
}

/// Advertised upload size limits parsed from `GET /v1/capabilities`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TcCapabilitiesLimits {
    #[serde(default)]
    pub max_compressed_bytes: Option<u64>,
    #[serde(default)]
    pub max_uncompressed_bytes: Option<u64>,
    #[serde(default)]
    pub tier1_max_bytes: Option<u64>,
    #[serde(default)]
    pub tier2a_max_bytes: Option<u64>,
    #[serde(default)]
    pub multipart_part_size: Option<u64>,
}

/// Parse advertised `envelope-v1` size limits from a `/v1/capabilities` JSON response body.
///
/// Prioritizes the `envelope_v1` object (falling back to `limits` / `upload_limits`),
/// and NEVER treats legacy top-level `max_upload_bytes` (legacy JSON intake cap) as an
/// `envelope-v1` compressed archive cap.
#[must_use]
pub fn parse_tc_capabilities(body: &[u8]) -> Option<TcCapabilitiesLimits> {
    let val: serde_json::Value = serde_json::from_slice(body).ok()?;
    let scope = val
        .get("envelope_v1")
        .or_else(|| val.get("limits"))
        .or_else(|| val.get("upload_limits"))
        .unwrap_or(&val);
    let pick_u64 = |keys: &[&str]| -> Option<u64> {
        keys.iter()
            .find_map(|k| scope.get(*k).and_then(serde_json::Value::as_u64))
            .filter(|&v| v > 0)
    };
    let limits = TcCapabilitiesLimits {
        max_compressed_bytes: pick_u64(&["max_compressed_bytes", "max_archive_bytes"]),
        max_uncompressed_bytes: pick_u64(&["max_uncompressed_bytes", "max_expanded_bytes"]),
        tier1_max_bytes: pick_u64(&["tier1_max_bytes", "direct_upload_max_bytes"]),
        tier2a_max_bytes: pick_u64(&["tier2a_max_bytes", "single_part_max_bytes"]),
        multipart_part_size: pick_u64(&["part_size_bytes", "multipart_part_size"]),
    };
    if limits == TcCapabilitiesLimits::default() {
        None
    } else {
        Some(limits)
    }
}

/// Configuration thresholds and retry settings for [`upload_to_tc`].
#[derive(Debug, Clone)]
pub struct TcUploadConfig {
    pub server_origin: String,
    pub tier1_max_bytes: u64,
    pub tier2a_max_bytes: u64,
    pub max_compressed_bytes: u64,
    pub max_uncompressed_bytes: u64,
    pub multipart_part_size: u64,
    pub max_concurrent_parts: usize,
    pub max_retries: u32,
    pub retry_base_delay: Duration,
    pub failure_policy: UploadFailurePolicy,
    pub workspace_dir: PathBuf,
    pub consent: TcConsent,
    /// When `true`, `upload_to_tc` queries `GET /v1/capabilities` before planning
    /// so client size caps and multipart thresholds match server-advertised limits.
    pub fetch_capabilities: bool,
}

impl TcUploadConfig {
    /// Construct a default configuration targeting `server_origin` and storing resume state
    /// inside `workspace_dir`.
    #[must_use]
    pub fn new(server_origin: impl Into<String>, workspace_dir: impl Into<PathBuf>) -> Self {
        Self {
            server_origin: server_origin.into().trim_end_matches('/').to_owned(),
            tier1_max_bytes: TIER1_MAX_BYTES,
            tier2a_max_bytes: TIER2A_MAX_BYTES,
            max_compressed_bytes: MAX_COMPRESSED_BYTES,
            max_uncompressed_bytes: MAX_UNCOMPRESSED_BYTES,
            multipart_part_size: MULTIPART_PART_SIZE,
            max_concurrent_parts: MAX_CONCURRENT_PARTS,
            max_retries: 3,
            retry_base_delay: Duration::from_secs(1),
            failure_policy: UploadFailurePolicy::KeepResumeState,
            workspace_dir: workspace_dir.into(),
            consent: TcConsent::default(),
            fetch_capabilities: false,
        }
    }

    /// Apply server-advertised limits from `/v1/capabilities` to this configuration.
    pub fn apply_server_capabilities(&mut self, caps: &TcCapabilitiesLimits) {
        if let Some(v) = caps.max_compressed_bytes
            && v > 0
        {
            self.max_compressed_bytes = v;
        }
        if let Some(v) = caps.max_uncompressed_bytes
            && v > 0
        {
            self.max_uncompressed_bytes = v;
        }
        if let Some(v) = caps.tier1_max_bytes
            && v > 0
        {
            self.tier1_max_bytes = v;
        }
        if let Some(v) = caps.tier2a_max_bytes
            && v > 0
        {
            self.tier2a_max_bytes = v;
        }
        if let Some(v) = caps.multipart_part_size
            && v > 0
        {
            self.multipart_part_size = v;
        }
    }
}

/// Outgoing upload plan emitted by `submit --dry-run` (computed with zero credentials or network).
#[derive(Debug, Clone, Serialize)]
pub struct TcUploadPlan {
    pub tier: UploadTier,
    pub server_origin: String,
    pub endpoint: String,
    pub idempotency_key: String,
    pub envelope_id: String,
    pub envelope_canonical_sha256: String,
    pub compressed_sha256: String,
    pub compressed_bytes: u64,
    pub uncompressed_bytes: u64,
    pub part_size: Option<u64>,
    pub total_parts: usize,
    pub resume_state_path: Option<PathBuf>,
}

/// Receipt returned after a successful Trace Collective intake (`202 Accepted` / `200 OK`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TcSubmissionReceipt {
    pub submission_id: String,
    pub status: String,
    pub revision: u32,
    pub envelope_canonical_sha256: String,
    pub expires_at: Option<u64>,
    #[serde(default)]
    pub tier: Option<UploadTier>,
    #[serde(default)]
    pub upload_id: Option<String>,
    #[serde(default)]
    pub resumed_parts: usize,
}

/// Local `0600` resume state stored at `<workspace>/uploads/<envelope_canonical_sha256>.upload.json`.
///
/// Security invariant (`TC-SPEC-002 §2.5`): NEVER persists bearer tokens or presigned URLs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UploadResumeState {
    pub version: u32,
    pub server_origin: String,
    pub envelope_canonical_sha256: String,
    pub compressed_sha256: String,
    pub upload_id: String,
    pub submission_id: String,
    pub mode: String,
    pub part_size: u64,
    pub total_parts: usize,
    pub upload_expires_at: u64,
    pub completed_parts: Vec<CompletedPartRecord>,
}

/// Single completed part persisted in [`UploadResumeState`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletedPartRecord {
    pub part_number: usize,
    pub etag: String,
    pub sha256: String,
}

#[derive(Debug, Serialize)]
struct Tier1MetadataPayload<'a> {
    format: &'static str,
    envelope_canonical_sha256: &'a str,
    compressed_sha256: &'a str,
    compressed_bytes: u64,
    uncompressed_bytes: u64,
    consent: &'a TcConsent,
    #[serde(skip_serializing_if = "Option::is_none")]
    client_pipeline_manifest: Option<&'a serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct InitUploadRequest<'a> {
    format: &'static str,
    envelope_canonical_sha256: &'a str,
    compressed_sha256: &'a str,
    compressed_bytes: u64,
    uncompressed_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    part_sha256s: Option<&'a [String]>,
    consent: &'a TcConsent,
    #[serde(skip_serializing_if = "Option::is_none")]
    client_pipeline_manifest: Option<&'a serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
struct InitUploadResponse {
    upload_id: String,
    submission_id: String,
    mode: String,
    part_size: u64,
    total_parts: usize,
    upload_expires_at: u64,
    parts: Vec<PresignedPart>,
}

#[derive(Debug, Clone, Deserialize)]
struct RefreshPartsResponse {
    parts: Vec<PresignedPart>,
}

#[derive(Debug, Clone, Deserialize)]
struct PresignedPart {
    part_number: usize,
    url: String,
    method: String,
    required_headers: BTreeMap<String, String>,
}

#[derive(Debug, Serialize)]
struct RefreshPartsRequest {
    part_numbers: Vec<usize>,
}

#[derive(Debug, Serialize)]
struct CompleteUploadRequest {
    parts: Vec<CompletePartEntry>,
}

#[derive(Debug, Serialize)]
struct CompletePartEntry {
    part_number: usize,
    etag: String,
}

#[derive(Debug, Deserialize)]
struct RawIntakeResponse {
    submission_id: String,
    status: String,
    revision: u32,
    envelope_canonical_sha256: String,
    expires_at: Option<u64>,
}

/// Compute the deterministic `Idempotency-Key` bound to `envelope_canonical_sha256`
/// per `TC-SPEC-002 §2.2`: `sha256("tc-intake-v2:" + envelope_canonical_sha256 + ":tc")`.
#[must_use]
pub fn compute_idempotency_key(envelope_canonical_sha256: &str) -> String {
    let preimage = format!("tc-intake-v2:{envelope_canonical_sha256}:tc");
    sha256_hex(preimage.as_bytes())
}

/// Compute the local resume-state path for an envelope inside `workspace_dir`.
#[must_use]
pub fn resume_state_path(workspace_dir: &Path, envelope_canonical_sha256: &str) -> PathBuf {
    workspace_dir
        .join("uploads")
        .join(format!("{envelope_canonical_sha256}.upload.json"))
}

/// Select the upload tier and validate size caps (`TC-SPEC-002 §2.1 & §2.3`), returning a
/// dry-run plan without reading credentials or touching the network.
///
/// # Errors
/// Returns [`CollectorError::InvalidInput`] if compressed/uncompressed bytes exceed hard caps.
pub fn plan_tc_upload(
    envelope: &VerifiedEnvelope,
    config: &TcUploadConfig,
) -> Result<TcUploadPlan, CollectorError> {
    if envelope.compressed_bytes > config.max_compressed_bytes {
        return Err(CollectorError::InvalidInput {
            message: format!(
                "compressed archive ({} bytes) exceeds Trace Collective limit ({} bytes)",
                envelope.compressed_bytes, config.max_compressed_bytes
            ),
            hint: "split or trim the session before preparing an envelope".to_owned(),
        });
    }
    if envelope.uncompressed_bytes > config.max_uncompressed_bytes {
        return Err(CollectorError::InvalidInput {
            message: format!(
                "uncompressed envelope ({} bytes) exceeds Trace Collective limit ({} bytes)",
                envelope.uncompressed_bytes, config.max_uncompressed_bytes
            ),
            hint: "split or trim the session before preparing an envelope".to_owned(),
        });
    }

    let idempotency_key = compute_idempotency_key(&envelope.envelope_canonical_sha256);
    let origin = config.server_origin.trim_end_matches('/');

    let (tier, endpoint, part_size, total_parts, resume_path) =
        if envelope.compressed_bytes <= config.tier1_max_bytes {
            (
                UploadTier::Tier1Direct,
                format!("{origin}/v1/submissions/envelope"),
                None,
                1,
                None,
            )
        } else if envelope.compressed_bytes <= config.tier2a_max_bytes {
            (
                UploadTier::Tier2aSinglePart,
                format!("{origin}/v1/submissions/uploads"),
                Some(envelope.compressed_bytes),
                1,
                None,
            )
        } else {
            let psize = config.multipart_part_size.max(1);
            let total = envelope.compressed_bytes.div_ceil(psize) as usize;
            (
                UploadTier::Tier2bMultipart,
                format!("{origin}/v1/submissions/uploads"),
                Some(psize),
                total,
                Some(resume_state_path(
                    &config.workspace_dir,
                    &envelope.envelope_canonical_sha256,
                )),
            )
        };

    Ok(TcUploadPlan {
        tier,
        server_origin: origin.to_owned(),
        endpoint,
        idempotency_key,
        envelope_id: envelope.envelope_id.clone(),
        envelope_canonical_sha256: envelope.envelope_canonical_sha256.clone(),
        compressed_sha256: envelope.compressed_sha256.clone(),
        compressed_bytes: envelope.compressed_bytes,
        uncompressed_bytes: envelope.uncompressed_bytes,
        part_size,
        total_parts,
        resume_state_path: resume_path,
    })
}

/// Upload a verified `envelope-v1` archive to Trace Collective using the two-tier
/// streaming R2 protocol (`TC-SPEC-002 §2`).
///
/// # Errors
/// - [`CollectorError::InvalidInput`] on size-cap violations or invalid server responses.
/// - [`CollectorError::SafetyBlock`] if a server attempts to force unsafe R2 headers
///   (e.g. `x-amz-checksum-sha256` on Tier 2b `UploadPart`) or consent is false.
/// - [`CollectorError::Network`] on HTTP/R2 transport or server errors.
/// - [`CollectorError::Io`] on archive read or resume-state persistence errors.
pub async fn upload_to_tc(
    envelope: &VerifiedEnvelope,
    bearer_token: &str,
    client_pipeline_manifest: Option<&serde_json::Value>,
    config: &TcUploadConfig,
    transport: Arc<dyn HttpTransport>,
) -> Result<TcSubmissionReceipt, CollectorError> {
    if !config.consent.processing_allowed {
        return Err(CollectorError::SafetyBlock {
            code: "tc_consent_required",
            message: "Trace Collective upload requires consent.processing_allowed = true"
                .to_owned(),
            hint: "pass --allow-tc-upload to confirm upload consent".to_owned(),
        });
    }
    let mut effective_config = config.clone();
    if effective_config.fetch_capabilities {
        let caps_url = format!(
            "{}/v1/capabilities",
            effective_config.server_origin.trim_end_matches('/')
        );
        if let Ok(resp) = transport
            .send(HttpRequest {
                method: HttpMethod::Get,
                url: caps_url,
                headers: BTreeMap::new(),
                body: HttpBody::Empty,
            })
            .await
            && (200..300).contains(&resp.status)
            && let Some(caps) = parse_tc_capabilities(&resp.body)
        {
            effective_config.apply_server_capabilities(&caps);
        }
    }
    let plan = plan_tc_upload(envelope, &effective_config)?;
    match plan.tier {
        UploadTier::Tier1Direct => {
            upload_tier1_direct(
                envelope,
                &plan,
                bearer_token,
                client_pipeline_manifest,
                &effective_config,
                transport,
            )
            .await
        }
        UploadTier::Tier2aSinglePart => {
            upload_tier2a_single_part(
                envelope,
                &plan,
                bearer_token,
                client_pipeline_manifest,
                &effective_config,
                transport,
            )
            .await
        }
        UploadTier::Tier2bMultipart => {
            upload_tier2b_multipart(
                envelope,
                &plan,
                bearer_token,
                client_pipeline_manifest,
                &effective_config,
                transport,
            )
            .await
        }
    }
}

async fn upload_tier1_direct(
    envelope: &VerifiedEnvelope,
    plan: &TcUploadPlan,
    bearer_token: &str,
    client_pipeline_manifest: Option<&serde_json::Value>,
    config: &TcUploadConfig,
    transport: Arc<dyn HttpTransport>,
) -> Result<TcSubmissionReceipt, CollectorError> {
    let meta = Tier1MetadataPayload {
        format: "trace-collective/envelope-v1",
        envelope_canonical_sha256: &envelope.envelope_canonical_sha256,
        compressed_sha256: &envelope.compressed_sha256,
        compressed_bytes: envelope.compressed_bytes,
        uncompressed_bytes: envelope.uncompressed_bytes,
        consent: &config.consent,
        client_pipeline_manifest,
    };
    let meta_json = serde_json::to_vec(&meta)?;
    if meta_json.len() > MAX_TIER1_METADATA_BYTES {
        return Err(CollectorError::InvalidInput {
            message: format!(
                "Tier 1 metadata part ({} bytes) exceeds 32 KiB limit",
                meta_json.len()
            ),
            hint: "reduce client_pipeline_manifest size".to_owned(),
        });
    }

    let boundary = format!("tc-env-{}", &envelope.envelope_canonical_sha256[..24]);
    let mut prefix = Vec::with_capacity(meta_json.len() + 256);
    prefix.extend_from_slice(
        format!("--{boundary}\r\nContent-Type: application/json\r\n\r\n").as_bytes(),
    );
    prefix.extend_from_slice(&meta_json);
    prefix.extend_from_slice(
        format!("\r\n--{boundary}\r\nContent-Type: application/zstd\r\n\r\n").as_bytes(),
    );
    let suffix = format!("\r\n--{boundary}--\r\n").into_bytes();
    let total_len = prefix.len() as u64 + envelope.compressed_bytes + suffix.len() as u64;

    let mut headers = BTreeMap::new();
    headers.insert("Authorization".to_owned(), format!("Bearer {bearer_token}"));
    headers.insert("Idempotency-Key".to_owned(), plan.idempotency_key.clone());
    headers.insert(
        "Content-Type".to_owned(),
        format!("multipart/related; boundary=\"{boundary}\"; type=\"application/json\""),
    );
    headers.insert("Content-Length".to_owned(), total_len.to_string());

    let req = HttpRequest {
        method: HttpMethod::Post,
        url: plan.endpoint.clone(),
        headers,
        body: HttpBody::MultipartFile {
            prefix: Bytes::from(prefix),
            file_path: envelope.archive_path.clone(),
            file_len: envelope.compressed_bytes,
            suffix: Bytes::from(suffix),
        },
    };

    let resp = send_with_retries(&transport, req, config).await?;
    ensure_status_in(&resp, &[200, 202], "tc_tier1_upload_failed")?;
    let raw: RawIntakeResponse = serde_json::from_slice(&resp.body)?;
    Ok(TcSubmissionReceipt {
        submission_id: raw.submission_id,
        status: raw.status,
        revision: raw.revision,
        envelope_canonical_sha256: raw.envelope_canonical_sha256,
        expires_at: raw.expires_at,
        tier: Some(UploadTier::Tier1Direct),
        upload_id: None,
        resumed_parts: 0,
    })
}

async fn upload_tier2a_single_part(
    envelope: &VerifiedEnvelope,
    plan: &TcUploadPlan,
    bearer_token: &str,
    client_pipeline_manifest: Option<&serde_json::Value>,
    config: &TcUploadConfig,
    transport: Arc<dyn HttpTransport>,
) -> Result<TcSubmissionReceipt, CollectorError> {
    let init_body = serde_json::to_vec(&InitUploadRequest {
        format: "trace-collective/envelope-v1",
        envelope_canonical_sha256: &envelope.envelope_canonical_sha256,
        compressed_sha256: &envelope.compressed_sha256,
        compressed_bytes: envelope.compressed_bytes,
        uncompressed_bytes: envelope.uncompressed_bytes,
        part_sha256s: None,
        consent: &config.consent,
        client_pipeline_manifest,
    })?;

    let init_req = tc_json_post(
        &plan.endpoint,
        bearer_token,
        Some(&plan.idempotency_key),
        init_body,
    );
    let init_resp = send_with_retries(&transport, init_req, config).await?;
    ensure_status_in(&init_resp, &[200, 201], "tc_tier2a_init_failed")?;
    let init: InitUploadResponse = serde_json::from_slice(&init_resp.body)?;

    let part = init.parts.first().ok_or_else(|| CollectorError::Network {
        code: "tc_tier2a_missing_part",
        message: "server init response contained no presigned single-part URL".to_owned(),
        hint: "retry or inspect Trace Collective server /v1/submissions/uploads response"
            .to_owned(),
    })?;
    crate::fs_util::validate_presigned_url_scheme(&part.url)?;

    // Tier 2a requires Content-Length + x-amz-checksum-sha256 and strictly NO Authorization header.
    let mut put_headers = sanitize_presigned_headers(&part.required_headers)?;
    put_headers
        .entry("Content-Length".to_owned())
        .or_insert_with(|| envelope.compressed_bytes.to_string());
    if !has_header_ci(&put_headers, "x-amz-checksum-sha256") {
        let checksum_b64 = sha256_file_base64(&envelope.archive_path)?;
        put_headers.insert("x-amz-checksum-sha256".to_owned(), checksum_b64);
    }

    let put_req = HttpRequest {
        method: HttpMethod::Put,
        url: part.url.clone(),
        headers: put_headers,
        body: HttpBody::FileSlice {
            path: envelope.archive_path.clone(),
            offset: 0,
            len: envelope.compressed_bytes,
        },
    };

    let put_res = send_with_retries(&transport, put_req, config).await;
    let put_ok = match put_res {
        Ok(resp) if (200..300).contains(&resp.status) => Ok(()),
        Ok(resp) => Err(CollectorError::Network {
            code: "tc_r2_single_part_put_failed",
            message: format!(
                "R2 presigned single-part PUT failed with HTTP {}: {}",
                resp.status,
                resp.body_text()
            ),
            hint: "upload was aborted; retry `submit`".to_owned(),
        }),
        Err(e) => Err(e),
    };

    if let Err(err) = put_ok {
        let _ = abort_upload(
            &plan.server_origin,
            &init.upload_id,
            bearer_token,
            &transport,
            config,
        )
        .await;
        return Err(err);
    }

    let complete_url = format!(
        "{}/v1/submissions/uploads/{}/complete",
        plan.server_origin, init.upload_id
    );
    let complete_body = serde_json::to_vec(&CompleteUploadRequest { parts: Vec::new() })?;
    let complete_req = tc_json_post(
        &complete_url,
        bearer_token,
        Some(&plan.idempotency_key),
        complete_body,
    );
    let complete_resp = send_with_retries(&transport, complete_req, config).await?;
    ensure_status_in(&complete_resp, &[200, 202], "tc_tier2a_complete_failed")?;
    let raw: RawIntakeResponse = serde_json::from_slice(&complete_resp.body)?;

    Ok(TcSubmissionReceipt {
        submission_id: raw.submission_id,
        status: raw.status,
        revision: raw.revision,
        envelope_canonical_sha256: raw.envelope_canonical_sha256,
        expires_at: raw.expires_at,
        tier: Some(UploadTier::Tier2aSinglePart),
        upload_id: Some(init.upload_id),
        resumed_parts: 0,
    })
}

async fn upload_tier2b_multipart(
    envelope: &VerifiedEnvelope,
    plan: &TcUploadPlan,
    bearer_token: &str,
    client_pipeline_manifest: Option<&serde_json::Value>,
    config: &TcUploadConfig,
    transport: Arc<dyn HttpTransport>,
) -> Result<TcSubmissionReceipt, CollectorError> {
    let part_size = config.multipart_part_size.max(1);
    let part_sha256s = compute_part_sha256s(&envelope.archive_path, part_size)?;
    let total_parts = part_sha256s.len();
    let state_path = resume_state_path(&config.workspace_dir, &envelope.envelope_canonical_sha256);

    let now_ms = current_unix_ms();
    let existing_state = load_matching_resume_state(
        &state_path,
        &plan.server_origin,
        &envelope.envelope_canonical_sha256,
        &envelope.compressed_sha256,
        part_size,
        total_parts,
        now_ms,
    );

    let (mut resume_state, presigned_parts, resumed_count) = if let Some(state) = existing_state {
        let done_nums: BTreeSet<usize> = state
            .completed_parts
            .iter()
            .map(|p| p.part_number)
            .collect();
        let missing: Vec<usize> = (1..=total_parts)
            .filter(|n| !done_nums.contains(n))
            .collect();
        let resumed = done_nums.len();
        if missing.is_empty() {
            (state, Vec::new(), resumed)
        } else {
            let refresh_url = format!(
                "{}/v1/submissions/uploads/{}/parts",
                plan.server_origin, state.upload_id
            );
            let req = tc_json_post(
                &refresh_url,
                bearer_token,
                None,
                serde_json::to_vec(&RefreshPartsRequest {
                    part_numbers: missing,
                })?,
            );
            let resp = send_with_retries(&transport, req, config).await?;
            ensure_status_in(&resp, &[200], "tc_tier2b_refresh_parts_failed")?;
            let refreshed: RefreshPartsResponse = serde_json::from_slice(&resp.body)?;
            (state, refreshed.parts, resumed)
        }
    } else {
        let init_body = serde_json::to_vec(&InitUploadRequest {
            format: "trace-collective/envelope-v1",
            envelope_canonical_sha256: &envelope.envelope_canonical_sha256,
            compressed_sha256: &envelope.compressed_sha256,
            compressed_bytes: envelope.compressed_bytes,
            uncompressed_bytes: envelope.uncompressed_bytes,
            part_sha256s: Some(&part_sha256s),
            consent: &config.consent,
            client_pipeline_manifest,
        })?;
        let req = tc_json_post(
            &plan.endpoint,
            bearer_token,
            Some(&plan.idempotency_key),
            init_body,
        );
        let resp = send_with_retries(&transport, req, config).await?;
        ensure_status_in(&resp, &[200, 201], "tc_tier2b_init_failed")?;
        let init: InitUploadResponse = serde_json::from_slice(&resp.body)?;
        let state = UploadResumeState {
            version: 1,
            server_origin: plan.server_origin.clone(),
            envelope_canonical_sha256: envelope.envelope_canonical_sha256.clone(),
            compressed_sha256: envelope.compressed_sha256.clone(),
            upload_id: init.upload_id,
            submission_id: init.submission_id,
            mode: init.mode,
            part_size: init.part_size,
            total_parts: init.total_parts,
            upload_expires_at: init.upload_expires_at,
            completed_parts: Vec::new(),
        };
        write_atomic_private_json(&state_path, &state)?;
        (state, init.parts, 0)
    };

    // Upload remaining parts with bounded concurrency (<= max_concurrent_parts, default 3).
    let concurrency = config.max_concurrent_parts.clamp(1, MAX_CONCURRENT_PARTS);
    let sem = Arc::new(Semaphore::new(concurrency));
    let shared_state = Arc::new(Mutex::new(resume_state.clone()));
    let mut join_set: JoinSet<Result<(), (bool, CollectorError)>> = JoinSet::new();

    let content_length_key = "Content-Length".to_owned();
    let content_sha256_key = "x-amz-content-sha256".to_owned();
    let mut len_buf = String::with_capacity(20);
    for part in presigned_parts {
        if !part.method.eq_ignore_ascii_case("PUT") {
            return Err(tier2b_invalid_method_err(part.part_number, &part.method));
        }
        if part.part_number == 0 || part.part_number > total_parts {
            return Err(tier2b_invalid_part_number_err(
                part.part_number,
                total_parts,
            ));
        }
        crate::fs_util::validate_presigned_url_scheme(&part.url)?;
        let part_idx = part.part_number - 1;
        let offset = part_idx as u64 * part_size;
        let len = (envelope.compressed_bytes - offset).min(part_size);
        let Some(expected_sha) = part_sha256s.get(part_idx) else {
            return Err(tier2b_invalid_part_number_err(
                part.part_number,
                total_parts,
            ));
        };

        // Critical R2 invariant (TC-SPEC-002 §2.1): UploadPart MUST sign Content-Length
        // + x-amz-content-sha256 and MUST NEVER send x-amz-checksum-sha256 (R2 501)
        // or Authorization.
        if has_header_ci(&part.required_headers, "x-amz-checksum-sha256") {
            return Err(tier2b_forbidden_checksum_header_err(part.part_number));
        }

        let mut headers = sanitize_presigned_headers(&part.required_headers)?;
        if !headers.contains_key("Content-Length") {
            len_buf.clear();
            let _ = write!(len_buf, "{len}");
            headers.insert(content_length_key.clone(), len_buf.clone());
        }
        if !headers.contains_key("x-amz-content-sha256") {
            headers.insert(content_sha256_key.clone(), expected_sha.clone());
        }

        let req = HttpRequest {
            method: HttpMethod::Put,
            url: part.url.clone(),
            headers,
            body: HttpBody::FileSlice {
                path: envelope.archive_path.clone(),
                offset,
                len,
            },
        };

        let sem_clone = Arc::clone(&sem);
        let transport_clone = Arc::clone(&transport);
        let state_clone = Arc::clone(&shared_state);
        let state_path_clone = state_path.clone();
        let cfg_clone = config.clone();
        let part_number = part.part_number;
        let expected_sha = expected_sha.clone();
        join_set.spawn(upload_single_tier2b_part(
            sem_clone,
            transport_clone,
            state_clone,
            state_path_clone,
            cfg_clone,
            req,
            part_number,
            expected_sha,
        ));
    }

    let mut first_failure: Option<(bool, CollectorError)> = None;
    while let Some(res) = join_set.join_next().await {
        match res {
            Ok(Ok(())) => {}
            Ok(Err(pair)) => {
                if first_failure.is_none() {
                    first_failure = Some(pair);
                }
            }
            Err(join_err) => {
                if first_failure.is_none() {
                    first_failure = Some((false, upload_task_panicked_err(join_err)));
                }
            }
        }
    }

    resume_state = shared_state.lock().await.clone();

    if let Some((resumable, err)) = first_failure {
        let should_abort =
            !resumable || config.failure_policy == UploadFailurePolicy::AbortOnFailure;
        if should_abort {
            let _ = abort_upload(
                &plan.server_origin,
                &resume_state.upload_id,
                bearer_token,
                &transport,
                config,
            )
            .await;
            let _ = fs::remove_file(&state_path);
        }
        return Err(err);
    }

    let mut parts_for_complete: Vec<CompletePartEntry> = resume_state
        .completed_parts
        .iter()
        .map(|p| CompletePartEntry {
            part_number: p.part_number,
            etag: p.etag.clone(),
        })
        .collect();
    parts_for_complete.sort_by_key(|p| p.part_number);

    let complete_url = format!(
        "{}/v1/submissions/uploads/{}/complete",
        plan.server_origin, resume_state.upload_id
    );
    let complete_body = serde_json::to_vec(&CompleteUploadRequest {
        parts: parts_for_complete,
    })?;
    let complete_req = tc_json_post(
        &complete_url,
        bearer_token,
        Some(&plan.idempotency_key),
        complete_body,
    );
    let complete_resp = send_with_retries(&transport, complete_req, config).await?;
    ensure_status_in(&complete_resp, &[200, 202], "tc_tier2b_complete_failed")?;
    let raw: RawIntakeResponse = serde_json::from_slice(&complete_resp.body)?;

    // Delete local resume state once complete succeeds (TC-SPEC-002 §2.5).
    let _ = fs::remove_file(&state_path);

    Ok(TcSubmissionReceipt {
        submission_id: raw.submission_id,
        status: raw.status,
        revision: raw.revision,
        envelope_canonical_sha256: raw.envelope_canonical_sha256,
        expires_at: raw.expires_at,
        tier: Some(UploadTier::Tier2bMultipart),
        upload_id: Some(resume_state.upload_id),
        resumed_parts: resumed_count,
    })
}

#[cold]
fn upload_task_panicked_err(join_err: tokio::task::JoinError) -> CollectorError {
    CollectorError::Network {
        code: "upload_task_panicked",
        message: format!("multipart upload worker failed: {join_err}"),
        hint: "retry `submit`".to_owned(),
    }
}

#[cold]
fn tier2b_invalid_method_err(part_number: usize, method: &str) -> CollectorError {
    CollectorError::Network {
        code: "tc_tier2b_invalid_method",
        message: format!("expected PUT for presigned UploadPart {part_number}, got `{method}`"),
        hint: "inspect Trace Collective server upload init response".to_owned(),
    }
}

#[cold]
fn tier2b_invalid_part_number_err(part_number: usize, total_parts: usize) -> CollectorError {
    CollectorError::Network {
        code: "tc_tier2b_invalid_part_number",
        message: format!(
            "server returned out-of-range part_number {part_number} (total_parts = {total_parts})"
        ),
        hint: "inspect Trace Collective server upload init response".to_owned(),
    }
}

#[cold]
fn tier2b_forbidden_checksum_header_err(part_number: usize) -> CollectorError {
    CollectorError::SafetyBlock {
        code: "r2_upload_part_forbidden_checksum_header",
        message: format!(
            "refusing to send x-amz-checksum-sha256 on Tier 2b UploadPart {part_number} (triggers Cloudflare R2 501 NotImplemented)"
        ),
        hint: "Tier 2b UploadPart must sign x-amz-content-sha256 instead of x-amz-checksum-sha256"
            .to_owned(),
    }
}

#[allow(clippy::too_many_arguments)]
async fn upload_single_tier2b_part(
    sem: Arc<Semaphore>,
    transport: Arc<dyn HttpTransport>,
    shared_state: Arc<Mutex<UploadResumeState>>,
    state_path: PathBuf,
    cfg: TcUploadConfig,
    req: HttpRequest,
    part_number: usize,
    expected_sha: String,
) -> Result<(), (bool, CollectorError)> {
    let _permit = sem.acquire_owned().await.map_err(|_| {
        (
            false,
            CollectorError::Network {
                code: "semaphore_closed",
                message: "upload concurrency semaphore closed unexpectedly".to_owned(),
                hint: "retry `submit`".to_owned(),
            },
        )
    })?;

    let resp = send_with_retries(&transport, req, &cfg)
        .await
        .map_err(|e| (true, e))?;

    if !(200..300).contains(&resp.status) {
        let resumable = resp.status == 429 || resp.status >= 500;
        return Err((
            resumable,
            CollectorError::Network {
                code: "tc_r2_upload_part_failed",
                message: format!(
                    "R2 UploadPart {part_number} failed with HTTP {}: {}",
                    resp.status,
                    resp.body_text()
                ),
                hint: "retry `submit` to resume from completed parts".to_owned(),
            },
        ));
    }

    let etag = resp.header("etag").map(str::to_owned).ok_or_else(|| {
        (
            false,
            CollectorError::Network {
                code: "tc_r2_missing_etag",
                message: format!("R2 UploadPart {part_number} succeeded without an ETag header"),
                hint: "inspect R2 CORS/response headers".to_owned(),
            },
        )
    })?;

    let mut guard = shared_state.lock().await;
    guard
        .completed_parts
        .retain(|p| p.part_number != part_number);
    guard.completed_parts.push(CompletedPartRecord {
        part_number,
        etag,
        sha256: expected_sha,
    });
    guard.completed_parts.sort_by_key(|p| p.part_number);
    write_atomic_private_json(&state_path, &*guard).map_err(|e| (false, e))?;
    Ok(())
}

async fn abort_upload(
    server_origin: &str,
    upload_id: &str,
    bearer_token: &str,
    transport: &Arc<dyn HttpTransport>,
    config: &TcUploadConfig,
) -> Result<(), CollectorError> {
    let url = format!("{server_origin}/v1/submissions/uploads/{upload_id}/abort");
    let req = tc_json_post(&url, bearer_token, None, Vec::new());
    let _ = send_with_retries(transport, req, config).await?;
    Ok(())
}

fn tc_json_post(
    url: &str,
    bearer_token: &str,
    idempotency_key: Option<&str>,
    body: Vec<u8>,
) -> HttpRequest {
    let mut headers = BTreeMap::new();
    headers.insert("Authorization".to_owned(), format!("Bearer {bearer_token}"));
    headers.insert("Content-Type".to_owned(), "application/json".to_owned());
    if let Some(key) = idempotency_key {
        headers.insert("Idempotency-Key".to_owned(), key.to_owned());
    }
    HttpRequest {
        method: HttpMethod::Post,
        url: url.to_owned(),
        headers,
        body: if body.is_empty() {
            HttpBody::Empty
        } else {
            HttpBody::Bytes(Bytes::from(body))
        },
    }
}

fn sanitize_presigned_headers(
    required_headers: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>, CollectorError> {
    let mut out = BTreeMap::new();
    for (k, v) in required_headers {
        if k.eq_ignore_ascii_case("authorization") {
            return Err(CollectorError::SafetyBlock {
                code: "presigned_url_authorization_forbidden",
                message: "refusing to send Authorization header to presigned R2 URL".to_owned(),
                hint: "presigned R2 URLs must never carry contributor bearer tokens".to_owned(),
            });
        }
        out.insert(k.clone(), v.clone());
    }
    Ok(out)
}

fn has_header_ci(headers: &BTreeMap<String, String>, target: &str) -> bool {
    headers.keys().any(|k| k.eq_ignore_ascii_case(target))
}

async fn send_with_retries(
    transport: &Arc<dyn HttpTransport>,
    request: HttpRequest,
    config: &TcUploadConfig,
) -> Result<HttpResponse, CollectorError> {
    let mut attempt = 0u32;
    loop {
        let resp = transport.send(request.clone()).await?;
        if (resp.status == 429 || resp.status == 503) && attempt < config.max_retries {
            let delay = retry_delay(&resp, attempt, config.retry_base_delay);
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            attempt += 1;
            continue;
        }
        return Ok(resp);
    }
}

fn retry_delay(resp: &HttpResponse, attempt: u32, base: Duration) -> Duration {
    if let Some(ra) = resp.header("retry-after")
        && let Ok(secs) = ra.trim().parse::<u64>()
    {
        return Duration::from_secs(secs.min(60));
    }
    if base.is_zero() {
        return Duration::ZERO;
    }
    let factor = 1u32.checked_shl(attempt.min(6)).unwrap_or(64);
    let computed = base.saturating_mul(factor);
    computed.min(Duration::from_secs(60))
}

fn ensure_status_in(
    resp: &HttpResponse,
    allowed: &[u16],
    code: &'static str,
) -> Result<(), CollectorError> {
    if allowed.contains(&resp.status) {
        return Ok(());
    }
    Err(CollectorError::Network {
        code,
        message: format!(
            "Trace Collective server returned HTTP {}: {}",
            resp.status,
            resp.body_text()
        ),
        hint: "check contributor token, quota limits, and server status".to_owned(),
    })
}

fn compute_part_sha256s(path: &Path, part_size: u64) -> Result<Vec<String>, CollectorError> {
    use std::io::{BufRead as _, BufReader};

    let file = File::open(path).map_err(|e| CollectorError::io(path, e))?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut hashes = Vec::new();

    loop {
        let mut part_reader = (&mut reader).take(part_size);
        let mut hasher = Sha256::new();
        let mut read_any = false;
        loop {
            let chunk = part_reader
                .fill_buf()
                .map_err(|e| CollectorError::io(path, e))?;
            if chunk.is_empty() {
                break;
            }
            read_any = true;
            hasher.update(chunk);
            let consumed = chunk.len();
            part_reader.consume(consumed);
        }
        if !read_any {
            break;
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        hashes.push(hex);
    }

    Ok(hashes)
}

fn sha256_file_base64(path: &Path) -> Result<String, CollectorError> {
    use std::io::{BufRead as _, BufReader};

    let file = File::open(path).map_err(|e| CollectorError::io(path, e))?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut hasher = Sha256::new();
    loop {
        let chunk = reader.fill_buf().map_err(|e| CollectorError::io(path, e))?;
        if chunk.is_empty() {
            break;
        }
        hasher.update(chunk);
        let consumed = chunk.len();
        reader.consume(consumed);
    }
    Ok(BASE64_STANDARD.encode(hasher.finalize()))
}

fn load_matching_resume_state(
    path: &Path,
    server_origin: &str,
    envelope_canonical_sha256: &str,
    compressed_sha256: &str,
    part_size: u64,
    total_parts: usize,
    now_ms: u64,
) -> Option<UploadResumeState> {
    let bytes = fs::read(path).ok()?;
    let state: UploadResumeState = serde_json::from_slice(&bytes).ok()?;
    if state.version == 1
        && state.server_origin == server_origin
        && state.envelope_canonical_sha256 == envelope_canonical_sha256
        && state.compressed_sha256 == compressed_sha256
        && state.part_size == part_size
        && state.total_parts == total_parts
        && state.upload_expires_at > now_ms
    {
        Some(state)
    } else {
        None
    }
}

fn current_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ExitCode;
    use crate::gitleaks::GitleaksScanReport;
    use crate::trufflehog::{TrufflehogScanReport, TrufflehogScanStatus};
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn dummy_envelope(compressed_bytes: u64, uncompressed_bytes: u64) -> VerifiedEnvelope {
        VerifiedEnvelope {
            archive_path: PathBuf::from("/tmp/dummy.tc.tar.zst"),
            envelope_id: "env-cap-test".to_owned(),
            primary_harness: "codex".to_owned(),
            envelope_canonical_sha256: "a".repeat(64),
            compressed_sha256: "b".repeat(64),
            compressed_bytes,
            uncompressed_bytes,
            has_ignored_file_omission: false,
            members: Vec::new(),
            gitleaks: GitleaksScanReport {
                binary_path: PathBuf::from("gitleaks"),
                version: "8.30.1".to_owned(),
                scanned_dir: PathBuf::from("/tmp"),
                finding_count: 0,
                rule_ids: Vec::new(),
            },
            trufflehog: TrufflehogScanReport {
                profile: crate::trufflehog::CredentialProfile::Core,
                status: TrufflehogScanStatus::Skipped,
                policy: "core".to_owned(),
                pinned_version: "3.99.9".to_owned(),
                binary_path: None,
                version: None,
                scanned_files: 0,
                finding_count: 0,
                detector_names: Vec::new(),
                detail: "core".to_owned(),
            },
        }
    }

    #[derive(Debug)]
    struct CapsMockTransport {
        caps_body: Vec<u8>,
        upload_calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl HttpTransport for CapsMockTransport {
        async fn send(&self, req: HttpRequest) -> Result<HttpResponse, CollectorError> {
            if req.method == HttpMethod::Get && req.url.ends_with("/v1/capabilities") {
                return Ok(HttpResponse {
                    status: 200,
                    headers: BTreeMap::new(),
                    body: self.caps_body.clone(),
                });
            }
            self.upload_calls.fetch_add(1, Ordering::SeqCst);
            Ok(HttpResponse {
                status: 500,
                headers: BTreeMap::new(),
                body: Vec::new(),
            })
        }
    }

    #[test]
    fn tc_default_caps_and_advertised_capabilities_enforce_exact_boundaries() {
        let cfg = TcUploadConfig::new("https://tc.example.test", "/tmp/ws");
        assert_eq!(cfg.max_compressed_bytes, 64 * 1024 * 1024);
        assert_eq!(cfg.max_uncompressed_bytes, 256 * 1024 * 1024);

        // 1. Default caps: exact at-limit passes; +1 byte fails closed.
        let at_limit = dummy_envelope(64 * 1024 * 1024, 256 * 1024 * 1024);
        let plan = plan_tc_upload(&at_limit, &cfg).expect("at-limit passes");
        assert_eq!(plan.tier, UploadTier::Tier2aSinglePart);

        let over_comp = dummy_envelope(64 * 1024 * 1024 + 1, 256 * 1024 * 1024);
        assert_eq!(
            plan_tc_upload(&over_comp, &cfg)
                .expect_err("over compressed cap must fail")
                .exit_code(),
            ExitCode::InvalidInput
        );

        let over_uncomp = dummy_envelope(1024, 256 * 1024 * 1024 + 1);
        assert_eq!(
            plan_tc_upload(&over_uncomp, &cfg)
                .expect_err("over uncompressed cap must fail")
                .exit_code(),
            ExitCode::InvalidInput
        );

        // 2. Server advertising BOTH legacy top-level `max_upload_bytes` (32 MiB) AND
        //    `envelope_v1` (64 MiB compressed / 256 MiB uncompressed): must read `envelope_v1`,
        //    NEVER legacy `max_upload_bytes`!
        let dual_caps = parse_tc_capabilities(
            br#"{
                "max_upload_bytes": 33554432,
                "envelope_v1": {
                    "max_compressed_bytes": 67108864,
                    "max_uncompressed_bytes": 268435456,
                    "tier1_max_bytes": 8388608,
                    "tier2a_max_bytes": 67108864,
                    "part_size_bytes": 16777216
                }
            }"#,
        )
        .expect("parse dual capabilities");
        assert_eq!(dual_caps.max_compressed_bytes, Some(67_108_864));
        assert_eq!(dual_caps.max_uncompressed_bytes, Some(268_435_456));
        assert_eq!(dual_caps.tier1_max_bytes, Some(8_388_608));
        assert_eq!(dual_caps.tier2a_max_bytes, Some(67_108_864));
        assert_eq!(dual_caps.multipart_part_size, Some(16_777_216));
        let mut dual_cfg = cfg.clone();
        dual_cfg.apply_server_capabilities(&dual_caps);
        // A 48 MiB envelope (between legacy 32 MiB and envelope_v1 64 MiB) MUST pass!
        let mid_env = dummy_envelope(48 * 1024 * 1024, 128 * 1024 * 1024);
        assert_eq!(
            plan_tc_upload(&mid_env, &dual_cfg)
                .expect("48 MiB passes under 64 MiB envelope_v1 cap")
                .tier,
            UploadTier::Tier2aSinglePart
        );

        // 3. Server advertising higher caps dynamically enables Tier 2b multipart above tier2a_max_bytes.
        let higher_caps = parse_tc_capabilities(
            br#"{"limits":{"max_compressed_bytes":209715200,"max_uncompressed_bytes":1073741824,"tier2a_max_bytes":104857600}}"#,
        )
        .expect("parse higher caps");
        let mut higher_cfg = cfg.clone();
        higher_cfg.apply_server_capabilities(&higher_caps);
        let big_env = dummy_envelope(120 * 1024 * 1024, 300 * 1024 * 1024);
        let big_plan = plan_tc_upload(&big_env, &higher_cfg).expect("higher cap enables multipart");
        assert_eq!(big_plan.tier, UploadTier::Tier2bMultipart);
        assert!(big_plan.total_parts > 1);
    }

    #[test]
    fn tc_live_upload_fetches_capabilities_and_fails_closed_before_uploading() {
        let upload_calls = Arc::new(AtomicUsize::new(0));
        let transport: Arc<dyn HttpTransport> = Arc::new(CapsMockTransport {
            caps_body:
                br#"{"limits":{"max_compressed_bytes":1048576,"max_uncompressed_bytes":4194304}}"#
                    .to_vec(),
            upload_calls: Arc::clone(&upload_calls),
        });
        let mut cfg = TcUploadConfig::new("https://tc.example.test", "/tmp/ws");
        cfg.fetch_capabilities = true;
        let over_advertised = dummy_envelope(1048576 + 1, 2_000_000);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        let err = rt
            .block_on(upload_to_tc(&over_advertised, "tok", None, &cfg, transport))
            .expect_err("over advertised /v1/capabilities limit must fail before upload");
        assert_eq!(err.exit_code(), ExitCode::InvalidInput);
        assert_eq!(
            upload_calls.load(Ordering::SeqCst),
            0,
            "zero upload requests may be issued when over advertised capabilities limit"
        );
    }
}
