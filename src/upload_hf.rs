//! Native-preserving dual-surface Hugging Face target (`TC-SPEC-002 §3`).
//!
//! Supports both **HF Storage Buckets** (`hf://buckets/<owner>/<bucket>[/<prefix>]`,
//! `/tree/` viewer URL) and **HF Datasets** (`hf://datasets/<owner>/<repo>[/<prefix>]`,
//! `preupload_lfs_files` + single atomic `create_commit`, `/blob/` viewer URL).
//!
//! Security & isolation invariants:
//! - Defaults to `private` visibility; uploading to a public target requires explicit
//!   `--allow-public-hf` consent.
//! - Runs an offline 64 KiB / 8-line native `.jsonl` sniff preflight check before upload.
//! - Re-runs mandatory fail-closed Gitleaks (+ `standard`-profile TruffleHog) over exact
//!   outbound `.jsonl` bytes AND public HF transport metadata immediately before upload.
//! - Strictly isolated from Trace Collective: never accepts or transmits TC receipts,
//!   `tc-client-pipeline-manifest/1`, `.private.report.json`, or TC tokens.

use crate::envelope::{VerifiedEnvelope, VerifiedMember, sha256_hex};
use crate::error::CollectorError;
use crate::gitleaks::scan_directory_fail_closed;
use crate::http_transport::{HttpBody, HttpMethod, HttpRequest, HttpResponse, HttpTransport};
use crate::trufflehog::{CredentialProfile, scan_directory_with_profile};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use bytes::Bytes;
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::str::FromStr;
use std::sync::Arc;

/// Maximum sniff window (`64 KiB`) inspected by Hugging Face Hub Agent Traces detection.
pub const HF_SNIFF_MAX_BYTES: usize = 65_536;
/// Maximum line count (`8` lines) inspected by Hugging Face Hub Agent Traces detection.
pub const HF_SNIFF_MAX_LINES: usize = 8;
/// Default Hugging Face Hub API origin.
pub const DEFAULT_HF_HUB_ORIGIN: &str = "https://huggingface.co";
/// Default Git revision for HF Dataset commits.
pub const DEFAULT_HF_REVISION: &str = "main";
/// Harnesses natively rendered by Hugging Face Hub's Agent Traces viewer (`TC-SPEC-002 §3.2`).
pub const NATIVE_HF_HARNESSES: &[&str] = &["claude-code", "codex", "pi", "hermes", "factory-droid"];

/// Hugging Face destination surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HfSurface {
    Bucket,
    Dataset,
}

impl HfSurface {
    /// Canonical lowercase surface identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bucket => "buckets",
            Self::Dataset => "datasets",
        }
    }
}

/// Requested repository/bucket visibility when creating a new HF target.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HfVisibility {
    #[default]
    Private,
    Public,
}

/// Derivative format selector for harnesses not natively rendered by HF Hub (`TC-SPEC-002 §3.2`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HfDerivativeFormat {
    /// Use STS-Format for non-native harnesses (with explicit `hugging-face.md` Pi fallback note).
    #[default]
    Auto,
    /// Force STS-Format derivative for non-native harnesses.
    Sts,
    /// Force Pi-shaped derivative for non-native harnesses (tested with `datasets 5.2.0`/`teich 0.3.6`).
    Pi,
}

/// Parsed Hugging Face target URI (`hf://buckets/<owner>/<bucket>[/<prefix>]` or
/// `hf://datasets/<owner>/<repo>[/<prefix>]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfTarget {
    pub surface: HfSurface,
    pub owner: String,
    pub name: String,
    pub prefix: Option<String>,
}

impl HfTarget {
    /// Canonical `<owner>/<name>` repository or bucket identifier.
    #[must_use]
    pub fn repo_id(&self) -> String {
        format!("{}/{}", self.owner, self.name)
    }

    /// Stable target key for `<workspace>/deliveries.json` (`TC-SPEC-002 §3.1`).
    #[must_use]
    pub fn target_key(&self) -> String {
        format!("hf:{}:{}/{}", self.surface.as_str(), self.owner, self.name)
    }

    /// Compute the safe remote POSIX path for a cleared member (`TC-SPEC-002 §3.3`).
    #[must_use]
    pub fn remote_path(&self, harness: &str, envelope_id: &str, member_id: &str) -> String {
        let leaf = format!("{harness}/{envelope_id}/{member_id}.jsonl");
        match (&self.surface, &self.prefix) {
            (_, Some(prefix)) if !prefix.is_empty() => format!("{prefix}/{leaf}"),
            (HfSurface::Dataset, _) => format!("sessions/{leaf}"),
            (HfSurface::Bucket, _) => leaf,
        }
    }

    /// Compute the public/private Hugging Face Hub viewer URL (`TC-SPEC-002 §3.3`).
    ///
    /// Note: HF Storage Buckets use `/tree/<path>` (never `/blob/`, which returns 404).
    #[must_use]
    pub fn viewer_url(&self, hub_origin: &str, remote_path: &str, revision: &str) -> String {
        let origin = hub_origin.trim_end_matches('/');
        match self.surface {
            HfSurface::Bucket => {
                format!(
                    "{origin}/buckets/{}/{}/tree/{remote_path}",
                    self.owner, self.name
                )
            }
            HfSurface::Dataset => {
                format!(
                    "{origin}/datasets/{}/{}/blob/{revision}/{remote_path}",
                    self.owner, self.name
                )
            }
        }
    }
}

impl FromStr for HfTarget {
    type Err = CollectorError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let rest = raw
            .strip_prefix("hf://")
            .ok_or_else(|| CollectorError::InvalidInput {
                message: format!("invalid HF target `{raw}`: must start with `hf://`"),
                hint: "use `hf://buckets/<owner>/<bucket>[/<prefix>]` or `hf://datasets/<owner>/<repo>[/<prefix>]`".to_owned(),
            })?;
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() < 3 {
            return Err(CollectorError::InvalidInput {
                message: format!("incomplete HF target `{raw}`"),
                hint: "use `hf://buckets/<owner>/<bucket>[/<prefix>]` or `hf://datasets/<owner>/<repo>[/<prefix>]`".to_owned(),
            });
        }
        let surface = match parts[0] {
            "buckets" => HfSurface::Bucket,
            "datasets" => HfSurface::Dataset,
            other => {
                return Err(CollectorError::InvalidInput {
                    message: format!("unsupported HF surface `{other}` in `{raw}`"),
                    hint: "supported surfaces are `buckets` and `datasets`".to_owned(),
                });
            }
        };
        let owner = parts[1].trim();
        let name = parts[2].trim();
        if !is_safe_hf_segment(owner) || !is_safe_hf_segment(name) {
            return Err(CollectorError::InvalidInput {
                message: format!("invalid owner or name in HF target `{raw}`"),
                hint: "owner and repo/bucket names must be non-empty safe identifiers without `..`"
                    .to_owned(),
            });
        }
        let prefix = if parts.len() > 3 {
            let joined = parts[3..].join("/");
            let trimmed = joined.trim_matches('/');
            if trimmed.is_empty() {
                None
            } else {
                if trimmed
                    .split('/')
                    .any(|seg| seg.is_empty() || seg == "." || seg == "..")
                {
                    return Err(CollectorError::InvalidInput {
                        message: format!("unsafe path traversal in HF target prefix `{trimmed}`"),
                        hint: "remove `.` or `..` segments from the HF target prefix".to_owned(),
                    });
                }
                Some(trimmed.to_owned())
            }
        } else {
            None
        };

        Ok(Self {
            surface,
            owner: owner.to_owned(),
            name: name.to_owned(),
            prefix,
        })
    }
}

/// Configuration for Hugging Face dual-surface delivery.
#[derive(Debug, Clone)]
pub struct HfUploadConfig {
    pub hub_origin: String,
    pub target: HfTarget,
    pub visibility: HfVisibility,
    pub allow_hf_upload: bool,
    pub allow_public_hf: bool,
    pub create_pr: bool,
    pub revision: String,
    pub derivative_format: HfDerivativeFormat,
    pub credential_profile: CredentialProfile,
}

impl HfUploadConfig {
    /// Create a private-by-default HF upload configuration.
    #[must_use]
    pub fn new(target: HfTarget) -> Self {
        Self {
            hub_origin: DEFAULT_HF_HUB_ORIGIN.to_owned(),
            target,
            visibility: HfVisibility::Private,
            allow_hf_upload: false,
            allow_public_hf: false,
            create_pr: false,
            revision: DEFAULT_HF_REVISION.to_owned(),
            derivative_format: HfDerivativeFormat::Auto,
            credential_profile: CredentialProfile::Core,
        }
    }
}

/// Prepared outbound `.jsonl` member ready for HF preflight and delivery.
#[derive(Debug, Clone)]
pub struct HfPreparedMember {
    pub member_id: String,
    pub harness: String,
    pub strategy: String,
    pub lossless_except_privacy: bool,
    pub disclosed_losses: Vec<String>,
    pub disclosure_note: Option<String>,
    pub remote_path: String,
    pub sha256: String,
    pub bytes: Vec<u8>,
}

/// Summary of one planned HF member emitted in `--dry-run` output.
#[derive(Debug, Clone, Serialize)]
pub struct HfPlannedFile {
    pub member_id: String,
    pub harness: String,
    pub strategy: String,
    pub lossless_except_privacy: bool,
    pub disclosed_losses: Vec<String>,
    pub disclosure_note: Option<String>,
    pub remote_path: String,
    pub viewer_url: String,
    pub sha256: String,
    pub byte_len: usize,
    pub sniff_lines_checked: usize,
    pub sniff_bytes_checked: usize,
}

/// Outgoing Hugging Face delivery plan emitted by `submit --dry-run`.
#[derive(Debug, Clone, Serialize)]
pub struct HfUploadPlan {
    pub surface: HfSurface,
    pub repo_id: String,
    pub target_key: String,
    pub requested_visibility: HfVisibility,
    pub commit_message: String,
    pub create_pr: bool,
    pub files: Vec<HfPlannedFile>,
}

/// Result returned after a successful Hugging Face upload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfDeliveryReceipt {
    pub surface: HfSurface,
    pub repo_id: String,
    pub target_key: String,
    pub visibility: HfVisibility,
    pub commit_oid: Option<String>,
    pub pr_url: Option<String>,
    pub uploaded_files: Vec<HfUploadedFile>,
}

/// Single uploaded file entry inside [`HfDeliveryReceipt`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfUploadedFile {
    pub member_id: String,
    pub remote_path: String,
    pub viewer_url: String,
    pub sha256: String,
    pub byte_len: usize,
    pub strategy: String,
    pub lossless_except_privacy: bool,
}

/// Result of the offline 64 KiB / 8-line HF Hub sniff preflight check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfSniffReport {
    pub total_lines: usize,
    pub sniff_lines_checked: usize,
    pub sniff_bytes_checked: usize,
}

#[derive(Debug, Deserialize)]
struct HfRepoInfo {
    #[serde(default)]
    private: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct HfCommitResponse {
    #[serde(rename = "commitOid", default)]
    commit_oid: Option<String>,
    #[serde(rename = "pullRequestUrl", default)]
    pull_request_url: Option<String>,
}

/// Check whether `harness` is natively rendered by Hugging Face Hub's Agent Traces viewer.
#[must_use]
pub fn is_native_hf_harness(harness: &str) -> bool {
    NATIVE_HF_HARNESSES.contains(&harness)
}

/// Offline 64 KiB / 8-line native `.jsonl` sniff preflight check (`TC-SPEC-002 §3.2`).
///
/// Validates:
/// 1. Valid UTF-8 with `>= 1` non-empty line, every line strict valid JSON object.
/// 2. First `min(8, N)` lines fit within `65,536` bytes (`64 KiB`).
/// 3. Line 1 is never a `{"__tc_omitted__": true, ...}` sentinel ahead of a harness header.
/// 4. First `min(8, N)` lines contain Hub-recognized signature keys for `expected_format`.
///
/// # Errors
/// Returns [`CollectorError::SafetyBlock`] if any HF Hub sniff invariant fails.
pub fn preflight_hf_jsonl(
    bytes: &[u8],
    expected_format: &str,
) -> Result<HfSniffReport, CollectorError> {
    let text = std::str::from_utf8(bytes).map_err(|e| CollectorError::SafetyBlock {
        code: "hf_preflight_invalid_utf8",
        message: format!("outbound HF JSONL is not valid UTF-8: {e}"),
        hint: "re-run `prepare` to emit clean UTF-8 JSONL".to_owned(),
    })?;

    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        return Err(CollectorError::SafetyBlock {
            code: "hf_preflight_empty_jsonl",
            message: "outbound HF JSONL contains 0 records".to_owned(),
            hint: "ensure the prepared envelope contains at least one trace record".to_owned(),
        });
    }

    let mut parsed_head: Vec<Value> = Vec::with_capacity(HF_SNIFF_MAX_LINES);
    let mut sniff_bytes = 0usize;

    for (idx, line) in lines.iter().enumerate() {
        let val: Value = serde_json::from_str(line).map_err(|e| CollectorError::SafetyBlock {
            code: "hf_preflight_invalid_json",
            message: format!("outbound HF JSONL line {} is invalid JSON: {e}", idx + 1),
            hint: "every JSONL line must be a strict JSON object".to_owned(),
        })?;
        if !val.is_object() {
            return Err(CollectorError::SafetyBlock {
                code: "hf_preflight_non_object_line",
                message: format!("outbound HF JSONL line {} must be a JSON object", idx + 1),
                hint: "every JSONL line must be a JSON object".to_owned(),
            });
        }
        if idx < HF_SNIFF_MAX_LINES {
            sniff_bytes += line.len() + 1;
            parsed_head.push(val);
        }
    }

    if sniff_bytes > HF_SNIFF_MAX_BYTES {
        return Err(CollectorError::SafetyBlock {
            code: "hf_preflight_sniff_window_exceeded",
            message: format!(
                "first {} line(s) are {sniff_bytes} bytes, exceeding HF Hub's 64 KiB ({HF_SNIFF_MAX_BYTES} byte) sniff window",
                parsed_head.len()
            ),
            hint: "trim or split oversized leading records so the first 8 lines fit in 64 KiB"
                .to_owned(),
        });
    }

    if parsed_head
        .first()
        .and_then(|v| v.get("__tc_omitted__"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        return Err(CollectorError::SafetyBlock {
            code: "hf_preflight_sentinel_at_line_1",
            message: "line 1 is a `__tc_omitted__` sentinel, which breaks HF Hub native harness detection".to_owned(),
            hint: "place omission sentinels after valid harness header lines".to_owned(),
        });
    }

    if !matches_hub_signature(&parsed_head, expected_format) {
        return Err(CollectorError::SafetyBlock {
            code: "hf_preflight_unrecognized_signature",
            message: format!(
                "first {} line(s) do not match HF Hub signature for `{expected_format}`",
                parsed_head.len()
            ),
            hint: "use `--hf-derivative-format sts` or `--hf-derivative-format pi` for non-native formats".to_owned(),
        });
    }

    Ok(HfSniffReport {
        total_lines: lines.len(),
        sniff_lines_checked: parsed_head.len(),
        sniff_bytes_checked: sniff_bytes,
    })
}

fn matches_hub_signature(head: &[Value], format: &str) -> bool {
    match format {
        "pi" | "sts" => head
            .first()
            .is_some_and(|v| v.get("type").and_then(Value::as_str) == Some("session")),
        "claude-code" => head.iter().any(|v| {
            v.get("type").is_some()
                && (v.get("message").is_some()
                    || v.get("sessionId").is_some()
                    || v.get("uuid").is_some())
        }),
        "codex" => head
            .iter()
            .any(|v| v.get("type").is_some() && v.get("payload").is_some()),
        "hermes" | "factory-droid" => head
            .iter()
            .any(|v| v.get("type").is_some() || v.get("role").is_some()),
        _ => false,
    }
}

/// Prepare and preflight-check all outbound Hugging Face `.jsonl` payloads from a frozen
/// `envelope-v1` archive, without reading credentials or making network calls.
///
/// # Errors
/// - [`CollectorError::SafetyBlock`] if the 64 KiB / 8-line sniff check, mandatory Gitleaks,
///   or `standard`-profile TruffleHog fails on outbound bytes or HF transport metadata.
/// - [`CollectorError::InvalidInput`] if the envelope contains no eligible trace members.
pub fn plan_hf_upload(
    envelope: &VerifiedEnvelope,
    config: &HfUploadConfig,
) -> Result<(HfUploadPlan, Vec<HfPreparedMember>), CollectorError> {
    let commit_message = format!("Add sanitized trace bundle {}", envelope.envelope_id);

    let eligible_members: Vec<&VerifiedMember> = envelope
        .members
        .iter()
        .filter(|m| {
            matches!(
                m.role.as_str(),
                "primary_session" | "subagent_session" | "continuation_session"
            )
        })
        .collect();

    if eligible_members.is_empty() {
        return Err(CollectorError::InvalidInput {
            message: "envelope contains no primary/subagent/continuation trace members for HF"
                .to_owned(),
            hint: "prepare a valid envelope-v1 archive with at least one session member".to_owned(),
        });
    }

    let mut prepared = Vec::with_capacity(eligible_members.len());
    let mut planned_files = Vec::with_capacity(eligible_members.len());

    // Stage all outbound HF bytes + public transport metadata for final mandatory scanner gate.
    let scan_stage =
        tempfile::tempdir().map_err(|e| CollectorError::io(&envelope.archive_path, e))?;

    let mut stage_name = String::with_capacity(32);
    for member in eligible_members {
        let (bytes, strategy, lossless, disclosed_losses, disclosure_note, sniff_format) =
            render_member_for_hf(member, &envelope.envelope_id, config.derivative_format)?;

        let sniff = preflight_hf_jsonl(&bytes, sniff_format)?;
        let remote_path =
            config
                .target
                .remote_path(&member.harness, &envelope.envelope_id, &member.member_id);
        let viewer_url =
            config
                .target
                .viewer_url(&config.hub_origin, &remote_path, &config.revision);
        let digest = sha256_hex(&bytes);

        stage_name.clear();
        stage_name.push_str(&member.member_id);
        stage_name.push_str(".jsonl");
        let stage_file = scan_stage.path().join(&stage_name);
        fs::write(&stage_file, &bytes).map_err(|e| CollectorError::io(&stage_file, e))?;

        planned_files.push(HfPlannedFile {
            member_id: member.member_id.clone(),
            harness: member.harness.clone(),
            strategy: strategy.clone(),
            lossless_except_privacy: lossless,
            disclosed_losses: disclosed_losses.clone(),
            disclosure_note: disclosure_note.clone(),
            remote_path: remote_path.clone(),
            viewer_url,
            sha256: digest.clone(),
            byte_len: bytes.len(),
            sniff_lines_checked: sniff.sniff_lines_checked,
            sniff_bytes_checked: sniff.sniff_bytes_checked,
        });

        prepared.push(HfPreparedMember {
            member_id: member.member_id.clone(),
            harness: member.harness.clone(),
            strategy,
            lossless_except_privacy: lossless,
            disclosed_losses,
            disclosure_note,
            remote_path,
            sha256: digest,
            bytes,
        });
    }

    // Mandatory pre-upload Gitleaks (+ profile TruffleHog) on outbound bytes + public HF metadata.
    let meta_lines = format!(
        "repo_id={}\ncommit_message={}\npaths={}\n",
        config.target.repo_id(),
        commit_message,
        planned_files
            .iter()
            .map(|f| f.remote_path.as_str())
            .collect::<Vec<_>>()
            .join(",")
    );
    let meta_path = scan_stage.path().join("hf_public_metadata.txt");
    fs::write(&meta_path, meta_lines.as_bytes()).map_err(|e| CollectorError::io(&meta_path, e))?;

    let _gitleaks = scan_directory_fail_closed(scan_stage.path())?;
    let _trufflehog = scan_directory_with_profile(scan_stage.path(), config.credential_profile)?;

    let plan = HfUploadPlan {
        surface: config.target.surface,
        repo_id: config.target.repo_id(),
        target_key: config.target.target_key(),
        requested_visibility: config.visibility,
        commit_message,
        create_pr: config.create_pr,
        files: planned_files,
    };

    Ok((plan, prepared))
}

type RenderedHfMember = (
    Vec<u8>,
    String,
    bool,
    Vec<String>,
    Option<String>,
    &'static str,
);

fn render_member_for_hf(
    member: &VerifiedMember,
    envelope_id: &str,
    derivative_format: HfDerivativeFormat,
) -> Result<RenderedHfMember, CollectorError> {
    if is_native_hf_harness(&member.harness) {
        let sniff_format = match member.harness.as_str() {
            "claude-code" => "claude-code",
            "codex" => "codex",
            "pi" => "pi",
            "hermes" => "hermes",
            "factory-droid" => "factory-droid",
            _ => "sts",
        };
        return Ok((
            member.bytes.clone(),
            "native".to_owned(),
            true,
            Vec::new(),
            None,
            sniff_format,
        ));
    }

    let use_pi = derivative_format == HfDerivativeFormat::Pi;
    let mut out = Vec::new();
    let header = if use_pi {
        json!({
            "type": "session",
            "id": envelope_id,
            "harness": "trace-collector",
            "source_harness": member.harness,
            "lossless_except_privacy": false,
            "disclosed_losses": ["native_fields_unmapped", "branch_topology_flattened"],
        })
    } else {
        json!({
            "type": "session",
            "id": envelope_id,
            "harness": member.harness,
            "format": "sts-format",
            "lossless_except_privacy": false,
            "disclosed_losses": ["native_fields_unmapped", "branch_topology_flattened"],
        })
    };
    serde_json::to_writer(&mut out, &header)?;
    out.push(b'\n');

    let text = std::str::from_utf8(&member.bytes).map_err(|e| CollectorError::InvalidInput {
        message: format!("member `{}` is not valid UTF-8: {e}", member.path),
        hint: "re-run `prepare` to produce UTF-8 JSONL".to_owned(),
    })?;
    #[derive(Serialize)]
    #[serde(untagged)]
    enum BorrowedContent<'a> {
        Val(&'a Value),
        Str(&'a str),
    }

    #[derive(Serialize)]
    struct PiInnerMessage<'a> {
        content: BorrowedContent<'a>,
        role: &'a str,
    }

    #[derive(Serialize)]
    struct PiDerivativeRow<'a> {
        id: &'a str,
        message: PiInnerMessage<'a>,
        #[serde(rename = "type")]
        record_type: &'static str,
    }

    #[derive(Serialize)]
    struct GenericDerivativeRow<'a> {
        content: BorrowedContent<'a>,
        id: &'a str,
        role: &'a str,
        #[serde(rename = "type")]
        record_type: &'static str,
    }

    let mut id_buf = String::with_capacity(12);
    for (idx, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let raw_val: Value = serde_json::from_str(line)?;
        let role = raw_val
            .get("role")
            .and_then(Value::as_str)
            .or_else(|| {
                raw_val
                    .get("message")
                    .and_then(|m| m.get("role"))
                    .and_then(Value::as_str)
            })
            .unwrap_or("assistant");
        let content = raw_val
            .get("content")
            .or_else(|| raw_val.get("text"))
            .or_else(|| raw_val.get("message").and_then(|m| m.get("content")))
            .map_or(BorrowedContent::Str(line), BorrowedContent::Val);

        id_buf.clear();
        let _ = write!(id_buf, "m{:04}", idx + 1);

        if use_pi {
            let msg_row = PiDerivativeRow {
                id: &id_buf,
                message: PiInnerMessage { content, role },
                record_type: "message",
            };
            serde_json::to_writer(&mut out, &msg_row)?;
        } else {
            let msg_row = GenericDerivativeRow {
                content,
                id: &id_buf,
                role,
                record_type: "message",
            };
            serde_json::to_writer(&mut out, &msg_row)?;
        }
        out.push(b'\n');
    }

    let (strategy, note, sniff_format) = if use_pi {
        (
            "derivative_pi".to_owned(),
            Some("Pi-compatible derivative emitted for local datasets/teich reader compatibility (disclosed lossy conversion)".to_owned()),
            "pi",
        )
    } else {
        (
            "derivative_sts".to_owned(),
            Some("STS-Format derivative emitted for non-native harness (use --hf-derivative-format pi if hosted/local reader requires Pi-shaped fallback)".to_owned()),
            "sts",
        )
    };

    Ok((
        out,
        strategy,
        false,
        vec![
            "native_fields_unmapped".to_owned(),
            "branch_topology_flattened".to_owned(),
        ],
        note,
        sniff_format,
    ))
}

/// Upload a verified `envelope-v1` archive to Hugging Face (Storage Buckets or Datasets).
///
/// Strictly isolated from Trace Collective: takes no TC token, no TC receipt, and no
/// `tc-client-pipeline-manifest/1`.
///
/// # Errors
/// - [`CollectorError::SafetyBlock`] if `--allow-hf-upload` is missing, if targeting a
///   public bucket/dataset without `--allow-public-hf`, or if preflight/Gitleaks blocks.
/// - [`CollectorError::Network`] on HF Hub HTTP errors.
pub async fn upload_to_hf(
    envelope: &VerifiedEnvelope,
    config: &HfUploadConfig,
    hf_token: &str,
    transport: Arc<dyn HttpTransport>,
) -> Result<HfDeliveryReceipt, CollectorError> {
    // Reject unsupported live HF Bucket uploads BEFORE any credential check or HTTP request!
    if config.target.surface == HfSurface::Bucket {
        return Err(CollectorError::InvalidInput {
            message: format!(
                "live Hugging Face Storage Bucket upload (`hf://buckets/{}/{}`) is not yet supported (official HF Buckets require Xet `/batch` upload)",
                config.target.owner, config.target.name
            ),
            hint: "use `hf://datasets/<owner>/<repo>` for non-LFS trace uploads, `--dry-run` for offline planning, or `prepare --atif` for local export".to_owned(),
        });
    }
    if !config.allow_hf_upload {
        return Err(CollectorError::SafetyBlock {
            code: "hf_consent_required",
            message: "Hugging Face upload requires explicit target consent".to_owned(),
            hint: "pass --allow-hf-upload to confirm uploading to Hugging Face".to_owned(),
        });
    }
    if config.visibility == HfVisibility::Public && !config.allow_public_hf {
        return Err(public_hf_consent_error(&config.target.owner));
    }

    let (plan, prepared) = plan_hf_upload(envelope, config)?;

    let effective_visibility = ensure_hf_target_visibility(config, hf_token, &transport).await?;

    match config.target.surface {
        HfSurface::Bucket => {
            upload_to_hf_bucket(
                config,
                &plan,
                &prepared,
                effective_visibility,
                hf_token,
                &transport,
            )
            .await
        }
        HfSurface::Dataset => {
            upload_to_hf_dataset(
                config,
                &plan,
                &prepared,
                effective_visibility,
                hf_token,
                &transport,
            )
            .await
        }
    }
}

async fn ensure_hf_target_visibility(
    config: &HfUploadConfig,
    hf_token: &str,
    transport: &Arc<dyn HttpTransport>,
) -> Result<HfVisibility, CollectorError> {
    let origin = config.hub_origin.trim_end_matches('/');
    let inspect_url = match config.target.surface {
        HfSurface::Bucket => format!(
            "{origin}/api/buckets/{}/{}",
            config.target.owner, config.target.name
        ),
        HfSurface::Dataset => format!(
            "{origin}/api/datasets/{}/{}",
            config.target.owner, config.target.name
        ),
    };

    let resp = transport
        .send(HttpRequest {
            method: HttpMethod::Get,
            url: inspect_url,
            headers: hf_auth_headers(hf_token),
            body: HttpBody::Empty,
        })
        .await?;

    if resp.status == 200 {
        let info: HfRepoInfo =
            serde_json::from_slice(&resp.body).map_err(|e| CollectorError::SafetyBlock {
                code: "hf_visibility_unverified",
                message: format!(
                    "fail-closed: could not parse Hugging Face repository visibility response: {e}"
                ),
                hint: "verify Hugging Face endpoint health or pass --allow-public-hf only if public upload is intended".to_owned(),
            })?;
        let is_private = match info.private {
            Some(v) => v,
            None => {
                if config.allow_public_hf {
                    false
                } else {
                    return Err(CollectorError::SafetyBlock {
                        code: "hf_visibility_unknown",
                        message: "fail-closed: Hugging Face API did not confirm repository `private` status".to_owned(),
                        hint: "verify repository visibility or pass --allow-public-hf explicitly if public upload is intended".to_owned(),
                    });
                }
            }
        };
        if !is_private && !config.allow_public_hf {
            return Err(public_hf_consent_error(&config.target.owner));
        }
        return Ok(if is_private {
            HfVisibility::Private
        } else {
            HfVisibility::Public
        });
    }

    if resp.status == 404 {
        let private_flag = config.visibility == HfVisibility::Private;
        if !private_flag && !config.allow_public_hf {
            return Err(public_hf_consent_error(&config.target.owner));
        }

        let (create_url, create_body) = match config.target.surface {
            HfSurface::Bucket => (
                format!(
                    "{origin}/api/buckets/{}/{}",
                    config.target.owner, config.target.name
                ),
                serde_json::to_vec(&json!({
                    "private": private_flag,
                }))?,
            ),
            HfSurface::Dataset => (
                format!("{origin}/api/repos/create"),
                serde_json::to_vec(&json!({
                    "type": "dataset",
                    "name": config.target.name,
                    "organization": config.target.owner,
                    "private": private_flag,
                }))?,
            ),
        };

        let mut headers = hf_auth_headers(hf_token);
        headers.insert("Content-Type".to_owned(), "application/json".to_owned());
        let create_resp = transport
            .send(HttpRequest {
                method: HttpMethod::Post,
                url: create_url,
                headers,
                body: HttpBody::Bytes(Bytes::from(create_body)),
            })
            .await?;

        if !(200..300).contains(&create_resp.status) {
            return Err(CollectorError::Network {
                code: "hf_create_target_failed",
                message: format!(
                    "failed to create HF {} `{}` (HTTP {}): {}",
                    config.target.surface.as_str(),
                    config.target.repo_id(),
                    create_resp.status,
                    create_resp.body_text()
                ),
                hint: "verify HF token write permissions and namespace ownership".to_owned(),
            });
        }
        return Ok(config.visibility);
    }

    Err(CollectorError::Network {
        code: "hf_inspect_target_failed",
        message: format!(
            "failed to inspect HF {} `{}` (HTTP {}): {}",
            config.target.surface.as_str(),
            config.target.repo_id(),
            resp.status,
            resp.body_text()
        ),
        hint: "verify HF token and target URI".to_owned(),
    })
}

async fn upload_to_hf_bucket(
    config: &HfUploadConfig,
    _plan: &HfUploadPlan,
    _prepared: &[HfPreparedMember],
    _visibility: HfVisibility,
    _hf_token: &str,
    _transport: &Arc<dyn HttpTransport>,
) -> Result<HfDeliveryReceipt, CollectorError> {
    Err(CollectorError::InvalidInput {
        message: format!(
            "live Hugging Face Storage Bucket upload (`hf://buckets/{}/{}`) is not yet supported (official HF Buckets require Xet `/batch` upload)",
            config.target.owner, config.target.name
        ),
        hint: "use `hf://datasets/<owner>/<repo>` for non-LFS trace uploads, `--dry-run` for offline planning, or `prepare --atif` for local export".to_owned(),
    })
}

async fn upload_to_hf_dataset(
    config: &HfUploadConfig,
    plan: &HfUploadPlan,
    prepared: &[HfPreparedMember],
    visibility: HfVisibility,
    hf_token: &str,
    transport: &Arc<dyn HttpTransport>,
) -> Result<HfDeliveryReceipt, CollectorError> {
    let origin = config.hub_origin.trim_end_matches('/');
    let revision = &config.revision;

    // Step 1: Batch preupload LFS metadata check for all members.
    let preupload_url = format!(
        "{origin}/api/datasets/{}/{}/preupload/{revision}",
        config.target.owner, config.target.name
    );
    let preupload_files: Vec<Value> = prepared
        .iter()
        .map(|m| {
            let sample_len = m.bytes.len().min(512);
            json!({
                "path": m.remote_path,
                "size": m.bytes.len(),
                "sample": BASE64_STANDARD.encode(&m.bytes[..sample_len]),
            })
        })
        .collect();
    let preupload_body = serde_json::to_vec(&json!({ "files": preupload_files }))?;
    let mut pre_headers = hf_auth_headers(hf_token);
    pre_headers.insert("Content-Type".to_owned(), "application/json".to_owned());

    let pre_resp = transport
        .send(HttpRequest {
            method: HttpMethod::Post,
            url: preupload_url,
            headers: pre_headers,
            body: HttpBody::Bytes(Bytes::from(preupload_body)),
        })
        .await?;
    ensure_hf_success(&pre_resp, "hf_dataset_preupload_failed")?;

    // Check preupload response for LFS requirements and enforce inline commit size cap
    // (10 MiB per file) so oversized blobs fail explicitly rather than corrupting commits.
    const MAX_INLINE_DATASET_FILE_BYTES: usize = 10 * 1024 * 1024;
    if let Ok(pre_json) = serde_json::from_slice::<Value>(&pre_resp.body)
        && let Some(files) = pre_json.get("files").and_then(Value::as_array)
    {
        for f in files {
            if f.get("uploadMode").and_then(Value::as_str) == Some("lfs") {
                let path = f.get("path").and_then(Value::as_str).unwrap_or("<unknown>");
                return Err(CollectorError::InvalidInput {
                    message: format!(
                        "Hugging Face Dataset preupload requires Git LFS for `{path}`, which is not supported by inline base64 commits"
                    ),
                    hint: "split or trim the trace below 10 MiB, or export locally with `prepare --atif` (Git LFS and HF Bucket Xet `/batch` uploads are not yet supported)".to_owned(),
                });
            }
        }
    }
    for member in prepared {
        if member.bytes.len() > MAX_INLINE_DATASET_FILE_BYTES {
            return Err(CollectorError::InvalidInput {
                message: format!(
                    "member `{}` ({} bytes) exceeds the 10 MiB inline HF Dataset commit limit",
                    member.remote_path,
                    member.bytes.len()
                ),
                hint: "split or trim the trace below 10 MiB, or export locally with `prepare --atif` (Git LFS and HF Bucket Xet `/batch` uploads are not yet supported)".to_owned(),
            });
        }
    }

    // Step 2: Single atomic commit for all members (NDJSON commit payload per HF Hub API).
    let commit_url = format!(
        "{origin}/api/datasets/{}/{}/commit/{revision}{}",
        config.target.owner,
        config.target.name,
        if config.create_pr { "?create_pr=1" } else { "" }
    );
    let mut ndjson = Vec::new();
    let header_line = json!({
        "key": "header",
        "value": {
            "summary": plan.commit_message,
            "description": "Sanitized trace bundle prepared by trace-collector.",
        }
    });
    serde_json::to_writer(&mut ndjson, &header_line)?;
    ndjson.push(b'\n');

    for member in prepared {
        let file_line = json!({
            "key": "file",
            "value": {
                "path": member.remote_path,
                "encoding": "base64",
                "content": BASE64_STANDARD.encode(&member.bytes),
            }
        });
        serde_json::to_writer(&mut ndjson, &file_line)?;
        ndjson.push(b'\n');
    }

    let mut commit_headers = hf_auth_headers(hf_token);
    commit_headers.insert("Content-Type".to_owned(), "application/x-ndjson".to_owned());
    let commit_resp = transport
        .send(HttpRequest {
            method: HttpMethod::Post,
            url: commit_url,
            headers: commit_headers,
            body: HttpBody::Bytes(Bytes::from(ndjson)),
        })
        .await?;
    ensure_hf_success(&commit_resp, "hf_dataset_commit_failed")?;

    let parsed_commit: HfCommitResponse =
        serde_json::from_slice(&commit_resp.body).unwrap_or(HfCommitResponse {
            commit_oid: None,
            pull_request_url: None,
        });

    let uploaded = prepared
        .iter()
        .map(|m| HfUploadedFile {
            member_id: m.member_id.clone(),
            remote_path: m.remote_path.clone(),
            viewer_url: config
                .target
                .viewer_url(&config.hub_origin, &m.remote_path, revision),
            sha256: m.sha256.clone(),
            byte_len: m.bytes.len(),
            strategy: m.strategy.clone(),
            lossless_except_privacy: m.lossless_except_privacy,
        })
        .collect();

    Ok(HfDeliveryReceipt {
        surface: HfSurface::Dataset,
        repo_id: config.target.repo_id(),
        target_key: config.target.target_key(),
        visibility,
        commit_oid: parsed_commit.commit_oid,
        pr_url: parsed_commit.pull_request_url,
        uploaded_files: uploaded,
    })
}

fn hf_auth_headers(hf_token: &str) -> BTreeMap<String, String> {
    let mut headers = BTreeMap::new();
    headers.insert("Authorization".to_owned(), format!("Bearer {hf_token}"));
    headers
}

fn ensure_hf_success(resp: &HttpResponse, code: &'static str) -> Result<(), CollectorError> {
    if (200..300).contains(&resp.status) {
        return Ok(());
    }
    Err(CollectorError::Network {
        code,
        message: format!(
            "Hugging Face Hub returned HTTP {}: {}",
            resp.status,
            resp.body_text()
        ),
        hint: "check HF token permissions, target URI, and Hub status".to_owned(),
    })
}

fn public_hf_consent_error(owner: &str) -> CollectorError {
    CollectorError::SafetyBlock {
        code: "hf_public_consent_required",
        message: format!(
            "refusing to upload to a public Hugging Face destination without explicit consent. \
             Uploads to Hugging Face are attributed to `{owner}` (and the commit author for Datasets) \
             even when trace bodies omit personal names. Public releases cannot be reliably recalled once downloaded."
        ),
        hint: "keep the default private visibility, or pass --allow-public-hf to confirm public release".to_owned(),
    }
}

fn is_safe_hf_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg != "."
        && seg != ".."
        && seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
}
