//! BagIt-inspired `envelope-v1` packager (`zstd -3 --long=27`, `envelope.json`,
//! `manifest-sha256.txt`, mandatory fail-closed Gitleaks, atomic promotion).

use crate::atif::render_atif_v2_jsonl;
use crate::error::CollectorError;
use crate::gitleaks::{GitleaksScanReport, scan_directory_fail_closed};
use crate::manifest::{build_client_pipeline_manifest, write_private_sidecar};
use crate::redactor::RedactedTrace;
use crate::trufflehog::{CredentialProfile, TrufflehogScanReport, scan_directory_with_profile};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use uuid::Uuid;

/// Zstandard compression level specified by `TC-SPEC-002 §1.3`.
pub const ZSTD_LEVEL: i32 = 3;
/// Zstandard `windowLog = 27` (128 MiB `--long=27` window) per `TC-SPEC-002 §1.3`.
pub const ZSTD_WINDOW_LOG: u32 = 27;
/// Hard uncompressed ceiling (`2 GiB`) per `TC-SPEC-002 §2.4`.
pub const MAX_UNCOMPRESSED_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Threshold (`10 MiB`) above which expansion ratio `> 100x` is rejected as a decompression bomb.
pub const BOMB_RATIO_THRESHOLD_BYTES: u64 = 10 * 1024 * 1024;
/// Maximum allowed decompression expansion ratio once past [`BOMB_RATIO_THRESHOLD_BYTES`].
pub const MAX_EXPANSION_RATIO: u64 = 100;

/// Options for packaging an `envelope-v1` archive.
#[derive(Debug, Clone, Copy, Default)]
pub struct PackageOptions {
    pub emit_atif: bool,
    pub credential_profile: CredentialProfile,
}

/// Summary returned after atomic materialization of an `envelope-v1` bundle.
#[derive(Debug, Clone, Serialize)]
pub struct PrepareResult {
    pub envelope_id: String,
    pub envelope_canonical_sha256: String,
    pub archive_path: PathBuf,
    pub archive_bytes: u64,
    pub archive_sha256: String,
    pub uncompressed_bytes: u64,
    pub atif_path: Option<PathBuf>,
    pub pipeline_manifest_path: PathBuf,
    pub primary_harness: String,
    pub record_count: usize,
    pub opaque_ciphertext_policy: String,
    pub held_for_review: bool,
    pub omissions: BTreeMap<String, usize>,
    pub detector: String,
    pub gitleaks: GitleaksScanReport,
    pub trufflehog: TrufflehogScanReport,
}

/// Verified member extracted from a frozen `envelope-v1` archive.
#[derive(Debug, Clone)]
pub struct VerifiedMember {
    pub member_id: String,
    pub path: String,
    pub role: String,
    pub harness: String,
    pub source_format: String,
    pub media_type: String,
    pub sha256: String,
    pub uncompressed_bytes: u64,
    pub record_count: usize,
    pub lossless_except_privacy: bool,
    pub disclosed_losses: Vec<String>,
    pub bytes: Vec<u8>,
}

/// Result of verifying an existing `.tc.tar.zst` `envelope-v1` archive offline,
/// including mandatory Gitleaks and credential-profile TruffleHog scans.
#[derive(Debug, Clone)]
pub struct VerifiedEnvelope {
    pub archive_path: PathBuf,
    pub envelope_id: String,
    pub primary_harness: String,
    pub envelope_canonical_sha256: String,
    pub compressed_sha256: String,
    pub compressed_bytes: u64,
    pub uncompressed_bytes: u64,
    pub has_ignored_file_omission: bool,
    pub members: Vec<VerifiedMember>,
    pub gitleaks: GitleaksScanReport,
    pub trufflehog: TrufflehogScanReport,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EnvelopeManifest {
    envelope_id: String,
    envelope_version: u32,
    format: String,
    manifest_sha256_file_digest: String,
    members: Vec<EnvelopeMember>,
    omissions: Vec<CoarseOmission>,
    primary_harness: String,
    privacy_disclosures: PrivacyDisclosures,
    relationships: Vec<serde_json::Value>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrivacyDisclosures {
    completeness_guarantee: String,
    ignored_file_policy: String,
    opaque_ciphertext_policy: String,
    redaction_applied: bool,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CoarseOmission {
    category: String,
    count: usize,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EnvelopeMember {
    disclosed_losses: Vec<String>,
    encoding: String,
    harness: String,
    lossless_except_privacy: bool,
    media_type: String,
    member_id: String,
    path: String,
    record_count: usize,
    role: String,
    sha256: String,
    source_format: String,
    uncompressed_bytes: u64,
}

/// Materialize a redacted trace into an `envelope-v1` `.tc.tar.zst` archive
/// (and optional `.atif.jsonl`) with mandatory fail-closed Gitleaks verification
/// and atomic file promotion.
///
/// # Errors
/// - [`CollectorError::SafetyBlock`] if mandatory Gitleaks finds any secret or fails.
/// - [`CollectorError::Io`] on filesystem or zstd packaging errors.
pub fn package_envelope_v1(
    trace: &RedactedTrace,
    out_dir: &Path,
    opts: PackageOptions,
) -> Result<PrepareResult, CollectorError> {
    fs::create_dir_all(out_dir).map_err(|e| CollectorError::io(out_dir, e))?;

    // Build everything inside a private sibling staging directory so failed/held
    // runs leave zero stale files at the destination.
    let staging = tempfile::tempdir_in(out_dir).map_err(|e| CollectorError::io(out_dir, e))?;
    let stage_root = staging.path();
    let data_dir = stage_root.join("data");
    fs::create_dir_all(&data_dir).map_err(|e| CollectorError::io(&data_dir, e))?;

    let envelope_id = Uuid::new_v4().to_string();

    // 1. Serialize cleared native primary JSONL.
    let mut primary_bytes = Vec::new();
    for rec in &trace.records {
        serde_json::to_writer(&mut primary_bytes, rec)?;
        primary_bytes.push(b'\n');
    }
    let primary_rel = "data/m001-primary.jsonl";
    let primary_stage = stage_root.join(primary_rel);
    fs::write(&primary_stage, &primary_bytes).map_err(|e| CollectorError::io(&primary_stage, e))?;
    let primary_sha = sha256_hex(&primary_bytes);

    let mut members = vec![EnvelopeMember {
        disclosed_losses: Vec::new(),
        encoding: "utf-8".to_owned(),
        harness: trace.harness.as_str().to_owned(),
        lossless_except_privacy: true,
        media_type: "application/x-ndjson".to_owned(),
        member_id: "m001".to_owned(),
        path: primary_rel.to_owned(),
        record_count: trace.records.len(),
        role: "primary_session".to_owned(),
        sha256: primary_sha.clone(),
        source_format: trace.harness.source_format().to_owned(),
        uncompressed_bytes: primary_bytes.len() as u64,
    }];

    // Map of POSIX path -> raw bytes for deterministic BagIt manifest & tar emission.
    let mut data_entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    data_entries.insert(primary_rel.to_owned(), primary_bytes);

    // 2. Optional ATIF v2.0 derivative.
    let mut atif_bytes_opt: Option<Vec<u8>> = None;
    if opts.emit_atif {
        let deriv_dir = data_dir.join("derivatives");
        fs::create_dir_all(&deriv_dir).map_err(|e| CollectorError::io(&deriv_dir, e))?;
        let atif_text = render_atif_v2_jsonl(trace, &envelope_id)?;
        let atif_record_count = atif_text.lines().count();
        let atif_bytes = atif_text.into_bytes();
        let atif_rel = "data/derivatives/m001-atif.jsonl";
        let atif_stage = stage_root.join(atif_rel);
        fs::write(&atif_stage, &atif_bytes).map_err(|e| CollectorError::io(&atif_stage, e))?;
        let atif_sha = sha256_hex(&atif_bytes);

        members.push(EnvelopeMember {
            disclosed_losses: vec!["native_fields_unmapped".to_owned()],
            encoding: "utf-8".to_owned(),
            harness: trace.harness.as_str().to_owned(),
            lossless_except_privacy: false,
            media_type: "application/x-ndjson".to_owned(),
            member_id: "m002".to_owned(),
            path: atif_rel.to_owned(),
            record_count: atif_record_count,
            role: "derivative_atif".to_owned(),
            sha256: atif_sha,
            source_format: "atif-v2.0-jsonl".to_owned(),
            uncompressed_bytes: atif_bytes.len() as u64,
        });
        atif_bytes_opt = Some(atif_bytes.clone());
        data_entries.insert(atif_rel.to_owned(), atif_bytes);
    }

    // 3. Build BagIt-compatible manifest-sha256.txt (sorted by POSIX path).
    let mut manifest_txt = String::new();
    let mut uncompressed_total = 0u64;
    for (rel, bytes) in &data_entries {
        uncompressed_total += bytes.len() as u64;
        manifest_txt.push_str(&format!("{}  {rel}\n", sha256_hex(bytes)));
    }
    let manifest_txt_bytes = manifest_txt.into_bytes();
    let manifest_txt_stage = stage_root.join("manifest-sha256.txt");
    fs::write(&manifest_txt_stage, &manifest_txt_bytes)
        .map_err(|e| CollectorError::io(&manifest_txt_stage, e))?;
    let manifest_txt_digest = sha256_hex(&manifest_txt_bytes);

    // 4. Build canonical envelope.json (sorted keys, compact UTF-8).
    let coarse_omissions: Vec<CoarseOmission> = trace
        .omissions
        .iter()
        .filter(|(_, count)| **count > 0)
        .map(|(cat, count)| CoarseOmission {
            category: cat.clone(),
            count: *count,
        })
        .collect();

    let envelope = EnvelopeManifest {
        envelope_id: envelope_id.clone(),
        envelope_version: 1,
        format: "trace-collective/envelope-v1".to_owned(),
        manifest_sha256_file_digest: manifest_txt_digest,
        members,
        omissions: coarse_omissions,
        primary_harness: trace.harness.as_str().to_owned(),
        privacy_disclosures: PrivacyDisclosures {
            completeness_guarantee: "best_effort_none".to_owned(),
            ignored_file_policy: "redact_and_hold".to_owned(),
            opaque_ciphertext_policy: trace.opaque_ciphertext_policy.as_str().to_owned(),
            redaction_applied: !trace.omissions.is_empty(),
        },
        relationships: Vec::new(),
    };
    let envelope_json_bytes = serde_json::to_vec(&envelope)?;
    let envelope_canonical_sha256 = sha256_hex(&envelope_json_bytes);
    let envelope_stage = stage_root.join("envelope.json");
    fs::write(&envelope_stage, &envelope_json_bytes)
        .map_err(|e| CollectorError::io(&envelope_stage, e))?;

    // 5. Mandatory fail-closed Gitleaks scan on ALL final outbound uncompressed bytes,
    //    followed by profile-selected TruffleHog (standard runs pinned TruffleHog; core
    //    explicitly skips TruffleHog without ever bypassing Gitleaks).
    let gitleaks_report = scan_directory_fail_closed(stage_root)?;
    let trufflehog_report = scan_directory_with_profile(stage_root, opts.credential_profile)?;

    // 6. Write deterministic tar stream compressed with zstd -3 --long=27.
    let tmp_archive_path = out_dir.join(format!(".{envelope_id}.tc.tar.zst.tmp"));
    write_deterministic_tar_zst(
        &tmp_archive_path,
        &envelope_json_bytes,
        &manifest_txt_bytes,
        &data_entries,
    )?;

    let archive_bytes_raw =
        fs::read(&tmp_archive_path).map_err(|e| CollectorError::io(&tmp_archive_path, e))?;
    let archive_sha256 = sha256_hex(&archive_bytes_raw);
    let archive_bytes = archive_bytes_raw.len() as u64;

    // 7. Atomically promote .tc.tar.zst (and optional standalone .atif.jsonl).
    let final_archive_path = out_dir.join(format!("{envelope_id}.tc.tar.zst"));
    fs::rename(&tmp_archive_path, &final_archive_path)
        .map_err(|e| CollectorError::io(&final_archive_path, e))?;

    let atif_path = if let Some(atif_bytes) = atif_bytes_opt {
        let tmp_atif = out_dir.join(format!(".{envelope_id}.atif.jsonl.tmp"));
        let final_atif = out_dir.join(format!("{envelope_id}.atif.jsonl"));
        fs::write(&tmp_atif, &atif_bytes).map_err(|e| CollectorError::io(&tmp_atif, e))?;
        fs::rename(&tmp_atif, &final_atif).map_err(|e| CollectorError::io(&final_atif, e))?;
        Some(final_atif)
    } else {
        None
    };

    // 8. Emit closed-schema private sidecar `tc-client-pipeline-manifest/1` (mode 0600,
    // strictly outside `.tc.tar.zst` and never included in `envelope.json` or HF exports).
    let pipeline_manifest_path = out_dir.join(format!("{envelope_id}.pipeline-manifest.json"));
    let egemma_ran = trace.detector_name.contains("eg2cpu");
    let trufflehog_ran =
        trufflehog_report.status == crate::trufflehog::TrufflehogScanStatus::Passed;
    let client_manifest = build_client_pipeline_manifest(
        &archive_sha256,
        egemma_ran,
        trace.verified_model_revision.as_deref(),
        &gitleaks_report.version,
        trufflehog_ran,
    )?;
    write_private_sidecar(&client_manifest, &pipeline_manifest_path)?;

    Ok(PrepareResult {
        envelope_id,
        envelope_canonical_sha256,
        archive_path: final_archive_path,
        archive_bytes,
        archive_sha256,
        uncompressed_bytes: uncompressed_total
            + manifest_txt_bytes.len() as u64
            + envelope_json_bytes.len() as u64,
        atif_path,
        pipeline_manifest_path,
        primary_harness: trace.harness.as_str().to_owned(),
        record_count: trace.records.len(),
        opaque_ciphertext_policy: trace.opaque_ciphertext_policy.as_str().to_owned(),
        held_for_review: trace.held_for_review,
        omissions: trace.omissions.clone(),
        detector: trace.detector_name.to_owned(),
        gitleaks: gitleaks_report,
        trufflehog: trufflehog_report,
    })
}

/// Inspect, verify, and fail-closed scan an existing `.tc.tar.zst` `envelope-v1` archive.
///
/// Enforces:
/// - Zstd `max_window_log = 27` (128 MiB cap) and decompression-bomb limits
///   (`<= 2 GiB` uncompressed, `<= 100x` expansion past `10 MiB`).
/// - Strict `envelope.json` schema (`trace-collective/envelope-v1`), `manifest-sha256.txt`,
///   and per-member SHA-256 + byte-length integrity.
/// - Mandatory final-byte Gitleaks scan and profile-selected TruffleHog scan on all
///   extracted files (plus optional `extra_metadata_files` such as outbound target metadata).
///
/// # Errors
/// - [`CollectorError::InvalidInput`] if the archive is malformed, truncated, or violates
///   `envelope-v1` integrity rules.
/// - [`CollectorError::SafetyBlock`] if decompression-bomb limits, path safety, Gitleaks,
///   or `standard`-profile TruffleHog blocks the archive.
/// - [`CollectorError::Environment`] if a required scanner binary is missing.
/// - [`CollectorError::Io`] on filesystem errors.
pub fn inspect_envelope_archive(
    archive_path: &Path,
    profile: CredentialProfile,
    extra_metadata_files: &[(&str, &str)],
) -> Result<VerifiedEnvelope, CollectorError> {
    let compressed_bytes_raw =
        fs::read(archive_path).map_err(|e| CollectorError::io(archive_path, e))?;
    let compressed_bytes = compressed_bytes_raw.len() as u64;
    if compressed_bytes == 0 {
        return Err(CollectorError::InvalidInput {
            message: format!("envelope archive is empty: {}", archive_path.display()),
            hint: "pass a valid `.tc.tar.zst` archive produced by `trace-collector prepare`"
                .to_owned(),
        });
    }
    let compressed_sha256 = sha256_hex(&compressed_bytes_raw);

    let mut decoder = zstd::stream::read::Decoder::new(compressed_bytes_raw.as_slice())
        .map_err(|e| CollectorError::io(archive_path, e))?;
    decoder
        .window_log_max(ZSTD_WINDOW_LOG)
        .map_err(|e| CollectorError::io(archive_path, e))?;

    let mut tar_bytes = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = decoder
            .read(&mut chunk)
            .map_err(|e| CollectorError::InvalidInput {
                message: format!("failed to decompress zstd archive: {e}"),
                hint: "ensure the file is a valid zstd -3 --long=27 `.tc.tar.zst` archive"
                    .to_owned(),
            })?;
        if n == 0 {
            break;
        }
        let next_total = tar_bytes.len() as u64 + n as u64;
        if next_total > MAX_UNCOMPRESSED_BYTES {
            return Err(CollectorError::SafetyBlock {
                code: "decompression_bomb_limit",
                message: format!(
                    "decompressed archive exceeds hard 2 GiB limit ({next_total} bytes)"
                ),
                hint: "refusing to process oversized archive".to_owned(),
            });
        }
        if next_total > BOMB_RATIO_THRESHOLD_BYTES
            && next_total > compressed_bytes.saturating_mul(MAX_EXPANSION_RATIO)
        {
            return Err(CollectorError::SafetyBlock {
                code: "decompression_bomb_ratio",
                message: format!(
                    "decompressed archive exceeds {MAX_EXPANSION_RATIO}x expansion ratio"
                ),
                hint: "refusing to process suspected decompression bomb".to_owned(),
            });
        }
        tar_bytes.extend_from_slice(&chunk[..n]);
    }

    let mut archive = tar::Archive::new(tar_bytes.as_slice());
    let mut entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let tar_entries = archive
        .entries()
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to read tar stream in envelope: {e}"),
            hint: "pass a valid `.tc.tar.zst` archive produced by `prepare`".to_owned(),
        })?;

    for entry_res in tar_entries {
        let mut entry = entry_res.map_err(|e| CollectorError::InvalidInput {
            message: format!("corrupt tar entry in envelope: {e}"),
            hint: "re-run `prepare` to produce a clean `.tc.tar.zst` archive".to_owned(),
        })?;
        let entry_type = entry.header().entry_type();
        if !entry_type.is_file() {
            return Err(CollectorError::SafetyBlock {
                code: "unsafe_tar_entry_type",
                message: format!("envelope contains non-regular tar entry: {entry_type:?}"),
                hint: "envelope-v1 archives may contain only regular files".to_owned(),
            });
        }
        let rel_path = entry
            .path()
            .map_err(|e| CollectorError::InvalidInput {
                message: format!("invalid tar entry path: {e}"),
                hint: "envelope-v1 paths must be valid UTF-8 POSIX paths".to_owned(),
            })?
            .to_string_lossy()
            .into_owned();
        if !is_allowed_envelope_path(&rel_path) {
            return Err(CollectorError::SafetyBlock {
                code: "unsafe_envelope_path",
                message: format!("envelope contains disallowed path `{rel_path}`"),
                hint: "envelope-v1 allows only envelope.json, manifest-sha256.txt, and data/(derivatives/)?mNNN-*.json(l)".to_owned(),
            });
        }
        let mut buf = Vec::new();
        entry
            .read_to_end(&mut buf)
            .map_err(|e| CollectorError::io(archive_path, e))?;
        if entries.insert(rel_path.clone(), buf).is_some() {
            return Err(CollectorError::InvalidInput {
                message: format!("duplicate tar entry `{rel_path}` in envelope"),
                hint: "re-run `prepare` to produce a valid envelope".to_owned(),
            });
        }
    }

    let envelope_json_bytes =
        entries
            .get("envelope.json")
            .ok_or_else(|| CollectorError::InvalidInput {
                message: "envelope archive is missing `envelope.json`".to_owned(),
                hint: "pass a valid `envelope-v1` archive".to_owned(),
            })?;
    let manifest_txt_bytes =
        entries
            .get("manifest-sha256.txt")
            .ok_or_else(|| CollectorError::InvalidInput {
                message: "envelope archive is missing `manifest-sha256.txt`".to_owned(),
                hint: "pass a valid `envelope-v1` archive".to_owned(),
            })?;

    let manifest: EnvelopeManifest =
        serde_json::from_slice(envelope_json_bytes).map_err(|e| CollectorError::InvalidInput {
            message: format!("invalid `envelope.json` schema: {e}"),
            hint: "ensure archive conforms to `trace-collective/envelope-v1`".to_owned(),
        })?;
    if manifest.format != "trace-collective/envelope-v1" || manifest.envelope_version != 1 {
        return Err(CollectorError::InvalidInput {
            message: format!(
                "unsupported envelope format `{}` v{}",
                manifest.format, manifest.envelope_version
            ),
            hint: "expected `trace-collective/envelope-v1` version 1".to_owned(),
        });
    }

    let actual_manifest_digest = sha256_hex(manifest_txt_bytes);
    if actual_manifest_digest != manifest.manifest_sha256_file_digest {
        return Err(CollectorError::SafetyBlock {
            code: "manifest_digest_mismatch",
            message: "manifest-sha256.txt digest does not match envelope.json".to_owned(),
            hint: "archive appears tampered or corrupted; re-run `prepare`".to_owned(),
        });
    }

    let canonical_json = serde_json::to_vec(&manifest)?;
    let envelope_canonical_sha256 = sha256_hex(&canonical_json);

    // Reject any unreferenced extra tar entries beyond envelope.json, manifest-sha256.txt, and declared members.
    if entries.len() != manifest.members.len() + 2 {
        return Err(CollectorError::SafetyBlock {
            code: "unreferenced_tar_entries",
            message: format!(
                "archive contains {} entries, expected {} (envelope.json + manifest-sha256.txt + {} declared members)",
                entries.len(),
                manifest.members.len() + 2,
                manifest.members.len()
            ),
            hint: "archive contains undeclared files; re-run `prepare`".to_owned(),
        });
    }

    let mut verified_members = Vec::with_capacity(manifest.members.len());
    let mut uncompressed_total = envelope_json_bytes.len() as u64 + manifest_txt_bytes.len() as u64;

    for member in manifest.members {
        let bytes = entries
            .get(&member.path)
            .ok_or_else(|| CollectorError::InvalidInput {
                message: format!("envelope member missing from tar: `{}`", member.path),
                hint: "re-run `prepare` to produce a complete archive".to_owned(),
            })?;
        let actual_sha = sha256_hex(bytes);
        if actual_sha != member.sha256 || bytes.len() as u64 != member.uncompressed_bytes {
            return Err(CollectorError::SafetyBlock {
                code: "member_digest_mismatch",
                message: format!(
                    "member `{}` failed SHA-256 or byte-length verification",
                    member.path
                ),
                hint: "archive appears tampered or corrupted; re-run `prepare`".to_owned(),
            });
        }
        uncompressed_total += member.uncompressed_bytes;
        verified_members.push(VerifiedMember {
            member_id: member.member_id,
            path: member.path,
            role: member.role,
            harness: member.harness,
            source_format: member.source_format,
            media_type: member.media_type,
            sha256: member.sha256,
            uncompressed_bytes: member.uncompressed_bytes,
            record_count: member.record_count,
            lossless_except_privacy: member.lossless_except_privacy,
            disclosed_losses: member.disclosed_losses,
            bytes: bytes.clone(),
        });
    }

    // Stage extracted envelope bytes + outbound metadata in a private temp dir and run
    // mandatory fail-closed Gitleaks (+ profile TruffleHog).
    let scan_stage = tempfile::tempdir().map_err(|e| CollectorError::io(archive_path, e))?;
    for (rel_path, bytes) in &entries {
        let dest = scan_stage.path().join(rel_path);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| CollectorError::io(parent, e))?;
        }
        fs::write(&dest, bytes).map_err(|e| CollectorError::io(&dest, e))?;
    }
    for (idx, (label, content)) in extra_metadata_files.iter().enumerate() {
        let safe_name = format!("__outbound_meta_{idx}_{label}.txt");
        let dest = scan_stage.path().join(safe_name);
        fs::write(&dest, content.as_bytes()).map_err(|e| CollectorError::io(&dest, e))?;
    }

    let gitleaks = scan_directory_fail_closed(scan_stage.path())?;
    let trufflehog = scan_directory_with_profile(scan_stage.path(), profile)?;

    let has_ignored_file_omission = manifest
        .omissions
        .iter()
        .any(|o| o.category == "ignored_file" && o.count > 0);

    Ok(VerifiedEnvelope {
        archive_path: archive_path.to_path_buf(),
        envelope_id: manifest.envelope_id,
        primary_harness: manifest.primary_harness,
        envelope_canonical_sha256,
        compressed_sha256,
        compressed_bytes,
        uncompressed_bytes: uncompressed_total,
        has_ignored_file_omission,
        members: verified_members,
        gitleaks,
        trufflehog,
    })
}

fn is_allowed_envelope_path(rel_path: &str) -> bool {
    if rel_path == "envelope.json" || rel_path == "manifest-sha256.txt" {
        return true;
    }
    if rel_path.contains("..") || rel_path.starts_with('/') || rel_path.contains('\\') {
        return false;
    }
    let Some(rest) = rel_path.strip_prefix("data/") else {
        return false;
    };
    let file_part = rest.strip_prefix("derivatives/").unwrap_or(rest);
    if file_part.contains('/') {
        return false;
    }
    let Some(stem) = file_part
        .strip_suffix(".jsonl")
        .or_else(|| file_part.strip_suffix(".json"))
    else {
        return false;
    };
    let bytes = stem.as_bytes();
    bytes.len() >= 6
        && bytes[0] == b'm'
        && bytes[1].is_ascii_digit()
        && bytes[2].is_ascii_digit()
        && bytes[3].is_ascii_digit()
        && bytes[4] == b'-'
        && bytes[5..]
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
}

fn write_deterministic_tar_zst(
    out_path: &Path,
    envelope_json: &[u8],
    manifest_txt: &[u8],
    data_entries: &BTreeMap<String, Vec<u8>>,
) -> Result<(), CollectorError> {
    let file = File::create(out_path).map_err(|e| CollectorError::io(out_path, e))?;
    let mut encoder = zstd::stream::write::Encoder::new(file, ZSTD_LEVEL)
        .map_err(|e| CollectorError::io(out_path, e))?;
    encoder
        .window_log(ZSTD_WINDOW_LOG)
        .map_err(|e| CollectorError::io(out_path, e))?;
    encoder
        .include_checksum(true)
        .map_err(|e| CollectorError::io(out_path, e))?;

    {
        let mut tar_builder = tar::Builder::new(&mut encoder);
        tar_builder.mode(tar::HeaderMode::Deterministic);

        append_tar_file(&mut tar_builder, "envelope.json", envelope_json, out_path)?;
        append_tar_file(
            &mut tar_builder,
            "manifest-sha256.txt",
            manifest_txt,
            out_path,
        )?;
        for (rel_path, bytes) in data_entries {
            append_tar_file(&mut tar_builder, rel_path, bytes, out_path)?;
        }
        tar_builder
            .finish()
            .map_err(|e| CollectorError::io(out_path, e))?;
    }

    let mut file = encoder
        .finish()
        .map_err(|e| CollectorError::io(out_path, e))?;
    file.flush().map_err(|e| CollectorError::io(out_path, e))?;
    Ok(())
}

fn append_tar_file<W: Write>(
    builder: &mut tar::Builder<W>,
    rel_path: &str,
    bytes: &[u8],
    err_path: &Path,
) -> Result<(), CollectorError> {
    let mut header = tar::Header::new_gnu();
    header.set_size(bytes.len() as u64);
    header.set_mode(0o644);
    header.set_uid(0);
    header.set_gid(0);
    header.set_mtime(0);
    header
        .set_username("")
        .map_err(|e| CollectorError::io(err_path, e))?;
    header
        .set_groupname("")
        .map_err(|e| CollectorError::io(err_path, e))?;
    header.set_cksum();

    builder
        .append_data(&mut header, rel_path, bytes)
        .map_err(|e| CollectorError::io(err_path, e))?;
    Ok(())
}

/// Compute lowercase 64-character hex SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    crate::fs_util::sha256_hex(bytes)
}
