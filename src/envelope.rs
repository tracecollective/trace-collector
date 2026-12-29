//! BagIt-inspired `envelope-v1` packager (`zstd -3 --long=27`, `envelope.json`,
//! `manifest-sha256.txt`, mandatory fail-closed Gitleaks, atomic promotion).

use crate::atif::render_atif_v2_jsonl;
use crate::error::CollectorError;
use crate::gitleaks::{
    ClearedOutboundToken, GitleaksScanReport, certify_directory_fail_closed,
    scan_directory_fail_closed,
};
use crate::manifest::{build_client_pipeline_manifest, write_private_sidecar};
use crate::redactor::RedactedTrace;
use crate::trufflehog::{CredentialProfile, TrufflehogScanReport, scan_directory_with_profile};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use uuid::Uuid;

/// Streaming I/O buffer size (`128 KiB`) for single-pass staging and packaging.
const STREAM_BUF_CAPACITY: usize = 128 * 1024;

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

    // 1. Stream cleared native primary JSONL directly to staging while computing
    //    its exact byte length and SHA-256 in one pass (zero full-trace RAM buffer).
    let primary_rel = "data/m001-primary.jsonl";
    let primary_stage = stage_root.join(primary_rel);
    let (primary_len, primary_sha) = {
        let file =
            File::create(&primary_stage).map_err(|e| CollectorError::io(&primary_stage, e))?;
        let mut buf_writer =
            BufWriter::with_capacity(STREAM_BUF_CAPACITY, HashingWriter::new(file));
        for rec in &trace.records {
            serde_json::to_writer(&mut buf_writer, rec)?;
            buf_writer
                .write_all(b"\n")
                .map_err(|e| CollectorError::io(&primary_stage, e))?;
        }
        let hashing_writer = buf_writer
            .into_inner()
            .map_err(|e| CollectorError::io(&primary_stage, e.into_error()))?;
        let (_file, len, sha) = hashing_writer
            .finish_digest()
            .map_err(|e| CollectorError::io(&primary_stage, e))?;
        (len, sha)
    };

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
        uncompressed_bytes: primary_len,
    }];

    // Map of POSIX rel_path -> (staged file path, uncompressed_bytes, sha256)
    // for deterministic BagIt manifest & single-pass streaming tar emission.
    let mut data_entries: BTreeMap<String, (PathBuf, u64, String)> = BTreeMap::new();
    data_entries.insert(
        primary_rel.to_owned(),
        (primary_stage, primary_len, primary_sha),
    );

    // 2. Optional ATIF v2.0 derivative (staged once and dropped from RAM before scanning/packing).
    let mut atif_stage_opt: Option<(PathBuf, String)> = None;
    if opts.emit_atif {
        let deriv_dir = data_dir.join("derivatives");
        fs::create_dir_all(&deriv_dir).map_err(|e| CollectorError::io(&deriv_dir, e))?;
        let atif_text = render_atif_v2_jsonl(trace, &envelope_id)?;
        let atif_record_count = atif_text.lines().count();
        let atif_rel = "data/derivatives/m001-atif.jsonl";
        let atif_stage = stage_root.join(atif_rel);
        let (atif_len, atif_sha) = write_staged_bytes_hashed(&atif_stage, atif_text.as_bytes())?;
        drop(atif_text);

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
            sha256: atif_sha.clone(),
            source_format: "atif-v2.0-jsonl".to_owned(),
            uncompressed_bytes: atif_len,
        });
        atif_stage_opt = Some((atif_stage.clone(), atif_sha.clone()));
        data_entries.insert(atif_rel.to_owned(), (atif_stage, atif_len, atif_sha));
    }

    // 3. Build BagIt-compatible manifest-sha256.txt (sorted by POSIX path).
    let mut manifest_txt = String::with_capacity(data_entries.len() * 96);
    let mut uncompressed_total = 0u64;
    for (rel, (_staged_path, len, sha)) in &data_entries {
        uncompressed_total += *len;
        let _ = writeln!(&mut manifest_txt, "{sha}  {rel}");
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

    // 5. Mandatory fail-closed Gitleaks certification on ALL final outbound uncompressed bytes,
    //    minting a single-use unforgeable `ClearedOutboundToken` bound to `stage_root`, followed
    //    by profile-selected TruffleHog (standard runs pinned TruffleHog; core explicitly skips
    //    TruffleHog without ever bypassing Gitleaks).
    let cleared_token = certify_directory_fail_closed(stage_root)?;
    let trufflehog_report = scan_directory_with_profile(stage_root, opts.credential_profile)?;

    // 6. Stream deterministic tar -> zstd -3 --long=27 -> sha256 -> File in one pass,
    //    consuming `cleared_token` by value after verifying its `stage_root` binding.
    let tmp_archive_path = out_dir.join(format!(".{envelope_id}.tc.tar.zst.tmp"));
    let mut tmp_archive_guard = TempFileGuard::new(tmp_archive_path.clone());
    let (archive_bytes, archive_sha256, gitleaks_report) = write_deterministic_tar_zst(
        stage_root,
        &tmp_archive_path,
        &envelope_json_bytes,
        &manifest_txt_bytes,
        &data_entries,
        cleared_token,
    )?;

    // Stage optional standalone `.atif.jsonl.tmp` from the Gitleaks-certified staged file
    // before promoting either file so I/O failures leave zero partial final artifacts.
    let tmp_atif_pair = if let Some((atif_stage, atif_sha)) = atif_stage_opt {
        let tmp_atif = out_dir.join(format!(".{envelope_id}.atif.jsonl.tmp"));
        let final_atif = out_dir.join(format!("{envelope_id}.atif.jsonl"));
        let tmp_atif_guard = TempFileGuard::new(tmp_atif.clone());
        copy_file_streaming_verified(&atif_stage, &tmp_atif, &atif_sha)?;
        Some((tmp_atif, final_atif, tmp_atif_guard))
    } else {
        None
    };

    // 7. Atomically promote .tc.tar.zst (and optional standalone .atif.jsonl).
    let final_archive_path = out_dir.join(format!("{envelope_id}.tc.tar.zst"));
    fs::rename(&tmp_archive_path, &final_archive_path)
        .map_err(|e| CollectorError::io(&final_archive_path, e))?;
    tmp_archive_guard.disarm();

    let atif_path = if let Some((tmp_atif, final_atif, mut tmp_atif_guard)) = tmp_atif_pair {
        fs::rename(&tmp_atif, &final_atif).map_err(|e| CollectorError::io(&final_atif, e))?;
        tmp_atif_guard.disarm();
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

    let mut reader = BufReader::with_capacity(64 * 1024, decoder);
    let mut tar_bytes = Vec::new();
    loop {
        use std::io::BufRead as _;
        let chunk = reader
            .fill_buf()
            .map_err(|e| CollectorError::InvalidInput {
                message: format!("failed to decompress zstd archive: {e}"),
                hint: "ensure the file is a valid zstd -3 --long=27 `.tc.tar.zst` archive"
                    .to_owned(),
            })?;
        if chunk.is_empty() {
            break;
        }
        let n = chunk.len();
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
        tar_bytes.extend_from_slice(chunk);
        reader.consume(n);
    }

    let mut archive = tar::Archive::new(tar_bytes.as_slice());
    let mut entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let tar_entries = archive
        .entries()
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to read tar stream in envelope: {e}"),
            hint: "pass a valid `.tc.tar.zst` archive produced by `prepare`".to_owned(),
        })?;

    let mut entry_buf = Vec::new();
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
        entry_buf.clear();
        entry
            .read_to_end(&mut entry_buf)
            .map_err(|e| CollectorError::io(archive_path, e))?;
        if entries
            .insert(rel_path.clone(), std::mem::take(&mut entry_buf))
            .is_some()
        {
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
    let mut meta_name = String::with_capacity(48);
    for (idx, (label, content)) in extra_metadata_files.iter().enumerate() {
        meta_name.clear();
        let _ = write!(&mut meta_name, "__outbound_meta_{idx}_{label}.txt");
        let dest = scan_stage.path().join(&meta_name);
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

struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
    bytes_written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes_written: 0,
        }
    }

    fn finish_digest(mut self) -> io::Result<(W, u64, String)> {
        self.inner.flush()?;
        let digest = self.hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            let _ = write!(&mut hex, "{b:02x}");
        }
        Ok((self.inner, self.bytes_written, hex))
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.bytes_written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

fn write_staged_bytes_hashed(dest: &Path, bytes: &[u8]) -> Result<(u64, String), CollectorError> {
    let file = File::create(dest).map_err(|e| CollectorError::io(dest, e))?;
    let mut writer = HashingWriter::new(BufWriter::with_capacity(STREAM_BUF_CAPACITY, file));
    writer
        .write_all(bytes)
        .map_err(|e| CollectorError::io(dest, e))?;
    let (_buf_writer, len, sha) = writer
        .finish_digest()
        .map_err(|e| CollectorError::io(dest, e))?;
    Ok((len, sha))
}

struct HashingReader<R> {
    inner: R,
    hasher: Sha256,
}

impl<R> HashingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    fn finish_digest(self) -> String {
        let digest = self.hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            let _ = write!(&mut hex, "{b:02x}");
        }
        hex
    }
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
}

fn open_verified_staged_file(
    stage_root: &Path,
    rel_path: &str,
    staged_path: &Path,
) -> Result<File, CollectorError> {
    if !is_allowed_envelope_path(rel_path) || staged_path != stage_root.join(rel_path) {
        return Err(CollectorError::SafetyBlock {
            code: "gitleaks_unstaged_member_rejected",
            message: format!(
                "refusing to emit archive member `{rel_path}` outside certified staging directory"
            ),
            hint: "all outbound members must reside at their exact path inside the Gitleaks-certified staging directory"
                .to_owned(),
        });
    }
    let meta = fs::symlink_metadata(staged_path).map_err(|e| CollectorError::io(staged_path, e))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(CollectorError::SafetyBlock {
            code: "gitleaks_symlink_rejected",
            message: format!(
                "refusing non-regular staged outbound file `{}`",
                staged_path.display()
            ),
            hint: "staged outbound artifacts must remain regular files".to_owned(),
        });
    }
    File::open(staged_path).map_err(|e| CollectorError::io(staged_path, e))
}

fn copy_file_streaming_verified(
    src: &Path,
    dest: &Path,
    expected_sha: &str,
) -> Result<(), CollectorError> {
    let meta = fs::symlink_metadata(src).map_err(|e| CollectorError::io(src, e))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(CollectorError::SafetyBlock {
            code: "gitleaks_symlink_rejected",
            message: format!("refusing non-regular staged file `{}`", src.display()),
            hint: "staged outbound artifacts must remain regular files".to_owned(),
        });
    }
    let in_file = File::open(src).map_err(|e| CollectorError::io(src, e))?;
    let out_file = File::create(dest).map_err(|e| CollectorError::io(dest, e))?;
    let mut reader = HashingReader::new(BufReader::with_capacity(STREAM_BUF_CAPACITY, in_file));
    let mut writer = BufWriter::with_capacity(STREAM_BUF_CAPACITY, out_file);
    io::copy(&mut reader, &mut writer).map_err(|e| CollectorError::io(dest, e))?;
    writer.flush().map_err(|e| CollectorError::io(dest, e))?;
    let actual_sha = reader.finish_digest();
    if actual_sha != expected_sha {
        return Err(CollectorError::SafetyBlock {
            code: "staged_member_digest_mismatch",
            message: format!(
                "staged file `{}` changed after Gitleaks certification",
                src.display()
            ),
            hint: "refusing to promote modified staging artifact; re-run `prepare`".to_owned(),
        });
    }
    Ok(())
}

fn write_deterministic_tar_zst(
    stage_root: &Path,
    out_path: &Path,
    envelope_json: &[u8],
    manifest_txt: &[u8],
    data_entries: &BTreeMap<String, (PathBuf, u64, String)>,
    cleared_token: ClearedOutboundToken,
) -> Result<(u64, String, GitleaksScanReport), CollectorError> {
    if cleared_token.scanned_dir() != stage_root {
        return Err(CollectorError::SafetyBlock {
            code: "gitleaks_token_dir_mismatch",
            message: format!(
                "ClearedOutboundToken certifies `{}` but outbound emitter received `{}`",
                cleared_token.scanned_dir().display(),
                stage_root.display()
            ),
            hint: "every outbound archive must consume a ClearedOutboundToken minted for its exact staging directory"
                .to_owned(),
        });
    }
    for (rel_path, (staged_path, _, _)) in data_entries {
        if !is_allowed_envelope_path(rel_path) || *staged_path != stage_root.join(rel_path) {
            return Err(CollectorError::SafetyBlock {
                code: "gitleaks_unstaged_member_rejected",
                message: format!(
                    "refusing to emit archive member `{rel_path}` outside certified staging directory"
                ),
                hint: "all outbound members must reside inside the Gitleaks-certified staging directory"
                    .to_owned(),
            });
        }
    }

    let expected_envelope_sha = sha256_hex(envelope_json);
    let expected_manifest_sha = sha256_hex(manifest_txt);

    let mut out_guard = TempFileGuard::new(out_path.to_path_buf());
    let file = File::create(out_path).map_err(|e| CollectorError::io(out_path, e))?;
    let hashing_writer = HashingWriter::new(BufWriter::with_capacity(STREAM_BUF_CAPACITY, file));
    let mut encoder = zstd::stream::write::Encoder::new(hashing_writer, ZSTD_LEVEL)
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

        for (rel_path, expected_len, expected_sha) in [
            (
                "envelope.json",
                envelope_json.len() as u64,
                expected_envelope_sha.as_str(),
            ),
            (
                "manifest-sha256.txt",
                manifest_txt.len() as u64,
                expected_manifest_sha.as_str(),
            ),
        ] {
            let staged_path = stage_root.join(rel_path);
            let staged_file = open_verified_staged_file(stage_root, rel_path, &staged_path)?;
            let mut reader =
                HashingReader::new(BufReader::with_capacity(STREAM_BUF_CAPACITY, staged_file));
            append_tar_reader(
                &mut tar_builder,
                rel_path,
                expected_len,
                &mut reader,
                out_path,
            )?;
            let actual_sha = reader.finish_digest();
            if actual_sha != expected_sha {
                return Err(CollectorError::SafetyBlock {
                    code: "staged_member_digest_mismatch",
                    message: format!(
                        "staged metadata `{rel_path}` changed after Gitleaks certification"
                    ),
                    hint: "refusing to emit modified staging artifact; re-run `prepare`".to_owned(),
                });
            }
        }
        for (rel_path, (staged_path, expected_len, expected_sha)) in data_entries {
            let staged_file = open_verified_staged_file(stage_root, rel_path, staged_path)?;
            let mut reader =
                HashingReader::new(BufReader::with_capacity(STREAM_BUF_CAPACITY, staged_file));
            append_tar_reader(
                &mut tar_builder,
                rel_path,
                *expected_len,
                &mut reader,
                out_path,
            )?;
            let actual_sha = reader.finish_digest();
            if actual_sha != *expected_sha {
                return Err(CollectorError::SafetyBlock {
                    code: "staged_member_digest_mismatch",
                    message: format!(
                        "staged member `{rel_path}` changed after Gitleaks certification"
                    ),
                    hint: "refusing to emit modified staging artifact; re-run `prepare`".to_owned(),
                });
            }
        }
        tar_builder
            .finish()
            .map_err(|e| CollectorError::io(out_path, e))?;
    }

    let hashing_writer = encoder
        .finish()
        .map_err(|e| CollectorError::io(out_path, e))?;
    let (mut buf_writer, archive_bytes, archive_sha256) = hashing_writer
        .finish_digest()
        .map_err(|e| CollectorError::io(out_path, e))?;
    buf_writer
        .flush()
        .map_err(|e| CollectorError::io(out_path, e))?;
    out_guard.disarm();

    Ok((archive_bytes, archive_sha256, cleared_token.into_report()))
}

fn append_tar_reader<W: Write, R: Read>(
    builder: &mut tar::Builder<W>,
    rel_path: &str,
    size: u64,
    reader: R,
    err_path: &Path,
) -> Result<(), CollectorError> {
    let mut header = tar::Header::new_gnu();
    header.set_size(size);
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
        .append_data(&mut header, rel_path, reader)
        .map_err(|e| CollectorError::io(err_path, e))?;
    Ok(())
}

/// Compute lowercase 64-character hex SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    crate::fs_util::sha256_hex(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discover::Harness;
    use crate::gitleaks::probe_gitleaks;
    use crate::redactor::OpaqueCiphertextPolicy;
    use tempfile::tempdir;

    #[test]
    fn write_deterministic_tar_zst_rejects_mismatched_cleared_token_dir() {
        if !probe_gitleaks().available {
            return;
        }
        let dir_a = tempdir().expect("tempdir a");
        let dir_b = tempdir().expect("tempdir b");
        let out_dir = tempdir().expect("out dir");
        fs::write(dir_a.path().join("clean.txt"), "safe payload\n").expect("write clean");

        let token = certify_directory_fail_closed(dir_a.path()).expect("certify dir_a");
        let out_archive = out_dir.path().join("must-not-exist.tc.tar.zst");
        let err = write_deterministic_tar_zst(
            dir_b.path(),
            &out_archive,
            b"{}",
            b"",
            &BTreeMap::new(),
            token,
        )
        .expect_err("mismatched stage_root must fail closed");

        assert!(matches!(
            err,
            CollectorError::SafetyBlock {
                code: "gitleaks_token_dir_mismatch",
                ..
            }
        ));
        assert!(
            !out_archive.exists(),
            "no archive bytes may be written when token dir mismatches"
        );
    }

    #[test]
    fn streaming_packager_sha256_matches_disk_and_inspect_round_trips() {
        if !probe_gitleaks().available {
            return;
        }
        let dir = tempdir().expect("tempdir");
        let out_dir = dir.path().join("out");

        let trace = RedactedTrace {
            harness: Harness::ClaudeCode,
            records: vec![
                serde_json::json!({
                    "type": "user",
                    "message": { "role": "user", "content": "Explain streaming compression." }
                }),
                serde_json::json!({
                    "type": "assistant",
                    "message": { "role": "assistant", "content": "Stream tar directly into zstd and sha256." }
                }),
            ],
            per_record_modifications: vec![BTreeMap::new(), BTreeMap::new()],
            omissions: BTreeMap::new(),
            held_for_review: false,
            opaque_ciphertext_policy: OpaqueCiphertextPolicy::Omit,
            detector_name: "rules-only-test",
            verified_model_revision: None,
            scanned_string_leaves: 2,
        };

        let result = package_envelope_v1(
            &trace,
            &out_dir,
            PackageOptions {
                emit_atif: true,
                credential_profile: CredentialProfile::Core,
            },
        )
        .expect("package envelope-v1");

        // Verify streamed archive SHA-256 and byte length match on-disk bytes exactly.
        let disk_bytes = fs::read(&result.archive_path).expect("read finalized archive");
        assert_eq!(disk_bytes.len() as u64, result.archive_bytes);
        assert_eq!(sha256_hex(&disk_bytes), result.archive_sha256);

        // Verify zero leftover `.tmp` files in out_dir.
        let leftover_tmps: Vec<_> = fs::read_dir(&out_dir)
            .expect("read out_dir")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(
            leftover_tmps.is_empty(),
            "no temporary files should remain: {leftover_tmps:?}"
        );

        // Verify inspect_envelope_archive round-trips cleanly.
        let verified = inspect_envelope_archive(&result.archive_path, CredentialProfile::Core, &[])
            .expect("inspect_envelope_archive round-trip");
        assert_eq!(verified.envelope_id, result.envelope_id);
        assert_eq!(verified.compressed_sha256, result.archive_sha256);
        assert_eq!(verified.compressed_bytes, result.archive_bytes);
        assert_eq!(verified.uncompressed_bytes, result.uncompressed_bytes);
        assert_eq!(verified.members.len(), 2);
        assert_eq!(verified.gitleaks.finding_count, 0);

        // Standalone ATIF file matches the ATIF member inside the archive byte-for-byte.
        let atif_path = result.atif_path.expect("standalone atif path");
        let standalone_atif = fs::read(&atif_path).expect("read standalone atif");
        let archive_atif = verified
            .members
            .iter()
            .find(|m| m.path == "data/derivatives/m001-atif.jsonl")
            .expect("atif member");
        assert_eq!(standalone_atif, archive_atif.bytes);
    }
}
