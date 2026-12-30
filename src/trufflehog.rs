//! Pinned TruffleHog integration for the `standard` credential profile.
//!
//! Per Trace Collective policy:
//! - TruffleHog runs **alongside** mandatory fail-closed Gitleaks in the `standard`
//!   credential profile. It NEVER replaces Gitleaks.
//! - The `core` credential profile explicitly skips TruffleHog and reports
//!   [`TrufflehogScanStatus::Skipped`].
//! - Credential verification is strictly disabled (`--no-verification`) so donated
//!   candidate secrets are never probed against external APIs.
//! - Any missing binary, version mismatch against [`PINNED_VERSION`], scanner error,
//!   verification-enabled finding, or `finding_count > 0` fails closed.

use crate::error::CollectorError;
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Pinned TruffleHog version required by the `standard` credential profile.
pub const PINNED_VERSION: &str = "3.99.9";

/// Policy identifier matching Trace Collector's TruffleHog contract.
pub const POLICY_ID: &str = "tc-trufflehog/1";

/// Deterministic, offline, fail-closed TruffleHog invocation flags.
pub const TRUFFLEHOG_FLAGS: &[&str] = &[
    "--no-update",
    "--no-verification",
    "--no-verification-cache",
    "--no-ignore-tag",
    "--json",
    "--log-level=-1",
    "--concurrency=1",
    "--fail",
    "--fail-on-scan-errors",
    "--results=verified,unverified,unknown,filtered_unverified",
    "--max-decode-depth=5",
    "--detector-timeout=20s",
    "stdin",
];

/// Credential-scanning profile controlling whether pinned TruffleHog runs alongside
/// mandatory Gitleaks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CredentialProfile {
    /// Mandatory Gitleaks only; TruffleHog is explicitly skipped and reported as skipped.
    #[default]
    Core,
    /// Mandatory Gitleaks PLUS pinned fail-closed TruffleHog (`--no-verification`).
    Standard,
}

impl CredentialProfile {
    /// Return the canonical lowercase profile name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Standard => "standard",
        }
    }
}

/// Readiness status of the local TruffleHog binary for `doctor --json`.
#[derive(Debug, Clone, Serialize)]
pub struct TrufflehogStatus {
    pub available: bool,
    pub pinned_version: &'static str,
    pub version_matches: bool,
    pub binary_path: Option<PathBuf>,
    pub version: Option<String>,
    pub required_for_profile: &'static str,
    pub detail: String,
}

/// Outcome of the TruffleHog stage for a given [`CredentialProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrufflehogScanStatus {
    Passed,
    Skipped,
}

/// Summary report emitted by the TruffleHog scanning stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrufflehogScanReport {
    pub profile: CredentialProfile,
    pub status: TrufflehogScanStatus,
    pub policy: String,
    pub pinned_version: String,
    pub binary_path: Option<PathBuf>,
    pub version: Option<String>,
    pub scanned_files: usize,
    pub finding_count: usize,
    pub detector_names: Vec<String>,
    pub detail: String,
}

#[derive(Debug, Deserialize)]
struct RawTrufflehogFinding {
    #[serde(rename = "DetectorName")]
    detector_name: Option<String>,
    #[serde(rename = "Verified")]
    verified: Option<bool>,
}

/// Locate a local `trufflehog` binary and verify whether it matches [`PINNED_VERSION`].
///
/// Search order:
/// 1. `TC_TRUFFLEHOG_BIN` environment variable
/// 2. `trufflehog` on `PATH`
/// 3. Installed versioned binaries under `$HOME/.local/share/mise/installs/trufflehog/*/trufflehog`
#[must_use]
pub fn probe_trufflehog() -> TrufflehogStatus {
    probe_trufflehog_with_bin(None)
}

/// Probe a specific `trufflehog` binary path (or default search order when `None`).
#[must_use]
pub fn probe_trufflehog_with_bin(explicit_bin: Option<&Path>) -> TrufflehogStatus {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(bin) = explicit_bin {
        candidates.push(bin.to_path_buf());
    } else {
        if let Ok(env_bin) = env::var("TC_TRUFFLEHOG_BIN")
            && !env_bin.trim().is_empty()
        {
            candidates.push(PathBuf::from(env_bin));
        }
        candidates.push(PathBuf::from("trufflehog"));
        if let Ok(home) = env::var("HOME") {
            let mise_dir = PathBuf::from(home).join(".local/share/mise/installs/trufflehog");
            if let Ok(entries) = fs::read_dir(&mise_dir) {
                let mut mise_bins: Vec<PathBuf> = entries
                    .filter_map(Result::ok)
                    .map(|e| e.path().join("trufflehog"))
                    .filter(|p| p.is_file())
                    .collect();
                mise_bins.sort();
                mise_bins.reverse();
                candidates.extend(mise_bins);
            }
        }
    }

    let expected_banner = format!("trufflehog {PINNED_VERSION}");
    let ready_detail = format!("ready (pinned {PINNED_VERSION})");
    let mut combined = String::new();
    let mut mismatch_path: Option<PathBuf> = None;
    let mut mismatch_version = String::new();

    for candidate in candidates {
        if let Ok(output) = Command::new(&candidate).arg("--version").output()
            && output.status.success()
        {
            combined.clear();
            append_utf8_lossy(&mut combined, &output.stdout);
            append_utf8_lossy(&mut combined, &output.stderr);
            let declared = combined.trim();
            if declared.is_empty() {
                continue;
            }
            let resolved = resolve_executable(&candidate);
            if declared == expected_banner {
                return TrufflehogStatus {
                    available: true,
                    pinned_version: PINNED_VERSION,
                    version_matches: true,
                    binary_path: Some(resolved),
                    version: Some(expected_banner),
                    required_for_profile: "standard",
                    detail: ready_detail,
                };
            }
            if mismatch_path.is_none() {
                mismatch_path = Some(resolved);
                mismatch_version.push_str(declared);
            }
        }
    }

    let mismatch = mismatch_path.map(|path| (path, mismatch_version));

    if let Some((path, found_version)) = mismatch {
        return TrufflehogStatus {
            available: false,
            pinned_version: PINNED_VERSION,
            version_matches: false,
            binary_path: Some(path),
            version: Some(found_version.clone()),
            required_for_profile: "standard",
            detail: format!(
                "version mismatch: found `{found_version}`, expected `trufflehog {PINNED_VERSION}`"
            ),
        };
    }

    TrufflehogStatus {
        available: false,
        pinned_version: PINNED_VERSION,
        version_matches: false,
        binary_path: None,
        version: None,
        required_for_profile: "standard",
        detail: format!(
            "trufflehog binary not found (optional for `core`, required for `standard` profile; expected {PINNED_VERSION})"
        ),
    }
}

fn append_utf8_lossy(buf: &mut String, bytes: &[u8]) {
    for chunk in bytes.utf8_chunks() {
        buf.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            buf.push('\u{FFFD}');
        }
    }
}

/// Execute TruffleHog according to `profile`.
///
/// - [`CredentialProfile::Core`] skips TruffleHog explicitly and returns a report
///   with [`TrufflehogScanStatus::Skipped`].
/// - [`CredentialProfile::Standard`] runs pinned fail-closed TruffleHog across every
///   file in `target_dir`.
///
/// # Errors
/// - [`CollectorError::Environment`] if `standard` is selected and `trufflehog` is missing.
/// - [`CollectorError::SafetyBlock`] if the version does not match [`PINNED_VERSION`],
///   verification was not disabled, the scanner failed, or any finding was detected.
/// - [`CollectorError::Io`] on filesystem traversal/read failure.
pub fn scan_directory_with_profile(
    target_dir: &Path,
    profile: CredentialProfile,
) -> Result<TrufflehogScanReport, CollectorError> {
    scan_directory_with_profile_and_bin(target_dir, profile, None)
}

/// Same as [`scan_directory_with_profile`], allowing an explicit binary override for testing.
///
/// # Errors
/// Returns the same errors as [`scan_directory_with_profile`].
pub fn scan_directory_with_profile_and_bin(
    target_dir: &Path,
    profile: CredentialProfile,
    explicit_bin: Option<&Path>,
) -> Result<TrufflehogScanReport, CollectorError> {
    match profile {
        CredentialProfile::Core => Ok(TrufflehogScanReport {
            profile,
            status: TrufflehogScanStatus::Skipped,
            policy: POLICY_ID.to_owned(),
            pinned_version: PINNED_VERSION.to_owned(),
            binary_path: None,
            version: None,
            scanned_files: 0,
            finding_count: 0,
            detector_names: Vec::new(),
            detail: "skipped explicitly in core credential profile (mandatory Gitleaks still ran)"
                .to_owned(),
        }),
        CredentialProfile::Standard => scan_directory_fail_closed(target_dir, explicit_bin),
    }
}

/// Run pinned fail-closed TruffleHog across every regular file inside `target_dir`.
///
/// # Errors
/// - [`CollectorError::Environment`] if no `trufflehog` binary is installed.
/// - [`CollectorError::SafetyBlock`] on version mismatch, scanner failure, invalid JSON,
///   unexpected `Verified != false`, or any secret finding.
/// - [`CollectorError::Io`] on directory walk or file read errors.
pub fn scan_directory_fail_closed(
    target_dir: &Path,
    explicit_bin: Option<&Path>,
) -> Result<TrufflehogScanReport, CollectorError> {
    let status = probe_trufflehog_with_bin(explicit_bin);
    if !status.available {
        if status.binary_path.is_some() && !status.version_matches {
            return Err(CollectorError::SafetyBlock {
                code: "trufflehog_version_mismatch",
                message: format!(
                    "standard credential profile requires pinned `trufflehog {PINNED_VERSION}` ({})",
                    status.detail
                ),
                hint: format!(
                    "install trufflehog {PINNED_VERSION}, set TC_TRUFFLEHOG_BIN, or use --credential-profile core"
                ),
            });
        }
        return Err(CollectorError::Environment {
            message: format!(
                "standard credential profile requires pinned `trufflehog {PINNED_VERSION}`, which is unavailable"
            ),
            hint: format!(
                "install trufflehog {PINNED_VERSION} (or set TC_TRUFFLEHOG_BIN), or pass --credential-profile core"
            ),
        });
    }

    let Some(bin) = status.binary_path else {
        return Err(CollectorError::Environment {
            message: "trufflehog binary path unavailable after probe".to_owned(),
            hint: "set TC_TRUFFLEHOG_BIN to a pinned trufflehog binary".to_owned(),
        });
    };
    let version = status
        .version
        .unwrap_or_else(|| format!("trufflehog {PINNED_VERSION}"));

    let files = collect_regular_files_sorted(target_dir)?;
    let mut detector_names: BTreeSet<String> = BTreeSet::new();
    let mut total_findings = 0usize;

    for file_path in &files {
        let content = fs::read(file_path).map_err(|e| CollectorError::io(file_path, e))?;
        let findings = scan_bytes_with_binary(&bin, &content)?;
        for name in findings {
            detector_names.insert(name);
            total_findings += 1;
        }
    }

    if total_findings > 0 {
        let names: Vec<String> = detector_names.into_iter().collect();
        return Err(CollectorError::SafetyBlock {
            code: "trufflehog_findings_detected",
            message: format!(
                "standard-profile TruffleHog scan detected {total_findings} secret finding(s) [detectors: {}]; output blocked",
                names.join(", ")
            ),
            hint: "redact or remove the flagged credential before retrying".to_owned(),
        });
    }

    Ok(TrufflehogScanReport {
        profile: CredentialProfile::Standard,
        status: TrufflehogScanStatus::Passed,
        policy: POLICY_ID.to_owned(),
        pinned_version: PINNED_VERSION.to_owned(),
        binary_path: Some(bin),
        version: Some(version),
        scanned_files: files.len(),
        finding_count: 0,
        detector_names: Vec::new(),
        detail: format!("passed ({} file(s) scanned, 0 findings)", files.len()),
    })
}

fn scan_bytes_with_binary(bin: &Path, content: &[u8]) -> Result<Vec<String>, CollectorError> {
    let mut child = Command::new(bin)
        .args(TRUFFLEHOG_FLAGS)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| CollectorError::SafetyBlock {
            code: "trufflehog_exec_failed",
            message: format!("failed to execute TruffleHog scanner: {e}"),
            hint: "run `trace-collector doctor --json` to verify TruffleHog".to_owned(),
        })?;

    // Stream stdin on a scoped thread while draining stdout/stderr so inputs larger
    // than the OS pipe buffer (~64 KiB) can never deadlock.
    let stdin_handle = child.stdin.take();
    let (write_res, output_res) = std::thread::scope(|s| {
        let writer = s.spawn(move || -> std::io::Result<()> {
            if let Some(mut stdin) = stdin_handle {
                stdin.write_all(content)?;
            }
            Ok(())
        });
        let out = child.wait_with_output();
        let wr = match writer.join() {
            Ok(r) => r,
            Err(_) => Err(std::io::Error::other(
                "trufflehog stdin writer thread panicked",
            )),
        };
        (wr, out)
    });

    let output = output_res.map_err(|e| CollectorError::SafetyBlock {
        code: "trufflehog_wait_failed",
        message: format!("failed waiting for TruffleHog scanner: {e}"),
        hint: "verify TruffleHog binary is executable and healthy".to_owned(),
    })?;

    if let Err(e) = write_res
        && e.kind() != std::io::ErrorKind::BrokenPipe
    {
        return Err(CollectorError::SafetyBlock {
            code: "trufflehog_stdin_failed",
            message: format!("failed streaming bytes to TruffleHog stdin: {e}"),
            hint: "verify TruffleHog binary is executable and healthy".to_owned(),
        });
    }

    let exit_code = output.status.code().unwrap_or(-1);
    if exit_code != 0 && exit_code != 183 {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(CollectorError::SafetyBlock {
            code: "trufflehog_scanner_error",
            message: format!("TruffleHog exited with unexpected code {exit_code}: {stderr}"),
            hint: "fail-closed: inspect TruffleHog stderr and verify binary integrity".to_owned(),
        });
    }

    let stdout = String::from_utf8(output.stdout).map_err(|e| CollectorError::SafetyBlock {
        code: "trufflehog_invalid_result",
        message: format!("TruffleHog emitted non-UTF-8 stdout: {e}"),
        hint: "fail-closed: refusing to accept invalid TruffleHog output".to_owned(),
    })?;

    let mut findings = Vec::new();
    for line in stdout.lines().filter(|l| !l.trim().is_empty()) {
        let parsed: RawTrufflehogFinding =
            serde_json::from_str(line).map_err(|e| CollectorError::SafetyBlock {
                code: "trufflehog_invalid_result",
                message: format!("failed to parse TruffleHog NDJSON finding: {e}"),
                hint: "fail-closed: refusing to accept unparseable TruffleHog output".to_owned(),
            })?;
        let Some(name) = parsed.detector_name else {
            return Err(CollectorError::SafetyBlock {
                code: "trufflehog_invalid_result",
                message: "TruffleHog finding missing DetectorName".to_owned(),
                hint: "fail-closed: refusing to accept malformed TruffleHog output".to_owned(),
            });
        };
        if !is_valid_detector_name(&name) {
            return Err(CollectorError::SafetyBlock {
                code: "trufflehog_invalid_result",
                message: format!("TruffleHog emitted invalid DetectorName `{name}`"),
                hint: "fail-closed: refusing to accept malformed TruffleHog output".to_owned(),
            });
        }
        if parsed.verified != Some(false) {
            return Err(CollectorError::SafetyBlock {
                code: "trufflehog_verification_not_disabled",
                message: "TruffleHog reported Verified != false despite --no-verification"
                    .to_owned(),
                hint: "fail-closed: donated credentials must never be verified against live APIs"
                    .to_owned(),
            });
        }
        findings.push(name);
    }

    let has_findings = !findings.is_empty();
    if has_findings != (exit_code == 183) {
        return Err(CollectorError::SafetyBlock {
            code: "trufflehog_invalid_result",
            message: format!(
                "TruffleHog exit code ({exit_code}) disagreed with parsed finding count ({})",
                findings.len()
            ),
            hint: "fail-closed: refusing to accept inconsistent TruffleHog result".to_owned(),
        });
    }

    Ok(findings)
}

fn is_valid_detector_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 100
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn collect_regular_files_sorted(root: &Path) -> Result<Vec<PathBuf>, CollectorError> {
    let mut files = Vec::new();
    collect_recursive(root, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), CollectorError> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| CollectorError::io(dir, e))?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| CollectorError::io(dir, e))?;
    entries.sort();

    for path in entries {
        let meta = fs::symlink_metadata(&path).map_err(|e| CollectorError::io(&path, e))?;
        if meta.file_type().is_symlink() {
            return Err(CollectorError::SafetyBlock {
                code: "symlink_in_scan_dir",
                message: format!("refusing to follow symlink during scan: {}", path.display()),
                hint: "outbound artifact directories must contain only regular files".to_owned(),
            });
        }
        if meta.is_dir() {
            collect_recursive(&path, out)?;
        } else if meta.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

fn resolve_executable(candidate: &Path) -> PathBuf {
    crate::fs_util::resolve_executable(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ExitCode;
    use std::os::unix::fs::PermissionsExt;
    use tempfile::tempdir;

    fn write_mock_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, body).expect("write mock script");
        let mut perms = fs::metadata(&path).expect("metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod +x");
        path
    }

    #[test]
    fn core_profile_skips_trufflehog_explicitly() {
        let dir = tempdir().expect("tempdir");
        fs::write(dir.path().join("clean.jsonl"), "{\"ok\":true}\n").expect("write");

        let report =
            scan_directory_with_profile(dir.path(), CredentialProfile::Core).expect("core skips");
        assert_eq!(report.profile, CredentialProfile::Core);
        assert_eq!(report.status, TrufflehogScanStatus::Skipped);
        assert_eq!(report.finding_count, 0);
        assert!(report.detail.contains("skipped"));
    }

    #[test]
    fn standard_profile_passes_with_pinned_clean_binary() {
        let dir = tempdir().expect("tempdir");
        let scan_dir = dir.path().join("scan");
        fs::create_dir_all(&scan_dir).expect("mkdir");
        fs::write(scan_dir.join("m001.jsonl"), "{\"type\":\"user\"}\n").expect("write");

        let script = write_mock_script(
            dir.path(),
            "fake-trufflehog",
            &format!(
                "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo \"trufflehog {PINNED_VERSION}\"; exit 0; fi\ncat >/dev/null\nexit 0\n"
            ),
        );

        let report = scan_directory_with_profile_and_bin(
            &scan_dir,
            CredentialProfile::Standard,
            Some(&script),
        )
        .expect("standard clean passes");
        assert_eq!(report.status, TrufflehogScanStatus::Passed);
        assert_eq!(report.scanned_files, 1);
        assert_eq!(report.finding_count, 0);
    }

    #[test]
    fn standard_profile_fails_closed_on_finding_version_mismatch_and_verified_true() {
        let dir = tempdir().expect("tempdir");
        let scan_dir = dir.path().join("scan");
        fs::create_dir_all(&scan_dir).expect("mkdir");
        fs::write(scan_dir.join("m001.jsonl"), "secret\n").expect("write");

        // 1. Finding detected (exit 183 + NDJSON with Verified:false)
        let finding_bin = write_mock_script(
            dir.path(),
            "th-finding",
            &format!(
                "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo \"trufflehog {PINNED_VERSION}\"; exit 0; fi\ncat >/dev/null\necho '{{\"DetectorName\":\"GitHub\",\"Verified\":false}}'\nexit 183\n"
            ),
        );
        let err = scan_directory_fail_closed(&scan_dir, Some(&finding_bin))
            .expect_err("must block finding");
        assert_eq!(err.exit_code(), ExitCode::SafetyBlock);
        assert!(err.to_string().contains("trufflehog_findings_detected"));

        // 2. Version mismatch
        let wrong_ver = write_mock_script(
            dir.path(),
            "th-wrong-ver",
            "#!/bin/sh\necho \"trufflehog 3.0.0\"\nexit 0\n",
        );
        let err = scan_directory_fail_closed(&scan_dir, Some(&wrong_ver))
            .expect_err("must reject wrong version");
        assert_eq!(err.exit_code(), ExitCode::SafetyBlock);
        assert!(err.to_string().contains("trufflehog_version_mismatch"));

        // 3. Verified == true (verification not disabled)
        let verified_bin = write_mock_script(
            dir.path(),
            "th-verified",
            &format!(
                "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo \"trufflehog {PINNED_VERSION}\"; exit 0; fi\ncat >/dev/null\necho '{{\"DetectorName\":\"GitHub\",\"Verified\":true}}'\nexit 183\n"
            ),
        );
        let err = scan_directory_fail_closed(&scan_dir, Some(&verified_bin))
            .expect_err("must reject Verified=true");
        assert_eq!(err.exit_code(), ExitCode::SafetyBlock);
        assert!(
            err.to_string()
                .contains("trufflehog_verification_not_disabled")
        );

        // 4. Missing binary
        let missing = dir.path().join("does-not-exist");
        let err = scan_directory_fail_closed(&scan_dir, Some(&missing))
            .expect_err("must fail on missing binary");
        assert_eq!(err.exit_code(), ExitCode::Environment);
    }
}
