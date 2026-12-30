//! Mandatory fail-closed Gitleaks scanner integration.
//!
//! Per Trace Collective policy (`AGENTS.md` and `TC-SPEC-002 §1.4`):
//! - Gitleaks is mandatory on every final outbound artifact and metadata file.
//! - There is NO `--skip-gitleaks` flag, NO donor suppression rule, and
//!   `--ignore-gitleaks-allow` is always passed so untrusted trace content cannot
//!   disable scanning via inline `gitleaks:allow` comments.
//! - Any missing binary, scanner execution error, unparseable report, or
//!   `finding_count > 0` fails closed with [`CollectorError::SafetyBlock`].

use crate::error::CollectorError;
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Result of inspecting the local Gitleaks binary.
#[derive(Debug, Clone, Serialize)]
pub struct GitleaksStatus {
    pub available: bool,
    pub binary_path: Option<PathBuf>,
    pub version: Option<String>,
    pub detail: String,
}

/// Summary of a mandatory Gitleaks scan over a directory of outbound artifacts.
#[derive(Debug, Clone, Serialize)]
pub struct GitleaksScanReport {
    pub binary_path: PathBuf,
    pub version: String,
    pub scanned_dir: PathBuf,
    pub finding_count: usize,
    pub rule_ids: Vec<String>,
}

/// Unforgeable, single-use proof that a staging directory passed a mandatory
/// fail-closed Gitleaks scan with zero findings.
///
/// Compile-time properties:
/// - Intentionally **not `Clone`** and **not `Copy`**: once consumed by an
///   outbound archive emitter, the token cannot be reused for another directory
///   or unscanned file.
/// - All fields (including the private seal) are private to [`crate::gitleaks`],
///   so external modules cannot forge a token with a struct literal; it can only
///   be issued by [`certify_directory_fail_closed`].
/// - Marked `#[must_use]` so a certification result cannot be silently dropped.
///
/// ```compile_fail
/// use trace_collector::gitleaks::ClearedOutboundToken;
/// fn cannot_clone(tok: ClearedOutboundToken) {
///     let _ = tok.clone();
/// }
/// ```
///
/// ```compile_fail
/// use std::path::PathBuf;
/// use trace_collector::gitleaks::{ClearedOutboundToken, GitleaksScanReport};
/// fn cannot_forge(report: GitleaksScanReport, scanned_dir: PathBuf) -> ClearedOutboundToken {
///     ClearedOutboundToken { report, scanned_dir }
/// }
/// ```
#[derive(Debug)]
#[must_use = "ClearedOutboundToken must be consumed by an outbound emitter"]
pub struct ClearedOutboundToken {
    report: GitleaksScanReport,
    scanned_dir: PathBuf,
    _seal: (),
}

impl ClearedOutboundToken {
    /// Inspect the verified Gitleaks scan report without consuming the token.
    #[must_use]
    pub fn report(&self) -> &GitleaksScanReport {
        &self.report
    }

    /// Return the exact staging directory path that this token certifies.
    #[must_use]
    pub fn scanned_dir(&self) -> &Path {
        &self.scanned_dir
    }

    /// Consume the token and return its [`GitleaksScanReport`].
    #[must_use]
    pub fn into_report(self) -> GitleaksScanReport {
        self.report
    }
}

#[derive(Debug, Deserialize)]
struct RawGitleaksFinding {
    #[serde(rename = "RuleID", default)]
    rule_id: String,
}

/// Locate a working `gitleaks` binary and return its status.
///
/// Search order:
/// 1. `TC_GITLEAKS_BIN` environment variable
/// 2. `gitleaks` on `PATH` (verified by executing `gitleaks version`)
/// 3. Installed versioned binary under `$HOME/.local/share/mise/installs/gitleaks/*/gitleaks`
///    (handles mise shim environments where no global version is pinned).
#[must_use]
pub fn probe_gitleaks() -> GitleaksStatus {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(explicit) = env::var("TC_GITLEAKS_BIN")
        && !explicit.trim().is_empty()
    {
        candidates.push(PathBuf::from(explicit));
    }
    candidates.push(PathBuf::from("gitleaks"));

    if let Ok(home) = env::var("HOME") {
        let mise_dir = PathBuf::from(home).join(".local/share/mise/installs/gitleaks");
        if let Ok(entries) = fs::read_dir(&mise_dir) {
            let mut mise_bins: Vec<PathBuf> = entries
                .filter_map(Result::ok)
                .map(|e| e.path().join("gitleaks"))
                .filter(|p| p.is_file())
                .collect();
            mise_bins.sort();
            mise_bins.reverse(); // prefer newest version
            candidates.extend(mise_bins);
        }
    }

    let mut matched: Option<(PathBuf, Vec<u8>)> = None;
    for candidate in candidates {
        if let Ok(output) = Command::new(&candidate).arg("version").output()
            && output.status.success()
        {
            let non_empty = std::str::from_utf8(&output.stdout)
                .map_or(!output.stdout.is_empty(), |s| !s.trim().is_empty());
            if non_empty {
                matched = Some((candidate, output.stdout));
                break;
            }
        }
    }

    if let Some((candidate, stdout)) = matched {
        let version = String::from_utf8_lossy(&stdout).trim().to_owned();
        if !version.is_empty() {
            let resolved = resolve_executable(&candidate);
            return GitleaksStatus {
                available: true,
                binary_path: Some(resolved),
                version: Some(version),
                detail: "ready".to_owned(),
            };
        }
    }

    GitleaksStatus {
        available: false,
        binary_path: None,
        version: None,
        detail: "gitleaks binary not found or failed `gitleaks version`".to_owned(),
    }
}

/// Run mandatory fail-closed Gitleaks scan on every file in `target_dir` and
/// mint an unforgeable single-use [`ClearedOutboundToken`] bound to `target_dir`.
///
/// # Errors
/// - [`CollectorError::Environment`] if no working `gitleaks` binary is installed.
/// - [`CollectorError::SafetyBlock`] if Gitleaks reports any finding (`finding_count > 0`)
///   or fails to complete cleanly.
pub fn certify_directory_fail_closed(
    target_dir: &Path,
) -> Result<ClearedOutboundToken, CollectorError> {
    let status = probe_gitleaks();
    let (Some(bin), Some(version)) = (status.binary_path, status.version) else {
        return Err(CollectorError::Environment {
            message: "mandatory Gitleaks scanner is unavailable".to_owned(),
            hint: "install gitleaks (e.g. `mise use -g gitleaks@8.30.1` or `brew install gitleaks`) or set TC_GITLEAKS_BIN".to_owned(),
        });
    };

    // Reject symlinks or attacker-supplied .gitleaks* config/ignore files inside target_dir.
    verify_scan_dir_clean(target_dir)?;

    let report_file =
        tempfile::NamedTempFile::new().map_err(|e| CollectorError::io(target_dir, e))?;
    let report_path = report_file.path().to_path_buf();

    let output = Command::new(&bin)
        .env_remove("GITLEAKS_CONFIG")
        .env_remove("GITLEAKS_CONFIG_TOML")
        .arg("dir")
        .arg("--no-banner")
        .arg("--no-color")
        .arg("--ignore-gitleaks-allow")
        .arg("--redact=100")
        .arg("--exit-code")
        .arg("1")
        .arg("--report-format")
        .arg("json")
        .arg("--report-path")
        .arg(&report_path)
        .arg(target_dir)
        .output()
        .map_err(|e| CollectorError::SafetyBlock {
            code: "gitleaks_exec_failed",
            message: format!("failed to execute mandatory Gitleaks scanner: {e}"),
            hint: "run `trace-collector doctor` to verify gitleaks installation".to_owned(),
        })?;

    let exit_code = output.status.code().unwrap_or(-1);
    let rule_ids = parse_gitleaks_report(&report_path, exit_code, &output.stderr)?;

    let scanned_dir = target_dir.to_path_buf();
    let report = GitleaksScanReport {
        binary_path: bin,
        version,
        scanned_dir: scanned_dir.clone(),
        finding_count: 0,
        rule_ids,
    };

    Ok(ClearedOutboundToken {
        report,
        scanned_dir,
        _seal: (),
    })
}

/// Run mandatory fail-closed Gitleaks scan on every file in `target_dir`.
///
/// # Errors
/// - [`CollectorError::Environment`] if no working `gitleaks` binary is installed.
/// - [`CollectorError::SafetyBlock`] if Gitleaks reports any finding (`finding_count > 0`)
///   or fails to complete cleanly.
pub fn scan_directory_fail_closed(target_dir: &Path) -> Result<GitleaksScanReport, CollectorError> {
    certify_directory_fail_closed(target_dir).map(ClearedOutboundToken::into_report)
}

/// Parse and validate a mandatory Gitleaks JSON report file fail-closed.
///
/// Requires a readable, non-empty, complete JSON array (including `[]` on exit 0
/// with 0 findings). Missing, 0-byte, malformed, or truncated reports ALWAYS fail
/// closed with [`CollectorError::SafetyBlock`].
fn parse_gitleaks_report(
    report_path: &Path,
    exit_code: i32,
    stderr: &[u8],
) -> Result<Vec<String>, CollectorError> {
    if exit_code != 0 && exit_code != 1 {
        let stderr_str = String::from_utf8_lossy(stderr).trim().to_owned();
        return Err(CollectorError::SafetyBlock {
            code: "gitleaks_scanner_error",
            message: format!("Gitleaks exited with unexpected code {exit_code}: {stderr_str}"),
            hint: "verify gitleaks version >= 8.18 and inspect stderr".to_owned(),
        });
    }

    let report_bytes = fs::read(report_path).map_err(|e| CollectorError::SafetyBlock {
        code: "gitleaks_report_read_error",
        message: format!("failed to read mandatory Gitleaks JSON report: {e}"),
        hint:
            "fail-closed: refusing to emit artifact when Gitleaks report is missing or unreadable"
                .to_owned(),
    })?;

    if report_bytes.iter().all(u8::is_ascii_whitespace) {
        return Err(CollectorError::SafetyBlock {
            code: "gitleaks_report_empty",
            message:
                "mandatory Gitleaks JSON report is empty (0 bytes); refusing to assume 0 findings"
                    .to_owned(),
            hint: "verify Gitleaks wrote a complete JSON report (`[]` when clean)".to_owned(),
        });
    }

    let findings: Vec<RawGitleaksFinding> =
        serde_json::from_slice(&report_bytes).map_err(|e| CollectorError::SafetyBlock {
            code: "gitleaks_report_parse_error",
            message: format!("failed to parse mandatory Gitleaks JSON report: {e}"),
            hint: "fail-closed: refusing to emit artifact without a valid Gitleaks report"
                .to_owned(),
        })?;

    let mut rule_ids: Vec<String> = findings.into_iter().map(|f| f.rule_id).collect();
    rule_ids.sort();
    let finding_count = rule_ids.len();

    if exit_code == 1 || finding_count > 0 {
        let mut unique_rules = rule_ids.clone();
        unique_rules.dedup();
        let rules_label = if unique_rules.is_empty() {
            "unknown".to_owned()
        } else {
            unique_rules.join(", ")
        };
        return Err(CollectorError::SafetyBlock {
            code: "gitleaks_findings_detected",
            message: format!(
                "mandatory final-byte Gitleaks scan detected {finding_count} secret finding(s) [rules: {rules_label}]; output deleted"
            ),
            hint: "redact or remove the flagged secret from the source trace before retrying `prepare`"
                .to_owned(),
        });
    }

    Ok(rule_ids)
}

fn verify_scan_dir_clean(dir: &Path) -> Result<(), CollectorError> {
    let entries = fs::read_dir(dir).map_err(|e| CollectorError::io(dir, e))?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| CollectorError::io(dir, e))?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| CollectorError::io(&path, e))?;
        if meta.file_type().is_symlink() {
            return Err(CollectorError::SafetyBlock {
                code: "gitleaks_symlink_rejected",
                message: format!(
                    "refusing symlink inside outbound scan dir: {}",
                    path.display()
                ),
                hint: "outbound staging directories must contain only regular files".to_owned(),
            });
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && name.to_ascii_lowercase().starts_with(".gitleaks")
        {
            return Err(CollectorError::SafetyBlock {
                code: "gitleaks_override_file_rejected",
                message: format!("refusing .gitleaks* override file inside scan dir: {name}"),
                hint: "donor or trace-supplied Gitleaks config/ignore files are prohibited"
                    .to_owned(),
            });
        }
        if meta.is_dir() {
            verify_scan_dir_clean(&path)?;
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
    use tempfile::tempdir;

    #[test]
    fn gitleaks_rejects_override_config_file_in_staging_dir() {
        if !probe_gitleaks().available {
            return;
        }
        let dir = tempdir().expect("tempdir");
        fs::write(
            dir.path().join(".gitleaks.toml"),
            "[allowlist]\npaths = [\".*\"]\n",
        )
        .expect("write .gitleaks.toml");
        let err = scan_directory_fail_closed(dir.path())
            .expect_err("must reject .gitleaks.toml inside scan directory");
        assert!(matches!(
            err,
            CollectorError::SafetyBlock {
                code: "gitleaks_override_file_rejected",
                ..
            }
        ));
    }

    #[test]
    fn gitleaks_report_parser_fails_closed_on_missing_empty_malformed_and_failed_reports() {
        let dir = tempdir().expect("tempdir");

        // 1. Missing report file on exit 0 -> fail closed
        let missing = dir.path().join("does-not-exist.json");
        let err = parse_gitleaks_report(&missing, 0, b"").expect_err("missing report must fail");
        assert!(matches!(
            err,
            CollectorError::SafetyBlock {
                code: "gitleaks_report_read_error",
                ..
            }
        ));

        // 2. Empty 0-byte report on exit 0 -> fail closed
        let empty = dir.path().join("empty.json");
        fs::write(&empty, b"").expect("write empty");
        let err = parse_gitleaks_report(&empty, 0, b"").expect_err("empty report must fail");
        assert!(matches!(
            err,
            CollectorError::SafetyBlock {
                code: "gitleaks_report_empty",
                ..
            }
        ));

        // 3. Malformed/truncated JSON report on exit 0 -> fail closed
        let bad = dir.path().join("truncated.json");
        fs::write(&bad, b"[{\"RuleID\":\"generic").expect("write bad");
        let err = parse_gitleaks_report(&bad, 0, b"").expect_err("malformed report must fail");
        assert!(matches!(
            err,
            CollectorError::SafetyBlock {
                code: "gitleaks_report_parse_error",
                ..
            }
        ));

        // 4. Unexpected scanner exit code (2) -> fail closed
        let clean = dir.path().join("clean.json");
        fs::write(&clean, b"[]\n").expect("write clean");
        let err = parse_gitleaks_report(&clean, 2, b"boom").expect_err("exit 2 must fail");
        assert!(matches!(
            err,
            CollectorError::SafetyBlock {
                code: "gitleaks_scanner_error",
                ..
            }
        ));

        // 5. Exit code 1 even with empty array -> fail closed
        let err = parse_gitleaks_report(&clean, 1, b"").expect_err("exit 1 must fail");
        assert!(matches!(
            err,
            CollectorError::SafetyBlock {
                code: "gitleaks_findings_detected",
                ..
            }
        ));

        // 6. Valid empty JSON array `[]` on exit 0 -> pass
        let rules = parse_gitleaks_report(&clean, 0, b"").expect("valid empty array passes");
        assert!(rules.is_empty());

        // 7. Valid findings JSON on exit 0 -> fail closed
        let finding = dir.path().join("finding.json");
        fs::write(&finding, b"[{\"RuleID\":\"github-pat\"}]\n").expect("write finding");
        let err = parse_gitleaks_report(&finding, 0, b"").expect_err("findings must fail");
        assert!(matches!(
            err,
            CollectorError::SafetyBlock {
                code: "gitleaks_findings_detected",
                ..
            }
        ));
    }

    #[test]
    fn cleared_outbound_token_is_not_clone_or_copy_and_binds_scanned_dir() {
        use std::marker::PhantomData;

        // Autoref specialization check proving `ClearedOutboundToken` implements
        // neither `Clone` nor `Copy` (verified against positive controls).
        struct Probe<T>(PhantomData<T>);
        trait HasClone: Sized {
            fn probe_clone(self) -> bool {
                true
            }
        }
        impl<T: Clone> HasClone for &Probe<T> {}
        trait NotClone {
            fn probe_clone(&self) -> bool {
                false
            }
        }
        impl<T> NotClone for &Probe<T> {}

        trait HasCopy: Sized {
            fn probe_copy(self) -> bool {
                true
            }
        }
        impl<T: Copy> HasCopy for &Probe<T> {}
        trait NotCopy {
            fn probe_copy(&self) -> bool {
                false
            }
        }
        impl<T> NotCopy for &Probe<T> {}

        assert!((&Probe::<GitleaksScanReport>(PhantomData)).probe_clone());
        assert!(!(&Probe::<GitleaksScanReport>(PhantomData)).probe_copy());
        assert!((&Probe::<u32>(PhantomData)).probe_copy());

        assert!(!(&Probe::<ClearedOutboundToken>(PhantomData)).probe_clone());
        assert!(!(&Probe::<ClearedOutboundToken>(PhantomData)).probe_copy());

        if !probe_gitleaks().available {
            return;
        }

        let dir = tempdir().expect("tempdir");
        fs::write(dir.path().join("clean.txt"), "hello world\n").expect("write clean");
        let token = certify_directory_fail_closed(dir.path()).expect("clean dir certified");
        assert_eq!(token.scanned_dir(), dir.path());
        assert_eq!(token.report().scanned_dir, dir.path());
        assert_eq!(token.report().finding_count, 0);
        let report = token.into_report();
        assert_eq!(report.scanned_dir, dir.path());
        assert_eq!(report.finding_count, 0);
    }
}
