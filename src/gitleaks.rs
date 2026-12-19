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

    for candidate in candidates {
        if let Ok(output) = Command::new(&candidate).arg("version").output()
            && output.status.success()
        {
            let version = String::from_utf8_lossy(&output.stdout).trim().to_owned();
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
    }

    GitleaksStatus {
        available: false,
        binary_path: None,
        version: None,
        detail: "gitleaks binary not found or failed `gitleaks version`".to_owned(),
    }
}

/// Run mandatory fail-closed Gitleaks scan on every file in `target_dir`.
///
/// # Errors
/// - [`CollectorError::Environment`] if no working `gitleaks` binary is installed.
/// - [`CollectorError::SafetyBlock`] if Gitleaks reports any finding (`finding_count > 0`)
///   or fails to complete cleanly.
pub fn scan_directory_fail_closed(target_dir: &Path) -> Result<GitleaksScanReport, CollectorError> {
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
    if exit_code != 0 && exit_code != 1 {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(CollectorError::SafetyBlock {
            code: "gitleaks_scanner_error",
            message: format!("Gitleaks exited with unexpected code {exit_code}: {stderr}"),
            hint: "verify gitleaks version >= 8.18 and inspect stderr".to_owned(),
        });
    }

    let report_bytes = fs::read(&report_path).unwrap_or_default();
    let findings: Vec<RawGitleaksFinding> = if report_bytes.is_empty() {
        Vec::new()
    } else {
        serde_json::from_slice(&report_bytes).map_err(|e| CollectorError::SafetyBlock {
            code: "gitleaks_report_parse_error",
            message: format!("failed to parse mandatory Gitleaks JSON report: {e}"),
            hint: "fail-closed: refusing to emit artifact without a valid Gitleaks report"
                .to_owned(),
        })?
    };

    let mut rule_ids: Vec<String> = findings.into_iter().map(|f| f.rule_id).collect();
    rule_ids.sort();
    let finding_count = rule_ids.len();

    if exit_code == 1 || finding_count > 0 {
        let mut unique_rules = rule_ids.clone();
        unique_rules.dedup();
        return Err(CollectorError::SafetyBlock {
            code: "gitleaks_findings_detected",
            message: format!(
                "mandatory final-byte Gitleaks scan detected {finding_count} secret finding(s) [rules: {}]; output deleted",
                unique_rules.join(", ")
            ),
            hint: "redact or remove the flagged secret from the source trace before retrying `prepare`".to_owned(),
        });
    }

    Ok(GitleaksScanReport {
        binary_path: bin,
        version,
        scanned_dir: target_dir.to_path_buf(),
        finding_count: 0,
        rule_ids,
    })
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
}
