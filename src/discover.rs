//! Metadata-only discovery of Claude Code and Codex JSONL sessions strictly
//! scoped to `--allow-root`.
//!
//! Never dumps raw trace content or secrets to stdout, and skips any session
//! whose recorded `cwd` falls outside `--allow-root`.

use crate::error::CollectorError;
use crate::harnesses::{antigravity, hermes, opencode, pi};
use crate::provenance::AllowRoots;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// Supported upstream coding-agent harness dialects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Harness {
    ClaudeCode,
    Codex,
    Pi,
    Hermes,
    Antigravity,
    #[serde(rename = "opencode")]
    OpenCode,
    Unknown,
}

impl Harness {
    /// Canonical string identifier for `envelope.json`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claude-code",
            Self::Codex => "codex",
            Self::Pi => "pi",
            Self::Hermes => "hermes",
            Self::Antigravity => "antigravity",
            Self::OpenCode => "opencode",
            Self::Unknown => "unknown",
        }
    }

    /// Canonical `source_format` string for `envelope.json` member metadata.
    #[must_use]
    pub fn source_format(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claude-code-jsonl",
            Self::Codex => "codex-rollout-jsonl",
            Self::Pi => "pi-session-jsonl",
            Self::Hermes => "hermes-sqlite-jsonl",
            Self::Antigravity => "antigravity-transcript-jsonl",
            Self::OpenCode => "opencode-sqlite-jsonl",
            Self::Unknown => "generic-jsonl",
        }
    }
}

/// Metadata-only summary of a discovered session inside `--allow-root`.
#[derive(Debug, Clone, Serialize)]
pub struct DiscoveredSession {
    pub harness: Harness,
    pub path: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub cwd: PathBuf,
    pub size_bytes: u64,
    pub record_count: usize,
    pub cwd_ignored_by_rules: bool,
}

/// Aggregate discovery result.
#[derive(Debug, Clone, Serialize)]
pub struct DiscoveryReport {
    pub allow_roots: Vec<PathBuf>,
    pub scanned_files: usize,
    pub skipped_outside_roots: usize,
    pub sessions: Vec<DiscoveredSession>,
}

/// Options for session discovery across all supported local harnesses.
#[derive(Debug, Clone, Default)]
pub struct DiscoverOptions {
    pub claude_dir: Option<PathBuf>,
    pub codex_dir: Option<PathBuf>,
    pub pi_dir: Option<PathBuf>,
    pub hermes_db: Option<PathBuf>,
    pub antigravity_dir: Option<PathBuf>,
    pub opencode_db: Option<PathBuf>,
}

impl DiscoverOptions {
    /// Default discovery roots (`~/.claude/projects`, `~/.codex/sessions`,
    /// `~/.pi/agent/sessions`, `~/.hermes/state.db`, `~/.gemini/antigravity-cli/brain`,
    /// `~/.local/share/opencode/opencode.db`).
    #[must_use]
    pub fn with_defaults(
        claude_dir: Option<PathBuf>,
        codex_dir: Option<PathBuf>,
        pi_dir: Option<PathBuf>,
        hermes_db: Option<PathBuf>,
        antigravity_dir: Option<PathBuf>,
        opencode_db: Option<PathBuf>,
    ) -> Self {
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let xdg_data = std::env::var_os("XDG_DATA_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let claude = claude_dir.or_else(|| home.as_ref().map(|h| h.join(".claude/projects")));
        let codex = codex_dir.or_else(|| home.as_ref().map(|h| h.join(".codex/sessions")));
        let pi = pi_dir.or_else(|| home.as_ref().map(|h| h.join(".pi/agent/sessions")));
        let hermes = hermes_db.or_else(|| home.as_ref().map(|h| h.join(".hermes/state.db")));
        let antigravity = antigravity_dir.or_else(|| {
            home.as_ref()
                .map(|h| h.join(".gemini/antigravity-cli/brain"))
        });
        let opencode = opencode_db.or_else(|| {
            xdg_data
                .as_ref()
                .map(|d| d.join("opencode/opencode.db"))
                .or_else(|| {
                    home.as_ref()
                        .map(|h| h.join(".local/share/opencode/opencode.db"))
                })
        });
        Self {
            claude_dir: claude,
            codex_dir: codex,
            pi_dir: pi,
            hermes_db: hermes,
            antigravity_dir: antigravity,
            opencode_db: opencode,
        }
    }
}

/// Discover Claude Code, Codex, Pi, Hermes SQLite, and Antigravity sessions
/// strictly matching `allow_roots`.
///
/// # Errors
/// Returns [`CollectorError`] on unrecoverable I/O or malformed SQLite schema errors
/// (missing default directories/DBs are simply skipped).
pub fn discover_sessions(
    allow_roots: &AllowRoots,
    opts: &DiscoverOptions,
) -> Result<DiscoveryReport, CollectorError> {
    let mut candidate_files: Vec<(Harness, PathBuf)> = Vec::new();
    if let Some(dir) = &opts.claude_dir
        && dir.is_dir()
    {
        collect_jsonl_files(dir, Harness::ClaudeCode, &mut candidate_files);
    }
    if let Some(dir) = &opts.codex_dir
        && dir.is_dir()
    {
        collect_jsonl_files(dir, Harness::Codex, &mut candidate_files);
    }
    candidate_files.sort_by(|a, b| a.1.cmp(&b.1));

    let mut sessions = Vec::new();
    let mut scanned_files = candidate_files.len();
    let mut skipped_outside_roots = 0usize;

    for (expected_harness, path) in &candidate_files {
        let Ok(meta) = inspect_session_metadata(path, *expected_harness) else {
            skipped_outside_roots += 1;
            continue;
        };
        let Some(cwd) = meta.cwds.first().cloned() else {
            skipped_outside_roots += 1;
            continue;
        };
        if !meta.cwds.iter().all(|p| allow_roots.contains(p)) {
            skipped_outside_roots += 1;
            continue;
        }
        let cwd_ignored = allow_roots.is_ignored(&cwd, None);
        sessions.push(DiscoveredSession {
            harness: meta.harness,
            path: path.clone(),
            session_id: meta.session_id,
            cwd,
            size_bytes: meta.size_bytes,
            record_count: meta.record_count,
            cwd_ignored_by_rules: cwd_ignored,
        });
    }

    if let Some(dir) = &opts.pi_dir
        && dir.is_dir()
    {
        let pi_res = pi::discover_pi_sessions(dir, allow_roots)?;
        scanned_files += pi_res.scanned;
        skipped_outside_roots += pi_res.skipped_outside_roots;
        sessions.extend(pi_res.sessions);
    }

    if let Some(db_path) = &opts.hermes_db
        && db_path.exists()
    {
        let hermes_res = hermes::discover_hermes_sessions(db_path, allow_roots)?;
        scanned_files += hermes_res.scanned;
        skipped_outside_roots += hermes_res.skipped_outside_roots;
        sessions.extend(hermes_res.sessions);
    }

    if let Some(dir) = &opts.antigravity_dir
        && dir.is_dir()
    {
        let ag_res = antigravity::discover_antigravity_sessions(dir, allow_roots)?;
        scanned_files += ag_res.scanned;
        skipped_outside_roots += ag_res.skipped_outside_roots;
        sessions.extend(ag_res.sessions);
    }

    if let Some(db_path) = &opts.opencode_db
        && db_path.exists()
    {
        let oc_res = opencode::discover_opencode_sessions(db_path, allow_roots)?;
        scanned_files += oc_res.scanned;
        skipped_outside_roots += oc_res.skipped_outside_roots;
        sessions.extend(oc_res.sessions);
    }

    sessions.sort_by(|a, b| {
        a.harness
            .cmp(&b.harness)
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.session_id.cmp(&b.session_id))
    });

    Ok(DiscoveryReport {
        allow_roots: allow_roots
            .paths()
            .into_iter()
            .map(Path::to_path_buf)
            .collect(),
        scanned_files,
        skipped_outside_roots,
        sessions,
    })
}

struct SessionMeta {
    harness: Harness,
    session_id: Option<String>,
    cwds: Vec<PathBuf>,
    size_bytes: u64,
    record_count: usize,
}

fn inspect_session_metadata(path: &Path, hint: Harness) -> Result<SessionMeta, CollectorError> {
    let size_bytes = fs::metadata(path).map_or(0, |m| m.len());
    let file = File::open(path).map_err(|e| CollectorError::io(path, e))?;
    let reader = BufReader::new(file);

    let mut cwds: Vec<PathBuf> = Vec::new();
    let mut session_id: Option<String> = None;
    let mut harness = hint;
    let mut record_count = 0usize;

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| CollectorError::io(path, e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        record_count += 1;
        // Inspect the first 16 lines to collect all workspace paths, session_id, and harness dialect.
        if record_count <= 16
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
        {
            for found_cwd in crate::redactor::extract_all_workspace_paths(&val) {
                if !cwds.contains(&found_cwd) {
                    cwds.push(found_cwd);
                }
            }
            if session_id.is_none() {
                session_id = val
                    .get("sessionId")
                    .or_else(|| val.get("session_id"))
                    .or_else(|| val.pointer("/payload/id"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned);
            }
            if harness == Harness::Unknown {
                harness = detect_harness_from_value(&val);
            }
        }
    }

    Ok(SessionMeta {
        harness,
        session_id,
        cwds,
        size_bytes,
        record_count,
    })
}

/// Extract a session `cwd` / `project_path` / `workspace` from a JSONL record.
#[must_use]
pub fn extract_cwd(val: &serde_json::Value) -> Option<&str> {
    for key in [
        "cwd",
        "project_path",
        "working_directory",
        "workspace",
        "workspace_dir",
        "project_root",
    ] {
        if let Some(s) = val.get(key).and_then(serde_json::Value::as_str)
            && !s.trim().is_empty()
        {
            return Some(s);
        }
    }
    if let Some(payload) = val.get("payload")
        && let Some(s) = payload.get("cwd").and_then(serde_json::Value::as_str)
    {
        return Some(s);
    }
    if let Some(s) = pi::extract_pi_cwd(val) {
        return Some(s);
    }
    for array_key in ["workspace_roots", "workspaces", "active_workspaces"] {
        if let Some(arr) = val.get(array_key).and_then(serde_json::Value::as_array)
            && let Some(first) = arr.iter().find_map(serde_json::Value::as_str)
            && !first.trim().is_empty()
        {
            return Some(first);
        }
    }
    None
}

/// Detect harness dialect from a parsed JSONL record.
#[must_use]
pub fn detect_harness_from_value(val: &serde_json::Value) -> Harness {
    if opencode::is_opencode_record(val) {
        return Harness::OpenCode;
    }
    if hermes::is_hermes_record(val) {
        return Harness::Hermes;
    }
    if antigravity::is_antigravity_record(val) {
        return Harness::Antigravity;
    }
    if pi::is_pi_record(val) {
        return Harness::Pi;
    }
    if let Some(t) = val.get("type").and_then(serde_json::Value::as_str) {
        match t {
            "session_meta" | "response_item" | "event_msg" | "turn_context" => {
                return Harness::Codex;
            }
            "user" | "assistant" | "system" | "summary"
                if val.get("sessionId").is_some() || val.get("uuid").is_some() =>
            {
                return Harness::ClaudeCode;
            }
            _ => {}
        }
    }
    if val.get("payload").is_some() && val.get("timestamp").is_some() {
        return Harness::Codex;
    }
    if val.get("message").is_some() && val.get("cwd").is_some() {
        return Harness::ClaudeCode;
    }
    Harness::Unknown
}

fn collect_jsonl_files(dir: &Path, harness: Harness, out: &mut Vec<(Harness, PathBuf)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_dir() {
            collect_jsonl_files(&path, harness, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            out.push((harness, path));
        }
    }
}

/// Format a deterministic human-readable discovery table.
#[must_use]
pub fn format_discovery_table(report: &DiscoveryReport) -> String {
    let mut out = format!(
        "Discovered {} matching session(s) (scanned {}, skipped {} outside allow_roots)\n",
        report.sessions.len(),
        report.scanned_files,
        report.skipped_outside_roots,
    );
    if report.sessions.is_empty() {
        return out;
    }
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    out.push_str("Harness       Records   Bytes      Path\n");
    out.push_str(
        "--------------------------------------------------------------------------------\n",
    );
    for s in &report.sessions {
        let loc = match &s.session_id {
            Some(sid) => format!("{} (session={sid})", s.path.display()),
            None => s.path.display().to_string(),
        };
        out.push_str(&format!(
            "{:<13} {:>7}   {:>8}   {loc}\n",
            s.harness.as_str(),
            s.record_count,
            s.size_bytes,
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn discover_filters_strictly_to_allow_roots() {
        let dir = tempdir().expect("tempdir");
        let allowed_proj = dir.path().join("allowed_repo");
        let other_proj = dir.path().join("other_repo");
        let claude_dir = dir.path().join("claude_projects");
        let codex_dir = dir.path().join("codex_sessions");
        fs::create_dir_all(&allowed_proj).expect("mkdir");
        fs::create_dir_all(&other_proj).expect("mkdir");
        fs::create_dir_all(&claude_dir).expect("mkdir");
        fs::create_dir_all(&codex_dir).expect("mkdir");

        fs::write(
            claude_dir.join("s1.jsonl"),
            format!(
                "{{\"type\":\"user\",\"sessionId\":\"abc\",\"cwd\":\"{}\",\"message\":{{\"role\":\"user\",\"content\":\"hi\"}}}}\n",
                allowed_proj.display()
            ),
        )
        .expect("write s1");
        fs::write(
            claude_dir.join("s2.jsonl"),
            format!(
                "{{\"type\":\"user\",\"sessionId\":\"def\",\"cwd\":\"{}\",\"message\":{{\"role\":\"user\",\"content\":\"secret\"}}}}\n",
                other_proj.display()
            ),
        )
        .expect("write s2");
        fs::write(
            codex_dir.join("c1.jsonl"),
            format!(
                "{{\"type\":\"session_meta\",\"payload\":{{\"cwd\":\"{}\"}}}}\n",
                allowed_proj.display()
            ),
        )
        .expect("write c1");

        let roots = AllowRoots::try_new(&[allowed_proj]).expect("allow roots");
        let report = discover_sessions(
            &roots,
            &DiscoverOptions {
                claude_dir: Some(claude_dir),
                codex_dir: Some(codex_dir),
                ..DiscoverOptions::default()
            },
        )
        .expect("discover");

        assert_eq!(report.scanned_files, 3);
        assert_eq!(report.skipped_outside_roots, 1);
        assert_eq!(report.sessions.len(), 2);
        assert_eq!(report.sessions[0].harness, Harness::ClaudeCode);
        assert_eq!(report.sessions[1].harness, Harness::Codex);
    }
}
