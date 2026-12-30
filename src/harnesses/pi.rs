//! Pi (`~/.pi/agent/sessions/`) JSONL harness adapter with strict `allow_roots` matching.

use crate::discover::{DiscoveredSession, Harness};
use crate::error::CollectorError;
use crate::harnesses::HarnessDiscovery;
use crate::provenance::AllowRoots;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// Return `true` if `val` matches the Pi session JSONL record shape.
#[must_use]
pub fn is_pi_record(val: &Value) -> bool {
    let Some(kind) = val.get("type").and_then(Value::as_str) else {
        return false;
    };
    match kind {
        "session" => val.get("cwd").is_some() || val.get("version").is_some(),
        "model_change" | "thinking_level_change" | "compaction" | "branch_summary" => true,
        "message" => {
            val.get("parentId").is_some()
                || val
                    .pointer("/message/role")
                    .and_then(Value::as_str)
                    .is_some_and(|r| matches!(r, "user" | "assistant" | "toolResult"))
        }
        _ => false,
    }
}

/// Extract a Pi session `cwd` from a parsed JSONL record.
#[must_use]
pub fn extract_pi_cwd(val: &Value) -> Option<&str> {
    if let Some(s) = val.get("cwd").and_then(Value::as_str) {
        return Some(s);
    }
    if let Some(s) = val.get("working_directory").and_then(Value::as_str) {
        return Some(s);
    }
    if let Some(s) = val.pointer("/session/cwd").and_then(Value::as_str) {
        return Some(s);
    }
    None
}

/// Extract a Pi session identifier from a parsed JSONL record.
#[must_use]
pub fn extract_pi_session_id(val: &Value) -> Option<&str> {
    if val.get("type").and_then(Value::as_str) == Some("session")
        && let Some(id) = val.get("id").and_then(Value::as_str)
    {
        return Some(id);
    }
    val.get("sessionId")
        .or_else(|| val.get("session_id"))
        .and_then(Value::as_str)
}

/// Discover Pi JSONL sessions under `dir` strictly matching `allow_roots`.
///
/// # Errors
/// Returns [`CollectorError::Io`] only on unrecoverable I/O errors. Missing
/// directories are treated as empty.
pub fn discover_pi_sessions(
    dir: &Path,
    allow_roots: &AllowRoots,
) -> Result<HarnessDiscovery, CollectorError> {
    let mut result = HarnessDiscovery::default();
    if !dir.is_dir() {
        return Ok(result);
    }

    let mut files = Vec::new();
    collect_jsonl_no_symlinks(dir, &mut files);
    files.sort();
    result.scanned = files.len();

    for path in files {
        let Ok(meta) = inspect_pi_file(&path) else {
            result.skipped_outside_roots += 1;
            continue;
        };
        let Some(cwd) = meta.cwds.first().cloned() else {
            result.skipped_outside_roots += 1;
            continue;
        };
        if !meta.cwds.iter().all(|p| allow_roots.contains(p)) {
            result.skipped_outside_roots += 1;
            continue;
        }
        let cwd_ignored = allow_roots.is_ignored(&cwd, None);
        result.sessions.push(DiscoveredSession {
            harness: Harness::Pi,
            path,
            session_id: meta.session_id,
            cwd,
            size_bytes: meta.size_bytes,
            record_count: meta.record_count,
            cwd_ignored_by_rules: cwd_ignored,
            signals: None,
        });
    }

    Ok(result)
}

struct PiMeta {
    cwds: Vec<PathBuf>,
    session_id: Option<String>,
    size_bytes: u64,
    record_count: usize,
}

fn inspect_pi_file(path: &Path) -> Result<PiMeta, CollectorError> {
    let size_bytes = fs::metadata(path).map_or(0, |m| m.len());
    let file = File::open(path).map_err(|e| CollectorError::io(path, e))?;
    let mut reader = BufReader::new(file);

    let mut cwds: Vec<PathBuf> = Vec::new();
    let mut session_id_buf = String::new();
    let mut line = String::new();
    let mut record_count = 0usize;

    loop {
        line.clear();
        let bytes = reader
            .read_line(&mut line)
            .map_err(|e| CollectorError::io(path, e))?;
        if bytes == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        record_count += 1;
        if record_count <= 16
            && let Ok(val) = serde_json::from_str::<Value>(trimmed)
        {
            for found in crate::redactor::extract_all_workspace_paths(&val) {
                if !cwds.contains(&found) {
                    cwds.push(found);
                }
            }
            if session_id_buf.is_empty()
                && let Some(id) = extract_pi_session_id(&val)
            {
                session_id_buf.push_str(id);
            }
        }
    }

    Ok(PiMeta {
        cwds,
        session_id: (!session_id_buf.is_empty()).then_some(session_id_buf),
        size_bytes,
        record_count,
    })
}

fn collect_jsonl_no_symlinks(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_jsonl_no_symlinks(&path, out);
        } else if meta.is_file() && path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            out.push(path);
        }
    }
}
