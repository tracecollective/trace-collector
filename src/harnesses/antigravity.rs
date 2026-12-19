//! Antigravity (`transcript.jsonl`) harness adapter with strict `allow_roots`
//! workspace matching so Antigravity sessions can be retroactively discovered
//! and prepared through the shared privacy pipeline.

use crate::discover::{DiscoveredSession, Harness};
use crate::error::CollectorError;
use crate::harnesses::HarnessDiscovery;
use crate::provenance::AllowRoots;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// Return `true` if `path` has an Antigravity transcript filename.
#[must_use]
pub fn is_antigravity_filename(path: &Path) -> bool {
    matches!(
        path.file_name().and_then(|n| n.to_str()),
        Some("transcript.jsonl" | "transcript_full.jsonl")
    )
}

/// Return `true` if `val` matches the Antigravity `transcript.jsonl` record shape.
#[must_use]
pub fn is_antigravity_record(val: &Value) -> bool {
    if val.get("harness").and_then(Value::as_str) == Some("antigravity")
        || val.get("source").and_then(Value::as_str) == Some("antigravity")
    {
        return true;
    }
    if val.get("conversation_id").is_some()
        || val.get("conversationId").is_some()
        || val.get("truncated_fields").is_some()
        || val.get("workspace_roots").is_some()
        || val.get("active_workspaces").is_some()
    {
        return true;
    }
    false
}

/// Extract all candidate workspace/`cwd` paths recorded on an Antigravity JSONL line.
#[must_use]
pub fn extract_antigravity_cwds(val: &Value) -> Vec<PathBuf> {
    let mut cwds = Vec::new();
    for key in [
        "cwd",
        "working_directory",
        "workspace",
        "workspace_dir",
        "project_root",
    ] {
        if let Some(s) = val.get(key).and_then(Value::as_str)
            && !s.trim().is_empty()
        {
            cwds.push(PathBuf::from(s.trim()));
        }
    }
    for array_key in ["workspace_roots", "workspaces", "active_workspaces"] {
        if let Some(arr) = val.get(array_key).and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str()
                    && !s.trim().is_empty()
                {
                    cwds.push(PathBuf::from(s.trim()));
                }
            }
        }
    }
    if let Some(meta) = val.get("metadata") {
        for key in ["cwd", "working_directory", "workspace"] {
            if let Some(s) = meta.get(key).and_then(Value::as_str)
                && !s.trim().is_empty()
            {
                cwds.push(PathBuf::from(s.trim()));
            }
        }
    }
    cwds
}

/// Extract the first Antigravity `cwd` (preferring one inside `allow_roots` when supplied).
#[must_use]
pub fn extract_antigravity_cwd(val: &Value, allow_roots: Option<&AllowRoots>) -> Option<PathBuf> {
    let candidates = extract_antigravity_cwds(val);
    if let Some(roots) = allow_roots
        && let Some(matched) = candidates.iter().find(|p| roots.contains(p))
    {
        return Some(matched.clone());
    }
    candidates.into_iter().next()
}

/// Extract an Antigravity conversation ID from a parsed JSONL record.
#[must_use]
pub fn extract_antigravity_session_id(val: &Value) -> Option<&str> {
    val.get("conversation_id")
        .or_else(|| val.get("conversationId"))
        .or_else(|| val.get("thread_id"))
        .and_then(Value::as_str)
}

/// Discover Antigravity `transcript.jsonl` sessions under `dir` strictly matching `allow_roots`.
///
/// # Errors
/// Returns [`CollectorError::Io`] only on unrecoverable I/O failures. Missing
/// directories are treated as empty.
pub fn discover_antigravity_sessions(
    dir: &Path,
    allow_roots: &AllowRoots,
) -> Result<HarnessDiscovery, CollectorError> {
    let mut result = HarnessDiscovery::default();
    if !dir.is_dir() {
        return Ok(result);
    }

    let mut files = Vec::new();
    collect_antigravity_transcripts(dir, &mut files);
    files.sort();
    result.scanned = files.len();

    for path in files {
        let Ok(meta) = inspect_antigravity_file(&path, allow_roots) else {
            result.skipped_outside_roots += 1;
            continue;
        };
        let Some(cwd) = meta.cwd else {
            result.skipped_outside_roots += 1;
            continue;
        };
        if !allow_roots.contains(&cwd) {
            result.skipped_outside_roots += 1;
            continue;
        }
        let cwd_ignored = allow_roots.is_ignored(&cwd, None);
        result.sessions.push(DiscoveredSession {
            harness: Harness::Antigravity,
            path,
            session_id: meta.session_id,
            cwd,
            size_bytes: meta.size_bytes,
            record_count: meta.record_count,
            cwd_ignored_by_rules: cwd_ignored,
        });
    }

    Ok(result)
}

struct AntigravityMeta {
    cwd: Option<PathBuf>,
    session_id: Option<String>,
    size_bytes: u64,
    record_count: usize,
}

fn inspect_antigravity_file(
    path: &Path,
    allow_roots: &AllowRoots,
) -> Result<AntigravityMeta, CollectorError> {
    let size_bytes = fs::metadata(path).map_or(0, |m| m.len());
    let file = File::open(path).map_err(|e| CollectorError::io(path, e))?;
    let reader = BufReader::new(file);

    let mut matched_cwd: Option<PathBuf> = None;
    let mut fallback_cwd: Option<PathBuf> = None;
    let mut session_id: Option<String> = None;
    let mut record_count = 0usize;

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| CollectorError::io(path, e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        record_count += 1;
        if (matched_cwd.is_none() || session_id.is_none())
            && record_count <= 32
            && let Ok(val) = serde_json::from_str::<Value>(trimmed)
        {
            if matched_cwd.is_none() {
                for candidate in extract_antigravity_cwds(&val) {
                    if allow_roots.contains(&candidate) {
                        matched_cwd = Some(candidate);
                        break;
                    }
                    if fallback_cwd.is_none() {
                        fallback_cwd = Some(candidate);
                    }
                }
            }
            if session_id.is_none()
                && let Some(id) = extract_antigravity_session_id(&val)
            {
                session_id = Some(id.to_owned());
            }
        }
    }

    // Derive fallback session_id from parent brain/<conversation-id> directory if needed.
    if session_id.is_none() {
        session_id = infer_conversation_id_from_path(path);
    }

    Ok(AntigravityMeta {
        cwd: matched_cwd.or(fallback_cwd),
        session_id,
        size_bytes,
        record_count,
    })
}

fn infer_conversation_id_from_path(path: &Path) -> Option<String> {
    let mut current = path.parent();
    while let Some(dir) = current {
        if let Some(name) = dir.file_name().and_then(|n| n.to_str())
            && name != "logs"
            && name != ".system_generated"
        {
            return Some(name.to_owned());
        }
        current = dir.parent();
    }
    None
}

fn collect_antigravity_transcripts(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut has_compact = false;
    let mut local_jsonl = Vec::new();
    let mut subdirs = Vec::new();

    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            subdirs.push(path);
        } else if meta.is_file() && path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            if path.file_name().and_then(|n| n.to_str()) == Some("transcript.jsonl") {
                has_compact = true;
            }
            local_jsonl.push(path);
        }
    }

    for path in local_jsonl {
        // Avoid double-counting transcript_full.jsonl when compact transcript.jsonl is present.
        if has_compact && path.file_name().and_then(|n| n.to_str()) == Some("transcript_full.jsonl")
        {
            continue;
        }
        out.push(path);
    }

    for sub in subdirs {
        collect_antigravity_transcripts(&sub, out);
    }
}
