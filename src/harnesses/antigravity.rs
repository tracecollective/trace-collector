//! Antigravity (`transcript.jsonl`) harness adapter with strict `allow_roots`
//! workspace matching so Antigravity sessions can be retroactively discovered
//! and prepared through the shared privacy pipeline.

use crate::discover::{DiscoveredSession, Harness};
use crate::error::CollectorError;
use crate::harnesses::HarnessDiscovery;
use crate::provenance::AllowRoots;
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;
use std::collections::HashMap;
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
    crate::redactor::extract_all_workspace_paths(val)
}

/// Extract an Antigravity `cwd` fail-closed: when `allow_roots` is supplied and
/// ANY recorded workspace path falls outside `allow_roots`, returns that
/// disallowed path so callers fail closed instead of hiding a mixed workspace.
#[must_use]
pub fn extract_antigravity_cwd(val: &Value, allow_roots: Option<&AllowRoots>) -> Option<PathBuf> {
    let candidates = extract_antigravity_cwds(val);
    if let Some(roots) = allow_roots
        && let Some(disallowed) = candidates.iter().find(|p| !roots.contains(p))
    {
        return Some(disallowed.clone());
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

    let summaries_db = find_conversation_summaries_db(dir).and_then(|p| open_summaries_db(&p).ok());

    for path in files {
        let Ok(meta) = inspect_antigravity_file(&path, allow_roots, summaries_db.as_ref()) else {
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
            signals: None,
        });
    }

    Ok(result)
}

/// Resolve workspace paths for an Antigravity transcript from the sibling/ancestor
/// `conversation_summaries.db` when inline `cwd` fields are absent.
#[must_use]
pub fn resolve_antigravity_cwds_for_path(
    source_path: &Path,
    session_id: Option<&str>,
) -> Vec<PathBuf> {
    let conv_id = session_id
        .map(str::to_owned)
        .or_else(|| infer_conversation_id_from_path(source_path));
    let Some(conv_id) = conv_id else {
        return Vec::new();
    };
    let Some(db_path) = find_conversation_summaries_db(source_path) else {
        return Vec::new();
    };
    let Ok(db) = open_summaries_db(&db_path) else {
        return Vec::new();
    };
    db.lookup_workspace_paths(&conv_id)
}

struct SummariesDb {
    conn: Connection,
}

impl SummariesDb {
    fn lookup_workspace_paths(&self, conversation_id: &str) -> Vec<PathBuf> {
        let raw_json: Option<String> = self
            .conn
            .query_row(
                "SELECT workspace_uris FROM conversation_summaries WHERE conversation_id = ?1",
                [conversation_id],
                |row| row.get(0),
            )
            .ok();
        let Some(raw_json) = raw_json else {
            return Vec::new();
        };
        parse_workspace_uris_json(&raw_json)
    }
}

fn find_conversation_summaries_db(start: &Path) -> Option<PathBuf> {
    let mut current = if start.is_dir() {
        Some(start)
    } else {
        start.parent()
    };
    for _ in 0..8 {
        let dir = current?;
        let candidate = dir.join("conversation_summaries.db");
        if let Ok(meta) = fs::symlink_metadata(&candidate)
            && !meta.file_type().is_symlink()
            && meta.is_file()
        {
            return Some(candidate);
        }
        current = dir.parent();
    }
    None
}

fn open_summaries_db(db_path: &Path) -> Result<SummariesDb, CollectorError> {
    let meta = fs::symlink_metadata(db_path).map_err(|e| CollectorError::io(db_path, e))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(CollectorError::SafetyBlock {
            code: "symlink_or_non_regular_db",
            message: format!(
                "Antigravity summaries DB must be a regular, non-symlink file: {}",
                db_path.display()
            ),
            hint: "ensure conversation_summaries.db is a regular file (not a symlink)".to_owned(),
        });
    }

    let conn = Connection::open_with_flags(
        db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(|e| CollectorError::InvalidInput {
        message: format!(
            "failed to open Antigravity SQLite DB {}: {e}",
            db_path.display()
        ),
        hint: "verify conversation_summaries.db is a readable SQLite database".to_owned(),
    })?;

    conn.execute_batch(
        "PRAGMA query_only = ON; PRAGMA trusted_schema = OFF; PRAGMA busy_timeout = 2000;",
    )
    .map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to harden Antigravity SQLite connection: {e}"),
        hint: "check SQLite database integrity".to_owned(),
    })?;

    Ok(SummariesDb { conn })
}

fn parse_workspace_uris_json(raw: &str) -> Vec<PathBuf> {
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(raw) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        if let Some(s) = item.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                let path = crate::provenance::normalize_workspace_path_for_check(trimmed);
                if !out.contains(&path) {
                    out.push(path);
                }
            }
        }
    }
    out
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
    summaries_db: Option<&SummariesDb>,
) -> Result<AntigravityMeta, CollectorError> {
    let size_bytes = fs::metadata(path).map_or(0, |m| m.len());
    let file = File::open(path).map_err(|e| CollectorError::io(path, e))?;
    let mut reader = BufReader::new(file);

    let mut all_cwds: Vec<PathBuf> = Vec::new();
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
        if record_count <= 32
            && let Ok(val) = serde_json::from_str::<Value>(trimmed)
        {
            for candidate in extract_antigravity_cwds(&val) {
                if !all_cwds.contains(&candidate) {
                    all_cwds.push(candidate);
                }
            }
            if session_id_buf.is_empty()
                && let Some(id) = extract_antigravity_session_id(&val)
            {
                session_id_buf.push_str(id);
            }
        }
    }

    let mut session_id = (!session_id_buf.is_empty()).then_some(session_id_buf);

    // Derive fallback session_id from parent brain/<conversation-id> directory if needed.
    if session_id.is_none() {
        session_id = infer_conversation_id_from_path(path);
    }

    // Include conversation_summaries.db workspace_uris and enforce allow_roots across ALL of them.
    if let Some(db) = summaries_db
        && let Some(conv_id) = session_id.as_deref()
    {
        for candidate in db.lookup_workspace_paths(conv_id) {
            if !all_cwds.contains(&candidate) {
                all_cwds.push(candidate);
            }
        }
    }

    let cwd = if !all_cwds.is_empty() && all_cwds.iter().all(|p| allow_roots.contains(p)) {
        all_cwds.into_iter().next()
    } else {
        None
    };

    Ok(AntigravityMeta {
        cwd,
        session_id,
        size_bytes,
        record_count,
    })
}

/// Locate an ancestor `conversation_summaries.db` entry even if it is a symlink so
/// callers fail closed instead of silently treating a symlinked DB as absent.
fn find_conversation_summaries_db_any(start: &Path) -> Option<PathBuf> {
    let mut current = if start.is_dir() {
        Some(start)
    } else {
        start.parent()
    };
    for _ in 0..8 {
        let dir = current?;
        let candidate = dir.join("conversation_summaries.db");
        if fs::symlink_metadata(&candidate).is_ok() {
            return Some(candidate);
        }
        current = dir.parent();
    }
    None
}

/// Load all `conversation_id -> workspace_paths` mappings from the sibling/ancestor
/// `conversation_summaries.db` once (strictly read-only, refusing symlinks) so
/// parallel scanners can perform lock-free lookups.
///
/// Fails closed if `conversation_summaries.db` exists on disk (including as a symlink)
/// but cannot be opened or queried. Returns an empty map only when no DB file exists.
pub(crate) fn load_workspace_uris_map(
    dir: &Path,
) -> Result<HashMap<String, Vec<PathBuf>>, CollectorError> {
    let mut out = HashMap::new();
    let Some(db_path) = find_conversation_summaries_db_any(dir) else {
        return Ok(out);
    };
    let db = open_summaries_db(&db_path)?;
    let mut stmt = db
        .conn
        .prepare("SELECT conversation_id, workspace_uris FROM conversation_summaries")
        .map_err(|e| CollectorError::InvalidInput {
            message: format!(
                "failed to prepare Antigravity summaries query on {}: {e}",
                db_path.display()
            ),
            hint: "verify conversation_summaries.db schema and integrity".to_owned(),
        })?;
    let mut rows = stmt.query([]).map_err(|e| CollectorError::InvalidInput {
        message: format!(
            "failed to query Antigravity summaries on {}: {e}",
            db_path.display()
        ),
        hint: "verify conversation_summaries.db is readable and not locked".to_owned(),
    })?;
    while let Some(row) = rows.next().map_err(|e| CollectorError::InvalidInput {
        message: format!(
            "failed to read Antigravity summary row on {}: {e}",
            db_path.display()
        ),
        hint: "verify conversation_summaries.db integrity".to_owned(),
    })? {
        if let (Ok(conv_id), Ok(raw_json)) = (row.get::<_, String>(0), row.get::<_, String>(1)) {
            let paths = parse_workspace_uris_json(&raw_json);
            if !paths.is_empty() {
                out.insert(conv_id, paths);
            }
        }
    }
    Ok(out)
}

pub(crate) fn infer_conversation_id_from_path(path: &Path) -> Option<String> {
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

pub(crate) fn collect_antigravity_transcripts(dir: &Path, out: &mut Vec<PathBuf>) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::RulesOnlyDetector;
    use crate::redactor::{OpaqueCiphertextPolicy, RedactOptions, redact_jsonl};
    use tempfile::tempdir;

    #[test]
    fn conversation_summaries_db_resolves_workspace_uris_for_discover_and_prepare() {
        let dir = tempdir().expect("tempdir");
        let allowed_repo = dir.path().join("my project");
        let outside_repo = dir.path().join("other-project");
        fs::create_dir_all(&allowed_repo).expect("mkdir allowed");
        fs::create_dir_all(&outside_repo).expect("mkdir outside");

        let ag_root = dir.path().join("antigravity-cli");
        let brain_dir = ag_root.join("brain");
        let conv_in_dir = brain_dir
            .join("conv-allow-001")
            .join(".system_generated")
            .join("logs");
        let conv_out_dir = brain_dir
            .join("conv-outside-002")
            .join(".system_generated")
            .join("logs");
        fs::create_dir_all(&conv_in_dir).expect("mkdir conv_in");
        fs::create_dir_all(&conv_out_dir).expect("mkdir conv_out");

        // Real Antigravity transcript.jsonl records have NO inline cwd/workspace_roots.
        let in_transcript = conv_in_dir.join("transcript.jsonl");
        let out_transcript = conv_out_dir.join("transcript.jsonl");
        fs::write(
            &in_transcript,
            "{\"role\":\"user\",\"content\":\"Contact alice@example.org about build\"}\n",
        )
        .expect("write in transcript");
        fs::write(
            &out_transcript,
            "{\"role\":\"user\",\"content\":\"Outside project note\"}\n",
        )
        .expect("write out transcript");

        // Populate synthetic conversation_summaries.db with file:// URIs (including %20 space).
        let db_path = ag_root.join("conversation_summaries.db");
        let conn = Connection::open(&db_path).expect("create sqlite db");
        conn.execute_batch(
            "CREATE TABLE conversation_summaries (
                conversation_id TEXT PRIMARY KEY,
                workspace_uris TEXT NOT NULL
            );",
        )
        .expect("create table");
        let encoded_allowed = format!(
            "file://{}",
            allowed_repo.display().to_string().replace(' ', "%20")
        );
        let encoded_outside = format!("file://{}", outside_repo.display());
        conn.execute(
            "INSERT INTO conversation_summaries (conversation_id, workspace_uris) VALUES (?1, ?2)",
            [
                "conv-allow-001",
                &serde_json::json!([encoded_allowed]).to_string(),
            ],
        )
        .expect("insert allowed");
        conn.execute(
            "INSERT INTO conversation_summaries (conversation_id, workspace_uris) VALUES (?1, ?2)",
            [
                "conv-outside-002",
                &serde_json::json!([encoded_outside]).to_string(),
            ],
        )
        .expect("insert outside");
        drop(conn);

        let allow = AllowRoots::try_new(std::slice::from_ref(&allowed_repo)).expect("allow roots");
        let disc = discover_antigravity_sessions(&brain_dir, &allow).expect("discover");
        assert_eq!(disc.scanned, 2);
        assert_eq!(disc.sessions.len(), 1);
        assert_eq!(disc.skipped_outside_roots, 1);
        assert_eq!(
            disc.sessions[0].session_id.as_deref(),
            Some("conv-allow-001")
        );
        assert_eq!(disc.sessions[0].path, in_transcript);

        // Prepare (redact_jsonl) succeeds for allowed session via DB lookup.
        let raw_in = fs::read_to_string(&in_transcript).expect("read in");
        let redacted = redact_jsonl(
            &raw_in,
            &in_transcript,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("prepare allowed antigravity transcript");
        assert_eq!(redacted.harness, Harness::Antigravity);
        assert_eq!(
            redacted.records[0].pointer("/content"),
            Some(&Value::String(
                "Contact [REDACTED:EMAIL] about build".to_owned()
            ))
        );

        // Prepare refuses outside-root Antigravity session.
        let raw_out = fs::read_to_string(&out_transcript).expect("read out");
        let err = redact_jsonl(
            &raw_out,
            &out_transcript,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect_err("outside antigravity session must fail closed");
        assert!(matches!(
            err,
            CollectorError::SafetyBlock {
                code: "outside_allow_roots",
                ..
            }
        ));

        // Mixed workspace_uris [allowed, outside] in conversation_summaries.db MUST be
        // excluded by discover AND fail closed on prepare when only `allowed_repo` is approved,
        // and succeed when BOTH `allowed_repo` and `outside_repo` are approved.
        let conv_mixed = "conv-mixed-003";
        let mixed_dir = brain_dir
            .join(conv_mixed)
            .join(".system_generated")
            .join("logs");
        fs::create_dir_all(&mixed_dir).expect("mkdir mixed logs");
        let mixed_transcript = mixed_dir.join("transcript.jsonl");
        fs::write(
            &mixed_transcript,
            "{\"role\":\"user\",\"content\":\"Cross-repo task\"}\n",
        )
        .expect("write mixed transcript");
        let conn = Connection::open(&db_path).expect("reopen sqlite db");
        conn.execute(
            "INSERT INTO conversation_summaries (conversation_id, workspace_uris) VALUES (?1, ?2)",
            [
                conv_mixed,
                &serde_json::json!([encoded_allowed, encoded_outside]).to_string(),
            ],
        )
        .expect("insert mixed summary");
        drop(conn);

        let disc_only_a =
            discover_antigravity_sessions(&brain_dir, &allow).expect("discover mixed only A");
        assert!(
            !disc_only_a
                .sessions
                .iter()
                .any(|s| s.session_id.as_deref() == Some(conv_mixed)),
            "mixed workspace_uris session must NOT be discovered when only A is allowed"
        );
        let raw_mixed = fs::read_to_string(&mixed_transcript).expect("read mixed");
        let mixed_err = redact_jsonl(
            &raw_mixed,
            &mixed_transcript,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect_err("mixed workspace_uris session must fail closed when only A is allowed");
        assert!(matches!(
            mixed_err,
            CollectorError::SafetyBlock {
                code: "outside_allow_roots",
                ..
            }
        ));

        let allow_both = AllowRoots::try_new(&[allowed_repo, outside_repo]).expect("allow both");
        let disc_both =
            discover_antigravity_sessions(&brain_dir, &allow_both).expect("discover mixed both");
        assert!(
            disc_both
                .sessions
                .iter()
                .any(|s| s.session_id.as_deref() == Some(conv_mixed)),
            "mixed workspace_uris session should be discovered when both A and B are allowed"
        );
        let mixed_ok = redact_jsonl(
            &raw_mixed,
            &mixed_transcript,
            &allow_both,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("mixed workspace_uris session should prepare when both A and B are allowed");
        assert_eq!(mixed_ok.records.len(), 1);
    }
}
