//! Hermes SQLite (`state.db`) read-only harness adapter with strict per-row
//! workspace/`cwd` isolation.
//!
//! Mixed-project SQLite databases are treated as untrusted multi-project pools:
//! every session row (and any message row carrying a `cwd`/`working_directory`/
//! `workspace` column) is verified against `--allow-root`. Unrelated rows and
//! other tables are never returned or copied.

use crate::discover::{DiscoveredSession, Harness};
use crate::error::CollectorError;
use crate::harnesses::HarnessDiscovery;
use crate::provenance::AllowRoots;
use base64::Engine as _;
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags};
use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";

/// Return `true` if `path` looks like a SQLite database (by extension or header magic).
#[must_use]
pub fn is_sqlite_source(path: &Path) -> bool {
    if let Some(ext) = path.extension().and_then(|e| e.to_str())
        && matches!(
            ext.to_ascii_lowercase().as_str(),
            "db" | "sqlite" | "sqlite3"
        )
    {
        return true;
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut header = [0u8; 16];
    file.read_exact(&mut header).is_ok() && &header == SQLITE_MAGIC
}

/// Return `true` if `val` is a Hermes-extracted JSONL record.
#[must_use]
pub fn is_hermes_record(val: &Value) -> bool {
    val.get("harness").and_then(Value::as_str) == Some("hermes")
        || val.get("type").and_then(Value::as_str) == Some("hermes_session")
}

/// Open a Hermes SQLite database strictly read-only, refusing symlinks.
fn open_readonly_sqlite(db_path: &Path) -> Result<Connection, CollectorError> {
    let meta = fs::symlink_metadata(db_path).map_err(|e| CollectorError::io(db_path, e))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(CollectorError::SafetyBlock {
            code: "symlink_or_non_regular_db",
            message: format!(
                "Hermes SQLite source must be a regular, non-symlink file: {}",
                db_path.display()
            ),
            hint: "pass the regular SQLite database file directly (not a symlink)".to_owned(),
        });
    }

    let conn = Connection::open_with_flags(
        db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to open Hermes SQLite DB {}: {e}", db_path.display()),
        hint: "verify the file is a readable SQLite database".to_owned(),
    })?;

    conn.execute_batch(
        "PRAGMA query_only = ON; PRAGMA trusted_schema = OFF; PRAGMA busy_timeout = 2000;",
    )
    .map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to harden SQLite read-only connection: {e}"),
        hint: "check SQLite database integrity".to_owned(),
    })?;

    Ok(conn)
}

fn table_columns(conn: &Connection, table: &str) -> Result<BTreeSet<String>, CollectorError> {
    let exists: Option<String> = conn
        .query_row(
            "SELECT type FROM sqlite_master WHERE name = ?1 AND type = 'table'",
            [table],
            |row| row.get(0),
        )
        .ok();
    if exists.is_none() {
        return Err(CollectorError::InvalidInput {
            message: format!("unsupported Hermes SQLite schema: missing table `{table}`"),
            hint: "Hermes state.db must contain `sessions` and `messages` tables".to_owned(),
        });
    }

    let mut stmt = conn
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to inspect `{table}` schema: {e}"),
            hint: "verify Hermes SQLite schema".to_owned(),
        })?;

    let mut cols = BTreeSet::new();
    let mut rows = stmt.query([]).map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to query `{table}` columns: {e}"),
        hint: "verify Hermes SQLite schema".to_owned(),
    })?;
    while let Some(row) = rows.next().map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to read `{table}` column row: {e}"),
        hint: "verify Hermes SQLite schema".to_owned(),
    })? {
        let name: String = row.get(1).map_err(|e| CollectorError::InvalidInput {
            message: format!("invalid column metadata in `{table}`: {e}"),
            hint: "verify Hermes SQLite schema".to_owned(),
        })?;
        cols.insert(name);
    }
    Ok(cols)
}

fn sqlite_val_to_json(val: ValueRef<'_>) -> Value {
    match val {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(i) => Value::from(i),
        ValueRef::Real(f) => Value::from(f),
        ValueRef::Text(bytes) => Value::String(String::from_utf8_lossy(bytes).into_owned()),
        ValueRef::Blob(bytes) => json!({
            "sqlite_type": "blob",
            "base64": base64::engine::general_purpose::STANDARD.encode(bytes),
        }),
    }
}

fn row_to_map(
    row: &rusqlite::Row<'_>,
    col_names: &[String],
) -> Result<Map<String, Value>, CollectorError> {
    let mut map = Map::with_capacity(col_names.len());
    for (idx, name) in col_names.iter().enumerate() {
        let val_ref = row.get_ref(idx).map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to read SQLite column `{name}`: {e}"),
            hint: "verify Hermes SQLite database integrity".to_owned(),
        })?;
        map.insert(name.clone(), sqlite_val_to_json(val_ref));
    }
    Ok(map)
}

fn extract_cwds_from_row(map: &Map<String, Value>) -> Vec<PathBuf> {
    let mut cwds = crate::redactor::extract_all_workspace_paths(&Value::Object(map.clone()));
    if let Some(meta_str) = map.get("metadata").and_then(Value::as_str)
        && let Ok(meta_val) = serde_json::from_str::<Value>(meta_str)
    {
        for path in crate::redactor::extract_all_workspace_paths(&meta_val) {
            if !cwds.contains(&path) {
                cwds.push(path);
            }
        }
    }
    cwds
}

/// Discover Hermes SQLite sessions whose per-row `cwd`/workspace matches `allow_roots`.
///
/// # Errors
/// Returns [`CollectorError`] if the database exists but cannot be opened or has
/// an unsupported schema. A missing database path simply returns an empty result.
pub fn discover_hermes_sessions(
    db_path: &Path,
    allow_roots: &AllowRoots,
) -> Result<HarnessDiscovery, CollectorError> {
    let mut result = HarnessDiscovery::default();
    if !db_path.exists() {
        return Ok(result);
    }

    let conn = open_readonly_sqlite(db_path)?;
    let session_cols = table_columns(&conn, "sessions")?;
    if !session_cols.contains("id") {
        return Err(CollectorError::InvalidInput {
            message: "unsupported Hermes `sessions` schema: missing `id` column".to_owned(),
            hint: "verify this is a Hermes state.db database".to_owned(),
        });
    }
    let msg_cols = table_columns(&conn, "messages")?;
    if !msg_cols.contains("session_id") {
        return Err(CollectorError::InvalidInput {
            message: "unsupported Hermes `messages` schema: missing `session_id` column".to_owned(),
            hint: "verify this is a Hermes state.db database".to_owned(),
        });
    }

    let db_size = fs::metadata(db_path).map_or(0, |m| m.len());
    let mut stmt = conn
        .prepare("SELECT * FROM sessions ORDER BY id")
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to query Hermes `sessions`: {e}"),
            hint: "verify Hermes SQLite database integrity".to_owned(),
        })?;
    let col_names: Vec<String> = stmt.column_names().into_iter().map(str::to_owned).collect();

    let mut rows = stmt.query([]).map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to execute Hermes `sessions` query: {e}"),
        hint: "verify Hermes SQLite database integrity".to_owned(),
    })?;

    let mut sid_buf = String::new();
    while let Some(row) = rows.next().map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to iterate Hermes `sessions`: {e}"),
        hint: "verify Hermes SQLite database integrity".to_owned(),
    })? {
        result.scanned += 1;
        let mut map = row_to_map(row, &col_names)?;
        let session_id = match map.get_mut("id") {
            Some(Value::String(s)) if !s.is_empty() => std::mem::take(s),
            Some(Value::Number(n)) => {
                sid_buf.clear();
                let _ = write!(sid_buf, "{n}");
                sid_buf.clone()
            }
            _ => {
                result.skipped_outside_roots += 1;
                continue;
            }
        };
        let cwds = extract_cwds_from_row(&map);
        let Some(cwd) = cwds.first().cloned() else {
            result.skipped_outside_roots += 1;
            continue;
        };
        if !cwds.iter().all(|p| allow_roots.contains(p)) {
            result.skipped_outside_roots += 1;
            continue;
        }

        let msg_count: usize = conn
            .query_row(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
                [&session_id],
                |r| r.get::<_, i64>(0),
            )
            .map_or(0, |c| usize::try_from(c).unwrap_or(0));

        let cwd_ignored = allow_roots.is_ignored(&cwd, None);
        result.sessions.push(DiscoveredSession {
            harness: Harness::Hermes,
            path: db_path.to_path_buf(),
            session_id: Some(session_id),
            cwd,
            size_bytes: db_size,
            record_count: msg_count + 1,
            cwd_ignored_by_rules: cwd_ignored,
            signals: None,
        });
    }

    Ok(result)
}

/// Extract a single explicitly selected Hermes session as canonical JSONL,
/// enforcing strict per-row `allow_roots` containment on both `sessions` and `messages`.
///
/// # Errors
/// - [`CollectorError::InvalidInput`] if `session_id` is empty/missing or schema is invalid.
/// - [`CollectorError::SafetyBlock`] if the session or any of its message rows have
///   a missing or outside-`allow_roots` workspace/`cwd`.
pub fn extract_hermes_session_jsonl(
    db_path: &Path,
    session_id: &str,
    allow_roots: &AllowRoots,
) -> Result<String, CollectorError> {
    let sid = session_id.trim();
    if sid.is_empty() {
        return Err(CollectorError::InvalidInput {
            message: "Hermes SQLite preparation requires an explicit --session <ID>".to_owned(),
            hint: format!(
                "run `trace-collector discover --allow-root <dir> --hermes-db {} --json` to list matching session IDs, then pass --session <ID>",
                db_path.display()
            ),
        });
    }

    let conn = open_readonly_sqlite(db_path)?;
    let session_cols = table_columns(&conn, "sessions")?;
    let msg_cols = table_columns(&conn, "messages")?;
    if !session_cols.contains("id")
        || !msg_cols.contains("id")
        || !msg_cols.contains("session_id")
        || !msg_cols.contains("role")
        || !msg_cols.contains("content")
    {
        return Err(CollectorError::InvalidInput {
            message: "unsupported Hermes SQLite schema (expected sessions(id) and messages(id, session_id, role, content))".to_owned(),
            hint: "verify this is a valid Hermes state.db file".to_owned(),
        });
    }

    // 1. Fetch and validate the single selected session row.
    let mut s_stmt = conn
        .prepare("SELECT * FROM sessions WHERE id = ?1 LIMIT 2")
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to prepare Hermes session query: {e}"),
            hint: "verify Hermes SQLite database integrity".to_owned(),
        })?;
    let s_col_names: Vec<String> = s_stmt
        .column_names()
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut s_rows = s_stmt
        .query([sid])
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to query Hermes session `{sid}`: {e}"),
            hint: "verify --session ID".to_owned(),
        })?;

    let Some(first_row) = s_rows.next().map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to read Hermes session `{sid}`: {e}"),
        hint: "verify --session ID".to_owned(),
    })?
    else {
        return Err(CollectorError::InvalidInput {
            message: format!("Hermes session not found: {sid}"),
            hint: format!(
                "run `trace-collector discover --allow-root <dir> --hermes-db {} --json` to see available session IDs",
                db_path.display()
            ),
        });
    };
    let session_map = row_to_map(first_row, &s_col_names)?;
    if s_rows
        .next()
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed checking duplicate Hermes session `{sid}`: {e}"),
            hint: "verify Hermes SQLite database integrity".to_owned(),
        })?
        .is_some()
    {
        return Err(CollectorError::SafetyBlock {
            code: "ambiguous_session_id",
            message: format!("multiple Hermes rows matched session ID `{sid}`"),
            hint: "refusing ambiguous selection from mixed-project SQLite database".to_owned(),
        });
    }

    let session_cwds = extract_cwds_from_row(&session_map);
    let Some(session_cwd) = session_cwds.first().cloned() else {
        return Err(CollectorError::SafetyBlock {
            code: "outside_allow_roots",
            message: format!(
                "Hermes session `{sid}` has no recorded cwd/workspace; cannot verify --allow-root"
            ),
            hint: "only sessions with a recorded workspace inside --allow-root can be prepared"
                .to_owned(),
        });
    };
    for cwd in &session_cwds {
        if !allow_roots.contains(cwd) {
            return Err(CollectorError::SafetyBlock {
                code: "outside_allow_roots",
                message: format!(
                    "Hermes session `{sid}` cwd '{}' is outside --allow-root",
                    cwd.display()
                ),
                hint: format!(
                    "pass --allow-root {} if you intentionally want to prepare this project's session",
                    cwd.display()
                ),
            });
        }
    }

    let session_cwd_str = session_cwd.to_string_lossy();
    let mut out: Vec<u8> = Vec::new();
    let header_record = json!({
        "type": "hermes_session",
        "harness": "hermes",
        "session_id": sid,
        "cwd": session_cwd_str.as_ref(),
        "session": Value::Object(session_map),
    });
    serde_json::to_writer(&mut out, &header_record)?;
    out.push(b'\n');

    // 2. Fetch ONLY messages for this session_id, enforcing per-row cwd isolation if present.
    let mut m_stmt = conn
        .prepare("SELECT * FROM messages WHERE session_id = ?1 ORDER BY id")
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to prepare Hermes messages query: {e}"),
            hint: "verify Hermes SQLite database integrity".to_owned(),
        })?;
    let m_col_names: Vec<String> = m_stmt
        .column_names()
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut m_rows = m_stmt
        .query([sid])
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to query Hermes messages for `{sid}`: {e}"),
            hint: "verify Hermes SQLite database integrity".to_owned(),
        })?;

    while let Some(row) = m_rows.next().map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to read Hermes message row: {e}"),
        hint: "verify Hermes SQLite database integrity".to_owned(),
    })? {
        let msg_map = row_to_map(row, &m_col_names)?;
        if let Some(bad_cwd) = extract_cwds_from_row(&msg_map)
            .into_iter()
            .find(|row_cwd| !allow_roots.contains(row_cwd))
        {
            return Err(hermes_outside_allow_roots_err(sid, &bad_cwd));
        }
        let rec = HermesMessageRecord {
            cwd: session_cwd_str.as_ref(),
            session_id: sid,
            fields: &msg_map,
        };
        serde_json::to_writer(&mut out, &rec)?;
        out.push(b'\n');
    }

    Ok(String::from_utf8(out)
        .unwrap_or_else(|e| String::from_utf8_lossy(&e.into_bytes()).into_owned()))
}

#[cold]
fn hermes_outside_allow_roots_err(sid: &str, row_cwd: &Path) -> CollectorError {
    CollectorError::SafetyBlock {
        code: "outside_allow_roots",
        message: format!(
            "Hermes message row in session `{sid}` references cwd '{}' outside --allow-root",
            row_cwd.display()
        ),
        hint: "refusing mixed-project rows from Hermes SQLite database".to_owned(),
    }
}

struct HermesMessageRecord<'a> {
    cwd: &'a str,
    session_id: &'a str,
    fields: &'a Map<String, Value>,
}

impl Serialize for HermesMessageRecord<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let fixed: [(&str, &str); 4] = [
            ("cwd", self.cwd),
            ("harness", "hermes"),
            ("session_id", self.session_id),
            ("type", "message"),
        ];
        let mut map = serializer.serialize_map(None)?;
        let mut fixed_idx = 0usize;
        for (k, v) in self.fields {
            while let Some(&(fk, fv)) = fixed.get(fixed_idx) {
                if fk < k.as_str() {
                    map.serialize_entry(fk, fv)?;
                    fixed_idx += 1;
                } else {
                    break;
                }
            }
            if let Some(&(fk, fv)) = fixed.get(fixed_idx)
                && fk == k.as_str()
            {
                map.serialize_entry(fk, fv)?;
                fixed_idx += 1;
                continue;
            }
            map.serialize_entry(k, v)?;
        }
        while let Some(&(fk, fv)) = fixed.get(fixed_idx) {
            map.serialize_entry(fk, fv)?;
            fixed_idx += 1;
        }
        map.end()
    }
}
