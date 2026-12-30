//! OpenCode SQLite (`opencode.db`) read-only harness adapter with strict per-row
//! workspace/`directory` isolation.
//!
//! Supports both OpenCode v2 (`session_v2` + `session_message`) and v1
//! (`session` + `message` + `part`) schemas in a single database. Mixed-project
//! SQLite databases are treated as untrusted multi-project pools: every session
//! row and any message/part row carrying a workspace/directory field is verified
//! against `--allow-root`. Credential/account/share tables are never read.

use crate::discover::{DiscoveredSession, Harness};
use crate::error::CollectorError;
use crate::harnesses::HarnessDiscovery;
use crate::provenance::AllowRoots;
use base64::Engine as _;
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags};
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Return `true` if `val` is an OpenCode-extracted JSONL record.
#[must_use]
pub fn is_opencode_record(val: &Value) -> bool {
    val.get("harness").and_then(Value::as_str) == Some("opencode")
        || val.get("type").and_then(Value::as_str) == Some("opencode_session")
}

/// Return `true` if `db_path` is a readable, non-symlink SQLite database matching
/// OpenCode's schema (`session_v2`+`session_message` or `session`+`message`).
#[must_use]
pub fn is_opencode_sqlite_db(db_path: &Path) -> bool {
    let Ok(conn) = open_readonly_sqlite(db_path) else {
        return false;
    };
    let has_v2 = table_exists(&conn, "session_v2") && table_exists(&conn, "session_message");
    let has_v1 = table_exists(&conn, "session") && table_exists(&conn, "message");
    has_v2 || has_v1
}

/// Open an OpenCode SQLite database strictly read-only, refusing symlinks.
fn open_readonly_sqlite(db_path: &Path) -> Result<Connection, CollectorError> {
    let meta = fs::symlink_metadata(db_path).map_err(|e| CollectorError::io(db_path, e))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(CollectorError::SafetyBlock {
            code: "symlink_or_non_regular_db",
            message: format!(
                "OpenCode SQLite source must be a regular, non-symlink file: {}",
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
        message: format!(
            "failed to open OpenCode SQLite DB {}: {e}",
            db_path.display()
        ),
        hint: "verify the file is a readable SQLite database".to_owned(),
    })?;

    conn.execute_batch(
        "PRAGMA query_only = ON; PRAGMA trusted_schema = OFF; PRAGMA busy_timeout = 2000;",
    )
    .map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to harden OpenCode SQLite connection: {e}"),
        hint: "check SQLite database integrity".to_owned(),
    })?;

    Ok(conn)
}

fn table_exists(conn: &Connection, table: &str) -> bool {
    conn.query_row(
        "SELECT 1 FROM sqlite_master WHERE name = ?1 AND type = 'table'",
        [table],
        |row| row.get::<_, i64>(0),
    )
    .is_ok()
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
            message: format!("failed to read OpenCode SQLite column `{name}`: {e}"),
            hint: "verify OpenCode SQLite database integrity".to_owned(),
        })?;
        map.insert(name.clone(), sqlite_val_to_json(val_ref));
    }
    Ok(map)
}

fn extract_directories_from_session_row(map: &Map<String, Value>) -> Vec<PathBuf> {
    let mut cwds = crate::redactor::extract_all_workspace_paths(&Value::Object(map.clone()));
    if let Some(s) = map.get("path").and_then(Value::as_str)
        && !s.trim().is_empty()
    {
        let p = crate::provenance::normalize_workspace_path_for_check(s);
        if !cwds.contains(&p) {
            cwds.push(p);
        }
    }
    cwds
}

fn extract_cwds_from_json_value(val: &Value) -> Vec<PathBuf> {
    crate::redactor::extract_all_workspace_paths(val)
}

fn enforce_row_cwds(
    val: &Value,
    sid: &str,
    allow_roots: &AllowRoots,
) -> Result<(), CollectorError> {
    for row_cwd in extract_cwds_from_json_value(val) {
        if !allow_roots.contains(&row_cwd) {
            return Err(CollectorError::SafetyBlock {
                code: "outside_allow_roots",
                message: format!(
                    "OpenCode message row in session `{sid}` references cwd '{}' outside --allow-root",
                    row_cwd.display()
                ),
                hint: "refusing mixed-project rows from OpenCode SQLite database".to_owned(),
            });
        }
    }
    Ok(())
}

/// Discover OpenCode SQLite sessions whose per-row `directory` matches `allow_roots`.
///
/// # Errors
/// Returns [`CollectorError`] if the database exists but cannot be opened or has
/// an unsupported schema. A missing database path simply returns an empty result.
pub fn discover_opencode_sessions(
    db_path: &Path,
    allow_roots: &AllowRoots,
) -> Result<HarnessDiscovery, CollectorError> {
    let mut result = HarnessDiscovery::default();
    if !db_path.exists() {
        return Ok(result);
    }

    let conn = open_readonly_sqlite(db_path)?;
    let has_v2 = table_exists(&conn, "session_v2") && table_exists(&conn, "session_message");
    let has_v1 = table_exists(&conn, "session") && table_exists(&conn, "message");
    if !has_v2 && !has_v1 {
        return Err(CollectorError::InvalidInput {
            message: "unsupported OpenCode SQLite schema: expected `session_v2`/`session_message` or `session`/`message` tables".to_owned(),
            hint: "verify this is an OpenCode opencode.db database".to_owned(),
        });
    }

    let db_size = fs::metadata(db_path).map_or(0, |m| m.len());
    let mut seen_ids: BTreeSet<String> = BTreeSet::new();

    if has_v2 {
        discover_table_sessions(
            &conn,
            "session_v2",
            "session_message",
            db_path,
            db_size,
            allow_roots,
            &mut seen_ids,
            &mut result,
        )?;
    }

    if has_v1 {
        discover_table_sessions(
            &conn,
            "session",
            "message",
            db_path,
            db_size,
            allow_roots,
            &mut seen_ids,
            &mut result,
        )?;
    }

    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn discover_table_sessions(
    conn: &Connection,
    session_table: &str,
    message_table: &str,
    db_path: &Path,
    db_size: u64,
    allow_roots: &AllowRoots,
    seen_ids: &mut BTreeSet<String>,
    result: &mut HarnessDiscovery,
) -> Result<(), CollectorError> {
    let query = format!("SELECT * FROM {session_table} ORDER BY id");
    let mut stmt = conn
        .prepare(&query)
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to query OpenCode `{session_table}`: {e}"),
            hint: "verify OpenCode SQLite database integrity".to_owned(),
        })?;
    let col_names: Vec<String> = stmt.column_names().into_iter().map(str::to_owned).collect();

    let mut rows = stmt.query([]).map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to execute OpenCode `{session_table}` query: {e}"),
        hint: "verify OpenCode SQLite database integrity".to_owned(),
    })?;

    let count_sql = format!("SELECT COUNT(*) FROM {message_table} WHERE session_id = ?1");

    while let Some(row) = rows.next().map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to iterate OpenCode `{session_table}`: {e}"),
        hint: "verify OpenCode SQLite database integrity".to_owned(),
    })? {
        let map = row_to_map(row, &col_names)?;
        let Some(session_id) = map
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
        else {
            result.scanned += 1;
            result.skipped_outside_roots += 1;
            continue;
        };

        if seen_ids.contains(&session_id) {
            continue;
        }
        result.scanned += 1;

        let cwds = extract_directories_from_session_row(&map);
        let Some(cwd) = cwds.first().cloned() else {
            result.skipped_outside_roots += 1;
            continue;
        };
        if !cwds.iter().all(|p| allow_roots.contains(p)) {
            result.skipped_outside_roots += 1;
            continue;
        }

        let msg_count: usize = conn
            .query_row(&count_sql, [&session_id], |r| r.get::<_, i64>(0))
            .map_or(0, |c| usize::try_from(c).unwrap_or(0));

        seen_ids.insert(session_id.clone());
        let cwd_ignored = allow_roots.is_ignored(&cwd, None);
        result.sessions.push(DiscoveredSession {
            harness: Harness::OpenCode,
            path: db_path.to_path_buf(),
            session_id: Some(session_id),
            cwd,
            size_bytes: db_size,
            record_count: msg_count + 1,
            cwd_ignored_by_rules: cwd_ignored,
            signals: None,
        });
    }

    Ok(())
}

/// Extract a single explicitly selected OpenCode session as canonical JSONL,
/// enforcing strict per-row `allow_roots` containment on the session and all
/// its messages/parts.
///
/// # Errors
/// - [`CollectorError::InvalidInput`] if `session_id` is empty/missing or schema is invalid.
/// - [`CollectorError::SafetyBlock`] if the session or any message/part row has
///   a missing or outside-`allow_roots` workspace/`directory`.
pub fn extract_opencode_session_jsonl(
    db_path: &Path,
    session_id: &str,
    allow_roots: &AllowRoots,
) -> Result<String, CollectorError> {
    let sid = session_id.trim();
    if sid.is_empty() {
        return Err(CollectorError::InvalidInput {
            message: "OpenCode SQLite preparation requires an explicit --session <ID>".to_owned(),
            hint: format!(
                "run `trace-collector discover --allow-root <dir> --opencode-db {} --json` to list matching session IDs, then pass --session <ID>",
                db_path.display()
            ),
        });
    }

    let conn = open_readonly_sqlite(db_path)?;
    let has_v2 = table_exists(&conn, "session_v2") && table_exists(&conn, "session_message");
    let has_v1 = table_exists(&conn, "session") && table_exists(&conn, "message");
    if !has_v2 && !has_v1 {
        return Err(CollectorError::InvalidInput {
            message: "unsupported OpenCode SQLite schema (expected `session_v2`/`session_message` or `session`/`message`)".to_owned(),
            hint: "verify this is a valid OpenCode opencode.db file".to_owned(),
        });
    }

    let v2_row = if has_v2 {
        fetch_single_session(&conn, "session_v2", sid)?
    } else {
        None
    };
    let v1_row = if has_v1 {
        fetch_single_session(&conn, "session", sid)?
    } else {
        None
    };

    let (schema_tag, session_map) = match (v2_row, v1_row) {
        (Some(v2), Some(v1)) => {
            let v2_count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM session_message WHERE session_id = ?1",
                    [sid],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            let v1_count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM message WHERE session_id = ?1",
                    [sid],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            if v2_count > 0 || v1_count == 0 {
                ("v2", v2)
            } else {
                ("v1", v1)
            }
        }
        (Some(v2), None) => ("v2", v2),
        (None, Some(v1)) => ("v1", v1),
        (None, None) => {
            return Err(CollectorError::InvalidInput {
                message: format!("OpenCode session not found: {sid}"),
                hint: format!(
                    "run `trace-collector discover --allow-root <dir> --opencode-db {} --json` to see available session IDs",
                    db_path.display()
                ),
            });
        }
    };

    let session_cwds = extract_directories_from_session_row(&session_map);
    let Some(session_cwd) = session_cwds.first().cloned() else {
        return Err(CollectorError::SafetyBlock {
            code: "outside_allow_roots",
            message: format!(
                "OpenCode session `{sid}` has no recorded directory/workspace; cannot verify --allow-root"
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
                    "OpenCode session `{sid}` directory '{}' is outside --allow-root",
                    cwd.display()
                ),
                hint: format!(
                    "pass --allow-root {} if you intentionally want to prepare this project's session",
                    cwd.display()
                ),
            });
        }
    }

    let mut lines: Vec<String> = Vec::new();
    let header_record = json!({
        "type": "opencode_session",
        "harness": "opencode",
        "session_id": sid,
        "cwd": session_cwd.to_string_lossy(),
        "schema": schema_tag,
        "session": Value::Object(session_map),
    });
    lines.push(serde_json::to_string(&header_record)?);

    if schema_tag == "v2" {
        extract_v2_messages(&conn, sid, &session_cwd, allow_roots, &mut lines)?;
    } else {
        extract_v1_messages(&conn, sid, &session_cwd, allow_roots, &mut lines)?;
    }

    lines.push(String::new());
    Ok(lines.join("\n"))
}

fn fetch_single_session(
    conn: &Connection,
    table: &str,
    sid: &str,
) -> Result<Option<Map<String, Value>>, CollectorError> {
    let sql = format!("SELECT * FROM {table} WHERE id = ?1 LIMIT 2");
    let mut stmt = conn
        .prepare(&sql)
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to prepare OpenCode `{table}` query: {e}"),
            hint: "verify OpenCode SQLite database integrity".to_owned(),
        })?;
    let col_names: Vec<String> = stmt.column_names().into_iter().map(str::to_owned).collect();
    let mut rows = stmt
        .query([sid])
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to query OpenCode session `{sid}`: {e}"),
            hint: "verify --session ID".to_owned(),
        })?;
    let Some(first) = rows.next().map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to read OpenCode session `{sid}`: {e}"),
        hint: "verify --session ID".to_owned(),
    })?
    else {
        return Ok(None);
    };
    let map = row_to_map(first, &col_names)?;
    if rows
        .next()
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed checking duplicate OpenCode session `{sid}`: {e}"),
            hint: "verify OpenCode SQLite database integrity".to_owned(),
        })?
        .is_some()
    {
        return Err(CollectorError::SafetyBlock {
            code: "ambiguous_session_id",
            message: format!("multiple OpenCode rows matched session ID `{sid}`"),
            hint: "refusing ambiguous selection from mixed-project SQLite database".to_owned(),
        });
    }
    Ok(Some(map))
}

fn extract_v2_messages(
    conn: &Connection,
    sid: &str,
    session_cwd: &Path,
    allow_roots: &AllowRoots,
    lines: &mut Vec<String>,
) -> Result<(), CollectorError> {
    let mut stmt = conn
        .prepare(
            "SELECT id, type, seq, time_created, time_updated, data \
             FROM session_message \
             WHERE session_id = ?1 \
             ORDER BY seq, time_created, id",
        )
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to prepare OpenCode `session_message` query: {e}"),
            hint: "verify OpenCode SQLite database integrity".to_owned(),
        })?;

    let mut rows = stmt
        .query([sid])
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to query OpenCode messages for `{sid}`: {e}"),
            hint: "verify OpenCode SQLite database integrity".to_owned(),
        })?;

    while let Some(row) = rows.next().map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to read OpenCode message row: {e}"),
        hint: "verify OpenCode SQLite database integrity".to_owned(),
    })? {
        let msg_id: String = row.get(0).map_err(|e| CollectorError::InvalidInput {
            message: format!("invalid OpenCode message id: {e}"),
            hint: "verify OpenCode SQLite database integrity".to_owned(),
        })?;
        let msg_type: String = row.get(1).map_err(|e| CollectorError::InvalidInput {
            message: format!("invalid OpenCode message type: {e}"),
            hint: "verify OpenCode SQLite database integrity".to_owned(),
        })?;
        let seq: i64 = row.get(2).unwrap_or(0);
        let time_created: i64 = row.get(3).unwrap_or(0);
        let raw_data: String = row.get(5).unwrap_or_default();
        let data_val: Value = serde_json::from_str(&raw_data).unwrap_or(Value::String(raw_data));

        enforce_row_cwds(&data_val, sid, allow_roots)?;

        let role = match msg_type.as_str() {
            "user" => "user",
            "assistant" => "assistant",
            "system" | "idle" | "model-switched" => "system",
            other => other,
        };

        let record = json!({
            "type": msg_type,
            "harness": "opencode",
            "session_id": sid,
            "id": msg_id,
            "seq": seq,
            "role": role,
            "cwd": session_cwd.to_string_lossy(),
            "time_created": time_created,
            "data": data_val,
        });
        lines.push(serde_json::to_string(&record)?);
    }

    Ok(())
}

fn extract_v1_messages(
    conn: &Connection,
    sid: &str,
    session_cwd: &Path,
    allow_roots: &AllowRoots,
    lines: &mut Vec<String>,
) -> Result<(), CollectorError> {
    let has_part = table_exists(conn, "part");
    let mut stmt = conn
        .prepare(
            "SELECT id, time_created, time_updated, data \
             FROM message \
             WHERE session_id = ?1 \
             ORDER BY time_created, id",
        )
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to prepare OpenCode `message` query: {e}"),
            hint: "verify OpenCode SQLite database integrity".to_owned(),
        })?;

    let mut rows = stmt
        .query([sid])
        .map_err(|e| CollectorError::InvalidInput {
            message: format!("failed to query OpenCode v1 messages for `{sid}`: {e}"),
            hint: "verify OpenCode SQLite database integrity".to_owned(),
        })?;

    let session_cwd_str = session_cwd.to_string_lossy();
    let mut p_stmt = if has_part {
        Some(
            conn.prepare(
                "SELECT data FROM part \
                 WHERE message_id = ?1 AND session_id = ?2 \
                 ORDER BY time_created, id",
            )
            .map_err(|e| CollectorError::InvalidInput {
                message: format!("failed to prepare OpenCode `part` query: {e}"),
                hint: "verify OpenCode SQLite database integrity".to_owned(),
            })?,
        )
    } else {
        None
    };
    let mut parts: Vec<Value> = Vec::new();

    while let Some(row) = rows.next().map_err(|e| CollectorError::InvalidInput {
        message: format!("failed to read OpenCode v1 message row: {e}"),
        hint: "verify OpenCode SQLite database integrity".to_owned(),
    })? {
        let msg_id: String = row.get(0).map_err(|e| CollectorError::InvalidInput {
            message: format!("invalid OpenCode v1 message id: {e}"),
            hint: "verify OpenCode SQLite database integrity".to_owned(),
        })?;
        let time_created: i64 = row.get(1).unwrap_or(0);
        let raw_data: String = row.get(3).unwrap_or_default();
        let data_val: Value = serde_json::from_str(&raw_data).unwrap_or(Value::String(raw_data));

        enforce_row_cwds(&data_val, sid, allow_roots)?;

        let role = data_val
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("unknown");

        parts.clear();
        if let Some(p_stmt) = p_stmt.as_mut() {
            let mut p_rows =
                p_stmt
                    .query([&msg_id, sid])
                    .map_err(|e| CollectorError::InvalidInput {
                        message: format!("failed to query OpenCode parts for `{msg_id}`: {e}"),
                        hint: "verify OpenCode SQLite database integrity".to_owned(),
                    })?;
            while let Some(p_row) = p_rows.next().map_err(|e| CollectorError::InvalidInput {
                message: format!("failed to read OpenCode part row: {e}"),
                hint: "verify OpenCode SQLite database integrity".to_owned(),
            })? {
                let raw_part: String = p_row.get(0).unwrap_or_default();
                let part_val: Value =
                    serde_json::from_str(&raw_part).unwrap_or(Value::String(raw_part));
                enforce_row_cwds(&part_val, sid, allow_roots)?;
                parts.push(part_val);
            }
        }

        let rec = OpenCodeV1MessageRecord {
            cwd: session_cwd_str.as_ref(),
            data: &data_val,
            harness: "opencode",
            id: &msg_id,
            parts: &parts,
            role,
            session_id: sid,
            time_created,
            record_type: "message",
        };
        lines.push(serde_json::to_string(&rec)?);
    }

    Ok(())
}

#[derive(Serialize)]
struct OpenCodeV1MessageRecord<'a> {
    cwd: &'a str,
    data: &'a Value,
    harness: &'static str,
    id: &'a str,
    #[serde(skip_serializing_if = "<[Value]>::is_empty")]
    parts: &'a [Value],
    role: &'a str,
    session_id: &'a str,
    time_created: i64,
    #[serde(rename = "type")]
    record_type: &'static str,
}
