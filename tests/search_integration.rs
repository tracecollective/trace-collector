//! Synthetic integration tests for stateless, zero-database `trace-collector search`.
//!
//! Covers:
//! - Literal, case-insensitive (`-i`), and `--regex` matching (positional & `--query`)
//! - Structured filters (`--has-tool-errors`, `--ended-on-tool-error`, `--stop-reason`,
//!   `--origin`, `--coding-only`, `--min-user-turns`, `--harness`, `--since`, `--limit`)
//! - Fail-closed `--allow-root` isolation across Claude Code, Codex, Pi, Antigravity
//!   (`conversation_summaries.db` + `file://` URIs), Hermes SQLite, and OpenCode SQLite
//! - Explicit privacy assertions: zero raw trace text or synthetic secret strings on stdout,
//!   and zero persistent index files created on disk.

use rusqlite::Connection;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::tempdir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_trace-collector")
}

/// Helper that overrides all 6 harness locations to isolated paths under `base` so
/// tests never read anything from the host environment's `$HOME`.
fn isolated_harness_args(base: &Path) -> Vec<String> {
    vec![
        "--claude-dir".to_owned(),
        base.join("claude").display().to_string(),
        "--codex-dir".to_owned(),
        base.join("codex").display().to_string(),
        "--pi-dir".to_owned(),
        base.join("pi").display().to_string(),
        "--hermes-db".to_owned(),
        base.join("hermes/state.db").display().to_string(),
        "--antigravity-dir".to_owned(),
        base.join("antigravity/brain").display().to_string(),
        "--opencode-db".to_owned(),
        base.join("opencode/opencode.db").display().to_string(),
    ]
}

fn create_hermes_db(db_path: &Path, allowed: &Path, other: &Path) {
    if let Some(parent) = db_path.parent() {
        fs::create_dir_all(parent).expect("mkdir hermes parent");
    }
    let conn = Connection::open(db_path).expect("open hermes db");
    conn.execute_batch(
        "CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            cwd TEXT,
            updated_at INTEGER,
            metadata TEXT
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            cwd TEXT
        );
        CREATE TABLE unrelated_secrets (
            id INTEGER PRIMARY KEY,
            secret_value TEXT NOT NULL
        );",
    )
    .expect("create hermes schema");

    // Recent allowed session matching query
    conn.execute(
        "INSERT INTO sessions (id, cwd, updated_at, metadata) VALUES (?1, ?2, ?3, ?4)",
        (
            "hermes-in-recent",
            allowed.to_string_lossy().as_ref(),
            1_800_000_000i64,
            "{}",
        ),
    )
    .expect("insert hermes recent");
    conn.execute(
        "INSERT INTO messages (id, session_id, role, content, cwd) VALUES (1, 'hermes-in-recent', 'user', 'Investigate needle_sqlite_hit with SYNTHETIC_PRIVATE_BODY_HERMES_001', ?1)",
        [allowed.to_string_lossy().as_ref()],
    )
    .expect("insert hermes recent msg 1");
    conn.execute(
        "INSERT INTO messages (id, session_id, role, content, cwd) VALUES (2, 'hermes-in-recent', 'assistant', 'Resolved needle_sqlite_hit cleanly.', ?1)",
        [allowed.to_string_lossy().as_ref()],
    )
    .expect("insert hermes recent msg 2");

    // Old allowed session (year 2020) matching query
    conn.execute(
        "INSERT INTO sessions (id, cwd, updated_at, metadata) VALUES (?1, ?2, ?3, ?4)",
        (
            "hermes-in-old",
            allowed.to_string_lossy().as_ref(),
            1_580_000_000i64,
            "{}",
        ),
    )
    .expect("insert hermes old");
    conn.execute(
        "INSERT INTO messages (id, session_id, role, content, cwd) VALUES (3, 'hermes-in-old', 'user', 'Old needle_sqlite_hit record', ?1)",
        [allowed.to_string_lossy().as_ref()],
    )
    .expect("insert hermes old msg");

    // Outside-root session matching query heavily
    conn.execute(
        "INSERT INTO sessions (id, cwd, updated_at, metadata) VALUES (?1, ?2, ?3, ?4)",
        (
            "hermes-out-secret",
            other.to_string_lossy().as_ref(),
            1_800_000_000i64,
            "{}",
        ),
    )
    .expect("insert hermes out");
    conn.execute(
        "INSERT INTO messages (id, session_id, role, content, cwd) VALUES (4, 'hermes-out-secret', 'user', 'needle_sqlite_hit needle_sqlite_hit OUTSIDE_HERMES_PAYLOAD', ?1)",
        [other.to_string_lossy().as_ref()],
    )
    .expect("insert hermes out msg");

    // Mixed-row session: session cwd is allowed, but a message row references `other`.
    conn.execute(
        "INSERT INTO sessions (id, cwd, updated_at, metadata) VALUES (?1, ?2, ?3, ?4)",
        (
            "hermes-mixed-row",
            allowed.to_string_lossy().as_ref(),
            1_800_000_000i64,
            "{}",
        ),
    )
    .expect("insert hermes mixed");
    conn.execute(
        "INSERT INTO messages (id, session_id, role, content, cwd) VALUES (5, 'hermes-mixed-row', 'user', 'needle_sqlite_hit cross-repo leak', ?1)",
        [other.to_string_lossy().as_ref()],
    )
    .expect("insert hermes mixed msg");

    // Unrelated table with matching needle must never be searched
    conn.execute(
        "INSERT INTO unrelated_secrets (id, secret_value) VALUES (1, 'needle_sqlite_hit UNRELATED_TABLE')",
        [],
    )
    .expect("insert unrelated");
}

fn create_opencode_db(db_path: &Path, allowed: &Path, other: &Path) {
    if let Some(parent) = db_path.parent() {
        fs::create_dir_all(parent).expect("mkdir opencode parent");
    }
    let conn = Connection::open(db_path).expect("open opencode db");
    conn.execute_batch(
        "CREATE TABLE session_v2 (
            id TEXT PRIMARY KEY,
            directory TEXT,
            time_created INTEGER,
            time_updated INTEGER
        );
        CREATE TABLE session_message (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            type TEXT NOT NULL,
            seq INTEGER,
            time_created INTEGER,
            time_updated INTEGER,
            data TEXT NOT NULL
        );",
    )
    .expect("create opencode schema");

    // Allowed OpenCode v2 session with tool error & completed stop
    conn.execute(
        "INSERT INTO session_v2 (id, directory, time_created, time_updated) VALUES (?1, ?2, ?3, ?4)",
        (
            "oc-in-1",
            allowed.to_string_lossy().as_ref(),
            1_800_000_000_000i64,
            1_800_000_000_000i64,
        ),
    )
    .expect("insert oc allowed");
    conn.execute(
        "INSERT INTO session_message (id, session_id, type, seq, time_created, time_updated, data) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        (
            "m1",
            "oc-in-1",
            "user",
            1i64,
            1_800_000_000_000i64,
            1_800_000_000_000i64,
            json!({"role": "user", "text": "Fix needle_sqlite_hit and SYNTHETIC_OPENCODE_SECRET_42"}).to_string(),
        ),
    )
    .expect("insert oc msg 1");
    conn.execute(
        "INSERT INTO session_message (id, session_id, type, seq, time_created, time_updated, data) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        (
            "m2",
            "oc-in-1",
            "assistant",
            2i64,
            1_800_000_001_000i64,
            1_800_000_001_000i64,
            json!({
                "role": "assistant",
                "finish": "error",
                "content": [
                    {"type": "tool", "tool": "bash", "callID": "call-1", "state": {"status": "error", "input": {"cmd": "cargo test"}, "output": "failed"}}
                ]
            })
            .to_string(),
        ),
    )
    .expect("insert oc msg 2");

    // Outside-root OpenCode session
    conn.execute(
        "INSERT INTO session_v2 (id, directory, time_created, time_updated) VALUES (?1, ?2, ?3, ?4)",
        (
            "oc-out-2",
            other.to_string_lossy().as_ref(),
            1_800_000_000_000i64,
            1_800_000_000_000i64,
        ),
    )
    .expect("insert oc outside");
    conn.execute(
        "INSERT INTO session_message (id, session_id, type, seq, time_created, time_updated, data) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        (
            "m3",
            "oc-out-2",
            "user",
            1i64,
            1_800_000_000_000i64,
            1_800_000_000_000i64,
            json!({"role": "user", "text": "needle_sqlite_hit OUTSIDE_OPENCODE"}).to_string(),
        ),
    )
    .expect("insert oc outside msg");
}

#[test]
fn search_cli_literal_case_regex_filters_isolation_and_privacy() {
    let dir = tempdir().expect("tempdir");
    let allowed = dir.path().join("my project");
    let other = dir.path().join("other_project");
    let store = dir.path().join("store");
    let claude_dir = store.join("claude/proj");
    let codex_dir = store.join("codex/2026");
    let pi_dir = store.join("pi");
    let ag_root = store.join("antigravity");
    let ag_brain = ag_root.join("brain");

    for d in [
        &allowed,
        &other,
        &claude_dir,
        &codex_dir,
        &pi_dir,
        &ag_brain,
    ] {
        fs::create_dir_all(d).expect("mkdir");
    }

    let secret_claude = "SYNTHETIC_SECRET_CLAUDE_BODY_DO_NOT_LEAK_771";
    let secret_codex = "SYNTHETIC_SECRET_CODEX_BODY_DO_NOT_LEAK_882";
    let secret_ag = "SYNTHETIC_SECRET_AG_BODY_DO_NOT_LEAK_993";

    // 1. Claude Code main session (3 matches of `ErrorCode_404`, 2 user turns, 1 tool error, last tool ok, stop=max_tokens)
    fs::write(
        claude_dir.join("claude_main.jsonl"),
        format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
            json!({"type": "user", "sessionId": "cl-main", "isSidechain": false, "cwd": allowed, "message": {"role": "user", "content": format!("Hit ErrorCode_404 with {secret_claude}")}}),
            json!({"type": "assistant", "sessionId": "cl-main", "cwd": allowed, "message": {"role": "assistant", "stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"cmd": "test"}}]}}),
            json!({"type": "user", "sessionId": "cl-main", "cwd": allowed, "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ErrorCode_404 happened", "is_error": true}]}}),
            json!({"type": "user", "sessionId": "cl-main", "cwd": allowed, "message": {"role": "user", "content": "Try again with -flag-dash"}}),
            json!({"type": "assistant", "sessionId": "cl-main", "cwd": allowed, "message": {"role": "assistant", "stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "t2", "name": "Bash", "input": {"cmd": "ok"}}]}}),
            json!({"type": "user", "sessionId": "cl-main", "cwd": allowed, "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "ok", "is_error": false}]}}),
            json!({"type": "assistant", "sessionId": "cl-main", "cwd": allowed, "message": {"role": "assistant", "stop_reason": "max_tokens", "content": [{"type": "text", "text": "Fixed ErrorCode_404"}]}}),
        ),
    )
    .expect("write claude_main");

    // 2. Claude Code outside-root session (10 matches — must NEVER appear)
    fs::write(
        claude_dir.join("claude_outside.jsonl"),
        format!(
            "{}\n",
            json!({"type": "user", "sessionId": "cl-outside", "cwd": other, "message": {"role": "user", "content": "ErrorCode_404 ".repeat(10)}})
        ),
    )
    .expect("write claude_outside");

    // 3. Codex main session via local file:// URI (with %20 space), 1 match of `errorcode_404` (lowercase), ended on tool error, stop=cancelled
    let allowed_uri = format!(
        "file://{}",
        allowed.display().to_string().replace(' ', "%20")
    );
    fs::write(
        codex_dir.join("codex_main_uri.jsonl"),
        format!(
            "{}\n{}\n{}\n{}\n",
            json!({"type": "session_meta", "payload": {"id": "cx-main", "cwd": allowed_uri, "source": "cli"}}),
            json!({"type": "event_msg", "payload": {"type": "user_message", "message": format!("Check errorcode_404 {secret_codex}")}}),
            json!({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1", "output": "Exit code: 2\nOutput:\nboom"}}),
            json!({"type": "event_msg", "payload": {"type": "turn_aborted"}}),
        ),
    )
    .expect("write codex_main");

    // 4. Codex automatic_review session (guardian) — excluded by `--coding-only`
    fs::write(
        codex_dir.join("codex_guardian.jsonl"),
        format!(
            "{}\n{}\n",
            json!({"type": "session_meta", "payload": {"id": "cx-guard", "cwd": allowed, "source": {"subagent": {"other": "guardian"}}}}),
            json!({"type": "event_msg", "payload": {"type": "user_message", "message": "Reviewing ErrorCode_404 policy"}}),
        ),
    )
    .expect("write codex_guardian");

    // 5. Codex remote file:// URI — must be rejected fail-closed!
    let remote_uri = format!("file://remote-host{}", allowed.display());
    fs::write(
        codex_dir.join("codex_remote_bad.jsonl"),
        format!(
            "{}\n{}\n",
            json!({"type": "session_meta", "payload": {"id": "cx-remote", "cwd": remote_uri, "source": "cli"}}),
            json!({"type": "event_msg", "payload": {"type": "user_message", "message": "ErrorCode_404 remote"}}),
        ),
    )
    .expect("write codex_remote_bad");

    // 6. Pi session inside allowed root
    fs::write(
        pi_dir.join("pi_session.jsonl"),
        format!(
            "{}\n{}\n",
            json!({"type": "session", "id": "pi-001", "cwd": allowed, "version": 2}),
            json!({"type": "message", "parentId": "root", "message": {"role": "user", "stopReason": "end_turn", "content": "Regex code err_912 hit"}}),
        ),
    )
    .expect("write pi_session");

    // 7. Antigravity transcript resolved via conversation_summaries.db (allowed vs mixed)
    let ag_ok_dir = ag_brain.join("ag-ok-1/.system_generated/logs");
    let ag_mix_dir = ag_brain.join("ag-mix-2/.system_generated/logs");
    fs::create_dir_all(&ag_ok_dir).expect("mkdir ag_ok");
    fs::create_dir_all(&ag_mix_dir).expect("mkdir ag_mix");
    fs::write(
        ag_ok_dir.join("transcript.jsonl"),
        format!(
            "{}\n",
            json!({"role": "user", "content": format!("Antigravity ErrorCode_404 {secret_ag}")})
        ),
    )
    .expect("write ag_ok");
    fs::write(
        ag_mix_dir.join("transcript.jsonl"),
        format!(
            "{}\n",
            json!({"role": "user", "content": "Antigravity mixed ErrorCode_404"})
        ),
    )
    .expect("write ag_mix");

    let ag_db = ag_root.join("conversation_summaries.db");
    let ag_conn = Connection::open(&ag_db).expect("open ag summaries db");
    ag_conn
        .execute_batch(
            "CREATE TABLE conversation_summaries (
                conversation_id TEXT PRIMARY KEY,
                workspace_uris TEXT NOT NULL
            );",
        )
        .expect("create ag table");
    let other_uri = format!("file://{}", other.display());
    ag_conn
        .execute(
            "INSERT INTO conversation_summaries (conversation_id, workspace_uris) VALUES (?1, ?2)",
            ("ag-ok-1", json!([allowed_uri]).to_string()),
        )
        .expect("insert ag ok");
    ag_conn
        .execute(
            "INSERT INTO conversation_summaries (conversation_id, workspace_uris) VALUES (?1, ?2)",
            ("ag-mix-2", json!([allowed_uri, other_uri]).to_string()),
        )
        .expect("insert ag mix");
    drop(ag_conn);

    let iso = isolated_harness_args(&store);

    // --- Test A: Case-sensitive literal query + privacy check on JSON and human output ---
    let out = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("ErrorCode_404")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run search json");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout_json = String::from_utf8(out.stdout).expect("utf8 json");
    let report: Value = serde_json::from_str(&stdout_json).expect("parse search json");

    assert_eq!(report["schema"], "search-results/v1");
    assert_eq!(report["query_mode"], "literal");
    assert_eq!(report["ignore_case"], false);
    // Scanned 8 JSONL files; 3 outside/remote/mixed skipped!
    assert_eq!(report["scanned_sessions"], 8);
    assert_eq!(report["skipped_outside_roots"], 3);
    let hits = report["hits"].as_array().expect("hits array");
    // Matching case-sensitively: cl-main (3), cx-guard (1), ag-ok-1 (1). cx-main is lowercase.
    assert_eq!(hits.len(), 3, "hits: {hits:?}");
    assert_eq!(hits[0]["session_id"], "cl-main");
    assert_eq!(hits[0]["match_count"], 3);
    assert_eq!(hits[0]["matched_records"], 3);
    assert_eq!(hits[0]["matched_roles"]["user"], 1);
    assert_eq!(hits[0]["matched_roles"]["tool"], 1);
    assert_eq!(hits[0]["matched_roles"]["assistant"], 1);

    // Privacy invariant: ZERO raw trace text or secrets or outside session IDs in JSON
    for forbidden in [
        secret_claude,
        secret_codex,
        secret_ag,
        "cl-outside",
        "cx-remote",
        "ag-mix-2",
        "ErrorCode_404",
    ] {
        assert!(
            !stdout_json.contains(forbidden),
            "JSON stdout leaked `{forbidden}`:\n{stdout_json}"
        );
    }

    // Human table output check + privacy invariant
    let out_human = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("ErrorCode_404")
        .args(&iso)
        .output()
        .expect("run search human");
    assert!(out_human.status.success());
    let stdout_human = String::from_utf8(out_human.stdout).expect("utf8 human");
    assert!(stdout_human.contains("Found 3 matching session(s)"));
    assert!(stdout_human.contains("claude-code"));
    assert!(stdout_human.contains("antigravity"));
    for forbidden in [
        secret_claude,
        secret_codex,
        secret_ag,
        "cl-outside",
        "cx-remote",
        "ag-mix-2",
        "ErrorCode_404",
    ] {
        assert!(
            !stdout_human.contains(forbidden),
            "Human stdout leaked `{forbidden}`:\n{stdout_human}"
        );
    }

    // --- Test B: Case-insensitive (`-i`) + `--coding-only` ---
    let out_ci = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("ErrorCode_404")
        .arg("-i")
        .arg("--coding-only")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run search -i --coding-only");
    assert!(out_ci.status.success());
    let rep_ci: Value = serde_json::from_slice(&out_ci.stdout).expect("parse ci json");
    let ci_ids: Vec<&str> = rep_ci["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .filter_map(|h| h["session_id"].as_str())
        .collect();
    // Includes cl-main, cx-main (lowercase + file:// URI!), ag-ok-1 (origin=None is kept by --coding-only); excludes cx-guard!
    assert_eq!(ci_ids.len(), 3, "ci_ids: {ci_ids:?}");
    assert!(ci_ids.contains(&"cl-main"));
    assert!(ci_ids.contains(&"cx-main"));
    assert!(ci_ids.contains(&"ag-ok-1"));
    assert!(!ci_ids.contains(&"cx-guard"));

    // --- Test C: `--regex` matching Pi session ---
    let out_rx = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("err_[0-9]{3}")
        .arg("--regex")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run search --regex");
    assert!(out_rx.status.success());
    let rep_rx: Value = serde_json::from_slice(&out_rx.stdout).expect("parse rx json");
    assert_eq!(rep_rx["query_mode"], "regex");
    assert_eq!(rep_rx["hits"].as_array().expect("hits").len(), 1);
    assert_eq!(rep_rx["hits"][0]["harness"], "pi");
    assert_eq!(rep_rx["hits"][0]["session_id"], "pi-001");

    // --- Test D: `--query` flag with leading dash ---
    let out_dash = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("--query")
        .arg("-flag-dash")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run search --query -flag-dash");
    assert!(out_dash.status.success());
    let rep_dash: Value = serde_json::from_slice(&out_dash.stdout).expect("parse dash json");
    assert_eq!(rep_dash["hits"].as_array().expect("hits").len(), 1);
    assert_eq!(rep_dash["hits"][0]["session_id"], "cl-main");

    // --- Test E: Structured-filter-only search (no query!) ---
    let out_struct = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("--has-tool-errors")
        .arg("--ended-on-tool-error")
        .arg("--stop-reason")
        .arg("cancelled")
        .arg("--origin")
        .arg("main")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run search structured");
    assert!(out_struct.status.success());
    let rep_struct: Value = serde_json::from_slice(&out_struct.stdout).expect("parse struct json");
    assert_eq!(rep_struct["query_mode"], "none");
    let s_hits = rep_struct["hits"].as_array().expect("hits");
    assert_eq!(s_hits.len(), 1);
    assert_eq!(s_hits[0]["session_id"], "cx-main");
    assert_eq!(s_hits[0]["signals"]["last_tool_errored"], true);
    assert_eq!(s_hits[0]["signals"]["last_stop_reason"], "cancelled");

    // --- Test F: `--min-user-turns 2` + `--stop-reason max_tokens` ---
    let out_turns = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("--min-user-turns")
        .arg("2")
        .arg("--stop-reason")
        .arg("max_tokens")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run search turns");
    assert!(out_turns.status.success());
    let rep_turns: Value = serde_json::from_slice(&out_turns.stdout).expect("parse turns json");
    assert_eq!(rep_turns["hits"].as_array().expect("hits").len(), 1);
    assert_eq!(rep_turns["hits"][0]["session_id"], "cl-main");

    // --- Test G: `--limit 1` sets `truncated: true` and preserves `total_matches` ---
    let out_lim = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("ErrorCode_404")
        .arg("--limit")
        .arg("1")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run search limit");
    assert!(out_lim.status.success());
    let rep_lim: Value = serde_json::from_slice(&out_lim.stdout).expect("parse lim json");
    assert_eq!(rep_lim["total_matches"], 3);
    assert_eq!(rep_lim["truncated"], true);
    assert_eq!(rep_lim["hits"].as_array().expect("hits").len(), 1);
    assert_eq!(rep_lim["hits"][0]["session_id"], "cl-main");

    // --- Test H: `--since` with future date filters out all current files ---
    let out_future = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("--since")
        .arg("2099-01-01")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run search future since");
    assert!(out_future.status.success());
    let rep_future: Value = serde_json::from_slice(&out_future.stdout).expect("parse future json");
    assert_eq!(rep_future["hits"].as_array().expect("hits").len(), 0);
    assert_eq!(rep_future["skipped_before_since"], 8);

    // --- Test I: Invalid regex & invalid `--since` & empty query exit with code 1 ---
    for bad_args in [
        vec!["[unclosed", "--regex"],
        vec!["--since", "not-a-date"],
        vec![""],
    ] {
        let bad = Command::new(bin())
            .arg("search")
            .arg("--allow-root")
            .arg(&allowed)
            .args(&bad_args)
            .args(&iso)
            .output()
            .expect("run bad search");
        assert_eq!(
            bad.status.code(),
            Some(1),
            "expected exit 1 for {bad_args:?}"
        );
    }

    // --- Test J: Statelessness guarantee — zero database/index files created under allowed root ---
    let allowed_entries: Vec<PathBuf> = fs::read_dir(&allowed)
        .expect("read allowed")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .collect();
    assert!(
        allowed_entries.is_empty(),
        "search must be 100% stateless and never write into --allow-root: {allowed_entries:?}"
    );
}

#[test]
fn search_cli_sqlite_harnesses_strictly_readonly_and_isolated() {
    let dir = tempdir().expect("tempdir");
    let allowed = dir.path().join("allowed_repo");
    let other = dir.path().join("other_repo");
    let store = dir.path().join("store");
    fs::create_dir_all(&allowed).expect("mkdir allowed");
    fs::create_dir_all(&other).expect("mkdir other");

    let hermes_db = store.join("hermes/state.db");
    let opencode_db = store.join("opencode/opencode.db");
    create_hermes_db(&hermes_db, &allowed, &other);
    create_opencode_db(&opencode_db, &allowed, &other);

    let iso = isolated_harness_args(&store);

    // 1. Search both SQLite harnesses with `--since 2025-01-01`
    let out = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("needle_sqlite_hit")
        .arg("--since")
        .arg("2025-01-01")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run sqlite search");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    let rep: Value = serde_json::from_str(&stdout).expect("parse sqlite search json");
    let hits = rep["hits"].as_array().expect("hits");
    // Only `hermes-in-recent` (2 matches) and `oc-in-1` (1 match) should match!
    // `hermes-in-old` is skipped by `--since`; `hermes-out-secret`, `hermes-mixed-row`, `oc-out-2` are skipped by `--allow-root`!
    assert_eq!(hits.len(), 2, "hits: {hits:?}");
    let ids: Vec<&str> = hits
        .iter()
        .filter_map(|h| h["session_id"].as_str())
        .collect();
    assert_eq!(ids, vec!["hermes-in-recent", "oc-in-1"]);
    assert_eq!(hits[0]["match_count"], 2);
    assert_eq!(hits[1]["signals"]["tool_errors"], 1);
    assert_eq!(hits[1]["signals"]["last_tool_errored"], true);
    assert_eq!(hits[1]["signals"]["last_stop_reason"], "errored");
    assert_eq!(rep["skipped_before_since"], 1);
    assert_eq!(rep["skipped_outside_roots"], 3);

    // Zero raw trace text / secret strings / outside IDs on stdout
    for forbidden in [
        "SYNTHETIC_PRIVATE_BODY_HERMES_001",
        "SYNTHETIC_OPENCODE_SECRET_42",
        "OUTSIDE_HERMES_PAYLOAD",
        "OUTSIDE_OPENCODE",
        "UNRELATED_TABLE",
        "hermes-out-secret",
        "hermes-mixed-row",
        "oc-out-2",
    ] {
        assert!(
            !stdout.contains(forbidden),
            "SQLite search stdout leaked `{forbidden}`:\n{stdout}"
        );
    }

    // 2. `--harness opencode --has-tool-errors` returns ONLY `oc-in-1`
    let out_oc = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("--harness")
        .arg("opencode")
        .arg("--has-tool-errors")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run opencode only search");
    assert!(out_oc.status.success());
    let rep_oc: Value = serde_json::from_slice(&out_oc.stdout).expect("parse oc json");
    assert_eq!(rep_oc["hits"].as_array().expect("hits").len(), 1);
    assert_eq!(rep_oc["hits"][0]["harness"], "opencode");
    assert_eq!(rep_oc["hits"][0]["session_id"], "oc-in-1");

    // 3. `capabilities --json` advertises `search`
    let caps_out = Command::new(bin())
        .args(["capabilities", "--json"])
        .output()
        .expect("run capabilities");
    assert!(caps_out.status.success());
    let caps: Value = serde_json::from_slice(&caps_out.stdout).expect("parse caps");
    let cmds = caps["commands"].as_array().expect("commands array");
    assert!(
        cmds.iter().any(|c| c.as_str() == Some("search")),
        "capabilities must advertise `search`: {cmds:?}"
    );
}

#[test]
fn search_cli_rejects_mid_file_cwd_drift_and_excludes_opaque_ciphertext() {
    let dir = tempdir().expect("tempdir");
    let allowed = dir.path().join("allowed_repo");
    let outside = dir.path().join("outside_repo");
    let store = dir.path().join("store");
    let claude_dir = store.join("claude/proj");
    let codex_dir = store.join("codex/2026");
    for d in [&allowed, &outside, &claude_dir, &codex_dir] {
        fs::create_dir_all(d).expect("mkdir");
    }

    // 1. Mid-file cwd drift on line 25 (past the 16-line header) must fail closed!
    let mut drifted = Vec::new();
    for i in 1..=24 {
        drifted.push(
            json!({
                "type": "user",
                "sessionId": "drifted-cli",
                "cwd": allowed,
                "message": {"role": "user", "content": format!("turn {i} unique_drift_token")}
            })
            .to_string(),
        );
    }
    drifted.push(
        json!({
            "type": "user",
            "sessionId": "drifted-cli",
            "cwd": outside,
            "message": {"role": "user", "content": "switched outside repo"}
        })
        .to_string(),
    );
    fs::write(claude_dir.join("drifted.jsonl"), drifted.join("\n") + "\n").expect("write drifted");

    // 2. Opaque ciphertext only match (`encrypted_content`, `encrypted_reasoning`, `thoughtSignature`)
    fs::write(
        codex_dir.join("cipher_only.jsonl"),
        format!(
            "{}\n{}\n{}\n",
            json!({"type": "session_meta", "payload": {"id": "cipher-cli", "cwd": allowed, "source": "cli"}}),
            json!({"type": "response_item", "payload": {"type": "reasoning", "encrypted_content": "enc_unique_drift_token", "encrypted_reasoning": "enc2_unique_drift_token"}}),
            json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "thoughtSignature": "sig_unique_drift_token", "content": [{"type": "output_text", "text": "clean"}]}}),
        ),
    )
    .expect("write cipher_only");

    // 3. Clean allowed session with a genuine match
    fs::write(
        codex_dir.join("clean_ok.jsonl"),
        format!(
            "{}\n{}\n",
            json!({"type": "session_meta", "payload": {"id": "clean-cli", "cwd": allowed, "source": "cli"}}),
            json!({"type": "event_msg", "payload": {"type": "user_message", "message": "Real unique_drift_token hit"}}),
        ),
    )
    .expect("write clean_ok");

    let iso = isolated_harness_args(&store);
    let out = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("unique_drift_token")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run search drift+cipher");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    let rep: Value = serde_json::from_str(&stdout).expect("parse json");

    assert_eq!(rep["scanned_sessions"], 3);
    // Anti-oracle invariant: post-Stage-0 mid-file drift collapses into `prefiltered_out`
    // alongside cipher-only prefilter rejection so `skipped_outside_roots` is not a 1-bit oracle.
    assert_eq!(rep["skipped_outside_roots"], 0);
    assert_eq!(rep["prefiltered_out"], 2);
    let hits = rep["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["session_id"], "clean-cli");
    assert_eq!(hits[0]["match_count"], 1);
    assert!(!stdout.contains("drifted-cli"));
    assert!(!stdout.contains("cipher-cli"));
}

#[test]
fn search_cli_antigravity_symlink_db_dual_id_and_hermes_float_timestamps() {
    let dir = tempdir().expect("tempdir");
    let allowed = dir.path().join("allowed_repo");
    let outside = dir.path().join("outside_repo");
    let store = dir.path().join("store");
    let claude_dir = store.join("claude/proj");
    let ag_root = store.join("antigravity");
    let ag_brain = ag_root.join("brain");
    let hermes_dir = store.join("hermes");
    for d in [&allowed, &outside, &claude_dir, &ag_brain, &hermes_dir] {
        fs::create_dir_all(d).expect("mkdir");
    }

    // 1. Unsanitized sessionId (contains spaces / email / ANSI escape) must never be printed
    fs::write(
        claude_dir.join("bad_sid.jsonl"),
        format!(
            "{}\n",
            json!({
                "type": "user",
                "sessionId": "bad\x1b[31m alice@example.org",
                "cwd": allowed,
                "message": {"role": "user", "content": "audit_needle_77"}
            })
        ),
    )
    .expect("write bad_sid");

    // 2. Hermes SQLite with REAL float `updated_at` timestamp (year 2027)
    let hermes_db = hermes_dir.join("state.db");
    let hconn = Connection::open(&hermes_db).expect("open hermes");
    hconn
        .execute_batch(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, cwd TEXT, updated_at REAL, metadata TEXT);
             CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, cwd TEXT);",
        )
        .expect("create hermes real schema");
    hconn
        .execute(
            "INSERT INTO sessions (id, cwd, updated_at, metadata) VALUES (?1, ?2, ?3, ?4)",
            (
                "hermes-real-ts",
                allowed.to_string_lossy().as_ref(),
                1_800_000_000.5f64,
                "{}",
            ),
        )
        .expect("insert hermes float session");
    hconn
        .execute(
            "INSERT INTO messages (id, session_id, role, content, cwd) VALUES (1, 'hermes-real-ts', 'user', 'audit_needle_77 float ts', ?1)",
            [allowed.to_string_lossy().as_ref()],
        )
        .expect("insert hermes float msg");
    drop(hconn);

    // 3. Antigravity dual-ID check: transcript has inline conversation_id="inline-ok" (allowed in DB),
    //    but lives in directory `path-outside` (outside in DB) -> MUST fail closed!
    let ag_log_dir = ag_brain.join("path-outside/.system_generated/logs");
    fs::create_dir_all(&ag_log_dir).expect("mkdir ag_log_dir");
    fs::write(
        ag_log_dir.join("transcript.jsonl"),
        format!(
            "{}\n",
            json!({"conversation_id": "inline-ok", "role": "user", "content": "audit_needle_77"})
        ),
    )
    .expect("write ag dual");

    let ag_db = ag_root.join("conversation_summaries.db");
    let ag_conn = Connection::open(&ag_db).expect("open ag db");
    ag_conn
        .execute_batch(
            "CREATE TABLE conversation_summaries (conversation_id TEXT PRIMARY KEY, workspace_uris TEXT NOT NULL);",
        )
        .expect("create ag table");
    ag_conn
        .execute(
            "INSERT INTO conversation_summaries (conversation_id, workspace_uris) VALUES (?1, ?2)",
            (
                "inline-ok",
                json!([format!("file://{}", allowed.display())]).to_string(),
            ),
        )
        .expect("insert inline-ok");
    ag_conn
        .execute(
            "INSERT INTO conversation_summaries (conversation_id, workspace_uris) VALUES (?1, ?2)",
            (
                "path-outside",
                json!([format!("file://{}", outside.display())]).to_string(),
            ),
        )
        .expect("insert path-outside");
    drop(ag_conn);

    let iso = isolated_harness_args(&store);
    let out = Command::new(bin())
        .arg("search")
        .arg("--allow-root")
        .arg(&allowed)
        .arg("audit_needle_77")
        .arg("--since")
        .arg("2025-01-01T00:00:00+00:00")
        .arg("--json")
        .args(&iso)
        .output()
        .expect("run audit search");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    let rep: Value = serde_json::from_str(&stdout).expect("parse json");
    let hits = rep["hits"].as_array().expect("hits");
    // Expect Claude (bad_sid with session_id omitted!) + Hermes float ts; Antigravity dual-ID rejected!
    assert_eq!(hits.len(), 2, "hits: {hits:?}");
    assert!(!stdout.contains("alice@example.org"));
    assert!(!stdout.contains("\x1b"));
    assert!(!stdout.contains("inline-ok"));
    assert!(hits.iter().any(|h| h["session_id"] == "hermes-real-ts"));
    assert!(
        hits.iter()
            .any(|h| h["harness"] == "claude-code" && h.get("session_id").is_none())
    );

    // 4. Replace Antigravity conversation_summaries.db with a symlink -> MUST fail closed (exit code 2)!
    #[cfg(unix)]
    {
        let real_db = dir.path().join("moved_summaries.db");
        fs::rename(&ag_db, &real_db).expect("move db");
        std::os::unix::fs::symlink(&real_db, &ag_db).expect("symlink ag db");

        let sym_out = Command::new(bin())
            .arg("search")
            .arg("--allow-root")
            .arg(&allowed)
            .arg("--harness")
            .arg("antigravity")
            .arg("--json")
            .args(&iso)
            .output()
            .expect("run symlink ag db search");
        assert_eq!(
            sym_out.status.code(),
            Some(2),
            "symlinked conversation_summaries.db must fail closed with exit 2 (stderr: {})",
            String::from_utf8_lossy(&sym_out.stderr)
        );
    }
}
