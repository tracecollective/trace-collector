//! Comprehensive synthetic tests for Gate 4b:
//! - Pi JSONL, Hermes SQLite (read-only per-row isolation), and Antigravity (`transcript.jsonl`)
//! - Incremental per-project workspace loop (auto-`.gitignore`, `list`, `grep`, `reject`)
//! - Recall-first masked-by-default `ratatui` review TUI (headless state machine, `TestBackend`,
//!   non-TTY text, `--json`, and mandatory Gitleaks non-bypass)

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use rusqlite::Connection;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use tempfile::tempdir;
use trace_collector::detector::RulesOnlyDetector;
use trace_collector::discover::{DiscoverOptions, Harness, discover_sessions};
use trace_collector::envelope::{PackageOptions, package_envelope_v1};
use trace_collector::error::ExitCode;
use trace_collector::gitleaks::probe_gitleaks;
use trace_collector::harnesses::hermes::extract_hermes_session_jsonl;
use trace_collector::harnesses::opencode::{extract_opencode_session_jsonl, is_opencode_sqlite_db};
use trace_collector::provenance::AllowRoots;
use trace_collector::redactor::{OpaqueCiphertextPolicy, RedactOptions, redact_jsonl};
use trace_collector::review_tui::{
    BANNER_AMBER_WARNINGS, BANNER_MANDATORY_GITLEAKS_HOLD, BANNER_NO_AUTOMATED_FINDINGS,
    BannerSeverity, ColorMode, FilterMode, ReviewAction, ReviewKey, draw_ui, load_review_target,
};
use trace_collector::workspace::{
    CaseSensitivity, DismissalRequest, FindingMandate, HoldOrigin, RecordHeldInput,
    RecordPreparedInput, SessionStatus, WORKSPACE_STATE_FORMAT, Workspace,
    ensure_workspace_gitignore,
};

fn create_synthetic_hermes_db(db_path: &Path, allowed_proj: &Path, other_proj: &Path) {
    let conn = Connection::open(db_path).expect("create synthetic hermes sqlite db");
    conn.execute_batch(
        "CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            cwd TEXT,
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
    .expect("create schema");

    conn.execute(
        "INSERT INTO sessions (id, cwd, metadata) VALUES (?1, ?2, ?3)",
        (
            "hermes-allowed-1",
            allowed_proj.to_string_lossy().as_ref(),
            "{}",
        ),
    )
    .expect("insert allowed session");

    conn.execute(
        "INSERT INTO sessions (id, cwd, metadata) VALUES (?1, ?2, ?3)",
        (
            "hermes-other-2",
            other_proj.to_string_lossy().as_ref(),
            "{}",
        ),
    )
    .expect("insert other session");

    conn.execute(
        "INSERT INTO sessions (id, cwd, metadata) VALUES (?1, NULL, ?2)",
        ("hermes-no-cwd-3", "{}"),
    )
    .expect("insert no-cwd session");

    conn.execute(
        "INSERT INTO sessions (id, cwd, metadata) VALUES (?1, ?2, ?3)",
        (
            "hermes-mixed-row-4",
            allowed_proj.to_string_lossy().as_ref(),
            "{}",
        ),
    )
    .expect("insert mixed-row session");

    conn.execute(
        "INSERT INTO messages (id, session_id, role, content, cwd) VALUES (1, 'hermes-allowed-1', 'user', 'Fix parser bug for alice@example.org', ?1)",
        [allowed_proj.to_string_lossy().as_ref()],
    )
    .expect("insert allowed msg 1");
    conn.execute(
        "INSERT INTO messages (id, session_id, role, content, cwd) VALUES (2, 'hermes-allowed-1', 'assistant', 'Updated parser cleanly.', ?1)",
        [allowed_proj.to_string_lossy().as_ref()],
    )
    .expect("insert allowed msg 2");

    conn.execute(
        "INSERT INTO messages (id, session_id, role, content, cwd) VALUES (3, 'hermes-other-2', 'user', 'TOP_SECRET_OTHER_PROJECT_PAYLOAD', ?1)",
        [other_proj.to_string_lossy().as_ref()],
    )
    .expect("insert other msg");

    // Session 4 has an allowed session cwd, but a message row pointing to other_proj.
    conn.execute(
        "INSERT INTO messages (id, session_id, role, content, cwd) VALUES (4, 'hermes-mixed-row-4', 'user', 'Cross-project message leak', ?1)",
        [other_proj.to_string_lossy().as_ref()],
    )
    .expect("insert mixed-row msg");

    conn.execute(
        "INSERT INTO unrelated_secrets (id, secret_value) VALUES (1, 'UNRELATED_TABLE_DATA')",
        [],
    )
    .expect("insert unrelated table row");
}

#[test]
fn discover_supports_pi_hermes_sqlite_and_antigravity_with_strict_allow_roots() {
    let dir = tempdir().expect("tempdir");
    let allowed = dir.path().join("allowed_repo");
    let other = dir.path().join("other_repo");
    let pi_dir = dir.path().join("pi_sessions");
    let ag_dir = dir.path().join("antigravity_brain");
    let hermes_db = dir.path().join("state.db");

    fs::create_dir_all(&allowed).expect("mkdir allowed");
    fs::create_dir_all(&other).expect("mkdir other");
    fs::create_dir_all(&pi_dir).expect("mkdir pi");
    fs::create_dir_all(ag_dir.join("conv-allowed/.system_generated/logs")).expect("mkdir ag1");
    fs::create_dir_all(ag_dir.join("conv-other/.system_generated/logs")).expect("mkdir ag2");

    // Pi sessions (1 allowed, 1 outside)
    fs::write(
        pi_dir.join("pi-allowed.jsonl"),
        format!(
            concat!(
                "{{\"type\":\"session\",\"version\":3,\"id\":\"pi-sess-1\",\"cwd\":\"{cwd}\"}}\n",
                "{{\"type\":\"message\",\"id\":\"m1\",\"parentId\":null,\"message\":{{\"role\":\"user\",\"content\":\"hello pi\"}}}}\n"
            ),
            cwd = allowed.display()
        ),
    )
    .expect("write pi allowed");
    fs::write(
        pi_dir.join("pi-other.jsonl"),
        format!(
            "{{\"type\":\"session\",\"version\":3,\"id\":\"pi-sess-2\",\"cwd\":\"{}\"}}\n",
            other.display()
        ),
    )
    .expect("write pi other");

    // Antigravity sessions (1 allowed with both transcript.jsonl & transcript_full.jsonl, 1 outside)
    let ag_allowed_logs = ag_dir.join("conv-allowed/.system_generated/logs");
    fs::write(
        ag_allowed_logs.join("transcript.jsonl"),
        format!(
            concat!(
                "{{\"conversation_id\":\"conv-allowed\",\"workspace_roots\":[\"{cwd}\"],\"role\":\"user\",\"content\":\"dogfood antigravity\"}}\n",
                "{{\"conversation_id\":\"conv-allowed\",\"role\":\"assistant\",\"content\":\"done\"}}\n"
            ),
            cwd = allowed.display()
        ),
    )
    .expect("write ag allowed");
    // Sibling transcript_full.jsonl must NOT be double-counted when transcript.jsonl exists.
    fs::write(
        ag_allowed_logs.join("transcript_full.jsonl"),
        format!(
            "{{\"conversation_id\":\"conv-allowed\",\"workspace_roots\":[\"{}\"],\"role\":\"user\",\"content\":\"full\"}}\n",
            allowed.display()
        ),
    )
    .expect("write ag full");
    fs::write(
        ag_dir.join("conv-other/.system_generated/logs/transcript.jsonl"),
        format!(
            "{{\"conversation_id\":\"conv-other\",\"workspace_roots\":[\"{}\"],\"role\":\"user\",\"content\":\"outside\"}}\n",
            other.display()
        ),
    )
    .expect("write ag other");

    // Hermes mixed-project SQLite DB
    create_synthetic_hermes_db(&hermes_db, &allowed, &other);

    let roots = AllowRoots::try_new(&[allowed]).expect("allow roots");
    let report = discover_sessions(
        &roots,
        &DiscoverOptions {
            claude_dir: None,
            codex_dir: None,
            pi_dir: Some(pi_dir),
            hermes_db: Some(hermes_db),
            antigravity_dir: Some(ag_dir),
            opencode_db: None,
            signals: false,
        },
    )
    .expect("discover across all harnesses");

    // Expected matching sessions: 1 Pi + 2 Hermes (allowed-1 & mixed-row-4 have allowed session cwd) + 1 Antigravity = 4
    let harnesses: Vec<Harness> = report.sessions.iter().map(|s| s.harness).collect();
    assert!(harnesses.contains(&Harness::Pi));
    assert!(harnesses.contains(&Harness::Hermes));
    assert!(harnesses.contains(&Harness::Antigravity));
    assert_eq!(
        report
            .sessions
            .iter()
            .filter(|s| s.harness == Harness::Pi)
            .count(),
        1
    );
    assert_eq!(
        report
            .sessions
            .iter()
            .filter(|s| s.harness == Harness::Antigravity)
            .count(),
        1
    );
    assert_eq!(
        report
            .sessions
            .iter()
            .filter(|s| s.harness == Harness::Hermes)
            .count(),
        2
    );
    // Skipped: 1 Pi outside + 2 Hermes (other-2 & no-cwd-3) + 1 Antigravity outside = 4
    assert_eq!(report.skipped_outside_roots, 4);
}

#[test]
fn hermes_sqlite_enforces_per_row_isolation_and_prepares_envelope_v1() {
    let dir = tempdir().expect("tempdir");
    let allowed = dir.path().join("allowed_repo");
    let other = dir.path().join("other_repo");
    let out_dir = dir.path().join("out");
    let db_path = dir.path().join("hermes.db");
    fs::create_dir_all(&allowed).expect("mkdir allowed");
    fs::create_dir_all(&other).expect("mkdir other");
    create_synthetic_hermes_db(&db_path, &allowed, &other);

    let roots = AllowRoots::try_new(&[allowed]).expect("allow roots");

    // 1. Missing session ID -> InvalidInput
    let err = extract_hermes_session_jsonl(&db_path, "", &roots).expect_err("empty session id");
    assert_eq!(err.exit_code(), ExitCode::InvalidInput);

    // 2. Outside-allow-root session -> SafetyBlock
    let err = extract_hermes_session_jsonl(&db_path, "hermes-other-2", &roots)
        .expect_err("outside root session must fail closed");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

    // 3. Session with missing cwd -> SafetyBlock
    let err = extract_hermes_session_jsonl(&db_path, "hermes-no-cwd-3", &roots)
        .expect_err("missing cwd session must fail closed");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

    // 4. Per-row message cwd outside allow_roots -> SafetyBlock
    let err = extract_hermes_session_jsonl(&db_path, "hermes-mixed-row-4", &roots)
        .expect_err("cross-project message row must fail closed");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

    // 5. Allowed session extracts cleanly without leaking unrelated rows/tables
    let jsonl =
        extract_hermes_session_jsonl(&db_path, "hermes-allowed-1", &roots).expect("extract");
    assert!(jsonl.contains("hermes-allowed-1"));
    assert!(!jsonl.contains("TOP_SECRET_OTHER_PROJECT_PAYLOAD"));
    assert!(!jsonl.contains("UNRELATED_TABLE_DATA"));

    let redacted = redact_jsonl(
        &jsonl,
        &db_path,
        &roots,
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect("redact hermes jsonl");
    assert_eq!(redacted.harness, Harness::Hermes);
    assert_eq!(redacted.records.len(), 3);

    if probe_gitleaks().available {
        let pkg = package_envelope_v1(
            &redacted,
            &out_dir,
            PackageOptions {
                emit_atif: false,
                ..Default::default()
            },
        )
        .expect("package hermes envelope-v1");
        assert_eq!(pkg.primary_harness, "hermes");
        assert_eq!(pkg.gitleaks.finding_count, 0);
    }
}

#[test]
fn workspace_auto_gitignore_guards_and_incremental_loop() {
    let dir = tempdir().expect("tempdir");

    // 1. Refuses git repository root (contains .git)
    let fake_repo = dir.path().join("fake_repo");
    fs::create_dir_all(fake_repo.join(".git")).expect("mkdir .git");
    let err = ensure_workspace_gitignore(&fake_repo).expect_err("must refuse git repo root");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

    // 2. Refuses symlinked workspace directory
    #[cfg(unix)]
    {
        let target_dir = dir.path().join("real_ws");
        fs::create_dir_all(&target_dir).expect("mkdir real_ws");
        let link_dir = dir.path().join("link_ws");
        std::os::unix::fs::symlink(&target_dir, &link_dir).expect("symlink");
        let err = ensure_workspace_gitignore(&link_dir).expect_err("must refuse symlink dir");
        assert_eq!(err.exit_code(), ExitCode::SafetyBlock);
    }

    // 3. Auto-drops `*` .gitignore with 0600 permissions inside workspace dir
    let ws_root = dir.path().join("workspace");
    let ws = Workspace::new(&ws_root);
    let state = ws.ensure_initialized(None).expect("init workspace");
    assert_eq!(state.format, WORKSPACE_STATE_FORMAT);
    let gitignore = ws_root.join(".gitignore");
    assert_eq!(
        fs::read_to_string(&gitignore).expect("read .gitignore"),
        "*\n"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&gitignore).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    // 4. Record a prepared session whose source still contains an unredacted secret,
    //    while prepared bytes have the redacted token.
    let source = dir.path().join("raw-session.jsonl");
    fs::write(
        &source,
        "{\"role\":\"user\",\"content\":\"RAW_UNREDACTED_SECRET_DO_NOT_GREP\"}\n",
    )
    .expect("write raw source");

    let prepared_bytes =
        b"{\"role\":\"user\",\"content\":\"hello [REDACTED:SECRET] acme-project\"}\n";
    let report_bytes = b"{\"ok\":true}\n";
    ws.record_prepared(RecordPreparedInput {
        session_id: "sess-ready-1",
        agent: "pi",
        source_path: &source,
        artifact_bytes: prepared_bytes,
        report_bytes,
        archive_sha256: None,
        event_count: 1,
        omission_counts: BTreeMap::from([("secret_redacted".to_owned(), 1)]),
        finding_counts: BTreeMap::new(),
        project: None,
    })
    .expect("record prepared");

    assert!(ws.is_unchanged("sess-ready-1", &source).expect("unchanged"));

    // Mutating source invalidates unchanged fingerprint
    fs::write(
        &source,
        "{\"role\":\"user\",\"content\":\"RAW_UNREDACTED_SECRET_DO_NOT_GREP v2\"}\n",
    )
    .expect("mutate source");
    assert!(!ws.is_unchanged("sess-ready-1", &source).expect("changed"));

    // 5. Grep searches PREPARED bytes ONLY (never opens unredacted source!)
    let leak_hits = ws
        .grep_prepared(
            "RAW_UNREDACTED_SECRET_DO_NOT_GREP",
            CaseSensitivity::Sensitive,
        )
        .expect("grep secret");
    assert!(
        leak_hits.is_empty(),
        "workspace grep must NEVER search unredacted source files"
    );

    let prepared_hits = ws
        .grep_prepared("ACME-PROJECT", CaseSensitivity::Insensitive)
        .expect("grep prepared");
    assert_eq!(prepared_hits.len(), 1);
    assert_eq!(prepared_hits[0].session_id, "sess-ready-1");

    // 6. Record a Gitleaks-held session and verify hard refusal on dismissal
    ws.record_held(RecordHeldInput {
        session_id: "sess-gl-held",
        agent: "antigravity",
        source_path: &source,
        hold_reasons: vec!["gitleaks_findings_present".to_owned()],
        hold_origin: HoldOrigin::MandatoryGitleaks,
        project: None,
        artifact_bytes: None,
        report_bytes: None,
        archive_sha256: None,
        event_count: 1,
        omission_counts: BTreeMap::new(),
        finding_counts: BTreeMap::new(),
    })
    .expect("record held");

    let dismiss_err = ws
        .record_dismissed_finding(
            "sess-gl-held",
            DismissalRequest {
                event_index: 0,
                category: "human_review",
                label: "kept-in-clear",
                mandate: FindingMandate::Optional,
            },
        )
        .expect_err("cannot dismiss on gitleaks-held session");
    assert_eq!(dismiss_err.exit_code(), ExitCode::SafetyBlock);

    // Also refuse mandatory/gitleaks category even on a ready session
    let dismiss_secret_err = ws
        .record_dismissed_finding(
            "sess-ready-1",
            DismissalRequest {
                event_index: 0,
                category: "gitleaks",
                label: "attempt-bypass",
                mandate: FindingMandate::Optional,
            },
        )
        .expect_err("cannot dismiss gitleaks category");
    assert_eq!(dismiss_secret_err.exit_code(), ExitCode::SafetyBlock);

    // 7. Reject removes staged artifacts and updates status
    let rejected = ws
        .reject("sess-ready-1", Some("contains internal codename"))
        .expect("reject");
    assert_eq!(rejected.status, SessionStatus::Rejected);
    assert!(ws.is_rejected("sess-ready-1").expect("is_rejected"));
    assert!(
        !ws_root
            .join("prepared/sess-ready-1.prepared.jsonl")
            .exists()
    );
}

#[test]
fn review_tui_is_masked_by_default_enforces_amber_warnings_and_refuses_gitleaks_bypass() {
    let dir = tempdir().expect("tempdir");
    let ws_root = dir.path().join("workspace");
    let ws = Workspace::new(&ws_root);
    let source = dir.path().join("src.jsonl");
    fs::write(&source, "{}\n").expect("write source");

    let prepared_jsonl = concat!(
        "{\"type\":\"message\",\"role\":\"user\",\"content\":\"Contact [REDACTED:PII] about ticket 42\"}\n",
        "{\"type\":\"message\",\"role\":\"assistant\",\"content\":\"Plain follow-up line\"}\n"
    );
    ws.record_prepared(RecordPreparedInput {
        session_id: "review-ready",
        agent: "pi",
        source_path: &source,
        artifact_bytes: prepared_jsonl.as_bytes(),
        report_bytes: b"{}\n",
        archive_sha256: None,
        event_count: 2,
        omission_counts: BTreeMap::from([("pii_redacted".to_owned(), 1)]),
        finding_counts: BTreeMap::new(),
        project: None,
    })
    .expect("record prepared");

    let mut session = load_review_target("review-ready", &ws_root).expect("load review");

    // 1. Masked by default & honest status text (never "safe" or "clean")
    assert!(!session.reveal);
    let (banner, sev) = session.banner();
    assert_eq!(banner, BANNER_NO_AUTOMATED_FINDINGS);
    assert_eq!(sev, BannerSeverity::Neutral);
    let lower = banner.to_ascii_lowercase();
    assert!(!lower.contains("safe") && !lower.contains("clean"));

    let masked_text = session.render_text(ColorMode::Plain);
    assert!(masked_text.contains("MASKED (default)"));
    assert!(masked_text.contains("[MASKED: [REDACTED:PII]"));
    assert!(!masked_text.contains("about ticket 42"));

    // 2. Render headless with ratatui::backend::TestBackend (masked)
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|f| draw_ui(f, &session))
        .expect("draw masked ui");
    let buf_str = format!("{:?}", terminal.backend().buffer());
    assert!(buf_str.contains("MASKED"));

    // 3. Toggle reveal ('r') shows local context; pressing 'r' again masks it
    assert_eq!(
        session.handle_key(ReviewKey::ToggleReveal),
        ReviewAction::Continue
    );
    assert!(session.reveal);
    let revealed_text = session.render_text(ColorMode::Plain);
    assert!(revealed_text.contains("about ticket 42"));

    session.handle_key(ReviewKey::ToggleReveal);
    assert!(!session.reveal);

    // 4. Category filter ('t') cycles All -> Redactions -> Warnings -> All
    session.handle_key(ReviewKey::CycleFilter);
    assert_eq!(session.filter_mode, FilterMode::Redactions);
    assert_eq!(session.visible_indices(), vec![0]);

    session.handle_key(ReviewKey::CycleFilter);
    assert_eq!(session.filter_mode, FilterMode::Warnings);
    assert!(session.visible_indices().is_empty());

    session.handle_key(ReviewKey::CycleFilter);
    assert_eq!(session.filter_mode, FilterMode::All);

    // 5. Non-mandatory dismiss ('d') produces prominent AMBER WARNING kept-in-clear banner
    session.handle_key(ReviewKey::DismissNonMandatory);
    let (amber_banner, amber_sev) = session.banner();
    assert_eq!(amber_banner, BANNER_AMBER_WARNINGS);
    assert_eq!(amber_sev, BannerSeverity::Amber);
    assert!(
        session
            .amber_callouts()
            .iter()
            .any(|c| c.contains("AMBER WARNING") && c.contains("Kept in clear"))
    );

    terminal
        .draw(|f| draw_ui(f, &session))
        .expect("draw amber warning ui");

    // 6. Mandatory Gitleaks hold CANNOT be dismissed or bypassed
    ws.record_held(RecordHeldInput {
        session_id: "review-gl-held",
        agent: "antigravity",
        source_path: &source,
        hold_reasons: vec!["gitleaks_findings_present".to_owned()],
        hold_origin: HoldOrigin::MandatoryGitleaks,
        project: None,
        artifact_bytes: None,
        report_bytes: None,
        archive_sha256: None,
        event_count: 1,
        omission_counts: BTreeMap::new(),
        finding_counts: BTreeMap::new(),
    })
    .expect("record gitleaks hold");

    let mut held_session = load_review_target("review-gl-held", &ws_root).expect("load held");
    let (gl_banner, gl_sev) = held_session.banner();
    assert_eq!(gl_banner, BANNER_MANDATORY_GITLEAKS_HOLD);
    assert_eq!(gl_sev, BannerSeverity::Red);
    assert!(!held_session.dismiss_selected());
    assert!(held_session.gitleaks_held);
    assert!(held_session.dismissed_findings.is_empty());
    assert!(
        held_session
            .status_message
            .contains("cannot be dismissed or bypassed")
    );

    terminal
        .draw(|f| draw_ui(f, &held_session))
        .expect("draw gitleaks hold ui");

    // 7. Quit key returns ReviewAction::Quit
    assert_eq!(session.handle_key(ReviewKey::Quit), ReviewAction::Quit);
}

#[test]
fn cli_workspace_and_review_subcommands_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_trace-collector");
    let dir = tempdir().expect("tempdir");
    let ws_root = dir.path().join("ws");
    let ws = Workspace::new(&ws_root);
    let source = dir.path().join("src.jsonl");
    fs::write(
        &source,
        "{\"role\":\"user\",\"content\":\"RAW_SECRET_ONLY_IN_SOURCE\"}\n",
    )
    .expect("write source");

    ws.record_prepared(RecordPreparedInput {
        session_id: "cli-sess-1",
        agent: "antigravity",
        source_path: &source,
        artifact_bytes: b"{\"role\":\"user\",\"content\":\"cleared trace [REDACTED:PII]\"}\n",
        report_bytes: b"{}\n",
        archive_sha256: None,
        event_count: 1,
        omission_counts: BTreeMap::new(),
        finding_counts: BTreeMap::new(),
        project: None,
    })
    .expect("record prepared");

    ws.record_held(RecordHeldInput {
        session_id: "cli-sess-gl",
        agent: "hermes",
        source_path: &source,
        hold_reasons: vec!["gitleaks_findings_present".to_owned()],
        hold_origin: HoldOrigin::MandatoryGitleaks,
        project: None,
        artifact_bytes: None,
        report_bytes: None,
        archive_sha256: None,
        event_count: 1,
        omission_counts: BTreeMap::new(),
        finding_counts: BTreeMap::new(),
    })
    .expect("record held");

    // 1. workspace list --ready --json
    let out = Command::new(bin)
        .args([
            "workspace",
            "list",
            "--ready",
            "--workspace",
            ws_root.to_str().expect("utf8 path"),
            "--json",
        ])
        .output()
        .expect("run workspace list");
    assert!(out.status.success());
    let list_json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse list");
    assert_eq!(list_json["count"], 1);
    assert_eq!(list_json["sessions"][0]["session_id"], "cli-sess-1");

    // 2. workspace grep --json (prepared bytes only!)
    let out = Command::new(bin)
        .args([
            "workspace",
            "grep",
            "cleared trace",
            "--workspace",
            ws_root.to_str().expect("utf8 path"),
            "--json",
        ])
        .output()
        .expect("run workspace grep");
    assert!(out.status.success());
    let grep_json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse grep");
    assert_eq!(grep_json["searched"], "prepared_only");
    assert_eq!(grep_json["count"], 1);

    // 3. review <ready-id> --json -> exit 0, masked by default, human_review_required: true
    let out = Command::new(bin)
        .args([
            "review",
            "cli-sess-1",
            "--workspace",
            ws_root.to_str().expect("utf8 path"),
            "--json",
        ])
        .output()
        .expect("run review ready");
    assert!(out.status.success());
    let rev_json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse review");
    assert_eq!(rev_json["masked"], true);
    assert_eq!(rev_json["human_review_required"], true);
    assert_eq!(rev_json["banner"], BANNER_NO_AUTOMATED_FINDINGS);

    // 4. review <gitleaks-held-id> --json -> exit 2 (SafetyBlock)
    let out = Command::new(bin)
        .args([
            "review",
            "cli-sess-gl",
            "--workspace",
            ws_root.to_str().expect("utf8 path"),
            "--json",
        ])
        .output()
        .expect("run review held");
    assert_eq!(out.status.code(), Some(2));
    let held_json: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("parse held review");
    assert_eq!(held_json["gitleaks_held"], true);
    assert_eq!(held_json["banner"], BANNER_MANDATORY_GITLEAKS_HOLD);

    // 5. workspace reject <id> --reason ... --json
    let out = Command::new(bin)
        .args([
            "workspace",
            "reject",
            "cli-sess-1",
            "--reason",
            "do not share",
            "--workspace",
            ws_root.to_str().expect("utf8 path"),
            "--json",
        ])
        .output()
        .expect("run workspace reject");
    assert!(out.status.success());
    let rej_json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse reject");
    assert_eq!(rej_json["status"], "rejected");
    assert_eq!(rej_json["reason"], "do not share");

    // 6. capabilities --json advertises all 6 harnesses + workspace & review commands
    let out = Command::new(bin)
        .args(["capabilities", "--json"])
        .output()
        .expect("run capabilities");
    assert!(out.status.success());
    let caps: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse caps");
    let harnesses = caps["supported_harnesses"]
        .as_array()
        .expect("harnesses array");
    assert_eq!(harnesses.len(), 6);
}

#[test]
fn held_session_preserves_full_metadata_and_review_artifact() {
    let dir = tempdir().expect("tempdir");
    let ws_root = dir.path().join("ws");
    let ws = Workspace::new(&ws_root);
    let source = dir.path().join("ignored.jsonl");
    fs::write(
        &source,
        "{\"role\":\"user\",\"content\":\"raw\"}\n{\"role\":\"assistant\",\"content\":\"done\"}\n",
    )
    .expect("write source");

    let prepared_bytes = b"{\"role\":\"user\",\"content\":\"[OMITTED:ignored_file]\"}\n{\"role\":\"assistant\",\"content\":\"done [REDACTED:EMAIL]\"}\n";
    let report_bytes = b"{\"held_for_review\":true}\n";
    let mut omissions = BTreeMap::new();
    omissions.insert("ignored_file".to_owned(), 1);
    omissions.insert("pii_redacted".to_owned(), 1);

    let rec = ws
        .record_held(RecordHeldInput {
            session_id: "sess-review-held",
            agent: "codex",
            source_path: &source,
            hold_reasons: vec!["ignored_file_reference_omitted".to_owned()],
            hold_origin: HoldOrigin::Review,
            project: None,
            artifact_bytes: Some(prepared_bytes),
            report_bytes: Some(report_bytes),
            archive_sha256: None,
            event_count: 2,
            omission_counts: omissions.clone(),
            finding_counts: BTreeMap::new(),
        })
        .expect("record held review session");

    assert_eq!(rec.status, SessionStatus::Held);
    assert!(!rec.gitleaks_held);
    assert_eq!(rec.event_count, 2);
    assert_eq!(rec.prepared_bytes, prepared_bytes.len() as u64);
    assert!(rec.artifact_sha256.is_some());
    assert!(rec.prepared_path.is_some());
    assert_eq!(rec.omission_counts, omissions);
    assert_eq!(
        rec.hold_reasons,
        vec!["ignored_file_reference_omitted".to_owned()]
    );

    // Reload via workspace list and review loader to verify full persistence.
    let listed = ws
        .list_sessions(Some(&[SessionStatus::Held]))
        .expect("list held");
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].event_count, 2);
    assert_eq!(listed[0].prepared_bytes, prepared_bytes.len() as u64);
    assert_eq!(listed[0].artifact_sha256, rec.artifact_sha256);
    assert_eq!(listed[0].omission_counts, omissions);

    let review = load_review_target("sess-review-held", &ws_root).expect("load held review");
    assert_eq!(review.events.len(), 2);
    assert_eq!(review.artifact_sha256, rec.artifact_sha256);
    assert_eq!(review.omission_counts, omissions);
    assert_eq!(
        review.hold_reasons,
        vec!["ignored_file_reference_omitted".to_owned()]
    );
}

fn create_synthetic_opencode_db(db_path: &Path, allowed_proj: &Path, other_proj: &Path) {
    let conn = Connection::open(db_path).expect("create synthetic opencode sqlite db");
    conn.execute_batch(
        "CREATE TABLE project (
            id TEXT PRIMARY KEY,
            worktree TEXT NOT NULL,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL,
            sandboxes TEXT NOT NULL
        );
        CREATE TABLE session_v2 (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            slug TEXT NOT NULL,
            directory TEXT NOT NULL,
            title TEXT,
            version TEXT NOT NULL,
            model TEXT,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL
        );
        CREATE TABLE session_message (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            type TEXT NOT NULL,
            seq INTEGER NOT NULL,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL,
            data TEXT NOT NULL
        );
        CREATE TABLE session (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            slug TEXT NOT NULL,
            directory TEXT NOT NULL,
            title TEXT NOT NULL,
            version TEXT NOT NULL,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL
        );
        CREATE TABLE message (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL,
            data TEXT NOT NULL
        );
        CREATE TABLE part (
            id TEXT PRIMARY KEY,
            message_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL,
            data TEXT NOT NULL
        );
        CREATE TABLE credential (
            id TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            value TEXT NOT NULL,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL
        );",
    )
    .expect("create opencode schema");

    let allowed_str = allowed_proj.to_string_lossy();
    let other_str = other_proj.to_string_lossy();

    // v2 allowed session
    conn.execute(
        "INSERT INTO session_v2 (id, project_id, slug, directory, title, version, model, time_created, time_updated)
         VALUES ('oc-v2-allowed', 'proj-1', 'allowed', ?1, 'Fix bug', '1.0', 'anthropic/claude-sonnet-4-20250514', 1000, 1005)",
        [allowed_str.as_ref()],
    )
    .expect("insert v2 allowed");
    conn.execute(
        "INSERT INTO session_message (id, session_id, type, seq, time_created, time_updated, data)
         VALUES ('sm-1', 'oc-v2-allowed', 'user', 1, 1001, 1001, ?1)",
        [serde_json::json!({
            "text": "Investigate issue for alice@example.org",
            "time": 1001
        })
        .to_string()],
    )
    .expect("insert v2 user msg");
    let synthetic_pat = format!("{}_{}", "ghp", "abcdefghijklmnopqrstuvwxyz123456");
    conn.execute(
        "INSERT INTO session_message (id, session_id, type, seq, time_created, time_updated, data)
         VALUES ('sm-2', 'oc-v2-allowed', 'assistant', 2, 1002, 1002, ?1)",
        [serde_json::json!({
            "model": "anthropic/claude-sonnet-4-20250514",
            "finish": "stop",
            "content": [
                {"type": "text", "text": "Running shell check"},
                {
                    "type": "tool",
                    "id": "call-exec-1",
                    "name": "execute",
                    "state": {
                        "status": "completed",
                        "input": {"command": format!("echo {synthetic_pat}")},
                        "content": "done"
                    }
                }
            ]
        })
        .to_string()],
    )
    .expect("insert v2 assistant msg");

    // v2 outside-root session
    conn.execute(
        "INSERT INTO session_v2 (id, project_id, slug, directory, title, version, model, time_created, time_updated)
         VALUES ('oc-v2-other', 'proj-2', 'other', ?1, 'Secret repo', '1.0', 'gpt-5', 2000, 2005)",
        [other_str.as_ref()],
    )
    .expect("insert v2 other");
    conn.execute(
        "INSERT INTO session_message (id, session_id, type, seq, time_created, time_updated, data)
         VALUES ('sm-other', 'oc-v2-other', 'user', 1, 2001, 2001, '{\"text\":\"TOP_SECRET_OTHER_OPENCODE_PROJECT\"}')",
        [],
    )
    .expect("insert v2 other msg");

    // v2 mixed-project row leak attempt (session directory allowed, message data embeds other_proj cwd)
    conn.execute(
        "INSERT INTO session_v2 (id, project_id, slug, directory, title, version, model, time_created, time_updated)
         VALUES ('oc-v2-mixed', 'proj-1', 'mixed', ?1, 'Mixed', '1.0', 'gpt-5', 3000, 3005)",
        [allowed_str.as_ref()],
    )
    .expect("insert v2 mixed");
    conn.execute(
        "INSERT INTO session_message (id, session_id, type, seq, time_created, time_updated, data)
         VALUES ('sm-mixed', 'oc-v2-mixed', 'user', 1, 3001, 3001, ?1)",
        [serde_json::json!({
            "cwd": other_str.as_ref(),
            "text": "Cross-project leak"
        })
        .to_string()],
    )
    .expect("insert v2 mixed msg");

    // v1 allowed session with message + part
    conn.execute(
        "INSERT INTO session (id, project_id, slug, directory, title, version, time_created, time_updated)
         VALUES ('oc-v1-allowed', 'proj-1', 'v1-allowed', ?1, 'Legacy session', '0.9', 4000, 4005)",
        [allowed_str.as_ref()],
    )
    .expect("insert v1 allowed");
    conn.execute(
        "INSERT INTO message (id, session_id, time_created, time_updated, data)
         VALUES ('m-v1-1', 'oc-v1-allowed', 4001, 4001, ?1)",
        [serde_json::json!({
            "role": "assistant",
            "path": {"cwd": allowed_str.as_ref(), "root": allowed_str.as_ref()}
        })
        .to_string()],
    )
    .expect("insert v1 msg");
    conn.execute(
        "INSERT INTO part (id, message_id, session_id, time_created, time_updated, data)
         VALUES ('p-v1-1', 'm-v1-1', 'oc-v1-allowed', 4002, 4002, ?1)",
        [serde_json::json!({
            "type": "tool",
            "callID": "tc-v1-1",
            "tool": "grep",
            "state": {"status": "completed", "output": "Found bob@example.org"}
        })
        .to_string()],
    )
    .expect("insert v1 part");

    // Sensitive unrelated table that must NEVER be touched
    conn.execute(
        "INSERT INTO credential (id, label, value, time_created, time_updated)
         VALUES ('cred-1', 'api', 'OPENCODE_CREDENTIAL_TABLE_SECRET', 1, 1)",
        [],
    )
    .expect("insert credential");
}

#[test]
fn opencode_sqlite_enforces_isolation_discovers_and_prepares_atif_v2() {
    let dir = tempdir().expect("tempdir");
    let allowed = dir.path().join("allowed_repo");
    let other = dir.path().join("other_repo");
    let out_dir = dir.path().join("out");
    let db_path = dir.path().join("opencode.db");
    fs::create_dir_all(&allowed).expect("mkdir allowed");
    fs::create_dir_all(&other).expect("mkdir other");
    create_synthetic_opencode_db(&db_path, &allowed, &other);

    assert!(is_opencode_sqlite_db(&db_path));

    // Capabilities advertises all 6 harnesses including opencode.
    let caps = trace_collector::explain::capabilities();
    assert_eq!(caps.supported_harnesses.len(), 6);
    assert!(caps.supported_harnesses.contains(&"opencode"));

    let roots = AllowRoots::try_new(&[allowed]).expect("allow roots");

    // 1. Discovery finds only allowed sessions (oc-v2-allowed, oc-v2-mixed, oc-v1-allowed) and skips oc-v2-other.
    let report = discover_sessions(
        &roots,
        &DiscoverOptions {
            opencode_db: Some(db_path.clone()),
            ..DiscoverOptions::default()
        },
    )
    .expect("discover opencode");
    assert_eq!(report.scanned_files, 4);
    assert_eq!(report.skipped_outside_roots, 1);
    assert_eq!(report.sessions.len(), 3);
    assert!(
        report
            .sessions
            .iter()
            .all(|s| s.harness == Harness::OpenCode)
    );

    // 2. Empty session ID -> InvalidInput
    let err = extract_opencode_session_jsonl(&db_path, "", &roots).expect_err("empty session");
    assert_eq!(err.exit_code(), ExitCode::InvalidInput);

    // 3. Outside-root session -> SafetyBlock
    let err = extract_opencode_session_jsonl(&db_path, "oc-v2-other", &roots)
        .expect_err("outside root must fail closed");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

    // 4. Per-row message cwd outside allow_roots -> SafetyBlock
    let err = extract_opencode_session_jsonl(&db_path, "oc-v2-mixed", &roots)
        .expect_err("cross-project message row must fail closed");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

    // 5. Symlink refusal
    #[cfg(unix)]
    {
        let link_db = dir.path().join("link-opencode.db");
        std::os::unix::fs::symlink(&db_path, &link_db).expect("symlink db");
        let err = extract_opencode_session_jsonl(&link_db, "oc-v2-allowed", &roots)
            .expect_err("symlink db must fail closed");
        assert_eq!(err.exit_code(), ExitCode::SafetyBlock);
    }

    // 6. Allowed v2 session extracts cleanly, redacts, and produces ATIF v2.0 actions
    let jsonl_v2 =
        extract_opencode_session_jsonl(&db_path, "oc-v2-allowed", &roots).expect("extract v2");
    assert!(!jsonl_v2.contains("TOP_SECRET_OTHER_OPENCODE_PROJECT"));
    assert!(!jsonl_v2.contains("OPENCODE_CREDENTIAL_TABLE_SECRET"));

    let redacted_v2 = redact_jsonl(
        &jsonl_v2,
        &db_path,
        &roots,
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect("redact opencode v2");
    assert_eq!(redacted_v2.harness, Harness::OpenCode);
    assert_eq!(redacted_v2.records.len(), 3);

    if probe_gitleaks().available {
        let pkg = package_envelope_v1(
            &redacted_v2,
            &out_dir,
            PackageOptions {
                emit_atif: true,
                ..Default::default()
            },
        )
        .expect("package opencode envelope-v1 + atif");
        assert_eq!(pkg.primary_harness, "opencode");
        assert_eq!(pkg.gitleaks.finding_count, 0);
        let atif_path = pkg.atif_path.expect("atif path");
        let atif_raw = fs::read_to_string(&atif_path).expect("read atif");
        let step3: serde_json::Value =
            serde_json::from_str(atif_raw.lines().nth(4).expect("step 3 line"))
                .expect("parse step 3");
        assert_eq!(step3["type"], "step");
        assert_eq!(step3["step"]["actions"][0]["name"], "execute");
        assert_eq!(
            step3["step"]["actions"][0]["canonical"]["type"],
            "shell_command"
        );
        assert!(
            step3["step"]["content"][0]["text"]
                .as_str()
                .expect("step 3 content")
                .contains("[REDACTED:SECRET_TOKEN]")
        );
    }

    // 7. Allowed v1 session extracts cleanly and maps `part` tool block into ATIF actions
    let jsonl_v1 =
        extract_opencode_session_jsonl(&db_path, "oc-v1-allowed", &roots).expect("extract v1");
    let redacted_v1 = redact_jsonl(
        &jsonl_v1,
        &db_path,
        &roots,
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect("redact opencode v1");
    assert_eq!(redacted_v1.harness, Harness::OpenCode);
    let atif_v1 = trace_collector::atif::render_atif_v2_jsonl(&redacted_v1, "env-oc-v1")
        .expect("render opencode v1 atif");
    let step2_v1: serde_json::Value =
        serde_json::from_str(atif_v1.lines().nth(3).expect("step 2 line"))
            .expect("parse step 2 v1");
    assert_eq!(step2_v1["type"], "step");
    assert_eq!(step2_v1["step"]["actions"][0]["name"], "grep");
    assert!(
        step2_v1["step"]["content"][0]["text"]
            .as_str()
            .expect("v1 content")
            .contains("[REDACTED:EMAIL]")
    );
}

#[test]
fn delivery_enforces_archive_bound_holds_rejections_and_review_quickstart() {
    if !probe_gitleaks().available {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let proj = dir.path().join("proj");
    let out_held = dir.path().join("out_held");
    let out_clean = dir.path().join("out_clean");
    let ws_root = dir.path().join("ws");
    fs::create_dir_all(&proj).expect("mkdir proj");
    fs::write(proj.join(".tcignore"), "vault.txt\n").expect("write .tcignore");

    let roots = AllowRoots::try_new(std::slice::from_ref(&proj)).expect("allow roots");

    // 1. Build a held archive (ignored_file omission).
    let held_src = proj.join("held.jsonl");
    let held_raw = format!(
        "{}\n{}\n",
        serde_json::json!({
            "type": "user",
            "cwd": proj.display().to_string(),
            "message": {"role": "user", "content": "Inspect vault.txt"}
        }),
        serde_json::json!({
            "type": "assistant",
            "cwd": proj.display().to_string(),
            "message": {"role": "assistant", "content": "Done"},
            "tool_result": {"file_path": "vault.txt", "content": "ignored secret"}
        })
    );
    fs::write(&held_src, &held_raw).expect("write held_src");
    let held_redacted = redact_jsonl(
        &held_raw,
        &held_src,
        &roots,
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect("redact held");
    assert!(held_redacted.held_for_review);
    let held_pkg = package_envelope_v1(
        &held_redacted,
        &out_held,
        PackageOptions {
            emit_atif: true,
            ..Default::default()
        },
    )
    .expect("package held");

    // Blocker #3: Quickstart `review ./out_held` works WITHOUT --workspace and shows hold!
    let reviewed =
        load_review_target(&out_held.to_string_lossy(), &ws_root).expect("review prepared dir");
    assert!(!reviewed.events.is_empty());
    assert!(!reviewed.hold_reasons.is_empty());

    // Record held session bound to exact archive_sha256 in workspace.
    let ws = Workspace::new(&ws_root);
    ws.record_held(RecordHeldInput {
        session_id: "sess-held-1",
        agent: "claude-code",
        source_path: &held_src,
        hold_reasons: vec!["ignored_file_reference_omitted".to_owned()],
        hold_origin: HoldOrigin::Review,
        project: Some(&proj),
        artifact_bytes: Some(b"{\"role\":\"user\",\"content\":\"ok\"}\n"),
        report_bytes: None,
        archive_sha256: Some(&held_pkg.archive_sha256),
        event_count: 2,
        omission_counts: held_pkg.omissions.clone(),
        finding_counts: BTreeMap::new(),
    })
    .expect("record held");

    // Blocker #1a: Held archive MUST fail closed on `submit --dry-run` (exit 2), both with AND without workspace!
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");
    let hf_cfg = trace_collector::upload_hf::HfUploadConfig::new(
        "hf://datasets/example/synthetic"
            .parse()
            .expect("parse hf target"),
    );
    let req_held = trace_collector::submit::SubmitRequest {
        archive_path: held_pkg.archive_path.clone(),
        workspace_dir: ws_root.clone(),
        mode: trace_collector::submit::SubmitMode::DryRun,
        credential_profile: trace_collector::trufflehog::CredentialProfile::Core,
        tc: None,
        hf: Some(trace_collector::submit::HfSubmitTarget {
            config: hf_cfg.clone(),
            hf_token: None,
        }),
    };
    let err = rt
        .block_on(trace_collector::submit::execute_submit(
            &req_held, None, None,
        ))
        .expect_err("held archive must fail closed on dry-run");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

    // Blocker #1b: Wrong archive SHA-256 cannot approve the hold.
    let wrong_sha = "0".repeat(64);
    let err = ws
        .approve_review_hold("sess-held-1", &wrong_sha)
        .expect_err("mismatched sha must fail closed");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

    // Blocker #1c: Exact archive SHA-256 approval clears the review hold for that exact revision.
    ws.approve_review_hold("sess-held-1", &held_pkg.archive_sha256)
        .expect("exact sha approval succeeds");
    let (code, _) = rt
        .block_on(trace_collector::submit::execute_submit(
            &req_held, None, None,
        ))
        .expect("approved archive dry-run succeeds");
    assert_eq!(code, ExitCode::Success);

    // Blocker #1d: Rejected archive is permanently blocked on `submit --dry-run`.
    let clean_src = proj.join("clean.jsonl");
    let clean_raw = format!(
        "{}\n",
        serde_json::json!({
            "type": "user",
            "cwd": proj.display().to_string(),
            "message": {"role": "user", "content": "Clean trace"}
        })
    );
    fs::write(&clean_src, &clean_raw).expect("write clean");
    let clean_redacted = redact_jsonl(
        &clean_raw,
        &clean_src,
        &roots,
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect("redact clean");
    let clean_pkg = package_envelope_v1(
        &clean_redacted,
        &out_clean,
        PackageOptions {
            emit_atif: false,
            ..Default::default()
        },
    )
    .expect("package clean");
    ws.record_prepared(RecordPreparedInput {
        session_id: "sess-reject-1",
        agent: "claude-code",
        source_path: &clean_src,
        artifact_bytes: b"{\"role\":\"user\",\"content\":\"Clean trace\"}\n",
        report_bytes: b"{}",
        archive_sha256: Some(&clean_pkg.archive_sha256),
        event_count: 1,
        omission_counts: BTreeMap::new(),
        finding_counts: BTreeMap::new(),
        project: Some(&proj),
    })
    .expect("record prepared");
    ws.reject("sess-reject-1", Some("do not share"))
        .expect("reject");
    let req_rejected = trace_collector::submit::SubmitRequest {
        archive_path: clean_pkg.archive_path.clone(),
        workspace_dir: ws_root.clone(),
        mode: trace_collector::submit::SubmitMode::DryRun,
        credential_profile: trace_collector::trufflehog::CredentialProfile::Core,
        tc: None,
        hf: Some(trace_collector::submit::HfSubmitTarget {
            config: hf_cfg,
            hf_token: None,
        }),
    };
    let err = rt
        .block_on(trace_collector::submit::execute_submit(
            &req_rejected,
            None,
            None,
        ))
        .expect_err("rejected archive must fail closed on dry-run");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

    // Blocker #1d2: Rejected archive is ALSO blocked from a DIFFERENT workspace via global decisions.json!
    let other_ws_root = dir.path().join("other_ws");
    let req_rejected_other_ws = trace_collector::submit::SubmitRequest {
        archive_path: clean_pkg.archive_path.clone(),
        workspace_dir: other_ws_root,
        mode: trace_collector::submit::SubmitMode::DryRun,
        credential_profile: trace_collector::trufflehog::CredentialProfile::Core,
        tc: None,
        hf: Some(trace_collector::submit::HfSubmitTarget {
            config: trace_collector::upload_hf::HfUploadConfig::new(
                "hf://datasets/example/synthetic"
                    .parse()
                    .expect("parse hf target"),
            ),
            hf_token: None,
        }),
    };
    let err = rt
        .block_on(trace_collector::submit::execute_submit(
            &req_rejected_other_ws,
            None,
            None,
        ))
        .expect_err("rejected archive must remain blocked across different workspaces");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

    // Blocker #3b: Multiple `.tc.tar.zst` archives in one prepared dir must fail closed (unambiguous).
    let multi_dir = dir.path().join("multi_prepared");
    fs::create_dir_all(&multi_dir).expect("mkdir multi");
    fs::copy(&held_pkg.archive_path, multi_dir.join("aaa.tc.tar.zst")).expect("copy a");
    fs::copy(&clean_pkg.archive_path, multi_dir.join("bbb.tc.tar.zst")).expect("copy b");
    let multi_err = load_review_target(&multi_dir.to_string_lossy(), &ws_root)
        .expect_err("multiple archives in prepared dir must require explicit selection");
    assert_eq!(multi_err.exit_code(), ExitCode::InvalidInput);
    assert!(multi_err.to_string().contains("aaa.tc.tar.zst"));
    assert!(multi_err.to_string().contains("bbb.tc.tar.zst"));

    // Blocker #1e: Mandatory Gitleaks hold can NEVER be approved/overridden.
    ws.record_held(RecordHeldInput {
        session_id: "sess-gl-hold",
        agent: "claude-code",
        source_path: &clean_src,
        hold_reasons: vec!["gitleaks_findings_detected".to_owned()],
        hold_origin: HoldOrigin::MandatoryGitleaks,
        project: Some(&proj),
        artifact_bytes: None,
        report_bytes: None,
        archive_sha256: Some(&clean_pkg.archive_sha256),
        event_count: 1,
        omission_counts: BTreeMap::new(),
        finding_counts: BTreeMap::new(),
    })
    .expect("record gitleaks hold");
    let err = ws
        .approve_review_hold("sess-gl-hold", &clean_pkg.archive_sha256)
        .expect_err("mandatory gitleaks hold must NEVER be overridable");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);
}

#[test]
fn global_decisions_lock_preserves_concurrent_rejects_and_fails_closed_on_corruption() {
    if !probe_gitleaks().available {
        return;
    }

    let bin = env!("CARGO_BIN_EXE_trace-collector");
    let dir = tempdir().expect("tempdir");
    let state_home = dir.path().join("xdg_state");
    let ws1_root = dir.path().join("ws1");
    let ws2_root = dir.path().join("ws2");
    let proj = dir.path().join("proj");
    fs::create_dir_all(&proj).expect("mkdir proj");

    let src1 = proj.join("s1.jsonl");
    let src2 = proj.join("s2.jsonl");
    fs::write(&src1, "{\"role\":\"user\",\"content\":\"one\"}\n").expect("write s1");
    fs::write(&src2, "{\"role\":\"user\",\"content\":\"two\"}\n").expect("write s2");

    let sha1 = "1".repeat(64);
    let sha2 = "2".repeat(64);
    Workspace::new(&ws1_root)
        .record_prepared(RecordPreparedInput {
            session_id: "conc-s1",
            agent: "codex",
            source_path: &src1,
            artifact_bytes: b"{\"role\":\"user\",\"content\":\"one\"}\n",
            report_bytes: b"{}",
            archive_sha256: Some(&sha1),
            event_count: 1,
            omission_counts: BTreeMap::new(),
            finding_counts: BTreeMap::new(),
            project: Some(&proj),
        })
        .expect("record ws1");
    Workspace::new(&ws2_root)
        .record_prepared(RecordPreparedInput {
            session_id: "conc-s2",
            agent: "codex",
            source_path: &src2,
            artifact_bytes: b"{\"role\":\"user\",\"content\":\"two\"}\n",
            report_bytes: b"{}",
            archive_sha256: Some(&sha2),
            event_count: 1,
            omission_counts: BTreeMap::new(),
            finding_counts: BTreeMap::new(),
            project: Some(&proj),
        })
        .expect("record ws2");

    // 1. Spawn two concurrent `workspace reject` processes sharing XDG_STATE_HOME.
    let mut c1 = Command::new(bin)
        .env("XDG_STATE_HOME", &state_home)
        .args([
            "workspace",
            "reject",
            "conc-s1",
            "--workspace",
            &ws1_root.to_string_lossy(),
            "--json",
        ])
        .spawn()
        .expect("spawn reject 1");
    let mut c2 = Command::new(bin)
        .env("XDG_STATE_HOME", &state_home)
        .args([
            "workspace",
            "reject",
            "conc-s2",
            "--workspace",
            &ws2_root.to_string_lossy(),
            "--json",
        ])
        .spawn()
        .expect("spawn reject 2");
    assert!(c1.wait().expect("wait 1").success());
    assert!(c2.wait().expect("wait 2").success());

    let decisions_path = state_home.join("trace-collector/decisions.json");
    let parsed: serde_json::Value =
        serde_json::from_slice(&fs::read(&decisions_path).expect("read decisions"))
            .expect("parse decisions");
    assert!(
        parsed["rejected_archives"].get(&sha1).is_some(),
        "concurrent reject 1 must be preserved"
    );
    assert!(
        parsed["rejected_archives"].get(&sha2).is_some(),
        "concurrent reject 2 must be preserved"
    );

    // 2. Corrupt/truncate decisions.json -> BOTH `workspace reject` and `submit --dry-run`
    //    must fail closed (exit 2) WITHOUT overwriting the corrupt file!
    let corrupt_bytes = b"{\"format\":\"trace-collective/decisions/v1\",\"rejected_archives\":{";
    fs::write(&decisions_path, corrupt_bytes).expect("write corrupt decisions");

    let ws3_root = dir.path().join("ws3");
    let sha3 = "3".repeat(64);
    Workspace::new(&ws3_root)
        .record_prepared(RecordPreparedInput {
            session_id: "corrupt-s3",
            agent: "codex",
            source_path: &src1,
            artifact_bytes: b"{\"role\":\"user\",\"content\":\"three\"}\n",
            report_bytes: b"{}",
            archive_sha256: Some(&sha3),
            event_count: 1,
            omission_counts: BTreeMap::new(),
            finding_counts: BTreeMap::new(),
            project: Some(&proj),
        })
        .expect("record ws3");

    let rej_out = Command::new(bin)
        .env("XDG_STATE_HOME", &state_home)
        .args([
            "workspace",
            "reject",
            "corrupt-s3",
            "--workspace",
            &ws3_root.to_string_lossy(),
        ])
        .output()
        .expect("run reject on corrupt decisions");
    assert_eq!(
        rej_out.status.code(),
        Some(2),
        "reject on corrupt decisions.json must fail closed with exit 2"
    );
    assert_eq!(
        fs::read(&decisions_path).expect("read corrupt decisions after reject"),
        corrupt_bytes,
        "corrupt decisions.json must NEVER be overwritten or reset"
    );

    // Build a real clean archive and verify `submit --dry-run` also fails closed on corrupt decisions.json.
    let out_clean = dir.path().join("clean_out");
    let raw_clean = format!(
        "{}\n",
        serde_json::json!({"type":"user","cwd":proj.display().to_string(),"message":{"role":"user","content":"hi"}})
    );
    let roots = AllowRoots::try_new(std::slice::from_ref(&proj)).expect("allow");
    let redacted = redact_jsonl(
        &raw_clean,
        &src1,
        &roots,
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect("redact");
    let pkg = package_envelope_v1(
        &redacted,
        &out_clean,
        PackageOptions {
            emit_atif: false,
            ..Default::default()
        },
    )
    .expect("package");

    let sub_out = Command::new(bin)
        .env("XDG_STATE_HOME", &state_home)
        .args([
            "submit",
            "--envelope",
            &pkg.archive_path.to_string_lossy(),
            "--workspace",
            &ws3_root.to_string_lossy(),
            "--target",
            "hf",
            "--hf-target",
            "hf://datasets/example/synthetic",
            "--dry-run",
        ])
        .output()
        .expect("run submit dry-run on corrupt decisions");
    assert_eq!(
        sub_out.status.code(),
        Some(2),
        "submit --dry-run on corrupt decisions.json must fail closed with exit 2"
    );
    assert_eq!(
        fs::read(&decisions_path).expect("read corrupt decisions after submit"),
        corrupt_bytes
    );
}
