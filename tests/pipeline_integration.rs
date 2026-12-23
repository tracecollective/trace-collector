//! End-to-end integration tests for `trace-collector-rs` (running without 542 MB weights
//! via the `PiiDetector` trait, plus real Gitleaks verification).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use tempfile::tempdir;
use trace_collector::detector::RulesOnlyDetector;
use trace_collector::envelope::{PackageOptions, package_envelope_v1};
use trace_collector::error::ExitCode;
use trace_collector::gitleaks::probe_gitleaks;
use trace_collector::provenance::AllowRoots;
use trace_collector::redactor::{OpaqueCiphertextPolicy, RedactOptions, redact_jsonl};

#[test]
fn prepare_emits_valid_envelope_v1_tar_zst_and_atif_v2() {
    if !probe_gitleaks().available {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let proj = dir.path().join("demo_repo");
    let out_dir = dir.path().join("out");
    fs::create_dir_all(&proj).expect("mkdir proj");
    fs::write(proj.join(".tcignore"), "secret_notes.md\n").expect("write .tcignore");

    let trace_path = proj.join("trace.jsonl");
    let raw = format!(
        concat!(
            "{{\"type\":\"session_meta\",\"payload\":{{\"cwd\":\"{cwd}\"}}}}\n",
            "{{\"type\":\"response_item\",\"payload\":{{\"role\":\"assistant\",\"name\":\"exec_command\",\"encrypted_content\":\"gAAAAABnOpaqueBlob1234567890\",\"text\":\"Reach alice@example.org with token ghp_abcdefghijklmnopqrstuvwxyz123456\"}}}}\n",
            "{{\"type\":\"response_item\",\"payload\":{{\"role\":\"tool\",\"file_path\":\"secret_notes.md\",\"content\":\"private ignored contents\"}}}}\n"
        ),
        cwd = proj.display()
    );

    let allow = AllowRoots::try_new(&[proj]).expect("allow roots");
    let redacted = redact_jsonl(
        &raw,
        &trace_path,
        &allow,
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect("redact");

    let result = package_envelope_v1(
        &redacted,
        &out_dir,
        PackageOptions {
            emit_atif: true,
            ..Default::default()
        },
    )
    .expect("package envelope-v1");

    assert!(result.archive_path.is_file());
    assert!(result.held_for_review);
    assert_eq!(result.gitleaks.finding_count, 0);
    assert_eq!(result.omissions.get("opaque_ciphertext"), Some(&1));
    assert_eq!(result.omissions.get("ignored_file"), Some(&1));
    assert_eq!(result.omissions.get("secret_redacted"), Some(&1));
    assert_eq!(result.omissions.get("pii_redacted"), Some(&1));

    // Verify ATIF v2.0 derivative contains modified_fields.
    let atif_path = result.atif_path.expect("atif emitted");
    let atif_content = fs::read_to_string(&atif_path).expect("read atif");
    let atif_lines: Vec<&str> = atif_content.lines().collect();
    assert_eq!(atif_lines.len(), 5);
    let manifest: serde_json::Value =
        serde_json::from_str(atif_lines[0]).expect("parse atif manifest");
    assert_eq!(manifest["type"], "meta");
    assert_eq!(manifest["meta"]["schema_version"], "ATIF-v2.0");
    assert_eq!(manifest["meta"]["document_type"], "trajectories");
    let traj: serde_json::Value =
        serde_json::from_str(atif_lines[1]).expect("parse atif trajectory");
    assert_eq!(traj["type"], "trajectory");
    assert!(traj["trajectory"]["step_count"].as_u64().unwrap_or(0) >= 2);
    let step2: serde_json::Value = serde_json::from_str(atif_lines[3]).expect("parse atif step 2");
    assert_eq!(step2["type"], "step");
    assert!(step2["step"]["content"][0]["modified_fields"]["text"]["redactions"].is_array());
    assert_eq!(step2["step"]["actions"][0]["name"], "exec_command");

    // Verify .tc.tar.zst decompresses cleanly with zstd and has BagIt layout.
    let file = File::open(&result.archive_path).expect("open archive");
    let decoder = zstd::stream::read::Decoder::new(file).expect("zstd decoder");
    let mut archive = tar::Archive::new(decoder);
    let mut entries: BTreeMap<String, String> = BTreeMap::new();
    for entry_res in archive.entries().expect("tar entries") {
        let mut entry = entry_res.expect("entry");
        let path = entry.path().expect("path").to_string_lossy().into_owned();
        let mut body = String::new();
        entry.read_to_string(&mut body).expect("read entry");
        entries.insert(path, body);
    }

    assert!(entries.contains_key("envelope.json"));
    assert!(entries.contains_key("manifest-sha256.txt"));
    assert!(entries.contains_key("data/m001-primary.jsonl"));
    assert!(entries.contains_key("data/derivatives/m001-atif.jsonl"));
    // Gate 3: Private client-pipeline-manifest MUST NEVER enter the public envelope archive.
    assert!(
        !entries.keys().any(|k| k.contains("pipeline-manifest")),
        "private pipeline manifest must never be inside envelope-v1 archive"
    );

    // Gate 3: Verify private sidecar exists, is mode 0600, and binds to archive_sha256.
    assert!(result.pipeline_manifest_path.is_file());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&result.pipeline_manifest_path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "private sidecar must be mode 0600");
    }
    let pm_val: serde_json::Value =
        serde_json::from_slice(&fs::read(&result.pipeline_manifest_path).expect("read sidecar"))
            .expect("parse sidecar");
    assert_eq!(pm_val["format"], "tc-client-pipeline-manifest/1");
    assert_eq!(pm_val["pipeline_version"], "tc-multi-approach/2");
    assert_eq!(pm_val["trust"], "untrusted_client_claim");
    assert_eq!(pm_val["prepared_artifact_sha256"], result.archive_sha256);
    assert_eq!(pm_val.as_object().expect("obj").len(), 6);
    assert_eq!(pm_val["stages"].as_array().expect("stages").len(), 8);

    let primary = &entries["data/m001-primary.jsonl"];
    assert!(!primary.contains("ghp_"));
    assert!(!primary.contains("alice@example.org"));
    assert!(!primary.contains("private ignored contents"));
    assert!(primary.contains("[OMITTED:opaque_ciphertext]"));
    assert!(primary.contains("[OMITTED:ignored_file]"));
}

#[test]
fn mandatory_gitleaks_fails_closed_and_leaves_zero_output() {
    if !probe_gitleaks().available {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let proj = dir.path().join("leak_repo");
    let out_dir = dir.path().join("out");
    fs::create_dir_all(&proj).expect("mkdir proj");

    // Construct a RedactedTrace directly containing an unredacted GitHub PAT so we
    // specifically test package_envelope_v1's mandatory fail-closed Gitleaks gate.
    let fake_pat = ["ghp_", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"].concat();
    let leaked_trace = trace_collector::redactor::RedactedTrace {
        harness: trace_collector::discover::Harness::ClaudeCode,
        records: vec![serde_json::json!({
            "type": "user",
            "cwd": proj.display().to_string(),
            "message": { "role": "user", "content": format!("token={fake_pat}") }
        })],
        per_record_modifications: vec![BTreeMap::new()],
        omissions: BTreeMap::new(),
        held_for_review: false,
        opaque_ciphertext_policy: OpaqueCiphertextPolicy::Omit,
        detector_name: "noop-test-detector",
        verified_model_revision: None,
        scanned_string_leaves: 1,
    };

    let err = package_envelope_v1(
        &leaked_trace,
        &out_dir,
        PackageOptions {
            emit_atif: false,
            ..Default::default()
        },
    )
    .expect_err("mandatory gitleaks must block unredacted secret");

    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);
    let remaining: Vec<_> = fs::read_dir(&out_dir)
        .expect("read out_dir")
        .filter_map(Result::ok)
        .collect();
    assert!(
        remaining.is_empty(),
        "failed run must leave zero artifacts in out_dir, found: {remaining:?}"
    );
}

#[test]
fn cli_binary_contracts_and_outside_allow_root_block() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_trace-collector");

    // 1. capabilities --json
    let out = Command::new(bin)
        .args(["capabilities", "--json"])
        .output()
        .expect("run capabilities");
    assert!(out.status.success());
    let caps: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse capabilities");
    assert_eq!(caps["tool"], "trace-collector");
    assert_eq!(caps["atif_version"], "2.0");

    // 2. explain safety --json
    let out = Command::new(bin)
        .args(["explain", "safety", "--json"])
        .output()
        .expect("run explain");
    assert!(out.status.success());
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse explain");
    assert_eq!(doc["topic"], "safety");

    // 3. doctor --json
    let out = Command::new(bin)
        .args(["doctor", "--json"])
        .output()
        .expect("run doctor");
    let doc_rep: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse doctor");
    assert!(doc_rep["cpu"]["simd_isa"].is_string());
    assert!(doc_rep["gitleaks"]["available"].is_boolean());
    assert_eq!(doc_rep["trufflehog"]["pinned_version"], "3.99.9");
    assert!(doc_rep["trufflehog"]["available"].is_boolean());

    // 4. outside --allow-root is rejected with SafetyBlock (exit code 2)
    let dir = tempdir().expect("tempdir");
    let allowed = dir.path().join("allowed");
    let outside = dir.path().join("outside");
    let out_dir = dir.path().join("out");
    fs::create_dir_all(&allowed).expect("mkdir");
    fs::create_dir_all(&outside).expect("mkdir");
    let trace_path = outside.join("other.jsonl");
    fs::write(
        &trace_path,
        format!(
            "{{\"type\":\"user\",\"cwd\":\"{}\",\"message\":{{\"role\":\"user\",\"content\":\"hello\"}}}}\n",
            outside.display()
        ),
    )
    .expect("write trace");

    let res = redact_jsonl(
        &fs::read_to_string(&trace_path).expect("read"),
        &trace_path,
        &AllowRoots::try_new(&[allowed]).expect("allow"),
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect_err("must reject session outside allow_root");
    assert_eq!(res.exit_code(), ExitCode::SafetyBlock);
    assert!(!out_dir.exists());
}

#[test]
fn workspace_path_metadata_is_omitted_from_final_archive_atif_sidecar_and_review() {
    if !probe_gitleaks().available {
        return;
    }

    let dir = tempdir().expect("tempdir");
    let proj = dir.path().join("SynthProjectName").join("synth_dir_id_01");
    let out_dir = dir.path().join("prepared");
    fs::create_dir_all(&proj).expect("mkdir proj");
    let trace_path = proj.join("claude.jsonl");
    let cwd_str = proj.display().to_string();

    let raw = format!(
        "{}\n{}\n",
        serde_json::json!({
            "type": "user",
            "sessionId": "synth-sess-cwd-1",
            "cwd": cwd_str,
            "workspace_roots": [cwd_str],
            "message": { "role": "user", "content": "Print hello world." }
        }),
        serde_json::json!({
            "type": "assistant",
            "sessionId": "synth-sess-cwd-1",
            "cwd": cwd_str,
            "directory": cwd_str,
            "message": { "role": "assistant", "content": "Hello world!" }
        })
    );
    fs::write(&trace_path, &raw).expect("write trace");

    // 1. allow_roots still validates against the ORIGINAL cwd (wrong root fails closed).
    let other_root = dir.path().join("unrelated_root");
    fs::create_dir_all(&other_root).expect("mkdir other");
    let err = redact_jsonl(
        &raw,
        &trace_path,
        &AllowRoots::try_new(&[other_root]).expect("other allow"),
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect_err("must still reject mismatched allow_root before omitting cwd");
    assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

    // 2. With matching allow_root, prepare emits archive + ATIF + sidecar with ZERO raw cwd segments!
    let redacted = redact_jsonl(
        &raw,
        &trace_path,
        &AllowRoots::try_new(std::slice::from_ref(&proj)).expect("allow"),
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect("redact");
    assert!(
        redacted
            .omissions
            .get("workspace_path")
            .copied()
            .unwrap_or(0)
            >= 4
    );

    let pkg = package_envelope_v1(
        &redacted,
        &out_dir,
        PackageOptions {
            emit_atif: true,
            ..Default::default()
        },
    )
    .expect("package");

    // Decompress `.tc.tar.zst` and inspect EVERY member byte-for-byte.
    let file = File::open(&pkg.archive_path).expect("open archive");
    let decoder = zstd::stream::read::Decoder::new(file).expect("zstd decoder");
    let mut archive = tar::Archive::new(decoder);
    let mut primary_body = String::new();
    for entry_res in archive.entries().expect("entries") {
        let mut entry = entry_res.expect("entry");
        let name = entry.path().expect("path").to_string_lossy().into_owned();
        let mut body = String::new();
        entry.read_to_string(&mut body).expect("read entry");
        for forbidden in ["SynthProjectName", "synth_dir_id_01", cwd_str.as_str()] {
            assert!(
                !body.contains(forbidden),
                "raw workspace path segment `{forbidden}` leaked into archive member `{name}`!"
            );
        }
        if name == "data/m001-primary.jsonl" {
            primary_body = body;
        }
    }
    assert!(primary_body.contains("[OMITTED:workspace_path]"));

    // Standalone ATIF + private sidecar must also contain ZERO raw cwd segments.
    let atif_raw = fs::read_to_string(pkg.atif_path.expect("atif path")).expect("read atif");
    let sidecar_raw = fs::read_to_string(&pkg.pipeline_manifest_path).expect("read sidecar");
    for (label, txt) in [("atif", &atif_raw), ("sidecar", &sidecar_raw)] {
        for forbidden in ["SynthProjectName", "synth_dir_id_01", cwd_str.as_str()] {
            assert!(
                !txt.contains(forbidden),
                "raw workspace path segment `{forbidden}` leaked into {label}!"
            );
        }
    }

    // `review ./prepared` rendered text must also contain ZERO raw cwd segments.
    let review = trace_collector::review_tui::load_review_target(
        &out_dir.to_string_lossy(),
        &dir.path().join("ws"),
    )
    .expect("load review");
    let rendered = review.render_text(trace_collector::review_tui::ColorMode::Plain);
    for forbidden in ["SynthProjectName", "synth_dir_id_01"] {
        assert!(
            !rendered.contains(forbidden),
            "raw workspace path segment `{forbidden}` leaked into review output!"
        );
    }
}

#[test]
fn mixed_workspace_record_fails_closed_unless_all_roots_approved() {
    let dir = tempdir().expect("tempdir");
    let root_a = dir.path().join("SynthRootAlpha");
    let root_b = dir.path().join("SynthRootBeta");
    fs::create_dir_all(&root_a).expect("mkdir root_a");
    fs::create_dir_all(&root_b).expect("mkdir root_b");
    let a_str = root_a.display().to_string();
    let b_str = root_b.display().to_string();

    let cases: [(&str, String); 4] = [
        (
            "cwd_b_workspace_roots_a",
            format!(
                "{{\"type\":\"user\",\"sessionId\":\"s-mix-1\",\"cwd\":\"{b_str}\",\"workspace_roots\":[\"{a_str}\"],\"message\":{{\"role\":\"user\",\"content\":\"hello\"}}}}\n"
            ),
        ),
        (
            "cwd_a_workspace_roots_b",
            format!(
                "{{\"type\":\"user\",\"sessionId\":\"s-mix-2\",\"cwd\":\"{a_str}\",\"workspace_roots\":[\"{b_str}\"],\"message\":{{\"role\":\"user\",\"content\":\"hello\"}}}}\n"
            ),
        ),
        (
            "workspace_roots_a_then_b",
            format!(
                "{{\"type\":\"user\",\"sessionId\":\"s-mix-3\",\"workspace_roots\":[\"{a_str}\",\"{b_str}\"],\"message\":{{\"role\":\"user\",\"content\":\"hello\"}}}}\n"
            ),
        ),
        (
            "workspace_roots_b_then_a",
            format!(
                "{{\"type\":\"user\",\"sessionId\":\"s-mix-4\",\"workspace_roots\":[\"{b_str}\",\"{a_str}\"],\"message\":{{\"role\":\"user\",\"content\":\"hello\"}}}}\n"
            ),
        ),
    ];

    let allow_a_only = AllowRoots::try_new(std::slice::from_ref(&root_a)).expect("allow A");
    let allow_both = AllowRoots::try_new(&[root_a.clone(), root_b.clone()]).expect("allow A+B");
    let bin = env!("CARGO_BIN_EXE_trace-collector");

    for (name, raw) in &cases {
        let trace_path = dir.path().join(format!("{name}.jsonl"));
        fs::write(&trace_path, raw).expect("write trace");

        // 1. Library-level redactor MUST fail closed with outside_allow_roots when only A is allowed.
        let err = redact_jsonl(
            raw,
            &trace_path,
            &allow_a_only,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect_err("mixed workspace with only --allow-root A must fail closed");
        assert!(
            matches!(
                err,
                trace_collector::error::CollectorError::SafetyBlock {
                    code: "outside_allow_roots",
                    ..
                }
            ),
            "case `{name}` expected outside_allow_roots, got {err:?}"
        );
        assert_eq!(err.exit_code(), ExitCode::SafetyBlock);

        // 2. CLI `prepare --allow-root A` MUST exit 2 and materialize ZERO output files.
        let out_blocked = dir.path().join(format!("out_blocked_{name}"));
        let status = std::process::Command::new(bin)
            .args([
                "prepare",
                "--source",
                trace_path.to_str().expect("utf8"),
                "--out",
                out_blocked.to_str().expect("utf8"),
                "--allow-root",
                root_a.to_str().expect("utf8"),
            ])
            .output()
            .expect("run cli prepare");
        assert_eq!(
            status.status.code(),
            Some(2),
            "case `{name}` CLI prepare must exit 2; stderr={}",
            String::from_utf8_lossy(&status.stderr)
        );
        let materialized = if out_blocked.exists() {
            fs::read_dir(&out_blocked)
                .expect("read out_blocked")
                .count()
        } else {
            0
        };
        assert_eq!(
            materialized, 0,
            "case `{name}` must materialize ZERO output files when blocked"
        );

        // 3. With BOTH --allow-root A and --allow-root B approved, redaction succeeds
        //    and omits EVERY workspace path so neither root's name survives.
        let redacted = redact_jsonl(
            raw,
            &trace_path,
            &allow_both,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("mixed workspace with both A and B approved must succeed");
        assert!(
            redacted
                .omissions
                .get("workspace_path")
                .copied()
                .unwrap_or(0)
                >= 2,
            "case `{name}` must omit both workspace paths"
        );
        let joined = redacted
            .records
            .iter()
            .map(|r| serde_json::to_string(r).expect("serialize record"))
            .collect::<Vec<_>>()
            .join("\n");
        for forbidden in [
            "SynthRootAlpha",
            "SynthRootBeta",
            a_str.as_str(),
            b_str.as_str(),
        ] {
            assert!(
                !joined.contains(forbidden),
                "case `{name}` leaked `{forbidden}` after approval"
            );
        }
        assert!(joined.contains("[OMITTED:workspace_path]"));

        // If Gitleaks is available, also verify full packaging into `.tc.tar.zst` has zero leaks.
        if probe_gitleaks().available {
            let out_ok = dir.path().join(format!("out_ok_{name}"));
            let pkg = package_envelope_v1(
                &redacted,
                &out_ok,
                PackageOptions {
                    emit_atif: true,
                    ..Default::default()
                },
            )
            .expect("package approved mixed-root trace");
            let file = File::open(&pkg.archive_path).expect("open archive");
            let decoder = zstd::stream::read::Decoder::new(file).expect("zstd decoder");
            let mut archive = tar::Archive::new(decoder);
            for entry_res in archive.entries().expect("entries") {
                let mut entry = entry_res.expect("entry");
                let entry_name = entry.path().expect("path").to_string_lossy().into_owned();
                let mut body = String::new();
                entry.read_to_string(&mut body).expect("read entry");
                for forbidden in ["SynthRootAlpha", "SynthRootBeta"] {
                    assert!(
                        !body.contains(forbidden),
                        "case `{name}` leaked `{forbidden}` in archive member `{entry_name}`"
                    );
                }
            }
        }
    }
}

#[test]
fn codex_file_uri_records_pass_when_local_and_fail_closed_with_json_on_outside_or_remote() {
    let dir = tempdir().expect("tempdir");
    let allowed = dir.path().join("allowed").join("SynthCodexRepo");
    let sub_dir = allowed.join("sub dir");
    let outside = dir.path().join("outside").join("OtherRepo");
    fs::create_dir_all(&sub_dir).expect("mkdir sub_dir");
    fs::create_dir_all(&outside).expect("mkdir outside");

    // Simulate a realistic Codex rollout where record 1 has a plain cwd and record 19
    // introduces local `file:///...` and percent-encoded `file:///.../sub%20dir` URIs.
    let mut lines = vec![
        serde_json::json!({
            "type": "session_meta",
            "payload": { "cwd": allowed.display().to_string() }
        })
        .to_string(),
    ];
    for i in 2..=18 {
        lines.push(
            serde_json::json!({
                "type": "event_msg",
                "payload": { "type": "note", "text": format!("step {i}") }
            })
            .to_string(),
        );
    }
    lines.push(
        serde_json::json!({
            "type": "turn_context",
            "payload": {
                "cwd": format!("file://{}", allowed.display()),
                "workspace_roots": [format!("file://{}/sub%20dir", allowed.display())]
            }
        })
        .to_string(),
    );
    let raw_ok = lines.join("\n") + "\n";

    let trace_ok = dir.path().join("codex_ok.jsonl");
    fs::write(&trace_ok, &raw_ok).expect("write trace_ok");
    let allow = AllowRoots::try_new(std::slice::from_ref(&allowed)).expect("allow");

    let redacted = redact_jsonl(
        &raw_ok,
        &trace_ok,
        &allow,
        &RulesOnlyDetector,
        RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        },
    )
    .expect("codex trace with local file:// URI at record 19 must succeed");
    assert_eq!(redacted.records.len(), 19);
    assert_eq!(
        redacted.records[18].pointer("/payload/cwd"),
        Some(&serde_json::Value::String(
            "[OMITTED:workspace_path]".to_owned()
        ))
    );
    assert_eq!(
        redacted.records[18].pointer("/payload/workspace_roots/0"),
        Some(&serde_json::Value::String(
            "[OMITTED:workspace_path]".to_owned()
        ))
    );

    if probe_gitleaks().available {
        let out_ok = dir.path().join("prepared_ok");
        let pkg = package_envelope_v1(
            &redacted,
            &out_ok,
            PackageOptions {
                emit_atif: true,
                ..Default::default()
            },
        )
        .expect("package local file:// codex trace");
        let file = File::open(&pkg.archive_path).expect("open archive");
        let decoder = zstd::stream::read::Decoder::new(file).expect("zstd decoder");
        let mut archive = tar::Archive::new(decoder);
        for entry_res in archive.entries().expect("entries") {
            let mut entry = entry_res.expect("entry");
            let mut body = String::new();
            entry.read_to_string(&mut body).expect("read entry");
            for forbidden in ["SynthCodexRepo", "file://", "sub%20dir", "sub dir"] {
                assert!(!body.contains(forbidden), "leaked `{forbidden}` in archive");
            }
        }
    }

    // CLI `prepare --json` on outside/remote `file://` URIs must fail closed (exit 2),
    // emit machine-readable JSON on stdout with empty stderr, and materialize zero files.
    let bin = env!("CARGO_BIN_EXE_trace-collector");
    for (label, bad_uri) in [
        ("outside", format!("file://{}", outside.display())),
        ("remote", format!("file://remote-host{}", allowed.display())),
    ] {
        let bad_trace = dir.path().join(format!("codex_{label}.jsonl"));
        let bad_raw = format!(
            "{}\n{}\n",
            serde_json::json!({
                "type": "session_meta",
                "payload": { "cwd": allowed.display().to_string() }
            }),
            serde_json::json!({
                "type": "turn_context",
                "payload": { "cwd": bad_uri }
            })
        );
        fs::write(&bad_trace, &bad_raw).expect("write bad trace");

        let out_bad = dir.path().join(format!("out_{label}"));
        let output = std::process::Command::new(bin)
            .args([
                "prepare",
                "--json",
                "--source",
                bad_trace.to_str().expect("utf8"),
                "--out",
                out_bad.to_str().expect("utf8"),
                "--allow-root",
                allowed.to_str().expect("utf8"),
            ])
            .output()
            .expect("run cli prepare --json");
        assert_eq!(
            output.status.code(),
            Some(2),
            "case `{label}` must exit 2; stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.stderr.is_empty(),
            "case `{label}` `prepare --json` must not emit stderr, got: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let payload: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("valid error JSON on stdout");
        assert_eq!(payload["status"], "error");
        assert_eq!(payload["code"], "outside_allow_roots");
        assert_eq!(payload["exit_code"], 2);
        assert_eq!(payload["artifact_created"], false);
        assert!(!out_bad.exists());
    }
}
