//! End-to-end integration tests for `trace-collector triage` (Tier 0, Tier 1
//! fast-path parity, FrictionRiskGuard escalation, and `--json` CLI ergonomics).

use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use tempfile::TempDir;
use trace_collector::triage::{
    LocalSpanTriageModel, STRUCTURAL_FEATURE_COUNT, SpanRecord, TRIAGE_MODEL_SCHEMA,
    TRIAGE_REPORT_SCHEMA, TriageModelWeights, TriagePolicy, extract_structural_features, run_tier0,
};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_trace-collector")
}

#[test]
fn cli_triage_streaming_atif_v2_json_and_human() {
    let dir = TempDir::new().expect("tempdir");
    let atif_path = dir.path().join("sample.atif.jsonl");

    let lines = [
        json!({
            "type": "meta",
            "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}
        })
        .to_string(),
        json!({
            "type": "trajectory",
            "trajectory_id": "traj-00000000000000000000000000000001",
            "trajectory": {"agent": {"name": "codex"}, "step_count": 3}
        })
        .to_string(),
        json!({
            "type": "step",
            "trajectory_id": "traj-00000000000000000000000000000001",
            "step": {
                "step_id": 1,
                "source": "agent",
                "actions": [{
                    "action_id": "call-1",
                    "type": "tool_call",
                    "name": "Bash",
                    "errored": false,
                    "arguments": {"command": "sed -n '1,30p' src/app.rs", "exit_code": 0, "output_chars": 320},
                    "output": [{"type": "text", "text": "pub fn run() -> bool { true }\n"}]
                }]
            }
        })
        .to_string(),
        json!({
            "type": "step",
            "trajectory_id": "traj-00000000000000000000000000000001",
            "step": {
                "step_id": 2,
                "source": "agent",
                "actions": [{
                    "action_id": "call-2",
                    "type": "tool_call",
                    "name": "Bash",
                    "errored": false,
                    "arguments": {"command": "rg 'token|session|cache|auth' src/ | head -n 50", "exit_code": 0, "output_chars": 16500},
                    "output": [{"type": "text", "text": "src/a.rs:1:token\nsrc/b.rs:2:session\n... [truncated]"}]
                }]
            }
        })
        .to_string(),
        json!({
            "type": "step",
            "trajectory_id": "traj-00000000000000000000000000000001",
            "step": {
                "step_id": 3,
                "source": "agent",
                "actions": [{
                    "action_id": "call-3",
                    "type": "tool_call",
                    "name": "Bash",
                    "errored": true,
                    "arguments": {"command": "cat src/missing.rs", "exit_code": 1, "output_chars": 62},
                    "output": [{"type": "text", "text": "cat: src/missing.rs: No such file or directory"}]
                }]
            }
        })
        .to_string(),
    ];
    std::fs::write(&atif_path, format!("{}\n", lines.join("\n"))).expect("write atif");

    let out = Command::new(bin())
        .args(["triage", "--input"])
        .arg(&atif_path)
        .arg("--json")
        .output()
        .expect("run triage --json");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let report: Value = serde_json::from_slice(&out.stdout).expect("parse triage json");
    let raw_stdout = String::from_utf8_lossy(&out.stdout);
    // Privacy invariant: triage never emits raw command arguments or observation text.
    assert!(!raw_stdout.contains("pub fn run()"));
    assert!(!raw_stdout.contains("No such file or directory"));
    assert!(!raw_stdout.contains("token|session|cache|auth"));
    assert_eq!(report["schema"], TRIAGE_REPORT_SCHEMA);
    assert_eq!(report["model_source"], "builtin");
    assert_eq!(report["policy"]["tau"], 0.85);
    assert!((report["policy"]["tau_none"].as_f64().unwrap_or(0.0) - 0.93).abs() < 1e-9);
    assert_eq!(report["summary"]["total_spans"], 3);
    assert_eq!(report["summary"]["tier0_count"], 1);

    let spans = report["spans"].as_array().expect("spans array");
    assert_eq!(spans.len(), 3);
    assert_eq!(spans[0]["label"], "none");
    assert_eq!(spans[0]["tier"], "tier1");
    assert_eq!(spans[1]["label"], "rg_noise_or_truncation");
    assert_eq!(spans[1]["tier"], "tier1");
    assert_eq!(spans[2]["label"], "shell_error");
    assert_eq!(spans[2]["tier"], "tier0:T0_NONSEARCH_NONZERO");

    // Human-readable output succeeds cleanly as well.
    let human = Command::new(bin())
        .args(["triage", "--input"])
        .arg(&atif_path)
        .output()
        .expect("run triage human");
    assert!(human.status.success());
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("Span Triage"), "unexpected stdout: {text}");
    assert!(text.contains("Handled locally:"));
}

#[test]
fn cli_triage_custom_model_risk_guard_and_escalations_only() {
    let dir = TempDir::new().expect("tempdir");
    let atif_path = dir.path().join("session.atif.jsonl");
    let model_path = dir.path().join("model.json");

    // Session-per-line ATIF format with 3 spans:
    // 1. Clean sed read -> model outputs p(none) ~= 0.88 -> escalated by FrictionRiskGuard (0.85 <= p < 0.93)
    // 2. Ambiguous rg -> model outputs p ~= 0.62 -> escalated as below_tau
    // 3. symxray exit 1 -> caught deterministically by Tier 0 (T0_SYMXRAY_FAIL)
    let session_line = json!({
        "session_id": "demo__q42",
        "steps": [
            {
                "step_id": 1,
                "tool_calls": [{"arguments": {"command": "sed -n '1,20p' src/main.rs", "exit_code": 0, "output_chars": 240}}],
                "observation": {"results": [{"content": "fn main() {}"}]}
            },
            {
                "step_id": 2,
                "tool_calls": [{"arguments": {"command": "rg 'handler' src/", "exit_code": 0, "output_chars": 1200}}],
                "observation": {"results": [{"content": "src/api.rs:12:fn handler()"}]}
            },
            {
                "step_id": 3,
                "tool_calls": [{"arguments": {"command": "symxray check src/api.rs", "exit_code": 1, "output_chars": 95}}],
                "observation": {"results": [{"content": "symxray error: unresolved symbol"}]}
            }
        ]
    });
    std::fs::write(&atif_path, format!("{session_line}\n")).expect("write session atif");

    let mut w0 = vec![0.0; STRUCTURAL_FEATURE_COUNT];
    let mut w1 = vec![0.0; STRUCTURAL_FEATURE_COUNT];
    w0[24] = 2.0; // is_file_read_only -> sigmoid(2.0) ~= 0.8808 for clean sed
    w1[13] = 0.5; // has_rg -> sigmoid(0.5) ~= 0.6225 for rg

    let mut vocab = HashMap::new();
    vocab.insert("handler".to_owned(), 0);
    let weights = TriageModelWeights {
        schema: TRIAGE_MODEL_SCHEMA.to_owned(),
        classes: vec!["none".to_owned(), "rg_noise_or_truncation".to_owned()],
        scaler_mean: vec![0.0; STRUCTURAL_FEATURE_COUNT],
        scaler_inv_scale: vec![1.0; STRUCTURAL_FEATURE_COUNT],
        w_struct: vec![w0, w1],
        b: vec![0.0, 0.0],
        temperature: 1.0,
        vocab,
        idf: vec![1.0],
        w_text: vec![vec![0.0], vec![0.0]],
    };
    std::fs::write(
        &model_path,
        serde_json::to_string_pretty(&weights).expect("serialize weights"),
    )
    .expect("write model");

    let out = Command::new(bin())
        .args(["triage", "--input"])
        .arg(&atif_path)
        .arg("--model")
        .arg(&model_path)
        .args(["--tau", "0.85", "--escalations-only", "--json"])
        .output()
        .expect("run triage with custom model");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let report: Value = serde_json::from_slice(&out.stdout).expect("parse json");
    assert_eq!(report["summary"]["total_spans"], 3);
    assert_eq!(report["summary"]["tier0_count"], 1);
    assert_eq!(report["summary"]["escalated_count"], 2);
    // --escalations-only filters spans[] to escalated spans only.
    assert_eq!(report["spans"].as_array().expect("spans").len(), 2);

    let escs = report["escalations"].as_array().expect("escalations");
    assert_eq!(escs.len(), 2);
    assert_eq!(escs[0]["step_id"], 1);
    assert_eq!(escs[0]["reason"], "risk_guard_none");
    assert_eq!(escs[1]["step_id"], 2);
    assert_eq!(escs[1]["reason"], "below_tau");
}

#[test]
fn cli_triage_reads_stdin_and_rejects_invalid_args() {
    let span_line = json!({
        "traj_id": "stdin-traj",
        "step_id": 1,
        "command": "cat missing.txt",
        "tools_used": "cat",
        "exit_code": 1,
        "output_chars": 48,
        "result_preview": "cat: missing.txt: No such file or directory"
    })
    .to_string();

    let mut child = Command::new(bin())
        .args(["triage", "--input", "-", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn triage");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        writeln!(stdin, "{span_line}").expect("write stdin");
    }
    let out = child.wait_with_output().expect("wait triage");
    assert!(out.status.success());
    let report: Value = serde_json::from_slice(&out.stdout).expect("parse stdin json");
    assert_eq!(report["input"], "<stdin>");
    assert_eq!(report["summary"]["tier0_count"], 1);
    assert_eq!(report["spans"][0]["label"], "shell_error");

    // Invalid --tau exits with code 1.
    let bad = Command::new(bin())
        .args(["triage", "--input", "-", "--tau", "1.5", "--json"])
        .output()
        .expect("run invalid tau");
    assert_eq!(bad.status.code(), Some(1));
}

#[test]
fn capabilities_advertises_triage_and_fast_path_parity_holds() {
    let out = Command::new(bin())
        .args(["capabilities", "--json"])
        .output()
        .expect("run capabilities");
    assert!(out.status.success());
    let caps: Value = serde_json::from_slice(&out.stdout).expect("parse capabilities");
    let cmds: Vec<&str> = caps["commands"]
        .as_array()
        .expect("commands")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        cmds.contains(&"triage"),
        "capabilities must advertise `triage`: {cmds:?}"
    );

    // Direct API parity check: verify softmax + L2-normalized sublinear TF-IDF math.
    let span = SpanRecord {
        traj_id: "parity".to_owned(),
        step_id: 2,
        action_id: None,
        command: "rg 'alpha|beta' src/ | head -n 25".to_owned(),
        tools_used: "rg,head".to_owned(),
        exit_code: 0,
        output_chars: 7200,
        result_preview: "src/a.rs:1:alpha\nsrc/a.rs:2:alpha\n... [truncated]".to_owned(),
        prev_tools: vec!["rg".to_owned()],
        prev_commands: vec!["rg 'alpha' src/".to_owned()],
        prev_exit_codes: vec![0],
    };
    assert!(!run_tier0(&span).matched);
    let feats = extract_structural_features(&span);
    assert_eq!(feats.len(), STRUCTURAL_FEATURE_COUNT);

    let mut vocab = HashMap::new();
    vocab.insert("alpha".to_owned(), 0);
    vocab.insert("truncated".to_owned(), 1);
    let idf = vec![1.4, 2.1];
    let w_struct = vec![
        vec![0.05; STRUCTURAL_FEATURE_COUNT],
        vec![-0.03; STRUCTURAL_FEATURE_COUNT],
    ];
    let w_text = vec![vec![-0.4, -0.9], vec![0.6, 1.3]];
    let b = vec![0.2, -0.1];
    let weights = TriageModelWeights {
        schema: TRIAGE_MODEL_SCHEMA.to_owned(),
        classes: vec!["none".to_owned(), "rg_noise_or_truncation".to_owned()],
        scaler_mean: vec![0.1; STRUCTURAL_FEATURE_COUNT],
        scaler_inv_scale: vec![1.5; STRUCTURAL_FEATURE_COUNT],
        w_struct: w_struct.clone(),
        b: b.clone(),
        temperature: 1.0,
        vocab,
        idf: idf.clone(),
        w_text: w_text.clone(),
    };
    let model = LocalSpanTriageModel::from_weights(weights).expect("model");
    let got = model.predict_proba(&span);

    // Reference calculation:
    // "alpha" appears 3 times in "TOOLS:rg,head EC:0 CMD:rg 'alpha|beta' src/ | head -n 25 OUT:src/a.rs:1:alpha\nsrc/a.rs:2:alpha\n... [truncated]"
    // "truncated" appears 1 time.
    let v0 = (1.0 + 3.0_f64.ln()) * idf[0];
    let v1 = (1.0 + 1.0_f64.ln()) * idf[1];
    let norm = (v0 * v0 + v1 * v1).sqrt();
    let mut logits = [0.0f64; 2];
    for c in 0..2 {
        let mut l = b[c];
        for i in 0..STRUCTURAL_FEATURE_COUNT {
            l += w_struct[c][i] * (feats[i] - 0.1) * 1.5;
        }
        l += w_text[c][0] * (v0 / norm) + w_text[c][1] * (v1 / norm);
        logits[c] = l;
    }
    let m = logits[0].max(logits[1]);
    let e0 = (logits[0] - m).exp();
    let e1 = (logits[1] - m).exp();
    let expected = [e0 / (e0 + e1), e1 / (e0 + e1)];

    for c in 0..2 {
        assert!(
            (got[c] - expected[c]).abs() < 1e-12,
            "class {c} mismatch: got {} vs expected {}",
            got[c],
            expected[c]
        );
    }

    // Verify default policy uses RiskGuard (+0.08).
    let policy = TriagePolicy::default();
    assert!((policy.effective_tau_none() - 0.93).abs() < 1e-12);
}

#[test]
fn cli_triage_positional_input_conflicts_and_help_copy() {
    let dir = TempDir::new().expect("tempdir");
    let atif_path = dir.path().join("pos.atif.jsonl");
    let line = json!({
        "session_id": "demo__pos",
        "steps": [{
            "step_id": 1,
            "tool_calls": [{"arguments": {"command": "cat missing.rs", "exit_code": 1, "output_chars": 55}}],
            "observation": {"results": [{"content": "cat: missing.rs: No such file or directory"}]}
        }]
    });
    std::fs::write(&atif_path, format!("{line}\n")).expect("write atif");

    // Positional <INPUT> succeeds without --input.
    let pos_out = Command::new(bin())
        .arg("triage")
        .arg(&atif_path)
        .arg("--json")
        .output()
        .expect("run positional triage");
    assert!(
        pos_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&pos_out.stderr)
    );
    let report: Value = serde_json::from_slice(&pos_out.stdout).expect("parse json");
    assert_eq!(report["summary"]["total_spans"], 1);
    assert_eq!(report["spans"][0]["label"], "shell_error");

    // Providing both positional and --input fails cleanly.
    let both = Command::new(bin())
        .arg("triage")
        .arg(&atif_path)
        .arg("--input")
        .arg(&atif_path)
        .output()
        .expect("run conflicting args");
    assert!(!both.status.success());

    // Omitting both positional and --input fails cleanly.
    let missing = Command::new(bin())
        .args(["triage", "--json"])
        .output()
        .expect("run missing input");
    assert!(!missing.status.success());

    // Help copy clearly distinguishes span-level triage from `discover --signals`.
    let help = Command::new(bin())
        .args(["triage", "--help"])
        .output()
        .expect("run triage --help");
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(
        help_text.contains("span-level friction triage")
            && help_text.contains("discover --signals"),
        "unexpected help text: {help_text}"
    );
}

#[test]
fn cli_triage_handles_broken_pipe_cleanly_without_panicking() {
    let dir = TempDir::new().expect("tempdir");
    let atif_path = dir.path().join("large.atif.jsonl");

    // Emit 600 spans so pretty JSON output exceeds OS pipe buffer (>100 KiB).
    let mut steps = Vec::with_capacity(600);
    for i in 1..=600 {
        steps.push(json!({
            "step_id": i,
            "tool_calls": [{"arguments": {"command": format!("sed -n '1,20p' src/f_{i}.rs"), "exit_code": 0, "output_chars": 200}}],
            "observation": {"results": [{"content": "pub fn ok() -> bool { true }"}]}
        }));
    }
    let row = json!({"session_id": "demo__pipe", "steps": steps});
    std::fs::write(&atif_path, format!("{row}\n")).expect("write large atif");

    let mut child = Command::new(bin())
        .arg("triage")
        .arg(&atif_path)
        .arg("--json")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn triage");

    // Read a tiny prefix and immediately close the read end (simulating `| head -n 5`).
    {
        let mut stdout = child.stdout.take().expect("stdout");
        let mut buf = [0u8; 64];
        let n = stdout.read(&mut buf).expect("read prefix");
        assert!(n > 0);
        // `stdout` drops here, closing the pipe read end and triggering EPIPE on the child.
    }

    let mut stderr_buf = String::new();
    if let Some(mut stderr) = child.stderr.take() {
        stderr.read_to_string(&mut stderr_buf).expect("read stderr");
    }
    let status = child.wait().expect("wait child");
    assert!(
        status.success(),
        "expected exit 0 on broken pipe, got {status:?}, stderr: {stderr_buf}"
    );
    assert!(
        stderr_buf.is_empty(),
        "expected empty stderr on broken pipe, got: {stderr_buf}"
    );
}
