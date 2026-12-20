//! ATIF v2.0 `.atif.jsonl` derivative exporter with first-class `modified_fields`
//! redaction/omission metadata.

use crate::error::CollectorError;
use crate::redactor::{FieldModification, RedactedTrace};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Serialize)]
struct AtifManifestLine<'a> {
    #[serde(rename = "type")]
    record_type: &'static str,
    schema_version: &'static str,
    document_type: &'static str,
    envelope_id: &'a str,
    source_harness: &'a str,
    step_count: usize,
    redaction_applied: bool,
    opaque_ciphertext_policy: &'a str,
    omissions: &'a BTreeMap<String, usize>,
}

#[derive(Debug, Serialize)]
struct AtifTrajectoryLine<'a> {
    #[serde(rename = "type")]
    record_type: &'static str,
    schema_version: &'static str,
    trajectory_id: &'a str,
    harness: &'a str,
    steps: Vec<AtifStep>,
}

#[derive(Debug, Serialize)]
struct AtifStep {
    step_index: usize,
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    actions: Vec<AtifAction>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    modified_fields: BTreeMap<String, FieldModification>,
}

#[derive(Debug, Serialize)]
struct AtifAction {
    tool_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    canonical: Option<&'static str>,
}

/// Render a redacted trace as ATIF v2.0 `.atif.jsonl` (line 1 `meta.manifest`,
/// line 2 consolidated `trajectory` with per-step `modified_fields`).
///
/// # Errors
/// Returns [`CollectorError::Json`] if serialization fails.
pub fn render_atif_v2_jsonl(
    trace: &RedactedTrace,
    envelope_id: &str,
) -> Result<String, CollectorError> {
    let mut steps = Vec::with_capacity(trace.records.len());
    for (idx, (rec, mods)) in trace
        .records
        .iter()
        .zip(trace.per_record_modifications.iter())
        .enumerate()
    {
        let role = infer_role(rec);
        let content = extract_preview_text(rec);
        let actions = extract_actions(rec);
        steps.push(AtifStep {
            step_index: idx,
            role,
            content,
            actions,
            modified_fields: mods.clone(),
        });
    }

    let manifest = AtifManifestLine {
        record_type: "meta.manifest",
        schema_version: "2.0",
        document_type: "trajectories",
        envelope_id,
        source_harness: trace.harness.as_str(),
        step_count: steps.len(),
        redaction_applied: !trace.omissions.is_empty(),
        opaque_ciphertext_policy: trace.opaque_ciphertext_policy.as_str(),
        omissions: &trace.omissions,
    };

    let traj = AtifTrajectoryLine {
        record_type: "trajectory",
        schema_version: "2.0",
        trajectory_id: envelope_id,
        harness: trace.harness.as_str(),
        steps,
    };

    let mut out = String::new();
    out.push_str(&serde_json::to_string(&manifest)?);
    out.push('\n');
    out.push_str(&serde_json::to_string(&traj)?);
    out.push('\n');
    Ok(out)
}

fn infer_role(rec: &Value) -> String {
    for ptr in ["/role", "/message/role", "/payload/role", "/data/role"] {
        if let Some(r) = rec.pointer(ptr).and_then(Value::as_str) {
            return normalize_role(r);
        }
    }
    if let Some(pt) = rec.pointer("/payload/type").and_then(Value::as_str) {
        match pt {
            "user_message" => return "user".to_owned(),
            "agent_message" | "agent_reasoning" | "reasoning" | "function_call"
            | "custom_tool_call" => return "assistant".to_owned(),
            "function_call_output" | "custom_tool_call_output" => return "tool".to_owned(),
            _ => {}
        }
    }
    if let Some(t) = rec.get("type").and_then(Value::as_str) {
        return match t {
            "user" => "user",
            "assistant" | "response_item" => "assistant",
            "tool" | "toolResult" | "tool_result" => "tool",
            "system"
            | "session_meta"
            | "turn_context"
            | "session"
            | "hermes_session"
            | "opencode_session"
            | "idle"
            | "model-switched"
            | "model_change"
            | "thinking_level_change" => "system",
            other => other,
        }
        .to_owned();
    }
    "unknown".to_owned()
}

fn normalize_role(role: &str) -> String {
    match role {
        "toolResult" | "tool_result" => "tool".to_owned(),
        other => other.to_owned(),
    }
}

fn extract_preview_text(rec: &Value) -> Option<String> {
    // 1. Direct string fields (Claude Code, Codex event_msg/function_call/output,
    //    Antigravity, Hermes, OpenCode, etc.)
    for ptr in [
        "/message/content",
        "/payload/text",
        "/payload/message",
        "/payload/content",
        "/payload/arguments",
        "/payload/output",
        "/payload/input",
        "/payload/encrypted_content",
        "/data/text",
        "/data/content",
        "/content",
        "/text",
    ] {
        if let Some(s) = rec.pointer(ptr).and_then(Value::as_str)
            && !s.is_empty()
        {
            return Some(s.to_owned());
        }
    }

    // 2. Structured array-of-blocks fields (Codex response_item message.content / reasoning.summary,
    //    Anthropic/Claude Code & Pi message.content blocks, OpenCode data.content / parts, etc.)
    for ptr in [
        "/payload/content",
        "/payload/summary",
        "/payload/output",
        "/message/content",
        "/data/content",
        "/parts",
        "/content",
    ] {
        if let Some(arr) = rec.pointer(ptr).and_then(Value::as_array) {
            let mut parts = Vec::new();
            for item in arr {
                extract_block_text(item, &mut parts);
            }
            if !parts.is_empty() {
                return Some(parts.join("\n"));
            }
        }
    }

    // 3. Fallback: assistant tool_calls payload (Antigravity, Hermes SQLite) when content is empty/null.
    for ptr in [
        "/tool_calls",
        "/message/tool_calls",
        "/payload/tool_calls",
        "/data/tool_calls",
    ] {
        if let Some(val) = rec.pointer(ptr) {
            let mut parts = Vec::new();
            extract_tool_calls_text(val, &mut parts);
            if !parts.is_empty() {
                return Some(parts.join("\n"));
            }
        }
    }

    None
}

fn extract_tool_calls_text(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::Array(items) => {
            for item in items {
                extract_block_text(item, out);
            }
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.starts_with('[')
                && let Ok(Value::Array(items)) = serde_json::from_str::<Value>(trimmed)
            {
                for item in &items {
                    extract_block_text(item, out);
                }
            } else if !trimmed.is_empty() {
                out.push(trimmed.to_owned());
            }
        }
        _ => {}
    }
}

fn extract_block_text(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::String(s) if !s.is_empty() => out.push(s.clone()),
        Value::Object(map) => {
            for key in [
                "text",
                "content",
                "output",
                "input",
                "arguments",
                "args",
                "message",
            ] {
                match map.get(key) {
                    Some(Value::String(s)) if !s.is_empty() => out.push(s.clone()),
                    Some(Value::Array(items)) => {
                        for sub in items {
                            extract_block_text(sub, out);
                        }
                    }
                    Some(Value::Object(obj)) => {
                        if let Ok(serialized) = serde_json::to_string(obj)
                            && !serialized.is_empty()
                        {
                            out.push(serialized);
                        }
                    }
                    _ => {}
                }
            }
            // OpenAI / Antigravity / Hermes `function: { name, arguments }` nested object.
            if let Some(func) = map.get("function") {
                extract_block_text(func, out);
            }
            // OpenCode `tool` block `state: { input, content, output, error }`.
            if let Some(state) = map.get("state") {
                extract_block_text(state, out);
            }
            if let Some(Value::String(url)) = map.get("image_url")
                && !url.is_empty()
            {
                out.push(url.clone());
            } else if let Some(url) = map
                .get("image_url")
                .and_then(|v| v.get("url"))
                .and_then(Value::as_str)
                && !url.is_empty()
            {
                out.push(url.to_owned());
            }
        }
        _ => {}
    }
}

fn extract_actions(rec: &Value) -> Vec<AtifAction> {
    let mut actions = Vec::new();
    for ptr in ["/payload/name", "/tool_use/name", "/name"] {
        if let Some(name) = rec.pointer(ptr).and_then(Value::as_str)
            && !name.is_empty()
        {
            actions.push(AtifAction {
                tool_name: name.to_owned(),
                canonical: canonical_action_kind(name),
            });
        }
    }

    // Content block arrays across Claude Code (`tool_use`), Pi (`toolCall`),
    // OpenCode v2 (`data.content` `tool`), and OpenCode v1 (`parts` `tool`).
    for ptr in [
        "/message/content",
        "/payload/content",
        "/data/content",
        "/parts",
        "/content",
    ] {
        if let Some(arr) = rec.pointer(ptr).and_then(Value::as_array) {
            for item in arr {
                let block_type = item.get("type").and_then(Value::as_str);
                if matches!(
                    block_type,
                    Some("tool_use" | "toolCall" | "tool_call" | "tool")
                ) && let Some(name) = extract_tool_call_name(item)
                {
                    actions.push(AtifAction {
                        tool_name: name.to_owned(),
                        canonical: canonical_action_kind(name),
                    });
                }
            }
        }
    }

    // Antigravity & Hermes `tool_calls` arrays (native JSON array or JSON-encoded string).
    for ptr in [
        "/tool_calls",
        "/message/tool_calls",
        "/payload/tool_calls",
        "/data/tool_calls",
    ] {
        if let Some(tc_val) = rec.pointer(ptr) {
            extract_tool_calls_actions(tc_val, &mut actions);
        }
    }

    actions
}

fn extract_tool_calls_actions(val: &Value, actions: &mut Vec<AtifAction>) {
    match val {
        Value::Array(items) => {
            for item in items {
                if let Some(name) = extract_tool_call_name(item) {
                    actions.push(AtifAction {
                        tool_name: name.to_owned(),
                        canonical: canonical_action_kind(name),
                    });
                }
            }
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.starts_with('[')
                && let Ok(Value::Array(items)) = serde_json::from_str::<Value>(trimmed)
            {
                for item in &items {
                    if let Some(name) = extract_tool_call_name(item) {
                        actions.push(AtifAction {
                            tool_name: name.to_owned(),
                            canonical: canonical_action_kind(name),
                        });
                    }
                }
            }
        }
        _ => {}
    }
}

fn extract_tool_call_name(item: &Value) -> Option<&str> {
    item.pointer("/function/name")
        .or_else(|| item.get("name"))
        .or_else(|| item.get("tool_name"))
        .or_else(|| item.get("tool"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

fn canonical_action_kind(tool_name: &str) -> Option<&'static str> {
    match tool_name.to_ascii_lowercase().as_str() {
        "bash" | "exec_command" | "run_command" | "shell" | "run_terminal_cmd" | "terminal"
        | "execute" | "execute_command" => Some("shell_command"),
        "read" | "read_file" | "view_file" | "view_file_outline" | "view_code_item" => {
            Some("file_read")
        }
        "write"
        | "write_file"
        | "write_to_file"
        | "edit"
        | "edit_file"
        | "replace_file_content"
        | "multi_replace_file_content"
        | "apply_patch" => Some("file_write"),
        "grep" | "grep_search" | "glob" | "find_by_name" | "search" | "list_dir" => {
            Some("code_search")
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::RulesOnlyDetector;
    use crate::provenance::AllowRoots;
    use crate::redactor::{OpaqueCiphertextPolicy, RedactOptions, redact_jsonl};
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn codex_atif_export_preserves_redacted_content_and_modified_fields() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("mkdir");
        let trace_path = root.join("rollout.jsonl");

        let synthetic_token = format!("{}_{}", "ghp", "abcdefghijklmnopqrstuvwxyz123456");
        let lines = [
            serde_json::json!({
                "type": "session_meta",
                "payload": { "cwd": root.display().to_string() }
            }),
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        { "type": "input_text", "text": "Please email alice@example.org" }
                    ]
                }
            }),
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "name": "exec_command",
                    "arguments": format!("{{\"cmd\":\"echo {synthetic_token}\"}}")
                }
            }),
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "output": "Reachable at 198.51.100.42"
                }
            }),
            serde_json::json!({
                "type": "event_msg",
                "payload": {
                    "type": "user_message",
                    "message": "Call 555-867-5309"
                }
            }),
        ];
        let raw = lines
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";

        let allow = AllowRoots::try_new(&[root]).expect("allow");
        let redacted = redact_jsonl(
            &raw,
            &trace_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact codex");

        let atif = render_atif_v2_jsonl(&redacted, "env-codex-test").expect("render atif");
        let mut atif_lines = atif.lines();
        let _manifest: Value =
            serde_json::from_str(atif_lines.next().expect("manifest")).expect("parse manifest");
        let traj: Value =
            serde_json::from_str(atif_lines.next().expect("trajectory")).expect("parse traj");
        let steps = traj["steps"].as_array().expect("steps array");

        assert_eq!(steps.len(), 5);
        assert_eq!(steps[1]["role"], "user");
        assert_eq!(steps[1]["content"], "Please email [REDACTED:EMAIL]");
        assert!(steps[1]["modified_fields"].is_object());
        assert!(
            !steps[1]["modified_fields"]
                .as_object()
                .expect("modified_fields obj")
                .is_empty()
        );

        assert_eq!(steps[2]["role"], "assistant");
        assert!(
            steps[2]["content"]
                .as_str()
                .expect("function_call content")
                .contains("[REDACTED:SECRET_TOKEN]")
        );
        assert_eq!(steps[2]["actions"][0]["canonical"], "shell_command");

        assert_eq!(steps[3]["role"], "tool");
        assert_eq!(steps[3]["content"], "Reachable at [REDACTED:IP_ADDRESS]");

        assert_eq!(steps[4]["role"], "user");
        assert_eq!(steps[4]["content"], "Call [REDACTED:PHONE]");
    }

    #[test]
    fn antigravity_pi_hermes_claude_and_opencode_atif_tool_calls_map_cleanly() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("mkdir");
        let allow = AllowRoots::try_new(std::slice::from_ref(&root)).expect("allow");
        let synthetic_token = format!("{}_{}", "ghp", "abcdefghijklmnopqrstuvwxyz123456");

        // 1. Antigravity: `tool_calls` array with nested `function.name` & flat `name`, plus redacted args
        let ag_path = root.join("transcript.jsonl");
        let ag_raw = format!(
            "{}\n{}\n",
            serde_json::json!({
                "conversation_id": "conv-ag-1",
                "workspace_roots": [root.display().to_string()],
                "role": "user",
                "content": "Check repo for alice@example.org"
            }),
            serde_json::json!({
                "conversation_id": "conv-ag-1",
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_1",
                        "type": "function",
                        "function": {
                            "name": "run_command",
                            "arguments": format!("{{\"CommandLine\":\"echo {synthetic_token}\"}}")
                        }
                    },
                    {
                        "id": "tc_2",
                        "name": "read_file",
                        "args": {"Path": "src/main.rs"}
                    }
                ]
            })
        );
        let ag_redacted = redact_jsonl(
            &ag_raw,
            &ag_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact antigravity");
        let ag_atif = render_atif_v2_jsonl(&ag_redacted, "env-ag").expect("atif ag");
        let ag_traj: Value =
            serde_json::from_str(ag_atif.lines().nth(1).expect("traj")).expect("parse ag traj");
        let ag_steps = ag_traj["steps"].as_array().expect("ag steps");
        assert_eq!(ag_steps[1]["actions"][0]["tool_name"], "run_command");
        assert_eq!(ag_steps[1]["actions"][0]["canonical"], "shell_command");
        assert_eq!(ag_steps[1]["actions"][1]["tool_name"], "read_file");
        assert_eq!(ag_steps[1]["actions"][1]["canonical"], "file_read");
        assert!(
            ag_steps[1]["content"]
                .as_str()
                .expect("ag fallback tool_calls content")
                .contains("[REDACTED:SECRET_TOKEN]")
        );
        assert!(
            !ag_steps[1]["modified_fields"]
                .as_object()
                .expect("ag modified_fields")
                .is_empty()
        );

        // 2. Pi: `toolCall` content block + `toolResult` role
        let pi_path = root.join("pi-session.jsonl");
        let pi_raw = format!(
            "{}\n{}\n{}\n",
            serde_json::json!({"type": "session", "version": 3, "id": "pi-1", "cwd": root.display().to_string()}),
            serde_json::json!({
                "type": "message",
                "id": "m1",
                "parentId": null,
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Running tests for bob@example.org"},
                        {"type": "toolCall", "id": "call_1", "name": "bash", "arguments": {"command": "cargo test"}}
                    ]
                }
            }),
            serde_json::json!({
                "type": "message",
                "id": "m2",
                "parentId": "m1",
                "message": {
                    "role": "toolResult",
                    "content": [{"type": "text", "text": "ok 198.51.100.7"}]
                }
            })
        );
        let pi_redacted = redact_jsonl(
            &pi_raw,
            &pi_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact pi");
        let pi_atif = render_atif_v2_jsonl(&pi_redacted, "env-pi").expect("atif pi");
        let pi_traj: Value =
            serde_json::from_str(pi_atif.lines().nth(1).expect("traj")).expect("parse pi traj");
        let pi_steps = pi_traj["steps"].as_array().expect("pi steps");
        assert_eq!(pi_steps[1]["role"], "assistant");
        assert_eq!(pi_steps[1]["actions"][0]["tool_name"], "bash");
        assert_eq!(pi_steps[1]["actions"][0]["canonical"], "shell_command");
        assert!(
            pi_steps[1]["content"]
                .as_str()
                .expect("pi content")
                .contains("[REDACTED:EMAIL]")
        );
        assert_eq!(pi_steps[2]["role"], "tool");
        assert_eq!(pi_steps[2]["content"], "ok [REDACTED:IP_ADDRESS]");

        // 3. Hermes: `tool_calls` stored as JSON-encoded string column
        let hermes_path = root.join("hermes.jsonl");
        let hermes_tc_json = serde_json::json!([
            {
                "id": "hcall_1",
                "type": "function",
                "function": {
                    "name": "terminal",
                    "arguments": format!("{{\"cmd\":\"curl -H 'Authorization: Bearer {synthetic_token}'\"}}")
                }
            }
        ])
        .to_string();
        let hermes_raw = format!(
            "{}\n{}\n",
            serde_json::json!({"type": "hermes_session", "harness": "hermes", "session_id": "h1", "cwd": root.display().to_string()}),
            serde_json::json!({
                "type": "message",
                "harness": "hermes",
                "session_id": "h1",
                "cwd": root.display().to_string(),
                "role": "assistant",
                "content": "",
                "tool_calls": hermes_tc_json
            })
        );
        let hermes_redacted = redact_jsonl(
            &hermes_raw,
            &hermes_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact hermes");
        let hermes_atif =
            render_atif_v2_jsonl(&hermes_redacted, "env-hermes").expect("atif hermes");
        let hermes_traj: Value = serde_json::from_str(hermes_atif.lines().nth(1).expect("traj"))
            .expect("parse hermes traj");
        let hermes_steps = hermes_traj["steps"].as_array().expect("hermes steps");
        assert_eq!(hermes_steps[1]["actions"][0]["tool_name"], "terminal");
        assert_eq!(hermes_steps[1]["actions"][0]["canonical"], "shell_command");
        assert!(
            hermes_steps[1]["content"]
                .as_str()
                .expect("hermes content")
                .contains("[REDACTED:SECRET_TOKEN]")
        );
        assert!(
            !hermes_steps[1]["modified_fields"]
                .as_object()
                .expect("hermes modified_fields")
                .is_empty()
        );

        // 4. Claude Code: `tool_use` + `tool_result`
        let cc_path = root.join("claude.jsonl");
        let cc_raw = format!(
            "{}\n{}\n",
            serde_json::json!({
                "type": "assistant",
                "sessionId": "cc-1",
                "cwd": root.display().to_string(),
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "tu_1", "name": "Edit", "input": {"file_path": "src/lib.rs"}}
                    ]
                }
            }),
            serde_json::json!({
                "type": "user",
                "sessionId": "cc-1",
                "cwd": root.display().to_string(),
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu_1", "content": "Updated for carol@example.org"}
                    ]
                }
            })
        );
        let cc_redacted = redact_jsonl(
            &cc_raw,
            &cc_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact claude");
        let cc_atif = render_atif_v2_jsonl(&cc_redacted, "env-cc").expect("atif cc");
        let cc_traj: Value =
            serde_json::from_str(cc_atif.lines().nth(1).expect("traj")).expect("parse cc traj");
        let cc_steps = cc_traj["steps"].as_array().expect("cc steps");
        assert_eq!(cc_steps[0]["actions"][0]["tool_name"], "Edit");
        assert_eq!(cc_steps[0]["actions"][0]["canonical"], "file_write");
        assert_eq!(cc_steps[1]["content"], "Updated for [REDACTED:EMAIL]");

        // 5. OpenCode (v2 `data.content` + v1 `parts`)
        let oc_path = root.join("opencode.jsonl");
        let oc_raw = format!(
            "{}\n{}\n{}\n",
            serde_json::json!({
                "type": "opencode_session",
                "harness": "opencode",
                "session_id": "oc-1",
                "cwd": root.display().to_string()
            }),
            serde_json::json!({
                "type": "assistant",
                "harness": "opencode",
                "session_id": "oc-1",
                "role": "assistant",
                "cwd": root.display().to_string(),
                "data": {
                    "content": [
                        {"type": "text", "text": "Checking files"},
                        {"type": "tool", "id": "t1", "name": "execute", "state": {"status": "completed", "input": {"command": "ls"}, "content": "contact dave@example.org"}}
                    ]
                }
            }),
            serde_json::json!({
                "type": "message",
                "harness": "opencode",
                "session_id": "oc-1",
                "role": "assistant",
                "cwd": root.display().to_string(),
                "parts": [
                    {"type": "tool", "callID": "t2", "tool": "grep", "state": {"status": "completed", "output": "match"}}
                ]
            })
        );
        let oc_redacted = redact_jsonl(
            &oc_raw,
            &oc_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact opencode");
        let oc_atif = render_atif_v2_jsonl(&oc_redacted, "env-oc").expect("atif oc");
        let oc_traj: Value =
            serde_json::from_str(oc_atif.lines().nth(1).expect("traj")).expect("parse oc traj");
        let oc_steps = oc_traj["steps"].as_array().expect("oc steps");
        assert_eq!(oc_steps[1]["actions"][0]["tool_name"], "execute");
        assert_eq!(oc_steps[1]["actions"][0]["canonical"], "shell_command");
        assert!(
            oc_steps[1]["content"]
                .as_str()
                .expect("oc content")
                .contains("[REDACTED:EMAIL]")
        );
        assert_eq!(oc_steps[2]["actions"][0]["tool_name"], "grep");
        assert_eq!(oc_steps[2]["actions"][0]["canonical"], "code_search");
    }
}
