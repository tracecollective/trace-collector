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
    if let Some(r) = rec.get("role").and_then(Value::as_str) {
        return r.to_owned();
    }
    if let Some(r) = rec.pointer("/message/role").and_then(Value::as_str) {
        return r.to_owned();
    }
    if let Some(r) = rec.pointer("/payload/role").and_then(Value::as_str) {
        return r.to_owned();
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
            "system" | "session_meta" | "turn_context" => "system",
            other => other,
        }
        .to_owned();
    }
    "unknown".to_owned()
}

fn extract_preview_text(rec: &Value) -> Option<String> {
    // 1. Direct string fields (Claude Code, Codex event_msg/function_call/output, Antigravity, etc.)
    for ptr in [
        "/message/content",
        "/payload/text",
        "/payload/message",
        "/payload/content",
        "/payload/arguments",
        "/payload/output",
        "/payload/input",
        "/payload/encrypted_content",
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
    //    Anthropic/Claude Code message.content blocks, etc.)
    for ptr in [
        "/payload/content",
        "/payload/summary",
        "/payload/output",
        "/message/content",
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

    None
}

fn extract_block_text(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::String(s) if !s.is_empty() => out.push(s.clone()),
        Value::Object(map) => {
            for key in ["text", "content", "output", "input", "arguments", "message"] {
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
        if let Some(name) = rec.pointer(ptr).and_then(Value::as_str) {
            actions.push(AtifAction {
                tool_name: name.to_owned(),
                canonical: canonical_action_kind(name),
            });
        }
    }
    for ptr in ["/message/content", "/payload/content", "/content"] {
        if let Some(arr) = rec.pointer(ptr).and_then(Value::as_array) {
            for item in arr {
                if item.get("type").and_then(Value::as_str) == Some("tool_use")
                    && let Some(name) = item.get("name").and_then(Value::as_str)
                {
                    actions.push(AtifAction {
                        tool_name: name.to_owned(),
                        canonical: canonical_action_kind(name),
                    });
                }
            }
        }
    }
    actions
}

fn canonical_action_kind(tool_name: &str) -> Option<&'static str> {
    match tool_name.to_ascii_lowercase().as_str() {
        "bash" | "exec_command" | "run_command" | "shell" | "run_terminal_cmd" => {
            Some("shell_command")
        }
        "read" | "read_file" | "view_file" => Some("file_read"),
        "write" | "write_file" | "edit" | "edit_file" | "apply_patch" => Some("file_write"),
        "grep" | "glob" | "search" => Some("code_search"),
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
}
