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
    for ptr in [
        "/message/content",
        "/payload/text",
        "/payload/content",
        "/content",
        "/text",
    ] {
        if let Some(s) = rec.pointer(ptr).and_then(Value::as_str)
            && !s.is_empty()
        {
            return Some(s.to_owned());
        }
    }
    None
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
