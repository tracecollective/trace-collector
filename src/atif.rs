//! Official ATIF v2.0.0 `.atif.jsonl` derivative exporter with first-class
//! `modified_fields` (`RedactionInfo[]`) metadata.
//!
//! Emits strict ATIF v2.0 `trajectories` NDJSON validated against `atif[pydantic]==2.0.0`:
//! - Line 1: `MetaRecord` (`type = "meta"`, `meta.schema_version = "ATIF-v2.0"`,
//!   `meta.document_type = "trajectories"`, `meta.manifest.trajectories`, `meta.extensions`)
//! - Line 2: `TrajectoryRecord` (`type = "trajectory"`, `trajectory_id`, `trajectory = { ... }`)
//! - Lines 3..N+2: `StepRecord` (`type = "step"`, `trajectory_id`, `step = { ... }`)

use crate::error::CollectorError;
use crate::redactor::{FieldModification, RedactedTrace};
use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Official ATIF v2.0 schema version string.
pub const ATIF_SCHEMA_VERSION: &str = "ATIF-v2.0";

#[derive(Debug, Serialize)]
struct AtifMetaRecord<'a> {
    #[serde(rename = "type")]
    record_type: &'static str,
    meta: AtifMetaBody<'a>,
}

#[derive(Debug, Serialize)]
struct AtifMetaBody<'a> {
    schema_version: &'static str,
    document_type: &'static str,
    manifest: AtifManifest<'a>,
    extensions: BTreeMap<&'static str, Value>,
}

#[derive(Debug, Serialize)]
struct AtifManifest<'a> {
    trajectories: Vec<AtifManifestTrajectory<'a>>,
}

#[derive(Debug, Serialize)]
struct AtifManifestTrajectory<'a> {
    #[serde(rename = "type")]
    record_type: &'static str,
    trajectory_id: &'a str,
    trajectory: AtifTrajectoryHeader<'a>,
}

#[derive(Debug, Serialize)]
struct AtifTrajectoryRecord<'a> {
    #[serde(rename = "type")]
    record_type: &'static str,
    trajectory_id: &'a str,
    trajectory: AtifTrajectoryBody<'a>,
}

#[derive(Debug, Serialize)]
struct AtifTrajectoryHeader<'a> {
    agent: AtifAgent<'a>,
    step_count: usize,
    first_step_id: usize,
}

#[derive(Debug, Serialize)]
struct AtifTrajectoryBody<'a> {
    agent: AtifAgent<'a>,
    step_count: usize,
    first_step_id: usize,
    final_metrics: AtifFinalMetrics,
    tags: Vec<&'static str>,
}

#[derive(Debug, Serialize)]
struct AtifAgent<'a> {
    name: &'a str,
}

#[derive(Debug, Serialize)]
struct AtifFinalMetrics {
    total_steps: usize,
}

#[derive(Debug, Serialize)]
struct AtifStepRecord<'a> {
    #[serde(rename = "type")]
    record_type: &'static str,
    trajectory_id: &'a str,
    step: AtifStep,
}

#[derive(Debug, Serialize)]
struct AtifStep {
    step_id: usize,
    source: &'static str,
    content: Vec<AtifContentPart>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    actions: Vec<AtifAction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<&'static str>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AtifContentPart {
    Text {
        text: String,
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        modified_fields: BTreeMap<&'static str, AtifFieldMod>,
    },
    Action {
        action_id: String,
    },
}

#[derive(Debug, Serialize)]
struct AtifFieldMod {
    redactions: Vec<AtifRedactionInfo>,
}

#[derive(Debug, Serialize)]
struct AtifRedactionInfo {
    strategy: &'static str,
    reason: &'static str,
    code: String,
    count: usize,
}

#[derive(Debug, Serialize)]
struct AtifAction {
    action_id: String,
    #[serde(rename = "type")]
    action_type: &'static str,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    arguments: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    canonical: Option<Value>,
}

struct ExtractedAction {
    tool_name: String,
    arguments: Option<Value>,
}

/// Derive a strict ATIF v2.0 `traj-<32-lowercase-hex>` identifier from `envelope_id`.
fn make_trajectory_id(envelope_id: &str) -> String {
    let stripped: String = envelope_id
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if stripped.len() == 32 {
        return format!("traj-{stripped}");
    }
    let mut h = Sha256::new();
    h.update(envelope_id.as_bytes());
    let hex = format!("{:x}", h.finalize());
    format!("traj-{}", &hex[..32])
}

/// Render a redacted trace as official ATIF v2.0.0 `.atif.jsonl`:
/// - Line 1: `MetaRecord` (`type = "meta"`)
/// - Line 2: `TrajectoryRecord` (`type = "trajectory"`)
/// - Lines 3..N+2: `StepRecord` (`type = "step"`)
///
/// # Errors
/// Returns [`CollectorError::Json`] if serialization fails.
pub fn render_atif_v2_jsonl(
    trace: &RedactedTrace,
    envelope_id: &str,
) -> Result<String, CollectorError> {
    let trajectory_id = make_trajectory_id(envelope_id);
    let mut steps = Vec::with_capacity(trace.records.len());
    let mut next_call_num = 1usize;

    for (idx, (rec, mods)) in trace
        .records
        .iter()
        .zip(trace.per_record_modifications.iter())
        .enumerate()
    {
        let raw_role = infer_role(rec);
        let source = map_role_to_atif_source(&raw_role);
        let preview_text = extract_preview_text(rec);
        let extracted_actions = extract_actions(rec);

        let mut content_parts: Vec<AtifContentPart> = Vec::new();
        let mut actions: Vec<AtifAction> = Vec::new();

        let redactions = aggregate_redactions(mods);
        let mut text_mod_fields = BTreeMap::new();
        if !redactions.is_empty() {
            text_mod_fields.insert("text", AtifFieldMod { redactions });
        }

        if let Some(text) = preview_text {
            content_parts.push(AtifContentPart::Text {
                text,
                modified_fields: text_mod_fields,
            });
        } else if !text_mod_fields.is_empty() || extracted_actions.is_empty() {
            content_parts.push(AtifContentPart::Text {
                text: String::new(),
                modified_fields: text_mod_fields,
            });
        }

        // ATIF v2.0.0: actions belong on `agent` steps. If a non-agent record somehow
        // carries tool calls, promote source to `agent` so schema validation stays clean.
        let effective_source = if !extracted_actions.is_empty() {
            "agent"
        } else {
            source
        };

        for act in extracted_actions {
            let action_id = format!("call-{next_call_num}");
            next_call_num += 1;
            let canonical = build_canonical_overlay(&act.tool_name, act.arguments.as_ref());
            content_parts.push(AtifContentPart::Action {
                action_id: action_id.clone(),
            });
            actions.push(AtifAction {
                action_id,
                action_type: "tool",
                name: act.tool_name,
                arguments: act.arguments,
                canonical,
            });
        }

        let stop_reason = if effective_source == "agent" {
            if actions.is_empty() {
                Some("completed")
            } else {
                Some("tools")
            }
        } else {
            None
        };

        steps.push(AtifStep {
            step_id: idx + 1,
            source: effective_source,
            content: content_parts,
            actions,
            stop_reason,
        });
    }

    let step_count = steps.len();
    let harness_name = trace.harness.as_str();

    let mut extensions = BTreeMap::new();
    extensions.insert(
        "org.tracecollective.export",
        json!({
            "format": "tc-atif-v2-derivative/1",
            "envelope_id": envelope_id,
            "source_harness": harness_name,
            "redaction_applied": !trace.omissions.is_empty(),
            "opaque_ciphertext_policy": trace.opaque_ciphertext_policy.as_str(),
            "omissions": &trace.omissions,
        }),
    );

    let meta_rec = AtifMetaRecord {
        record_type: "meta",
        meta: AtifMetaBody {
            schema_version: ATIF_SCHEMA_VERSION,
            document_type: "trajectories",
            manifest: AtifManifest {
                trajectories: vec![AtifManifestTrajectory {
                    record_type: "trajectory",
                    trajectory_id: &trajectory_id,
                    trajectory: AtifTrajectoryHeader {
                        agent: AtifAgent { name: harness_name },
                        step_count,
                        first_step_id: 1,
                    },
                }],
            },
            extensions,
        },
    };

    let traj_rec = AtifTrajectoryRecord {
        record_type: "trajectory",
        trajectory_id: &trajectory_id,
        trajectory: AtifTrajectoryBody {
            agent: AtifAgent { name: harness_name },
            step_count,
            first_step_id: 1,
            final_metrics: AtifFinalMetrics {
                total_steps: step_count,
            },
            tags: vec!["open-trace", "trace-collector", "redacted"],
        },
    };

    let mut out = String::new();
    out.push_str(&serde_json::to_string(&meta_rec)?);
    out.push('\n');
    out.push_str(&serde_json::to_string(&traj_rec)?);
    out.push('\n');
    for step in steps {
        let step_rec = AtifStepRecord {
            record_type: "step",
            trajectory_id: &trajectory_id,
            step,
        };
        out.push_str(&serde_json::to_string(&step_rec)?);
        out.push('\n');
    }
    Ok(out)
}

fn aggregate_redactions(mods: &BTreeMap<String, FieldModification>) -> Vec<AtifRedactionInfo> {
    let mut counts: BTreeMap<(&'static str, &'static str, String), usize> = BTreeMap::new();
    for m in mods.values() {
        if m.count == 0 {
            continue;
        }
        let code = format!("tc:{}", m.code.to_ascii_lowercase());
        *counts.entry((m.strategy, m.reason, code)).or_insert(0) += m.count;
    }
    counts
        .into_iter()
        .map(|((strategy, reason, code), count)| AtifRedactionInfo {
            strategy,
            reason,
            code,
            count,
        })
        .collect()
}

fn map_role_to_atif_source(role: &str) -> &'static str {
    match role {
        "user" => "user",
        "system" => "system",
        _ => "agent",
    }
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
            if let Some(func) = map.get("function") {
                extract_block_text(func, out);
            }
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

fn extract_actions(rec: &Value) -> Vec<ExtractedAction> {
    let mut actions = Vec::new();
    for (name_ptr, arg_ptr) in [
        ("/payload/name", "/payload/arguments"),
        ("/tool_use/name", "/tool_use/input"),
        ("/name", "/arguments"),
    ] {
        if let Some(name) = rec.pointer(name_ptr).and_then(Value::as_str)
            && !name.is_empty()
        {
            let args = rec
                .pointer(arg_ptr)
                .or_else(|| rec.pointer("/payload/input"))
                .and_then(normalize_arguments_object);
            actions.push(ExtractedAction {
                tool_name: name.to_owned(),
                arguments: args,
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
                    let args = extract_tool_call_args(item);
                    actions.push(ExtractedAction {
                        tool_name: name.to_owned(),
                        arguments: args,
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

fn extract_tool_calls_actions(val: &Value, actions: &mut Vec<ExtractedAction>) {
    match val {
        Value::Array(items) => {
            for item in items {
                if let Some(name) = extract_tool_call_name(item) {
                    actions.push(ExtractedAction {
                        tool_name: name.to_owned(),
                        arguments: extract_tool_call_args(item),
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
                        actions.push(ExtractedAction {
                            tool_name: name.to_owned(),
                            arguments: extract_tool_call_args(item),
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

fn extract_tool_call_args(item: &Value) -> Option<Value> {
    item.pointer("/function/arguments")
        .or_else(|| item.get("arguments"))
        .or_else(|| item.get("args"))
        .or_else(|| item.get("input"))
        .or_else(|| item.pointer("/state/input"))
        .and_then(normalize_arguments_object)
}

/// ATIF v2.0 `Action.arguments` must be a JSON object when present.
fn normalize_arguments_object(val: &Value) -> Option<Value> {
    match val {
        Value::Object(_) => Some(val.clone()),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return None;
            }
            if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) {
                return Some(Value::Object(obj));
            }
            let mut m = Map::new();
            m.insert(
                "__tc_raw_arguments__".to_owned(),
                Value::String(trimmed.to_owned()),
            );
            Some(Value::Object(m))
        }
        Value::Null => None,
        other => {
            let mut m = Map::new();
            m.insert("__tc_json_arguments__".to_owned(), other.clone());
            Some(Value::Object(m))
        }
    }
}

/// Emit a strictly schema-valid ATIF v2.0 `CanonicalActionStrict` when unambiguous.
fn build_canonical_overlay(tool_name: &str, args: Option<&Value>) -> Option<Value> {
    let lower = tool_name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "bash"
            | "exec_command"
            | "run_command"
            | "shell"
            | "run_terminal_cmd"
            | "terminal"
            | "execute"
            | "execute_command"
    ) && let Some(obj) = args.and_then(Value::as_object)
        && let Some(cmd) = obj
            .get("command")
            .or_else(|| obj.get("cmd"))
            .or_else(|| obj.get("CommandLine"))
            .and_then(Value::as_str)
        && !cmd.is_empty()
    {
        let mut shell = Map::new();
        shell.insert("command".to_owned(), Value::String(cmd.to_owned()));
        if let Some(cwd) = obj
            .get("cwd")
            .or_else(|| obj.get("workdir"))
            .and_then(Value::as_str)
            && !cwd.is_empty()
        {
            shell.insert("cwd".to_owned(), Value::String(cwd.to_owned()));
        }
        return Some(json!({
            "type": "shell_command",
            "shell_command": Value::Object(shell),
        }));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::RulesOnlyDetector;
    use crate::provenance::AllowRoots;
    use crate::redactor::{OpaqueCiphertextPolicy, RedactOptions, redact_jsonl};
    use std::fs;
    use tempfile::tempdir;

    fn parse_atif_lines(atif: &str) -> (Value, Value, Vec<Value>) {
        let mut lines = atif.lines();
        let meta: Value = serde_json::from_str(lines.next().expect("meta")).expect("parse meta");
        let traj: Value = serde_json::from_str(lines.next().expect("traj")).expect("parse traj");
        let steps: Vec<Value> = lines
            .map(|l| serde_json::from_str(l).expect("parse step"))
            .collect();
        (meta, traj, steps)
    }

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
        let (meta, traj, steps) = parse_atif_lines(&atif);

        // Line 1: official ATIF v2.0 MetaRecord
        assert_eq!(meta["type"], "meta");
        assert_eq!(meta["meta"]["schema_version"], "ATIF-v2.0");
        assert_eq!(meta["meta"]["document_type"], "trajectories");

        // Line 2: official ATIF v2.0 TrajectoryRecord
        assert_eq!(traj["type"], "trajectory");
        assert_eq!(traj["trajectory"]["agent"]["name"], "codex");
        assert_eq!(traj["trajectory"]["step_count"], 5);

        // Lines 3..7: official ATIF v2.0 StepRecords
        assert_eq!(steps.len(), 5);
        assert_eq!(steps[1]["step"]["source"], "user");
        assert_eq!(
            steps[1]["step"]["content"][0]["text"],
            "Please email [REDACTED:EMAIL]"
        );
        assert!(
            !steps[1]["step"]["content"][0]["modified_fields"]["text"]["redactions"]
                .as_array()
                .expect("redactions array")
                .is_empty()
        );

        assert_eq!(steps[2]["step"]["source"], "agent");
        assert!(
            steps[2]["step"]["content"][0]["text"]
                .as_str()
                .expect("function_call content")
                .contains("[REDACTED:SECRET_TOKEN]")
        );
        assert_eq!(steps[2]["step"]["actions"][0]["name"], "exec_command");
        assert_eq!(
            steps[2]["step"]["actions"][0]["canonical"]["type"],
            "shell_command"
        );

        assert_eq!(steps[3]["step"]["source"], "agent");
        assert_eq!(
            steps[3]["step"]["content"][0]["text"],
            "Reachable at [REDACTED:IP_ADDRESS]"
        );

        assert_eq!(steps[4]["step"]["source"], "user");
        assert_eq!(
            steps[4]["step"]["content"][0]["text"],
            "Call [REDACTED:PHONE]"
        );
    }

    #[test]
    fn antigravity_pi_hermes_claude_and_opencode_atif_tool_calls_map_cleanly() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("mkdir");
        let allow = AllowRoots::try_new(std::slice::from_ref(&root)).expect("allow");
        let synthetic_token = format!("{}_{}", "ghp", "abcdefghijklmnopqrstuvwxyz123456");

        // 1. Antigravity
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
        let (_, _, ag_steps) = parse_atif_lines(&ag_atif);
        assert_eq!(ag_steps[1]["step"]["actions"][0]["name"], "run_command");
        assert_eq!(
            ag_steps[1]["step"]["actions"][0]["canonical"]["type"],
            "shell_command"
        );
        assert_eq!(ag_steps[1]["step"]["actions"][1]["name"], "read_file");
        assert!(
            ag_steps[1]["step"]["content"][0]["text"]
                .as_str()
                .expect("ag fallback tool_calls content")
                .contains("[REDACTED:SECRET_TOKEN]")
        );

        // 2. Pi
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
        let (_, _, pi_steps) = parse_atif_lines(&pi_atif);
        assert_eq!(pi_steps[1]["step"]["source"], "agent");
        assert_eq!(pi_steps[1]["step"]["actions"][0]["name"], "bash");
        assert_eq!(
            pi_steps[1]["step"]["actions"][0]["canonical"]["type"],
            "shell_command"
        );
        assert_eq!(
            pi_steps[2]["step"]["content"][0]["text"],
            "ok [REDACTED:IP_ADDRESS]"
        );

        // 3. Hermes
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
        let (_, _, hermes_steps) = parse_atif_lines(&hermes_atif);
        assert_eq!(hermes_steps[1]["step"]["actions"][0]["name"], "terminal");
        assert_eq!(
            hermes_steps[1]["step"]["actions"][0]["canonical"]["type"],
            "shell_command"
        );

        // 4. Claude Code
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
        let (_, _, cc_steps) = parse_atif_lines(&cc_atif);
        assert_eq!(cc_steps[0]["step"]["actions"][0]["name"], "Edit");
        assert_eq!(
            cc_steps[1]["step"]["content"][0]["text"],
            "Updated for [REDACTED:EMAIL]"
        );

        // 5. OpenCode (v2 & v1)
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
        let (_, _, oc_steps) = parse_atif_lines(&oc_atif);
        assert_eq!(oc_steps[1]["step"]["actions"][0]["name"], "execute");
        assert_eq!(
            oc_steps[1]["step"]["actions"][0]["canonical"]["type"],
            "shell_command"
        );
        assert_eq!(oc_steps[2]["step"]["actions"][0]["name"], "grep");
    }
}
