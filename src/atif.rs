//! Lossy ATIF v2.0.0 `.atif.jsonl` derivative exporter with first-class
//! `modified_fields` (`RedactionInfo[]`) metadata.
//!
//! Native preservation in `envelope-v1` remains primary; this exporter produces
//! a disclosed lossy portable derivative validated against `atif[pydantic]==2.0.0`:
//! - Line 1: `MetaRecord` (`type = "meta"`, `meta.schema_version = "ATIF-v2.0"`,
//!   `meta.document_type = "trajectories"`, `meta.manifest.trajectories`, `meta.extensions`)
//! - Line 2: `TrajectoryRecord` (`type = "trajectory"`, `trajectory_id`, `trajectory = { ... }`)
//! - Lines 3..N+2: `StepRecord` (`type = "step"`, `trajectory_id`, `step = { ... }`)

use crate::error::CollectorError;
use crate::outcome::{StopReason, codex_output_errored, stop_reason, tool_block_errored};
use crate::redactor::{FieldModification, RedactedTrace};
use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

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
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<AtifModelMetadata>,
}

/// Official ATIF v2.0 `ModelMetadata` (mapped to `agent.model_name` / `step.model_name` on v1 downgrade).
#[derive(Debug, Clone, Serialize)]
struct AtifModelMetadata {
    name: String,
}

#[derive(Debug, Serialize)]
struct AtifFinalMetrics {
    total_steps: usize,
}

#[derive(Debug, Clone, Copy)]
struct CallId(usize);

impl Serialize for CallId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&format_args!("call-{}", self.0))
    }
}

#[derive(Debug, Serialize)]
struct AtifStepRecord<'a> {
    #[serde(rename = "type")]
    record_type: &'static str,
    trajectory_id: &'a str,
    step: AtifStepRef<'a>,
}

#[derive(Debug, Serialize)]
struct AtifStepRef<'a> {
    step_id: usize,
    source: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a AtifModelMetadata>,
    content: &'a [AtifContentPart<'a>],
    #[serde(skip_serializing_if = "<[AtifAction<'a>]>::is_empty")]
    actions: &'a [AtifAction<'a>],
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<&'static str>,
}

struct AtifStepDraft {
    source: &'static str,
    model: Option<AtifModelMetadata>,
    content_range: Range<usize>,
    actions_range: Range<usize>,
    stop_reason: Option<&'static str>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AtifContentPart<'a> {
    Text {
        text: Cow<'a, str>,
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        modified_fields: BTreeMap<&'static str, AtifFieldMod>,
    },
    Action {
        action_id: CallId,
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
struct AtifAction<'a> {
    action_id: CallId,
    #[serde(rename = "type")]
    action_type: &'static str,
    name: Cow<'a, str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    errored: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    arguments: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    canonical: Option<Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    output: Vec<AtifOutputPart>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AtifOutputPart {
    Text {
        text: String,
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        modified_fields: BTreeMap<&'static str, AtifFieldMod>,
    },
}

pub(crate) struct ExtractedAction<'a> {
    source_call_id: Option<String>,
    tool_name: Cow<'a, str>,
    arguments: Option<Value>,
    pub(crate) errored: Option<bool>,
}

pub(crate) struct ExtractedToolResult {
    source_call_id: Option<String>,
    text: String,
    /// `None` when the harness did not say.
    pub(crate) errored: Option<bool>,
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
    let mut steps: Vec<AtifStepDraft> = Vec::with_capacity(trace.records.len());
    let mut all_content_parts: Vec<AtifContentPart<'_>> = Vec::with_capacity(trace.records.len());
    let mut all_actions: Vec<AtifAction<'_>> = Vec::new();
    let mut call_index: HashMap<String, usize> = HashMap::new();
    let mut next_call_num = 1usize;
    let mut unlinked_tool_errors = 0usize;
    let mut unrecognized_stop_reasons = 0usize;
    let mut trajectory_model: Option<AtifModelMetadata> = None;

    for (rec, mods) in trace
        .records
        .iter()
        .zip(trace.per_record_modifications.iter())
    {
        let record_model = extract_record_model_name(rec).map(|name| AtifModelMetadata { name });
        if trajectory_model.is_none()
            && let Some(model) = record_model.as_ref()
        {
            trajectory_model = Some(model.clone());
        }

        // Attach any `tool_result` / `function_call_output` blocks to their matching prior action.
        // For mixed records (e.g. Claude `user` message containing BOTH `tool_result` AND `text`),
        // attach the `tool_result` outputs to their actions AND still emit a `user` step for the
        // remaining non-tool_result user text!
        let tool_results = extract_tool_results(rec);
        let pure_tool_result = !tool_results.is_empty() && is_pure_tool_result_record(rec);
        if !tool_results.is_empty() {
            let mut all_linked = true;
            for tr in &tool_results {
                if let Some(cid) = tr.source_call_id.as_deref()
                    && let Some(&act_idx) = call_index.get(cid)
                {
                    let mut out_mods = BTreeMap::new();
                    let redactions = aggregate_visible_text_redactions(mods, &tr.text);
                    if !redactions.is_empty() {
                        out_mods.insert("text", AtifFieldMod { redactions });
                    }
                    if let Some(action) = all_actions.get_mut(act_idx) {
                        action.output.push(AtifOutputPart::Text {
                            text: tr.text.clone(),
                            modified_fields: out_mods,
                        });
                        // One action can have several results; any failure marks it.
                        action.errored = action.errored.max(tr.errored);
                    }
                } else {
                    all_linked = false;
                    unlinked_tool_errors += usize::from(tr.errored == Some(true));
                }
            }
            if pure_tool_result && all_linked {
                continue;
            }
        }

        let raw_role = infer_role(rec);
        let source = if pure_tool_result {
            "agent"
        } else {
            map_role_to_atif_source(&raw_role)
        };
        let preview_text = if !tool_results.is_empty() && !pure_tool_result {
            extract_non_tool_result_text(rec)
        } else {
            extract_preview_text(rec)
        };
        let extracted_actions = extract_actions(rec);

        let content_start = all_content_parts.len();
        let actions_start = all_actions.len();

        if let Some(text) = preview_text {
            let mut text_mod_fields = BTreeMap::new();
            let redactions = aggregate_visible_text_redactions(mods, &text);
            if !redactions.is_empty() {
                text_mod_fields.insert("text", AtifFieldMod { redactions });
            }
            all_content_parts.push(AtifContentPart::Text {
                text: Cow::Owned(text),
                modified_fields: text_mod_fields,
            });
        } else if extracted_actions.is_empty() {
            all_content_parts.push(AtifContentPart::Text {
                text: Cow::Borrowed(""),
                modified_fields: BTreeMap::new(),
            });
        }

        // ATIF v2.0.0: actions belong on `agent` steps.
        let effective_source = if !extracted_actions.is_empty() {
            "agent"
        } else {
            source
        };

        for act in extracted_actions {
            let action_id = CallId(next_call_num);
            next_call_num += 1;
            let canonical = build_canonical_overlay(&act.tool_name, act.arguments.as_ref());
            if let Some(src_cid) = act.source_call_id {
                call_index.insert(src_cid, all_actions.len());
            }
            all_content_parts.push(AtifContentPart::Action { action_id });
            all_actions.push(AtifAction {
                action_id,
                action_type: "tool",
                name: act.tool_name,
                errored: act.errored,
                arguments: act.arguments,
                canonical,
                output: Default::default(),
            });
        }

        let actions_range = actions_start..all_actions.len();
        let content_range = content_start..all_content_parts.len();

        let stop_reason = if effective_source == "agent" {
            match stop_reason(rec) {
                StopReason::Known(reason) => Some(reason),
                StopReason::Unrecognized => {
                    unrecognized_stop_reasons += 1;
                    None
                }
                // A tool call implies the turn stopped for tools. Nothing implies success.
                StopReason::Absent => (!actions_range.is_empty()).then_some("tools"),
            }
        } else {
            None
        };

        let step_model = if effective_source == "agent" {
            record_model
        } else {
            None
        };

        steps.push(AtifStepDraft {
            source: effective_source,
            model: step_model,
            content_range,
            actions_range,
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
            "native_lossless": false,
            "losses": [
                "native_fields_unmapped",
                "original_timestamps_unavailable",
                "original_branch_structure_unmapped"
            ],
            "redaction_applied": !trace.omissions.is_empty(),
            "opaque_ciphertext_policy": trace.opaque_ciphertext_policy.as_str(),
            "omissions": &trace.omissions,
            "unlinked_tool_errors": unlinked_tool_errors,
            "unrecognized_stop_reasons": unrecognized_stop_reasons,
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
                        agent: AtifAgent {
                            name: harness_name,
                            model: trajectory_model.clone(),
                        },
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
            agent: AtifAgent {
                name: harness_name,
                model: trajectory_model,
            },
            step_count,
            first_step_id: 1,
            final_metrics: AtifFinalMetrics {
                total_steps: step_count,
            },
            tags: vec!["open-trace", "trace-collector", "redacted"],
        },
    };

    let mut out: Vec<u8> = Vec::with_capacity(steps.len().saturating_mul(256).saturating_add(512));
    serde_json::to_writer(&mut out, &meta_rec)?;
    out.push(b'\n');
    serde_json::to_writer(&mut out, &traj_rec)?;
    out.push(b'\n');
    for (idx, draft) in steps.iter().enumerate() {
        let step_rec = AtifStepRecord {
            record_type: "step",
            trajectory_id: &trajectory_id,
            step: AtifStepRef {
                step_id: idx + 1,
                source: draft.source,
                model: draft.model.as_ref(),
                content: all_content_parts
                    .get(draft.content_range.clone())
                    .unwrap_or(&[]),
                actions: all_actions.get(draft.actions_range.clone()).unwrap_or(&[]),
                stop_reason: draft.stop_reason,
            },
        };
        serde_json::to_writer(&mut out, &step_rec)?;
        out.push(b'\n');
    }
    Ok(String::from_utf8(out)
        .unwrap_or_else(|e| String::from_utf8_lossy(&e.into_bytes()).into_owned()))
}

const MAX_MODEL_NAME_LEN: usize = 128;

/// Native JSON Pointer locations where supported harnesses record a model identifier.
const MODEL_NAME_POINTERS: &[&str] = &[
    "/message/model",
    "/message/modelId",
    "/message/modelID",
    "/message/model_id",
    "/payload/model",
    "/payload/collaboration_mode/settings/model",
    "/payload/info/model",
    "/turn_context/model",
    "/data/modelID",
    "/data/modelId",
    "/data/model_id",
    "/data/model/modelID",
    "/data/model/modelId",
    "/data/model/id",
    "/data/model/name",
    "/data/model",
    "/session/model",
    "/session/model_name",
    "/session/modelID",
    "/session/modelId",
    "/session/model_id",
    "/metadata/model",
    "/metadata/model_name",
    "/metadata/modelId",
    "/metadata/model_id",
    "/model",
    "/model_name",
    "/modelId",
    "/modelID",
    "/model_id",
];

/// Extract and strictly validate a model identifier from an untrusted trace record.
/// Returns `None` (fail-closed) when absent or when the value fails privacy/format checks.
fn extract_record_model_name(rec: &Value) -> Option<String> {
    for ptr in MODEL_NAME_POINTERS {
        if let Some(raw) = rec.pointer(ptr).and_then(Value::as_str)
            && let Some(valid) = sanitize_model_name(raw)
        {
            return Some(valid);
        }
    }
    None
}

/// Validate an untrusted candidate model name fail-closed before emitting into ATIF.
///
/// Accepts only short (`<= 128` bytes), single-token ASCII model identifiers
/// (`[A-Za-z0-9._:/-]`, at most 2 `/` separators, no leading/trailing path delimiters,
/// no control characters, no URL/traversal/drive-path/email/redaction-marker shapes)
/// that also pass [`crate::redactor::is_safe_metadata_identifier`] (zero deterministic
/// secret/PII rule matches).
fn sanitize_model_name(raw: &str) -> Option<String> {
    if raw.chars().any(char::is_control) {
        return None;
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_MODEL_NAME_LEN {
        return None;
    }
    let bytes = trimmed.as_bytes();
    let first = *bytes.first()?;
    let last = *bytes.last()?;
    if !first.is_ascii_alphanumeric()
        || matches!(last, b'/' | b'.' | b':')
        || !bytes.iter().any(u8::is_ascii_alphabetic)
    {
        return None;
    }
    if trimmed.contains("://")
        || trimmed.contains("..")
        || trimmed.contains("//")
        || (bytes.len() >= 5 && bytes[..5].eq_ignore_ascii_case(b"file:"))
        || (bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && bytes[2] == b'/')
    {
        return None;
    }
    if bytes.iter().filter(|&&b| b == b'/').count() > 2 {
        return None;
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':' | b'/'))
    {
        return None;
    }
    if !crate::redactor::is_safe_metadata_identifier(trimmed) {
        return None;
    }
    Some(trimmed.to_owned())
}

/// Aggregate redaction metadata ONLY when the visible rendered text actually
/// contains a `[REDACTED:` or `[OMITTED:` marker and the modification pointer
/// belongs to a content/payload field (never for metadata-only edits).
fn canonical_tc_code(code: &str) -> std::borrow::Cow<'static, str> {
    use std::borrow::Cow;
    match code {
        "PERSON" => Cow::Borrowed("tc:person"),
        "ADDRESS" => Cow::Borrowed("tc:address"),
        "GOV_ID" => Cow::Borrowed("tc:gov_id"),
        "EMAIL" => Cow::Borrowed("tc:email"),
        "FINANCIAL" => Cow::Borrowed("tc:financial"),
        "PHONE" => Cow::Borrowed("tc:phone"),
        "SENSITIVE" => Cow::Borrowed("tc:sensitive"),
        "DATE_OF_BIRTH" => Cow::Borrowed("tc:date_of_birth"),
        "IP_ADDRESS" => Cow::Borrowed("tc:ip_address"),
        "SECRET_TOKEN" => Cow::Borrowed("tc:secret_token"),
        "SECRET_PASSWORD" => Cow::Borrowed("tc:secret_password"),
        "SECRET_CONNECTION" => Cow::Borrowed("tc:secret_connection"),
        "SECRET_PRIVATE_KEY" => Cow::Borrowed("tc:secret_private_key"),
        "IGNORED_FILE" => Cow::Borrowed("tc:ignored_file"),
        "OPAQUE_CIPHERTEXT" => Cow::Borrowed("tc:opaque_ciphertext"),
        "MEDIA_DATA_URI" => Cow::Borrowed("tc:media_data_uri"),
        "WORKSPACE_PATH" => Cow::Borrowed("tc:workspace_path"),
        "PRIVACY_CONTEXT" => Cow::Borrowed("tc:privacy_context"),
        other => Cow::Owned(format!("tc:{}", other.to_ascii_lowercase())),
    }
}

fn aggregate_visible_text_redactions(
    mods: &BTreeMap<String, FieldModification>,
    visible_text: &str,
) -> Vec<AtifRedactionInfo> {
    if visible_text.is_empty()
        || (!visible_text.contains("[REDACTED:") && !visible_text.contains("[OMITTED:"))
    {
        return Vec::new();
    }
    let mut counts: BTreeMap<(&'static str, &'static str, std::borrow::Cow<'static, str>), usize> =
        BTreeMap::new();
    for (ptr, m) in mods {
        if m.count == 0 || !is_visible_content_pointer(ptr) {
            continue;
        }
        let code = canonical_tc_code(&m.code);
        *counts.entry((m.strategy, m.reason, code)).or_insert(0) += m.count;
    }
    counts
        .into_iter()
        .map(|((strategy, reason, code), count)| AtifRedactionInfo {
            strategy,
            reason,
            code: code.into_owned(),
            count,
        })
        .collect()
}

fn is_visible_content_pointer(ptr: &str) -> bool {
    [
        "/content",
        "/text",
        "/message/content",
        "/payload/text",
        "/payload/message",
        "/payload/content",
        "/payload/output",
        "/payload/arguments",
        "/payload/input",
        "/payload/encrypted_content",
        "/payload/summary",
        "/data/text",
        "/data/content",
        "/parts",
        "/tool_calls",
        "/message/tool_calls",
        "/payload/tool_calls",
        "/data/tool_calls",
        "/tool_result",
    ]
    .iter()
    .any(|prefix| {
        ptr.strip_prefix(*prefix)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    })
}

fn extract_non_tool_result_text(rec: &Value) -> Option<String> {
    let mut parts = Vec::new();
    for ptr in ["/message/content", "/content"] {
        if let Some(arr) = rec.pointer(ptr).and_then(Value::as_array) {
            parts.clear();
            for item in arr {
                if item.get("type").and_then(Value::as_str) == Some("tool_result") {
                    continue;
                }
                extract_block_text(item, &mut parts);
            }
            if !parts.is_empty() {
                return Some(parts.join("\n"));
            }
        }
    }
    None
}

pub(crate) fn is_pure_tool_result_record(rec: &Value) -> bool {
    if let Some(pt) = rec.pointer("/payload/type").and_then(Value::as_str)
        && matches!(pt, "function_call_output" | "custom_tool_call_output")
    {
        return true;
    }
    if rec.pointer("/message/role").and_then(Value::as_str) == Some("toolResult") {
        return true;
    }
    for ptr in ["/message/content", "/content"] {
        if let Some(arr) = rec.pointer(ptr).and_then(Value::as_array)
            && !arr.is_empty()
            && arr
                .iter()
                .all(|item| item.get("type").and_then(Value::as_str) == Some("tool_result"))
        {
            return true;
        }
    }
    false
}

pub(crate) fn extract_tool_results(rec: &Value) -> Vec<ExtractedToolResult> {
    let mut out = Vec::new();
    // 1. Codex function_call_output / custom_tool_call_output
    if let Some(pt) = rec.pointer("/payload/type").and_then(Value::as_str)
        && matches!(pt, "function_call_output" | "custom_tool_call_output")
    {
        let cid = rec
            .pointer("/payload/call_id")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let mut parts = Vec::new();
        if let Some(v) = rec.pointer("/payload/output") {
            extract_block_text(v, &mut parts);
        }
        out.push(ExtractedToolResult {
            source_call_id: cid,
            text: parts.join("\n"),
            errored: rec.get("payload").and_then(codex_output_errored),
        });
        return out;
    }
    // 2. Pi toolResult message
    if rec.pointer("/message/role").and_then(Value::as_str) == Some("toolResult") {
        let cid = rec
            .pointer("/message/toolCallId")
            .or_else(|| rec.pointer("/message/tool_call_id"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let mut parts = Vec::new();
        if let Some(v) = rec.pointer("/message/content") {
            match v {
                Value::Array(items) => {
                    for item in items {
                        extract_block_text(item, &mut parts);
                    }
                }
                other => extract_block_text(other, &mut parts),
            }
        }
        out.push(ExtractedToolResult {
            source_call_id: cid,
            text: parts.join("\n"),
            errored: rec.pointer("/message/isError").and_then(Value::as_bool),
        });
        return out;
    }
    // 3. Claude Code `tool_result` blocks inside `/message/content` or `/content`
    let mut parts = Vec::new();
    for ptr in ["/message/content", "/content"] {
        if let Some(arr) = rec.pointer(ptr).and_then(Value::as_array) {
            for item in arr {
                if item.get("type").and_then(Value::as_str) == Some("tool_result") {
                    let cid = item
                        .get("tool_use_id")
                        .or_else(|| item.get("call_id"))
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    parts.clear();
                    if let Some(c) = item.get("content") {
                        match c {
                            Value::Array(sub) => {
                                for s in sub {
                                    extract_block_text(s, &mut parts);
                                }
                            }
                            other => extract_block_text(other, &mut parts),
                        }
                    }
                    out.push(ExtractedToolResult {
                        source_call_id: cid,
                        text: parts.join("\n"),
                        errored: item.get("is_error").and_then(Value::as_bool),
                    });
                }
            }
        }
    }
    out
}

fn map_role_to_atif_source(role: &str) -> &'static str {
    match role {
        "user" => "user",
        "system" => "system",
        _ => "agent",
    }
}

pub(crate) fn infer_role(rec: &Value) -> String {
    if is_injected_context(rec) {
        return "system".to_owned();
    }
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
            | "world_state"
            | "token_usage_record"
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

/// Text the harness put in the conversation under the `user` role. Nobody typed it.
fn is_injected_context(rec: &Value) -> bool {
    if rec.get("type").and_then(Value::as_str) == Some("api-request-blob")
        || rec.get("isCompactSummary").and_then(Value::as_bool) == Some(true)
    {
        return true;
    }
    // Codex sends project instructions and the environment as their own `user` message.
    rec.pointer("/payload/content")
        .and_then(Value::as_array)
        .is_some_and(|blocks| {
            !blocks.is_empty()
                && blocks.iter().all(|b| {
                    b.get("text").and_then(Value::as_str).is_some_and(|t| {
                        t.starts_with("# AGENTS.md instructions")
                            || t.starts_with("<environment_context>")
                    })
                })
        })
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
    let mut parts = Vec::new();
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
            parts.clear();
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
            parts.clear();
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
        Value::Array(items) => {
            for item in items {
                extract_block_text(item, out);
            }
        }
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

pub(crate) fn extract_actions(rec: &Value) -> Vec<ExtractedAction<'_>> {
    let mut actions = Vec::new();
    for (name_ptr, arg_ptr, id_ptr) in [
        ("/payload/name", "/payload/arguments", "/payload/call_id"),
        ("/tool_use/name", "/tool_use/input", "/tool_use/id"),
        ("/name", "/arguments", "/call_id"),
    ] {
        if let Some(name) = rec.pointer(name_ptr).and_then(Value::as_str)
            && !name.is_empty()
        {
            let args = rec
                .pointer(arg_ptr)
                .or_else(|| rec.pointer("/payload/input"))
                .and_then(normalize_arguments_object);
            let source_call_id = rec
                .pointer(id_ptr)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            actions.push(ExtractedAction {
                source_call_id,
                tool_name: Cow::Borrowed(name),
                arguments: args,
                errored: None,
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
                    let source_call_id = extract_tool_call_id(item);
                    actions.push(ExtractedAction {
                        source_call_id,
                        tool_name: Cow::Borrowed(name),
                        arguments: args,
                        errored: tool_block_errored(item),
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

fn extract_tool_calls_actions<'a>(val: &'a Value, actions: &mut Vec<ExtractedAction<'a>>) {
    match val {
        Value::Array(items) => {
            for item in items {
                if let Some(name) = extract_tool_call_name(item) {
                    actions.push(ExtractedAction {
                        source_call_id: extract_tool_call_id(item),
                        tool_name: Cow::Borrowed(name),
                        arguments: extract_tool_call_args(item),
                        errored: None,
                    });
                }
            }
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.starts_with('[')
                && let Ok(Value::Array(items)) = serde_json::from_str::<Value>(trimmed)
            {
                for mut item in items {
                    let source_call_id = extract_tool_call_id(&item);
                    let arguments = extract_tool_call_args(&item);
                    if let Some(name) = take_tool_call_name(&mut item) {
                        actions.push(ExtractedAction {
                            source_call_id,
                            tool_name: Cow::Owned(name),
                            arguments,
                            errored: None,
                        });
                    }
                }
            }
        }
        _ => {}
    }
}

fn take_tool_call_name(item: &mut Value) -> Option<String> {
    let Value::Object(map) = item else {
        return None;
    };
    if let Some(Value::Object(func)) = map.get_mut("function")
        && let Some(Value::String(s)) = func.get_mut("name")
        && !s.is_empty()
    {
        return Some(std::mem::take(s));
    }
    for key in ["name", "tool_name", "tool"] {
        if let Some(Value::String(s)) = map.get_mut(key)
            && !s.is_empty()
        {
            return Some(std::mem::take(s));
        }
    }
    None
}

fn extract_tool_call_id(item: &Value) -> Option<String> {
    item.get("id")
        .or_else(|| item.get("call_id"))
        .or_else(|| item.get("callID"))
        .or_else(|| item.get("tool_call_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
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

    fn export_steps(recs: &[Value]) -> (String, Vec<Value>) {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("mkdir");
        let path = root.join("session.jsonl");
        let lines: Vec<String> = recs
            .iter()
            .map(|r| {
                let mut r = r.clone();
                r["cwd"] = root.display().to_string().into();
                r.to_string()
            })
            .collect();
        fs::write(&path, lines.join("\n")).expect("write");
        let trace = redact_jsonl(
            &lines.join("\n"),
            &path,
            &AllowRoots::try_new(std::slice::from_ref(&root)).expect("roots"),
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact");
        let (meta, traj, steps) =
            parse_atif_lines(&render_atif_v2_jsonl(&trace, "env-test").expect("render"));
        (format!("{meta}{traj}"), steps)
    }

    #[test]
    fn atif_export_keeps_tool_errors_and_never_invents_a_status() {
        let mut recs = vec![
            serde_json::json!({"type": "user", "message": {"role": "user", "content": "Run them"}}),
        ];
        for (id, flag) in [("a", Some(true)), ("b", Some(false)), ("c", None)] {
            recs.push(serde_json::json!({"type": "assistant", "message": {"role": "assistant",
                "content": [{"type": "tool_use", "id": id, "name": "Bash", "input": {"command": "x"}}]}}));
            let mut block =
                serde_json::json!({"type": "tool_result", "tool_use_id": id, "content": "out"});
            if let Some(f) = flag {
                block["is_error"] = f.into();
            }
            recs.push(
                serde_json::json!({"type": "user", "message": {"role": "user", "content": [block]}}),
            );
        }
        recs.push(serde_json::json!({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "orphan", "content": "out", "is_error": true}]}}));
        let (head, steps) = export_steps(&recs);
        let actions: Vec<&Value> = steps
            .iter()
            .filter_map(|s| s["step"]["actions"].as_array())
            .flatten()
            .collect();
        assert_eq!(actions.len(), 3);
        assert_eq!(actions[0]["errored"], true);
        assert_eq!(actions[1]["errored"], false);
        assert!(actions[2].get("errored").is_none());
        assert!(head.contains("\"unlinked_tool_errors\":1"), "{head}");
    }

    #[test]
    fn atif_export_does_not_credit_injected_context_to_the_user() {
        let codex = |texts: &[&str]| {
            let blocks: Vec<Value> = texts
                .iter()
                .map(|t| serde_json::json!({"type": "input_text", "text": t}))
                .collect();
            serde_json::json!({"type": "response_item",
                "payload": {"type": "message", "role": "user", "content": blocks}})
        };
        let (_, steps) = export_steps(&[
            codex(&[
                "# AGENTS.md instructions for repo",
                "<environment_context>x",
            ]),
            codex(&["Fix it"]),
            codex(&["<environment_context>x", "typed text"]),
            serde_json::json!({"type": "world_state", "payload": {}}),
            serde_json::json!({"type": "api-request-blob",
                "message": {"role": "user", "content": [{"type": "text", "text": "reminder"}]}}),
            serde_json::json!({"type": "user", "isCompactSummary": true,
                "message": {"role": "user", "content": "Summary so far"}}),
        ]);
        let sources: Vec<&str> = steps
            .iter()
            .filter_map(|s| s["step"]["source"].as_str())
            .collect();
        assert_eq!(
            sources,
            ["system", "user", "user", "system", "system", "system"]
        );
    }

    #[test]
    fn atif_export_keeps_native_stop_reasons_and_never_invents_completion() {
        for (native, want, unrecognized) in [
            (serde_json::json!("end_turn"), Some("completed"), 0),
            (serde_json::json!("max_tokens"), Some("max_tokens"), 0),
            (serde_json::json!("refusal"), Some("refused"), 0),
            (Value::Null, None, 0),
            (serde_json::json!("mystery-value"), None, 1),
        ] {
            let (head, steps) = export_steps(&[
                serde_json::json!({"type": "user", "message": {"role": "user", "content": "Go"}}),
                serde_json::json!({"type": "assistant", "message": {"role": "assistant",
                    "stop_reason": native, "content": [{"type": "text", "text": "Here is"}]}}),
            ]);
            let last = &steps.last().expect("step")["step"];
            assert_eq!(last["source"], "agent");
            assert_eq!(
                last.get("stop_reason").and_then(Value::as_str),
                want,
                "{native}"
            );
            assert!(head.contains(&format!("\"unrecognized_stop_reasons\":{unrecognized}")));
            assert!(!head.contains("mystery-value"));
        }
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
        // Claude Code `tool_result` links directly to the prior `tool_use` action's `output`
        // instead of emitting a separate bogus `user` step!
        assert_eq!(cc_steps.len(), 1);
        assert_eq!(cc_steps[0]["step"]["actions"][0]["name"], "Edit");
        assert_eq!(
            cc_steps[0]["step"]["actions"][0]["output"][0]["text"],
            "Updated for [REDACTED:EMAIL]"
        );
        assert!(
            !cc_steps[0]["step"]["actions"][0]["output"][0]["modified_fields"]["text"]["redactions"]
                .as_array()
                .expect("tool output redactions")
                .is_empty()
        );

        // 4b. Claude Code mixed `tool_result` + user `text` in same record:
        // attaches `tool_result` to prior action AND preserves user text in a `user` step!
        let cc_mixed_raw = format!(
            "{}\n{}\n",
            serde_json::json!({
                "type": "assistant",
                "sessionId": "cc-2",
                "cwd": root.display().to_string(),
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "tu_mix", "name": "Read", "input": {"file_path": "a.rs"}}
                    ]
                }
            }),
            serde_json::json!({
                "type": "user",
                "sessionId": "cc-2",
                "cwd": root.display().to_string(),
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu_mix", "content": "file contents"},
                        {"type": "text", "text": "Now refactor it please"}
                    ]
                }
            })
        );
        let cc_mixed_redacted = redact_jsonl(
            &cc_mixed_raw,
            &cc_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact claude mixed");
        let cc_mixed_atif = render_atif_v2_jsonl(&cc_mixed_redacted, "env-cc-mix").expect("atif");
        let (_, _, cc_mixed_steps) = parse_atif_lines(&cc_mixed_atif);
        assert_eq!(cc_mixed_steps.len(), 2);
        assert_eq!(
            cc_mixed_steps[0]["step"]["actions"][0]["output"][0]["text"],
            "file contents"
        );
        assert_eq!(cc_mixed_steps[1]["step"]["source"], "user");
        assert_eq!(
            cc_mixed_steps[1]["step"]["content"][0]["text"],
            "Now refactor it please"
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

    #[test]
    fn codex_block_list_tool_outputs_preserve_order_redactions_and_handle_edge_cases() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("codex-blocks");
        std::fs::create_dir_all(&root).expect("mkdir");
        let trace_path = root.join("rollout-blocks.jsonl");
        let allow = AllowRoots::try_new(std::slice::from_ref(&root)).expect("allow");

        let tiny_png_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        let raw = format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
            serde_json::json!({
                "type": "session_meta",
                "payload": {"cwd": root.display().to_string()}
            }),
            // 1. Linked function_call + ordered multi-block function_call_output
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "name": "exec_command",
                    "arguments": "{\"cmd\":\"echo alpha beta\"}",
                    "call_id": "call-blk-1"
                }
            }),
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "call-blk-1",
                    "output": [
                        {"type": "input_text", "text": "alpha"},
                        {"type": "input_text", "text": "beta"}
                    ]
                }
            }),
            // 2. Linked custom_tool_call + multi-block custom_tool_call_output with PII & secret redactions
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call",
                    "name": "apply_patch",
                    "input": "*** Begin Patch\n*** End Patch",
                    "call_id": "call-blk-2"
                }
            }),
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call_output",
                    "call_id": "call-blk-2",
                    "output": [
                        {"type": "input_text", "text": "contact alice@example.org"},
                        {"type": "input_text", "text": "token ghp_abcdefghijklmnopqrstuvwxyz123456"}
                    ]
                }
            }),
            // 3. Mixed empty + unsupported + valid text + omitted media block
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "name": "view_image",
                    "arguments": "{\"path\":\"chart.png\"}",
                    "call_id": "call-blk-3"
                }
            }),
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "call-blk-3",
                    "output": [
                        {"type": "input_text", "text": ""},
                        {"type": "unsupported_blob", "opaque": 123},
                        serde_json::Value::Null,
                        {"type": "input_text", "text": "gamma"},
                        {"type": "input_image", "image_url": tiny_png_uri}
                    ]
                }
            }),
            // 4. Empty output array
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "name": "noop_empty",
                    "arguments": "{}",
                    "call_id": "call-blk-4"
                }
            }),
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "call-blk-4",
                    "output": []
                }
            }),
            // 5. Unsupported-only output array
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "name": "noop_unsupported",
                    "arguments": "{}",
                    "call_id": "call-blk-5"
                }
            }),
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "call-blk-5",
                    "output": [{"type": "audio_blob", "bytes": 42}]
                }
            })
        );

        let redacted = redact_jsonl(
            &raw,
            &trace_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact codex block-list trace");
        let atif = render_atif_v2_jsonl(&redacted, "env-codex-blocks").expect("render atif");
        let (_, _, steps) = parse_atif_lines(&atif);

        // 1 session_meta + 5 tool-call steps (all 5 pure tool outputs linked onto their actions).
        assert_eq!(steps.len(), 6, "expected 6 steps, got {steps:#?}");

        // 1. Ordered multi-block function_call_output preserved cleanly.
        let out1 = &steps[1]["step"]["actions"][0]["output"][0];
        assert_eq!(out1["type"], "text");
        assert_eq!(out1["text"], "alpha\nbeta");
        assert!(out1.get("modified_fields").is_none());

        // 2. Ordered multi-block custom_tool_call_output preserves redacted markers + modified_fields.
        let out2 = &steps[2]["step"]["actions"][0]["output"][0];
        let text2 = out2["text"].as_str().expect("out2 text");
        assert_eq!(
            text2,
            "contact [REDACTED:EMAIL]\ntoken [REDACTED:SECRET_TOKEN]"
        );
        let redactions2 = out2["modified_fields"]["text"]["redactions"]
            .as_array()
            .expect("out2 modified_fields.text.redactions");
        assert!(
            redactions2.iter().any(|r| r["code"] == "tc:email"),
            "expected tc:email in {redactions2:?}"
        );
        assert!(
            redactions2.iter().any(|r| r["code"] == "tc:secret_token"),
            "expected tc:secret_token in {redactions2:?}"
        );

        // 3. Empty/unsupported blocks skipped cleanly without dropping valid text or omitted media.
        let out3 = &steps[3]["step"]["actions"][0]["output"][0];
        assert_eq!(out3["text"], "gamma\n[OMITTED:media_data_uri]");
        let redactions3 = out3["modified_fields"]["text"]["redactions"]
            .as_array()
            .expect("out3 modified_fields.text.redactions");
        assert!(
            redactions3.iter().any(|r| r["code"] == "tc:media_data_uri"),
            "expected tc:media_data_uri in {redactions3:?}"
        );

        // 4 & 5. Empty and unsupported-only arrays remain deterministic and schema-valid.
        assert_eq!(steps[4]["step"]["actions"][0]["output"][0]["text"], "");
        assert!(
            steps[4]["step"]["actions"][0]["output"][0]
                .get("modified_fields")
                .is_none()
        );
        assert_eq!(steps[5]["step"]["actions"][0]["output"][0]["text"], "");
        assert!(
            steps[5]["step"]["actions"][0]["output"][0]
                .get("modified_fields")
                .is_none()
        );
    }

    fn export_atif_parsed(recs: &[Value]) -> (Value, Value, Vec<Value>, String) {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("mkdir");
        let path = root.join("session.jsonl");
        let lines: Vec<String> = recs
            .iter()
            .map(|r| {
                let mut r = r.clone();
                if r.get("cwd").is_none() && r.pointer("/payload/cwd").is_none() {
                    r["cwd"] = root.display().to_string().into();
                }
                r.to_string()
            })
            .collect();
        let raw = lines.join("\n") + "\n";
        fs::write(&path, &raw).expect("write");
        let trace = redact_jsonl(
            &raw,
            &path,
            &AllowRoots::try_new(std::slice::from_ref(&root)).expect("roots"),
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact");
        let rendered = render_atif_v2_jsonl(&trace, "env-model-test").expect("render");
        let (meta, traj, steps) = parse_atif_lines(&rendered);
        (meta, traj, steps, rendered)
    }

    #[test]
    fn atif_export_populates_agent_and_step_model_across_all_harnesses() {
        // 1. Claude Code (`message.model`, skipping `<synthetic>` fallback)
        let (meta, traj, steps, _) = export_atif_parsed(&[
            serde_json::json!({
                "type": "user",
                "sessionId": "cc-model",
                "message": {"role": "user", "content": "Fix the bug"}
            }),
            serde_json::json!({
                "type": "assistant",
                "sessionId": "cc-model",
                "message": {
                    "role": "assistant",
                    "model": "<synthetic>",
                    "content": [{"type": "text", "text": "Synthetic notice"}]
                }
            }),
            serde_json::json!({
                "type": "assistant",
                "sessionId": "cc-model",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-20250514",
                    "content": [{"type": "text", "text": "Patching now"}]
                }
            }),
        ]);
        assert_eq!(
            meta["meta"]["manifest"]["trajectories"][0]["trajectory"]["agent"]["model"]["name"],
            "claude-sonnet-4-20250514"
        );
        assert_eq!(
            traj["trajectory"]["agent"]["model"]["name"],
            "claude-sonnet-4-20250514"
        );
        assert!(steps[0]["step"].get("model").is_none());
        assert!(steps[1]["step"].get("model").is_none());
        assert_eq!(
            steps[2]["step"]["model"]["name"],
            "claude-sonnet-4-20250514"
        );

        // 2. Codex (`turn_context` `payload.model`, plus nested collaboration_mode.settings.model)
        let (meta, traj, steps, _) = export_atif_parsed(&[
            serde_json::json!({
                "type": "turn_context",
                "payload": {"model": "gpt-5.4"}
            }),
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Done"}]
                }
            }),
        ]);
        assert_eq!(
            meta["meta"]["manifest"]["trajectories"][0]["trajectory"]["agent"]["model"]["name"],
            "gpt-5.4"
        );
        assert_eq!(traj["trajectory"]["agent"]["model"]["name"], "gpt-5.4");
        // System `turn_context` step must NOT emit `step.model` (only agent steps carry it).
        assert!(steps[0]["step"].get("model").is_none());

        let (_, traj_collab, _, _) = export_atif_parsed(&[serde_json::json!({
            "type": "turn_context",
            "payload": {
                "model": "",
                "collaboration_mode": {"settings": {"model": "o3-mini"}}
            }
        })]);
        assert_eq!(
            traj_collab["trajectory"]["agent"]["model"]["name"],
            "o3-mini"
        );

        let (_, traj_info, _, _) = export_atif_parsed(&[serde_json::json!({
            "type": "event_msg",
            "payload": {"type": "token_count", "info": {"model": "gpt-5.4-codex"}}
        })]);
        assert_eq!(
            traj_info["trajectory"]["agent"]["model"]["name"],
            "gpt-5.4-codex"
        );

        // 3. Pi (`model_change` `modelId` and `message.model`)
        let (_, traj_pi_change, steps_pi, _) = export_atif_parsed(&[
            serde_json::json!({"type": "session", "version": 3, "id": "pi-1"}),
            serde_json::json!({"type": "model_change", "provider": "anthropic", "modelId": "claude-sonnet-4-5"}),
            serde_json::json!({
                "type": "message",
                "id": "m1",
                "parentId": null,
                "message": {
                    "role": "assistant",
                    "model": "claude-opus-4-6",
                    "content": [{"type": "text", "text": "Checked"}]
                }
            }),
        ]);
        assert_eq!(
            traj_pi_change["trajectory"]["agent"]["model"]["name"],
            "claude-sonnet-4-5"
        );
        assert!(steps_pi[1]["step"].get("model").is_none());
        assert_eq!(steps_pi[2]["step"]["model"]["name"], "claude-opus-4-6");

        // 4. Hermes (`hermes_session` `session.model`)
        let (_, traj_hermes, _, _) = export_atif_parsed(&[
            serde_json::json!({
                "type": "hermes_session",
                "harness": "hermes",
                "session_id": "h-1",
                "session": {"id": "h-1", "model": "anthropic/claude-sonnet-4-20250514"}
            }),
            serde_json::json!({
                "type": "message",
                "harness": "hermes",
                "session_id": "h-1",
                "role": "assistant",
                "content": "Ready"
            }),
        ]);
        assert_eq!(
            traj_hermes["trajectory"]["agent"]["model"]["name"],
            "anthropic/claude-sonnet-4-20250514"
        );

        // 5. OpenCode (`data.modelID`, `data.model.modelID`, and `data.model`)
        let (_, traj_oc_v1, steps_oc_v1, _) = export_atif_parsed(&[
            serde_json::json!({
                "type": "opencode_session",
                "harness": "opencode",
                "session_id": "oc-1"
            }),
            serde_json::json!({
                "type": "message",
                "harness": "opencode",
                "session_id": "oc-1",
                "role": "assistant",
                "data": {"role": "assistant", "modelID": "claude-sonnet-4-20250514", "text": "Hi"}
            }),
        ]);
        assert_eq!(
            traj_oc_v1["trajectory"]["agent"]["model"]["name"],
            "claude-sonnet-4-20250514"
        );
        assert_eq!(
            steps_oc_v1[1]["step"]["model"]["name"],
            "claude-sonnet-4-20250514"
        );

        let (_, traj_oc_nested, _, _) = export_atif_parsed(&[serde_json::json!({
            "type": "message",
            "harness": "opencode",
            "session_id": "oc-2",
            "role": "user",
            "data": {"role": "user", "model": {"providerID": "openai", "modelID": "openai/gpt-5.4"}, "text": "Go"}
        })]);
        assert_eq!(
            traj_oc_nested["trajectory"]["agent"]["model"]["name"],
            "openai/gpt-5.4"
        );

        // 6. Antigravity (`metadata.model` and top-level `model`)
        let (_, traj_ag, steps_ag, _) = export_atif_parsed(&[serde_json::json!({
            "conversation_id": "conv-ag-m",
            "role": "assistant",
            "metadata": {"model": "gemini-2.5-pro"},
            "content": "Analyzed"
        })]);
        assert_eq!(
            traj_ag["trajectory"]["agent"]["model"]["name"],
            "gemini-2.5-pro"
        );
        assert_eq!(steps_ag[0]["step"]["model"]["name"], "gemini-2.5-pro");

        // 7. Absent model omits `agent.model` and `step.model` cleanly
        let (meta_none, traj_none, steps_none, _) = export_atif_parsed(&[serde_json::json!({
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "No model recorded"}]}
        })]);
        assert!(
            meta_none["meta"]["manifest"]["trajectories"][0]["trajectory"]["agent"]
                .get("model")
                .is_none()
        );
        assert!(traj_none["trajectory"]["agent"].get("model").is_none());
        assert!(steps_none[0]["step"].get("model").is_none());
    }

    #[test]
    fn atif_export_rejects_untrusted_model_names_fail_closed() {
        let synthetic_ant = format!("{}-{}", "sk-ant-api03", "abcdefghijklmnopqrstuvwxyz123456");
        let synthetic_ghp = format!("{}_{}", "ghp", "abcdefghijklmnopqrstuvwxyz123456");
        let synthetic_aws = format!("{}{}", "AKIAIOSFODNN7", "EXAMPLE1");
        let overlong = "a".repeat(129);
        let synthetic_posix_path = format!("/{}/alice/models/llama.gguf", "home");
        let synthetic_win_path = format!("C:/{}/alice/model", "Users");
        let synthetic_private_path = format!("/{}/alice/models/private.gguf", "home");

        let untrusted_candidates: Vec<&str> = vec![
            "",
            "   ",
            "<synthetic>",
            "[REDACTED:EMAIL]",
            "[REDACTED:SECRET_TOKEN]",
            "[OMITTED:opaque_ciphertext]",
            &synthetic_ant,
            &synthetic_ghp,
            &synthetic_aws,
            "alice@example.com",
            "https://evil.example/v1/model",
            "file:///etc/passwd",
            "file:/etc/passwd",
            &synthetic_posix_path,
            "./models/local",
            "../secret/model",
            &synthetic_win_path,
            "a/b/c/d/too-deep",
            "claude-sonnet\ninjected",
            "claude-sonnet\r",
            "claude-sonnet\0null",
            "claude sonnet with spaces",
            "198.51.100.42",
            "20260101",
            &overlong,
        ];

        for bad in &untrusted_candidates {
            assert_eq!(
                sanitize_model_name(bad),
                None,
                "untrusted model candidate MUST be rejected fail-closed: {bad:?}"
            );
        }

        // Verify valid provider/router/versioned model IDs pass.
        for good in [
            "claude-sonnet-4-20250514",
            "anthropic/claude-sonnet-4-20250514",
            "openrouter/anthropic/claude-sonnet-4",
            "us.anthropic.claude-sonnet-4-20250514-v1:0",
            "openai/gpt-oss-120b:free",
            "gpt-5.4",
            "gemini-2.5-pro",
            "  qwen2.5-coder:32b  ",
        ] {
            assert_eq!(
                sanitize_model_name(good).as_deref(),
                Some(good.trim()),
                "valid model ID should pass: {good:?}"
            );
        }

        // End-to-end check: even if raw untrusted values sit directly inside `RedactedTrace`
        // (defense-in-depth independent of upstream redaction), ATIF omits `agent.model` and
        // `step.model` and never leaks any untrusted candidate into the output.
        for bad in [
            synthetic_ant.as_str(),
            "alice@example.com",
            synthetic_private_path.as_str(),
            "https://internal.corp/model",
            "claude-sonnet\n{\"injected\":true}",
        ] {
            let synthetic_trace = RedactedTrace {
                harness: crate::discover::Harness::ClaudeCode,
                records: vec![serde_json::json!({
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "model": bad,
                        "content": [{"type": "text", "text": "Hello"}]
                    }
                })],
                per_record_modifications: vec![BTreeMap::new()],
                omissions: BTreeMap::new(),
                held_for_review: false,
                opaque_ciphertext_policy: OpaqueCiphertextPolicy::Omit,
                detector_name: "rules-only",
                verified_model_revision: None,
                scanned_string_leaves: 0,
            };
            let rendered =
                render_atif_v2_jsonl(&synthetic_trace, "env-untrusted").expect("render atif");
            let (meta, traj, steps) = parse_atif_lines(&rendered);
            assert!(
                meta["meta"]["manifest"]["trajectories"][0]["trajectory"]["agent"]
                    .get("model")
                    .is_none(),
                "manifest agent.model must be omitted for {bad:?}"
            );
            assert!(
                traj["trajectory"]["agent"].get("model").is_none(),
                "trajectory agent.model must be omitted for {bad:?}"
            );
            assert!(
                steps[0]["step"].get("model").is_none(),
                "step.model must be omitted for {bad:?}"
            );
            assert!(
                !rendered.contains(bad),
                "untrusted model value {bad:?} leaked into ATIF output: {rendered}"
            );
        }
    }
}
