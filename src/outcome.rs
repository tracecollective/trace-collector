//! Outcome facts read from native records: tool-result status, stop reasons, and
//! per-session counts used to filter and sort sessions.
//!
//! Every value is a count, a boolean, or a fixed ATIF v2.0 stop reason. Session text
//! and unrecognized native strings never leave this module. A fact the harness did
//! not record stays absent instead of being guessed.

use crate::atif::{extract_actions, extract_tool_results, infer_role, is_pure_tool_result_record};
use serde::Serialize;
use serde_json::Value;

/// How a record says the agent's turn ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The harness recorded nothing.
    Absent,
    /// The harness recorded a value outside the known vocabulary.
    Unrecognized,
    /// A value from the ATIF v2.0 `Step.stop_reason` vocabulary.
    Known(&'static str),
}

/// Read the native stop reason of a record and map it to ATIF v2.0.
#[must_use]
pub fn stop_reason(rec: &Value) -> StopReason {
    if rec.get("isApiErrorMessage").and_then(Value::as_bool) == Some(true) {
        return StopReason::Known("errored");
    }
    // Codex records turn boundaries as events, not on the message.
    if rec.get("type").and_then(Value::as_str) == Some("event_msg") {
        return match rec.pointer("/payload/type").and_then(Value::as_str) {
            Some("task_complete" | "task_completed" | "turn_complete" | "turn_completed") => {
                StopReason::Known("completed")
            }
            Some("turn_aborted") => StopReason::Known("cancelled"),
            Some("error") => StopReason::Known("errored"),
            _ => StopReason::Absent,
        };
    }
    let native = [
        "/message/stop_reason",
        "/message/stopReason",
        "/stop_reason",
        "/finish_reason",
        "/data/finish",
    ]
    .iter()
    .find_map(|p| rec.pointer(p).and_then(Value::as_str))
    .filter(|s| !s.trim().is_empty());
    let Some(native) = native else {
        return StopReason::Absent;
    };
    StopReason::Known(match native.trim().to_ascii_lowercase().as_str() {
        "end_turn" | "stop" | "stop_sequence" | "completed" => "completed",
        "tool_use" | "tooluse" | "tool_calls" | "tool-calls" | "tools" => "tools",
        "max_tokens" | "max_output_tokens" | "length" => "max_tokens",
        "model_context_window_exceeded" | "context_length_exceeded" => "context_limit",
        "refusal" | "refused" | "content_filter" | "content-filter" => "refused",
        "aborted" | "cancelled" | "canceled" | "interrupted" => "cancelled",
        "timeout" | "timed_out" => "timed_out",
        "error" | "errored" => "errored",
        _ => return StopReason::Unrecognized,
    })
}

/// What a Codex result says about its command. Ordered so the maximum is the combined status:
/// any failure wins, then anything unfinished, then success.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum CommandStatus {
    /// Nothing about the outcome was recorded.
    Absent,
    Succeeded,
    /// A command result has no outcome yet, so it could still fail.
    Unresolved,
    Failed,
}

impl CommandStatus {
    fn from_failed(failed: bool) -> Self {
        if failed {
            Self::Failed
        } else {
            Self::Succeeded
        }
    }

    /// Read the `success` flag and exit code of one result object.
    fn of_fields(result: &Value) -> Self {
        let flag = result
            .get("success")
            .and_then(Value::as_bool)
            .map(|ok| Self::from_failed(!ok));
        let code = result
            .pointer("/metadata/exit_code")
            .or_else(|| result.get("exit_code"))
            .and_then(Value::as_i64)
            .map(|c| Self::from_failed(c != 0));
        flag.max(code).unwrap_or(Self::Absent)
    }
}

/// Whether a Codex tool output reports failure, from its explicit `success` flag or exit code.
/// `None` when the outcome was not recorded or a command had not finished.
pub(crate) fn codex_output_errored(payload: &Value) -> Option<bool> {
    let inner = payload
        .get("output")
        .map_or(CommandStatus::Absent, codex_result_status);
    match CommandStatus::of_fields(payload).max(inner) {
        CommandStatus::Failed => Some(true),
        CommandStatus::Succeeded => Some(false),
        CommandStatus::Unresolved | CommandStatus::Absent => None,
    }
}

fn codex_result_status(output: &Value) -> CommandStatus {
    let text = match output {
        Value::String(s) => {
            if let Ok(env) = serde_json::from_str::<Value>(s)
                && env.get("output").is_some()
            {
                return CommandStatus::of_fields(&env);
            }
            s
        }
        Value::Object(_) => return CommandStatus::of_fields(output),
        Value::Array(parts) => return codex_script_status(parts),
        _ => return CommandStatus::Absent,
    };
    // Plain-text header. Stop at the first other line so command output cannot set the status.
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let lower = line.to_ascii_lowercase();
        for prefix in ["process exited with code ", "exit code: "] {
            if let Some(code) = lower.strip_prefix(prefix) {
                return code
                    .trim_end_matches('.')
                    .trim()
                    .parse::<i64>()
                    .map_or(CommandStatus::Absent, |c| {
                        CommandStatus::from_failed(c != 0)
                    });
            }
        }
        if !["chunk id:", "wall time:", "original token count:"]
            .iter()
            .any(|h| lower.starts_with(h))
        {
            break;
        }
    }
    CommandStatus::Absent
}

/// Codex script output: a status part, then one part per value the script printed.
///
/// "Script completed" only says the script ran. A command inside may still have failed,
/// so the result is known only when every printed command result carries its outcome.
fn codex_script_status(parts: &[Value]) -> CommandStatus {
    let mut texts = parts
        .iter()
        .filter_map(|p| p.get("text").and_then(Value::as_str));
    let header = texts.next().unwrap_or_default().trim_start();
    if header.starts_with("Script failed") {
        return CommandStatus::Failed;
    }
    if !header.starts_with("Script completed") {
        return CommandStatus::Absent;
    }
    let mut status = CommandStatus::Absent;
    for value in texts.filter_map(|t| serde_json::from_str::<Value>(t).ok()) {
        let results = match &value {
            Value::Array(items) => items.as_slice(),
            other => std::slice::from_ref(other),
        };
        for result in results.iter().filter(|r| r.get("output").is_some()) {
            status = status.max(match CommandStatus::of_fields(result) {
                CommandStatus::Absent => CommandStatus::Unresolved,
                known => known,
            });
        }
    }
    status
}

/// `OpenCode` tool blocks carry their own finished state.
pub(crate) fn tool_block_errored(block: &Value) -> Option<bool> {
    match block.pointer("/state/status").and_then(Value::as_str)? {
        "completed" => Some(false),
        "error" => Some(true),
        _ => None,
    }
}

/// Counted facts about one session. Contains no session text.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct SessionSignals {
    /// Who the session belongs to: `main`, `subagent`, or `automatic_review` (an approval
    /// check the harness ran on its own). Absent when the harness did not say.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin: Option<&'static str>,
    /// Messages from the person, without tool results or harness-injected records.
    pub user_turns: usize,
    pub tool_calls: usize,
    /// Tool results that say whether they succeeded. Zero means "unknown", not "no errors".
    pub tool_results_with_status: usize,
    pub tool_errors: usize,
    /// Status of the last tool result (`None` when the last tool result had no recorded outcome
    /// or there were no tool results).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_tool_errored: Option<bool>,
    /// Last recognized stop reason. Describes a turn, not whether the task succeeded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_stop_reason: Option<&'static str>,
}

/// Read who started the session from the records that say so.
fn session_origin(rec: &Value) -> Option<&'static str> {
    if let Some(side) = rec.get("isSidechain").and_then(Value::as_bool) {
        return Some(if side { "subagent" } else { "main" });
    }
    if rec.get("type").and_then(Value::as_str) != Some("session_meta") {
        return None;
    }
    let source = rec.pointer("/payload/source")?;
    match source.get("subagent") {
        Some(sub) if sub.get("other").and_then(Value::as_str) == Some("guardian") => {
            Some("automatic_review")
        }
        Some(_) => Some("subagent"),
        None => source.is_string().then_some("main"),
    }
}

/// Folds native records into [`SessionSignals`].
#[derive(Debug, Default)]
pub struct SignalCounter {
    signals: SessionSignals,
    codex_user_events: usize,
}

impl SignalCounter {
    /// Return the session origin already determined from records seen so far.
    #[must_use]
    pub(crate) fn current_origin(&self) -> Option<&'static str> {
        self.signals.origin
    }

    pub fn add(&mut self, rec: &Value) {
        // The first record that says wins: a forked session repeats its parent's records.
        self.signals.origin = self.signals.origin.or_else(|| session_origin(rec));
        let flag = |k: &str| rec.get(k).and_then(Value::as_bool) == Some(true);
        if flag("isMeta") || flag("isSidechain") {
            return;
        }
        let s = &mut self.signals;
        let tool_results = extract_tool_results(rec);
        let actions = extract_actions(rec);
        let mut statuses: Vec<bool> = tool_results.iter().filter_map(|r| r.errored).collect();
        statuses.extend(actions.iter().filter_map(|a| a.errored));
        s.tool_calls += actions.len();
        s.tool_results_with_status += statuses.len();
        s.tool_errors += statuses.iter().filter(|e| **e).count();
        if let Some(last_result) = tool_results.last() {
            s.last_tool_errored = last_result.errored;
        } else if let Some(last_action_status) =
            actions.iter().filter_map(|a| a.errored).next_back()
        {
            s.last_tool_errored = Some(last_action_status);
        }

        if rec.get("type").and_then(Value::as_str) == Some("event_msg")
            && rec.pointer("/payload/type").and_then(Value::as_str) == Some("user_message")
        {
            self.codex_user_events += 1;
        } else if infer_role(rec) == "user" && !is_pure_tool_result_record(rec) {
            s.user_turns += 1;
        }
        if let StopReason::Known(reason) = stop_reason(rec) {
            s.last_stop_reason = Some(reason);
        }
    }

    #[must_use]
    pub fn finish(mut self) -> SessionSignals {
        // Codex repeats each typed message as an event, and its `user` response items also
        // include injected context. Prefer the events when present.
        if self.codex_user_events > 0 {
            self.signals.user_turns = self.codex_user_events;
        }
        self.signals
    }
}

/// Count signals over JSONL text. Unparseable lines are skipped.
#[must_use]
pub fn signals_from_jsonl(text: &str) -> SessionSignals {
    let mut counter = SignalCounter::default();
    for rec in text
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
    {
        counter.add(&rec);
    }
    counter.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn count(recs: &[Value]) -> SessionSignals {
        let lines: Vec<String> = recs.iter().map(ToString::to_string).collect();
        signals_from_jsonl(&lines.join("\n"))
    }

    #[test]
    fn native_stop_reasons_map_to_atif_and_are_never_guessed() {
        for (native, want) in [
            (json!("end_turn"), StopReason::Known("completed")),
            (json!("tool_use"), StopReason::Known("tools")),
            (json!("max_tokens"), StopReason::Known("max_tokens")),
            (json!("refusal"), StopReason::Known("refused")),
            (json!("some new reason"), StopReason::Unrecognized),
            (Value::Null, StopReason::Absent),
        ] {
            let rec = json!({"type": "assistant", "message": {"stop_reason": native}});
            assert_eq!(stop_reason(&rec), want, "{native}");
        }
        for (native, want) in [
            ("toolUse", "tools"),
            ("aborted", "cancelled"),
            ("length", "max_tokens"),
        ] {
            let rec = json!({"type": "message", "message": {"stopReason": native}});
            assert_eq!(stop_reason(&rec), StopReason::Known(want));
        }
        let aborted = json!({"type": "event_msg", "payload": {"type": "turn_aborted"}});
        assert_eq!(stop_reason(&aborted), StopReason::Known("cancelled"));
        let api_error = json!({"type": "assistant", "isApiErrorMessage": true,
            "message": {"stop_reason": "stop_sequence"}});
        assert_eq!(stop_reason(&api_error), StopReason::Known("errored"));
    }

    #[test]
    fn codex_status_comes_from_the_header_and_not_from_command_output() {
        for (output, want) in [
            (
                json!(
                    "Chunk ID: a1\nWall time: 0.1 seconds\nProcess exited with code 1\nOutput:\nx"
                ),
                Some(true),
            ),
            (
                json!("Exit code: 0\nWall time: 1 seconds\nOutput:\nok"),
                Some(false),
            ),
            (json!("Output:\nProcess exited with code 1"), None),
            (
                json!("{\"output\":\"x\",\"metadata\":{\"exit_code\":2}}"),
                Some(true),
            ),
            (
                json!([{"type": "input_text", "text": "Exit code: 1"}]),
                None,
            ),
        ] {
            assert_eq!(
                codex_output_errored(&json!({ "output": output })),
                want,
                "{output}"
            );
        }
        for (payload, want) in [
            (json!({"success": false, "output": "x"}), true),
            (json!({"success": true, "output": "x"}), false),
            (
                json!({"success": true, "output": "Exit code: 1\nOutput:\nx"}),
                true,
            ),
            (
                json!({"output": {"success": true, "exit_code": 2, "output": "x"}}),
                true,
            ),
        ] {
            assert_eq!(codex_output_errored(&payload), Some(want), "{payload}");
        }
    }

    #[test]
    fn codex_script_completion_does_not_hide_or_invent_a_command_result() {
        let done = "Script completed\nWall time 1.0 seconds\nOutput:\n";
        let failed = "Script failed\nWall time 1.0 seconds\nOutput:\n";
        for (parts, want) in [
            (vec![failed, "TypeError"], Some(true)),
            (vec![done, "plain text"], None),
            (vec![done, r#"{"exit_code":0,"output":"ok"}"#], Some(false)),
            (
                vec![
                    done,
                    r#"[{"exit_code":1,"output":"x"},{"exit_code":0,"output":"y"}]"#,
                ],
                Some(true),
            ),
            (vec![done, "Script failed"], None),
            (
                vec![
                    done,
                    r#"[{"exit_code":0,"output":"x"},{"session_id":7,"output":"y"}]"#,
                ],
                None,
            ),
            (
                vec![
                    done,
                    r#"[{"exit_code":1,"output":"x"},{"session_id":7,"output":"y"}]"#,
                ],
                Some(true),
            ),
            (vec!["Script running with cell ID 1"], None),
        ] {
            let output: Vec<Value> = parts
                .iter()
                .map(|t| json!({"type": "input_text", "text": t}))
                .collect();
            assert_eq!(
                codex_output_errored(&json!({ "output": output })),
                want,
                "{parts:?}"
            );
        }
    }

    #[test]
    fn codex_script_results_combine_flags_codes_and_unfinished_commands() {
        let zero = r#"{"output":"","exit_code":0}"#;
        let running = r#"{"output":"","session_id":123}"#;
        let failed_zero = r#"{"output":"","success":false,"exit_code":0}"#;
        let failed = r#"{"output":"","success":false}"#;
        let ok = r#"{"output":"","success":true}"#;
        for (outer, printed, want) in [
            (Some(true), format!("[{zero},{running}]"), None),
            (Some(true), running.to_owned(), None),
            (Some(true), "plain text".to_owned(), Some(false)),
            (Some(true), zero.to_owned(), Some(false)),
            (Some(false), format!("[{zero},{running}]"), Some(true)),
            (None, failed_zero.to_owned(), Some(true)),
            (None, failed.to_owned(), Some(true)),
            (None, ok.to_owned(), Some(false)),
            (None, format!("[{running},{failed}]"), Some(true)),
        ] {
            let mut payload = json!({"output": [
                {"type": "input_text", "text": "Script completed\nOutput:\n"},
                {"type": "input_text", "text": printed}]});
            if let Some(ok) = outer {
                payload["success"] = ok.into();
            }
            assert_eq!(codex_output_errored(&payload), want, "{payload}");
        }
    }

    #[test]
    fn claude_session_counts_people_not_tool_results_or_injected_records() {
        let result = |id: &str, err: bool| {
            json!({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": id, "content": "x", "is_error": err}]}})
        };
        let call = |id: &str| {
            json!({"type": "assistant", "message": {"role": "assistant",
            "stop_reason": "tool_use", "content": [{"type": "tool_use", "id": id, "name": "Bash", "input": {}}]}})
        };
        let s = count(&[
            json!({"type": "user", "message": {"role": "user", "content": "Fix it"}}),
            json!({"type": "user", "isMeta": true, "message": {"role": "user", "content": "injected"}}),
            call("a"),
            result("a", true),
            json!({"type": "user", "message": {"role": "user", "content": "No, the other file"}}),
            call("b"),
            result("b", false),
            json!({"type": "assistant", "message": {"role": "assistant", "stop_reason": "max_tokens",
                "content": [{"type": "text", "text": "Done, and"}]}}),
        ]);
        assert_eq!(
            s,
            SessionSignals {
                origin: None,
                user_turns: 2,
                tool_calls: 2,
                tool_results_with_status: 2,
                tool_errors: 1,
                last_tool_errored: Some(false),
                last_stop_reason: Some("max_tokens"),
            }
        );
    }

    #[test]
    fn session_origin_separates_people_subagents_and_automatic_reviews() {
        for (rec, want) in [
            (json!({"source": "cli"}), Some("main")),
            (
                json!({"source": {"subagent": {"other": "guardian"}}}),
                Some("automatic_review"),
            ),
            (
                json!({"source": {"subagent": {"thread_spawn": {"depth": 1}}}}),
                Some("subagent"),
            ),
            (json!({}), None),
        ] {
            let got = count(&[
                json!({"type": "session_meta", "payload": rec}),
                json!({"type": "session_meta", "payload": {"source": want.map(|_| "cli")}}),
            ]);
            assert_eq!(got.origin, want, "{rec}");
        }
        let side = |v: bool| json!({"type": "assistant", "isSidechain": v});
        assert_eq!(count(&[side(true)]).origin, Some("subagent"));
        assert_eq!(count(&[side(false)]).origin, Some("main"));
    }

    #[test]
    fn injected_codex_context_is_not_a_user_turn() {
        let item = |text: &str| {
            json!({"type": "response_item", "payload": {"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": text}]}})
        };
        let s = count(&[item("<environment_context>"), item("Fix it")]);
        assert_eq!(s.user_turns, 1);
    }

    #[test]
    fn codex_typed_messages_are_counted_once() {
        let item = |text: &str| {
            json!({"type": "response_item", "payload": {"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": text}]}})
        };
        let s = count(&[
            item("<environment_context>"),
            item("Fix it"),
            json!({"type": "event_msg", "payload": {"type": "user_message", "message": "Fix it"}}),
        ]);
        assert_eq!(s.user_turns, 1);
        assert_eq!((s.tool_results_with_status, s.last_tool_errored), (0, None));
    }

    #[test]
    fn unknown_subsequent_tool_result_clears_stale_last_tool_errored() {
        let s = count(&[
            json!({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1", "output": "Exit code: 1\nOutput:\nfailed"}}),
            json!({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "Script completed\nOutput:\n"}, {"type": "input_text", "text": "plain output"}]}}),
        ]);
        assert_eq!(s.tool_errors, 1);
        assert_eq!(s.tool_results_with_status, 1);
        assert_eq!(s.last_tool_errored, None);
    }
}
