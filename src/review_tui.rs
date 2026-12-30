//! Recall-first, masked-by-default interactive `ratatui` review TUI with clean
//! non-TTY text and `--json` fallbacks.
//!
//! Design principles:
//! - Masked by default: never dumps raw secrets or unmasked context to scrollback.
//! - Explicit `r` toggle to reveal/mask local context on demand.
//! - `t` cycles category filter (`all` -> `redactions` -> `warnings`).
//! - `d` dismisses non-mandatory warnings with a prominent AMBER WARNING kept-in-clear banner.
//! - Mandatory Gitleaks holds can NEVER be dismissed or bypassed.
//! - Honest status text: never labels output "safe" or "clean".

use crate::error::{CollectorError, ExitCode};
use crate::workspace::{
    DismissalRequest, DismissedFinding, FindingMandate, SessionStatus, Workspace,
};
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use regex::Regex;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

/// Honest neutral banner — never claims output is "safe" or "clean".
pub const BANNER_NO_AUTOMATED_FINDINGS: &str =
    "No automated findings remaining — human review required";
/// Prominent amber warning banner for held or kept-in-clear spans.
pub const BANNER_AMBER_WARNINGS: &str =
    "AMBER WARNING — held or kept-in-clear spans require human review";
/// Hard-block red banner for mandatory Gitleaks holds.
pub const BANNER_MANDATORY_GITLEAKS_HOLD: &str =
    "MANDATORY GITLEAKS HOLD — cannot be dismissed or bypassed";
/// Banner for non-Gitleaks held sessions.
pub const BANNER_HELD: &str = "HELD — human review required before sharing";

const ANSI_AMBER: &str = "\x1b[1;33m";
const ANSI_RED: &str = "\x1b[1;31m";
const ANSI_BOLD: &str = "\x1b[1m";
const ANSI_RESET: &str = "\x1b[0m";

/// Visual severity level for the review banner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BannerSeverity {
    Neutral,
    Amber,
    Red,
}

/// Event filter mode cycled with `t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum FilterMode {
    #[default]
    All,
    Redactions,
    Warnings,
}

impl FilterMode {
    /// Canonical lowercase label.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Redactions => "redactions",
            Self::Warnings => "warnings",
        }
    }

    /// Cycle to the next filter category.
    #[must_use]
    pub fn next(self) -> Self {
        match self {
            Self::All => Self::Redactions,
            Self::Redactions => Self::Warnings,
            Self::Warnings => Self::All,
        }
    }
}

/// Logical keystroke handled by [`ReviewSession::handle_key`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewKey {
    Quit,
    ToggleReveal,
    CycleFilter,
    MoveDown,
    MoveUp,
    DismissNonMandatory,
    Reject,
}

/// Action returned by [`ReviewSession::handle_key`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewAction {
    Continue,
    Quit,
}

/// ANSI coloring mode for non-TTY text rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    Plain,
    Ansi,
}

/// Output mode for [`run_review`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewOutputMode {
    InteractiveTty,
    NonInteractiveText,
    Json,
}

/// Single trace event prepared for masked-by-default local review.
#[derive(Debug, Clone)]
pub struct ReviewEvent {
    pub index: usize,
    pub role: String,
    pub kind: String,
    pub tool_name: Option<String>,
    pub content: String,
    pub redactions: Vec<String>,
    pub omissions: Vec<String>,
    pub amber_warnings: Vec<String>,
    pub mandatory_hold: bool,
}

impl ReviewEvent {
    /// Masked-by-default single-line summary preserving `[REDACTED:...]` / `[OMITTED:...]` tags.
    #[must_use]
    pub fn masked_summary(&self) -> String {
        if self.mandatory_hold {
            return "[MASKED: mandatory Gitleaks hold — resolve secret before sharing]".to_owned();
        }
        if !self.amber_warnings.is_empty() {
            return format!(
                "[MASKED: {} amber warning(s) — press 'r' to reveal local context]",
                self.amber_warnings.len()
            );
        }
        let mut tags: Vec<&str> = Vec::with_capacity(self.redactions.len() + self.omissions.len());
        tags.extend(self.redactions.iter().map(String::as_str));
        tags.extend(self.omissions.iter().map(String::as_str));
        if !tags.is_empty() {
            let shown: Vec<&str> = tags.iter().copied().take(4).collect();
            let mut summary = shown.join(", ");
            if tags.len() > 4 {
                summary.push_str(&format!(" (+{} more)", tags.len() - 4));
            }
            return format!("[MASKED: {summary} — press 'r' to reveal local context]");
        }
        mask_preview_line(&self.content, 120)
    }

    /// Local context lines shown ONLY when the user explicitly toggles reveal (`r`).
    #[must_use]
    pub fn reveal_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(tool) = &self.tool_name {
            lines.push(format!("  tool_name: {tool}"));
        }
        if self.content.is_empty() {
            lines.push("    ".to_owned());
            return lines;
        }
        let red_re = redacted_regex();
        let omit_re = omitted_regex();
        let mut buf = String::new();
        for raw_line in self.content.lines() {
            let has_marker = red_re.is_match(raw_line) || omit_re.is_match(raw_line);
            let prefix = if has_marker { "  ~ " } else { "    " };
            buf.clear();
            let _ = write!(buf, "{prefix}{raw_line}");
            lines.push(buf.clone());
        }
        lines
    }
}

/// Interactive and headless state for a local trace review session.
#[derive(Debug, Clone)]
pub struct ReviewSession {
    pub title: String,
    pub agent: String,
    pub artifact_sha256: Option<String>,
    pub events: Vec<ReviewEvent>,
    pub hold_reasons: Vec<String>,
    pub gitleaks_held: bool,
    pub omission_counts: BTreeMap<String, usize>,
    pub finding_counts: BTreeMap<String, usize>,
    pub dismissed_findings: Vec<DismissedFinding>,
    pub prepared_path: Option<PathBuf>,
    pub session_id: Option<String>,
    pub workspace: Option<Workspace>,

    // Interactive state (masked by default).
    pub reveal: bool,
    pub filter_mode: FilterMode,
    pub selected: usize,
    pub status_message: String,
    pub rejected: bool,
}

/// Structured JSON representation for `review --json` (masked by default).
#[derive(Debug, Clone, Serialize)]
pub struct ReviewJson {
    pub title: String,
    pub agent: String,
    pub session_id: Option<String>,
    pub artifact_sha256: Option<String>,
    pub banner: &'static str,
    pub severity: BannerSeverity,
    pub human_review_required: bool,
    pub gitleaks_held: bool,
    pub hold_reasons: Vec<String>,
    pub amber_warnings: Vec<String>,
    /// Prepared markers are untrusted display hints, never scanner evidence.
    pub finding_counts_source: &'static str,
    pub finding_counts: BTreeMap<String, usize>,
    pub omission_counts: BTreeMap<String, usize>,
    pub masked: bool,
    pub filter: FilterMode,
    pub events: Vec<ReviewEventJson>,
}

/// Single event entry in [`ReviewJson`].
#[derive(Debug, Clone, Serialize)]
pub struct ReviewEventJson {
    pub index: usize,
    pub role: String,
    pub kind: String,
    pub tool_name: Option<String>,
    pub redactions: Vec<String>,
    pub omissions: Vec<String>,
    pub amber_warnings: Vec<String>,
    pub preview: String,
}

impl ReviewSession {
    /// Collect all amber warning callouts (holds and dismissed/kept-in-clear spans).
    #[must_use]
    pub fn amber_callouts(&self) -> Vec<String> {
        let mut callouts = Vec::new();
        let mut buf = String::new();
        let hold_prefix = if self.gitleaks_held {
            "MANDATORY GITLEAKS HOLD"
        } else {
            "HELD"
        };
        for reason in &self.hold_reasons {
            buf.clear();
            let _ = write!(buf, "[AMBER WARNING] {hold_prefix}: {reason}");
            callouts.push(buf.clone());
        }
        for item in &self.dismissed_findings {
            buf.clear();
            let _ = write!(
                buf,
                "[AMBER WARNING] Kept in clear (event #{}): {} — {}",
                item.event_index, item.category, item.label
            );
            callouts.push(buf.clone());
        }
        for ev in &self.events {
            for warn in &ev.amber_warnings {
                buf.clear();
                let _ = write!(buf, "[AMBER WARNING] Event #{}: {warn}", ev.index);
                if !callouts.iter().any(|existing| existing == &buf) {
                    callouts.push(buf.clone());
                }
            }
        }
        callouts
    }

    /// Return honest `(banner_text, severity)`. Never labels output "safe" or "clean".
    #[must_use]
    pub fn banner(&self) -> (&'static str, BannerSeverity) {
        if self.gitleaks_held {
            return (BANNER_MANDATORY_GITLEAKS_HOLD, BannerSeverity::Red);
        }
        if !self.hold_reasons.is_empty() {
            return (BANNER_HELD, BannerSeverity::Amber);
        }
        if !self.amber_callouts().is_empty() {
            return (BANNER_AMBER_WARNINGS, BannerSeverity::Amber);
        }
        (BANNER_NO_AUTOMATED_FINDINGS, BannerSeverity::Neutral)
    }

    /// Return event indices matching the active [`FilterMode`].
    #[must_use]
    pub fn visible_indices(&self) -> Vec<usize> {
        self.events
            .iter()
            .enumerate()
            .filter(|(_, ev)| match self.filter_mode {
                FilterMode::All => true,
                FilterMode::Redactions => !ev.redactions.is_empty() || !ev.omissions.is_empty(),
                FilterMode::Warnings => !ev.amber_warnings.is_empty() || ev.mandatory_hold,
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// Toggle masked/revealed local context (`r`).
    pub fn toggle_reveal(&mut self) -> bool {
        self.reveal = !self.reveal;
        self.status_message = if self.reveal {
            "Local context REVEALED — press 'r' to mask again.".to_owned()
        } else {
            "Masked mode active (secrets/spans hidden).".to_owned()
        };
        self.reveal
    }

    /// Cycle category filter (`t`).
    pub fn cycle_filter(&mut self) -> FilterMode {
        self.filter_mode = self.filter_mode.next();
        self.selected = 0;
        self.status_message = format!("Filter: {}", self.filter_mode.as_str());
        self.filter_mode
    }

    /// Move selection cursor by `delta`.
    pub fn move_selection(&mut self, delta: isize) {
        let count = self.visible_indices().len();
        if count == 0 {
            self.selected = 0;
            return;
        }
        let max_idx = count - 1;
        let next = self.selected.saturating_add_signed(delta).min(max_idx);
        self.selected = next;
    }

    /// Dismiss a non-mandatory warning on the selected event, marking it kept-in-clear
    /// with an AMBER WARNING.
    ///
    /// **Hard refusal**: mandatory Gitleaks holds can NEVER be dismissed or bypassed.
    pub fn dismiss_selected(&mut self) -> bool {
        if self.gitleaks_held {
            self.status_message =
                "Refused: mandatory Gitleaks holds cannot be dismissed or bypassed.".to_owned();
            return false;
        }
        let visible = self.visible_indices();
        let Some(&ev_pos) = visible.get(self.selected) else {
            self.status_message = "No event selected.".to_owned();
            return false;
        };
        let (ev_index, is_mandatory) = {
            let ev = &self.events[ev_pos];
            (ev.index, ev.mandatory_hold)
        };
        if is_mandatory {
            self.status_message =
                "Refused: mandatory Gitleaks holds cannot be dismissed or bypassed.".to_owned();
            return false;
        }

        if let (Some(ws), Some(sid)) = (&self.workspace, &self.session_id) {
            match ws.record_dismissed_finding(
                sid,
                DismissalRequest {
                    event_index: ev_index,
                    category: "human_review",
                    label: "kept-in-clear",
                    mandate: FindingMandate::Optional,
                },
            ) {
                Ok(updated) => {
                    self.dismissed_findings = updated.dismissed_findings;
                }
                Err(err) => {
                    self.status_message = err.to_string();
                    return false;
                }
            }
        } else {
            self.dismissed_findings.push(DismissedFinding {
                event_index: ev_index,
                category: "human_review".to_owned(),
                label: "kept-in-clear".to_owned(),
                status: "kept_in_clear".to_owned(),
                dismissed_at: String::new(),
            });
        }

        let warning_text = "kept-in-clear (dismissed by human reviewer)".to_owned();
        let ev = &mut self.events[ev_pos];
        if !ev.amber_warnings.contains(&warning_text) {
            ev.amber_warnings.push(warning_text);
        }
        self.status_message = format!(
            "[AMBER WARNING] Event #{ev_index} marked kept-in-clear. Human review required."
        );
        true
    }

    /// Reject the session in the local workspace (`x`).
    pub fn reject_session(&mut self, reason: &str) -> bool {
        let (Some(ws), Some(sid)) = (&self.workspace, &self.session_id) else {
            self.status_message =
                "Reject is only available for workspace-tracked sessions.".to_owned();
            return false;
        };
        match ws.reject(sid, Some(reason)) {
            Ok(_) => {
                self.rejected = true;
                self.status_message = format!("Rejected session {sid}.");
                true
            }
            Err(err) => {
                self.status_message = format!("Reject failed: {err}");
                false
            }
        }
    }

    /// Process one logical keystroke. Pure state transition (100% headless-testable).
    pub fn handle_key(&mut self, key: ReviewKey) -> ReviewAction {
        match key {
            ReviewKey::Quit => return ReviewAction::Quit,
            ReviewKey::ToggleReveal => {
                self.toggle_reveal();
            }
            ReviewKey::CycleFilter => {
                self.cycle_filter();
            }
            ReviewKey::MoveDown => {
                self.move_selection(1);
            }
            ReviewKey::MoveUp => {
                self.move_selection(-1);
            }
            ReviewKey::DismissNonMandatory => {
                self.dismiss_selected();
            }
            ReviewKey::Reject => {
                self.reject_session("rejected during local review");
            }
        }
        ReviewAction::Continue
    }

    /// Render a clean, masked-by-default non-TTY text report.
    #[must_use]
    pub fn render_text(&self, color: ColorMode) -> String {
        let (banner_text, severity) = self.banner();
        let mut lines = Vec::new();

        lines.push(format!("Trace Collector Local Review — {}", self.title));
        lines.push(paint_line(banner_text, severity, color));
        lines.push(format!(
            "Agent: {} | Events: {} | Mode: {} | Filter: {}",
            self.agent,
            self.events.len(),
            if self.reveal {
                "REVEALED"
            } else {
                "MASKED (default)"
            },
            self.filter_mode.as_str()
        ));
        if let Some(sha) = &self.artifact_sha256 {
            lines.push(format!("Artifact SHA-256: {sha}"));
        }
        if !self.finding_counts.is_empty() {
            let summary: Vec<String> = self
                .finding_counts
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            lines.push(format!("Automated redactions: {}", summary.join(", ")));
        }
        if !self.omission_counts.is_empty() {
            let summary: Vec<String> = self
                .omission_counts
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            lines.push(format!("Coarse omissions: {}", summary.join(", ")));
        }

        let callouts = self.amber_callouts();
        if !callouts.is_empty() {
            lines.push(String::new());
            let tone = if self.gitleaks_held {
                BannerSeverity::Red
            } else {
                BannerSeverity::Amber
            };
            for callout in callouts {
                lines.push(paint_line(&callout, tone, color));
            }
        }

        let visible = self.visible_indices();
        lines.push(String::new());
        if visible.is_empty() {
            lines.push("(No events to display.)".to_owned());
        } else {
            use std::fmt::Write as _;
            for idx in visible {
                let Some(ev) = self.events.get(idx) else {
                    continue;
                };
                let mut header = String::with_capacity(64);
                let _ = write!(&mut header, "[{:03}] {}/{}", ev.index, ev.role, ev.kind);
                if let Some(tool) = &ev.tool_name {
                    let _ = write!(&mut header, " ({tool})");
                }
                if !ev.amber_warnings.is_empty() {
                    header.push_str(" [AMBER]");
                }
                lines.push(header);
                if self.reveal {
                    lines.extend(ev.reveal_lines());
                } else {
                    let mut masked = String::with_capacity(80);
                    masked.push_str("    ");
                    masked.push_str(&ev.masked_summary());
                    lines.push(masked);
                }
            }
        }

        if !self.status_message.is_empty() {
            lines.push(String::new());
            lines.push(format!("Note: {}", self.status_message));
        }

        lines.push(String::new());
        lines.join("\n")
    }

    /// Structured JSON view for `--json` mode (masked by default).
    #[must_use]
    pub fn to_json(&self) -> ReviewJson {
        let (banner, severity) = self.banner();
        let events = self
            .visible_indices()
            .into_iter()
            .map(|idx| {
                let ev = &self.events[idx];
                ReviewEventJson {
                    index: ev.index,
                    role: ev.role.clone(),
                    kind: ev.kind.clone(),
                    tool_name: ev.tool_name.clone(),
                    redactions: ev.redactions.clone(),
                    omissions: ev.omissions.clone(),
                    amber_warnings: ev.amber_warnings.clone(),
                    preview: if self.reveal {
                        ev.content.clone()
                    } else {
                        ev.masked_summary()
                    },
                }
            })
            .collect();

        let mut finding_counts = self.finding_counts.clone();
        let finding_counts_source = if finding_counts.is_empty() {
            let mut label_counts = [0usize; crate::detector::EGEMMA_LABELS.len()];
            for marker in self.events.iter().flat_map(|event| &event.redactions) {
                if let Some(code) = marker
                    .strip_prefix("[REDACTED:")
                    .and_then(|s| s.strip_suffix(']'))
                    && let Some(idx) = crate::detector::EGEMMA_LABELS
                        .iter()
                        .position(|l| l.as_code() == code)
                    && let Some(slot) = label_counts.get_mut(idx)
                {
                    *slot += 1;
                }
            }
            finding_counts.extend(
                crate::detector::EGEMMA_LABELS
                    .iter()
                    .zip(label_counts)
                    .filter(|(_, count)| *count > 0)
                    .map(|(label, count)| (label.as_code().to_owned(), count)),
            );
            "prepared_markers"
        } else {
            "local_report"
        };

        ReviewJson {
            title: self.title.clone(),
            agent: self.agent.clone(),
            session_id: self.session_id.clone(),
            artifact_sha256: self.artifact_sha256.clone(),
            banner,
            severity,
            human_review_required: true,
            gitleaks_held: self.gitleaks_held,
            hold_reasons: self.hold_reasons.clone(),
            amber_warnings: self.amber_callouts(),
            finding_counts_source,
            finding_counts,
            omission_counts: self.omission_counts.clone(),
            masked: !self.reveal,
            filter: self.filter_mode,
            events,
        }
    }
}

/// Load a review target: a prepared trace file, a workspace directory, or a workspace session ID.
///
/// # Errors
/// Returns [`CollectorError::InvalidInput`] if the target cannot be found or parsed.
pub fn load_review_target(
    target: &str,
    workspace_root: &Path,
) -> Result<ReviewSession, CollectorError> {
    let candidate = Path::new(target);

    // 1a. Direct frozen `.tc.tar.zst` envelope-v1 archive.
    if candidate.is_file()
        && candidate
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".tc.tar.zst"))
    {
        return load_review_from_envelope_archive(candidate);
    }

    // 1b. Direct prepared file path (.jsonl or .json).
    if candidate.is_file() {
        let raw = fs::read_to_string(candidate).map_err(|e| CollectorError::io(candidate, e))?;
        let sha = sha256_hex(raw.as_bytes());
        let report_path = candidate.with_extension("report.json");
        let report = load_optional_json(&report_path);
        let mut gitleaks_held = false;
        let mut hold_reasons = Vec::new();
        if let Some(rep) = &report
            && rep
                .pointer("/gitleaks/finding_count")
                .and_then(Value::as_u64)
                .is_some_and(|c| c > 0)
        {
            gitleaks_held = true;
            hold_reasons.push("gitleaks_findings_present".to_owned());
        }
        let (agent, events) = parse_events_from_prepared(&raw, &[], gitleaks_held);
        let title = candidate
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(target)
            .to_owned();
        return Ok(ReviewSession {
            title,
            agent,
            artifact_sha256: Some(sha),
            events,
            hold_reasons,
            gitleaks_held,
            omission_counts: extract_counts(report.as_ref(), "/omissions"),
            finding_counts: extract_counts(report.as_ref(), "/findings"),
            dismissed_findings: Vec::new(),
            prepared_path: Some(candidate.to_path_buf()),
            session_id: None,
            workspace: None,
            reveal: false,
            filter_mode: FilterMode::All,
            selected: 0,
            status_message: String::new(),
            rejected: false,
        });
    }

    // 2a. Workspace directory: pick held sessions first (recall-first), then ready.
    if candidate.is_dir() && candidate.join("state.json").is_file() {
        let dir_ws = Workspace::new(candidate);
        let mut sessions =
            dir_ws.list_sessions(Some(&[SessionStatus::Held, SessionStatus::Ready]))?;
        if sessions.is_empty() {
            return Err(CollectorError::InvalidInput {
                message: format!(
                    "no held or ready sessions in workspace {}",
                    candidate.display()
                ),
                hint: "prepare a trace into this workspace first".to_owned(),
            });
        }
        sessions.sort_by(|a, b| {
            let pa = u8::from(a.status != SessionStatus::Held);
            let pb = u8::from(b.status != SessionStatus::Held);
            pa.cmp(&pb).then_with(|| a.session_id.cmp(&b.session_id))
        });
        return load_review_target(&sessions[0].session_id, candidate);
    }

    // 2b. Prepared output directory (e.g. `review ./prepared` from `prepare --out ./prepared`
    //     without `--workspace`): pick the `.tc.tar.zst` archive (or `.jsonl` fallback).
    if candidate.is_dir() {
        let mut archives: Vec<PathBuf> = Vec::new();
        let mut jsonls: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(candidate)
            .map_err(|e| CollectorError::io(candidate, e))?
            .filter_map(Result::ok)
        {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') || !p.is_file() {
                continue;
            }
            if name.ends_with(".tc.tar.zst") {
                archives.push(p);
            } else if name.ends_with(".jsonl") && !name.ends_with(".atif.jsonl") {
                jsonls.push(p);
            }
        }
        archives.sort();
        if archives.len() > 1 {
            let names: Vec<String> = archives
                .iter()
                .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_owned))
                .collect();
            return Err(CollectorError::InvalidInput {
                message: format!(
                    "multiple prepared archives found in {} ({}); pass an explicit archive path",
                    candidate.display(),
                    names.join(", ")
                ),
                hint: format!(
                    "run `trace-collector review {}/{}` (or select the exact `.tc.tar.zst` file)",
                    candidate.display(),
                    names[0]
                ),
            });
        }
        if let Some(archive) = archives.into_iter().next() {
            return load_review_from_envelope_archive(&archive);
        }
        jsonls.sort();
        if jsonls.len() > 1 {
            let names: Vec<String> = jsonls
                .iter()
                .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_owned))
                .collect();
            return Err(CollectorError::InvalidInput {
                message: format!(
                    "multiple prepared JSONL files found in {} ({}); pass an explicit file path",
                    candidate.display(),
                    names.join(", ")
                ),
                hint: format!(
                    "run `trace-collector review {}/{}`",
                    candidate.display(),
                    names[0]
                ),
            });
        }
        if let Some(jsonl) = jsonls.into_iter().next() {
            return load_review_target(&jsonl.to_string_lossy(), workspace_root);
        }
        return Err(CollectorError::InvalidInput {
            message: format!(
                "no prepared `.tc.tar.zst` archive or workspace state found in {}",
                candidate.display()
            ),
            hint: "run `trace-collector prepare --out <dir> ...` first, or pass a `.tc.tar.zst` archive or workspace session ID".to_owned(),
        });
    }

    // 3. Workspace session ID.
    let ws = Workspace::new(workspace_root);
    let resolved = ws.resolve_session(target)?;
    let record = resolved.record;
    let mut artifact_sha = record.artifact_sha256.clone();
    let events = if let Some(prep_path) = &resolved.prepared_path
        && prep_path.is_file()
    {
        let raw = fs::read_to_string(prep_path).map_err(|e| CollectorError::io(prep_path, e))?;
        artifact_sha = Some(sha256_hex(raw.as_bytes()));
        let (_, evs) =
            parse_events_from_prepared(&raw, &record.dismissed_findings, record.gitleaks_held);
        evs
    } else {
        Vec::new()
    };

    Ok(ReviewSession {
        title: record.session_id.clone(),
        agent: record.agent,
        artifact_sha256: artifact_sha,
        events,
        hold_reasons: record.hold_reasons,
        gitleaks_held: record.gitleaks_held,
        omission_counts: record.omission_counts,
        finding_counts: record.finding_counts,
        dismissed_findings: record.dismissed_findings,
        prepared_path: resolved.prepared_path,
        session_id: Some(record.session_id),
        workspace: Some(ws),
        reveal: false,
        filter_mode: FilterMode::All,
        selected: 0,
        status_message: String::new(),
        rejected: false,
    })
}

/// Load a masked-by-default [`ReviewSession`] directly from a frozen `.tc.tar.zst`
/// `envelope-v1` archive (offline, read-only, without requiring `--workspace`).
fn load_review_from_envelope_archive(archive_path: &Path) -> Result<ReviewSession, CollectorError> {
    use std::io::Read as _;

    let compressed = fs::read(archive_path).map_err(|e| CollectorError::io(archive_path, e))?;
    let archive_sha = sha256_hex(&compressed);

    let mut decoder = zstd::stream::read::Decoder::new(&compressed[..])
        .map_err(|e| CollectorError::io(archive_path, e))?;
    decoder
        .window_log_max(crate::envelope::ZSTD_WINDOW_LOG)
        .map_err(|e| CollectorError::io(archive_path, e))?;
    let mut tar_bytes = Vec::new();
    decoder
        .read_to_end(&mut tar_bytes)
        .map_err(|e| CollectorError::io(archive_path, e))?;

    let mut archive = tar::Archive::new(&tar_bytes[..]);
    let mut envelope_json: Option<Value> = None;
    let mut primary_raw: Option<String> = None;
    let mut env_buf = Vec::new();
    let mut raw_buf = String::new();

    for entry_res in archive
        .entries()
        .map_err(|e| CollectorError::io(archive_path, e))?
    {
        let mut entry = entry_res.map_err(|e| CollectorError::io(archive_path, e))?;
        let path_str = entry
            .path()
            .map_err(|e| CollectorError::io(archive_path, e))?
            .to_string_lossy()
            .into_owned();
        if path_str == "envelope.json" {
            env_buf.clear();
            entry
                .read_to_end(&mut env_buf)
                .map_err(|e| CollectorError::io(archive_path, e))?;
            envelope_json = serde_json::from_slice(&env_buf).ok();
        } else if path_str == "data/m001-primary.jsonl" {
            raw_buf.clear();
            entry
                .read_to_string(&mut raw_buf)
                .map_err(|e| CollectorError::io(archive_path, e))?;
            primary_raw = Some(std::mem::take(&mut raw_buf));
        }
    }

    let raw = primary_raw.ok_or_else(|| CollectorError::InvalidInput {
        message: format!(
            "archive {} does not contain data/m001-primary.jsonl",
            archive_path.display()
        ),
        hint: "pass a valid envelope-v1 `.tc.tar.zst` archive produced by `prepare`".to_owned(),
    })?;

    let mut omission_counts = BTreeMap::new();
    let mut hold_reasons = Vec::new();
    let mut envelope_agent = None;
    if let Some(env) = &envelope_json {
        if let Some(h) = env.get("primary_harness").and_then(Value::as_str) {
            envelope_agent = Some(h.to_owned());
        }
        if let Some(arr) = env.get("omissions").and_then(Value::as_array) {
            let mut ignored_file_holds = 0usize;
            omission_counts.extend(arr.iter().filter_map(|item| {
                let cat = item.get("category").and_then(Value::as_str)?;
                let cnt = item.get("count").and_then(Value::as_u64)?;
                if cnt == 0 {
                    return None;
                }
                if cat == "ignored_file" {
                    ignored_file_holds += 1;
                }
                Some((cat.to_owned(), usize::try_from(cnt).unwrap_or(usize::MAX)))
            }));
            hold_reasons.resize(
                hold_reasons.len() + ignored_file_holds,
                "ignored_file_reference_omitted".to_owned(),
            );
        }
    }

    let (detected_agent, events) = parse_events_from_prepared(&raw, &[], false);
    let agent = envelope_agent.unwrap_or(detected_agent);
    let title = archive_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("prepared.tc.tar.zst")
        .to_owned();

    Ok(ReviewSession {
        title,
        agent,
        artifact_sha256: Some(archive_sha),
        events,
        hold_reasons,
        gitleaks_held: false,
        omission_counts,
        finding_counts: BTreeMap::new(),
        dismissed_findings: Vec::new(),
        prepared_path: Some(archive_path.to_path_buf()),
        session_id: None,
        workspace: None,
        reveal: false,
        filter_mode: FilterMode::All,
        selected: 0,
        status_message: String::new(),
        rejected: false,
    })
}

/// Draw the `ratatui` review frame. Pure render function — testable with `TestBackend`!
pub fn draw_ui(frame: &mut Frame<'_>, session: &ReviewSession) {
    let (banner_text, severity) = session.banner();
    let banner_style = match severity {
        BannerSeverity::Red => Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        BannerSeverity::Amber => Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD),
        BannerSeverity::Neutral => Style::default().add_modifier(Modifier::BOLD),
    };

    let callouts = session.amber_callouts();
    let callout_height = if callouts.is_empty() {
        0
    } else {
        u16::try_from(callouts.len().min(3) + 2).unwrap_or(5)
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(4),
            Constraint::Length(callout_height),
            Constraint::Min(6),
            Constraint::Length(7),
            Constraint::Length(2),
        ])
        .split(frame.area());

    // 1. Header & Honest Banner
    let mode_str = if session.reveal {
        "REVEALED"
    } else {
        "MASKED (default)"
    };
    let header_lines = vec![
        Line::from(Span::styled(
            format!(
                "Trace Collector Review — {} ({})",
                session.title, session.agent
            ),
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(banner_text, banner_style)),
        Line::from(format!(
            "Mode: {mode_str} | Filter: {} | Events: {}",
            session.filter_mode.as_str(),
            session.events.len()
        )),
    ];
    let header = Paragraph::new(header_lines).block(Block::default().borders(Borders::BOTTOM));
    frame.render_widget(header, chunks[0]);

    // 2. Prominent Amber / Red Warning Callouts
    if callout_height > 0 {
        let callout_style = if session.gitleaks_held {
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD)
        };
        let callout_lines: Vec<Line<'_>> = callouts
            .iter()
            .take(3)
            .map(|c| Line::from(Span::styled(c.as_str(), callout_style)))
            .collect();
        let box_title = if session.gitleaks_held {
            "MANDATORY GITLEAKS HOLD"
        } else {
            "AMBER WARNINGS"
        };
        let callout_widget = Paragraph::new(callout_lines).block(
            Block::default()
                .title(box_title)
                .borders(Borders::ALL)
                .border_style(callout_style),
        );
        frame.render_widget(callout_widget, chunks[1]);
    }

    // 3. Event List
    let visible = session.visible_indices();
    let items: Vec<ListItem<'_>> = visible
        .iter()
        .enumerate()
        .map(|(vis_idx, &ev_idx)| {
            let ev = &session.events[ev_idx];
            let marker = if vis_idx == session.selected {
                ">"
            } else {
                " "
            };
            let text = format!(
                "{marker} [{:03}] {}/{}: {}",
                ev.index,
                ev.role,
                ev.kind,
                ev.masked_summary()
            );
            let mut style = Style::default();
            if ev.mandatory_hold {
                style = style.fg(Color::Red);
            } else if !ev.amber_warnings.is_empty() {
                style = style.fg(Color::Yellow);
            }
            if vis_idx == session.selected {
                style = style.add_modifier(Modifier::REVERSED);
            }
            ListItem::new(Line::from(Span::styled(text, style)))
        })
        .collect();
    let list = List::new(items).block(
        Block::default()
            .title("Events (masked by default)")
            .borders(Borders::ALL),
    );
    frame.render_widget(list, chunks[2]);

    // 4. Local Context Pane (masked until 'r' is pressed)
    let context_widget = if let Some(&ev_idx) = visible.get(session.selected) {
        let ev = &session.events[ev_idx];
        if session.reveal {
            let ctx_lines: Vec<Line<'_>> = ev.reveal_lines().into_iter().map(Line::from).collect();
            Paragraph::new(ctx_lines).wrap(Wrap { trim: false }).block(
                Block::default()
                    .title(format!(
                        "Local Context (event #{}) — press 'r' to mask",
                        ev.index
                    ))
                    .borders(Borders::ALL),
            )
        } else {
            Paragraph::new(format!(
                "Event #{} is MASKED. Press 'r' to reveal local context.",
                ev.index
            ))
            .style(Style::default().fg(Color::DarkGray))
            .block(
                Block::default()
                    .title("Local Context (MASKED)")
                    .borders(Borders::ALL),
            )
        }
    } else {
        Paragraph::new("(No events match current filter.)").block(
            Block::default()
                .title("Local Context")
                .borders(Borders::ALL),
        )
    };
    frame.render_widget(context_widget, chunks[3]);

    // 5. Status & Keybindings Footer
    let status_line = if session.status_message.is_empty() {
        Line::from("")
    } else {
        Line::from(Span::styled(
            session.status_message.as_str(),
            Style::default().fg(Color::Yellow),
        ))
    };
    let footer_line = Line::from(Span::styled(
        "j/k:move  r:reveal/mask  t:filter  d:dismiss-non-mandatory  x:reject  q:quit",
        Style::default().add_modifier(Modifier::REVERSED),
    ));
    let footer = Paragraph::new(vec![status_line, footer_line]);
    frame.render_widget(footer, chunks[4]);
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        execute!(io::stdout(), EnterAlternateScreen)?;
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

/// Run the interactive `ratatui` + `crossterm` event loop on a live TTY.
///
/// # Errors
/// Returns [`CollectorError::Io`] if terminal initialization or rendering fails.
pub fn run_ratatui_loop(session: &mut ReviewSession) -> Result<(), CollectorError> {
    let _guard = TerminalGuard::enter().map_err(|e| CollectorError::io("tty", e))?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend).map_err(|e| CollectorError::io("tty", e))?;

    loop {
        terminal
            .draw(|frame| draw_ui(frame, session))
            .map_err(|e| CollectorError::io("tty", e))?;

        if event::poll(Duration::from_millis(200)).map_err(|e| CollectorError::io("tty", e))?
            && let Event::Key(key_ev) = event::read().map_err(|e| CollectorError::io("tty", e))?
        {
            if key_ev.kind != KeyEventKind::Press {
                continue;
            }
            let logical = match key_ev.code {
                KeyCode::Char('q' | 'Q') | KeyCode::Esc => Some(ReviewKey::Quit),
                KeyCode::Char('r' | 'R') => Some(ReviewKey::ToggleReveal),
                KeyCode::Char('t' | 'T') => Some(ReviewKey::CycleFilter),
                KeyCode::Char('j') | KeyCode::Down => Some(ReviewKey::MoveDown),
                KeyCode::Char('k') | KeyCode::Up => Some(ReviewKey::MoveUp),
                KeyCode::Char('d' | 'D') => Some(ReviewKey::DismissNonMandatory),
                KeyCode::Char('x' | 'X') => Some(ReviewKey::Reject),
                _ => None,
            };
            if let Some(k) = logical
                && session.handle_key(k) == ReviewAction::Quit
            {
                break;
            }
        }
    }

    Ok(())
}

/// Run review in JSON, interactive `ratatui` TTY, or clean non-TTY text fallback mode.
///
/// # Errors
/// Returns [`CollectorError`] on JSON serialization or terminal I/O failure.
pub fn run_review(
    session: &mut ReviewSession,
    mode: ReviewOutputMode,
    color: ColorMode,
) -> Result<(Option<String>, ExitCode), CollectorError> {
    let code = if session.gitleaks_held {
        ExitCode::SafetyBlock
    } else {
        ExitCode::Success
    };

    match mode {
        ReviewOutputMode::Json => {
            let rendered = serde_json::to_string_pretty(&session.to_json())?;
            Ok((Some(rendered), code))
        }
        ReviewOutputMode::InteractiveTty
            if io::stdin().is_terminal() && io::stdout().is_terminal() =>
        {
            run_ratatui_loop(session)?;
            Ok((None, code))
        }
        ReviewOutputMode::InteractiveTty | ReviewOutputMode::NonInteractiveText => {
            Ok((Some(session.render_text(color)), code))
        }
    }
}

fn parse_events_from_prepared(
    raw: &str,
    dismissed: &[DismissedFinding],
    gitleaks_held: bool,
) -> (String, Vec<ReviewEvent>) {
    let mut dismissed_by_event: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut dismissed_buf = String::new();
    for item in dismissed {
        dismissed_buf.clear();
        let _ = write!(
            dismissed_buf,
            "kept-in-clear ({}: {})",
            item.category, item.label
        );
        dismissed_by_event
            .entry(item.event_index)
            .or_default()
            .push(dismissed_buf.clone());
    }

    let mut detected_harness = crate::discover::Harness::Unknown;
    let mut events = Vec::new();
    let red_re = redacted_regex();
    let omit_re = omitted_regex();

    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (event, harness) = parse_prepared_event_line(
            idx,
            trimmed,
            red_re,
            omit_re,
            &dismissed_by_event,
            gitleaks_held,
            detected_harness == crate::discover::Harness::Unknown,
        );
        if let Some(h) = harness {
            detected_harness = h;
        }
        events.push(event);
    }

    let agent = if detected_harness == crate::discover::Harness::Unknown {
        "unknown".to_owned()
    } else {
        detected_harness.as_str().to_owned()
    };
    (agent, events)
}

fn parse_prepared_event_line(
    idx: usize,
    trimmed: &str,
    red_re: &Regex,
    omit_re: &Regex,
    dismissed_by_event: &BTreeMap<usize, Vec<String>>,
    gitleaks_held: bool,
    detect_harness: bool,
) -> (ReviewEvent, Option<crate::discover::Harness>) {
    let Ok(parsed) = serde_json::from_str::<Value>(trimmed) else {
        return (
            ReviewEvent {
                index: idx,
                role: "raw".to_owned(),
                kind: "line".to_owned(),
                tool_name: None,
                content: trimmed.to_owned(),
                redactions: find_matches(red_re, trimmed),
                omissions: find_matches(omit_re, trimmed),
                amber_warnings: dismissed_by_event.get(&idx).cloned().unwrap_or_default(),
                mandatory_hold: gitleaks_held,
            },
            None,
        );
    };

    let harness = if detect_harness {
        let detected = crate::discover::detect_harness_from_value(&parsed);
        (detected != crate::discover::Harness::Unknown).then_some(detected)
    } else {
        None
    };

    let role = parsed
        .get("role")
        .or_else(|| parsed.pointer("/message/role"))
        .or_else(|| parsed.pointer("/payload/role"))
        .and_then(Value::as_str)
        .unwrap_or("event")
        .to_owned();
    let kind = parsed
        .get("type")
        .or_else(|| parsed.get("kind"))
        .and_then(Value::as_str)
        .unwrap_or("record")
        .to_owned();
    let tool_name = parsed
        .get("tool_name")
        .or_else(|| parsed.pointer("/payload/name"))
        .or_else(|| parsed.pointer("/message/toolName"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let content = extract_display_content(&parsed, trimmed);
    // The preview selects one display field. Include markers in sibling
    // metadata and nested tool arguments too, without displaying their values.
    let redactions = find_matches(red_re, trimmed);
    let omissions = find_matches(omit_re, trimmed);

    (
        ReviewEvent {
            index: idx,
            role,
            kind,
            tool_name,
            content,
            redactions,
            omissions,
            amber_warnings: dismissed_by_event.get(&idx).cloned().unwrap_or_default(),
            mandatory_hold: gitleaks_held,
        },
        harness,
    )
}

fn extract_display_content(val: &Value, fallback: &str) -> String {
    for ptr in [
        "/content",
        "/text",
        "/message/content",
        "/payload/content",
        "/payload/text",
    ] {
        if let Some(s) = val.pointer(ptr).and_then(Value::as_str) {
            return s.to_owned();
        }
    }
    fallback.to_owned()
}

fn find_matches(re: &Regex, text: &str) -> Vec<String> {
    re.find_iter(text).map(|m| m.as_str().to_owned()).collect()
}

fn mask_preview_line(text: &str, max_len: usize) -> String {
    let single: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if single.chars().count() <= max_len {
        return single;
    }
    let truncated: String = single.chars().take(max_len.saturating_sub(3)).collect();
    format!("{truncated}...")
}

fn paint_line(text: &str, severity: BannerSeverity, color: ColorMode) -> String {
    if color == ColorMode::Plain {
        return text.to_owned();
    }
    match severity {
        BannerSeverity::Red => format!("{ANSI_RED}{text}{ANSI_RESET}"),
        BannerSeverity::Amber => format!("{ANSI_AMBER}{text}{ANSI_RESET}"),
        BannerSeverity::Neutral => format!("{ANSI_BOLD}{text}{ANSI_RESET}"),
    }
}

fn load_optional_json(path: &Path) -> Option<Value> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn extract_counts(report: Option<&Value>, pointer: &str) -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    let Some(obj) = report
        .and_then(|r| r.pointer(pointer))
        .and_then(Value::as_object)
    else {
        return map;
    };
    for (k, v) in obj {
        if let Some(n) = v.as_u64()
            && n > 0
            && let Ok(u) = usize::try_from(n)
        {
            map.insert(k.clone(), u);
        }
    }
    map
}

fn redacted_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[REDACTED:[^\]]+\]").expect("valid redacted regex"))
}

fn omitted_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[OMITTED:[^\]]+\]").expect("valid omitted regex"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    crate::fs_util::sha256_hex(bytes)
}
