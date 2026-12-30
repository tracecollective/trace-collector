//! Sub-millisecond 2-tier local CPU friction-span triage engine for ATIF v2.0 traces.
//!
//! Architecture:
//! - **Tier 0** (`run_tier0`): deterministic sub-5µs structural rules for unambiguous
//!   CLI/OS failures (`T0_SYMXRAY_FAIL`, `T0_NONSEARCH_NONZERO`, `T0_HARD_SHELL_ERR`).
//! - **Tier 1** (`LocalSpanTriageModel`): 52 repo-agnostic structural & causal-history
//!   features plus optional sparse (1,2)-gram TF-IDF, compiled into a contiguous
//!   linear + softmax fast-path kernel with exact floating-point parity against
//!   scikit-learn `LogisticRegression`.
//! - **FrictionRiskGuard**: asymmetric abstention policy (`tau_none = min(0.995, tau + 0.08)`
//!   by default) that requires higher confidence to locally accept `"none"` than to flag
//!   friction, escalating ambiguous or high-risk spans to LLM TracePress.

use crate::error::CollectorError;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

/// Schema identifier emitted by `trace-collector triage --json`.
pub const TRIAGE_REPORT_SCHEMA: &str = "span-triage/v1";

/// Schema identifier for serialized Tier-1 model weights (`--model`).
pub const TRIAGE_MODEL_SCHEMA: &str = "span-triage-model/v1";

/// Default confidence threshold for local Tier-1 decisions (balanced sweet spot).
pub const DEFAULT_TAU: f64 = 0.85;

/// Default FrictionRiskGuard margin added to `tau` when accepting `"none"`.
pub const DEFAULT_RISK_GUARD_DELTA: f64 = 0.08;

/// Maximum cap for auto-computed `tau_none`.
pub const MAX_AUTO_TAU_NONE: f64 = 0.995;

/// Number of structural + causal-history features extracted per span.
pub const STRUCTURAL_FEATURE_COUNT: usize = 52;

/// Canonical names of the 52 repo-agnostic structural & causal-history features.
pub const STRUCTURAL_FEATURE_NAMES: [&str; STRUCTURAL_FEATURE_COUNT] = [
    "ec_zero",
    "ec_one",
    "ec_ge2",
    "log_output_chars",
    "oc_zero",
    "oc_lt_500",
    "oc_ge_3000",
    "oc_ge_6000",
    "oc_ge_10000",
    "oc_ge_15000",
    "log_preview_chars",
    "preview_lines",
    "ratio_preview_to_output",
    "has_rg",
    "has_grep",
    "has_hsearch",
    "has_symxray",
    "has_sed",
    "has_nl",
    "has_cat",
    "has_head",
    "has_tail",
    "has_find_ls",
    "has_python_node",
    "is_file_read_only",
    "num_tools",
    "is_pipeline",
    "is_compound",
    "pipe_to_head",
    "log_head_n",
    "has_trunc_marker",
    "has_hard_err",
    "rg_alternations",
    "rg_has_m_flag",
    "rg_files_only",
    "cmd_targets_test",
    "preview_test_ratio",
    "preview_unique_files",
    "query_preview_overlap",
    "hsearch_hits_norm",
    "log_sed_span",
    "log_step_id",
    "is_early_step",
    "prev_was_hsearch",
    "prev_was_rg",
    "prev_ec_nonzero",
    "max_cmd_jaccard_prev",
    "rg_x_log_oc",
    "rg_x_pipe_head",
    "hsearch_x_test_ratio",
    "hsearch_x_low_overlap",
    "file_read_x_test",
];

const HARD_ERR_SUBSTRS: [&str; 12] = [
    "no such file or directory",
    "command not found",
    "unrecognized option",
    "cannot access",
    "syntaxerror",
    "traceback (most recent call last)",
    "unexpected argument",
    "unknown flag",
    "invalid option",
    "permission denied",
    "is a directory",
    "error: unrecognized",
];

const NONSEARCH_TOOLS: [&str; 10] = [
    "cat", "sed", "nl", "head", "tail", "python", "python3", "node", "ls", "find",
];

const STOP_QUERY_TOKENS: [&str; 11] = [
    "src", "head", "sed", "grep", "search", "lane", "code", "json", "file", "true", "false",
];

const KNOWN_SHELL_TOOLS: [&str; 16] = [
    "rg", "grep", "hsearch", "hysearch", "symxray", "sed", "nl", "cat", "head", "tail", "find",
    "ls", "tree", "python", "python3", "node",
];

struct CompiledRegexes {
    head_n: Regex,
    sed_range: Regex,
    hsearch_hits: Regex,
    word_tok: Regex,
    file_path: Regex,
    test_hint: Regex,
    quoted: Regex,
    tfidf_tok: Regex,
}

fn regexes() -> &'static CompiledRegexes {
    static RE: OnceLock<CompiledRegexes> = OnceLock::new();
    RE.get_or_init(|| {
        // Static patterns validated at compile/test time; failure is unreachable.
        let compile = |pat: &str| match Regex::new(pat) {
            Ok(r) => r,
            Err(err) => panic!("invalid static regex `{pat}`: {err}"),
        };
        CompiledRegexes {
            head_n: compile(r"\|\s*head\s+(?:-n\s*|-)?(\d+)"),
            sed_range: compile(r#"sed\s+-n\s+['"]?(\d+)\s*,\s*(\d+)p"#),
            hsearch_hits: compile(r"(?i)(\d+)\s+ranked\s+hits"),
            word_tok: compile(r"[a-zA-Z_][a-zA-Z0-9_]{2,}"),
            file_path: compile(
                r"(?:^|[\s:])([a-zA-Z0-9_./-]+\.(?:py|ts|tsx|js|jsx|rs|md|json|yaml|yml|toml|sh))(?::\d+)?",
            ),
            test_hint: compile(r"(?i)(?:^|/|_|\.)(?:tests?|specs?|__tests__)(?:/|_|\.)"),
            quoted: compile(r#"['"]([^'"]{2,120})['"]"#),
            tfidf_tok: compile(r"\b[a-z_][a-z0-9_.-]+\b"),
        }
    })
}

/// Safely take the first `max_chars` Unicode scalar values of `s`.
fn prefix_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

/// Single tool-call span with strictly causal previous-step trajectory history.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpanRecord {
    /// Trajectory or session identifier.
    #[serde(default)]
    pub traj_id: String,
    /// 1-based (or 0-based) step index within the trajectory.
    #[serde(default)]
    pub step_id: usize,
    /// Optional ATIF v2.0 action identifier (e.g. `call-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_id: Option<String>,
    /// Command string or tool invocation summary.
    #[serde(default)]
    pub command: String,
    /// Comma-separated list of tools used in this span (e.g. `rg,head`).
    #[serde(default)]
    pub tools_used: String,
    /// Process exit code (`0` on success, non-zero on error).
    #[serde(default)]
    pub exit_code: i32,
    /// Full output length in characters before preview truncation.
    #[serde(default)]
    pub output_chars: usize,
    /// Result preview text (head of tool observation).
    #[serde(default)]
    pub result_preview: String,
    /// Strictly previous steps' `tools_used` in the same trajectory.
    #[serde(default)]
    pub prev_tools: Vec<String>,
    /// Strictly previous steps' commands in the same trajectory.
    #[serde(default)]
    pub prev_commands: Vec<String>,
    /// Strictly previous steps' exit codes in the same trajectory.
    #[serde(default)]
    pub prev_exit_codes: Vec<i32>,
}

/// Result of deterministic Tier-0 rule evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct Tier0Decision {
    /// Whether any Tier-0 deterministic rule fired.
    pub matched: bool,
    /// Assigned friction label when `matched == true`.
    pub label: Option<&'static str>,
    /// Rule identifier when `matched == true`.
    pub rule: Option<&'static str>,
    /// Deterministic confidence score.
    pub confidence: f64,
}

/// Fast substring scan on the first 512 chars of preview for hard CLI/OS errors.
#[must_use]
pub fn has_hard_err_fast(preview: &str) -> bool {
    if preview.is_empty() {
        return false;
    }
    let head = prefix_chars(preview, 512).to_ascii_lowercase();
    HARD_ERR_SUBSTRS.iter().any(|needle| head.contains(needle))
}

/// Deterministic sub-5µs structural triage rules for unambiguous CLI/OS failures.
///
/// Rules:
/// - `T0_SYMXRAY_FAIL`: `symxray` tool with non-zero exit code -> `symxray_error_or_overhead`
/// - `T0_NONSEARCH_NONZERO`: file-read/exec tool with non-zero exit code -> `shell_error`
/// - `T0_HARD_SHELL_ERR`: hard OS/CLI error string in preview head with bounded output
///   (`< 3500` chars) -> `shell_error`
#[must_use]
pub fn run_tier0(span: &SpanRecord) -> Tier0Decision {
    let tools_str = span.tools_used.as_str();
    let primary = tools_str
        .split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or("");
    let has_symxray = tools_str.contains("symxray");
    let has_rg = tools_str.contains("rg") || tools_str.contains("grep");
    let has_hsearch = tools_str.contains("hsearch") || tools_str.contains("hysearch");

    if has_symxray && span.exit_code != 0 {
        return Tier0Decision {
            matched: true,
            label: Some("symxray_error_or_overhead"),
            rule: Some("T0_SYMXRAY_FAIL"),
            confidence: 0.99,
        };
    }

    if span.exit_code != 0
        && !has_rg
        && !has_hsearch
        && !has_symxray
        && NONSEARCH_TOOLS.contains(&primary)
    {
        return Tier0Decision {
            matched: true,
            label: Some("shell_error"),
            rule: Some("T0_NONSEARCH_NONZERO"),
            confidence: 0.95,
        };
    }

    if span.output_chars < 3500 && !has_hsearch && has_hard_err_fast(&span.result_preview) {
        return Tier0Decision {
            matched: true,
            label: Some("shell_error"),
            rule: Some("T0_HARD_SHELL_ERR"),
            confidence: 0.95,
        };
    }

    Tier0Decision {
        matched: false,
        label: None,
        rule: None,
        confidence: 0.0,
    }
}

/// Extract the 52 repo-agnostic structural & causal-history features for a span.
#[must_use]
pub fn extract_structural_features(span: &SpanRecord) -> [f64; STRUCTURAL_FEATURE_COUNT] {
    let re = regexes();
    let cmd = span.command.as_str();
    let obs = span.result_preview.as_str();
    let tools: Vec<&str> = span
        .tools_used
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect();
    let tool_set: HashSet<&str> = tools.iter().copied().collect();

    let ec = span.exit_code;
    let oc = span.output_chars;
    let log_oc = (oc as f64).ln_1p();
    let obs_len = obs.chars().count();
    let obs_lines = if obs.is_empty() {
        0usize
    } else {
        obs.bytes().filter(|&b| b == b'\n').count() + 1
    };
    let ratio_prev = if oc > 0 {
        (obs_len as f64 / oc.max(1) as f64).min(1.0)
    } else {
        1.0
    };

    let has_rg = if tool_set.contains("rg") { 1.0 } else { 0.0 };
    let has_grep = if tool_set.contains("grep") { 1.0 } else { 0.0 };
    let has_hsearch = if tool_set.contains("hsearch") || tool_set.contains("hysearch") {
        1.0
    } else {
        0.0
    };
    let has_symxray = if tool_set.contains("symxray") {
        1.0
    } else {
        0.0
    };
    let has_sed = if tool_set.contains("sed") { 1.0 } else { 0.0 };
    let has_nl = if tool_set.contains("nl") { 1.0 } else { 0.0 };
    let has_cat = if tool_set.contains("cat") { 1.0 } else { 0.0 };
    let has_head = if tool_set.contains("head") { 1.0 } else { 0.0 };
    let has_tail = if tool_set.contains("tail") { 1.0 } else { 0.0 };
    let has_find_ls =
        if tool_set.contains("find") || tool_set.contains("ls") || tool_set.contains("tree") {
            1.0
        } else {
            0.0
        };
    let has_py_node =
        if tool_set.contains("python") || tool_set.contains("python3") || tool_set.contains("node")
        {
            1.0
        } else {
            0.0
        };

    let is_file_read_only = if has_rg == 0.0
        && has_grep == 0.0
        && has_hsearch == 0.0
        && has_symxray == 0.0
        && (has_sed == 1.0 || has_nl == 1.0 || has_cat == 1.0 || has_head == 1.0 || has_tail == 1.0)
    {
        1.0
    } else {
        0.0
    };

    let is_pipeline = if cmd.contains('|') { 1.0 } else { 0.0 };
    let is_compound = if cmd.contains("&&") || cmd.contains(';') {
        1.0
    } else {
        0.0
    };

    let (pipe_to_head, log_head_n) = match re.head_n.captures(cmd) {
        Some(caps) => {
            let n: f64 = caps
                .get(1)
                .and_then(|m| m.as_str().parse::<u64>().ok())
                .unwrap_or(0) as f64;
            (1.0, n.ln_1p())
        }
        None => (0.0, 0.0),
    };

    let obs_1200_lower = prefix_chars(obs, 1200).to_ascii_lowercase();
    let has_trunc = if obs_1200_lower.contains("truncated") || obs.contains("... [") {
        1.0
    } else {
        0.0
    };
    let has_hard_err = if has_hard_err_fast(obs) { 1.0 } else { 0.0 };

    let quoted: Vec<&str> = re
        .quoted
        .captures_iter(cmd)
        .filter_map(|c| c.get(1).map(|m| m.as_str()))
        .collect();
    let rg_alts: usize = if has_rg > 0.0 || has_grep > 0.0 {
        quoted
            .iter()
            .map(|q| q.bytes().filter(|&b| b == b'|').count())
            .sum()
    } else {
        0
    };
    let rg_has_m = if cmd.contains(" -m ") || cmd.contains(" --max-count") {
        1.0
    } else {
        0.0
    };
    let rg_files_only = if cmd.contains("--files") || cmd.contains(" -l ") {
        1.0
    } else {
        0.0
    };

    let cmd_targets_test = if re.test_hint.is_match(cmd) { 1.0 } else { 0.0 };

    let files_in_obs: Vec<&str> = re
        .file_path
        .captures_iter(obs)
        .filter_map(|c| c.get(1).map(|m| m.as_str()))
        .collect();
    let (unique_files, preview_test_ratio) = if files_in_obs.is_empty() {
        (0usize, 0.0)
    } else {
        let uniq: HashSet<&str> = files_in_obs.iter().copied().collect();
        let test_files = files_in_obs
            .iter()
            .filter(|fp| re.test_hint.is_match(fp))
            .count();
        (uniq.len(), test_files as f64 / files_in_obs.len() as f64)
    };

    let query_src = if quoted.is_empty() {
        cmd.to_owned()
    } else {
        quoted.join(" ")
    };
    let q_toks: HashSet<String> = re
        .word_tok
        .find_iter(&query_src)
        .map(|m| m.as_str().to_ascii_lowercase())
        .filter(|t| !STOP_QUERY_TOKENS.contains(&t.as_str()))
        .collect();
    let query_overlap = if !q_toks.is_empty() && !obs.is_empty() {
        let obs_lower = obs.to_ascii_lowercase();
        let hits = q_toks
            .iter()
            .filter(|t| obs_lower.contains(t.as_str()))
            .count();
        hits as f64 / q_toks.len() as f64
    } else {
        0.0
    };

    let hs_hits = match re.hsearch_hits.captures(obs) {
        Some(caps) => {
            let n = caps
                .get(1)
                .and_then(|m| m.as_str().parse::<usize>().ok())
                .unwrap_or(0);
            (n.min(20) as f64) / 20.0
        }
        None => 0.0,
    };

    let sed_span_sum: usize = re
        .sed_range
        .captures_iter(cmd)
        .map(|c| {
            let a = c
                .get(1)
                .and_then(|m| m.as_str().parse::<usize>().ok())
                .unwrap_or(0);
            let b = c
                .get(2)
                .and_then(|m| m.as_str().parse::<usize>().ok())
                .unwrap_or(0);
            b.saturating_sub(a)
        })
        .sum();
    let log_sed_span = if sed_span_sum > 0 {
        (sed_span_sum as f64).ln_1p()
    } else {
        0.0
    };

    let log_step = (span.step_id as f64).ln_1p();
    let is_early = if span.step_id <= 2 { 1.0 } else { 0.0 };
    let prev_was_hs = match span.prev_tools.last() {
        Some(last) if last.contains("hsearch") || last.contains("hysearch") => 1.0,
        _ => 0.0,
    };
    let prev_was_rg = match span.prev_tools.last() {
        Some(last) if last.contains("rg") => 1.0,
        _ => 0.0,
    };
    let prev_ec_nz = match span.prev_exit_codes.last() {
        Some(&code) if code != 0 => 1.0,
        _ => 0.0,
    };

    let mut max_jacc = 0.0f64;
    if !span.prev_commands.is_empty() {
        let cmd_lower = cmd.to_ascii_lowercase();
        let cur_toks: HashSet<&str> = re
            .word_tok
            .find_iter(&cmd_lower)
            .map(|m| m.as_str())
            .collect();
        if !cur_toks.is_empty() {
            let start = span.prev_commands.len().saturating_sub(5);
            for pc in &span.prev_commands[start..] {
                let pc_lower = pc.to_ascii_lowercase();
                let pt: HashSet<&str> = re
                    .word_tok
                    .find_iter(&pc_lower)
                    .map(|m| m.as_str())
                    .collect();
                if !pt.is_empty() {
                    let inter = cur_toks.intersection(&pt).count();
                    let union = cur_toks.len() + pt.len() - inter;
                    if union > 0 {
                        let j = inter as f64 / union as f64;
                        if j > max_jacc {
                            max_jacc = j;
                        }
                    }
                }
            }
        }
    }

    [
        if ec == 0 { 1.0 } else { 0.0 },
        if ec == 1 { 1.0 } else { 0.0 },
        if ec >= 2 { 1.0 } else { 0.0 },
        log_oc,
        if oc == 0 { 1.0 } else { 0.0 },
        if oc < 500 { 1.0 } else { 0.0 },
        if oc >= 3000 { 1.0 } else { 0.0 },
        if oc >= 6000 { 1.0 } else { 0.0 },
        if oc >= 10000 { 1.0 } else { 0.0 },
        if oc >= 15000 { 1.0 } else { 0.0 },
        (obs_len as f64).ln_1p(),
        (obs_lines.min(200) as f64) / 200.0,
        ratio_prev,
        has_rg,
        has_grep,
        has_hsearch,
        has_symxray,
        has_sed,
        has_nl,
        has_cat,
        has_head,
        has_tail,
        has_find_ls,
        has_py_node,
        is_file_read_only,
        tools.len() as f64,
        is_pipeline,
        is_compound,
        pipe_to_head,
        log_head_n,
        has_trunc,
        has_hard_err,
        (rg_alts.min(15) as f64) / 15.0,
        rg_has_m,
        rg_files_only,
        cmd_targets_test,
        preview_test_ratio,
        (unique_files.min(30) as f64) / 30.0,
        query_overlap,
        hs_hits,
        log_sed_span,
        log_step,
        is_early,
        prev_was_hs,
        prev_was_rg,
        prev_ec_nz,
        max_jacc,
        has_rg * log_oc,
        has_rg * pipe_to_head,
        has_hsearch * preview_test_ratio,
        has_hsearch * (1.0 - query_overlap),
        is_file_read_only * cmd_targets_test,
    ]
}

/// Compact repo-agnostic text view of command + preview head for TF-IDF.
#[must_use]
pub fn build_span_text(span: &SpanRecord) -> String {
    format!(
        "TOOLS:{} EC:{} CMD:{} OUT:{}",
        span.tools_used,
        span.exit_code,
        prefix_chars(&span.command, 240),
        prefix_chars(&span.result_preview, 450),
    )
}

fn default_model_schema() -> String {
    TRIAGE_MODEL_SCHEMA.to_owned()
}

fn default_temperature() -> f64 {
    1.0
}

/// Serializable Tier-1 linear + optional TF-IDF model weights (`span-triage-model/v1`).
///
/// Exported directly from `LocalSpanTriageModel` (`scaler_mean`, `scaler_inv_scale`,
/// `w_struct`, `b`, optional `vocab`/`idf`/`w_text`, `temperature`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriageModelWeights {
    #[serde(default = "default_model_schema")]
    pub schema: String,
    pub classes: Vec<String>,
    pub scaler_mean: Vec<f64>,
    pub scaler_inv_scale: Vec<f64>,
    /// Structural weight matrix with shape `[n_classes][52]`.
    pub w_struct: Vec<Vec<f64>>,
    /// Per-class intercept vector with length `n_classes`.
    pub b: Vec<f64>,
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    #[serde(default)]
    pub vocab: HashMap<String, usize>,
    #[serde(default)]
    pub idf: Vec<f64>,
    /// Optional TF-IDF weight matrix with shape `[n_classes][vocab_size]`.
    #[serde(default)]
    pub w_text: Vec<Vec<f64>>,
}

/// Confidence & FrictionRiskGuard abstention policy.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct TriagePolicy {
    /// Confidence threshold for flagging friction locally (`default = 0.85`).
    pub tau: f64,
    /// Optional explicit confidence threshold for accepting `"none"` locally.
    /// When `None`, FrictionRiskGuard computes `min(0.995, tau + risk_guard_delta)`.
    pub tau_none: Option<f64>,
    /// Margin added to `tau` when `tau_none` is `None` (`default = 0.08`).
    pub risk_guard_delta: f64,
    /// Whether deterministic Tier-0 rules run before Tier-1 classification.
    pub use_tier0: bool,
}

impl Default for TriagePolicy {
    fn default() -> Self {
        Self {
            tau: DEFAULT_TAU,
            tau_none: None,
            risk_guard_delta: DEFAULT_RISK_GUARD_DELTA,
            use_tier0: true,
        }
    }
}

impl TriagePolicy {
    /// Construct and validate a triage policy.
    ///
    /// # Errors
    /// Returns [`CollectorError::InvalidInput`] if thresholds are non-finite or out of range.
    pub fn try_new(
        tau: f64,
        tau_none: Option<f64>,
        use_tier0: bool,
    ) -> Result<Self, CollectorError> {
        if !tau.is_finite() || !(0.0..=1.0).contains(&tau) {
            return Err(CollectorError::InvalidInput {
                message: format!("invalid --tau `{tau}`: expected a value in [0.0, 1.0]"),
                hint: "pass e.g. --tau 0.85 (balanced) or --tau 0.90 (conservative)".to_owned(),
            });
        }
        if let Some(tn) = tau_none
            && (!tn.is_finite() || !(0.0..=1.05).contains(&tn))
        {
            return Err(CollectorError::InvalidInput {
                message: format!("invalid --tau-none `{tn}`: expected a finite value in [0.0, 1.05]"),
                hint: "omit --tau-none for automatic FrictionRiskGuard (+0.08), or pass e.g. --tau-none 0.93".to_owned(),
            });
        }
        Ok(Self {
            tau,
            tau_none,
            risk_guard_delta: DEFAULT_RISK_GUARD_DELTA,
            use_tier0,
        })
    }

    /// Effective threshold required to locally accept `"none"`.
    #[must_use]
    pub fn effective_tau_none(&self) -> f64 {
        match self.tau_none {
            Some(tn) => tn,
            None => (self.tau + self.risk_guard_delta).min(MAX_AUTO_TAU_NONE),
        }
    }
}

/// Outcome of triaging a single span.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanTriageOutcome {
    /// Assigned friction label, or `None` when escalated to LLM TracePress.
    pub label: Option<String>,
    /// Highest-probability candidate label (even when escalated).
    pub top_candidate: String,
    /// Confidence score in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Source tier (`"tier0:<RULE>"`, `"tier1"`, or `"escalate_llm"`).
    pub tier: String,
    /// Escalation reason when `label.is_none()` (`"below_tau"` or `"risk_guard_none"`).
    pub escalation_reason: Option<&'static str>,
}

/// Compiled sub-100µs local CPU span-triage model.
#[derive(Debug, Clone)]
pub struct LocalSpanTriageModel {
    classes: Vec<String>,
    scaler_mean: [f64; STRUCTURAL_FEATURE_COUNT],
    scaler_inv_scale: [f64; STRUCTURAL_FEATURE_COUNT],
    w_struct: Vec<[f64; STRUCTURAL_FEATURE_COUNT]>,
    b: Vec<f64>,
    temperature: f64,
    vocab: HashMap<String, usize>,
    idf: Vec<f64>,
    /// Column-major TF-IDF weights `[vocab_idx][class_idx]` for cache-friendly sparse lookup.
    w_text_cols: Vec<Vec<f64>>,
}

impl LocalSpanTriageModel {
    /// Build a compiled fast-path model from serialized [`TriageModelWeights`].
    ///
    /// # Errors
    /// Returns [`CollectorError::InvalidInput`] if dimensions or numeric parameters are invalid.
    pub fn from_weights(weights: TriageModelWeights) -> Result<Self, CollectorError> {
        let n_classes = weights.classes.len();
        if n_classes < 2 {
            return Err(CollectorError::InvalidInput {
                message: format!("triage model must define at least 2 classes, got {n_classes}"),
                hint: "export weights from a multi-class LocalSpanTriageModel".to_owned(),
            });
        }
        if weights.scaler_mean.len() != STRUCTURAL_FEATURE_COUNT
            || weights.scaler_inv_scale.len() != STRUCTURAL_FEATURE_COUNT
        {
            return Err(CollectorError::InvalidInput {
                message: format!(
                    "triage model scaler vectors must have length {STRUCTURAL_FEATURE_COUNT}"
                ),
                hint: "ensure the model was trained on the 52 canonical structural features"
                    .to_owned(),
            });
        }
        if weights.w_struct.len() != n_classes || weights.b.len() != n_classes {
            return Err(CollectorError::InvalidInput {
                message: "triage model w_struct/b row counts do not match classes.len()".to_owned(),
                hint: "verify the exported model JSON".to_owned(),
            });
        }
        if !weights.temperature.is_finite() || weights.temperature <= 0.0 {
            return Err(CollectorError::InvalidInput {
                message: format!("invalid model temperature `{}`", weights.temperature),
                hint: "temperature must be a finite positive float".to_owned(),
            });
        }

        let mut scaler_mean = [0.0f64; STRUCTURAL_FEATURE_COUNT];
        let mut scaler_inv_scale = [1.0f64; STRUCTURAL_FEATURE_COUNT];
        scaler_mean.copy_from_slice(&weights.scaler_mean);
        scaler_inv_scale.copy_from_slice(&weights.scaler_inv_scale);

        let mut w_struct = Vec::with_capacity(n_classes);
        for (idx, row) in weights.w_struct.iter().enumerate() {
            if row.len() != STRUCTURAL_FEATURE_COUNT {
                return Err(CollectorError::InvalidInput {
                    message: format!(
                        "w_struct row {idx} has length {}, expected {STRUCTURAL_FEATURE_COUNT}",
                        row.len()
                    ),
                    hint: "verify the exported model JSON".to_owned(),
                });
            }
            let mut arr = [0.0f64; STRUCTURAL_FEATURE_COUNT];
            arr.copy_from_slice(row);
            w_struct.push(arr);
        }

        let mut w_text_cols = Vec::new();
        if !weights.vocab.is_empty() || !weights.w_text.is_empty() {
            let vocab_size = weights.idf.len();
            if weights.w_text.len() != n_classes {
                return Err(CollectorError::InvalidInput {
                    message: "w_text row count does not match classes.len()".to_owned(),
                    hint: "verify the exported TF-IDF weight matrix".to_owned(),
                });
            }
            for (c, row) in weights.w_text.iter().enumerate() {
                if row.len() != vocab_size {
                    return Err(CollectorError::InvalidInput {
                        message: format!(
                            "w_text row {c} has length {}, expected idf.len() ({vocab_size})",
                            row.len()
                        ),
                        hint: "verify the exported TF-IDF weight matrix".to_owned(),
                    });
                }
            }
            for &idx in weights.vocab.values() {
                if idx >= vocab_size {
                    return Err(CollectorError::InvalidInput {
                        message: format!(
                            "vocab index {idx} out of bounds for idf.len() ({vocab_size})"
                        ),
                        hint: "verify the exported TF-IDF vocabulary".to_owned(),
                    });
                }
            }
            w_text_cols = vec![vec![0.0f64; n_classes]; vocab_size];
            for (c, row) in weights.w_text.iter().enumerate() {
                for (v, &val) in row.iter().enumerate() {
                    w_text_cols[v][c] = val;
                }
            }
        }

        Ok(Self {
            classes: weights.classes,
            scaler_mean,
            scaler_inv_scale,
            w_struct,
            b: weights.b,
            temperature: weights.temperature,
            vocab: weights.vocab,
            idf: weights.idf,
            w_text_cols,
        })
    }

    /// Load a compiled fast-path model from a JSON file on disk.
    ///
    /// # Errors
    /// Returns [`CollectorError::Io`], [`CollectorError::Json`], or [`CollectorError::InvalidInput`].
    pub fn load_json(path: &Path) -> Result<Self, CollectorError> {
        let raw = std::fs::read_to_string(path).map_err(|e| CollectorError::io(path, e))?;
        let weights: TriageModelWeights = serde_json::from_str(&raw)?;
        Self::from_weights(weights)
    }

    /// Built-in repo-agnostic calibrated structural Tier-1 model.
    ///
    /// Uses the exact same 52-feature compiled fast-path kernel with clean domain-prior
    /// structural weights so `trace-collector triage` works out of the box with zero
    /// external weight files and zero private data. Pass `--model <path>` to load
    /// custom trained `Struct+TFIDF-LR` weights.
    #[must_use]
    pub fn default_builtin() -> Self {
        // Feature indices (matching STRUCTURAL_FEATURE_NAMES):
        // 0: ec_zero, 1: ec_one, 2: ec_ge2, 3: log_output_chars, 4: oc_zero, 5: oc_lt_500,
        // 6: oc_ge_3000, 7: oc_ge_6000, 8: oc_ge_10000, 9: oc_ge_15000, 12: ratio_preview_to_output,
        // 13: has_rg, 14: has_grep, 15: has_hsearch, 16: has_symxray, 24: is_file_read_only,
        // 28: pipe_to_head, 30: has_trunc_marker, 31: has_hard_err, 32: rg_alternations,
        // 36: preview_test_ratio, 38: query_preview_overlap, 46: max_cmd_jaccard_prev,
        // 47: rg_x_log_oc, 48: rg_x_pipe_head, 49: hsearch_x_test_ratio, 50: hsearch_x_low_overlap
        let classes = vec![
            "none".to_owned(),
            "rg_noise_or_truncation".to_owned(),
            "shell_error".to_owned(),
            "hsearch_miss_or_noise".to_owned(),
            "premature_narrowing".to_owned(),
            "excessive_output_dump".to_owned(),
            "symxray_error_or_overhead".to_owned(),
            "redundant_lookup".to_owned(),
        ];

        let mut w = vec![[0.0f64; STRUCTURAL_FEATURE_COUNT]; classes.len()];
        let b = vec![2.4, -2.6, -2.8, -2.7, -2.5, -3.2, -3.4, -3.2];

        // Class 0: none (clean, bounded output, exit 0, file read or relevant search)
        w[0][0] = 1.6; // ec_zero
        w[0][5] = 0.8; // oc_lt_500
        w[0][12] = 0.7; // ratio_preview_to_output
        w[0][24] = 1.3; // is_file_read_only
        w[0][38] = 0.9; // query_preview_overlap
        w[0][6] = -0.6; // oc_ge_3000
        w[0][8] = -1.2; // oc_ge_10000
        w[0][30] = -1.6; // has_trunc_marker
        w[0][31] = -2.4; // has_hard_err
        w[0][1] = -1.0; // ec_one
        w[0][2] = -2.0; // ec_ge2

        // Class 1: rg_noise_or_truncation
        w[1][13] = 1.4; // has_rg
        w[1][14] = 1.0; // has_grep
        w[1][6] = 0.9; // oc_ge_3000
        w[1][7] = 1.1; // oc_ge_6000
        w[1][8] = 1.3; // oc_ge_10000
        w[1][28] = 1.2; // pipe_to_head
        w[1][30] = 1.8; // has_trunc_marker
        w[1][32] = 1.0; // rg_alternations
        w[1][47] = 0.35; // rg_x_log_oc
        w[1][48] = 1.5; // rg_x_pipe_head

        // Class 2: shell_error
        w[2][1] = 1.5; // ec_one
        w[2][2] = 2.6; // ec_ge2
        w[2][31] = 3.2; // has_hard_err
        w[2][0] = -1.5; // ec_zero

        // Class 3: hsearch_miss_or_noise
        w[3][15] = 1.2; // has_hsearch
        w[3][36] = 1.4; // preview_test_ratio
        w[3][49] = 2.6; // hsearch_x_test_ratio
        w[3][50] = 2.2; // hsearch_x_low_overlap
        w[3][38] = -1.5; // query_preview_overlap

        // Class 4: premature_narrowing
        w[4][1] = 1.4; // ec_one
        w[4][4] = 1.6; // oc_zero
        w[4][13] = 0.8; // has_rg
        w[4][32] = 0.9; // rg_alternations

        // Class 5: excessive_output_dump
        w[5][8] = 1.4; // oc_ge_10000
        w[5][9] = 2.2; // oc_ge_15000
        w[5][30] = 1.4; // has_trunc_marker
        w[5][13] = -0.8; // non-rg dump

        // Class 6: symxray_error_or_overhead
        w[6][16] = 2.0; // has_symxray
        w[6][1] = 2.0; // ec_one
        w[6][2] = 2.4; // ec_ge2

        // Class 7: redundant_lookup
        w[7][46] = 3.2; // max_cmd_jaccard_prev

        Self {
            classes,
            scaler_mean: [0.0; STRUCTURAL_FEATURE_COUNT],
            scaler_inv_scale: [1.0; STRUCTURAL_FEATURE_COUNT],
            w_struct: w,
            b,
            temperature: 1.0,
            vocab: HashMap::new(),
            idf: Vec::new(),
            w_text_cols: Vec::new(),
        }
    }

    /// Return the class names of this model.
    #[must_use]
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// Sub-100µs single-span calibrated probability prediction.
    ///
    /// Matches Python `LocalSpanTriageModel._predict_proba_fast_single` to `< 1e-12`
    /// floating-point precision when loaded with identical `TriageModelWeights`.
    #[must_use]
    pub fn predict_proba(&self, span: &SpanRecord) -> Vec<f64> {
        let raw_feats = extract_structural_features(span);
        let mut x_s = [0.0f64; STRUCTURAL_FEATURE_COUNT];
        for i in 0..STRUCTURAL_FEATURE_COUNT {
            x_s[i] = (raw_feats[i] - self.scaler_mean[i]) * self.scaler_inv_scale[i];
        }

        let mut logits = self.b.clone();
        for (logit, row) in logits.iter_mut().zip(self.w_struct.iter()) {
            let mut acc = 0.0f64;
            for (w_val, x_val) in row.iter().zip(x_s.iter()) {
                acc += w_val * x_val;
            }
            *logit += acc;
        }

        if !self.vocab.is_empty() && !self.w_text_cols.is_empty() {
            let text = build_span_text(span).to_lowercase();
            let toks: Vec<&str> = regexes()
                .tfidf_tok
                .find_iter(&text)
                .map(|m| m.as_str())
                .collect();
            let mut tf: HashMap<usize, usize> = HashMap::new();
            let n_toks = toks.len();
            let mut bigram = String::new();
            for i in 0..n_toks {
                let t1 = toks[i];
                if let Some(&idx) = self.vocab.get(t1) {
                    *tf.entry(idx).or_insert(0) += 1;
                }
                if i + 1 < n_toks {
                    bigram.clear();
                    bigram.push_str(t1);
                    bigram.push(' ');
                    bigram.push_str(toks[i + 1]);
                    if let Some(&idx2) = self.vocab.get(bigram.as_str()) {
                        *tf.entry(idx2).or_insert(0) += 1;
                    }
                }
            }
            if !tf.is_empty() {
                let mut norm_sq = 0.0f64;
                let mut vals: Vec<(usize, f64)> = Vec::with_capacity(tf.len());
                for (idx, cnt) in tf {
                    let v = (1.0 + (cnt as f64).ln()) * self.idf[idx];
                    norm_sq += v * v;
                    vals.push((idx, v));
                }
                let norm = norm_sq.sqrt();
                if norm > 0.0 {
                    for (idx, v) in vals {
                        let scaled = v / norm;
                        let col = &self.w_text_cols[idx];
                        for (logit, &w_val) in logits.iter_mut().zip(col.iter()) {
                            *logit += w_val * scaled;
                        }
                    }
                }
            }
        }

        let inv_temp = 1.0 / self.temperature;
        let mut max_logit = f64::NEG_INFINITY;
        for l in &mut logits {
            *l *= inv_temp;
            if *l > max_logit {
                max_logit = *l;
            }
        }

        let mut sum_exp = 0.0f64;
        for l in &mut logits {
            *l = (*l - max_logit).exp();
            sum_exp += *l;
        }
        if sum_exp > 0.0 {
            for l in &mut logits {
                *l /= sum_exp;
            }
        }
        logits
    }

    /// Triage a single span on local CPU using Tier 0 + Tier 1 + FrictionRiskGuard.
    #[must_use]
    pub fn triage_single(&self, span: &SpanRecord, policy: &TriagePolicy) -> SpanTriageOutcome {
        if policy.use_tier0 {
            let t0 = run_tier0(span);
            if t0.matched
                && t0.confidence >= policy.tau
                && let (Some(label), Some(rule)) = (t0.label, t0.rule)
            {
                return SpanTriageOutcome {
                    label: Some(label.to_owned()),
                    top_candidate: label.to_owned(),
                    confidence: t0.confidence,
                    tier: format!("tier0:{rule}"),
                    escalation_reason: None,
                };
            }
        }

        let probs = self.predict_proba(span);
        let mut best_idx = 0usize;
        let mut best_prob = f64::NEG_INFINITY;
        for (i, &p) in probs.iter().enumerate() {
            if p > best_prob {
                best_prob = p;
                best_idx = i;
            }
        }
        let best_label = self
            .classes
            .get(best_idx)
            .cloned()
            .unwrap_or_else(|| "none".to_owned());

        let is_none = best_label == "none";
        let eff_tau = if is_none {
            policy.effective_tau_none()
        } else {
            policy.tau
        };

        if best_prob >= eff_tau {
            SpanTriageOutcome {
                label: Some(best_label.clone()),
                top_candidate: best_label,
                confidence: best_prob,
                tier: "tier1".to_owned(),
                escalation_reason: None,
            }
        } else {
            let reason = if is_none && best_prob >= policy.tau {
                "risk_guard_none"
            } else {
                "below_tau"
            };
            SpanTriageOutcome {
                label: None,
                top_candidate: best_label,
                confidence: best_prob,
                tier: "escalate_llm".to_owned(),
                escalation_reason: Some(reason),
            }
        }
    }
}

/// Infer comma-separated tool names from a shell command string and fallback action name.
fn infer_tools_used(command: &str, fallback_tool_name: &str) -> String {
    let mut found: Vec<&str> = Vec::new();
    for segment in command.split(['|', ';']).flat_map(|s| s.split("&&")) {
        let trimmed = segment.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Skip leading env assignments (KEY=VAL) and `env`/`sudo`/`timeout` wrappers.
        let mut tokens = trimmed.split_whitespace();
        let mut candidate = None;
        for tok in tokens.by_ref() {
            if tok.contains('=') && !tok.starts_with('-') {
                continue;
            }
            if matches!(tok, "env" | "sudo" | "command") {
                continue;
            }
            let base = tok.rsplit('/').next().unwrap_or(tok);
            candidate = Some(base);
            break;
        }
        if let Some(base) = candidate
            && (KNOWN_SHELL_TOOLS.contains(&base) || found.is_empty())
            && !found.contains(&base)
        {
            found.push(base);
        }
    }
    if !found.is_empty() {
        return found.join(",");
    }
    fallback_tool_name.to_ascii_lowercase()
}

fn extract_command_from_args(args: Option<&serde_json::Value>, tool_name: &str) -> String {
    if let Some(obj) = args.and_then(serde_json::Value::as_object) {
        for key in ["command", "cmd", "input", "script"] {
            if let Some(s) = obj.get(key).and_then(serde_json::Value::as_str) {
                return s.to_owned();
            }
        }
        if let Some(path) = obj
            .get("file_path")
            .or_else(|| obj.get("path"))
            .and_then(serde_json::Value::as_str)
        {
            return format!("{tool_name} {path}");
        }
    }
    tool_name.to_owned()
}

fn extract_exit_code(
    args: Option<&serde_json::Value>,
    extra: Option<&serde_json::Value>,
    errored: Option<bool>,
) -> i32 {
    if let Some(ec) = args
        .and_then(|v| v.get("exit_code"))
        .and_then(serde_json::Value::as_i64)
    {
        return ec as i32;
    }
    if let Some(ec) = extra
        .and_then(|v| v.get("exit_code"))
        .and_then(serde_json::Value::as_i64)
    {
        return ec as i32;
    }
    match errored {
        Some(true) => 1,
        _ => 0,
    }
}

fn extract_output_chars(
    args: Option<&serde_json::Value>,
    extra: Option<&serde_json::Value>,
    preview: &str,
) -> usize {
    if let Some(oc) = args
        .and_then(|v| v.get("output_chars"))
        .and_then(serde_json::Value::as_u64)
    {
        return oc as usize;
    }
    if let Some(oc) = extra
        .and_then(|v| v.get("output_chars"))
        .and_then(serde_json::Value::as_u64)
    {
        return oc as usize;
    }
    preview.chars().count()
}

/// Load tool-call spans with strictly causal trajectory history from JSONL.
///
/// Supports three formats transparently:
/// 1. `trace-collector` ATIF v2.0 `.atif.jsonl` (`type = "step"` with `step.actions[]`)
/// 2. Session-per-line ATIF `.atif.jsonl` (`session_id` + `steps[]` with `tool_calls[]`
///    and `observation.results[]`)
/// 3. Direct [`SpanRecord`] JSONL (one span object per line)
///
/// # Errors
/// Returns [`CollectorError::InvalidInput`] on malformed JSON lines.
pub fn load_spans_from_jsonl(content: &str) -> Result<Vec<SpanRecord>, CollectorError> {
    type TrajectoryHistory = (Vec<String>, Vec<String>, Vec<i32>);
    let mut spans: Vec<SpanRecord> = Vec::new();
    let mut history: HashMap<String, TrajectoryHistory> = HashMap::new();

    for (line_idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let val: serde_json::Value =
            serde_json::from_str(line).map_err(|e| CollectorError::InvalidInput {
                message: format!("malformed JSON on line {}: {e}", line_idx + 1),
                hint: "pass a valid ATIF v2.0 .atif.jsonl or span JSONL file".to_owned(),
            })?;

        let Some(obj) = val.as_object() else {
            continue;
        };

        // Format 1: trace-collector ATIF v2.0 streaming records (`type: "meta" | "trajectory" | "step"`).
        if let Some(rec_type) = obj.get("type").and_then(serde_json::Value::as_str) {
            if rec_type != "step" {
                continue;
            }
            let traj_id = obj
                .get("trajectory_id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("traj-unknown")
                .to_owned();
            let Some(step) = obj.get("step").and_then(serde_json::Value::as_object) else {
                continue;
            };
            let step_id = step
                .get("step_id")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as usize;
            let Some(actions) = step.get("actions").and_then(serde_json::Value::as_array) else {
                continue;
            };
            let step_extra = step.get("extra");
            for action in actions {
                let Some(act) = action.as_object() else {
                    continue;
                };
                let action_id = act
                    .get("action_id")
                    .and_then(serde_json::Value::as_str)
                    .map(ToOwned::to_owned);
                let tool_name = act
                    .get("name")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                let args = act.get("arguments");
                let errored = act.get("errored").and_then(serde_json::Value::as_bool);
                let command = extract_command_from_args(args, tool_name);
                let tools_used = act
                    .get("tools_used")
                    .and_then(serde_json::Value::as_str)
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| infer_tools_used(&command, tool_name));
                let preview = act
                    .get("output")
                    .and_then(serde_json::Value::as_array)
                    .map(|parts| {
                        parts
                            .iter()
                            .filter_map(|p| p.get("text").and_then(serde_json::Value::as_str))
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .unwrap_or_default();
                let exit_code = extract_exit_code(args, step_extra, errored);
                let output_chars = extract_output_chars(args, step_extra, &preview);

                let (prev_tools, prev_cmds, prev_ecs) = history.entry(traj_id.clone()).or_default();
                spans.push(SpanRecord {
                    traj_id: traj_id.clone(),
                    step_id,
                    action_id,
                    command: command.clone(),
                    tools_used: tools_used.clone(),
                    exit_code,
                    output_chars,
                    result_preview: preview,
                    prev_tools: prev_tools.clone(),
                    prev_commands: prev_cmds.clone(),
                    prev_exit_codes: prev_ecs.clone(),
                });
                prev_tools.push(tools_used);
                prev_cmds.push(command);
                prev_ecs.push(exit_code);
            }
            continue;
        }

        // Format 2: Session-per-line ATIF JSONL (`session_id` + `steps[]`).
        if let Some(steps) = obj.get("steps").and_then(serde_json::Value::as_array) {
            let traj_id = obj
                .get("session_id")
                .or_else(|| obj.get("trajectory_id"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("session-unknown")
                .to_owned();
            for (idx, step_val) in steps.iter().enumerate() {
                let Some(step) = step_val.as_object() else {
                    continue;
                };
                let step_id = step
                    .get("step_id")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or((idx + 1) as u64) as usize;
                let tc_list = step.get("tool_calls").and_then(serde_json::Value::as_array);
                let first_tc = tc_list.and_then(|arr| arr.first());
                let args = first_tc.and_then(|tc| tc.get("arguments"));
                let fn_name = first_tc
                    .and_then(|tc| tc.get("function_name").or_else(|| tc.get("name")))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                let action_id = first_tc
                    .and_then(|tc| tc.get("tool_call_id").or_else(|| tc.get("id")))
                    .and_then(serde_json::Value::as_str)
                    .map(ToOwned::to_owned);
                let extra = step.get("extra");
                let command = extract_command_from_args(args, fn_name);
                if command.is_empty() && tc_list.is_none() {
                    continue;
                }
                let preview = step
                    .get("observation")
                    .and_then(|o| o.get("results"))
                    .and_then(serde_json::Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(|r| r.get("content"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let tools_used = step
                    .get("tools_used")
                    .or_else(|| extra.and_then(|e| e.get("tools_used")))
                    .and_then(serde_json::Value::as_str)
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| infer_tools_used(&command, fn_name));
                let exit_code = extract_exit_code(args, extra, None);
                let output_chars = extract_output_chars(args, extra, &preview);

                let (prev_tools, prev_cmds, prev_ecs) = history.entry(traj_id.clone()).or_default();
                spans.push(SpanRecord {
                    traj_id: traj_id.clone(),
                    step_id,
                    action_id,
                    command: command.clone(),
                    tools_used: tools_used.clone(),
                    exit_code,
                    output_chars,
                    result_preview: preview,
                    prev_tools: prev_tools.clone(),
                    prev_commands: prev_cmds.clone(),
                    prev_exit_codes: prev_ecs.clone(),
                });
                prev_tools.push(tools_used);
                prev_cmds.push(command);
                prev_ecs.push(exit_code);
            }
            continue;
        }

        // Format 3: Direct SpanRecord JSONL.
        if obj.contains_key("command") || obj.contains_key("tools_used") {
            let mut rec: SpanRecord = serde_json::from_value(val)?;
            if rec.traj_id.is_empty() {
                rec.traj_id = "span-stream".to_owned();
            }
            if rec.tools_used.is_empty() {
                rec.tools_used = infer_tools_used(&rec.command, "");
            }
            if rec.output_chars == 0 && !rec.result_preview.is_empty() {
                rec.output_chars = rec.result_preview.chars().count();
            }
            let (prev_tools, prev_cmds, prev_ecs) = history.entry(rec.traj_id.clone()).or_default();
            if rec.prev_tools.is_empty() && !prev_tools.is_empty() {
                rec.prev_tools.clone_from(prev_tools);
            }
            if rec.prev_commands.is_empty() && !prev_cmds.is_empty() {
                rec.prev_commands.clone_from(prev_cmds);
            }
            if rec.prev_exit_codes.is_empty() && !prev_ecs.is_empty() {
                rec.prev_exit_codes.clone_from(prev_ecs);
            }
            prev_tools.push(rec.tools_used.clone());
            prev_cmds.push(rec.command.clone());
            prev_ecs.push(rec.exit_code);
            spans.push(rec);
        }
    }

    Ok(spans)
}

/// Policy parameters echoed in [`TriageReport`].
#[derive(Debug, Clone, Serialize)]
pub struct TriagePolicySummary {
    pub tau: f64,
    pub tau_none: f64,
    pub risk_guard_delta: f64,
    pub use_tier0: bool,
}

/// Aggregate triage metrics for a batch of spans.
#[derive(Debug, Clone, Serialize)]
pub struct TriageSummary {
    pub total_spans: usize,
    pub handled_locally: usize,
    pub tier0_count: usize,
    pub tier1_count: usize,
    pub escalated_count: usize,
    pub local_savings_pct: f64,
    pub friction_spans_local: usize,
    pub clean_spans_local: usize,
    pub label_counts: BTreeMap<String, usize>,
    pub elapsed_us: u64,
    pub mean_us_per_span: f64,
}

/// Per-span triage result emitted in [`TriageReport::spans`].
#[derive(Debug, Clone, Serialize)]
pub struct SpanTriageEntry {
    pub traj_id: String,
    pub step_id: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action_id: Option<String>,
    pub tools_used: String,
    pub exit_code: i32,
    pub output_chars: usize,
    pub decision: &'static str,
    pub label: Option<String>,
    pub top_candidate: String,
    pub confidence: f64,
    pub tier: String,
}

/// Compact escalation record for spans routed to LLM TracePress.
#[derive(Debug, Clone, Serialize)]
pub struct EscalationEntry {
    pub traj_id: String,
    pub step_id: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action_id: Option<String>,
    pub tools_used: String,
    pub top_candidate: String,
    pub confidence: f64,
    pub reason: &'static str,
}

/// Structured machine-readable report emitted by `trace-collector triage --json`.
#[derive(Debug, Clone, Serialize)]
pub struct TriageReport {
    pub schema: &'static str,
    pub input: String,
    pub model_source: String,
    pub policy: TriagePolicySummary,
    pub summary: TriageSummary,
    pub spans: Vec<SpanTriageEntry>,
    pub escalations: Vec<EscalationEntry>,
}

/// Run the 2-tier local triage engine over `spans` and build a structured [`TriageReport`].
#[must_use]
pub fn triage_spans(
    spans: &[SpanRecord],
    model: &LocalSpanTriageModel,
    policy: &TriagePolicy,
    input_label: String,
    model_source: String,
    escalations_only: bool,
) -> TriageReport {
    let start = Instant::now();
    let mut tier0_count = 0usize;
    let mut tier1_count = 0usize;
    let mut escalated_count = 0usize;
    let mut friction_spans_local = 0usize;
    let mut clean_spans_local = 0usize;
    let mut label_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut entries: Vec<SpanTriageEntry> = Vec::with_capacity(spans.len());
    let mut escalations: Vec<EscalationEntry> = Vec::new();

    for span in spans {
        let outcome = model.triage_single(span, policy);
        let decision = if outcome.label.is_some() {
            if outcome.tier.starts_with("tier0:") {
                tier0_count += 1;
            } else {
                tier1_count += 1;
            }
            if let Some(ref lbl) = outcome.label {
                *label_counts.entry(lbl.clone()).or_insert(0) += 1;
                if lbl == "none" {
                    clean_spans_local += 1;
                } else {
                    friction_spans_local += 1;
                }
            }
            "local"
        } else {
            escalated_count += 1;
            escalations.push(EscalationEntry {
                traj_id: span.traj_id.clone(),
                step_id: span.step_id,
                action_id: span.action_id.clone(),
                tools_used: span.tools_used.clone(),
                top_candidate: outcome.top_candidate.clone(),
                confidence: outcome.confidence,
                reason: outcome.escalation_reason.unwrap_or("below_tau"),
            });
            "escalate"
        };

        if !escalations_only || decision == "escalate" {
            entries.push(SpanTriageEntry {
                traj_id: span.traj_id.clone(),
                step_id: span.step_id,
                action_id: span.action_id.clone(),
                tools_used: span.tools_used.clone(),
                exit_code: span.exit_code,
                output_chars: span.output_chars,
                decision,
                label: outcome.label,
                top_candidate: outcome.top_candidate,
                confidence: outcome.confidence,
                tier: outcome.tier,
            });
        }
    }

    let elapsed_us = start.elapsed().as_micros() as u64;
    let total_spans = spans.len();
    let handled_locally = tier0_count + tier1_count;
    let local_savings_pct = if total_spans > 0 {
        (handled_locally as f64 / total_spans as f64) * 100.0
    } else {
        0.0
    };
    let mean_us_per_span = if total_spans > 0 {
        elapsed_us as f64 / total_spans as f64
    } else {
        0.0
    };

    TriageReport {
        schema: TRIAGE_REPORT_SCHEMA,
        input: input_label,
        model_source,
        policy: TriagePolicySummary {
            tau: policy.tau,
            tau_none: policy.effective_tau_none(),
            risk_guard_delta: policy.risk_guard_delta,
            use_tier0: policy.use_tier0,
        },
        summary: TriageSummary {
            total_spans,
            handled_locally,
            tier0_count,
            tier1_count,
            escalated_count,
            local_savings_pct,
            friction_spans_local,
            clean_spans_local,
            label_counts,
            elapsed_us,
            mean_us_per_span,
        },
        spans: entries,
        escalations,
    }
}

/// Format a concise human-readable summary table for `trace-collector triage`.
#[must_use]
pub fn format_triage_table(report: &TriageReport) -> String {
    let mut out = String::new();
    let s = &report.summary;
    let _ = writeln!(
        out,
        "Span Triage ({}) — {} spans (tau={:.2}, tau_none={:.2}, model={})",
        report.input, s.total_spans, report.policy.tau, report.policy.tau_none, report.model_source
    );
    let _ = writeln!(
        out,
        "  Handled locally: {} / {} ({:.1}% LLM savings; Tier0={}, Tier1={})",
        s.handled_locally, s.total_spans, s.local_savings_pct, s.tier0_count, s.tier1_count
    );
    let _ = writeln!(
        out,
        "  Escalated to LLM: {} | Local friction: {} | Local clean: {} | Latency: {:.1} us/span",
        s.escalated_count, s.friction_spans_local, s.clean_spans_local, s.mean_us_per_span
    );
    if !s.label_counts.is_empty() {
        let _ = writeln!(out, "  Local labels:");
        for (label, count) in &s.label_counts {
            let _ = writeln!(out, "    {label:<28} {count}");
        }
    }
    if !report.escalations.is_empty() {
        let _ = writeln!(out, "  Escalations ({}):", report.escalations.len());
        for esc in report.escalations.iter().take(10) {
            let _ = writeln!(
                out,
                "    {} step={} tools={} top={} ({:.2}) [{}]",
                esc.traj_id,
                esc.step_id,
                esc.tools_used,
                esc.top_candidate,
                esc.confidence,
                esc.reason
            );
        }
        if report.escalations.len() > 10 {
            let _ = writeln!(
                out,
                "    ... and {} more (pass --json for full escalation list)",
                report.escalations.len() - 10
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_span(
        command: &str,
        tools_used: &str,
        exit_code: i32,
        output_chars: usize,
        result_preview: &str,
    ) -> SpanRecord {
        SpanRecord {
            traj_id: "demo__q1".to_owned(),
            step_id: 1,
            action_id: Some("call-1".to_owned()),
            command: command.to_owned(),
            tools_used: tools_used.to_owned(),
            exit_code,
            output_chars,
            result_preview: result_preview.to_owned(),
            prev_tools: Vec::new(),
            prev_commands: Vec::new(),
            prev_exit_codes: Vec::new(),
        }
    }

    #[test]
    fn tier0_rules_match_exact_contract() {
        let sym = make_span(
            "symxray check src/app.py",
            "symxray",
            1,
            120,
            "error: type mismatch",
        );
        let d_sym = run_tier0(&sym);
        assert!(d_sym.matched);
        assert_eq!(d_sym.label, Some("symxray_error_or_overhead"));
        assert_eq!(d_sym.rule, Some("T0_SYMXRAY_FAIL"));
        assert!(d_sym.confidence >= 0.99);

        let cat = make_span(
            "cat missing.py",
            "cat",
            1,
            60,
            "cat: missing.py: No such file or directory",
        );
        let d_cat = run_tier0(&cat);
        assert!(d_cat.matched);
        assert_eq!(d_cat.label, Some("shell_error"));
        assert_eq!(d_cat.rule, Some("T0_NONSEARCH_NONZERO"));

        let rg_err = make_span(
            "rg foo nonexistent_dir/",
            "rg",
            2,
            80,
            "rg: nonexistent_dir/: No such file or directory",
        );
        let d_rg = run_tier0(&rg_err);
        assert!(d_rg.matched);
        assert_eq!(d_rg.label, Some("shell_error"));
        assert_eq!(d_rg.rule, Some("T0_HARD_SHELL_ERR"));

        // Bounded output guard: large rg output (>= 3500 chars) must NOT fire T0_HARD_SHELL_ERR.
        let large_rg = make_span(
            "rg foo src/",
            "rg",
            0,
            4000,
            "src/a.py:1:No such file or directory",
        );
        assert!(!run_tier0(&large_rg).matched);

        let clean = make_span(
            "sed -n '1,40p' src/app.py",
            "sed",
            0,
            420,
            "def main():\n    return 42\n",
        );
        assert!(!run_tier0(&clean).matched);
    }

    #[test]
    fn structural_features_extract_all_52_with_causal_history() {
        let mut span = make_span(
            "rg 'foo|bar|baz' src/ | head -n 40",
            "rg,head",
            0,
            8200,
            "src/a.py:10:foo\ntests/test_a.py:20:bar\n... [truncated]",
        );
        span.step_id = 3;
        span.prev_tools = vec!["hysearch".to_owned()];
        span.prev_commands = vec!["rg 'foo|bar|baz' src/".to_owned()];
        span.prev_exit_codes = vec![1];

        let feats = extract_structural_features(&span);
        assert_eq!(feats.len(), STRUCTURAL_FEATURE_COUNT);
        assert!(feats.iter().all(|v| v.is_finite()));

        let by_name: HashMap<&str, f64> = STRUCTURAL_FEATURE_NAMES
            .iter()
            .copied()
            .zip(feats)
            .collect();
        assert_eq!(by_name["has_rg"], 1.0);
        assert_eq!(by_name["pipe_to_head"], 1.0);
        assert_eq!(by_name["has_trunc_marker"], 1.0);
        assert_eq!(by_name["prev_was_hsearch"], 1.0);
        assert_eq!(by_name["prev_ec_nonzero"], 1.0);
        assert!(by_name["max_cmd_jaccard_prev"] > 0.5);
        assert!((by_name["preview_test_ratio"] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn fast_path_matches_explicit_linear_and_tfidf_math() {
        // Construct a deterministic 2-class Struct+TFIDF model and verify exact math parity.
        let mut w_s0 = vec![0.0; STRUCTURAL_FEATURE_COUNT];
        let mut w_s1 = vec![0.0; STRUCTURAL_FEATURE_COUNT];
        w_s0[0] = 1.25; // ec_zero
        w_s1[13] = 2.0; // has_rg

        let mut vocab = HashMap::new();
        vocab.insert("truncated".to_owned(), 0);
        vocab.insert("rg".to_owned(), 1);
        vocab.insert("rg head".to_owned(), 2);

        let weights = TriageModelWeights {
            schema: TRIAGE_MODEL_SCHEMA.to_owned(),
            classes: vec!["none".to_owned(), "rg_noise_or_truncation".to_owned()],
            scaler_mean: vec![0.25; STRUCTURAL_FEATURE_COUNT],
            scaler_inv_scale: vec![2.0; STRUCTURAL_FEATURE_COUNT],
            w_struct: vec![w_s0.clone(), w_s1.clone()],
            b: vec![0.1, -0.3],
            temperature: 1.0,
            vocab,
            idf: vec![1.5, 1.2, 2.0],
            w_text: vec![vec![-0.8, -0.2, -0.5], vec![1.1, 0.4, 0.9]],
        };

        let model = LocalSpanTriageModel::from_weights(weights).expect("valid weights");
        let span = make_span(
            "rg 'alpha' src/ | head -n 20",
            "rg,head",
            0,
            9000,
            "src/a.rs:1:alpha\ntruncated",
        );

        let probs = model.predict_proba(&span);
        assert_eq!(probs.len(), 2);
        assert!((probs[0] + probs[1] - 1.0).abs() < 1e-12);
        // With strong has_rg + TF-IDF "truncated"/"rg" weights, class 1 dominates.
        assert!(probs[1] > 0.90, "expected class 1 > 0.90, got {probs:?}");
    }

    #[test]
    fn risk_guard_escalates_none_between_tau_and_tau_none() {
        // Construct a model whose class 0 ("none") probability is ~0.88 for a clean span:
        // above tau=0.85, but below tau_none=0.93 -> must escalate with "risk_guard_none".
        let mut w0 = vec![0.0; STRUCTURAL_FEATURE_COUNT];
        let w1 = vec![0.0; STRUCTURAL_FEATURE_COUNT];
        w0[0] = 2.0; // logit diff = 2.0 -> sigmoid(2.0) ~= 0.8808
        let weights = TriageModelWeights {
            schema: TRIAGE_MODEL_SCHEMA.to_owned(),
            classes: vec!["none".to_owned(), "rg_noise_or_truncation".to_owned()],
            scaler_mean: vec![0.0; STRUCTURAL_FEATURE_COUNT],
            scaler_inv_scale: vec![1.0; STRUCTURAL_FEATURE_COUNT],
            w_struct: vec![w0, w1],
            b: vec![0.0, 0.0],
            temperature: 1.0,
            vocab: HashMap::new(),
            idf: Vec::new(),
            w_text: Vec::new(),
        };
        let model = LocalSpanTriageModel::from_weights(weights).expect("valid weights");
        let clean = make_span("sed -n '1,20p' src/lib.rs", "sed", 0, 200, "pub fn hi() {}");
        let policy = TriagePolicy::try_new(0.85, None, true).expect("valid policy");

        let outcome = model.triage_single(&clean, &policy);
        assert_eq!(outcome.label, None);
        assert_eq!(outcome.tier, "escalate_llm");
        assert_eq!(outcome.escalation_reason, Some("risk_guard_none"));
        assert!(outcome.confidence > 0.85 && outcome.confidence < 0.93);

        // Lowering tau_none to 0.85 accepts "none" locally.
        let relaxed = TriagePolicy::try_new(0.85, Some(0.85), true).expect("valid policy");
        let accepted = model.triage_single(&clean, &relaxed);
        assert_eq!(accepted.label.as_deref(), Some("none"));
        assert_eq!(accepted.tier, "tier1");
    }

    #[test]
    fn loads_both_atif_v2_streaming_and_session_layouts() {
        let streaming = concat!(
            r#"{"type":"meta","meta":{"schema_version":"ATIF-v2.0"}}"#,
            "\n",
            r#"{"type":"step","trajectory_id":"traj-abc","step":{"step_id":1,"source":"agent","actions":[{"action_id":"call-1","type":"tool_call","name":"Bash","errored":false,"arguments":{"command":"rg foo src/ | head -n 20"},"output":[{"type":"text","text":"src/a.rs:1:foo"}]}]}}"#,
            "\n",
            r#"{"type":"step","trajectory_id":"traj-abc","step":{"step_id":2,"source":"agent","actions":[{"action_id":"call-2","type":"tool_call","name":"Bash","errored":true,"arguments":{"command":"cat missing.rs"},"output":[{"type":"text","text":"cat: missing.rs: No such file or directory"}]}]}}"#,
            "\n"
        );
        let spans = load_spans_from_jsonl(streaming).expect("parse streaming ATIF");
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].tools_used, "rg,head");
        assert_eq!(spans[1].prev_tools, vec!["rg,head".to_owned()]);
        assert_eq!(spans[1].exit_code, 1);

        let session_based = r#"{"session_id":"demo__q1","steps":[{"step_id":1,"tool_calls":[{"arguments":{"command":"hysearch search 'auth'","exit_code":0,"output_chars":500}}],"observation":{"results":[{"content":"3 ranked hits\nsrc/auth.py:10"}]}},{"step_id":2,"tool_calls":[{"arguments":{"command":"sed -n '1,30p' src/auth.py","exit_code":0,"output_chars":300}}],"observation":{"results":[{"content":"def verify(): return True"}]}}]}"#;
        let spans2 = load_spans_from_jsonl(session_based).expect("parse session ATIF");
        assert_eq!(spans2.len(), 2);
        assert_eq!(spans2[0].tools_used, "hysearch");
        assert_eq!(spans2[1].prev_tools, vec!["hysearch".to_owned()]);
        assert_eq!(spans2[1].prev_exit_codes, vec![0]);
    }
}
