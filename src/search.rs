//! Stateless, zero-database, privacy-first search across local coding-agent sessions.
//!
//! Design invariants:
//! - **Zero persistence / zero daemon**: reads allowed harness files directly on the fly.
//! - **Fail-closed `--allow-root` isolation (header + mid-file drift)**: inspects header lines
//!   first and never reads the body of out-of-root JSONL files; on candidate bodies, enforces
//!   mid-file `cwd`/workspace drift checks with an O(1) cached `"cwd"` byte-slice fast path
//!   and a Unicode-escape (`\u`) fallback so escaped keys like `"\u0063wd"` cannot bypass.
//!   SQLite harnesses (`hermes`, `opencode`) are opened strictly read-only with per-row
//!   `allow_roots` enforcement.
//! - **Stage-0 raw-byte pushdown + parallelism + reusable worker buffers**: scans in-root JSONL
//!   bodies using SIMD-backed `regex::bytes::Regex` across scoped threads (`std::thread::scope`)
//!   with per-worker reusable `Vec<u8>` buffers, whole-file `next_q_hit` offset jumping, and
//!   zero-false-negative pushdown prefilters for `--has-tool-errors`, `--ended-on-tool-error`,
//!   and `--stop-reason`.
//! - **Opaque ciphertext exclusion**: hits inside `encrypted_content`, `encrypted_reasoning`,
//!   `thoughtSignature`, or thinking/reasoning `signature` values never count as query matches,
//!   while preserving original raw-line key ordering and whitespace.
//! - **Zero raw trace leakage & anti-oracle reporting**: stdout reports ONLY safe metadata
//!   (with sanitized identifiers and stripped control characters), match counts, fixed-allowlist
//!   role counts (`user`, `assistant`, `tool`, `system`, `other`), and [`SessionSignals`].
//!   Post-Stage-0 mid-file drift collapses into `prefiltered_out` so `skipped_outside_roots`
//!   never exposes a boolean content oracle on drifted sessions.

use crate::atif::{infer_role, is_pure_tool_result_record};
use crate::discover::{DiscoverOptions, Harness, detect_harness_from_value};
use crate::error::CollectorError;
use crate::harnesses::{antigravity, hermes, opencode, pi};
use crate::outcome::{SessionSignals, SignalCounter};
use crate::provenance::AllowRoots;
use clap::ValueEnum;
use regex::bytes::{Match, Regex, RegexBuilder};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Schema identifier emitted in `trace-collector search --json`.
pub const SEARCH_RESULTS_SCHEMA: &str = "search-results/v1";

/// Maximum file size (in bytes) read into a worker's reusable contiguous buffer for
/// in-memory SIMD prefiltering + parsing. Larger files stream in bounded 256 KiB chunks.
const IN_MEMORY_SCAN_LIMIT_BYTES: u64 = 64 * 1024 * 1024;

/// Initial read size for header-only `--allow-root` verification (fits most small files
/// in a single syscall while keeping rejected out-of-root file reads bounded).
const HEADER_READ_CHUNK_BYTES: usize = 64 * 1024;

/// Chunk size used when streaming raw-byte prefiltering on files larger than 64 MiB.
const STREAM_PREFILTER_CHUNK_BYTES: usize = 256 * 1024;

/// CLI harness filter values for `trace-collector search --harness`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum HarnessFilter {
    #[value(name = "claude-code")]
    ClaudeCode,
    #[value(name = "codex")]
    Codex,
    #[value(name = "pi")]
    Pi,
    #[value(name = "hermes")]
    Hermes,
    #[value(name = "antigravity")]
    Antigravity,
    #[value(name = "opencode")]
    #[serde(rename = "opencode")]
    OpenCode,
}

impl HarnessFilter {
    /// Convert into the canonical [`Harness`] dialect.
    #[must_use]
    pub const fn to_harness(self) -> Harness {
        match self {
            Self::ClaudeCode => Harness::ClaudeCode,
            Self::Codex => Harness::Codex,
            Self::Pi => Harness::Pi,
            Self::Hermes => Harness::Hermes,
            Self::Antigravity => Harness::Antigravity,
            Self::OpenCode => Harness::OpenCode,
        }
    }
}

/// CLI origin filter values for `trace-collector search --origin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
pub enum OriginFilter {
    #[value(name = "main")]
    Main,
    #[value(name = "subagent")]
    Subagent,
    #[value(name = "automatic_review", alias = "automatic-review")]
    AutomaticReview,
    #[value(name = "unknown")]
    Unknown,
    #[value(name = "all")]
    All,
}

impl OriginFilter {
    #[must_use]
    fn matches(self, origin: Option<&str>) -> bool {
        match self {
            Self::All => true,
            Self::Main => origin == Some("main"),
            Self::Subagent => origin == Some("subagent"),
            Self::AutomaticReview => origin == Some("automatic_review"),
            Self::Unknown => origin.is_none(),
        }
    }
}

/// CLI stop-reason filter values (ATIF v2.0 vocabulary) for `--stop-reason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
pub enum StopReasonFilter {
    #[value(name = "completed")]
    Completed,
    #[value(name = "tools")]
    Tools,
    #[value(name = "max_tokens", alias = "max-tokens")]
    MaxTokens,
    #[value(name = "context_limit", alias = "context-limit")]
    ContextLimit,
    #[value(name = "refused")]
    Refused,
    #[value(name = "cancelled", alias = "canceled")]
    Cancelled,
    #[value(name = "timed_out", alias = "timed-out")]
    TimedOut,
    #[value(name = "errored")]
    Errored,
}

impl StopReasonFilter {
    /// Canonical ATIF v2.0 `last_stop_reason` string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Tools => "tools",
            Self::MaxTokens => "max_tokens",
            Self::ContextLimit => "context_limit",
            Self::Refused => "refused",
            Self::Cancelled => "cancelled",
            Self::TimedOut => "timed_out",
            Self::Errored => "errored",
        }
    }

    /// Zero-false-negative Stage-0 raw-byte token fragments matching every native encoding
    /// in [`crate::outcome::stop_reason`]. Omits leading quote+whitespace prefixes so
    /// `regex::bytes` keeps its SIMD Teddy multi-literal prefilter while naturally matching
    /// any JSON-escaped whitespace (`\n`, `\r`, `\t`, `\u0020`) surrounding the token.
    #[must_use]
    const fn pushdown_fragments(self) -> &'static [&'static str] {
        match self {
            Self::Completed => &[
                r#"(?i:end_turn|stop_sequence|completed|task_complete|task_completed|turn_complete|turn_completed)"#,
                r#""(?:\s|\\[nrt]|\\u00[0-2][0-9a-fA-F])*(?i:stop)(?:\s|\\[nrt]|\\u00[0-2][0-9a-fA-F])*""#,
            ],
            Self::Tools => &[r#"(?i:tool_use|tooluse|tool_calls|tool-calls|tools)"#],
            Self::MaxTokens => &[r#"(?i:max_tokens|max_output_tokens|length)"#],
            Self::ContextLimit => {
                &[r#"(?i:model_context_window_exceeded|context_length_exceeded)"#]
            }
            Self::Refused => &[r#"(?i:refusal|refused|content_filter|content-filter)"#],
            Self::Cancelled => &[r#"(?i:turn_aborted|aborted|cancelled|canceled|interrupted)"#],
            Self::TimedOut => &[r#"(?i:timeout|timed_out)"#],
            Self::Errored => &[r#""isApiErrorMessage"\s*:\s*true"#, r#"(?i:error|errored)"#],
        }
    }
}

/// Result sort ordering for `trace-collector search --sort`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SearchSort {
    /// Match count desc (when query is provided), otherwise recency desc; ties break by tool errors desc and path asc.
    #[default]
    Auto,
    /// Match count desc, then tool errors desc, then recency desc.
    Matches,
    /// Most recently modified sessions first.
    Recent,
    /// Highest tool error count first, then match count desc, then recency desc.
    Errors,
}

/// Configuration for [`search_sessions`].
#[derive(Debug, Clone, Default)]
pub struct SearchOptions {
    pub discover: DiscoverOptions,
    pub query: Option<String>,
    pub regex: bool,
    pub ignore_case: bool,
    pub harnesses: Vec<HarnessFilter>,
    pub origins: Vec<OriginFilter>,
    pub coding_only: bool,
    pub has_tool_errors: bool,
    pub ended_on_tool_error: bool,
    pub stop_reasons: Vec<StopReasonFilter>,
    pub min_user_turns: Option<usize>,
    pub since_unix_secs: Option<u64>,
    pub limit: Option<usize>,
    pub sort: SearchSort,
}

impl SearchOptions {
    #[must_use]
    fn includes_harness(&self, harness: Harness) -> bool {
        self.harnesses.is_empty() || self.harnesses.iter().any(|h| h.to_harness() == harness)
    }

    #[must_use]
    fn matches_origin(&self, origin: Option<&str>) -> bool {
        if self.coding_only && origin == Some("automatic_review") {
            return false;
        }
        if self.origins.is_empty() || self.origins.contains(&OriginFilter::All) {
            return true;
        }
        self.origins.iter().any(|f| f.matches(origin))
    }

    #[must_use]
    fn matches_signals(&self, signals: &SessionSignals) -> bool {
        if !self.matches_origin(signals.origin) {
            return false;
        }
        if self.has_tool_errors && signals.tool_errors == 0 {
            return false;
        }
        if self.ended_on_tool_error && signals.last_tool_errored != Some(true) {
            return false;
        }
        if !self.stop_reasons.is_empty() {
            let Some(actual) = signals.last_stop_reason else {
                return false;
            };
            if !self.stop_reasons.iter().any(|r| r.as_str() == actual) {
                return false;
            }
        }
        if let Some(min_turns) = self.min_user_turns
            && signals.user_turns < min_turns
        {
            return false;
        }
        true
    }
}

/// Privacy-safe metadata and counted match facts for one matching session.
///
/// Never carries raw trace text, snippets, matched substrings, or unrecognized native strings.
#[derive(Debug, Clone, Serialize)]
pub struct SearchHit {
    pub harness: Harness,
    pub path: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub cwd: PathBuf,
    pub size_bytes: u64,
    pub record_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modified_unix_secs: Option<u64>,
    pub cwd_ignored_by_rules: bool,
    /// Total non-overlapping query matches across the session (`0` when no query was given).
    pub match_count: usize,
    /// Number of JSONL records with at least one query match (`0` when no query was given).
    pub matched_records: usize,
    /// Count of matched records per fixed allowlisted role (`user`, `assistant`, `tool`, `system`, `other`).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub matched_roles: BTreeMap<String, usize>,
    /// Counted outcome signals for the session.
    pub signals: SessionSignals,
}

/// Aggregate stateless search report emitted by [`search_sessions`].
#[derive(Debug, Clone, Serialize)]
pub struct SearchReport {
    pub schema: &'static str,
    pub allow_roots: Vec<PathBuf>,
    pub query_mode: &'static str,
    pub ignore_case: bool,
    pub scanned_sessions: usize,
    pub skipped_outside_roots: usize,
    pub skipped_before_since: usize,
    pub prefiltered_out: usize,
    pub total_matches: usize,
    pub truncated: bool,
    pub hits: Vec<SearchHit>,
}

/// Compiled Stage-0 raw-byte pushdown filters shared read-only across worker threads.
struct Stage0Prefilters {
    query: Option<Regex>,
    tool_error: Option<&'static Regex>,
    stop_reason: Option<Regex>,
}

impl Stage0Prefilters {
    fn build(opts: &SearchOptions) -> Result<(Self, &'static str), CollectorError> {
        let (query, query_mode) =
            build_matcher(opts.query.as_deref(), opts.regex, opts.ignore_case)?;
        let tool_error = if opts.has_tool_errors || opts.ended_on_tool_error {
            Some(tool_error_pushdown_re())
        } else {
            None
        };
        let stop_reason = build_stop_reason_pushdown_re(&opts.stop_reasons);
        Ok((
            Self {
                query,
                tool_error,
                stop_reason,
            },
            query_mode,
        ))
    }

    #[must_use]
    fn has_any(&self) -> bool {
        self.query.is_some() || self.tool_error.is_some() || self.stop_reason.is_some()
    }
}

/// Static regex matching every raw-byte token that can cause [`crate::outcome::SignalCounter`]
/// to record a tool error (`tool_errors > 0` or `last_tool_errored == Some(true)`).
///
/// Covers Claude Code (`is_error: true`), Pi (`isError: true`), OpenCode (`status: "error"`),
/// Codex (`exit_code != 0`, `success: false`, `Process exited with code N`, `Exit code: N`,
/// `Script failed`), escaped JSON-in-string whitespace (`\n`, `\r`, `\t`, `\u0000..\u002F`),
/// and `\uXXXX`-escaped ASCII letters/non-zero digits (excluding ANSI `\u001b`).
fn tool_error_pushdown_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        RegexBuilder::new(
            r#""is_error"\s*:\s*true|"isError"\s*:\s*true|"status"\s*:\s*"error"|exit_code\\*"(?:\s|\\[nrt])*:(?:\s|\\[nrt])*-?[1-9]|success\\*"(?:\s|\\[nrt])*:(?:\s|\\[nrt])*false|(?i:process exited with code|exit code:)(?:\s|\\[nrt]|\\u00[0-2][0-9a-fA-F])*[+-]?0*[1-9]|Script failed|\\u00(?:3[1-9]|[4-7][0-9a-fA-F])"#,
        )
        .unicode(false)
        .build()
        .expect("static tool-error pushdown regex is valid")
    })
}

fn build_stop_reason_pushdown_re(reasons: &[StopReasonFilter]) -> Option<Regex> {
    if reasons.is_empty() {
        return None;
    }
    let mut parts: Vec<&'static str> = Vec::new();
    for r in reasons {
        for frag in r.pushdown_fragments() {
            if !parts.contains(frag) {
                parts.push(frag);
            }
        }
    }
    // Fallback for `\uXXXX`-escaped ASCII letters so escaped stop reasons never false-negative
    // (excludes ANSI `\u001b`).
    parts.push(r#"\\u00[4-7][0-9a-fA-F]"#);
    let pattern = parts.join("|");
    RegexBuilder::new(&pattern).unicode(false).build().ok()
}

/// Static regex matching every JSON key that [`crate::redactor::extract_all_workspace_paths`]
/// inspects for `--allow-root` containment.
fn workspace_key_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        RegexBuilder::new(
            r#""(?:cwd|working_directory|workspace(?:_(?:dir|path|root|roots|uri|uris)|s)?|active_workspaces|project_(?:root|dir|path)|directory|worktree|repo_root|sandboxes|root|session)"\s*:"#,
        )
        .unicode(false)
        .build()
        .expect("static workspace key regex is valid")
    })
}

/// Static regex extracting a single `"cwd": "<value>"` raw JSON key-value byte slice for O(1) caching.
fn cwd_field_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        RegexBuilder::new(r#""cwd"\s*:\s*"(?:[^"\\]|\\.)*""#)
            .unicode(false)
            .build()
            .expect("static cwd field regex is valid")
    })
}

/// Static regex matching opaque ciphertext / signature field names whose values must be
/// excluded from query hit counts.
fn opaque_key_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        RegexBuilder::new(
            r#""(?:encrypted_content|encrypted_reasoning|thoughtSignature|thought_signature|thinking_signature|thinkingSignature|signature)""#,
        )
        .unicode(false)
        .build()
        .expect("static opaque key regex is valid")
    })
}

#[inline]
fn has_unicode_escape(line: &[u8]) -> bool {
    line.windows(2).any(|w| w == b"\\u")
}

/// Parse a `--since` filter specification (`<N>m`, `<N>h`, `<N>d`, `<N>w`, `YYYY-MM-DD`,
/// or `YYYY-MM-DDTHH:MM:SS[.<frac>](Z|[+-]HH:MM)`) into a Unix timestamp in seconds.
///
/// # Errors
/// Returns [`CollectorError::InvalidInput`] if `spec` is malformed or represents an invalid date.
pub fn parse_since_spec(spec: &str, now_unix_secs: u64) -> Result<u64, CollectorError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(invalid_since_error(spec));
    }

    // Relative duration: <N>m, <N>h, <N>d, <N>w
    if let Some(unit) = trimmed.chars().last()
        && unit.is_ascii_alphabetic()
        && !trimmed.contains('-')
    {
        let num_str = &trimmed[..trimmed.len() - 1];
        let amount: u64 = num_str.parse().map_err(|_| invalid_since_error(spec))?;
        let secs_per_unit: u64 = match unit.to_ascii_lowercase() {
            'm' => 60,
            'h' => 3_600,
            'd' => 86_400,
            'w' => 7 * 86_400,
            _ => return Err(invalid_since_error(spec)),
        };
        let delta = amount
            .checked_mul(secs_per_unit)
            .ok_or_else(|| invalid_since_error(spec))?;
        return Ok(now_unix_secs.saturating_sub(delta));
    }

    // Absolute date or RFC3339/ISO-8601 timestamp
    parse_iso_utc_timestamp(trimmed).ok_or_else(|| invalid_since_error(spec))
}

/// Parse a `--since` specification relative to the current system clock.
///
/// # Errors
/// Returns [`CollectorError::InvalidInput`] if `spec` is malformed.
pub fn parse_since_now(spec: &str) -> Result<u64, CollectorError> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    parse_since_spec(spec, now)
}

fn invalid_since_error(spec: &str) -> CollectorError {
    CollectorError::InvalidInput {
        message: format!("invalid --since value `{spec}`"),
        hint: "use a relative duration like `30m`, `12h`, `7d`, `2w` or a date like `2026-01-15` or `2026-01-15T12:00:00Z`"
            .to_owned(),
    }
}

/// Convert an ISO-8601 / RFC3339 timestamp (`YYYY-MM-DD`, `YYYY-MM-DDTHH:MM:SSZ`,
/// `YYYY-MM-DD HH:MM:SS.123+02:00`, etc.) into UTC Unix epoch seconds.
fn parse_iso_utc_timestamp(s: &str) -> Option<u64> {
    let (date_part, time_part) = match s.find(['T', 't', ' ']) {
        Some(idx) => (&s[..idx], Some(&s[idx + 1..])),
        None => (s, None),
    };
    let mut date_parts = date_part.split('-');
    let year_s = date_parts.next()?;
    let month_s = date_parts.next()?;
    let day_s = date_parts.next()?;
    if date_parts.next().is_some() || year_s.len() != 4 || month_s.len() != 2 || day_s.len() != 2 {
        return None;
    }
    let year: i64 = year_s.parse().ok()?;
    let month: u32 = month_s.parse().ok()?;
    let day: u32 = day_s.parse().ok()?;
    if year < 1970 || !(1..=12).contains(&month) {
        return None;
    }
    let max_day = days_in_month(year, month);
    if day == 0 || day > max_day {
        return None;
    }
    let days = i128::from(days_from_civil(year, month, day));
    let mut total_secs: i128 = days.checked_mul(86_400)?;

    if let Some(raw_time) = time_part {
        if raw_time.is_empty() {
            return None;
        }
        // Parse trailing timezone designator: `Z`, `z`, `+HH:MM`, `-HH:MM`, `+HHMM`, or `-HHMM`.
        let (time_body, tz_offset_secs): (&str, i128) =
            if let Some(stripped) = raw_time.strip_suffix(['Z', 'z']) {
                (stripped, 0)
            } else if let Some(tz_pos) = raw_time.rfind(['+', '-']) {
                let sign: i128 = if raw_time.as_bytes()[tz_pos] == b'+' {
                    1
                } else {
                    -1
                };
                let tz_str = &raw_time[tz_pos + 1..];
                let (tz_h_s, tz_m_s) = match tz_str.split_once(':') {
                    Some((h, m)) => (h, m),
                    None if tz_str.len() == 4 => (&tz_str[..2], &tz_str[2..]),
                    None => return None,
                };
                if tz_h_s.len() != 2 || tz_m_s.len() != 2 {
                    return None;
                }
                let tz_h: i128 = tz_h_s.parse().ok()?;
                let tz_m: i128 = tz_m_s.parse().ok()?;
                if tz_h >= 24 || tz_m >= 60 {
                    return None;
                }
                (&raw_time[..tz_pos], sign * (tz_h * 3_600 + tz_m * 60))
            } else {
                (raw_time, 0)
            };

        // Strictly validate optional fractional seconds (`HH:MM:SS.123456`).
        let time_core = match time_body.split_once('.') {
            Some((core, frac)) => {
                if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                core
            }
            None => time_body,
        };

        let mut t_parts = time_core.split(':');
        let hour_s = t_parts.next()?;
        let minute_s = t_parts.next()?;
        let second_s = t_parts.next()?;
        if t_parts.next().is_some()
            || hour_s.len() != 2
            || minute_s.len() != 2
            || second_s.len() != 2
        {
            return None;
        }
        let hour: i128 = hour_s.parse().ok()?;
        let minute: i128 = minute_s.parse().ok()?;
        let second: i128 = second_s.parse().ok()?;
        if hour >= 24 || minute >= 60 || second >= 60 {
            return None;
        }
        total_secs = total_secs
            .checked_add(hour * 3_600 + minute * 60 + second)?
            .checked_sub(tz_offset_secs)?;
    }

    u64::try_from(total_secs).ok()
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Howard Hinnant's exact civil-date to days-since-1970-01-01 conversion.
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = i64::from(month);
    let d = i64::from(day);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Build the compiled raw-byte SIMD regex matcher for a query.
fn build_matcher(
    query: Option<&str>,
    is_regex: bool,
    ignore_case: bool,
) -> Result<(Option<Regex>, &'static str), CollectorError> {
    let Some(raw) = query else {
        return Ok((None, "none"));
    };
    if raw.is_empty() {
        return Err(CollectorError::InvalidInput {
            message: "search query must not be empty".to_owned(),
            hint:
                "provide a non-empty query string or omit it to filter purely by metadata/signals"
                    .to_owned(),
        });
    }
    let (pattern, mode) = if is_regex {
        (raw.to_owned(), "regex")
    } else {
        (regex::escape(raw), "literal")
    };
    let mut builder = RegexBuilder::new(&pattern);
    builder.case_insensitive(ignore_case);
    if is_regex {
        // Make `^` and `$` align with JSONL line boundaries during whole-file `find_at` jumps.
        builder.multi_line(true).crlf(true);
    } else if raw.is_ascii() {
        // Keep pure ASCII literal searches in ASCII byte mode so `regex::bytes` uses its
        // fastest SIMD prefilters without Unicode case-folding overhead.
        builder.unicode(false);
    }
    let compiled = builder.build().map_err(|e| CollectorError::InvalidInput {
        message: format!("invalid search pattern: {e}"),
        hint: "fix the regex syntax or omit --regex for a literal substring search".to_owned(),
    })?;
    Ok((Some(compiled), mode))
}

/// Execute a stateless, parallel, privacy-first search across all allowed sessions.
///
/// # Errors
/// Returns [`CollectorError`] on invalid regex/query input, invalid `--allow-root`,
/// symlinked/corrupt Antigravity or SQLite databases, or worker thread failure.
/// Missing default directories/DBs are skipped.
pub fn search_sessions(
    allow_roots: &AllowRoots,
    opts: &SearchOptions,
) -> Result<SearchReport, CollectorError> {
    let (prefilters, query_mode) = Stage0Prefilters::build(opts)?;

    // 1. Collect JSONL candidates only for requested harnesses.
    let mut jsonl_candidates: Vec<(Harness, PathBuf)> = Vec::new();
    if opts.includes_harness(Harness::ClaudeCode)
        && let Some(dir) = &opts.discover.claude_dir
        && dir.is_dir()
    {
        collect_jsonl_no_symlinks(dir, Harness::ClaudeCode, &mut jsonl_candidates);
    }
    if opts.includes_harness(Harness::Codex)
        && let Some(dir) = &opts.discover.codex_dir
        && dir.is_dir()
    {
        collect_jsonl_no_symlinks(dir, Harness::Codex, &mut jsonl_candidates);
    }
    if opts.includes_harness(Harness::Pi)
        && let Some(dir) = &opts.discover.pi_dir
        && dir.is_dir()
    {
        collect_jsonl_no_symlinks(dir, Harness::Pi, &mut jsonl_candidates);
    }
    let ag_summaries: HashMap<String, Vec<PathBuf>> = if opts.includes_harness(Harness::Antigravity)
        && let Some(dir) = &opts.discover.antigravity_dir
        && dir.is_dir()
    {
        // Fail closed if `conversation_summaries.db` exists on disk (e.g. symlink/corrupt/locked).
        let map = antigravity::load_workspace_uris_map(dir)?;
        let mut ag_files = Vec::new();
        antigravity::collect_antigravity_transcripts(dir, &mut ag_files);
        for p in ag_files {
            jsonl_candidates.push((Harness::Antigravity, p));
        }
        map
    } else {
        HashMap::new()
    };

    jsonl_candidates.sort_by(|a, b| a.1.cmp(&b.1));

    let mut scanned_sessions = jsonl_candidates.len();
    let mut skipped_outside_roots = 0usize;
    let mut skipped_before_since = 0usize;
    let mut prefiltered_out = 0usize;
    let mut hits: Vec<SearchHit> = Vec::new();

    // 2. Scan JSONL files in parallel with scoped OS threads, dynamic work-stealing,
    //    and one reusable scratch buffer per worker thread.
    if !jsonl_candidates.is_empty() {
        let worker_count = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .min(jsonl_candidates.len())
            .max(1);
        let cursor = AtomicUsize::new(0);
        let candidates_ref = &jsonl_candidates;
        let prefilters_ref = &prefilters;
        let summaries_ref = &ag_summaries;

        let worker_results: Result<Vec<WorkerBatch>, CollectorError> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(worker_count);
                for _ in 0..worker_count {
                    let cursor_ref = &cursor;
                    handles.push(scope.spawn(move || {
                        let mut batch = WorkerBatch::default();
                        let mut scratch = WorkerScratch::new();
                        loop {
                            let idx = cursor_ref.fetch_add(1, Ordering::Relaxed);
                            let Some((hint_harness, path)) = candidates_ref.get(idx) else {
                                break;
                            };
                            match scan_jsonl_file(
                                path,
                                *hint_harness,
                                allow_roots,
                                opts,
                                prefilters_ref,
                                summaries_ref,
                                &mut scratch,
                            ) {
                                FileOutcome::Hit(hit) => batch.hits.push(*hit),
                                FileOutcome::SkippedOutsideRoots => {
                                    batch.skipped_outside_roots += 1;
                                }
                                FileOutcome::SkippedBeforeSince => {
                                    batch.skipped_before_since += 1;
                                }
                                FileOutcome::PrefilteredOut => batch.prefiltered_out += 1,
                            }
                        }
                        batch
                    }));
                }
                let mut batches = Vec::with_capacity(handles.len());
                for handle in handles {
                    let batch = handle.join().map_err(|_| CollectorError::InvalidInput {
                        message: "internal search worker panicked".to_owned(),
                        hint: "retry search; if reproducible, file a bug with synthetic inputs"
                            .to_owned(),
                    })?;
                    batches.push(batch);
                }
                Ok(batches)
            });

        for batch in worker_results? {
            skipped_outside_roots += batch.skipped_outside_roots;
            skipped_before_since += batch.skipped_before_since;
            prefiltered_out += batch.prefiltered_out;
            hits.extend(batch.hits);
        }
    }

    // 3. Scan SQLite harnesses strictly read-only and strictly inside `--allow-root`.
    if opts.includes_harness(Harness::Hermes)
        && let Some(db_path) = &opts.discover.hermes_db
        && db_path.exists()
    {
        let sqlite_batch = scan_hermes_db(db_path, allow_roots, opts, &prefilters)?;
        scanned_sessions += sqlite_batch.scanned;
        skipped_outside_roots += sqlite_batch.skipped_outside_roots;
        skipped_before_since += sqlite_batch.skipped_before_since;
        prefiltered_out += sqlite_batch.prefiltered_out;
        hits.extend(sqlite_batch.hits);
    }

    if opts.includes_harness(Harness::OpenCode)
        && let Some(db_path) = &opts.discover.opencode_db
        && db_path.exists()
    {
        let sqlite_batch = scan_opencode_db(db_path, allow_roots, opts, &prefilters)?;
        scanned_sessions += sqlite_batch.scanned;
        skipped_outside_roots += sqlite_batch.skipped_outside_roots;
        skipped_before_since += sqlite_batch.skipped_before_since;
        prefiltered_out += sqlite_batch.prefiltered_out;
        hits.extend(sqlite_batch.hits);
    }

    // 4. Deterministic ranking and optional `--limit` truncation.
    sort_hits(&mut hits, opts.sort, prefilters.query.is_some());
    let total_matches = hits.len();
    let truncated = if let Some(limit) = opts.limit
        && hits.len() > limit
    {
        hits.truncate(limit);
        true
    } else {
        false
    };

    Ok(SearchReport {
        schema: SEARCH_RESULTS_SCHEMA,
        allow_roots: allow_roots
            .paths()
            .into_iter()
            .map(Path::to_path_buf)
            .collect(),
        query_mode,
        ignore_case: opts.ignore_case,
        scanned_sessions,
        skipped_outside_roots,
        skipped_before_since,
        prefiltered_out,
        total_matches,
        truncated,
        hits,
    })
}

/// Reusable per-worker buffers to eliminate per-file heap allocations on the hot path.
struct WorkerScratch {
    file_buf: Vec<u8>,
    header_spans: Vec<(usize, usize)>,
    cached_cwd_bytes: Vec<u8>,
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            file_buf: Vec::with_capacity(256 * 1024),
            header_spans: Vec::with_capacity(32),
            cached_cwd_bytes: Vec::with_capacity(256),
        }
    }

    fn reset(&mut self) {
        self.file_buf.clear();
        self.header_spans.clear();
        self.cached_cwd_bytes.clear();
        // Prevent a single unusually huge file from pinning tens of MiB forever.
        if self.file_buf.capacity() > 16 * 1024 * 1024 {
            self.file_buf.shrink_to(1024 * 1024);
        }
    }
}

#[derive(Default)]
struct WorkerBatch {
    skipped_outside_roots: usize,
    skipped_before_since: usize,
    prefiltered_out: usize,
    hits: Vec<SearchHit>,
}

#[derive(Default)]
struct SqliteBatch {
    scanned: usize,
    skipped_outside_roots: usize,
    skipped_before_since: usize,
    prefiltered_out: usize,
    hits: Vec<SearchHit>,
}

enum FileOutcome {
    Hit(Box<SearchHit>),
    SkippedOutsideRoots,
    SkippedBeforeSince,
    PrefilteredOut,
}

/// Read just enough chunks from `reader` into `scratch.file_buf` to locate up to `header_limit`
/// complete non-empty JSONL lines (or reach EOF). Returns `(header_end_offset, eof_reached)`.
fn read_header_lines(
    reader: &mut BufReader<File>,
    header_limit: usize,
    scratch: &mut WorkerScratch,
) -> std::io::Result<(usize, bool)> {
    let mut scan_pos = 0usize;
    let mut eof_reached = false;

    loop {
        while scratch.header_spans.len() < header_limit {
            let Some(tail) = scratch.file_buf.get(scan_pos..) else {
                break;
            };
            let Some(rel_nl) = tail.iter().position(|&b| b == b'\n') else {
                break;
            };
            let line_end = scan_pos + rel_nl;
            if let Some(raw_line) = scratch.file_buf.get(scan_pos..line_end)
                && !trim_ascii_line(raw_line).is_empty()
            {
                scratch.header_spans.push((scan_pos, line_end));
            }
            scan_pos = line_end + 1;
        }

        if scratch.header_spans.len() >= header_limit {
            return Ok((scan_pos, eof_reached));
        }

        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            eof_reached = true;
            if let Some(raw_line) = scratch.file_buf.get(scan_pos..)
                && !raw_line.is_empty()
            {
                let line_end = scratch.file_buf.len();
                if !trim_ascii_line(raw_line).is_empty() {
                    scratch.header_spans.push((scan_pos, line_end));
                }
                scan_pos = line_end;
            }
            return Ok((scan_pos, eof_reached));
        }
        let n = chunk.len();
        scratch.file_buf.extend_from_slice(chunk);
        reader.consume(n);
    }
}

/// Check whether whole-file match `m` hits the line spanning `[line_start..line_end]`.
///
/// Properly handles zero-width end-of-line anchors (`$`, `foo|$`) where `m.start() == line_end
/// && m.is_empty()`, while skipping non-empty newline matches starting at `line_end`.
enum LineHitCheck {
    /// Match belongs to a later line; do not advance `next_q_hit`.
    LaterLine,
    /// Non-empty match starts at the `\n` boundary (not inside this line); advance past `line_end`.
    BoundaryAdvance,
    /// Match hits this line; count matches on this line and advance past `line_end`.
    HitThisLine,
}

#[inline]
fn classify_line_hit(m: Match<'_>, line_end: usize) -> LineHitCheck {
    if m.start() > line_end {
        LineHitCheck::LaterLine
    } else if m.start() == line_end {
        if m.is_empty() {
            LineHitCheck::HitThisLine
        } else {
            LineHitCheck::BoundaryAdvance
        }
    } else {
        LineHitCheck::HitThisLine
    }
}

#[inline]
fn advance_q_hit<'a>(re: &Regex, buf: &'a [u8], line_end: usize) -> Option<Match<'a>> {
    if line_end < buf.len() {
        re.find_at(buf, line_end + 1)
    } else {
        None
    }
}

/// Outcome returned when a post-Stage-0 mid-file drift or I/O failure is caught.
///
/// Collapsing post-Stage-0 drift into `PrefilteredOut` when a Stage-0 prefilter was active
/// eliminates any boolean content oracle between `skipped_outside_roots` and `prefiltered_out`
/// while remaining 100% fail-closed (the session is never emitted in `hits`).
#[inline]
fn post_stage0_drift_outcome(prefilters: &Stage0Prefilters) -> FileOutcome {
    if prefilters.has_any() {
        FileOutcome::PrefilteredOut
    } else {
        FileOutcome::SkippedOutsideRoots
    }
}

fn scan_jsonl_file(
    path: &Path,
    hint_harness: Harness,
    allow_roots: &AllowRoots,
    opts: &SearchOptions,
    prefilters: &Stage0Prefilters,
    ag_summaries: &HashMap<String, Vec<PathBuf>>,
    scratch: &mut WorkerScratch,
) -> FileOutcome {
    // Reject symlinks and non-regular files right before opening to close TOCTOU races.
    let Ok(meta) = fs::symlink_metadata(path) else {
        return FileOutcome::SkippedOutsideRoots;
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return FileOutcome::SkippedOutsideRoots;
    }
    let size_bytes = meta.len();
    let modified_unix_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs());

    if let Some(since) = opts.since_unix_secs {
        match modified_unix_secs {
            Some(mtime) if mtime < since => return FileOutcome::SkippedBeforeSince,
            None => return FileOutcome::SkippedBeforeSince,
            _ => {}
        }
    }

    let Ok(file) = File::open(path) else {
        return FileOutcome::SkippedOutsideRoots;
    };
    let mut reader = BufReader::with_capacity(HEADER_READ_CHUNK_BYTES, file);

    scratch.reset();
    let header_limit = if hint_harness == Harness::Antigravity {
        32
    } else {
        16
    };

    // Step A: Header-only read for fail-closed `--allow-root` verification (never reads the
    // body of an out-of-root file).
    let Ok((header_end_offset, eof_reached)) =
        read_header_lines(&mut reader, header_limit, scratch)
    else {
        return FileOutcome::SkippedOutsideRoots;
    };

    let mut cwds: Vec<PathBuf> = Vec::new();
    let mut raw_inline_session_id: Option<String> = None;
    let mut path_conv_id: Option<String> = None;
    let mut harness = hint_harness;
    let mut record_count = scratch.header_spans.len();
    let mut counter = SignalCounter::default();
    let mut match_count = 0usize;
    let mut matched_records = 0usize;
    let mut matched_roles: BTreeMap<&'static str, usize> = BTreeMap::new();

    for &(start, end) in &scratch.header_spans {
        let Some(raw_line) = scratch.file_buf.get(start..end) else {
            continue;
        };
        let line = trim_ascii_line(raw_line);
        if let Ok(val) = serde_json::from_slice::<Value>(line) {
            for found in crate::redactor::extract_all_workspace_paths(&val) {
                if !cwds.contains(&found) {
                    cwds.push(found);
                }
            }
            if raw_inline_session_id.is_none() {
                raw_inline_session_id = extract_raw_session_id_for_harness(harness, &val);
            }
            if harness == Harness::Unknown {
                harness = detect_harness_from_value(&val);
            }
            counter.add(&val);
        } else if !verify_line_allow_roots(line, None, &[], allow_roots) {
            // Malformed header line containing a workspace key or `\u` escape fails closed.
            return FileOutcome::SkippedOutsideRoots;
        }
    }

    if harness == Harness::Antigravity {
        path_conv_id = antigravity::infer_conversation_id_from_path(path);
        // Look up BOTH inline session_id AND path-inferred conversation_id in `ag_summaries`
        // so conflicting/mixed workspace URIs under either key fail closed.
        for candidate_id in [raw_inline_session_id.as_deref(), path_conv_id.as_deref()]
            .into_iter()
            .flatten()
        {
            if let Some(db_cwds) = ag_summaries.get(candidate_id) {
                for candidate in db_cwds {
                    if !cwds.contains(candidate) {
                        cwds.push(candidate.clone());
                    }
                }
            }
        }
    }

    // Fail-closed `--allow-root` gate on header lines before touching the rest of the file.
    let Some(cwd) = cwds.first().cloned() else {
        return FileOutcome::SkippedOutsideRoots;
    };
    if !cwds.iter().all(|p| allow_roots.contains(p)) {
        return FileOutcome::SkippedOutsideRoots;
    }

    // Cache the first validated raw `"cwd":"<allowed>"` byte slice for O(1) mid-file drift checks.
    for &(start, end) in &scratch.header_spans {
        let Some(raw_line) = scratch.file_buf.get(start..end) else {
            continue;
        };
        let line = trim_ascii_line(raw_line);
        if capture_validated_cwd_bytes(line, allow_roots, &mut scratch.cached_cwd_bytes) {
            break;
        }
    }

    // Early origin short-circuit (first record wins per `SignalCounter`).
    if let Some(early_origin) = counter.current_origin()
        && !opts.matches_origin(Some(early_origin))
    {
        return FileOutcome::PrefilteredOut;
    }

    // Step B: In-memory hot path (`<= 64 MiB`) using the worker's reusable `file_buf`.
    if eof_reached || size_bytes <= IN_MEMORY_SCAN_LIMIT_BYTES {
        if !eof_reached && reader.read_to_end(&mut scratch.file_buf).is_err() {
            return FileOutcome::SkippedOutsideRoots;
        }

        let buf = &scratch.file_buf;

        // Stage-0 raw-byte pushdown prefilters over the contiguous buffer (zero body JSON parsing!).
        let mut next_q_hit = match &prefilters.query {
            Some(re) => {
                let first = re.find(buf);
                if first.is_none() {
                    return FileOutcome::PrefilteredOut;
                }
                first
            }
            None => None,
        };
        if let Some(te_re) = prefilters.tool_error
            && !te_re.is_match(buf)
        {
            return FileOutcome::PrefilteredOut;
        }
        if let Some(sr_re) = &prefilters.stop_reason
            && !sr_re.is_match(buf)
        {
            return FileOutcome::PrefilteredOut;
        }

        // Count query matches on header lines via `next_q_hit` offset jumping.
        if let Some(re) = &prefilters.query {
            for &(start, end) in &scratch.header_spans {
                // Skip past any earlier blank line match before `start`.
                if let Some(m) = next_q_hit
                    && m.start() < start
                {
                    next_q_hit = re.find_at(buf, start);
                }
                let Some(m) = next_q_hit else {
                    break;
                };
                match classify_line_hit(m, end) {
                    LineHitCheck::LaterLine => {}
                    LineHitCheck::BoundaryAdvance => {
                        next_q_hit = advance_q_hit(re, buf, end);
                    }
                    LineHitCheck::HitThisLine => {
                        let line = trim_ascii_line(buf.get(start..end).unwrap_or_default());
                        let parsed = serde_json::from_slice::<Value>(line).ok();
                        let line_hits = count_non_opaque_matches(line, parsed.as_ref(), re);
                        if line_hits > 0 {
                            match_count += line_hits;
                            matched_records += 1;
                            let role = parsed.as_ref().map_or("other", safe_role_bucket);
                            *matched_roles.entry(role).or_insert(0) += 1;
                        }
                        next_q_hit = advance_q_hit(re, buf, end);
                    }
                }
            }
        }

        // Scan remaining body lines with O(1) cached `"cwd"` drift check + `next_q_hit` jumping.
        let mut pos = header_end_offset;
        while let Some(tail) = buf.get(pos..) {
            if tail.is_empty() {
                break;
            }
            let line_end = match tail.iter().position(|&b| b == b'\n') {
                Some(rel) => pos + rel,
                None => buf.len(),
            };
            let next_pos = (line_end + 1).min(buf.len());
            let line = trim_ascii_line(buf.get(pos..line_end).unwrap_or_default());
            if line.is_empty() {
                if let (Some(re), Some(m)) = (&prefilters.query, next_q_hit)
                    && m.start() <= line_end
                {
                    next_q_hit = advance_q_hit(re, buf, line_end);
                }
                pos = next_pos;
                continue;
            }

            record_count += 1;
            let parsed = serde_json::from_slice::<Value>(line).ok();

            // Fail-closed mid-file `cwd`/workspace drift check (O(1) fast path + `\u` guard).
            if !verify_line_allow_roots(
                line,
                parsed.as_ref(),
                &scratch.cached_cwd_bytes,
                allow_roots,
            ) {
                return post_stage0_drift_outcome(prefilters);
            }

            if let Some(val) = &parsed {
                counter.add(val);
            }

            if let (Some(re), Some(m)) = (&prefilters.query, next_q_hit) {
                match classify_line_hit(m, line_end) {
                    LineHitCheck::LaterLine => {}
                    LineHitCheck::BoundaryAdvance => {
                        next_q_hit = advance_q_hit(re, buf, line_end);
                    }
                    LineHitCheck::HitThisLine => {
                        let line_hits = count_non_opaque_matches(line, parsed.as_ref(), re);
                        if line_hits > 0 {
                            match_count += line_hits;
                            matched_records += 1;
                            let role = parsed.as_ref().map_or("other", safe_role_bucket);
                            *matched_roles.entry(role).or_insert(0) += 1;
                        }
                        next_q_hit = advance_q_hit(re, buf, line_end);
                    }
                }
            }
            pos = next_pos;
        }
    } else {
        // Step B (huge file > 64 MiB): bounded-memory streaming Stage-0 prefilter, then
        // line-by-line body scan with mid-file `cwd` drift check.
        let header_slice = &scratch.file_buf[..];
        let mut q_matched = prefilters
            .query
            .as_ref()
            .is_none_or(|re| re.is_match(header_slice));
        let mut te_matched = prefilters
            .tool_error
            .is_none_or(|re| re.is_match(header_slice));
        let mut sr_matched = prefilters
            .stop_reason
            .as_ref()
            .is_none_or(|re| re.is_match(header_slice));

        if let Some(re) = &prefilters.query
            && q_matched
        {
            for &(start, end) in &scratch.header_spans {
                let line = trim_ascii_line(scratch.file_buf.get(start..end).unwrap_or_default());
                if re.is_match(line) {
                    let parsed = serde_json::from_slice::<Value>(line).ok();
                    let line_hits = count_non_opaque_matches(line, parsed.as_ref(), re);
                    if line_hits > 0 {
                        match_count += line_hits;
                        matched_records += 1;
                        let role = parsed.as_ref().map_or("other", safe_role_bucket);
                        *matched_roles.entry(role).or_insert(0) += 1;
                    }
                }
            }
        }

        let body_offset = u64::try_from(header_end_offset).unwrap_or(0);
        if reader.seek(SeekFrom::Start(body_offset)).is_err() {
            return FileOutcome::SkippedOutsideRoots;
        }

        if !(q_matched && te_matched && sr_matched) {
            let mut chunk = Vec::with_capacity(STREAM_PREFILTER_CHUNK_BYTES + 4096);
            loop {
                chunk.clear();
                let mut read_any = false;
                while chunk.len() < STREAM_PREFILTER_CHUNK_BYTES {
                    match reader.read_until(b'\n', &mut chunk) {
                        Ok(0) => break,
                        Ok(_) => read_any = true,
                        Err(_) => return FileOutcome::SkippedOutsideRoots,
                    }
                }
                if !read_any {
                    break;
                }
                if !q_matched
                    && let Some(re) = &prefilters.query
                    && re.is_match(&chunk)
                {
                    q_matched = true;
                }
                if !te_matched
                    && let Some(re) = prefilters.tool_error
                    && re.is_match(&chunk)
                {
                    te_matched = true;
                }
                if !sr_matched
                    && let Some(re) = &prefilters.stop_reason
                    && re.is_match(&chunk)
                {
                    sr_matched = true;
                }
                if q_matched && te_matched && sr_matched {
                    break;
                }
            }
            if !(q_matched && te_matched && sr_matched) {
                return FileOutcome::PrefilteredOut;
            }
            if reader.seek(SeekFrom::Start(body_offset)).is_err() {
                return FileOutcome::SkippedOutsideRoots;
            }
        }

        let mut line_buf = Vec::with_capacity(4096);
        loop {
            line_buf.clear();
            match reader.read_until(b'\n', &mut line_buf) {
                Ok(0) => break,
                Ok(_) => {}
                // Fail closed on mid-file I/O error rather than returning partial/unverified results.
                Err(_) => return post_stage0_drift_outcome(prefilters),
            }
            let line = trim_ascii_line(&line_buf);
            if line.is_empty() {
                continue;
            }
            record_count += 1;
            let parsed = serde_json::from_slice::<Value>(line).ok();

            if !verify_line_allow_roots(
                line,
                parsed.as_ref(),
                &scratch.cached_cwd_bytes,
                allow_roots,
            ) {
                return post_stage0_drift_outcome(prefilters);
            }

            if let Some(val) = &parsed {
                counter.add(val);
            }
            if let Some(re) = &prefilters.query
                && re.is_match(line)
            {
                let line_hits = count_non_opaque_matches(line, parsed.as_ref(), re);
                if line_hits > 0 {
                    match_count += line_hits;
                    matched_records += 1;
                    let role = parsed.as_ref().map_or("other", safe_role_bucket);
                    *matched_roles.entry(role).or_insert(0) += 1;
                }
            }
        }
    }

    if prefilters.query.is_some() && match_count == 0 {
        return FileOutcome::PrefilteredOut;
    }

    let signals = counter.finish();
    if !opts.matches_signals(&signals) {
        return FileOutcome::PrefilteredOut;
    }

    // Sanitize `session_id` only for confirmed hits so `trace_rules` regexes never run on
    // prefiltered-out files.
    let session_id = raw_inline_session_id
        .as_deref()
        .and_then(sanitize_session_id)
        .or_else(|| path_conv_id.as_deref().and_then(sanitize_session_id));

    let cwd_ignored = allow_roots.is_ignored(&cwd, None);
    let matched_roles = matched_roles
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    FileOutcome::Hit(Box::new(SearchHit {
        harness,
        path: path.to_path_buf(),
        session_id,
        cwd,
        size_bytes,
        record_count,
        modified_unix_secs,
        cwd_ignored_by_rules: cwd_ignored,
        match_count,
        matched_records,
        matched_roles,
        signals,
    }))
}

/// Capture the exact raw `"cwd":"<allowed>"` JSON key-value byte slice from a validated header
/// line so subsequent lines with the same `"cwd"` can be verified in O(1) byte comparison.
fn capture_validated_cwd_bytes(line: &[u8], allow_roots: &AllowRoots, out: &mut Vec<u8>) -> bool {
    for m in cwd_field_re().find_iter(line) {
        let token = m.as_bytes();
        let Some(colon_pos) = token.iter().position(|&b| b == b':') else {
            continue;
        };
        let Some(after_colon) = token.get(colon_pos + 1..) else {
            continue;
        };
        let val_slice = trim_ascii_line(after_colon);
        if let Ok(decoded) = serde_json::from_slice::<String>(val_slice) {
            let trimmed = decoded.trim();
            if !trimmed.is_empty() {
                let norm = crate::provenance::normalize_workspace_path_for_check(trimmed);
                if allow_roots.contains(&norm) {
                    out.clear();
                    out.extend_from_slice(token);
                    return true;
                }
            }
        }
    }
    false
}

/// Fail-closed mid-file `cwd`/workspace drift check with O(1) cached `"cwd"` byte-slice skip
/// and Unicode-escape (`\u`) bypass protection.
///
/// Returns `true` if every explicit workspace path on `line` is inside `allow_roots` (or if the
/// line carries no workspace paths); returns `false` if any path drifts outside `allow_roots`
/// or if a malformed line contains an unverified workspace key or `\u` escape.
fn verify_line_allow_roots(
    line: &[u8],
    parsed: Option<&Value>,
    cached_cwd_bytes: &[u8],
    allow_roots: &AllowRoots,
) -> bool {
    // Force full JSON inspection whenever `\u` appears so `"\u0063wd"` cannot bypass raw key regex.
    let mut needs_full_check = has_unicode_escape(line);
    if !needs_full_check {
        for m in workspace_key_re().find_iter(line) {
            if !cached_cwd_bytes.is_empty()
                && line
                    .get(m.start()..)
                    .is_some_and(|rest| rest.starts_with(cached_cwd_bytes))
            {
                continue;
            }
            needs_full_check = true;
            break;
        }
    }
    if !needs_full_check {
        return true;
    }
    let Some(val) = parsed else {
        // Malformed line containing an unverified workspace key or `\u` escape fails closed.
        return false;
    };
    crate::redactor::extract_all_workspace_paths(val)
        .iter()
        .all(|p| allow_roots.contains(p))
}

/// Count non-overlapping query matches on `line`, excluding any matches inside opaque
/// ciphertext fields (`encrypted_content`, `encrypted_reasoning`, `thoughtSignature`,
/// `thinking_signature`, or thinking/reasoning `signature`).
///
/// Preserves original raw-line key ordering and whitespace by blanking only the raw JSON
/// value byte spans of opaque fields rather than re-serializing via `serde_json::to_vec`.
fn count_non_opaque_matches(line: &[u8], parsed: Option<&Value>, re: &Regex) -> usize {
    if !opaque_key_re().is_match(line) && !has_unicode_escape(line) {
        return re.find_iter(line).count();
    }
    let Some(val) = parsed else {
        return re.find_iter(line).count();
    };
    let mut ptr_buf = String::with_capacity(64);
    if !has_opaque_fields(val, &mut ptr_buf) {
        return re.find_iter(line).count();
    }
    if let Some(masked) = blank_opaque_raw_spans(line) {
        return re.find_iter(&masked).count();
    }
    // Fallback if raw cursor encounters unexpected syntax (should not occur on valid JSON).
    let mut cleaned = val.clone();
    ptr_buf.clear();
    strip_opaque_fields(&mut cleaned, &mut ptr_buf);
    let Ok(cleaned_bytes) = serde_json::to_vec(&cleaned) else {
        return 0;
    };
    re.find_iter(&cleaned_bytes).count()
}

fn is_opaque_field_for_search(key: &str, pointer: &str, is_thinking_block: bool) -> bool {
    if matches!(
        key,
        "encrypted_content"
            | "encrypted_reasoning"
            | "thoughtSignature"
            | "thought_signature"
            | "thinking_signature"
            | "thinkingSignature"
    ) {
        return true;
    }
    if key == "signature" {
        if is_thinking_block {
            return true;
        }
        let lower = pointer.to_ascii_lowercase();
        return lower.contains("thinking") || lower.contains("reasoning");
    }
    false
}

fn has_opaque_fields(val: &Value, ptr_buf: &mut String) -> bool {
    use std::fmt::Write as _;

    match val {
        Value::Object(map) => {
            let is_thinking_block = map
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| matches!(t, "thinking" | "reasoning" | "redacted_thinking"));
            let base_len = ptr_buf.len();
            for (k, v) in map {
                ptr_buf.truncate(base_len);
                ptr_buf.push('/');
                ptr_buf.push_str(k);
                if is_opaque_field_for_search(k, ptr_buf, is_thinking_block)
                    || has_opaque_fields(v, ptr_buf)
                {
                    ptr_buf.truncate(base_len);
                    return true;
                }
            }
            ptr_buf.truncate(base_len);
            false
        }
        Value::Array(arr) => {
            let base_len = ptr_buf.len();
            for (i, item) in arr.iter().enumerate() {
                ptr_buf.truncate(base_len);
                let _ = write!(ptr_buf, "/{i}");
                if has_opaque_fields(item, ptr_buf) {
                    ptr_buf.truncate(base_len);
                    return true;
                }
            }
            ptr_buf.truncate(base_len);
            false
        }
        _ => false,
    }
}

fn strip_opaque_fields(val: &mut Value, ptr_buf: &mut String) -> bool {
    use std::fmt::Write as _;

    match val {
        Value::Object(map) => {
            let is_thinking_block = map
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| matches!(t, "thinking" | "reasoning" | "redacted_thinking"));
            let base_len = ptr_buf.len();
            let mut to_remove: Vec<String> = Vec::new();
            for k in map.keys() {
                ptr_buf.truncate(base_len);
                ptr_buf.push('/');
                ptr_buf.push_str(k);
                if is_opaque_field_for_search(k, ptr_buf, is_thinking_block) {
                    to_remove.push(k.clone());
                }
            }
            let mut removed_any = !to_remove.is_empty();
            for k in to_remove {
                map.remove(&k);
            }
            for (k, v) in map.iter_mut() {
                ptr_buf.truncate(base_len);
                ptr_buf.push('/');
                ptr_buf.push_str(k);
                if strip_opaque_fields(v, ptr_buf) {
                    removed_any = true;
                }
            }
            ptr_buf.truncate(base_len);
            removed_any
        }
        Value::Array(arr) => {
            let base_len = ptr_buf.len();
            let mut removed_any = false;
            for (i, item) in arr.iter_mut().enumerate() {
                ptr_buf.truncate(base_len);
                let _ = write!(ptr_buf, "/{i}");
                if strip_opaque_fields(item, ptr_buf) {
                    removed_any = true;
                }
            }
            ptr_buf.truncate(base_len);
            removed_any
        }
        _ => false,
    }
}

/// Blank out ONLY the raw JSON value byte spans of opaque ciphertext fields on a copy of
/// `line`, preserving surrounding key order and whitespace verbatim.
fn blank_opaque_raw_spans(line: &[u8]) -> Option<Vec<u8>> {
    let mut cursor = JsonByteCursor {
        bytes: line,
        pos: 0,
    };
    let mut omit_spans: Vec<(usize, usize)> = Vec::new();
    let mut ptr_buf = String::with_capacity(64);
    cursor.collect_opaque_spans(&mut ptr_buf, &mut omit_spans)?;
    if omit_spans.is_empty() {
        return Some(line.to_vec());
    }
    omit_spans.sort_unstable();
    let mut out = Vec::with_capacity(line.len());
    let mut prev = 0usize;
    for (s, e) in omit_spans {
        if s > prev
            && let Some(slice) = line.get(prev..s)
        {
            out.extend_from_slice(slice);
        }
        prev = prev.max(e);
    }
    if let Some(tail) = line.get(prev..) {
        out.extend_from_slice(tail);
    }
    Some(out)
}

struct JsonByteCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonByteCursor<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn scan_string_span(&mut self) -> Option<(usize, usize)> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return None;
        }
        let start = self.pos;
        self.pos += 1;
        while let Some(&b) = self.bytes.get(self.pos) {
            match b {
                b'\\' => {
                    self.pos += 2;
                }
                b'"' => {
                    self.pos += 1;
                    return Some((start, self.pos));
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
        None
    }

    fn scan_value_span(&mut self) -> Option<(usize, usize)> {
        self.skip_ws();
        let start = self.pos;
        let &b = self.bytes.get(self.pos)?;
        match b {
            b'"' => self.scan_string_span(),
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Some((start, self.pos));
                }
                loop {
                    self.scan_string_span()?;
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b':') {
                        return None;
                    }
                    self.pos += 1;
                    self.scan_value_span()?;
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => self.pos += 1,
                        Some(&b'}') => {
                            self.pos += 1;
                            return Some((start, self.pos));
                        }
                        _ => return None,
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Some((start, self.pos));
                }
                loop {
                    self.scan_value_span()?;
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => self.pos += 1,
                        Some(&b']') => {
                            self.pos += 1;
                            return Some((start, self.pos));
                        }
                        _ => return None,
                    }
                }
            }
            _ => {
                while let Some(&c) = self.bytes.get(self.pos) {
                    if c.is_ascii_whitespace() || matches!(c, b',' | b'}' | b']') {
                        break;
                    }
                    self.pos += 1;
                }
                if self.pos == start {
                    return None;
                }
                Some((start, self.pos))
            }
        }
    }

    /// Look ahead across the current JSON object (starting right after `{`) to determine if
    /// it carries `"type": "thinking" | "reasoning" | "redacted_thinking"`.
    fn object_is_thinking_block(&self, after_brace_pos: usize) -> bool {
        let mut probe = Self {
            bytes: self.bytes,
            pos: after_brace_pos,
        };
        probe.skip_ws();
        if probe.bytes.get(probe.pos) == Some(&b'}') {
            return false;
        }
        loop {
            let Some((ks, ke)) = probe.scan_string_span() else {
                return false;
            };
            probe.skip_ws();
            if probe.bytes.get(probe.pos) != Some(&b':') {
                return false;
            }
            probe.pos += 1;
            let Some((vs, ve)) = probe.scan_value_span() else {
                return false;
            };
            if let Some(k_slice) = probe.bytes.get(ks..ke)
                && let Some(v_slice) = probe.bytes.get(vs..ve)
                && let Ok(key) = serde_json::from_slice::<String>(k_slice)
                && key == "type"
                && let Ok(val) = serde_json::from_slice::<String>(v_slice)
                && matches!(val.as_str(), "thinking" | "reasoning" | "redacted_thinking")
            {
                return true;
            }
            probe.skip_ws();
            match probe.bytes.get(probe.pos) {
                Some(&b',') => probe.pos += 1,
                _ => return false,
            }
        }
    }

    fn collect_opaque_spans(
        &mut self,
        ptr_buf: &mut String,
        omit_spans: &mut Vec<(usize, usize)>,
    ) -> Option<()> {
        use std::fmt::Write as _;

        self.skip_ws();
        let &b = self.bytes.get(self.pos)?;
        match b {
            b'{' => {
                self.pos += 1;
                let is_thinking = self.object_is_thinking_block(self.pos);
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Some(());
                }
                let base_len = ptr_buf.len();
                loop {
                    let (ks, ke) = self.scan_string_span()?;
                    let k_slice = self.bytes.get(ks..ke)?;
                    let key = serde_json::from_slice::<String>(k_slice).ok()?;
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b':') {
                        return None;
                    }
                    self.pos += 1;
                    ptr_buf.truncate(base_len);
                    ptr_buf.push('/');
                    ptr_buf.push_str(&key);
                    if is_opaque_field_for_search(&key, ptr_buf, is_thinking) {
                        let (vs, ve) = self.scan_value_span()?;
                        if self.bytes.get(vs) == Some(&b'"') && ve >= vs + 2 {
                            // Omit only the interior of `"<ciphertext>"` -> `""`.
                            omit_spans.push((vs + 1, ve - 1));
                        } else {
                            omit_spans.push((vs, ve));
                        }
                    } else {
                        self.collect_opaque_spans(ptr_buf, omit_spans)?;
                    }
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => self.pos += 1,
                        Some(&b'}') => {
                            ptr_buf.truncate(base_len);
                            self.pos += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Some(());
                }
                let base_len = ptr_buf.len();
                let mut idx = 0usize;
                loop {
                    ptr_buf.truncate(base_len);
                    let _ = write!(ptr_buf, "/{idx}");
                    self.collect_opaque_spans(ptr_buf, omit_spans)?;
                    idx += 1;
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => self.pos += 1,
                        Some(&b']') => {
                            ptr_buf.truncate(base_len);
                            self.pos += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            _ => {
                self.scan_value_span()?;
                Some(())
            }
        }
    }
}

fn scan_hermes_db(
    db_path: &Path,
    allow_roots: &AllowRoots,
    opts: &SearchOptions,
    prefilters: &Stage0Prefilters,
) -> Result<SqliteBatch, CollectorError> {
    let disc = hermes::discover_hermes_sessions(db_path, allow_roots)?;
    let db_mtime = fs::symlink_metadata(db_path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs());

    let mut batch = SqliteBatch {
        scanned: disc.scanned,
        skipped_outside_roots: disc.skipped_outside_roots,
        ..SqliteBatch::default()
    };

    for sess in disc.sessions {
        let Some(sid) = sess.session_id.as_deref() else {
            batch.skipped_outside_roots += 1;
            continue;
        };
        let raw_jsonl = match hermes::extract_hermes_session_jsonl(db_path, sid, allow_roots) {
            Ok(text) => text,
            Err(_) => {
                batch.skipped_outside_roots += 1;
                continue;
            }
        };
        classify_extracted_sqlite_session(
            &sess, &raw_jsonl, db_mtime, opts, prefilters, &mut batch,
        );
    }

    Ok(batch)
}

fn scan_opencode_db(
    db_path: &Path,
    allow_roots: &AllowRoots,
    opts: &SearchOptions,
    prefilters: &Stage0Prefilters,
) -> Result<SqliteBatch, CollectorError> {
    let disc = opencode::discover_opencode_sessions(db_path, allow_roots)?;
    let db_mtime = fs::symlink_metadata(db_path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs());

    let mut batch = SqliteBatch {
        scanned: disc.scanned,
        skipped_outside_roots: disc.skipped_outside_roots,
        ..SqliteBatch::default()
    };

    for sess in disc.sessions {
        let Some(sid) = sess.session_id.as_deref() else {
            batch.skipped_outside_roots += 1;
            continue;
        };
        let raw_jsonl = match opencode::extract_opencode_session_jsonl(db_path, sid, allow_roots) {
            Ok(text) => text,
            Err(_) => {
                batch.skipped_outside_roots += 1;
                continue;
            }
        };
        classify_extracted_sqlite_session(
            &sess, &raw_jsonl, db_mtime, opts, prefilters, &mut batch,
        );
    }

    Ok(batch)
}

fn classify_extracted_sqlite_session(
    sess: &crate::discover::DiscoveredSession,
    raw_jsonl: &str,
    db_mtime: Option<u64>,
    opts: &SearchOptions,
    prefilters: &Stage0Prefilters,
    batch: &mut SqliteBatch,
) {
    let first_line_val = raw_jsonl
        .lines()
        .find(|l| !l.trim().is_empty())
        .and_then(|l| serde_json::from_str::<Value>(l).ok());
    let modified_unix_secs = first_line_val
        .as_ref()
        .and_then(extract_session_timestamp_unix_secs)
        .or(db_mtime);

    if let Some(since) = opts.since_unix_secs {
        match modified_unix_secs {
            Some(ts) if ts < since => {
                batch.skipped_before_since += 1;
                return;
            }
            None => {
                batch.skipped_before_since += 1;
                return;
            }
            _ => {}
        }
    }

    let bytes = raw_jsonl.as_bytes();

    // Stage-0 raw-byte prefilters before full JSON DOM parsing.
    let mut next_q_hit = match &prefilters.query {
        Some(re) => {
            let first = re.find(bytes);
            if first.is_none() {
                batch.prefiltered_out += 1;
                return;
            }
            first
        }
        None => None,
    };
    if let Some(te_re) = prefilters.tool_error
        && !te_re.is_match(bytes)
    {
        batch.prefiltered_out += 1;
        return;
    }
    if let Some(sr_re) = &prefilters.stop_reason
        && !sr_re.is_match(bytes)
    {
        batch.prefiltered_out += 1;
        return;
    }

    let mut counter = SignalCounter::default();
    let mut record_count = 0usize;
    let mut match_count = 0usize;
    let mut matched_records = 0usize;
    let mut matched_roles: BTreeMap<&'static str, usize> = BTreeMap::new();

    let mut pos = 0usize;
    while let Some(tail) = bytes.get(pos..) {
        if tail.is_empty() {
            break;
        }
        let line_end = match tail.iter().position(|&b| b == b'\n') {
            Some(rel) => pos + rel,
            None => bytes.len(),
        };
        let next_pos = (line_end + 1).min(bytes.len());
        let line = trim_ascii_line(bytes.get(pos..line_end).unwrap_or_default());
        if line.is_empty() {
            if let (Some(re), Some(m)) = (&prefilters.query, next_q_hit)
                && m.start() <= line_end
            {
                next_q_hit = advance_q_hit(re, bytes, line_end);
            }
            pos = next_pos;
            continue;
        }

        record_count += 1;
        let parsed = serde_json::from_slice::<Value>(line).ok();
        if let Some(val) = &parsed {
            counter.add(val);
        }
        if let (Some(re), Some(m)) = (&prefilters.query, next_q_hit) {
            match classify_line_hit(m, line_end) {
                LineHitCheck::LaterLine => {}
                LineHitCheck::BoundaryAdvance => {
                    next_q_hit = advance_q_hit(re, bytes, line_end);
                }
                LineHitCheck::HitThisLine => {
                    let line_hits = count_non_opaque_matches(line, parsed.as_ref(), re);
                    if line_hits > 0 {
                        match_count += line_hits;
                        matched_records += 1;
                        let role = parsed.as_ref().map_or("other", safe_role_bucket);
                        *matched_roles.entry(role).or_insert(0) += 1;
                    }
                    next_q_hit = advance_q_hit(re, bytes, line_end);
                }
            }
        }
        pos = next_pos;
    }

    if prefilters.query.is_some() && match_count == 0 {
        batch.prefiltered_out += 1;
        return;
    }

    let signals = counter.finish();
    if !opts.matches_signals(&signals) {
        batch.prefiltered_out += 1;
        return;
    }

    let matched_roles = matched_roles
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    batch.hits.push(SearchHit {
        harness: sess.harness,
        path: sess.path.clone(),
        session_id: sess.session_id.as_deref().and_then(sanitize_session_id),
        cwd: sess.cwd.clone(),
        size_bytes: u64::try_from(raw_jsonl.len()).unwrap_or(sess.size_bytes),
        record_count,
        modified_unix_secs,
        cwd_ignored_by_rules: sess.cwd_ignored_by_rules,
        match_count,
        matched_records,
        matched_roles,
        signals,
    });
}

fn normalize_epoch_secs(raw: u64) -> Option<u64> {
    if raw == 0 {
        return None;
    }
    if raw >= 100_000_000_000_000_000 {
        Some(raw / 1_000_000_000) // nanoseconds
    } else if raw >= 100_000_000_000_000 {
        Some(raw / 1_000_000) // microseconds
    } else if raw >= 100_000_000_000 {
        Some(raw / 1_000) // milliseconds
    } else {
        Some(raw) // seconds
    }
}

fn extract_session_timestamp_unix_secs(header: &Value) -> Option<u64> {
    for ptr in [
        "/session/time_updated",
        "/session/updated_at",
        "/session/last_active",
        "/session/ended_at",
        "/session/time_created",
        "/session/created_at",
        "/session/started_at",
        "/time_updated",
        "/time_created",
        "/timestamp",
    ] {
        let Some(val) = header.pointer(ptr) else {
            continue;
        };
        if let Some(n) = val.as_u64()
            && let Some(secs) = normalize_epoch_secs(n)
        {
            return Some(secs);
        }
        if let Some(f) = val.as_f64()
            && f.is_finite()
            && f > 0.0
            && f < 1e19
        {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let truncated = f as u64;
            if let Some(secs) = normalize_epoch_secs(truncated) {
                return Some(secs);
            }
        }
        if let Some(s) = val.as_str()
            && let Some(ts) = parse_iso_utc_timestamp(s.trim())
        {
            return Some(ts);
        }
    }
    None
}

fn extract_raw_session_id_for_harness(harness: Harness, val: &Value) -> Option<String> {
    match harness {
        Harness::Pi => pi::extract_pi_session_id(val).map(str::to_owned),
        Harness::Antigravity => antigravity::extract_antigravity_session_id(val).map(str::to_owned),
        _ => val
            .get("sessionId")
            .or_else(|| val.get("session_id"))
            .or_else(|| val.pointer("/payload/id"))
            .and_then(Value::as_str)
            .map(str::to_owned),
    }
}

fn sanitize_session_id(raw: &str) -> Option<String> {
    if crate::redactor::is_safe_metadata_identifier(raw) {
        Some(raw.to_owned())
    } else {
        None
    }
}

/// Strip control characters (`\x1b`, `\r`, `\n`, NUL, etc.) before printing paths or IDs
/// to human terminal tables.
fn push_sanitized_display_text(s: &str, out: &mut String) {
    for ch in s.chars().filter(|c| !c.is_control()) {
        out.push(ch);
    }
}

#[cfg(test)]
fn sanitize_display_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_sanitized_display_text(s, &mut out);
    out
}

/// Strictly map any record's role onto a fixed allowlist of safe labels so untrusted
/// trace text can never leak into `matched_roles`.
fn safe_role_bucket(rec: &Value) -> &'static str {
    if is_pure_tool_result_record(rec) {
        return "tool";
    }
    match infer_role(rec).as_str() {
        "user" => "user",
        "assistant" | "agent" => "assistant",
        "tool" => "tool",
        "system" => "system",
        _ => "other",
    }
}

fn trim_ascii_line(line: &[u8]) -> &[u8] {
    line.trim_ascii()
}

fn collect_jsonl_no_symlinks(dir: &Path, harness: Harness, out: &mut Vec<(Harness, PathBuf)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_jsonl_no_symlinks(&path, harness, out);
        } else if meta.is_file() && path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            out.push((harness, path));
        }
    }
}

fn sort_hits(hits: &mut [SearchHit], sort: SearchSort, has_query: bool) {
    let effective = match sort {
        SearchSort::Auto if has_query => SearchSort::Matches,
        SearchSort::Auto => SearchSort::Recent,
        other => other,
    };

    hits.sort_by(|a, b| {
        let primary = match effective {
            SearchSort::Matches => b
                .match_count
                .cmp(&a.match_count)
                .then_with(|| b.signals.tool_errors.cmp(&a.signals.tool_errors))
                .then_with(|| b.modified_unix_secs.cmp(&a.modified_unix_secs)),
            SearchSort::Recent | SearchSort::Auto => b
                .modified_unix_secs
                .cmp(&a.modified_unix_secs)
                .then_with(|| b.signals.tool_errors.cmp(&a.signals.tool_errors))
                .then_with(|| b.match_count.cmp(&a.match_count)),
            SearchSort::Errors => b
                .signals
                .tool_errors
                .cmp(&a.signals.tool_errors)
                .then_with(|| b.match_count.cmp(&a.match_count))
                .then_with(|| b.modified_unix_secs.cmp(&a.modified_unix_secs)),
        };
        primary
            .then_with(|| a.harness.cmp(&b.harness))
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.session_id.cmp(&b.session_id))
    });
}

/// Format a crisp, privacy-safe human-readable search table (metadata + counts only; zero trace text).
#[must_use]
pub fn format_search_table(report: &SearchReport) -> String {
    let showing = if report.truncated {
        format!(
            "Showing {} of {} matching session(s)",
            report.hits.len(),
            report.total_matches
        )
    } else {
        format!("Found {} matching session(s)", report.total_matches)
    };
    let mut out = format!(
        "{showing} (scanned {}, skipped {} outside allow_roots, {} before --since, {} filtered out)\n",
        report.scanned_sessions,
        report.skipped_outside_roots,
        report.skipped_before_since,
        report.prefiltered_out,
    );
    if report.hits.is_empty() {
        return out;
    }

    let has_query = report.query_mode != "none";
    out.push_str(
        "------------------------------------------------------------------------------------------------\n",
    );
    if has_query {
        out.push_str(
            "Matches  Harness      Origin            Turns  Tools  Errors   Stop           Path\n",
        );
    } else {
        out.push_str("Harness      Origin            Turns  Tools  Errors   Stop           Path\n");
    }
    out.push_str(
        "------------------------------------------------------------------------------------------------\n",
    );

    use std::fmt::Write as _;
    let mut loc_buf = String::with_capacity(128);
    let mut err_buf = String::with_capacity(16);
    let mut path_buf = String::with_capacity(128);

    for hit in &report.hits {
        path_buf.clear();
        let _ = write!(&mut path_buf, "{}", hit.path.display());
        loc_buf.clear();
        push_sanitized_display_text(&path_buf, &mut loc_buf);
        if let Some(sid) = &hit.session_id {
            loc_buf.push_str(" (session=");
            push_sanitized_display_text(sid, &mut loc_buf);
            loc_buf.push(')');
        }
        let origin = hit.signals.origin.unwrap_or("unknown");
        err_buf.clear();
        if hit.signals.tool_results_with_status == 0 {
            err_buf.push('-');
        } else {
            let _ = write!(
                &mut err_buf,
                "{}/{}",
                hit.signals.tool_errors, hit.signals.tool_results_with_status
            );
        }
        let stop = hit.signals.last_stop_reason.unwrap_or("unknown");
        if has_query {
            let _ = writeln!(
                &mut out,
                "{:>7}  {:<12} {:<16} {:>6} {:>6} {:>7}  {:<13}  {loc_buf}",
                hit.match_count,
                hit.harness.as_str(),
                origin,
                hit.signals.user_turns,
                hit.signals.tool_calls,
                err_buf,
                stop,
            );
        } else {
            let _ = writeln!(
                &mut out,
                "{:<12} {:<16} {:>6} {:>6} {:>7}  {:<13}  {loc_buf}",
                hit.harness.as_str(),
                origin,
                hit.signals.user_turns,
                hit.signals.tool_calls,
                err_buf,
                stop,
            );
        }

        let last_tool = match hit.signals.last_tool_errored {
            Some(true) => "failed",
            Some(false) => "ok",
            None => "unknown",
        };
        if has_query && !hit.matched_roles.is_empty() {
            let _ = write!(
                &mut out,
                "         matched records: {} (",
                hit.matched_records
            );
            for (i, (k, v)) in hit.matched_roles.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(&mut out, "{k}={v}");
            }
            let _ = writeln!(
                &mut out,
                "), last tool: {last_tool}, records: {}, bytes: {}",
                hit.record_count, hit.size_bytes,
            );
        } else {
            let _ = writeln!(
                &mut out,
                "         last tool: {last_tool}, records: {}, bytes: {}",
                hit.record_count, hit.size_bytes,
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    #[test]
    fn parse_since_handles_relative_calendar_offsets_and_rejects_malformed() {
        let now = 1_767_225_600u64; // 2026-01-01T00:00:00Z
        assert_eq!(parse_since_spec("30m", now).expect("30m"), now - 1_800);
        assert_eq!(parse_since_spec("12h", now).expect("12h"), now - 43_200);
        assert_eq!(parse_since_spec("7d", now).expect("7d"), now - 7 * 86_400);
        assert_eq!(parse_since_spec("2w", now).expect("2w"), now - 14 * 86_400);
        assert_eq!(parse_since_spec("1970-01-01", now).expect("epoch"), 0);
        assert_eq!(
            parse_since_spec("2000-01-01", now).expect("2000"),
            946_684_800
        );
        assert_eq!(
            parse_since_spec("2024-02-29", now).expect("leap day"),
            1_709_164_800
        );
        assert_eq!(parse_since_spec("2026-01-01", now).expect("2026"), now);
        assert_eq!(
            parse_since_spec("2026-01-01T01:02:03Z", now).expect("rfc3339"),
            now + 3_723
        );
        assert_eq!(
            parse_since_spec("2026-01-01t01:02:03.456z", now).expect("lowercase t/z frac"),
            now + 3_723
        );
        assert_eq!(
            parse_since_spec("2026-01-01 03:02:03+02:00", now).expect("space sep +02:00"),
            now + 3_723
        );
        assert_eq!(
            parse_since_spec("2026-01-01T00:00:00-05:00", now).expect("-05:00"),
            now + 5 * 3_600
        );

        for bad in [
            "",
            "0x",
            "7y",
            "2025-02-29",
            "2026-13-01",
            "not-a-date",
            "2026-01-01T01:02:03.xyzZ",
            "2026-01-01T01:02:03.Z",
            "2026-01-01T01:02:03+25:00",
        ] {
            assert!(
                parse_since_spec(bad, now).is_err(),
                "expected error for `{bad}`"
            );
        }
    }

    #[test]
    fn extract_session_timestamp_handles_floats_and_ns_us_ms_units() {
        // Float (Hermes REAL) seconds
        assert_eq!(
            extract_session_timestamp_unix_secs(
                &json!({"session": {"updated_at": 1_767_225_600.75}})
            ),
            Some(1_767_225_600)
        );
        // Milliseconds
        assert_eq!(
            extract_session_timestamp_unix_secs(
                &json!({"session": {"time_updated": 1_767_225_600_123u64}})
            ),
            Some(1_767_225_600)
        );
        // Microseconds
        assert_eq!(
            extract_session_timestamp_unix_secs(
                &json!({"session": {"time_updated": 1_767_225_600_123_456u64}})
            ),
            Some(1_767_225_600)
        );
        // Nanoseconds
        assert_eq!(
            extract_session_timestamp_unix_secs(
                &json!({"session": {"time_updated": 1_767_225_600_123_456_789u64}})
            ),
            Some(1_767_225_600)
        );
        // ISO with timezone offset
        assert_eq!(
            extract_session_timestamp_unix_secs(
                &json!({"session": {"updated_at": "2026-01-01 02:00:00+02:00"}})
            ),
            Some(1_767_225_600)
        );
    }

    #[test]
    fn search_enforces_allow_root_and_never_leaks_trace_text() {
        let dir = tempdir().expect("tempdir");
        let allowed = dir.path().join("allowed_repo");
        let other = dir.path().join("other_repo");
        let claude_dir = dir.path().join("claude_projects");
        for d in [&allowed, &other, &claude_dir] {
            fs::create_dir_all(d).expect("mkdir");
        }

        let secret_marker = "TOP_SECRET_TRACE_BODY_NEVER_PRINT_98765";
        let allowed_file = claude_dir.join("in_root.jsonl");
        let outside_file = claude_dir.join("out_root.jsonl");

        fs::write(
            &allowed_file,
            format!(
                "{}\n{}\n",
                json!({
                    "type": "user",
                    "sessionId": "sess-in",
                    "isSidechain": false,
                    "cwd": allowed,
                    "message": {"role": "user", "content": format!("Debug panic_needle with {secret_marker}")}
                }),
                json!({
                    "type": "assistant",
                    "sessionId": "sess-in",
                    "cwd": allowed,
                    "message": {"role": "assistant", "stop_reason": "end_turn", "content": [{"type": "text", "text": "Fixed panic_needle cleanly"}]}
                })
            ),
        )
        .expect("write allowed");

        fs::write(
            &outside_file,
            format!(
                "{}\n",
                json!({
                    "type": "user",
                    "sessionId": "sess-out",
                    "cwd": other,
                    "message": {"role": "user", "content": "panic_needle panic_needle panic_needle"}
                })
            ),
        )
        .expect("write outside");

        let roots = AllowRoots::try_new(std::slice::from_ref(&allowed)).expect("roots");
        let report = search_sessions(
            &roots,
            &SearchOptions {
                discover: DiscoverOptions {
                    claude_dir: Some(claude_dir),
                    ..DiscoverOptions::default()
                },
                query: Some("panic_needle".to_owned()),
                ..SearchOptions::default()
            },
        )
        .expect("search");

        assert_eq!(report.scanned_sessions, 2);
        assert_eq!(report.skipped_outside_roots, 1);
        assert_eq!(report.hits.len(), 1);
        let hit = &report.hits[0];
        assert_eq!(hit.session_id.as_deref(), Some("sess-in"));
        assert_eq!(hit.match_count, 2);
        assert_eq!(hit.matched_records, 2);
        assert_eq!(hit.matched_roles.get("user"), Some(&1));
        assert_eq!(hit.matched_roles.get("assistant"), Some(&1));
        assert_eq!(hit.signals.origin, Some("main"));
        assert_eq!(hit.signals.user_turns, 1);
        assert_eq!(hit.signals.last_stop_reason, Some("completed"));

        let table = format_search_table(&report);
        let json_out = serde_json::to_string_pretty(&report).expect("json");
        assert!(!table.contains(secret_marker), "table leaked trace text");
        assert!(!json_out.contains(secret_marker), "json leaked trace text");
        assert!(!table.contains("panic_needle"), "table echoed query");
        assert!(!json_out.contains("panic_needle"), "json echoed query");
        assert!(!table.contains("sess-out"), "outside session leaked");
        assert!(!json_out.contains("sess-out"), "outside session leaked");
    }

    #[test]
    fn mid_file_cwd_drift_unicode_escaped_and_anti_oracle() {
        let dir = tempdir().expect("tempdir");
        let allowed = dir.path().join("allowed_repo");
        let outside = dir.path().join("outside_repo");
        let claude_dir = dir.path().join("claude_projects");
        for d in [&allowed, &outside, &claude_dir] {
            fs::create_dir_all(d).expect("mkdir");
        }

        // Session 1: line 1..24 inside `allowed`, line 25 switches via Unicode-escaped `"\u0063wd"`!
        let mut lines = Vec::new();
        for i in 1..=24 {
            lines.push(
                json!({
                    "type": "user",
                    "sessionId": "drifted-u",
                    "isSidechain": false,
                    "cwd": allowed,
                    "message": {"role": "user", "content": format!("Line {i} drift_needle")}
                })
                .to_string(),
            );
        }
        // Raw JSON with `\u0063wd` instead of `cwd`
        lines.push(format!(
            r#"{{"type":"user","sessionId":"drifted-u","\u0063wd":{},"message":{{"role":"user","content":"drifted"}}}}"#,
            serde_json::to_string(&outside.display().to_string()).expect("json str")
        ));
        fs::write(claude_dir.join("drifted_u.jsonl"), lines.join("\n") + "\n")
            .expect("write drifted_u");

        let roots = AllowRoots::try_new(std::slice::from_ref(&allowed)).expect("roots");

        // Anti-oracle property: querying a matching word vs non-matching word on a drifted file
        // produces IDENTICAL counters (`hits=0`, `skipped_outside_roots=0`, `prefiltered_out=1`)!
        let rep_hit_q = search_sessions(
            &roots,
            &SearchOptions {
                discover: DiscoverOptions {
                    claude_dir: Some(claude_dir.clone()),
                    ..DiscoverOptions::default()
                },
                query: Some("drift_needle".to_owned()),
                ..SearchOptions::default()
            },
        )
        .expect("search hit q");
        let rep_miss_q = search_sessions(
            &roots,
            &SearchOptions {
                discover: DiscoverOptions {
                    claude_dir: Some(claude_dir.clone()),
                    ..DiscoverOptions::default()
                },
                query: Some("NONEXISTENT_WORD_ZZZ".to_owned()),
                ..SearchOptions::default()
            },
        )
        .expect("search miss q");
        assert!(rep_hit_q.hits.is_empty());
        assert!(rep_miss_q.hits.is_empty());
        assert_eq!(
            rep_hit_q.skipped_outside_roots,
            rep_miss_q.skipped_outside_roots
        );
        assert_eq!(rep_hit_q.prefiltered_out, rep_miss_q.prefiltered_out);

        // Without Stage-0 filter, drift is reported in `skipped_outside_roots` and rejected!
        let rep_no_q = search_sessions(
            &roots,
            &SearchOptions {
                discover: DiscoverOptions {
                    claude_dir: Some(claude_dir),
                    ..DiscoverOptions::default()
                },
                ..SearchOptions::default()
            },
        )
        .expect("search no q");
        assert!(rep_no_q.hits.is_empty());
        assert_eq!(rep_no_q.skipped_outside_roots, 1);
    }

    #[test]
    fn malformed_header_line_with_cwd_fails_closed() {
        let dir = tempdir().expect("tempdir");
        let allowed = dir.path().join("allowed_repo");
        let outside = dir.path().join("outside_repo");
        let claude_dir = dir.path().join("claude_projects");
        for d in [&allowed, &outside, &claude_dir] {
            fs::create_dir_all(d).expect("mkdir");
        }

        // Line 1 is valid in `allowed`, line 2 is malformed JSON containing `"cwd":"<outside>"`!
        let body = format!(
            "{}\n{{\"cwd\":\"{}\", BROKEN_JSON_TRUNCATED\n",
            json!({"type": "user", "sessionId": "hdr-malformed", "cwd": allowed, "message": {"role": "user", "content": "needle"}}),
            outside.display()
        );
        fs::write(claude_dir.join("malformed_hdr.jsonl"), body).expect("write malformed");

        let roots = AllowRoots::try_new(std::slice::from_ref(&allowed)).expect("roots");
        let rep = search_sessions(
            &roots,
            &SearchOptions {
                discover: DiscoverOptions {
                    claude_dir: Some(claude_dir),
                    ..DiscoverOptions::default()
                },
                query: Some("needle".to_owned()),
                ..SearchOptions::default()
            },
        )
        .expect("search malformed hdr");
        assert!(rep.hits.is_empty());
        assert_eq!(rep.skipped_outside_roots, 1);
    }

    #[test]
    fn opaque_ciphertext_unicode_escape_and_whitespace_preservation() {
        let dir = tempdir().expect("tempdir");
        let allowed = dir.path().join("repo");
        let codex_dir = dir.path().join("codex");
        let claude_dir = dir.path().join("claude");
        for d in [&allowed, &codex_dir, &claude_dir] {
            fs::create_dir_all(d).expect("mkdir");
        }

        // Session 1: `\u0065ncrypted_content` (Unicode-escaped opaque key) must NOT count!
        fs::write(
            codex_dir.join("unicode_cipher.jsonl"),
            format!(
                "{}\n{{\"type\":\"response_item\",\"payload\":{{\"type\":\"reasoning\",\"\\u0065ncrypted_content\":\"AAA_CIPHER_NEEDLE_BBB\"}}}}\n",
                json!({"type": "session_meta", "payload": {"id": "u-cipher", "cwd": allowed, "source": "cli"}}),
            ),
        )
        .expect("write unicode cipher");

        // Session 2: custom spacing & key order (`z_first` before `a_second`) + `signature` BEFORE `type: "thinking"`
        let raw_line2 = format!(
            r#"{{ "z_first" : "hello" , "type" : "assistant" , "cwd" : {} , "message" : {{ "role" : "assistant" , "content" : [ {{ "signature" : "SIG_CIPHER_NEEDLE" , "type" : "thinking" , "thinking" : "ok" }} , {{ "type" : "text" , "text" : "CIPHER_NEEDLE" }} ] }} , "a_second" : "world" }}"#,
            serde_json::to_string(&allowed.display().to_string()).expect("json allowed")
        );
        fs::write(
            claude_dir.join("order_preserved.jsonl"),
            format!(
                "{}\n{raw_line2}\n",
                json!({"type": "user", "sessionId": "order-ok", "cwd": allowed, "message": {"role": "user", "content": "hi"}})
            ),
        )
        .expect("write order_preserved");

        let roots = AllowRoots::try_new(std::slice::from_ref(&allowed)).expect("roots");

        // 1. CIPHER_NEEDLE excludes unicode_cipher and counts only the visible hit (1, not 2!)
        let rep = search_sessions(
            &roots,
            &SearchOptions {
                discover: DiscoverOptions {
                    claude_dir: Some(claude_dir.clone()),
                    codex_dir: Some(codex_dir),
                    ..DiscoverOptions::default()
                },
                query: Some("CIPHER_NEEDLE".to_owned()),
                ..SearchOptions::default()
            },
        )
        .expect("search cipher");
        assert_eq!(rep.hits.len(), 1);
        assert_eq!(rep.hits[0].session_id.as_deref(), Some("order-ok"));
        assert_eq!(rep.hits[0].match_count, 1);

        // 2. Key-order + spacing query matches raw line even when opaque field was blanked!
        let rep_order = search_sessions(
            &roots,
            &SearchOptions {
                discover: DiscoverOptions {
                    claude_dir: Some(claude_dir),
                    ..DiscoverOptions::default()
                },
                query: Some(r#""z_first" : "hello".*"a_second" : "world""#.to_owned()),
                regex: true,
                ..SearchOptions::default()
            },
        )
        .expect("search key order");
        assert_eq!(rep_order.hits.len(), 1);
        assert_eq!(rep_order.hits[0].match_count, 1);
    }

    #[test]
    fn stage0_pushdown_handles_escaped_whitespace_and_unicode_escapes() {
        let te = tool_error_pushdown_re();
        for sample in [
            r#"{"is_error":true}"#,
            r#"{"is_error" : true}"#,
            r#"{"isError":true}"#,
            r#"{"state":{"status":"error"}}"#,
            r#"{"exit_code":1}"#,
            r#"{"output":"{\"exit_code\":2,\"output\":\"x\"}"}"#,
            r#"{"success":false}"#,
            r#"{"output":"{\"success\":false,\"output\":\"x\"}"}"#,
            r#"{"output":"Process exited with code 127\nOutput:\n"}"#,
            r#"{"output":"Exit code:\t1\nOutput:\n"}"#,
            r#"{"output":"Exit code:\u00201\nOutput:\n"}"#,
            r#"{"\u0069s_error":true}"#,
            r#"{"output":[{"type":"input_text","text":"Script failed\n"}]}"#,
        ] {
            assert!(
                te.is_match(sample.as_bytes()),
                "tool_error pushdown missed: {sample}"
            );
        }
        // Zero-exit / non-error / ANSI escape `\u001b` must stay rejected!
        for non_err in [
            r#"{"is_error":false}"#,
            r#"{"exit_code":0}"#,
            r#"{"output":"Exit code: 0\nOutput:\nok"}"#,
            r#"{"output":"\u001b[32mPASS\u001b[0m"}"#,
            r#"{"state":{"status":"completed"}}"#,
        ] {
            assert!(
                !te.is_match(non_err.as_bytes()),
                "tool_error pushdown unexpectedly matched non-error: {non_err}"
            );
        }

        // Stop reason pushdown covers escaped whitespace and `\uXXXX` ASCII escapes
        for (filter, sample) in [
            (
                StopReasonFilter::Completed,
                r#"{"stop_reason":"\nend_turn\t"}"#,
            ),
            (
                StopReasonFilter::Cancelled,
                r#"{"stop_reason":"\u0061borted"}"#,
            ),
            (
                StopReasonFilter::Errored,
                r#"{"\u0069sApiErrorMessage":true}"#,
            ),
        ] {
            let re = build_stop_reason_pushdown_re(&[filter]).expect("pushdown re");
            assert!(
                re.is_match(sample.as_bytes()),
                "stop_reason {filter:?} pushdown missed: {sample}"
            );
        }
    }

    #[test]
    fn next_q_hit_handles_zero_width_eol_anchors_and_blank_lines() {
        let dir = tempdir().expect("tempdir");
        let allowed = dir.path().join("repo");
        let claude_dir = dir.path().join("claude");
        fs::create_dir_all(&allowed).expect("mkdir allowed");
        fs::create_dir_all(&claude_dir).expect("mkdir claude");

        let mut lines = Vec::new();
        for i in 0..25 {
            if i == 3 || i == 20 {
                lines.push(String::new()); // blank lines
            }
            lines.push(
                json!({
                    "type": "user",
                    "sessionId": "eol-sess",
                    "cwd": allowed,
                    "message": {"role": "user", "content": format!("msg-{i}")}
                })
                .to_string(),
            );
        }
        fs::write(claude_dir.join("eol.jsonl"), lines.join("\n") + "\n").expect("write eol");

        let roots = AllowRoots::try_new(std::slice::from_ref(&allowed)).expect("roots");
        // Zero-width `$` must match EVERY single non-empty JSONL line (all 25)!
        let rep = search_sessions(
            &roots,
            &SearchOptions {
                discover: DiscoverOptions {
                    claude_dir: Some(claude_dir),
                    ..DiscoverOptions::default()
                },
                query: Some("$".to_owned()),
                regex: true,
                ..SearchOptions::default()
            },
        )
        .expect("eol regex search");
        assert_eq!(rep.hits.len(), 1);
        assert_eq!(rep.hits[0].matched_records, 25);
        assert_eq!(rep.hits[0].match_count, 25);
    }

    #[test]
    fn session_id_and_display_sanitization_strip_secrets_and_control_chars() {
        // Safe IDs pass
        assert_eq!(
            sanitize_session_id("sess-abc_123.v2"),
            Some("sess-abc_123.v2".to_owned())
        );
        // Control chars, whitespace, URLs, oversized strings, and emails are rejected
        assert_eq!(sanitize_session_id("sess\x1b[31mred"), None);
        assert_eq!(sanitize_session_id("sess with spaces"), None);
        assert_eq!(sanitize_session_id("alice@example.org"), None);
        assert_eq!(sanitize_session_id(&"a".repeat(161)), None);
        assert_eq!(sanitize_display_text("ok\x1b[31m\r\npath"), "ok[31mpath");
    }

    #[test]
    fn search_filters_by_signals_origin_and_coding_only() {
        let dir = tempdir().expect("tempdir");
        let allowed = dir.path().join("repo");
        let codex_dir = dir.path().join("codex");
        fs::create_dir_all(&allowed).expect("mkdir allowed");
        fs::create_dir_all(&codex_dir).expect("mkdir codex");

        fs::write(
            codex_dir.join("guardian.jsonl"),
            format!(
                "{}\n{}\n",
                json!({"type": "session_meta", "payload": {"id": "guard-1", "cwd": allowed, "source": {"subagent": {"other": "guardian"}}}}),
                json!({"type": "event_msg", "payload": {"type": "task_complete"}})
            ),
        )
        .expect("write guardian");

        fs::write(
            codex_dir.join("main_err.jsonl"),
            format!(
                "{}\n{}\n{}\n{}\n",
                json!({"type": "session_meta", "payload": {"id": "main-err", "cwd": allowed, "source": "cli"}}),
                json!({"type": "event_msg", "payload": {"type": "user_message", "message": "run tests"}}),
                json!({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1", "output": "Exit code: 1\nOutput:\nfailed"}}),
                json!({"type": "event_msg", "payload": {"type": "turn_aborted"}})
            ),
        )
        .expect("write main_err");

        let roots = AllowRoots::try_new(std::slice::from_ref(&allowed)).expect("roots");

        let all = search_sessions(
            &roots,
            &SearchOptions {
                discover: DiscoverOptions {
                    codex_dir: Some(codex_dir.clone()),
                    ..DiscoverOptions::default()
                },
                ..SearchOptions::default()
            },
        )
        .expect("search all");
        assert_eq!(all.hits.len(), 2);

        let coding = search_sessions(
            &roots,
            &SearchOptions {
                discover: DiscoverOptions {
                    codex_dir: Some(codex_dir.clone()),
                    ..DiscoverOptions::default()
                },
                coding_only: true,
                ..SearchOptions::default()
            },
        )
        .expect("search coding");
        assert_eq!(coding.hits.len(), 1);
        assert_eq!(coding.hits[0].session_id.as_deref(), Some("main-err"));

        let filtered = search_sessions(
            &roots,
            &SearchOptions {
                discover: DiscoverOptions {
                    codex_dir: Some(codex_dir),
                    ..DiscoverOptions::default()
                },
                has_tool_errors: true,
                ended_on_tool_error: true,
                stop_reasons: vec![StopReasonFilter::Cancelled],
                min_user_turns: Some(1),
                ..SearchOptions::default()
            },
        )
        .expect("search filtered");
        assert_eq!(filtered.hits.len(), 1);
        assert_eq!(filtered.hits[0].signals.tool_errors, 1);
        assert_eq!(filtered.hits[0].signals.last_tool_errored, Some(true));
        assert_eq!(filtered.hits[0].signals.last_stop_reason, Some("cancelled"));
    }

    #[test]
    fn safe_role_bucket_never_passes_through_untrusted_type_strings() {
        let evil = json!({"type": "SECRET_TYPE_VALUE_XYZ", "content": "hi"});
        assert_eq!(safe_role_bucket(&evil), "other");
    }

    #[test]
    fn tool_error_pushdown_matches_escaped_whitespace_in_codex_json_output() {
        let re = tool_error_pushdown_re();
        let exit_code_pretty = br#"{"type":"response_item","payload":{"type":"function_call_output","output":"{\n  \"exit_code\":\n  1,\n  \"output\": \"err\"\n}"}}"#;
        let success_pretty = br#"{"type":"response_item","payload":{"type":"function_call_output","output":"{\n  \"success\":\n  false,\n  \"output\": \"err\"\n}"}}"#;
        assert!(re.is_match(exit_code_pretty));
        assert!(re.is_match(success_pretty));
    }
}
