//! Syntax-preserving structural JSONL redaction (`TC-SPEC-002 §1.4` + Gate 1).
//!
//! - Parses each JSONL line structurally.
//! - Recursively decodes nested JSON-in-string fields (e.g., tool `arguments` with
//!   `\u0041` escapes, escaped quotes, and numeric PII fields like `"phone": 15551234567`)
//!   up to depth 4, redacts decoded leaves in one batched `PiiDetector::detect_batch`
//!   pass, preserves `locked=true` credential precedence, and re-serializes 100% valid JSON.
//! - Handles `opaque_ciphertext = omit | retain` without ever corrupting retained ciphertext.

use crate::detector::{PiiDetector, Span, SpanLabel, apply_spans, merge_spans};
use crate::discover::{Harness, detect_harness_from_value};
use crate::error::CollectorError;
use crate::privacy::{Assessment, Policy};
use crate::provenance::AllowRoots;
use crate::trace_rules;
use clap::ValueEnum;
use regex::Regex;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Maximum recursion depth for decoding nested JSON-in-string fields.
const MAX_NESTED_JSON_DEPTH: usize = 4;

/// Minimum raw JSONL byte size before parallelizing line parsing across worker threads.
const PARALLEL_PARSE_MIN_BYTES: usize = 256 * 1024;

/// Maximum per-worker cached raw workspace path strings confirmed inside `allow_roots`.
const MAX_ALLOWED_PATH_CACHE_ENTRIES: usize = 4_096;

/// Maximum per-session cached safe structural metadata identifiers.
const MAX_SAFE_META_CACHE_ENTRIES: usize = 4_096;

/// Maximum per-session cached pseudonymized source IDs.
const MAX_PSEUDONYM_CACHE_ENTRIES: usize = 65_536;

/// Maximum number of unique string leaves cached in the per-session dedup table.
const MAX_DEDUP_CACHE_ENTRIES: usize = 65_536;

/// Maximum total UTF-8 bytes indexed in the per-session dedup table (64 MiB).
const MAX_DEDUP_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Policy for uninspectable encrypted reasoning/thinking blobs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OpaqueCiphertextPolicy {
    /// Replace opaque ciphertext with `[OMITTED:opaque_ciphertext]`.
    #[default]
    Omit,
    /// Preserve opaque ciphertext verbatim (never passed to neural PII/regex redaction).
    Retain,
}

impl OpaqueCiphertextPolicy {
    /// Canonical string for `envelope.json`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Omit => "omit",
            Self::Retain => "retain",
        }
    }
}

/// ATIF v2.0 `FieldModification` record attached to redacted/omitted fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FieldModification {
    pub strategy: &'static str,
    pub reason: &'static str,
    pub code: String,
    pub count: usize,
}

/// Result of structurally redacting a single JSONL trace file.
#[derive(Debug)]
pub struct RedactedTrace {
    pub harness: Harness,
    pub records: Vec<Value>,
    pub per_record_modifications: Vec<BTreeMap<String, FieldModification>>,
    pub omissions: BTreeMap<String, usize>,
    pub held_for_review: bool,
    pub opaque_ciphertext_policy: OpaqueCiphertextPolicy,
    pub detector_name: &'static str,
    pub verified_model_revision: Option<String>,
    pub scanned_string_leaves: usize,
}

/// Options for [`redact_jsonl`].
#[derive(Debug, Clone, Copy)]
pub struct RedactOptions {
    pub opaque_ciphertext: OpaqueCiphertextPolicy,
}

#[derive(Debug, Clone, Copy)]
enum LeafTarget {
    Record(usize),
    Nested(usize),
}

#[derive(Debug)]
struct NestedDoc {
    parent: LeafTarget,
    parent_pointer: String,
    value: Value,
    modified: bool,
}

#[derive(Debug)]
struct LeafEntry {
    rec_idx: usize,
    target: LeafTarget,
    pointer: String,
    /// `None` when identical to `pointer` (all top-level leaves).
    atif_pointer: Option<String>,
    text: String,
    sensitive_key_label: Option<SpanLabel>,
}

impl LeafEntry {
    #[inline]
    fn atif_pointer(&self) -> &str {
        self.atif_pointer.as_deref().unwrap_or(&self.pointer)
    }
}

struct ValidatedSource {
    records: Vec<Value>,
    harness: Harness,
    session_cwd: Option<PathBuf>,
}

struct ChunkValidation {
    records: Vec<Value>,
    record_count: usize,
    harness: Harness,
    session_cwd: Option<PathBuf>,
    antigravity_session_id: Option<String>,
}

/// Split `raw_jsonl` on exact `\n` boundaries into balanced chunks, returning
/// `(chunk_str, first_line_idx)` where `first_line_idx` is the exact 0-based line
/// index matching `raw_jsonl.lines().enumerate()`.
fn split_jsonl_chunks(raw_jsonl: &str, max_workers: usize) -> Vec<(&str, usize)> {
    let n = raw_jsonl.len();
    if n == 0 {
        return Vec::new();
    }
    if max_workers <= 1 || n < PARALLEL_PARSE_MIN_BYTES {
        return vec![(raw_jsonl, 0)];
    }

    let bytes = raw_jsonl.as_bytes();
    let target_chunks = if n >= 2 * 1024 * 1024 {
        max_workers * 2
    } else {
        max_workers
    };
    let chunk_size = (n / target_chunks).max(128 * 1024);

    let mut chunks = Vec::with_capacity(target_chunks + 1);
    let mut pos = 0usize;
    let mut line_offset = 0usize;
    while pos < n {
        let ideal_end = pos.saturating_add(chunk_size);
        let end = match bytes.get(ideal_end..) {
            None => n,
            Some(tail) => match tail.iter().position(|&b| b == b'\n') {
                Some(rel) => ideal_end + rel + 1,
                None => n,
            },
        };
        let slice = raw_jsonl.get(pos..end).unwrap_or_default();
        let nl_count = bytes
            .get(pos..end)
            .unwrap_or_default()
            .iter()
            .filter(|&&b| b == b'\n')
            .count();
        chunks.push((slice, line_offset));
        line_offset += nl_count;
        pos = end;
    }
    chunks
}

fn parse_validate_chunk(
    chunk: &str,
    first_line_idx: usize,
    source_path: &Path,
    allow_roots: &AllowRoots,
    retain_records: bool,
) -> Result<ChunkValidation, CollectorError> {
    let mut records: Vec<Value> = Vec::new();
    let mut record_count = 0usize;
    let mut harness = Harness::Unknown;
    let mut session_cwd: Option<PathBuf> = None;
    let mut antigravity_session_id: Option<String> = None;
    let mut allowed_raw_cache: HashSet<String> = HashSet::new();
    let mut ptr_buf = String::with_capacity(128);

    for (local_idx, line) in chunk.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let idx = first_line_idx + local_idx;
        let val: Value =
            serde_json::from_str(trimmed).map_err(|e| CollectorError::InvalidInput {
                message: format!(
                    "malformed JSON at {}:{}: {e}",
                    source_path.display(),
                    idx + 1
                ),
                hint: "ensure --source points to a valid UTF-8 JSONL trace file".to_owned(),
            })?;
        if harness == Harness::Unknown {
            harness = detect_harness_from_value(&val);
        }
        if antigravity_session_id.is_none()
            && let Some(id) = crate::harnesses::antigravity::extract_antigravity_session_id(&val)
        {
            antigravity_session_id = Some(id.to_owned());
        }

        ptr_buf.clear();
        visit_workspace_path_strs(&val, None, &mut ptr_buf, &mut |raw_ws| {
            // Fast path: raw workspace path string already confirmed inside `allow_roots`
            // on this worker and `session_cwd` is already populated.
            if session_cwd.is_some() && allowed_raw_cache.contains(raw_ws) {
                return Ok(());
            }
            let cwd = crate::provenance::normalize_workspace_path_for_check(raw_ws);
            // Enforce allow_roots on EVERY explicit workspace/directory path on EVERY record.
            if !allow_roots.contains(&cwd) {
                let hint = if crate::provenance::is_non_local_or_invalid_uri(&cwd) {
                    "only local filesystem paths and local file:// URIs inside --allow-root are allowed"
                        .to_owned()
                } else {
                    format!(
                        "pass --allow-root {} if you intentionally want to prepare this project's trace",
                        cwd.display()
                    )
                };
                return Err(CollectorError::SafetyBlock {
                    code: "outside_allow_roots",
                    message: format!(
                        "record {} workspace path '{}' is outside --allow-root",
                        idx + 1,
                        cwd.display()
                    ),
                    hint,
                });
            }
            if allowed_raw_cache.len() < MAX_ALLOWED_PATH_CACHE_ENTRIES
                && !allowed_raw_cache.contains(raw_ws)
            {
                allowed_raw_cache.insert(raw_ws.to_owned());
            }
            if session_cwd.is_none() {
                session_cwd = Some(cwd);
            }
            Ok(())
        })?;

        record_count += 1;
        if retain_records {
            records.push(val);
        }
    }

    Ok(ChunkValidation {
        records,
        record_count,
        harness,
        session_cwd,
        antigravity_session_id,
    })
}

/// Parse a JSONL trace and enforce `--allow-root` across every explicit
/// workspace/directory path on every record (and Antigravity
/// `conversation_summaries.db` `workspace_uris` when present) without loading
/// neural weights.
///
/// # Errors
/// Returns [`CollectorError::InvalidInput`] on malformed/empty JSONL or
/// [`CollectorError::SafetyBlock`] (`outside_allow_roots`) if any recorded
/// workspace path (or the fallback source path) falls outside `allow_roots`.
pub fn validate_jsonl_allow_roots(
    raw_jsonl: &str,
    source_path: &Path,
    allow_roots: &AllowRoots,
) -> Result<(), CollectorError> {
    let _ = parse_and_validate_allow_roots_impl(raw_jsonl, source_path, allow_roots, false)?;
    Ok(())
}

fn parse_and_validate_allow_roots(
    raw_jsonl: &str,
    source_path: &Path,
    allow_roots: &AllowRoots,
) -> Result<ValidatedSource, CollectorError> {
    parse_and_validate_allow_roots_impl(raw_jsonl, source_path, allow_roots, true)
}

fn parse_and_validate_allow_roots_impl(
    raw_jsonl: &str,
    source_path: &Path,
    allow_roots: &AllowRoots,
    retain_records: bool,
) -> Result<ValidatedSource, CollectorError> {
    let max_workers = if retain_records { 8 } else { 16 };
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .clamp(1, max_workers);
    let chunks = split_jsonl_chunks(raw_jsonl, workers);

    let chunk_results: Vec<Result<ChunkValidation, CollectorError>> = if chunks.len() <= 1 {
        chunks
            .into_iter()
            .map(|(chunk, first_line)| {
                parse_validate_chunk(chunk, first_line, source_path, allow_roots, retain_records)
            })
            .collect()
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = chunks
                .into_iter()
                .map(|(chunk, first_line)| {
                    scope.spawn(move || {
                        parse_validate_chunk(
                            chunk,
                            first_line,
                            source_path,
                            allow_roots,
                            retain_records,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(res) => res,
                    Err(payload) => std::panic::resume_unwind(payload),
                })
                .collect()
        })
    };

    // Merge chunk outcomes in exact input order so the lowest line-number error,
    // first harness, first Antigravity session ID, and first `session_cwd` are 100% deterministic.
    let mut validated_chunks = Vec::with_capacity(chunk_results.len());
    let mut total_records = 0usize;
    let mut harness = Harness::Unknown;
    let mut session_cwd: Option<PathBuf> = None;
    let mut antigravity_session_id: Option<String> = None;

    for res in chunk_results {
        let c = res?;
        if harness == Harness::Unknown && c.harness != Harness::Unknown {
            harness = c.harness;
        }
        if antigravity_session_id.is_none() && c.antigravity_session_id.is_some() {
            antigravity_session_id = c.antigravity_session_id;
        }
        if session_cwd.is_none() && c.session_cwd.is_some() {
            session_cwd = c.session_cwd;
        }
        total_records += c.record_count;
        if retain_records {
            validated_chunks.push(c.records);
        }
    }

    let mut records = if retain_records {
        let mut all = Vec::with_capacity(total_records);
        for chunk_recs in validated_chunks {
            all.extend(chunk_recs);
        }
        all
    } else {
        Vec::new()
    };

    if harness == Harness::Unknown
        && crate::harnesses::antigravity::is_antigravity_filename(source_path)
    {
        harness = Harness::Antigravity;
    }

    if harness == Harness::Antigravity
        || crate::harnesses::antigravity::is_antigravity_filename(source_path)
    {
        let candidates = crate::harnesses::antigravity::resolve_antigravity_cwds_for_path(
            source_path,
            antigravity_session_id.as_deref(),
        );
        for candidate in &candidates {
            if !allow_roots.contains(candidate) {
                let hint = if crate::provenance::is_non_local_or_invalid_uri(candidate) {
                    "only local filesystem paths and local file:// URIs inside --allow-root are allowed"
                        .to_owned()
                } else {
                    format!(
                        "pass --allow-root {} if you intentionally want to prepare this project's trace",
                        candidate.display()
                    )
                };
                return Err(CollectorError::SafetyBlock {
                    code: "outside_allow_roots",
                    message: format!(
                        "session workspace path '{}' is outside --allow-root",
                        candidate.display()
                    ),
                    hint,
                });
            }
        }
        if session_cwd.is_none()
            && let Some(first) = candidates.into_iter().next()
        {
            session_cwd = Some(first);
        }
    }

    if total_records == 0 {
        return Err(CollectorError::InvalidInput {
            message: format!("source trace is empty: {}", source_path.display()),
            hint: "provide a non-empty Claude Code or Codex JSONL file to --source".to_owned(),
        });
    }

    if let Some(cwd) = &session_cwd {
        if !allow_roots.contains(cwd) {
            return Err(CollectorError::SafetyBlock {
                code: "outside_allow_roots",
                message: format!("session cwd '{}' is outside --allow-root", cwd.display()),
                hint: format!(
                    "pass --allow-root {} if you intentionally want to prepare this project's trace",
                    cwd.display()
                ),
            });
        }
    } else if !allow_roots.contains(source_path) {
        return Err(CollectorError::SafetyBlock {
            code: "outside_allow_roots",
            message: format!(
                "source '{}' has no recorded cwd and lies outside --allow-root",
                source_path.display()
            ),
            hint: "pass --allow-root <dir> covering the trace's project directory".to_owned(),
        });
    }

    // Silence unused mutability when `retain_records` is false.
    let _ = &mut records;

    Ok(ValidatedSource {
        records,
        harness,
        session_cwd,
    })
}

/// Parse and structurally redact a synthetic Claude Code or Codex JSONL trace.
///
/// # Errors
/// - [`CollectorError::InvalidInput`] on empty or malformed JSONL.
/// - [`CollectorError::SafetyBlock`] if the session's recorded `cwd` (or fallback
///   source path) falls outside `allow_roots`.
/// - [`CollectorError::Detector`] if the neural/rule detector fails.
pub fn redact_jsonl(
    raw_jsonl: &str,
    source_path: &Path,
    allow_roots: &AllowRoots,
    detector: &dyn PiiDetector,
    opts: RedactOptions,
) -> Result<RedactedTrace, CollectorError> {
    let (trace, _) = assess_jsonl(
        raw_jsonl,
        source_path,
        allow_roots,
        detector,
        opts,
        &Policy::default(),
        None,
    )?;
    trace.ok_or_else(|| CollectorError::SafetyBlock {
        code: "privacy_review_required",
        message: "Optional privacy warnings require a decision.".into(),
        hint: "Run assess to inspect the private summary.".into(),
    })
}

/// Apply the same policy for preflight and packaging. Unresolved warnings never
/// return a packagable trace. Final secret scanning remains a packaging gate.
pub fn assess_jsonl(
    raw_jsonl: &str,
    source_path: &Path,
    allow_roots: &AllowRoots,
    detector: &dyn PiiDetector,
    opts: RedactOptions,
    policy: &Policy,
    accepted: Option<&str>,
) -> Result<(Option<RedactedTrace>, Assessment), CollectorError> {
    let mut assessment = Assessment::default();
    let ValidatedSource {
        mut records,
        harness,
        session_cwd,
    } = parse_and_validate_allow_roots(raw_jsonl, source_path, allow_roots)?;

    let mut omissions: BTreeMap<String, usize> = BTreeMap::new();
    let mut per_record_modifications: Vec<BTreeMap<String, FieldModification>> =
        vec![BTreeMap::new(); records.len()];
    let mut held_for_review = false;
    let mut leaves: Vec<LeafEntry>;
    let mut nested_docs: Vec<NestedDoc>;
    let mut pending_numerics: Vec<PendingNumeric> = Vec::new();
    let session_id_salt = uuid::Uuid::new_v4().as_bytes().to_vec();

    // Pass 1: Structural traversal (handling opaque ciphertext, ignored files,
    // numeric PII scalars, per-session ID pseudonymization, and recursive nested JSON-in-string decoding).
    let walk_workers = if records.len() < 256 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, 8)
    };
    let per_worker_pseudonym_cap = (MAX_PSEUDONYM_CACHE_ENTRIES / walk_workers).max(1024);
    if walk_workers <= 1 {
        let mut out = walk_record_chunk(
            0,
            &mut records,
            &mut per_record_modifications,
            policy,
            allow_roots,
            session_cwd.as_deref(),
            opts.opaque_ciphertext,
            &session_id_salt,
            per_worker_pseudonym_cap,
        );
        omissions = out.omissions;
        held_for_review = out.held_for_review;
        leaves = out.leaves;
        nested_docs = out.nested_docs;
        pending_numerics.append(&mut out.pending_numerics);
    } else {
        let chunk_size = records.len().div_ceil(walk_workers);
        let chunk_outputs: Vec<WalkChunkOutput> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(walk_workers);
            let mut rec_offset = 0usize;
            for (rec_chunk, mod_chunk) in records
                .chunks_mut(chunk_size)
                .zip(per_record_modifications.chunks_mut(chunk_size))
            {
                let start_idx = rec_offset;
                rec_offset += rec_chunk.len();
                let session_cwd_ref = session_cwd.as_deref();
                let salt_ref = session_id_salt.as_slice();
                let opaque = opts.opaque_ciphertext;
                handles.push(scope.spawn(move || {
                    walk_record_chunk(
                        start_idx,
                        rec_chunk,
                        mod_chunk,
                        policy,
                        allow_roots,
                        session_cwd_ref,
                        opaque,
                        salt_ref,
                        per_worker_pseudonym_cap,
                    )
                }));
            }
            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(v) => v,
                    Err(payload) => std::panic::resume_unwind(payload),
                })
                .collect()
        });

        let total_leaves: usize = chunk_outputs.iter().map(|c| c.leaves.len()).sum();
        let total_nested: usize = chunk_outputs.iter().map(|c| c.nested_docs.len()).sum();
        leaves = Vec::with_capacity(total_leaves);
        nested_docs = Vec::with_capacity(total_nested);
        for c in chunk_outputs {
            let doc_offset = nested_docs.len();
            held_for_review |= c.held_for_review;
            for (k, v) in c.omissions {
                *omissions.entry(k).or_insert(0) += v;
            }
            for mut nd in c.nested_docs {
                if let LeafTarget::Nested(p_idx) = nd.parent {
                    nd.parent = LeafTarget::Nested(p_idx + doc_offset);
                }
                nested_docs.push(nd);
            }
            for mut leaf in c.leaves {
                if let LeafTarget::Nested(d_idx) = leaf.target {
                    leaf.target = LeafTarget::Nested(d_idx + doc_offset);
                }
                leaves.push(leaf);
            }
            for mut num in c.pending_numerics {
                if let LeafTarget::Nested(d_idx) = num.target {
                    num.target = LeafTarget::Nested(d_idx + doc_offset);
                }
                pending_numerics.push(num);
            }
        }
    }

    // Replay numeric PII / context-flagged numeric scalars in exact record order.
    for num in pending_numerics {
        let omit = assessment.context(policy, num.rec_idx, &num.atif_pointer, &num.digits);
        let mut replacement: Option<String> = None;
        if let Some(label) = num.sensitive_key_label {
            let should_redact = match label {
                SpanLabel::Phone => num.digits.len() >= 10,
                SpanLabel::GovId | SpanLabel::Financial => num.digits.len() >= 9,
                _ if label.is_secret() => num.digits.len() >= 4,
                _ => false,
            };
            if should_redact
                && assessment.span(
                    policy,
                    label,
                    num.rec_idx,
                    &num.atif_pointer,
                    0..num.digits.len(),
                    omit,
                )
                && !omit
            {
                replacement = Some(label.placeholder().to_owned());
                let cat = label.omission_category();
                if let Some(cnt) = omissions.get_mut(cat) {
                    *cnt += 1;
                } else {
                    omissions.insert(cat.to_owned(), 1);
                }
                if let Some(rec_mods) = per_record_modifications.get_mut(num.rec_idx) {
                    rec_mods.insert(
                        num.atif_pointer.clone(),
                        FieldModification {
                            strategy: "masked",
                            reason: label.atif_reason(),
                            code: label.as_code().to_owned(),
                            count: 1,
                        },
                    );
                }
            }
        }
        if omit && let Some(rec_mods) = per_record_modifications.get_mut(num.rec_idx) {
            replacement = Some(omit_context(&mut omissions, rec_mods, &num.atif_pointer));
        }
        if let Some(new_val) = replacement {
            match num.target {
                LeafTarget::Record(r_idx) => {
                    if let Some(rec) = records.get_mut(r_idx)
                        && let Some(slot) = rec.pointer_mut(&num.pointer)
                    {
                        *slot = Value::String(new_val);
                    }
                }
                LeafTarget::Nested(doc_idx) => {
                    if let Some(doc) = nested_docs.get_mut(doc_idx)
                        && let Some(slot) = doc.value.pointer_mut(&num.pointer)
                    {
                        *slot = Value::String(new_val);
                        doc.modified = true;
                    }
                }
            }
        }
    }

    // Pass 2: Per-session bounded deduplication cache + batched neural & deterministic detection
    // across all top-level & nested leaves. Identical repeated strings (system prompts, tool
    // definitions, repeated tool outputs/paths) only run through `eg2cpu` + `trace_rules` ONCE.
    let est_unique = leaves.len().min(MAX_DEDUP_CACHE_ENTRIES);
    let mut dedup_map: HashMap<&str, usize> = HashMap::with_capacity(est_unique);
    let mut dedup_bytes: usize = 0;
    let mut unique_slices: Vec<&str> = Vec::with_capacity(est_unique);
    let mut leaf_to_unique: Vec<usize> = Vec::with_capacity(leaves.len());

    for leaf in &leaves {
        let s = leaf.text.as_str();
        if let Some(&u_idx) = dedup_map.get(s) {
            leaf_to_unique.push(u_idx);
        } else {
            let u_idx = unique_slices.len();
            unique_slices.push(s);
            if dedup_map.len() < MAX_DEDUP_CACHE_ENTRIES
                && dedup_bytes.saturating_add(s.len()) <= MAX_DEDUP_CACHE_BYTES
            {
                dedup_map.insert(s, u_idx);
                dedup_bytes = dedup_bytes.saturating_add(s.len());
            }
            leaf_to_unique.push(u_idx);
        }
    }

    let (unique_detected, maybe_locked) = detector.detect_batch_with_locked(&unique_slices)?;

    // Capture locked credential spans from deterministic credential rules ONCE per unique leaf
    // so semantic vetoes can never drop a real credential. Built-in detectors (`RulesOnlyDetector`,
    // `Eg2CpuDetector`) return `Some` from their single rule pass; custom detectors fall back
    // to a parallel secret-only rule pass.
    let unique_locked: crate::detector::SpanBatch = match maybe_locked {
        Some(locked) => locked,
        None => compute_locked_secret_spans_parallel(&unique_slices),
    };

    // Sound parallel prefilter for `Assessment::context` text patterns (`INTERNAL`, `REFERENCE`,
    // and user-supplied `policy` terms) across deduplicated unique leaves so Pass 3 skips
    // single-threaded regex scans on leaves that cannot possibly match any context rule.
    let unique_context_text_hit = compute_context_text_hits_parallel(&unique_slices, policy);

    // Pass 3: Merge locked credential spans with detector output and write back.
    for (leaf, &u_idx) in leaves.iter().zip(&leaf_to_unique) {
        let (Some(det_spans), Some(lock_spans), Some(&ctx_text_hit)) = (
            unique_detected.get(u_idx),
            unique_locked.get(u_idx),
            unique_context_text_hit.get(u_idx),
        ) else {
            continue;
        };
        let atif_ptr = leaf.atif_pointer();
        let may_hit_context = ctx_text_hit || pointer_has_context_field(atif_ptr);

        if det_spans.is_empty() && lock_spans.is_empty() && leaf.sensitive_key_label.is_none() {
            if !may_hit_context {
                continue;
            }
            let omit = assessment.context(policy, leaf.rec_idx, atif_ptr, &leaf.text);
            if !omit {
                continue;
            }
            let Some(rec_mods) = per_record_modifications.get_mut(leaf.rec_idx) else {
                continue;
            };
            let redacted = omit_context(&mut omissions, rec_mods, atif_ptr);
            match leaf.target {
                LeafTarget::Record(r_idx) => {
                    if let Some(rec) = records.get_mut(r_idx)
                        && let Some(slot) = rec.pointer_mut(&leaf.pointer)
                    {
                        *slot = Value::String(redacted);
                    }
                }
                LeafTarget::Nested(doc_idx) => {
                    if let Some(doc) = nested_docs.get_mut(doc_idx)
                        && let Some(slot) = doc.value.pointer_mut(&leaf.pointer)
                    {
                        *slot = Value::String(redacted);
                        doc.modified = true;
                    }
                }
            }
            continue;
        }

        let mut combined = Vec::with_capacity(det_spans.len() + lock_spans.len() + 1);
        combined.extend_from_slice(det_spans);
        combined.extend_from_slice(lock_spans);
        if let Some(key_label) = leaf.sensitive_key_label
            && !leaf.text.trim().is_empty()
            && !looks_like_reference(leaf.text.trim())
            && !combined.iter().any(|s| {
                s.start == 0
                    && s.end == leaf.text.len()
                    && (!key_label.is_secret() || s.label.is_secret())
            })
        {
            if key_label.is_secret() {
                combined.push(Span::locked_secret(0, leaf.text.len(), key_label));
            } else if key_label == SpanLabel::Phone
                && leaf
                    .text
                    .trim()
                    .trim_start_matches('+')
                    .chars()
                    .all(|c| c.is_ascii_digit() || matches!(c, '-' | ' ' | '(' | ')' | '.'))
                && leaf.text.chars().filter(char::is_ascii_digit).count() >= 10
            {
                combined.push(Span::pii(0, leaf.text.len(), SpanLabel::Phone));
            }
        }
        // Re-apply veto respecting locked=true so locked credentials can never be dropped.
        let mut final_spans = merge_spans(trace_rules::apply_veto(combined, &leaf.text));
        let omit = if may_hit_context {
            assessment.context(policy, leaf.rec_idx, atif_ptr, &leaf.text)
        } else {
            false
        };
        final_spans.retain(|span| {
            assessment.span(
                policy,
                span.label,
                leaf.rec_idx,
                atif_ptr,
                span.start..span.end,
                omit,
            )
        });
        if !omit && final_spans.is_empty() {
            continue;
        }

        let redacted = if omit {
            let Some(rec_mods) = per_record_modifications.get_mut(leaf.rec_idx) else {
                continue;
            };
            omit_context(&mut omissions, rec_mods, atif_ptr)
        } else {
            apply_spans(&leaf.text, &final_spans)
        };
        match leaf.target {
            LeafTarget::Record(r_idx) => {
                if let Some(rec) = records.get_mut(r_idx)
                    && let Some(slot) = rec.pointer_mut(&leaf.pointer)
                {
                    *slot = Value::String(redacted);
                }
            }
            LeafTarget::Nested(doc_idx) => {
                if let Some(doc) = nested_docs.get_mut(doc_idx)
                    && let Some(slot) = doc.value.pointer_mut(&leaf.pointer)
                {
                    *slot = Value::String(redacted);
                    doc.modified = true;
                }
            }
        }

        if omit {
            continue;
        }
        let Some(rec_mods) = per_record_modifications.get_mut(leaf.rec_idx) else {
            continue;
        };
        for span in &final_spans {
            let cat = span.label.omission_category();
            if let Some(cnt) = omissions.get_mut(cat) {
                *cnt += 1;
            } else {
                omissions.insert(cat.to_owned(), 1);
            }
            if let Some(entry) = rec_mods.get_mut(atif_ptr) {
                entry.count += 1;
                if span.label.is_secret() {
                    entry.reason = "secret";
                    entry.code = span.label.as_code().to_owned();
                }
            } else {
                rec_mods.insert(
                    atif_ptr.to_owned(),
                    FieldModification {
                        strategy: "masked",
                        reason: span.label.atif_reason(),
                        code: span.label.as_code().to_owned(),
                        count: 1,
                    },
                );
            }
        }
    }

    let scanned_string_leaves = leaves.len();
    drop(unique_context_text_hit);
    drop(unique_locked);
    drop(unique_detected);
    drop(leaf_to_unique);
    drop(unique_slices);
    drop(dedup_map);
    drop(leaves);

    // Pass 4: Re-serialize modified nested JSON-in-string documents from innermost to outermost.
    for idx in (0..nested_docs.len()).rev() {
        if !nested_docs[idx].modified {
            continue;
        }
        let serialized = serde_json::to_string(&nested_docs[idx].value)?;
        let parent = nested_docs[idx].parent;
        let parent_ptr = nested_docs[idx].parent_pointer.clone();
        match parent {
            LeafTarget::Record(r_idx) => {
                if let Some(slot) = records[r_idx].pointer_mut(&parent_ptr) {
                    *slot = Value::String(serialized);
                }
            }
            LeafTarget::Nested(p_idx) => {
                if let Some(slot) = nested_docs[p_idx].value.pointer_mut(&parent_ptr) {
                    *slot = Value::String(serialized);
                    nested_docs[p_idx].modified = true;
                }
            }
        }
    }
    drop(nested_docs);

    let trace = RedactedTrace {
        harness,
        records,
        per_record_modifications,
        omissions,
        held_for_review,
        opaque_ciphertext_policy: opts.opaque_ciphertext,
        detector_name: detector.name(),
        verified_model_revision: detector.verified_model_revision(),
        scanned_string_leaves,
    };
    assessment.finish(policy, raw_jsonl, &trace, accepted)?;
    Ok(((!assessment.pending()).then_some(trace), assessment))
}

struct PendingNumeric {
    rec_idx: usize,
    target: LeafTarget,
    pointer: String,
    atif_pointer: String,
    digits: String,
    sensitive_key_label: Option<SpanLabel>,
}

struct WalkChunkOutput {
    omissions: BTreeMap<String, usize>,
    held_for_review: bool,
    leaves: Vec<LeafEntry>,
    nested_docs: Vec<NestedDoc>,
    pending_numerics: Vec<PendingNumeric>,
}

#[allow(clippy::too_many_arguments)]
fn walk_record_chunk(
    start_rec_idx: usize,
    records: &mut [Value],
    per_record_modifications: &mut [BTreeMap<String, FieldModification>],
    policy: &Policy,
    allow_roots: &AllowRoots,
    session_cwd: Option<&Path>,
    opaque_policy: OpaqueCiphertextPolicy,
    session_id_salt: &[u8],
    pseudonym_cache_cap: usize,
) -> WalkChunkOutput {
    let mut omissions: BTreeMap<String, usize> = BTreeMap::new();
    let mut held_for_review = false;
    let mut leaves: Vec<LeafEntry> = Vec::with_capacity(records.len());
    let mut nested_docs: Vec<NestedDoc> = Vec::new();
    let mut pending_numerics: Vec<PendingNumeric> = Vec::new();
    let mut safe_meta_cache: HashSet<String> = HashSet::new();
    let mut pseudonym_cache: HashMap<String, String> = HashMap::new();
    let mut ptr_buf = String::with_capacity(128);
    let mut atif_buf = String::with_capacity(128);

    for (local_idx, (record, mods)) in records
        .iter_mut()
        .zip(per_record_modifications.iter_mut())
        .enumerate()
    {
        let rec_idx = start_rec_idx + local_idx;
        ptr_buf.clear();
        atif_buf.clear();
        let mut ctx = WalkContext {
            policy,
            rec_idx,
            allow_roots,
            session_cwd,
            opaque_policy,
            session_id_salt,
            omissions: &mut omissions,
            modifications: mods,
            held_for_review: &mut held_for_review,
            leaves: &mut leaves,
            nested_docs: &mut nested_docs,
            pending_numerics: &mut pending_numerics,
            safe_meta_cache: &mut safe_meta_cache,
            pseudonym_cache: &mut pseudonym_cache,
            pseudonym_cache_cap,
        };
        walk_collect(
            record,
            LeafTarget::Record(rec_idx),
            &mut ptr_buf,
            &mut atif_buf,
            None,
            0,
            &mut ctx,
        );
    }

    WalkChunkOutput {
        omissions,
        held_for_review,
        leaves,
        nested_docs,
        pending_numerics,
    }
}

/// Sound SIMD multi-substring prefilter matching a strict superset of `Assessment::context`'s
/// `INTERNAL` and `REFERENCE` patterns (zero false negatives).
fn context_text_prefilter_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)internal|confidential|unreleased|codename|\.corp|case[-#]|ticket[-#]|tenant[-_]|customer[-_]",
        )
        .expect("static context prefilter regex is valid")
    })
}

/// Zero-allocation mirror of the company/customer field-name check in `Assessment::context`.
fn pointer_has_context_field(pointer: &str) -> bool {
    for field in pointer.split('/') {
        let mut buf = [0u8; 20];
        let mut len = 0usize;
        let mut overflow = false;
        for &b in field.as_bytes() {
            if b == b'-' || b == b'_' {
                continue;
            }
            let Some(slot) = buf.get_mut(len) else {
                overflow = true;
                break;
            };
            *slot = b.to_ascii_lowercase();
            len += 1;
        }
        if overflow || !(6..=15).contains(&len) {
            continue;
        }
        if matches!(
            &buf[..len],
            b"customer"
                | b"customers"
                | b"customerid"
                | b"customername"
                | b"customeremail"
                | b"customercontact"
                | b"clientname"
                | b"clientemail"
                | b"tenantid"
                | b"tenantname"
                | b"ticketid"
                | b"caseid"
                | b"supportticket"
                | b"company"
                | b"companyname"
                | b"employer"
                | b"internalhost"
                | b"internaldomain"
                | b"privaterepo"
                | b"projectcodename"
                | b"internalurl"
        ) {
            return true;
        }
    }
    false
}

fn compute_context_text_hits_parallel(unique_slices: &[&str], policy: &Policy) -> Vec<bool> {
    let pre = context_text_prefilter_regex();
    let check_one = |s: &str| -> bool { policy.matches_term(s) || pre.is_match(s) };

    let workers = if unique_slices.len() < 128 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, 16)
    };
    if workers <= 1 {
        return unique_slices.iter().map(|s| check_one(s)).collect();
    }

    let chunk_size = unique_slices.len().div_ceil(workers);
    let mut out = vec![false; unique_slices.len()];
    std::thread::scope(|scope| {
        let handles: Vec<_> = unique_slices
            .chunks(chunk_size)
            .zip(out.chunks_mut(chunk_size))
            .map(|(chunk, out_chunk)| {
                scope.spawn(move || {
                    for (&s, slot) in chunk.iter().zip(out_chunk.iter_mut()) {
                        *slot = check_one(s);
                    }
                })
            })
            .collect();
        for h in handles {
            if let Err(payload) = h.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
    out
}

fn compute_locked_secret_spans_parallel(unique_slices: &[&str]) -> crate::detector::SpanBatch {
    let locked_one = |s: &str| -> Vec<Span> {
        let secrets = trace_rules::secret_rule_spans(s);
        if secrets.is_empty() {
            return Vec::new();
        }
        trace_rules::locked_secret_spans_from(s, &secrets)
    };

    let workers = if unique_slices.len() < 128 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, 16)
    };
    if workers <= 1 {
        return unique_slices.iter().map(|s| locked_one(s)).collect();
    }

    let chunk_size = unique_slices.len().div_ceil(workers);
    let mut out: crate::detector::SpanBatch = vec![Vec::new(); unique_slices.len()];
    std::thread::scope(|scope| {
        let handles: Vec<_> = unique_slices
            .chunks(chunk_size)
            .zip(out.chunks_mut(chunk_size))
            .map(|(chunk, out_chunk)| {
                scope.spawn(move || {
                    for (&s, slot) in chunk.iter().zip(out_chunk.iter_mut()) {
                        *slot = locked_one(s);
                    }
                })
            })
            .collect();
        for h in handles {
            if let Err(payload) = h.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
    out
}

fn omit_context(
    omissions: &mut BTreeMap<String, usize>,
    modifications: &mut BTreeMap<String, FieldModification>,
    pointer: &str,
) -> String {
    *omissions.entry("private_context".to_owned()).or_default() += 1;
    modifications.insert(
        pointer.to_owned(),
        FieldModification {
            strategy: "omitted",
            reason: "policy",
            code: "PRIVATE_CONTEXT".into(),
            count: 1,
        },
    );
    "[OMITTED:private_context]".into()
}

struct WalkContext<'a> {
    policy: &'a Policy,
    rec_idx: usize,
    allow_roots: &'a AllowRoots,
    session_cwd: Option<&'a Path>,
    opaque_policy: OpaqueCiphertextPolicy,
    session_id_salt: &'a [u8],
    omissions: &'a mut BTreeMap<String, usize>,
    modifications: &'a mut BTreeMap<String, FieldModification>,
    held_for_review: &'a mut bool,
    leaves: &'a mut Vec<LeafEntry>,
    nested_docs: &'a mut Vec<NestedDoc>,
    pending_numerics: &'a mut Vec<PendingNumeric>,
    safe_meta_cache: &'a mut HashSet<String>,
    pseudonym_cache: &'a mut HashMap<String, String>,
    pseudonym_cache_cap: usize,
}

impl WalkContext<'_> {
    fn is_safe_metadata_cached(&mut self, s: &str) -> bool {
        if self.safe_meta_cache.contains(s) {
            return true;
        }
        if is_safe_metadata_identifier(s) {
            if self.safe_meta_cache.len() < MAX_SAFE_META_CACHE_ENTRIES {
                self.safe_meta_cache.insert(s.to_owned());
            }
            true
        } else {
            false
        }
    }

    fn pseudonymize_cached(&mut self, raw: &str) -> String {
        if let Some(cached) = self.pseudonym_cache.get(raw) {
            return cached.clone();
        }
        let out = pseudonymize_source_id(self.session_id_salt, raw);
        if self.pseudonym_cache.len() < self.pseudonym_cache_cap {
            self.pseudonym_cache.insert(raw.to_owned(), out.clone());
        }
        out
    }
}

fn walk_collect(
    val: &mut Value,
    target: LeafTarget,
    ptr_buf: &mut String,
    atif_buf: &mut String,
    key_name: Option<&str>,
    depth: usize,
    ctx: &mut WalkContext<'_>,
) -> bool {
    let mut mutated = false;
    match val {
        Value::Object(map) => {
            let has_ignored_file = ["file_path", "path", "target_file", "filename"]
                .iter()
                .filter_map(|k| map.get(*k).and_then(Value::as_str))
                .any(|p| ctx.allow_roots.is_ignored(Path::new(p), ctx.session_cwd));

            if has_ignored_file {
                *ctx.held_for_review = true;
                for content_key in ["content", "file_content", "output", "result", "text"] {
                    if let Some(v) = map.get_mut(content_key)
                        && !v.is_null()
                    {
                        *v = Value::String("[OMITTED:ignored_file]".to_owned());
                        mutated = true;
                        if let Some(cnt) = ctx.omissions.get_mut("ignored_file") {
                            *cnt += 1;
                        } else {
                            ctx.omissions.insert("ignored_file".to_owned(), 1);
                        }
                        let atif_len = atif_buf.len();
                        push_pointer_token(atif_buf, content_key);
                        let child_atif = atif_buf.clone();
                        atif_buf.truncate(atif_len);
                        ctx.modifications.insert(
                            child_atif,
                            FieldModification {
                                strategy: "omitted",
                                reason: "policy",
                                code: "IGNORED_FILE".to_owned(),
                                count: 1,
                            },
                        );
                    }
                }
            }

            let is_tool_object = matches!(
                map.get("type").and_then(Value::as_str),
                Some(
                    "tool_use"
                        | "toolCall"
                        | "tool_call"
                        | "tool"
                        | "function_call"
                        | "custom_tool_call"
                )
            );
            for (k, child) in map.iter_mut() {
                let ptr_len = ptr_buf.len();
                let atif_len = atif_buf.len();
                push_pointer_token(ptr_buf, k);
                push_pointer_token(atif_buf, k);
                let effective_key = if k == "name"
                    && (is_tool_object
                        || ptr_buf.ends_with("/function/name")
                        || ptr_buf.ends_with("/tool_use/name")
                        || ptr_buf.ends_with("/payload/name"))
                {
                    "tool_name"
                } else {
                    k.as_str()
                };
                if walk_collect(
                    child,
                    target,
                    ptr_buf,
                    atif_buf,
                    Some(effective_key),
                    depth,
                    ctx,
                ) {
                    mutated = true;
                }
                ptr_buf.truncate(ptr_len);
                atif_buf.truncate(atif_len);
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter_mut().enumerate() {
                let ptr_len = ptr_buf.len();
                let atif_len = atif_buf.len();
                let _ = write!(ptr_buf, "/{i}");
                let _ = write!(atif_buf, "/{i}");
                if walk_collect(item, target, ptr_buf, atif_buf, None, depth, ctx) {
                    mutated = true;
                }
                ptr_buf.truncate(ptr_len);
                atif_buf.truncate(atif_len);
            }
        }
        Value::String(s) => {
            if s.is_empty() || is_exact_canonical_marker(s) {
                return false;
            }
            let pointer = ptr_buf.as_str();
            if is_opaque_ciphertext_field(key_name, pointer) {
                match ctx.opaque_policy {
                    OpaqueCiphertextPolicy::Omit => {
                        *s = "[OMITTED:opaque_ciphertext]".to_owned();
                        mutated = true;
                        *ctx.omissions
                            .entry("opaque_ciphertext".to_owned())
                            .or_insert(0) += 1;
                        ctx.modifications.insert(
                            atif_buf.clone(),
                            FieldModification {
                                strategy: "omitted",
                                reason: "policy",
                                code: "OPAQUE_CIPHERTEXT".to_owned(),
                                count: 1,
                            },
                        );
                    }
                    OpaqueCiphertextPolicy::Retain => {}
                }
                return mutated;
            }
            if is_workspace_path_field(key_name, pointer) {
                *s = "[OMITTED:workspace_path]".to_owned();
                *ctx.omissions
                    .entry("workspace_path".to_owned())
                    .or_insert(0) += 1;
                ctx.modifications.insert(
                    atif_buf.clone(),
                    FieldModification {
                        strategy: "omitted",
                        reason: "policy",
                        code: "WORKSPACE_PATH".to_owned(),
                        count: 1,
                    },
                );
                return true;
            }
            if is_pseudonymized_id_key(key_name) && ctx.is_safe_metadata_cached(s) {
                *s = ctx.pseudonymize_cached(s);
                return true;
            }
            if is_structural_metadata_key(key_name)
                && ctx.is_safe_metadata_cached(s)
                && !ctx.policy.matches_term(s)
            {
                return false;
            }

            // Omit base64-encoded binary/media data URIs (e.g. screenshots in `image_url`)
            // BEFORE nested JSON parsing or NER/trace_rules scanning so multi-megabyte media
            // payloads never stall neural inference.
            if let Some(omitted_count) = omit_media_data_uris(s) {
                mutated = true;
                *ctx.omissions
                    .entry("media_data_uri".to_owned())
                    .or_insert(0) += omitted_count;
                let entry = ctx
                    .modifications
                    .entry(atif_buf.clone())
                    .or_insert_with(|| FieldModification {
                        strategy: "omitted",
                        reason: "policy",
                        code: "MEDIA_DATA_URI".to_owned(),
                        count: 0,
                    });
                entry.count += omitted_count;
                if is_exact_canonical_marker(s) {
                    return true;
                }
            }

            // Gate 1: Decode nested JSON-in-string (e.g. tool arguments containing `\u0041`,
            // escaped quotes, or numeric phone fields like `"phone": 15551234567`).
            let trimmed = s.trim();
            if depth < MAX_NESTED_JSON_DEPTH
                && ((trimmed.starts_with('{') && trimmed.ends_with('}'))
                    || (trimmed.starts_with('[') && trimmed.ends_with(']')))
                && let Ok(mut parsed) = serde_json::from_str::<Value>(trimmed)
                && (parsed.is_object() || parsed.is_array())
            {
                let doc_idx = ctx.nested_docs.len();
                ctx.nested_docs.push(NestedDoc {
                    parent: target,
                    parent_pointer: ptr_buf.clone(),
                    value: Value::Null,
                    modified: false,
                });
                let mut nested_ptr_buf = String::with_capacity(64);
                let nested_mutated = walk_collect(
                    &mut parsed,
                    LeafTarget::Nested(doc_idx),
                    &mut nested_ptr_buf,
                    atif_buf,
                    None,
                    depth + 1,
                    ctx,
                );
                ctx.nested_docs[doc_idx].value = parsed;
                ctx.nested_docs[doc_idx].modified |= nested_mutated;
                return false;
            }

            let atif_opt = if atif_buf.as_str() == ptr_buf.as_str() {
                None
            } else {
                Some(atif_buf.clone())
            };
            ctx.leaves.push(LeafEntry {
                rec_idx: ctx.rec_idx,
                target,
                pointer: ptr_buf.clone(),
                atif_pointer: atif_opt,
                text: s.clone(),
                sensitive_key_label: key_name.and_then(sensitive_key_label),
            });
        }
        Value::Number(num) => {
            // Gate 1: Numeric PII scalars (e.g., `"phone": 15551234567`, `"ssn": 123456789`)
            // and numbers inside company/customer context fields or matching policy terms
            // are queued for deterministic main-thread `Assessment` evaluation & replacement.
            let sensitive = key_name.and_then(sensitive_key_label);
            let ctx_field = pointer_has_context_field(atif_buf.as_str());
            let digits = num.to_string();
            if sensitive.is_some() || ctx_field || ctx.policy.matches_term(&digits) {
                ctx.pending_numerics.push(PendingNumeric {
                    rec_idx: ctx.rec_idx,
                    target,
                    pointer: ptr_buf.clone(),
                    atif_pointer: atif_buf.clone(),
                    digits,
                    sensitive_key_label: sensitive,
                });
            }
        }
        Value::Null | Value::Bool(_) => {}
    }
    mutated
}

fn sensitive_key_label(key: &str) -> Option<SpanLabel> {
    let k = key.to_ascii_lowercase();
    if matches!(
        k.as_str(),
        "phone"
            | "mobile"
            | "cell"
            | "tel"
            | "telephone"
            | "fax"
            | "phone_number"
            | "mobile_number"
    ) {
        return Some(SpanLabel::Phone);
    }
    if matches!(
        k.as_str(),
        "ssn" | "social_security" | "tax_id" | "passport"
    ) {
        return Some(SpanLabel::GovId);
    }
    if matches!(
        k.as_str(),
        "credit_card" | "card_number" | "account_number" | "routing_number" | "iban"
    ) {
        return Some(SpanLabel::Financial);
    }
    if k.ends_with("password")
        || k.ends_with("passwd")
        || k.ends_with("secret")
        || k.ends_with("api_key")
        || k.ends_with("apikey")
        || k.ends_with("access_key")
        || k.ends_with("private_key")
        || k == "token"
        || k.ends_with("_token")
    {
        return Some(SpanLabel::SecretToken);
    }
    None
}

fn looks_like_reference(v: &str) -> bool {
    v.starts_with('$')
        || v.starts_with("process.env.")
        || v.starts_with("os.environ")
        || v.starts_with("vault:")
        || v.starts_with("env:")
        || v.starts_with("{{")
        || matches!(v, "null" | "None" | "true" | "false" | "...")
}

/// Return `true` ONLY when `s` is an exact single canonical placeholder token
/// (e.g. `"[OMITTED:opaque_ciphertext]"` or `"[REDACTED:EMAIL]"`), never when an
/// untrusted string merely starts with `[REDACTED:` followed by smuggled text.
fn is_exact_canonical_marker(s: &str) -> bool {
    let Some(inner) = s
        .strip_prefix("[OMITTED:")
        .or_else(|| s.strip_prefix("[REDACTED:"))
        .and_then(|rest| rest.strip_suffix(']'))
    else {
        return false;
    };
    !inner.is_empty()
        && inner
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn media_data_uri_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?i)data:(?:image|audio|video|application/octet-stream|application/pdf|font)/[^;\s"',}\]]+;base64,[A-Za-z0-9+/=]{64,}(?:[\r\n]+[A-Za-z0-9+/=]+)*"#,
        )
        .expect("static media data URI regex is valid")
    })
}

#[inline]
fn contains_base64_marker(bytes: &[u8]) -> bool {
    const NEEDLE: &[u8] = b";base64,";
    let mut rest = bytes;
    while rest.len() >= NEEDLE.len() {
        let Some(rel) = rest.iter().position(|&b| b == b';') else {
            return false;
        };
        let Some(tail) = rest.get(rel..) else {
            return false;
        };
        if tail.len() < NEEDLE.len() {
            return false;
        }
        if tail
            .get(..NEEDLE.len())
            .is_some_and(|w| w.eq_ignore_ascii_case(NEEDLE))
        {
            return true;
        }
        rest = tail.get(1..).unwrap_or_default();
    }
    false
}

/// Replace base64-encoded binary/media data URIs with `[OMITTED:media_data_uri]`
/// in place, returning the number of omitted URIs if any were replaced.
fn omit_media_data_uris(s: &mut String) -> Option<usize> {
    if s.len() < 80 || !contains_base64_marker(s.as_bytes()) {
        return None;
    }
    let rx = media_data_uri_regex();
    let mut count = 0usize;
    let mut out = String::with_capacity(s.len().min(4096));
    let mut last = 0usize;
    for m in rx.find_iter(s) {
        if let Some(prefix) = s.get(last..m.start()) {
            out.push_str(prefix);
        }
        out.push_str("[OMITTED:media_data_uri]");
        last = m.end();
        count += 1;
    }
    if count == 0 {
        return None;
    }
    if let Some(tail) = s.get(last..) {
        out.push_str(tail);
    }
    *s = out;
    Some(count)
}

fn is_opaque_ciphertext_field(key_name: Option<&str>, pointer: &str) -> bool {
    if matches!(key_name, Some("encrypted_content" | "thinking_signature"))
        || pointer.ends_with("/payload/encrypted_content")
    {
        return true;
    }
    if key_name == Some("signature") {
        let lower = pointer.to_ascii_lowercase();
        return lower.contains("thinking") || lower.contains("reasoning");
    }
    false
}

/// Extract every explicit workspace/directory path present anywhere on a JSON
/// record across all scalar and array metadata keys that
/// [`is_workspace_path_field`] omits during redaction.
///
/// Enforcing `--allow-root` on EVERY returned path guarantees a mixed-workspace
/// record (e.g., `{"cwd": "B", "workspace_roots": ["A"]}` or
/// `{"workspace_roots": ["A", "B"]}`) cannot slip past `--allow-root A`.
#[must_use]
pub fn extract_all_workspace_paths(val: &Value) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut ptr_buf = String::with_capacity(128);
    let _ = visit_workspace_path_strs(val, None, &mut ptr_buf, &mut |trimmed| {
        let path = crate::provenance::normalize_workspace_path_for_check(trimmed);
        if !out.contains(&path) {
            out.push(path);
        }
        Ok::<(), ()>(())
    });
    out
}

fn visit_workspace_path_strs<E, F>(
    val: &Value,
    key_name: Option<&str>,
    ptr_buf: &mut String,
    visitor: &mut F,
) -> Result<(), E>
where
    F: FnMut(&str) -> Result<(), E>,
{
    match val {
        Value::String(s) => {
            if is_workspace_path_field(key_name, ptr_buf.as_str()) {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    visitor(trimmed)?;
                }
            }
        }
        Value::Array(arr) => {
            for (i, item) in arr.iter().enumerate() {
                let prev = ptr_buf.len();
                let _ = write!(ptr_buf, "/{i}");
                visit_workspace_path_strs(item, None, ptr_buf, visitor)?;
                ptr_buf.truncate(prev);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                let prev = ptr_buf.len();
                push_pointer_token(ptr_buf, k);
                visit_workspace_path_strs(v, Some(k.as_str()), ptr_buf, visitor)?;
                ptr_buf.truncate(prev);
            }
        }
        _ => {}
    }
    Ok(())
}

/// Return `true` if this string field carries identifying host/project/worktree
/// directory metadata (`cwd`, `working_directory`, `workspace`, `workspace_roots/*`,
/// `directory`, `project_root`, etc.). Validated against `--allow-root` BEFORE
/// redaction, then omitted as `[OMITTED:workspace_path]` so raw host paths,
/// private project names, worktree names, and thread/workspace directory IDs
/// never survive in prepared native JSONL, ATIF, or sidecars.
fn is_workspace_path_field(key_name: Option<&str>, pointer: &str) -> bool {
    if matches!(
        key_name,
        Some(
            "cwd"
                | "working_directory"
                | "workspace"
                | "workspace_dir"
                | "workspace_path"
                | "workspace_root"
                | "workspace_uri"
                | "project_root"
                | "project_dir"
                | "project_path"
                | "directory"
                | "worktree"
                | "repo_root"
        )
    ) {
        return true;
    }
    if pointer.ends_with("/path/root")
        || pointer.ends_with("/session/path")
        || pointer.contains("/workspace_roots/")
        || pointer.contains("/workspace_uris/")
        || pointer.contains("/workspaces/")
        || pointer.contains("/active_workspaces/")
        || pointer.contains("/sandboxes/")
    {
        return true;
    }
    false
}

/// Stable source identifier keys that are deterministically pseudonymized per
/// prepared session (`id_<16-hex>`) when their values look like normal identifiers.
/// Preserves intra-trace parent/child/call-graph referential integrity without
/// exposing raw source UUIDs/session/response IDs across releases.
fn is_pseudonymized_id_key(key_name: Option<&str>) -> bool {
    matches!(
        key_name,
        Some(
            "uuid"
                | "parentUuid"
                | "parentId"
                | "parent_id"
                | "sessionId"
                | "session_id"
                | "conversationId"
                | "conversation_id"
                | "responseId"
                | "response_id"
                | "messageId"
                | "message_id"
                | "requestId"
                | "request_id"
                | "call_id"
                | "callId"
                | "callID"
                | "tool_call_id"
                | "toolCallId"
                | "tool_use_id"
                | "id"
        )
    )
}

fn pseudonymize_source_id(salt: &[u8], raw: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(salt);
    hasher.update(b":");
    hasher.update(raw.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(19);
    out.push_str("id_");
    for &b in digest.iter().take(8) {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Safe structural enum/model/harness keys kept verbatim when their values pass
/// [`is_safe_metadata_identifier`] (zero deterministic `trace_rules` matches).
fn is_structural_metadata_key(key_name: Option<&str>) -> bool {
    matches!(
        key_name,
        Some(
            "type"
                | "role"
                | "timestamp"
                | "created_at"
                | "updated_at"
                | "time_created"
                | "time_updated"
                | "version"
                | "status"
                | "stop_reason"
                | "stopReason"
                | "finish_reason"
                | "finishReason"
                | "finish"
                | "rawFinish"
                | "kind"
                | "harness"
                | "model"
                | "modelId"
                | "model_id"
                | "provider"
                | "providerId"
                | "provider_id"
                | "api"
                | "agent"
                | "slug"
                | "strategy"
                | "vcs"
                | "delivery"
                | "outcome"
                | "schema"
                | "tool_name"
                | "tool"
        )
    )
}

/// Return `true` ONLY when a structural metadata value looks like a safe, short,
/// single-token identifier (e.g., model ID, UUID, ISO-8601 timestamp, harness name,
/// stop reason) AND contains ZERO deterministic `trace_rules` secret/PII matches.
///
/// Any free-form text, email (`@`), URL (`://`), base64/kv (`=`), or deterministic
/// secret/PII pattern returns `false` so it ALWAYS goes through full neural + rule
/// redaction (and mandatory Gitleaks always scans final outbound bytes regardless).
pub(crate) fn is_safe_metadata_identifier(val: &str) -> bool {
    if val.is_empty() || val.len() > 160 || val.contains("://") {
        return false;
    }
    if !val
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':' | b'/' | b'+'))
    {
        return false;
    }
    trace_rules::rule_spans(val).is_empty()
}

#[inline]
fn push_pointer_token(buf: &mut String, token: &str) {
    buf.push('/');
    if !token.as_bytes().iter().any(|&b| b == b'~' || b == b'/') {
        buf.push_str(token);
        return;
    }
    for ch in token.chars() {
        match ch {
            '~' => buf.push_str("~0"),
            '/' => buf.push_str("~1"),
            other => buf.push(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::RulesOnlyDetector;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn opaque_ciphertext_retain_is_never_corrupted_and_omit_replaces() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("mkdir");
        let trace_path = root.join("session.jsonl");

        let cipher = "gAAAAABnOpaqueCiphertext_alice@example.org_sk-1234567890abcdef1234567890";
        let line1 = format!(
            "{{\"type\":\"session_meta\",\"payload\":{{\"cwd\":\"{}\"}}}}",
            root.display()
        );
        let line2 = format!(
            "{{\"type\":\"response_item\",\"payload\":{{\"encrypted_content\":\"{cipher}\",\"text\":\"Contact bob@example.com\"}}}}"
        );
        let raw = format!("{line1}\n{line2}\n");

        let allow = AllowRoots::try_new(std::slice::from_ref(&root)).expect("allow");
        let det = RulesOnlyDetector;

        let omitted = redact_jsonl(
            &raw,
            &trace_path,
            &allow,
            &det,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact omit");
        assert_eq!(
            omitted.records[1].pointer("/payload/encrypted_content"),
            Some(&Value::String("[OMITTED:opaque_ciphertext]".to_owned()))
        );
        assert_eq!(
            omitted.records[1].pointer("/payload/text"),
            Some(&Value::String("Contact [REDACTED:EMAIL]".to_owned()))
        );
        assert_eq!(omitted.omissions.get("opaque_ciphertext"), Some(&1));

        let retained = redact_jsonl(
            &raw,
            &trace_path,
            &allow,
            &det,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Retain,
            },
        )
        .expect("redact retain");
        assert_eq!(
            retained.records[1].pointer("/payload/encrypted_content"),
            Some(&Value::String(cipher.to_owned()))
        );
        assert_eq!(retained.omissions.get("opaque_ciphertext"), None);
    }

    #[test]
    fn nested_json_in_string_decodes_unicode_escapes_and_numeric_phone_fields() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("mkdir");
        let trace_path = root.join("nested.jsonl");

        // Tool arguments string containing `\u0041` Unicode escape, numeric phone, and secret token.
        let nested_args = r#"{"email":"\\u0061lice@example.org","phone":15551234567,"api_key":"sk-live-secret99999999999999999999"}"#
            .replace("\\\\u0061", "\\u0061");
        let line1 = format!(
            "{{\"type\":\"session_meta\",\"payload\":{{\"cwd\":\"{}\"}}}}",
            root.display()
        );
        let line2 = serde_json::json!({
            "type": "response_item",
            "payload": {
                "name": "create_contact",
                "arguments": nested_args,
            }
        })
        .to_string();
        let raw = format!("{line1}\n{line2}\n");

        let allow = AllowRoots::try_new(&[root]).expect("allow");
        let res = redact_jsonl(
            &raw,
            &trace_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact nested");

        let args_str = res.records[1]
            .pointer("/payload/arguments")
            .and_then(Value::as_str)
            .expect("arguments string");
        // Must re-serialize as 100% valid JSON!
        let parsed: Value = serde_json::from_str(args_str).expect("valid nested JSON");
        assert_eq!(parsed["email"], "[REDACTED:EMAIL]");
        assert_eq!(parsed["phone"], "[REDACTED:PHONE]");
        assert_eq!(parsed["api_key"], "[REDACTED:SECRET_TOKEN]");
    }

    #[test]
    fn ignored_file_omits_content_and_holds_for_review() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("mkdir");
        fs::write(root.join(".tcignore"), "vault.txt\n").expect("write .tcignore");
        let trace_path = root.join("session.jsonl");

        let raw = format!(
            "{{\"type\":\"user\",\"cwd\":\"{}\",\"tool_result\":{{\"file_path\":\"vault.txt\",\"content\":\"top secret\"}}}}\n",
            root.display()
        );
        let allow = AllowRoots::try_new(&[root]).expect("allow");
        let det = RulesOnlyDetector;

        let res = redact_jsonl(
            &raw,
            &trace_path,
            &allow,
            &det,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact");

        assert!(res.held_for_review);
        assert_eq!(res.omissions.get("ignored_file"), Some(&1));
        assert_eq!(
            res.records[0].pointer("/tool_result/content"),
            Some(&Value::String("[OMITTED:ignored_file]".to_owned()))
        );
    }

    #[test]
    fn redacted_prefix_smuggling_and_multi_cwd_escape_are_blocked() {
        let dir = tempdir().expect("tempdir");
        let allowed = dir.path().join("allowed_repo");
        let outside = dir.path().join("outside_repo");
        fs::create_dir_all(&allowed).expect("mkdir allowed");
        fs::create_dir_all(&outside).expect("mkdir outside");
        let trace_path = allowed.join("session.jsonl");
        let allow = AllowRoots::try_new(std::slice::from_ref(&allowed)).expect("allow");

        // 1. Untrusted string starting with "[REDACTED:" followed by real email must STILL be redacted!
        let smuggled = format!(
            "{{\"type\":\"user\",\"cwd\":\"{}\",\"message\":{{\"role\":\"user\",\"content\":\"[REDACTED:FAKE] contact leak@example.org now\"}}}}\n",
            allowed.display()
        );
        let res = redact_jsonl(
            &smuggled,
            &trace_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact smuggled");
        let out_content = res.records[0]
            .pointer("/message/content")
            .and_then(Value::as_str)
            .expect("content");
        assert!(
            !out_content.contains("leak@example.org"),
            "smuggled email after [REDACTED: prefix must be redacted, got: {out_content}"
        );
        assert!(out_content.contains("[REDACTED:EMAIL]"));

        // 2. Multi-cwd JSONL where record 1 is allowed and record 2 escapes allow_roots MUST fail closed!
        let multi_cwd = format!(
            "{{\"type\":\"user\",\"cwd\":\"{}\",\"message\":{{\"role\":\"user\",\"content\":\"ok\"}}}}\n\
             {{\"type\":\"user\",\"cwd\":\"{}\",\"message\":{{\"role\":\"user\",\"content\":\"escape\"}}}}\n",
            allowed.display(),
            outside.display()
        );
        let err = redact_jsonl(
            &multi_cwd,
            &trace_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect_err("record 2 outside allow_roots must fail closed");
        assert!(matches!(
            err,
            CollectorError::SafetyBlock {
                code: "outside_allow_roots",
                ..
            }
        ));
    }

    #[test]
    fn base64_media_data_uris_are_omitted_before_ner_scanning() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("mkdir");
        let trace_path = root.join("codex.jsonl");

        let big_png_b64 = "A".repeat(4096);
        let standalone_uri = format!("data:image/png;base64,{big_png_b64}");
        let embedded = format!(
            "Screenshot: data:image/jpeg;base64,{} — contact alice@example.org",
            "B".repeat(256)
        );
        let line1 = serde_json::json!({
            "type": "session_meta",
            "payload": { "cwd": root.display().to_string() }
        })
        .to_string();
        let line2 = serde_json::json!({
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_image", "image_url": standalone_uri },
                    { "type": "input_text", "text": embedded }
                ]
            }
        })
        .to_string();
        let raw = format!("{line1}\n{line2}\n");

        let allow = AllowRoots::try_new(&[root]).expect("allow");
        let res = redact_jsonl(
            &raw,
            &trace_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact media data uri");

        assert_eq!(res.omissions.get("media_data_uri"), Some(&2));
        assert_eq!(
            res.records[1].pointer("/payload/content/0/image_url"),
            Some(&Value::String("[OMITTED:media_data_uri]".to_owned()))
        );
        let text_out = res.records[1]
            .pointer("/payload/content/1/text")
            .and_then(Value::as_str)
            .expect("embedded text");
        assert!(text_out.contains("[OMITTED:media_data_uri]"));
        assert!(text_out.contains("[REDACTED:EMAIL]"));
        assert!(!text_out.contains("alice@example.org"));
        assert!(!text_out.contains("BBBBBBBB"));
    }

    /// Mock aggressive NER detector that flags EVERY non-empty string it receives as `PERSON`
    /// (in addition to `trace_rules`), plus counts exact `detect_batch` input items.
    struct CountingAggressiveNer {
        total_inputs: std::sync::atomic::AtomicUsize,
    }

    impl CountingAggressiveNer {
        fn new() -> Self {
            Self {
                total_inputs: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn count(&self) -> usize {
            self.total_inputs.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl PiiDetector for CountingAggressiveNer {
        fn name(&self) -> &'static str {
            "counting-aggressive-ner"
        }

        fn detect_batch(&self, texts: &[&str]) -> Result<Vec<Vec<Span>>, CollectorError> {
            self.total_inputs
                .fetch_add(texts.len(), std::sync::atomic::Ordering::SeqCst);
            Ok(texts
                .iter()
                .map(|text| {
                    let mut spans = trace_rules::rule_spans(text);
                    if spans.is_empty() && !text.is_empty() {
                        spans.push(Span::pii(0, text.len(), SpanLabel::Person));
                    }
                    spans
                })
                .collect())
        }
    }

    #[test]
    fn structural_metadata_allowlist_preserves_safe_ids_but_catches_stuffed_secrets_and_pii() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("mkdir");
        let trace_path = root.join("session.jsonl");
        let allow = AllowRoots::try_new(std::slice::from_ref(&root)).expect("allow");

        let synthetic_pat = format!("{}_{}", "ghp", "abcdefghijklmnopqrstuvwxyz123456");
        let line1 = serde_json::json!({
            "type": "message",
            "harness": "antigravity",
            "session_id": "ses_01JXYZ999",
            "parentId": "msg_parent_001",
            "responseId": "resp_abc123",
            "model": "anthropic/claude-sonnet-4-20250514",
            "modelId": "gemini-2.5-pro",
            "finish_reason": "end_turn",
            "cwd": root.display().to_string(),
            "content": "Hello from Alice"
        });
        let line2 = serde_json::json!({
            "type": "message",
            "harness": "antigravity",
            "session_id": synthetic_pat,
            "modelId": "alice@example.org",
            "responseId": "Call John Smith at 555-867-5309",
            "parentId": "198.51.100.42",
            "cwd": root.display().to_string(),
            "content": "Normal text"
        });
        let raw = format!("{line1}\n{line2}\n");

        let det = CountingAggressiveNer::new();
        let res = redact_jsonl(
            &raw,
            &trace_path,
            &allow,
            &det,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact metadata test");

        // Safe structural model/harness/enum metadata stays 100% intact even under an aggressive NER model!
        assert_eq!(res.records[0]["harness"], "antigravity");
        assert_eq!(
            res.records[0]["model"],
            "anthropic/claude-sonnet-4-20250514"
        );
        assert_eq!(res.records[0]["modelId"], "gemini-2.5-pro");
        assert_eq!(res.records[0]["finish_reason"], "end_turn");
        // Stable source IDs are deterministically pseudonymized per session (`id_<16-hex>`),
        // neither leaking raw source IDs nor getting over-redacted as `[REDACTED:PERSON]`.
        for id_key in ["session_id", "parentId", "responseId"] {
            let val = res.records[0][id_key].as_str().expect("id string");
            assert!(
                val.starts_with("id_") && val.len() == 19,
                "expected pseudonymized id_<16-hex> for {id_key}, got: {val}"
            );
        }
        assert_ne!(res.records[0]["session_id"], "ses_01JXYZ999");
        // Regular message content STILL goes through neural NER!
        assert_eq!(res.records[0]["content"], "[REDACTED:PERSON]");

        // Secrets & PII accidentally stuffed into metadata fields MUST STILL be caught!
        assert_eq!(res.records[1]["session_id"], "[REDACTED:SECRET_TOKEN]");
        assert_eq!(res.records[1]["modelId"], "[REDACTED:EMAIL]");
        assert_eq!(res.records[1]["parentId"], "[REDACTED:IP_ADDRESS]");
        assert!(
            res.records[1]["responseId"]
                .as_str()
                .expect("responseId")
                .contains("[REDACTED:PHONE]")
        );
    }

    #[test]
    fn repeated_string_dedup_cache_runs_detector_once_and_preserves_exact_output() {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("repo");
        fs::create_dir_all(&root).expect("mkdir");
        let trace_path = root.join("repeated.jsonl");
        let allow = AllowRoots::try_new(std::slice::from_ref(&root)).expect("allow");

        let repeated_prompt = "System instructions for alice@example.org across every turn.";
        let mut lines = Vec::new();
        for i in 0..50 {
            lines.push(
                serde_json::json!({
                    "type": "user",
                    "sessionId": "dedup-sess-1",
                    "cwd": root.display().to_string(),
                    "message": {
                        "role": "user",
                        "content": repeated_prompt,
                        "turn_note": format!("turn-{i}")
                    }
                })
                .to_string(),
            );
        }
        let raw = lines.join("\n") + "\n";

        let det = CountingAggressiveNer::new();
        let res = redact_jsonl(
            &raw,
            &trace_path,
            &allow,
            &det,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("redact repeated");

        // Total leaves = 50 repeated_prompt + 50 turn_note = 100 leaves (`cwd` is omitted
        // as `[OMITTED:workspace_path]` before NER), and unique leaves = 1 + 50 = 51!
        assert_eq!(res.scanned_string_leaves, 100);
        assert_eq!(
            det.count(),
            51,
            "identical repeated strings must only run through detector ONCE per session"
        );
        for rec in &res.records {
            assert_eq!(rec["cwd"], "[OMITTED:workspace_path]");
            assert_eq!(
                rec.pointer("/message/content"),
                Some(&Value::String(
                    "System instructions for [REDACTED:EMAIL] across every turn.".to_owned()
                ))
            );
        }
    }

    #[test]
    fn file_uri_workspace_paths_normalize_scrub_and_fail_closed() {
        let dir = tempdir().expect("tempdir");
        let allowed = dir.path().join("allowed").join("repo");
        let sub_dir = allowed.join("sub dir");
        let outside = dir.path().join("outside").join("repo");
        fs::create_dir_all(&sub_dir).expect("mkdir sub_dir");
        fs::create_dir_all(&outside).expect("mkdir outside");
        let trace_path = dir.path().join("codex-rollout.jsonl");
        let allow = AllowRoots::try_new(std::slice::from_ref(&allowed)).expect("allow");

        let allowed_uri = format!("file://{}", allowed.display());
        let allowed_localhost_uri = format!("file://localhost{}", allowed.display());
        let allowed_sub_uri = format!("file://{}/sub%20dir", allowed.display());
        let outside_uri = format!("file://{}", outside.display());
        let remote_uri = format!("file://remote-host{}", allowed.display());

        // 1. Local file:///allowed/repo, file://localhost/allowed/repo, and
        //    file:///allowed/repo/sub%20dir are accepted AND scrubbed to [OMITTED:workspace_path].
        let valid_raw = format!(
            "{}\n{}\n{}\n",
            serde_json::json!({
                "type": "session_meta",
                "payload": { "cwd": allowed.display().to_string() }
            }),
            serde_json::json!({
                "type": "turn_context",
                "payload": {
                    "cwd": allowed_uri,
                    "workspace_roots": [allowed_localhost_uri, allowed_sub_uri],
                    "workspace_uri": format!("file://{}/sub%20dir", allowed.display())
                }
            }),
            serde_json::json!({
                "type": "response_item",
                "payload": { "role": "assistant", "content": "All good." }
            })
        );
        validate_jsonl_allow_roots(&valid_raw, &trace_path, &allow)
            .expect("local file:// URIs under allow_root must pass validation");
        let redacted = redact_jsonl(
            &valid_raw,
            &trace_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("local file:// URIs under allow_root must redact");
        assert_eq!(
            redacted.records[1].pointer("/payload/cwd"),
            Some(&Value::String("[OMITTED:workspace_path]".to_owned()))
        );
        assert_eq!(
            redacted.records[1].pointer("/payload/workspace_roots/0"),
            Some(&Value::String("[OMITTED:workspace_path]".to_owned()))
        );
        assert_eq!(
            redacted.records[1].pointer("/payload/workspace_roots/1"),
            Some(&Value::String("[OMITTED:workspace_path]".to_owned()))
        );
        assert_eq!(
            redacted.records[1].pointer("/payload/workspace_uri"),
            Some(&Value::String("[OMITTED:workspace_path]".to_owned()))
        );
        let joined = redacted
            .records
            .iter()
            .map(|r| serde_json::to_string(r).expect("serialize"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !joined.contains("file://"),
            "file:// workspace URI must be scrubbed from prepared output: {joined}"
        );
        assert!(
            !joined.contains("sub%20dir") && !joined.contains("sub dir"),
            "workspace subdir must be scrubbed from prepared output: {joined}"
        );

        // 2. file:///outside/repo, file://remote-host/allowed/repo, NUL, and non-file schemes
        //    MUST fail closed with outside_allow_roots even when record 1 is allowed!
        for bad_uri in [
            outside_uri,
            remote_uri,
            format!("file://{}/sub%00dir", allowed.display()),
            format!("https://evil.example{}", allowed.display()),
            format!("file://{}/%2e%2e/%2e%2e/outside/repo", allowed.display()),
        ] {
            let bad_raw = format!(
                "{}\n{}\n",
                serde_json::json!({
                    "type": "session_meta",
                    "payload": { "cwd": allowed.display().to_string() }
                }),
                serde_json::json!({
                    "type": "turn_context",
                    "payload": { "cwd": bad_uri }
                })
            );
            let err = validate_jsonl_allow_roots(&bad_raw, &trace_path, &allow)
                .expect_err("disallowed/remote/malformed URI must fail closed");
            assert!(
                matches!(
                    err,
                    CollectorError::SafetyBlock {
                        code: "outside_allow_roots",
                        ..
                    }
                ),
                "expected outside_allow_roots for `{bad_uri}`, got {err:?}"
            );
        }
    }

    #[test]
    fn parallel_parse_preserves_first_line_error_determinism_and_unicode_escape_checks() {
        let dir = tempdir().expect("tempdir");
        let allowed = dir.path().join("allowed_repo");
        let outside = dir.path().join("outside_repo");
        fs::create_dir_all(&allowed).expect("mkdir allowed");
        fs::create_dir_all(&outside).expect("mkdir outside");
        let trace_path = allowed.join("large.jsonl");
        let allow = AllowRoots::try_new(std::slice::from_ref(&allowed)).expect("allow");

        // Build > 300 KiB JSONL (exceeds PARALLEL_PARSE_MIN_BYTES = 256 KiB and 128 unique leaves).
        let pad = "a".repeat(300);
        let mut lines: Vec<String> = (0..1100)
            .map(|i| {
                let extra = if i % 50 == 0 {
                    format!(" contact user{i}@example.org")
                } else {
                    String::new()
                };
                serde_json::json!({
                    "type": "user",
                    "cwd": allowed.display().to_string(),
                    "message": {
                        "role": "user",
                        "content": format!("line-{i}: {pad}{extra}")
                    }
                })
                .to_string()
            })
            .collect();
        let valid_raw = lines.join("\n") + "\n";
        assert!(valid_raw.len() > PARALLEL_PARSE_MIN_BYTES);

        validate_jsonl_allow_roots(&valid_raw, &trace_path, &allow)
            .expect("valid large trace must pass parallel validation");
        let redacted = redact_jsonl(
            &valid_raw,
            &trace_path,
            &allow,
            &RulesOnlyDetector,
            RedactOptions {
                opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
            },
        )
        .expect("valid large trace must redact");
        assert_eq!(redacted.records.len(), 1100);
        assert_eq!(redacted.omissions.get("pii_redacted"), Some(&22));
        assert_eq!(redacted.omissions.get("workspace_path"), Some(&1100));

        // Inject errors in BOTH an early chunk (line 51, 1-based) and a late chunk (line 951, 1-based):
        // must deterministically report the earliest line (line 51)!
        let mut multi_err = lines.clone();
        multi_err[50] = serde_json::json!({
            "type": "user",
            "cwd": outside.display().to_string(),
            "message": { "role": "user", "content": "early escape" }
        })
        .to_string();
        multi_err[950] = "{not valid json".to_owned();
        let multi_err_raw = multi_err.join("\n") + "\n";
        for err in [
            validate_jsonl_allow_roots(&multi_err_raw, &trace_path, &allow)
                .expect_err("validate must fail on earliest line"),
            redact_jsonl(
                &multi_err_raw,
                &trace_path,
                &allow,
                &RulesOnlyDetector,
                RedactOptions {
                    opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
                },
            )
            .expect_err("redact must fail on earliest line"),
        ] {
            match err {
                CollectorError::SafetyBlock {
                    code: "outside_allow_roots",
                    message,
                    ..
                } => {
                    assert!(
                        message.contains("record 51 "),
                        "expected earliest line error (record 51), got: {message}"
                    );
                }
                other => panic!("expected SafetyBlock for record 51, got {other:?}"),
            }
        }

        // Unicode-escaped key `"\u0063wd"` pointing outside allow_root in a late chunk must fail closed!
        lines[900] = format!(
            "{{\"type\":\"user\",\"\\u0063wd\":\"{}\",\"message\":{{\"role\":\"user\",\"content\":\"hi\"}}}}",
            outside.display()
        );
        let escaped_raw = lines.join("\n") + "\n";
        let err = validate_jsonl_allow_roots(&escaped_raw, &trace_path, &allow)
            .expect_err("unicode-escaped cwd outside allow_root must fail closed");
        match err {
            CollectorError::SafetyBlock {
                code: "outside_allow_roots",
                message,
                ..
            } => {
                assert!(
                    message.contains("record 901 "),
                    "expected record 901 for unicode-escaped cwd, got: {message}"
                );
            }
            other => panic!("expected SafetyBlock for record 901, got {other:?}"),
        }
    }
}
