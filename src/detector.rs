//! Offline PII & secret detection: native `eg2cpu` INT8-G64 neural tagger +
//! `FastTokenizer` (`tokenizer.eg2tok` mmap, zero `tokenizer.json` RSS) +
//! full `trace_rules` (recursive base64 + unformatted numeric PII + vetoes).

use crate::error::CollectorError;
use crate::trace_rules;
use eg2cpu::{FastTokenizer, Model, TokenHead};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Sliding-window parameters matching `nekomimi-llc/egemma-pii-secrets/redact.py`.
const SEQ_LEN: usize = 512;
const STRIDE: usize = 128;
/// Optimal concurrent workspaces on multi-core CPUs when `EG2_MAX_IN_FLIGHT` is unset.
const BATCH_CHUNK_SIZE: usize = 6;

type TokenWindow = (Vec<u32>, Vec<(usize, usize)>);

/// Ordered entity labels from `nekomimi-llc/egemma-pii-secrets/labels.json`.
pub const EGEMMA_LABELS: [SpanLabel; 13] = [
    SpanLabel::Person,
    SpanLabel::Address,
    SpanLabel::GovId,
    SpanLabel::Email,
    SpanLabel::Financial,
    SpanLabel::Phone,
    SpanLabel::Sensitive,
    SpanLabel::DateOfBirth,
    SpanLabel::IpAddress,
    SpanLabel::SecretToken,
    SpanLabel::SecretPassword,
    SpanLabel::SecretConnection,
    SpanLabel::SecretPrivateKey,
];

/// Coarse classification label for a detected span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SpanLabel {
    Person,
    Address,
    GovId,
    Email,
    Financial,
    Phone,
    Sensitive,
    DateOfBirth,
    IpAddress,
    SecretToken,
    SecretPassword,
    SecretConnection,
    SecretPrivateKey,
}

impl SpanLabel {
    /// Return `true` if this label represents a secret (takes precedence over PII).
    #[must_use]
    pub fn is_secret(self) -> bool {
        matches!(
            self,
            Self::SecretToken
                | Self::SecretPassword
                | Self::SecretConnection
                | Self::SecretPrivateKey
        )
    }

    /// Canonical placeholder token emitted in redacted text.
    #[must_use]
    pub fn placeholder(self) -> &'static str {
        match self {
            Self::Person => "[REDACTED:PERSON]",
            Self::Address => "[REDACTED:ADDRESS]",
            Self::GovId => "[REDACTED:GOV_ID]",
            Self::Email => "[REDACTED:EMAIL]",
            Self::Financial => "[REDACTED:FINANCIAL]",
            Self::Phone => "[REDACTED:PHONE]",
            Self::Sensitive => "[REDACTED:SENSITIVE]",
            Self::DateOfBirth => "[REDACTED:DATE_OF_BIRTH]",
            Self::IpAddress => "[REDACTED:IP_ADDRESS]",
            Self::SecretToken => "[REDACTED:SECRET_TOKEN]",
            Self::SecretPassword => "[REDACTED:SECRET_PASSWORD]",
            Self::SecretConnection => "[REDACTED:SECRET_CONNECTION]",
            Self::SecretPrivateKey => "[REDACTED:SECRET_PRIVATE_KEY]",
        }
    }

    /// Coarse omission category for `envelope.json` (`TC-SPEC-002 §1.2`).
    #[must_use]
    pub fn omission_category(self) -> &'static str {
        if self.is_secret() {
            "secret_redacted"
        } else {
            "pii_redacted"
        }
    }

    /// ATIF v2.0 `modified_fields` reason string.
    #[must_use]
    pub fn atif_reason(self) -> &'static str {
        if self.is_secret() { "secret" } else { "pii" }
    }

    /// Machine-readable code for ATIF v2.0 `modified_fields`.
    #[must_use]
    pub fn as_code(self) -> &'static str {
        match self {
            Self::Person => "PERSON",
            Self::Address => "ADDRESS",
            Self::GovId => "GOV_ID",
            Self::Email => "EMAIL",
            Self::Financial => "FINANCIAL",
            Self::Phone => "PHONE",
            Self::Sensitive => "SENSITIVE",
            Self::DateOfBirth => "DATE_OF_BIRTH",
            Self::IpAddress => "IP_ADDRESS",
            Self::SecretToken => "SECRET_TOKEN",
            Self::SecretPassword => "SECRET_PASSWORD",
            Self::SecretConnection => "SECRET_CONNECTION",
            Self::SecretPrivateKey => "SECRET_PRIVATE_KEY",
        }
    }
}

/// A byte-offset span `[start, end)` within a UTF-8 string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub label: SpanLabel,
    /// When `true`, semantic vetoes can NEVER drop this span (locked credential provenance).
    pub locked: bool,
    /// Set when a Base64 run was verified to decode to a secret.
    pub from_b64_secret: bool,
}

impl Span {
    /// Construct a standard PII span.
    #[must_use]
    pub fn pii(start: usize, end: usize, label: SpanLabel) -> Self {
        Self {
            start,
            end,
            label,
            locked: false,
            from_b64_secret: false,
        }
    }

    /// Construct a deterministic secret span (veto-eligible for public shapes like `pk_test_`).
    #[must_use]
    pub fn secret(start: usize, end: usize, label: SpanLabel) -> Self {
        Self {
            start,
            end,
            label,
            locked: false,
            from_b64_secret: false,
        }
    }

    /// Construct a locked credential span that semantic vetoes can never drop.
    #[must_use]
    pub fn locked_secret(start: usize, end: usize, label: SpanLabel) -> Self {
        Self {
            start,
            end,
            label,
            locked: true,
            from_b64_secret: false,
        }
    }
}

/// Per-leaf detected span batches aligned with the input slice.
pub type SpanBatch = Vec<Vec<Span>>;

/// Combined detected spans and optional pre-computed locked deterministic credential spans.
pub type BatchWithLocked = (SpanBatch, Option<SpanBatch>);

/// Pluggable PII & secret span detector.
pub trait PiiDetector: Send + Sync {
    /// Human-readable detector identifier.
    fn name(&self) -> &'static str;

    /// Verified on-disk model digest (e.g. `sha256:<hex>`) if a neural model was
    /// loaded and hashed from disk, or `None` for rules-only detectors.
    fn verified_model_revision(&self) -> Option<String> {
        None
    }

    /// Detect spans across a batch of strings (enabling cross-event window batching).
    ///
    /// # Errors
    /// Returns [`CollectorError::Detector`] if inference fails.
    fn detect_batch(&self, texts: &[&str]) -> Result<SpanBatch, CollectorError>;

    /// Detect spans across a batch of strings and optionally return pre-computed
    /// locked deterministic credential spans from the same rule pass, eliminating
    /// a redundant second `trace_rules` pass in the redactor.
    ///
    /// # Errors
    /// Returns [`CollectorError::Detector`] if inference fails.
    fn detect_batch_with_locked(&self, texts: &[&str]) -> Result<BatchWithLocked, CollectorError> {
        Ok((self.detect_batch(texts)?, None))
    }
}

/// Deterministic-only detector (no neural weights required; ideal for unit tests).
#[derive(Debug, Default, Clone, Copy)]
pub struct RulesOnlyDetector;

impl RulesOnlyDetector {
    fn worker_count(len: usize) -> usize {
        if len < 128 {
            return 1;
        }
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, 16)
    }
}

impl PiiDetector for RulesOnlyDetector {
    fn name(&self) -> &'static str {
        "deterministic-rules-only"
    }

    fn detect_batch(&self, texts: &[&str]) -> Result<Vec<Vec<Span>>, CollectorError> {
        let workers = Self::worker_count(texts.len());
        if workers <= 1 {
            return Ok(texts
                .iter()
                .map(|t| merge_spans(trace_rules::apply_veto(trace_rules::rule_spans(t), t)))
                .collect());
        }

        let chunk_size = texts.len().div_ceil(workers);
        let chunks: Vec<Vec<Vec<Span>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = texts
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|t| {
                                merge_spans(trace_rules::apply_veto(trace_rules::rule_spans(t), t))
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(v) => v,
                    Err(payload) => std::panic::resume_unwind(payload),
                })
                .collect()
        });

        let mut out = Vec::with_capacity(texts.len());
        for chunk in chunks {
            out.extend(chunk);
        }
        Ok(out)
    }

    fn detect_batch_with_locked(&self, texts: &[&str]) -> Result<BatchWithLocked, CollectorError> {
        let process_one = |t: &str| -> (Vec<Span>, Vec<Span>) {
            let raw = trace_rules::rule_spans(t);
            if raw.is_empty() {
                return (Vec::new(), Vec::new());
            }
            let locked = trace_rules::locked_secret_spans_from(t, &raw);
            let detected = merge_spans(trace_rules::apply_veto(raw, t));
            (detected, locked)
        };

        let workers = Self::worker_count(texts.len());
        if workers <= 1 {
            let mut detected = Vec::with_capacity(texts.len());
            let mut locked = Vec::with_capacity(texts.len());
            for &t in texts {
                let (d, l) = process_one(t);
                detected.push(d);
                locked.push(l);
            }
            return Ok((detected, Some(locked)));
        }

        let chunk_size = texts.len().div_ceil(workers);
        let chunks: Vec<(SpanBatch, SpanBatch)> = std::thread::scope(|scope| {
            let handles: Vec<_> = texts
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut det = Vec::with_capacity(chunk.len());
                        let mut lck = Vec::with_capacity(chunk.len());
                        for &t in chunk {
                            let (d, l) = process_one(t);
                            det.push(d);
                            lck.push(l);
                        }
                        (det, lck)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(v) => v,
                    Err(payload) => std::panic::resume_unwind(payload),
                })
                .collect()
        });

        let mut detected = Vec::with_capacity(texts.len());
        let mut locked = Vec::with_capacity(texts.len());
        for (d_chunk, l_chunk) in chunks {
            detected.extend(d_chunk);
            locked.extend(l_chunk);
        }
        Ok((detected, Some(locked)))
    }
}

enum TokenizerBackend {
    Fast(FastTokenizer),
    Hf(Box<tokenizers::Tokenizer>),
}

/// Native in-process `eg2cpu` INT8-G64 detector (`nekomimi-llc/egemma-pii-secrets`)
/// using mmap'd `FastTokenizer` (`tokenizer.eg2tok`) + `trace_rules` + vetoes.
pub struct Eg2CpuDetector {
    model: Model,
    head: TokenHead,
    tokenizer: TokenizerBackend,
    model_dir: PathBuf,
    verified_model_digest: String,
}

impl std::fmt::Debug for Eg2CpuDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let tok_kind = match self.tokenizer {
            TokenizerBackend::Fast(_) => "fast_eg2tok",
            TokenizerBackend::Hf(_) => "hf_json",
        };
        f.debug_struct("Eg2CpuDetector")
            .field("model_dir", &self.model_dir)
            .field("num_tags", &self.head.num_tags)
            .field("tokenizer", &tok_kind)
            .finish()
    }
}

/// Resolved file paths inside an `egemma-pii-secrets` weights directory.
/// Supports BOTH the flat cache layout (`model.safetensors`, `config.json`,
/// `tokenizer.json`, `head.safetensors` at root) AND the upstream
/// `hf download nekomimi-llc/egemma-pii-secrets` subdirectory layout
/// (`head.safetensors` at root + `encoder/model.safetensors`,
/// `encoder/config.json`, `tokenizer/tokenizer.json`).
#[derive(Debug, Clone)]
pub struct ResolvedModelFiles {
    pub model_safetensors: Option<PathBuf>,
    pub head_safetensors: Option<PathBuf>,
    pub config_json: Option<PathBuf>,
    pub tokenizer_json: Option<PathBuf>,
    pub tokenizer_eg2tok: Option<PathBuf>,
}

impl ResolvedModelFiles {
    /// Return `true` if all 4 required upstream model files are present.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.model_safetensors.is_some()
            && self.head_safetensors.is_some()
            && self.config_json.is_some()
            && self.tokenizer_json.is_some()
    }
}

/// Inspect a model directory and resolve required files across both flat and
/// upstream `hf download` subdirectory layouts.
#[must_use]
pub fn resolve_model_files(dir: &Path) -> ResolvedModelFiles {
    let pick = |candidates: &[&str]| -> Option<PathBuf> {
        candidates
            .iter()
            .map(|rel| dir.join(rel))
            .find(|p| p.is_file())
    };
    // Prefer `encoder/model.safetensors` & `encoder/config.json` when present (matching
    // `eg2cpu::Model::load` on upstream `hf download` layouts that also contain a wrapper
    // root `config.json`), falling back to flat root files.
    let use_encoder_subdir = dir.join("encoder/model.safetensors").is_file()
        && dir.join("encoder/config.json").is_file();
    let (model_safetensors, config_json) = if use_encoder_subdir {
        (
            Some(dir.join("encoder/model.safetensors")),
            Some(dir.join("encoder/config.json")),
        )
    } else {
        (
            pick(&["model.safetensors", "encoder/model.safetensors"]),
            pick(&["config.json", "encoder/config.json"]),
        )
    };
    ResolvedModelFiles {
        model_safetensors,
        head_safetensors: pick(&["head.safetensors"]),
        config_json,
        tokenizer_json: pick(&["tokenizer/tokenizer.json", "tokenizer.json"]),
        tokenizer_eg2tok: pick(&["tokenizer.eg2tok", "tokenizer/tokenizer.eg2tok"]),
    }
}

impl Eg2CpuDetector {
    /// Load `model.safetensors`, `head.safetensors`, and `tokenizer.eg2tok`
    /// (falling back to `tokenizer.json` only if `tokenizer.eg2tok` is absent).
    /// Accepts both flat and upstream `hf download` subdirectory layouts.
    ///
    /// # Errors
    /// Returns [`CollectorError::Environment`] or [`CollectorError::Detector`] if
    /// weights or tokenizer files are missing or invalid.
    pub fn load(model_dir: &Path) -> Result<Self, CollectorError> {
        let files = resolve_model_files(model_dir);
        let (Some(model_path), Some(head_path), Some(config_path), Some(tok_json_path)) = (
            files.model_safetensors.as_deref(),
            files.head_safetensors.as_deref(),
            files.config_json.as_deref(),
            files.tokenizer_json.as_deref(),
        ) else {
            return Err(CollectorError::Environment {
                message: format!(
                    "egemma-pii-secrets weights incomplete in {}",
                    model_dir.display()
                ),
                hint: "pass --model-dir <dir> containing head.safetensors + model.safetensors, config.json, tokenizer.json (flat or upstream encoder/ + tokenizer/ layout)".to_owned(),
            });
        };

        let model = Model::load(model_dir)
            .map_err(|e| CollectorError::Detector(format!("failed to load eg2cpu model: {e}")))?;
        let head = TokenHead::load(head_path)
            .map_err(|e| CollectorError::Detector(format!("failed to load TokenHead: {e}")))?;

        let tokenizer = if let Some(eg2tok_path) = files.tokenizer_eg2tok.as_deref()
            && std::env::var("EG2_FAST_TOK").as_deref() != Ok("0")
        {
            let fast = FastTokenizer::load(eg2tok_path, SEQ_LEN).map_err(|e| {
                CollectorError::Detector(format!("failed to load tokenizer.eg2tok: {e}"))
            })?;
            TokenizerBackend::Fast(fast)
        } else {
            let mut hf = tokenizers::Tokenizer::from_file(tok_json_path).map_err(|e| {
                CollectorError::Detector(format!("failed to load tokenizer.json: {e}"))
            })?;
            hf.with_truncation(Some(tokenizers::TruncationParams {
                max_length: SEQ_LEN,
                stride: STRIDE,
                ..Default::default()
            }))
            .map_err(|e| {
                CollectorError::Detector(format!("failed to configure truncation: {e}"))
            })?;
            TokenizerBackend::Hf(Box::new(hf))
        };

        // Hash ONLY the 4 public upstream model files (never local-only tokenizer.eg2tok caches)
        // so the verified model digest is identical across flat/subdir layouts and cache states.
        let verified_model_digest = compute_verified_upstream_model_digest(&[
            ("config.json", config_path),
            ("head.safetensors", head_path),
            ("model.safetensors", model_path),
            ("tokenizer.json", tok_json_path),
        ])?;

        Ok(Self {
            model,
            head,
            tokenizer,
            model_dir: model_dir.to_path_buf(),
            verified_model_digest,
        })
    }

    fn encode_windows(&self, text: &str) -> Result<Vec<TokenWindow>, CollectorError> {
        match &self.tokenizer {
            TokenizerBackend::Fast(ft) => Ok(ft.encode_windows(text, SEQ_LEN, STRIDE)),
            TokenizerBackend::Hf(hf) => {
                let enc = hf.encode(text, true).map_err(|e| {
                    CollectorError::Detector(format!("tokenizer encode failed: {e}"))
                })?;
                let mut wins = vec![(enc.get_ids().to_vec(), enc.get_offsets().to_vec())];
                for ov in enc.get_overflowing() {
                    wins.push((ov.get_ids().to_vec(), ov.get_offsets().to_vec()));
                }
                Ok(wins)
            }
        }
    }

    fn model_spans_single(&self, text: &str) -> Vec<Span> {
        let Ok(wins) = self.encode_windows(text) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (ids, offsets) in wins {
            let tags = self.model.classify_tokens(&ids, &self.head);
            out.extend(decode_bio_spans(&tags, &offsets, text));
        }
        out
    }

    fn model_spans_batch(&self, texts: &[&str]) -> Result<Vec<Vec<Span>>, CollectorError> {
        let mut windows: Vec<WindowRef> = Vec::new();
        for (text_idx, &text) in texts.iter().enumerate() {
            if text.trim().is_empty() {
                continue;
            }
            for (ids, offsets) in self.encode_windows(text)? {
                windows.push(WindowRef {
                    text_idx,
                    ids,
                    offsets,
                });
            }
        }

        let mut per_text: Vec<Vec<Span>> = vec![Vec::new(); texts.len()];
        if windows.is_empty() {
            return Ok(per_text);
        }

        let batch_size = if std::env::var_os("EG2_MAX_IN_FLIGHT").is_some() {
            WINDOW_GROUP_SIZE
        } else {
            BATCH_CHUNK_SIZE
        };
        for group in windows.chunks(WINDOW_GROUP_SIZE) {
            classify_windows(group, texts, &mut per_text, batch_size, |batch| {
                self.model.classify_tokens_batch(batch, &self.head)
            })?;
        }
        Ok(per_text)
    }
}

// Bound temporary predictions to at most 4096 * 512 u32 tags (8 MiB).
const WINDOW_GROUP_SIZE: usize = 4096;

struct WindowRef {
    text_idx: usize,
    ids: Vec<u32>,
    offsets: Vec<(usize, usize)>,
}

// Within one detector call the classifier sees only the complete, framed token
// sequence. Reuse its tags on exact equality, never byte offsets or final spans.
// Even a single changed token can affect every prediction in its window.
fn classify_windows(
    windows: &[WindowRef],
    texts: &[&str],
    per_text: &mut [Vec<Span>],
    batch_size: usize,
    mut classify: impl FnMut(&[&[u32]]) -> Vec<Vec<u32>>,
) -> Result<(), CollectorError> {
    let mut index = std::collections::HashMap::new();
    let mut unique = Vec::new();
    let mut order = Vec::with_capacity(windows.len());
    for win in windows {
        let ids = win.ids.as_slice();
        let slot = index.entry(ids).or_insert_with(|| {
            unique.push(ids);
            unique.len() - 1
        });
        order.push(*slot);
    }

    let mut predictions = Vec::with_capacity(unique.len());
    for batch in unique.chunks(batch_size) {
        let tags = classify(batch);
        if tags.len() != batch.len()
            || tags
                .iter()
                .zip(batch)
                .any(|(row, ids)| row.len() != ids.len())
        {
            return Err(CollectorError::Detector(
                "incomplete token predictions".into(),
            ));
        }
        predictions.extend(tags);
    }
    for (win, slot) in windows.iter().zip(order) {
        let spans = decode_bio_spans(&predictions[slot], &win.offsets, texts[win.text_idx]);
        per_text[win.text_idx].extend(spans);
    }
    Ok(())
}

/// Compute a deterministic SHA-256 bundle digest over the 4 public upstream
/// model files (`config.json`, `head.safetensors`, `model.safetensors`, `tokenizer.json`),
/// excluding private local-only cache assets like `tokenizer.eg2tok`.
fn compute_verified_upstream_model_digest(
    files: &[(&str, &Path)],
) -> Result<String, CollectorError> {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let mut sorted: Vec<(&str, &Path)> = files.to_vec();
    sorted.sort_by_key(|(name, _)| *name);

    let mut manifest_hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    for (canonical_name, path) in sorted {
        let mut f = std::fs::File::open(path).map_err(|e| {
            CollectorError::Detector(format!(
                "failed to verify model file {} on disk: {e}",
                path.display()
            ))
        })?;
        let mut file_hasher = Sha256::new();
        loop {
            let n = f.read(&mut buf).map_err(|e| {
                CollectorError::Detector(format!("failed reading model file {canonical_name}: {e}"))
            })?;
            if n == 0 {
                break;
            }
            file_hasher.update(&buf[..n]);
        }
        let file_hex = format!("{:x}", file_hasher.finalize());
        manifest_hasher.update(file_hex.as_bytes());
        manifest_hasher.update(b"  ");
        manifest_hasher.update(canonical_name.as_bytes());
        manifest_hasher.update(b"\n");
    }
    Ok(format!("sha256:{:x}", manifest_hasher.finalize()))
}

impl PiiDetector for Eg2CpuDetector {
    fn name(&self) -> &'static str {
        "eg2cpu-int8-g64+rules"
    }

    fn verified_model_revision(&self) -> Option<String> {
        Some(self.verified_model_digest.clone())
    }

    fn detect_batch(&self, texts: &[&str]) -> Result<Vec<Vec<Span>>, CollectorError> {
        let mut all_spans = self.model_spans_batch(texts)?;
        let inner_cb = |decoded: &str| self.model_spans_single(decoded);
        for (spans, &text) in all_spans.iter_mut().zip(texts.iter()) {
            spans.extend(trace_rules::rule_spans_with_inner(text, Some(&inner_cb)));
            let filtered = trace_rules::apply_veto(std::mem::take(spans), text);
            *spans = merge_spans(filtered);
        }
        Ok(all_spans)
    }

    fn detect_batch_with_locked(&self, texts: &[&str]) -> Result<BatchWithLocked, CollectorError> {
        let mut all_spans = self.model_spans_batch(texts)?;
        let mut all_locked = Vec::with_capacity(texts.len());
        let inner_cb = |decoded: &str| self.model_spans_single(decoded);
        for (spans, &text) in all_spans.iter_mut().zip(texts.iter()) {
            let rule_s = trace_rules::rule_spans_with_inner(text, Some(&inner_cb));
            all_locked.push(trace_rules::locked_secret_spans_from(text, &rule_s));
            spans.extend(rule_s);
            let filtered = trace_rules::apply_veto(std::mem::take(spans), text);
            *spans = merge_spans(filtered);
        }
        Ok((all_spans, Some(all_locked)))
    }
}

/// Decode BIO tag IDs (`0=O`, `1=B-PERSON`, `2=I-PERSON`, ...) into trimmed byte spans,
/// matching `nekomimi-llc/egemma-pii-secrets/redact.py`.
fn decode_bio_spans(tags: &[u32], offsets: &[(usize, usize)], text: &str) -> Vec<Span> {
    let mut raw: Vec<Span> = Vec::new();
    let mut cur: Option<Span> = None;

    for (&tag_id, &(a, b)) in tags.iter().zip(offsets.iter()) {
        if a >= b || b > text.len() {
            continue;
        }
        if tag_id == 0 {
            if let Some(s) = cur.take() {
                raw.push(s);
            }
            continue;
        }
        let idx = (tag_id as usize).saturating_sub(1);
        let Some(&label) = EGEMMA_LABELS.get(idx / 2) else {
            if let Some(s) = cur.take() {
                raw.push(s);
            }
            continue;
        };
        let is_inside = idx % 2 == 1;

        match cur.as_mut() {
            Some(c) if c.label == label && (is_inside || a <= c.end + 1) => {
                c.end = b;
            }
            _ => {
                if let Some(prev) = cur.take() {
                    raw.push(prev);
                }
                cur = Some(Span::pii(a, b, label));
            }
        }
    }
    if let Some(s) = cur {
        raw.push(s);
    }

    let mut clean: Vec<Span> = Vec::with_capacity(raw.len());
    for mut s in raw {
        while s.start < s.end
            && let Some(ch) = text[s.start..s.end].chars().next()
            && matches!(ch, ' ' | '\t' | '\n' | '\r' | '\'' | '"')
        {
            s.start += ch.len_utf8();
        }
        while s.start < s.end
            && let Some(ch) = text[s.start..s.end].chars().next_back()
            && matches!(ch, ' ' | '\t' | '\n' | '\r' | '\'' | '"' | ',' | ';')
        {
            s.end -= ch.len_utf8();
        }
        if s.start < s.end {
            clean.push(s);
        }
    }

    clean.sort_by_key(|s| s.start);
    let mut out: Vec<Span> = Vec::with_capacity(clean.len());
    for mut s in clean {
        if s.label.is_secret() && s.label != SpanLabel::SecretPrivateKey {
            while s.start > 0
                && let Some(ch) = text[..s.start].chars().next_back()
                && !is_stop_left(ch)
            {
                s.start -= ch.len_utf8();
            }
            while s.end < text.len()
                && let Some(ch) = text[s.end..].chars().next()
                && !is_stop_right(ch)
            {
                s.end += ch.len_utf8();
            }
            if s.end > s.start
                && text[s.start..s.end].ends_with('.')
                && (s.end == text.len()
                    || text[s.end..]
                        .chars()
                        .next()
                        .is_some_and(char::is_whitespace))
            {
                s.end -= 1;
            }
        } else if !s.label.is_secret() {
            // Snap subword token boundaries to full ASCII alphanumeric word boundaries
            // so BPE/SentencePiece splits (e.g. postal code `9|4043` or surname subwords)
            // never leak trailing/leading fragments.
            while s.start > 0
                && let Some(ch) = text[..s.start].chars().next_back()
                && ch.is_ascii_alphanumeric()
            {
                s.start -= ch.len_utf8();
            }
            while s.end < text.len()
                && let Some(ch) = text[s.end..].chars().next()
                && ch.is_ascii_alphanumeric()
            {
                s.end += ch.len_utf8();
            }
            // If a PERSON span covers a capitalized given name and is immediately followed
            // by a single space + capitalized surname token, complete the full name span
            // so the surname is never left behind.
            if s.label == SpanLabel::Person {
                s.end = extend_person_surname(text, s.start, s.end);
            }
        }

        if let Some(last) = out.last_mut()
            && s.label.is_secret()
            && last.label.is_secret()
            && s.start < last.end
        {
            last.end = last.end.max(s.end);
            continue;
        }
        // Merge adjacent same-label ADDRESS spans separated only by address punctuation/whitespace
        // (e.g. `, `, `\n`, ` `) or adjacent PERSON spans separated by a single space.
        if let Some(last) = out.last_mut()
            && last.label == s.label
            && s.start >= last.end
        {
            let gap = &text[last.end..s.start];
            let merge_address = last.label == SpanLabel::Address
                && gap.len() <= 6
                && gap
                    .chars()
                    .all(|c| matches!(c, ' ' | '\t' | ',' | ';' | '\n' | '\r'))
                && gap.chars().filter(|&c| c == '\n').count() <= 1;
            let merge_person = last.label == SpanLabel::Person && gap == " ";
            if merge_address || merge_person {
                last.end = last.end.max(s.end);
                continue;
            }
        }
        out.push(s);
    }
    out
}

/// If `text[start..end]` is a single capitalized ASCII word (a given name) and is
/// immediately followed by a single space and a capitalized surname token `[A-Z][a-z]{1,24}`
/// (not a code symbol or common non-surname English word), return the extended end offset.
fn extend_person_surname(text: &str, start: usize, end: usize) -> usize {
    let prefix = &text[start..end];
    if prefix.is_empty()
        || prefix.contains(char::is_whitespace)
        || !prefix
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase())
    {
        return end;
    }
    let rest = &text[end..];
    let Some(after_space) = rest.strip_prefix(' ') else {
        return end;
    };
    let word_len = after_space
        .bytes()
        .take_while(u8::is_ascii_alphabetic)
        .count();
    if !(2..=24).contains(&word_len) {
        return end;
    }
    let word = &after_space[..word_len];
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return end;
    };
    if !first.is_ascii_uppercase() || !chars.all(|c| c.is_ascii_lowercase()) {
        return end;
    }
    // Never swallow code symbols/method calls (e.g. `Foo(`, `Foo::`, `Foo_bar`, `Foo.bar`).
    let next_byte = after_space.as_bytes().get(word_len).copied();
    if matches!(next_byte, Some(b'(' | b'_' | b'/' | b'\\' | b'=')) {
        return end;
    }
    if next_byte == Some(b':') && after_space.as_bytes().get(word_len + 1) == Some(&b':') {
        return end;
    }
    if matches!(
        word,
        "The"
            | "This"
            | "That"
            | "These"
            | "Those"
            | "From"
            | "For"
            | "With"
            | "About"
            | "Into"
            | "Over"
            | "Under"
            | "After"
            | "Before"
            | "During"
            | "Please"
            | "Contact"
            | "Email"
            | "Phone"
            | "Call"
            | "User"
            | "Assistant"
            | "System"
            | "Error"
            | "Warning"
            | "Note"
            | "Monday"
            | "Tuesday"
            | "Wednesday"
            | "Thursday"
            | "Friday"
            | "Saturday"
            | "Sunday"
            | "January"
            | "February"
            | "March"
            | "April"
            | "May"
            | "June"
            | "July"
            | "August"
            | "September"
            | "October"
            | "November"
            | "December"
    ) {
        return end;
    }
    end + 1 + word_len
}

fn is_stop_left(ch: char) -> bool {
    matches!(
        ch,
        ' ' | '\t' | '\n' | '\r' | '\'' | '"' | '`' | '=' | ':' | '(' | '<' | '[' | '{' | ','
    )
}

fn is_stop_right(ch: char) -> bool {
    matches!(
        ch,
        ' ' | '\t' | '\n' | '\r' | '\'' | '"' | '`' | '&' | ',' | ';' | ')' | ']' | '}' | '>'
    )
}

/// Merge overlapping spans; secret labels and `locked` provenance always win over PII.
#[must_use]
pub fn merge_spans(mut spans: Vec<Span>) -> Vec<Span> {
    spans.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| b.end.cmp(&a.end)));
    let mut out: Vec<Span> = Vec::with_capacity(spans.len());
    for s in spans {
        if s.start >= s.end {
            continue;
        }
        if let Some(top) = out.last_mut()
            && s.start < top.end
        {
            top.end = top.end.max(s.end);
            top.locked |= s.locked;
            top.from_b64_secret |= s.from_b64_secret;
            if s.label.is_secret() && !top.label.is_secret() {
                top.label = s.label;
            }
            continue;
        }
        out.push(s);
    }
    out
}

/// Apply merged non-overlapping spans to `text`, returning the redacted string.
#[must_use]
pub fn apply_spans(text: &str, spans: &[Span]) -> String {
    if spans.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for s in spans {
        if s.start < cursor
            || s.end > text.len()
            || !text.is_char_boundary(s.start)
            || !text.is_char_boundary(s.end)
        {
            continue;
        }
        out.push_str(&text[cursor..s.start]);
        out.push_str(s.label.placeholder());
        cursor = s.end;
    }
    out.push_str(&text[cursor..]);
    out
}

/// Standard cache subpaths checked under `$XDG_CACHE_HOME` and `$HOME/.cache`.
const CACHE_MODEL_SUBPATHS: &[&str] = &[
    "trace-collective/egemma-pii-secrets",
    "trace-collector/egemma/eg2cpu-model",
];

fn has_model_weights(dir: &Path) -> bool {
    let files = resolve_model_files(dir);
    files.model_safetensors.is_some() && files.head_safetensors.is_some()
}

fn resolve_model_dir_with_bases(
    explicit: Option<&Path>,
    env_dirs: &[PathBuf],
    cache_bases: &[PathBuf],
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    for dir in env_dirs {
        if !dir.as_os_str().is_empty() {
            return Some(dir.clone());
        }
    }
    for base in cache_bases {
        for rel in CACHE_MODEL_SUBPATHS {
            let candidate = base.join(rel);
            if has_model_weights(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Resolve the default `egemma-pii-secrets` model directory.
///
/// Lookup order:
/// 1. Explicit `--model-dir` flag
/// 2. `TRACE_COLLECTOR_MODEL_DIR` or `TC_MODEL_DIR` environment variable
/// 3. `$XDG_CACHE_HOME` then `$HOME/.cache` for:
///    - `trace-collective/egemma-pii-secrets`
///    - `trace-collector/egemma/eg2cpu-model`
///
///    Valid directory symlinks inside the cache are followed.
#[must_use]
pub fn resolve_model_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    let mut env_dirs = Vec::new();
    for var in ["TRACE_COLLECTOR_MODEL_DIR", "TC_MODEL_DIR"] {
        if let Ok(env_dir) = std::env::var(var)
            && !env_dir.trim().is_empty()
        {
            env_dirs.push(PathBuf::from(env_dir));
        }
    }
    let mut cache_bases = Vec::new();
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        cache_bases.push(PathBuf::from(xdg));
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        cache_bases.push(PathBuf::from(home).join(".cache"));
    }
    resolve_model_dir_with_bases(explicit, &env_dirs, &cache_bases)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_exact_token_predictions_with_each_occurrences_offsets_in_order() {
        let texts = ["Alice bob Alice", "é Alice"];
        let window = |text_idx, token, start, end| WindowRef {
            text_idx,
            ids: vec![2, token, 1],
            offsets: vec![(0, 0), (start, end), (0, 0)],
        };
        let windows = [
            window(0, 42, 0, 5),
            window(0, 43, 6, 9),
            window(0, 42, 10, 15),
            window(1, 42, 3, 8),
        ];
        let mut predictions = vec![vec![], vec![]];
        let mut seen = vec![];
        classify_windows(&windows, &texts, &mut predictions, 1, |batch| {
            assert_eq!(batch.len(), 1);
            seen.push(batch[0][1]);
            vec![vec![0, if batch[0][1] == 42 { 1 } else { 7 }, 0]]
        })
        .expect("complete");
        assert_eq!(seen, [42, 43]);
        let spans: Vec<_> = predictions
            .iter()
            .flatten()
            .map(|s| (s.start, s.end, s.label))
            .collect();
        assert_eq!(
            spans,
            [
                (0, 5, SpanLabel::Person),
                (6, 9, SpanLabel::Email),
                (10, 15, SpanLabel::Person),
                (3, 8, SpanLabel::Person),
            ]
        );
    }

    #[test]
    fn reject_incomplete_classification() {
        let win = WindowRef {
            text_idx: 0,
            ids: vec![1],
            offsets: vec![(0, 1)],
        };
        for tags in [vec![], vec![vec![]]] {
            let result =
                classify_windows(std::slice::from_ref(&win), &["a"], &mut [vec![]], 6, |_| {
                    tags.clone()
                });
            assert!(matches!(result, Err(CollectorError::Detector(_))));
        }
    }

    #[test]
    fn rules_redact_secrets_and_veto_public_shapes() {
        let text = "Token ghp_abcdefghijklmnopqrstuvwxyz123456 and sha 98eba7d519b1e639d6fb4ebbe83355d6f01a6502 and uuid 550e8400-e29b-41d4-a716-446655440000 and email alice@example.org";
        let detector = RulesOnlyDetector;
        let spans = detector.detect_batch(&[text]).expect("detect");
        let redacted = apply_spans(text, &spans[0]);
        assert!(redacted.contains("[REDACTED:SECRET_TOKEN]"));
        assert!(redacted.contains("[REDACTED:EMAIL]"));
        assert!(redacted.contains("98eba7d519b1e639d6fb4ebbe83355d6f01a6502"));
        assert!(redacted.contains("550e8400-e29b-41d4-a716-446655440000"));
        assert!(!redacted.contains("ghp_"));
        assert!(!redacted.contains("alice@example.org"));
    }

    #[test]
    fn merge_prefers_secret_and_preserves_locked() {
        let merged = merge_spans(vec![
            Span::pii(0, 10, SpanLabel::Person),
            Span::locked_secret(5, 15, SpanLabel::SecretToken),
        ]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].start, 0);
        assert_eq!(merged[0].end, 15);
        assert_eq!(merged[0].label, SpanLabel::SecretToken);
        assert!(merged[0].locked);
    }

    #[test]
    fn model_auto_discovery_finds_standard_and_eg2cpu_cache_subpaths() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_root = dir.path().join("cache");
        let alt_model = cache_root.join("trace-collector/egemma/eg2cpu-model");
        std::fs::create_dir_all(&alt_model).expect("mkdir");
        std::fs::write(alt_model.join("model.safetensors"), b"stub").expect("write model");
        std::fs::write(alt_model.join("head.safetensors"), b"stub").expect("write head");

        let found = resolve_model_dir_with_bases(None, &[], std::slice::from_ref(&cache_root));
        assert_eq!(found.as_deref(), Some(alt_model.as_path()));

        // Primary subpath takes precedence when both exist.
        let primary = cache_root.join("trace-collective/egemma-pii-secrets");
        std::fs::create_dir_all(&primary).expect("mkdir primary");
        std::fs::write(primary.join("model.safetensors"), b"stub").expect("write model");
        std::fs::write(primary.join("head.safetensors"), b"stub").expect("write head");

        let found_primary = resolve_model_dir_with_bases(None, &[], &[cache_root]);
        assert_eq!(found_primary.as_deref(), Some(primary.as_path()));
    }

    #[test]
    fn upstream_hf_download_subdir_layout_resolves_and_matches_flat_digest() {
        let dir = tempfile::tempdir().expect("tempdir");
        let flat = dir.path().join("flat");
        let upstream = dir.path().join("upstream");
        std::fs::create_dir_all(&flat).expect("mkdir flat");
        std::fs::create_dir_all(upstream.join("encoder")).expect("mkdir encoder");
        std::fs::create_dir_all(upstream.join("tokenizer")).expect("mkdir tokenizer");

        for (rel_flat, rel_up, bytes) in [
            (
                "head.safetensors",
                "head.safetensors",
                b"head-bytes".as_slice(),
            ),
            (
                "model.safetensors",
                "encoder/model.safetensors",
                b"model-bytes".as_slice(),
            ),
            (
                "config.json",
                "encoder/config.json",
                b"{\"hidden_size\":1}".as_slice(),
            ),
            (
                "tokenizer.json",
                "tokenizer/tokenizer.json",
                b"{}".as_slice(),
            ),
        ] {
            std::fs::write(flat.join(rel_flat), bytes).expect("write flat");
            std::fs::write(upstream.join(rel_up), bytes).expect("write upstream");
        }
        // Upstream HF repo also has a root wrapper `config.json` that differs from `encoder/config.json`;
        // `resolve_model_files` must pick `encoder/config.json` (matching `eg2cpu::Model::load`) so
        // flat and upstream layouts produce the IDENTICAL public model_revision digest!
        std::fs::write(upstream.join("config.json"), b"{\"wrapper\":true}").expect("write wrapper");
        // Adding a local-only tokenizer.eg2tok cache must NOT change the public upstream digest.
        std::fs::write(flat.join("tokenizer.eg2tok"), b"local-cache-only").expect("write eg2tok");

        let flat_files = resolve_model_files(&flat);
        let up_files = resolve_model_files(&upstream);
        assert!(flat_files.is_complete());
        assert!(up_files.is_complete());
        assert!(has_model_weights(&upstream));

        let d_flat = compute_verified_upstream_model_digest(&[
            (
                "config.json",
                flat_files.config_json.as_deref().expect("cfg"),
            ),
            (
                "head.safetensors",
                flat_files.head_safetensors.as_deref().expect("head"),
            ),
            (
                "model.safetensors",
                flat_files.model_safetensors.as_deref().expect("model"),
            ),
            (
                "tokenizer.json",
                flat_files.tokenizer_json.as_deref().expect("tok"),
            ),
        ])
        .expect("flat digest");
        let d_up = compute_verified_upstream_model_digest(&[
            ("config.json", up_files.config_json.as_deref().expect("cfg")),
            (
                "head.safetensors",
                up_files.head_safetensors.as_deref().expect("head"),
            ),
            (
                "model.safetensors",
                up_files.model_safetensors.as_deref().expect("model"),
            ),
            (
                "tokenizer.json",
                up_files.tokenizer_json.as_deref().expect("tok"),
            ),
        ])
        .expect("upstream digest");
        assert_eq!(d_flat, d_up);
        assert!(d_flat.starts_with("sha256:"));
    }

    #[test]
    fn decode_bio_spans_completes_subword_zip_adjacent_address_and_surname_generalization() {
        // 1. Subword split on postal code (`8|5004`) + adjacent ADDRESS spans across newline/comma.
        let addr_text = "Ship to 410 Cedar Ave\nPhoenix, AZ 85004 today";
        let s1 = addr_text.find("410 Cedar Ave").expect("s1");
        let e1 = s1 + "410 Cedar Ave".len();
        let s2 = addr_text.find("Phoenix").expect("s2");
        let e2 = s2 + "Phoenix".len();
        let s3 = addr_text.find("AZ").expect("s3");
        let e3 = s3 + "AZ".len();
        let s4 = addr_text.find("5004").expect("s4"); // clipped leading '8'
        let e4 = s4 + "5004".len();
        // ADDRESS is index 1 in EGEMMA_LABELS -> B-ADDRESS = 3
        let spans = decode_bio_spans(
            &[3, 3, 3, 3],
            &[(s1, e1), (s2, e2), (s3, e3), (s4, e4)],
            addr_text,
        );
        assert_eq!(spans.len(), 1);
        assert_eq!(
            &addr_text[spans[0].start..spans[0].end],
            "410 Cedar Ave\nPhoenix, AZ 85004"
        );

        // 2. Capitalized given name followed by capitalized surname token (`Marcus Holloway`)
        let person_text = "Assigned to Marcus Holloway for review.";
        let ps = person_text.find("Marcus").expect("ps");
        let pe = ps + "Marcus".len();
        // PERSON is index 0 -> B-PERSON = 1
        let p_spans = decode_bio_spans(&[1], &[(ps, pe)], person_text);
        assert_eq!(p_spans.len(), 1);
        assert_eq!(
            &person_text[p_spans[0].start..p_spans[0].end],
            "Marcus Holloway"
        );

        // 3. Does NOT swallow code calls or non-surname stopwords (`Marcus Call(` / `Marcus Please`).
        let code_text = "Owner Marcus Please check Marcus Builder(x)";
        let c1 = code_text.find("Marcus").expect("c1");
        let c2 = code_text.rfind("Marcus").expect("c2");
        let c_spans = decode_bio_spans(&[1, 1], &[(c1, c1 + 6), (c2, c2 + 6)], code_text);
        assert_eq!(&code_text[c_spans[0].start..c_spans[0].end], "Marcus");
        assert_eq!(&code_text[c_spans[1].start..c_spans[1].end], "Marcus");
    }

    #[test]
    fn all_span_label_placeholders_use_consistent_upper_snake_format() {
        for label in EGEMMA_LABELS {
            let expected = format!("[REDACTED:{}]", label.as_code());
            assert_eq!(label.placeholder(), expected);
            assert!(
                label
                    .as_code()
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || b == b'_'),
                "non-canonical label code: {}",
                label.as_code()
            );
        }
    }
}
