//! Offline PII & secret detection: native `eg2cpu` INT8-G64 neural tagger +
//! `FastTokenizer` (`tokenizer.eg2tok` mmap, zero `tokenizer.json` RSS) +
//! full `trace_rules` (recursive base64 + unformatted numeric PII + vetoes).

use crate::error::CollectorError;
use crate::trace_rules;
use eg2cpu::{FastTokenizer, Model, TokenHead};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::io::BufRead as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Sliding-window parameters matching `nekomimi-llc/egemma-pii-secrets/redact.py`.
const SEQ_LEN: usize = 512;
const STRIDE: usize = 128;
/// Optimal concurrent workspaces on multi-core CPUs when `EG2_MAX_IN_FLIGHT` is unset.
const BATCH_CHUNK_SIZE: usize = 6;
/// Bounded in-memory framed 512/128 window prediction cache limits (exact token-ID keys).
const MAX_WINDOW_CACHE_ENTRIES: usize = 4096;
const MAX_WINDOW_CACHE_BYTES: usize = 16 * 1024 * 1024;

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

    fn detect_batch(&self, texts: &[&str]) -> Result<SpanBatch, CollectorError> {
        let workers = Self::worker_count(texts.len());
        if workers <= 1 {
            return Ok(texts
                .iter()
                .map(|t| merge_spans(trace_rules::apply_veto(trace_rules::rule_spans(t), t)))
                .collect());
        }

        let chunk_size = texts.len().div_ceil(workers);
        let mut out: SpanBatch = vec![Vec::new(); texts.len()];
        std::thread::scope(|scope| {
            let handles: Vec<_> = texts
                .chunks(chunk_size)
                .zip(out.chunks_mut(chunk_size))
                .map(|(text_chunk, out_chunk)| {
                    scope.spawn(move || {
                        for (&t, slot) in text_chunk.iter().zip(out_chunk.iter_mut()) {
                            *slot =
                                merge_spans(trace_rules::apply_veto(trace_rules::rule_spans(t), t));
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
        let mut detected: SpanBatch = vec![Vec::new(); texts.len()];
        let mut locked: SpanBatch = vec![Vec::new(); texts.len()];
        std::thread::scope(|scope| {
            let handles: Vec<_> = texts
                .chunks(chunk_size)
                .zip(detected.chunks_mut(chunk_size))
                .zip(locked.chunks_mut(chunk_size))
                .map(|((text_chunk, det_chunk), lck_chunk)| {
                    scope.spawn(move || {
                        for ((&t, d_slot), l_slot) in text_chunk
                            .iter()
                            .zip(det_chunk.iter_mut())
                            .zip(lck_chunk.iter_mut())
                        {
                            let (d, l) = process_one(t);
                            *d_slot = d;
                            *l_slot = l;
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
        Ok((detected, Some(locked)))
    }
}

enum TokenizerBackend {
    Fast(FastTokenizer),
    Hf(Box<tokenizers::Tokenizer>),
}

/// Bounded in-memory cache of BIO tag predictions keyed by the exact complete,
/// framed 512/128 token-ID window (`[BOS, ..., EOS]`).
///
/// Keying by exact token-ID slice equality (never a lossy hash alone, and never
/// byte offsets or decoded spans) guarantees 100% bit-for-bit identical BIO tags
/// to uncached `eg2cpu` inference while avoiding redundant forward passes across
/// window groups, multi-turn prefixes, base64 inner scans, and repeated calls.
struct WindowPredictionCache {
    entries: HashMap<Arc<[u32]>, Arc<[u32]>>,
    order: VecDeque<Arc<[u32]>>,
    bytes_used: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl WindowPredictionCache {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            bytes_used: 0,
            max_entries,
            max_bytes,
        }
    }

    fn entry_bytes(ids_len: usize, tags_len: usize) -> usize {
        ids_len
            .saturating_add(tags_len)
            .saturating_mul(std::mem::size_of::<u32>())
    }

    fn get(&self, ids: &[u32]) -> Option<Arc<[u32]>> {
        self.entries.get(ids).map(Arc::clone)
    }

    fn insert_slice(&mut self, ids: &[u32], tags: &[u32]) {
        if self.max_entries == 0 || self.entries.contains_key(ids) {
            return;
        }
        self.insert(ids, Arc::from(tags));
    }

    fn insert(&mut self, ids: &[u32], tags: Arc<[u32]>) {
        if self.max_entries == 0 || self.entries.contains_key(ids) {
            return;
        }
        let cost = Self::entry_bytes(ids.len(), tags.len());
        if cost > self.max_bytes {
            return;
        }
        while self.entries.len() >= self.max_entries
            || self.bytes_used.saturating_add(cost) > self.max_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest) {
                self.bytes_used = self
                    .bytes_used
                    .saturating_sub(Self::entry_bytes(oldest.len(), evicted.len()));
            }
        }
        let key: Arc<[u32]> = Arc::from(ids);
        self.entries.insert(Arc::clone(&key), tags);
        self.order.push_back(key);
        self.bytes_used = self.bytes_used.saturating_add(cost);
    }
}

/// Native in-process `eg2cpu` INT8-G64 detector (`nekomimi-llc/egemma-pii-secrets`)
/// using mmap'd `FastTokenizer` (`tokenizer.eg2tok`) + `trace_rules` + vetoes.
pub struct Eg2CpuDetector {
    model: Model,
    head: TokenHead,
    tokenizer: TokenizerBackend,
    model_dir: PathBuf,
    verified_model_digest: String,
    window_cache: Mutex<WindowPredictionCache>,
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
            window_cache: Mutex::new(WindowPredictionCache::new(
                MAX_WINDOW_CACHE_ENTRIES,
                MAX_WINDOW_CACHE_BYTES,
            )),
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
            let cached = self
                .window_cache
                .lock()
                .ok()
                .and_then(|cache| cache.get(&ids));
            if let Some(tags) = cached {
                out.extend(decode_bio_spans(&tags, &offsets, text));
            } else {
                let computed = self.model.classify_tokens(&ids, &self.head);
                out.extend(decode_bio_spans(&computed, &offsets, text));
                if let Ok(mut cache) = self.window_cache.lock() {
                    cache.insert_slice(&ids, &computed);
                }
            }
        }
        out
    }

    fn model_spans_batch(&self, texts: &[&str]) -> Result<SpanBatch, CollectorError> {
        let mut windows = FlatWindows::default();
        for (text_idx, &text) in texts.iter().enumerate() {
            if text.trim().is_empty() {
                continue;
            }
            for (ids, offsets) in self.encode_windows(text)? {
                windows.push(text_idx, &ids, &offsets);
            }
        }

        let mut per_text: SpanBatch = vec![Vec::new(); texts.len()];
        if windows.is_empty() {
            return Ok(per_text);
        }

        let batch_size = if std::env::var_os("EG2_MAX_IN_FLIGHT").is_some() {
            WINDOW_GROUP_SIZE
        } else {
            BATCH_CHUNK_SIZE
        };
        for group in windows.metas.chunks(WINDOW_GROUP_SIZE) {
            classify_windows(
                group,
                &windows.ids,
                &windows.offsets,
                texts,
                &mut per_text,
                batch_size,
                Some(&self.window_cache),
                |batch, out| {
                    let rows = self.model.classify_tokens_batch(batch, &self.head);
                    for row in rows {
                        out.push(&row);
                    }
                },
            )?;
        }
        Ok(per_text)
    }
}

// Bound temporary per-group scratch to at most 4096 windows.
const WINDOW_GROUP_SIZE: usize = 4096;

#[derive(Clone, Copy)]
struct WindowMeta {
    text_idx: usize,
    start: usize,
    len: usize,
}

#[derive(Default)]
struct FlatWindows {
    ids: Vec<u32>,
    offsets: Vec<(usize, usize)>,
    metas: Vec<WindowMeta>,
}

impl FlatWindows {
    fn push(&mut self, text_idx: usize, ids: &[u32], offsets: &[(usize, usize)]) {
        let start = self.ids.len();
        self.ids.extend_from_slice(ids);
        self.offsets.extend_from_slice(offsets);
        self.metas.push(WindowMeta {
            text_idx,
            start,
            len: ids.len(),
        });
    }

    fn is_empty(&self) -> bool {
        self.metas.is_empty()
    }
}

#[derive(Default)]
struct FlatTagBatch {
    tags: Vec<u32>,
    bounds: Vec<(usize, usize)>,
}

impl FlatTagBatch {
    fn clear(&mut self) {
        self.tags.clear();
        self.bounds.clear();
    }

    fn push(&mut self, row: &[u32]) {
        let start = self.tags.len();
        self.tags.extend_from_slice(row);
        self.bounds.push((start, self.tags.len()));
    }

    fn len(&self) -> usize {
        self.bounds.len()
    }

    fn get(&self, idx: usize) -> Option<&[u32]> {
        let &(s, e) = self.bounds.get(idx)?;
        self.tags.get(s..e)
    }

    fn iter(&self) -> impl Iterator<Item = &[u32]> {
        self.bounds.iter().filter_map(|&(s, e)| self.tags.get(s..e))
    }
}

enum SlotPrediction {
    Cached(Arc<[u32]>),
    Fresh(usize),
    Pending,
}

// The classifier sees only the complete, framed token sequence. Reuse its tags
// on exact equality (both intra-group and across calls via the bounded cache),
// never byte offsets or final spans. Even a single changed token can affect
// every prediction in its window.
#[allow(clippy::too_many_arguments)]
fn classify_windows(
    metas: &[WindowMeta],
    all_ids: &[u32],
    all_offsets: &[(usize, usize)],
    texts: &[&str],
    per_text: &mut [Vec<Span>],
    batch_size: usize,
    cache: Option<&Mutex<WindowPredictionCache>>,
    mut classify: impl FnMut(&[&[u32]], &mut FlatTagBatch),
) -> Result<(), CollectorError> {
    let mut index: HashMap<&[u32], usize> = HashMap::with_capacity(metas.len());
    let mut unique_ids: Vec<&[u32]> = Vec::new();
    let mut resolved: Vec<SlotPrediction> = Vec::new();
    let mut order: Vec<usize> = Vec::with_capacity(metas.len());

    {
        let cache_guard = cache.and_then(|c| c.lock().ok());
        for meta in metas {
            let Some(ids) = all_ids.get(meta.start..meta.start + meta.len) else {
                return Err(CollectorError::Detector(
                    "window slice out of bounds".into(),
                ));
            };
            let slot = *index.entry(ids).or_insert_with(|| {
                let s = unique_ids.len();
                unique_ids.push(ids);
                let pred = match cache_guard.as_ref().and_then(|c| c.get(ids)) {
                    Some(hit) => SlotPrediction::Cached(hit),
                    None => SlotPrediction::Pending,
                };
                resolved.push(pred);
                s
            });
            order.push(slot);
        }
    }

    let mut miss_slots: Vec<usize> = Vec::new();
    let mut miss_ids: Vec<&[u32]> = Vec::new();
    for (slot, (ids, pred)) in unique_ids.iter().zip(resolved.iter()).enumerate() {
        if matches!(pred, SlotPrediction::Pending) {
            miss_slots.push(slot);
            miss_ids.push(ids);
        }
    }

    let mut batch_out = FlatTagBatch::default();
    let mut fresh_tags = FlatTagBatch::default();
    for (slot_chunk, id_chunk) in miss_slots
        .chunks(batch_size)
        .zip(miss_ids.chunks(batch_size))
    {
        batch_out.clear();
        classify(id_chunk, &mut batch_out);
        if batch_out.len() != id_chunk.len()
            || batch_out
                .iter()
                .zip(id_chunk.iter())
                .any(|(row, ids)| row.len() != ids.len())
        {
            return Err(CollectorError::Detector(
                "incomplete token predictions".into(),
            ));
        }
        for (&slot, row) in slot_chunk.iter().zip(batch_out.iter()) {
            let fresh_idx = fresh_tags.len();
            fresh_tags.push(row);
            if let Some(entry) = resolved.get_mut(slot) {
                *entry = SlotPrediction::Fresh(fresh_idx);
            }
        }
    }

    if let Some(c) = cache
        && fresh_tags.len() > 0
        && let Ok(mut guard) = c.lock()
    {
        for (&ids, row) in miss_ids.iter().zip(fresh_tags.iter()) {
            guard.insert_slice(ids, row);
        }
    }

    for (meta, slot) in metas.iter().zip(order) {
        let tags: &[u32] = match resolved.get(slot) {
            Some(SlotPrediction::Cached(arc)) => arc.as_ref(),
            Some(SlotPrediction::Fresh(idx)) => match fresh_tags.get(*idx) {
                Some(slice) => slice,
                None => {
                    return Err(CollectorError::Detector(
                        "missing fresh token prediction".into(),
                    ));
                }
            },
            _ => {
                return Err(CollectorError::Detector(
                    "missing token prediction slot".into(),
                ));
            }
        };
        let Some(offsets) = all_offsets.get(meta.start..meta.start + meta.len) else {
            return Err(CollectorError::Detector(
                "window offsets out of bounds".into(),
            ));
        };
        let (Some(&text), Some(dest)) = (texts.get(meta.text_idx), per_text.get_mut(meta.text_idx))
        else {
            return Err(CollectorError::Detector("text index out of bounds".into()));
        };
        let spans = decode_bio_spans(tags, offsets, text);
        dest.extend(spans);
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

    let mut sorted: Vec<(&str, &Path)> = files.to_vec();
    sorted.sort_by_key(|(name, _)| *name);

    let mut manifest_hasher = Sha256::new();
    let mut file_hex = String::with_capacity(64);
    for (canonical_name, path) in sorted {
        let f = std::fs::File::open(path).map_err(|e| {
            CollectorError::Detector(format!(
                "failed to verify model file {} on disk: {e}",
                path.display()
            ))
        })?;
        let mut reader = std::io::BufReader::with_capacity(64 * 1024, f);
        let mut file_hasher = Sha256::new();
        loop {
            let chunk = reader.fill_buf().map_err(|e| {
                CollectorError::Detector(format!("failed reading model file {canonical_name}: {e}"))
            })?;
            if chunk.is_empty() {
                break;
            }
            file_hasher.update(chunk);
            let consumed = chunk.len();
            reader.consume(consumed);
        }
        file_hex.clear();
        let _ = write!(&mut file_hex, "{:x}", file_hasher.finalize());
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

    fn detect_batch(&self, texts: &[&str]) -> Result<SpanBatch, CollectorError> {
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
        if let Some(slice) = text.get(s.start..s.end) {
            let after_left = slice.trim_start_matches([' ', '\t', '\n', '\r', '\'', '"']);
            s.start += slice.len() - after_left.len();
            let after_right =
                after_left.trim_end_matches([' ', '\t', '\n', '\r', '\'', '"', ',', ';']);
            s.end = s.start + after_right.len();
        }
        if s.start < s.end {
            clean.push(s);
        }
    }

    clean.sort_by_key(|s| s.start);
    let mut out: Vec<Span> = Vec::with_capacity(clean.len());
    for mut s in clean {
        if s.label.is_secret() && s.label != SpanLabel::SecretPrivateKey {
            if let Some(prefix) = text.get(..s.start) {
                s.start = prefix.trim_end_matches(|c| !is_stop_left(c)).len();
            }
            if let Some(suffix) = text.get(s.end..) {
                let trimmed = suffix.trim_start_matches(|c| !is_stop_right(c));
                s.end += suffix.len() - trimmed.len();
            }
            if s.end > s.start
                && text.get(s.start..s.end).is_some_and(|w| w.ends_with('.'))
                && text
                    .get(s.end..)
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace))
            {
                s.end -= 1;
            }
        } else if !s.label.is_secret() {
            // Snap subword token boundaries to full ASCII alphanumeric word boundaries
            // so BPE/SentencePiece splits (e.g. postal code `9|4043` or surname subwords)
            // never leak trailing/leading fragments.
            if let Some(prefix) = text.get(..s.start) {
                s.start = prefix
                    .trim_end_matches(|c: char| c.is_ascii_alphanumeric())
                    .len();
            }
            if let Some(suffix) = text.get(s.end..) {
                let trimmed = suffix.trim_start_matches(|c: char| c.is_ascii_alphanumeric());
                s.end += suffix.len() - trimmed.len();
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
            && let Some(gap) = text.get(last.end..s.start)
        {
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
        if s.start < cursor {
            continue;
        }
        let Some(prefix) = text.get(cursor..s.start) else {
            continue;
        };
        if text.get(s.start..s.end).is_none() {
            continue;
        }
        out.push_str(prefix);
        out.push_str(s.label.placeholder());
        cursor = s.end;
    }
    if let Some(tail) = text.get(cursor..) {
        out.push_str(tail);
    }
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
        let mut windows = FlatWindows::default();
        for (text_idx, token, start, end) in
            [(0, 42, 0, 5), (0, 43, 6, 9), (0, 42, 10, 15), (1, 42, 3, 8)]
        {
            windows.push(text_idx, &[2, token, 1], &[(0, 0), (start, end), (0, 0)]);
        }
        let mut predictions = vec![vec![], vec![]];
        let mut seen = vec![];
        classify_windows(
            &windows.metas,
            &windows.ids,
            &windows.offsets,
            &texts,
            &mut predictions,
            1,
            None,
            |batch, out| {
                assert_eq!(batch.len(), 1);
                seen.push(batch[0][1]);
                out.push(&[0, if batch[0][1] == 42 { 1 } else { 7 }, 0]);
            },
        )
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
    fn window_prediction_cache_is_bit_for_bit_identical_across_calls_and_evictions() {
        // Synthetic multi-turn texts sharing identical framed 512/128 windows across calls,
        // plus distinct windows that force eviction under a tight capacity bound.
        let texts_turn1 = ["Alice in turn one", "Bob in turn one"];
        let texts_turn2 = ["Alice in turn two", "Carol in turn two", "Alice again"];

        let synthetic_model = |ids: &[u32]| -> Vec<u32> {
            // Deterministic context-sensitive tagger: any single token change alters tags.
            let has_person = ids.contains(&100);
            let has_email = ids.contains(&200);
            ids.iter()
                .map(|&tok| match tok {
                    100 => 1,
                    101 if has_person => 2,
                    200 if has_email => 7,
                    _ => 0,
                })
                .collect()
        };

        let mut w1 = FlatWindows::default();
        w1.push(0, &[2, 100, 101, 1], &[(0, 0), (0, 2), (2, 5), (0, 0)]);
        w1.push(1, &[2, 200, 1], &[(0, 0), (0, 3), (0, 0)]);

        let mut w2 = FlatWindows::default();
        // Exact same framed token sequence as w1[0], different offsets & text:
        w2.push(0, &[2, 100, 101, 1], &[(0, 0), (0, 2), (2, 5), (0, 0)]);
        // New window that triggers eviction when max_entries = 2:
        w2.push(1, &[2, 100, 200, 1], &[(0, 0), (0, 2), (2, 5), (0, 0)]);
        // Re-uses w1[0] again:
        w2.push(2, &[2, 100, 101, 1], &[(0, 0), (0, 2), (2, 5), (0, 0)]);

        // Uncached baseline
        let mut uncached1 = vec![vec![]; texts_turn1.len()];
        let mut uncached2 = vec![vec![]; texts_turn2.len()];
        let mut uncached_calls = 0usize;
        classify_windows(
            &w1.metas,
            &w1.ids,
            &w1.offsets,
            &texts_turn1,
            &mut uncached1,
            2,
            None,
            |batch, out| {
                for &ids in batch {
                    uncached_calls += 1;
                    out.push(&synthetic_model(ids));
                }
            },
        )
        .expect("uncached1");
        classify_windows(
            &w2.metas,
            &w2.ids,
            &w2.offsets,
            &texts_turn2,
            &mut uncached2,
            2,
            None,
            |batch, out| {
                for &ids in batch {
                    uncached_calls += 1;
                    out.push(&synthetic_model(ids));
                }
            },
        )
        .expect("uncached2");

        // Cached run with tight bound (max_entries = 2)
        let cache = Mutex::new(WindowPredictionCache::new(2, 1024));
        let mut cached1 = vec![vec![]; texts_turn1.len()];
        let mut cached2 = vec![vec![]; texts_turn2.len()];
        let mut cached_calls = 0usize;
        classify_windows(
            &w1.metas,
            &w1.ids,
            &w1.offsets,
            &texts_turn1,
            &mut cached1,
            2,
            Some(&cache),
            |batch, out| {
                for &ids in batch {
                    cached_calls += 1;
                    out.push(&synthetic_model(ids));
                }
            },
        )
        .expect("cached1");
        classify_windows(
            &w2.metas,
            &w2.ids,
            &w2.offsets,
            &texts_turn2,
            &mut cached2,
            2,
            Some(&cache),
            |batch, out| {
                for &ids in batch {
                    cached_calls += 1;
                    out.push(&synthetic_model(ids));
                }
            },
        )
        .expect("cached2");

        // Exact equivalence across both turns, and fewer model invocations on turn 2.
        assert_eq!(cached1, uncached1);
        assert_eq!(cached2, uncached2);
        assert_eq!(uncached_calls, 4);
        assert_eq!(cached_calls, 3);
        let guard = cache.lock().expect("lock");
        assert!(guard.entries.len() <= 2);
        assert!(guard.bytes_used <= 1024);
    }

    #[test]
    fn window_prediction_cache_enforces_byte_budget_and_exact_key_equality() {
        // Each 4-token entry costs (4 + 4) * 4 = 32 bytes. Budget of 64 bytes fits at most 2.
        let mut cache = WindowPredictionCache::new(16, 64);
        cache.insert_slice(&[2, 10, 20, 1], &[0, 1, 2, 0]);
        cache.insert_slice(&[2, 10, 21, 1], &[0, 0, 7, 0]);
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.bytes_used, 64);

        // Single-token difference MUST NOT collide.
        assert_eq!(
            cache.get(&[2, 10, 20, 1]).as_deref(),
            Some([0, 1, 2, 0].as_slice())
        );
        assert_eq!(
            cache.get(&[2, 10, 21, 1]).as_deref(),
            Some([0, 0, 7, 0].as_slice())
        );
        assert!(cache.get(&[2, 10, 22, 1]).is_none());

        // Inserting a 3rd entry evicts the oldest entry to stay within 64 bytes.
        cache.insert_slice(&[2, 10, 22, 1], &[0, 3, 4, 0]);
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.bytes_used, 64);
        assert!(cache.get(&[2, 10, 20, 1]).is_none());
        assert_eq!(
            cache.get(&[2, 10, 22, 1]).as_deref(),
            Some([0, 3, 4, 0].as_slice())
        );
    }

    #[test]
    fn reject_incomplete_classification() {
        let mut windows = FlatWindows::default();
        windows.push(0, &[1], &[(0, 1)]);
        for tags in [vec![], vec![vec![]]] {
            let result = classify_windows(
                &windows.metas,
                &windows.ids,
                &windows.offsets,
                &["a"],
                &mut [vec![]],
                6,
                None,
                |_, out| {
                    for row in &tags {
                        out.push(row);
                    }
                },
            );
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

    fn synthetic_window_oracle(ids: &[u32]) -> Vec<u32> {
        let num_tags = (EGEMMA_LABELS.len() * 2 + 1) as u32;
        let mut h: u64 = 0x9E37_79B9_7F4A_7C15 ^ (ids.len() as u64);
        for &tok in ids {
            h = h
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(u64::from(tok) ^ 0x517C_C1B7_2722_0A95);
        }
        ids.iter()
            .enumerate()
            .map(|(i, &tok)| {
                if i == 0 || i + 1 == ids.len() {
                    0
                } else {
                    let mixed = h.rotate_left((i as u32) % 63) ^ u64::from(tok).wrapping_mul(31);
                    if mixed.is_multiple_of(5) {
                        ((mixed / 5) as u32) % num_tags
                    } else {
                        0
                    }
                }
            })
            .collect()
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(128))]

        #[test]
        fn prop_window_prediction_cache_enforces_budgets_and_exact_key_invariance(
            max_entries in 0usize..=12,
            max_bytes in 0usize..=512,
            raw_windows in proptest::collection::vec(
                proptest::collection::vec(3u32..14u32, 0usize..=32),
                1..=48
            ),
        ) {
            let mut cache = WindowPredictionCache::new(max_entries, max_bytes);

            for inner in &raw_windows {
                // Frame as [BOS=2, ..inner.., EOS=1] matching eg2cpu 512/128 framing.
                let mut framed = Vec::with_capacity(inner.len() + 2);
                framed.push(2);
                framed.extend_from_slice(inner);
                framed.push(1);

                let expected = synthetic_window_oracle(&framed);
                if let Some(hit) = cache.get(&framed) {
                    proptest::prop_assert_eq!(hit.as_ref(), expected.as_slice());
                } else {
                    cache.insert_slice(&framed, &expected);
                }

                // Entry cap, byte cap, FIFO queue sync, and exact byte accounting invariants.
                proptest::prop_assert!(cache.entries.len() <= max_entries);
                proptest::prop_assert_eq!(cache.order.len(), cache.entries.len());
                proptest::prop_assert!(cache.bytes_used <= max_bytes);
                let accounted: usize = cache
                    .entries
                    .iter()
                    .map(|(k, v)| WindowPredictionCache::entry_bytes(k.len(), v.len()))
                    .sum();
                proptest::prop_assert_eq!(cache.bytes_used, accounted);

                // Every cached value matches fresh oracle computation.
                for (k, v) in &cache.entries {
                    let oracle = synthetic_window_oracle(k);
                    proptest::prop_assert_eq!(v.as_ref(), oracle.as_slice());
                }

                // Single-token perturbation never collides with a different key's tags.
                if framed.len() >= 3 {
                    let mut perturbed = framed.clone();
                    perturbed[1] = perturbed[1].wrapping_add(100);
                    if let Some(hit) = cache.get(&perturbed) {
                        let perturbed_oracle = synthetic_window_oracle(&perturbed);
                        proptest::prop_assert_eq!(hit.as_ref(), perturbed_oracle.as_slice());
                    }
                }
            }
        }

        #[test]
        fn prop_classify_windows_cached_matches_uncached_across_multi_turn_evictions(
            max_entries in 0usize..=6,
            max_bytes in 0usize..=1024,
            batch_size in 1usize..=5,
            turns in proptest::collection::vec(
                proptest::collection::vec(
                    proptest::collection::vec(3u32..10u32, 1usize..=12),
                    1..=8
                ),
                1..=5
            ),
        ) {
            let cache = Mutex::new(WindowPredictionCache::new(max_entries, max_bytes));
            let mut total_uncached_calls = 0usize;
            let mut total_cached_calls = 0usize;

            for turn_windows in &turns {
                // Build synthetic ASCII texts where each token corresponds to a 3-byte word.
                let texts_owned: Vec<String> = turn_windows
                    .iter()
                    .map(|toks| {
                        toks.iter()
                            .map(|t| format!("w{:02}", t % 100))
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .collect();
                let texts: Vec<&str> = texts_owned.iter().map(String::as_str).collect();

                let mut flat = FlatWindows::default();
                for (text_idx, toks) in turn_windows.iter().enumerate() {
                    let mut framed = Vec::with_capacity(toks.len() + 2);
                    let mut offsets = Vec::with_capacity(toks.len() + 2);
                    framed.push(2);
                    offsets.push((0, 0));
                    for (i, &tok) in toks.iter().enumerate() {
                        let start = i * 4;
                        framed.push(tok);
                        offsets.push((start, start + 3));
                    }
                    framed.push(1);
                    offsets.push((0, 0));
                    flat.push(text_idx, &framed, &offsets);
                }

                let mut uncached = vec![vec![]; texts.len()];
                classify_windows(
                    &flat.metas,
                    &flat.ids,
                    &flat.offsets,
                    &texts,
                    &mut uncached,
                    batch_size,
                    None,
                    |batch, out| {
                        for &ids in batch {
                            total_uncached_calls += 1;
                            out.push(&synthetic_window_oracle(ids));
                        }
                    },
                )
                .expect("uncached classify_windows");

                let mut cached = vec![vec![]; texts.len()];
                classify_windows(
                    &flat.metas,
                    &flat.ids,
                    &flat.offsets,
                    &texts,
                    &mut cached,
                    batch_size,
                    Some(&cache),
                    |batch, out| {
                        for &ids in batch {
                            total_cached_calls += 1;
                            out.push(&synthetic_window_oracle(ids));
                        }
                    },
                )
                .expect("cached classify_windows");

                proptest::prop_assert_eq!(cached, uncached);

                let guard = cache.lock().expect("cache lock");
                proptest::prop_assert!(guard.entries.len() <= max_entries);
                proptest::prop_assert_eq!(guard.order.len(), guard.entries.len());
                proptest::prop_assert!(guard.bytes_used <= max_bytes);
                let accounted: usize = guard
                    .entries
                    .iter()
                    .map(|(k, v)| WindowPredictionCache::entry_bytes(k.len(), v.len()))
                    .sum();
                proptest::prop_assert_eq!(guard.bytes_used, accounted);
            }

            proptest::prop_assert!(total_cached_calls <= total_uncached_calls);
        }
    }
}
