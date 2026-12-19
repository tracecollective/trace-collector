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

/// Pluggable PII & secret span detector.
pub trait PiiDetector: Send + Sync {
    /// Human-readable detector identifier.
    fn name(&self) -> &'static str;

    /// Detect spans across a batch of strings (enabling cross-event window batching).
    ///
    /// # Errors
    /// Returns [`CollectorError::Detector`] if inference fails.
    fn detect_batch(&self, texts: &[&str]) -> Result<Vec<Vec<Span>>, CollectorError>;
}

/// Deterministic-only detector (no neural weights required; ideal for unit tests).
#[derive(Debug, Default, Clone, Copy)]
pub struct RulesOnlyDetector;

impl PiiDetector for RulesOnlyDetector {
    fn name(&self) -> &'static str {
        "deterministic-rules-only"
    }

    fn detect_batch(&self, texts: &[&str]) -> Result<Vec<Vec<Span>>, CollectorError> {
        Ok(texts
            .iter()
            .map(|t| merge_spans(trace_rules::apply_veto(trace_rules::rule_spans(t), t)))
            .collect())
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

impl Eg2CpuDetector {
    /// Load `model.safetensors`, `head.safetensors`, and `tokenizer.eg2tok`
    /// (falling back to `tokenizer.json` only if `tokenizer.eg2tok` is absent).
    ///
    /// # Errors
    /// Returns [`CollectorError::Environment`] or [`CollectorError::Detector`] if
    /// weights or tokenizer files are missing or invalid.
    pub fn load(model_dir: &Path) -> Result<Self, CollectorError> {
        let head_path = model_dir.join("head.safetensors");
        if !model_dir.join("model.safetensors").is_file() || !head_path.is_file() {
            return Err(CollectorError::Environment {
                message: format!(
                    "egemma-pii-secrets weights incomplete in {}",
                    model_dir.display()
                ),
                hint: "pass --model-dir <dir> containing model.safetensors, head.safetensors, config.json, and tokenizer.eg2tok (or tokenizer.json)".to_owned(),
            });
        }

        let model = Model::load(model_dir)
            .map_err(|e| CollectorError::Detector(format!("failed to load eg2cpu model: {e}")))?;
        let head = TokenHead::load(&head_path)
            .map_err(|e| CollectorError::Detector(format!("failed to load TokenHead: {e}")))?;

        let eg2tok_path = model_dir.join("tokenizer.eg2tok");
        let tokenizer =
            if eg2tok_path.is_file() && std::env::var("EG2_FAST_TOK").as_deref() != Ok("0") {
                let fast = FastTokenizer::load(&eg2tok_path, SEQ_LEN).map_err(|e| {
                    CollectorError::Detector(format!("failed to load tokenizer.eg2tok: {e}"))
                })?;
                TokenizerBackend::Fast(fast)
            } else {
                let tok_path = model_dir.join("tokenizer.json");
                let mut hf = tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| {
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

        Ok(Self {
            model,
            head,
            tokenizer,
            model_dir: model_dir.to_path_buf(),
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
        struct WindowRef {
            text_idx: usize,
            ids: Vec<u32>,
            offsets: Vec<(usize, usize)>,
        }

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

        let use_full_scheduler = std::env::var_os("EG2_MAX_IN_FLIGHT").is_some();
        if use_full_scheduler {
            let id_slices: Vec<&[u32]> = windows.iter().map(|w| w.ids.as_slice()).collect();
            let tag_batches = self.model.classify_tokens_batch(&id_slices, &self.head);
            for (win, tags) in windows.iter().zip(tag_batches.iter()) {
                let text = texts[win.text_idx];
                let spans = decode_bio_spans(tags, &win.offsets, text);
                per_text[win.text_idx].extend(spans);
            }
        } else {
            for chunk in windows.chunks(BATCH_CHUNK_SIZE) {
                let id_slices: Vec<&[u32]> = chunk.iter().map(|w| w.ids.as_slice()).collect();
                let tag_batches = self.model.classify_tokens_batch(&id_slices, &self.head);
                for (win, tags) in chunk.iter().zip(tag_batches.iter()) {
                    let text = texts[win.text_idx];
                    let spans = decode_bio_spans(tags, &win.offsets, text);
                    per_text[win.text_idx].extend(spans);
                }
            }
        }

        Ok(per_text)
    }
}

impl PiiDetector for Eg2CpuDetector {
    fn name(&self) -> &'static str {
        "eg2cpu-int8-g64+rules"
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
        }

        if let Some(last) = out.last_mut()
            && s.label.is_secret()
            && last.label.is_secret()
            && s.start < last.end
        {
            last.end = last.end.max(s.end);
            continue;
        }
        out.push(s);
    }
    out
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
    dir.join("model.safetensors").is_file() && dir.join("head.safetensors").is_file()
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
