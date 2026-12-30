//! Adversarial property-based invariant tests for redaction, span merging,
//! UTF-8 boundary safety, and deterministic placeholder stability.

use proptest::prelude::*;
use serde_json::json;
use tempfile::tempdir;
use trace_collector::detector::{
    EGEMMA_LABELS, PiiDetector, RulesOnlyDetector, Span, apply_spans, merge_spans,
};
use trace_collector::provenance::AllowRoots;
use trace_collector::redactor::{OpaqueCiphertextPolicy, RedactOptions, redact_jsonl};

fn raw_span_strategy(max_offset: usize) -> impl Strategy<Value = Vec<Span>> {
    let label_count = EGEMMA_LABELS.len();
    prop::collection::vec(
        (
            0usize..=max_offset,
            0usize..=max_offset,
            0usize..label_count,
            any::<bool>(),
            any::<bool>(),
        ),
        0..=32,
    )
    .prop_map(|items| {
        items
            .into_iter()
            .map(|(start, end, label_idx, locked, from_b64_secret)| Span {
                start,
                end,
                label: EGEMMA_LABELS[label_idx],
                locked,
                from_b64_secret,
            })
            .collect()
    })
}

fn synthetic_sensitive_text(kind: u8, n: u32) -> String {
    let a = (n % 899) + 100;
    let b = ((n / 7) % 89) + 10;
    let c = ((n / 13) % 8999) + 1000;
    match kind % 6 {
        0 => format!("contact alice{a}@example.org"),
        1 => format!("host 198.51.100.{}", (n % 200) + 10),
        2 => format!("ssn {a}-{b}-{c}"),
        3 => format!("phone ({a}) 555-{c}"),
        4 => format!("token {}_{a}{c}abcdefghijklmnop", "ghp"),
        _ => format!("path /Users/dev_{a}/workspace/main.rs"),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(192))]

    #[test]
    fn prop_merge_spans_sorted_non_overlapping_idempotent_and_preserves_secret_locked(
        spans in raw_span_strategy(96),
    ) {
        let merged = merge_spans(spans.clone());

        // Strictly sorted, non-empty, non-overlapping.
        for s in &merged {
            prop_assert!(s.start < s.end);
        }
        for pair in merged.windows(2) {
            prop_assert!(pair[0].end <= pair[1].start);
        }

        // Every valid input span is fully covered; secret and locked provenance always win.
        for orig in spans.iter().filter(|s| s.start < s.end) {
            let covering = merged
                .iter()
                .find(|m| m.start <= orig.start && orig.end <= m.end);
            let Some(cov) = covering else {
                prop_assert!(false, "valid span {orig:?} was not covered by {merged:?}");
                unreachable!();
            };
            if orig.label.is_secret() {
                prop_assert!(
                    cov.label.is_secret(),
                    "secret span {orig:?} downgraded to PII in {cov:?}"
                );
            }
            if orig.locked {
                prop_assert!(cov.locked, "locked provenance lost for {orig:?} in {cov:?}");
            }
            if orig.from_b64_secret {
                prop_assert!(
                    cov.from_b64_secret,
                    "from_b64_secret provenance lost for {orig:?} in {cov:?}"
                );
            }
        }

        // Idempotent under repeated merging.
        prop_assert_eq!(merge_spans(merged.clone()), merged);
    }

    #[test]
    fn prop_apply_spans_is_utf8_safe_panic_free_and_deterministic_on_arbitrary_unicode(
        text in ".*",
        raw_offsets in prop::collection::vec(
            (0usize..=160, 0usize..=160, 0usize..EGEMMA_LABELS.len(), any::<bool>()),
            0..=24
        ),
    ) {
        // Deliberately include arbitrary byte offsets that may land mid-UTF-8 codepoint,
        // exceed text.len(), be reversed (start > end), or overlap heavily.
        let raw_spans: Vec<Span> = raw_offsets
            .into_iter()
            .map(|(start, end, label_idx, locked)| Span {
                start,
                end,
                label: EGEMMA_LABELS[label_idx],
                locked,
                from_b64_secret: false,
            })
            .collect();

        let direct_a = apply_spans(&text, &raw_spans);
        let direct_b = apply_spans(&text, &raw_spans);
        prop_assert_eq!(&direct_a, &direct_b);

        let merged = merge_spans(raw_spans);
        let merged_a = apply_spans(&text, &merged);
        let merged_b = apply_spans(&text, &merged);
        prop_assert_eq!(&merged_a, &merged_b);

        // Construct valid char-boundary spans from the same string and verify exact replacement.
        let boundaries: Vec<usize> = text
            .char_indices()
            .map(|(idx, _)| idx)
            .chain(std::iter::once(text.len()))
            .collect();
        if boundaries.len() >= 3 {
            let mut valid_spans = Vec::new();
            for (k, pair) in boundaries.windows(2).step_by(2).enumerate() {
                valid_spans.push(Span::pii(
                    pair[0],
                    pair[1],
                    EGEMMA_LABELS[k % EGEMMA_LABELS.len()],
                ));
            }
            let valid_merged = merge_spans(valid_spans);
            let out1 = apply_spans(&text, &valid_merged);
            let out2 = apply_spans(&text, &valid_merged);
            prop_assert_eq!(&out1, &out2);
            for s in &valid_merged {
                prop_assert!(out1.contains(s.label.placeholder()));
            }
        }
    }

    #[test]
    fn prop_redact_jsonl_is_deterministic_and_placeholders_are_stable_across_runs(
        messages in prop::collection::vec(
            (
                "[a-zA-Z0-9 \\t\\u{00E9}\\u{4E2D}\\u{1F680}]{0,30}",
                0u8..6u8,
                any::<u32>(),
                "[a-zA-Z0-9 \\t\\u{00E9}\\u{4E2D}\\u{1F680}]{0,30}",
            ),
            1..=5
        ),
    ) {
        let dir = tempdir().expect("tempdir");
        let root = dir.path().join("prop-repo");
        std::fs::create_dir_all(&root).expect("mkdir");
        let trace_path = root.join("session.jsonl");
        let allow = AllowRoots::try_new(std::slice::from_ref(&root)).expect("allow");
        let det = RulesOnlyDetector;
        let opts = RedactOptions {
            opaque_ciphertext: OpaqueCiphertextPolicy::Omit,
        };

        let mut raw_lines = Vec::with_capacity(messages.len() + 1);
        raw_lines.push(
            json!({
                "type": "session_meta",
                "payload": { "cwd": root.to_string_lossy() }
            })
            .to_string(),
        );
        for (idx, (prefix, kind, salt, suffix)) in messages.iter().enumerate() {
            let frag = synthetic_sensitive_text(*kind, *salt);
            let text = format!("{prefix} {frag} {suffix}");
            let nested_args = json!({ "note": text }).to_string();
            raw_lines.push(
                json!({
                    "type": "response_item",
                    "id": idx,
                    "payload": {
                        "text": text,
                        "arguments": nested_args,
                    }
                })
                .to_string(),
            );
        }
        let raw_jsonl = format!("{}\n", raw_lines.join("\n"));

        let run1 = redact_jsonl(&raw_jsonl, &trace_path, &allow, &det, opts).expect("run1");
        let run2 = redact_jsonl(&raw_jsonl, &trace_path, &allow, &det, opts).expect("run2");

        // Exact cross-run determinism for records, modifications, omissions, and hold status.
        prop_assert_eq!(&run1.records, &run2.records);
        prop_assert_eq!(&run1.per_record_modifications, &run2.per_record_modifications);
        prop_assert_eq!(&run1.omissions, &run2.omissions);
        prop_assert_eq!(run1.held_for_review, run2.held_for_review);

        // Every redacted payload string must contain a canonical placeholder, re-serialize cleanly
        // as valid JSON when nested, and canonical placeholders themselves produce zero spans on rescan.
        for rec in run1.records.iter().skip(1) {
            let text = rec
                .pointer("/payload/text")
                .and_then(serde_json::Value::as_str)
                .expect("payload text");
            prop_assert!(
                text.contains("[REDACTED:"),
                "expected redaction placeholder in {text:?}"
            );
            let nested = rec
                .pointer("/payload/arguments")
                .and_then(serde_json::Value::as_str)
                .expect("nested arguments");
            let parsed_nested: serde_json::Value =
                serde_json::from_str(nested).expect("nested JSON remains valid after redaction");
            let note = parsed_nested["note"].as_str().expect("nested note");
            prop_assert!(
                note.contains("[REDACTED:"),
                "expected nested redaction placeholder in {note:?}"
            );
        }

        // Canonical placeholders themselves are fixed points under detector + apply_spans.
        let placeholders: Vec<&str> = EGEMMA_LABELS.iter().map(|l| l.placeholder()).collect();
        let rescan = det.detect_batch(&placeholders).expect("rescan placeholders");
        for (ph, spans) in placeholders.iter().zip(rescan.iter()) {
            prop_assert_eq!(apply_spans(ph, spans), *ph);
        }
    }
}
