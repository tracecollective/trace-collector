//! Evaluate `Eg2CpuDetector` (INT8-G64 + `FastTokenizer` + full Rust `trace_rules`)
//! on the frozen 42-example / 63-gold-span / 12-hard-negative synthetic privacy benchmark.

use serde::Deserialize;
use std::fs;
use std::path::PathBuf;
use trace_collector::detector::{Eg2CpuDetector, PiiDetector, resolve_model_dir};

#[derive(Debug, Deserialize)]
struct BenchExample {
    id: String,
    group: String,
    text: String,
    #[serde(default)]
    gold: Vec<GoldSpan>,
}

#[derive(Debug, Deserialize)]
struct GoldSpan {
    start: usize,
    end: usize,
    label: String,
}

fn char_to_byte(text: &str, char_idx: usize) -> usize {
    text.char_indices()
        .nth(char_idx)
        .map_or(text.len(), |(b, _)| b)
}

fn main() {
    let bench_path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("TC_BENCH_FIXTURE").map(PathBuf::from))
        .expect("pass synthetic privacy benchmark JSON path as arg 1 or TC_BENCH_FIXTURE");
    let raw = fs::read_to_string(&bench_path).expect("read privacy benchmark JSON");
    let examples: Vec<BenchExample> = serde_json::from_str(&raw).expect("parse bench json");

    let model_dir = resolve_model_dir(None).expect("resolve model dir");
    let detector = Eg2CpuDetector::load(&model_dir).expect("load Eg2CpuDetector");

    let texts: Vec<&str> = examples.iter().map(|e| e.text.as_str()).collect();
    let preds = detector.detect_batch(&texts).expect("detect_batch");

    let mut total_gold = 0usize;
    let mut overlap_hits = 0usize;
    let mut full_hits = 0usize;
    let mut secret_gold = 0usize;
    let mut secret_full = 0usize;
    let mut pii_gold = 0usize;
    let mut pii_overlap = 0usize;
    let mut pii_full = 0usize;
    let mut total_preds = 0usize;
    let mut pred_tp = 0usize;
    let mut hard_neg_total = 0usize;
    let mut hard_neg_fp_examples = 0usize;
    let mut hard_neg_fp_spans = 0usize;
    let mut misses: Vec<String> = Vec::new();
    let mut partial_spans: Vec<String> = Vec::new();

    for (ex, pred_spans) in examples.iter().zip(preds.iter()) {
        total_preds += pred_spans.len();
        if ex.group == "hard_negative" || ex.gold.is_empty() {
            hard_neg_total += 1;
            if !pred_spans.is_empty() {
                hard_neg_fp_examples += 1;
                hard_neg_fp_spans += pred_spans.len();
            }
        }

        let gold_bytes: Vec<(usize, usize, &str)> = ex
            .gold
            .iter()
            .map(|g| {
                (
                    char_to_byte(&ex.text, g.start),
                    char_to_byte(&ex.text, g.end),
                    g.label.as_str(),
                )
            })
            .collect();

        for p in pred_spans {
            if gold_bytes
                .iter()
                .any(|&(gs, ge, _)| p.start < ge && gs < p.end)
            {
                pred_tp += 1;
            }
        }

        for &(gs, ge, glabel) in &gold_bytes {
            total_gold += 1;
            let is_sec = glabel.starts_with("SECRET");
            if is_sec {
                secret_gold += 1;
            } else {
                pii_gold += 1;
            }
            let has_overlap = pred_spans.iter().any(|p| p.start < ge && gs < p.end);
            let has_full = pred_spans.iter().any(|p| p.start <= gs && p.end >= ge);
            if has_overlap {
                overlap_hits += 1;
                if !is_sec {
                    pii_overlap += 1;
                }
            } else {
                misses.push(format!(
                    "{}: missed {} {:?}",
                    ex.id,
                    glabel,
                    &ex.text[gs..ge]
                ));
            }
            if has_full {
                full_hits += 1;
                if is_sec {
                    secret_full += 1;
                } else {
                    pii_full += 1;
                }
            } else if has_overlap {
                let cov: Vec<String> = pred_spans
                    .iter()
                    .filter(|p| p.start < ge && gs < p.end)
                    .map(|p| format!("{:?}:{:?}", p.label, &ex.text[p.start..p.end]))
                    .collect();
                partial_spans.push(format!(
                    "{}: partial {} gold={:?} pred=[{}]",
                    ex.id,
                    glabel,
                    &ex.text[gs..ge],
                    cov.join(", ")
                ));
            }
        }
    }

    let recall_overlap = (overlap_hits as f64) / (total_gold.max(1) as f64);
    let recall_full = (full_hits as f64) / (total_gold.max(1) as f64);
    let precision = (pred_tp as f64) / (total_preds.max(1) as f64);
    let f1 = if precision + recall_overlap > 0.0 {
        2.0 * precision * recall_overlap / (precision + recall_overlap)
    } else {
        0.0
    };

    println!(
        "{}",
        serde_json::json!({
            "detector": detector.name(),
            "examples": examples.len(),
            "total_gold": total_gold,
            "overlap_hits": overlap_hits,
            "full_hits": full_hits,
            "recall_overlap_pct": (recall_overlap * 1000.0).round() / 10.0,
            "recall_full_pct": (recall_full * 1000.0).round() / 10.0,
            "precision_pct": (precision * 1000.0).round() / 10.0,
            "f1_overlap_pct": (f1 * 1000.0).round() / 10.0,
            "secret_full": format!("{secret_full}/{secret_gold}"),
            "pii_overlap": format!("{pii_overlap}/{pii_gold}"),
            "pii_full": format!("{pii_full}/{pii_gold}"),
            "hard_neg_fp_examples": format!("{hard_neg_fp_examples}/{hard_neg_total}"),
            "hard_neg_fp_spans": hard_neg_fp_spans,
            "misses": misses,
            "partial_spans": partial_spans,
        })
    );
}
