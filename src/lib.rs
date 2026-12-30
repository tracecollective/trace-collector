//! `trace-collector`: Offline-first single-binary CLI for Trace Collective.
//!
//! Combines folder-scoped provenance (`ignore` crate), syntax-preserving structural
//! JSONL redaction, native `eg2cpu` INT8-G64 neural PII/secret detection, mandatory
//! fail-closed Gitleaks scanning, BagIt-inspired `envelope-v1` (`zstd -3 --long=27`)
//! packaging, ATIF v2.0 `.atif.jsonl` export, and independent TC / Hugging Face delivery.

pub mod atif;
pub mod cli;
pub mod detector;
pub mod discover;
pub mod doctor;
pub mod envelope;
pub mod error;
pub mod explain;
pub mod fs_util;
pub mod gitleaks;
pub mod harnesses;
pub mod http_transport;
pub mod manifest;
pub mod outcome;
pub mod privacy;
pub mod provenance;
pub mod redactor;
pub mod review_tui;
pub mod search;
pub mod submit;
pub mod trace_rules;
pub mod triage;
pub mod trufflehog;
pub mod upload_hf;
pub mod upload_tc;
pub mod workspace;
