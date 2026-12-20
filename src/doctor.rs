//! Read-only readiness check (`trace-collector doctor [--json]`).

use crate::detector::{resolve_model_dir, resolve_model_files};
use crate::gitleaks::{GitleaksStatus, probe_gitleaks};
use crate::trufflehog::{TrufflehogStatus, probe_trufflehog};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Complete readiness report returned by `doctor`.
#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub ready: bool,
    pub ready_standard: bool,
    pub binary_version: &'static str,
    pub gitleaks: GitleaksStatus,
    pub trufflehog: TrufflehogStatus,
    pub model: ModelStatus,
    pub cpu: CpuStatus,
}

/// Readiness status of the `egemma-pii-secrets` weights directory.
#[derive(Debug, Clone, Serialize)]
pub struct ModelStatus {
    pub available: bool,
    pub model_dir: Option<PathBuf>,
    pub has_model_safetensors: bool,
    pub has_head_safetensors: bool,
    pub has_config_json: bool,
    pub has_tokenizer_json: bool,
    pub has_eg2tok_cache: bool,
    pub detail: String,
}

/// CPU SIMD tier and `eg2cpu` runtime configuration.
#[derive(Debug, Clone, Serialize)]
pub struct CpuStatus {
    pub arch: &'static str,
    pub simd_isa: String,
    pub weight_mode: String,
    pub logical_cpus: usize,
    pub batch_chunk_size: usize,
}

/// Run the read-only environment readiness check.
#[must_use]
pub fn run_doctor(explicit_model_dir: Option<&Path>) -> DoctorReport {
    let gitleaks = probe_gitleaks();
    let trufflehog = probe_trufflehog();
    let model = probe_model(explicit_model_dir);
    let logical_cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);

    let cpu = CpuStatus {
        arch: std::env::consts::ARCH,
        simd_isa: format!("{:?}", eg2cpu::isa()).to_lowercase(),
        weight_mode: format!("{:?}", eg2cpu::weight_mode()).to_lowercase(),
        logical_cpus,
        batch_chunk_size: 6,
    };

    let ready = gitleaks.available && model.available;
    let ready_standard = ready && trufflehog.available;
    DoctorReport {
        ready,
        ready_standard,
        binary_version: env!("CARGO_PKG_VERSION"),
        gitleaks,
        trufflehog,
        model,
        cpu,
    }
}

fn probe_model(explicit_model_dir: Option<&Path>) -> ModelStatus {
    let Some(dir) = resolve_model_dir(explicit_model_dir) else {
        return ModelStatus {
            available: false,
            model_dir: None,
            has_model_safetensors: false,
            has_head_safetensors: false,
            has_config_json: false,
            has_tokenizer_json: false,
            has_eg2tok_cache: false,
            detail: "model directory not found (set TC_MODEL_DIR or pass --model-dir)".to_owned(),
        };
    };

    let files = resolve_model_files(&dir);
    let has_model = files.model_safetensors.is_some();
    let has_head = files.head_safetensors.is_some();
    let has_config = files.config_json.is_some();
    let has_tok = files.tokenizer_json.is_some();
    let has_eg2tok = files.tokenizer_eg2tok.is_some();
    let available = files.is_complete();

    let detail = if available {
        "ready (nekomimi-llc/egemma-pii-secrets)".to_owned()
    } else {
        "incomplete model directory (need head.safetensors + model.safetensors, config.json, tokenizer.json in root or upstream encoder/ + tokenizer/ subdirs)".to_owned()
    };

    ModelStatus {
        available,
        model_dir: Some(dir),
        has_model_safetensors: has_model,
        has_head_safetensors: has_head,
        has_config_json: has_config,
        has_tokenizer_json: has_tok,
        has_eg2tok_cache: has_eg2tok,
        detail,
    }
}

/// Format a deterministic plain-text table for humans (no ANSI escapes).
#[must_use]
pub fn format_human_table(report: &DoctorReport) -> String {
    let status_word = if report.ready { "READY" } else { "NOT READY" };
    let gl_state = if report.gitleaks.available {
        format!(
            "OK ({}, {})",
            report.gitleaks.version.as_deref().unwrap_or("unknown"),
            report
                .gitleaks
                .binary_path
                .as_ref()
                .map_or_else(|| "PATH".to_owned(), |p| p.display().to_string())
        )
    } else {
        format!("MISSING ({})", report.gitleaks.detail)
    };

    let th_state = if report.trufflehog.available {
        format!(
            "OK ({}, {})",
            report.trufflehog.version.as_deref().unwrap_or("unknown"),
            report
                .trufflehog
                .binary_path
                .as_ref()
                .map_or_else(|| "PATH".to_owned(), |p| p.display().to_string())
        )
    } else {
        format!("OPTIONAL/MISSING ({})", report.trufflehog.detail)
    };

    let model_state = if report.model.available {
        format!(
            "OK ({})",
            report
                .model
                .model_dir
                .as_ref()
                .map_or_else(String::new, |p| p.display().to_string())
        )
    } else {
        format!("MISSING ({})", report.model.detail)
    };

    format!(
        "trace-collector v{ver} — doctor: {status_word}\n\
         ------------------------------------------------------------\n\
         Component          Status\n\
         ------------------------------------------------------------\n\
         Gitleaks           {gl_state}\n\
         TruffleHog         {th_state}\n\
         eGemma PII Model   {model_state}\n\
         CPU SIMD / Quant   {arch} / {isa} / {wm}\n\
         Concurrency        {cpus} logical CPUs (batch chunk = {chunk})\n",
        ver = report.binary_version,
        arch = report.cpu.arch,
        isa = report.cpu.simd_isa,
        wm = report.cpu.weight_mode,
        cpus = report.cpu.logical_cpus,
        chunk = report.cpu.batch_chunk_size,
    )
}
