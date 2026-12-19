//! Structured domain errors and documented exit codes for `trace-collector`.
//!
//! Exit code contract:
//! - `0`: Success
//! - `1`: User input / CLI argument / malformed source error
//! - `2`: Safety / privacy / scanner gate block (fail-closed)
//! - `3`: Environment / dependency error (missing model weights, missing scanner)
//! - `4`: I/O or archive packaging failure
//! - `5`: Network / remote delivery failure
//! - `6`: Multi-target partial success (at least one target succeeded, another failed)

use std::path::PathBuf;
use thiserror::Error;

/// Documented CLI exit codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitCode {
    Success,
    InvalidInput,
    SafetyBlock,
    /// Multi-target `submit` where at least one target succeeded and another failed.
    PartialSuccess,
    Environment,
    IoFailure,
    NetworkFailure,
}

impl ExitCode {
    /// Return the numeric process exit code.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Success => 0,
            Self::InvalidInput => 1,
            Self::SafetyBlock => 2,
            Self::Environment => 3,
            Self::IoFailure => 4,
            Self::NetworkFailure => 5,
            Self::PartialSuccess => 6,
        }
    }

    /// Convert to a `std::process::ExitCode`.
    #[must_use]
    pub fn into_process_code(self) -> std::process::ExitCode {
        std::process::ExitCode::from(self.as_u8())
    }
}

/// Top-level error type for the Trace Collector pipeline.
#[derive(Debug, Error)]
pub enum CollectorError {
    /// User provided invalid arguments, paths, or malformed input JSONL.
    #[error("invalid input: {message}\n  hint: {hint}")]
    InvalidInput { message: String, hint: String },

    /// A mandatory privacy or provenance safety gate blocked preparation or delivery.
    #[error("safety block ({code}): {message}\n  hint: {hint}")]
    SafetyBlock {
        code: &'static str,
        message: String,
        hint: String,
    },

    /// Required runtime dependency (Gitleaks/TruffleHog binary or `egemma-pii-secrets` weights) is missing.
    #[error("environment error: {message}\n  hint: {hint}")]
    Environment { message: String, hint: String },

    /// Filesystem or archive packaging error.
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Network or remote HTTP delivery error.
    #[error("network error ({code}): {message}\n  hint: {hint}")]
    Network {
        code: &'static str,
        message: String,
        hint: String,
    },

    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Neural inference or tokenizer error.
    #[error("detector error: {0}")]
    Detector(String),
}

impl CollectorError {
    /// Return the documented exit code for this error category.
    #[must_use]
    pub fn exit_code(&self) -> ExitCode {
        match self {
            Self::InvalidInput { .. } | Self::Json(_) => ExitCode::InvalidInput,
            Self::SafetyBlock { .. } => ExitCode::SafetyBlock,
            Self::Environment { .. } | Self::Detector(_) => ExitCode::Environment,
            Self::Io { .. } => ExitCode::IoFailure,
            Self::Network { .. } => ExitCode::NetworkFailure,
        }
    }

    /// Helper to attach path context to an `std::io::Error`.
    #[must_use]
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }
}
