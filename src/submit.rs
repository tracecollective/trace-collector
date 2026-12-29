//! Multi-target delivery orchestration (`submit --target tc|hf|both [--dry-run]`).
//!
//! Enforces `TC-SPEC-002 §3.1`:
//! - One shared frozen `envelope-v1` artifact feeds `tc`, `hf`, or `both` independently.
//! - Target-scoped consent is verified for every selected target before any network call.
//! - `--dry-run` validates the envelope, runs mandatory Gitleaks (+ profile TruffleHog),
//!   runs HF 64 KiB / 8-line sniff preflight when HF is selected, and prints the exact
//!   outgoing plan without reading credentials or touching the network.
//! - Partial success across `--target both` exits with explicit exit code `2`
//!   ([`ExitCode::PartialSuccess`]) and persists per-target state in `<workspace>/deliveries.json`
//!   (`mode 0600`) so retrying the failed target never re-uploads the succeeded target.

use crate::envelope::inspect_envelope_archive;
use crate::error::{CollectorError, ExitCode};
use crate::http_transport::{HttpTransport, write_atomic_private_json};
use crate::trufflehog::{CredentialProfile, TrufflehogScanStatus};
use crate::upload_hf::{
    HfDeliveryReceipt, HfUploadConfig, HfUploadPlan, plan_hf_upload, upload_to_hf,
};
use crate::upload_tc::{
    TcSubmissionReceipt, TcUploadConfig, TcUploadPlan, plan_tc_upload, upload_to_tc,
};
use crate::workspace::Workspace;
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Selectable delivery target(s) for `submit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TargetSelection {
    Tc,
    Hf,
    Both,
}

impl TargetSelection {
    /// Resolve one or more CLI `--target` flags into `(run_tc, run_hf)`.
    #[must_use]
    pub fn resolve(targets: &[Self]) -> (bool, bool) {
        let mut tc = false;
        let mut hf = false;
        for t in targets {
            match t {
                Self::Tc => tc = true,
                Self::Hf => hf = true,
                Self::Both => {
                    tc = true;
                    hf = true;
                }
            }
        }
        (tc, hf)
    }
}

/// Per-target delivery state recorded in `<workspace>/deliveries.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryState {
    Uploaded,
    Failed,
}

/// Persisted target-scoped delivery ledger (`<workspace>/deliveries.json`, mode `0600`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DeliveriesLedger {
    pub version: u32,
    pub entries: BTreeMap<String, DeliveryLedgerEntry>,
}

/// Single entry inside [`DeliveriesLedger`], keyed by `(envelope_canonical_sha256, target_key)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeliveryLedgerEntry {
    pub envelope_canonical_sha256: String,
    pub target_key: String,
    pub state: DeliveryState,
    pub detail: String,
}

impl DeliveriesLedger {
    fn key(envelope_sha: &str, target_key: &str) -> String {
        format!("{envelope_sha}::{target_key}")
    }

    /// Load an existing ledger or return an empty v1 ledger if missing.
    #[must_use]
    pub fn load(path: &Path) -> Self {
        fs::read(path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(Self {
                version: 1,
                entries: BTreeMap::new(),
            })
    }

    /// Check whether `(envelope_sha, target_key)` has already been uploaded or published.
    #[must_use]
    pub fn is_already_delivered(&self, envelope_sha: &str, target_key: &str) -> bool {
        self.entries
            .get(&Self::key(envelope_sha, target_key))
            .is_some_and(|e| matches!(e.state, DeliveryState::Uploaded))
    }

    /// Record or update a delivery outcome and persist atomically with mode `0600`.
    ///
    /// # Errors
    /// Returns [`CollectorError::Io`] or [`CollectorError::Json`] on persistence failure.
    pub fn record_and_save(
        &mut self,
        path: &Path,
        envelope_sha: &str,
        target_key: &str,
        state: DeliveryState,
        detail: String,
    ) -> Result<(), CollectorError> {
        self.version = 1;
        self.entries.insert(
            Self::key(envelope_sha, target_key),
            DeliveryLedgerEntry {
                envelope_canonical_sha256: envelope_sha.to_owned(),
                target_key: target_key.to_owned(),
                state,
                detail,
            },
        );
        write_atomic_private_json(path, self)
    }
}

/// Dry-run outgoing summary printed by `submit --dry-run [--json]`.
#[derive(Debug, Clone, Serialize)]
pub struct SubmitDryRunReport {
    pub dry_run: bool,
    pub envelope_id: String,
    pub envelope_canonical_sha256: String,
    pub compressed_sha256: String,
    pub compressed_bytes: u64,
    pub uncompressed_bytes: u64,
    pub primary_harness: String,
    pub gitleaks_findings: usize,
    pub trufflehog_status: TrufflehogScanStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tc_plan: Option<TcUploadPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_plan: Option<HfUploadPlan>,
}

/// Outcome of one selected target during live `submit`.
#[derive(Debug, Clone, Serialize)]
pub struct TargetOutcome {
    pub target: &'static str,
    pub target_key: String,
    pub state: DeliveryState,
    pub skipped_already_uploaded: bool,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tc_receipt: Option<TcSubmissionReceipt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_receipt: Option<HfDeliveryReceipt>,
}

/// Live delivery report returned by `submit`.
#[derive(Debug, Clone, Serialize)]
pub struct SubmitLiveReport {
    pub dry_run: bool,
    pub envelope_id: String,
    pub envelope_canonical_sha256: String,
    pub partial_success: bool,
    pub exit_code: u8,
    pub outcomes: Vec<TargetOutcome>,
}

/// Unified result of [`execute_submit`].
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum SubmitReport {
    DryRun(Box<SubmitDryRunReport>),
    Live(SubmitLiveReport),
}

/// Execution mode for `submit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitMode {
    DryRun,
    Live,
}

/// Full request specification for [`execute_submit`].
#[derive(Debug, Clone)]
pub struct SubmitRequest {
    pub archive_path: PathBuf,
    pub workspace_dir: PathBuf,
    pub mode: SubmitMode,
    pub credential_profile: CredentialProfile,
    pub tc: Option<TcSubmitTarget>,
    pub hf: Option<HfSubmitTarget>,
}

/// Trace Collective target parameters inside [`SubmitRequest`].
#[derive(Debug, Clone)]
pub struct TcSubmitTarget {
    pub config: TcUploadConfig,
    pub allow_tc_upload: bool,
    pub bearer_token: Option<String>,
    pub client_pipeline_manifest: Option<serde_json::Value>,
}

/// Hugging Face target parameters inside [`SubmitRequest`].
#[derive(Debug, Clone)]
pub struct HfSubmitTarget {
    pub config: HfUploadConfig,
    pub hf_token: Option<String>,
}

/// Execute `submit` (either `--dry-run` or live delivery across `tc`, `hf`, or `both`).
///
/// # Errors
/// - [`CollectorError::InvalidInput`] if no target is selected or the archive is invalid.
/// - [`CollectorError::SafetyBlock`] if mandatory Gitleaks, TruffleHog, HF sniff preflight,
///   or required target consent fails.
/// - [`CollectorError::Environment`] if a required scanner binary is missing.
pub async fn execute_submit(
    request: &SubmitRequest,
    tc_transport: Option<Arc<dyn HttpTransport>>,
    hf_transport: Option<Arc<dyn HttpTransport>>,
) -> Result<(ExitCode, SubmitReport), CollectorError> {
    if request.tc.is_none() && request.hf.is_none() {
        return Err(CollectorError::InvalidInput {
            message: "no delivery target selected".to_owned(),
            hint: "pass `--target tc`, `--target hf`, or `--target both`".to_owned(),
        });
    }

    // Step 1: Verify frozen envelope-v1 archive + mandatory Gitleaks (+ profile TruffleHog).
    let envelope =
        inspect_envelope_archive(&request.archive_path, request.credential_profile, &[])?;

    // Step 1b: Enforce workspace review holds, permanent rejections, and mandatory Gitleaks
    // holds bound to this exact archive SHA-256 revision (both live `submit` AND `--dry-run`).
    let primary_sha = envelope
        .members
        .iter()
        .find(|m| m.role == "primary_session")
        .map(|m| m.sha256.as_str());
    Workspace::new(&request.workspace_dir).check_delivery_allowed(
        &envelope.compressed_sha256,
        primary_sha,
        envelope.has_ignored_file_omission,
    )?;

    // Step 2: Dry-run path — zero credential reads, zero network calls.
    if request.mode == SubmitMode::DryRun {
        let tc_plan = match &request.tc {
            Some(tc) => Some(plan_tc_upload(&envelope, &tc.config)?),
            None => None,
        };
        let hf_plan = match &request.hf {
            Some(hf) => {
                let (plan, _) = plan_hf_upload(&envelope, &hf.config)?;
                Some(plan)
            }
            None => None,
        };
        return Ok((
            ExitCode::Success,
            SubmitReport::DryRun(Box::new(SubmitDryRunReport {
                dry_run: true,
                envelope_id: envelope.envelope_id,
                envelope_canonical_sha256: envelope.envelope_canonical_sha256,
                compressed_sha256: envelope.compressed_sha256,
                compressed_bytes: envelope.compressed_bytes,
                uncompressed_bytes: envelope.uncompressed_bytes,
                primary_harness: envelope.primary_harness,
                gitleaks_findings: envelope.gitleaks.finding_count,
                trufflehog_status: envelope.trufflehog.status,
                tc_plan,
                hf_plan,
            })),
        ));
    }

    // Step 3: Live mode — verify ALL target-scoped consents BEFORE any network call!
    if let Some(tc) = &request.tc
        && !tc.allow_tc_upload
    {
        return Err(CollectorError::SafetyBlock {
            code: "tc_consent_required",
            message: "Trace Collective upload requires explicit `--allow-tc-upload` consent"
                .to_owned(),
            hint: "pass `--allow-tc-upload` to upload, or use `--dry-run` to preview safely"
                .to_owned(),
        });
    }
    if let Some(hf) = &request.hf
        && !hf.config.allow_hf_upload
    {
        return Err(CollectorError::SafetyBlock {
            code: "hf_consent_required",
            message: "Hugging Face upload requires explicit `--allow-hf-upload` consent".to_owned(),
            hint: "pass `--allow-hf-upload` to upload, or use `--dry-run` to preview safely"
                .to_owned(),
        });
    }

    let ledger_path = request.workspace_dir.join("deliveries.json");
    let mut ledger = DeliveriesLedger::load(&ledger_path);
    let mut outcomes = Vec::new();
    let mut succeeded = 0usize;
    let mut failed = 0usize;

    // Execute TC target independently (if selected).
    if let Some(tc) = &request.tc {
        let target_key = format!("tc:{}", tc.config.server_origin.trim_end_matches('/'));
        if ledger.is_already_delivered(&envelope.envelope_canonical_sha256, &target_key) {
            succeeded += 1;
            outcomes.push(TargetOutcome {
                target: "tc",
                target_key,
                state: DeliveryState::Uploaded,
                skipped_already_uploaded: true,
                detail: "already uploaded in deliveries.json; skipped duplicate transfer"
                    .to_owned(),
                tc_receipt: None,
                hf_receipt: None,
            });
        } else {
            let token = tc
                .bearer_token
                .as_deref()
                .ok_or_else(|| CollectorError::InvalidInput {
                    message: "missing Trace Collective bearer token for live upload".to_owned(),
                    hint: "pass `--tc-token-file <mode-0600-path>` or use `--dry-run`".to_owned(),
                })?;
            let transport = tc_transport.ok_or_else(|| CollectorError::Network {
                code: "tc_transport_missing",
                message: "internal error: no HTTP transport configured for TC".to_owned(),
                hint: "retry `submit`".to_owned(),
            })?;
            match upload_to_tc(
                &envelope,
                token,
                tc.client_pipeline_manifest.as_ref(),
                &tc.config,
                transport,
            )
            .await
            {
                Ok(receipt) => {
                    succeeded += 1;
                    let detail =
                        format!("submission {} ({})", receipt.submission_id, receipt.status);
                    ledger.record_and_save(
                        &ledger_path,
                        &envelope.envelope_canonical_sha256,
                        &target_key,
                        DeliveryState::Uploaded,
                        detail.clone(),
                    )?;
                    outcomes.push(TargetOutcome {
                        target: "tc",
                        target_key,
                        state: DeliveryState::Uploaded,
                        skipped_already_uploaded: false,
                        detail,
                        tc_receipt: Some(receipt),
                        hf_receipt: None,
                    });
                }
                Err(err) => {
                    failed += 1;
                    let detail = err.to_string();
                    ledger.record_and_save(
                        &ledger_path,
                        &envelope.envelope_canonical_sha256,
                        &target_key,
                        DeliveryState::Failed,
                        detail.clone(),
                    )?;
                    outcomes.push(TargetOutcome {
                        target: "tc",
                        target_key,
                        state: DeliveryState::Failed,
                        skipped_already_uploaded: false,
                        detail,
                        tc_receipt: None,
                        hf_receipt: None,
                    });
                }
            }
        }
    }

    // Execute HF target independently (if selected) — strictly zero TC receipts or manifests passed.
    if let Some(hf) = &request.hf {
        let target_key = hf.config.target.target_key();
        if ledger.is_already_delivered(&envelope.envelope_canonical_sha256, &target_key) {
            succeeded += 1;
            outcomes.push(TargetOutcome {
                target: "hf",
                target_key,
                state: DeliveryState::Uploaded,
                skipped_already_uploaded: true,
                detail: "already uploaded in deliveries.json; skipped duplicate transfer"
                    .to_owned(),
                tc_receipt: None,
                hf_receipt: None,
            });
        } else {
            let token = hf
                .hf_token
                .as_deref()
                .ok_or_else(|| CollectorError::InvalidInput {
                    message: "missing Hugging Face token for live upload".to_owned(),
                    hint: "pass `--hf-token-file <mode-0600-path>` (or explicit `--hf-use-env-token`), or use `--dry-run`".to_owned(),
                })?;
            let transport = hf_transport.ok_or_else(|| CollectorError::Network {
                code: "hf_transport_missing",
                message: "internal error: no HTTP transport configured for HF".to_owned(),
                hint: "retry `submit`".to_owned(),
            })?;
            match upload_to_hf(&envelope, &hf.config, token, transport).await {
                Ok(receipt) => {
                    succeeded += 1;
                    let detail = format!(
                        "uploaded {} file(s) to {}",
                        receipt.uploaded_files.len(),
                        receipt.repo_id
                    );
                    ledger.record_and_save(
                        &ledger_path,
                        &envelope.envelope_canonical_sha256,
                        &target_key,
                        DeliveryState::Uploaded,
                        detail.clone(),
                    )?;
                    outcomes.push(TargetOutcome {
                        target: "hf",
                        target_key,
                        state: DeliveryState::Uploaded,
                        skipped_already_uploaded: false,
                        detail,
                        tc_receipt: None,
                        hf_receipt: Some(receipt),
                    });
                }
                Err(err) => {
                    failed += 1;
                    let detail = err.to_string();
                    ledger.record_and_save(
                        &ledger_path,
                        &envelope.envelope_canonical_sha256,
                        &target_key,
                        DeliveryState::Failed,
                        detail.clone(),
                    )?;
                    outcomes.push(TargetOutcome {
                        target: "hf",
                        target_key,
                        state: DeliveryState::Failed,
                        skipped_already_uploaded: false,
                        detail,
                        tc_receipt: None,
                        hf_receipt: None,
                    });
                }
            }
        }
    }

    let partial_success = succeeded > 0 && failed > 0;
    let exit_code = if failed == 0 {
        ExitCode::Success
    } else if partial_success {
        ExitCode::PartialSuccess
    } else {
        ExitCode::NetworkFailure
    };

    Ok((
        exit_code,
        SubmitReport::Live(SubmitLiveReport {
            dry_run: false,
            envelope_id: envelope.envelope_id,
            envelope_canonical_sha256: envelope.envelope_canonical_sha256,
            partial_success,
            exit_code: exit_code.as_u8(),
            outcomes,
        }),
    ))
}

/// Format a deterministic human-readable summary for `submit`.
#[must_use]
pub fn format_submit_human(report: &SubmitReport) -> String {
    match report {
        SubmitReport::DryRun(d) => {
            let mut out = format!(
                "DRY RUN — envelope-v1 verified (no credentials read, no network calls)\n\
                 ------------------------------------------------------------\n\
                 Envelope ID:   {}\n\
                 Canonical SHA: {}\n\
                 Compressed:    {} bytes (sha256 {})\n\
                 Uncompressed:  {} bytes\n\
                 Gitleaks:      PASS ({} findings)\n\
                 TruffleHog:    {:?}\n",
                d.envelope_id,
                d.envelope_canonical_sha256,
                d.compressed_bytes,
                d.compressed_sha256,
                d.uncompressed_bytes,
                d.gitleaks_findings,
                d.trufflehog_status,
            );
            if let Some(tc) = &d.tc_plan {
                out.push_str(&format!(
                    "\n[Target: tc]\n  Tier:            {}\n  Endpoint:        {}\n  Idempotency-Key: {}\n  Total Parts:     {}\n",
                    tc.tier.as_str(),
                    tc.endpoint,
                    tc.idempotency_key,
                    tc.total_parts,
                ));
            }
            if let Some(hf) = &d.hf_plan {
                out.push_str(&format!(
                    "\n[Target: hf]\n  Surface:         {}\n  Repo/Bucket:     {}\n  Visibility:      {:?}\n  Files:           {}\n",
                    hf.surface.as_str(),
                    hf.repo_id,
                    hf.requested_visibility,
                    hf.files.len(),
                ));
                use std::fmt::Write as _;
                for f in &hf.files {
                    let _ = writeln!(
                        &mut out,
                        "    - {} ({}, {} bytes, sniff {} lines/{} bytes) -> {}",
                        f.remote_path,
                        f.strategy,
                        f.byte_len,
                        f.sniff_lines_checked,
                        f.sniff_bytes_checked,
                        f.viewer_url
                    );
                }
            }
            out
        }
        SubmitReport::Live(live) => {
            use std::fmt::Write as _;
            let header = if live.partial_success {
                "PARTIAL SUCCESS (exit 2) — retry only the failed target"
            } else if live.exit_code == 0 {
                "DELIVERY COMPLETE"
            } else {
                "DELIVERY FAILED"
            };
            let mut out = format!(
                "{header}\n------------------------------------------------------------\nEnvelope ID: {}\n",
                live.envelope_id
            );
            for o in &live.outcomes {
                let _ = writeln!(
                    &mut out,
                    "  [{}] {:?} ({}) — {}",
                    o.target, o.state, o.target_key, o.detail
                );
            }
            out
        }
    }
}
