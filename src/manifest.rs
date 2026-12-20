//! Closed-schema `tc-client-pipeline-manifest/1` private sidecar receipt.
//!
//! Matches `client-pipeline-manifest.json` (`$id`:
//! `urn:trace-collective:client-pipeline-manifest:1:pipeline:2`) strictly:
//! - Exact allowlisted fields (`additionalProperties: false`)
//! - Bound to `prepared_artifact_sha256` (64-char lowercase hex)
//! - Serialized size strictly `<= 16384` bytes
//! - Written ONLY as a private sibling sidecar (`0600` on Unix), NEVER inside
//!   `envelope-v1` (`.tc.tar.zst`) and NEVER sent to Hugging Face.

use crate::error::CollectorError;
use crate::fs_util::write_atomic_private_bytes;
use serde::Serialize;
use std::path::Path;

/// Maximum serialized manifest size enforced by `validate_receipt`.
pub const MAX_MANIFEST_BYTES: usize = 16_384;

/// Closed-schema `tc-client-pipeline-manifest/1` receipt.
#[derive(Debug, Clone, Serialize)]
pub struct ClientPipelineManifest {
    pub format: &'static str,
    pub pipeline_version: &'static str,
    pub profile: ProfileDescriptor,
    pub prepared_artifact_sha256: String,
    pub trust: &'static str,
    pub stages: Vec<StageReceipt>,
}

/// Profile descriptor matching `client-pipeline-manifest.json`.
#[derive(Debug, Clone, Serialize)]
pub struct ProfileDescriptor {
    pub id: &'static str,
    pub version: &'static str,
    pub semantic_stage: Option<&'static str>,
}

/// Exact component identity from the published component registry.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentDescriptor {
    pub id: &'static str,
    pub version: String,
    pub model_id: Option<&'static str>,
    pub model_revision: Option<String>,
}

/// Single pipeline stage execution receipt.
#[derive(Debug, Clone, Serialize)]
pub struct StageReceipt {
    pub component: ComponentDescriptor,
    pub required: bool,
    pub requested: bool,
    pub status: &'static str,
    pub reason: &'static str,
    pub coverage: &'static str,
}

/// Build a schema-valid `tc-client-pipeline-manifest/1` receipt bound to
/// `prepared_artifact_sha256` (the SHA-256 of the final `.tc.tar.zst` archive).
///
/// # Errors
/// Returns [`CollectorError::InvalidInput`] if `prepared_artifact_sha256` is not
/// a 64-character lowercase hex digest.
pub fn build_client_pipeline_manifest(
    prepared_artifact_sha256: &str,
    egemma_ran: bool,
    verified_model_revision: Option<&str>,
    gitleaks_version: &str,
    trufflehog_ran: bool,
) -> Result<ClientPipelineManifest, CollectorError> {
    if prepared_artifact_sha256.len() != 64
        || !prepared_artifact_sha256
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(CollectorError::InvalidInput {
            message: "prepared_artifact_sha256 must be 64 lowercase hex characters".to_owned(),
            hint: "pass the SHA-256 digest of the prepared archive".to_owned(),
        });
    }

    let profile_id = if trufflehog_ran {
        "baseline_cpu"
    } else {
        "baseline_core"
    };
    let semantic_stage = if egemma_ran { Some("eg2cpu") } else { None };
    let trufflehog_stage = if trufflehog_ran {
        StageReceipt {
            component: ComponentDescriptor {
                id: "trufflehog",
                version: "3.99.9".to_owned(),
                model_id: None,
                model_revision: None,
            },
            required: true,
            requested: true,
            status: "ran",
            reason: "selected",
            coverage: "complete",
        }
    } else {
        StageReceipt {
            component: ComponentDescriptor {
                id: "trufflehog",
                version: "3.99.9".to_owned(),
                model_id: None,
                model_revision: None,
            },
            required: false,
            requested: false,
            status: "not_requested",
            reason: "profile_choice",
            coverage: "not_run",
        }
    };
    let eg2cpu_stage = if egemma_ran {
        StageReceipt {
            component: ComponentDescriptor {
                id: "eg2cpu",
                version: "eg2cpu-int8-g64/1".to_owned(),
                model_id: Some("nekomimi-llc/egemma-pii-secrets"),
                model_revision: verified_model_revision.map(str::to_owned),
            },
            required: true,
            requested: true,
            status: "ran",
            reason: "selected",
            coverage: "complete",
        }
    } else {
        StageReceipt {
            component: ComponentDescriptor {
                id: "eg2cpu",
                version: "eg2cpu-int8-g64/1".to_owned(),
                model_id: Some("nekomimi-llc/egemma-pii-secrets"),
                model_revision: None,
            },
            required: false,
            requested: false,
            status: "not_requested",
            reason: "profile_choice",
            coverage: "not_run",
        }
    };

    Ok(ClientPipelineManifest {
        format: "tc-client-pipeline-manifest/1",
        pipeline_version: "tc-multi-approach/2",
        profile: ProfileDescriptor {
            id: profile_id,
            version: "1",
            semantic_stage,
        },
        prepared_artifact_sha256: prepared_artifact_sha256.to_owned(),
        trust: "untrusted_client_claim",
        stages: vec![
            StageReceipt {
                component: ComponentDescriptor {
                    id: "gitleaks",
                    version: gitleaks_version.to_owned(),
                    model_id: None,
                    model_revision: None,
                },
                required: true,
                requested: true,
                status: "ran",
                reason: "selected",
                coverage: "complete",
            },
            trufflehog_stage,
            StageReceipt {
                component: ComponentDescriptor {
                    id: "exclusions",
                    version: "tc-policy/1".to_owned(),
                    model_id: None,
                    model_revision: None,
                },
                required: true,
                requested: true,
                status: "ran",
                reason: "selected",
                coverage: "complete",
            },
            StageReceipt {
                component: ComponentDescriptor {
                    id: "structural_mapping",
                    version: "tc-json-fields/1".to_owned(),
                    model_id: None,
                    model_revision: None,
                },
                required: true,
                requested: true,
                status: "ran",
                reason: "selected",
                coverage: "complete",
            },
            StageReceipt {
                component: ComponentDescriptor {
                    id: "rules",
                    version: "tc-rules/1".to_owned(),
                    model_id: None,
                    model_revision: None,
                },
                required: true,
                requested: true,
                status: "ran",
                reason: "selected",
                coverage: "complete",
            },
            StageReceipt {
                component: ComponentDescriptor {
                    id: "newmean",
                    version: "sdk1.4.1".to_owned(),
                    model_id: Some("newmean-ai/pii-medium"),
                    model_revision: Some("1.1.0/q4e".to_owned()),
                },
                required: false,
                requested: false,
                status: "not_requested",
                reason: "profile_choice",
                coverage: "not_run",
            },
            StageReceipt {
                component: ComponentDescriptor {
                    id: "presidio",
                    version: "tc-presidio-adapter/1".to_owned(),
                    model_id: None,
                    model_revision: None,
                },
                required: false,
                requested: false,
                status: "not_requested",
                reason: "profile_choice",
                coverage: "not_run",
            },
            eg2cpu_stage,
        ],
    })
}

/// Write the private sidecar manifest atomically with mode `0600` on Unix.
///
/// # Errors
/// Returns [`CollectorError::InvalidInput`] if the serialized receipt exceeds
/// [`MAX_MANIFEST_BYTES`], or [`CollectorError::Io`] on write failure.
pub fn write_private_sidecar(
    manifest: &ClientPipelineManifest,
    dest_path: &Path,
) -> Result<(), CollectorError> {
    let bytes = serde_json::to_vec(manifest)?;
    if bytes.len() > MAX_MANIFEST_BYTES {
        return Err(CollectorError::InvalidInput {
            message: format!(
                "client-pipeline-manifest exceeds {MAX_MANIFEST_BYTES} bytes ({} bytes)",
                bytes.len()
            ),
            hint: "client pipeline receipts must remain minimal and closed-schema".to_owned(),
        });
    }
    write_atomic_private_bytes(dest_path, &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_matches_closed_schema_invariants() {
        let sha = "a".repeat(64);
        let model_rev = format!("sha256:{}", "b".repeat(64));
        let m = build_client_pipeline_manifest(&sha, true, Some(&model_rev), "8.30.1", false)
            .expect("build manifest");
        let raw = serde_json::to_vec(&m).expect("serialize");
        assert!(raw.len() <= MAX_MANIFEST_BYTES);
        let v: serde_json::Value = serde_json::from_slice(&raw).expect("parse");
        let obj = v.as_object().expect("root object");
        assert_eq!(obj.len(), 6, "exact 6 top-level allowlisted keys");
        assert_eq!(v["format"], "tc-client-pipeline-manifest/1");
        assert_eq!(v["pipeline_version"], "tc-multi-approach/2");
        assert_eq!(v["trust"], "untrusted_client_claim");
        assert_eq!(v["profile"]["id"], "baseline_core");
        assert_eq!(v["profile"]["semantic_stage"], "eg2cpu");
        assert_eq!(v["stages"].as_array().expect("stages").len(), 8);
        let eg2 = v["stages"]
            .as_array()
            .expect("stages")
            .iter()
            .find(|s| s["component"]["id"] == "eg2cpu")
            .expect("eg2cpu stage");
        assert_eq!(eg2["component"]["model_revision"], model_rev);
    }
}
