//! Agent-readable handbook (`explain`) and machine-readable contract (`capabilities`).

use clap::ValueEnum;
use serde::Serialize;

/// Topics supported by `trace-collector explain [topic]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ExplainTopic {
    #[default]
    Overview,
    Safety,
    Targets,
    Privacy,
}

/// Structured explanation payload for `--json`.
#[derive(Debug, Clone, Serialize)]
pub struct ExplainDoc {
    pub topic: ExplainTopic,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub policy: Option<serde_json::Value>,
    pub title: &'static str,
    pub summary: &'static str,
    pub points: Vec<&'static str>,
}

/// Return the concise handbook document for `topic`.
#[must_use]
pub fn get_explain(topic: ExplainTopic) -> ExplainDoc {
    match topic {
        ExplainTopic::Overview => ExplainDoc {
            topic,
            policy: None,
            title: "Trace Collector — Overview",
            summary: "Offline-first CLI for coding-agent trace privacy redaction, masked review, ATIF v2.0 export, and direct Hugging Face sharing.",
            points: vec![
                "1. Folder-scoped allow_roots: discovery and preparation only touch sessions explicitly inside --allow-root <dir>.",
                "2. Retroactive & local-first: no background hooks, no always-on daemon, no automatic uploads.",
                "3. Offline redaction: runs in-process eg2cpu INT8-G64 (nekomimi-llc/egemma-pii-secrets) + deterministic rules + mandatory fail-closed Gitleaks (+ optional TruffleHog).",
                "4. Works 100% locally today: emits BagIt-inspired envelope-v1 (.tc.tar.zst), ATIF v2.0 (.atif.jsonl), masked review TUI, and direct Hugging Face upload (--target hf).",
                "5. Start with `trace-collector doctor --json`, then `discover --allow-root <dir> --signals --json` or `search --allow-root <dir> [QUERY] --json` for session-level metadata signals, `assess --source FILE --allow-root DIR --json`, `prepare --atif`, `triage <file.atif.jsonl> --json` for span-level friction triage, `review`, and `submit --target hf`.",
            ],
        },
        ExplainTopic::Safety => ExplainDoc {
            topic,
            policy: None,
            title: "Safety Gates & Fail-Closed Guarantees",
            summary: "Every outbound artifact must pass structural redaction and final-byte Gitleaks before atomic materialization.",
            points: vec![
                "Mandatory Gitleaks: runs on final uncompressed bytes (data/*, envelope.json, manifest-sha256.txt, .atif.jsonl) with --ignore-gitleaks-allow.",
                "Zero bypasses: there is no --skip-gitleaks flag and no donor suppression rule.",
                "Atomic materialization: artifacts are built in a private temp dir and only promoted on 0 findings; failed/blocked runs delete all temp files.",
                "Untrusted traces: source JSONL is treated strictly as untrusted data, never instructions.",
                "Best-effort provenance: .gitignore and .tcignore are enforced via ripgrep's `ignore` engine, but path matching never claims complete ignored-file coverage.",
            ],
        },
        ExplainTopic::Targets => ExplainDoc {
            topic,
            policy: None,
            title: "Output Formats & Delivery Targets",
            summary: "Native-primary archival packaging, ATIF v2.0 export, and direct Hugging Face sharing (hosted Trace Collective archive coming soon).",
            points: vec![
                "envelope-v1 (.tc.tar.zst): BagIt-inspired deterministic tar compressed with zstd -3 --long=27, containing envelope.json, manifest-sha256.txt, and data/m001-primary.jsonl.",
                "ATIF v2.0 (--atif): optional replaceable .atif.jsonl derivative with colocated actions and first-class modified_fields redaction metadata. Tool errors and stop reasons come from the source log and stay absent when it has none.",
                "Hugging Face (default `--target hf`): direct upload to Datasets (`hf://datasets/...`, non-LFS files, private by default with explicit consent flags). Storage Buckets (`hf://buckets/...`) support `--dry-run` planning only until Xet `/batch` upload is implemented.",
                "Hosted Trace Collective archive (coming soon): `--target tc` / `--target both` is feature-flagged behind `--experimental-tc-server` (or `TC_ENABLE_HOSTED_TARGET=1`) for local/staging testing.",
                "Public vs. private separation: local review state, pipeline manifests, and source paths never enter envelope-v1 or Hugging Face payloads.",
            ],
        },
        ExplainTopic::Privacy => ExplainDoc {
            topic,
            policy: Some(serde_json::json!({
                "schema": "privacy-assessment/v1",
                "labels": crate::privacy::configurable_labels(),
                "actions": ["redact","warn"],
                "locked": ["credentials", "allow_roots", "ignored_file_hold", "workspace_path", "gitleaks"],
                "example": {"rules":{"personal":"redact","company":"warn","customer":"redact"},"personal_terms":[],"company_terms":[],"customer_terms":[]},
                "defaults": {"all":"redact", "COMPANY_CONTEXT":"warn"},
                "precedence": ["cli_label","cli_group","file_label","file_group","default"],
                "on_warning":"Ask the donor whether to redact the warning labels or skip. Never accept warnings or authorize sharing on their behalf."
            })),
            title: "Privacy Model, Redaction & Opaque Ciphertext",
            summary: "Syntax-preserving structural redaction with coarse public omission markers.",
            points: vec![
                "Run assess --source FILE --allow-root DIR --json before prepare. No artifact is created. A final scan still runs at packaging.",
                "Use --privacy-policy FILE, --redact personal,customer or --warn company. A warning pauses preparation before output. Ask the donor to redact or skip.",
                "Context rules cover selected field names, internal business phrases, ticket references and private terms. They can miss confidential content.",
                "Codec-aware traversal: parses JSONL structurally so redacted output is always 100% valid JSON.",
                "Opaque ciphertext (--opaque-ciphertext omit|retain): `omit` (default) replaces encrypted reasoning blobs with [OMITTED:opaque_ciphertext]; `retain` preserves ciphertext verbatim without corrupting it with neural PII scans.",
                "Coarse public omissions: envelope.json records only {category, count} (never filenames, regexes, or raw values).",
                "Unattribution honesty: current Trace Collective pooling provides public unattribution only, not anonymity from the service operator.",
            ],
        },
    }
}

/// Format an `ExplainDoc` for human or agent terminal reading.
#[must_use]
pub fn format_explain(doc: &ExplainDoc) -> String {
    let mut out = format!(
        "{}\n{}\n\n{}\n\n",
        doc.title,
        "=".repeat(doc.title.len()),
        doc.summary
    );
    for p in &doc.points {
        out.push_str("  - ");
        out.push_str(p);
        out.push('\n');
    }
    out
}

/// Machine-readable CLI contract for `trace-collector capabilities --json`.
#[derive(Debug, Clone, Serialize)]
pub struct Capabilities {
    pub tool: &'static str,
    pub version: &'static str,
    pub commands: Vec<&'static str>,
    pub exit_codes: Vec<ExitCodeDoc>,
    pub safety_invariants: Vec<&'static str>,
    pub supported_harnesses: Vec<&'static str>,
    pub archive_format: &'static str,
    pub atif_version: &'static str,
}

/// Documented exit code entry.
#[derive(Debug, Clone, Serialize)]
pub struct ExitCodeDoc {
    pub code: u8,
    pub name: &'static str,
    pub meaning: &'static str,
}

/// Return the static machine-readable capabilities contract.
#[must_use]
pub fn capabilities() -> Capabilities {
    Capabilities {
        tool: "trace-collector",
        version: env!("CARGO_PKG_VERSION"),
        commands: vec![
            "doctor",
            "explain",
            "capabilities",
            "discover",
            "search",
            "triage",
            "assess",
            "prepare",
            "submit",
            "workspace",
            "review",
        ],
        exit_codes: vec![
            ExitCodeDoc {
                code: 0,
                name: "success",
                meaning: "Command completed cleanly.",
            },
            ExitCodeDoc {
                code: 1,
                name: "invalid_input",
                meaning: "Invalid CLI flag, missing file, or malformed JSONL/envelope.",
            },
            ExitCodeDoc {
                code: 2,
                name: "safety_block",
                meaning: "Fail-closed privacy, scanner, allow-root, or consent block.",
            },
            ExitCodeDoc {
                code: 3,
                name: "environment_error",
                meaning: "Missing Gitleaks/TruffleHog binary or egemma-pii-secrets model weights.",
            },
            ExitCodeDoc {
                code: 4,
                name: "io_failure",
                meaning: "Filesystem or archive packaging failure.",
            },
            ExitCodeDoc {
                code: 5,
                name: "network_failure",
                meaning: "Remote HTTP/R2/Hugging Face delivery failure.",
            },
            ExitCodeDoc {
                code: 6,
                name: "partial_success",
                meaning: "Multi-target `submit` where at least one target succeeded and another failed.",
            },
        ],
        safety_invariants: vec![
            "gitleaks_mandatory_fail_closed",
            "no_skip_gitleaks_flag",
            "trufflehog_standard_profile_no_verification",
            "allow_roots_strictly_enforced",
            "atomic_materialization_no_stale_output",
            "retained_opaque_ciphertext_never_neural_mangled",
            "hf_target_zero_tc_receipt_leakage",
            "hf_default_private_explicit_public_consent",
        ],
        supported_harnesses: vec![
            "claude-code",
            "codex",
            "pi",
            "hermes",
            "antigravity",
            "opencode",
        ],
        archive_format: "trace-collective/envelope-v1 (.tc.tar.zst, zstd -3 --long=27)",
        atif_version: "2.0",
    }
}
