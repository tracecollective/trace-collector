//! CLI definition (`clap`) following Agent Ergonomics principles:
//! - Structured `--json` on every command; stdout = data, stderr = diagnostics.
//! - Documented exit codes in `--help` and `capabilities --json`.
//! - No `--skip-gitleaks` flag; mandatory fail-closed secret scanning.

use crate::explain::ExplainTopic;
use crate::redactor::OpaqueCiphertextPolicy;
use crate::search::{HarnessFilter, OriginFilter, SearchSort, StopReasonFilter};
use crate::submit::TargetSelection;
use crate::trufflehog::CredentialProfile;
use crate::upload_hf::{
    DEFAULT_HF_HUB_ORIGIN, DEFAULT_HF_REVISION, HfDerivativeFormat, HfVisibility,
};
use crate::upload_tc::DEFAULT_TC_SERVER_ORIGIN;
use crate::workspace::DEFAULT_WORKSPACE;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

/// Offline-first CLI for Trace Collective's local privacy, review, and
/// donation pipeline (`eg2cpu` INT8-G64 + deterministic rules + mandatory Gitleaks).
#[derive(Debug, Parser)]
#[command(
    name = "trace-collector",
    version,
    about = "Offline-first coding-agent trace redaction, envelope-v1 packager & multi-target uploader",
    long_about = "Offline-first coding-agent trace redaction, envelope-v1 packager & multi-target uploader.\n\n\
                  Exit codes:\n  \
                  0  Success\n  \
                  1  Invalid CLI input or malformed JSONL/envelope\n  \
                  2  Safety/privacy block (Gitleaks/TruffleHog/consent/allow-root)\n  \
                  3  Environment error (missing Gitleaks/TruffleHog binary or model weights)\n  \
                  4  Filesystem or archive packaging error\n  \
                  5  Network or remote delivery failure\n  \
                  6  Multi-target partial success (at least one target succeeded, another failed)"
)]
pub struct Cli {
    /// Disable ANSI styling (also honored via NO_COLOR, CI, TERM=dumb, or non-TTY).
    #[arg(long, global = true)]
    pub no_color: bool,

    #[command(subcommand)]
    pub command: Command,
}

/// Selection and policy must have identical semantics in preflight and preparation.
#[derive(Debug, clap::Args)]
pub struct TraceInput {
    /// Input JSONL trace file (Claude Code, Codex, Pi, Antigravity) or SQLite DB (Hermes, OpenCode).
    #[arg(long)]
    pub source: PathBuf,

    /// Allowed project root directory (repeatable; strictly enforced).
    #[arg(long = "allow-root", required = true)]
    pub allow_roots: Vec<PathBuf>,

    /// Explicit session ID (required for Hermes/OpenCode SQLite sources; optional for JSONL).
    #[arg(long)]
    pub session: Option<String>,

    /// Handling of encrypted reasoning / opaque ciphertext blobs (`omit` or `retain`).
    #[arg(long, value_enum, default_value_t = OpaqueCiphertextPolicy::Omit)]
    pub opaque_ciphertext: OpaqueCiphertextPolicy,

    /// Explicit path to `nekomimi-llc/egemma-pii-secrets` weights directory.
    #[arg(long, env = "TC_MODEL_DIR")]
    pub model_dir: Option<PathBuf>,

    /// Trusted local policy JSON. Never auto-loaded from a repository or trace.
    #[arg(long, env = "TC_PRIVACY_POLICY", hide_env_values = true)]
    pub privacy_policy: Option<PathBuf>,

    /// Auto-redact groups (personal, company, customer) or labels from explain privacy --json.
    #[arg(long, value_delimiter = ',')]
    pub redact: Vec<String>,

    /// Pause for a decision on these groups or labels. Secrets and exclusions stay mandatory.
    #[arg(long, value_delimiter = ',')]
    pub warn: Vec<String>,
}

/// Top-level subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Read-only environment readiness check (Gitleaks, TruffleHog, egemma-pii-secrets weights, CPU SIMD).
    Doctor {
        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,

        /// Explicit path to `nekomimi-llc/egemma-pii-secrets` weights directory.
        #[arg(long, env = "TC_MODEL_DIR")]
        model_dir: Option<PathBuf>,
    },

    /// Concise agent-readable handbook for safety, privacy, targets, and workflow.
    Explain {
        /// Topic to explain (`overview`, `safety`, `targets`, `privacy`).
        #[arg(value_enum, default_value_t = ExplainTopic::Overview)]
        topic: ExplainTopic,

        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Print machine-readable CLI contract (commands, exit codes, safety invariants).
    Capabilities {
        /// Emit machine-readable JSON to stdout (default when piped or requested).
        #[arg(long)]
        json: bool,
    },

    /// Metadata-only discovery of Claude Code, Codex, Pi, Hermes SQLite, Antigravity, and OpenCode SQLite sessions strictly inside --allow-root.
    Discover {
        /// Allowed project root directory (repeatable; strictly enforced).
        #[arg(long = "allow-root", required = true)]
        allow_roots: Vec<PathBuf>,

        /// Override Claude Code projects directory (default: ~/.claude/projects).
        #[arg(long)]
        claude_dir: Option<PathBuf>,

        /// Override Codex sessions directory (default: ~/.codex/sessions).
        #[arg(long)]
        codex_dir: Option<PathBuf>,

        /// Override Pi sessions directory (default: ~/.pi/agent/sessions).
        #[arg(long)]
        pi_dir: Option<PathBuf>,

        /// Override Hermes SQLite database path (default: ~/.hermes/state.db).
        #[arg(long)]
        hermes_db: Option<PathBuf>,

        /// Override Antigravity brain directory (default: ~/.gemini/antigravity-cli/brain).
        #[arg(long)]
        antigravity_dir: Option<PathBuf>,

        /// Override OpenCode SQLite database path (default: ~/.local/share/opencode/opencode.db).
        #[arg(long)]
        opencode_db: Option<PathBuf>,

        /// Also show who started each session, its user turns, tool calls, tool errors and last
        /// stop reason. Reads every record of the allowed sessions; prints facts, never text.
        #[arg(long)]
        signals: bool,

        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Stateless, zero-DB, privacy-first search across allowed sessions (prints metadata, counts, and signals — never raw trace text).
    Search {
        /// Optional query text to match (literal substring by default; pass --regex for regex; omit to filter by signals/metadata only).
        #[arg(value_name = "QUERY", conflicts_with = "query_flag")]
        query: Option<String>,

        /// Optional query text (alternative to positional QUERY; useful when query starts with `-`).
        #[arg(
            short = 'q',
            long = "query",
            value_name = "TEXT",
            allow_hyphen_values = true
        )]
        query_flag: Option<String>,

        /// Allowed project root directory (repeatable; strictly enforced).
        #[arg(long = "allow-root", required = true)]
        allow_roots: Vec<PathBuf>,

        /// Interpret QUERY as a Rust regular expression instead of a literal substring.
        #[arg(long)]
        regex: bool,

        /// Case-insensitive matching (default is case-sensitive).
        #[arg(short = 'i', long)]
        ignore_case: bool,

        /// Filter to one or more harnesses (`claude-code`, `codex`, `pi`, `hermes`, `antigravity`, `opencode`).
        #[arg(long = "harness", value_enum, value_delimiter = ',')]
        harnesses: Vec<HarnessFilter>,

        /// Filter by session origin (`main`, `subagent`, `automatic_review`, `unknown`, `all`).
        #[arg(long = "origin", value_enum, value_delimiter = ',')]
        origins: Vec<OriginFilter>,

        /// Exclude `automatic_review` sessions (shorthand for coding sessions only).
        #[arg(long)]
        coding_only: bool,

        /// Only include sessions with at least one recorded tool error (`tool_errors > 0`).
        #[arg(long)]
        has_tool_errors: bool,

        /// Only include sessions whose last tool result reported failure (`last_tool_errored == true`).
        #[arg(long)]
        ended_on_tool_error: bool,

        /// Filter by last recognized ATIF v2.0 stop reason (`completed`, `tools`, `max_tokens`, `context_limit`, `refused`, `cancelled`, `timed_out`, `errored`).
        #[arg(long = "stop-reason", value_enum, value_delimiter = ',')]
        stop_reasons: Vec<StopReasonFilter>,

        /// Only include sessions with at least N human user turns.
        #[arg(long, value_name = "N")]
        min_user_turns: Option<usize>,

        /// Only include sessions modified since `<N>m|h|d|w` or UTC date `YYYY-MM-DD`.
        #[arg(long, value_name = "SPEC")]
        since: Option<String>,

        /// Return at most N ranked sessions.
        #[arg(long, value_name = "N")]
        limit: Option<usize>,

        /// Result sort order (`auto`, `matches`, `recent`, `errors`).
        #[arg(long, value_enum, default_value_t = SearchSort::Auto)]
        sort: SearchSort,

        /// Override Claude Code projects directory (default: ~/.claude/projects).
        #[arg(long)]
        claude_dir: Option<PathBuf>,

        /// Override Codex sessions directory (default: ~/.codex/sessions).
        #[arg(long)]
        codex_dir: Option<PathBuf>,

        /// Override Pi sessions directory (default: ~/.pi/agent/sessions).
        #[arg(long)]
        pi_dir: Option<PathBuf>,

        /// Override Hermes SQLite database path (default: ~/.hermes/state.db).
        #[arg(long)]
        hermes_db: Option<PathBuf>,

        /// Override Antigravity brain directory (default: ~/.gemini/antigravity-cli/brain).
        #[arg(long)]
        antigravity_dir: Option<PathBuf>,

        /// Override OpenCode SQLite database path (default: ~/.local/share/opencode/opencode.db).
        #[arg(long)]
        opencode_db: Option<PathBuf>,

        /// Emit machine-readable JSON (`search-results/v1`) to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Preflight a single session locally. No trace text, artifact, upload or final scan.
    Assess {
        #[command(flatten)]
        input: TraceInput,
        /// Emit a bounded privacy-assessment/v1 summary for agents.
        #[arg(long)]
        json: bool,
    },

    /// Redact, verify with mandatory Gitleaks (+ optional standard TruffleHog), and package into envelope-v1 (.tc.tar.zst).
    Prepare {
        #[command(flatten)]
        input: TraceInput,

        /// Keep only the optional warnings from this exact assessment after explicit donor review.
        #[arg(long, value_name = "REVIEW_ID")]
        keep_reviewed: Option<String>,

        /// Destination directory for atomic artifact materialization.
        #[arg(long)]
        out: PathBuf,

        /// Optional local workspace directory to record incremental session state (`workspace-state/v1`).
        #[arg(long)]
        workspace: Option<PathBuf>,

        /// Credential scanning profile (`core` = mandatory Gitleaks; `standard` = Gitleaks + pinned TruffleHog).
        #[arg(long, value_enum, default_value_t = CredentialProfile::Core)]
        credential_profile: CredentialProfile,

        /// Also emit an ATIF v2.0 `.atif.jsonl` derivative with `modified_fields` metadata.
        #[arg(long)]
        atif: bool,

        /// Emit machine-readable JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Deliver a frozen envelope-v1 (.tc.tar.zst) to Hugging Face (or an experimental Trace Collective server).
    Submit {
        /// Path to the frozen `.tc.tar.zst` envelope-v1 archive.
        #[arg(long)]
        envelope: PathBuf,

        /// Destination(s): `hf` (default, live today), or `tc` / `both` (requires `--experimental-tc-server`).
        #[arg(long = "target", value_enum, default_values_t = vec![TargetSelection::Hf])]
        targets: Vec<TargetSelection>,

        /// Opt in to targeting a local or staging Trace Collective server (`--target tc` / `both`; hosted archive coming soon).
        #[arg(long, env = "TC_ENABLE_HOSTED_TARGET")]
        experimental_tc_server: bool,

        /// Validate envelope + mandatory Gitleaks and print exact outgoing summary without uploading or reading credentials.
        #[arg(long)]
        dry_run: bool,

        /// Credential scanning profile (`core` = mandatory Gitleaks; `standard` = Gitleaks + pinned TruffleHog).
        #[arg(long, value_enum, default_value_t = CredentialProfile::Core)]
        credential_profile: CredentialProfile,

        /// Local workspace directory for mode-0600 upload resume state and `deliveries.json`.
        #[arg(long, default_value = DEFAULT_WORKSPACE)]
        workspace: PathBuf,

        /// Trace Collective server origin (used when targeting `tc` or `both`).
        #[arg(long, default_value = DEFAULT_TC_SERVER_ORIGIN)]
        tc_server: String,

        /// Path to private mode-0600 Trace Collective contributor bearer token file.
        #[arg(long)]
        tc_token_file: Option<PathBuf>,

        /// Explicit consent to upload to Trace Collective (required for live TC upload).
        #[arg(long)]
        allow_tc_upload: bool,

        /// Optional private `tc-client-pipeline-manifest/1` JSON sidecar (sent ONLY to TC, never to HF).
        #[arg(long)]
        tc_pipeline_manifest: Option<PathBuf>,

        /// Hugging Face target URI (`hf://buckets/<owner>/<bucket>[/<prefix>]` or `hf://datasets/<owner>/<repo>[/<prefix>]`).
        #[arg(long)]
        hf_target: Option<String>,

        /// Hugging Face Hub API origin override.
        #[arg(long, default_value = DEFAULT_HF_HUB_ORIGIN)]
        hf_hub_origin: String,

        /// Path to private mode-0600 Hugging Face token file (never falls back to env unless `--hf-use-env-token` is passed).
        #[arg(long)]
        hf_token_file: Option<PathBuf>,

        /// Explicitly opt in to reading `HF_TOKEN` from environment instead of `--hf-token-file`.
        #[arg(long)]
        hf_use_env_token: bool,

        /// Explicit consent to upload to Hugging Face (required for live HF upload).
        #[arg(long)]
        allow_hf_upload: bool,

        /// Visibility when creating a new HF bucket or dataset (defaults to `private`).
        #[arg(long, value_enum, default_value_t = HfVisibility::Private)]
        hf_visibility: HfVisibility,

        /// Explicit consent required to upload to or create a public HF bucket/dataset.
        #[arg(long)]
        allow_public_hf: bool,

        /// Open a Pull Request instead of committing directly on HF Datasets.
        #[arg(long)]
        hf_create_pr: bool,

        /// Target Git revision for HF Datasets commits.
        #[arg(long, default_value = DEFAULT_HF_REVISION)]
        hf_revision: String,

        /// Derivative format for non-native HF harnesses (`auto`, `sts`, or `pi`).
        #[arg(long, value_enum, default_value_t = HfDerivativeFormat::Auto)]
        hf_derivative_format: HfDerivativeFormat,

        /// Emit machine-readable JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Inspect, search (prepared bytes only), and curate sessions in a local workspace.
    Workspace {
        #[command(subcommand)]
        action: WorkspaceCommand,
    },

    /// Recall-first, masked-by-default interactive review TUI (with non-TTY and --json fallbacks).
    Review {
        /// Prepared trace file, workspace directory, or workspace session ID.
        target: String,

        /// Local workspace directory (default: .local/workspace).
        #[arg(long, default_value = DEFAULT_WORKSPACE)]
        workspace: PathBuf,

        /// Force non-interactive text output even on a TTY.
        #[arg(long)]
        non_interactive: bool,

        /// Emit machine-readable JSON (masked by default) to stdout.
        #[arg(long)]
        json: bool,
    },
}

/// Subcommands under `trace-collector workspace`.
#[derive(Debug, Subcommand)]
pub enum WorkspaceCommand {
    /// List sessions tracked in the local workspace.
    List {
        /// Show ready sessions.
        #[arg(long)]
        ready: bool,

        /// Show held sessions.
        #[arg(long)]
        held: bool,

        /// Show rejected sessions.
        #[arg(long)]
        rejected: bool,

        /// Local workspace directory (default: .local/workspace).
        #[arg(long, default_value = DEFAULT_WORKSPACE)]
        workspace: PathBuf,

        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Search prepared trace bytes ONLY (never unredacted source files).
    Grep {
        /// Regular expression pattern to search inside prepared bytes.
        pattern: String,

        /// Case-insensitive search.
        #[arg(short = 'i', long)]
        ignore_case: bool,

        /// Local workspace directory (default: .local/workspace).
        #[arg(long, default_value = DEFAULT_WORKSPACE)]
        workspace: PathBuf,

        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Permanently mark a session rejected and remove staged prepared artifacts.
    Reject {
        /// Session ID to permanently exclude.
        session_id: String,

        /// Optional local reason for rejecting this session.
        #[arg(long)]
        reason: Option<String>,

        /// Local workspace directory (default: .tc-workspace).
        #[arg(long, default_value = DEFAULT_WORKSPACE)]
        workspace: PathBuf,

        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Explicitly approve a human-reviewed (non-Gitleaks) hold bound to an exact archive SHA-256.
    Approve {
        /// Session ID in the local workspace.
        session_id: String,

        /// Exact 64-char SHA-256 digest of the reviewed `.tc.tar.zst` archive.
        #[arg(long)]
        archive_sha256: String,

        /// Local workspace directory (default: .tc-workspace).
        #[arg(long, default_value = DEFAULT_WORKSPACE)]
        workspace: PathBuf,

        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },
}
