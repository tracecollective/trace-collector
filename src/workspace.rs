//! Incremental per-project workspace state and batch review operations.
//!
//! All workspace state lives locally in private `0600` files inside a gitignored
//! directory (`*` `.gitignore`) and is never uploaded or embedded in public traces.

use crate::error::CollectorError;
use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};

/// Versioned workspace state format identifier.
pub const WORKSPACE_STATE_FORMAT: &str = "trace-collective/workspace-state/v1";
/// Versioned per-user global decisions ledger format identifier.
pub const DECISIONS_FORMAT: &str = "trace-collective/decisions/v1";
/// Default local workspace directory path.
pub const DEFAULT_WORKSPACE: &str = ".tc-workspace";

/// Per-user rejected-archive ledger entry persisted under
/// `$XDG_STATE_HOME/trace-collector/decisions.json` (or
/// `~/.local/state/trace-collector/decisions.json`, mode `0600`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedArchiveEntry {
    pub archive_sha256: Option<String>,
    pub primary_member_sha256: Option<String>,
    pub session_id: String,
    pub reason: Option<String>,
    pub rejected_at: String,
}

/// Per-user global decisions ledger so rejecting an archive in ANY workspace
/// blocks delivery (live `submit` and `--dry-run`) across ALL workspaces.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalDecisions {
    pub format: String,
    #[serde(default)]
    pub rejected_archives: BTreeMap<String, RejectedArchiveEntry>,
    #[serde(default)]
    pub rejected_primary_digests: BTreeMap<String, RejectedArchiveEntry>,
}

fn global_decisions_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_STATE_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("trace-collector/decisions.json"));
    }
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".local/state/trace-collector/decisions.json"))
}

fn acquire_decisions_lock(
    decisions_path: &Path,
    exclusive: bool,
) -> Result<fs::File, CollectorError> {
    if let Some(parent) = decisions_path.parent() {
        if let Ok(meta) = fs::symlink_metadata(parent)
            && meta.file_type().is_symlink()
        {
            return Err(CollectorError::SafetyBlock {
                code: "symlink_refused",
                message: format!("refusing symlinked state directory: {}", parent.display()),
                hint: "use a regular local directory for trace-collector state".to_owned(),
            });
        }
        create_private_dir(parent)?;
    }

    let lock_path = decisions_path.with_file_name(".decisions.lock");
    if let Ok(meta) = fs::symlink_metadata(&lock_path)
        && meta.file_type().is_symlink()
    {
        return Err(CollectorError::SafetyBlock {
            code: "symlink_refused",
            message: format!(
                "refusing symlinked decisions lock file: {}",
                lock_path.display()
            ),
            hint: "remove the symlinked lock file before retrying".to_owned(),
        });
    }

    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let file = opts
        .open(&lock_path)
        .map_err(|e| CollectorError::io(&lock_path, e))?;

    if exclusive {
        file.lock().map_err(|e| CollectorError::io(&lock_path, e))?;
    } else {
        file.lock_shared()
            .map_err(|e| CollectorError::io(&lock_path, e))?;
    }
    Ok(file)
}

fn load_global_decisions_unlocked(path: &Path) -> Result<GlobalDecisions, CollectorError> {
    if !path.exists() {
        return Ok(GlobalDecisions {
            format: DECISIONS_FORMAT.to_owned(),
            rejected_archives: BTreeMap::new(),
            rejected_primary_digests: BTreeMap::new(),
        });
    }
    let raw = read_regular_file(path)?;
    if raw.iter().all(u8::is_ascii_whitespace) {
        return Err(CollectorError::SafetyBlock {
            code: "corrupt_decisions_ledger",
            message: format!(
                "global decisions ledger {} is empty/truncated; failing closed without overwriting",
                path.display()
            ),
            hint: "inspect or restore decisions.json before retrying reject or submit".to_owned(),
        });
    }
    let parsed: GlobalDecisions =
        serde_json::from_slice(&raw).map_err(|e| CollectorError::SafetyBlock {
            code: "corrupt_decisions_ledger",
            message: format!(
                "global decisions ledger {} is malformed JSON ({e}); failing closed without overwriting",
                path.display()
            ),
            hint: "inspect or restore decisions.json before retrying reject or submit".to_owned(),
        })?;
    if parsed.format != DECISIONS_FORMAT {
        return Err(CollectorError::SafetyBlock {
            code: "unsupported_decisions_format",
            message: format!(
                "global decisions ledger {} has unsupported format `{}` (expected `{DECISIONS_FORMAT}`)",
                path.display(),
                parsed.format
            ),
            hint: "inspect or migrate decisions.json before retrying reject or submit".to_owned(),
        });
    }
    Ok(parsed)
}

fn load_global_decisions() -> Result<GlobalDecisions, CollectorError> {
    let Some(path) = global_decisions_path() else {
        return Ok(GlobalDecisions {
            format: DECISIONS_FORMAT.to_owned(),
            rejected_archives: BTreeMap::new(),
            rejected_primary_digests: BTreeMap::new(),
        });
    };
    if !path.exists() {
        return Ok(GlobalDecisions {
            format: DECISIONS_FORMAT.to_owned(),
            rejected_archives: BTreeMap::new(),
            rejected_primary_digests: BTreeMap::new(),
        });
    }
    let _lock = acquire_decisions_lock(&path, false)?;
    load_global_decisions_unlocked(&path)
}

fn persist_global_rejection(entry: &RejectedArchiveEntry) -> Result<(), CollectorError> {
    let Some(path) = global_decisions_path() else {
        return Err(CollectorError::Io {
            path: PathBuf::from("decisions.json"),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "cannot resolve HOME or XDG_STATE_HOME for durable global rejection ledger",
            ),
        });
    };
    let _lock = acquire_decisions_lock(&path, true)?;
    let mut decisions = load_global_decisions_unlocked(&path)?;
    decisions.format = DECISIONS_FORMAT.to_owned();
    if let Some(sha) = &entry.archive_sha256 {
        decisions
            .rejected_archives
            .insert(sha.clone(), entry.clone());
    }
    if let Some(psha) = &entry.primary_member_sha256 {
        decisions
            .rejected_primary_digests
            .insert(psha.clone(), entry.clone());
    }
    let mut payload = serde_json::to_vec_pretty(&decisions)?;
    payload.push(b'\n');
    private_write(&path, &payload)
}

/// Status of a session tracked in the local workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SessionStatus {
    Ready,
    Held,
    Rejected,
}

impl SessionStatus {
    /// Canonical lowercase status string.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Held => "held",
            Self::Rejected => "rejected",
        }
    }
}

/// Case sensitivity for [`Workspace::grep_prepared`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseSensitivity {
    Sensitive,
    Insensitive,
}

/// Whether a finding is a mandatory safety gate (never dismissible) or optional review warning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FindingMandate {
    Optional,
    Mandatory,
}

/// Whether a held session is held specifically by mandatory Gitleaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldOrigin {
    Review,
    MandatoryGitleaks,
}

/// A human-dismissed non-mandatory finding recorded in local workspace state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DismissedFinding {
    pub event_index: usize,
    pub category: String,
    pub label: String,
    pub status: String,
    pub dismissed_at: String,
}

/// Per-session state record stored inside `state.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRecord {
    pub session_id: String,
    pub agent: String,
    pub source_path: String,
    pub source_sha256: String,
    pub source_mtime_ns: u128,
    pub source_size: u64,
    pub status: SessionStatus,
    pub prepared_path: Option<String>,
    pub report_path: Option<String>,
    pub artifact_sha256: Option<String>,
    #[serde(default)]
    pub archive_sha256: Option<String>,
    #[serde(default)]
    pub approved_archive_sha256: Option<String>,
    pub prepared_bytes: u64,
    pub event_count: usize,
    pub hold_reasons: Vec<String>,
    pub gitleaks_held: bool,
    pub omission_counts: BTreeMap<String, usize>,
    pub finding_counts: BTreeMap<String, usize>,
    pub reject_reason: Option<String>,
    pub reviewed: bool,
    pub dismissed_findings: Vec<DismissedFinding>,
    pub updated_at: String,
}

/// Top-level `workspace-state/v1` document persisted in `state.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceState {
    pub format: String,
    pub project: Option<String>,
    pub sessions: BTreeMap<String, SessionRecord>,
}

impl WorkspaceState {
    /// Construct an empty `workspace-state/v1` document.
    #[must_use]
    pub fn empty(project: Option<String>) -> Self {
        Self {
            format: WORKSPACE_STATE_FORMAT.to_owned(),
            project,
            sessions: BTreeMap::new(),
        }
    }
}

/// Input parameters for [`Workspace::record_prepared`].
#[derive(Debug)]
pub struct RecordPreparedInput<'a> {
    pub session_id: &'a str,
    pub agent: &'a str,
    pub source_path: &'a Path,
    pub artifact_bytes: &'a [u8],
    pub report_bytes: &'a [u8],
    pub archive_sha256: Option<&'a str>,
    pub event_count: usize,
    pub omission_counts: BTreeMap<String, usize>,
    pub finding_counts: BTreeMap<String, usize>,
    pub project: Option<&'a Path>,
}

/// Input parameters for [`Workspace::record_held`].
#[derive(Debug)]
pub struct RecordHeldInput<'a> {
    pub session_id: &'a str,
    pub agent: &'a str,
    pub source_path: &'a Path,
    pub hold_reasons: Vec<String>,
    pub hold_origin: HoldOrigin,
    pub project: Option<&'a Path>,
    pub artifact_bytes: Option<&'a [u8]>,
    pub report_bytes: Option<&'a [u8]>,
    pub archive_sha256: Option<&'a str>,
    pub event_count: usize,
    pub omission_counts: BTreeMap<String, usize>,
    pub finding_counts: BTreeMap<String, usize>,
}

/// Request to dismiss a non-mandatory review warning.
#[derive(Debug)]
pub struct DismissalRequest<'a> {
    pub event_index: usize,
    pub category: &'a str,
    pub label: &'a str,
    pub mandate: FindingMandate,
}

/// Resolved local staging paths and record for a tracked session.
#[derive(Debug, Clone)]
pub struct ResolvedSession {
    pub prepared_path: Option<PathBuf>,
    pub report_path: Option<PathBuf>,
    pub record: SessionRecord,
}

/// A single match returned by [`Workspace::grep_prepared`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GrepMatch {
    pub session_id: String,
    pub status: SessionStatus,
    pub record_index: usize,
    pub line: usize,
    pub matched: String,
    pub excerpt: String,
}

struct TempFileGuard(Option<PathBuf>);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// Atomically write `data` to `path` (`tmp` + `sync_all` + `rename`) with `0600`
/// permissions on Unix, refusing symlinks on `path` and its parent directory.
///
/// # Errors
/// - [`CollectorError::SafetyBlock`] if `path` or its parent is a symlink.
/// - [`CollectorError::Io`] on filesystem write/sync/rename failure.
pub fn private_write(path: &Path, data: &[u8]) -> Result<(), CollectorError> {
    if let Some(parent) = path.parent() {
        if let Ok(meta) = fs::symlink_metadata(parent)
            && meta.file_type().is_symlink()
        {
            return Err(CollectorError::SafetyBlock {
                code: "symlink_refused",
                message: format!("refusing symlinked parent directory: {}", parent.display()),
                hint: "use a regular local directory (not a symlink) for workspace state"
                    .to_owned(),
            });
        }
        create_private_dir(parent)?;
    }

    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(CollectorError::SafetyBlock {
            code: "symlink_refused",
            message: format!("refusing symlinked output path: {}", path.display()),
            hint: "remove the symlink before writing local workspace files".to_owned(),
        });
    }

    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("state");
    let tmp_name = format!(".{file_name}.{}.tmp", Uuid::new_v4().simple());
    let tmp_path = path.with_file_name(tmp_name);
    let mut guard = TempFileGuard(Some(tmp_path.clone()));

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    opts.mode(0o600);

    let mut file = opts
        .open(&tmp_path)
        .map_err(|e| CollectorError::io(&tmp_path, e))?;
    file.write_all(data)
        .map_err(|e| CollectorError::io(&tmp_path, e))?;
    file.sync_all()
        .map_err(|e| CollectorError::io(&tmp_path, e))?;
    drop(file);

    fs::rename(&tmp_path, path).map_err(|e| CollectorError::io(path, e))?;
    guard.0 = None;
    Ok(())
}

/// Drop a wildcard `.gitignore` (`*`, mode `0600`) inside a local staging/workspace
/// directory, refusing symlinks and git repository roots.
///
/// # Errors
/// - [`CollectorError::SafetyBlock`] if `directory` or `.gitignore` is a symlink,
///   or if `directory` is a git repository root (contains `.git`).
/// - [`CollectorError::Io`] on filesystem failure.
pub fn ensure_workspace_gitignore(directory: &Path) -> Result<PathBuf, CollectorError> {
    if let Ok(meta) = fs::symlink_metadata(directory)
        && meta.file_type().is_symlink()
    {
        return Err(CollectorError::SafetyBlock {
            code: "symlink_refused",
            message: format!(
                "refusing symlinked workspace directory: {}",
                directory.display()
            ),
            hint: "choose a regular local directory for --workspace".to_owned(),
        });
    }

    if directory.join(".git").exists() {
        return Err(CollectorError::SafetyBlock {
            code: "git_repo_root_refused",
            message: format!(
                "refusing to write wildcard .gitignore in git repository root: {}",
                directory.display()
            ),
            hint: "pass a dedicated subdirectory such as .local/workspace instead of the repo root"
                .to_owned(),
        });
    }

    create_private_dir(directory)?;

    let gitignore = directory.join(".gitignore");
    if let Ok(meta) = fs::symlink_metadata(&gitignore) {
        if meta.file_type().is_symlink() {
            return Err(CollectorError::SafetyBlock {
                code: "symlink_refused",
                message: format!("refusing symlinked .gitignore: {}", gitignore.display()),
                hint: "remove the symlinked .gitignore inside the workspace directory".to_owned(),
            });
        }
        return Ok(gitignore);
    }

    private_write(&gitignore, b"*\n")?;
    Ok(gitignore)
}

/// Validate a workspace session ID against path traversal and unsafe characters.
///
/// # Errors
/// Returns [`CollectorError::InvalidInput`] if `raw` is empty, contains `..`,
/// exceeds 128 characters, or contains characters outside `[A-Za-z0-9._-]`.
pub fn sanitize_session_id(raw: &str) -> Result<String, CollectorError> {
    let value = raw.trim();
    let valid_chars = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-');
    let starts_alnum = value
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric());

    if value.is_empty()
        || value.len() > 128
        || !starts_alnum
        || value.contains("..")
        || !value.chars().all(valid_chars)
    {
        return Err(CollectorError::InvalidInput {
            message: format!("invalid session ID `{raw}`"),
            hint: "use 1-128 characters from [A-Za-z0-9._-] starting with an alphanumeric character and without '..'".to_owned(),
        });
    }
    Ok(value.to_owned())
}

/// Derive a stable, filesystem-safe session ID for a source trace.
#[must_use]
pub fn derive_session_id(agent: &str, source: &Path, session: Option<&str>) -> String {
    if let Some(raw_session) = session {
        let cleaned = slugify(raw_session);
        if !cleaned.is_empty() && !cleaned.contains("..") {
            return cleaned.chars().take(128).collect();
        }
        let short = &sha256_hex(raw_session.as_bytes())[..12];
        return format!("{}-{short}", slugify_or(agent, "trace"));
    }

    let resolved = fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
    let resolved_str = resolved.to_string_lossy();
    let stem = source
        .file_stem()
        .and_then(|s| s.to_str())
        .map(slugify)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "session".to_owned());
    let stem_trunc: String = stem.chars().take(48).collect();
    let short = &sha256_hex(resolved_str.as_bytes())[..8];
    let agent_slug = slugify_or(agent, "trace");
    format!("{agent_slug}-{stem_trunc}-{short}")
}

/// Per-project local staging workspace with atomic state writes and `.gitignore` guard.
#[derive(Debug, Clone)]
pub struct Workspace {
    root: PathBuf,
    state_path: PathBuf,
    prepared_dir: PathBuf,
}

impl Workspace {
    /// Create a workspace handle rooted at `root`.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let state_path = root.join("state.json");
        let prepared_dir = root.join("prepared");
        Self {
            root,
            state_path,
            prepared_dir,
        }
    }

    /// Return the workspace root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Return the path to `state.json`.
    #[must_use]
    pub fn state_path(&self) -> &Path {
        &self.state_path
    }

    /// Ensure workspace directory, wildcard `.gitignore`, and `state.json` exist.
    ///
    /// # Errors
    /// Returns [`CollectorError`] if directory safety checks or I/O fail.
    pub fn ensure_initialized(
        &self,
        project: Option<&Path>,
    ) -> Result<WorkspaceState, CollectorError> {
        ensure_workspace_gitignore(&self.root)?;
        create_private_dir(&self.prepared_dir)?;
        if self.state_path.exists() {
            return self.load();
        }
        let project_str = project.map(|p| {
            fs::canonicalize(p)
                .unwrap_or_else(|_| p.to_path_buf())
                .to_string_lossy()
                .into_owned()
        });
        let state = WorkspaceState::empty(project_str);
        self.save(&state)?;
        Ok(state)
    }

    /// Load workspace state if `state.json` exists, or return an empty state.
    ///
    /// # Errors
    /// Returns [`CollectorError::InvalidInput`] if `state.json` has an unexpected format,
    /// [`CollectorError::SafetyBlock`] if `state.json` is a symlink, or [`CollectorError::Io`].
    pub fn load(&self) -> Result<WorkspaceState, CollectorError> {
        if !self.state_path.exists() {
            return Ok(WorkspaceState::empty(None));
        }
        let raw = read_regular_file(&self.state_path)?;
        let state: WorkspaceState = serde_json::from_slice(&raw)?;
        if state.format != WORKSPACE_STATE_FORMAT {
            return Err(CollectorError::InvalidInput {
                message: format!(
                    "unsupported workspace state format `{}` (expected `{WORKSPACE_STATE_FORMAT}`)",
                    state.format
                ),
                hint: "remove or reinitialize the corrupted workspace state.json".to_owned(),
            });
        }
        Ok(state)
    }

    /// Atomically persist `state` (`tmp` + `sync_all` + `rename`) with auto-`.gitignore`.
    ///
    /// # Errors
    /// Returns [`CollectorError`] if safety checks, serialization, or I/O fail.
    pub fn save(&self, state: &WorkspaceState) -> Result<(), CollectorError> {
        ensure_workspace_gitignore(&self.root)?;
        create_private_dir(&self.prepared_dir)?;
        let mut payload = serde_json::to_vec_pretty(state)?;
        payload.push(b'\n');
        private_write(&self.state_path, &payload)
    }

    /// Return `true` if `session_id` is permanently marked `rejected`.
    ///
    /// # Errors
    /// Returns [`CollectorError`] if loading workspace state fails.
    pub fn is_rejected(&self, session_id: &str) -> Result<bool, CollectorError> {
        let state = self.load()?;
        Ok(state
            .sessions
            .get(session_id)
            .is_some_and(|rec| rec.status == SessionStatus::Rejected))
    }

    /// Return `true` if the source fingerprint and staged prepared artifact SHA-256
    /// both match the recorded `ready`/`submitted` session.
    ///
    /// # Errors
    /// Returns [`CollectorError`] if loading workspace state fails.
    pub fn is_unchanged(
        &self,
        session_id: &str,
        source_path: &Path,
    ) -> Result<bool, CollectorError> {
        let state = self.load()?;
        let Some(entry) = state.sessions.get(session_id) else {
            return Ok(false);
        };
        if !matches!(entry.status, SessionStatus::Ready) {
            return Ok(false);
        }
        if !source_path.is_file() {
            return Ok(false);
        }
        let Ok((source_sha, _, _)) = source_fingerprint(source_path) else {
            return Ok(false);
        };
        if entry.source_sha256 != source_sha {
            return Ok(false);
        }
        let (Some(rel), Some(expected_sha)) = (&entry.prepared_path, &entry.artifact_sha256) else {
            return Ok(false);
        };
        let Ok(prepared_file) = self.safe_prepared_path(rel) else {
            return Ok(false);
        };
        let Ok(bytes) = read_regular_file(&prepared_file) else {
            return Ok(false);
        };
        Ok(sha256_hex(&bytes) == *expected_sha)
    }

    /// Atomically stage prepared artifact + report and record session as `ready`.
    ///
    /// # Errors
    /// Returns [`CollectorError`] on invalid session ID, symlink violation, or I/O error.
    pub fn record_prepared(
        &self,
        input: RecordPreparedInput<'_>,
    ) -> Result<SessionRecord, CollectorError> {
        let sid = sanitize_session_id(input.session_id)?;
        let mut state = self.ensure_initialized(input.project)?;
        if state.project.is_none()
            && let Some(proj) = input.project
        {
            state.project = Some(
                fs::canonicalize(proj)
                    .unwrap_or_else(|_| proj.to_path_buf())
                    .to_string_lossy()
                    .into_owned(),
            );
        }

        let (source_sha, mtime_ns, size) = source_fingerprint(input.source_path)?;
        let prepared_rel = format!("prepared/{sid}.prepared.jsonl");
        let report_rel = format!("prepared/{sid}.prepared.report.json");
        private_write(&self.root.join(&prepared_rel), input.artifact_bytes)?;
        private_write(&self.root.join(&report_rel), input.report_bytes)?;

        let record = SessionRecord {
            session_id: sid.clone(),
            agent: input.agent.to_owned(),
            source_path: fs::canonicalize(input.source_path)
                .unwrap_or_else(|_| input.source_path.to_path_buf())
                .to_string_lossy()
                .into_owned(),
            source_sha256: source_sha,
            source_mtime_ns: mtime_ns,
            source_size: size,
            status: SessionStatus::Ready,
            prepared_path: Some(prepared_rel),
            report_path: Some(report_rel),
            artifact_sha256: Some(sha256_hex(input.artifact_bytes)),
            archive_sha256: input.archive_sha256.map(str::to_owned),
            approved_archive_sha256: None,
            prepared_bytes: input.artifact_bytes.len() as u64,
            event_count: input.event_count,
            hold_reasons: Vec::new(),
            gitleaks_held: false,
            omission_counts: input.omission_counts,
            finding_counts: input.finding_counts,
            reject_reason: None,
            reviewed: false,
            dismissed_findings: Vec::new(),
            updated_at: now_iso8601_utc(),
        };
        state.sessions.insert(sid, record.clone());
        self.save(&state)?;
        Ok(record)
    }

    /// Record a held session while preserving its prepared metadata, omission
    /// counts, and hold reasons.
    ///
    /// For [`HoldOrigin::MandatoryGitleaks`], any staged prepared artifacts are
    /// removed so failed secret-scan output is never staged. For non-Gitleaks
    /// review holds (e.g. `ignored_file_reference_omitted`), staged redacted
    /// artifacts are preserved locally for review inspection.
    ///
    /// # Errors
    /// Returns [`CollectorError`] on invalid session ID or I/O error.
    pub fn record_held(&self, input: RecordHeldInput<'_>) -> Result<SessionRecord, CollectorError> {
        let sid = sanitize_session_id(input.session_id)?;
        let mut state = self.ensure_initialized(input.project)?;
        if state.project.is_none()
            && let Some(proj) = input.project
        {
            state.project = Some(
                fs::canonicalize(proj)
                    .unwrap_or_else(|_| proj.to_path_buf())
                    .to_string_lossy()
                    .into_owned(),
            );
        }

        let (source_sha, mtime_ns, size) =
            source_fingerprint(input.source_path).unwrap_or_else(|_| (String::new(), 0, 0));

        let gitleaks_held = input.hold_origin == HoldOrigin::MandatoryGitleaks;
        let (prepared_path, report_path, artifact_sha256, prepared_bytes) = if gitleaks_held {
            self.remove_staged_artifacts(&sid);
            (
                None,
                None,
                input.artifact_bytes.map(sha256_hex),
                input.artifact_bytes.map_or(0, |b| b.len() as u64),
            )
        } else if let Some(artifact_bytes) = input.artifact_bytes {
            let prepared_rel = format!("prepared/{sid}.prepared.jsonl");
            private_write(&self.root.join(&prepared_rel), artifact_bytes)?;
            let report_rel = if let Some(report_bytes) = input.report_bytes {
                let rel = format!("prepared/{sid}.prepared.report.json");
                private_write(&self.root.join(&rel), report_bytes)?;
                Some(rel)
            } else {
                None
            };
            (
                Some(prepared_rel),
                report_rel,
                Some(sha256_hex(artifact_bytes)),
                artifact_bytes.len() as u64,
            )
        } else {
            self.remove_staged_artifacts(&sid);
            (None, None, None, 0)
        };

        let record = SessionRecord {
            session_id: sid.clone(),
            agent: input.agent.to_owned(),
            source_path: fs::canonicalize(input.source_path)
                .unwrap_or_else(|_| input.source_path.to_path_buf())
                .to_string_lossy()
                .into_owned(),
            source_sha256: source_sha,
            source_mtime_ns: mtime_ns,
            source_size: size,
            status: SessionStatus::Held,
            prepared_path,
            report_path,
            artifact_sha256,
            archive_sha256: if gitleaks_held {
                None
            } else {
                input.archive_sha256.map(str::to_owned)
            },
            approved_archive_sha256: None,
            prepared_bytes,
            event_count: input.event_count,
            hold_reasons: input.hold_reasons,
            gitleaks_held,
            omission_counts: input.omission_counts,
            finding_counts: input.finding_counts,
            reject_reason: None,
            reviewed: false,
            dismissed_findings: Vec::new(),
            updated_at: now_iso8601_utc(),
        };
        state.sessions.insert(sid, record.clone());
        self.save(&state)?;
        Ok(record)
    }

    /// Permanently mark a session as `rejected` and remove any staged prepared output.
    ///
    /// # Errors
    /// Returns [`CollectorError::InvalidInput`] if `session_id` is invalid or not found.
    pub fn reject(
        &self,
        session_id: &str,
        reason: Option<&str>,
    ) -> Result<SessionRecord, CollectorError> {
        let sid = sanitize_session_id(session_id)?;
        let mut state = self.load()?;
        let Some(record) = state.sessions.get_mut(&sid) else {
            return Err(CollectorError::InvalidInput {
                message: format!("session not found in workspace: {sid}"),
                hint: format!(
                    "run `trace-collector workspace list --workspace {} --json` to inspect tracked sessions",
                    self.root.display()
                ),
            });
        };
        self.remove_staged_artifacts(&sid);
        record.status = SessionStatus::Rejected;
        record.reject_reason = reason.map(str::to_owned);
        record.prepared_path = None;
        record.report_path = None;
        // Preserve `artifact_sha256` and `archive_sha256` so any future `submit`
        // (live or `--dry-run`) targeting this exact rejected archive fails closed!
        record.approved_archive_sha256 = None;
        record.prepared_bytes = 0;
        record.updated_at = now_iso8601_utc();
        let updated = record.clone();
        if updated.archive_sha256.is_some() || updated.artifact_sha256.is_some() {
            let entry = RejectedArchiveEntry {
                archive_sha256: updated.archive_sha256.clone(),
                primary_member_sha256: updated.artifact_sha256.clone(),
                session_id: updated.session_id.clone(),
                reason: updated.reject_reason.clone(),
                rejected_at: updated.updated_at.clone(),
            };
            persist_global_rejection(&entry)?;
        }
        self.save(&state)?;
        Ok(updated)
    }

    /// Explicitly approve a human-reviewed, non-Gitleaks hold bound to the exact
    /// compressed archive SHA-256 revision.
    ///
    /// **Hard refusals:**
    /// - Mandatory Gitleaks/scanner holds can NEVER be approved or overridden.
    /// - Rejected sessions can NEVER be approved.
    /// - Approval MUST match the exact recorded `archive_sha256` (64-char hex).
    ///
    /// # Errors
    /// - [`CollectorError::SafetyBlock`] if the session is rejected, Gitleaks-held,
    ///   or the requested `archive_sha256` does not match the staged archive revision.
    /// - [`CollectorError::InvalidInput`] if `session_id` or `archive_sha256` is invalid.
    pub fn approve_review_hold(
        &self,
        session_id: &str,
        archive_sha256: &str,
    ) -> Result<SessionRecord, CollectorError> {
        let sid = sanitize_session_id(session_id)?;
        let sha = archive_sha256.trim().to_ascii_lowercase();
        if sha.len() != 64 || !sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(CollectorError::InvalidInput {
                message: "archive SHA-256 must be 64 lowercase hex characters".to_owned(),
                hint: "pass the exact `archive_sha256` from `prepare --json` or `review --json`"
                    .to_owned(),
            });
        }

        let mut state = self.load()?;
        let Some(record) = state.sessions.get_mut(&sid) else {
            return Err(CollectorError::InvalidInput {
                message: format!("session not found in workspace: {sid}"),
                hint: format!(
                    "run `trace-collector workspace list --workspace {} --json` to inspect tracked sessions",
                    self.root.display()
                ),
            });
        };

        if record.gitleaks_held {
            return Err(CollectorError::SafetyBlock {
                code: "gitleaks_non_bypassable",
                message: format!(
                    "session `{sid}` has an active mandatory Gitleaks hold and cannot be approved or overridden"
                ),
                hint: "redact the underlying secret and re-prepare, or reject this session"
                    .to_owned(),
            });
        }

        if record.status == SessionStatus::Rejected {
            return Err(CollectorError::SafetyBlock {
                code: "archive_rejected_in_workspace",
                message: format!("session `{sid}` is permanently rejected and cannot be approved"),
                hint: "rejected sessions cannot be cleared for delivery".to_owned(),
            });
        }

        if record.archive_sha256.as_deref() != Some(sha.as_str()) {
            return Err(CollectorError::SafetyBlock {
                code: "archive_sha256_mismatch",
                message: format!(
                    "approval SHA-256 `{sha}` does not match session `{sid}` recorded archive SHA-256 ({})",
                    record.archive_sha256.as_deref().unwrap_or("<none>")
                ),
                hint: "bind approval to the exact prepared `.tc.tar.zst` archive SHA-256"
                    .to_owned(),
            });
        }

        record.approved_archive_sha256 = Some(sha);
        record.reviewed = true;
        record.status = SessionStatus::Ready;
        record.hold_reasons.clear();
        record.updated_at = now_iso8601_utc();
        let updated = record.clone();
        self.save(&state)?;
        Ok(updated)
    }

    /// Enforce workspace hold & rejection bindings for an exact `.tc.tar.zst` archive
    /// revision at delivery time (both live `submit` and `--dry-run`).
    ///
    /// # Errors
    /// Returns [`CollectorError::SafetyBlock`] if:
    /// - The archive matches a permanently `rejected` workspace session.
    /// - The archive matches a mandatory Gitleaks hold (non-overridable).
    /// - The archive matches an unapproved `held` workspace session.
    /// - The archive carries `ignored_file` omissions (`has_ignored_file_omission == true`)
    ///   without an explicit human approval bound to this exact `archive_sha256`.
    pub fn check_delivery_allowed(
        &self,
        archive_sha256: &str,
        primary_member_sha256: Option<&str>,
        has_ignored_file_omission: bool,
    ) -> Result<(), CollectorError> {
        // 0. Check per-user global digest-bound rejection ledger across ALL workspaces.
        let global = load_global_decisions()?;
        if let Some(entry) = global.rejected_archives.get(archive_sha256) {
            return Err(CollectorError::SafetyBlock {
                code: "archive_rejected_globally",
                message: format!(
                    "delivery blocked: archive `{archive_sha256}` was permanently rejected (session `{}`)",
                    entry.session_id
                ),
                hint: "rejected archives are permanently blocked across all workspaces (live submit and --dry-run)".to_owned(),
            });
        }
        if let Some(psha) = primary_member_sha256
            && let Some(entry) = global.rejected_primary_digests.get(psha)
        {
            return Err(CollectorError::SafetyBlock {
                code: "archive_rejected_globally",
                message: format!(
                    "delivery blocked: archive primary payload `{psha}` was permanently rejected (session `{}`)",
                    entry.session_id
                ),
                hint: "rejected archives are permanently blocked across all workspaces (live submit and --dry-run)".to_owned(),
            });
        }

        let state = self.load()?;
        let mut explicitly_approved_for_exact_archive = false;

        for rec in state.sessions.values() {
            let matches_archive = rec.archive_sha256.as_deref() == Some(archive_sha256);
            let matches_primary =
                primary_member_sha256.is_some_and(|p| rec.artifact_sha256.as_deref() == Some(p));
            if !matches_archive && !matches_primary {
                continue;
            }

            if rec.status == SessionStatus::Rejected {
                return Err(archive_rejected_in_workspace_err(
                    archive_sha256,
                    &rec.session_id,
                ));
            }

            if rec.gitleaks_held {
                return Err(mandatory_gitleaks_hold_err(archive_sha256, &rec.session_id));
            }

            if rec.approved_archive_sha256.as_deref() == Some(archive_sha256)
                && rec.status == SessionStatus::Ready
            {
                explicitly_approved_for_exact_archive = true;
                continue;
            }

            if rec.status == SessionStatus::Held {
                return Err(archive_held_for_review_err(archive_sha256, rec, &self.root));
            }
        }

        if has_ignored_file_omission && !explicitly_approved_for_exact_archive {
            return Err(CollectorError::SafetyBlock {
                code: "archive_held_for_review",
                message: format!(
                    "delivery blocked: archive `{archive_sha256}` contains ignored-file omissions and requires explicit human review approval bound to this exact archive SHA-256"
                ),
                hint: format!(
                    "prepare with `--workspace <dir>`, inspect with `trace-collector review`, and approve with `trace-collector workspace approve <session_id> --archive-sha256 {archive_sha256} --workspace <dir>`"
                ),
            });
        }

        Ok(())
    }

    /// Record a human-dismissed non-mandatory warning (`kept_in_clear`).
    ///
    /// **Hard refusal**: mandatory Gitleaks holds or secret/credential findings
    /// can NEVER be dismissed or bypassed.
    ///
    /// # Errors
    /// - [`CollectorError::SafetyBlock`] if the finding or session is a mandatory Gitleaks hold.
    /// - [`CollectorError::InvalidInput`] if `session_id` is invalid or not found.
    pub fn record_dismissed_finding(
        &self,
        session_id: &str,
        req: DismissalRequest<'_>,
    ) -> Result<SessionRecord, CollectorError> {
        let lower_cat = req.category.to_ascii_lowercase();
        if req.mandate == FindingMandate::Mandatory
            || matches!(lower_cat.as_str(), "gitleaks" | "secret" | "credential")
        {
            return Err(CollectorError::SafetyBlock {
                code: "gitleaks_non_bypassable",
                message: "mandatory Gitleaks holds cannot be dismissed or bypassed".to_owned(),
                hint: "redact the underlying secret and re-prepare, or reject this session"
                    .to_owned(),
            });
        }

        let sid = sanitize_session_id(session_id)?;
        let mut state = self.load()?;
        let Some(record) = state.sessions.get_mut(&sid) else {
            return Err(CollectorError::InvalidInput {
                message: format!("session not found in workspace: {sid}"),
                hint: "verify the session ID with `trace-collector workspace list --json`"
                    .to_owned(),
            });
        };
        if record.gitleaks_held {
            return Err(CollectorError::SafetyBlock {
                code: "gitleaks_non_bypassable",
                message: "mandatory Gitleaks holds cannot be dismissed or bypassed".to_owned(),
                hint: "redact the underlying secret and re-prepare, or reject this session"
                    .to_owned(),
            });
        }

        let already_exists = record
            .dismissed_findings
            .iter()
            .any(|d| d.event_index == req.event_index && d.label == req.label);
        if !already_exists {
            record.dismissed_findings.push(DismissedFinding {
                event_index: req.event_index,
                category: req.category.to_owned(),
                label: req.label.to_owned(),
                status: "kept_in_clear".to_owned(),
                dismissed_at: now_iso8601_utc(),
            });
        }
        record.updated_at = now_iso8601_utc();
        let updated = record.clone();
        self.save(&state)?;
        Ok(updated)
    }

    /// List workspace sessions sorted deterministically by `session_id`, optionally filtered.
    ///
    /// # Errors
    /// Returns [`CollectorError`] if loading workspace state fails.
    pub fn list_sessions(
        &self,
        statuses: Option<&[SessionStatus]>,
    ) -> Result<Vec<SessionRecord>, CollectorError> {
        let state = self.load()?;
        let items: Vec<SessionRecord> = state
            .sessions
            .into_values()
            .filter(|rec| statuses.is_none_or(|allowed| allowed.contains(&rec.status)))
            .collect();
        Ok(items)
    }

    /// Resolve a tracked `session_id` to its staged prepared path, report path, and record.
    ///
    /// # Errors
    /// Returns [`CollectorError::InvalidInput`] if `session_id` is invalid or not found,
    /// or [`CollectorError::SafetyBlock`] if a staged path escapes `prepared/`.
    pub fn resolve_session(&self, session_id: &str) -> Result<ResolvedSession, CollectorError> {
        let sid = sanitize_session_id(session_id)?;
        let state = self.load()?;
        let Some(record) = state.sessions.get(&sid).cloned() else {
            return Err(CollectorError::InvalidInput {
                message: format!("session not found in workspace: {sid}"),
                hint: format!(
                    "run `trace-collector workspace list --workspace {} --json` to list tracked sessions",
                    self.root.display()
                ),
            });
        };
        let prepared_path = match &record.prepared_path {
            Some(rel) => Some(self.safe_prepared_path(rel)?),
            None => None,
        };
        let report_path = match &record.report_path {
            Some(rel) => Some(self.safe_prepared_path(rel)?),
            None => None,
        };
        Ok(ResolvedSession {
            prepared_path,
            report_path,
            record,
        })
    }

    /// Search prepared trace bytes ONLY. Never opens unredacted `source_path` files.
    ///
    /// # Errors
    /// - [`CollectorError::InvalidInput`] if `pattern` is an invalid regular expression.
    /// - [`CollectorError::SafetyBlock`] if a staged path escapes `prepared/` or is a symlink.
    pub fn grep_prepared(
        &self,
        pattern: &str,
        case_sensitivity: CaseSensitivity,
    ) -> Result<Vec<GrepMatch>, CollectorError> {
        let compiled = RegexBuilder::new(pattern)
            .case_insensitive(case_sensitivity == CaseSensitivity::Insensitive)
            .build()
            .map_err(|e| CollectorError::InvalidInput {
                message: format!("invalid regex pattern `{pattern}`: {e}"),
                hint: "pass a valid regular expression to `workspace grep <pattern>`".to_owned(),
            })?;

        let state = self.load()?;
        let mut matches = Vec::new();
        let mut matched_buf = String::new();

        for (sid, record) in &state.sessions {
            if record.status == SessionStatus::Rejected {
                continue;
            }
            let Some(rel) = &record.prepared_path else {
                continue;
            };
            let prepared_path = self.safe_prepared_path(rel)?;
            if !prepared_path.exists() {
                continue;
            }
            let raw = read_regular_file(&prepared_path)?;
            let text = String::from_utf8_lossy(&raw);
            for (line_idx, line) in text.lines().enumerate() {
                if let Some(m) = compiled.find(line) {
                    let excerpt = build_excerpt(line, m.start(), m.end());
                    matched_buf.clear();
                    matched_buf.push_str(m.as_str());
                    matches.push(GrepMatch {
                        session_id: sid.clone(),
                        status: record.status,
                        record_index: line_idx,
                        line: line_idx + 1,
                        matched: matched_buf.clone(),
                        excerpt,
                    });
                }
            }
        }

        Ok(matches)
    }

    fn safe_prepared_path(&self, rel_path: &str) -> Result<PathBuf, CollectorError> {
        let candidate = self.root.join(rel_path);
        if let Ok(meta) = fs::symlink_metadata(&candidate)
            && meta.file_type().is_symlink()
        {
            return Err(CollectorError::SafetyBlock {
                code: "symlink_refused",
                message: format!(
                    "prepared artifact path is a symlink: {}",
                    candidate.display()
                ),
                hint: "remove symlinked files from the workspace prepared directory".to_owned(),
            });
        }
        let prepared_root =
            fs::canonicalize(&self.prepared_dir).unwrap_or_else(|_| self.prepared_dir.clone());
        let resolved = fs::canonicalize(&candidate).unwrap_or(candidate);
        if !resolved.starts_with(&prepared_root) {
            return Err(CollectorError::SafetyBlock {
                code: "path_escape_refused",
                message: "prepared artifact path escapes workspace prepared directory".to_owned(),
                hint: "reinitialize the workspace state".to_owned(),
            });
        }
        Ok(resolved)
    }

    fn remove_staged_artifacts(&self, sid: &str) {
        let mut name = String::with_capacity(sid.len() + 24);
        for suffix in [".prepared.jsonl", ".prepared.json", ".prepared.report.json"] {
            name.clear();
            name.push_str(sid);
            name.push_str(suffix);
            let target = self.prepared_dir.join(&name);
            if let Ok(meta) = fs::symlink_metadata(&target)
                && !meta.file_type().is_symlink()
            {
                let _ = fs::remove_file(&target);
            }
        }
    }
}

/// Format workspace sessions as a deterministic ASCII table.
#[must_use]
pub fn format_sessions_table(items: &[SessionRecord]) -> String {
    if items.is_empty() {
        return "No matching sessions in workspace.\n".to_owned();
    }
    let headers = [
        "SESSION",
        "AGENT",
        "STATUS",
        "EVENTS",
        "BYTES",
        "OMISSIONS",
        "NOTES",
    ];
    let rows: Vec<[String; 7]> = items
        .iter()
        .map(|item| {
            let omissions_total: usize = item.omission_counts.values().sum();
            let notes = if item.status == SessionStatus::Rejected {
                match &item.reject_reason {
                    Some(reason) => format!("rejected: {reason}"),
                    None => "rejected".to_owned(),
                }
            } else if item.gitleaks_held {
                "MANDATORY GITLEAKS HOLD".to_owned()
            } else if !item.hold_reasons.is_empty() {
                item.hold_reasons.join(", ")
            } else {
                "-".to_owned()
            };
            let notes_trunc: String = notes.chars().take(48).collect();
            [
                item.session_id.clone(),
                item.agent.clone(),
                item.status.as_str().to_owned(),
                item.event_count.to_string(),
                item.prepared_bytes.to_string(),
                omissions_total.to_string(),
                notes_trunc,
            ]
        })
        .collect();
    format_ascii_table(&headers, &rows)
}

/// Format workspace grep matches as a deterministic ASCII table.
#[must_use]
pub fn format_grep_table(matches: &[GrepMatch]) -> String {
    if matches.is_empty() {
        return "No matches in prepared workspace traces.\n".to_owned();
    }
    let headers = ["SESSION", "STATUS", "LINE", "EXCERPT"];
    let rows: Vec<[String; 4]> = matches
        .iter()
        .map(|m| {
            [
                m.session_id.clone(),
                m.status.as_str().to_owned(),
                m.line.to_string(),
                m.excerpt.clone(),
            ]
        })
        .collect();
    format_ascii_table(&headers, &rows)
}

fn format_ascii_table<const N: usize>(headers: &[&str; N], rows: &[[String; N]]) -> String {
    use std::fmt::Write as _;

    let mut widths = [0usize; N];
    for (w, h) in widths.iter_mut().zip(headers.iter()) {
        *w = h.len();
    }
    for row in rows {
        for (w, cell) in widths.iter_mut().zip(row.iter()) {
            *w = (*w).max(cell.len());
        }
    }

    let mut out = String::new();
    for (i, (&h, &w)) in headers.iter().zip(widths.iter()).enumerate() {
        if i > 0 {
            out.push_str("  ");
        }
        let _ = write!(&mut out, "{h:<width$}", width = w);
    }
    out.push('\n');
    for (i, &w) in widths.iter().enumerate() {
        if i > 0 {
            out.push_str("  ");
        }
        for _ in 0..w {
            out.push('-');
        }
    }
    out.push('\n');
    for row in rows {
        for (i, (cell, &w)) in row.iter().zip(widths.iter()).enumerate() {
            if i > 0 {
                out.push_str("  ");
            }
            let _ = write!(&mut out, "{cell:<width$}", width = w);
        }
        out.push('\n');
    }
    out
}

fn create_private_dir(dir: &Path) -> Result<(), CollectorError> {
    if dir.as_os_str().is_empty() || dir.exists() {
        return Ok(());
    }
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    builder.mode(0o700);
    builder.create(dir).map_err(|e| CollectorError::io(dir, e))
}

fn read_regular_file(path: &Path) -> Result<Vec<u8>, CollectorError> {
    let meta = fs::symlink_metadata(path).map_err(|e| CollectorError::io(path, e))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(CollectorError::SafetyBlock {
            code: "symlink_refused",
            message: format!("refusing symlink or non-regular file: {}", path.display()),
            hint: "workspace files must be regular files".to_owned(),
        });
    }
    fs::read(path).map_err(|e| CollectorError::io(path, e))
}

fn source_fingerprint(source_path: &Path) -> Result<(String, u128, u64), CollectorError> {
    let data = read_regular_file(source_path)?;
    let meta = fs::metadata(source_path).map_err(|e| CollectorError::io(source_path, e))?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Ok((sha256_hex(&data), mtime_ns, meta.len()))
}

fn build_excerpt(line: &str, match_start: usize, match_end: usize) -> String {
    let mut start = match_start.saturating_sub(32).min(line.len());
    while start > 0 && !line.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (match_end + 32).min(line.len());
    while end < line.len() && !line.is_char_boundary(end) {
        end += 1;
    }
    let mut out = String::new();
    if start > 0 {
        out.push_str("...");
    }
    out.push_str(&line[start..end]);
    if end < line.len() {
        out.push_str("...");
    }
    out
}

fn slugify(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches(['.', '-']).to_owned()
}

fn slugify_or(raw: &str, fallback: &str) -> String {
    let s = slugify(raw);
    if s.is_empty() { fallback.to_owned() } else { s }
}

fn sha256_hex(bytes: &[u8]) -> String {
    crate::fs_util::sha256_hex(bytes)
}

#[cold]
fn archive_rejected_in_workspace_err(archive_sha256: &str, session_id: &str) -> CollectorError {
    CollectorError::SafetyBlock {
        code: "archive_rejected_in_workspace",
        message: format!(
            "delivery blocked: archive `{archive_sha256}` matches rejected workspace session `{session_id}`"
        ),
        hint: "rejected sessions are permanently blocked from submission and dry-run delivery"
            .to_owned(),
    }
}

#[cold]
fn mandatory_gitleaks_hold_err(archive_sha256: &str, session_id: &str) -> CollectorError {
    CollectorError::SafetyBlock {
        code: "mandatory_gitleaks_hold_active",
        message: format!(
            "delivery blocked: archive `{archive_sha256}` has an active mandatory Gitleaks hold in session `{session_id}` (cannot be overridden)"
        ),
        hint: "redact the flagged secret and re-prepare a clean archive".to_owned(),
    }
}

#[cold]
fn archive_held_for_review_err(
    archive_sha256: &str,
    rec: &SessionRecord,
    workspace_root: &Path,
) -> CollectorError {
    let reasons = if rec.hold_reasons.is_empty() {
        "human review required".to_owned()
    } else {
        rec.hold_reasons.join("; ")
    };
    CollectorError::SafetyBlock {
        code: "archive_held_for_review",
        message: format!(
            "delivery blocked: archive `{archive_sha256}` is held for human review in session `{}` ({reasons})",
            rec.session_id
        ),
        hint: format!(
            "inspect with `trace-collector review {} --workspace {}` and explicitly approve this exact archive with `trace-collector workspace approve {} --archive-sha256 {archive_sha256} --workspace {}`",
            rec.session_id,
            workspace_root.display(),
            rec.session_id,
            workspace_root.display()
        ),
    }
}

fn now_iso8601_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (UTC proleptic Gregorian).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}
