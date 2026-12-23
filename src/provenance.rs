//! Folder-scoped `allow_roots` and `.gitignore`/`.tcignore` provenance checks.
//!
//! Uses ripgrep's `ignore` crate for `.gitignore` and `.tcignore` matching.
//! Per Trace Collective policy, path-based ignore matching is **best-effort** and
//! never claims complete ignored-file coverage (e.g., shell pipelines or indirect
//! reads can still surface ignored content, which is why mandatory Gitleaks and
//! offline PII/secret redaction always run on outbound bytes).

use crate::error::CollectorError;
use ignore::gitignore::{Gitignore, GitignoreBuilder};
use std::fs;
use std::path::{Path, PathBuf};

/// Validated, canonicalized set of allowed project root directories and their
/// compiled `.gitignore` / `.tcignore` matchers.
#[derive(Debug)]
pub struct AllowRoots {
    roots: Vec<RootEntry>,
}

#[derive(Debug)]
struct RootEntry {
    canonical: PathBuf,
    gitignore: Option<Gitignore>,
    tcignore: Option<Gitignore>,
}

impl AllowRoots {
    /// Build `AllowRoots` from one or more user-supplied directories.
    ///
    /// # Errors
    /// Returns [`CollectorError::InvalidInput`] if `roots` is empty or any path
    /// does not exist or is not a directory.
    pub fn try_new(roots: &[PathBuf]) -> Result<Self, CollectorError> {
        if roots.is_empty() {
            return Err(CollectorError::InvalidInput {
                message: "at least one --allow-root directory is required".to_owned(),
                hint: "pass --allow-root <project-dir> to scope discovery and preparation"
                    .to_owned(),
            });
        }

        let mut entries = Vec::with_capacity(roots.len());
        for root in roots {
            let canonical = fs::canonicalize(root).map_err(|_| CollectorError::InvalidInput {
                message: format!("--allow-root does not exist: {}", root.display()),
                hint: "pass an existing directory path to --allow-root <dir>".to_owned(),
            })?;
            if !canonical.is_dir() {
                return Err(CollectorError::InvalidInput {
                    message: format!("--allow-root is not a directory: {}", root.display()),
                    hint: "pass a directory path (not a file) to --allow-root <dir>".to_owned(),
                });
            }
            let gitignore = load_ignore_file(&canonical, ".gitignore");
            let tcignore = load_ignore_file(&canonical, ".tcignore");
            entries.push(RootEntry {
                canonical,
                gitignore,
                tcignore,
            });
        }
        entries.sort_by(|a, b| a.canonical.cmp(&b.canonical));
        entries.dedup_by(|a, b| a.canonical == b.canonical);

        Ok(Self { roots: entries })
    }

    /// Return the canonicalized root paths.
    #[must_use]
    pub fn paths(&self) -> Vec<&Path> {
        self.roots.iter().map(|r| r.canonical.as_path()).collect()
    }

    /// Return `true` if `candidate` resolves inside one of the allowed roots.
    ///
    /// Local `file://` URIs (`file:///...`, `file://localhost/...`) are
    /// normalized before checking; non-`file` schemes, remote hosts, malformed
    /// percent-escapes, and NUL bytes fail closed (`false`).
    ///
    /// For existing paths, canonicalizes symlinks so symlink escapes are rejected.
    /// For non-existent paths (e.g., historical tool-call paths from another machine
    /// or deleted files), normalizes lexical `..` segments and checks prefix against
    /// each canonical root.
    #[must_use]
    pub fn contains(&self, candidate: &Path) -> bool {
        if candidate.as_os_str().as_encoded_bytes().contains(&0) {
            return false;
        }
        let owned;
        let path = if let Some(s) = candidate.to_str()
            && has_uri_scheme(s.trim())
        {
            let Some(local) = normalize_local_file_uri(s) else {
                return false;
            };
            owned = local;
            owned.as_path()
        } else {
            candidate
        };
        let normalized = resolve_best_effort(path);
        self.roots
            .iter()
            .any(|root| normalized.starts_with(&root.canonical))
    }

    /// Return `true` if `candidate` matches a `.gitignore` or `.tcignore` rule
    /// under its containing allow-root, or matches a sensitive default pattern
    /// (`.env`, `.env.*`, `*.pem`, `*.key`, `id_rsa`, `id_ed25519`).
    #[must_use]
    pub fn is_ignored(&self, candidate: &Path, base_cwd: Option<&Path>) -> bool {
        let owned_candidate = candidate.to_str().and_then(normalize_local_file_uri);
        let candidate = owned_candidate.as_deref().unwrap_or(candidate);
        let owned_cwd = base_cwd.and_then(|cwd| cwd.to_str().and_then(normalize_local_file_uri));
        let base_cwd = owned_cwd.as_deref().or(base_cwd);

        let resolved = if candidate.is_absolute() {
            resolve_best_effort(candidate)
        } else if let Some(cwd) = base_cwd {
            resolve_best_effort(&cwd.join(candidate))
        } else {
            normalize_lexical(candidate)
        };

        // Check ignore rules in the matching root (or all roots for relative paths).
        for root in &self.roots {
            let check_path = if resolved.starts_with(&root.canonical) {
                resolved.clone()
            } else if !candidate.is_absolute() {
                root.canonical.join(normalize_lexical(candidate))
            } else {
                continue;
            };

            let is_dir = check_path.is_dir();
            if let Some(gi) = &root.tcignore
                && gi
                    .matched_path_or_any_parents(&check_path, is_dir)
                    .is_ignore()
            {
                return true;
            }
            if let Some(gi) = &root.gitignore
                && gi
                    .matched_path_or_any_parents(&check_path, is_dir)
                    .is_ignore()
            {
                return true;
            }
        }

        // Defense-in-depth baseline for common secret-bearing filenames even if
        // a repo forgot to list them in .gitignore.
        if let Some(name) = resolved.file_name().and_then(|n| n.to_str()) {
            let lower = name.to_ascii_lowercase();
            if lower == ".env"
                || lower.starts_with(".env.")
                || lower.ends_with(".pem")
                || lower.ends_with(".key")
                || lower == "id_rsa"
                || lower == "id_ed25519"
                || lower == "credentials.json"
            {
                return true;
            }
        }

        false
    }
}

fn load_ignore_file(root: &Path, filename: &str) -> Option<Gitignore> {
    let path = root.join(filename);
    if !path.is_file() {
        return None;
    }
    let mut builder = GitignoreBuilder::new(root);
    let _ = builder.add(&path);
    builder.build().ok()
}

fn resolve_best_effort(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    // Walk up until we find an existing ancestor to canonicalize, then re-append tail.
    let normalized = normalize_lexical(path);
    let mut ancestor = normalized.as_path();
    let mut tail = Vec::new();
    while !ancestor.exists() {
        let Some(name) = ancestor.file_name() else {
            return normalized;
        };
        tail.push(name.to_os_string());
        let Some(parent) = ancestor.parent() else {
            return normalized;
        };
        ancestor = parent;
    }
    if let Ok(mut canon) = fs::canonicalize(ancestor) {
        for part in tail.into_iter().rev() {
            canon.push(part);
        }
        canon
    } else {
        normalized
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Return `true` if `s` starts with an RFC 3986 `<scheme>://` prefix.
#[must_use]
fn has_uri_scheme(s: &str) -> bool {
    let Some(idx) = s.find("://") else {
        return false;
    };
    if idx == 0 {
        return false;
    }
    let scheme = &s.as_bytes()[..idx];
    scheme[0].is_ascii_alphabetic()
        && scheme
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

/// Normalize a local `file://` URI (`file:///...` or `file://localhost/...`)
/// into a local filesystem [`PathBuf`].
///
/// - Accepts ASCII case-insensitive `file://` scheme and `localhost` authority.
/// - Strictly percent-decodes `%XX` sequences into valid UTF-8.
/// - Rejects (returns `None`):
///   - Non-`file` schemes (e.g. `https://...`, `ssh://...`, `vscode-remote://...`)
///   - Non-local hosts (e.g. `file://remote-host/...`, `file://127.0.0.1/...`)
///   - Four-slash UNC paths (`file:////host/share`) or `file://localhost//...`
///   - Unencoded `?` query or `#` fragment suffixes
///   - Malformed percent escapes (e.g. `%2`, `%ZZ`)
///   - Raw or percent-encoded NUL bytes (`\0` / `%00`) or invalid UTF-8
#[must_use]
pub fn normalize_local_file_uri(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.as_bytes().contains(&0) {
        return None;
    }
    let rest = strip_prefix_ignore_ascii_case(trimmed, "file://")?;
    if rest.contains('?') || rest.contains('#') {
        return None;
    }

    let path_part = if let Some(after_host) = strip_prefix_ignore_ascii_case(rest, "localhost/") {
        if after_host.starts_with('/') {
            return None;
        }
        format!("/{after_host}")
    } else if rest.starts_with('/') && !rest.starts_with("//") {
        rest.to_owned()
    } else {
        // Reject remote hosts (e.g. `file://remote-host/path`), empty paths,
        // `file://localhost` without path, and UNC `file:////host/share`.
        return None;
    };

    let decoded = percent_decode_utf8_no_nul(&path_part)?;
    if !decoded.starts_with('/') {
        return None;
    }
    let normalized = decoded.trim_end_matches('/');
    if normalized.is_empty() {
        Some(PathBuf::from("/"))
    } else {
        Some(PathBuf::from(normalized))
    }
}

/// Normalize a workspace path string for `--allow-root` checks and discovery:
///
/// - Valid local `file://` URIs (`file:///...`, `file://localhost/...`) are
///   normalized to their decoded local filesystem path.
/// - Non-local or malformed URIs (e.g. `file://remote-host/...`, `https://...`,
///   `file:///...%00`) are preserved verbatim as a [`PathBuf`] (never silently
///   dropped) so downstream [`AllowRoots::contains`] checks fail closed.
/// - Plain filesystem paths are returned as `PathBuf::from(trimmed)`.
#[must_use]
pub fn normalize_workspace_path_for_check(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if let Some(local) = normalize_local_file_uri(trimmed) {
        local
    } else {
        PathBuf::from(trimmed)
    }
}

/// Return `true` if `path` carries a URI scheme that did not normalize to a
/// valid local `file://` path (e.g. remote host, non-`file` scheme, or invalid
/// percent-encoding/NUL).
#[must_use]
pub fn is_non_local_or_invalid_uri(path: &Path) -> bool {
    let Some(s) = path.to_str() else {
        return false;
    };
    let trimmed = s.trim();
    has_uri_scheme(trimmed) && normalize_local_file_uri(trimmed).is_none()
}

fn percent_decode_utf8_no_nul(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = hex_nibble(bytes[i + 1])?;
            let lo = hex_nibble(bytes[i + 2])?;
            i += 3;
            (hi << 4) | lo
        } else {
            let raw = bytes[i];
            i += 1;
            raw
        };
        if b == 0 {
            return None;
        }
        out.push(b);
    }
    String::from_utf8(out).ok()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn allow_roots_enforces_containment_and_ignores() {
        let dir = tempdir().expect("create tempdir");
        let root = dir.path().join("project");
        let outside = dir.path().join("outside");
        fs::create_dir_all(&root).expect("create project dir");
        fs::create_dir_all(&outside).expect("create outside dir");
        fs::write(root.join(".gitignore"), "secrets/\n*.local.toml\n").expect("write .gitignore");
        fs::write(root.join(".tcignore"), "private_notes.md\n").expect("write .tcignore");

        let allow = AllowRoots::try_new(std::slice::from_ref(&root)).expect("build allow roots");
        assert!(allow.contains(&root.join("src/main.rs")));
        assert!(!allow.contains(&outside.join("leak.txt")));
        assert!(!allow.contains(&root.join("../outside/leak.txt")));

        assert!(allow.is_ignored(&root.join("secrets/key.txt"), Some(&root)));
        assert!(allow.is_ignored(&root.join("config.local.toml"), Some(&root)));
        assert!(allow.is_ignored(&root.join("private_notes.md"), Some(&root)));
        assert!(allow.is_ignored(Path::new(".env.production"), Some(&root)));
        assert!(!allow.is_ignored(&root.join("src/main.rs"), Some(&root)));
    }

    #[test]
    fn file_uri_normalization_accepts_local_and_rejects_remote_or_malformed() {
        let dir = tempdir().expect("create tempdir");
        let allowed = dir.path().join("allowed").join("repo");
        let sub_space = allowed.join("sub dir");
        let outside = dir.path().join("outside").join("repo");
        fs::create_dir_all(&sub_space).expect("create sub dir");
        fs::create_dir_all(&outside).expect("create outside dir");
        fs::write(allowed.join(".tcignore"), "secret.txt\n").expect("write .tcignore");

        let allow = AllowRoots::try_new(std::slice::from_ref(&allowed)).expect("build allow roots");

        // Local file:///... and file://localhost/... inside --allow-root are accepted.
        let allowed_uri = format!("file://{}", allowed.display());
        let allowed_localhost = format!("file://localhost{}", allowed.display());
        let allowed_trailing = format!("file://{}/", allowed.display());
        let allowed_upper = format!("FILE://LOCALHOST{}", allowed.display());
        let allowed_sub_encoded = format!("file://{}/sub%20dir", allowed.display());
        assert_eq!(
            normalize_local_file_uri(&allowed_uri),
            Some(allowed.clone())
        );
        assert_eq!(
            normalize_local_file_uri(&allowed_localhost),
            Some(allowed.clone())
        );
        assert_eq!(
            normalize_local_file_uri(&allowed_trailing),
            Some(allowed.clone())
        );
        assert_eq!(
            normalize_local_file_uri(&allowed_upper),
            Some(allowed.clone())
        );
        assert_eq!(
            normalize_local_file_uri(&allowed_sub_encoded),
            Some(sub_space.clone())
        );
        assert!(allow.contains(Path::new(&allowed_uri)));
        assert!(allow.contains(Path::new(&allowed_localhost)));
        assert!(allow.contains(Path::new(&allowed_trailing)));
        assert!(allow.contains(Path::new(&allowed_upper)));
        assert!(allow.contains(Path::new(&allowed_sub_encoded)));
        assert!(allow.is_ignored(
            Path::new(&format!("file://{}/secret.txt", allowed.display())),
            None
        ));

        // Outside local file:///... URI is rejected fail-closed.
        let outside_uri = format!("file://{}", outside.display());
        assert!(!allow.contains(Path::new(&outside_uri)));

        // Percent-encoded traversal escaping allow_root is rejected fail-closed.
        let traversal_uri = format!("file://{}/%2e%2e/%2e%2e/outside/repo", allowed.display());
        let slash_traversal_uri = format!("file://{}/..%2F..%2Foutside/repo", allowed.display());
        assert!(!allow.contains(Path::new(&traversal_uri)));
        assert!(!allow.contains(Path::new(&slash_traversal_uri)));

        // Remote hosts, non-file schemes, UNC, query/fragment, malformed escapes,
        // and NUL bytes MUST fail closed.
        let rejected_uris = [
            format!("file://remote-host{}", allowed.display()),
            format!("file://evil.example{}", allowed.display()),
            format!("file://127.0.0.1{}", allowed.display()),
            format!("file:///{}", allowed.display()),
            format!("file://localhost/{}", allowed.display()),
            format!("https://example.com{}", allowed.display()),
            format!("ssh://remote-host{}", allowed.display()),
            format!("vscode-remote://ssh-remote+box{}", allowed.display()),
            format!("file://{}/sub%00dir", allowed.display()),
            format!("file://{}/sub%2", allowed.display()),
            format!("file://{}/sub%ZZ", allowed.display()),
            format!("file://{}?foo=bar", allowed.display()),
            format!("file://{}#frag", allowed.display()),
            "file://localhost".to_owned(),
            "file://".to_owned(),
        ];
        for uri in &rejected_uris {
            assert_eq!(
                normalize_local_file_uri(uri),
                None,
                "expected URI `{uri}` to be rejected"
            );
            assert!(
                !allow.contains(Path::new(uri)),
                "expected AllowRoots::contains to fail closed for `{uri}`"
            );
            assert!(
                is_non_local_or_invalid_uri(Path::new(uri)),
                "expected `{uri}` to be flagged as non-local or invalid URI"
            );
        }
    }
}
