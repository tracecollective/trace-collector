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
    /// For existing paths, canonicalizes symlinks so symlink escapes are rejected.
    /// For non-existent paths (e.g., historical tool-call paths from another machine
    /// or deleted files), normalizes lexical `..` segments and checks prefix against
    /// each canonical root.
    #[must_use]
    pub fn contains(&self, candidate: &Path) -> bool {
        let normalized = resolve_best_effort(candidate);
        self.roots
            .iter()
            .any(|root| normalized.starts_with(&root.canonical))
    }

    /// Return `true` if `candidate` matches a `.gitignore` or `.tcignore` rule
    /// under its containing allow-root, or matches a sensitive default pattern
    /// (`.env`, `.env.*`, `*.pem`, `*.key`, `id_rsa`, `id_ed25519`).
    #[must_use]
    pub fn is_ignored(&self, candidate: &Path, base_cwd: Option<&Path>) -> bool {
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
}
