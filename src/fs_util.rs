//! Shared filesystem, hashing, URL redaction, and executable-lookup utilities.

use crate::error::CollectorError;
use sha2::{Digest, Sha256};
use std::env;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// Compute lowercase 64-character hex SHA-256 of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Resolve an executable name against `PATH` if it is a bare filename.
#[must_use]
pub fn resolve_executable(candidate: &Path) -> PathBuf {
    if candidate.is_absolute() || candidate.components().count() > 1 {
        return candidate.to_path_buf();
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let full = dir.join(candidate);
            if full.is_file() {
                return full;
            }
        }
    }
    candidate.to_path_buf()
}

/// Atomically write a private file created directly with mode `0600` on Unix
/// (eliminating the `0644 -> chmod 0600` TOCTOU window).
///
/// # Errors
/// Returns [`CollectorError::Io`] on filesystem failure.
pub fn write_atomic_private_bytes(dest: &Path, bytes: &[u8]) -> Result<(), CollectorError> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| CollectorError::io(parent, e))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }

    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("private");
    let tmp = dest.with_file_name(format!(".{file_name}.{}.tmp", uuid::Uuid::new_v4()));

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }

    let write_res = (|| -> std::io::Result<()> {
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(CollectorError::io(&tmp, err));
    }

    if let Err(err) = fs::rename(&tmp, dest) {
        let _ = fs::remove_file(&tmp);
        return Err(CollectorError::io(dest, err));
    }
    Ok(())
}

/// Strip query strings (`?...`) and fragments (`#...`) from a URL so presigned
/// signatures or tokens can never leak into error messages, logs, or state files.
#[must_use]
pub fn sanitize_url_for_display(raw_url: &str) -> String {
    let no_frag = raw_url.split('#').next().unwrap_or(raw_url);
    let no_query = no_frag.split('?').next().unwrap_or(no_frag);
    no_query.to_owned()
}

/// Validate that a presigned upload URL uses `https://` (allowing `http://127.0.0.1`
/// and `http://localhost` for local development and tests).
///
/// # Errors
/// Returns [`CollectorError::SafetyBlock`] if the URL uses plaintext HTTP to a
/// non-loopback host.
pub fn validate_presigned_url_scheme(url: &str) -> Result<(), CollectorError> {
    let lower = url.to_ascii_lowercase();
    if lower.starts_with("https://")
        || lower.starts_with("http://127.0.0.1")
        || lower.starts_with("http://localhost")
        || lower.starts_with("http://[::1]")
    {
        return Ok(());
    }
    Err(CollectorError::SafetyBlock {
        code: "insecure_presigned_url",
        message: format!(
            "refusing non-HTTPS presigned upload URL: {}",
            sanitize_url_for_display(url)
        ),
        hint: "presigned upload URLs must use https:// (http:// is allowed only for loopback dev/tests)"
            .to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_url_strips_query_and_fragment() {
        let signed = "https://acct.r2.cloudflarestorage.com/u/123/part?X-Amz-Signature=deadbeef&X-Amz-Credential=secret#frag";
        let clean = sanitize_url_for_display(signed);
        assert_eq!(clean, "https://acct.r2.cloudflarestorage.com/u/123/part");
        assert!(!clean.contains("X-Amz-Signature"));
        assert!(!clean.contains("deadbeef"));
    }

    #[test]
    fn presigned_url_scheme_rejects_remote_http() {
        assert!(validate_presigned_url_scheme("https://example.com/upload").is_ok());
        assert!(validate_presigned_url_scheme("http://127.0.0.1:8787/upload").is_ok());
        assert!(validate_presigned_url_scheme("http://localhost:8787/upload").is_ok());
        assert!(validate_presigned_url_scheme("http://remote.example.com/upload").is_err());
    }
}
