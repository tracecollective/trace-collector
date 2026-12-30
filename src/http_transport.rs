//! Streaming HTTP transport abstraction and private-file helpers shared by
//! Trace Collective (`upload_tc`) and Hugging Face (`upload_hf`) delivery adapters.

use crate::error::CollectorError;
use async_trait::async_trait;
use bytes::Bytes;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs;
use std::io::SeekFrom;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio_util::io::ReaderStream;

/// HTTP methods used by Trace Collective and Hugging Face delivery adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpMethod {
    Get,
    Post,
    Put,
}

impl HttpMethod {
    /// Return the uppercase HTTP verb.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
        }
    }
}

/// Outbound HTTP request body supporting zero-copy byte buffers and streaming file slices.
#[derive(Debug, Clone)]
pub enum HttpBody {
    Empty,
    Bytes(Bytes),
    /// Stream `[offset .. offset + len)` directly from `path` without buffering in RAM.
    FileSlice {
        path: PathBuf,
        offset: u64,
        len: u64,
    },
    /// Stream a multipart/related body: `prefix` bytes, then the entire `file_path`, then `suffix` bytes.
    MultipartFile {
        prefix: Bytes,
        file_path: PathBuf,
        file_len: u64,
        suffix: Bytes,
    },
}

impl HttpBody {
    /// Materialize the body bytes in memory (used by mock transports in tests).
    ///
    /// # Errors
    /// Returns [`CollectorError::Io`] if a referenced file cannot be read.
    pub fn materialize_bytes(&self) -> Result<Vec<u8>, CollectorError> {
        match self {
            Self::Empty => Ok(Vec::new()),
            Self::Bytes(b) => Ok(b.to_vec()),
            Self::FileSlice { path, offset, len } => {
                use std::io::{Read, Seek};
                let mut file = fs::File::open(path).map_err(|e| CollectorError::io(path, e))?;
                file.seek(SeekFrom::Start(*offset))
                    .map_err(|e| CollectorError::io(path, e))?;
                let mut buf = vec![0u8; *len as usize];
                file.read_exact(&mut buf)
                    .map_err(|e| CollectorError::io(path, e))?;
                Ok(buf)
            }
            Self::MultipartFile {
                prefix,
                file_path,
                file_len: _,
                suffix,
            } => {
                let file_bytes =
                    fs::read(file_path).map_err(|e| CollectorError::io(file_path, e))?;
                let mut out = Vec::with_capacity(prefix.len() + file_bytes.len() + suffix.len());
                out.extend_from_slice(prefix);
                out.extend_from_slice(&file_bytes);
                out.extend_from_slice(suffix);
                Ok(out)
            }
        }
    }
}

/// Transport-level HTTP request.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: HttpMethod,
    pub url: String,
    pub headers: BTreeMap<String, String>,
    pub body: HttpBody,
}

impl HttpRequest {
    /// Case-insensitive header lookup.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Transport-level HTTP response.
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Case-insensitive header lookup.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Return response body decoded as lossy UTF-8 for diagnostics.
    #[must_use]
    pub fn body_text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

/// Async HTTP transport trait enabling deterministic mock-HTTP testing without real network calls.
#[async_trait]
pub trait HttpTransport: Send + Sync + std::fmt::Debug {
    /// Execute a single HTTP request and return its response.
    ///
    /// # Errors
    /// Returns [`CollectorError::Network`] on transport/connection failure or [`CollectorError::Io`]
    /// if a streaming body file cannot be read.
    async fn send(&self, request: HttpRequest) -> Result<HttpResponse, CollectorError>;
}

/// Production streaming HTTP transport backed by `reqwest::Client`.
#[derive(Debug, Clone)]
pub struct ReqwestTransport {
    client: reqwest::Client,
}

impl ReqwestTransport {
    /// Build a new `reqwest`-backed transport with sensible connect/request timeouts.
    ///
    /// # Errors
    /// Returns [`CollectorError::Network`] if the TLS/HTTP client fails to initialize.
    pub fn try_new() -> Result<Self, CollectorError> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .timeout(Duration::from_secs(300))
            .user_agent(concat!("trace-collector/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| CollectorError::Network {
                code: "http_client_init_failed",
                message: format!("failed to initialize HTTP client: {e}"),
                hint: "check local TLS certificates and network configuration".to_owned(),
            })?;
        Ok(Self { client })
    }
}

#[async_trait]
impl HttpTransport for ReqwestTransport {
    async fn send(&self, request: HttpRequest) -> Result<HttpResponse, CollectorError> {
        let method = match request.method {
            HttpMethod::Get => reqwest::Method::GET,
            HttpMethod::Post => reqwest::Method::POST,
            HttpMethod::Put => reqwest::Method::PUT,
        };

        let mut header_map = HeaderMap::new();
        for (k, v) in &request.headers {
            let name =
                HeaderName::from_bytes(k.as_bytes()).map_err(|e| CollectorError::InvalidInput {
                    message: format!("invalid HTTP header name `{k}`: {e}"),
                    hint: "check header formatting".to_owned(),
                })?;
            let val = HeaderValue::from_str(v).map_err(|e| CollectorError::InvalidInput {
                message: format!("invalid HTTP header value for `{k}`: {e}"),
                hint: "check header value formatting".to_owned(),
            })?;
            header_map.insert(name, val);
        }

        let mut builder = self
            .client
            .request(method, &request.url)
            .headers(header_map);

        match request.body {
            HttpBody::Empty => {}
            HttpBody::Bytes(b) => {
                builder = builder.body(b);
            }
            HttpBody::FileSlice { path, offset, len } => {
                let mut file = tokio::fs::File::open(&path)
                    .await
                    .map_err(|e| CollectorError::io(&path, e))?;
                file.seek(SeekFrom::Start(offset))
                    .await
                    .map_err(|e| CollectorError::io(&path, e))?;
                let limited = file.take(len);
                let stream = ReaderStream::with_capacity(limited, 64 * 1024);
                builder = builder.body(reqwest::Body::wrap_stream(stream));
            }
            HttpBody::MultipartFile {
                prefix,
                file_path,
                file_len: _,
                suffix,
            } => {
                let file = tokio::fs::File::open(&file_path)
                    .await
                    .map_err(|e| CollectorError::io(&file_path, e))?;
                let file_reader = AsyncReadExt::chain(std::io::Cursor::new(prefix), file)
                    .chain(std::io::Cursor::new(suffix));
                let stream = ReaderStream::with_capacity(file_reader, 64 * 1024);
                builder = builder.body(reqwest::Body::wrap_stream(stream));
            }
        }

        let safe_url = crate::fs_util::sanitize_url_for_display(&request.url);
        let resp = builder.send().await.map_err(|e| CollectorError::Network {
            code: "http_request_failed",
            message: format!("HTTP request to {safe_url} failed: {}", e.without_url()),
            hint: "check connectivity and retry; multipart uploads resume automatically".to_owned(),
        })?;

        let status = resp.status().as_u16();
        let resp_headers: BTreeMap<String, String> = resp
            .headers()
            .iter()
            .filter_map(|(k, v)| {
                let val = v.to_str().ok()?;
                Some((k.as_str().to_ascii_lowercase(), val.to_owned()))
            })
            .collect();
        let body = resp
            .bytes()
            .await
            .map_err(|e| CollectorError::Network {
                code: "http_response_read_failed",
                message: format!(
                    "failed reading HTTP response body from {safe_url}: {}",
                    e.without_url()
                ),
                hint: "retry the request".to_owned(),
            })?
            .to_vec();

        Ok(HttpResponse {
            status,
            headers: resp_headers,
            body,
        })
    }
}

/// Read a private credential token file, enforcing non-symlink, regular file, and
/// Unix `0600` (no group/other access) permissions.
///
/// # Errors
/// - [`CollectorError::SafetyBlock`] if the path is a symlink, not a regular file, or has
///   group/other permissions enabled.
/// - [`CollectorError::InvalidInput`] if the token file is empty.
/// - [`CollectorError::Io`] if reading metadata or file content fails.
pub fn read_private_token_file(path: &Path, label: &str) -> Result<String, CollectorError> {
    let meta = fs::symlink_metadata(path).map_err(|e| CollectorError::io(path, e))?;
    if meta.file_type().is_symlink() {
        return Err(CollectorError::SafetyBlock {
            code: "token_file_is_symlink",
            message: format!(
                "{label} token file must not be a symlink: {}",
                path.display()
            ),
            hint: "provide a regular mode-0600 token file path".to_owned(),
        });
    }
    if !meta.is_file() {
        return Err(CollectorError::SafetyBlock {
            code: "token_file_not_regular",
            message: format!(
                "{label} token path is not a regular file: {}",
                path.display()
            ),
            hint: "provide a regular mode-0600 token file path".to_owned(),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            return Err(CollectorError::SafetyBlock {
                code: "token_file_permissions_too_open",
                message: format!(
                    "{label} token file `{}` has mode {mode:04o}; must be 0600 (no group/other access)",
                    path.display()
                ),
                hint: format!("run `chmod 600 {}` before retrying", path.display()),
            });
        }
    }
    let raw = fs::read_to_string(path).map_err(|e| CollectorError::io(path, e))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CollectorError::InvalidInput {
            message: format!("{label} token file is empty: {}", path.display()),
            hint: "write a valid bearer token into the token file".to_owned(),
        });
    }
    Ok(trimmed.to_owned())
}

/// Atomically write a JSON file with private `0600` permissions (never leaving a partial file).
///
/// # Errors
/// Returns [`CollectorError::Io`] or [`CollectorError::Json`] on failure.
pub fn write_atomic_private_json<T: Serialize>(
    path: &Path,
    value: &T,
) -> Result<(), CollectorError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| CollectorError::io(parent, e))?;
    }
    let bytes = serde_json::to_vec_pretty(value)?;
    let tmp_name = format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("state"),
        uuid::Uuid::new_v4()
    );
    let tmp_path = path.with_file_name(tmp_name);

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)
            .map_err(|e| CollectorError::io(&tmp_path, e))?;
        f.write_all(&bytes)
            .map_err(|e| CollectorError::io(&tmp_path, e))?;
        f.sync_all().map_err(|e| CollectorError::io(&tmp_path, e))?;
    }
    #[cfg(not(unix))]
    {
        fs::write(&tmp_path, &bytes).map_err(|e| CollectorError::io(&tmp_path, e))?;
    }

    fs::rename(&tmp_path, path).map_err(|e| CollectorError::io(path, e))?;
    Ok(())
}
