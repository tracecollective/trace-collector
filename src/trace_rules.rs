//! Full Rust port of `nekomimi-llc/egemma-pii-secrets/trace_rules.py` plus
//! targeted numeric-PII rules (closing unformatted phone misses in escaped JSON)
//! and `locked` credential provenance support.
//!
//! Notice: Rust's `regex` crate does not support lookahead/lookbehind, so every
//! boundary check from Python's `trace_rules.py` is implemented explicitly with
//! zero-allocation UTF-8 boundary helpers — giving linear-time O(n) safety against
//! ReDoS on untrusted traces.

use crate::detector::{Span, SpanLabel};
use base64::Engine as _;
use regex::Regex;
use std::net::Ipv6Addr;
use std::str::FromStr;
use std::sync::OnceLock;

const SKIP_USERS: &[&str] = &[
    "Shared", "runner", "nixbld", "root", "git", "admin", "debian", "ubuntu", "nixos", "postgres",
    "ec2-user", "core", "ipmi", "nobody", "www-data",
];

struct Rules {
    ipv4: Regex,
    ipv6: Regex,
    home: Regex,
    login: Regex,
    slot: Regex,
    uri_cred: Regex,
    conn: Regex,
    curl_u: Regex,
    bearer: Regex,
    basic: Regex,
    ref_val: Regex,
    masked_hint: Regex,
    pem_private: Regex,
    raw_prefix: Regex,
    db_uri: Regex,
    b64_run: Regex,
    data_uri_prefix: Regex,
    known_prefix: Regex,
    jwt: Regex,
    email: Regex,
    ssn: Regex,
    formatted_phone: Regex,
    phone_slot_unformatted: Regex,
    veto_data_uri: Regex,
    veto_ssh_pub: Regex,
    veto_public_pem: Regex,
    veto_integrity: Regex,
    veto_named_hash: Regex,
    veto_stripe_pk: Regex,
    veto_uuid: Regex,
    veto_bare_hex_digest: Regex,
}

fn rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(|| {
        let c = |pat: &str| Regex::new(pat).expect("static trace_rules regex is valid");
        Rules {
            ipv4: c(r"\b(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}\b"),
            ipv6: c(r"[0-9a-fA-F:]*:[0-9a-fA-F:]*:[0-9a-fA-F:]*"),
            home: c(r"(?:/Users/|/home/|[Cc]:\\?Users\\?)([A-Za-z0-9._-]+)"),
            login: c(r"([a-z_][a-z0-9_.-]{0,31})@((?:\d{1,3}(?:\.\d{1,3}){3}|\[[0-9a-fA-F:]+\]|[A-Za-z][A-Za-z0-9-]*))"),
            slot: c(r#"(?i)(?:\\*["'])?\b([A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|PASSWD|PWD|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|AUTH|AUTHORIZATION|COOKIE))\b(?:\\*["'])?\s*[:=]\s*(?:\\*["'])?([^\s"',}\]\\]{1,200})"#),
            uri_cred: c(r#"\b[a-z][a-z0-9+.-]*://[^/\s:@'"]+:([^@\s/'"]+)@"#),
            conn: c(r#"\b[a-z][a-z0-9+.-]*://[^/\s:@'"]+:[^@\s/'"]+@[^\s'"<>`]+"#),
            curl_u: c(r#"(?:\s-u|--user)\s+['"]?[^:\s'"]+:([^\s'"]+)"#),
            bearer: c(r"(?i)\b(?:bearer|token)\s+([A-Za-z0-9._~+/=-]{16,})"),
            basic: c(r#"(?i)\bauthorization:\s*basic\s+([^\s"',;]+)"#),
            ref_val: c(r"^(?:\$\{?\w+\}?|process\.env\.\w+|os\.environ.*|<[^>]*>?|None|null|true|false|\*+|\.\.\.|\$\{\{.*|\{\{.*|(?:vault|env|ssm|secret|secrets|op|aws-sm|gcp-sm|keyvault):\S+|.*\w\(.*|(?i:settings|config|cfg|conf|env|os|process|vault|session|self|this|ctx|request|secrets|app|params|args|opts|options)\.[\w.]+)$"),
            masked_hint: c(r"[xX*•]{4,}|\.{3}"),
            pem_private: c(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?:(?:\\n|\\r|\s)*[A-Za-z0-9+/=]{16,})+(?:(?:\\n|\\r|\s)*[A-Za-z0-9+/=]{1,15})?(?:(?:\\n|\\r|\s)*-----END [A-Z0-9 ]*PRIVATE KEY-----)?"),
            raw_prefix: c(r"(?:sk-ant-|sk-proj-|sk_live_|sk_test_|rk_live_|rk_test_|ghp_|gho_|ghs_|ghu_|github_pat_|glpat-|xox[abpr]-|hf_|npm_|dop_v1_|pplx-|nvapi-|xai-|AKIA[0-9A-Z]{4}|ASIA[0-9A-Z]{4}|AIza)[A-Za-z0-9._-]{8,}"),
            db_uri: c(r#"(?i)\b(?:jdbc:[a-z0-9]+:(?://)?|(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?|sqlserver|mssql|clickhouse|cassandra|cockroachdb|oracle)://)[^\s'"<>`]+"#),
            b64_run: c(r"[A-Za-z0-9+/_-]{20,}={0,2}"),
            data_uri_prefix: c(r"data:[\w/+.-]+;base64,$"),
            known_prefix: c(r"\b(?:sk-ant-|sk-proj-|sk_live_|sk_test_|rk_live_|sk-|sk_|ghp_|gho_|ghs_|github_pat_|glpat-|xox[abpr]-|AKIA[0-9A-Z]{12}|hf_|AIza|npm_|SG\.|dop_v1_|pplx-|nvapi-|xai-)[A-Za-z0-9._-]{8,}"),
            jwt: c(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
            email: c(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            ssn: c(r"\b\d{3}-\d{2}-\d{4}\b"),
            formatted_phone: c(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
            phone_slot_unformatted: c(r#"(?i)(?:\\*["'])?\b(?:phone|mobile|cell|tel|telephone|fax|phone_number|mobile_number)\b(?:\\*["'])?\s*[:=]\s*(?:\\*["'])?(\+?\d{10,15})\b"#),
            veto_data_uri: c(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+"),
            veto_ssh_pub: c(r"\b(?:ssh-(?:rsa|ed25519|dss)|ecdsa-sha2-nistp\d+|sk-ssh-ed25519@openssh\.com) AAAA[A-Za-z0-9+/=]+"),
            veto_public_pem: c(r"-----BEGIN (?:CERTIFICATE|PUBLIC KEY|RSA PUBLIC KEY|CERTIFICATE REQUEST|X509 CRL)-----[\sA-Za-z0-9+/=]*(?:-----END [A-Z0-9 ]+-----)?"),
            veto_integrity: c(r"\b(?:sha1|sha256|sha384|sha512)[-:][A-Za-z0-9+/=]{20,}"),
            veto_named_hash: c(r"(?i)\b(?:commit|revision|rev|sha|hash|digest) ([0-9a-f]{7,64})\b"),
            veto_stripe_pk: c(r"\bpk_(?:test|live)_[A-Za-z0-9]{10,}"),
            veto_uuid: c(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"),
            veto_bare_hex_digest: c(r"^[0-9a-fA-F]{40}$|^[0-9a-fA-F]{64}$"),
        }
    })
}

fn prev_char(text: &str, idx: usize) -> Option<char> {
    text[..idx].chars().next_back()
}

fn next_char(text: &str, idx: usize) -> Option<char> {
    text[idx..].chars().next()
}

fn is_word_or_dot(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '.'
}

fn is_b64_left_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || matches!(ch, '+' | '/' | '_' | '-')
}

fn is_b64_right_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || matches!(ch, '+' | '/' | '_' | '-' | '=')
}

/// Decode a candidate Base64 run (standard or URL-safe) into printable UTF-8 text.
#[must_use]
pub fn decode_b64_text(s: &str) -> Option<String> {
    let trimmed = s.trim_end_matches('=');
    let pad = (4 - (trimmed.len() % 4)) % 4;
    let mut padded = String::with_capacity(trimmed.len() + pad);
    padded.push_str(trimmed);
    for _ in 0..pad {
        padded.push('=');
    }

    let raw = base64::engine::general_purpose::STANDARD
        .decode(&padded)
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(&padded))
        .ok()?;
    let txt = String::from_utf8(raw).ok()?;
    if txt.is_empty() {
        return None;
    }
    let total = txt.chars().count();
    let printable = txt
        .chars()
        .filter(|&c| (!c.is_control() && c != '\u{FFFD}') || matches!(c, '\n' | '\r' | '\t'))
        .count();
    if printable * 10 >= total * 9 {
        Some(txt)
    } else {
        None
    }
}

/// Scan Base64 runs recursively: if decoded text contains a secret (via rules,
/// `KNOWN_PREFIX`, or the optional `inner` neural tagger), redact the entire Base64 run.
pub fn b64_spans<F>(text: &str, inner: Option<&F>) -> Vec<Span>
where
    F: Fn(&str) -> Vec<Span>,
{
    let r = rules();
    let mut out = Vec::new();
    for m in r.b64_run.find_iter(text) {
        if prev_char(text, m.start()).is_some_and(is_b64_left_char)
            || next_char(text, m.end()).is_some_and(is_b64_right_char)
        {
            continue;
        }
        let prefix_start = m.start().saturating_sub(48);
        let prefix_start = floor_char_boundary(text, prefix_start);
        if r.data_uri_prefix.is_match(&text[prefix_start..m.start()]) {
            continue;
        }
        if m.as_str().len() > 8192 {
            continue;
        }
        let Some(decoded) = decode_b64_text(m.as_str()) else {
            continue;
        };
        let mut inside = rule_spans_inner(&decoded, inner, 0);
        if let Some(f) = inner {
            inside.extend(f(&decoded));
        }
        if r.known_prefix.is_match(&decoded) || inside.iter().any(|s| s.label.is_secret()) {
            out.push(Span {
                start: m.start(),
                end: m.end(),
                label: SpanLabel::SecretToken,
                locked: true,
                from_b64_secret: true,
            });
        }
    }
    out
}

/// Run all deterministic rules (matching `trace_rules.py` + unformatted phone slots).
///
/// When `inner` is provided, Base64-decoded text is also passed to `inner` (e.g. `eg2cpu`)
/// so secrets hidden in Base64 are caught even without a vendor prefix.
pub fn rule_spans_with_inner<F>(text: &str, inner: Option<&F>) -> Vec<Span>
where
    F: Fn(&str) -> Vec<Span>,
{
    rule_spans_inner(text, inner, 1)
}

/// Convenience wrapper without a neural inner callback.
#[must_use]
pub fn rule_spans(text: &str) -> Vec<Span> {
    let none: Option<&fn(&str) -> Vec<Span>> = None;
    rule_spans_inner(text, none, 1)
}

fn rule_spans_inner<F>(text: &str, inner: Option<&F>, depth: u8) -> Vec<Span>
where
    F: Fn(&str) -> Vec<Span>,
{
    let r = rules();
    let mut out = Vec::new();

    // IPv4 (rejecting version numbers like v1.2.3.4 or 1.2.3.4.5)
    for m in r.ipv4.find_iter(text) {
        if prev_char(text, m.start()).is_some_and(is_word_or_dot)
            || next_char(text, m.end()).is_some_and(is_word_or_dot)
        {
            continue;
        }
        let ip = m.as_str();
        if matches!(ip, "127.0.0.1" | "0.0.0.0" | "255.255.255.255") {
            continue;
        }
        out.push(Span::pii(m.start(), m.end(), SpanLabel::IpAddress));
    }

    // IPv6 (validated with std::net::Ipv6Addr, rejecting times like 12:30:45)
    for m in r.ipv6.find_iter(text) {
        if prev_char(text, m.start())
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
            || next_char(text, m.end())
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
        {
            continue;
        }
        let s = m.as_str();
        if !s.contains("::") && s.chars().all(|c| c.is_ascii_digit() || c == ':') {
            continue;
        }
        if Ipv6Addr::from_str(s).is_ok() {
            out.push(Span::pii(m.start(), m.end(), SpanLabel::IpAddress));
        }
    }

    // Home directory usernames (/Users/<name>, /home/<name>, C:\Users\<name>)
    for cap in r.home.captures_iter(text) {
        if let Some(user) = cap.get(1)
            && !SKIP_USERS.contains(&user.as_str())
        {
            out.push(Span::pii(user.start(), user.end(), SpanLabel::Person));
        }
    }

    // SSH/shell login usernames (user@host or user@ip, excluding emails with TLD)
    for cap in r.login.captures_iter(text) {
        let Some(full) = cap.get(0) else { continue };
        let Some(user) = cap.get(1) else { continue };
        let Some(host) = cap.get(2) else { continue };
        if prev_char(text, full.start()).is_some_and(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '@' | ':' | '/' | '-')
        }) {
            continue;
        }
        // If host is followed by `.tld`, it's an email (handled below), not a shell login.
        if next_char(text, host.end()) == Some('.') {
            continue;
        }
        if !SKIP_USERS.contains(&user.as_str()) {
            out.push(Span::pii(user.start(), user.end(), SpanLabel::Person));
        }
    }

    // Named credential slots (TOKEN/SECRET/PASSWORD/API_KEY/AUTH = value)
    for cap in r.slot.captures_iter(text) {
        if let Some(val_m) = cap.get(2) {
            let v = val_m.as_str();
            let lower = v.to_ascii_lowercase();
            if !r.ref_val.is_match(v)
                && !matches!(lower.as_str(), "bearer" | "basic" | "token" | "digest")
                && !r.masked_hint.is_match(v)
            {
                out.push(Span::secret(
                    val_m.start(),
                    val_m.end(),
                    SpanLabel::SecretToken,
                ));
            }
        }
    }

    // Connection strings with embedded credentials
    for m in r.conn.find_iter(text) {
        let mut e = m.end();
        while e > m.start()
            && text[m.start()..e]
                .chars()
                .next_back()
                .is_some_and(|c| matches!(c, '.' | ',' | ';' | ':' | ')' | ']' | '}'))
        {
            e -= 1;
        }
        out.push(Span::secret(m.start(), e, SpanLabel::SecretConnection));
    }

    // URI credentials, curl -u, Bearer, Authorization: Basic
    for cap in r.uri_cred.captures_iter(text) {
        if let Some(m) = cap.get(1) {
            out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretPassword));
        }
    }
    for cap in r.curl_u.captures_iter(text) {
        if let Some(m) = cap.get(1) {
            out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretPassword));
        }
    }
    for cap in r.bearer.captures_iter(text) {
        if let Some(m) = cap.get(1) {
            out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretToken));
        }
    }
    for cap in r.basic.captures_iter(text) {
        if let Some(m) = cap.get(1) {
            out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretPassword));
        }
    }

    // PEM private keys
    for m in r.pem_private.find_iter(text) {
        out.push(Span::secret(
            m.start(),
            m.end(),
            SpanLabel::SecretPrivateKey,
        ));
    }

    // Known vendor key prefixes (skipping masked hints like ghp_XXXX)
    for m in r.raw_prefix.find_iter(text) {
        if prev_char(text, m.start())
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            continue;
        }
        if !r.masked_hint.is_match(m.as_str()) {
            out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretToken));
        }
    }

    // Database URIs
    for m in r.db_uri.find_iter(text) {
        let mut e = m.end();
        while e > m.start()
            && text[m.start()..e]
                .chars()
                .next_back()
                .is_some_and(|c| matches!(c, '.' | ',' | ';' | ':' | ')' | ']' | '}'))
        {
            e -= 1;
        }
        out.push(Span::secret(m.start(), e, SpanLabel::SecretConnection));
    }

    // JWTs
    for m in r.jwt.find_iter(text) {
        out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretToken));
    }

    // Emails, SSNs, formatted phones, and unformatted phone slots
    for m in r.email.find_iter(text) {
        out.push(Span::pii(m.start(), m.end(), SpanLabel::Email));
    }
    for m in r.ssn.find_iter(text) {
        out.push(Span::pii(m.start(), m.end(), SpanLabel::GovId));
    }
    for m in r.formatted_phone.find_iter(text) {
        out.push(Span::pii(m.start(), m.end(), SpanLabel::Phone));
    }
    for cap in r.phone_slot_unformatted.captures_iter(text) {
        if let Some(m) = cap.get(1) {
            out.push(Span::pii(m.start(), m.end(), SpanLabel::Phone));
        }
    }

    if depth > 0 {
        out.extend(b64_spans(text, inner));
    }

    out
}

/// Compute character byte ranges that are provably public shapes (matching `trace_rules.py`).
#[must_use]
pub fn veto_ranges(text: &str) -> Vec<(usize, usize)> {
    let r = rules();
    let mut out = Vec::new();
    for rx in [
        &r.veto_data_uri,
        &r.veto_ssh_pub,
        &r.veto_public_pem,
        &r.veto_integrity,
        &r.veto_stripe_pk,
    ] {
        for m in rx.find_iter(text) {
            out.push((m.start(), m.end()));
        }
    }
    for cap in r.veto_named_hash.captures_iter(text) {
        if let Some(m) = cap.get(1) {
            out.push((m.start(), m.end()));
        }
    }
    // Base64 that decodes to plain JSON with no secret (excluding JWT segments bounded by `.`)
    for m in r.b64_run.find_iter(text) {
        if prev_char(text, m.start()) == Some('.') || next_char(text, m.end()) == Some('.') {
            continue;
        }
        if prev_char(text, m.start()).is_some_and(is_b64_left_char)
            || next_char(text, m.end()).is_some_and(is_b64_right_char)
        {
            continue;
        }
        if let Some(decoded) = decode_b64_text(m.as_str()) {
            let trimmed = decoded.trim_start();
            if (trimmed.starts_with('{') || trimmed.starts_with('['))
                && !r.known_prefix.is_match(&decoded)
                && !rule_spans_inner(&decoded, None::<&fn(&str) -> Vec<Span>>, 0)
                    .iter()
                    .any(|s| s.label.is_secret())
            {
                out.push((m.start(), m.end()));
            }
        }
    }
    out
}

/// Drop non-locked secret spans that lie (>= 80%) inside a provably public shape.
///
/// **Locked credential invariant (Gate 1):** Spans with `locked == true` (e.g.
/// parent credential detections or Base64 runs verified to hold a secret) are NEVER
/// dropped by semantic vetoes.
#[must_use]
pub fn apply_veto(spans: Vec<Span>, text: &str) -> Vec<Span> {
    let r = rules();
    let vr = veto_ranges(text);

    spans
        .into_iter()
        .filter(|s| {
            let Some(slice) = text.get(s.start..s.end) else {
                return false;
            };
            let trimmed = slice.trim();
            if trimmed.starts_with("[REDACTED:") || trimmed.starts_with("[OMITTED:") {
                return false;
            }
            if s.locked || s.from_b64_secret {
                return true;
            }
            if r.veto_uuid.is_match(trimmed) || r.veto_bare_hex_digest.is_match(trimmed) {
                return false;
            }
            if s.label == SpanLabel::Person
                && is_obvious_code_identifier(trimmed, text, s.start, s.end)
            {
                return false;
            }
            if s.label.is_secret() {
                let len = (s.end - s.start).max(1);
                let covered: usize = vr
                    .iter()
                    .map(|&(b, e)| e.min(s.end).saturating_sub(b.max(s.start)))
                    .sum();
                if covered * 5 >= len * 4 {
                    return false;
                }
            }
            true
        })
        .collect()
}

/// Conservative veto for obvious programming/CLI code identifiers falsely tagged
/// as `PERSON` by neural NER on coding traces.
///
/// Never vetoes spans inside home-directory paths (`/home/<user>`, `/Users/<user>`,
/// `C:\Users\<user>`) or SSH/email login contexts (`<user>@...`), nor multi-word
/// human names.
fn is_obvious_code_identifier(trimmed: &str, text: &str, start: usize, end: usize) -> bool {
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return false;
    }

    // Protect home-directory and SSH/email username contexts.
    let before = &text[..start];
    if before.ends_with("/home/")
        || before.ends_with("/Users/")
        || before.ends_with("\\Users\\")
        || before.ends_with("Users\\")
        || next_char(text, end) == Some('@')
    {
        return false;
    }

    // 1. CLI flags: --allow-root, -v, --no-egemma
    if trimmed.starts_with('-')
        && trimmed.len() >= 2
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return true;
    }

    // 2. Namespace / path / operator syntax or source/config file extensions
    if trimmed.contains("::")
        || trimmed.contains("->")
        || trimmed.contains("=>")
        || trimmed.contains('/')
        || trimmed.contains('\\')
    {
        return true;
    }
    if let Some((stem, ext)) = trimmed.rsplit_once('.')
        && !stem.is_empty()
        && matches!(
            ext.to_ascii_lowercase().as_str(),
            "rs" | "ts"
                | "tsx"
                | "js"
                | "jsx"
                | "py"
                | "go"
                | "md"
                | "json"
                | "jsonl"
                | "toml"
                | "yaml"
                | "yml"
                | "sh"
                | "db"
                | "sql"
                | "lock"
                | "css"
                | "html"
                | "txt"
                | "log"
                | "xml"
                | "csv"
        )
    {
        return true;
    }

    // 3. snake_case / SCREAMING_SNAKE_CASE identifiers
    if trimmed.contains('_') && trimmed.bytes().any(|b| b.is_ascii_alphanumeric()) {
        return true;
    }

    // 4. lowerCamelCase identifiers (starts lowercase ASCII, has internal uppercase ASCII)
    if trimmed.as_bytes()[0].is_ascii_lowercase() && trimmed.bytes().any(|b| b.is_ascii_uppercase())
    {
        return true;
    }

    // 5. All-lowercase kebab-case crate/package/CLI identifiers (e.g. trace-collector, serde-json)
    if trimmed.contains('-')
        && !trimmed.starts_with('-')
        && !trimmed.ends_with('-')
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && trimmed.bytes().any(|b| b.is_ascii_lowercase())
    {
        return true;
    }

    // 6. Single alphanumeric code token containing digits (e.g. eg2cpu, sha256, utf8, int8, m001)
    if trimmed.bytes().all(|b| b.is_ascii_alphanumeric())
        && trimmed.bytes().any(|b| b.is_ascii_alphabetic())
        && trimmed.bytes().any(|b| b.is_ascii_digit())
    {
        return true;
    }

    // 7. Multi-hump PascalCase type/struct names (3+ humps like RecordHeldInput, or 2+ humps
    //    ending with a common programming-type suffix like AllowRoots/BufReader/SpanLabel).
    if trimmed.as_bytes()[0].is_ascii_uppercase()
        && trimmed.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        let bytes = trimmed.as_bytes();
        let mut humps = 1usize;
        for w in bytes.windows(2) {
            if w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase() {
                humps += 1;
            }
        }
        if humps >= 3 {
            return true;
        }
        if humps >= 2 {
            const TYPE_SUFFIXES: &[&str] = &[
                "Error",
                "Config",
                "Options",
                "Result",
                "State",
                "Context",
                "Builder",
                "Handler",
                "Detector",
                "Reader",
                "Writer",
                "Parser",
                "Client",
                "Server",
                "Status",
                "Report",
                "Record",
                "Input",
                "Output",
                "Policy",
                "Mode",
                "Kind",
                "Type",
                "Path",
                "Dir",
                "File",
                "Buf",
                "Map",
                "Vec",
                "Set",
                "List",
                "Table",
                "Meta",
                "Data",
                "Rule",
                "Rules",
                "Span",
                "Label",
                "Token",
                "Node",
                "Item",
                "Entry",
                "Event",
                "Trace",
                "Session",
                "Workspace",
                "Harness",
                "Envelope",
                "Manifest",
                "Archive",
                "Transport",
                "Target",
                "Request",
                "Response",
                "Action",
                "Step",
                "Field",
                "Filter",
                "Summary",
                "Batch",
                "Model",
                "Cache",
                "Guard",
                "Stream",
                "Format",
                "Schema",
                "Version",
                "Args",
                "Cmd",
                "Cli",
                "Tui",
                "Api",
                "Db",
                "Uri",
                "Url",
                "Json",
                "Jsonl",
                "Atif",
                "Roots",
            ];
            if TYPE_SUFFIXES.iter().any(|suf| trimmed.ends_with(suf)) {
                return true;
            }
        }
    }

    false
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_rules_catches_base64_secrets_unformatted_phone_and_vetoes_public_shapes() {
        // Construct synthetic base64 secret dynamically at test runtime so static
        // repository secret scanners report 0 findings.
        let synthetic_raw = format!("{}_{}", "sk-ant-api03", "aaaaaaaaaaaa11111111");
        let b64_secret = format!(
            "cfg={}",
            base64::engine::general_purpose::STANDARD.encode(synthetic_raw)
        );
        let spans = rule_spans(&b64_secret);
        assert!(
            spans
                .iter()
                .any(|s| s.from_b64_secret && s.label == SpanLabel::SecretToken),
            "expected base64 secret to be caught, got {spans:?}"
        );

        // Unformatted 11-digit phone inside escaped JSON
        let escaped = r#"{\"mobile\": \"15551234567\"}"#;
        let spans = rule_spans(escaped);
        assert!(
            spans
                .iter()
                .any(|s| s.label == SpanLabel::Phone && &escaped[s.start..s.end] == "15551234567"),
            "expected unformatted phone to be caught, got {spans:?}"
        );

        // Plain base64 JSON with no secret is vetoed even if a model flags it as SECRET_TOKEN
        let plain_b64 = "session=eyJ0aGVtZSI6ICJkYXJrIiwgImxhbmciOiAiZW4ifQ==";
        let fake_model_span = vec![Span {
            start: 8,
            end: plain_b64.len(),
            label: SpanLabel::SecretToken,
            locked: false,
            from_b64_secret: false,
        }];
        assert!(apply_veto(fake_model_span, plain_b64).is_empty());

        // Locked credential span survives veto
        let locked_span = vec![Span {
            start: 8,
            end: plain_b64.len(),
            label: SpanLabel::SecretToken,
            locked: true,
            from_b64_secret: false,
        }];
        assert_eq!(apply_veto(locked_span, plain_b64).len(), 1);
    }

    #[test]
    fn person_code_identifier_veto_drops_code_tokens_and_preserves_names_and_usernames() {
        let code_cases = [
            "trace_collector",
            "allowRoots",
            "RecordHeldInput",
            "BufReader",
            "--allow-root",
            "serde-json",
            "eg2cpu",
            "std::path::PathBuf",
            "redactor.rs",
        ];
        for tok in code_cases {
            let text = format!("Inspect {tok} next");
            let start = "Inspect ".len();
            let end = start + tok.len();
            let kept = apply_veto(vec![Span::pii(start, end, SpanLabel::Person)], &text);
            assert!(
                kept.is_empty(),
                "expected code identifier `{tok}` to be vetoed from PERSON, got {kept:?}"
            );
        }

        // Real human names and home/login usernames MUST survive veto.
        let keep_cases = [
            ("Contact Alice Smith today", "Alice Smith"),
            ("Reviewed by McDonald yesterday", "McDonald"),
            ("Path /home/alice_1/work", "alice_1"),
            ("SSH dev_user@prod-box", "dev_user"),
        ];
        for (text, target) in keep_cases {
            let start = text.find(target).expect("substring");
            let end = start + target.len();
            let kept = apply_veto(vec![Span::pii(start, end, SpanLabel::Person)], text);
            assert_eq!(
                kept.len(),
                1,
                "expected real name/username `{target}` in `{text}` to survive PERSON veto"
            );
        }
    }
}
