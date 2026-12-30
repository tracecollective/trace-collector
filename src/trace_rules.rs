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

pub const TRIG_AT: u32 = 1 << 0;
pub const TRIG_COLON: u32 = 1 << 1;
pub const TRIG_EQ: u32 = 1 << 2;
pub const TRIG_SLASH: u32 = 1 << 3;
pub const TRIG_DASH: u32 = 1 << 4;
pub const TRIG_UNDER: u32 = 1 << 5;
pub const TRIG_BSLASH: u32 = 1 << 6;
pub const TRIG_SPACE: u32 = 1 << 7;
pub const TRIG_NON_ASCII: u32 = 1 << 8;

const B64_RUN_CAP: usize = 20;
const TOK_RUN_CAP: usize = 16;

/// Fused byte-class summary produced by a single-pass SIMD (AVX2) or scalar scan.
///
/// Guarantees identical output across AVX2 and scalar implementations (`max_b64_run`
/// is exact up to `20`; `max_tok_run` is exact up to `16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TriggerSummary {
    pub flags: u32,
    pub dot_count: usize,
    pub colon_count: usize,
    pub digit_count: usize,
    pub max_b64_run: usize,
    pub max_tok_run: usize,
    pub may_have_b64_run: bool,
}

impl TriggerSummary {
    #[inline]
    #[must_use]
    pub const fn has_at(&self) -> bool {
        (self.flags & TRIG_AT) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_colon(&self) -> bool {
        (self.flags & TRIG_COLON) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_eq(&self) -> bool {
        (self.flags & TRIG_EQ) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_slash(&self) -> bool {
        (self.flags & TRIG_SLASH) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_dash(&self) -> bool {
        (self.flags & TRIG_DASH) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_under(&self) -> bool {
        (self.flags & TRIG_UNDER) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_backslash(&self) -> bool {
        (self.flags & TRIG_BSLASH) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_space(&self) -> bool {
        (self.flags & TRIG_SPACE) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_non_ascii(&self) -> bool {
        (self.flags & TRIG_NON_ASCII) != 0
    }

    /// Sound fast-reject predicate: returns `false` ONLY when it is mathematically
    /// impossible for any deterministic rule in `trace_rules` to match an input of
    /// byte length `len` with this summary.
    #[inline]
    #[must_use]
    pub const fn needs_regex_scan(&self, len: usize) -> bool {
        if len < 2 {
            return false;
        }
        // IPv6 (min len 2: "::")
        if self.colon_count >= 2 {
            return true;
        }
        if len < 3 {
            return false;
        }
        // Login / Email / URI cred ('@')
        if self.has_at() {
            return true;
        }
        if len < 5 {
            return false;
        }
        // Slot / DB URI / Basic / Phone slot / curl -u / Windows home path (':' or '=')
        if self.has_colon() || self.has_eq() {
            return true;
        }
        if len < 7 {
            return false;
        }
        // Unix home path ('/')
        if self.has_slash() {
            return true;
        }
        // IPv4 (>= 3 dots and >= 4 digits, or non-ASCII Unicode digits)
        if self.dot_count >= 3 && (self.digit_count >= 4 || self.has_non_ascii()) {
            return true;
        }
        // Vendor prefixes (min 11 with '_', min 12 otherwise), Bearer (>= 16), PEM (>= 16),
        // JWT (>= 38), Base64 secret (>= 20)
        if self.max_tok_run >= 12 || (self.has_under() && self.max_tok_run >= 11) {
            return true;
        }
        // SSN / formatted phone (>= 9 digits + '-', or >= 10 digits + ('.' | space))
        if len >= 11 {
            let maybe_9_digits = self.digit_count >= 9 || self.has_non_ascii();
            if maybe_9_digits && self.has_dash() {
                return true;
            }
            let maybe_10_digits = self.digit_count >= 10 || self.has_non_ascii();
            if len >= 12 && maybe_10_digits && (self.dot_count >= 1 || self.has_space()) {
                return true;
            }
        }
        false
    }

    /// Sound fast-reject predicate restricted to secret-producing deterministic rules.
    #[inline]
    #[must_use]
    pub const fn needs_secret_regex_scan(&self, len: usize) -> bool {
        if len < 5 {
            return false;
        }
        if self.has_colon() || self.has_eq() {
            return true;
        }
        if len < 11 {
            return false;
        }
        self.max_tok_run >= 12 || (self.has_under() && self.max_tok_run >= 11)
    }
}

/// Fused single-pass byte-class prefilter over `bytes`.
///
/// Uses a 32-byte/iter AVX2 loop on x86/x86_64 when supported at runtime, with an
/// identical portable scalar fallback for tails and non-AVX2 platforms.
#[must_use]
pub fn scan_triggers(bytes: &[u8]) -> TriggerSummary {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if bytes.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
            return unsafe { scan_triggers_avx2(bytes) };
        }
    }
    scan_triggers_scalar(bytes)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn scan_triggers_scalar_tail(
    bytes: &[u8],
    mut flags: u32,
    mut dot_count: usize,
    mut colon_count: usize,
    mut digit_count: usize,
    mut cur_b64_run: usize,
    mut max_b64_run: usize,
    mut cur_tok_run: usize,
    mut max_tok_run: usize,
) -> TriggerSummary {
    for &b in bytes {
        let is_b64 = b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'_' | b'-');
        if max_b64_run < B64_RUN_CAP {
            if is_b64 {
                cur_b64_run += 1;
                if cur_b64_run > max_b64_run {
                    max_b64_run = cur_b64_run.min(B64_RUN_CAP);
                }
            } else {
                cur_b64_run = 0;
            }
        }
        if max_tok_run < TOK_RUN_CAP {
            let is_tok = is_b64 || matches!(b, b'.' | b'=' | b'~');
            if is_tok {
                cur_tok_run += 1;
                if cur_tok_run > max_tok_run {
                    max_tok_run = cur_tok_run.min(TOK_RUN_CAP);
                }
            } else {
                cur_tok_run = 0;
            }
        }

        match b {
            b'@' => flags |= TRIG_AT,
            b':' => {
                flags |= TRIG_COLON;
                colon_count += 1;
            }
            b'=' => flags |= TRIG_EQ,
            b'/' => flags |= TRIG_SLASH,
            b'\\' => flags |= TRIG_BSLASH,
            b'-' => flags |= TRIG_DASH,
            b'_' => flags |= TRIG_UNDER,
            b'.' => dot_count += 1,
            b'0'..=b'9' => digit_count += 1,
            b' ' | 0x09..=0x0D => flags |= TRIG_SPACE,
            0x80..=0xFF => flags |= TRIG_NON_ASCII | TRIG_SPACE,
            _ => {}
        }
    }

    TriggerSummary {
        flags,
        dot_count,
        colon_count,
        digit_count,
        max_b64_run,
        max_tok_run,
        may_have_b64_run: max_b64_run >= B64_RUN_CAP,
    }
}

#[must_use]
fn scan_triggers_scalar(bytes: &[u8]) -> TriggerSummary {
    scan_triggers_scalar_tail(bytes, 0, 0, 0, 0, 0, 0, 0, 0)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn max_run_in_mask(m: u32) -> usize {
    let x2 = m & (m >> 1);
    let x4 = x2 & (x2 >> 2);
    let x8 = x4 & (x4 >> 4);
    if x8 == 0 {
        if x4 == 0 {
            if x2 == 0 {
                return usize::from(m != 0);
            }
            return 2 + usize::from((x2 & (x2 >> 1)) != 0);
        }
        let mut run = 4;
        let mut t = x4 & (x4 >> 1);
        while t != 0 {
            run += 1;
            t &= t >> 1;
        }
        return run;
    }
    let x16 = x8 & (x8 >> 8);
    let (mut run, mut t) = if x16 != 0 {
        (16, x16 & (x16 >> 1))
    } else {
        (8, x8 & (x8 >> 1))
    };
    while t != 0 {
        run += 1;
        t &= t >> 1;
    }
    run
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn update_run_mask(m: u32, cur: &mut usize, max: &mut usize, cap: usize) {
    if m == u32::MAX {
        *cur = (*cur + 32).min(cap);
        if *cur > *max {
            *max = *cur;
        }
    } else if m == 0 {
        *cur = 0;
    } else {
        let inv = !m;
        let lead = inv.trailing_zeros() as usize;
        let cross = (*cur + lead).min(cap);
        if cross > *max {
            *max = cross;
        }
        let trail = inv.leading_zeros() as usize;
        *cur = trail.min(cap);
        if *cur > *max {
            *max = *cur;
        }
        if *max < cap {
            let internal = max_run_in_mask(m).min(cap);
            if internal > *max {
                *max = internal;
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn scan_triggers_avx2(bytes: &[u8]) -> TriggerSummary {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m256i, _mm256_andnot_si256, _mm256_cmpeq_epi8, _mm256_cmpgt_epi8, _mm256_loadu_si256,
        _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi8,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m256i, _mm256_andnot_si256, _mm256_cmpeq_epi8, _mm256_cmpgt_epi8, _mm256_loadu_si256,
        _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi8,
    };

    let v_at = _mm256_set1_epi8(b'@' as i8);
    let v_colon = _mm256_set1_epi8(b':' as i8);
    let v_eq = _mm256_set1_epi8(b'=' as i8);
    let v_slash = _mm256_set1_epi8(b'/' as i8);
    let v_bslash = _mm256_set1_epi8(b'\\' as i8);
    let v_dash = _mm256_set1_epi8(b'-' as i8);
    let v_under = _mm256_set1_epi8(b'_' as i8);
    let v_dot = _mm256_set1_epi8(b'.' as i8);
    let v_plus = _mm256_set1_epi8(b'+' as i8);
    let v_tilde = _mm256_set1_epi8(b'~' as i8);
    let v_space = _mm256_set1_epi8(b' ' as i8);
    let v_ws_lo = _mm256_set1_epi8(0x08); // '\t' - 1
    let v_ws_hi = _mm256_set1_epi8(0x0D); // '\r'
    let v_dig_lo = _mm256_set1_epi8((b'0' - 1) as i8);
    let v_dig_hi = _mm256_set1_epi8(b'9' as i8);
    let v_case_bit = _mm256_set1_epi8(0x20);
    let v_alpha_lo = _mm256_set1_epi8((b'a' - 1) as i8);
    let v_alpha_hi = _mm256_set1_epi8(b'z' as i8);

    let mut or_at = 0u32;
    let mut or_colon = 0u32;
    let mut or_eq = 0u32;
    let mut or_slash = 0u32;
    let mut or_bslash = 0u32;
    let mut or_dash = 0u32;
    let mut or_under = 0u32;
    let mut or_space = 0u32;
    let mut or_non_ascii = 0u32;

    let mut dot_count = 0usize;
    let mut colon_count = 0usize;
    let mut digit_count = 0usize;
    let mut cur_b64_run = 0usize;
    let mut max_b64_run = 0usize;
    let mut cur_tok_run = 0usize;
    let mut max_tok_run = 0usize;

    let n = bytes.len();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= bytes.len()`, so reading 32 unaligned bytes is in bounds.
        let v = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i).cast::<__m256i>()) };

        let m_non_ascii = _mm256_movemask_epi8(v) as u32;
        let m_at = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_at)) as u32;
        let m_colon = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_colon)) as u32;
        let m_eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_eq)) as u32;
        let m_slash = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_slash)) as u32;
        let m_bslash = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_bslash)) as u32;
        let m_dash = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_dash)) as u32;
        let m_under = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_under)) as u32;
        let m_dot = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_dot)) as u32;

        let v_ctrl_ws =
            _mm256_andnot_si256(_mm256_cmpgt_epi8(v, v_ws_hi), _mm256_cmpgt_epi8(v, v_ws_lo));
        let m_ws =
            _mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(v, v_space), v_ctrl_ws)) as u32;

        let v_digit = _mm256_andnot_si256(
            _mm256_cmpgt_epi8(v, v_dig_hi),
            _mm256_cmpgt_epi8(v, v_dig_lo),
        );
        let m_digit = _mm256_movemask_epi8(v_digit) as u32;

        or_at |= m_at;
        or_colon |= m_colon;
        or_eq |= m_eq;
        or_slash |= m_slash;
        or_bslash |= m_bslash;
        or_dash |= m_dash;
        or_under |= m_under;
        or_space |= m_ws | m_non_ascii;
        or_non_ascii |= m_non_ascii;

        dot_count += m_dot.count_ones() as usize;
        colon_count += m_colon.count_ones() as usize;
        digit_count += m_digit.count_ones() as usize;

        if max_b64_run < B64_RUN_CAP || max_tok_run < TOK_RUN_CAP {
            let v_lower = _mm256_or_si256(v, v_case_bit);
            let v_alpha = _mm256_andnot_si256(
                _mm256_cmpgt_epi8(v_lower, v_alpha_hi),
                _mm256_cmpgt_epi8(v_lower, v_alpha_lo),
            );
            let m_alpha = _mm256_movemask_epi8(v_alpha) as u32;
            let m_plus = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_plus)) as u32;
            let m_b64 = m_alpha | m_digit | m_plus | m_slash | m_under | m_dash;

            if max_b64_run < B64_RUN_CAP {
                update_run_mask(m_b64, &mut cur_b64_run, &mut max_b64_run, B64_RUN_CAP);
            }
            if max_tok_run < TOK_RUN_CAP {
                let m_tilde = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_tilde)) as u32;
                let m_tok = m_b64 | m_dot | m_eq | m_tilde;
                update_run_mask(m_tok, &mut cur_tok_run, &mut max_tok_run, TOK_RUN_CAP);
            }
        }

        i += 32;
    }

    let mut flags = 0u32;
    if or_at != 0 {
        flags |= TRIG_AT;
    }
    if or_colon != 0 {
        flags |= TRIG_COLON;
    }
    if or_eq != 0 {
        flags |= TRIG_EQ;
    }
    if or_slash != 0 {
        flags |= TRIG_SLASH;
    }
    if or_bslash != 0 {
        flags |= TRIG_BSLASH;
    }
    if or_dash != 0 {
        flags |= TRIG_DASH;
    }
    if or_under != 0 {
        flags |= TRIG_UNDER;
    }
    if or_space != 0 {
        flags |= TRIG_SPACE;
    }
    if or_non_ascii != 0 {
        flags |= TRIG_NON_ASCII;
    }

    scan_triggers_scalar_tail(
        &bytes[i..],
        flags,
        dot_count,
        colon_count,
        digit_count,
        cur_b64_run,
        max_b64_run,
        cur_tok_run,
        max_tok_run,
    )
}

#[inline]
fn bytes_contains(hay: &[u8], needle: &[u8]) -> bool {
    let Some(&first) = needle.first() else {
        return true;
    };
    let m = needle.len();
    let mut rest = hay;
    while rest.len() >= m {
        let Some(rel) = rest.iter().position(|&b| b == first) else {
            return false;
        };
        let Some(tail) = rest.get(rel..) else {
            return false;
        };
        if tail.len() < m {
            return false;
        }
        if tail.starts_with(needle) {
            return true;
        }
        rest = tail.get(1..).unwrap_or_default();
    }
    false
}

/// Zero-allocation ASCII case-insensitive substring check (`needle_lower` must be ASCII lowercase).
#[inline]
fn contains_ascii_ci(hay: &[u8], needle_lower: &[u8]) -> bool {
    let Some(&first_lo) = needle_lower.first() else {
        return true;
    };
    let m = needle_lower.len();
    let first_hi = first_lo.to_ascii_uppercase();
    let mut rest = hay;
    while rest.len() >= m {
        let Some(rel) = rest.iter().position(|&b| b == first_lo || b == first_hi) else {
            return false;
        };
        let Some(tail) = rest.get(rel..) else {
            return false;
        };
        if tail.len() < m {
            return false;
        }
        if tail
            .get(..m)
            .is_some_and(|w| w.eq_ignore_ascii_case(needle_lower))
        {
            return true;
        }
        rest = tail.get(1..).unwrap_or_default();
    }
    false
}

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
    let trig = scan_triggers(text.as_bytes());
    if !trig.may_have_b64_run {
        return Vec::new();
    }
    b64_spans_unchecked(text, inner)
}

fn b64_spans_unchecked<F>(text: &str, inner: Option<&F>) -> Vec<Span>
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
        if text
            .get(prefix_start..m.start())
            .is_some_and(|prefix| r.data_uri_prefix.is_match(prefix))
        {
            continue;
        }
        if m.as_str().len() > 8192 {
            continue;
        }
        let Some(decoded) = decode_b64_text(m.as_str()) else {
            continue;
        };
        let mut inside = rule_spans_inner(&decoded, inner, 0, false);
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
    rule_spans_inner(text, inner, 1, true)
}

/// Convenience wrapper without a neural inner callback.
#[must_use]
pub fn rule_spans(text: &str) -> Vec<Span> {
    let none: Option<&fn(&str) -> Vec<Span>> = None;
    rule_spans_inner(text, none, 1, true)
}

/// Run only secret-producing deterministic rules (exact secret subset of [`rule_spans`]).
#[must_use]
pub(crate) fn secret_rule_spans(text: &str) -> Vec<Span> {
    let none: Option<&fn(&str) -> Vec<Span>> = None;
    rule_spans_inner(text, none, 1, false)
}

/// Extract locked credential spans from a slice of deterministic rule spans without re-scanning.
#[must_use]
pub(crate) fn locked_secret_spans_from(text: &str, spans: &[Span]) -> Vec<Span> {
    spans
        .iter()
        .filter(|sp| sp.label.is_secret())
        .filter_map(|sp| {
            let slice = text.get(sp.start..sp.end)?;
            if is_obviously_public_shape(slice) {
                return None;
            }
            let mut locked = sp.clone();
            locked.locked = true;
            Some(locked)
        })
        .collect()
}

#[must_use]
pub(crate) fn is_obviously_public_shape(slice: &str) -> bool {
    let t = slice.trim();
    t.starts_with("pk_test_")
        || t.starts_with("pk_live_")
        || t.starts_with("ssh-ed25519 ")
        || t.starts_with("ssh-rsa ")
        || t.starts_with("data:")
        || t.starts_with("sha256-")
        || t.starts_with("sha512-")
}

fn rule_spans_inner<F>(text: &str, inner: Option<&F>, depth: u8, include_pii: bool) -> Vec<Span>
where
    F: Fn(&str) -> Vec<Span>,
{
    let bytes = text.as_bytes();
    let len = bytes.len();
    let trig = scan_triggers(bytes);
    if include_pii {
        if !trig.needs_regex_scan(len) {
            return Vec::new();
        }
    } else if !trig.needs_secret_regex_scan(len) {
        return Vec::new();
    }

    let r = rules();
    let mut out = Vec::new();

    let has_at = trig.has_at();
    let has_colon = trig.has_colon();
    let has_eq = trig.has_eq();
    let has_slash = trig.has_slash();
    let has_dash = trig.has_dash();
    let has_under = trig.has_under();
    let has_space = trig.has_space();
    let has_non_ascii = trig.has_non_ascii();

    if include_pii {
        // IPv4 (rejecting version numbers like v1.2.3.4 or 1.2.3.4.5)
        if trig.dot_count >= 3 && (trig.digit_count >= 4 || has_non_ascii) && len >= 7 {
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
        }

        // IPv6 (validated with std::net::Ipv6Addr, rejecting times like 12:30:45)
        if trig.colon_count >= 2 && len >= 2 {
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
        }

        // Home directory usernames (/Users/<name>, /home/<name>, C:\Users\<name>, C:Users<name>)
        if len >= 7
            && ((has_slash
                && (bytes_contains(bytes, b"/Users/") || bytes_contains(bytes, b"/home/")))
                || (has_colon && bytes_contains(bytes, b"Users")))
        {
            for cap in r.home.captures_iter(text) {
                if let Some(user) = cap.get(1)
                    && !SKIP_USERS.contains(&user.as_str())
                {
                    out.push(Span::pii(user.start(), user.end(), SpanLabel::Person));
                }
            }
        }

        // SSH/shell login usernames (user@host or user@ip, excluding emails with TLD)
        if has_at && len >= 3 {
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
        }
    }

    // Named credential slots (TOKEN/SECRET/PASSWORD/API_KEY/AUTH = value)
    if (has_colon || has_eq) && len >= 5 {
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
    }

    // Connection strings and URI credentials with embedded passwords (both require `://`, `@`, and >= 2 `:`)
    let has_uri_sep = has_colon && has_slash && bytes_contains(bytes, b"://");
    if has_uri_sep && has_at && trig.colon_count >= 2 && len >= 8 {
        if len >= 9 {
            for m in r.conn.find_iter(text) {
                let trimmed = m
                    .as_str()
                    .trim_end_matches(['.', ',', ';', ':', ')', ']', '}']);
                let e = m.start() + trimmed.len();
                out.push(Span::secret(m.start(), e, SpanLabel::SecretConnection));
            }
        }
        for cap in r.uri_cred.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretPassword));
            }
        }
    }

    // curl -u / --user credentials (both `-u` and `--user` contain `-u`)
    if has_dash && has_colon && has_space && len >= 7 && bytes_contains(bytes, b"-u") {
        for cap in r.curl_u.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretPassword));
            }
        }
    }

    // Bearer / Token authorization headers (`[A-Za-z0-9._~+/=-]{16,}` allows `.` and `~`, tracked by `max_tok_run`)
    if has_space
        && len >= 22
        && trig.max_tok_run >= 16
        && (has_non_ascii
            || contains_ascii_ci(bytes, b"bearer")
            || contains_ascii_ci(bytes, b"token"))
    {
        for cap in r.bearer.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretToken));
            }
        }
    }

    // Authorization: Basic
    if has_colon && has_space && len >= 21 && contains_ascii_ci(bytes, b"authorization:") {
        for cap in r.basic.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretPassword));
            }
        }
    }

    // PEM private keys
    if has_dash && has_space && len >= 43 && bytes_contains(bytes, b"PRIVATE KEY-----") {
        for m in r.pem_private.find_iter(text) {
            out.push(Span::secret(
                m.start(),
                m.end(),
                SpanLabel::SecretPrivateKey,
            ));
        }
    }

    // Known vendor key prefixes (skipping masked hints like ghp_XXXX)
    if (has_under && trig.max_tok_run >= 11)
        || (has_dash && trig.max_tok_run >= 12)
        || (trig.max_tok_run >= 12
            && (bytes_contains(bytes, b"AIza")
                || bytes_contains(bytes, b"AKIA")
                || bytes_contains(bytes, b"ASIA")))
    {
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
    }

    // Database URIs (`<scheme>://` or `jdbc:<subprotocol>:`)
    if has_colon
        && len >= 8
        && (has_uri_sep || (trig.colon_count >= 2 && contains_ascii_ci(bytes, b"jdbc:")))
    {
        for m in r.db_uri.find_iter(text) {
            let trimmed = m
                .as_str()
                .trim_end_matches(['.', ',', ';', ':', ')', ']', '}']);
            let e = m.start() + trimmed.len();
            out.push(Span::secret(m.start(), e, SpanLabel::SecretConnection));
        }
    }

    // JWTs
    if trig.dot_count >= 2 && len >= 38 && bytes_contains(bytes, b"eyJ") {
        for m in r.jwt.find_iter(text) {
            out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretToken));
        }
    }

    if include_pii {
        // Emails
        if has_at && trig.dot_count >= 1 && len >= 6 {
            for m in r.email.find_iter(text) {
                out.push(Span::pii(m.start(), m.end(), SpanLabel::Email));
            }
        }
        // SSNs
        if has_dash && (trig.digit_count >= 9 || has_non_ascii) && len >= 11 {
            for m in r.ssn.find_iter(text) {
                out.push(Span::pii(m.start(), m.end(), SpanLabel::GovId));
            }
        }
        // Formatted phones
        if (trig.digit_count >= 10 || has_non_ascii)
            && (has_dash || trig.dot_count >= 1 || has_space)
            && len >= 12
        {
            for m in r.formatted_phone.find_iter(text) {
                out.push(Span::pii(m.start(), m.end(), SpanLabel::Phone));
            }
        }
        // Unformatted phone slots
        if (has_colon || has_eq) && (trig.digit_count >= 10 || has_non_ascii) && len >= 14 {
            for cap in r.phone_slot_unformatted.captures_iter(text) {
                if let Some(m) = cap.get(1) {
                    out.push(Span::pii(m.start(), m.end(), SpanLabel::Phone));
                }
            }
        }
    }

    if depth > 0 && trig.may_have_b64_run {
        out.extend(b64_spans_unchecked(text, inner));
    }

    out
}

/// Compute character byte ranges that are provably public shapes (matching `trace_rules.py`).
#[must_use]
pub fn veto_ranges(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let trig = scan_triggers(bytes);
    let r = rules();
    let mut out = Vec::new();

    if trig.has_colon() && bytes_contains(bytes, b";base64,") {
        for m in r.veto_data_uri.find_iter(text) {
            out.push((m.start(), m.end()));
        }
    }
    if trig.has_space() && trig.has_dash() && bytes_contains(bytes, b" AAAA") {
        for m in r.veto_ssh_pub.find_iter(text) {
            out.push((m.start(), m.end()));
        }
    }
    if trig.has_dash() && bytes_contains(bytes, b"-----BEGIN ") {
        for m in r.veto_public_pem.find_iter(text) {
            out.push((m.start(), m.end()));
        }
    }
    if (trig.has_dash() || trig.has_colon()) && bytes_contains(bytes, b"sha") {
        for m in r.veto_integrity.find_iter(text) {
            out.push((m.start(), m.end()));
        }
    }
    if trig.has_under() && bytes_contains(bytes, b"pk_") {
        for m in r.veto_stripe_pk.find_iter(text) {
            out.push((m.start(), m.end()));
        }
    }
    if trig.has_space() && bytes.len() >= 11 {
        for cap in r.veto_named_hash.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                out.push((m.start(), m.end()));
            }
        }
    }
    // Base64 that decodes to plain JSON with no secret (excluding JWT segments bounded by `.`)
    if trig.may_have_b64_run {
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
                    && !rule_spans_inner(&decoded, None::<&fn(&str) -> Vec<Span>>, 0, false)
                        .iter()
                        .any(|s| s.label.is_secret())
                {
                    out.push((m.start(), m.end()));
                }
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
    if spans.is_empty() {
        return spans;
    }
    let has_unlocked = spans.iter().any(|s| !s.locked && !s.from_b64_secret);
    let r = if has_unlocked { Some(rules()) } else { None };
    let need_veto_ranges = spans
        .iter()
        .any(|s| !s.locked && !s.from_b64_secret && s.label.is_secret());
    let vr = if need_veto_ranges {
        veto_ranges(text)
    } else {
        Vec::new()
    };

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
            if let Some(r) = r
                && ((trimmed.len() == 36 && r.veto_uuid.is_match(trimmed))
                    || ((trimmed.len() == 40 || trimmed.len() == 64)
                        && r.veto_bare_hex_digest.is_match(trimmed)))
            {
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
        for (&prev, &curr) in bytes.iter().zip(bytes.iter().skip(1)) {
            if prev.is_ascii_lowercase() && curr.is_ascii_uppercase() {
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

    #[test]
    fn scan_triggers_avx2_and_scalar_parity_across_lengths_and_patterns() {
        // 1. All lengths 0..=257 with deterministic pseudo-random ASCII + non-ASCII mix.
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_byte = || -> u8 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 56) as u8
        };

        let alphabet: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789@:=/-_\\.~+ \t\n\r!#$%^&*()[]{}<>?,;'\"";
        for len in 0..=257 {
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                let r = next_byte();
                if r < 16 {
                    // Mix in non-ASCII high bytes (0x80..=0xFF)
                    buf.push(0x80 | r);
                } else {
                    buf.push(alphabet[(r as usize) % alphabet.len()]);
                }
            }
            let expected = scan_triggers_scalar(&buf);
            let actual = scan_triggers(&buf);
            assert_eq!(
                actual, expected,
                "scan_triggers mismatch on pseudo-random input of len {len}"
            );
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: feature checked immediately above.
                let avx = unsafe { scan_triggers_avx2(&buf) };
                assert_eq!(
                    avx, expected,
                    "scan_triggers_avx2 mismatch on pseudo-random input of len {len}"
                );
            }
        }

        // 2. Boundary-straddling Base64 / token runs across 32-byte SIMD lanes (offsets 0..=64, run lengths 0..=24).
        for run_len in 0..=24 {
            for offset in [0usize, 1, 15, 20, 31, 32, 33, 47, 63, 64] {
                let mut buf = vec![b' '; offset + run_len + 17];
                for j in 0..run_len {
                    buf[offset + j] = b'A' + (j as u8 % 26);
                }
                let expected = scan_triggers_scalar(&buf);
                let actual = scan_triggers(&buf);
                assert_eq!(
                    actual, expected,
                    "b64 run mismatch at offset={offset}, run_len={run_len}"
                );
                assert_eq!(actual.max_b64_run, run_len.min(B64_RUN_CAP));
                assert_eq!(actual.max_tok_run, run_len.min(TOK_RUN_CAP));
                assert_eq!(actual.may_have_b64_run, run_len >= 20);
            }
        }

        // 3. Token runs containing `.` / `~` / `=` (breaks b64_run, keeps tok_run).
        let tilde_bearer = b"Authorization: Bearer ~~~~~~~~~~~~~~~~ and extra padding bytes here!!";
        let t_scalar = scan_triggers_scalar(tilde_bearer);
        let t_dispatch = scan_triggers(tilde_bearer);
        assert_eq!(t_dispatch, t_scalar);
        assert_eq!(t_dispatch.max_tok_run, 16);
        assert!(t_dispatch.max_b64_run < 16);

        // 4. Every single byte value 0..=255 tested individually and in a 256-byte block.
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        assert_eq!(scan_triggers(&all_bytes), scan_triggers_scalar(&all_bytes));
        for b in 0u8..=255 {
            let repeated = vec![b; 65];
            assert_eq!(
                scan_triggers(&repeated),
                scan_triggers_scalar(&repeated),
                "mismatch for repeated byte 0x{b:02x}"
            );
        }
    }

    /// Reference un-gated deterministic runner executing every regex unconditionally.
    fn rule_spans_ungated_reference(text: &str) -> Vec<Span> {
        let r = rules();
        let mut out = Vec::new();
        for m in r.ipv4.find_iter(text) {
            if prev_char(text, m.start()).is_some_and(is_word_or_dot)
                || next_char(text, m.end()).is_some_and(is_word_or_dot)
            {
                continue;
            }
            if matches!(m.as_str(), "127.0.0.1" | "0.0.0.0" | "255.255.255.255") {
                continue;
            }
            out.push(Span::pii(m.start(), m.end(), SpanLabel::IpAddress));
        }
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
        for cap in r.home.captures_iter(text) {
            if let Some(user) = cap.get(1)
                && !SKIP_USERS.contains(&user.as_str())
            {
                out.push(Span::pii(user.start(), user.end(), SpanLabel::Person));
            }
        }
        for cap in r.login.captures_iter(text) {
            let Some(full) = cap.get(0) else { continue };
            let Some(user) = cap.get(1) else { continue };
            let Some(host) = cap.get(2) else { continue };
            if prev_char(text, full.start()).is_some_and(|c| {
                c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '@' | ':' | '/' | '-')
            }) {
                continue;
            }
            if next_char(text, host.end()) == Some('.') {
                continue;
            }
            if !SKIP_USERS.contains(&user.as_str()) {
                out.push(Span::pii(user.start(), user.end(), SpanLabel::Person));
            }
        }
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
        for m in r.pem_private.find_iter(text) {
            out.push(Span::secret(
                m.start(),
                m.end(),
                SpanLabel::SecretPrivateKey,
            ));
        }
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
        for m in r.db_uri.find_iter(text) {
            let trimmed = m
                .as_str()
                .trim_end_matches(['.', ',', ';', ':', ')', ']', '}']);
            let e = m.start() + trimmed.len();
            out.push(Span::secret(m.start(), e, SpanLabel::SecretConnection));
        }
        for m in r.jwt.find_iter(text) {
            out.push(Span::secret(m.start(), m.end(), SpanLabel::SecretToken));
        }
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
        out.extend(b64_spans_unchecked(text, None::<&fn(&str) -> Vec<Span>>));
        out
    }

    #[test]
    fn selective_dispatch_matches_ungated_reference_on_all_rule_categories() {
        // Construct all synthetic tokens dynamically so static scanners report 0 findings.
        let synth_ghp = format!("{}_{}", "ghp", "0123456789abcdefghijklmnop");
        let synth_hf = format!("{}_{}", "hf", "abcdefgh");
        let synth_xai = format!("{}-{}", "xai", "12345678");
        let synth_aiza_dots = format!("{}{}", "AIza", "12.34.56.78");
        let synth_akia_dots = format!("{}{}", "AKIA1234", "........");
        let synth_jwt = format!(
            "{}.{}.{}",
            "eyJ0123456789", "eyJ0123456789", "abcdefghij1234"
        );
        let pem_body = ["MIIEowIB", "AAKCAQEA", "01234567", "89abcdef"].concat();
        let synth_pem = format!(
            "-----BEGIN {}-----\n{}\n-----END {}-----",
            "RSA PRIVATE KEY", pem_body, "RSA PRIVATE KEY"
        );
        let synth_curl_long = format!(
            "curl --{} {}:{} https://api.example.com",
            "user", "bob", "pass99"
        );
        let synth_b64_secret = base64::engine::general_purpose::STANDARD
            .encode(format!("{}-{}", "sk-ant", "synthetic9999999999"));

        let cases: Vec<String> = vec![
            String::new(),
            "short".to_owned(),
            "Clean prose without any sensitive tokens or identifiers whatsoever.".to_owned(),
            "pub fn add(a: i32, b: i32) -> i32 { a + b }".to_owned(),
            "198.51.100.42".to_owned(),
            "v1.2.3.4 and 127.0.0.1 and 203.0.113.7".to_owned(),
            "::".to_owned(),
            "2001:db8::1".to_owned(),
            "12:30:45".to_owned(),
            "/Users/alice/work".to_owned(),
            "/home/bob_dev/src".to_owned(),
            r"C:\Users\carol\docs".to_owned(),
            "c:Usersdave".to_owned(),
            "C:Users\\erin".to_owned(),
            "devuser@prod-box".to_owned(),
            "alice@example.org".to_owned(),
            "PWD=s3cr3tval".to_owned(),
            "api_key: myrealvalue12345".to_owned(),
            "https://alice:hunter2@db.example.com/app".to_owned(),
            "curl -u admin:pass123 https://api.example.com".to_owned(),
            synth_curl_long,
            "Bearer a.b.c.d.e.f.g.h.i.j".to_owned(),
            "Token ~~~~~~~~~~~~~~~~".to_owned(),
            "to\u{212A}en aaaaaaaaaaaaaaaa".to_owned(),
            "BEARER\u{00A0}tok_1234567890abcdef".to_owned(),
            "Authorization: Basic dXNlcjpwYXNz".to_owned(),
            "AUTHORIZATION:basic dXNlcjpwYXNz".to_owned(),
            synth_pem,
            synth_ghp,
            synth_hf,
            synth_xai,
            synth_aiza_dots,
            synth_akia_dots,
            "postgres://db.internal:5432/prod".to_owned(),
            "JDBC:h2:mem:testdb".to_owned(),
            synth_jwt,
            "123-45-6789".to_owned(),
            "555-867-5309".to_owned(),
            "(555) 867 5309".to_owned(),
            "555.867.5309".to_owned(),
            "tel=15551234567".to_owned(),
            format!("blob={synth_b64_secret}"),
            // Unicode digits inside SSN/phone/IPv4
            "٠١٢-٣٤-٥٦٧٨".to_owned(),
        ];

        for text in &cases {
            let gated = rule_spans(text);
            let reference = rule_spans_ungated_reference(text);
            assert_eq!(
                gated, reference,
                "selective dispatch diverged from ungated reference on input: {text:?}"
            );

            let secrets_only = secret_rule_spans(text);
            let expected_secrets: Vec<Span> = reference
                .into_iter()
                .filter(|s| s.label.is_secret())
                .collect();
            assert_eq!(
                secrets_only, expected_secrets,
                "secret_rule_spans diverged on input: {text:?}"
            );
        }
    }

    fn synth_sensitive_fragment(kind: u8, salt: u32) -> String {
        let n1 = (salt % 899) + 100;
        let n2 = ((salt / 7) % 89) + 10;
        let n3 = ((salt / 13) % 8999) + 1000;
        let octet_a = ((salt % 200) + 11) as u8;
        let octet_b = (((salt / 3) % 200) + 11) as u8;
        match kind % 16 {
            0 => format!("user{n1}@example.org"),
            1 => format!("198.51.{octet_a}.{octet_b}"),
            2 => format!("2001:db8::{n1:x}:{n3:x}"),
            3 => format!("/Users/dev_{n1}/src/app.rs"),
            4 => format!(r"C:\Users\dev_{n1}\docs\notes.txt"),
            5 => format!("dev_{n1}@prod-host-{n2}"),
            6 => format!("api_key=synthval{n1}{n3}abcdef"),
            7 => format!("https://acct{n2}:pass{n3}@db.example.com/app"),
            8 => format!("curl -u acct{n2}:pass{n3} https://api.example.com"),
            9 => format!("Bearer tok_{n1}{n3}_synthetic_token"),
            10 => format!("Authorization: Basic dXNlcjpwYXNz{n1:04x}"),
            11 => format!("{}_{n1}{n3}abcdefghijklmnop", "ghp"),
            12 => format!("postgres://db{n2}.internal:5432/app"),
            13 => format!("{n1}-{n2}-{n3}"),
            14 => format!("({n1}) 555-{n3}"),
            _ => {
                let raw = format!("{}-synth{n1}{n3}zzzzzz", "sk-ant");
                let encoded = base64::engine::general_purpose::STANDARD.encode(raw);
                format!("cfg={encoded}")
            }
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(192))]

        #[test]
        fn prop_scan_triggers_avx2_and_scalar_agree_on_arbitrary_bytes(
            bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..=260),
        ) {
            let scalar = scan_triggers_scalar(&bytes);
            let dispatched = scan_triggers(&bytes);
            proptest::prop_assert_eq!(dispatched, scalar);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 availability verified immediately above.
                let avx = unsafe { scan_triggers_avx2(&bytes) };
                proptest::prop_assert_eq!(avx, scalar);
            }
        }

        #[test]
        fn prop_needs_regex_scan_has_zero_false_negatives_on_arbitrary_unicode(
            text in "[a-zA-Z0-9@:=\\-_/.~+ \\t\\n\\\\()٠١٢٣٤٥٦٧٨٩\u{212A}\u{00A0}\u{1F600}]{0,140}",
        ) {
            let reference = rule_spans_ungated_reference(&text);
            let trig = scan_triggers(text.as_bytes());
            if !reference.is_empty() {
                proptest::prop_assert!(
                    trig.needs_regex_scan(text.len()),
                    "needs_regex_scan falsely skipped input with spans: {text:?} -> {reference:?}"
                );
            }
            let expected_secrets: Vec<Span> = reference
                .iter()
                .filter(|s| s.label.is_secret())
                .cloned()
                .collect();
            if !expected_secrets.is_empty() {
                proptest::prop_assert!(
                    trig.needs_secret_regex_scan(text.len()),
                    "needs_secret_regex_scan falsely skipped secret input: {text:?}"
                );
            }
            proptest::prop_assert_eq!(rule_spans(&text), reference);
            proptest::prop_assert_eq!(secret_rule_spans(&text), expected_secrets);
        }

        #[test]
        fn prop_needs_regex_scan_never_skips_synthetic_payloads_in_arbitrary_context(
            prefix in "[a-zA-Z0-9 \\n\\t\\u{00E9}\\u{4E2D}\\u{1F680}]{0,40}",
            kind in 0u8..16u8,
            salt in proptest::prelude::any::<u32>(),
            suffix in "[a-zA-Z0-9 \\n\\t.,;:\\u{00E9}\\u{4E2D}\\u{1F680}]{0,40}",
        ) {
            let frag = synth_sensitive_fragment(kind, salt);
            let text = format!("{prefix} {frag} {suffix}");
            let reference = rule_spans_ungated_reference(&text);
            let trig = scan_triggers(text.as_bytes());

            proptest::prop_assert!(
                !reference.is_empty(),
                "synthetic fragment kind={kind} produced no reference spans in {text:?}"
            );
            proptest::prop_assert!(
                trig.needs_regex_scan(text.len()),
                "needs_regex_scan falsely skipped synthetic payload kind={kind}: {text:?}"
            );
            let expected_secrets: Vec<Span> = reference
                .iter()
                .filter(|s| s.label.is_secret())
                .cloned()
                .collect();
            if !expected_secrets.is_empty() {
                proptest::prop_assert!(
                    trig.needs_secret_regex_scan(text.len()),
                    "needs_secret_regex_scan falsely skipped secret kind={kind}: {text:?}"
                );
            }
            proptest::prop_assert_eq!(rule_spans(&text), reference);
            proptest::prop_assert_eq!(secret_rule_spans(&text), expected_secrets);
        }
    }
}
