//! Local policy and bounded, value-free evidence for agent-assisted review.
//! Never serialize this report into a trace, a pipeline receipt or an upload.
use crate::detector::{EGEMMA_LABELS, SpanLabel};
use crate::error::CollectorError;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Redact,
    Warn,
}

#[derive(Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(default, deserialize_with = "unique_rules")]
    rules: BTreeMap<String, Action>,
    #[serde(default)]
    personal_terms: Vec<String>,
    #[serde(default)]
    company_terms: Vec<String>,
    #[serde(default)]
    customer_terms: Vec<String>,
}

// A duplicate JSON rule must never silently downgrade an earlier one.
fn unique_rules<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, Action>, D::Error> {
    struct Rules;
    impl<'de> serde::de::Visitor<'de> for Rules {
        type Value = BTreeMap<String, Action>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a map of unique privacy rules")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut map: M,
        ) -> Result<Self::Value, M::Error> {
            let mut rules = BTreeMap::new();
            while let Some((k, v)) = map.next_entry()? {
                if rules.insert(k, v).is_some() {
                    return Err(serde::de::Error::custom("duplicate rule"));
                }
            }
            Ok(rules)
        }
    }
    deserializer.deserialize_map(Rules)
}

fn invalid() -> CollectorError {
    CollectorError::InvalidInput {
        message: "Invalid or conflicting privacy rules. Credential and exclusion rules are locked.".into(),
        hint: "Use explain privacy --json for allowed labels. Supply a trusted JSON file with unique rules and nonempty literal terms.".into(),
    }
}

const CONTEXT: [(&str, &str); 7] = [
    ("personal", "PERSONAL_TERM"),
    ("company", "COMPANY_FIELD"),
    ("company", "COMPANY_CONTEXT"),
    ("company", "COMPANY_TERM"),
    ("customer", "CUSTOMER_FIELD"),
    ("customer", "CUSTOMER_REFERENCE"),
    ("customer", "CUSTOMER_TERM"),
];

/// The same vocabulary drives discovery, option validation and classification.
pub fn configurable_labels() -> BTreeMap<&'static str, Vec<&'static str>> {
    let mut labels = BTreeMap::new();
    labels.insert(
        "personal",
        EGEMMA_LABELS
            .iter()
            .filter(|l| !l.is_secret())
            .map(|l| l.as_code())
            .collect::<Vec<_>>(),
    );
    for (group, code) in CONTEXT {
        labels.entry(group).or_default().push(code);
    }
    labels
}

fn terms(values: &[String]) -> Result<Option<Regex>, CollectorError> {
    if values.is_empty() {
        return Ok(None);
    }
    if values.len() > 256
        || values
            .iter()
            .any(|s| s.trim().is_empty() || s.len() > 256 || s.trim() != s)
    {
        return Err(invalid());
    }
    let pattern = values
        .iter()
        .map(|s| regex::escape(s))
        .collect::<Vec<_>>()
        .join("|");
    RegexBuilder::new(&pattern)
        .case_insensitive(true)
        .build()
        .map(Some)
        .map_err(|_| invalid())
}

/// User-provided terms stay in memory. Never include them in diagnostics.
#[derive(Default)]
pub struct Policy {
    config: Config,
    overrides: BTreeMap<String, Action>,
    personal: Option<Regex>,
    company: Option<Regex>,
    customer: Option<Regex>,
}

impl std::fmt::Debug for Policy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Policy").finish_non_exhaustive()
    }
}

impl Policy {
    pub fn load(
        path: Option<&Path>,
        redact: &[String],
        warn: &[String],
    ) -> Result<Self, CollectorError> {
        let config = match path {
            Some(p) => {
                let bytes = std::fs::read(p).map_err(|_| invalid())?;
                serde_json::from_slice::<Config>(&bytes).map_err(|_| invalid())?
            }
            None => Config::default(),
        };
        let mut overrides = BTreeMap::new();
        for (rules, action) in [(redact, Action::Redact), (warn, Action::Warn)] {
            for rule in rules {
                if overrides.insert(rule.clone(), action).is_some() {
                    return Err(invalid());
                }
            }
        }
        let labels = configurable_labels();
        for key in config.rules.keys().chain(overrides.keys()) {
            if !labels.contains_key(key.as_str()) && !labels.values().flatten().any(|&c| c == key) {
                return Err(invalid());
            }
        }
        Ok(Self {
            personal: terms(&config.personal_terms)?,
            company: terms(&config.company_terms)?,
            customer: terms(&config.customer_terms)?,
            config,
            overrides,
        })
    }

    pub(crate) fn matches_term(&self, text: &str) -> bool {
        [&self.personal, &self.company, &self.customer]
            .into_iter()
            .flatten()
            .any(|pattern| pattern.is_match(text))
    }

    fn action(&self, group: &str, label: &str) -> Action {
        if group == "credentials" {
            return Action::Redact;
        }
        for rules in [&self.overrides, &self.config.rules] {
            if let Some(action) = rules.get(label).or_else(|| rules.get(group)) {
                return *action;
            }
        }
        if label == "COMPANY_CONTEXT" {
            Action::Warn
        } else {
            Action::Redact
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Finding {
    group: &'static str,
    action: &'static str,
    count: usize,
    warning_count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    warning_records: Vec<usize>,
    sample_records: Vec<usize>,
    surfaces: BTreeSet<&'static str>,
}

/// Compact local result. No trace text, field names, file paths or matching terms.
#[derive(Debug, Default, Serialize)]
pub struct Assessment {
    findings: BTreeMap<&'static str, Finding>,
    warning_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    review_id: Option<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    warnings_accepted: bool,
    ignored_file_hold: bool,
    opaque_retained: bool,
    records: usize,
    scanned_string_leaves: usize,
    #[serde(skip)]
    locations: Sha256,
}

impl Assessment {
    fn record(
        &mut self,
        group: &'static str,
        code: &'static str,
        action: Action,
        index: usize,
        pointer: &str,
    ) {
        let finding = self.findings.entry(code).or_insert_with(|| Finding {
            group,
            action: "redact",
            count: 0,
            warning_count: 0,
            warning_records: Vec::new(),
            sample_records: Vec::new(),
            surfaces: BTreeSet::new(),
        });
        finding.count += 1;
        if action == Action::Warn {
            finding.warning_count += 1;
            if finding.warning_records.len() < 3 && !finding.warning_records.contains(&(index + 1))
            {
                finding.warning_records.push(index + 1);
            }
        }
        finding.action = if finding.warning_count == 0 {
            "redact"
        } else if finding.warning_count == finding.count {
            "warn"
        } else {
            "mixed"
        };
        if finding.sample_records.len() < 3 && !finding.sample_records.contains(&(index + 1)) {
            finding.sample_records.push(index + 1);
        }
        let surface = if pointer.contains("/tool")
            || pointer.contains("/arguments")
            || pointer.contains("/input/")
            || pointer == "/payload/input"
            || pointer.starts_with("/payload/input/")
            || pointer == "/payload/output"
            || pointer.starts_with("/payload/output/")
            || pointer == "/output"
            || pointer.starts_with("/output/")
        {
            "tool"
        } else if matches!(
            pointer,
            "/content" | "/text" | "/message/content" | "/payload/content" | "/payload/text"
        ) {
            "message"
        } else {
            "structured"
        };
        finding.surfaces.insert(surface);
        if action == Action::Warn {
            self.warning_count += 1;
            self.locations.update(index.to_le_bytes());
            self.locations.update(code.as_bytes());
            self.locations.update(pointer.len().to_le_bytes());
            self.locations.update(pointer.as_bytes());
        }
    }

    pub(crate) fn span(
        &mut self,
        policy: &Policy,
        label: SpanLabel,
        index: usize,
        pointer: &str,
        range: std::ops::Range<usize>,
        whole_field: bool,
    ) -> bool {
        let group = if label.is_secret() {
            "credentials"
        } else {
            "personal"
        };
        let code = label.as_code();
        let action = if whole_field {
            Action::Redact
        } else {
            policy.action(group, code)
        };
        self.record(group, code, action, index, pointer);
        if action == Action::Warn {
            self.locations.update(range.start.to_le_bytes());
            self.locations.update(range.end.to_le_bytes());
        }
        action == Action::Redact
    }

    /// Match context without guessing ownership from a personal name alone.
    /// A redaction covering an entire field takes precedence over a narrower warning.
    pub(crate) fn context(
        &mut self,
        policy: &Policy,
        index: usize,
        pointer: &str,
        text: &str,
    ) -> bool {
        static INTERNAL: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(concat!(
                r"(?i)\b(?:internal[- ](?:only|use|forecast|roadmap|pricing)|",
                r"company confidential|strictly confidential|unreleased (?:project|product|pricing)|",
                r"project codename)\b|\b[\w.-]+\.(?:internal|corp)\b"
            )).expect("internal context pattern")
        });
        static REFERENCE: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(
                r"(?i)\b(?:(?:case|ticket)[-#][0-9]{3,}|(?:tenant|customer)[-_][a-z0-9_-]{3,})\b",
            )
            .expect("customer reference pattern")
        });
        let mut company = false;
        let mut customer = false;
        for field in pointer.split('/') {
            let key = field.to_ascii_lowercase().replace(['-', '_'], "");
            match key.as_str() {
                "customer" | "customers" | "customerid" | "customername" | "customeremail"
                | "customercontact" | "clientname" | "clientemail" | "tenantid" | "tenantname"
                | "ticketid" | "caseid" | "supportticket" => customer = true,
                "company" | "companyname" | "employer" | "internalhost" | "internaldomain"
                | "privaterepo" | "projectcodename" | "internalurl" => company = true,
                _ => {}
            }
        }
        let hits = [
            policy.personal.as_ref().is_some_and(|r| r.is_match(text)),
            company,
            !company && INTERNAL.is_match(text),
            policy.company.as_ref().is_some_and(|r| r.is_match(text)),
            customer,
            !customer && REFERENCE.is_match(text),
            policy.customer.as_ref().is_some_and(|r| r.is_match(text)),
        ];
        let redact = CONTEXT
            .iter()
            .zip(hits)
            .any(|(&(group, code), hit)| hit && policy.action(group, code) == Action::Redact);
        for ((group, code), hit) in CONTEXT.into_iter().zip(hits) {
            if hit {
                self.record(
                    group,
                    code,
                    if redact { Action::Redact } else { Action::Warn },
                    index,
                    pointer,
                );
            }
        }
        redact
    }

    pub(crate) fn finish(
        &mut self,
        policy: &Policy,
        raw: &str,
        trace: &crate::redactor::RedactedTrace,
        accepted: Option<&str>,
    ) -> Result<(), CollectorError> {
        self.records = trace.records.len();
        self.scanned_string_leaves = trace.scanned_string_leaves;
        self.ignored_file_hold = trace.held_for_review;
        self.opaque_retained =
            trace.opaque_ciphertext_policy == crate::redactor::OpaqueCiphertextPolicy::Retain;
        if self.warning_count > 0 {
            let mut hash = self.locations.clone();
            hash.update(serde_json::to_vec(&(
                "privacy-assessment/v1",
                env!("CARGO_PKG_VERSION"),
                &policy.config,
                &policy.overrides,
                trace.detector_name,
                &trace.verified_model_revision,
                self.opaque_retained,
                self.ignored_file_hold,
                &trace.omissions,
                &self.findings,
            ))?);
            hash.update(raw.as_bytes());
            self.review_id = Some(format!("{:x}", hash.finalize()));
        }
        if let Some(id) = accepted {
            if Some(id) != self.review_id.as_deref() {
                return Err(CollectorError::SafetyBlock {
                    code: "privacy_review_mismatch",
                    message: "The privacy decision does not match this input, model and policy."
                        .into(),
                    hint: "Run assess again and ask the donor before retaining any warnings."
                        .into(),
                });
            }
            self.warnings_accepted = true;
        }
        Ok(())
    }

    pub fn ignored_file_hold(&self) -> bool {
        self.ignored_file_hold
    }

    pub fn pending(&self) -> bool {
        self.warning_count > 0 && !self.warnings_accepted
    }

    pub fn counts(&self) -> BTreeMap<String, usize> {
        self.findings
            .iter()
            .map(|(k, f)| (k.to_string(), f.count))
            .collect()
    }

    fn donor_prompt(&self) -> String {
        let reasons: BTreeSet<_> = self
            .findings
            .iter()
            .filter(|(_, f)| f.warning_count > 0)
            .map(|(&code, f)| match code {
                "PERSONAL_TERM" => "a private personal term",
                "COMPANY_TERM" => "a private company term",
                "CUSTOMER_TERM" => "a private customer term",
                "COMPANY_CONTEXT" => "internal business details or a private hostname",
                "COMPANY_FIELD" => "company or repository details",
                "CUSTOMER_FIELD" => "customer or tenant details",
                "CUSTOMER_REFERENCE" => "a support or account reference",
                "EMAIL" => "an email address",
                "PHONE" => "a phone number",
                "GOV_ID" => "a government identifier",
                "FINANCIAL" => "financial information",
                "IP_ADDRESS" => "an IP address",
                "PERSON" => "a name",
                "ADDRESS" => "a postal address",
                "DATE_OF_BIRTH" => "a date of birth",
                "SENSITIVE" => "sensitive personal information",
                _ => f.group,
            })
            .collect();
        let list = reasons.into_iter().collect::<Vec<_>>().join(", ");
        format!(
            "This session may contain {list}. Should I redact the flagged content or leave this session out?"
        )
    }

    pub fn report(&self, packaged: bool) -> serde_json::Value {
        let status = if self.pending() {
            "needs_decision"
        } else if self.ignored_file_hold {
            "held_for_review"
        } else if packaged {
            "prepared"
        } else {
            "assessed"
        };
        let next = if self.pending() {
            "ask_donor_redact_or_skip"
        } else if packaged {
            "review_prepared_archive"
        } else {
            "prepare_then_review"
        };
        let mut report = serde_json::to_value(self).expect("fixed privacy schema");
        report["schema"] = "privacy-assessment/v1".into();
        report["status"] = status.into();
        report["next_action"] = next.into();
        report["artifact_created"] = packaged.into();
        report["final_gitleaks"] = if packaged {
            "passed"
        } else {
            "not_run_no_artifact"
        }
        .into();
        report["warning_labels"] = serde_json::json!(
            self.findings
                .iter()
                .filter(|(_, f)| f.warning_count > 0)
                .map(|(k, _)| k)
                .collect::<Vec<_>>()
        );
        report["sharing_authorized"] = false.into();
        if self.pending() {
            report["donor_prompt"] = self.donor_prompt().into();
        }
        report["limits"] = "Heuristic coverage. Unflagged content can still identify people or organizations. No sharing authorization.".into();
        report
    }

    pub fn describe(&self) -> String {
        use std::fmt::Write as _;
        let mut s = format!(
            "{} records assessed. Heuristic findings only.\n",
            self.records
        );
        for (label, finding) in &self.findings {
            let _ = writeln!(
                &mut s,
                "  {} / {}  {}  {} matches, records {:?}",
                finding.group, label, finding.action, finding.count, finding.sample_records
            );
        }
        if self.pending() {
            s.push_str(&self.donor_prompt());
            s.push('\n');
            s.push_str("Review required. No new output. Use --redact for warning labels or skip this session.\n");
        }
        if self.warnings_accepted {
            s.push_str(
                "Optional warnings acknowledged. Review the retained material before sharing.\n",
            );
        }
        if self.ignored_file_hold {
            s.push_str("Ignored material requires separate review of the prepared archive.\n");
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assessment_record_classifies_codex_block_list_tool_outputs_as_tool() {
        let mut assessment = Assessment::default();
        assessment.record(
            "personal",
            "EMAIL",
            Action::Redact,
            0,
            "/payload/output/0/text",
        );
        assessment.record(
            "credentials",
            "API_KEY",
            Action::Redact,
            1,
            "/payload/output",
        );
        assessment.record("personal", "PHONE", Action::Redact, 2, "/output/1/text");
        assessment.record("personal", "PERSON", Action::Redact, 3, "/payload/input");
        assessment.record("personal", "URL", Action::Redact, 4, "/message/content");
        assessment.record(
            "company",
            "COMPANY_FIELD",
            Action::Redact,
            5,
            "/metadata/org",
        );

        assert_eq!(
            assessment.findings["EMAIL"]
                .surfaces
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec!["tool"]
        );
        assert_eq!(
            assessment.findings["API_KEY"]
                .surfaces
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec!["tool"]
        );
        assert_eq!(
            assessment.findings["PHONE"]
                .surfaces
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec!["tool"]
        );
        assert_eq!(
            assessment.findings["PERSON"]
                .surfaces
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec!["tool"]
        );
        assert_eq!(
            assessment.findings["URL"]
                .surfaces
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec!["message"]
        );
        assert_eq!(
            assessment.findings["COMPANY_FIELD"]
                .surfaces
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec!["structured"]
        );
    }
}
