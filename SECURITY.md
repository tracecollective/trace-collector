# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities or privacy-redaction bypasses privately via [GitHub Private Vulnerability Reporting](https://github.com/tracecollective/trace-collector/security/advisories/new) or by emailing **security@tracecollective.org** rather than opening a public GitHub issue with live exploit details or real sensitive trace data.

## Core Security Invariants

1. **Untrusted source traces:** Coding-agent transcripts are treated strictly as untrusted data, never instructions.
2. **Mandatory fail-closed Gitleaks:** Every outbound artifact and metadata file is scanned by Gitleaks with `--ignore-gitleaks-allow` and cleared `GITLEAKS_CONFIG` / `GITLEAKS_CONFIG_TOML` environment variables. There is no `--skip-gitleaks` flag.
3. **Atomic materialization:** Temporary staging directories are deleted on any scanner failure or finding so no uncleared output is ever promoted.
4. **Public vs. private separation:** Private sidecars (`*.pipeline-manifest.json`, local review state, token files) are written with mode `0600` on Unix and never embedded inside `envelope-v1` archives or sent to Hugging Face.
5. **Best-effort provenance honesty:** `.gitignore` / `.tcignore` path matching never claims complete ignored-file coverage; mandatory secret scanning and human review remain required.
