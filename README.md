# Trace Collector

Offline-first, single-binary CLI for safely preparing, redacting, reviewing, and donating coding-agent traces to **Trace Collective**, **Hugging Face**, or both.

## Key Capabilities

- **Folder-scoped discovery & provenance:** Strictly enforces `--allow-root` and `.gitignore`/`.tcignore` (best-effort provenance via `ignore`) across Claude Code, Codex, Pi, Hermes SQLite, and Antigravity sessions.
- **Offline CPU redaction (`eg2cpu` INT8-G64):** Native in-process `nekomimi-llc/egemma-pii-secrets` inference with memory-mapped `FastTokenizer` (`tokenizer.eg2tok`) + linear-time deterministic rules (including recursive Base64 inner scanning and nested JSON-in-string redaction).
- **Mandatory fail-closed Gitleaks (+ optional `standard` TruffleHog):** Scans final uncompressed outbound bytes (`data/*`, `envelope.json`, `manifest-sha256.txt`, `.atif.jsonl`) with `--ignore-gitleaks-allow` and scrubbed `GITLEAKS_CONFIG*` env vars. Failed or blocked runs delete all temporary artifacts.
- **Native-primary `envelope-v1` + ATIF v2.0:** Emits deterministic BagIt-inspired `.tc.tar.zst` (`zstd -3 --long=27`) and optional ATIF v2.0 `.atif.jsonl` with per-step `modified_fields`.
- **Independent multi-target delivery:** Deliver prepared envelopes independently to Trace Collective (two-tier streaming & presigned R2 multipart upload) and/or Hugging Face (Buckets & Datasets, `private` default, explicit consent flags, zero private receipt leakage).
- **Incremental workspace & masked review TUI:** `workspace list|grep|reject` (searches prepared bytes only) and recall-first, masked-by-default `ratatui` `review` TUI.

## Quick Start

```bash
# Check Gitleaks, model weights, and CPU SIMD tier
trace-collector doctor --json

# Read the built-in CLI handbook
trace-collector explain overview

# Discover sessions strictly inside an allowed project root
trace-collector discover --allow-root /path/to/project --json

# Prepare, redact, verify with mandatory Gitleaks, and package envelope-v1 + ATIF v2.0
trace-collector prepare \
  --source /path/to/session.jsonl \
  --allow-root /path/to/project \
  --out ./prepared \
  --atif --json

# Dry-run delivery check (validates archive + Gitleaks without reading credentials)
trace-collector submit --envelope ./prepared/<id>.tc.tar.zst --target tc --dry-run --json
```

## Building from Source

Requires Rust 1.88+ and `gitleaks` on `PATH` (or `TC_GITLEAKS_BIN`).

```bash
cargo build --release
cargo test
```

## License

MIT — see [LICENSE](LICENSE).
