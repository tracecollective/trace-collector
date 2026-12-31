# Trace Collector

Offline-first, single-binary CLI for safely redacting, reviewing, exporting (**ATIF v2.0** & **`envelope-v1`**), and sharing coding-agent traces to **Hugging Face Datasets** (non-LFS direct commits, private by default).

*(The hosted Trace Collective public archive is coming soon — `--target tc` is currently feature-flagged behind `--experimental-tc-server` for local/staging testing. Hugging Face Storage Buckets `hf://buckets/...` currently support `--dry-run` planning only until Xet `/batch` upload is implemented.)*

## Install

### Homebrew (macOS & Linux — installs `gitleaks` automatically)

```bash
brew install tracecollective/tap/trace-collector
```

### One-Liner Installer (macOS & Linux, arm64 / x86_64, SHA-256 verified)

```bash
curl -fsSL https://raw.githubusercontent.com/tracecollective/trace-collector/main/install.sh | sh
```

*(Installs to `~/.local/bin/trace-collector` by default; override with `TRACE_COLLECTOR_INSTALL_DIR` or pin a release with `TRACE_COLLECTOR_VERSION=v0.1.0`.)*

### Build from Source

Requires Rust 1.89+ and `gitleaks` on `PATH` (or `TC_GITLEAKS_BIN`):

```bash
cargo build --release
```

## Agent-assisted privacy review

Run `trace-collector assess --source ./session.jsonl --allow-root ./project --json`
to get a local summary without printing trace text or producing an archive.
Agents can ask about unresolved warnings in plain language. Use
`trace-collector explain privacy --json` to discover the labels and
[the agent guide](docs/agent-privacy.md) for policy files, decisions and limits.

## Agent Skills

Installable skills live under [`skills/`](skills/) (compatible with `npx skills add tracecollective/trace-collector`):

- **[`trace-collector-setup`](skills/trace-collector-setup/SKILL.md)** — Inventory local coding-agent trace stores and retention defaults (including Claude Code's 30-day `cleanupPeriodDays` auto-pruning), install/verify `trace-collector`, and orient on what's possible.
- **[`trace-collector-insights`](skills/trace-collector-insights/SKILL.md)** — Triage local project sessions with `discover --signals`, scrub shortlisted traces offline into ATIF v2.0, and surface recurring tool friction and project improvements (or hand scrubbed `.atif.jsonl` exports to downstream ATIF tools such as [TracePress](https://github.com/Ziems/tracepress)).

## Quick Start

```bash
# 1. Check Gitleaks, offline PII model weights, and CPU SIMD tier
trace-collector doctor --json

# 2. Read the built-in CLI handbook
trace-collector explain overview

# 3. Discover or search sessions strictly inside an allowed project root (no index DB, never prints raw text)
trace-collector discover --allow-root /path/to/project --json
# Add --signals to also show who started each session, user turns, tool errors and the last stop reason per session
trace-collector search --allow-root /path/to/project --coding-only --has-tool-errors "timeout" --json

# 4. Prepare, redact offline, verify with mandatory Gitleaks, and export envelope-v1 + ATIF v2.0
trace-collector prepare \
  --source /path/to/session.jsonl \
  --allow-root /path/to/project \
  --out ./prepared \
  --atif --json

# Optional: triage scrubbed ATIF spans offline for tool friction (never prints raw trace text)
trace-collector triage ./prepared/<id>.atif.jsonl --json

# 5. Review masked-by-default before sharing
trace-collector review ./prepared

# 6. Dry-run Hugging Face delivery (validates archive, review holds, and Gitleaks without reading credentials)
trace-collector submit \
  --envelope ./prepared/<id>.tc.tar.zst \
  --target hf \
  --hf-target hf://datasets/<owner>/<repo> \
  --dry-run --json
```

### Prerequisites (`gitleaks` & Offline PII Weights)

- **Gitleaks (mandatory):** Installed automatically via Homebrew, or install via `brew install gitleaks` / [github.com/gitleaks/gitleaks](https://github.com/gitleaks/gitleaks). There is no `--skip-gitleaks` flag.
- **Offline PII/secret weights (required for `prepare`):** Download `nekomimi-llc/egemma-pii-secrets` (`head.safetensors`, `model.safetensors`, `config.json`, and `tokenizer.json` — flat or upstream `encoder/` + `tokenizer/` layout; `tokenizer.json` is required, with optional `tokenizer.eg2tok` cache) into `~/.cache/trace-collective/egemma-pii-secrets`, or pass `--model-dir <dir>` / set `TC_MODEL_DIR`:

```bash
hf download nekomimi-llc/egemma-pii-secrets \
  --local-dir ~/.cache/trace-collective/egemma-pii-secrets
```

Run `trace-collector doctor --json` to verify both `gitleaks` and the offline model weights are ready.

## Current Capabilities

- **Folder-scoped discovery & provenance:** Strictly enforces `--allow-root` and `.gitignore`/`.tcignore` (best-effort provenance via `ignore`) across Claude Code, Codex, Pi, Hermes SQLite, Antigravity, and OpenCode SQLite sessions.
- **Outcome signals (`discover --signals`):** Opt-in facts per session: origin (`main`, `subagent`, or `automatic_review` for approval checks the harness ran itself), user turns, tool calls, tool errors and the last stop reason. It reads every record of the allowed sessions and prints counts and fixed labels, never text. Harnesses that record no tool status show `unknown`, not zero errors. A stop reason describes how a turn ended, not whether the task succeeded.
- **Stateless zero-DB search (`search`):** Fast, parallel, read-only session search across all supported harnesses with literal/regex queries and structured filters (`--coding-only`, `--has-tool-errors`, `--ended-on-tool-error`, `--stop-reason`, `--since`, `--until`, `--min-user-turns`). Enforces `--allow-root` fail-closed across every record, skips opaque ciphertext blocks, requires no background daemon or persistent index database, and prints only session metadata, hit counts, and record offsets — never raw trace excerpts.
- **Offline span-level friction triage (`triage`):** Fast local CPU triage over `.atif.jsonl` (or span JSONL) trajectories that flags obvious CLI/tool failures with deterministic rules, scores remaining spans with a built-in structural classifier (or optional custom `--model <weights.json>`), and escalates uncertain spans for follow-up review or downstream LLM analysis. Prints only labels, counts, and step references — never raw trace text.
- **Offline CPU redaction (`eg2cpu` INT8-G64):** Native in-process `nekomimi-llc/egemma-pii-secrets` inference (supports both flat and upstream `hf download` `encoder/`+`tokenizer/` directory layouts) with optional memory-mapped `FastTokenizer` (`tokenizer.eg2tok`) + linear-time deterministic rules (including recursive Base64 inner scanning, nested JSON-in-string redaction, per-session ID pseudonymization, and repeated-string deduplication).
- **Mandatory fail-closed Gitleaks (+ optional `standard` TruffleHog):** Scans final uncompressed outbound bytes (`data/*`, `envelope.json`, `manifest-sha256.txt`, `.atif.jsonl`) with `--ignore-gitleaks-allow`, scrubbed `GITLEAKS_CONFIG*` env vars, and strict JSON report validation. Failed or blocked runs delete all temporary artifacts.
- **Archive-bound review holds & rejections:** Ignored-file holds and per-user rejections bind to the exact `.tc.tar.zst` SHA-256 revision and fail closed on both `submit` and `submit --dry-run` across workspaces until explicitly approved (`workspace approve --archive-sha256 <sha>`). Mandatory Gitleaks holds can never be overridden.
- **Native-primary `envelope-v1` + lossy ATIF v2.0.0 derivative export:** Emits deterministic BagIt-inspired `.tc.tar.zst` (`zstd -3 --long=27`) and optional ATIF v2.0.0 `.atif.jsonl` derivative validated against `atif[pydantic]==2.0.0` (native preservation remains primary; ATIF export is a disclosed lossy derivative). Tool errors (`Action.errored`) and stop reasons come from the source log. When the log records neither, the export leaves them out; a step with tool calls and no recorded reason is marked `tools`.
- **Direct Hugging Face Datasets sharing (`--target hf`):** Upload cleared non-LFS traces to Hugging Face Datasets (`hf://datasets/<owner>/<repo>`), `private` by default with explicit consent flags and zero private receipt leakage. (`hf://buckets/...` currently supports `--dry-run` planning only; live Xet `/batch` bucket uploads are not yet supported.)
- **Incremental workspace & masked review TUI:** `workspace list|grep|reject` (searches prepared bytes only) and recall-first, masked-by-default `ratatui` `review` TUI.
- **Hosted Trace Collective archive (coming soon):** `--target tc` / `--target both` is feature-flagged behind `--experimental-tc-server` (or `TC_ENABLE_HOSTED_TARGET=1`) for local/staging server testing.

## License

MIT — see [LICENSE](LICENSE).
