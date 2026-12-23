# Install & Harness Retention Reference

Disclosed reference for [`trace-collector-setup`](../SKILL.md). Consult when installing `trace-collector`, provisioning offline PII weights, or answering per-harness storage and retention questions.

## Installing `trace-collector`

Confirm the user's preferred method before running any installer.

### Homebrew (macOS and Linux — installs `gitleaks` automatically)

```sh
brew install tracecollective/tap/trace-collector
```

### SHA-256 verified release binary (macOS and Linux, arm64 / x86_64)

```sh
curl -fsSL https://raw.githubusercontent.com/tracecollective/trace-collector/main/install.sh | sh
```

Installs to `~/.local/bin/trace-collector` by default (override with `TRACE_COLLECTOR_INSTALL_DIR`; pin a tag with `TRACE_COLLECTOR_VERSION=v0.1.4`). Install mandatory `gitleaks` separately (for example `brew install gitleaks`, your OS package manager, or releases from `github.com/gitleaks/gitleaks`).

### Build from source

Requires Rust 1.89+ and `gitleaks` on `PATH` (or `TC_GITLEAKS_BIN`):

```sh
cargo build --release
```

### Optional `standard` credential profile

`prepare` and `submit` default to the `core` profile (mandatory `gitleaks`). Install `trufflehog` only if the user wants `--credential-profile standard`.

## Provisioning offline PII weights (`egemma-pii-secrets`)

Required for `assess` and `prepare`; **not** required for read-only `discover` or `discover --signals`.

Default location: `~/.cache/trace-collective/egemma-pii-secrets` (override with `--model-dir` or `TC_MODEL_DIR`).

```sh
hf download nekomimi-llc/egemma-pii-secrets \
  --local-dir ~/.cache/trace-collective/egemma-pii-secrets
```

If working inside a checkout of `trace-collector`, `python3 scripts/provision-egemma-model.py` downloads and SHA-256-verifies the pinned upstream revision automatically.

Verify both `gitleaks` and the model weights with:

```sh
trace-collector doctor --json
```

## Supported harness stores and retention defaults

Paths match `trace-collector discover` defaults.

| Harness | Default store | Storage format | Auto-deletes by default? | Retention / pruning notes |
| --- | --- | --- | --- | --- |
| `claude-code` | `${CLAUDE_CONFIG_DIR:-~/.claude}/projects` | JSONL files | **Yes (30 days)** | Controlled by `cleanupPeriodDays` in `${CLAUDE_CONFIG_DIR:-~/.claude}/settings.json`. Must be an integer `>= 1` (`0` fails schema validation). Set e.g. `365` or `3650` to keep long-term history. |
| `codex` | `${CODEX_HOME:-~/.codex}/sessions` | JSONL files | No | Retains sessions indefinitely unless deleted via `codex delete` / `codex archive` or an external scheduled cleanup. |
| `pi` | `${PI_CODING_AGENT_DIR:-~/.pi/agent}/sessions` | JSONL files | No | Retains sessions indefinitely unless pruned manually or via a community retention extension. |
| `hermes` | `~/.hermes/state.db` | SQLite DB | No | Retains sessions indefinitely unless pruned via `hermes sessions prune` (and `hermes sessions optimize` to reclaim disk space). |
| `opencode` | `${XDG_DATA_HOME:-~/.local/share}/opencode/opencode.db` | SQLite DB | No | Retains sessions indefinitely unless deleted via `opencode session delete` and compacted with SQLite `VACUUM` while closed. |
| `antigravity` | `~/.gemini/antigravity-cli/brain` | JSONL files | No | Retains `transcript.jsonl` / `transcript_full.jsonl` files under conversation subdirectories indefinitely. |
