# Downstream ATIF v2.0 Analysis Handoff

Disclosed reference for [`trace-collector-insights`](../SKILL.md). Consult when the user wants to analyze more than ~5–10 sessions at once, run structured LLM failure-mode taxonomies, or query scrubbed trajectories in external Python/SQL tools.

## Why scrub with `trace-collector prepare --atif` first

ATIF v2.0 `.atif.jsonl` is an open interchange format. Producing scrubbed `.atif.jsonl` files locally before handing them to any downstream tool gives two benefits:

- **One schema across all six harnesses** (`claude-code`, `codex`, `pi`, `hermes`, `antigravity`, `opencode`).
- **Offline secret and PII redaction** (`eg2cpu` + mandatory fail-closed Gitleaks) before trace text enters any notebook, script, or external LLM API.

## Downstream options

- **Local scripts / DuckDB / Pandas:** Read `.atif.jsonl` directly (`type: "meta" | "trajectory" | "step"`) for custom aggregations, tool-call timelines, or filtering.
- **[TracePress](https://github.com/Ziems/tracepress) (LLM-powered hierarchical map-reduce):** Well suited for running DSPy `lm_map` / `lm_reduce` failure taxonomies, cross-session clustering, and step-level lineage drill-down over scrubbed ATIF exports.
  - TracePress maintains its own coding-agent skill (`npx skills add Ziems/tracepress`); defer to that skill for TracePress API usage instead of duplicating it here.
  - **ATIF v2.0 version note:** Native ATIF v2.0 `.atif.jsonl` loading in `tp.read.atif()` was contributed in [Ziems/tracepress#104](https://github.com/Ziems/tracepress/pull/104); ensure the user's installed TracePress includes ATIF v2.0 support before pointing `tp.read.atif("<scratch-dir>/out")` at prepared `.atif.jsonl` files.
  - **Practical glue tip:** When `trace-collector` runs with default `--opaque-ciphertext omit`, reasoning steps with no visible text render as `[OMITTED:opaque_ciphertext]`. Filtering out steps whose only text is `[OMITTED:opaque_ciphertext]` (and with no `tool_calls`) before `lm_map` avoids spending LLM calls on omitted ciphertext placeholders and keeps friction counts clean.
