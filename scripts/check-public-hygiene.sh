#!/usr/bin/env bash
# Public-repository hygiene & mandatory Gitleaks guardrail for trace-collector.
# Usage:
#   ./scripts/check-public-hygiene.sh           # scan working tree / tracked files
#   ./scripts/check-public-hygiene.sh --staged  # scan staged git changes (pre-commit)
set -euo pipefail

STAGED=0
if [[ "${1:-}" == "--staged" ]]; then
  STAGED=1
fi

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

# Locate gitleaks (honoring TC_GITLEAKS_BIN, PATH, or versioned mise install).
find_gitleaks() {
  if [[ -n "${TC_GITLEAKS_BIN:-}" ]] && "$TC_GITLEAKS_BIN" version >/dev/null 2>&1; then
    printf '%s\n' "$TC_GITLEAKS_BIN"
    return 0
  fi
  if command -v gitleaks >/dev/null 2>&1 && gitleaks version >/dev/null 2>&1; then
    command -v gitleaks
    return 0
  fi
  if [[ -n "${HOME:-}" ]]; then
    local candidate
    for candidate in "$HOME"/.local/share/mise/installs/gitleaks/*/gitleaks; do
      if [[ -x "$candidate" ]] && "$candidate" version >/dev/null 2>&1; then
        printf '%s\n' "$candidate"
        return 0
      fi
    done
  fi
  return 1
}

GITLEAKS_BIN="$(find_gitleaks || true)"
if [[ -z "$GITLEAKS_BIN" ]]; then
  echo "ERROR: mandatory gitleaks binary not found (install gitleaks or set TC_GITLEAKS_BIN)." >&2
  exit 2
fi

echo "[hygiene] running mandatory gitleaks ($("$GITLEAKS_BIN" version))..."
if [[ "$STAGED" -eq 1 ]]; then
  env -u GITLEAKS_CONFIG -u GITLEAKS_CONFIG_TOML \
    "$GITLEAKS_BIN" protect --staged --no-banner --no-color --ignore-gitleaks-allow --redact=100
else
  env -u GITLEAKS_CONFIG -u GITLEAKS_CONFIG_TOML \
    "$GITLEAKS_BIN" dir . --no-banner --no-color --ignore-gitleaks-allow --redact=100
fi

# Collect files to scan for private/internal leaks (skipping this script itself and target/).
FILES=()
if [[ "$STAGED" -eq 1 ]]; then
  while IFS= read -r -d '' f; do
    [[ -f "$f" ]] && FILES+=("$f")
  done < <(git diff --cached --name-only --diff-filter=ACM -z)
else
  while IFS= read -r -d '' f; do
    [[ -f "$f" ]] && FILES+=("$f")
  done < <(git ls-files -z)
fi

if [[ "${#FILES[@]}" -eq 0 ]]; then
  echo "[hygiene] no files to scan."
  exit 0
fi

# Assemble leak patterns dynamically so this script does not match its own rules.
P_HOME='(/[h]ome/[a-zA-Z0-9._-]+/|/[U]sers/[a-zA-Z0-9._-]+/)'
P_TS='(100\.(6[4-9]|[7-9][0-9]|1[0-1][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}|\.[t]s\.net\b)'
P_IDS='(\b[t]hr_[a-z0-9]{8,}\b|\b[p]roj_[a-z0-9]{8,}\b)'
P_LOCAL='(\.[l]ocal/(eg2-pii-bench|worktrees|trace-collector-rs|tc-workspace))'
P_CLOSED='([t]race-collator|\b[C]ollator\b)'

FAILED=0
check_pattern() {
  local label="$1"
  local pat="$2"
  local hits
  hits="$(grep -rnE --binary-files=without-match \
    --exclude='check-public-hygiene.sh' \
    --exclude='trace_rules.rs' \
    "$pat" "${FILES[@]}" 2>/dev/null || true)"
  if [[ -n "$hits" ]]; then
    echo "ERROR: public hygiene check failed [$label]:" >&2
    echo "$hits" >&2
    FAILED=1
  fi
}

check_pattern "personal_home_path" "$P_HOME"
check_pattern "tailscale_or_cgnat_address" "$P_TS"
check_pattern "internal_thread_or_project_id" "$P_IDS"
check_pattern "local_dev_scratch_path" "$P_LOCAL"
check_pattern "closed_source_service_reference" "$P_CLOSED"

if [[ "$FAILED" -ne 0 ]]; then
  echo "[hygiene] FAILED — fix the findings above before committing or pushing." >&2
  exit 2
fi

echo "[hygiene] PASS — 0 gitleaks findings and 0 public-hygiene leaks."
