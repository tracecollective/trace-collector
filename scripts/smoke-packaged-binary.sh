#!/usr/bin/env bash
# Clean-install packaged-binary smoke test for trace-collector.
# Verifies:
# 1. Fresh HOME readiness check (`doctor --json`, `capabilities --json`).
# 2. If offline model weights are available (via TC_MODEL_DIR or default cache):
#    - Quickstart flow: `prepare --atif --out ./prepared` -> `review ./prepared` -> `submit --dry-run`
#    - Ignored-file hold blocks `submit --dry-run` (exit 2) until explicit `workspace approve --archive-sha256`
#    - Official `atif[pydantic]==2.0.0` SDK validation (0 ERROR findings + clean `load_trajectories` readback)
#    - Final `.tc.tar.zst` byte inspection (zero leaked synthetic email/secret/surname/ZIP fragments)
set -euo pipefail

STRICT=0
BIN=""
for arg in "$@"; do
  case "${arg}" in
    --strict) STRICT=1 ;;
    *) BIN="${arg}" ;;
  esac
done
BIN="${BIN:-target/release/trace-collector}"
if [[ ! -x "${BIN}" ]]; then
  echo "error: binary not found or not executable: ${BIN}" >&2
  exit 1
fi
BIN="$(cd "$(dirname "${BIN}")" && pwd)/$(basename "${BIN}")"

TMPDIR_ROOT="$(mktemp -d)"
trap 'rm -rf "${TMPDIR_ROOT}"' EXIT

FRESH_HOME="${TMPDIR_ROOT}/fresh-home"
mkdir -p "${FRESH_HOME}"

# 1. Verify --version and capabilities --json (6 harnesses) in a fresh HOME
"${BIN}" --version
CAPS_JSON="$(HOME="${FRESH_HOME}" "${BIN}" capabilities --json)"
python3 - "${CAPS_JSON}" <<'PY'
import json, sys
caps = json.loads(sys.argv[1])
assert caps["tool"] == "trace-collector", caps
assert len(caps["supported_harnesses"]) == 6, caps["supported_harnesses"]
assert "opencode" in caps["supported_harnesses"]
print("[smoke] capabilities --json PASS (6 harnesses)")
PY

# 2. Verify doctor --json runs cleanly in fresh HOME (reports model missing cleanly)
set +e
DOC_JSON="$(env -u TC_MODEL_DIR -u TRACE_COLLECTOR_MODEL_DIR HOME="${FRESH_HOME}" XDG_CACHE_HOME="${FRESH_HOME}/.cache" "${BIN}" doctor --json)"
DOC_RC=$?
set -e
python3 - "${DOC_JSON}" "${DOC_RC}" <<'PY'
import json, sys
doc = json.loads(sys.argv[1])
rc = int(sys.argv[2])
assert doc["gitleaks"]["available"] is True, f"gitleaks unavailable: {doc}"
assert doc["model"]["available"] is False, f"expected model missing in fresh home: {doc}"
assert rc == 3, f"expected exit 3 when model weights absent, got {rc}"
print("[smoke] fresh-HOME doctor --json PASS (gitleaks=true, model=false, rc=3)")
PY

# 3. If model weights are available on this host, run the full end-to-end quickstart & ATIF v2.0.0 SDK check
MODEL_DIR="${TC_MODEL_DIR:-${TRACE_COLLECTOR_MODEL_DIR:-}}"
if [[ -z "${MODEL_DIR}" ]]; then
  MODEL_DIR="$(python3 -c 'import json,subprocess,sys; p=subprocess.run([sys.argv[1],"doctor","--json"],capture_output=True,text=True); d=json.loads(p.stdout); print(d.get("model",{}).get("model_dir") or "")' "${BIN}" 2>/dev/null || true)"
fi
if [[ -z "${MODEL_DIR}" || ( ! -f "${MODEL_DIR}/model.safetensors" && ! -f "${MODEL_DIR}/encoder/model.safetensors" ) ]]; then
  if [[ "${STRICT}" -eq 1 ]]; then
    echo "error: --strict requires offline egemma-pii-secrets model weights (set TC_MODEL_DIR or install under ~/.cache/trace-collective/egemma-pii-secrets)" >&2
    exit 1
  fi
  echo "[smoke] model weights not present; skipping neural prepare + ATIF SDK check (pass --strict to fail closed)."
  exit 0
fi

WORK="${TMPDIR_ROOT}/SynthSmokeProject/synth_ws_01"
mkdir -p "${WORK}"
printf 'vault.txt\n' > "${WORK}/.tcignore"

# Synthetic normal trace with PII (person + address + email) to verify full-span redaction + ATIF v2.0.0
python3 - "${WORK}" <<'PY'
import json, pathlib, sys
w = pathlib.Path(sys.argv[1])
normal = [
    {"type": "user", "sessionId": "smoke-sess-1", "cwd": str(w), "message": {"role": "user", "content": "Email Marcus Holloway at marcus@example.org or mail 742 Maple Street, Austin, TX 78701."}},
    {"type": "assistant", "sessionId": "smoke-sess-1", "cwd": str(w), "message": {"role": "assistant", "content": [
        {"type": "text", "text": "Checking files."},
        {"type": "tool_use", "id": "tu_1", "name": "Bash", "input": {"command": "ls -la"}}
    ]}},
]
(w / "normal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in normal))

held = [
    {"type": "user", "sessionId": "smoke-sess-held", "cwd": str(w), "message": {"role": "user", "content": "Read vault.txt"}},
    {"type": "assistant", "sessionId": "smoke-sess-held", "cwd": str(w), "message": {"role": "assistant", "content": "Done"}, "tool_result": {"file_path": "vault.txt", "content": "synthetic vault data"}},
]
(w / "held.jsonl").write_text("".join(json.dumps(r) + "\n" for r in held))
PY

# Check the machine-readable donor decision path on the actual packaged CLI.
python3 - "${BIN}" "${WORK}" "${MODEL_DIR}" <<'PY'
import json, pathlib, subprocess, sys
binary, work, model = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
source = work / "assessment.jsonl"
out = work / "assessment-out"
record = {
    "type": "user", "cwd": str(work), "sessionId": "example-session",
    "message": {"role": "user", "content": "Our internal forecast for the next quarter is 17%."},
    "internal_host": "build.example.internal", "tenant_id": "example-tenant-104",
    "tool": {"arguments": json.dumps({"ticket_id": "CASE-5340"})},
}
source.write_text(json.dumps(record) + "\n")
def run(command, *options, code):
    result = subprocess.run([binary, command, "--source", source, "--allow-root", work,
                             "--model-dir", model, "--json", *options],
                            cwd=work, capture_output=True, text=True)
    assert result.returncode == code, (command, result.returncode)
    return json.loads(result.stdout)

report = run("assess", code=2)
assert report["status"] == "needs_decision" and report["warning_labels"] == ["COMPANY_CONTEXT"]
assert report["findings"]["CUSTOMER_FIELD"]["count"] == 2
assert not report["artifact_created"] and not report["sharing_authorized"]
assert run("prepare", "--out", out, code=2) == report and not out.exists()
result = run("prepare", "--redact", "company", "--out", out, code=0)
assert result["privacy"]["final_gitleaks"] == "passed"
archive = subprocess.check_output(["tar", "--zstd", "-xOf", result["archive_path"]])
for value in ("17%", "build.example.internal", "example-tenant-104", "CASE-5340", "internal forecast"):
    assert value not in json.dumps(report) and value.encode() not in archive
assert b"privacy-assessment/v1" not in archive and b"review_id" not in archive
print("[smoke] private assessment, warning hold and final context omissions PASS")
PY

# 3a. Quickstart prepare -> review ./prepared -> submit --dry-run
PREP_JSON="$(cd "${WORK}" && "${BIN}" prepare --source "${WORK}/normal.jsonl" --allow-root "${WORK}" --out "${WORK}/prepared" --model-dir "${MODEL_DIR}" --atif --json)"
ARCHIVE_PATH="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["archive_path"])' "${PREP_JSON}")"
ATIF_PATH="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["atif_path"])' "${PREP_JSON}")"
MANIFEST_PATH="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["pipeline_manifest_path"])' "${PREP_JSON}")"

# Verify receipt reports eg2cpu + verified sha256 digest (and exact digest when TC_EXPECTED_MODEL_REVISION is set)
python3 - "${MANIFEST_PATH}" "${ARCHIVE_PATH}" "${TC_EXPECTED_MODEL_REVISION:-}" <<'PY'
import json, pathlib, subprocess, sys
m = json.loads(pathlib.Path(sys.argv[1]).read_text())
expected_rev = sys.argv[3]
assert m["profile"]["semantic_stage"] == "eg2cpu", m["profile"]
eg2 = [s for s in m["stages"] if s["component"]["id"] == "eg2cpu"][0]
actual_rev = eg2["component"]["model_revision"]
assert actual_rev.startswith("sha256:"), eg2
if expected_rev:
    assert actual_rev == expected_rev, f"model_revision mismatch: got {actual_rev}, expected {expected_rev}"
raw = subprocess.check_output(["tar", "--zstd", "-xOf", sys.argv[2], "data/m001-primary.jsonl"], text=True)
for forbidden in ("marcus@example.org", "Holloway", "78701", "smoke-sess-1", "SynthSmokeProject", "synth_ws_01"):
    assert forbidden not in raw, f"leaked fragment {forbidden!r} in final archive!"
assert "[OMITTED:workspace_path]" in raw, "expected [OMITTED:workspace_path] in primary JSONL"
print(f"[smoke] receipt evidence ({actual_rev[:20]}...) & final archive bytes PASS")
PY

# Quickstart `review ./prepared` MUST succeed (exit 0)
(cd "${WORK}" && "${BIN}" review ./prepared --non-interactive --json >/dev/null)
echo "[smoke] quickstart review ./prepared PASS"

# Quickstart `submit --dry-run` on clean archive MUST succeed (exit 0)
(cd "${WORK}" && "${BIN}" submit --envelope "${ARCHIVE_PATH}" --target hf --hf-target hf://datasets/example/synthetic --dry-run --json >/dev/null)
echo "[smoke] quickstart submit --dry-run PASS"

# 3b. Held archive MUST fail closed (exit 2) on `submit --dry-run` until explicitly approved for exact archive SHA-256
HELD_JSON="$(cd "${WORK}" && "${BIN}" prepare --source "${WORK}/held.jsonl" --allow-root "${WORK}" --out "${WORK}/held_out" --workspace "${WORK}/ws" --model-dir "${MODEL_DIR}" --atif --json)"
HELD_ARCHIVE="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["archive_path"])' "${HELD_JSON}")"
HELD_SHA="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["archive_sha256"])' "${HELD_JSON}")"
set +e
(cd "${WORK}" && "${BIN}" submit --envelope "${HELD_ARCHIVE}" --workspace "${WORK}/ws" --target hf --hf-target hf://datasets/example/synthetic --dry-run --json >/dev/null 2>&1)
HELD_RC=$?
set -e
if [[ "${HELD_RC}" -ne 2 ]]; then
  echo "error: expected exit 2 for held archive dry-run, got ${HELD_RC}" >&2
  exit 1
fi
echo "[smoke] held archive blocked on submit --dry-run (exit 2) PASS"

# 3c. Validate ATIF v2.0.0 output with official `atif[pydantic]==2.0.0` SDK
if command -v uv >/dev/null 2>&1; then
  uv run --with 'atif[pydantic]==2.0.0' python3 - "${ATIF_PATH}" <<'PY'
import pathlib, sys, atif
p = pathlib.Path(sys.argv[1])
findings = atif.validate_bytes(p.read_bytes())
errors = [f for f in findings if f.severity.value.upper() == "ERROR"]
assert not errors, f"ATIF v2.0.0 validation errors: {[(f.rule_id, f.message) for f in errors]}"
loaded = atif.load_trajectories(p)
assert len(loaded.trajectories) >= 1
print(f"[smoke] official ATIF {atif.__version__} SDK validation PASS (0 errors, {len(findings)} total findings)")
PY
elif python3 -c 'import atif' 2>/dev/null; then
  python3 - "${ATIF_PATH}" <<'PY'
import pathlib, sys, atif
p = pathlib.Path(sys.argv[1])
findings = atif.validate_bytes(p.read_bytes())
errors = [f for f in findings if f.severity.value.upper() == "ERROR"]
assert not errors, f"ATIF v2.0.0 validation errors: {[(f.rule_id, f.message) for f in errors]}"
loaded = atif.load_trajectories(p)
assert len(loaded.trajectories) >= 1
print(f"[smoke] official ATIF {atif.__version__} SDK validation PASS (0 errors, {len(findings)} total findings)")
PY
else
  if [[ "${STRICT}" -eq 1 ]]; then
    echo "error: --strict requires uv or Python with atif[pydantic]==2.0.0 installed" >&2
    exit 1
  fi
  echo "[smoke] uv/atif not installed; skipping official ATIF Python SDK check (pass --strict to fail closed)."
fi
