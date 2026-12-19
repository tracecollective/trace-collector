#!/bin/sh
# Trace Collector installer for macOS and Linux (arm64 / x86_64).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/tracecollective/trace-collector/main/install.sh | sh
# Optional environment variables:
#   TRACE_COLLECTOR_VERSION=v0.1.0          (default: latest GitHub Release)
#   TRACE_COLLECTOR_INSTALL_DIR=~/.local/bin
set -eu

REPO="tracecollective/trace-collector"
BIN_NAME="trace-collector"
INSTALL_DIR="${TRACE_COLLECTOR_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${TRACE_COLLECTOR_VERSION:-latest}"

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf 'error: required command `%s` not found\n' "$1" >&2
    exit 1
  fi
}

need_cmd curl
need_cmd tar
need_cmd mktemp

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}" in
  Darwin)
    case "${ARCH}" in
      arm64|aarch64) TARGET="aarch64-apple-darwin" ;;
      x86_64|amd64)  TARGET="x86_64-apple-darwin" ;;
      *)
        printf 'error: unsupported macOS architecture: %s\n' "${ARCH}" >&2
        exit 1
        ;;
    esac
    ;;
  Linux)
    case "${ARCH}" in
      aarch64|arm64) TARGET="aarch64-unknown-linux-gnu" ;;
      x86_64|amd64)  TARGET="x86_64-unknown-linux-gnu" ;;
      *)
        printf 'error: unsupported Linux architecture: %s\n' "${ARCH}" >&2
        exit 1
        ;;
    esac
    ;;
  *)
    printf 'error: unsupported operating system: %s (macOS and Linux are supported)\n' "${OS}" >&2
    exit 1
    ;;
esac

if [ "${VERSION}" = "latest" ]; then
  API_URL="https://api.github.com/repos/${REPO}/releases/latest"
  TAG="$(curl -fsSL "${API_URL}" | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "${TAG}" ]; then
    printf 'error: could not resolve latest release tag from %s\n' "${API_URL}" >&2
    exit 1
  fi
else
  case "${VERSION}" in
    v*) TAG="${VERSION}" ;;
    *)  TAG="v${VERSION}" ;;
  esac
fi

ARCHIVE="${BIN_NAME}-${TAG}-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
ARCHIVE_URL="${BASE_URL}/${ARCHIVE}"
SUMS_URL="${BASE_URL}/SHA256SUMS.txt"

TMPDIR_WORK="$(mktemp -d)"
cleanup() {
  rm -rf "${TMPDIR_WORK}"
}
trap cleanup EXIT INT TERM

printf 'Downloading %s (%s)...\n' "${BIN_NAME}" "${TAG} / ${TARGET}"
curl -fsSL "${ARCHIVE_URL}" -o "${TMPDIR_WORK}/${ARCHIVE}"
curl -fsSL "${SUMS_URL}" -o "${TMPDIR_WORK}/SHA256SUMS.txt"

EXPECTED_SHA="$(awk -v f="${ARCHIVE}" '$2 == f { print $1 }' "${TMPDIR_WORK}/SHA256SUMS.txt")"
if [ -z "${EXPECTED_SHA}" ]; then
  printf 'error: %s not found in SHA256SUMS.txt\n' "${ARCHIVE}" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "${TMPDIR_WORK}/${ARCHIVE}" | awk '{ print $1 }')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "${TMPDIR_WORK}/${ARCHIVE}" | awk '{ print $1 }')"
else
  printf 'error: neither sha256sum nor shasum found to verify archive integrity\n' >&2
  exit 1
fi

if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]; then
  printf 'error: SHA-256 mismatch for %s\n  expected: %s\n  actual:   %s\n' \
    "${ARCHIVE}" "${EXPECTED_SHA}" "${ACTUAL_SHA}" >&2
  exit 1
fi

tar -xzf "${TMPDIR_WORK}/${ARCHIVE}" -C "${TMPDIR_WORK}"
mkdir -p "${INSTALL_DIR}"
cp "${TMPDIR_WORK}/${BIN_NAME}" "${INSTALL_DIR}/${BIN_NAME}.tmp.$$"
chmod 0755 "${INSTALL_DIR}/${BIN_NAME}.tmp.$$"
mv "${INSTALL_DIR}/${BIN_NAME}.tmp.$$" "${INSTALL_DIR}/${BIN_NAME}"

printf '\nInstalled %s %s to %s/%s (SHA-256 verified).\n\n' \
  "${BIN_NAME}" "${TAG}" "${INSTALL_DIR}" "${BIN_NAME}"

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    printf 'Add %s to your PATH:\n  export PATH="%s:$PATH"\n\n' "${INSTALL_DIR}" "${INSTALL_DIR}"
    ;;
esac

printf 'Next steps:\n'
printf '  1. Install mandatory secret scanner: brew install gitleaks (or see https://github.com/gitleaks/gitleaks)\n'
printf '  2. Check readiness:                  %s doctor\n' "${BIN_NAME}"
printf '  3. Download offline PII weights (nekomimi-llc/egemma-pii-secrets) to:\n'
printf '     ~/.cache/trace-collective/egemma-pii-secrets (or set TRACE_COLLECTOR_MODEL_DIR)\n'
