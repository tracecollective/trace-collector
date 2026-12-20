#!/usr/bin/env python3
"""Provision and SHA-256-verify the pinned offline `nekomimi-llc/egemma-pii-secrets` weights."""

from __future__ import annotations

import hashlib
import os
import pathlib
import sys

REPO_ID = "nekomimi-llc/egemma-pii-secrets"
REVISION = "98eba7d519b1e639d6fb4ebbe83355d6f01a6502"
EXPECTED_MODEL_REVISION = (
    "sha256:5f7544ebf313518d4ac17b3a53c26ce680cd1fce8a5882dc7c03d66a9a2740a9"
)
UPSTREAM_FILES = (
    ("config.json", "encoder/config.json"),
    ("head.safetensors", "head.safetensors"),
    ("model.safetensors", "encoder/model.safetensors"),
    ("tokenizer.json", "tokenizer/tokenizer.json"),
)


def resolve_files(dest: pathlib.Path) -> list[tuple[str, pathlib.Path]] | None:
    if (dest / "encoder/model.safetensors").is_file() and (dest / "encoder/config.json").is_file():
        candidates = UPSTREAM_FILES
    else:
        candidates = (
            ("config.json", "config.json"),
            ("head.safetensors", "head.safetensors"),
            ("model.safetensors", "model.safetensors"),
            ("tokenizer.json", "tokenizer.json"),
        )
    resolved: list[tuple[str, pathlib.Path]] = []
    for canonical, rel in candidates:
        p = dest / rel
        if not p.is_file():
            return None
        resolved.append((canonical, p))
    return resolved


def compute_bundle_digest(dest: pathlib.Path) -> str | None:
    resolved = resolve_files(dest)
    if resolved is None:
        return None
    manifest = hashlib.sha256()
    for canonical, path in sorted(resolved, key=lambda x: x[0]):
        fh = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                fh.update(chunk)
        manifest.update(f"{fh.hexdigest()}  {canonical}\n".encode("utf-8"))
    return f"sha256:{manifest.hexdigest()}"


def main() -> int:
    default_dir = pathlib.Path.home() / ".cache" / "trace-collective" / "egemma-pii-secrets"
    dest = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else default_dir
    dest.mkdir(parents=True, exist_ok=True)

    existing = compute_bundle_digest(dest)
    if existing == EXPECTED_MODEL_REVISION:
        print(f"[provision] verified pinned model digest in {dest} ({existing})")
        return 0

    if existing is not None:
        print(
            f"[provision] digest mismatch in {dest} (got {existing}, expected {EXPECTED_MODEL_REVISION}); re-downloading pinned revision",
            file=sys.stderr,
        )

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=os.fspath(dest),
        allow_patterns=[rel for _, rel in UPSTREAM_FILES],
        force_download=existing is not None,
    )

    actual = compute_bundle_digest(dest)
    if actual != EXPECTED_MODEL_REVISION:
        print(
            f"[provision] error: model digest verification failed in {dest} (got {actual}, expected {EXPECTED_MODEL_REVISION})",
            file=sys.stderr,
        )
        return 1

    print(f"[provision] provisioned & verified {REPO_ID}@{REVISION[:8]} ({actual}) into {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
