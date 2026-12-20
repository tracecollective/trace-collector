#!/usr/bin/env python3
"""Provision the pinned offline `nekomimi-llc/egemma-pii-secrets` weights for CI/release smoke gates."""

from __future__ import annotations

import os
import pathlib
import sys

REPO_ID = "nekomimi-llc/egemma-pii-secrets"
REVISION = "98eba7d519b1e639d6fb4ebbe83355d6f01a6502"
REQUIRED_FILES = (
    "head.safetensors",
    "encoder/config.json",
    "encoder/model.safetensors",
    "tokenizer/tokenizer.json",
)


def is_provisioned(dest: pathlib.Path) -> bool:
    if all((dest / rel).is_file() for rel in REQUIRED_FILES):
        return True
    flat_files = (
        "head.safetensors",
        "config.json",
        "model.safetensors",
        "tokenizer.json",
    )
    return all((dest / rel).is_file() for rel in flat_files)


def main() -> int:
    default_dir = pathlib.Path.home() / ".cache" / "trace-collective" / "egemma-pii-secrets"
    dest = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else default_dir
    dest.mkdir(parents=True, exist_ok=True)

    if is_provisioned(dest):
        print(f"[provision] model already present in {dest}")
        return 0

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=os.fspath(dest),
        allow_patterns=list(REQUIRED_FILES),
    )

    missing = [rel for rel in REQUIRED_FILES if not (dest / rel).is_file()]
    if missing:
        print(f"[provision] error: missing required model files in {dest}: {missing}", file=sys.stderr)
        return 1

    print(f"[provision] provisioned {REPO_ID}@{REVISION[:8]} into {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
