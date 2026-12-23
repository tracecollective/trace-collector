#!/usr/bin/env python3
"""Safely preview or update local trace retention settings (dry-run by default).

Currently supports:
  - claude-code: sets `cleanupPeriodDays` (integer >= 1) in
    `${CLAUDE_CONFIG_DIR:-~/.claude}/settings.json`, preserving all other keys.

Safety guarantees:
  - Dry-run by default; writes to disk ONLY when `--apply` is passed explicitly.
  - Refuses symlinks and invalid JSON files instead of overwriting them.
  - Atomic replacement via temp file in the same directory, preserving file mode.
  - Never prints unrelated keys from settings.json.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

SUPPORTED_HARNESSES = ("claude-code",)


def default_claude_settings_path() -> Path:
    cfg = os.environ.get("CLAUDE_CONFIG_DIR")
    base = Path(cfg).expanduser() if cfg else Path.home() / ".claude"
    return base / "settings.json"


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_mode: int | None = None
    if path.exists():
        existing_mode = stat.S_IMODE(os.lstat(path).st_mode)

    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".settings.json.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, existing_mode if existing_mode is not None else 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def update_claude_retention(
    settings_path: Path, days: int, *, apply_changes: bool
) -> tuple[int, dict[str, Any]]:
    if days < 1:
        return (
            2,
            {
                "ok": False,
                "harness": "claude-code",
                "error": "days must be an integer >= 1 (Claude Code rejects 0; use e.g. 365 or 3650).",
            },
        )

    if settings_path.is_symlink():
        return (
            2,
            {
                "ok": False,
                "harness": "claude-code",
                "error": "Refusing to modify settings.json because it is a symlink.",
            },
        )

    existed = settings_path.exists()
    data: dict[str, Any]
    if existed:
        if not settings_path.is_file():
            return (
                2,
                {
                    "ok": False,
                    "harness": "claude-code",
                    "error": "settings.json exists but is not a regular file.",
                },
            )
        try:
            parsed = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return (
                1,
                {
                    "ok": False,
                    "harness": "claude-code",
                    "error": f"Could not parse existing settings.json ({exc}); refusing to overwrite.",
                },
            )
        if not isinstance(parsed, dict):
            return (
                1,
                {
                    "ok": False,
                    "harness": "claude-code",
                    "error": "Existing settings.json top-level value is not a JSON object.",
                },
            )
        data = parsed
    else:
        data = {}

    previous_value = data.get("cleanupPeriodDays")
    changed = previous_value != days

    if apply_changes and (changed or not existed):
        data["cleanupPeriodDays"] = days
        atomic_write_json(settings_path, data)

    return (
        0,
        {
            "ok": True,
            "harness": "claude-code",
            "config_key": "cleanupPeriodDays",
            "mode": "applied" if apply_changes else "dry_run",
            "file_existed": existed,
            "previous_days": previous_value,
            "new_days": days,
            "changed": changed or not existed,
        },
    )


def format_human(result: dict[str, Any]) -> str:
    if not result.get("ok"):
        return f"error: {result.get('error', 'unknown error')}"
    prev = result["previous_days"]
    prev_str = "unset (30-day default)" if prev is None else str(prev)
    if result["mode"] == "applied":
        return (
            f"Updated Claude Code cleanupPeriodDays: {prev_str} -> {result['new_days']} days."
        )
    return (
        f"[dry-run] Would set Claude Code cleanupPeriodDays: {prev_str} -> {result['new_days']} days.\n"
        f"Re-run with --apply after confirming with the user."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preview or update local coding-agent trace retention settings (dry-run by default)."
    )
    parser.add_argument(
        "--harness",
        choices=SUPPORTED_HARNESSES,
        default="claude-code",
        help="Target harness (currently supported: claude-code).",
    )
    parser.add_argument(
        "--days",
        type=int,
        required=True,
        help="Retention period in whole days (integer >= 1; e.g. 365 or 3650).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the updated setting to disk. Without --apply, performs a read-only dry run.",
    )
    parser.add_argument(
        "--settings-path",
        type=Path,
        default=None,
        help="Explicit path to settings.json (defaults to ${CLAUDE_CONFIG_DIR:-~/.claude}/settings.json).",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON to stdout."
    )
    args = parser.parse_args(argv)

    settings_path = (
        args.settings_path.expanduser()
        if args.settings_path is not None
        else default_claude_settings_path()
    )
    code, result = update_claude_retention(
        settings_path, args.days, apply_changes=args.apply
    )

    if args.json:
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        stream = sys.stdout if code == 0 else sys.stderr
        print(format_human(result), file=stream)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
