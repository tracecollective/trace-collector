#!/usr/bin/env python3
"""Read-only, metadata-only inventory of local coding-agent trace stores and retention settings.

Inspects the six default harness locations supported by `trace-collector`:
  - claude-code  (${CLAUDE_CONFIG_DIR:-~/.claude}/projects + settings.json cleanupPeriodDays)
  - codex        (${CODEX_HOME:-~/.codex}/sessions)
  - pi           (${PI_CODING_AGENT_DIR:-~/.pi/agent}/sessions)
  - hermes       (~/.hermes/state.db)
  - antigravity  (~/.gemini/antigravity-cli/brain)
  - opencode     (${XDG_DATA_HOME:-~/.local/share}/opencode/opencode.db)

Privacy guarantees:
  - Strictly read-only; never modifies files or SQLite databases.
  - Never reads session text, message content, or private repository names.
  - Emits only per-harness aggregate counts, byte totals, age bounds, and retention status.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

CLAUDE_DEFAULT_RETENTION_DAYS = 30
ANTIGRAVITY_FILENAMES = frozenset({"transcript.jsonl", "transcript_full.jsonl"})


def iso_utc(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return dt.datetime.fromtimestamp(timestamp, tz=dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def scan_jsonl_dir(root: Path, *, filenames: frozenset[str] | None = None) -> dict[str, Any]:
    if not root.exists() or not root.is_dir() or root.is_symlink():
        return {
            "present": False,
            "session_count": 0,
            "count_kind": "files",
            "total_bytes": 0,
            "oldest_mtime": None,
            "newest_mtime": None,
        }

    file_count = 0
    total_bytes = 0
    oldest: float | None = None
    newest: float | None = None

    for dirpath, dirnames, files in os.walk(root, followlinks=False):
        # Skip symlinked subdirectories so scans never escape the store root.
        dirnames[:] = [
            d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))
        ]
        for fname in files:
            if filenames is not None:
                if fname not in filenames:
                    continue
            elif not fname.endswith(".jsonl"):
                continue

            fpath = os.path.join(dirpath, fname)
            try:
                st = os.lstat(fpath)
            except OSError:
                continue
            if os.path.islink(fpath) or not os.path.isfile(fpath):
                continue

            file_count += 1
            total_bytes += st.st_size
            mtime = st.st_mtime
            if oldest is None or mtime < oldest:
                oldest = mtime
            if newest is None or mtime > newest:
                newest = mtime

    return {
        "present": file_count > 0 or root.is_dir(),
        "session_count": file_count,
        "count_kind": "files",
        "total_bytes": total_bytes,
        "oldest_mtime": iso_utc(oldest),
        "newest_mtime": iso_utc(newest),
    }


def scan_sqlite_db(db_path: Path, candidate_tables: tuple[str, ...]) -> dict[str, Any]:
    if not db_path.exists() or db_path.is_symlink() or not db_path.is_file():
        return {
            "present": False,
            "session_count": None,
            "count_kind": "sqlite_rows",
            "total_bytes": 0,
            "oldest_mtime": None,
            "newest_mtime": None,
        }

    total_bytes = 0
    newest: float | None = None
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if p.is_symlink() or not p.is_file():
            continue
        total_bytes += st.st_size
        mtime = st.st_mtime
        if newest is None or mtime > newest:
            newest = mtime

    row_count: int | None = None
    note: str | None = None
    try:
        uri = f"file:{quote(str(db_path))}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=0.5)
        try:
            conn.execute("PRAGMA query_only = ON;")
            conn.execute("PRAGMA trusted_schema = OFF;")
            existing = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table';"
                ).fetchall()
            }
            for table in candidate_tables:
                if table in existing:
                    row = conn.execute(f'SELECT COUNT(*) FROM "{table}";').fetchone()
                    if row is not None:
                        row_count = int(row[0])
                    break
        finally:
            conn.close()
    except sqlite3.Error as exc:
        note = f"could not read sqlite row count ({exc})"

    result: dict[str, Any] = {
        "present": True,
        "session_count": row_count,
        "count_kind": "sqlite_rows",
        "total_bytes": total_bytes,
        "oldest_mtime": None,
        "newest_mtime": iso_utc(newest),
    }
    if note is not None:
        result["note"] = note
    return result


def inspect_claude_retention(settings_path: Path, has_sessions: bool) -> dict[str, Any]:
    retention: dict[str, Any] = {
        "auto_deletes": True,
        "default_days": CLAUDE_DEFAULT_RETENTION_DAYS,
        "configured_days": None,
        "effective_days": CLAUDE_DEFAULT_RETENTION_DAYS,
        "config_key": "cleanupPeriodDays",
        "status": "default_30_days",
        "warning": None,
    }

    if settings_path.is_symlink():
        retention["status"] = "skipped_symlink"
        retention["warning"] = "Claude Code settings.json is a symlink; skipped reading."
        return retention

    if settings_path.is_file():
        try:
            raw = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            retention["status"] = "unreadable_settings"
            retention["warning"] = f"Could not parse Claude Code settings.json ({exc})."
            return retention

        if isinstance(raw, dict) and "cleanupPeriodDays" in raw:
            val = raw["cleanupPeriodDays"]
            if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
                retention["configured_days"] = val
                retention["effective_days"] = val
                retention["status"] = "configured"
                if has_sessions and val <= CLAUDE_DEFAULT_RETENTION_DAYS:
                    retention["warning"] = (
                        f"Claude Code is configured to prune transcripts after {val} day(s)."
                    )
            else:
                retention["configured_days"] = val
                retention["status"] = "invalid_value"
                retention["warning"] = (
                    "cleanupPeriodDays must be an integer >= 1 (0 fails validation in Claude Code)."
                )
            return retention

    if has_sessions:
        retention["warning"] = (
            "cleanupPeriodDays is unset; Claude Code automatically deletes transcripts older than 30 days."
        )
    return retention


def static_indefinite_retention(note: str) -> dict[str, Any]:
    return {
        "auto_deletes": False,
        "default_days": None,
        "configured_days": None,
        "effective_days": None,
        "config_key": None,
        "status": "no_auto_expiry",
        "warning": None,
        "note": note,
    }


def resolve_paths(home: Path, env: dict[str, str], use_env: bool) -> dict[str, Path]:
    claude_dir = (
        Path(env["CLAUDE_CONFIG_DIR"]).expanduser()
        if use_env and env.get("CLAUDE_CONFIG_DIR")
        else home / ".claude"
    )
    codex_dir = (
        Path(env["CODEX_HOME"]).expanduser()
        if use_env and env.get("CODEX_HOME")
        else home / ".codex"
    )
    pi_dir = (
        Path(env["PI_CODING_AGENT_DIR"]).expanduser()
        if use_env and env.get("PI_CODING_AGENT_DIR")
        else home / ".pi" / "agent"
    )
    xdg_data = (
        Path(env["XDG_DATA_HOME"]).expanduser()
        if use_env and env.get("XDG_DATA_HOME")
        else home / ".local" / "share"
    )
    return {
        "claude_projects": claude_dir / "projects",
        "claude_settings": claude_dir / "settings.json",
        "codex_sessions": codex_dir / "sessions",
        "pi_sessions": pi_dir / "sessions",
        "hermes_db": home / ".hermes" / "state.db",
        "antigravity_brain": home / ".gemini" / "antigravity-cli" / "brain",
        "opencode_db": xdg_data / "opencode" / "opencode.db",
    }


def collect_inventory(home: Path, *, use_env: bool = True) -> dict[str, Any]:
    paths = resolve_paths(home, dict(os.environ), use_env=use_env)

    claude_stats = scan_jsonl_dir(paths["claude_projects"])
    claude_retention = inspect_claude_retention(
        paths["claude_settings"], has_sessions=(claude_stats["session_count"] or 0) > 0
    )

    harnesses = [
        {
            "harness": "claude-code",
            "store_display": "${CLAUDE_CONFIG_DIR:-~/.claude}/projects",
            **claude_stats,
            "retention": claude_retention,
        },
        {
            "harness": "codex",
            "store_display": "${CODEX_HOME:-~/.codex}/sessions",
            **scan_jsonl_dir(paths["codex_sessions"]),
            "retention": static_indefinite_retention(
                "No built-in auto-expiry; sessions stay until manually deleted or externally pruned."
            ),
        },
        {
            "harness": "pi",
            "store_display": "${PI_CODING_AGENT_DIR:-~/.pi/agent}/sessions",
            **scan_jsonl_dir(paths["pi_sessions"]),
            "retention": static_indefinite_retention(
                "No built-in auto-expiry unless a community retention extension is installed."
            ),
        },
        {
            "harness": "hermes",
            "store_display": "~/.hermes/state.db",
            **scan_sqlite_db(paths["hermes_db"], ("sessions",)),
            "retention": static_indefinite_retention(
                "No built-in auto-expiry; prune manually with `hermes sessions prune`."
            ),
        },
        {
            "harness": "antigravity",
            "store_display": "~/.gemini/antigravity-cli/brain",
            **scan_jsonl_dir(
                paths["antigravity_brain"], filenames=ANTIGRAVITY_FILENAMES
            ),
            "retention": static_indefinite_retention(
                "No built-in auto-expiry; brain transcripts remain on disk until removed manually."
            ),
        },
        {
            "harness": "opencode",
            "store_display": "${XDG_DATA_HOME:-~/.local/share}/opencode/opencode.db",
            **scan_sqlite_db(paths["opencode_db"], ("session_v2", "session")),
            "retention": static_indefinite_retention(
                "No built-in auto-expiry; sessions stay until manually deleted."
            ),
        },
    ]

    present_harnesses = [h["harness"] for h in harnesses if h["present"]]
    total_bytes = sum(h["total_bytes"] for h in harnesses)
    warnings = [
        {"harness": h["harness"], "message": h["retention"]["warning"]}
        for h in harnesses
        if h["retention"].get("warning")
    ]

    return {
        "schema": "trace-inventory/v1",
        "read_only": True,
        "present_harnesses": present_harnesses,
        "total_bytes": total_bytes,
        "warnings": warnings,
        "harnesses": harnesses,
    }


def format_human(report: dict[str, Any]) -> str:
    lines = [
        "Local coding-agent trace inventory (read-only, metadata-only)",
        "-" * 76,
        f"{'Harness':<13} {'Present':<8} {'Count':<10} {'Size':<11} {'Retention'}",
        "-" * 76,
    ]
    for h in report["harnesses"]:
        present = "yes" if h["present"] else "no"
        cnt = h["session_count"]
        cnt_str = "unknown" if cnt is None else str(cnt)
        size_str = format_bytes(h["total_bytes"]) if h["present"] else "-"
        ret = h["retention"]
        if ret["auto_deletes"]:
            eff = ret["effective_days"]
            if ret["status"] == "configured":
                ret_str = f"auto-deletes after {eff}d (configured)"
            elif ret["status"] == "invalid_value":
                ret_str = "invalid cleanupPeriodDays (must be >= 1)"
            else:
                ret_str = f"auto-deletes after {eff}d (default)"
        else:
            ret_str = "no auto-expiry"
        lines.append(
            f"{h['harness']:<13} {present:<8} {cnt_str:<10} {size_str:<11} {ret_str}"
        )
    lines.append("-" * 76)
    lines.append(f"Total disk usage across detected stores: {format_bytes(report['total_bytes'])}")
    if report["warnings"]:
        lines.append("")
        lines.append("Retention notes:")
        for w in report["warnings"]:
            lines.append(f"  - [{w['harness']}] {w['message']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only metadata inventory of local coding-agent trace stores and retention settings."
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON to stdout."
    )
    parser.add_argument(
        "--home",
        type=Path,
        default=None,
        help="Override home directory (ignores harness env overrides when set; useful for tests).",
    )
    args = parser.parse_args(argv)

    home = args.home.expanduser() if args.home is not None else Path.home()
    report = collect_inventory(home, use_env=(args.home is None))
    if args.json:
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print(format_human(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
