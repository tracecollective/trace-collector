#!/usr/bin/env python3
"""Rank and summarize `trace-collector discover --allow-root <dir> --signals --json` output.

Reads strictly metadata-only discovery JSON from stdin or `--input` and outputs
ranked shortlists for local trace triage (tool errors, non-completed stop reasons,
heaviest sessions, and per-harness / per-origin rollups).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

NON_COMPLETED_STOP_REASONS = frozenset(
    {"cancelled", "errored", "context_limit", "max_tokens", "refused", "timed_out"}
)


def format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes}B"
    value = float(num_bytes)
    for unit in ("KB", "MB", "GB", "TB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TB":
            return f"{value:.1f}{unit}"
    return f"{num_bytes}B"


def session_summary(s: dict[str, Any]) -> dict[str, Any]:
    sig = s.get("signals") or {}
    tool_calls = int(sig.get("tool_calls") or 0)
    with_status = int(sig.get("tool_results_with_status") or 0)
    errors = int(sig.get("tool_errors") or 0)
    err_rate = round(errors / with_status, 4) if with_status > 0 else None
    status_coverage = round(with_status / tool_calls, 4) if tool_calls > 0 else None
    return {
        "harness": s.get("harness", "unknown"),
        "path": s.get("path"),
        "session_id": s.get("session_id"),
        "size_bytes": int(s.get("size_bytes") or 0),
        "record_count": int(s.get("record_count") or 0),
        "origin": sig.get("origin") or "unknown",
        "user_turns": int(sig.get("user_turns") or 0),
        "tool_calls": tool_calls,
        "tool_results_with_status": with_status,
        "tool_status_coverage": status_coverage,
        "tool_errors": errors,
        "tool_error_rate": err_rate,
        "last_tool_errored": sig.get("last_tool_errored"),
        "last_stop_reason": sig.get("last_stop_reason"),
    }


def _row_key(r: dict[str, Any]) -> tuple[Any, Any]:
    return (r["path"], r["session_id"])


def triage(report: dict[str, Any], *, top: int) -> tuple[int, dict[str, Any]]:
    sessions = report.get("sessions")
    if not isinstance(sessions, list):
        return (
            1,
            {
                "ok": False,
                "error": "Input JSON does not look like `trace-collector discover --json` output (missing `sessions` array).",
            },
        )

    missing_signals = sum(1 for s in sessions if not isinstance(s.get("signals"), dict))
    if sessions and missing_signals == len(sessions):
        return (
            1,
            {
                "ok": False,
                "error": "Discovery JSON has no `signals` blocks. Re-run `trace-collector discover --allow-root <dir> --signals --json`.",
            },
        )

    rows = [session_summary(s) for s in sessions]

    by_harness: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "sessions": 0,
            "coding_sessions": 0,
            "automatic_review_sessions": 0,
            "user_turns": 0,
            "tool_calls": 0,
            "tool_results_with_status": 0,
            "tool_errors": 0,
            "sessions_without_tool_status": 0,
            "non_completed_endings": 0,
            "ended_on_tool_error": 0,
        }
    )
    origins: Counter[str] = Counter()
    stop_reasons: Counter[str] = Counter()
    total_coding_sessions = 0
    total_auto_review_sessions = 0

    for r in rows:
        h = by_harness[r["harness"]]
        h["sessions"] += 1
        if r["origin"] == "automatic_review":
            h["automatic_review_sessions"] += 1
            total_auto_review_sessions += 1
        else:
            h["coding_sessions"] += 1
            total_coding_sessions += 1
        h["user_turns"] += r["user_turns"]
        h["tool_calls"] += r["tool_calls"]
        h["tool_results_with_status"] += r["tool_results_with_status"]
        h["tool_errors"] += r["tool_errors"]
        if r["tool_calls"] > 0 and r["tool_results_with_status"] == 0:
            h["sessions_without_tool_status"] += 1
        sr = r["last_stop_reason"] or "absent"
        stop_reasons[sr] += 1
        if sr in NON_COMPLETED_STOP_REASONS:
            h["non_completed_endings"] += 1
        if r["last_tool_errored"] is True:
            h["ended_on_tool_error"] += 1
        origins[r["origin"]] += 1

    harness_summary: dict[str, Any] = {}
    for name, stats in sorted(by_harness.items()):
        tc = stats["tool_calls"]
        ws = stats["tool_results_with_status"]
        stats["tool_status_coverage"] = round(ws / tc, 4) if tc > 0 else None
        stats["tool_error_rate"] = (
            round(stats["tool_errors"] / ws, 4) if ws > 0 else None
        )
        harness_summary[name] = stats

    highest_tool_errors = sorted(
        (r for r in rows if r["tool_errors"] > 0),
        key=lambda r: (r["tool_errors"], r["tool_error_rate"] or 0.0, r["tool_calls"]),
        reverse=True,
    )[:top]

    non_completed = sorted(
        (r for r in rows if r["last_stop_reason"] in NON_COMPLETED_STOP_REASONS),
        key=lambda r: (r["tool_errors"], r["user_turns"], r["tool_calls"]),
        reverse=True,
    )[:top]

    ended_on_tool_error = sorted(
        (r for r in rows if r["last_tool_errored"] is True),
        key=lambda r: (r["tool_errors"], r["tool_calls"], r["user_turns"]),
        reverse=True,
    )[:top]

    heaviest_sessions = sorted(
        (r for r in rows if r["origin"] != "automatic_review"),
        key=lambda r: (r["user_turns"], r["tool_calls"], r["size_bytes"]),
        reverse=True,
    )[:top]

    buckets: list[tuple[str, list[dict[str, Any]]]] = [
        ("highest_tool_errors", highest_tool_errors),
        ("non_completed_endings", non_completed),
        ("ended_on_tool_error", ended_on_tool_error),
        ("heaviest_sessions", heaviest_sessions),
    ]

    # Compute every matching reason per session so multi-signal sessions keep full context.
    highest_error_keys = {_row_key(r) for r in highest_tool_errors}
    heaviest_keys = {_row_key(r) for r in heaviest_sessions}

    def matching_reasons(r: dict[str, Any]) -> list[str]:
        key = _row_key(r)
        reasons: list[str] = []
        if key in highest_error_keys:
            reasons.append("highest_tool_errors")
        if r["last_stop_reason"] in NON_COMPLETED_STOP_REASONS:
            reasons.append("non_completed_endings")
        if r["last_tool_errored"] is True:
            reasons.append("ended_on_tool_error")
        if key in heaviest_keys:
            reasons.append("heaviest_sessions")
        return reasons

    # Select shortlisted sessions round-robin across buckets so no single bucket starves the others.
    shortlist: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, Any]] = set()
    cursors = [0] * len(buckets)
    while len(shortlist) < top:
        picked_in_round = False
        for b_idx, (_, bucket) in enumerate(buckets):
            if len(shortlist) >= top:
                break
            while cursors[b_idx] < len(bucket):
                candidate = bucket[cursors[b_idx]]
                cursors[b_idx] += 1
                key = _row_key(candidate)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                shortlist.append({"reasons": matching_reasons(candidate), **candidate})
                picked_in_round = True
                break
        if not picked_in_round:
            break

    return (
        0,
        {
            "ok": True,
            "schema": "trace-triage/v1",
            "allow_roots": report.get("allow_roots", []),
            "total_sessions": len(rows),
            "coding_sessions": total_coding_sessions,
            "automatic_review_sessions": total_auto_review_sessions,
            "scanned_files": report.get("scanned_files"),
            "skipped_outside_roots": report.get("skipped_outside_roots"),
            "missing_signals_count": missing_signals,
            "by_origin": dict(origins),
            "by_stop_reason": dict(stop_reasons),
            "by_harness": harness_summary,
            "shortlist": shortlist,
            "rankings": {
                "highest_tool_errors": highest_tool_errors,
                "non_completed_endings": non_completed,
                "ended_on_tool_error": ended_on_tool_error,
                "heaviest_sessions": heaviest_sessions,
            },
        },
    )


def format_human(data: dict[str, Any]) -> str:
    if not data.get("ok"):
        return f"error: {data.get('error', 'unknown error')}"
    lines = [
        (
            f"Trace signal triage ({data['total_sessions']} session(s): "
            f"{data['coding_sessions']} coding, {data['automatic_review_sessions']} automatic_review)"
        ),
        "-" * 72,
        f"Origins:      {data['by_origin']}",
        f"Stop reasons: {data['by_stop_reason']}",
        "",
        "By harness:",
    ]
    for name, st in data["by_harness"].items():
        rate = (
            f"{st['tool_error_rate'] * 100:.1f}%"
            if st["tool_error_rate"] is not None
            else "unknown"
        )
        cov = (
            f"{st['tool_status_coverage'] * 100:.1f}%"
            if st["tool_status_coverage"] is not None
            else "n/a"
        )
        lines.append(
            f"  - {name}: {st['sessions']} sessions "
            f"({st['coding_sessions']} coding, {st['automatic_review_sessions']} automatic_review), "
            f"{st['user_turns']} user turns, {st['tool_calls']} tool calls, "
            f"{st['tool_errors']} tool errors (rate: {rate}, status coverage: {cov}), "
            f"{st['non_completed_endings']} non-completed"
        )
    if data["shortlist"]:
        lines.append("")
        lines.append("Suggested shortlist to prepare & inspect:")
        for idx, s in enumerate(data["shortlist"], 1):
            label = s["session_id"] or Path(str(s["path"])).name
            reasons = ",".join(s["reasons"])
            size_str = format_bytes(s["size_bytes"])
            end_err = (
                "yes"
                if s["last_tool_errored"] is True
                else ("no" if s["last_tool_errored"] is False else "unknown")
            )
            lines.append(
                f"  {idx}. [{reasons}] {s['harness']} ({s['origin']}) {label} — "
                f"size={size_str}, turns={s['user_turns']}, calls={s['tool_calls']}, "
                f"errors={s['tool_errors']}/{s['tool_results_with_status']}, "
                f"ended_on_tool_error={end_err}, stop={s['last_stop_reason'] or 'absent'}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rank and summarize `trace-collector discover --signals --json` output."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to discovery JSON file (reads stdin when omitted).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=8,
        help="Maximum sessions per ranking bucket and suggested shortlist (default: 8).",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON to stdout."
    )
    args = parser.parse_args(argv)

    try:
        raw_text = (
            args.input.read_text(encoding="utf-8")
            if args.input is not None
            else sys.stdin.read()
        )
        parsed = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        err = {"ok": False, "error": f"Failed to parse discovery JSON: {exc}"}
        if args.json:
            json.dump(err, sys.stdout, indent=2)
            sys.stdout.write("\n")
        else:
            print(f"error: {err['error']}", file=sys.stderr)
        return 1

    code, result = triage(parsed, top=max(1, args.top))
    if args.json:
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        stream = sys.stdout if code == 0 else sys.stderr
        print(format_human(result), file=stream)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
