#!/usr/bin/env python3
"""Write GitHub Step Summary, persistent audit history on data-queue, and Discord error alerts.

Alerts Discord ONLY when:
  - the workflow job failed or was cancelled (`--job-status != success`), OR
  - NEW failed PDFs occurred in this run (`failed_now > --before-failed`), OR
  - (Phase 2) NEW unidentified vision items appeared after completing a PDF.

Safe no-op for Discord when DISCORD_WEBHOOK_URL is not configured.
Uses Python stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "items": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _compute_stats(state: dict[str, Any]) -> dict[str, Any]:
    items = state.get("items", {})
    counts = {
        "total_seen": len(items),
        "done_path": 0,
        "done_vision": 0,
        "duplicate_skipped": 0,
        "needs_vision": 0,
        "vision_in_progress": 0,
        "failed": 0,
        "vision_unidentified_pages": 0,
    }
    failed_items: list[dict[str, Any]] = []
    unid_vision_items: list[dict[str, Any]] = []

    for url, rec in items.items():
        status = rec.get("status", "")
        if status == "done":
            counts["done_path"] += 1
        elif status == "duplicate_skipped":
            counts["duplicate_skipped"] += 1
        elif status == "vision_done":
            counts["done_vision"] += 1
            pages = (rec.get("vision") or {}).get("pages") or {}
            bad_pages = [
                int(k)
                for k, v in pages.items()
                if v.get("kind") in {"UNIDENTIFIED", "PARSE_ERROR"}
            ]
            if bad_pages:
                counts["vision_unidentified_pages"] += len(bad_pages)
                unid_vision_items.append(
                    {
                        "url": url,
                        "path": rec.get("path", ""),
                        "bad_pages": sorted(bad_pages)[:15],
                        "bad_page_count": len(bad_pages),
                    }
                )
        elif status == "needs_vision":
            counts["needs_vision"] += 1
        elif status == "vision_in_progress":
            counts["vision_in_progress"] += 1
        elif status == "failed":
            counts["failed"] += 1
            failed_items.append(
                {
                    "url": url,
                    "path": rec.get("path", ""),
                    "error": str(rec.get("error") or "unknown error")[:300],
                    "updated_at": rec.get("updated_at", ""),
                }
            )

    return {
        "counts": counts,
        "failed_items": failed_items,
        "unid_vision_items": unid_vision_items,
    }


def _send_discord(webhook_url: str, content: str) -> None:
    payload = {"content": content[:1950]}
    req = urllib.request.Request(
        webhook_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "VCE-QP-Indexer/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            print(f"Discord alert sent (HTTP {resp.status}).")
    except urllib.error.URLError as exc:
        print(f"WARNING: Discord webhook failed: {exc}", file=sys.stderr)


def _write_step_summary(report: dict[str, Any]) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    c = report["counts"]
    lines = [
        f"## {report['phase'].upper()} Report — `{report['job_status']}`",
        "",
        f"- **Run:** {report['run_url'] or report['run_id'] or 'local'}",
        f"- **Time (UTC):** {report['timestamp']}",
        f"- **Alert triggered:** `{report['alert_triggered']}`"
        + (f" ({', '.join(report['alert_reasons'])})" if report["alert_reasons"] else ""),
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Total URLs seen | {c['total_seen']} |",
        f"| Done (path) | {c['done_path']} |",
        f"| Done (vision) | {c['done_vision']} |",
        f"| Duplicate skipped (saved compute) | {c['duplicate_skipped']} |",
        f"| Pending (`needs_vision`) | {c['needs_vision']} |",
        f"| In progress (`vision_in_progress`) | {c['vision_in_progress']} |",
        f"| Failed PDFs | {c['failed']} (+{report['new_failed']} this run) |",
        f"| Vision unidentified/error pages | {c['vision_unidentified_pages']} (+{report['new_vision_unid_pages']} this run) |",
        "",
    ]
    if report["failed_items"]:
        lines.append("### Failed PDFs (up to 20)")
        for item in report["failed_items"][:20]:
            lines.append(f"- `{item['path'] or item['url']}` — {item['error']}")
        lines.append("")
    if report["unid_vision_items"]:
        lines.append("### Vision PDFs With Unidentified/Error Pages (up to 20)")
        for item in report["unid_vision_items"][:20]:
            lines.append(
                f"- `{item['path'] or item['url']}` — pages {item['bad_pages']} ({item['bad_page_count']} total)"
            )
        lines.append("")

    with open(summary_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write run report, history, step summary, and error-only Discord alert.")
    parser.add_argument("--phase", required=True, choices=["phase1", "phase2"])
    parser.add_argument("--state", default="data/state.json")
    parser.add_argument("--latest", default="data/reports/latest_report.json")
    parser.add_argument("--history", default="data/reports/history.jsonl")
    parser.add_argument("--job-status", default="success")
    parser.add_argument("--before-failed", type=int, default=0)
    parser.add_argument("--before-vision-unid", type=int, default=0)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--run-url", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state = _load_state(Path(args.state))
    stats = _compute_stats(state)
    c = stats["counts"]

    new_failed = max(0, c["failed"] - args.before_failed)
    new_vision_unid = max(0, c["vision_unidentified_pages"] - args.before_vision_unid)

    alert_reasons: list[str] = []
    if args.job_status != "success":
        alert_reasons.append(f"job_{args.job_status}")
    if new_failed > 0:
        alert_reasons.append(f"{new_failed}_new_failed_pdfs")
    if args.phase == "phase2" and new_vision_unid > 0:
        alert_reasons.append(f"{new_vision_unid}_new_unidentified_pages")

    alert_triggered = len(alert_reasons) > 0
    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": args.phase,
        "job_status": args.job_status,
        "run_id": args.run_id,
        "run_url": args.run_url,
        "new_failed": new_failed,
        "new_vision_unid_pages": new_vision_unid,
        "alert_triggered": alert_triggered,
        "alert_reasons": alert_reasons,
        "counts": c,
        "failed_items": stats["failed_items"],
        "unid_vision_items": stats["unid_vision_items"],
    }

    # Save latest report & append compact JSONL history on data-queue
    latest_path = Path(args.latest)
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = latest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(latest_path)

    hist_entry = {k: v for k, v in report.items() if k not in {"failed_items", "unid_vision_items"}}
    hist_entry["failed_sample"] = [f["path"] or f["url"] for f in stats["failed_items"][:5]]
    hist_entry["unid_sample"] = [u["path"] or u["url"] for u in stats["unid_vision_items"][:5]]
    hist_path = Path(args.history)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(hist_entry, ensure_ascii=False) + "\n")

    _write_step_summary(report)

    print(
        f"Report written: phase={args.phase}, status={args.job_status}, "
        f"alert={alert_triggered} ({alert_reasons}), counts={c}"
    )

    webhook = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not alert_triggered:
        print("Clean run — no Discord alert needed.")
        return
    if not webhook:
        print("DISCORD_WEBHOOK_URL secret not set; skipping Discord notification.")
        return

    lines = [
        f"🚨 **VCE QP {args.phase.upper()} Alert** — `{args.job_status}`",
        f"Reason: {', '.join(alert_reasons)}",
        f"Run: {args.run_url or args.run_id or '(unknown)'}",
        f"Counts: done_path={c['done_path']}, done_vision={c['done_vision']}, pending_vision={c['needs_vision'] + c['vision_in_progress']}, failed={c['failed']}, unid_pages={c['vision_unidentified_pages']}",
    ]
    if new_failed > 0 and stats["failed_items"]:
        lines.append("Recent failed PDFs:")
        for item in stats["failed_items"][-5:]:
            lines.append(f"• `{item['path'] or item['url']}` — {item['error'][:120]}")
    if args.phase == "phase2" and new_vision_unid > 0 and stats["unid_vision_items"]:
        lines.append("PDFs with unidentified/error pages:")
        for item in stats["unid_vision_items"][-5:]:
            lines.append(f"• `{item['path'] or item['url']}` — pages {item['bad_pages'][:8]}")

    _send_discord(webhook, "\n".join(lines))


if __name__ == "__main__":
    main()
