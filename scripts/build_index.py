#!/usr/bin/env python3
"""Deterministic compiler: data/state.json -> data/papers.json (for the React app).

Rules:
- Only completed items (`status == "done"` or `status == "vision_done"`) are published.
- Half-scanned PDFs (`needs_vision`, `vision_in_progress`) stay out of live papers.json
  until every page is finished.
- M.Tech. / MTECH papers are always merged under "ME".
- Entries that don't end with .pdf (ignoring #page=N / ?query) are ignored.
- Also tracks a clean `stats` summary for UI status display.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_STATE = Path("data/state.json")
DEFAULT_OUT = Path("data/papers.json")
DEFAULT_WEB_OUT = Path("public/data/papers.json")

ALL_BRANCHES: list[str] = ["CSE", "AIML", "ECE", "EEE", "MECH", "CIVIL", "IT"]


def is_pdf_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    return urllib.parse.unquote(parsed.path).lower().endswith(".pdf")


def normalize_prog_bucket(prog: str | None) -> str | None:
    if not prog:
        return None
    p = re.sub(r"[\s.]", "", prog).upper()
    if p in {"BE", "BTECH"}:
        return "BE"
    if p in {"ME", "MTECH"}:
        return "ME"
    return None


def merge_vision_pages(pages_map: dict[str, dict[str, Any]], base_url: str) -> list[dict[str, Any]]:
    """Collapse consecutive duplicate paper headers into page ranges."""
    papers: list[dict[str, Any]] = []
    last_sig: tuple[Any, ...] | None = None

    for page_key in sorted(pages_map.keys(), key=lambda k: int(k)):
        rec = pages_map[page_key]
        page_num = int(page_key)
        kind = rec.get("kind")

        if kind != "PAPER":
            if kind == "CONT" and papers:
                papers[-1]["page_end"] = page_num
            else:
                last_sig = None
            continue

        subj = str(rec.get("subject") or "UNIDENTIFIED").strip()
        subj_key = re.sub(r"[^a-z0-9]+", "", subj.lower())
        prog = normalize_prog_bucket(rec.get("programme")) or "UNIDENTIFIED"
        depts = rec.get("departments") or ["UNIDENTIFIED"]
        sem = rec.get("semester") or "UNIDENTIFIED"
        year = rec.get("year") if rec.get("year") not in (None, "") else "UNIDENTIFIED"

        sig = (prog, tuple(depts), sem, year, subj_key)
        if sig == last_sig and papers:
            papers[-1]["page_end"] = page_num
            continue

        last_sig = sig
        papers.append(
            {
                "page_start": page_num,
                "page_end": page_num,
                "programme": prog,
                "departments": depts,
                "semester": sem,
                "year": year,
                "subject": subj,
                "missing": [
                    k
                    for k, v in (
                        ("programme", prog),
                        ("departments", depts),
                        ("semester", sem),
                        ("year", year),
                        ("subject", subj),
                    )
                    if v == "UNIDENTIFIED" or v == ["UNIDENTIFIED"]
                ],
                "url": f"{base_url}#page={page_num}",
            }
        )

    return papers


def compile_papers(state: dict[str, Any], all_mode: str = "expand") -> dict[str, Any]:
    tree: dict[str, Any] = {"BE": {}, "ME": {}}
    unidentified: list[dict[str, Any]] = []
    flat_items: list[dict[str, Any]] = []

    items = state.get("items", {})
    counts = {
        "total_urls": len(items),
        "done_path": 0,
        "done_vision": 0,
        "duplicate_skipped": 0,
        "needs_vision": 0,
        "vision_in_progress": 0,
        "failed": 0,
        "published_entries": 0,
        "unidentified_entries": 0,
    }

    for url, rec in items.items():
        if not is_pdf_url(url):
            continue

        status = rec.get("status", "")
        if status == "duplicate_skipped":
            counts["duplicate_skipped"] += 1
            continue
        if status == "needs_vision":
            counts["needs_vision"] += 1
            continue
        if status == "vision_in_progress":
            counts["vision_in_progress"] += 1
            continue
        if status == "failed":
            counts["failed"] += 1
            continue

        if status == "done":
            counts["done_path"] += 1
            pr = rec.get("path_result") or {}
            prog = normalize_prog_bucket(pr.get("programme"))
            depts = pr.get("departments") or []
            sem = pr.get("semester")
            year = pr.get("year")
            rel_path = rec.get("path") or urllib.parse.unquote(urllib.parse.urlsplit(url).path)
            filename = PurePosixPath(rel_path).name

            if not prog or not depts or not sem or year in (None, "", "UNIDENTIFIED") or "UNIDENTIFIED" in (prog, sem) or "UNIDENTIFIED" in depts:
                unidentified.append({"title": filename, "path": rel_path, "url": url, "year": year, "source": "path"})
                counts["unidentified_entries"] += 1
                continue

            target_depts = ALL_BRANCHES if (depts == ["ALL"] and all_mode == "expand") else depts
            entry = {
                "title": filename,
                "path": rel_path,
                "url": url,
                "year": year,
                "source": "path",
            }
            for dept in target_depts:
                tree.setdefault(prog, {}).setdefault(dept, {}).setdefault(sem, []).append(entry)
                flat_items.append({"programme": prog, "department": dept, "semester": sem, **entry})
            counts["published_entries"] += 1

        elif status == "vision_done":
            counts["done_vision"] += 1
            vision = rec.get("vision") or {}
            rel_path = rec.get("path") or urllib.parse.unquote(urllib.parse.urlsplit(url).path)
            merged = merge_vision_pages(vision.get("pages") or {}, url)
            for p in merged:
                page_label = (
                    f"p.{p['page_start']}"
                    if p["page_start"] == p["page_end"]
                    else f"p.{p['page_start']}-{p['page_end']}"
                )
                entry = {
                    "title": p["subject"],
                    "path": f"{rel_path} ({page_label})",
                    "url": p["url"],
                    "year": p["year"],
                    "pages": page_label,
                    "source": "vision",
                }
                if p["missing"]:
                    unidentified.append({**entry, "missing": p["missing"]})
                    counts["unidentified_entries"] += 1
                    continue

                target_depts = ALL_BRANCHES if (p["departments"] == ["ALL"] and all_mode == "expand") else p["departments"]
                for dept in target_depts:
                    tree.setdefault(p["programme"], {}).setdefault(dept, {}).setdefault(p["semester"], []).append(entry)
                    flat_items.append({"programme": p["programme"], "department": dept, "semester": p["semester"], **entry})
                counts["published_entries"] += 1

    # Deterministic sorting inside every bucket (newest year first, then title)
    for prog_bucket in tree.values():
        for dept_bucket in prog_bucket.values():
            for sem, entries in dept_bucket.items():
                entries.sort(key=lambda e: (-(e["year"] if isinstance(e["year"], int) else 0), e["title"].lower()))

    flat_items.sort(
        key=lambda e: (
            e["programme"],
            e["department"],
            e["semester"],
            -(e["year"] if isinstance(e["year"], int) else 0),
            e["title"].lower(),
        )
    )
    unidentified.sort(key=lambda e: e["path"].lower())

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stats": counts,
        "tree": tree,
        "unidentified": unidentified,
        "items_count": len(flat_items),
    }


def write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile data/state.json into data/papers.json.")
    parser.add_argument("--state", default=str(DEFAULT_STATE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--web-out", default=str(DEFAULT_WEB_OUT), help="Also copy to Vite public/data/papers.json if set.")
    parser.add_argument("--all-mode", choices=["expand", "keep"], default="expand")
    parser.add_argument("--min-count", type=int, default=0, help="Fail if published_entries < min-count (publish safety guard).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state_path = Path(args.state)
    if not state_path.exists():
        print(f"State file {state_path} not found; writing empty index.")
        state: dict[str, Any] = {"version": 1, "items": {}}
    else:
        state = json.loads(state_path.read_text(encoding="utf-8"))

    compiled = compile_papers(state, all_mode=args.all_mode)
    pub_count = compiled["stats"]["published_entries"]
    if pub_count < args.min_count:
        raise SystemExit(f"VALIDATION FAILED: published_entries={pub_count} < min_count={args.min_count}")

    write_atomic(Path(args.out), compiled)
    print(f"Wrote {args.out} (published={pub_count}, unidentified={compiled['stats']['unidentified_entries']}, pending_vision={compiled['stats']['needs_vision'] + compiled['stats']['vision_in_progress']})")

    if args.web_out:
        write_atomic(Path(args.web_out), compiled)
        print(f"Wrote {args.web_out}")


if __name__ == "__main__":
    main()
