#!/usr/bin/env python3
"""Scan every page of an unidentified/bundled question-paper PDF using Ollama vision.

Supports:
- Per-page hybrid routing: embedded text shortcut first, grayscale top-crop vision fallback.
- Compact pipe output per page:
    * CONT                                      (continuation page, no new exam header)
    * UNIDENTIFIED                              (unreadable / unclear page)
    * PROGRAMME|DEPT1,DEPT2|SEMESTER|YEAR|SUBJECT
- Automatic per-field UNIDENTIFIED preservation (never drops partial facts).
- Consecutive duplicate header merging + #page=N deep links.

Usage examples:
    # 1. Quick dry-run: inspect page count, text layer, and save header crops to inspect
    python scan_pdf.py --dry-run --save-crops e:\pyq\crops

    # 2. Test first 3 pages with qwen3.5:9b (default)
    python scan_pdf.py --pages 1-3 --save e:\pyq\scan_test.json

    # 3. Scan every page of a bundled PDF and retry unclear crops as full pages
    python scan_pdf.py --pdf https://...pdf --fallback-full --save e:\pyq\scan_full.json

    # 4. Compare speed/accuracy with qwen3.5:2b
    python scan_pdf.py --model qwen3.5:2b --pages 1-3 --save e:\pyq\scan_2b.json
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Reuse normalization & Ollama helpers from classify_papers.py in the same directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from classify_papers import (
    OLLAMA_URL,
    check_ollama,
    http_json,
    normalize_departments,
    normalize_programme,
    normalize_semester,
    normalize_year,
)

DEFAULT_MODEL = "qwen3.5:9b"
DEFAULT_PDF_URL = (
    "https://erp.vce.ac.in/qp/Bachelor%20of%20Engineering/2023/"
    "Library-Question%20Papers-29092023/Library%20Question%20Papers4-29092023.pdf"
)

UNKNOWN_TOKENS = {"UNIDENTIFIED", "UNKNOWN", "UNK", "N/A", "NA", "NONE", "?"}

# ---------------------------------------------------------------------------
# Prompts (kept byte-for-byte identical across calls)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_PAGE_VISION = """\
You inspect the top header or page image of an academic exam question-paper PDF page.
Decide if this page contains the START/HEADER of an exam question paper (or an index listing a paper), including programme, branch/department, semester, exam year, and subject title.

Output format — EXACTLY one line and nothing else:
- If this page is a continuation page with questions only (no exam header/title block):
  CONT
- If the image is blank/unreadable and you cannot extract any exam header info:
  UNIDENTIFIED
- If this page HAS an exam paper header:
  PROGRAMME|DEPT1,DEPT2|SEMESTER|YEAR|SUBJECT

Field rules (use UNIDENTIFIED for ANY individual field that is missing or unreadable; never guess):
- PROGRAMME: "BE" (B.E.), "ME" (M.E.), "MTECH" (M.Tech.), or UNIDENTIFIED.
- DEPT: uppercase short codes (e.g. CSE, AIML, ECE, EEE, MECH, CIVIL, IT). Remove dots (e.g. C.S.E. -> CSE, Mech. Engg. -> MECH). Multiple comma-separated. Use ALL for all branches/common to all. Use UNIDENTIFIED if missing.
- SEMESTER: Roman numeral I, II, III, IV, V, VI, VII, or VIII (convert 1-8 to Roman; ignore set/paper codes after SEM). Use UNIDENTIFIED if missing.
- YEAR: 4-digit exam calendar year (e.g. 2023, 2024). Do NOT confuse with year of study (e.g. II Year). Use UNIDENTIFIED if missing.
- SUBJECT: exact subject/course title from the header (no pipes "|"). Use UNIDENTIFIED if missing."""

SYSTEM_PROMPT_PAGE_TEXT = (
    SYSTEM_PROMPT_PAGE_VISION.replace(
        "You inspect the top header or page image of an academic exam question-paper PDF page.",
        "You inspect the extracted text of an academic exam question-paper PDF page.",
    ).replace(
        "If the image is blank/unreadable",
        "If the text is blank/garbled",
    )
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _import_fitz() -> Any:
    try:
        import pymupdf  # type: ignore
        return pymupdf
    except ImportError:
        try:
            import fitz  # type: ignore
            return fitz
        except ImportError:
            print("ERROR: pymupdf is not installed. Run: python -m pip install pymupdf", file=sys.stderr)
            sys.exit(1)


def resolve_pdf(source: str) -> tuple[Path, str]:
    """Return (local_pdf_path, display_url_or_path). Downloads HTTP(S) URLs to a temp cache."""
    if source.lower().startswith(("http://", "https://")):
        cache_dir = Path(tempfile.gettempdir()) / "pyq_pdf_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
        local_path = cache_dir / f"{digest}.pdf"
        if not local_path.exists() or local_path.stat().st_size == 0:
            print(f"Downloading PDF: {source}")
            req = urllib.request.Request(source, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            local_path.write_bytes(data)
            print(f"Saved to cache : {local_path} ({len(data) / 1024:.1f} KB)")
        else:
            print(f"Using cached   : {local_path} ({local_path.stat().st_size / 1024:.1f} KB)")
        return local_path, source

    p = Path(source).expanduser().resolve()
    if not p.exists():
        print(f"ERROR: Local PDF not found: {p}", file=sys.stderr)
        sys.exit(1)
    return p, str(p)


def parse_page_selection(spec: str, total_pages: int) -> list[int]:
    """Parse 'all', '1-5', or '1,3,5-7' into sorted 0-indexed page numbers."""
    spec = spec.strip().lower()
    if spec == "all":
        return list(range(total_pages))

    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_str, b_str = part.split("-", 1)
            a, b = int(a_str), int(b_str)
            for p in range(max(1, a), min(total_pages, b) + 1):
                pages.add(p - 1)
        else:
            p = int(part)
            if 1 <= p <= total_pages:
                pages.add(p - 1)
    return sorted(pages)


def render_page_png(
    fitz: Any,
    page: Any,
    dpi: int,
    crop_ratio: float,
    max_width: int,
) -> tuple[bytes, int, int]:
    """Render top crop (or full page when crop_ratio>=1.0) as grayscale PNG bytes."""
    rect = page.rect
    clip = fitz.Rect(0, 0, rect.width, rect.height * min(max(crop_ratio, 0.1), 1.0))

    zoom = dpi / 72.0
    est_width = rect.width * zoom
    if max_width > 0 and est_width > max_width:
        zoom = max_width / rect.width

    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY, clip=clip, alpha=False)
    return pix.tobytes("png"), pix.width, pix.height


def _is_unknown(token: str) -> bool:
    return token.strip().upper() in UNKNOWN_TOKENS


def parse_page_output(raw_text: str) -> dict[str, Any]:
    """Parse CONT, UNIDENTIFIED, or PROGRAMME|DEPTS|SEM|YEAR|SUBJECT."""
    cleaned = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"```[a-zA-Z]*", "", cleaned).replace("```", "")
    lines = [ln.strip().strip("`'\"*") for ln in cleaned.split("\n") if ln.strip()]
    if not lines:
        return {"kind": "PARSE_ERROR", "error": "Empty output", "parsed": None, "line": ""}

    # Prefer a line with pipes, otherwise inspect first line
    line = next((ln for ln in lines if "|" in ln), lines[0])
    line = re.sub(r"^(?:output|answer|result|response)\s*[:\-]\s*", "", line, flags=re.IGNORECASE).strip()

    upper = line.upper().strip(" .:")
    if upper in {"CONT", "CONTINUATION", "CONTINUE"}:
        return {"kind": "CONT", "error": None, "parsed": None, "line": line}
    if upper in UNKNOWN_TOKENS:
        return {"kind": "UNIDENTIFIED", "error": None, "parsed": None, "line": line}

    parts = [p.strip() for p in line.split("|")]
    if len(parts) != 5:
        return {
            "kind": "PARSE_ERROR",
            "error": f"Expected 5 pipe fields (or CONT/UNIDENTIFIED), got {len(parts)} ({line!r})",
            "parsed": None,
            "line": line,
        }

    raw_prog, raw_depts, raw_sem, raw_year, raw_subj = parts

    cleaned_prog = re.sub(r"[\s.]", "", raw_prog).upper()
    if _is_unknown(raw_prog):
        prog = "UNIDENTIFIED"
    elif cleaned_prog in {"MTECH", "BTECH", "MBA", "MCA"}:
        prog = cleaned_prog
    else:
        prog = normalize_programme(raw_prog)

    if _is_unknown(raw_depts):
        depts = ["UNIDENTIFIED"]
    else:
        norm_d = re.sub(r"\.", "", raw_depts)
        norm_d = re.sub(r"\bMECH(?:ANICAL)?\s*ENGG?\b", "MECH", norm_d, flags=re.IGNORECASE)
        depts = normalize_departments(norm_d)

    sem = "UNIDENTIFIED" if _is_unknown(raw_sem) else normalize_semester(raw_sem)
    year = "UNIDENTIFIED" if _is_unknown(raw_year) else normalize_year(raw_year)
    subj = "UNIDENTIFIED" if (not raw_subj or _is_unknown(raw_subj)) else re.sub(r"\s+", " ", raw_subj).strip()

    if prog is None:
        prog = "UNIDENTIFIED"
    if depts is None:
        depts = ["UNIDENTIFIED"]
    if sem is None:
        sem = "UNIDENTIFIED"
    if year is None:
        year = "UNIDENTIFIED"

    missing = []
    if prog == "UNIDENTIFIED":
        missing.append("programme")
    if depts == ["UNIDENTIFIED"]:
        missing.append("departments")
    if sem == "UNIDENTIFIED":
        missing.append("semester")
    if year == "UNIDENTIFIED":
        missing.append("year")
    if subj == "UNIDENTIFIED":
        missing.append("subject")

    kind = "PAPER" if len(missing) < 5 else "UNIDENTIFIED"
    return {
        "kind": kind,
        "error": None,
        "line": line,
        "parsed": {
            "programme": prog,
            "departments": depts,
            "semester": sem,
            "year": year,
            "subject": subj,
            "missing": missing,
        },
    }


def call_ollama_page(
    ollama_url: str,
    model: str,
    png_bytes: bytes | None,
    page_text: str | None,
    think: bool,
    keep_alive: str,
    num_ctx: int,
    hints: str,
) -> dict[str, Any]:
    if png_bytes is not None:
        user_msg: dict[str, Any] = {
            "role": "user",
            "content": f"Extract header metadata from this page image.{hints}",
            "images": [base64.b64encode(png_bytes).decode("ascii")],
        }
        system_prompt = SYSTEM_PROMPT_PAGE_VISION
    else:
        user_msg = {
            "role": "user",
            "content": f"Extract header metadata from this page text.{hints}\n\n{(page_text or '')[:3000]}",
        }
        system_prompt = SYSTEM_PROMPT_PAGE_TEXT

    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "think": think,
        "keep_alive": keep_alive,
        "messages": [
            {"role": "system", "content": system_prompt},
            user_msg,
        ],
        "options": {
            "temperature": 0,
            "num_ctx": num_ctx,
            "num_predict": 1024 if think else 48,
        },
    }

    t0 = time.perf_counter()
    resp = http_json(f"{ollama_url.rstrip('/')}/api/chat", payload=payload, timeout=300)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    msg = resp.get("message", {})
    prompt_tok = int(resp.get("prompt_eval_count") or 0)
    eval_tok = int(resp.get("eval_count") or 0)
    eval_ns = int(resp.get("eval_duration") or 0)
    tok_s = (eval_tok / (eval_ns / 1e9)) if eval_ns > 0 else 0.0

    return {
        "content": msg.get("content", ""),
        "wall_ms": wall_ms,
        "prompt_tokens": prompt_tok,
        "eval_tokens": eval_tok,
        "tok_per_s": tok_s,
    }


def merge_and_build_tree(page_records: list[dict[str, Any]], source_url: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collapse consecutive duplicate headers and build BE/ME/UNIDENTIFIED tree."""
    papers: list[dict[str, Any]] = []
    last_sig: tuple[Any, ...] | None = None

    for rec in page_records:
        page_num = rec["page"]
        if rec["kind"] != "PAPER" or not rec["parsed"]:
            if rec["kind"] == "CONT" and papers:
                papers[-1]["page_end"] = page_num
            else:
                last_sig = None
            continue

        p = rec["parsed"]
        subj_key = re.sub(r"[^a-z0-9]+", "", p["subject"].lower())
        sig = (p["programme"], tuple(p["departments"]), p["semester"], p["year"], subj_key)
        if sig == last_sig and papers:
            papers[-1]["page_end"] = page_num
            continue

        last_sig = sig
        papers.append(
            {
                "page_start": page_num,
                "page_end": page_num,
                **p,
                "url": f"{source_url}#page={page_num}" if source_url.lower().startswith(("http://", "https://")) else f"{source_url}#page={page_num}",
            }
        )

    tree: dict[str, Any] = {"BE": {}, "ME": {}, "MTECH": {}, "UNIDENTIFIED": []}
    for paper in papers:
        entry = {
            "title": paper["subject"],
            "url": paper["url"],
            "year": paper["year"],
            "pages": f"{paper['page_start']}" if paper["page_start"] == paper["page_end"] else f"{paper['page_start']}-{paper['page_end']}",
        }
        if paper["missing"]:
            tree["UNIDENTIFIED"].append({**entry, "known": {k: paper[k] for k in ("programme", "departments", "semester", "year", "subject") if k not in paper["missing"]}, "missing": paper["missing"]})
        else:
            prog_bucket = tree.setdefault(paper["programme"], {})
            for dept in paper["departments"]:
                dept_bucket = prog_bucket.setdefault(dept, {})
                dept_bucket.setdefault(paper["semester"], []).append(entry)

    return papers, tree


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan PDF pages with Ollama vision/text to identify bundled papers.")
    parser.add_argument("--pdf", default=DEFAULT_PDF_URL, help="Local PDF path or HTTP(S) URL.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama vision model (default: {DEFAULT_MODEL}).")
    parser.add_argument("--pages", default="all", help="Page selection: 'all', '1-3', or '1,3,5-7' (default: all).")
    parser.add_argument("--dpi", type=int, default=120, help="Render DPI for grayscale PNG (default: 120).")
    parser.add_argument("--crop-ratio", type=float, default=0.35, help="Top page fraction to crop (1.0 = full page, default: 0.35).")
    parser.add_argument("--max-width", type=int, default=1024, help="Max PNG width in pixels (default: 1024).")
    parser.add_argument("--fallback-full", action="store_true", help="If crop returns UNIDENTIFIED/PARSE_ERROR, retry full page.")
    parser.add_argument("--no-text-shortcut", action="store_true", help="Always use vision even if page has embedded text.")
    parser.add_argument("--text-threshold", type=int, default=40, help="Min embedded text chars to use text shortcut (default: 40).")
    parser.add_argument("--think", action="store_true", help="Enable Qwen3.5 thinking mode (default: off).")
    parser.add_argument("--context-prog", default=None, help="Optional known programme hint from path (e.g. BE).")
    parser.add_argument("--context-year", default=None, help="Optional known year hint from path (e.g. 2023).")
    parser.add_argument("--save-crops", default=None, help="Directory to save rendered PNG images for inspection.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect PDF text/page count & optionally save crops without calling Ollama.")
    parser.add_argument("--num-ctx", type=int, default=4096, help="Ollama context window (default: 4096 for vision).")
    parser.add_argument("--keep-alive", default="15m", help="Ollama keep_alive duration (default: 15m).")
    parser.add_argument("--ollama-url", default=OLLAMA_URL, help=f"Ollama base URL (default: {OLLAMA_URL}).")
    parser.add_argument("--save", default=None, help="Optional JSON path to save scan results.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fitz = _import_fitz()

    pdf_path, source_url = resolve_pdf(args.pdf)
    doc = fitz.open(str(pdf_path))
    total_pages = len(doc)
    selected = parse_page_selection(args.pages, total_pages)

    print(f"PDF pages      : {total_pages} (scanning {len(selected)}: {[p + 1 for p in selected]})")
    print(f"Render config  : dpi={args.dpi}, crop_ratio={args.crop_ratio}, max_width={args.max_width}, grayscale")

    if args.save_crops:
        crop_dir = Path(args.save_crops)
        crop_dir.mkdir(parents=True, exist_ok=True)
    else:
        crop_dir = None

    if args.dry_run:
        print("-" * 80)
        for idx in selected:
            page = doc[idx]
            txt = page.get_text().strip()
            png_bytes, w, h = render_page_png(fitz, page, args.dpi, args.crop_ratio, args.max_width)
            if crop_dir:
                out_png = crop_dir / f"page_{idx + 1:02d}_crop.png"
                out_png.write_bytes(png_bytes)
            first_line = txt.replace("\n", " ")[:80] if txt else "(no embedded text — scanned)"
            print(f"Page {idx + 1:2d}: text_chars={len(txt):4d} | png={w}x{h} ({len(png_bytes)/1024:.1f} KB) | {first_line}")
        doc.close()
        return

    check_ollama(args.ollama_url, args.model)

    hints_parts = []
    if args.context_prog:
        hints_parts.append(f"path programme hint={args.context_prog}")
    if args.context_year:
        hints_parts.append(f"path year hint={args.context_year}")
    hints = f" (Fallback only if absent on page: {', '.join(hints_parts)})" if hints_parts else ""

    print(f"Model          : {args.model} | think={'on' if args.think else 'off'}")
    print("-" * 80)

    page_records: list[dict[str, Any]] = []
    total_wall_ms = 0.0

    for idx in selected:
        page_num = idx + 1
        page = doc[idx]
        txt = page.get_text().strip()
        use_text = (not args.no_text_shortcut) and len(txt) >= args.text_threshold

        png_bytes = None
        w = h = 0
        if use_text:
            mode = "text"
            call = call_ollama_page(args.ollama_url, args.model, None, txt, args.think, args.keep_alive, args.num_ctx, hints)
        else:
            mode = f"vision-crop({args.crop_ratio})"
            png_bytes, w, h = render_page_png(fitz, page, args.dpi, args.crop_ratio, args.max_width)
            if crop_dir:
                (crop_dir / f"page_{page_num:02d}_crop.png").write_bytes(png_bytes)
            call = call_ollama_page(args.ollama_url, args.model, png_bytes, None, args.think, args.keep_alive, args.num_ctx, hints)

        result = parse_page_output(call["content"])
        wall_ms = call["wall_ms"]
        prompt_tok = call["prompt_tokens"]
        eval_tok = call["eval_tokens"]
        tok_s = call["tok_per_s"]

        if args.fallback_full and (not use_text) and args.crop_ratio < 1.0 and result["kind"] in {"UNIDENTIFIED", "PARSE_ERROR"}:
            mode = "vision-full(fallback)"
            full_bytes, w, h = render_page_png(fitz, page, args.dpi, 1.0, args.max_width)
            if crop_dir:
                (crop_dir / f"page_{page_num:02d}_full.png").write_bytes(full_bytes)
            fb_call = call_ollama_page(args.ollama_url, args.model, full_bytes, None, args.think, args.keep_alive, args.num_ctx, hints)
            wall_ms += fb_call["wall_ms"]
            prompt_tok += fb_call["prompt_tokens"]
            eval_tok += fb_call["eval_tokens"]
            tok_s = fb_call["tok_per_s"]
            result = parse_page_output(fb_call["content"])
            raw_out = fb_call["content"]
        else:
            raw_out = call["content"]

        total_wall_ms += wall_ms
        dim_str = f" {w}x{h}" if not use_text else ""
        print(f"[p.{page_num:02d}] {result['kind']:12s} | {mode}{dim_str} | {wall_ms:.0f} ms (in={prompt_tok}, out={eval_tok}, {tok_s:.1f} tok/s)")
        print(f"       Raw : {raw_out!r}")
        if result["parsed"]:
            print(f"       Info: {result['parsed']}")
        elif result["error"]:
            print(f"       Err : {result['error']}")

        page_records.append(
            {
                "page": page_num,
                "mode": mode,
                "text_chars": len(txt),
                "kind": result["kind"],
                "raw": raw_out,
                "parsed": result["parsed"],
                "error": result["error"],
                "wall_ms": round(wall_ms, 1),
                "prompt_tokens": prompt_tok,
                "eval_tokens": eval_tok,
                "tok_per_s": round(tok_s, 2),
            }
        )

    doc.close()

    papers, tree = merge_and_build_tree(page_records, source_url)
    print("=" * 80)
    print(f"Scanned {len(selected)}/{total_pages} pages in {total_wall_ms/1000:.1f} s (avg {total_wall_ms/max(len(selected),1)/1000:.1f} s/page)")
    print(f"Detected papers: {len(papers)}")
    print("=" * 80)
    print(json.dumps(tree, indent=2))

    if args.save:
        report = {
            "source": source_url,
            "model": args.model,
            "total_pages": total_pages,
            "scanned_pages": len(selected),
            "dpi": args.dpi,
            "crop_ratio": args.crop_ratio,
            "max_width": args.max_width,
            "total_wall_ms": round(total_wall_ms, 1),
            "pages": page_records,
            "papers": papers,
            "tree": tree,
        }
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved report to {args.save}")


if __name__ == "__main__":
    main()
