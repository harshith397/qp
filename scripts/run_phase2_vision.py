#!/usr/bin/env python3
"""Phase 2: Resumable page-by-page PDF vision scanner with auto-rotation.

Reads data/state.json and processes ONLY items with status in
{"needs_vision", "vision_in_progress"}. Exits immediately in <1s if none exist.

Key features:
- Per-page checkpointing (`vision.next_page`) so a cancelled 98-page PDF resumes seamlessly.
- Per-page hybrid routing: embedded text shortcut first, grayscale top-crop vision fallback.
- Orientation recovery: ONLY when a top crop returns UNIDENTIFIED/PARSE_ERROR, sends a tiny
  512px full-page thumbnail asking for 0|90|180|270 clockwise rotation, rotates the page in
  memory with Pillow, re-crops the top 35%, and retries extraction (plus full-page fallback).
- M.Tech. / MTECH is always merged into "ME".
- Optional --git-commit checkpoints state.json to --branch (data-queue) every --commit-every pages.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from classify_papers import (
    OLLAMA_URL,
    check_ollama,
    http_json,
    normalize_departments,
    normalize_semester,
    normalize_year,
)

DEFAULT_MODEL = "qwen3.5:9b"
DEFAULT_STATE = Path("data/state.json")
UNKNOWN_TOKENS = {"UNIDENTIFIED", "UNKNOWN", "UNK", "N/A", "NA", "NONE", "?"}

SYSTEM_PROMPT_PAGE_VISION = """\
You inspect the top header or page image of an academic exam question-paper PDF page.
Decide if this page contains the START/HEADER of an exam question paper (including programme, branch/department, semester, exam year, and subject title).

Output format — EXACTLY one line and nothing else:
- If continuation page with questions only (no exam header/title block):
  CONT
- If image is blank, sideways/upside-down, or unreadable:
  UNIDENTIFIED
- If page HAS a readable exam paper header:
  PROGRAMME|DEPT1,DEPT2|SEMESTER|YEAR|SUBJECT

Field rules (use UNIDENTIFIED for ANY missing/unreadable field; never guess):
- PROGRAMME: "BE" (B.E./B.Tech.) or "ME" (M.E./M.Tech.). Merge M.Tech. into "ME".
- DEPT: use exact uppercase BE codes CIVIL, CSE (also CS), AIML (also CSM/CSE-AIML/AI&ML), ECE, EEE, IT (also I T / I.T.), MECH (also Mech. Engg.). Comma-separated for multiple. Use ALL for Open Electives (OE, OE-I..IV) or all branches.
- SEMESTER: Roman numeral I, II, III, IV, V, VI, VII, or VIII (convert 1-8; ignore codes after SEM).
- YEAR: 4-digit exam calendar year (e.g. 2023, 2024, 2025). If TWO exam years appear (e.g. Dec-2024 Jan-2025), pick the LATER year (2025). Do NOT confuse with year of study.
- SUBJECT: exact subject title from the header (no pipes "|")."""

SYSTEM_PROMPT_PAGE_TEXT = SYSTEM_PROMPT_PAGE_VISION.replace(
    "You inspect the top header or page image of an academic exam question-paper PDF page.",
    "You inspect the extracted text of an academic exam question-paper PDF page.",
).replace(
    "If image is blank, sideways/upside-down, or unreadable:",
    "If text is blank or garbled:",
)

SYSTEM_PROMPT_ORIENTATION = (
    "Look at this scanned exam page thumbnail. How many degrees CLOCKWISE must it be rotated "
    "so that the text is upright and readable left-to-right?\n"
    "Output EXACTLY one number and nothing else: 0, 90, 180, or 270."
)


def _import_pymupdf() -> Any:
    try:
        import pymupdf  # type: ignore
        return pymupdf
    except ImportError:
        import fitz  # type: ignore
        return fitz


def _rotate_png_clockwise(png_bytes: bytes, angle_cw: int) -> bytes:
    if angle_cw % 360 == 0:
        return png_bytes
    from PIL import Image

    with Image.open(io.BytesIO(png_bytes)) as img:
        rotated = img.rotate(-angle_cw, expand=True)
        buf = io.BytesIO()
        rotated.save(buf, format="PNG")
        return buf.getvalue()


def _crop_top_png(png_bytes: bytes, crop_ratio: float) -> bytes:
    if crop_ratio >= 1.0:
        return png_bytes
    from PIL import Image

    with Image.open(io.BytesIO(png_bytes)) as img:
        w, h = img.size
        cropped = img.crop((0, 0, w, max(1, int(h * crop_ratio))))
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        return buf.getvalue()


def render_page_png(pymupdf: Any, page: Any, dpi: int, crop_ratio: float, max_width: int) -> bytes:
    rect = page.rect
    clip = pymupdf.Rect(0, 0, rect.width, rect.height * min(max(crop_ratio, 0.1), 1.0))
    zoom = dpi / 72.0
    if max_width > 0 and rect.width * zoom > max_width:
        zoom = max_width / rect.width
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, clip=clip, alpha=False)
    return pix.tobytes("png")


def _canonical_url_key(url: str) -> str:
    import urllib.parse
    parsed = urllib.parse.urlsplit(url.strip())
    path = re.sub(r"/{2,}", "/", urllib.parse.unquote(parsed.path)).strip().lower()
    return f"{parsed.netloc.lower()}{path}"


def _file_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_completed_lookup(items: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """Build (completed_url_keys -> url, completed_sha256 -> url) from successful items ONLY."""
    url_map: dict[str, str] = {}
    sha_map: dict[str, str] = {}
    for u, rec in items.items():
        if rec.get("status") not in {"done", "vision_done"}:
            continue
        url_map.setdefault(_canonical_url_key(u), u)
        if rec.get("pdf_sha256"):
            sha_map.setdefault(rec["pdf_sha256"], u)
    return url_map, sha_map


def download_pdf(url: str) -> Path:
    cache_dir = Path(tempfile.gettempdir()) / "pyq_pdf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    local_path = cache_dir / f"{digest}.pdf"
    if not local_path.exists() or local_path.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; VCE-QP-Indexer/1.0)"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            local_path.write_bytes(resp.read())
    return local_path


def parse_page_output(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"```[a-zA-Z]*", "", cleaned).replace("```", "")
    lines = [ln.strip().strip("`'\"*") for ln in cleaned.split("\n") if ln.strip()]
    if not lines:
        return {"kind": "PARSE_ERROR", "error": "Empty output"}

    line = next((ln for ln in lines if "|" in ln), lines[0])
    line = re.sub(r"^(?:output|answer|result|response)\s*[:\-]\s*", "", line, flags=re.IGNORECASE).strip()

    upper = line.upper().strip(" .:")
    if upper in {"CONT", "CONTINUATION", "CONTINUE"}:
        return {"kind": "CONT"}
    if upper in UNKNOWN_TOKENS:
        return {"kind": "UNIDENTIFIED"}

    parts = [p.strip() for p in line.split("|")]
    if len(parts) != 5:
        return {"kind": "PARSE_ERROR", "error": f"Expected 5 fields, got {len(parts)} ({line!r})"}

    raw_prog, raw_depts, raw_sem, raw_year, raw_subj = parts

    c_prog = re.sub(r"[\s.]", "", raw_prog).upper()
    if c_prog in {"BE", "BTECH"}:
        prog = "BE"
    elif c_prog in {"ME", "MTECH"}:
        prog = "ME"
    else:
        prog = "UNIDENTIFIED"

    if raw_depts.strip().upper() in UNKNOWN_TOKENS:
        depts = ["UNIDENTIFIED"]
    else:
        norm_d = re.sub(r"\bI\s*\.?\s*T\s*\.?\b", "IT", raw_depts, flags=re.IGNORECASE)
        norm_d = re.sub(r"\bCSM\b", "AIML", norm_d, flags=re.IGNORECASE)
        norm_d = re.sub(r"\bCS\b", "CSE", norm_d, flags=re.IGNORECASE)
        norm_d = re.sub(r"\.", "", norm_d)
        norm_d = re.sub(r"\bMECH(?:ANICAL)?\s*ENGG?\b", "MECH", norm_d, flags=re.IGNORECASE)
        cleaned_parts = [pt.strip() for pt in re.split(r"[,;/]+", norm_d) if pt.strip() and pt.strip().upper() not in {"I", "T"}]
        depts = normalize_departments(",".join(cleaned_parts)) if cleaned_parts else ["UNIDENTIFIED"]
        if depts is None:
            depts = ["UNIDENTIFIED"]

    sem = "UNIDENTIFIED" if raw_sem.strip().upper() in UNKNOWN_TOKENS else (normalize_semester(raw_sem) or "UNIDENTIFIED")
    year: Any = "UNIDENTIFIED" if raw_year.strip().upper() in UNKNOWN_TOKENS else (normalize_year(raw_year) or "UNIDENTIFIED")
    subj = "UNIDENTIFIED" if (not raw_subj or raw_subj.strip().upper() in UNKNOWN_TOKENS) else re.sub(r"\s+", " ", raw_subj).strip()

    all_missing = prog == "UNIDENTIFIED" and depts == ["UNIDENTIFIED"] and sem == "UNIDENTIFIED" and year == "UNIDENTIFIED" and subj == "UNIDENTIFIED"
    if all_missing:
        return {"kind": "UNIDENTIFIED"}

    return {
        "kind": "PAPER",
        "programme": prog,
        "departments": depts,
        "semester": sem,
        "year": year,
        "subject": subj,
    }


def _subject_norm_key(name: str) -> str:
    """Case/whitespace/punctuation-insensitive key that preserves Roman/Arabic numbers (e.g. Math-I != Math-II)."""
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _collect_known_subjects(items: dict[str, Any]) -> dict[str, str]:
    """Return {norm_key -> canonical_subject_name} from completed/in-progress vision pages."""
    known: dict[str, str] = {}
    for rec in items.values():
        pages = (rec.get("vision") or {}).get("pages") or {}
        for p in pages.values():
            if p.get("kind") != "PAPER":
                continue
            subj = str(p.get("subject") or "").strip()
            if not subj or subj.upper() in UNKNOWN_TOKENS:
                continue
            known.setdefault(_subject_norm_key(subj), subj)
    return known


def _match_known_subject(subject: str, known_map: dict[str, str]) -> str:
    """Match exact normalized key against known subjects; otherwise register & return as new."""
    if not subject or subject.upper() in UNKNOWN_TOKENS:
        return subject
    key = _subject_norm_key(subject)
    if key in known_map:
        return known_map[key]
    known_map[key] = subject
    return subject


def _build_subject_hint(known_map: dict[str, str], max_items: int = 80) -> str:
    if not known_map:
        return ""
    names = sorted(known_map.values())[:max_items]
    return (
        "\nExisting subjects (if this paper matches one, reuse its exact name; "
        "only introduce a new name if it is genuinely a new subject):\n- "
        + "\n- ".join(names)
    )


def call_ollama(
    ollama_url: str,
    model: str,
    system_prompt: str,
    user_text: str,
    png_bytes: bytes | None,
    num_ctx: int,
    num_predict: int,
    keep_alive: str,
) -> tuple[str, float]:
    msg: dict[str, Any] = {"role": "user", "content": user_text}
    if png_bytes is not None:
        msg["images"] = [base64.b64encode(png_bytes).decode("ascii")]
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "messages": [{"role": "system", "content": system_prompt}, msg],
        "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": num_predict},
    }
    t0 = time.perf_counter()
    resp = http_json(f"{ollama_url.rstrip('/')}/api/chat", payload=payload, timeout=300)
    return resp.get("message", {}).get("content", ""), (time.perf_counter() - t0) * 1000.0


def detect_rotation_cw(ollama_url: str, model: str, pymupdf: Any, page: Any, num_ctx: int, keep_alive: str) -> int:
    thumb = render_page_png(pymupdf, page, dpi=72, crop_ratio=1.0, max_width=512)
    raw, _ = call_ollama(
        ollama_url,
        model,
        SYSTEM_PROMPT_ORIENTATION,
        "Clockwise degrees to make text upright (0, 90, 180, or 270):",
        thumb,
        num_ctx,
        8,
        keep_alive,
    )
    m = re.search(r"\b(0|90|180|270)\b", raw)
    return int(m.group(1)) if m else 0


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "items": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state_atomic(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def git_checkpoint(state_path: Path, branch: str, message: str) -> None:
    try:
        subprocess.run(["git", "add", str(state_path)], check=True)
        diff = subprocess.run(["git", "diff", "--cached", "--quiet"])
        if diff.returncode == 0:
            return
        subprocess.run(["git", "commit", "-m", message], check=True)
        subprocess.run(["git", "push", "origin", branch], check=True)
        print(f"  [git] checkpoint pushed to {branch}: {message}")
    except subprocess.CalledProcessError as exc:
        print(f"  [git] WARNING: checkpoint failed ({exc})", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2: resumable PDF vision scanner with rotation.")
    parser.add_argument("--state", default=str(DEFAULT_STATE))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument("--crop-ratio", type=float, default=0.35)
    parser.add_argument("--max-width", type=int, default=1024)
    parser.add_argument("--text-threshold", type=int, default=40)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--keep-alive", default="15m")
    parser.add_argument("--max-pages", type=int, default=0, help="Max total pages to process this run (0 = no limit).")
    parser.add_argument("--max-minutes", type=float, default=300.0, help="Soft runtime budget in minutes.")
    parser.add_argument("--commit-every", type=int, default=5, help="Checkpoint git commit cadence (in pages).")
    parser.add_argument("--git-commit", action="store_true", help="Commit & push state.json to --branch every batch.")
    parser.add_argument("--branch", default="data-queue", help="Staging branch for checkpoint pushes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state_path = Path(args.state)
    state = load_state(state_path)
    items: dict[str, Any] = state.get("items", {})

    pending_urls = [
        url for url, rec in items.items() if rec.get("status") in {"needs_vision", "vision_in_progress"}
    ]
    print(f"Phase 2: pending PDFs = {len(pending_urls)}")
    if not pending_urls:
        print("No pending PDFs for vision.")
        return

    pymupdf = _import_pymupdf()
    check_ollama(args.ollama_url, args.model)

    start_ts = time.monotonic()
    deadline = start_ts + args.max_minutes * 60.0
    total_pages_done = 0
    dup_skipped = 0
    since_commit = 0

    completed_urls, completed_shas = _build_completed_lookup(items)
    known_subjects = _collect_known_subjects(items)

    for url in pending_urls:
        if time.monotonic() >= deadline or (args.max_pages > 0 and total_pages_done >= args.max_pages):
            break

        rec = items[url]
        rel_path = rec.get("path") or url

        # Safety check 1: skip before downloading ONLY if this exact canonical URL already completed
        uk = _canonical_url_key(url)
        dup_of = completed_urls.get(uk)
        if dup_of is not None and dup_of != url:
            rec["status"] = "duplicate_skipped"
            rec["duplicate_of"] = dup_of
            rec["dedup_reason"] = "url"
            rec["updated_at"] = datetime.now(timezone.utc).isoformat()
            save_state_atomic(state_path, state)
            dup_skipped += 1
            since_commit += 1
            print(f"\nSkipping PDF (already completed via url): {rel_path}")
            continue

        print(f"\nScanning PDF: {rel_path}")
        try:
            pdf_path = download_pdf(url)
            pdf_sha = _file_sha256(pdf_path)
            # Safety check 2: skip before vision if exact same PDF bytes were already scanned
            if pdf_sha in completed_shas and completed_shas[pdf_sha] != url:
                rec["status"] = "duplicate_skipped"
                rec["duplicate_of"] = completed_shas[pdf_sha]
                rec["dedup_reason"] = "pdf_sha256"
                rec["pdf_sha256"] = pdf_sha
                rec["updated_at"] = datetime.now(timezone.utc).isoformat()
                save_state_atomic(state_path, state)
                dup_skipped += 1
                since_commit += 1
                print(f"  Skipping PDF (identical bytes sha256 already completed): {pdf_sha[:12]}")
                continue
            rec["pdf_sha256"] = pdf_sha
            doc = pymupdf.open(str(pdf_path))
        except Exception as exc:
            rec["status"] = "failed"
            rec["error"] = f"download_or_open_failed: {exc}"
            rec["updated_at"] = datetime.now(timezone.utc).isoformat()
            save_state_atomic(state_path, state)
            print(f"  FAILED: {exc}", file=sys.stderr)
            continue

        total_pages = len(doc)
        vision = rec.setdefault("vision", {"total_pages": total_pages, "next_page": 1, "pages": {}})
        vision["total_pages"] = total_pages
        rec["status"] = "vision_in_progress"
        save_state_atomic(state_path, state)

        next_page = int(vision.get("next_page", 1))
        for page_num in range(next_page, total_pages + 1):
            if time.monotonic() >= deadline or (args.max_pages > 0 and total_pages_done >= args.max_pages):
                print(f"Stopping cleanly before page {page_num}/{total_pages}.")
                break

            page = doc[page_num - 1]
            txt = page.get_text().strip()
            rotation_used = 0
            subj_hint = _build_subject_hint(known_subjects)

            if len(txt) >= args.text_threshold:
                raw, ms = call_ollama(
                    args.ollama_url,
                    args.model,
                    SYSTEM_PROMPT_PAGE_TEXT,
                    f"Extract header metadata from this page text.{subj_hint}\n\n{txt[:3000]}",
                    None,
                    args.num_ctx,
                    48,
                    args.keep_alive,
                )
                parsed = parse_page_output(raw)
                mode = "text"
            else:
                crop_png = render_page_png(pymupdf, page, args.dpi, args.crop_ratio, args.max_width)
                raw, ms = call_ollama(
                    args.ollama_url,
                    args.model,
                    SYSTEM_PROMPT_PAGE_VISION,
                    f"Extract header metadata from this page image.{subj_hint}",
                    crop_png,
                    args.num_ctx,
                    48,
                    args.keep_alive,
                )
                parsed = parse_page_output(raw)
                mode = "crop"

                # Auto-orientation recovery ONLY when crop failed or was UNIDENTIFIED
                if parsed["kind"] in {"UNIDENTIFIED", "PARSE_ERROR"}:
                    angle_cw = detect_rotation_cw(args.ollama_url, args.model, pymupdf, page, args.num_ctx, args.keep_alive)
                    full_png = render_page_png(pymupdf, page, args.dpi, 1.0, args.max_width)
                    if angle_cw in {90, 180, 270}:
                        rotation_used = angle_cw
                        rotated_full = _rotate_png_clockwise(full_png, angle_cw)
                        rotated_crop = _crop_top_png(rotated_full, args.crop_ratio)
                        raw2, ms2 = call_ollama(
                            args.ollama_url,
                            args.model,
                            SYSTEM_PROMPT_PAGE_VISION,
                            f"Extract header metadata from this upright page image.{subj_hint}",
                            rotated_crop,
                            args.num_ctx,
                            48,
                            args.keep_alive,
                        )
                        ms += ms2
                        parsed2 = parse_page_output(raw2)
                        raw, parsed, mode = raw2, parsed2, f"crop-rot{angle_cw}"
                        full_png = rotated_full

                    # Final full-page fallback if still unclear
                    if parsed["kind"] in {"UNIDENTIFIED", "PARSE_ERROR"}:
                        raw3, ms3 = call_ollama(
                            args.ollama_url,
                            args.model,
                            SYSTEM_PROMPT_PAGE_VISION,
                            f"Extract header metadata from this full page image.{subj_hint}",
                            full_png,
                            args.num_ctx,
                            48,
                            args.keep_alive,
                        )
                        ms += ms3
                        raw, parsed, mode = raw3, parse_page_output(raw3), f"full-rot{rotation_used}"

            # Match against existing subjects list first; only add genuinely new names
            if parsed.get("kind") == "PAPER" and parsed.get("subject"):
                parsed["subject"] = _match_known_subject(parsed["subject"], known_subjects)

            vision["pages"][str(page_num)] = {
                **parsed,
                "mode": mode,
                "rotation_cw": rotation_used,
                "raw": raw,
                "wall_ms": round(ms, 1),
            }
            vision["next_page"] = page_num + 1
            rec["updated_at"] = datetime.now(timezone.utc).isoformat()
            save_state_atomic(state_path, state)

            total_pages_done += 1
            since_commit += 1
            print(f"  [p.{page_num:03d}/{total_pages}] {parsed['kind']:12s} | {mode:12s} | {ms:6.0f} ms | {raw!r}")

            if args.git_commit and since_commit >= args.commit_every:
                git_checkpoint(
                    state_path,
                    args.branch,
                    f"chore(queue): phase2 checkpoint p.{page_num}/{total_pages} [skip ci]",
                )
                since_commit = 0

        doc.close()

        if int(vision["next_page"]) > total_pages:
            rec["status"] = "vision_done"
            rec["updated_at"] = datetime.now(timezone.utc).isoformat()
            save_state_atomic(state_path, state)
            # Register immediately so duplicate URLs or identical PDF bytes later in this job skip vision
            completed_urls.setdefault(uk, url)
            if rec.get("pdf_sha256"):
                completed_shas.setdefault(rec["pdf_sha256"], url)
            print(f"  COMPLETED PDF ({total_pages} pages).")

    if args.git_commit and since_commit > 0:
        git_checkpoint(
            state_path,
            args.branch,
            f"chore(queue): phase2 final +{total_pages_done} pages (dup={dup_skipped}) [skip ci]",
        )

    elapsed_min = (time.monotonic() - start_ts) / 60.0
    print(f"\nPhase 2 finished: pages_processed={total_pages_done}, dup_skipped={dup_skipped}, elapsed={elapsed_min:.2f} min")


if __name__ == "__main__":
    main()
