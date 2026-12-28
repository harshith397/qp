#!/usr/bin/env python3
"""Phase 1: Incremental, resumable path classifier using local Ollama.

Reads data/source_urls.json, skips any URL already recorded in data/state.json,
ignores non-.pdf links, classifies new paths via Ollama (default qwen3.5:9b),
runs deterministic sanity checks, and routes missing/ambiguous items to Phase 2
(`status = "needs_vision"`).

Checkpoints:
- Flushes data/state.json atomically after EVERY single item.
- Optional --git-commit commits & pushes to the current staging branch (data-queue)
  every --commit-every processed items with `[skip ci]` in the commit message.
- Stops gracefully when --max-minutes is reached (leaving remaining URLs for next run).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.parse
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
DEFAULT_SOURCE = Path("data/source_urls.json")
DEFAULT_STATE = Path("data/state.json")

UNKNOWN_TOKENS = {"UNIDENTIFIED", "UNKNOWN", "UNK", "N/A", "NA", "NONE", "?"}

SYSTEM_PROMPT_PHASE1 = """\
Extract metadata from an academic question-paper file path.
Note: Even under a "Bachelor of Engineering" folder, individual paths/filenames may contain ME or M.Tech. papers. Trust the specific folder names and PDF filename over generic top-level folders.

Valid BE departments and codes (always output these exact uppercase codes):
- CIVIL: Civil Engineering
- CSE: Computer Science and Engg. (also written CS)
- AIML: CSE - AI & ML (also written CSM, CSE-AIML, AI&ML)
- ECE: Electronics and Communications Engineering
- EEE: Electrical and Electronics Engg.
- IT: Information Technology (also written "I T", "I.T", "I.T.")
- MECH: Mechanical Engineering (also written Mech. Engg.)

Rules:
- programme: "BE" (undergraduate B.E./B.Tech.) or "ME" (postgraduate M.E./ME/M.Tech./MTech). Merge M.Tech. into "ME". If conflicting, missing, or unclear, output UNIDENTIFIED.
- departments: use the exact uppercase codes above (deduplicated; comma-separated if multiple). Normalize "I T" / "I.T" -> "IT" (output it ONCE, never "IT,I.T"). Normalize "CSM" / "CSE-AIML" -> "AIML". If a subject is an Open Elective (e.g. OE, OE-I, OE-II, OE-III, OE-IV, Open Elective) or explicitly common to all branches, output ALL. Never invent a department code from a subject name (e.g. ENTREPRENEURSHIP is a subject, not a dept). Use UNIDENTIFIED only if truly missing.
- semester: Roman numeral I, II, III, IV, V, VI, VII, or VIII. Convert Arabic 1-8 to Roman. Ignore trailing set/paper numbers after SEM (e.g. "1-SEM-3" -> I), dates, Supply, CBCS. Do NOT confuse with year of study (e.g. "III Year" is NOT semester III). Use UNIDENTIFIED if missing or unclear.
- year: 4-digit exam calendar year (e.g. 2023, 2024, 2025). Multiple months in the SAME year (e.g. "July 2023" and "Aug 2023") are NOT ambiguous -> output 2023. If TWO exam years appear (e.g. "Dec-2024 Jan-2025"), pick the LATER year (2025). Do NOT confuse with year of study. Use UNIDENTIFIED only if no 4-digit exam year exists.

Output format: EXACTLY one line with 4 pipe-separated fields and nothing else:
PROGRAMME|DEPT1,DEPT2|SEMESTER|YEAR"""

_STUDY_YEAR_TO_SEMS: dict[str, set[str]] = {
    "I": {"I", "II"},
    "II": {"III", "IV"},
    "III": {"V", "VI"},
    "IV": {"VII", "VIII"},
}

VALID_BE_DEPTS: set[str] = {"CIVIL", "CSE", "AIML", "ECE", "EEE", "IT", "MECH", "ALL"}


def is_pdf_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    return urllib.parse.unquote(parsed.path).lower().endswith(".pdf")


def canonical_url_key(url: str) -> str:
    parsed = urllib.parse.urlsplit(url.strip())
    path = re.sub(r"/{2,}", "/", urllib.parse.unquote(parsed.path)).strip().lower()
    return f"{parsed.netloc.lower()}{path}"


def build_completed_lookup(items: dict[str, Any]) -> dict[str, str]:
    """Build completed_url_keys -> url from successful items ONLY (strictly URL-based)."""
    url_map: dict[str, str] = {}
    for u, rec in items.items():
        if rec.get("status") not in {"done", "vision_done"}:
            continue
        url_map.setdefault(canonical_url_key(u), u)
    return url_map


def normalize_prog_merged(raw: str) -> str | None:
    cleaned = re.sub(r"[\s.]", "", raw).upper()
    if cleaned in UNKNOWN_TOKENS:
        return "UNIDENTIFIED"
    if cleaned in {"BE", "BTECH"}:
        return "BE"
    if cleaned in {"ME", "MTECH"}:
        return "ME"
    return None


def parse_phase1_output(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"```[a-zA-Z]*", "", text).replace("```", "")
    lines = [ln.strip().strip("`'\"*") for ln in text.split("\n") if ln.strip()]
    if not lines:
        return None, "Empty output"

    line = next((ln for ln in lines if "|" in ln), lines[0])
    line = re.sub(r"^(?:output|answer|result|response)\s*[:\-]\s*", "", line, flags=re.IGNORECASE).strip()

    parts = [p.strip() for p in line.split("|")]
    if len(parts) != 4:
        return None, f"Expected 4 fields, got {len(parts)} ({line!r})"

    raw_prog, raw_depts, raw_sem, raw_year = parts

    prog = normalize_prog_merged(raw_prog)
    if prog is None:
        prog = "UNIDENTIFIED"

    if raw_depts.strip().upper() in UNKNOWN_TOKENS:
        depts = ["UNIDENTIFIED"]
    else:
        norm_d = raw_depts
        # Normalize spaced/dotted dept variants BEFORE splitting & deduplicating
        norm_d = re.sub(r"\bI\s*\.?\s*T\s*\.?\b", "IT", norm_d, flags=re.IGNORECASE)
        norm_d = re.sub(r"\bCSM\b", "AIML", norm_d, flags=re.IGNORECASE)
        norm_d = re.sub(r"\bCSE\s*[-–/]\s*AI\s*(?:&|AND)?\s*ML\b", "AIML", norm_d, flags=re.IGNORECASE)
        norm_d = re.sub(r"\bCS\b", "CSE", norm_d, flags=re.IGNORECASE)
        norm_d = re.sub(r"\.", "", norm_d)
        norm_d = re.sub(r"\bMECH(?:ANICAL)?\s*ENGG?\b", "MECH", norm_d, flags=re.IGNORECASE)
        # Drop stray single-letter fragments (e.g. from "IT,I")
        cleaned_parts = [pt.strip() for pt in re.split(r"[,;/]+", norm_d) if pt.strip() and pt.strip().upper() not in {"I", "T"}]
        parsed_depts = normalize_departments(",".join(cleaned_parts)) if cleaned_parts else None
        depts = parsed_depts if parsed_depts is not None else ["UNIDENTIFIED"]

    if raw_sem.strip().upper() in UNKNOWN_TOKENS:
        sem = "UNIDENTIFIED"
    else:
        parsed_sem = normalize_semester(raw_sem)
        sem = parsed_sem if parsed_sem is not None else "UNIDENTIFIED"

    if raw_year.strip().upper() in UNKNOWN_TOKENS:
        year: Any = "UNIDENTIFIED"
    else:
        parsed_year = normalize_year(raw_year)
        year = parsed_year if parsed_year is not None else "UNIDENTIFIED"

    return {"programme": prog, "departments": depts, "semester": sem, "year": year}, None


_ROMAN_TO_INT = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5", "VI": "6", "VII": "7", "VIII": "8"}

_DEPT_EXPANSIONS: dict[str, list[str]] = {
    "CSE": [r"computer\s+science", r"(?<![A-Za-z])cs(?![A-Za-z])"],
    "AIML": [r"\bcsm\b", r"ai\s*(?:&|and|\-|/)?\s*ml", r"artificial\s+intelligence\s+(?:&|and)\s+machine\s+learning", r"cs\s*\(\s*aiml\s*\)"],
    "ECE": [r"electronics?\s*(?:&|and)?\s*comm"],
    "EEE": [r"electrical\s*(?:&|and)?\s*electronics?"],
    "MECH": [r"mech(?:anical)?"],
    "CIVIL": [r"civil"],
    "IT": [r"information\s+tech", r"(?<![A-Za-z])i\s*\.?\s*t\.?(?![A-Za-z])"],
    "DS": [r"data\s+science"],
    "CSBS": [r"computer\s+science\s+(?:&|and)\s+business"],
}


def _strip_dots_spaces(text: str) -> str:
    return re.sub(r"[.\s]+", "", text).upper()


def _is_dept_grounded(dept: str, path_no_prefix: str) -> bool:
    if dept == "ALL":
        # Ignore folder names like "ALL FILES" so they never masquerade as "All branches"
        cleaned = re.sub(r"\ball\s+files\b", " ", path_no_prefix, flags=re.IGNORECASE)
        return bool(
            re.search(
                r"\b(?:all\s+branch(?:es)?|all\s+dept(?:s|artments)?|common\s+(?:to|for)\s+all|all\s+eng(?:g|ineering)?|all\s+ug|all\s+pg|open\s+elective)\b"
                r"|\(\s*all\s*\)"
                r"|\bOE(?:\s*[-–—]?\s*(?:I|II|III|IV|V|VI|[1-6]))?\b",
                cleaned,
                re.IGNORECASE,
            )
        )

    # Check word-bounded dotted/spaced forms (e.g. "C.S.E.", "I T", "AI&ML", "MECH.")
    if dept == "IT":
        # Strict check for IT so English pronoun/word doesn't match unintentionally
        return bool(
            re.search(r"(?<![A-Za-z])I\s*\.?\s*T\.?(?![A-Za-z])", path_no_prefix)
            or re.search(r"information\s+tech", path_no_prefix, re.IGNORECASE)
        )

    # Match exact uppercase/lowercase code with optional dots between letters (e.g. C.S.E., E.C.E., AI&ML)
    if len(dept) >= 2:
        dotted_pat = r"(?<![A-Za-z])" + r"\.?\s*".join(re.escape(ch) for ch in dept) + r"\.?(?![A-Za-z])"
        if re.search(dotted_pat, path_no_prefix, re.IGNORECASE):
            return True

    # Check known full-name expansions
    for pat in _DEPT_EXPANSIONS.get(dept, []):
        if re.search(pat, path_no_prefix, re.IGNORECASE):
            return True

    return False


def _is_semester_grounded(sem: str, path_no_prefix: str) -> bool:
    num = _ROMAN_TO_INT.get(sem)
    if not num:
        return False

    # Look for explicit semester token pairing with Roman or Arabic value
    sem_pat = rf"(?:(?<![A-Za-z])(?:{re.escape(sem)}|{num})\s*[-–—.]?\s*sem(?:ester)?\b|\bsem(?:ester)?\s*[-–—.:]?\s*(?:{re.escape(sem)}|{num})(?![A-Za-z0-9]))"
    if re.search(sem_pat, path_no_prefix, re.IGNORECASE):
        return True

    # Ordinal words for 1st-8th semester (rare but clear)
    ordinals = {
        "I": "first|1st", "II": "second|2nd", "III": "third|3rd", "IV": "fourth|4th",
        "V": "fifth|5th", "VI": "sixth|6th", "VII": "seventh|7th", "VIII": "eighth|8th",
    }
    ord_pat = rf"\b(?:{ordinals[sem]})\s*[-–—]?\s*sem(?:ester)?\b"
    if re.search(ord_pat, path_no_prefix, re.IGNORECASE):
        return True

    # Also allow "Year-Sem" shorthand like "2-1" or "II-I" if exact match appears in filename
    return False


def verify_against_path(path: str, parsed: dict[str, Any]) -> list[str]:
    """Careful generalized grounding checks. Any mismatch routes the PDF to Phase 2 vision."""
    reasons: list[str] = []
    # Strip any legacy leading BE/ prefix so checks operate only on real portal paths
    path_real = re.sub(r"^BE/", "", path, flags=re.IGNORECASE)
    filename = path_real.rsplit("/", 1)[-1]

    if parsed["programme"] == "UNIDENTIFIED":
        reasons.append("missing_programme")
    if parsed["departments"] == ["UNIDENTIFIED"]:
        reasons.append("missing_departments")
    if parsed["semester"] == "UNIDENTIFIED":
        reasons.append("missing_semester")
    if parsed["year"] == "UNIDENTIFIED":
        reasons.append("missing_year")

    # Generalized PG vs UG indicators (word-bounded so 'Semester'/'Time'/'Mechanical' never match 'ME')
    pg_pat = r"(?<![A-Za-z])M\.?\s*(?:E\.?|TECH\.?)(?![A-Za-z])|\bmaster\s+of\s+(?:engineering|technology)\b"
    ug_pat = r"(?<![A-Za-z])B\.?\s*(?:E\.?|TECH\.?)(?![A-Za-z])|\bbachelor\s+of\s+(?:engineering|technology)\b"

    has_pg_path = bool(re.search(pg_pat, path_real, re.IGNORECASE))
    has_pg_fn = bool(re.search(pg_pat, filename, re.IGNORECASE))
    has_ug_path = bool(re.search(ug_pat, path_real, re.IGNORECASE))
    has_ug_fn = bool(re.search(ug_pat, filename, re.IGNORECASE))

    if parsed["programme"] == "ME":
        if not has_pg_path:
            reasons.append("programme_ME_not_in_path")
        elif has_ug_fn and not has_pg_fn:
            reasons.append("be_cue_in_filename_but_classified_ME")
    elif parsed["programme"] == "BE":
        if not has_ug_path:
            reasons.append("programme_BE_not_in_path")
        elif has_pg_fn and not has_ug_fn:
            reasons.append("pg_cue_in_filename_but_classified_BE")

    # Department grounding (each extracted dept must be valid & actually appear in the path)
    if parsed["departments"] != ["UNIDENTIFIED"]:
        for dept in parsed["departments"]:
            if parsed["programme"] == "BE" and dept not in VALID_BE_DEPTS:
                reasons.append(f"invalid_be_dept({dept})")
            elif not _is_dept_grounded(dept, path_real):
                reasons.append(f"dept_not_in_path({dept})")

    # Semester grounding + study-year sanity check
    if parsed["semester"] != "UNIDENTIFIED":
        if not _is_semester_grounded(parsed["semester"], path_real):
            reasons.append(f"semester_not_in_path({parsed['semester']})")

    m_yr = re.search(r"\b(First|Second|Third|Fourth|I|II|III|IV)\s*[-]?\s*Year\b", path_real, re.IGNORECASE)
    if m_yr and parsed["semester"] != "UNIDENTIFIED":
        word_map = {"FIRST": "I", "SECOND": "II", "THIRD": "III", "FOURTH": "IV"}
        study = word_map.get(m_yr.group(1).upper(), m_yr.group(1).upper())
        allowed_sems = _STUDY_YEAR_TO_SEMS.get(study)
        if allowed_sems and parsed["semester"] not in allowed_sems:
            reasons.append(f"sem_year_mismatch({study}_Year_vs_{parsed['semester']})")

    # Year grounding: exact 4-digit year must appear in the path
    if isinstance(parsed["year"], int) and str(parsed["year"]) not in path_real:
        reasons.append(f"year_not_in_path({parsed['year']})")

    # Catch generic "Library Question Papers<N>.pdf" bundles — always inspect via vision!
    if re.search(r"library[\s\-_]*question[\s\-_]*papers?\s*\d", filename, re.IGNORECASE):
        reasons.append("library_bundle_pdf")

    return reasons


def call_ollama_path(
    ollama_url: str,
    model: str,
    user_content: str,
    keep_alive: str,
    num_ctx: int,
    temperature: float = 0.2,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_PHASE1},
            {"role": "user", "content": user_content},
        ],
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": 32,
        },
    }
    t0 = time.perf_counter()
    resp = http_json(f"{ollama_url.rstrip('/')}/api/chat", payload=payload, timeout=180)
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "content": resp.get("message", {}).get("content", ""),
        "wall_ms": round(ms, 1),
        "prompt_tokens": int(resp.get("prompt_eval_count") or 0),
        "eval_tokens": int(resp.get("eval_count") or 0),
    }


def _describe_reason(reason: str) -> str:
    if reason.startswith("invalid_be_dept("):
        return f"{reason} — NOT one of the 7 valid BE dept codes (CIVIL, CSE, AIML, ECE, EEE, IT, MECH) or ALL. For Open Electives (OE) use ALL; never use a subject name"
    if reason.startswith("dept_not_in_path("):
        return f"{reason} — extracted department was NOT found in the path (check exact branch folder/code, e.g. 'I T' means IT, not CSE/ALL)"
    if reason.startswith("semester_not_in_path("):
        return f"{reason} — extracted semester was NOT paired with Sem/Semester in the path"
    if reason.startswith("sem_year_mismatch("):
        return f"{reason} — semester conflicts with the Year of Study folder"
    if reason == "programme_ME_not_in_path":
        return f"{reason} — output said ME, but no M.E./M.Tech. indicator exists in the path"
    if reason == "programme_BE_not_in_path":
        return f"{reason} — output said BE, but no B.E./B.Tech./Bachelor of Engineering indicator exists in the path"
    if reason == "be_cue_in_filename_but_classified_ME":
        return f"{reason} — filename explicitly says B.E./BE with no M.E./M.Tech. cue"
    if reason == "pg_cue_in_filename_but_classified_BE":
        return f"{reason} — filename explicitly says M.E./M.Tech."
    if reason.startswith("year_not_in_path("):
        return f"{reason} — extracted 4-digit year does NOT appear anywhere in the path"
    return reason


def build_retry_prompt(path: str, previous_raw: str, reasons: list[str]) -> str:
    bullet_lines = "\n".join(f"- {_describe_reason(r)}" for r in reasons)
    return (
        f"Your previous answer {previous_raw.strip()!r} failed verification:\n"
        f"{bullet_lines}\n"
        "Re-read the file path carefully and correct ONLY the mistakes.\n"
        "Keep UNIDENTIFIED for any field that is truly missing from the path — do NOT guess or invent values.\n"
        "Output format: EXACTLY one line: PROGRAMME|DEPT1,DEPT2|SEMESTER|YEAR\n\n"
        f"Path: {path}"
    )


def should_retry_phase1(reasons: list[str]) -> bool:
    if not reasons:
        return False
    # Never waste a retry on bundled multi-paper PDFs (must always go to vision)
    if "library_bundle_pdf" in reasons:
        return False
    # Skip retry if the model only reported genuinely missing fields (all reasons are missing_*)
    if all(r.startswith("missing_") for r in reasons):
        return False
    return True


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
    parser = argparse.ArgumentParser(description="Phase 1: incremental path classification via Ollama.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--state", default=str(DEFAULT_STATE))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    parser.add_argument("--num-ctx", type=int, default=2048)
    parser.add_argument("--keep-alive", default="15m")
    parser.add_argument("--limit", type=int, default=0, help="Max new URLs to process this run (0 = no limit).")
    parser.add_argument("--max-minutes", type=float, default=300.0, help="Soft runtime budget in minutes.")
    parser.add_argument("--commit-every", type=int, default=10, help="Checkpoint git commit cadence.")
    parser.add_argument("--git-commit", action="store_true", help="Commit & push state.json to --branch every batch.")
    parser.add_argument("--branch", default="data-queue", help="Staging branch for checkpoint pushes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = Path(args.source)
    state_path = Path(args.state)

    source_data = json.loads(source_path.read_text(encoding="utf-8"))
    entries = source_data.get("entries", [])
    state = load_state(state_path)
    items: dict[str, Any] = state.setdefault("items", {})

    pending = [e for e in entries if is_pdf_url(e["url"]) and e["url"] not in items]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(f"Phase 1: total_source={len(entries)}, already_seen={len(items)}, pending={len(pending)}")
    if not pending:
        print("Nothing new to classify.")
        return

    check_ollama(args.ollama_url, args.model)

    start_ts = time.monotonic()
    deadline = start_ts + args.max_minutes * 60.0
    processed = 0
    done_count = 0
    vision_count = 0
    dup_count = 0
    since_commit = 0

    completed_urls = build_completed_lookup(items)

    for entry in pending:
        if time.monotonic() >= deadline:
            print(f"Soft time limit ({args.max_minutes} min) reached; stopping cleanly.")
            break

        url = entry["url"]
        rel_path = re.sub(r"^BE/", "", entry["path"], flags=re.IGNORECASE)

        # Safety check: skip ONLY if this exact canonical URL already succeeded (done / vision_done).
        # Never deduplicate by filename — different folders/URLs are kept.
        uk = canonical_url_key(url)
        dup_of = completed_urls.get(uk)
        dup_reason = "url" if dup_of is not None else None

        if dup_of is not None:
            items[url] = {
                "path": rel_path,
                "status": "duplicate_skipped",
                "source": "dedup",
                "duplicate_of": dup_of,
                "dedup_reason": dup_reason,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            save_state_atomic(state_path, state)
            processed += 1
            dup_count += 1
            since_commit += 1
            print(f"[{processed}/{len(pending)}] dup_skipped  | {dup_reason:18s} | {rel_path[:75]}")
            if args.git_commit and since_commit >= args.commit_every:
                git_checkpoint(
                    state_path,
                    args.branch,
                    f"chore(queue): phase1 checkpoint +{processed} paths (done={done_count}, vision={vision_count}, dup={dup_count}) [skip ci]",
                )
                since_commit = 0
            continue

        call = call_ollama_path(args.ollama_url, args.model, rel_path, args.keep_alive, args.num_ctx)
        parsed, parse_err = parse_phase1_output(call["content"])
        wall_ms = call["wall_ms"]
        final_raw = call["content"]

        if parse_err is not None or parsed is None:
            status = "needs_vision"
            reasons = [f"parse_error({parse_err})"]
            parsed_out = None
        else:
            reasons = verify_against_path(rel_path, parsed)
            status = "needs_vision" if reasons else "done"
            parsed_out = parsed

        retried = False
        first_raw = None
        first_reasons: list[str] = []

        # Single error-feedback retry before escalating to expensive Phase 2 vision
        if status == "needs_vision" and should_retry_phase1(reasons):
            retried = True
            first_raw = final_raw
            first_reasons = list(reasons)
            retry_prompt = build_retry_prompt(rel_path, first_raw, first_reasons)
            retry_call = call_ollama_path(
                args.ollama_url,
                args.model,
                retry_prompt,
                args.keep_alive,
                args.num_ctx,
                temperature=0.2,
            )
            wall_ms += retry_call["wall_ms"]
            final_raw = retry_call["content"]
            r_parsed, r_err = parse_phase1_output(final_raw)
            if r_err is not None or r_parsed is None:
                status = "needs_vision"
                reasons = [f"parse_error({r_err})"]
                parsed_out = None
            else:
                reasons = verify_against_path(rel_path, r_parsed)
                status = "needs_vision" if reasons else "done"
                parsed_out = r_parsed

        record: dict[str, Any] = {
            "path": rel_path,
            "status": status,
            "source": "path",
            "attempts": 2 if retried else 1,
            "retried": retried,
            "raw": final_raw,
            "path_result": parsed_out,
            "reasons": reasons,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if retried:
            record["first_raw"] = first_raw
            record["first_reasons"] = first_reasons
        items[url] = record
        save_state_atomic(state_path, state)

        processed += 1
        since_commit += 1
        if status == "done":
            done_count += 1
            # Register canonical URL immediately so duplicates later in THIS same job are skipped
            completed_urls.setdefault(uk, url)
        else:
            vision_count += 1

        retry_tag = " [retried]" if retried else ""
        print(
            f"[{processed}/{len(pending)}] {status:12s}{retry_tag} | {wall_ms:6.0f} ms | "
            f"{final_raw!r} | {rel_path[:75]}"
            + (f"  reasons={reasons}" if reasons else "")
        )

        if args.git_commit and since_commit >= args.commit_every:
            git_checkpoint(
                state_path,
                args.branch,
                f"chore(queue): phase1 checkpoint +{processed} paths (done={done_count}, vision={vision_count}, dup={dup_count}) [skip ci]",
            )
            since_commit = 0

    if args.git_commit and since_commit > 0:
        git_checkpoint(
            state_path,
            args.branch,
            f"chore(queue): phase1 final +{processed} paths (done={done_count}, vision={vision_count}, dup={dup_count}) [skip ci]",
        )

    elapsed_min = (time.monotonic() - start_ts) / 60.0
    print(f"Phase 1 finished: processed={processed}, done={done_count}, needs_vision={vision_count}, dup_skipped={dup_count}, elapsed={elapsed_min:.2f} min")


if __name__ == "__main__":
    main()
