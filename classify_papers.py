#!/usr/bin/env python3
"""Benchmark Qwen3.5-2B (or 0.8B) on paper-path classification via local Ollama.

Zero external dependencies (Python stdlib only).

Usage examples:
    ollama pull qwen3.5:2b
    python classify_papers.py

    # Compare against 0.8B using the exact same prompt & parser:
    ollama pull qwen3.5:0.8b
    python classify_papers.py --model qwen3.5:0.8b

    # Test alternative formats / fallback / thinking:
    python classify_papers.py --format short-json
    python classify_papers.py --format full-json
    python classify_papers.py --format pipe --fallback
    python classify_papers.py --think
    python classify_papers.py --model qwen3.5:2b --save results_2b.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import PurePosixPath
from typing import Any

# ---------------------------------------------------------------------------
# Configuration — edit as needed
# ---------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.5:2b"
DIRECT_PDF_URL = "DIRECT_PDF_URL"

# Used when a paper is classified as "ALL" branches and --all-mode=expand
ALL_BRANCHES: list[str] = ["CSE", "AIML", "ECE", "EEE", "MECH", "CIVIL"]

VALID_PROGRAMMES = {"BE", "ME"}
VALID_SEMESTERS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")

INT_TO_ROMAN = {str(i + 1): r for i, r in enumerate(VALID_SEMESTERS)}
ROMAN_SET = set(VALID_SEMESTERS)

# Normalization aliases for messy department text
DEPT_ALIASES: dict[str, str] = {
    "AI&ML": "AIML",
    "AI-ML": "AIML",
    "AI & ML": "AIML",
    "AI AND ML": "AIML",
    "CSE(AIML)": "AIML",
    "ALL": "ALL",
    "ALL BRANCHES": "ALL",
    "ALL BRANCH": "ALL",
    "ALL DEPTS": "ALL",
    "ALL DEPARTMENTS": "ALL",
    "COMMON": "ALL",
    "COMMON TO ALL": "ALL",
    "COMMON TO ALL BRANCHES": "ALL",
    "ANY": "ALL",
}

SAMPLES: list[dict[str, Any]] = [
    {
        "id": 1,
        "path": "2024/II Year/CSE/IV Semester/February 2024/Machine Learning.pdf",
        "url": DIRECT_PDF_URL,
        "edge_case": "Straightforward department and subject identification",
        "expected": {"programme": "BE", "departments": ["CSE"], "semester": "IV", "year": 2024},
    },
    {
        "id": 2,
        "path": "2024/First Year/II Semester/June 2024/BE II Sem June-2024 Python Programming (Common to CSE & AIML).pdf",
        "url": DIRECT_PDF_URL,
        "edge_case": "One paper belongs to multiple departments",
        "expected": {"programme": "BE", "departments": ["CSE", "AIML"], "semester": "II", "year": 2024},
    },
    {
        "id": 3,
        "path": "2024/First Year/II Semester/June 2024/BE II Sem June-2024 Engineering Mathematics-II (All branches).pdf",
        "url": DIRECT_PDF_URL,
        "edge_case": "Common paper across all departments",
        "expected": {"programme": "BE", "departments": ["ALL"], "semester": "II", "year": 2024},
    },
    {
        "id": 4,
        "path": "2024/III Year/V Semester/July 2024/BE (ECE) V-Sem Supply June July 2024-Computer Organization and Architecture.pdf",
        "url": DIRECT_PDF_URL,
        "edge_case": "Supply exam and filename contains extra metadata",
        "expected": {"programme": "BE", "departments": ["ECE"], "semester": "V", "year": 2024},
    },
    {
        "id": 5,
        "path": "ME/I Year/M.E - ECE/I Semester/December 2018/English for Research Paper Writing ME CBCS 1-SEM-3.pdf",
        "url": DIRECT_PDF_URL,
        "edge_case": "Different programme, postgraduate department naming and unusual filename",
        "expected": {"programme": "ME", "departments": ["ECE"], "semester": "I", "year": 2018},
    },
]

# ---------------------------------------------------------------------------
# Prompts (kept byte-for-byte identical across calls for KV-cache reuse)
# ---------------------------------------------------------------------------
COMMON_RULES = """\
Rules:
- programme: "BE" (undergraduate, default when omitted) or "ME" (postgraduate, e.g. ME / M.E).
- departments: uppercase short codes (e.g. CSE, AIML, ECE). Strip programme prefixes like "M.E - ". If a paper is common to specific departments, list all of them. If it applies to all branches, use "ALL".
- semester: Roman numeral I, II, III, IV, V, VI, VII, or VIII. Convert Arabic numbers (1-8) to Roman. Ignore trailing set/code numbers after SEM (e.g. "1-SEM-3" -> "I"), dates, and words like Supply/CBCS.
- year: 4-digit exam calendar year (e.g. 2024, 2018). Do NOT confuse with year of study like "II Year" or "First Year"."""

SYSTEM_PROMPT_PIPE = (
    "Extract metadata from an academic question-paper file path.\n"
    f"{COMMON_RULES}\n"
    "Output format: EXACTLY one line with 4 pipe-separated fields and nothing else:\n"
    "PROGRAMME|DEPT1,DEPT2|SEMESTER|YEAR"
)

SYSTEM_PROMPT_SHORT_JSON = (
    "Extract metadata from an academic question-paper file path.\n"
    f"{COMMON_RULES}\n"
    'Return JSON with keys: "p" (programme), "d" (array of department codes, or ["ALL"]), '
    '"s" (semester Roman numeral), "y" (4-digit exam year integer).'
)

SYSTEM_PROMPT_FULL_JSON = (
    "Extract metadata from an academic question-paper file path.\n"
    f"{COMMON_RULES}\n"
    'Return JSON with keys: "programme", "departments" (array of department codes; [] if is_all_branches is true), '
    '"semester" (Roman numeral), "year" (4-digit exam year integer), "is_all_branches" (boolean).'
)

# ---------------------------------------------------------------------------
# Ollama JSON Schemas (for constrained decoding in short-json / full-json)
# ---------------------------------------------------------------------------
SCHEMA_SHORT_JSON: dict[str, Any] = {
    "type": "object",
    "properties": {
        "p": {"type": "string", "enum": ["BE", "ME"]},
        "d": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
        },
        "s": {"type": "string", "enum": list(VALID_SEMESTERS)},
        "y": {"type": "integer", "minimum": 1990, "maximum": 2100},
    },
    "required": ["p", "d", "s", "y"],
    "additionalProperties": False,
}

SCHEMA_FULL_JSON: dict[str, Any] = {
    "type": "object",
    "properties": {
        "programme": {"type": "string", "enum": ["BE", "ME"]},
        "departments": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
        },
        "semester": {"type": "string", "enum": list(VALID_SEMESTERS)},
        "year": {"type": "integer", "minimum": 1990, "maximum": 2100},
        "is_all_branches": {"type": "boolean"},
    },
    "required": ["programme", "departments", "semester", "year", "is_all_branches"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------
# Normalization & Defensive Parsing
# ---------------------------------------------------------------------------
_WRAPPER_PREFIX_RE = re.compile(
    r"^(?:output|answer|result|classification|response)\s*[:\-]\s*",
    re.IGNORECASE,
)
_PROG_PREFIX_RE = re.compile(
    r"^(?:M\.?\s*E\.?|B\.?\s*E\.?|M\.?\s*TECH\.?|B\.?\s*TECH\.?)\s*[-–—:/]\s*",
    re.IGNORECASE,
)
_SEM_NOISE_RE = re.compile(
    r"(?:SEMESTER|SEM)\b|[-–—_./()\[\]]|\s+",
    re.IGNORECASE,
)


def normalize_programme(raw: str) -> str | None:
    cleaned = re.sub(r"[\s.]", "", raw).upper()
    if cleaned in VALID_PROGRAMMES:
        return cleaned
    return None


def normalize_year(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw if 1990 <= raw <= 2100 else None
    text = str(raw).strip()
    if re.fullmatch(r"\d{4}", text):
        yr = int(text)
        return yr if 1990 <= yr <= 2100 else None
    m = re.search(r"\b((?:199|20\d)\d)\b", text)
    if m:
        yr = int(m.group(1))
        return yr if 1990 <= yr <= 2100 else None
    return None


def normalize_semester(raw: str) -> str | None:
    token = raw.strip().upper()
    if token in ROMAN_SET:
        return token
    if token in INT_TO_ROMAN:
        return INT_TO_ROMAN[token]

    stripped = _SEM_NOISE_RE.sub("", token)
    if stripped in ROMAN_SET:
        return stripped
    if stripped in INT_TO_ROMAN:
        return INT_TO_ROMAN[stripped]

    # Handle things like "1SEM3" or "ISEM" cautiously: match leading number/roman before SEM
    m = re.match(r"^([1-8]|VIII|VII|VI|IV|V|III|II|I)(?:\s*[-–—]?\s*SEM)", token, re.IGNORECASE)
    if m:
        head = m.group(1).upper()
        return INT_TO_ROMAN.get(head, head)
    return None


def normalize_departments(raw_items: list[str] | str) -> list[str] | None:
    if isinstance(raw_items, str):
        # Check whole string first for phrases like "All branches"
        whole_key = re.sub(r"\s+", " ", raw_items.strip()).upper()
        if whole_key in DEPT_ALIASES:
            return [DEPT_ALIASES[whole_key]]
        # Protect "AI & ML" before splitting on &
        protected = re.sub(r"AI\s*&\s*ML", "AIML", raw_items, flags=re.IGNORECASE)
        parts = re.split(r"[,&/;]+|\band\b", protected, flags=re.IGNORECASE)
    else:
        parts = []
        for item in raw_items:
            whole_key = re.sub(r"\s+", " ", str(item).strip()).upper()
            if whole_key in DEPT_ALIASES:
                parts.append(DEPT_ALIASES[whole_key])
            else:
                protected = re.sub(r"AI\s*&\s*ML", "AIML", str(item), flags=re.IGNORECASE)
                parts.extend(re.split(r"[,&/;]+|\band\b", protected, flags=re.IGNORECASE))

    result: list[str] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = part.strip(" \t`'\"()[]{}")
        if not cleaned:
            continue
        cleaned = _PROG_PREFIX_RE.sub("", cleaned).strip()
        cleaned = re.sub(r"\s+", " ", cleaned).upper()
        mapped = DEPT_ALIASES.get(cleaned, cleaned)
        if not mapped or not re.fullmatch(r"[A-Z0-9]{2,12}", mapped):
            return None
        if mapped == "ALL":
            return ["ALL"]
        if mapped not in seen:
            seen.add(mapped)
            result.append(mapped)

    return result if result else None


def _clean_pipe_line(text: str) -> tuple[str, bool]:
    """Extract the first non-empty candidate line and strip wrapper noise."""
    repaired = False
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if text.startswith("\n"):
        repaired = True

    # Strip markdown code fences if present
    text_no_fence = re.sub(r"```[a-zA-Z]*", "", text).replace("```", "")
    if text_no_fence != text:
        repaired = True

    lines = [ln.strip() for ln in text_no_fence.split("\n") if ln.strip()]
    if not lines:
        return "", True
    if len(lines) > 1:
        repaired = True

    # Prefer the first line containing pipes
    line = next((ln for ln in lines if "|" in ln), lines[0])
    original_line = line

    line = line.strip(" \t`'\"*")
    line = _WRAPPER_PREFIX_RE.sub("", line).strip(" \t`'\"*")
    if line != original_line:
        repaired = True

    return line, repaired


def parse_pipe(raw_text: str) -> tuple[dict[str, Any] | None, str | None, bool]:
    line, repaired = _clean_pipe_line(raw_text)
    if not line:
        return None, "Empty output", True

    parts = [p.strip() for p in line.split("|")]
    if len(parts) != 4:
        return None, f"Expected 4 pipe-separated fields, got {len(parts)} ({line!r})", True

    raw_prog, raw_depts, raw_sem, raw_year = parts
    prog = normalize_programme(raw_prog)
    depts = normalize_departments(raw_depts)
    sem = normalize_semester(raw_sem)
    year = normalize_year(raw_year)

    if prog is None:
        return None, f"Invalid programme: {raw_prog!r}", True
    if depts is None:
        return None, f"Invalid departments: {raw_depts!r}", True
    if sem is None:
        return None, f"Invalid semester: {raw_sem!r}", True
    if year is None:
        return None, f"Invalid year: {raw_year!r}", True

    canonical = f"{prog}|{','.join(depts)}|{sem}|{year}"
    if raw_text.strip() != canonical:
        repaired = True

    return {"programme": prog, "departments": depts, "semester": sem, "year": year}, None, repaired


def parse_short_json(raw_text: str) -> tuple[dict[str, Any] | None, str | None, bool]:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc}", True

    if not isinstance(data, dict):
        return None, "JSON root is not an object", True

    prog = normalize_programme(str(data.get("p", "")))
    depts = normalize_departments(data.get("d", []))
    sem = normalize_semester(str(data.get("s", "")))
    year = normalize_year(data.get("y"))

    if prog is None or depts is None or sem is None or year is None:
        return None, f"Invalid normalized values from {data!r}", True

    repaired = (
        data.get("p") != prog
        or data.get("d") != depts
        or data.get("s") != sem
        or data.get("y") != year
    )
    return {"programme": prog, "departments": depts, "semester": sem, "year": year}, None, repaired


def parse_full_json(raw_text: str) -> tuple[dict[str, Any] | None, str | None, bool]:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc}", True

    if not isinstance(data, dict):
        return None, "JSON root is not an object", True

    prog = normalize_programme(str(data.get("programme", "")))
    sem = normalize_semester(str(data.get("semester", "")))
    year = normalize_year(data.get("year"))
    is_all = bool(data.get("is_all_branches", False))

    if is_all:
        depts = ["ALL"]
    else:
        depts = normalize_departments(data.get("departments", []))

    if prog is None or depts is None or sem is None or year is None:
        return None, f"Invalid normalized values from {data!r}", True

    raw_depts = data.get("departments", [])
    repaired = (
        data.get("programme") != prog
        or data.get("semester") != sem
        or data.get("year") != year
        or (not is_all and raw_depts != depts)
    )
    return {"programme": prog, "departments": depts, "semester": sem, "year": year}, None, repaired


# ---------------------------------------------------------------------------
# Ollama API Client (stdlib only)
# ---------------------------------------------------------------------------
def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 180) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    method = "POST" if payload is not None else "GET"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_ollama(ollama_url: str, model: str) -> None:
    try:
        tags = http_json(f"{ollama_url.rstrip('/')}/api/tags", timeout=10)
    except urllib.error.URLError as exc:
        print(f"ERROR: Could not reach Ollama at {ollama_url}: {exc}", file=sys.stderr)
        print("Make sure Ollama is running (`ollama serve` or the Ollama desktop app).", file=sys.stderr)
        sys.exit(1)

    installed = [m.get("name", "") for m in tags.get("models", [])]
    # Exact match or implicit :latest match
    matched = any(name == model or name == f"{model}:latest" for name in installed)
    if not matched:
        print(f"ERROR: Model '{model}' is not pulled in Ollama.", file=sys.stderr)
        print(f"Installed models: {', '.join(installed) if installed else '(none)'}", file=sys.stderr)
        print(f"Run: ollama pull {model}", file=sys.stderr)
        sys.exit(1)


def call_ollama(
    ollama_url: str,
    model: str,
    path: str,
    fmt: str,
    think: bool,
    keep_alive: str,
    num_ctx: int,
) -> dict[str, Any]:
    if fmt == "pipe":
        system_prompt = SYSTEM_PROMPT_PIPE
        schema = None
        num_predict = 1024 if think else 28
    elif fmt == "short-json":
        system_prompt = SYSTEM_PROMPT_SHORT_JSON
        schema = SCHEMA_SHORT_JSON
        num_predict = 1024 if think else 72
    elif fmt == "full-json":
        system_prompt = SYSTEM_PROMPT_FULL_JSON
        schema = SCHEMA_FULL_JSON
        num_predict = 1024 if think else 108
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "think": think,
        "keep_alive": keep_alive,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": path},
        ],
        "options": {
            "temperature": 0,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    if schema is not None:
        payload["format"] = schema

    t0 = time.perf_counter()
    resp = http_json(f"{ollama_url.rstrip('/')}/api/chat", payload=payload)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    message = resp.get("message", {})
    content = message.get("content", "")
    thinking = message.get("thinking", "")

    prompt_eval_count = int(resp.get("prompt_eval_count") or 0)
    eval_count = int(resp.get("eval_count") or 0)
    eval_duration_ns = int(resp.get("eval_duration") or 0)
    tok_per_s = (eval_count / (eval_duration_ns / 1e9)) if eval_duration_ns > 0 else 0.0

    return {
        "content": content,
        "thinking": thinking,
        "wall_ms": wall_ms,
        "prompt_tokens": prompt_eval_count,
        "eval_tokens": eval_count,
        "tok_per_s": tok_per_s,
    }


def parse_by_format(fmt: str, raw_text: str) -> tuple[dict[str, Any] | None, str | None, bool]:
    if fmt == "pipe":
        return parse_pipe(raw_text)
    if fmt == "short-json":
        return parse_short_json(raw_text)
    if fmt == "full-json":
        return parse_full_json(raw_text)
    raise ValueError(f"Unsupported format: {fmt}")


# ---------------------------------------------------------------------------
# Deterministic Output Tree Assembly
# ---------------------------------------------------------------------------
def build_tree(records: list[dict[str, Any]], all_mode: str) -> dict[str, Any]:
    tree: dict[str, dict[str, dict[str, list[dict[str, str]]]]] = {
        "BE": {},
        "ME": {},
    }
    for rec in records:
        parsed = rec.get("parsed")
        if not parsed:
            continue
        prog = parsed["programme"]
        sem = parsed["semester"]
        depts = parsed["departments"]

        if depts == ["ALL"]:
            target_depts = ALL_BRANCHES if all_mode == "expand" else ["ALL"]
        else:
            target_depts = depts

        entry = {
            "title": PurePosixPath(rec["path"]).name,
            "url": rec["url"],
            "year": parsed["year"],
        }
        prog_bucket = tree.setdefault(prog, {})
        for dept in target_depts:
            dept_bucket = prog_bucket.setdefault(dept, {})
            dept_bucket.setdefault(sem, []).append(entry)

    return tree


def is_exact_match(parsed: dict[str, Any] | None, expected: dict[str, Any]) -> bool:
    if parsed is None:
        return False
    return (
        parsed["programme"] == expected["programme"]
        and parsed["semester"] == expected["semester"]
        and parsed["year"] == expected["year"]
        and set(parsed["departments"]) == set(expected["departments"])
    )


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Qwen3.5 models on academic PDF path classification via Ollama."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model tag (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=["pipe", "short-json", "full-json"],
        default="pipe",
        help="Output format mode (default: pipe)",
    )
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="If pipe parsing fails, retry that sample once with schema-constrained short-json.",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable Qwen3.5 thinking mode (default: disabled for speed).",
    )
    parser.add_argument(
        "--all-mode",
        choices=["expand", "keep"],
        default="expand",
        help="Expand 'ALL' branches to ALL_BRANCHES list or keep under key 'ALL' (default: expand).",
    )
    parser.add_argument("--num-ctx", type=int, default=2048, help="Context window size (default: 2048).")
    parser.add_argument("--keep-alive", default="15m", help="Ollama keep_alive duration (default: 15m).")
    parser.add_argument("--ollama-url", default=OLLAMA_URL, help=f"Ollama base URL (default: {OLLAMA_URL}).")
    parser.add_argument("--save", default=None, help="Optional JSON path to save full benchmark report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_ollama(args.ollama_url, args.model)

    print(f"Model    : {args.model}")
    print(f"Format   : {args.fmt}" + (" (+ short-json fallback)" if args.fallback and args.fmt == "pipe" else ""))
    print(f"Thinking : {'on' if args.think else 'off'}")
    print(f"ALL mode : {args.all_mode}" + (f" ({', '.join(ALL_BRANCHES)})" if args.all_mode == "expand" else ""))
    print("-" * 80)

    records: list[dict[str, Any]] = []
    passed = 0
    parse_errors = 0
    repaired_count = 0
    fallback_count = 0
    total_wall_ms = 0.0
    total_prompt_tokens = 0
    total_eval_tokens = 0
    tok_speeds: list[float] = []

    for sample in SAMPLES:
        call = call_ollama(
            ollama_url=args.ollama_url,
            model=args.model,
            path=sample["path"],
            fmt=args.fmt,
            think=args.think,
            keep_alive=args.keep_alive,
            num_ctx=args.num_ctx,
        )
        used_fmt = args.fmt
        used_fallback = False
        wall_ms = call["wall_ms"]
        prompt_tokens = call["prompt_tokens"]
        eval_tokens = call["eval_tokens"]
        tok_per_s = call["tok_per_s"]

        parsed, err, repaired = parse_by_format(args.fmt, call["content"])

        if err is not None and args.fallback and args.fmt == "pipe":
            fallback_count += 1
            used_fallback = True
            used_fmt = "short-json"
            fb_call = call_ollama(
                ollama_url=args.ollama_url,
                model=args.model,
                path=sample["path"],
                fmt="short-json",
                think=args.think,
                keep_alive=args.keep_alive,
                num_ctx=args.num_ctx,
            )
            wall_ms += fb_call["wall_ms"]
            prompt_tokens += fb_call["prompt_tokens"]
            eval_tokens += fb_call["eval_tokens"]
            tok_per_s = fb_call["tok_per_s"]
            parsed, err, repaired = parse_short_json(fb_call["content"])
            raw_display = f"pipe={call['content']!r} -> fallback={fb_call['content']!r}"
        else:
            raw_display = repr(call["content"])

        if err is not None:
            parse_errors += 1
            status = "PARSE_ERROR"
        elif is_exact_match(parsed, sample["expected"]):
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"

        if repaired and err is None:
            repaired_count += 1

        total_wall_ms += wall_ms
        total_prompt_tokens += prompt_tokens
        total_eval_tokens += eval_tokens
        if tok_per_s > 0:
            tok_speeds.append(tok_per_s)

        flags = []
        if repaired and err is None:
            flags.append("repaired")
        if used_fallback:
            flags.append("fallback")
        flag_str = f" [{', '.join(flags)}]" if flags else ""

        print(f"[{sample['id']}] {status}{flag_str}  ({wall_ms:.0f} ms | in={prompt_tokens} tok, out={eval_tokens} tok, {tok_per_s:.1f} tok/s)")
        print(f"    Path    : {sample['path']}")
        print(f"    Raw     : {raw_display}")
        if err:
            print(f"    Error   : {err}")
        else:
            print(f"    Parsed  : {parsed}")
        if status != "PASS":
            print(f"    Expected: {sample['expected']}")
        if args.think and call["thinking"]:
            preview = call["thinking"].replace("\n", " ")[:180]
            print(f"    Think   : {preview}...")
        print()

        records.append(
            {
                "id": sample["id"],
                "path": sample["path"],
                "url": sample["url"],
                "edge_case": sample["edge_case"],
                "status": status,
                "format_used": used_fmt,
                "fallback": used_fallback,
                "repaired": repaired and err is None,
                "raw": call["content"],
                "parsed": parsed,
                "expected": sample["expected"],
                "error": err,
                "wall_ms": round(wall_ms, 1),
                "prompt_tokens": prompt_tokens,
                "eval_tokens": eval_tokens,
                "tok_per_s": round(tok_per_s, 2),
            }
        )

    n = len(SAMPLES)
    avg_ms = total_wall_ms / n
    avg_out = total_eval_tokens / n
    avg_tps = sum(tok_speeds) / len(tok_speeds) if tok_speeds else 0.0

    print("=" * 80)
    print(f"Summary ({args.model} | format={args.fmt} | think={'on' if args.think else 'off'})")
    print(f"  Accuracy      : {passed}/{n}")
    print(f"  Parse errors  : {parse_errors}/{n}")
    print(f"  Repaired      : {repaired_count}/{n}")
    print(f"  Fallbacks     : {fallback_count}/{n}")
    print(f"  Total time    : {total_wall_ms:.0f} ms (avg {avg_ms:.0f} ms/path)")
    print(f"  Output tokens : {total_eval_tokens} total (avg {avg_out:.1f} tok/path)")
    print(f"  Prompt tokens : {total_prompt_tokens} total")
    print(f"  Avg decode    : {avg_tps:.1f} tok/s")
    print("=" * 80)

    tree = build_tree(records, args.all_mode)
    print("\nAssembled Output Tree:")
    print(json.dumps(tree, indent=2))

    if args.save:
        report = {
            "model": args.model,
            "format": args.fmt,
            "think": args.think,
            "fallback": args.fallback,
            "all_mode": args.all_mode,
            "summary": {
                "passed": passed,
                "total": n,
                "parse_errors": parse_errors,
                "repaired": repaired_count,
                "fallbacks": fallback_count,
                "total_wall_ms": round(total_wall_ms, 1),
                "avg_wall_ms": round(avg_ms, 1),
                "total_prompt_tokens": total_prompt_tokens,
                "total_eval_tokens": total_eval_tokens,
                "avg_eval_tokens": round(avg_out, 2),
                "avg_tok_per_s": round(avg_tps, 2),
            },
            "results": records,
            "tree": tree,
        }
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved report to {args.save}")


if __name__ == "__main__":
    main()
