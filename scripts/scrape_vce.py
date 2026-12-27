#!/usr/bin/env python3
"""Scrape PDF question-paper links from https://erp.vce.ac.in/qp/BE.aspx.

The page is a large ASP.NET TreeView HTML document where PDF links appear HTML-escaped
with '*|*' separating virtual folder segments. No browser/postbacks required.

Output: writes deduplicated entries to data/source_urls.json (and optional source_urls.txt).
Only links ending with '.pdf' (case-insensitive) are kept.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_URL = "https://erp.vce.ac.in/qp/BE.aspx"
DEFAULT_OUT_JSON = Path("data/source_urls.json")
DEFAULT_OUT_TXT = Path("data/source_urls.txt")
SITE_PREFIX = "BE/"

# Linear-time matcher for href values inside the unescaped TreeView HTML (safe on 16+ MB pages)
_HREF_RE = re.compile(r"href=['\"](https?://erp\.vce\.ac\.in/qp/[^'\"]+?)['\"]", re.IGNORECASE)
_SCHEME_RE = re.compile(r"^http://", re.IGNORECASE)


def _normalize_url(raw_href: str) -> tuple[str, str] | None:
    """Convert raw TreeView href to (safe_https_url, display_path_with_BE_prefix)."""
    # Replace ASP.NET TreeView folder delimiter '*|*' with '/'
    decoded = raw_href.replace("*|*", "/")
    decoded = decoded.replace("\\", "/")
    decoded = html.unescape(decoded).strip()

    # Check strictly that the URL path ends with .pdf (ignoring query/fragment)
    parsed = urllib.parse.urlsplit(decoded)
    unquoted_path = urllib.parse.unquote(parsed.path)
    if not unquoted_path.lower().endswith(".pdf"):
        return None

    # Force https for reliable browser/fetch access
    scheme = "https" if parsed.scheme.lower() in {"http", "https"} else parsed.scheme
    # Collapse duplicate slashes in path without breaking scheme
    clean_path = re.sub(r"/{2,}", "/", unquoted_path)
    # Properly percent-encode path segments while keeping '/' intact
    encoded_path = "/".join(urllib.parse.quote(seg, safe="-_.~()&+,=:@!") for seg in clean_path.split("/"))
    final_url = urllib.parse.urlunsplit((scheme, parsed.netloc, encoded_path, parsed.query, ""))

    # Build human-readable relative path prefixed with BE/
    marker = "/qp/"
    idx = clean_path.lower().find(marker)
    rel_path = clean_path[idx + len(marker) :] if idx != -1 else clean_path.lstrip("/")
    rel_path = rel_path.lstrip("/")
    # Keep BE/ prefix as requested (prompt tells LLM to prioritize actual path/filename over it)
    prefixed_path = f"{SITE_PREFIX}{rel_path}"
    return final_url, prefixed_path


def scrape_be_aspx(source_url: str, timeout: int = 60) -> list[dict[str, str]]:
    req = urllib.request.Request(source_url, headers={"User-Agent": "Mozilla/5.0 (compatible; VCE-QP-Indexer/1.0)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_html = resp.read().decode("utf-8", errors="replace")

    # Fast unescape once (handles &lt;, &gt;, &#39;, &amp;)
    unescaped = html.unescape(raw_html)
    # ASP.NET JS strings escape single quotes as \'
    unescaped = unescaped.replace("\\'", "'").replace('\\"', '"')

    seen_urls: dict[str, dict[str, str]] = {}
    for match in _HREF_RE.finditer(unescaped):
        normalized = _normalize_url(match.group(1))
        if normalized is None:
            continue
        url, path = normalized
        if url not in seen_urls:
            seen_urls[url] = {
                "url": url,
                "path": path,
            }

    return sorted(seen_urls.values(), key=lambda x: x["path"].lower())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape VCE BE.aspx for .pdf question paper links.")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"Source page URL (default: {DEFAULT_URL})")
    parser.add_argument("--out", default=str(DEFAULT_OUT_JSON), help=f"Output JSON file (default: {DEFAULT_OUT_JSON})")
    parser.add_argument("--out-txt", default=str(DEFAULT_OUT_TXT), help=f"Optional plain text URL list (default: {DEFAULT_OUT_TXT})")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP timeout in seconds (default: 60)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Fetching {args.url} ...")
    entries = scrape_be_aspx(args.url, timeout=args.timeout)
    print(f"Found {len(entries)} unique .pdf links")

    out_json = Path(args.out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": args.url,
        "scraped_at": datetime.now(timezone.utc).isoformat(),
        "count": len(entries),
        "entries": entries,
    }
    tmp = out_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_json)
    print(f"Wrote {out_json}")

    if args.out_txt:
        out_txt = Path(args.out_txt)
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        out_txt.write_text("\n".join(e["url"] for e in entries) + "\n", encoding="utf-8")
        print(f"Wrote {out_txt}")


if __name__ == "__main__":
    main()
