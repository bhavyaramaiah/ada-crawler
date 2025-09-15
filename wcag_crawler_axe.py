#!/usr/bin/env python3
# wcag_crawler_axe.py
# Crawl a site with Playwright, inject axe-core, run WCAG 2.0 A/AA checks, and generate an HTML report.

import argparse
import asyncio
import html
import json
import re
import sys
import time
from collections import defaultdict, Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urldefrag, urlparse

import tldextract
from jinja2 import Template
from playwright.async_api import async_playwright

VALID_SCHEMES = {"http", "https"}

AXE_CDN = "https://unpkg.com/axe-core@4.10.0/axe.min.js"  # fallback if --axe-path not provided
DEFAULT_NAV_TIMEOUT_MS = 30000
DEFAULT_WAIT_UNTIL = "load"  # "load" | "domcontentloaded" | "networkidle"

@dataclass
class AxeViolation:
    id: str
    impact: Optional[str]
    description: str
    help: str
    helpUrl: str
    tags: List[str]
    nodes: List[Dict]

@dataclass
class PageResult:
    url: str
    status: int
    title: str
    elapsed_s: float
    bytes: int
    violations: List[AxeViolation]
    passes: int
    inapplicable: int
    incomplete: int
    error: Optional[str] = None

def same_site(url: str, origin: str, include_thirdparty: bool) -> bool:
    if include_thirdparty:
        return urlparse(url).scheme in VALID_SCHEMES
    pu, po = urlparse(url), urlparse(origin)
    return (pu.scheme in VALID_SCHEMES) and (pu.netloc == po.netloc)

def normalize_url(base: str, href: str) -> Optional[str]:
    if not href:
        return None
    full = urljoin(base, href)
    full, _ = urldefrag(full)
    p = urlparse(full)
    if p.scheme not in VALID_SCHEMES:
        return None
    return full

async def ensure_axe(page, axe_path: Optional[str]) -> None:
    # If --axe-path given, use it; else try CDN
    if axe_path:
        await page.add_script_tag(path=axe_path)
    else:
        await page.add_script_tag(url=AXE_CDN)

AXE_RUN_JS = """
() => new Promise(async (resolve, reject) => {
  try {
    if (!window.axe) { return reject(new Error('axe-core not loaded')); }
    const results = await window.axe.run(document, {
      // Restrict to WCAG 2.0 A/AA tags
      runOnly: {
        type: 'tag',
        values: ['wcag2a','wcag2aa']
      },
      resultTypes: ['violations','incomplete','passes','inapplicable'],
      // Performance niceties
      reporters: [],
      rules: {
        // You can fine-tune rules here if needed
      }
    });
    resolve(results);
  } catch (e) { reject(e); }
});
"""

def strip_query_hash(u: str) -> str:
    return urldefrag(u)[0]

def domain_label(u: str) -> str:
    ex = tldextract.extract(u)
    return ".".join(part for part in [ex.domain, ex.suffix] if part)

async def extract_links(page) -> List[str]:
    anchors = await page.eval_on_selector_all("a[href]", "els => els.map(a => a.getAttribute('href'))")
    return [a for a in anchors if isinstance(a, str)]

async def fetch_and_audit(page, url: str, options) -> PageResult:
    t0 = time.time()
    status = 0
    title = ""
    size_bytes = 0
    violations: List[AxeViolation] = []
    passes = inapplicable = incomplete = 0
    error = None

    try:
        resp = await page.goto(url, wait_until=options.wait_until, timeout=options.nav_timeout_ms)
        status = resp.status if resp else 0
        # a rough size proxy – document size
        content = await page.content()
        size_bytes = len(content.encode("utf-8"))
        title = await page.title()

        await ensure_axe(page, options.axe_path)
        axe_results = await page.evaluate(AXE_RUN_JS)

        # Parse axe results
        for v in axe_results.get("violations", []):
            violations.append(AxeViolation(
                id=v.get("id"),
                impact=v.get("impact"),
                description=v.get("description",""),
                help=v.get("help",""),
                helpUrl=v.get("helpUrl",""),
                tags=v.get("tags",[]),
                nodes=v.get("nodes",[])
            ))
        passes = len(axe_results.get("passes", []))
        inapplicable = len(axe_results.get("inapplicable", []))
        incomplete = len(axe_results.get("incomplete", []))

    except Exception as e:
        error = str(e)

    elapsed = time.time() - t0
    return PageResult(
        url=url, status=status or 0, title=title, elapsed_s=elapsed,
        bytes=size_bytes, violations=violations, passes=passes,
        inapplicable=inapplicable, incomplete=incomplete, error=error
    )

async def crawl_and_audit(start_url: str, options) -> List[PageResult]:
    visited: Set[str] = set([strip_query_hash(start_url)])
    queue: deque = deque([(start_url, 0)])
    results: List[PageResult] = []

    sem = asyncio.Semaphore(options.concurrency)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(ignore_https_errors=options.ignore_https_errors)
        context.set_default_navigation_timeout(options.nav_timeout_ms)

        async def handle_one(url: str, depth: int) -> PageResult:
            async with sem:
                page = await context.new_page()
                try:
                    pr = await fetch_and_audit(page, url, options)
                    # extract and enqueue links only if success-ish and depth allows
                    if pr.status and depth < options.max_depth:
                        try:
                            hrefs = await extract_links(page)
                            base = pr.url
                            for h in hrefs:
                                nxt = normalize_url(base, h)
                                if not nxt:
                                    continue
                                nxt = strip_query_hash(nxt)
                                if nxt in visited:
                                    continue
                                if not same_site(nxt, start_url, options.include_thirdparty):
                                    continue
                                if len(visited) >= options.max_pages:
                                    break
                                visited.add(nxt)
                                queue.append((nxt, depth + 1))
                        except Exception:
                            pass
                    return pr
                finally:
                    await page.close()

        pending: List[asyncio.Task] = []
        while queue and len(results) < options.max_pages:
            # Pull a small batch to preserve BFS order
            batch: List[Tuple[str,int]] = []
            while queue and len(batch) < max(2, options.concurrency):
                batch.append(queue.popleft())

            tasks = [asyncio.create_task(handle_one(u, d)) for (u, d) in batch]
            done_list = await asyncio.gather(*tasks)
            results.extend(done_list)

        await context.close()
        await browser.close()

    return results[:options.max_pages]

REPORT_TEMPLATE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>WCAG 2.0 Report – {{ start_url }}</title>
<style>
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:24px;}
h1,h2,h3{margin:0.4em 0}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;border:1px solid #ccc;font-size:12px;margin-left:8px}
table{border-collapse:collapse;width:100%;margin:12px 0}
th,td{border:1px solid #e5e5e5;padding:8px;vertical-align:top}
th{background:#fafafa;text-align:left}
.small{font-size:12px;color:#666}
.impact-critical{color:#9b0000;font-weight:600}
.impact-serious{color:#b00020;font-weight:600}
.impact-moderate{color:#a36a00;font-weight:600}
.impact-minor{color:#0b6;font-weight:600}
.ok{color:#0a7;font-weight:600}
.err{color:#b00020;font-weight:600}
.code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:#f7f7f7;padding:2px 4px;border-radius:4px;white-space:pre-wrap}
.rule-h{font-weight:600}
.kbd{font-family:ui-monospace,monospace;background:#eee;padding:1px 6px;border-radius:4px}
.summary{margin-bottom:12px;color:#444}
.notice{background:#fffceb;border:1px solid #ffe58f;padding:10px;border-radius:8px}
</style>
</head>
<body>
<h1>WCAG 2.0 Automated Report</h1>
<div class="summary">
  Start URL: <a href="{{ start_url }}">{{ start_url }}</a><br>
  Domain: {{ domain }}<br>
  Pages crawled: {{ pages|length }} | Total violations: {{ total_violations }}
</div>

<h2>Summary by Rule (WCAG 2.0 A/AA)</h2>
<table>
  <thead><tr><th>Rule</th><th>Impact</th><th>Count</th><th>Description</th></tr></thead>
  <tbody>
  {% if rule_counts %}
    {% for rid, data in rule_counts|dictsort(by='value', reverse=True) %}
      {% set meta = rule_meta[rid] %}
      <tr>
        <td class="rule-h"><a href="{{ meta.helpUrl }}">{{ rid }}</a> – {{ meta.help }}</td>
        <td>{{ meta.impact or '—' }}</td>
        <td>{{ data }}</td>
        <td>{{ meta.description }}</td>
      </tr>
    {% endfor %}
  {% else %}
    <tr><td colspan="4">No axe-core violations (WCAG 2.0 A/AA) found 🎉</td></tr>
  {% endif %}
  </tbody>
</table>

<h2>Per-Page Findings</h2>
{% for p in pages %}
  <h3>
    <a href="{{ p.url }}">{{ p.title or p.url }}</a>
    <span class="badge">{{ 'HTTP ' ~ p.status if p.status != 200 else 'OK' }}</span>
    <span class="badge">{{ (p.violations|length) ~ ' violations' }}</span>
    <span class="badge">{{ p.bytes }} bytes</span>
    <span class="badge">{{ '%.2f'|format(p.elapsed_s) }}s</span>
  </h3>
  {% if p.error %}
    <div class="err">Error: {{ p.error }}</div>
  {% endif %}
  {% if p.violations|length == 0 and not p.error %}
    <div class="ok">No WCAG 2.0 A/AA violations detected by axe-core on this page.</div>
  {% else %}
    <table>
      <thead><tr><th>Rule</th><th>Impact</th><th>Message</th><th>Nodes (snippets)</th></tr></thead>
      <tbody>
        {% for v in p.violations %}
        <tr>
          <td class="rule-h"><a href="{{ v.helpUrl }}">{{ v.id }}</a><br><span class="small">{{ v.help }}</span></td>
          <td class="impact-{{ v.impact or 'minor' }}">{{ v.impact or 'minor' }}</td>
          <td>{{ v.description }}</td>
          <td>
            {% for n in v.nodes %}
              <div style="margin-bottom:8px">
                <div class="small">{{ n.target[0] if n.target and n.target[0] else '' }}</div>
                {% if n.failureSummary %}<div class="small">{{ n.failureSummary }}</div>{% endif %}
                {% if n.html %}<div class="code">{{ n.html }}</div>{% endif %}
              </div>
            {% endfor %}
          </td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  {% endif %}
{% endfor %}

<h2>Notes</h2>
<div class="notice">
  <p>This report uses <span class="kbd">axe-core</span> via Playwright to evaluate WCAG 2.0 A/AA-tagged rules on rendered pages. Some items still require manual verification (e.g., content meaning, alt text quality, video captions accuracy). To broaden scope (e.g., WCAG 2.1, best practices), adjust the <span class="kbd">runOnly</span> tags in the script.</p>
</div>

</body>
</html>
"""

def render_report(start_url: str, pages: List[PageResult]) -> str:
    # aggregate by rule id
    rule_counts: Counter = Counter()
    rule_meta: Dict[str, Dict] = {}
    total_violations = 0
    for p in pages:
        for v in p.violations:
            total_violations += 1
            rule_counts[v.id] += 1
            # store last-seen meta for display
            rule_meta[v.id] = {
                "help": v.help,
                "helpUrl": v.helpUrl,
                "description": v.description,
                "impact": v.impact
            }

    t = Template(REPORT_TEMPLATE)
    html_out = t.render(
        start_url=start_url,
        domain=domain_label(start_url),
        pages=[{
            "url": p.url,
            "status": p.status,
            "title": p.title,
            "elapsed_s": p.elapsed_s,
            "bytes": p.bytes,
            "violations": [v.__dict__ for v in p.violations],
            "passes": p.passes,
            "inapplicable": p.inapplicable,
            "incomplete": p.incomplete,
            "error": p.error
        } for p in pages],
        rule_counts=dict(rule_counts),
        rule_meta=rule_meta,
        total_violations=total_violations
    )
    return html_out

def parse_args():
    ap = argparse.ArgumentParser(description="Crawl a site, run axe-core WCAG 2.0 A/AA checks, and generate an HTML report.")
    ap.add_argument("url", help="Starting URL (e.g., https://example.com)")
    ap.add_argument("--max-pages", type=int, default=100, help="Maximum pages to crawl (default: 100)")
    ap.add_argument("--max-depth", type=int, default=2, help="Maximum crawl depth from the start URL (default: 2)")
    ap.add_argument("--concurrency", type=int, default=5, help="Parallel pages to audit at once (default: 5)")
    ap.add_argument("--out", default="report.html", help="Output HTML file (default: report.html)")
    ap.add_argument("--wait-until", choices=["load","domcontentloaded","networkidle"], default=DEFAULT_WAIT_UNTIL,
                    help="When to consider navigation 'done' (default: load)")
    ap.add_argument("--nav-timeout-ms", type=int, default=DEFAULT_NAV_TIMEOUT_MS,
                    help="Navigation timeout per page (default: 30000)")
    ap.add_argument("--include-thirdparty", type=lambda x: str(x).lower() in {"1","true","yes"}, default=False,
                    help="If true, allow crawling off-origin links (default: false)")
    ap.add_argument("--ignore-https-errors", type=lambda x: str(x).lower() in {"1","true","yes"}, default=True,
                    help="Ignore HTTPS errors for crawling (default: true)")
    ap.add_argument("--axe-path", default=None,
                    help="Path to local axe.min.js (offline). If not provided, loads from CDN.")
    return ap.parse_args()

class Options:
    def __init__(self, ns):
        self.max_pages = ns.max_pages
        self.max_depth = ns.max_depth
        self.concurrency = ns.concurrency
        self.out = ns.out
        self.wait_until = ns.wait_until
        self.nav_timeout_ms = ns.nav_timeout_ms
        self.include_thirdparty = ns.include_thirdparty
        self.ignore_https_errors = ns.ignore_https_errors
        self.axe_path = ns.axe_path

def validate_start(url: str):
    p = urlparse(url)
    if p.scheme not in VALID_SCHEMES:
        print("Error: URL must start with http(s)://", file=sys.stderr)
        sys.exit(2)

async def main_async():
    ns = parse_args()
    validate_start(ns.url)
    opts = Options(ns)

    start_url = ns.url
    print(f"[i] Crawling {start_url} (max_pages={opts.max_pages}, max_depth={opts.max_depth}, conc={opts.concurrency}) …")
    pages = await crawl_and_audit(start_url, opts)

    print(f"[i] Generating report for {len(pages)} pages …")
    report_html = render_report(start_url, pages)
    Path(opts.out).write_text(report_html, encoding="utf-8")

    total = sum(len(p.violations) for p in pages)
    print(f"[✓] Done. Pages: {len(pages)} | Violations: {total} | Report: {opts.out}")

def main():
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)

if __name__ == "__main__":
    main()
