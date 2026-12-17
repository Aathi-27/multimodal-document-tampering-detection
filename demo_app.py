"""Local demo page for the PDF structure lane.

One small web page, standard library only, so it runs on any machine with
Python 3.8+ and nothing else: no Streamlit, no TensorFlow, no model files.

    python demo_app.py                 # http://127.0.0.1:8765
    python demo_app.py --port 9000

Upload a PDF, or click one of the sample files, and the page shows what the
lane found: the revision table, the pages, and every finding with the object
number, revision, date and page it came from.

The lane itself is pdf_structure.py. This file only renders it.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import tempfile
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pdf_structure import analyze_pdf

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "samples")

SAMPLE_NOTES = {
    "clean_invoice.pdf": "A tax invoice straight from the generator. Nothing was edited.",
    "clean_statement.pdf": "A bank statement, two pages of transactions, untouched.",
    "clean_contract.pdf": "A services agreement, untouched.",
    "tampered_invoice_amount.pdf": "The total was re-typed over a redaction and saved as an incremental update.",
    "tampered_contract_after_signature.pdf": "A signature was added, then the contract value was edited afterwards.",
    "tampered_statement_duplicate_object.pdf": "The same object number was appended twice in one update.",
}

STYLE = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #f6f7f9; color: #16181d;
       font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.wrap { max-width: 1040px; margin: 0 auto; padding: 28px 24px 56px; }
header { display: flex; align-items: baseline; gap: 12px; margin-bottom: 4px; }
h1 { font-size: 20px; margin: 0; letter-spacing: -0.01em; }
h1 span { color: #6b7280; font-weight: 500; }
.lede { color: #4b5563; margin: 6px 0 22px; max-width: 760px; }
.card { background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 18px 20px; margin-bottom: 16px; }
.card h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .08em; color: #6b7280; margin: 0 0 12px; }
.verdict { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
.badge { font-weight: 650; font-size: 15px; padding: 7px 12px; border-radius: 999px; }
.badge.bad { background: #fdecec; color: #a01b1b; border: 1px solid #f5c2c2; }
.badge.ok { background: #e9f7ee; color: #15612f; border: 1px solid #bfe3cb; }
.counts { color: #4b5563; font-variant-numeric: tabular-nums; }
.meta { color: #6b7280; font-size: 13px; margin-top: 10px; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; }
table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
th { text-align: left; font-weight: 600; color: #6b7280; border-bottom: 1px solid #e5e7eb; padding: 6px 8px 6px 0; }
td { border-bottom: 1px solid #f1f2f4; padding: 6px 8px 6px 0; vertical-align: top; }
tr:last-child td { border-bottom: 0; }
.finding { border-left: 3px solid #d1d5db; padding: 2px 0 2px 14px; margin: 0 0 16px; }
.finding.high { border-color: #c0392b; }
.finding.medium { border-color: #c77700; }
.finding.low { border-color: #6b7280; }
.finding.info { border-color: #cbd5e1; }
.fhead { display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; }
.sev { font-size: 11px; font-weight: 700; letter-spacing: .06em; padding: 2px 7px; border-radius: 4px; }
.sev.high { background: #fdecec; color: #a01b1b; }
.sev.medium { background: #fdf3e3; color: #8a5300; }
.sev.low { background: #eef1f5; color: #374151; }
.sev.info { background: #f4f6f8; color: #6b7280; }
.ftitle { font-weight: 600; }
.detail { color: #374151; margin: 6px 0 0; max-width: 860px; }
.where { color: #6b7280; font-size: 12.5px; margin-top: 5px; }
.samples { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.sample { border: 1px solid #e5e7eb; border-radius: 8px; padding: 10px 12px; }
.sample b { display: block; font-size: 13.5px; }
.sample small { color: #6b7280; display: block; margin: 3px 0 8px; }
.sample .links a { font-size: 13px; margin-right: 12px; }
a { color: #1d4ed8; text-decoration: none; }
a:hover { text-decoration: underline; }
form.upload { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
input[type=file] { font-size: 13.5px; }
button { font: inherit; font-size: 13.5px; padding: 7px 14px; border-radius: 7px; border: 1px solid #1d4ed8;
         background: #1d4ed8; color: #fff; cursor: pointer; }
button:hover { background: #1740a8; }
.foot { color: #6b7280; font-size: 12.5px; margin-top: 26px; max-width: 820px; }
.crumb { margin-bottom: 14px; font-size: 13px; }
"""


def _page(title: str, body: str) -> bytes:
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(title)}</title><style>{STYLE}</style></head><body>"
        f"<div class=\"wrap\">{body}</div></body></html>"
    ).encode("utf-8")


def _index() -> bytes:
    rows = []
    for name in sorted(SAMPLE_NOTES):
        path = os.path.join(SAMPLES_DIR, name)
        if not os.path.exists(path):
            continue
        size = os.path.getsize(path)
        rows.append(
            "<div class=\"sample\">"
            f"<b class=\"mono\">{html.escape(name)}</b>"
            f"<small>{html.escape(SAMPLE_NOTES[name])} &middot; {size:,} bytes</small>"
            f"<span class=\"links\">"
            f"<a href=\"/analyse?sample={urllib.parse.quote(name)}\">Analyse</a>"
            f"<a href=\"/json?sample={urllib.parse.quote(name)}\">JSON</a>"
            f"<a href=\"/sample/{urllib.parse.quote(name)}\">Download</a>"
            "</span></div>"
        )
    body = (
        "<header><h1>PDF structure lane <span>&middot; document tampering</span></h1></header>"
        "<p class=\"lede\">Upload a PDF, or start with a sample. The lane reads the file as bytes and "
        "reports what its own structure says about editing: how many times it was updated, which objects "
        "each update added, whether the dates agree, and whether text or objects were written after the "
        "document was issued. Every finding names the object, the revision, the date and the page.</p>"
        "<div class=\"card\"><h2>Analyse a file</h2>"
        "<form class=\"upload\" method=\"post\" action=\"/analyse\" enctype=\"multipart/form-data\">"
        "<input type=\"file\" name=\"file\" accept=\"application/pdf\" required>"
        "<button type=\"submit\">Analyse</button>"
        "<span class=\"meta\">The file is analysed in memory and not stored.</span></form></div>"
        "<div class=\"card\"><h2>Sample files</h2><div class=\"samples\">" + "".join(rows) + "</div></div>"
        "<p class=\"foot\">This lane reads structure only. It does not decide that a document is forged: a "
        "second save is normal, and a person reads the findings next to the content. A document edited and "
        "then printed to a new PDF leaves no structural trace.</p>"
    )
    return _page("PDF structure lane", body)


def _render(result: dict, back: str = "/") -> bytes:
    verdict = result["verdict"]
    counts = verdict["by_severity"]
    if verdict["suspicious"]:
        badge = "<span class=\"badge bad\">STRUCTURE LOOKS ALTERED</span>"
    else:
        badge = "<span class=\"badge ok\">no structural alarm</span>"
    head = (
        f"<div class=\"crumb\"><a href=\"{back}\">&larr; back</a></div>"
        "<header><h1>PDF structure lane <span>&middot; document tampering</span></h1></header>"
        "<div class=\"card\"><h2>Verdict</h2><div class=\"verdict\">"
        f"{badge}<span class=\"counts\">{verdict['finding_count']} findings &middot; "
        f"high {counts['high']} &middot; medium {counts['medium']} &middot; low {counts['low']} &middot; "
        f"info {counts['info']}</span></div>"
        f"<div class=\"meta mono\">{html.escape(os.path.basename(result['file']))} &middot; "
        f"{result['bytes']:,} bytes &middot; sha256 {result['sha256'][:24]}...</div></div>"
    )

    revisions = result.get("revisions") or []
    rev_rows = "".join(
        f"<tr><td class=\"mono\">#{rev['revision']}</td>"
        f"<td class=\"mono\">{html.escape(rev['xref_kind'])}</td>"
        f"<td class=\"mono\">{rev['xref_offset']:,}</td>"
        f"<td class=\"mono\">{rev['byte_range'][0]:,}-{rev['byte_range'][1]:,}</td>"
        f"<td class=\"mono\">{rev['objects_defined']}</td>"
        f"<td class=\"mono\">{html.escape(rev['mod_date'] or '-')}</td></tr>"
        for rev in revisions
    )
    revisions_html = (
        "<div class=\"card\"><h2>Revisions (%d)</h2><table><tr><th>#</th><th>xref</th><th>offset</th>"
        "<th>bytes</th><th>objects</th><th>ModDate recorded in that revision</th></tr>%s</table></div>"
        % (len(revisions), rev_rows)
    )

    pages = result.get("pages") or []
    page_rows = "".join(
        f"<tr><td class=\"mono\">{page['page']}</td>"
        f"<td class=\"mono\">{', '.join(str(c) for c in page['content_objects']) or '-'}</td>"
        f"<td class=\"mono\">{page['text_revision']}</td>"
        f"<td class=\"mono\">{page['text_operators']}</td>"
        f"<td class=\"mono\">{html.escape(', '.join(sorted(page['fonts_used'])) or '-')}</td></tr>"
        for page in pages
    )
    pages_html = (
        "<div class=\"card\"><h2>Pages</h2><table><tr><th>page</th><th>content objects</th>"
        "<th>text written in revision</th><th>text runs</th><th>fonts used</th></tr>%s</table></div>"
        % page_rows
    )

    findings = []
    for finding in result["findings"]:
        where = []
        if finding.get("page") is not None:
            where.append(f"page {finding['page']}")
        if finding.get("object") is not None:
            where.append(f"object {finding['object']}")
        if finding.get("revision") is not None:
            where.append(f"revision {finding['revision']}")
        if finding.get("date"):
            where.append(html.escape(str(finding["date"])))
        findings.append(
            f"<div class=\"finding {finding['severity']}\">"
            f"<div class=\"fhead\"><span class=\"sev {finding['severity']}\">{finding['severity'].upper()}</span>"
            f"<span class=\"mono\">{html.escape(finding['check'])}</span>"
            f"<span class=\"ftitle\">{html.escape(finding['title'])}</span></div>"
            f"<p class=\"detail\">{html.escape(finding['detail'])}</p>"
            f"<div class=\"where\">{' &middot; '.join(where)}</div></div>"
        )
    findings_html = (
        "<div class=\"card\"><h2>Findings</h2>" + ("".join(findings) or "<p>No findings.</p>") + "</div>"
    )

    return _page(
        "PDF structure lane",
        head + revisions_html + pages_html + findings_html
        + "<p class=\"foot\">Every finding above is a fact about the file's bytes. Open the file at the "
        "named object and revision and check it. The lane does not decide that a document is forged.</p>",
    )


def _analyze_path(path: str) -> dict:
    return analyze_pdf(path)


class Handler(BaseHTTPRequestHandler):
    server_version = "structure-lane-demo"

    def log_message(self, fmt, *args):  # quieter console
        pass

    def _send(self, body: bytes, status: int = 200, content_type: str = "text/html; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            return self._send(_index())
        if parsed.path in ("/analyse", "/analyze"):
            name = (query.get("sample") or [""])[0]
            path = os.path.join(SAMPLES_DIR, os.path.basename(name))
            if not name or not os.path.exists(path):
                return self._send(_page("Not found", "<p>No such sample.</p><p><a href=\"/\">back</a></p>"), 404)
            return self._send(_render(_analyze_path(path)))
        if parsed.path == "/json":
            name = (query.get("sample") or [""])[0]
            path = os.path.join(SAMPLES_DIR, os.path.basename(name))
            if not name or not os.path.exists(path):
                return self._send(b'{"error":"no such sample"}', 404, "application/json")
            return self._send(json.dumps(_analyze_path(path), indent=2).encode(), 200, "application/json")
        if parsed.path.startswith("/sample/"):
            name = os.path.basename(urllib.parse.unquote(parsed.path[len("/sample/"):]))
            path = os.path.join(SAMPLES_DIR, name)
            if not os.path.exists(path):
                return self._send(b"not found", 404, "text/plain")
            with open(path, "rb") as handle:
                return self._send(handle.read(), 200, "application/pdf")
        return self._send(_page("Not found", "<p>Not found.</p><p><a href=\"/\">back</a></p>"), 404)

    def do_POST(self):
        if urllib.parse.urlparse(self.path).path not in ("/analyse", "/analyze"):
            return self._send(b"not found", 404, "text/plain")
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 60 * 1024 * 1024:
            return self._send(_page("Bad upload", "<p>No file, or a file over 60 MB.</p>"), 400)
        body = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "")
        filename, payload = _first_file_part(body, content_type)
        if payload is None:
            return self._send(_page("Bad upload", "<p>The upload had no file part.</p>"), 400)
        handle, path = tempfile.mkstemp(suffix=".pdf")
        try:
            with os.fdopen(handle, "wb") as out:
                out.write(payload)
            result = _analyze_path(path)
            result["file"] = filename or "uploaded.pdf"
            return self._send(_render(result))
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass


def _first_file_part(body: bytes, content_type: str):
    """Pull the first file out of a multipart/form-data body."""
    marker = "boundary="
    if marker not in content_type:
        return None, None
    boundary = content_type.split(marker, 1)[1].strip().strip('"')
    delimiter = b"--" + boundary.encode()
    for part in body.split(delimiter):
        if b"filename=" not in part:
            continue
        head, _, rest = part.partition(b"\r\n\r\n")
        filename = ""
        for token in head.split(b";"):
            if b"filename=" in token:
                filename = token.split(b"=", 1)[1].strip().strip(b'"').decode("utf-8", "replace")
        payload = rest.rsplit(b"\r\n", 1)[0]
        return filename, payload
    return None, None


def main() -> int:
    parser = argparse.ArgumentParser(description="Local demo page for the PDF structure lane.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"PDF structure lane demo on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
