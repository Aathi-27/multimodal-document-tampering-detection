"""Tests for the deterministic PDF structure lane.

Run with:
    python -m unittest discover -s tests -v
    python tests/test_pdf_structure.py

Every test builds its own small PDF in a temporary directory, so nothing here
depends on files that are not in the repository.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pdf_structure as ps  # noqa: E402


def _build_pdf(path: str, amount: str = "1,240.00") -> str:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    canvas_obj = canvas.Canvas(path, pagesize=A4)
    canvas_obj.setFont("Helvetica", 11)
    canvas_obj.drawString(72, 760, "NORTHLINE TRADING")
    canvas_obj.drawString(72, 740, "Tax invoice INV-2026-0417")
    canvas_obj.drawString(72, 720, "Billed to Meridian Logistics")
    canvas_obj.drawString(72, 700, f"Total due: {amount}")
    canvas_obj.drawString(72, 680, "Payment terms: net 30 days")
    canvas_obj.setFont("Helvetica-Bold", 11)
    canvas_obj.drawString(72, 660, "Thank you for your business")
    canvas_obj.showPage()
    canvas_obj.save()
    return path


def _checks(result, severities=("high", "medium")):
    return {f["check"] for f in result["findings"] if f["severity"] in severities}


class StructureLaneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="pdf-structure-tests-")
        cls.base = _build_pdf(os.path.join(cls.tmp, "base.pdf"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _copy(self, name: str) -> str:
        target = os.path.join(self.tmp, name)
        shutil.copyfile(self.base, target)
        return target

    # -- clean files -------------------------------------------------------
    def test_clean_file_has_no_alarm(self):
        result = ps.analyze_pdf(self.base)
        self.assertEqual(len(result["revisions"]), 1)
        self.assertEqual(_checks(result), set())
        self.assertFalse(result["verdict"]["suspicious"])

    @unittest.skipUnless(shutil.which("qpdf"), "qpdf not installed")
    def test_object_streams_rewrite_is_clean(self):
        out = os.path.join(self.tmp, "objstm.pdf")
        subprocess.run(
            ["qpdf", "--object-streams=generate", self.base, out], check=True, capture_output=True
        )
        result = ps.analyze_pdf(out)
        self.assertEqual(_checks(result), set())

    @unittest.skipUnless(shutil.which("qpdf"), "qpdf not installed")
    def test_linearized_file_counts_as_one_revision(self):
        out = os.path.join(self.tmp, "linearized.pdf")
        subprocess.run(["qpdf", "--linearize", self.base, out], check=True, capture_output=True)
        result = ps.analyze_pdf(out)
        self.assertTrue(result["linearized"])
        self.assertEqual(len(result["revisions"]), 1)
        self.assertEqual(_checks(result), set())

    # -- edits -------------------------------------------------------------
    def test_redacted_amount_leaves_stale_text(self):
        import fitz

        target = self._copy("edited.pdf")
        doc = fitz.open(target)
        page = doc[0]
        for rect in page.search_for("1,240.00"):
            page.add_redact_annot(rect)
        page.apply_redactions()
        page.insert_text((72, 700), "Total due: 8,240.00", fontsize=11)
        doc.save(target, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
        doc.close()

        result = ps.analyze_pdf(target)
        self.assertEqual(len(result["revisions"]), 2)
        self.assertIn("stale_text_in_file", _checks(result))
        stale = [f for f in result["findings"] if f["check"] == "stale_text_in_file"]
        self.assertTrue(any("1,240.00" in f["evidence"]["text"] for f in stale))

    def test_metadata_date_before_creation_is_flagged(self):
        import fitz

        target = self._copy("backdated.pdf")
        doc = fitz.open(target)
        doc.set_metadata({"modDate": "D:20190101000000+00'00'"})
        doc.save(target, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
        doc.close()

        result = ps.analyze_pdf(target)
        self.assertIn("metadata_date_order", _checks(result))

    def test_duplicate_object_number_is_flagged(self):
        target = self._copy("duplicate.pdf")
        with open(self.base, "rb") as handle:
            raw = handle.read()
        num = max(int(m.group(1)) for m in re.finditer(rb"(?<![0-9])(\d+)\s+\d+\s+obj\b", raw)) + 1
        body = f"<< /Type /Annot /Subtype /Square /Rect [10 10 100 60] >>"
        _append_raw_revision(
            self.base, target, [(num, body), (num, body)]
        )
        result = ps.analyze_pdf(target)
        self.assertIn("duplicate_object_number", _checks(result))

    def test_orphan_object_is_flagged(self):
        target = self._copy("orphan.pdf")
        num = 900
        _append_raw_revision(self.base, target, [(num, "<< /Type /Annot >>")], omit=(num,))
        result = ps.analyze_pdf(target)
        self.assertIn("orphan_object", _checks(result))

    def test_unparseable_file_does_not_raise(self):
        target = os.path.join(self.tmp, "broken.pdf")
        with open(target, "wb") as handle:
            handle.write(b"%PDF-1.7\nthis is not really a pdf\n")
        result = ps.analyze_pdf(target)
        self.assertTrue(result["verdict"]["suspicious"])
        self.assertTrue(any(f["check"] in ("unparseable", "broken_trailer") for f in result["findings"]))

    def test_cli_json_output_is_valid(self):
        out = subprocess.run(
            [sys.executable, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pdf_structure.py"),
             self.base, "--json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        import json

        payload = json.loads(out.stdout)
        self.assertEqual(payload["file"], os.path.abspath(self.base))


def _append_raw_revision(path, out, objects, omit=()):
    """Minimal byte-level appender used by the tests (mirrors the corpus tool)."""
    with open(path, "rb") as handle:
        data = handle.read()
    doc = ps.PdfDocument(data)
    trailer = doc.trailer()
    prev = doc.revisions[-1].xref_offset

    body = bytearray(data)
    if not body.endswith(b"\n"):
        body.extend(b"\n")
    offsets = []
    for num, obj in objects:
        offsets.append((num, len(body)))
        body.extend(f"{num} 0 obj\n{obj}\nendobj\n".encode())
    xref_pos = len(body)
    body.extend(b"xref\n0 1\n0000000000 65535 f \n")
    for num, off in offsets:
        if num in omit:
            continue
        body.extend(f"{num} 1\n{off:010d} 00000 n \n".encode())
    bits = [f"/Size {max(n for n, _ in offsets) + 1}", f"/Root {trailer.get('Root')}"]
    if trailer.get("Info") is not None:
        bits.append(f"/Info {trailer.get('Info')}")
    bits.append(f"/Prev {prev}")
    body.extend(b"trailer\n<< " + " ".join(bits).encode() + b" >>\n")
    body.extend(f"startxref\n{xref_pos}\n%%EOF\n".encode())
    with open(out, "wb") as handle:
        handle.write(bytes(body))


if __name__ == "__main__":
    unittest.main(verbosity=2)
