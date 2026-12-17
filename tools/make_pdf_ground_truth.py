"""Build a labelled PDF corpus for the structure lane.

Every file in the corpus is generated here from code, so the ground truth is
known rather than guessed:

  clean      a document with no edit at all. The lane must report no medium or
             high finding on any of these, whatever writer produced them
             (ReportLab, qpdf with object streams, qpdf --linearize, a PyMuPDF
             garbage-collecting re-save, a pikepdf re-save).
  legit      a document with a change a real workflow makes (a link annotation
             added, a stamp image added, a form-style re-save). The lane is
             allowed to report structural facts here; these files exist to show
             which findings a human then has to read rather than which are
             wrong.
  tampered   a document edited with one controlled change, recorded in
             labels.json as the checks that should fire.

Usage:
    python tools/make_pdf_ground_truth.py /tmp/pdf_ground_truth
    python tools/run_pdf_lane_eval.py /tmp/pdf_ground_truth
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import zlib

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pdf_structure as ps  # noqa: E402  (used to read trailers back)


# ---------------------------------------------------------------------------
# Clean base documents
# ---------------------------------------------------------------------------

BASE_DATE = "D:20220101050000+00'00'"
PRODUCER = "ReportLab PDF Library - www.reportlab.com"


def _doc(path, title, pagesize=A4):
    return SimpleDocTemplate(
        path,
        pagesize=pagesize,
        title=title,
        author="Aathithya Arasu",
        creator=PRODUCER,
        producer=PRODUCER,
    )


def build_invoice(path):
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    body.fontSize = 10
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=colors.grey)
    story = [
        Paragraph("NORTHLINE TRADING PVT LTD", styles["Heading2"]),
        Paragraph("14 Anna Salai, Chennai 600002 &nbsp;|&nbsp; GSTIN 33AABCN1234M1Z5", small),
        Spacer(1, 10 * mm),
        Paragraph("TAX INVOICE INV-2026-0417", styles["Heading3"]),
        Paragraph("Billed to: Meridian Logistics, 8 Mount Road, Chennai 600002", body),
        Paragraph("Invoice date: 12 April 2026 &nbsp; Due date: 12 May 2026", body),
        Spacer(1, 6 * mm),
    ]
    rows = [
        ["Description", "Qty", "Rate", "Amount"],
        ["Freight forwarding, Chennai to Kochi", "12", "480.00", "5,760.00"],
        ["Customs documentation", "12", "160.00", "1,920.00"],
        ["Warehouse handling, 3 days", "3", "420.00", "1,260.00"],
        ["Subtotal", "", "", "8,940.00"],
        ["GST at 18%", "", "", "1,609.20"],
        ["Total due", "", "", "1,240.00"],
    ]
    table = Table(rows, colWidths=[85 * mm, 20 * mm, 30 * mm, 30 * mm])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph("Payment to: HDFC Bank, a/c 50200012345678, IFSC HDFC0000123", body))
    story.append(Paragraph("This is a computer generated invoice. E&amp;OE.", small))
    _doc(path, "Tax Invoice").build(story)


def build_payslip(path):
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    body.fontSize = 10
    story = [
        Paragraph("MERIDIAN LOGISTICS", styles["Heading2"]),
        Paragraph("Payslip for the month of March 2026", styles["Heading3"]),
        Spacer(1, 6 * mm),
        Paragraph("Employee: Aathithya Arasu S &nbsp;|&nbsp; Code: ML-2291", body),
        Paragraph("Designation: Software Engineer &nbsp;|&nbsp; Location: Chennai", body),
        Spacer(1, 6 * mm),
    ]
    rows = [
        ["Earnings", "Amount", "Deductions", "Amount"],
        ["Basic", "32,000.00", "Provident fund", "3,840.00"],
        ["House rent allowance", "12,800.00", "Professional tax", "200.00"],
        ["Special allowance", "6,400.00", "Income tax", "2,100.00"],
        ["Transport allowance", "1,600.00", "Insurance", "540.00"],
        ["Gross", "52,800.00", "Total deductions", "6,680.00"],
    ]
    table = Table(rows, colWidths=[45 * mm, 30 * mm, 45 * mm, 30 * mm])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph("Net pay for March 2026: 46,120.00", styles["Heading3"]))
    story.append(Paragraph("Credited to HDFC a/c ending 5678 on 31 March 2026.", body))
    story.append(Paragraph("This is a system generated payslip and does not require a signature.", body))
    story.append(Spacer(1, 10 * mm))
    story.append(Paragraph("Leave balance", styles["Heading3"]))
    story.append(
        Paragraph(
            "Earned leave 6.5 days, casual leave 2 days, sick leave 4 days as on 31 March 2026.",
            body,
        )
    )
    _doc(path, "Payslip March 2026").build(story)


def build_statement(path):
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    body.fontSize = 9
    story = [
        Paragraph("HDFC BANK", styles["Heading2"]),
        Paragraph("Statement of account 50200012345678", styles["Heading3"]),
        Paragraph("Aathithya Arasu S, 22 Bharathi Street, Chennai 600017", body),
        Paragraph("Statement period 1 March 2026 to 31 March 2026", body),
        Spacer(1, 6 * mm),
    ]
    rows = [["Date", "Description", "Withdrawal", "Deposit", "Balance"]]
    data = [
        ("01 Mar", "Opening balance", "", "", "84,210.55"),
        ("03 Mar", "UPI groceries", "1,240.00", "", "82,970.55"),
        ("07 Mar", "Salary credit Meridian", "", "52,800.00", "135,770.55"),
        ("11 Mar", "Rent transfer", "18,000.00", "", "117,770.55"),
        ("14 Mar", "Electricity board", "2,340.00", "", "115,430.55"),
        ("18 Mar", "ATM withdrawal", "5,000.00", "", "110,430.55"),
        ("23 Mar", "Card payment", "3,180.00", "", "107,250.55"),
        ("31 Mar", "Closing balance", "", "", "107,250.55"),
    ]
    rows.extend(list(row) for row in data)
    table = Table(rows, colWidths=[18 * mm, 55 * mm, 28 * mm, 28 * mm, 30 * mm])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph("This statement is generated on 1 April 2026 and is valid without signature.", body))
    story.append(Paragraph("For queries call 1800 202 6161 or write to care@hdfcbank.example", body))
    _doc(path, "Account statement March 2026").build(story)


def build_certificate(path):
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    body.fontSize = 11
    story = [
        Spacer(1, 30 * mm),
        Paragraph("ST JOSEPH'S COLLEGE OF ENGINEERING", styles["Heading1"]),
        Paragraph("Certificate of participation", styles["Heading2"]),
        Spacer(1, 12 * mm),
        Paragraph("This is to certify that Aathithya Arasu S, roll number 23IT322,", body),
        Paragraph("of the Department of Information Technology, participated in the", body),
        Paragraph("national level hackathon held on 21 and 22 February 2026 at", body),
        Paragraph("Chennai, and completed the build within the allotted time.", body),
        Spacer(1, 20 * mm),
        Paragraph("Dr R Ramanathan", styles["Heading3"]),
        Paragraph("Head of Department, Information Technology", body),
        Paragraph("Issued 24 February 2026, reference SJCE/IT/2026/0442", body),
    ]
    _doc(path, "Certificate of participation").build(story)


def build_contract(path):
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    body.fontSize = 9
    clause = ParagraphStyle("clause", parent=body, leftIndent=8, spaceAfter=4)
    story = [
        Paragraph("SERVICES AGREEMENT", styles["Heading2"]),
        Paragraph("Between Northline Trading Pvt Ltd and Meridian Logistics", styles["Heading3"]),
        Spacer(1, 6 * mm),
    ]
    for i, text in enumerate(
        [
            "1. Scope. The supplier shall provide freight forwarding and customs documentation "
            "services for the routes listed in Schedule A.",
            "2. Term. This agreement runs from 1 April 2026 to 31 March 2027 and renews for "
            "twelve months unless either party gives sixty days notice.",
            "3. Payment. Invoices are payable within thirty days of receipt. Disputed amounts "
            "are withheld only with written notice.",
            "4. Liability. Each party's liability is limited to the value of the services "
            "supplied in the three months before the claim.",
            "5. Confidentiality. Commercial terms remain confidential for two years after the "
            "term ends.",
            "6. Governing law. This agreement is governed by the laws of India and the courts "
            "at Chennai have exclusive jurisdiction.",
        ],
        start=1,
    ):
        story.append(Paragraph(text, clause))
    story.append(Spacer(1, 14 * mm))
    story.append(Paragraph("Signed for Northline Trading: ______________________   Date: ____________", body))
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph("Signed for Meridian Logistics: ______________________   Date: ____________", body))
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph("Total contract value: 9,60,000.00 for the twelve month term.", body))
    _doc(path, "Services agreement").build(story)


BASE_BUILDERS = {
    "invoice": build_invoice,
    "payslip": build_payslip,
    "statement": build_statement,
    "certificate": build_certificate,
    "contract": build_contract,
}

# Bases that carry an XMP packet as well as an info dictionary, so the
# metadata cross-checks have two sources to compare.
XMP_BASES = {"invoice", "statement", "contract"}

XMP_TEMPLATE = """<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="pdf_structure ground truth">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:pdf="http://ns.adobe.com/pdf/1.3/"
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/">
   <pdf:Producer>{producer}</pdf:Producer>
   <xmp:CreatorTool>{producer}</xmp:CreatorTool>
   <xmp:CreateDate>{create}</xmp:CreateDate>
   <xmp:ModifyDate>{modify}</xmp:ModifyDate>
   <xmp:MetadataDate>{modify}</xmp:MetadataDate>
   <dc:format>application/pdf</dc:format>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""


def _attach_xmp(path, create="2022-01-01T05:00:00Z", modify="2022-01-01T05:00:00Z", producer=PRODUCER):
    import pikepdf

    packet = XMP_TEMPLATE.format(create=create, modify=modify, producer=producer).encode("utf-8")
    tmp = path + ".tmp"
    with pikepdf.open(path) as pdf:
        pdf.Root.Metadata = pdf.make_stream(packet)
        pdf.Root.Metadata.Type = pikepdf.Name("/Metadata")
        pdf.Root.Metadata.Subtype = pikepdf.Name("/XML")
        pdf.save(tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Controlled edits
# ---------------------------------------------------------------------------


def _copy(base, out):
    shutil.copyfile(base, out)
    return out


def _incremental(base, out, edit, mod_date=None):
    """Apply *edit* with PyMuPDF and save as an incremental update."""
    import fitz

    _copy(base, out)
    doc = fitz.open(out)
    edit(doc)
    if mod_date is not None:
        doc.set_metadata({"modDate": mod_date})
    doc.save(out, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
    doc.close()
    return out


def _stamp_png(path, label="PAID"):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (360, 140), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle([4, 4, 355, 135], outline=(180, 30, 30), width=6)
    draw.text((60, 55), label, fill=(180, 30, 30))
    image.save(path)
    return path


# what each base document says that a forger would want to change
REDACT_TARGETS = {
    "invoice": ("1,240.00", "8,240.00"),
    "payslip": ("46,120.00", "56,120.00"),
    "statement": ("1,240.00", "9,240.00"),
    "certificate": ("SJCE/IT/2026/0442", "SJCE/IT/2026/0999"),
    "contract": ("9,60,000.00", "6,60,000.00"),
}


def edit_redact_amount(doc, old, new):
    page = doc[0]
    hits = page.search_for(old)
    if not hits:
        raise RuntimeError(f"could not find {old!r} to redact")
    for rect in hits:
        page.add_redact_annot(rect)
    page.apply_redactions()
    page.insert_text((hits[0].x0, hits[0].y1 - 2), new, fontsize=10)


def edit_overlay_image(doc, png, anchor=None):
    import fitz as _fitz

    page = doc[0]
    hits = page.search_for(anchor) if anchor else []
    rect = hits[0] if hits else page.rect
    target = _fitz.Rect(rect.x0 - 10, rect.y0 - 46, rect.x0 + 170, rect.y0 - 8)
    page.insert_image(target, filename=png)


def edit_add_annotation(doc):
    page = doc[0]
    page.add_text_annot((80, 700), "checked against the ledger")


def edit_new_font(doc):
    page = doc[0]
    page.insert_text(
        (72, 90),
        "Approved by accounts on 15 April 2026",
        fontsize=10,
        fontfile="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        fontname="DejaVu",
    )


def edit_same_content_resave(doc):
    """Rewrite the page content without changing a character of it."""
    page = doc[0]
    page.clean_contents()


# ---------------------------------------------------------------------------
# Raw-byte edits (what a hand edit or a broken merge leaves behind)
# ---------------------------------------------------------------------------


def _append_revision(path, out, objects, offset_shift=None, omit_from_xref=()):
    """Append an incremental update containing *objects* (list of (num, body)).

    Objects are written before the new cross-reference table; a number listed
    twice in *objects* gets two entries in that table, which is what a hand
    append or a broken merge looks like. Object numbers missing from the table
    stay in the file unreachable, and *offset_shift* writes a deliberately
    wrong offset.
    """
    data = open(path, "rb").read()
    doc = ps.PdfDocument(data)
    trailer = doc.trailer()
    root = trailer.get("Root")
    info = trailer.get("Info")
    size = trailer.get("Size", 0)
    prev = doc.revisions[-1].xref_offset

    body = bytearray(data)
    if not body.endswith(b"\n"):
        body.extend(b"\n")
    offsets = []
    for num, obj_body in objects:
        offsets.append((num, len(body)))
        body.extend(f"{num} 0 obj\n".encode())
        body.extend(obj_body if isinstance(obj_body, bytes) else obj_body.encode())
        body.extend(b"\nendobj\n")

    xref_pos = len(body)
    body.extend(b"xref\n0 1\n0000000000 65535 f \n")
    grouped = {}
    for num, off in offsets:
        grouped.setdefault(num, []).append(off)
    for num in sorted(grouped):
        if num in omit_from_xref:
            continue
        for off in grouped[num]:
            if offset_shift and num in offset_shift:
                off = off + offset_shift[num]
            # one subsection per occurrence, so a number listed twice really is
            # listed twice rather than silently renumbered
            body.extend(f"{num} 1\n{off:010d} 00000 n \n".encode())
    highest = max(grouped) + 1 if grouped else 0
    new_size = max(size if isinstance(size, int) else 0, highest)
    trailer_bits = [f"/Size {new_size}"]
    if root is not None:
        trailer_bits.append(f"/Root {root}")
    if info is not None:
        trailer_bits.append(f"/Info {info}")
    trailer_bits.append(f"/Prev {prev}")
    body.extend(b"trailer\n<< " + " ".join(trailer_bits).encode() + b" >>\n")
    body.extend(f"startxref\n{xref_pos}\n%%EOF\n".encode())
    open(out, "wb").write(bytes(body))
    return out


def _next_objnum(path):
    data = open(path, "rb").read()
    numbers = [int(m.group(1)) for m in re.finditer(rb"(?<![0-9])(\d{1,10})\s+\d{1,5}\s+obj\b", data)]
    return max(numbers, default=0) + 1


def tamper_duplicate_object(base, out):
    num = _next_objnum(base)
    obj = f"<< /Type /Annot /Subtype /Square /Rect [40 40 240 90] /Contents (reviewed) >>"
    return _append_revision(base, out, [(num, obj), (num, obj)])


def tamper_orphan_object(base, out):
    num = _next_objnum(base)
    obj = "<< /Type /Annot /Subtype /Square /Rect [60 60 260 110] /Contents (hidden note) >>"
    return _append_revision(base, out, [(num, obj)], omit_from_xref=(num,))


def tamper_broken_xref(base, out):
    num = _next_objnum(base)
    obj = "<< /Type /Annot /Subtype /Square /Rect [70 70 270 120] /Contents (offset note) >>"
    return _append_revision(base, out, [(num, obj)], offset_shift={num: 7})


def _signature_object(path, num):
    placeholder = "0" * 64
    body = (
        "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached "
        "/Name (A. Arasu) /M (D:20261215090000+05'30') "
        "/ByteRange [0 0000000000 0000000000 0000000000] "
        f"/Contents <{placeholder}> >>"
    )
    return body


def tamper_after_signature(base, out_signed, out_final, old="1,240.00", new="8,240.00"):
    """Add a synthetic signature, then edit the document after it."""
    num = _next_objnum(base)
    _append_revision(base, out_signed, [(num, _signature_object(out_signed, num))])
    data = open(out_signed, "rb").read()
    br_match = re.search(rb"/ByteRange \[0 (\d+) (\d+) (\d+)\]", data)
    if not br_match:
        raise RuntimeError("could not locate the ByteRange placeholder")
    contents_match = re.search(rb"/Contents <0{64}>", data)
    if not contents_match:
        raise RuntimeError("could not locate the signature placeholder")
    contents_start = contents_match.start() + len("/Contents ")
    contents_end = contents_match.end()
    br = [0, contents_start, contents_end, len(data) - contents_end]
    replacement = f"/ByteRange [0 {br[1]} {br[2]} {br[3]}]".encode()
    old_field = br_match.group(0)
    if len(replacement) != len(old_field):
        # keep byte offsets stable by padding with spaces
        pad = len(old_field) - len(replacement)
        if pad < 0:
            raise RuntimeError("ByteRange replacement is longer than the placeholder")
        replacement = replacement + b" " * pad
    data = data[:br_match.start()] + replacement + data[br_match.end():]
    open(out_signed, "wb").write(data)
    _incremental(out_signed, out_final, lambda d: edit_redact_amount(d, old, new))
    return out_final


def tamper_date_restored(base, out, old="1,240.00", new="8,240.00"):
    return _incremental(base, out, lambda d: edit_redact_amount(d, old, new), mod_date=BASE_DATE)


def tamper_metadata_only(base, out):
    return _incremental(base, out, lambda doc: None, mod_date="D:20260815183000+05'30'")


def tamper_future_date(base, out):
    return _incremental(base, out, lambda doc: None, mod_date="D:20330101000000+00'00'")


def tamper_backdated(base, out):
    return _incremental(base, out, lambda doc: None, mod_date="D:20190101000000+00'00'")


def tamper_xmp_only(base, out):
    import pikepdf

    _copy(base, out)
    with pikepdf.open(out) as pdf:
        meta = pdf.Root.Metadata
        payload = bytes(meta.read_bytes()).replace(b"2022-01-01T05:00:00Z", b"2026-08-15T18:30:00Z", 1)
        pdf.Root.Metadata = pdf.make_stream(payload)
        pdf.Root.Metadata.Type = pikepdf.Name("/Metadata")
        pdf.Root.Metadata.Subtype = pikepdf.Name("/XML")
        pdf.save(out + ".tmp")
    os.replace(out + ".tmp", out)
    return out


def tamper_page_removed(base, out):
    import pikepdf

    _copy(base, out)
    with pikepdf.open(out) as pdf:
        kids = pdf.Root.Pages.Kids
        if len(kids) > 1:
            del kids[-1]
        else:
            del kids[0]
        pdf.save(out + ".tmp")
    os.replace(out + ".tmp", out)
    return out


# ---------------------------------------------------------------------------
# Clean controls produced by real tools
# ---------------------------------------------------------------------------


def clean_qpdf_object_streams(base, out):
    subprocess.run(
        ["qpdf", "--object-streams=generate", "--recompress-flate", "--compression-level=9", base, out],
        check=True,
        capture_output=True,
    )
    return out


def clean_qpdf_linearized(base, out):
    subprocess.run(["qpdf", "--linearize", base, out], check=True, capture_output=True)
    return out


def clean_fitz_gc(base, out):
    import fitz

    doc = fitz.open(base)
    doc.save(out, garbage=4, deflate=True, clean=True)
    doc.close()
    return out


def clean_pikepdf_resave(base, out):
    import pikepdf

    with pikepdf.open(base) as pdf:
        pdf.save(out, object_stream_mode=pikepdf.ObjectStreamMode.generate)
    return out


def legit_link_annotation(base, out):
    import fitz

    def edit(doc):
        doc[0].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 600, 300, 620), "uri": "https://example.invalid/terms"})

    return _incremental(base, out, edit)


def legit_stamp_image(base, out, png):
    return _incremental(base, out, lambda doc: edit_overlay_image(doc, png))


# ---------------------------------------------------------------------------
# Corpus assembly
# ---------------------------------------------------------------------------


def build_corpus(outdir: str) -> list:
    os.makedirs(outdir, exist_ok=True)
    clean_dir = os.path.join(outdir, "clean")
    tamper_dir = os.path.join(outdir, "tampered")
    legit_dir = os.path.join(outdir, "legit")
    for path in (clean_dir, tamper_dir, legit_dir):
        os.makedirs(path, exist_ok=True)
    png = _stamp_png(os.path.join(outdir, "stamp.png"))
    entries = []

    bases = {}
    for name, builder in BASE_BUILDERS.items():
        base_path = os.path.join(clean_dir, f"clean_{name}_base.pdf")
        builder(base_path)
        if name in XMP_BASES:
            _attach_xmp(base_path)
        bases[name] = base_path
        entries.append(
            {
                "file": os.path.relpath(base_path, outdir),
                "label": "clean",
                "base": name,
                "edit": "as generated by ReportLab" + (" plus an XMP packet" if name in XMP_BASES else ""),
                "expected": [],
            }
        )

    for name, base_path in bases.items():
        for suffix, func, note in [
            ("qpdf_objstm", clean_qpdf_object_streams, "qpdf rewrite with object streams"),
            ("qpdf_linearized", clean_qpdf_linearized, "qpdf --linearize"),
            ("fitz_gc", clean_fitz_gc, "PyMuPDF garbage-collecting re-save"),
            ("pikepdf_resave", clean_pikepdf_resave, "pikepdf re-save"),
        ]:
            out = os.path.join(clean_dir, f"clean_{name}_{suffix}.pdf")
            func(base_path, out)
            entries.append(
                {
                    "file": os.path.relpath(out, outdir),
                    "label": "clean",
                    "base": name,
                    "edit": note,
                    "expected": [],
                }
            )

    legit = [
        ("link_annotation", legit_link_annotation, "a link annotation added by a PDF library",
         []),
        ("stamp_image", lambda b, o: legit_stamp_image(b, o, png), "an approval stamp image added after issue",
         ["content_after_text_revision"]),
    ]
    for name in ("invoice", "statement", "contract"):
        for suffix, func, note, expected in legit:
            out = os.path.join(legit_dir, f"legit_{name}_{suffix}.pdf")
            func(bases[name], out)
            entries.append(
                {
                    "file": os.path.relpath(out, outdir),
                    "label": "legit",
                    "base": name,
                    "edit": note,
                    "expected": expected,
                }
            )

    tampered_specs = [
        ("text_edit", None,
         "the invoice amount re-typed over a redaction, saved as an incremental update",
         ["stale_text_in_file"]),
        ("overlay_image", None,
         "a stamp image laid over the amount, saved as an incremental update",
         ["content_after_text_revision"]),
        ("new_font", lambda b, o: _incremental(b, o, edit_new_font),
         "a line of text added in a font the document did not contain",
         ["font_in_later_revision"]),
        ("annotation_after_text", lambda b, o: _incremental(b, o, edit_add_annotation),
         "a text annotation added on top of an issued page",
         ["content_after_text_revision"]),
        ("date_restored", None,
         "content edited, then ModDate set back to the original creation date",
         ["content_changed_without_date_update"]),
        ("metadata_only", tamper_metadata_only,
         "only the info dictionary ModDate was moved, nothing else",
         ["metadata_info_vs_xmp"]),
        ("xmp_only", tamper_xmp_only,
         "only the XMP ModifyDate was moved, the info dictionary left alone",
         ["metadata_info_vs_xmp"]),
        ("future_date", tamper_future_date, "ModDate set to 2033",
         ["metadata_date_future"]),
        ("backdated", tamper_backdated, "ModDate set before the creation date",
         ["metadata_date_order"]),
        ("duplicate_object", tamper_duplicate_object,
         "the same object number appended twice in one update",
         ["duplicate_object_number"]),
        ("orphan_object", tamper_orphan_object,
         "an object appended with no cross-reference entry pointing at it",
         ["orphan_object"]),
        ("broken_xref", tamper_broken_xref,
         "an object appended with a cross-reference offset seven bytes wrong",
         ["broken_xref_offset"]),
        ("page_removed", tamper_page_removed,
         "a page dropped from the page tree without updating /Count",
         ["page_count_mismatch"]),
        ("after_signature", None,
         "a signature added, then the amount edited afterwards",
         ["objects_after_signature"]),
    ]

    for name in ("invoice", "statement", "contract"):
        for suffix, func, note, expected in tampered_specs:
            out = os.path.join(tamper_dir, f"tampered_{name}_{suffix}.pdf")
            old, new = REDACT_TARGETS[name]
            if suffix == "after_signature":
                signed = os.path.join(tamper_dir, f"_signed_{name}.pdf")
                tamper_after_signature(bases[name], signed, out, old, new)
                os.remove(signed)
            elif suffix == "text_edit":
                _incremental(bases[name], out, lambda d: edit_redact_amount(d, old, new))
            elif suffix == "overlay_image":
                _incremental(bases[name], out, lambda d: edit_overlay_image(d, png, old))
            elif suffix == "date_restored":
                tamper_date_restored(bases[name], out, old, new)
            else:
                func(bases[name], out)
            entries.append(
                {
                    "file": os.path.relpath(out, outdir),
                    "label": "tampered",
                    "base": name,
                    "edit": note,
                    "expected": expected,
                }
            )

    labels_path = os.path.join(outdir, "labels.json")
    with open(labels_path, "w") as handle:
        json.dump({"documents": entries}, handle, indent=2)
    return entries




# ---------------------------------------------------------------------------
# Cross-producer set: edits applied to files this project did not make
# ---------------------------------------------------------------------------


def _libreoffice_pdf(text: str, outdir: str) -> str:
    """Ask LibreOffice for a PDF, so the base has a structure nothing here wrote."""
    os.makedirs(outdir, exist_ok=True)
    source = os.path.join(outdir, "source.txt")
    with open(source, "w") as handle:
        handle.write(text)
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", outdir, source],
        check=True,
        capture_output=True,
        timeout=180,
    )
    return os.path.join(outdir, "source.pdf")


def build_cross_producer_set(outdir: str) -> list:
    """Tamper with files produced by other software, to check the lane generalises."""
    os.makedirs(outdir, exist_ok=True)
    entries = []

    lo_text = (
        "SERVICE AGREEMENT\n\n"
        "This agreement is between Northline Trading and Meridian Logistics.\n"
        "Total contract value: 9,60,000.00 for the twelve month term.\n"
        "Payment within thirty days of receipt.\n"
    )
    try:
        lo_pdf = _libreoffice_pdf(lo_text, outdir)
    except (OSError, subprocess.SubprocessError):
        lo_pdf = None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure, axis = plt.subplots(figsize=(8, 5))
    xs = np.linspace(0, 10, 100)
    axis.plot(xs, np.sin(xs), label="signal")
    axis.set_title("Monthly throughput 2026")
    axis.legend()
    mpl_pdf = os.path.join(outdir, "chart.pdf")
    figure.savefig(mpl_pdf)
    plt.close(figure)

    import fitz

    made_pdf = os.path.join(outdir, "made.pdf")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "SERVICE RECORD", fontsize=16)
    page.insert_text((72, 130), "Issued to Aathithya Arasu S", fontsize=11)
    page.insert_text((72, 150), "Reference ML-2291", fontsize=11)
    doc.save(made_pdf)
    doc.close()

    clean_sources = [("libreoffice", lo_pdf), ("matplotlib", mpl_pdf), ("pymupdf", made_pdf)]
    for name, path in clean_sources:
        if path and os.path.exists(path):
            target = os.path.join(outdir, f"clean_{name}.pdf")
            shutil.copyfile(path, target)
            entries.append(
                {
                    "file": os.path.relpath(target, outdir),
                    "label": "clean",
                    "base": name,
                    "edit": f"as produced by {name}",
                    "expected": [],
                }
            )

    if lo_pdf and os.path.exists(lo_pdf):
        target = os.path.join(outdir, "tampered_libreoffice_text_edit.pdf")
        _incremental(lo_pdf, target, lambda d: edit_redact_amount(d, "9,60,000.00", "6,60,000.00"))
        entries.append(
            {
                "file": os.path.relpath(target, outdir),
                "label": "tampered",
                "base": "libreoffice",
                "edit": "contract value re-typed in a LibreOffice PDF",
                "expected": ["stale_text_in_file"],
            }
        )

        target = os.path.join(outdir, "tampered_libreoffice_orphan.pdf")
        tamper_orphan_object(lo_pdf, target)
        entries.append(
            {
                "file": os.path.relpath(target, outdir),
                "label": "tampered",
                "base": "libreoffice",
                "edit": "orphan object appended to a LibreOffice PDF",
                "expected": ["orphan_object"],
            }
        )

        target = os.path.join(outdir, "tampered_libreoffice_page_removed.pdf")
        tamper_page_removed(lo_pdf, target)
        entries.append(
            {
                "file": os.path.relpath(target, outdir),
                "label": "tampered",
                "base": "libreoffice",
                "edit": "page dropped from a LibreOffice PDF without updating /Count",
                "expected": ["page_count_mismatch"],
            }
        )

    target = os.path.join(outdir, "tampered_matplotlib_duplicate.pdf")
    tamper_duplicate_object(mpl_pdf, target)
    entries.append(
        {
            "file": os.path.relpath(target, outdir),
            "label": "tampered",
            "base": "matplotlib",
            "edit": "duplicate object number appended to a matplotlib PDF",
            "expected": ["duplicate_object_number"],
        }
    )

    target = os.path.join(outdir, "tampered_pymupdf_annotation.pdf")
    _incremental(made_pdf, target, edit_add_annotation)
    entries.append(
        {
            "file": os.path.relpath(target, outdir),
            "label": "tampered",
            "base": "pymupdf",
            "edit": "text annotation added to a PyMuPDF document",
            "expected": ["content_after_text_revision"],
        }
    )

    with open(os.path.join(outdir, "labels.json"), "w") as handle:
        json.dump({"documents": entries}, handle, indent=2)
    return entries


def build_samples(outdir: str) -> list:
    """The six PDFs shipped in samples/: three clean, three edited."""
    import tempfile

    os.makedirs(outdir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="pdf-samples-")
    bases = {}
    for name, builder in BASE_BUILDERS.items():
        path = os.path.join(tmp, f"{name}.pdf")
        builder(path)
        if name in XMP_BASES:
            _attach_xmp(path)
        bases[name] = path

    written = []

    def keep(source: str, name: str) -> None:
        target = os.path.join(outdir, name)
        shutil.copyfile(source, target)
        written.append(name)

    keep(bases["invoice"], "clean_invoice.pdf")
    keep(bases["statement"], "clean_statement.pdf")
    keep(bases["contract"], "clean_contract.pdf")

    edited = os.path.join(tmp, "invoice_amount.pdf")
    _incremental(bases["invoice"], edited, lambda d: edit_redact_amount(d, "1,240.00", "8,240.00"))
    keep(edited, "tampered_invoice_amount.pdf")

    signed = os.path.join(tmp, "contract_signed.pdf")
    after = os.path.join(tmp, "contract_after_signature.pdf")
    tamper_after_signature(bases["contract"], signed, after, "9,60,000.00", "6,60,000.00")
    keep(after, "tampered_contract_after_signature.pdf")

    duplicate = os.path.join(tmp, "statement_duplicate.pdf")
    tamper_duplicate_object(bases["statement"], duplicate)
    keep(duplicate, "tampered_statement_duplicate_object.pdf")

    shutil.rmtree(tmp, ignore_errors=True)
    return written


def main(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:])
    cross = None
    samples = None
    if "--samples" in argv:
        index = argv.index("--samples")
        samples = argv[index + 1]
        del argv[index:index + 2]
    if "--cross-producer" in argv:
        index = argv.index("--cross-producer")
        cross = argv[index + 1]
        del argv[index:index + 2]
    if samples:
        written = build_samples(samples)
        print(f"wrote {len(written)} sample PDFs to {samples}: " + ", ".join(written))
        return 0
    outdir = argv[0] if argv else "/tmp/pdf_ground_truth"
    entries = build_cross_producer_set(cross) if cross else build_corpus(outdir)
    outdir = cross or outdir
    counts = {}
    for entry in entries:
        counts[entry["label"]] = counts.get(entry["label"], 0) + 1
    print(f"wrote {len(entries)} files to {outdir}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
