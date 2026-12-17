# PDF structure lane

`pdf_structure.py` reads a PDF as bytes and reports what the file's own structure says about
editing: how many times it was updated, which objects each update added, whether the dates agree
with each other, which objects carry the visible content, whether a font exists only in a later
revision, and whether anything was written after a signature.

Every finding is a fact with an object number, a revision number, a date or a page number attached,
so a person can open the file and check the claim. There is no model, no score and no threshold.
Nothing here decides that a document is forged: a second save is normal, and a human reads the
findings next to the content.

Why the pixel signals need this lane: ELA and Grad-CAM answer "does this region look
recompressed", which on a born-digital PDF is a guess. The structure answers "was this file edited
after it was issued", which is checkable.

## What it checks

| check | severity | what it reports |
| --- | --- | --- |
| `incremental_update` | info | one entry per appended revision: byte range, objects added, objects rewritten, that revision's own `/Info /ModDate` |
| `stale_text_in_file` | high | text that no page draws any more but that is still stored in a content stream inside the file, with the string, the object and the revision |
| `content_after_text_revision` | medium | an image, a visible annotation or a font that arrived on a page in a later revision than the text it sits on |
| `font_in_later_revision` | medium | a font object that does not exist in revision 1, with its base font name, page and revision |
| `font_used_once` | low | a font selected for exactly one text run in the whole document |
| `font_not_embedded` | info | a font referenced but not carried in the file |
| `content_changed_without_date_update` | medium | a revision that rewrote page content while `/Info /ModDate` stayed identical to the previous revision |
| `mod_date_goes_backwards` | medium | a later revision whose `ModDate` is older than the previous revision's |
| `metadata_date_order` | high | `ModDate` earlier than `CreationDate` |
| `metadata_info_vs_xmp` | medium | the info dictionary and the XMP packet disagree on the creation or modification date |
| `metadata_date_future` | medium | `ModDate` later than now |
| `metadata_producer_mismatch`, `metadata_creator_mismatch` | low | info and XMP name different writing applications |
| `duplicate_object_number` | high | the same object number listed twice in one cross-reference section, or written twice in one revision |
| `orphan_object` | medium | a complete object in the file that no cross-reference table points at |
| `broken_xref_offset` | high | a cross-reference entry whose offset does not land on that object's header |
| `trailer_size_mismatch` | low | trailer `/Size` smaller than the largest object number |
| `broken_trailer` | high | `/Root` does not resolve to a document catalogue |
| `page_count_mismatch` | high | the page tree's `/Count` disagrees with the pages that are reachable |
| `objects_after_signature` | high | objects written after the byte range a signature covers |
| `signature_range` | info | a signature whose byte range covers the whole file |
| `encrypted_file` | low | `/Encrypt` is set, so strings, text and fonts could not be read and a clean result is inconclusive |

The file is parsed byte for byte and never repaired first. qpdf, pikepdf, PyMuPDF and Acrobat all
silently rebuild a broken cross-reference table on open, which erases exactly the evidence a hand
edit leaves behind: stale offsets, duplicate object numbers, objects nothing points at. That is why
this lane has its own tokenizer, object parser and cross-reference reader instead of sitting on top
of one.

## What it deliberately does not do

- **A rebuilt document leaves nothing.** If a page is edited and the file is printed to a new PDF,
  every structural check comes back clean, because structurally nothing was edited. Only content
  inspection helps there.
- **Scans.** No text layer, so no stale text and no font evidence.
- **Text in a CID font with no `/ToUnicode` map.** The lane decodes through `/ToUnicode` when it is
  present, which covers Word, LibreOffice and Acrobat output. Without it the strings come back as
  glyph codes and are dropped rather than guessed at.
- **Signatures.** It reports what lies outside a signature's byte range. It does not validate the
  CMS blob, the certificate chain or the timestamp.
- **Encrypted files.** Structure is readable, content is not, and the lane says so instead of
  implying a clean bill of health.
- **It is not a verdict.** `incremental_update` alone is what a form fill looks like.

## How to run

```bash
python pdf_structure.py statement.pdf          # readable report, exit 1 if medium or high fired
python pdf_structure.py statement.pdf --json   # the same as a dict
```

```python
from pdf_structure import analyze_pdf, format_report
result = analyze_pdf("statement.pdf")
print(format_report(result))
result["verdict"]      # {'suspicious': bool, 'highest_severity': ..., 'by_check': ...}
result["findings"]     # named findings, each with object, revision, page, date, evidence
```

No new dependencies: the module is standard library only (`zlib`, `re`, `json`, `hashlib`). The
corpus tools are separate and need `reportlab` and `pikepdf` plus the `qpdf` command line tool for
two of the clean controls (`pip install reportlab pikepdf`).

Prove it on the generated corpus:

```bash
python tools/make_pdf_ground_truth.py /tmp/pdf_ground_truth
python tools/run_pdf_lane_eval.py /tmp/pdf_ground_truth
python tools/make_pdf_ground_truth.py --cross-producer /tmp/pdf_cross
python tools/run_pdf_lane_eval.py /tmp/pdf_cross
python -m unittest discover -s tests -v
```

## What it caught

The corpus is generated from code, so the ground truth is known rather than guessed: 25 clean files
(five documents, each as generated and then re-written by qpdf with object streams, qpdf
`--linearize`, a PyMuPDF garbage-collecting save and a pikepdf save), 6 files with a legitimate
workflow edit, and 42 tampered files: three bases times fourteen controlled edits.

**Tampered files caught: 42/42. Clean files with a
false alarm: 0/25.** The whole run takes about 1.5
seconds.

| check | caught |
| --- | --- |
| `broken_xref_offset` | 3/3 |
| `content_after_text_revision` | 6/6 |
| `content_changed_without_date_update` | 3/3 |
| `duplicate_object_number` | 3/3 |
| `font_in_later_revision` | 3/3 |
| `metadata_date_future` | 3/3 |
| `metadata_date_order` | 3/3 |
| `metadata_info_vs_xmp` | 6/6 |
| `objects_after_signature` | 3/3 |
| `orphan_object` | 3/3 |
| `page_count_mismatch` | 3/3 |
| `stale_text_in_file` | 3/3 |

Cross-producer set, to check the lane is not tuned to its own generator: the same edits applied to a
LibreOffice export, a matplotlib chart and a PyMuPDF document. **5/5
tampered caught, 0/3 clean files flagged**
(LibreOffice, matplotlib and PyMuPDF output, untouched).

Seven further files the lane had never seen (a LibreOffice export, a matplotlib chart, a PIL page, a
PyMuPDF document, and three PDFs shipped inside the matplotlib and LibreOffice installations) all
came back with no medium or high finding.

## The false alarms it does produce, and why they are not bugs

These fire on real, legitimate workflows. Each one is a true statement about the file; the human
reading it decides.

- **A stamp added after issue** fires `content_after_text_revision`: an image really was added to a
  page after the text was written. That is the same structural shape as an overlay.
- **A form fill, or a library save that rewrites the content stream with different text**, fires
  `stale_text_in_file`, because the pre-fill text really is still in the file. Read the two strings.
- **PyMuPDF incremental saves do not update `/Info /ModDate`**, so a clean edit made with it fires
  `content_changed_without_date_update`. The file's date genuinely was not updated.
- **A link annotation** adds no visible mark and is deliberately not counted as content arriving
  after the text. A sticky note, a square, a stamp or a free-text annotation is.

## Wiring it into the app (not applied in this patch)

Two lines in `app.py` next to the existing PDF branch, before the page images go to the models:

```python
from pdf_structure import analyze_pdf
pdf_structure = analyze_pdf(uploaded_path)          # runs on the file, not on the page images
```

then put `pdf_structure["findings"]` into `pipeline_results` and render it above the risk tier. The
risk tier stays what it is; the structure findings are the part a person can verify. This patch does
not touch `app.py`, `api_server.py` or `fusion.py`, so nothing that exists today changes behaviour.

## Files in the patch

| file | what it is |
| --- | --- |
| `pdf_structure.py` | the lane: tokenizer, cross-reference reader, checks, CLI |
| `tests/test_pdf_structure.py` | 9 tests, each builds its own PDF in a temp directory |
| `tools/make_pdf_ground_truth.py` | builds the labelled corpus and the cross-producer set |
| `tools/run_pdf_lane_eval.py` | runs the lane over a corpus and prints what it caught, missed and wrongly flagged |
| `PDF_STRUCTURE_LANE.md` | this note |

Nothing is pushed and no pull request is open. The patch is one file to apply or drop.

## Three example outputs, in full

### 1. A clean document, no edit

```
file      /tmp/pdf_gt/clean/clean_invoice_base.pdf
sha256    e0a870a25ca5619dc2afc69ffc69a7480db4c40054556ee97ba1a2455cb992a0
bytes     3282   header %PDF-1.4

revisions 1  (%%EOF markers in file: 1)
  #1  xref table  at byte 2909     bytes 0-3281     objects 10  mod_date D:20220101050000+00'00'

document info
  Author         Aathithya Arasu
  CreationDate   D:20220101050000+00'00'
  Creator        ReportLab PDF Library - www.reportlab.com
  ModDate        D:20220101050000+00'00'
  Producer       ReportLab PDF Library - www.reportlab.com
  Subject        (unspecified)
  Title          Tax Invoice
  Trapped        False
XMP
  CreateDate     2022-01-01T05:00:00Z
  CreatorTool    ReportLab PDF Library - www.reportlab.com
  Format         application/pdf
  MetadataDate   2022-01-01T05:00:00Z
  ModifyDate     2022-01-01T05:00:00Z
  Producer       ReportLab PDF Library - www.reportlab.com

pages
  page 1: content objects [6] (text last written in revision 1), 33 text runs [F1 x29, F2 x3, F3 x1]

findings  4  high 0  medium 0  low 1  info 3  -> no structural alarm

  LOW    font_used_once  [page 1, object 10, revision 1]
    font object 10 (Helvetica-BoldOblique) is used for a single text run
    Across 1 page(s) and 33 text runs, this font is selected for exactly one run on page 1. Ordinary
    documents set body text in a handful of fonts and use each many times; a font that appears once
    is what one re-typed line carries with it. Not proof on its own: a heading in a display face
    looks the same.

  INFO   font_not_embedded  [object 8, revision 1]
    font object 8 (Helvetica) is not embedded
    The font is referenced but its program is not inside the file, so the document renders
    differently on different machines. Common in old or cheap generators; on its own it says nothing
    about tampering.

  INFO   font_not_embedded  [object 9, revision 1]
    font object 9 (Helvetica-Bold) is not embedded
    The font is referenced but its program is not inside the file, so the document renders
    differently on different machines. Common in old or cheap generators; on its own it says nothing
    about tampering.

  INFO   font_not_embedded  [object 10, revision 1]
    font object 10 (Helvetica-BoldOblique) is not embedded
    The font is referenced but its program is not inside the file, so the document renders
    differently on different machines. Common in old or cheap generators; on its own it says nothing
    about tampering.
```

### 2. The invoice amount re-typed over a redaction, saved as an incremental update

The original string is still in the file, and the lane names the object and the revision it sits in.

```
file      /tmp/pdf_gt/tampered/tampered_invoice_text_edit.pdf
sha256    61ab55e2d97fcfb6761a0e2d0bd2bc7e4fba87387b3b56481d4d8c65681fcedf
bytes     6403   header %PDF-1.4

revisions 2  (%%EOF markers in file: 2)
  #1  xref table  at byte 2909     bytes 0-3281     objects 10  mod_date D:20220101050000+00'00'
  #2  xref table  at byte 6122     bytes 3281-6402     objects 6   mod_date D:20220101050000+00'00'

document info
  Author         Aathithya Arasu
  CreationDate   D:20220101050000+00'00'
  Creator        ReportLab PDF Library - www.reportlab.com
  ModDate        D:20220101050000+00'00'
  Producer       ReportLab PDF Library - www.reportlab.com
  Subject        (unspecified)
  Title          Tax Invoice
  Trapped        False
XMP
  CreateDate     2022-01-01T05:00:00Z
  CreatorTool    ReportLab PDF Library - www.reportlab.com
  Format         application/pdf
  MetadataDate   2022-01-01T05:00:00Z
  ModifyDate     2022-01-01T05:00:00Z
  Producer       ReportLab PDF Library - www.reportlab.com

pages
  page 1: content objects [13, 15] (text last written in revision 2), 33 text runs [F1 x29, F2 x2, F3 x1, helv x1]

findings  10  high 1  medium 2  low 2  info 5  -> STRUCTURE LOOKS ALTERED

  HIGH   stale_text_in_file  [object 6, revision 1]
    text no longer on any page is still stored in the file: '1,240.00'
    The string '1,240.00' is drawn by a content stream that is still inside the file (object 6,
    written in revision 1), but no page's current content stream draws it any more. Nothing displays
    it, so every viewer shows the edited document; the original text is nevertheless still there to
    be extracted. This is the strongest structural sign of an in-place edit: a full re-save from a
    clean source does not leave the old text behind. A form fill that writes into the content stream
    can also leave the pre-fill text there, so read the two strings before concluding anything.

  MEDIUM content_changed_without_date_update  [revision 2, 2022-01-01 05:00:00 UTC]
    revision 2 changed page content but left ModDate at 2022-01-01 05:00:00 UTC
    Revision 2 rewrites the page's content stream(s), image(s) or font(s) 13, 14, 15, yet its /Info
    /ModDate is identical to revision 1. A real save updates the date; an identical date across a
    content change means the date was restored afterwards.

  MEDIUM font_in_later_revision  [page 1, object 14, revision 2, D:20220101050000+00'00']
    font object 14 (Helvetica) appears only in revision 2
    The font used on page 1 is defined in object 14, which does not exist in revision 1 and is first
    written in revision 2 (dated D:20220101050000+00'00'). Text that needed a font the original
    document did not contain means text was added or re-typeset, not merely re-saved.

  LOW    font_used_once  [page 1, object 10, revision 1]
    font object 10 (Helvetica-BoldOblique) is used for a single text run
    Across 1 page(s) and 33 text runs, this font is selected for exactly one run on page 1. Ordinary
    documents set body text in a handful of fonts and use each many times; a font that appears once
    is what one re-typed line carries with it. Not proof on its own: a heading in a display face
    looks the same.

  LOW    font_used_once  [page 1, object 14, revision 2]
    font object 14 (Helvetica) is used for a single text run
    Across 1 page(s) and 33 text runs, this font is selected for exactly one run on page 1. Ordinary
    documents set body text in a handful of fonts and use each many times; a font that appears once
    is what one re-typed line carries with it. Not proof on its own: a heading in a display face
    looks the same.

  INFO   font_not_embedded  [object 8, revision 1]
    font object 8 (Helvetica) is not embedded
    The font is referenced but its program is not inside the file, so the document renders
    differently on different machines. Common in old or cheap generators; on its own it says nothing
    about tampering.

  INFO   font_not_embedded  [object 9, revision 1]
    font object 9 (Helvetica-Bold) is not embedded
    The font is referenced but its program is not inside the file, so the document renders
    differently on different machines. Common in old or cheap generators; on its own it says nothing
    about tampering.

  INFO   font_not_embedded  [object 10, revision 1]
    font object 10 (Helvetica-BoldOblique) is not embedded
    The font is referenced but its program is not inside the file, so the document renders
    differently on different machines. Common in old or cheap generators; on its own it says nothing
    about tampering.

  INFO   font_not_embedded  [object 14, revision 2]
    font object 14 (Helvetica) is not embedded
    The font is referenced but its program is not inside the file, so the document renders
    differently on different machines. Common in old or cheap generators; on its own it says nothing
    about tampering.

  INFO   incremental_update  [revision 2, D:20220101050000+00'00']
    revision 2 of 2 was appended to the file
    The file contains 2 incremental updates. Revision 2 sits at bytes 3281-6402 and adds 5 object(s)
    (11, 12, 13, 14, 15) and rewrites 1 (5). Its declared modification date is
    D:20220101050000+00'00'.
```

### 3. A signature added, then the amount edited afterwards

Everything written after the signed byte range is listed by object number.

```
file      /tmp/pdf_gt/tampered/tampered_contract_after_signature.pdf
sha256    555049639a7c0935150507a407e3b2c5107e8237b93d2689263239671fbf72e5
bytes     6434   header %PDF-1.4

revisions 3  (%%EOF markers in file: 3)
  #1  xref table  at byte 2778     bytes 0-3150     objects 10  mod_date D:20220101050000+00'00'
  #2  xref table  at byte 3410     bytes 3150-3542     objects 1   mod_date D:20220101050000+00'00'
  #3  xref table  at byte 6152     bytes 3542-6433     objects 6   mod_date D:20220101050000+00'00'

document info
  Author         Aathithya Arasu
  CreationDate   D:20220101050000+00'00'
  Creator        ReportLab PDF Library - www.reportlab.com
  ModDate        D:20220101050000+00'00'
  Producer       ReportLab PDF Library - www.reportlab.com
  Subject        (unspecified)
  Title          Services agreement
  Trapped        False
XMP
  CreateDate     2022-01-01T05:00:00Z
  CreatorTool    ReportLab PDF Library - www.reportlab.com
  Format         application/pdf
  MetadataDate   2022-01-01T05:00:00Z
  ModifyDate     2022-01-01T05:00:00Z
  Producer       ReportLab PDF Library - www.reportlab.com

pages
  page 1: content objects [14, 16] (text last written in revision 3), 19 text runs [F1 x16, F2 x1, F3 x1, helv x1]

findings  13  high 2  medium 2  low 3  info 6  -> STRUCTURE LOOKS ALTERED

  HIGH   objects_after_signature  [object 11]
    6 object(s) were added after the signature in object 11
    Object 11 carries a signature whose /ByteRange covers bytes 0-3333 and 3399-3543. 6 object(s)
    were written after the signed range: 5, 12, 13, 14, 15, 16. Anything added after signing is
    outside the signature and is exactly what the signature cannot vouch for.

  HIGH   stale_text_in_file  [object 6, revision 1]
    text no longer on any page is still stored in the file: 'Total contract value: 9,60,000.00 for the twelve month term.'
    The string 'Total contract value: 9,60,000.00 for the twelve month term.' is drawn by a content
    stream that is still inside the file (object 6, written in revision 1), but no page's current
    content stream draws it any more. Nothing displays it, so every viewer shows the edited
    document; the original text is nevertheless still there to be extracted. This is the strongest
    structural sign of an in-place edit: a full re-save from a clean source does not leave the old
    text behind. A form fill that writes into the content stream can also leave the pre-fill text
    there, so read the two strings before concluding anything.

  MEDIUM content_changed_without_date_update  [revision 3, 2022-01-01 05:00:00 UTC]
    revision 3 changed page content but left ModDate at 2022-01-01 05:00:00 UTC
    Revision 3 rewrites the page's content stream(s), image(s) or font(s) 14, 15, 16, yet its /Info
    /ModDate is identical to revision 2. A real save updates the date; an identical date across a
    content change means the date was restored afterwards.

  MEDIUM font_in_later_revision  [page 1, object 15, revision 3, D:20220101050000+00'00']
    font object 15 (Helvetica) appears only in revision 3
    The font used on page 1 is defined in object 15, which does not exist in revision 1 and is first
    written in revision 3 (dated D:20220101050000+00'00'). Text that needed a font the original
    document did not contain means text was added or re-typeset, not merely re-saved.

  LOW    font_used_once  [page 1, object 9, revision 1]
    font object 9 (Helvetica-Bold) is used for a single text run
    Across 1 page(s) and 19 text runs, this font is selected for exactly one run on page 1. Ordinary
    documents set body text in a handful of fonts and use each many times; a font that appears once
    is what one re-typed line carries with it. Not proof on its own: a heading in a display face
    looks the same.

  LOW    font_used_once  [page 1, object 10, revision 1]
    font object 10 (Helvetica-BoldOblique) is used for a single text run
    Across 1 page(s) and 19 text runs, this font is selected for exactly one run on page 1. Ordinary
    documents set body text in a handful of fonts and use each many times; a font that appears once
    is what one re-typed line carries with it. Not proof on its own: a heading in a display face
    looks the same.

  LOW    font_used_once  [page 1, object 15, revision 3]
    font object 15 (Helvetica) is used for a single text run
    Across 1 page(s) and 19 text runs, this font is selected for exactly one run on page 1. Ordinary
    documents set body text in a handful of fonts and use each many times; a font that appears once
    is what one re-typed line carries with it. Not proof on its own: a heading in a display face
    looks the same.

  INFO   font_not_embedded  [object 8, revision 1]
    font object 8 (Helvetica) is not embedded
    The font is referenced but its program is not inside the file, so the document renders
    differently on different machines. Common in old or cheap generators; on its own it says nothing
    about tampering.

  INFO   font_not_embedded  [object 9, revision 1]
    font object 9 (Helvetica-Bold) is not embedded
    The font is referenced but its program is not inside the file, so the document renders
    differently on different machines. Common in old or cheap generators; on its own it says nothing
    about tampering.

  INFO   font_not_embedded  [object 10, revision 1]
    font object 10 (Helvetica-BoldOblique) is not embedded
    The font is referenced but its program is not inside the file, so the document renders
    differently on different machines. Common in old or cheap generators; on its own it says nothing
    about tampering.

  INFO   font_not_embedded  [object 15, revision 3]
    font object 15 (Helvetica) is not embedded
    The font is referenced but its program is not inside the file, so the document renders
    differently on different machines. Common in old or cheap generators; on its own it says nothing
    about tampering.

  INFO   incremental_update  [revision 2, D:20220101050000+00'00']
    revision 2 of 3 was appended to the file
    The file contains 3 incremental updates. Revision 2 sits at bytes 3150-3542 and adds 1 object(s)
    (11) and rewrites 0 (none). Its declared modification date is D:20220101050000+00'00'.

  INFO   incremental_update  [revision 3, D:20220101050000+00'00']
    revision 3 of 3 was appended to the file
    The file contains 3 incremental updates. Revision 3 sits at bytes 3542-6433 and adds 5 object(s)
    (12, 13, 14, 15, 16) and rewrites 1 (5). Its declared modification date is
    D:20220101050000+00'00'.
```
