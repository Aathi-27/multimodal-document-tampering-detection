"""Deterministic PDF structure lane for document tampering triage.

This module reads a PDF as bytes and reports *structural* facts that a person
can verify by hand: how many times the file was incrementally updated, which
objects each update added, whether the modification date agrees with the
document information dictionary and the XMP packet, which objects carry the
visible content, whether a font appears only in a later revision, and whether
anything was written after a signature.

Design rules:

1. No model, no thresholds, no scores. Every output is a fact with an object
   number, a revision number, a date or a page number attached, so a reviewer
   can open the file and check the claim.
2. Parse the file as it is, byte for byte. We deliberately do not repair the
   file first: qpdf, pikepdf, PyMuPDF and Acrobat all silently rebuild a broken
   cross-reference table, which destroys exactly the evidence a hand edit
   leaves behind (stale offsets, orphan objects, duplicate object numbers).
3. Never crash on a malformed file. Parse problems are reported as findings,
   not exceptions.

What this lane does not do: it does not decide that a document is forged. A
second save is normal (form fill, e-signature, a re-export). The lane reports
the structure; a human reads the findings together with the content.

Usage:
    from pdf_structure import analyze_pdf, format_report
    result = analyze_pdf("statement.pdf")
    print(format_report(result))

    python pdf_structure.py statement.pdf
    python pdf_structure.py statement.pdf --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

WHITESPACE = b"\x00\t\n\x0c\r "
DELIMS = b"()<>[]{}/%"
MAX_REVISIONS = 200


# ---------------------------------------------------------------------------
# Minimal PDF object model
# ---------------------------------------------------------------------------


class PdfName(str):
    """A PDF name object (the leading slash is stripped)."""

    __slots__ = ()


@dataclass(frozen=True)
class PdfRef:
    num: int
    gen: int

    def __str__(self) -> str:  # pragma: no cover - display helper
        return f"{self.num} {self.gen} R"


@dataclass
class PdfStream:
    dictionary: Dict[str, Any]
    raw: bytes
    data_start: int
    data_end: int


class ParseError(Exception):
    pass


class Lexer:
    """Byte-level tokenizer / recursive object parser for PDF syntax."""

    def __init__(self, data: bytes, pos: int = 0):
        self.data = data
        self.pos = pos

    # -- whitespace and comments -------------------------------------------
    def skip_ws(self) -> None:
        data = self.data
        n = len(data)
        p = self.pos
        while p < n:
            c = data[p]
            if c in WHITESPACE:
                p += 1
            elif c == 0x25:  # '%' comment runs to end of line
                while p < n and data[p] not in b"\r\n":
                    p += 1
            else:
                break
        self.pos = p

    def at_end(self) -> bool:
        self.skip_ws()
        return self.pos >= len(self.data)

    # -- primitive tokens --------------------------------------------------
    def read_regular_token(self) -> bytes:
        self.skip_ws()
        data = self.data
        n = len(data)
        p = self.pos
        start = p
        while p < n and data[p] not in WHITESPACE and data[p] not in DELIMS:
            p += 1
        if p == start:
            raise ParseError(f"expected a token at byte {p}")
        self.pos = p
        return data[start:p]

    def peek_word(self) -> bytes:
        saved = self.pos
        try:
            return self.read_regular_token()
        except ParseError:
            return b""
        finally:
            self.pos = saved

    def read_literal_string(self) -> bytes:
        data = self.data
        n = len(data)
        p = self.pos
        assert data[p] == 0x28  # '('
        p += 1
        depth = 1
        out = bytearray()
        while p < n:
            c = data[p]
            if c == 0x5C:  # backslash
                p += 1
                if p >= n:
                    break
                esc = data[p]
                mapping = {0x6E: 0x0A, 0x72: 0x0D, 0x74: 0x09, 0x62: 0x08, 0x66: 0x0C}
                if esc in mapping:
                    out.append(mapping[esc])
                    p += 1
                elif 0x30 <= esc <= 0x37:
                    oct_digits = bytearray()
                    while p < n and len(oct_digits) < 3 and 0x30 <= data[p] <= 0x37:
                        oct_digits.append(data[p])
                        p += 1
                    out.append(int(oct_digits.decode(), 8) & 0xFF)
                elif esc in b"\r\n":
                    if esc == 0x0D and p + 1 < n and data[p + 1] == 0x0A:
                        p += 2
                    else:
                        p += 1
                else:
                    out.append(esc)
                    p += 1
                continue
            if c == 0x28:
                depth += 1
                out.append(c)
                p += 1
                continue
            if c == 0x29:
                depth -= 1
                p += 1
                if depth == 0:
                    break
                out.append(c)
                continue
            out.append(c)
            p += 1
        self.pos = p
        return bytes(out)

    def read_hex_string(self) -> bytes:
        data = self.data
        end = data.find(b">", self.pos + 1)
        if end == -1:
            raise ParseError("unterminated hex string")
        body = re.sub(rb"[^0-9A-Fa-f]", b"", data[self.pos + 1:end])
        if len(body) % 2:
            body += b"0"
        self.pos = end + 1
        return bytes.fromhex(body.decode())

    def read_name(self) -> PdfName:
        data = self.data
        p = self.pos + 1
        n = len(data)
        start = p
        while p < n and data[p] not in WHITESPACE and data[p] not in DELIMS:
            p += 1
        raw = data[start:p]
        self.pos = p
        if b"#" in raw:
            out = bytearray()
            i = 0
            while i < len(raw):
                if raw[i] == 0x23 and i + 2 < len(raw):
                    try:
                        out.append(int(raw[i + 1:i + 3], 16))
                        i += 3
                        continue
                    except ValueError:
                        pass
                out.append(raw[i])
                i += 1
            raw = bytes(out)
        return PdfName(raw.decode("latin-1"))

    # -- objects -----------------------------------------------------------
    def parse_object(self, depth: int = 0) -> Any:
        if depth > 64:
            raise ParseError("object nesting too deep")
        self.skip_ws()
        data = self.data
        if self.pos >= len(data):
            raise ParseError("unexpected end of data")
        c = data[self.pos]
        if c == 0x2F:  # '/'
            return self.read_name()
        if c == 0x28:  # '('
            return self.read_literal_string()
        if c == 0x5B:  # '['
            self.pos += 1
            items: List[Any] = []
            while True:
                self.skip_ws()
                if self.pos >= len(data):
                    raise ParseError("unterminated array")
                if data[self.pos] == 0x5D:  # ']'
                    self.pos += 1
                    return items
                items.append(self.parse_object(depth + 1))
        if c == 0x3C:  # '<'
            if data[self.pos:self.pos + 2] == b"<<":
                self.pos += 2
                result: Dict[str, Any] = {}
                while True:
                    self.skip_ws()
                    if self.pos >= len(data):
                        raise ParseError("unterminated dictionary")
                    if data[self.pos:self.pos + 2] == b">>":
                        self.pos += 2
                        return result
                    key = self.parse_object(depth + 1)
                    if not isinstance(key, PdfName):
                        raise ParseError(f"dictionary key is not a name: {key!r}")
                    result[str(key)] = self.parse_object(depth + 1)
            return self.read_hex_string()
        token = self.read_regular_token()
        if token == b"true":
            return True
        if token == b"false":
            return False
        if token == b"null":
            return None
        if _INT_RE.fullmatch(token):
            value = int(token)
            saved = self.pos
            try:
                self.skip_ws()
                gen_tok = self.read_regular_token()
                if _INT_RE.fullmatch(gen_tok):
                    self.skip_ws()
                    if self.data[self.pos:self.pos + 1] == b"R":
                        after = self.pos + 1
                        if after >= len(self.data) or self.data[after] in WHITESPACE or self.data[after] in DELIMS:
                            self.pos = after
                            return PdfRef(value, int(gen_tok))
            except ParseError:
                pass
            self.pos = saved
            return value
        if _REAL_RE.fullmatch(token):
            return float(token)
        raise ParseError(f"unexpected token {token!r} at byte {self.pos}")


_INT_RE = re.compile(rb"[+-]?\d+")
_REAL_RE = re.compile(rb"[+-]?(\d+\.\d*|\.\d+)")


def parse_indirect_object(data: bytes, offset: int) -> Tuple[int, int, Any, int]:
    """Parse "num gen obj ... endobj" at *offset*.

    Returns (num, gen, object, end_offset). Streams come back as PdfStream with
    their raw (still encoded) bytes.
    """
    lex = Lexer(data, offset)
    lex.skip_ws()
    num_tok = lex.read_regular_token()
    gen_tok = lex.read_regular_token()
    kw = lex.read_regular_token()
    if kw != b"obj":
        raise ParseError(f"no 'obj' keyword at byte {offset}")
    obj = lex.parse_object()
    lex.skip_ws()
    end = lex.pos
    if isinstance(obj, dict) and data[lex.pos:lex.pos + 6] == b"stream":
        p = lex.pos + 6
        if data[p:p + 2] == b"\r\n":
            p += 2
        elif data[p:p + 1] in (b"\n", b"\r"):
            p += 1
        length = obj.get("Length")
        data_end = None
        if isinstance(length, int) and length >= 0:
            candidate = p + length
            tail = data[candidate:candidate + 20]
            if b"endstream" in tail:
                data_end = candidate
        if data_end is None:
            marker = data.find(b"endstream", p)
            data_end = len(data) if marker == -1 else marker
            while data_end > p and data[data_end - 1] in b"\r\n":
                data_end -= 1
        obj = PdfStream(dictionary=obj, raw=data[p:data_end], data_start=p, data_end=data_end)
        end = data_end
    return int(num_tok), int(gen_tok), obj, end


# ---------------------------------------------------------------------------
# Stream decoding
# ---------------------------------------------------------------------------


def _apply_png_predictor(data: bytes, columns: int, colors: int, bpc: int) -> bytes:
    bpp = max(1, (colors * bpc + 7) // 8)
    row_len = max(1, (columns * colors * bpc + 7) // 8)
    out = bytearray()
    prev = bytearray(row_len)
    i = 0
    while i < len(data):
        filter_type = data[i]
        i += 1
        row = bytearray(data[i:i + row_len])
        i += row_len
        if len(row) < row_len:
            row.extend(b"\x00" * (row_len - len(row)))
        if filter_type == 1:
            for j in range(bpp, row_len):
                row[j] = (row[j] + row[j - bpp]) & 0xFF
        elif filter_type == 2:
            for j in range(row_len):
                row[j] = (row[j] + prev[j]) & 0xFF
        elif filter_type == 3:
            for j in range(row_len):
                left = row[j - bpp] if j >= bpp else 0
                row[j] = (row[j] + ((left + prev[j]) >> 1)) & 0xFF
        elif filter_type == 4:
            for j in range(row_len):
                a = row[j - bpp] if j >= bpp else 0
                b = prev[j]
                c = prev[j - bpp] if j >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[j] = (row[j] + pred) & 0xFF
        out.extend(row)
        prev = row
    return bytes(out)


def decode_stream(stream: PdfStream, resolve) -> bytes:
    """Decode a stream's bytes with the common filters. Never raises."""
    raw = stream.raw
    filters = stream.dictionary.get("Filter")
    params = stream.dictionary.get("DecodeParms") or stream.dictionary.get("DP")
    if filters is None:
        return raw
    if isinstance(filters, PdfRef):
        filters = resolve(filters)
    if isinstance(params, PdfRef):
        params = resolve(params)
    if not isinstance(filters, list):
        filters = [filters]
    if not isinstance(params, list):
        params = [params] * len(filters)
    data = raw
    for name, parm in zip(filters, params):
        if isinstance(name, PdfRef):
            name = resolve(name)
        if isinstance(parm, PdfRef):
            parm = resolve(parm)
        if name in ("FlateDecode", "Fl"):
            try:
                data = zlib.decompress(data)
            except zlib.error:
                try:
                    data = zlib.decompressobj().decompress(data)
                except zlib.error:
                    return b""
            if isinstance(parm, dict):
                predictor = parm.get("Predictor", 1)
                if isinstance(predictor, int) and predictor >= 10:
                    data = _apply_png_predictor(
                        data,
                        int(parm.get("Columns", 1) or 1),
                        int(parm.get("Colors", 1) or 1),
                        int(parm.get("BitsPerComponent", 8) or 8),
                    )
        elif name in ("ASCIIHexDecode", "AHx"):
            body = re.sub(rb"[^0-9A-Fa-f]", b"", data.split(b">")[0])
            if len(body) % 2:
                body += b"0"
            data = bytes.fromhex(body.decode())
        elif name in ("ASCII85Decode", "A85"):
            try:
                import base64

                body = data.strip()
                if body.endswith(b"~>"):
                    body = body[:-2]
                data = base64.a85decode(body, adobe=False)
            except Exception:
                return b""
        else:
            # image codecs (DCTDecode, JPXDecode, CCITTFaxDecode) are not
            # needed for structural analysis; leave the bytes encoded.
            return data
    return data


# ---------------------------------------------------------------------------
# Cross-reference sections, revisions and the object table
# ---------------------------------------------------------------------------


@dataclass
class XrefEntry:
    objnum: int
    gen: int
    offset: Optional[int] = None      # byte offset for type-1 entries
    stm: Optional[int] = None         # object stream number for type-2 entries
    index: Optional[int] = None       # index inside the object stream
    free: bool = False


@dataclass
class Revision:
    index: int                        # 1-based, chronological
    xref_offset: int
    kind: str                         # 'table' or 'stream'
    entries: List[XrefEntry]
    trailer: Dict[str, Any]
    prev_offset: Optional[int]
    eof_offset: int
    byte_start: int

    @property
    def object_numbers(self) -> List[int]:
        return sorted({e.objnum for e in self.entries if not e.free})


_XREF_ENTRY_RE = re.compile(rb"(\d{1,10})\s+(\d{1,5})\s+([nf])")


def _parse_xref_table(data: bytes, offset: int) -> Tuple[List[XrefEntry], Dict[str, Any], int]:
    pos = offset + len(b"xref")
    entries: List[XrefEntry] = []
    trailer: Dict[str, Any] = {}
    guard = 0
    while True:
        guard += 1
        if guard > 100000:
            raise ParseError("runaway xref table")
        lex = Lexer(data, pos)
        lex.skip_ws()
        pos = lex.pos
        if data[pos:pos + 7] == b"trailer":
            tlex = Lexer(data, pos + 7)
            parsed = tlex.parse_object()
            trailer = parsed if isinstance(parsed, dict) else {}
            return entries, trailer, tlex.pos
        try:
            first_tok = lex.read_regular_token()
        except ParseError:
            break
        try:
            count_tok = lex.read_regular_token()
        except ParseError:
            break
        if not (_INT_RE.fullmatch(first_tok) and _INT_RE.fullmatch(count_tok)):
            break
        first = int(first_tok)
        count = int(count_tok)
        pos = lex.pos
        for i in range(count):
            m = _XREF_ENTRY_RE.search(data, pos)
            if not m:
                break
            objnum = first + i
            entries.append(
                XrefEntry(
                    objnum=objnum,
                    gen=int(m.group(2)),
                    offset=int(m.group(1)),
                    free=(m.group(3) == b"f"),
                )
            )
            pos = m.end()
    return entries, trailer, pos


def _decode_xref_stream(obj: PdfStream) -> List[XrefEntry]:
    d = obj.dictionary
    widths = d.get("W") or [1, 1, 1]
    if not isinstance(widths, list) or len(widths) < 3:
        raise ParseError("bad /W in cross-reference stream")
    widths = [int(w) for w in widths[:3]]
    size = int(d.get("Size", 0) or 0)
    index = d.get("Index") or [0, size]
    if not isinstance(index, list):
        index = [0, size]
    payload = decode_stream(obj, lambda v: v)
    entries: List[XrefEntry] = []
    pos = 0
    for i in range(0, len(index) - 1, 2):
        first = int(index[i])
        count = int(index[i + 1])
        for k in range(count):
            if pos + sum(widths) > len(payload):
                return entries
            fields = []
            for w in widths:
                fields.append(int.from_bytes(payload[pos:pos + w], "big") if w else None)
                pos += w
            entry_type = fields[0] if widths[0] else 1
            if entry_type == 0:
                entries.append(XrefEntry(objnum=first + k, gen=fields[2] or 0, free=True))
            elif entry_type == 1:
                entries.append(XrefEntry(objnum=first + k, gen=fields[2] or 0, offset=fields[1]))
            elif entry_type == 2:
                entries.append(XrefEntry(objnum=first + k, gen=0, stm=fields[1], index=fields[2]))
    return entries


def _read_xref_section(data: bytes, offset: int) -> Tuple[str, List[XrefEntry], Dict[str, Any]]:
    if offset < 0 or offset >= len(data):
        raise ParseError(f"cross-reference offset {offset} is outside the file")
    if data.startswith(b"xref", offset):
        entries, trailer, _ = _parse_xref_table(data, offset)
        return "table", entries, trailer
    num, gen, obj, _ = parse_indirect_object(data, offset)
    if not isinstance(obj, PdfStream):
        raise ParseError(f"cross-reference offset {offset} does not point at a stream")
    if str(obj.dictionary.get("Type", "")) != "XRef":
        raise ParseError(f"cross-reference offset {offset} points at object {num}, not an /XRef stream")
    return "stream", _decode_xref_stream(obj), obj.dictionary


def parse_revisions(data: bytes) -> Tuple[List[Revision], List[str]]:
    """Walk the /Prev chain from the last startxref. Returns (revisions, warnings)."""
    warnings: List[str] = []
    tail = data.rfind(b"startxref")
    if tail == -1:
        raise ParseError("no startxref marker: this is not a complete PDF")
    lex = Lexer(data, tail + len(b"startxref"))
    lex.skip_ws()
    try:
        last_offset = int(lex.read_regular_token())
    except (ParseError, ValueError):
        raise ParseError("startxref is not followed by an offset")

    chain: List[Tuple[int, str, List[XrefEntry], Dict[str, Any]]] = []
    seen = set()
    cur: Optional[int] = last_offset
    while cur is not None:
        if cur in seen:
            warnings.append(f"cross-reference chain loops back to offset {cur}")
            break
        if len(chain) >= MAX_REVISIONS:
            warnings.append(f"stopped after {MAX_REVISIONS} revisions")
            break
        seen.add(cur)
        try:
            kind, entries, trailer = _read_xref_section(data, cur)
        except ParseError as exc:
            warnings.append(f"revision at offset {cur} could not be read: {exc}")
            break
        chain.append((cur, kind, entries, trailer))
        prev = trailer.get("Prev")
        cur = int(prev) if isinstance(prev, int) else None

    chain.reverse()
    revisions: List[Revision] = []
    prev_eof = 0
    for i, (offset, kind, entries, trailer) in enumerate(chain, start=1):
        eof = data.find(b"%%EOF", offset)
        if eof == -1:
            eof = len(data)
        revisions.append(
            Revision(
                index=i,
                xref_offset=offset,
                kind=kind,
                entries=entries,
                trailer=trailer,
                prev_offset=trailer.get("Prev") if isinstance(trailer.get("Prev"), int) else None,
                eof_offset=eof,
                byte_start=prev_eof,
            )
        )
        prev_eof = eof + len(b"%%EOF")
    return revisions, warnings


@dataclass
class ObjSlot:
    objnum: int
    gen: int
    revision: int
    offset: Optional[int] = None
    stm: Optional[int] = None
    index: Optional[int] = None


class PdfDocument:
    """A PDF read as bytes, with the object table built from its own xref chain."""

    def __init__(self, data: bytes):
        self.data = data
        self.warnings: List[str] = []
        self.revisions: List[Revision] = []
        self.slots: Dict[int, ObjSlot] = {}
        self.defined_in: Dict[int, List[int]] = {}
        self._cache: Dict[int, Any] = {}
        self._objstm_cache: Dict[int, Dict[int, Any]] = {}
        self.revisions, self.warnings = parse_revisions(data)
        if not self.revisions:
            raise ParseError("no readable cross-reference section")
        if _is_linearized(data) and len(self.revisions) >= 2 and self.revisions[0].xref_offset < 8192:
            # A linearized file carries a first-page cross-reference section at
            # the front and the main one at the end. Both describe one save, so
            # counting them as two revisions would report every linearized file
            # as an edit.
            first = self.revisions.pop(0)
            self.revisions[0].entries = first.entries + self.revisions[0].entries
            self.revisions[0].byte_start = 0
            for position, rev in enumerate(self.revisions, start=1):
                rev.index = position
        for rev in self.revisions:
            for entry in rev.entries:
                if entry.free:
                    continue
                self.defined_in.setdefault(entry.objnum, []).append(rev.index)
                self.slots[entry.objnum] = ObjSlot(
                    objnum=entry.objnum,
                    gen=entry.gen,
                    revision=rev.index,
                    offset=entry.offset,
                    stm=entry.stm,
                    index=entry.index,
                )

    # -- access ------------------------------------------------------------
    def trailer(self) -> Dict[str, Any]:
        return self.revisions[-1].trailer if self.revisions else {}

    def revision_of(self, objnum: Optional[int]) -> Optional[int]:
        if objnum is None:
            return None
        slot = self.slots.get(objnum)
        return slot.revision if slot else None

    def versions_of(self, objnum: int) -> List[Tuple[int, Any]]:
        """Every version of one object the file still contains, oldest first."""
        versions: List[Tuple[int, Any]] = []
        for rev in self.revisions:
            for entry in rev.entries:
                if entry.objnum != objnum or entry.free:
                    continue
                if entry.offset is None:
                    continue
                try:
                    num, _gen, obj, _end = parse_indirect_object(self.data, entry.offset)
                except (ParseError, ValueError):
                    continue
                if num == objnum:
                    versions.append((rev.index, obj))
        return versions

    def get_at(self, objnum: int, revision: int) -> Any:
        """The value of an object as it stood at the end of *revision*.

        Used for metadata: the current /Info object is the newest one, so
        asking for a revision's own date has to go back to the version of the
        object that revision's cross-reference table pointed at.
        """
        for rev in reversed([r for r in self.revisions if r.index <= revision]):
            for entry in rev.entries:
                if entry.objnum != objnum or entry.free:
                    continue
                if entry.offset is not None:
                    try:
                        num, _gen, obj, _end = parse_indirect_object(self.data, entry.offset)
                        return obj if num == objnum else None
                    except (ParseError, ValueError):
                        return None
                if entry.stm is not None:
                    return self._from_objstm(entry.stm).get(objnum)
        return None

    def revision_date(self, revision: int) -> Optional[str]:
        """ModDate recorded in that revision's own /Info object, if any."""
        for rev in self.revisions:
            if rev.index != revision:
                continue
            info_ref = rev.trailer.get("Info")
            if isinstance(info_ref, PdfRef):
                info = self.get_at(info_ref.num, revision)
                if isinstance(info, PdfStream):
                    info = info.dictionary
                info = info if isinstance(info, dict) else {}
            else:
                info = self.resolve_dict(info_ref)
            raw = info.get("ModDate")
            if isinstance(raw, bytes):
                return raw.decode("latin-1", "replace")
            if isinstance(raw, str):
                return raw
            return None
        return None

    def get(self, objnum: int) -> Any:
        if objnum in self._cache:
            return self._cache[objnum]
        slot = self.slots.get(objnum)
        if slot is None:
            return None
        value: Any = None
        try:
            if slot.offset is not None:
                num, gen, obj, _ = parse_indirect_object(self.data, slot.offset)
                value = obj if num == objnum else None
            elif slot.stm is not None:
                value = self._from_objstm(slot.stm).get(objnum)
        except (ParseError, ValueError, IndexError):
            value = None
        self._cache[objnum] = value
        return value

    def _from_objstm(self, stm_num: int) -> Dict[int, Any]:
        if stm_num in self._objstm_cache:
            return self._objstm_cache[stm_num]
        result: Dict[int, Any] = {}
        container = self.get(stm_num)
        if isinstance(container, PdfStream):
            payload = decode_stream(container, self.resolve)
            n = container.dictionary.get("N", 0)
            first = container.dictionary.get("First", 0)
            lex = Lexer(payload, 0)
            pairs: List[Tuple[int, int]] = []
            try:
                for _ in range(int(n)):
                    num = lex.parse_object()
                    off = lex.parse_object()
                    if isinstance(num, int) and isinstance(off, int):
                        pairs.append((num, off))
            except ParseError:
                pass
            for num, off in pairs:
                try:
                    result[num] = Lexer(payload, int(first) + off).parse_object()
                except ParseError:
                    continue
        self._objstm_cache[stm_num] = result
        return result

    def resolve(self, value: Any, depth: int = 0) -> Any:
        if depth > 32:
            return None
        while isinstance(value, PdfRef):
            value = self.get(value.num)
            depth += 1
            if depth > 32:
                return None
        return value

    def resolve_dict(self, value: Any) -> Dict[str, Any]:
        value = self.resolve(value)
        if isinstance(value, PdfStream):
            return value.dictionary
        return value if isinstance(value, dict) else {}

    def pages(self) -> List[Tuple[int, Dict[str, Any], Optional[int]]]:
        """Return [(page_number, page_dict, page_object_number)]."""
        root = self.resolve_dict(self.trailer().get("Root"))
        out: List[Tuple[int, Dict[str, Any], Optional[int]]] = []
        seen = set()

        def walk(node_ref: Any, inherited: Dict[str, Any]) -> None:
            node_num = node_ref.num if isinstance(node_ref, PdfRef) else None
            if node_num is not None:
                if node_num in seen:
                    return
                seen.add(node_num)
            node = self.resolve_dict(node_ref)
            if not node:
                return
            resources = node.get("Resources", inherited.get("Resources"))
            kids = self.resolve(node.get("Kids"))
            node_type = str(node.get("Type", ""))
            if node_type == "Pages" or isinstance(kids, list):
                for kid in kids or []:
                    walk(kid, {"Resources": resources})
                return
            out.append((len(out) + 1, node, node_num))

        walk(root.get("Pages"), {})
        return out

    # -- metadata ----------------------------------------------------------
    def info_dict(self, trailer: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        trailer = trailer if trailer is not None else self.trailer()
        return self.resolve_dict(trailer.get("Info"))

    def _info_dates(self, trailer: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        info = self.info_dict(trailer)
        out: Dict[str, str] = {}
        for key in ("CreationDate", "ModDate"):
            value = info.get(key)
            if isinstance(value, bytes):
                out[key] = value.decode("latin-1", "replace")
            elif isinstance(value, str):
                out[key] = str(value)
        return out

    def xmp(self) -> Dict[str, str]:
        root = self.resolve_dict(self.trailer().get("Root"))
        meta = self.resolve(root.get("Metadata"))
        if not isinstance(meta, PdfStream):
            return {}
        payload = decode_stream(meta, self.resolve)
        text = payload.decode("utf-8", "replace")
        out: Dict[str, str] = {}
        patterns = {
            "CreateDate": r"xmp:CreateDate>\s*([^<]+)",
            "ModifyDate": r"xmp:ModifyDate>\s*([^<]+)",
            "MetadataDate": r"xmp:MetadataDate>\s*([^<]+)",
            "CreatorTool": r"xmp:CreatorTool>\s*([^<]+)",
            "Producer": r"pdf:Producer>\s*([^<]+)",
            "Format": r"dc:format>\s*([^<]+)",
        }
        for key, pattern in patterns.items():
            m = re.search(pattern, text)
            if m:
                out[key] = m.group(1).strip()
        out["_history_entries"] = str(len(re.findall(r"<rdf:li[^>]*stEvt:action|stEvt:action>", text)))
        out["_raw_length"] = str(len(text))
        return out

    def xmp_created_by(self) -> List[str]:
        root = self.resolve_dict(self.trailer().get("Root"))
        meta = self.resolve(root.get("Metadata"))
        if not isinstance(meta, PdfStream):
            return []
        text = decode_stream(meta, self.resolve).decode("utf-8", "replace")
        return re.findall(r"stEvt:softwareAgent>\s*([^<]+)", text)


# ---------------------------------------------------------------------------
# Page content scanning (fonts actually used, XObjects drawn)
# ---------------------------------------------------------------------------

_SHOW_TEXT_OPS = {b"Tj", b"TJ", b"'", b'"'}


def parse_tounicode(stream: Any, resolve) -> Dict[bytes, str]:
    """Read a /ToUnicode CMap into {code bytes: character}."""
    mapping: Dict[bytes, str] = {}
    if not isinstance(stream, PdfStream):
        return mapping
    payload = decode_stream(stream, resolve).decode("latin-1", "replace")
    for block in re.finditer(r"beginbfchar(.*?)endbfchar", payload, re.S):
        for match in re.finditer(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block.group(1)):
            try:
                mapping[bytes.fromhex(match.group(1))] = _utf16be(match.group(2))
            except ValueError:
                continue
    for block in re.finditer(r"beginbfrange(.*?)endbfrange", payload, re.S):
        for match in re.finditer(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(?:<([0-9A-Fa-f]+)>|\[(.*?)\])",
            block.group(1),
            re.S,
        ):
            try:
                low = int(match.group(1), 16)
                high = int(match.group(2), 16)
            except ValueError:
                continue
            width = max(1, len(match.group(1)) // 2)
            if match.group(3):
                base = match.group(3)
                for offset in range(0, min(high - low + 1, 512)):
                    mapping[(low + offset).to_bytes(width, "big")] = _utf16be(base, offset)
            elif match.group(4):
                items = re.findall(r"<([0-9A-Fa-f]+)>", match.group(4))
                for offset, item in enumerate(items):
                    mapping[(low + offset).to_bytes(width, "big")] = _utf16be(item)
    return mapping


def _utf16be(hex_text: str, offset: int = 0) -> str:
    try:
        raw = bytes.fromhex(hex_text)
    except ValueError:
        return ""
    if not raw:
        return ""
    if offset:
        value = int.from_bytes(raw, "big") + offset
        raw = value.to_bytes(len(raw), "big")
    if len(raw) % 2:
        raw = b"\x00" + raw
    return raw.decode("utf-16-be", "replace")


def _decode_show_bytes(raw: bytes, cmap: Optional[Dict[bytes, str]]) -> str:
    if cmap:
        width = max((len(key) for key in cmap), default=1)
        chars = []
        for index in range(0, len(raw) - width + 1, width):
            chars.append(cmap.get(raw[index:index + width], ""))
        text = "".join(chars)
        if text.strip():
            return text
    return _readable(raw)


def scan_content_stream(data: bytes, cmaps: Optional[Dict[str, Dict[bytes, str]]] = None) -> Dict[str, Any]:
    """Count fonts and show-text operators, and decode the text that is shown."""
    result: Dict[str, Any] = {
        "font_runs": {},
        "text_ops": 0,
        "xobjects": {},
        "inline_images": 0,
        "text": [],
    }
    if not data:
        return result
    cmaps = cmaps or {}
    lex = Lexer(data, 0)
    operands: List[Any] = []
    current_font: Optional[str] = None
    guard = 0
    n = len(data)
    while lex.pos < n:
        guard += 1
        if guard > 400000:
            break
        lex.skip_ws()
        if lex.pos >= n:
            break
        start = lex.pos
        try:
            operands.append(lex.parse_object())
            continue
        except ParseError:
            lex.pos = start
        try:
            tok = lex.read_regular_token()
        except ParseError:
            lex.pos = start + 1
            continue
        if tok == b"Tf":
            name = operands[-2] if len(operands) >= 2 else (operands[-1] if operands else None)
            if isinstance(name, PdfName):
                current_font = str(name)
                result["font_runs"].setdefault(current_font, {"selects": 0, "runs": 0})["selects"] += 1
        elif tok in _SHOW_TEXT_OPS:
            result["text_ops"] += 1
            if current_font is not None:
                result["font_runs"].setdefault(current_font, {"selects": 0, "runs": 0})["runs"] += 1
            cmap = cmaps.get(current_font or "", None)
            shown: List[bytes] = []
            if tok == b"TJ" and operands and isinstance(operands[-1], list):
                shown = [item for item in operands[-1] if isinstance(item, bytes)]
            elif operands and isinstance(operands[-1], bytes):
                shown = [operands[-1]]
            for raw in shown:
                text = _decode_show_bytes(raw, cmap)
                if text:
                    result["text"].append(text)
        elif tok == b"Do" and operands:
            name = operands[-1]
            if isinstance(name, PdfName):
                result["xobjects"][str(name)] = result["xobjects"].get(str(name), 0) + 1
        elif tok == b"BI":
            result["inline_images"] += 1
            marker = data.find(b"ID", lex.pos)
            end = data.find(b"EI", marker + 2 if marker != -1 else lex.pos)
            lex.pos = end + 2 if end != -1 else n
        operands = []
    return result


def extract_show_text(content: bytes, cmaps: Optional[Dict[str, Dict[bytes, str]]] = None) -> List[str]:
    """The literal strings a content stream shows, decoded through /ToUnicode when present."""
    return scan_content_stream(content, cmaps)["text"]


def _page_contents_bytes(doc: PdfDocument, page: Dict[str, Any]) -> bytes:
    contents = page.get("Contents")
    refs: List[Any] = []
    resolved = doc.resolve(contents)
    if isinstance(contents, PdfRef):
        refs = [contents]
    elif isinstance(contents, list):
        refs = contents
    elif isinstance(resolved, PdfStream):
        refs = [contents]
    chunks: List[bytes] = []
    for ref in refs:
        stream = doc.resolve(ref)
        if isinstance(stream, PdfStream):
            chunks.append(decode_stream(stream, doc.resolve))
    return b"\n".join(chunks)


def _font_object_numbers(doc: PdfDocument, page: Dict[str, Any]) -> Dict[str, Optional[int]]:
    resources = doc.resolve_dict(page.get("Resources"))
    fonts = doc.resolve_dict(resources.get("Font"))
    out: Dict[str, Optional[int]] = {}
    for name, ref in fonts.items():
        out[str(name)] = ref.num if isinstance(ref, PdfRef) else None
    return out


def _page_font_cmaps(doc: PdfDocument, page: Dict[str, Any]) -> Dict[str, Dict[bytes, str]]:
    """{resource name: {code: character}} for the fonts a page uses."""
    resources = doc.resolve_dict(page.get("Resources"))
    fonts = doc.resolve_dict(resources.get("Font"))
    out: Dict[str, Dict[bytes, str]] = {}
    for name, ref in fonts.items():
        font = doc.resolve_dict(ref)
        cmap = parse_tounicode(doc.resolve(font.get("ToUnicode")), doc.resolve)
        if not cmap:
            descendants = doc.resolve(font.get("DescendantFonts"))
            if isinstance(descendants, list) and descendants:
                child = doc.resolve_dict(descendants[0])
                cmap = parse_tounicode(doc.resolve(child.get("ToUnicode")), doc.resolve)
        if cmap:
            out[str(name)] = cmap
    return out


def _font_facts(doc: PdfDocument, objnum: Optional[int]) -> Dict[str, Any]:
    font = doc.get(objnum) if objnum is not None else None
    if isinstance(font, PdfStream):
        font = font.dictionary
    font = font if isinstance(font, dict) else {}
    base = str(font.get("BaseFont", "")) if font else ""
    subtype = str(font.get("Subtype", "")) if font else ""
    descriptor = doc.resolve_dict(font.get("FontDescriptor"))
    if not descriptor:
        descendants = doc.resolve(font.get("DescendantFonts"))
        if isinstance(descendants, list) and descendants:
            child = doc.resolve_dict(descendants[0])
            descriptor = doc.resolve_dict(child.get("FontDescriptor"))
            base = base or str(child.get("BaseFont", ""))
    embedded = any(key in descriptor for key in ("FontFile", "FontFile2", "FontFile3"))
    return {
        "base_font": base,
        "subtype": subtype,
        "embedded": embedded,
        "subset": bool(re.match(r"^[A-Z]{6}\+", base)),
    }


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------

SEVERITY_ORDER = {"high": 3, "medium": 2, "low": 1, "info": 0}


@dataclass
class Finding:
    check: str
    severity: str
    title: str
    detail: str
    page: Optional[int] = None
    obj: Optional[int] = None
    revision: Optional[int] = None
    date: Optional[str] = None
    evidence: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "check": self.check,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
        }
        if self.page is not None:
            out["page"] = self.page
        if self.obj is not None:
            out["object"] = self.obj
        if self.revision is not None:
            out["revision"] = self.revision
        if self.date:
            out["date"] = self.date
        if self.evidence:
            out["evidence"] = self.evidence
        return out


_ISO_DATE_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?"
)
_PDF_DATE_RE = re.compile(
    r"(?:D:)?(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?(?:([Zz+\-])(\d{2})?'?(\d{2})?'?)?"
)


def parse_pdf_date(value: Optional[str]) -> Optional[datetime]:
    """Parse a PDF date string, or an XMP ISO-8601 date, into an aware datetime."""
    if not value:
        return None
    iso_match = _ISO_DATE_RE.match(value.strip())
    if iso_match:
        try:
            parsed = datetime.fromisoformat(iso_match.group(0).replace("Z", "+00:00"))
        except ValueError:
            parsed = None
        if parsed is not None:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
    m = _PDF_DATE_RE.search(value)
    if not m:
        return None
    year = int(m.group(1))
    month = int(m.group(2) or 1)
    day = int(m.group(3) or 1)
    hour = int(m.group(4) or 0)
    minute = int(m.group(5) or 0)
    second = int(m.group(6) or 0)
    try:
        dt = datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None
    sign = m.group(7)
    if sign in ("+", "-"):
        offset_hours = int(m.group(8) or 0)
        offset_minutes = int(m.group(9) or 0)
        delta = offset_hours * 60 + offset_minutes
        if sign == "-":
            delta = -delta
        dt = dt.replace(tzinfo=timezone.utc) if delta == 0 else dt
        # normalise to UTC for comparison
        from datetime import timedelta

        dt = dt - timedelta(minutes=delta)
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC") if dt else None


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_incremental_updates(doc: PdfDocument) -> List[Finding]:
    findings: List[Finding] = []
    if len(doc.revisions) < 2:
        return findings
    per_rev = []
    seen: set = set()
    for rev in doc.revisions:
        new = sorted(n for n in rev.object_numbers if n not in seen)
        rewritten = sorted(n for n in rev.object_numbers if n in seen)
        seen.update(rev.object_numbers)
        per_rev.append(
            {
                "revision": rev.index,
                "xref_offset": rev.xref_offset,
                "xref_kind": rev.kind,
                "byte_range": [rev.byte_start, rev.eof_offset + 5],
                "objects_defined": len(rev.object_numbers),
                "objects_new": new,
                "objects_rewritten": rewritten,
                "mod_date": doc.revision_date(rev.index),
            }
        )
    total = len(doc.revisions)
    for entry in per_rev[1:]:
        findings.append(
            Finding(
                check="incremental_update",
                severity="info",
                title=f"revision {entry['revision']} of {total} was appended to the file",
                detail=(
                    f"The file contains {total} incremental updates. Revision {entry['revision']} "
                    f"sits at bytes {entry['byte_range'][0]}-{entry['byte_range'][1]} and adds "
                    f"{len(entry['objects_new'])} object(s) ({_short_list(entry['objects_new'])}) "
                    f"and rewrites {len(entry['objects_rewritten'])} "
                    f"({_short_list(entry['objects_rewritten'])}). "
                    f"Its declared modification date is {entry['mod_date'] or 'not recorded'}."
                ),
                revision=entry["revision"],
                date=entry["mod_date"],
                evidence=entry,
            )
        )
    return findings


def _short_list(values: Iterable[int], limit: int = 12) -> str:
    values = list(values)
    if not values:
        return "none"
    head = ", ".join(str(v) for v in values[:limit])
    if len(values) > limit:
        head += f", ... ({len(values)} total)"
    return head


def check_metadata_dates(doc: PdfDocument, now: Optional[datetime] = None) -> List[Finding]:
    findings: List[Finding] = []
    now = now or datetime.now(timezone.utc)
    info = doc.info_dict()
    created_raw = info.get("CreationDate")
    modified_raw = info.get("ModDate")
    created = parse_pdf_date(created_raw.decode("latin-1") if isinstance(created_raw, bytes) else created_raw)
    modified = parse_pdf_date(modified_raw.decode("latin-1") if isinstance(modified_raw, bytes) else modified_raw)
    xmp = doc.xmp()
    xmp_created = parse_pdf_date(xmp.get("CreateDate"))
    xmp_modified = parse_pdf_date(xmp.get("ModifyDate") or xmp.get("MetadataDate"))

    if created and modified and modified < created:
        findings.append(
            Finding(
                check="metadata_date_order",
                severity="high",
                title="ModDate is earlier than CreationDate",
                detail=(
                    f"The document information dictionary says it was created {_iso(created)} "
                    f"and last modified {_iso(modified)}. A file cannot be modified before it "
                    f"was created, so one of the two dates was written by hand or by a tool that "
                    f"did not carry the original forward."
                ),
                date=_iso(modified),
                evidence={"CreationDate": _date_text(created_raw), "ModDate": _date_text(modified_raw)},
            )
        )
    if created and xmp_created and abs((created - xmp_created).total_seconds()) > 120:
        findings.append(
            Finding(
                check="metadata_info_vs_xmp",
                severity="medium",
                title="Creation date differs between the info dictionary and the XMP packet",
                detail=(
                    f"Info /CreationDate is {_iso(created)} but XMP xmp:CreateDate is "
                    f"{_iso(xmp_created)}. Both fields describe the same event; editors write them "
                    f"together. A mismatch means one side was edited or one side is a leftover from "
                    f"the document this one was built from."
                ),
                date=_iso(xmp_created),
                evidence={
                    "info_CreationDate": _date_text(created_raw),
                    "xmp_CreateDate": xmp.get("CreateDate"),
                },
            )
        )
    if modified and xmp_modified and abs((modified - xmp_modified).total_seconds()) > 120:
        findings.append(
            Finding(
                check="metadata_info_vs_xmp",
                severity="medium",
                title="Modification date differs between the info dictionary and the XMP packet",
                detail=(
                    f"Info /ModDate is {_iso(modified)} but XMP says {_iso(xmp_modified)}. "
                    f"One of the two was updated without the other, which is what happens when "
                    f"a file is edited outside the application that wrote it."
                ),
                date=_iso(xmp_modified),
                evidence={
                    "info_ModDate": _date_text(modified_raw),
                    "xmp_ModifyDate": xmp.get("ModifyDate") or xmp.get("MetadataDate"),
                },
            )
        )
    if modified and modified > now.replace(microsecond=0) + _one_day():
        findings.append(
            Finding(
                check="metadata_date_future",
                severity="medium",
                title="ModDate is in the future",
                detail=(
                    f"Info /ModDate is {_iso(modified)}, later than the current time "
                    f"({_iso(now)}). System clocks can be wrong, but a future date is also what a "
                    f"forged document carries when someone backdates or forwards the field by hand."
                ),
                date=_iso(modified),
                evidence={"info_ModDate": _date_text(modified_raw), "checked_at": _iso(now)},
            )
        )

    producer = _text(info.get("Producer"))
    creator = _text(info.get("Creator"))
    xmp_producer = xmp.get("Producer")
    if producer and xmp_producer and producer.strip() != xmp_producer.strip():
        findings.append(
            Finding(
                check="metadata_producer_mismatch",
                severity="low",
                title="Producer differs between the info dictionary and the XMP packet",
                detail=(
                    f"Info /Producer says {producer!r} and XMP pdf:Producer says {xmp_producer!r}. "
                    f"Different writers name themselves differently; two different names in one "
                    f"file means it was re-saved by more than one tool."
                ),
                evidence={"info_Producer": producer, "xmp_Producer": xmp_producer},
            )
        )
    if creator and xmp.get("CreatorTool") and creator.strip() != xmp["CreatorTool"].strip():
        findings.append(
            Finding(
                check="metadata_creator_mismatch",
                severity="low",
                title="Creator tool differs between the info dictionary and the XMP packet",
                detail=(
                    f"Info /Creator says {creator!r} and XMP xmp:CreatorTool says "
                    f"{xmp['CreatorTool']!r}."
                ),
                evidence={"info_Creator": creator, "xmp_CreatorTool": xmp["CreatorTool"]},
            )
        )
    return findings


def _one_day():
    from datetime import timedelta

    return timedelta(days=1)


def pdf_text(value: Any) -> Optional[str]:
    """Decode a PDF text string (UTF-16 with a byte order mark, else PDFDocEncoding).

    Control characters are dropped so a report never carries raw bytes.
    """
    if isinstance(value, bytes):
        if value.startswith(b"\xfe\xff"):
            text = value[2:].decode("utf-16-be", "replace")
        elif value.startswith(b"\xff\xfe"):
            text = value[2:].decode("utf-16-le", "replace")
        else:
            text = value.decode("latin-1", "replace")
    elif isinstance(value, str):
        text = value
    else:
        return None
    cleaned = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")
    cleaned = cleaned.strip()
    return cleaned or None


def _date_text(value: Any) -> Optional[str]:
    return pdf_text(value)


def _text(value: Any) -> Optional[str]:
    return pdf_text(value)


def _readable(raw: bytes) -> str:
    text = raw.decode("latin-1", "replace")
    printable = sum(1 for ch in text if 32 <= ord(ch) < 127)
    if not text or printable < max(1, int(0.8 * len(text))):
        return ""
    return text


def _normalise_text(values: Iterable[str]) -> str:
    return " ".join(" ".join(values).split())


def _iter_stream_versions(doc: PdfDocument):
    """Every version of every stream object the file still contains."""
    seen: set = set()
    for rev in doc.revisions:
        for entry in rev.entries:
            if entry.free or entry.offset is None:
                continue
            key = (entry.objnum, entry.offset)
            if key in seen:
                continue
            seen.add(key)
            try:
                num, _gen, obj, _end = parse_indirect_object(doc.data, entry.offset)
            except (ParseError, ValueError, IndexError):
                continue
            if isinstance(obj, PdfStream) and num == entry.objnum:
                yield entry.objnum, rev.index, obj


def check_stale_text(doc: PdfDocument, page_summary: List[Dict[str, Any]]) -> List[Finding]:
    """Text that is in the file but no longer on any page."""
    findings: List[Finding] = []
    current: set = set()
    for entry in page_summary:
        for text in entry.get("text_strings", []):
            current.add(_normalise_text([text]))
    if not current:
        return findings
    # old streams name their fonts by the same resource names, so a merged map
    # lets text from a superseded revision be decoded too
    merged_cmaps: Dict[str, Dict[bytes, str]] = {}
    for _page_no, page, _obj in doc.pages():
        for name, cmap in _page_font_cmaps(doc, page).items():
            merged_cmaps.setdefault(name, cmap)
    stale: Dict[str, List[Tuple[int, int]]] = {}
    for objnum, rev_index, stream in _iter_stream_versions(doc):
        if len(stream.raw) > 4 * 1024 * 1024:
            continue
        payload = decode_stream(stream, doc.resolve)
        if b"BT" not in payload and b"Tj" not in payload and b"TJ" not in payload:
            continue
        for text in extract_show_text(payload, merged_cmaps):
            normalised = _normalise_text([text])
            if not normalised or normalised in current:
                continue
            if len(normalised) < 2:
                continue
            stale.setdefault(normalised, []).append((objnum, rev_index))
    for text, places in sorted(stale.items(), key=lambda item: item[1][0][1]):
        objnum, rev_index = places[0]
        findings.append(
            Finding(
                check="stale_text_in_file",
                severity="high",
                title=f"text no longer on any page is still stored in the file: {text!r}",
                detail=(
                    f"The string {text!r} is drawn by a content stream that is still inside the "
                    f"file (object {objnum}, written in revision {rev_index}), but no page's "
                    f"current content stream draws it any more. Nothing displays it, so every "
                    f"viewer shows the edited document; the original text is nevertheless still "
                    f"there to be extracted. This is the strongest structural sign of an in-place "
                    f"edit: a full re-save from a clean source does not leave the old text behind. "
                    f"A form fill that writes into the content stream can also leave the pre-fill "
                    f"text there, so read the two strings before concluding anything."
                ),
                obj=objnum,
                revision=rev_index,
                evidence={
                    "text": text,
                    "found_in": [{"object": o, "revision": r} for o, r in places],
                },
            )
        )
    return findings


def _stream_regions(data: bytes) -> List[Tuple[int, int]]:
    regions: List[Tuple[int, int]] = []
    for m in re.finditer(rb"(?<!end)stream[\r\n]", data):
        end = data.find(b"endstream", m.end())
        regions.append((m.start(), len(data) if end == -1 else end))
    return regions


_OBJ_HEADER_RE = re.compile(rb"(?<![0-9])(\d{1,10})[\x00\t\n\x0c\r ]+(\d{1,5})[\x00\t\n\x0c\r ]+obj\b")


def _object_headers(data: bytes) -> List[Tuple[int, int, int]]:
    """Every top-level "N G obj" header: [(offset, objnum, gen)]."""
    regions = _stream_regions(data)
    headers: List[Tuple[int, int, int]] = []
    for m in _OBJ_HEADER_RE.finditer(data):
        offset = m.start()
        if any(start <= offset <= end for start, end in regions):
            continue
        headers.append((offset, int(m.group(1)), int(m.group(2))))
    return headers


def _is_linearized(data: bytes) -> bool:
    head = data[:2048]
    return b"/Linearized" in head


def check_duplicate_objects(doc: PdfDocument, headers: List[Tuple[int, int, int]]) -> List[Finding]:
    findings: List[Finding] = []
    for rev in doc.revisions:
        counts: Dict[int, int] = {}
        for entry in rev.entries:
            if entry.free:
                continue
            counts[entry.objnum] = counts.get(entry.objnum, 0) + 1
        for objnum, count in sorted(counts.items()):
            if count > 1:
                findings.append(
                    Finding(
                        check="duplicate_object_number",
                        severity="high",
                        title=f"object {objnum} is listed {count} times in revision {rev.index}",
                        detail=(
                            f"The cross-reference section of revision {rev.index} (at byte "
                            f"{rev.xref_offset}) contains {count} entries for object {objnum}. "
                            f"A writer emits one entry per object; duplicates are what a hand "
                            f"append or a broken merge leaves behind, and different readers will "
                            f"pick different copies."
                        ),
                        obj=objnum,
                        revision=rev.index,
                        evidence={"entries": count, "xref_offset": rev.xref_offset},
                    )
                )

    by_objnum: Dict[int, List[int]] = {}
    for offset, objnum, _gen in headers:
        by_objnum.setdefault(objnum, []).append(offset)
    for objnum, offsets in sorted(by_objnum.items()):
        if len(offsets) < 2:
            continue
        revisions = []
        for offset in offsets:
            rev_index = None
            for rev in doc.revisions:
                if rev.byte_start <= offset <= rev.eof_offset + 5:
                    rev_index = rev.index
            revisions.append(rev_index)
        if len(set(revisions)) == 1 and revisions[0] is not None:
            findings.append(
                Finding(
                    check="duplicate_object_body",
                    severity="high",
                    title=f"object {objnum} is written twice inside revision {revisions[0]}",
                    detail=(
                        f"The bytes of revision {revisions[0]} contain {len(offsets)} separate "
                        f"definitions of object {objnum}, at byte offsets "
                        f"{_short_list(offsets, 6)}. Only one can be reachable through the "
                        f"cross-reference table, so the other was written by hand or by a broken "
                        f"tool."
                    ),
                    obj=objnum,
                    revision=revisions[0],
                    evidence={"offsets": offsets},
                )
            )
    return findings


def check_xref_integrity(doc: PdfDocument, headers: List[Tuple[int, int, int]]) -> List[Finding]:
    findings: List[Finding] = []
    data = doc.data
    claimed_offsets: set = set()
    for rev in doc.revisions:
        for entry in rev.entries:
            if entry.free or entry.offset is None:
                continue
            claimed_offsets.add(entry.offset)
            head = data[entry.offset:entry.offset + 64]
            m = re.match(rb"[\x00\t\n\x0c\r ]*(\d+)[\x00\t\n\x0c\r ]+(\d+)[\x00\t\n\x0c\r ]+obj", head)
            if not m:
                findings.append(
                    Finding(
                        check="broken_xref_offset",
                        severity="high",
                        title=f"cross-reference entry for object {entry.objnum} points at nothing",
                        detail=(
                            f"Revision {rev.index} says object {entry.objnum} starts at byte "
                            f"{entry.offset}, but no object header begins there. The file has been "
                            f"edited at byte level, or truncated and patched."
                        ),
                        obj=entry.objnum,
                        revision=rev.index,
                        evidence={"claimed_offset": entry.offset, "bytes_there": head[:32].decode("latin-1", "replace")},
                    )
                )
            elif int(m.group(1)) != entry.objnum:
                findings.append(
                    Finding(
                        check="broken_xref_offset",
                        severity="high",
                        title=f"cross-reference entry for object {entry.objnum} points at object {int(m.group(1))}",
                        detail=(
                            f"Revision {rev.index} says object {entry.objnum} starts at byte "
                            f"{entry.offset}, but object {int(m.group(1))} is defined there. One of "
                            f"the two numbers was changed by hand."
                        ),
                        obj=entry.objnum,
                        revision=rev.index,
                        evidence={"claimed_offset": entry.offset, "found_object": int(m.group(1))},
                    )
                )

    for offset, objnum, gen in headers:
        if offset in claimed_offsets:
            continue
        # an object body that no cross-reference entry reaches
        findings.append(
            Finding(
                check="orphan_object",
                severity="medium",
                title=f"object {objnum} at byte {offset} is not referenced by any cross-reference table",
                detail=(
                    f"A complete object definition for object {objnum} {gen} sits at byte "
                    f"{offset}, but no cross-reference section points at it. Readers ignore it, "
                    f"so it is invisible in every viewer while still travelling with the file. "
                    f"This is the classic shape of content that was appended or replaced by hand."
                ),
                obj=objnum,
                evidence={"offset": offset, "generation": gen},
            )
        )

    trailer = doc.trailer()
    size = trailer.get("Size")
    if isinstance(size, int):
        max_obj = max((h[1] for h in headers), default=0)
        if size <= max_obj:
            findings.append(
                Finding(
                    check="trailer_size_mismatch",
                    severity="low",
                    title="trailer /Size is smaller than the largest object number",
                    detail=(
                        f"trailer /Size is {size}, but the file contains object {max_obj}. "
                        f"/Size must be larger than the highest object number, so the trailer was "
                        f"written before the last object was added."
                    ),
                    evidence={"Size": size, "largest_object": max_obj},
                )
            )
    if doc.resolve(trailer.get("Root")) is None:
        findings.append(
            Finding(
                check="broken_trailer",
                severity="high",
                title="the trailer does not lead to a document catalogue",
                detail=(
                    "trailer /Root does not resolve to an object, so the file's own table of "
                    "contents is broken. Viewers repair this silently; the repair hides whatever "
                    "was changed."
                ),
                evidence={"Root": str(trailer.get("Root"))},
            )
        )
    return findings


def check_page_count(doc: PdfDocument) -> List[Finding]:
    findings: List[Finding] = []
    root = doc.resolve_dict(doc.trailer().get("Root"))
    pages_node = doc.resolve_dict(root.get("Pages"))
    declared = pages_node.get("Count")
    actual = len(doc.pages())
    if isinstance(declared, int) and declared != actual:
        findings.append(
            Finding(
                check="page_count_mismatch",
                severity="high",
                title="declared page count does not match the page tree",
                detail=(
                    f"The page tree declares /Count {declared} but {actual} page(s) are reachable. "
                    f"A page was added or removed without updating the tree, which no normal "
                    f"writer does."
                ),
                evidence={"declared": declared, "reachable": actual},
            )
        )
    return findings


# Annotation subtypes that carry no visible mark of their own.
_INVISIBLE_ANNOTS = {"Link", "Popup", "Widget", "Screen", "Movie", "Sound", "3D", "RichMedia"}


def check_content_after_text_revision(doc: PdfDocument) -> Tuple[List[Finding], List[Dict[str, Any]]]:
    findings: List[Finding] = []
    page_summary: List[Dict[str, Any]] = []
    for page_no, page, page_obj in doc.pages():
        contents = page.get("Contents")
        content_refs = contents if isinstance(contents, list) else [contents]
        content_objs = [r.num for r in content_refs if isinstance(r, PdfRef)]
        # The "text revision" is the revision in which the text this page shows
        # now was first written. A re-save that rewrites the content stream
        # without changing a character does not move it; an edit does.
        versions = {objnum: doc.versions_of(objnum) for objnum in content_objs}
        latest = doc.revisions[-1].index if doc.revisions else 1
        resources = doc.resolve_dict(page.get("Resources"))
        cmaps = _page_font_cmaps(doc, page)

        def text_at(revision: int) -> str:
            parts: List[str] = []
            for objnum in content_objs:
                best = None
                for rev_index, obj in versions.get(objnum, []):
                    if rev_index <= revision:
                        best = obj
                if isinstance(best, PdfStream):
                    parts.extend(extract_show_text(decode_stream(best, doc.resolve), cmaps))
            return _normalise_text(parts)

        current_text = text_at(latest)
        text_rev = latest
        for revision in range(1, latest + 1):
            if text_at(revision) == current_text:
                text_rev = revision
                break
        if not content_objs:
            text_rev = doc.revision_of(page_obj) or 1
        scan = scan_content_stream(_page_contents_bytes(doc, page), cmaps)
        candidates: List[Tuple[Optional[int], str, str]] = []

        xobjects = doc.resolve_dict(resources.get("XObject"))
        for name, ref in xobjects.items():
            if scan["xobjects"].get(name, 0) == 0:
                continue
            obj = doc.resolve(ref)
            subtype = str(obj.dictionary.get("Subtype", "")) if isinstance(obj, PdfStream) else ""
            kind = "image" if subtype == "Image" else "form xobject"
            candidates.append((ref.num if isinstance(ref, PdfRef) else None, kind, f"/XObject {name}"))
        annots = doc.resolve(page.get("Annots"))
        for ref in annots or []:
            d = doc.resolve_dict(ref)
            subtype = str(d.get("Subtype", "?"))
            if subtype in _INVISIBLE_ANNOTS:
                # a link or a form field adds no mark of its own, so it is not
                # content arriving on top of the text
                continue
            candidates.append((ref.num if isinstance(ref, PdfRef) else None, f"annotation ({subtype})", "Annots"))
        fonts = _font_object_numbers(doc, page)
        for name, objnum in fonts.items():
            # a font that is merely present in the resource dictionary (because a
            # shared resource object was rewritten) is not content added to this page
            if scan["font_runs"].get(name, {}).get("runs", 0) == 0:
                continue
            candidates.append((objnum, "font", f"/Font {name}"))

        for objnum, kind, label in candidates:
            rev = doc.revision_of(objnum)
            if rev is not None and rev > text_rev:
                date = doc.revision_date(rev)
                findings.append(
                    Finding(
                        check="content_after_text_revision",
                        severity="medium",
                        title=f"page {page_no}: {kind} object {objnum} was added after the page text was last written",
                        detail=(
                            f"On page {page_no} the text content stream (object(s) "
                            f"{_short_list(content_objs, 6)}) was last written in revision {text_rev}, "
                            f"but the {kind} at object {objnum} ({label}) was added in revision {rev}"
                            f"{f' dated {date}' if date else ''}. Visible material that arrives "
                            f"after the text it sits on is how a stamp, a redaction patch or an "
                            f"overlay is added to an already-issued page."
                        ),
                        page=page_no,
                        obj=objnum,
                        revision=rev,
                        date=date,
                        evidence={
                            "content_objects": content_objs,
                            "text_revision": text_rev,
                            "object_revision": rev,
                            "kind": kind,
                        },
                    )
                )

        page_summary.append(
            {
                "text_strings": scan["text"],
                "page": page_no,
                "page_object": page_obj,
                "content_objects": content_objs,
                "text_revision": text_rev,
                "text_operators": scan["text_ops"],
                "fonts_used": scan["font_runs"],
                "xobjects_drawn": scan["xobjects"],
                "inline_images": scan["inline_images"],
            }
        )
    return findings, page_summary


def check_fonts(doc: PdfDocument, page_summary: List[Dict[str, Any]]) -> List[Finding]:
    findings: List[Finding] = []
    usage: Dict[int, Dict[str, Any]] = {}
    for entry in page_summary:
        page = doc.pages()[entry["page"] - 1][1]
        fonts = _font_object_numbers(doc, page)
        for name, counts in entry["fonts_used"].items():
            objnum = fonts.get(name)
            if objnum is None:
                continue
            record = usage.setdefault(
                objnum,
                {"objnum": objnum, "runs": 0, "selects": 0, "pages": [], "resources": []},
            )
            record["runs"] += counts["runs"]
            record["selects"] += counts["selects"]
            record["pages"].append(entry["page"])
            record["resources"].append(name)

    total_runs = sum(r["runs"] for r in usage.values())
    for objnum, record in sorted(usage.items()):
        facts = _font_facts(doc, objnum)
        rev = doc.revision_of(objnum)
        date = doc.revision_date(rev) if rev else None
        if rev is not None and rev > 1:
            findings.append(
                Finding(
                    check="font_in_later_revision",
                    severity="medium",
                    title=f"font object {objnum} ({facts['base_font'] or 'unnamed'}) appears only in revision {rev}",
                    detail=(
                        f"The font used on page {_short_list(record['pages'], 6)} is defined in "
                        f"object {objnum}, which does not exist in revision 1 and is first written "
                        f"in revision {rev}{f' (dated {date})' if date else ''}. Text that needed a "
                        f"font the original document did not contain means text was added or "
                        f"re-typeset, not merely re-saved."
                    ),
                    page=record["pages"][0] if record["pages"] else None,
                    obj=objnum,
                    revision=rev,
                    date=date,
                    evidence={
                        "base_font": facts["base_font"],
                        "subtype": facts["subtype"],
                        "embedded": facts["embedded"],
                        "text_runs": record["runs"],
                        "pages": sorted(set(record["pages"])),
                    },
                )
            )
        if record["runs"] == 1 and total_runs > 2 and len(usage) > 1:
            findings.append(
                Finding(
                    check="font_used_once",
                    severity="low",
                    title=f"font object {objnum} ({facts['base_font'] or 'unnamed'}) is used for a single text run",
                    detail=(
                        f"Across {len(page_summary)} page(s) and {total_runs} text runs, this font "
                        f"is selected for exactly one run on page {record['pages'][0]}. Ordinary "
                        f"documents set body text in a handful of fonts and use each many times; a "
                        f"font that appears once is what one re-typed line carries with it. Not "
                        f"proof on its own: a heading in a display face looks the same."
                    ),
                    page=record["pages"][0] if record["pages"] else None,
                    obj=objnum,
                    revision=rev,
                    evidence={
                        "base_font": facts["base_font"],
                        "subset": facts["subset"],
                        "text_runs": record["runs"],
                        "document_text_runs": total_runs,
                    },
                )
            )
        if not facts["embedded"] and facts["base_font"]:
            findings.append(
                Finding(
                    check="font_not_embedded",
                    severity="info",
                    title=f"font object {objnum} ({facts['base_font']}) is not embedded",
                    detail=(
                        "The font is referenced but its program is not inside the file, so the "
                        "document renders differently on different machines. Common in old or "
                        "cheap generators; on its own it says nothing about tampering."
                    ),
                    obj=objnum,
                    revision=rev,
                    evidence={"base_font": facts["base_font"]},
                )
            )
    return findings


def check_after_signature(doc: PdfDocument) -> List[Finding]:
    findings: List[Finding] = []
    data = doc.data
    for objnum, slot in sorted(doc.slots.items()):
        value = doc.get(objnum)
        if isinstance(value, PdfStream):
            value = value.dictionary
        d = value if isinstance(value, dict) else {}
        br = d.get("ByteRange")
        if not (isinstance(br, list) and len(br) == 4 and all(isinstance(x, int) for x in br)):
            continue
        signed_end = br[2] + br[3]
        after = []
        for other_num, other_slot in doc.slots.items():
            if other_num == objnum or other_slot.offset is None:
                continue
            if other_slot.offset >= signed_end:
                after.append((other_num, other_slot.offset))
        after.sort(key=lambda item: item[1])
        detail = (
            f"Object {objnum} carries a signature whose /ByteRange covers bytes 0-{br[1]} and "
            f"{br[2]}-{signed_end}. "
        )
        if after:
            detail += (
                f"{len(after)} object(s) were written after the signed range: "
                f"{_short_list([n for n, _ in after], 12)}. Anything added after signing is "
                f"outside the signature and is exactly what the signature cannot vouch for."
            )
            findings.append(
                Finding(
                    check="objects_after_signature",
                    severity="high",
                    title=f"{len(after)} object(s) were added after the signature in object {objnum}",
                    detail=detail,
                    obj=objnum,
                    evidence={
                        "byte_range": br,
                        "signed_end": signed_end,
                        "objects_after": [n for n, _ in after],
                        "file_bytes_after": len(data) - signed_end,
                    },
                )
            )
        else:
            findings.append(
                Finding(
                    check="signature_range",
                    severity="info",
                    title=f"signature in object {objnum} covers the whole file",
                    detail=detail + "No object begins after the signed range.",
                    obj=objnum,
                    evidence={"byte_range": br, "signed_end": signed_end},
                )
            )
    return findings


def check_revision_dates(doc: PdfDocument, headers: List[Tuple[int, int, int]]) -> List[Finding]:
    """A revision that changed content without moving ModDate, or moved it backwards."""
    findings: List[Finding] = []
    previous_date: Optional[datetime] = None
    previous_rev = None
    for rev in doc.revisions:
        raw = doc.revision_date(rev.index)
        current = parse_pdf_date(raw)
        if current is None:
            previous_date = None
            previous_rev = rev.index
            continue
        if previous_date is not None and current < previous_date:
            findings.append(
                Finding(
                    check="mod_date_goes_backwards",
                    severity="medium",
                    title=f"revision {rev.index} declares an older modification date than revision {previous_rev}",
                    detail=(
                        f"Revision {previous_rev} recorded ModDate {_iso(previous_date)}; the later "
                        f"revision {rev.index} records {_iso(current)}. A save always moves the date "
                        f"forward, so the later revision's date was set by hand or copied from an "
                        f"older copy of the file."
                    ),
                    revision=rev.index,
                    date=_iso(current),
                    evidence={"previous_revision": previous_rev, "previous_date": _iso(previous_date)},
                )
            )
        elif previous_date is not None and abs((current - previous_date).total_seconds()) < 1:
            changed = _revision_content_objects(doc, rev, headers)
            if changed:
                findings.append(
                    Finding(
                        check="content_changed_without_date_update",
                        severity="medium",
                        title=f"revision {rev.index} changed page content but left ModDate at {_iso(current)}",
                        detail=(
                            f"Revision {rev.index} rewrites the page's content stream(s), image(s) or "
                            f"font(s) {_short_list(changed, 8)}, yet its /Info /ModDate is identical to "
                            f"revision {previous_rev}. A real save updates the date; an identical "
                            f"date across a content change means the date was restored afterwards."
                        ),
                        revision=rev.index,
                        date=_iso(current),
                        evidence={"content_objects": changed, "previous_revision": previous_rev},
                    )
                )
        previous_date = current
        previous_rev = rev.index
    return findings


def _revision_content_objects(doc: PdfDocument, rev: Revision, headers: List[Tuple[int, int, int]]) -> List[int]:
    """Objects a revision rewrites that hold page content (contents, images, fonts)."""
    content_roots: set = set()
    for _page_no, page, _obj in doc.pages():
        contents = page.get("Contents")
        refs = contents if isinstance(contents, list) else [contents]
        for ref in refs:
            if isinstance(ref, PdfRef):
                content_roots.add(ref.num)
        resources = doc.resolve_dict(page.get("Resources"))
        for key in ("XObject", "Font"):
            for _name, ref in doc.resolve_dict(resources.get(key)).items():
                if isinstance(ref, PdfRef):
                    content_roots.add(ref.num)
    changed = [n for n in rev.object_numbers if n in content_roots]
    return sorted(changed)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def analyze_pdf(path: str, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Run every structural check over one file and return a report dict."""
    with open(path, "rb") as handle:
        data = handle.read()
    result: Dict[str, Any] = {
        "file": os.path.abspath(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "pdf_header": data[:8].decode("latin-1", "replace").strip(),
        "linearized": _is_linearized(data),
        "revisions": [],
        "metadata": {},
        "pages": [],
        "findings": [],
        "warnings": [],
    }
    try:
        doc = PdfDocument(data)
    except ParseError as exc:
        result["warnings"].append(str(exc))
        result["findings"].append(
            Finding(
                check="unparseable",
                severity="high",
                title="the file could not be read as a PDF",
                detail=f"The structural parser failed: {exc}",
            ).as_dict()
        )
        result["verdict"] = {"suspicious": True, "highest_severity": "high", "finding_count": 1}
        return result

    headers = _object_headers(data)
    findings: List[Finding] = []
    trailer = doc.trailer()
    encrypted = trailer.get("Encrypt") is not None
    result["encrypted"] = encrypted
    result["warnings"].extend(doc.warnings)

    revision_entries = []
    for rev in doc.revisions:
        revision_entries.append(
            {
                "revision": rev.index,
                "xref_offset": rev.xref_offset,
                "xref_kind": rev.kind,
                "byte_range": [rev.byte_start, rev.eof_offset + len(b"%%EOF")],
                "objects_defined": len(rev.object_numbers),
                "mod_date": doc.revision_date(rev.index),
            }
        )
    if encrypted:
        for entry in revision_entries:
            entry["mod_date"] = None
    result["revisions"] = revision_entries
    result["eof_markers"] = data.count(b"%%EOF")

    findings.extend(check_incremental_updates(doc))
    findings.extend(check_metadata_dates(doc, now=now))
    findings.extend(check_duplicate_objects(doc, headers))
    findings.extend(check_xref_integrity(doc, headers))
    findings.extend(check_page_count(doc))
    content_findings, page_summary = check_content_after_text_revision(doc)
    findings.extend(content_findings)
    findings.extend(check_fonts(doc, page_summary))
    findings.extend(check_stale_text(doc, page_summary))
    findings.extend(check_after_signature(doc))
    findings.extend(check_revision_dates(doc, headers))

    if encrypted:
        findings.append(
            Finding(
                check="encrypted_file",
                severity="low",
                title="the file is encrypted, so its strings, text and fonts cannot be read",
                detail=(
                    "trailer /Encrypt is set. The revision count, the cross-reference table and the "
                    "object numbering above are still real, but every string, content stream and "
                    "font program in the file is encrypted, so the metadata and text checks had "
                    "nothing to read. Treat a clean result on this file as inconclusive."
                ),
                evidence={"Encrypt": str(trailer.get("Encrypt"))},
            )
        )

    if doc.revisions and not encrypted:
        info = doc.info_dict()
        result["metadata"] = {
            "info": {
                key: _text(value)
                for key, value in info.items()
                if isinstance(value, (bytes, str)) and _text(value)
            },
            "xmp": doc.xmp(),
            "xmp_created_by": doc.xmp_created_by()[:5],
        }
    result["pages"] = page_summary

    findings.sort(key=lambda f: (-SEVERITY_ORDER.get(f.severity, 0), f.check, f.page or 0, f.obj or 0))
    result["findings"] = [f.as_dict() for f in findings]
    highest = "none"
    for finding in findings:
        if SEVERITY_ORDER.get(finding.severity, 0) > SEVERITY_ORDER.get(highest, -1):
            highest = finding.severity
    result["verdict"] = {
        "suspicious": highest in ("high", "medium"),
        "highest_severity": highest,
        "finding_count": len(findings),
        "by_severity": {
            level: sum(1 for f in findings if f.severity == level)
            for level in ("high", "medium", "low", "info")
        },
        "by_check": {},
    }
    for finding in findings:
        result["verdict"]["by_check"][finding.check] = result["verdict"]["by_check"].get(finding.check, 0) + 1
    return result


def format_report(result: Dict[str, Any]) -> str:
    """Human-readable text rendering of analyze_pdf output."""
    lines: List[str] = []
    lines.append(f"file      {result['file']}")
    lines.append(f"sha256    {result['sha256']}")
    lines.append(
        f"bytes     {result['bytes']}   header {result.get('pdf_header', '?')}"
        + ("   linearized" if result.get("linearized") else "")
        + ("   encrypted" if result.get("encrypted") else "")
    )
    lines.append("")
    revisions = result.get("revisions") or []
    lines.append(f"revisions {len(revisions)}  (%%EOF markers in file: {result.get('eof_markers', '?')})")
    for rev in revisions:
        lines.append(
            f"  #{rev['revision']}  xref {rev['xref_kind']:<6} at byte {rev['xref_offset']:<8} "
            f"bytes {rev['byte_range'][0]}-{rev['byte_range'][1]:<8} "
            f"objects {rev['objects_defined']:<3} mod_date {rev['mod_date'] or '-'}"
        )
    meta = result.get("metadata") or {}
    info = meta.get("info") or {}
    if info:
        lines.append("")
        lines.append("document info")
        for key in sorted(info):
            lines.append(f"  {key:<14} {info[key]}")
    xmp = meta.get("xmp") or {}
    if xmp:
        shown = {k: v for k, v in xmp.items() if not k.startswith("_")}
        if shown:
            lines.append("XMP")
            for key in sorted(shown):
                lines.append(f"  {key:<14} {shown[key]}")
    pages = result.get("pages") or []
    if pages:
        lines.append("")
        lines.append("pages")
        for page in pages:
            fonts = ", ".join(
                f"{name} x{counts['runs']}" for name, counts in sorted(page["fonts_used"].items())
            ) or "no text"
            lines.append(
                f"  page {page['page']}: content objects {page['content_objects'] or '-'} "
                f"(text last written in revision {page['text_revision']}), "
                f"{page['text_operators']} text runs [{fonts}]"
            )
    lines.append("")
    verdict = result["verdict"]
    lines.append(
        f"findings  {verdict['finding_count']}  "
        f"high {verdict['by_severity']['high']}  medium {verdict['by_severity']['medium']}  "
        f"low {verdict['by_severity']['low']}  info {verdict['by_severity']['info']}  "
        f"-> {'STRUCTURE LOOKS ALTERED' if verdict['suspicious'] else 'no structural alarm'}"
    )
    if not result["findings"]:
        lines.append("  (none)")
    for finding in result["findings"]:
        where = []
        if finding.get("page") is not None:
            where.append(f"page {finding['page']}")
        if finding.get("object") is not None:
            where.append(f"object {finding['object']}")
        if finding.get("revision") is not None:
            where.append(f"revision {finding['revision']}")
        if finding.get("date"):
            where.append(finding["date"])
        location = f"  [{', '.join(where)}]" if where else ""
        lines.append("")
        lines.append(f"  {finding['severity'].upper():<6} {finding['check']}{location}")
        lines.append(f"    {finding['title']}")
        for chunk in _wrap(finding["detail"], 96):
            lines.append(f"    {chunk}")
    if result.get("warnings"):
        lines.append("")
        lines.append("parser notes")
        for warning in result["warnings"]:
            lines.append(f"  {warning}")
    return "\n".join(lines)


def _wrap(text: str, width: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines or [""]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic PDF structure lane: report what the file's bytes say about editing."
    )
    parser.add_argument("files", nargs="+", help="PDF file(s) to inspect")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    args = parser.parse_args(argv)
    exit_code = 0
    results = []
    for path in args.files:
        try:
            result = analyze_pdf(path)
        except OSError as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            exit_code = 2
            continue
        results.append(result)
        if not args.json:
            print(format_report(result))
            print()
        if result["verdict"]["suspicious"]:
            exit_code = max(exit_code, 1)
    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2, default=str))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
