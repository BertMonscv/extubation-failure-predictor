# -*- coding: utf-8 -*-
"""Small python-docx helper for the Additional files (Times New Roman, single spacing, A4, 2.5 cm margins).
Text supports **bold**, *italic* and ⟦placeholder⟧ (highlighted)."""
import io
import os
import re

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt

FONT = "Times New Roman"


def _font(run, size=11, bold=None, italic=None):
    run.font.name = FONT
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), FONT)
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic


def _inline(par, s, size=11, bold=False, italic=False):
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|⟦[^⟧]*⟧)", s):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = par.add_run(tok[2:-2]); _font(r, size, bold=True, italic=italic)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            r = par.add_run(tok[1:-1]); _font(r, size, bold=bold, italic=True)
        elif tok.startswith("⟦"):
            r = par.add_run(tok); _font(r, size, bold=bold, italic=italic); r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        else:
            r = par.add_run(tok); _font(r, size, bold=bold, italic=italic)


def _border(cell, **kw):
    tcpr = cell._element.get_or_add_tcPr()
    b = tcpr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcpr.append(b)
    for edge, val in kw.items():
        e = OxmlElement("w:" + edge)
        e.set(qn("w:val"), val); e.set(qn("w:sz"), "6"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        b.append(e)


class AF:
    def __init__(self, landscape=False):
        self.doc = Document()
        s = self.doc.sections[0]
        s.page_height, s.page_width = Cm(29.7), Cm(21.0)
        if landscape:
            s.orientation = WD_ORIENT.LANDSCAPE
            s.page_height, s.page_width = s.page_width, s.page_height
        for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(s, m, Cm(2.2))
        st = self.doc.styles["Normal"]
        st.font.name = FONT; st.font.size = Pt(11)
        self.width_cm = (s.page_width - s.left_margin - s.right_margin) / 360000
        self._tables = 0
        self._figs = 0

    def _p(self, before=0, after=6, keep=False, spacing=1.15):
        p = self.doc.add_paragraph()
        f = p.paragraph_format
        f.space_before, f.space_after, f.line_spacing, f.keep_with_next = Pt(before), Pt(after), spacing, keep
        return p

    def title(self, s, sub=None):
        p = self._p(after=4); _inline(p, s, size=14, bold=True)
        if sub:
            p = self._p(after=10); _inline(p, sub, size=11, italic=True)

    def h1(self, s):
        p = self._p(before=12, after=4, keep=True); _inline(p, s, size=12.5, bold=True)

    def h2(self, s):
        p = self._p(before=8, after=3, keep=True); _inline(p, s, size=11, bold=True, italic=True)

    def para(self, s, size=11):
        p = self._p(); _inline(p, s, size=size)
        return p

    def bullets(self, items, size=11):
        for it in items:
            p = self._p(after=2)
            p.paragraph_format.left_indent = Cm(0.6); p.paragraph_format.first_line_indent = Cm(-0.4)
            _inline(p, "•  " + it, size=size)

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def table(self, caption, header, rows, widths=None, notes=(), size=8.5, label="Table"):
        self._tables += 1
        cap = self._p(before=6, after=3, keep=True)
        _inline(cap, caption, size=10)
        ncol = len(header)
        widths = widths or [1] * ncol
        tot = sum(widths)
        wcm = [self.width_cm * w / tot for w in widths]
        t = self.doc.add_table(rows=0, cols=ncol)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False

        def fill(row, vals, bold=False, italic=False):
            for j, v in enumerate(vals):
                c = row.cells[j]; c.width = Cm(wcm[j])
                p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
                _inline(p, "" if v is None else str(v), size=size, bold=bold, italic=italic)

        hdr = t.add_row(); fill(hdr, header, bold=True)
        for c in hdr.cells:
            _border(c, top="single", bottom="single")
        tr = hdr._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); tr.append(th)
        last = hdr
        for r in rows:
            row = t.add_row()
            if isinstance(r, str) and r.startswith("§"):
                m = row.cells[0].merge(row.cells[-1])
                p = m.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
                _inline(p, r[1:], size=size, bold=True, italic=True)
            else:
                fill(row, list(r) + [""] * (ncol - len(r)))
            last = row
        for c in last.cells:
            _border(c, bottom="single")
        for j, col in enumerate(t.columns):
            col.width = Cm(wcm[j])
        tblpr = t._tbl.tblPr
        tw = tblpr.find(qn("w:tblW"))
        if tw is None:
            tw = OxmlElement("w:tblW"); tblpr.insert(0, tw)
        tw.set(qn("w:w"), str(int(sum(wcm) * 567))); tw.set(qn("w:type"), "dxa")
        for n in notes:
            p = self._p(before=2, after=2); _inline(p, n, size=9)
        self._p(after=4)

    def figure(self, path, caption, width_cm=None):
        p = self._p(before=6, after=3)
        p.add_run().add_picture(path, width=Cm(width_cm or self.width_cm))
        c = self._p(after=8); _inline(c, caption, size=10)

    def save(self, path):
        z = self.doc.settings.element.find(qn("w:zoom"))
        if z is not None and z.get(qn("w:percent")) is None:
            z.set(qn("w:percent"), "100")
        self.doc.save(path)


def csv_block(text, name):
    """Return the CSV that follows '##### <name>' in a pasted output file, as a DataFrame."""
    lines = text.split("\n")
    i = lines.index("##### " + name) + 1
    out = []
    while i < len(lines) and not lines[i].startswith("#####"):
        if lines[i].strip():
            out.append(lines[i])
        i += 1
    return pd.read_csv(io.StringIO("\n".join(out)))


def f3(x):
    return "%.3f" % x


def ci(a, lo, hi, d=3):
    """value (lo–hi); 'to' when a limit is negative"""
    if min(lo, hi) < 0:
        return neg(("%%.%df (%%.%df to %%.%df)" % (d, d, d)) % (a, lo, hi))
    return ("%%.%df (%%.%df–%%.%df)" % (d, d, d)) % (a, lo, hi)


def neg(s):
    """typographic minus for numbers written with a hyphen"""
    return re.sub(r"(?<![\w.])-(?=\d)", "−", s)


IN = os.environ.get("AF_INPUTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")


def inp(name):
    """path of an input file (aggregate outputs only) in the inputs folder, or in $AF_INPUTS"""
    return os.path.join(IN, name)
