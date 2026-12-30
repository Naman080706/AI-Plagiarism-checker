"""Open a document as paragraphs, and save new paragraphs as a Word file or a PDF."""
import io
from pathlib import Path
from xml.sax.saxutils import escape

import docx
from docx.oxml.ns import qn
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate

from humanizer.rewrite import END
from plagiarism.library import read_file

# Word paragraphs holding anything else (links, pictures, footnotes, formulas) are never touched.
PLAIN = {qn(f"w:{t}") for t in ("pPr", "r", "proofErr", "bookmarkStart", "bookmarkEnd")}
PLAIN_RUN = {qn(f"w:{t}") for t in ("rPr", "t", "lastRenderedPageBreak")}


def open_document(name, data):
    """(paragraphs, numbers of the ones that must not change, function that turns new paragraphs into a Word file)."""
    text = read_file(name, data)  # also refuses files that cannot be read
    if Path(name).suffix.lower() == ".docx":
        document = docx.Document(io.BytesIO(data))
        paragraphs = [p for p in document.paragraphs if p.text.strip()]
        locked = {i for i, p in enumerate(paragraphs) if not is_plain(p)}
        return [p.text for p in paragraphs], locked, lambda new: save_docx(document, paragraphs, locked, new)
    return [p for p in text.split("\n") if p.strip()], set(), new_docx


def is_plain(paragraph):
    return (all(e.tag in PLAIN for e in paragraph._p)
            and all(e.tag in PLAIN_RUN for run in paragraph.runs for e in run._r))


def save_docx(document, paragraphs, locked, new):
    for i, (p, text) in enumerate(zip(paragraphs, new)):
        if i not in locked and text != " ".join(p.text.split()):
            runs = p.runs  # read once: every access makes new objects, so "is" would never match
            main = max(runs, key=lambda run: len(run.text))  # its font and size go on the whole paragraph
            for run in runs:
                if run is not main:
                    p._p.remove(run._r)
            main.text = text
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


def is_heading(text):
    return not END.search(text) and len(text.split()) <= 15


def new_docx(new):
    """A new, simply laid out Word file, for texts that did not come from one."""
    document = docx.Document()
    for t in new:  # text taken from a PDF can hold control characters, which Word files must not have
        document.add_paragraph("".join(filter(str.isprintable, t)), "Heading 2" if is_heading(t) else None)
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


def save_pdf(new):
    """A new, simply laid out PDF. The layout, pictures and tables of the original are not carried over."""
    regular, bold = "Times-Roman", "Times-Bold"
    if Path("C:/Windows/Fonts/georgiab.ttf").exists():  # the built-in fonts only cover western European letters
        regular, bold = "Georgia", "Georgia-Bold"
        pdfmetrics.registerFont(TTFont(regular, "C:/Windows/Fonts/georgia.ttf"))
        pdfmetrics.registerFont(TTFont(bold, "C:/Windows/Fonts/georgiab.ttf"))
    body = ParagraphStyle("body", fontName=regular, fontSize=11, leading=16, spaceAfter=9)
    heading = ParagraphStyle("heading", body, fontName=bold, fontSize=13, spaceBefore=8, keepWithNext=1)
    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=72, rightMargin=72, topMargin=72, bottomMargin=72).build(
        [Paragraph(escape(t), heading if is_heading(t) else body) for t in new])
    return out.getvalue()
