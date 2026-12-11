"""Convert a Markdown proposal into a simple PDF using fpdf2."""

from fpdf import FPDF

# Characters that fpdf2's built-in fonts cannot draw, mapped to plain ASCII.
REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2022": "-",
    "\u2026": "...",
}


def _clean(text: str) -> str:
    """Make text safe for fpdf2's latin-1 fonts."""
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)
    text = text.replace("**", "").replace("__", "")
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _write(pdf: FPDF, text: str, size: int, style: str = "", height: float = 6) -> None:
    """Write one block of text at the given font size and style."""
    pdf.set_font("Helvetica", style, size)
    pdf.multi_cell(0, height, text, new_x="LMARGIN", new_y="NEXT")


def markdown_to_pdf_bytes(markdown_text: str) -> bytes:
    """Render Markdown headings, bullets, tables, and paragraphs into PDF bytes."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()

    for raw_line in markdown_text.splitlines():
        line = _clean(raw_line.rstrip()).strip()

        if not line:
            pdf.ln(3)
        elif line.startswith("### "):
            _write(pdf, line[4:], size=12, style="B")
        elif line.startswith("## "):
            pdf.ln(2)
            _write(pdf, line[3:], size=14, style="B")
        elif line.startswith("# "):
            _write(pdf, line[2:], size=18, style="B")
            pdf.ln(2)
        elif line.startswith(("- ", "* ")):
            _write(pdf, "  - " + line[2:], size=11)
        elif line.startswith("|"):
            if set(line) <= set("|-: "):
                continue  # skip separator rows like |---|---|
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            _write(pdf, "    ".join(cells), size=10)
        else:
            _write(pdf, line, size=11)

    return bytes(pdf.output())