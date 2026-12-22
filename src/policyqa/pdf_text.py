"""Turn PDF pages into clean text lines.

PyMuPDF's plain text puts every table cell on its own line. Here we rebuild each
line from the word positions instead, so a table row stays on one line.
"""

import re

HEADER_RE = re.compile(r"^The New Economy, New Ghana, Jobs and Prosperity\b.*2027 Budget\s*$")
FOOTER_RE = re.compile(r"^(\d{1,3}|[ivxlc]{1,6})$", re.IGNORECASE)


def words_to_lines(words, same_line_gap=3.0, column_gap=12.0):
    """Group words into lines by their vertical position.

    words: tuples like PyMuPDF's get_text("words"): (x0, y0, x1, y1, text, ...).
    Words far apart on one line (a table) are joined with three spaces.
    """
    rows = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        middle = (w[1] + w[3]) / 2
        if rows and abs(rows[-1][0] - middle) < same_line_gap:
            rows[-1][1].append(w)
        else:
            rows.append([middle, [w]])
    lines = []
    for _, row in rows:
        row.sort(key=lambda w: w[0])
        text = ""
        previous_end = None
        for w in row:
            if previous_end is not None:
                text += "   " if w[0] - previous_end > column_gap else " "
            text += w[4]
            previous_end = w[2]
        lines.append(text.strip())
    return [line for line in lines if line]


def clean_page(lines):
    """Remove the running header and the page number.

    Returns (printed_page_label, lines). The label is the number printed on the page,
    or None for pages without one (the covers).
    """
    lines = [line for line in lines if not HEADER_RE.match(line)]
    label = None
    # The page number is printed at the bottom, so check the last line first.
    for i in [len(lines) - 1, 0]:
        if 0 <= i < len(lines) and FOOTER_RE.match(lines[i]):
            label = lines[i]
            lines = lines[:i] + lines[i + 1:]
            break
    return label, lines


def read_pdf(path):
    """Yield (pdf_page_number, printed_label, lines) for every page. Page numbers start at 1."""
    import pymupdf

    with pymupdf.open(path) as doc:
        for index, page in enumerate(doc):
            label, lines = clean_page(words_to_lines(page.get_text("words")))
            yield index + 1, label, lines
