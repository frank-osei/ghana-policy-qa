"""Split page text into chunks that are small enough to search well.

The budget numbers its paragraphs (585., 586., ...), so we cut at those numbers.
Pages without numbered paragraphs (mostly tables) are cut by length.
A chunk never crosses a page, so every chunk has exactly one page to cite.
"""

import re

PARAGRAPH_RE = re.compile(r"^(\d{1,4})\.\s+\S")


def split_paragraphs(lines):
    """Group lines into blocks that each start at a numbered paragraph."""
    blocks = []
    current = []
    for line in lines:
        if PARAGRAPH_RE.match(line) and current:
            blocks.append(current)
            current = []
        current.append(line)
    if current:
        blocks.append(current)
    return blocks


def paragraph_number(block):
    match = PARAGRAPH_RE.match(block[0])
    return int(match.group(1)) if match else None


def chunk_page(pdf_page, label, lines, max_chars=1200):
    """Return a list of chunk dicts for one page."""
    chunks = []
    text_lines = []
    paragraphs = []

    def flush():
        if text_lines:
            chunks.append({
                "pdf_page": pdf_page,
                "page_label": label,
                "paragraphs": list(paragraphs),
                "text": "\n".join(text_lines),
            })
        text_lines.clear()
        paragraphs.clear()

    for block in split_paragraphs(lines):
        number = paragraph_number(block)
        block_text = "\n".join(block)
        # A very long block (a big table) is cut by lines.
        if len(block_text) > max_chars:
            flush()
            for line in block:
                if sum(len(t) + 1 for t in text_lines) + len(line) > max_chars:
                    flush()
                text_lines.append(line)
            if number is not None:
                paragraphs.append(number)
            flush()
            continue
        if sum(len(t) + 1 for t in text_lines) + len(block_text) > max_chars:
            flush()
        text_lines.extend(block)
        if number is not None:
            paragraphs.append(number)
    flush()
    return chunks


def is_contents_page(lines):
    """Table-of-contents pages are full of dot leaders ("Appendix 4C ......... 210")."""
    return sum("....." in line for line in lines) >= 5


def chunk_document(pages, max_chars=1200):
    """pages: iterable of (pdf_page, label, lines). Returns all chunks with ids.

    Contents pages are skipped: they only list titles, so they crowd out real answers.
    """
    chunks = []
    for pdf_page, label, lines in pages:
        if is_contents_page(lines):
            continue
        for chunk in chunk_page(pdf_page, label, lines, max_chars):
            chunk["id"] = len(chunks)
            chunks.append(chunk)
    return chunks


def cite(chunk):
    """How a chunk is cited, for example: page 51 (PDF page 60), para. 585-587."""
    if chunk.get("page_label") and chunk["page_label"].isdigit():
        place = f"page {chunk['page_label']} (PDF page {chunk['pdf_page']})"
    else:
        place = f"PDF page {chunk['pdf_page']}"
    paras = chunk.get("paragraphs") or []
    if len(paras) == 1:
        place += f", para. {paras[0]}"
    elif len(paras) > 1:
        place += f", para. {paras[0]}-{paras[-1]}"
    return place
