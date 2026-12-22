import json
from pathlib import Path

import numpy as np
import pytest

from policyqa.answer import NOT_FOUND, SYSTEM_PROMPT, build_prompt, cited_sources
from policyqa.chunking import chunk_document, chunk_page, cite, is_contents_page, split_paragraphs
from policyqa.evaluate import first_hit_rank, score
from policyqa.pdf_text import clean_page, words_to_lines
from policyqa.search import Retriever, reciprocal_rank_fusion, tokenize

ROOT = Path(__file__).resolve().parents[1]


def word(x0, y, text):
    return (x0, y - 5, x0 + 6 * len(text), y + 5, text, 0, 0, 0)


# --- reading the PDF ---------------------------------------------------------

def test_words_on_one_line_are_joined():
    lines = words_to_lines([word(10, 100, "Total"), word(50, 100, "Revenue")])
    assert lines == ["Total Revenue"]


def test_table_cells_stay_on_one_row_with_wide_gaps():
    lines = words_to_lines([word(10, 100, "CSIR-HQ"), word(300, 100, "2,780,050")])
    assert lines == ["CSIR-HQ   2,780,050"]


def test_lines_are_ordered_top_to_bottom():
    lines = words_to_lines([word(10, 200, "second"), word(10, 100, "first")])
    assert lines == ["first", "second"]


def test_clean_page_removes_header_and_reads_page_number():
    lines = [
        "The New Economy, New Ghana, Jobs and Prosperity   2027 Budget",
        "585. Mr. Speaker, the Cedi was stable.",
        "51",
    ]
    label, kept = clean_page(lines)
    assert label == "51"
    assert kept == ["585. Mr. Speaker, the Cedi was stable."]


def test_a_number_in_a_table_is_not_taken_as_the_page_number():
    label, kept = clean_page(["s/n Project Title", "1", "300"])
    assert label == "300"
    assert "1" in kept


# --- chunking ----------------------------------------------------------------

LINES = [
    "585. Mr. Speaker, the Cedi was stable.",
    "It held up well.",
    "586. As at end-October 2026, the Cedi recorded a depreciation of 10.1 percent.",
]


def test_split_at_numbered_paragraphs():
    blocks = split_paragraphs(LINES)
    assert len(blocks) == 2
    assert blocks[1][0].startswith("586.")


def test_small_paragraphs_share_a_chunk_and_keep_their_numbers():
    chunks = chunk_page(60, "51", LINES)
    assert len(chunks) == 1
    assert chunks[0]["paragraphs"] == [585, 586]
    assert chunks[0]["pdf_page"] == 60


def test_long_pages_are_cut_below_the_limit():
    lines = [f"Row {i}   1,000,000   2,000,000" for i in range(200)]
    chunks = chunk_page(300, "291", lines, max_chars=500)
    assert len(chunks) > 1
    assert all(len(c["text"]) <= 500 for c in chunks)


def test_contents_pages_are_skipped():
    contents = [f"Appendix {i} ............................ {i}" for i in range(10)]
    assert is_contents_page(contents)
    chunks = chunk_document([(6, None, contents), (60, "51", LINES)])
    assert [c["pdf_page"] for c in chunks] == [60]
    assert chunks[0]["id"] == 0


def test_citation_shows_printed_page_pdf_page_and_paragraphs():
    chunk = {"pdf_page": 60, "page_label": "51", "paragraphs": [585, 587]}
    assert cite(chunk) == "page 51 (PDF page 60), para. 585-587"
    assert cite({"pdf_page": 300, "page_label": "291", "paragraphs": []}) == "page 291 (PDF page 300)"
    assert cite({"pdf_page": 3, "page_label": "i", "paragraphs": []}) == "PDF page 3"


# --- search ------------------------------------------------------------------

CHUNKS = [
    {"id": 0, "pdf_page": 70, "page_label": "61", "paragraphs": [662],
     "text": "662. The National Daily Minimum Wage rises from GH¢21.77 to GH¢25.04 in 2027."},
    {"id": 1, "pdf_page": 183, "page_label": "174", "paragraphs": [1629],
     "text": "1629. We have allocated GH¢29.8 billion to the Big Push programme in 2027."},
    {"id": 2, "pdf_page": 160, "page_label": "151", "paragraphs": [1423],
     "text": "1423. Under the Ghana School Feeding Programme 4.53 million pupils are fed daily."},
]


class FakeEmbedder:
    """Puts each text on one of three axes by keyword, so tests need no model download."""

    AXES = ["wage", "road", "food"]

    def vector(self, text):
        text = text.lower()
        hints = {"wage": ["wage", "pay"], "road": ["road", "big push"], "food": ["fed", "feeding", "food"]}
        return np.array([float(any(h in text for h in hints[a])) for a in self.AXES]) + 0.01

    def embed_query(self, text):
        return self.vector(text)


def make_retriever(with_embeddings=True):
    if not with_embeddings:
        return Retriever(CHUNKS)
    embedder = FakeEmbedder()
    vectors = np.array([embedder.vector(c["text"]) for c in CHUNKS])
    return Retriever(CHUNKS, vectors, embedder)


def test_tokenize_keeps_numbers_and_drops_small_words():
    assert tokenize("What is the GH¢25.04 wage?") == ["gh25.04", "wage"]


def test_keyword_search_finds_the_minimum_wage():
    results = make_retriever(False).search("national daily minimum wage", k=1, mode="keyword")
    assert results[0]["pdf_page"] == 70


def test_without_embeddings_only_keyword_search_is_offered():
    retriever = make_retriever(False)
    assert retriever.modes == ["keyword"]
    assert retriever.search("Big Push", k=1, mode="hybrid")[0]["pdf_page"] == 183


def test_meaning_search_matches_ideas_not_words():
    results = make_retriever().search("How much food do children get?", k=1, mode="meaning")
    assert results[0]["pdf_page"] == 160


def test_hybrid_search_returns_k_results():
    results = make_retriever().search("Big Push roads", k=2, mode="hybrid")
    assert len(results) == 2
    assert results[0]["pdf_page"] == 183


def test_reciprocal_rank_fusion_rewards_agreement():
    assert reciprocal_rank_fusion([[1, 2, 3], [3, 1, 2]])[0] == 1


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        make_retriever().search("wage", mode="magic")


# --- answering ---------------------------------------------------------------

def test_prompt_numbers_the_sources_with_their_pages():
    prompt = build_prompt("What is the minimum wage?", CHUNKS[:2])
    assert "[S1] (page 61 (PDF page 70), para. 662)" in prompt
    assert "[S2]" in prompt
    assert prompt.endswith("Question: What is the minimum wage?")


def test_system_prompt_forbids_outside_knowledge_and_has_a_fallback():
    assert "ONLY" in SYSTEM_PROMPT
    assert NOT_FOUND in SYSTEM_PROMPT


def test_cited_sources_ignores_repeats_and_made_up_numbers():
    answer = "It is GH¢25.04 [S1]. Roads get GH¢29.8 billion [S2][S1]. Also [S9]."
    used = cited_sources(answer, CHUNKS)
    assert [n for n, _ in used] == [1, 2]


# --- scoring -----------------------------------------------------------------

def test_first_hit_rank_and_scores():
    assert first_hit_rank(CHUNKS, {183}) == 2
    assert first_hit_rank(CHUNKS, {999}) is None
    result = score([1, 3, None, 2])
    assert result["hit@1"] == 0.25
    assert result["hit@3"] == 0.75
    assert result["hit@5"] == 0.75
    assert result["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 2) / 4)


# --- the real data files -----------------------------------------------------

def test_chunk_file_has_every_field():
    with open(ROOT / "data" / "chunks.jsonl", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    assert len(chunks) > 500
    for chunk in chunks:
        assert {"id", "pdf_page", "page_label", "paragraphs", "text"} <= set(chunk)
        assert len(chunk["text"]) <= 1200


def test_every_test_question_has_a_page_and_an_answer():
    from policyqa.evaluate import load_questions

    questions = load_questions(ROOT / "eval" / "questions.csv")
    assert len(questions) >= 20
    for q in questions:
        assert q["gold"] and q["answer"]
