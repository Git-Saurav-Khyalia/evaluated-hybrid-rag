from src.generator import REFUSAL_TEXT, extract_citations, is_refusal, normalize_citations
from src.retriever import RetrievedChunk


def _chunk(doc="nvidia_10k", page=38):
    return RetrievedChunk(chunk_id=1, doc_name=doc, page=page, text="x", score=0.9)


def test_fullwidth_brackets_are_normalized():
    # Regression: gpt-oss emitted 【doc, p.38】 and the parser found zero citations.
    out = normalize_citations("Revenue was $130,497M 【nvidia_10k, p.38】.")
    assert "[nvidia_10k, p.38]" in out and "【" not in out


def test_dagger_suffix_is_stripped():
    assert normalize_citations("fact 【doc, p.5†L10-L12】") == "fact [doc, p.5]"


def test_extract_citations_flags_phantoms():
    cites = extract_citations("a [nvidia_10k, p.38] b [nvidia_10k, p.99]", [_chunk()])
    assert {(c["page"], c["in_context"]) for c in cites} == {(38, True), (99, False)}


def test_fullwidth_citation_is_extracted():
    assert extract_citations("fact 【nvidia_10k, p.38】", [_chunk()])[0]["in_context"] is True


def test_refusal_detection():
    assert is_refusal(REFUSAL_TEXT)
    assert not is_refusal("Revenue was $130,497 million.")