from src.query import normalize_query
from src.retriever import rrf, tokenize


def test_tokenizer_keeps_financial_numbers():
    toks = tokenize("Revenue was $130,497 million, up 114% to 2.94")
    assert "130,497" in toks and "114%" in toks and "2.94" in toks


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 4]])
    assert fused[3] > fused[1] > fused[4]


def test_query_normalization():
    q = normalize_query("What was FY25 EPS and R&D?")
    assert "fiscal year 2025" in q and "earnings per share" in q and "research and development" in q