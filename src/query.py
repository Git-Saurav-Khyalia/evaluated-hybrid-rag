"""Phase 5: lightweight query normalization. Applied before retrieval only;
the LLM still receives the user's original wording."""
import re

_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bFY\s?'?(20\d{2})\b", re.I), r"fiscal year \1"),
    (re.compile(r"\bFY\s?'?(\d{2})\b", re.I), r"fiscal year 20\1"),
    (re.compile(r"\bfiscal\s+(20\d{2})\b", re.I), r"fiscal year \1"),
    (re.compile(r"\bEPS\b"), "earnings per share (EPS)"),
    (re.compile(r"\bR&D\b", re.I), "research and development"),
    (re.compile(r"\bSG&A\b", re.I), "sales, general and administrative"),
    (re.compile(r"\bopex\b", re.I), "operating expenses"),
    (re.compile(r"\bcapex\b", re.I), "purchases related to property and equipment (capital expenditures)"),
    (re.compile(r"\bCOGS\b", re.I), "cost of revenue"),
    (re.compile(r"\bD&A\b"), "depreciation and amortization"),
    (re.compile(r"\bYoY\b", re.I), "year over year"),
    (re.compile(r"\btop[- ]line\b", re.I), "revenue"),
    (re.compile(r"\bbottom[- ]line\b", re.I), "net income"),
]


def normalize_query(q: str) -> str:
    out = q.strip()
    for pat, repl in _RULES:
        out = pat.sub(repl, out)
    return re.sub(r"\s+", " ", out)


if __name__ == "__main__":
    for s in ["What was FY25 EPS?", "R&D spend in fiscal 2025", "FY2024 capex and opex YoY"]:
        print(f"{s!r} -> {normalize_query(s)!r}")