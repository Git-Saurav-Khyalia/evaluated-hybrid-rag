import json
from pathlib import Path

QS = json.loads((Path(__file__).parent.parent / "evals" / "golden_dataset.json").read_text(encoding="utf-8"))["questions"]


def test_shape():
    assert len(QS) == 40 and len({q["id"] for q in QS}) == 40
    assert sum(q["category"] == "unanswerable" for q in QS) == 5
    assert all(q["evidence"] for q in QS if q["category"] != "unanswerable")


def test_smoke_subset_is_ten_and_covers_all_categories():
    smoke = [q for q in QS if q.get("smoke")]
    assert len(smoke) == 10
    assert {q["category"] for q in smoke} == {"exact_number", "table", "multi_hop", "unanswerable"}