from types import SimpleNamespace

from evaluation.run_eval import judge


def test_en_dash_matches_hyphen():
    q = {"kind": "kb", "doc": "returns_and_refunds", "answer_contains_any": ["5-7"]}
    r = SimpleNamespace(text="within 5–7 business days", citations=["returns_and_refunds#4"], action="answered")
    assert judge(q, r)[0]
