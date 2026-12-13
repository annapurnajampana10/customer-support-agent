import json
from pathlib import Path

from supportagent import config
from supportagent.chunking import load_chunks
from supportagent.retriever import BM25Retriever, tokenize

QS = json.loads((Path(config.ROOT) / "evaluation" / "questions.json").read_text(encoding="utf-8"))


def _all_text():
    return [p.read_text(encoding="utf-8") for p in config.DOCS_DIR.glob("*.md")]


def test_every_doc_has_title_and_sections():
    for p in config.DOCS_DIR.glob("*.md"):
        t = p.read_text(encoding="utf-8")
        assert t.startswith("# "), p.name
        assert "\n## " in t, p.name


def test_evidence_strings_appear_exactly_once():
    texts = _all_text()
    for q in QS:
        if q["kind"] == "kb":
            assert sum(t.count(q["evidence"]) for t in texts) == 1, q["id"]


def test_evidence_is_in_the_stated_doc():
    for q in QS:
        if q["kind"] == "kb":
            assert q["evidence"] in (config.DOCS_DIR / f"{q['doc']}.md").read_text(encoding="utf-8")


def test_splits_are_balanced():
    dev = sum(q["split"] == "dev" for q in QS)
    assert abs(dev - (len(QS) - dev)) <= 4


def test_chunk_ids_unique_and_nonempty():
    for s in ("whole", "fixed", "section"):
        ch = load_chunks(config.DOCS_DIR, s)
        assert len({c.id for c in ch}) == len(ch)
        assert all(c.text.strip() for c in ch)


def test_section_chunks_keep_heading():
    ch = load_chunks(config.DOCS_DIR, "section")
    assert any(c.heading == "Return windows" and "Footwear: 15 days" in c.text for c in ch)


def test_unknown_strategy_raises():
    import pytest
    with pytest.raises(ValueError):
        load_chunks(config.DOCS_DIR, "nope")


def test_tokenize_drops_stopwords_and_plural_s():
    assert tokenize("What are the returns?") == ["return"]


def test_retrieval_finds_return_window():
    r = BM25Retriever(load_chunks(config.DOCS_DIR, "section"))
    top = r.search("how many days to return footwear", 3)
    assert any("Footwear: 15 days" in h.chunk.text for h in top)


def test_confidence_low_for_unrelated_and_high_for_related():
    r = BM25Retriever(load_chunks(config.DOCS_DIR, "section"))
    lo = r.confidence("what is the capital of France", r.search("what is the capital of France"))
    hi = r.confidence("footwear return window days", r.search("footwear return window days"))
    assert lo < config.CONFIDENCE_THRESHOLD <= hi


def test_orders_file_is_consistent():
    orders = json.loads(config.ORDERS_PATH.read_text(encoding="utf-8"))
    ids = [o["order_id"] for o in orders]
    assert len(set(ids)) == len(ids) == 10
    assert all(o["order_id"].startswith("KG") and len(o["phone_last4"]) == 4 for o in orders)


def test_broken_item_finds_damaged_items_section():
    r = BM25Retriever(load_chunks(config.DOCS_DIR, "section"))
    top = r.search("The product arrived broken, what should I do?", 3)
    assert any(h.chunk.heading == "Damaged, defective or wrong items" for h in top)
