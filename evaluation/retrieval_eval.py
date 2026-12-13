"""Compare chunking strategies, then calibrate the confidence threshold.

A retrieved chunk is a hit if it contains the question's verbatim `evidence` string.
Usage: python -m evaluation.retrieval_eval [--dense]
"""
import argparse, json
from pathlib import Path

from supportagent import config
from supportagent.chunking import STRATEGIES, load_chunks
from supportagent.retriever import BM25Retriever

QPATH = Path(__file__).parent / "questions.json"


def load_questions():
    return json.loads(QPATH.read_text(encoding="utf-8"))


def norm(s): return " ".join(s.lower().split())


def evaluate(retriever, qs, ks=(1, 3, 5)):
    kb = [q for q in qs if q["kind"] == "kb"]
    rec = {k: 0 for k in ks}; rr = 0.0
    for q in kb:
        hits = retriever.search(q["question"], max(ks))
        rank = next((i + 1 for i, h in enumerate(hits) if norm(q["evidence"]) in norm(h.chunk.text)), None)
        if rank:
            rr += 1 / rank
            for k in ks:
                rec[k] += rank <= k
    n = max(len(kb), 1)
    return {**{f"R@{k}": rec[k] / n for k in ks}, "MRR": rr / n, "n": len(kb)}


def best_conf(retriever, q, k=4):
    return retriever.confidence(q["question"], retriever.search(q["question"], k))


def calibrate(retriever, dev):
    """Pick the threshold with the best accuracy of 'answer kb / refuse the rest' on dev."""
    scored = [(best_conf(retriever, q), q["kind"] == "kb") for q in dev]
    best = (0, 0.5)
    for t in [x / 100 for x in range(10, 96, 5)]:
        acc = sum((c >= t) == kb for c, kb in scored) / len(scored)
        if acc >= best[0] - 1e-9:  # ties: prefer the stricter threshold
            best = (acc, t)
    return best[1], best[0]


def gate_accuracy(retriever, qs, t):
    pos = [q for q in qs if q["kind"] == "kb"]
    neg = [q for q in qs if q["kind"] != "kb"]
    ans = sum(best_conf(retriever, q) >= t for q in pos) / max(len(pos), 1)
    ref = sum(best_conf(retriever, q) < t for q in neg) / max(len(neg), 1)
    return ans, ref


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dense", action="store_true")
    args = ap.parse_args()
    qs = load_questions()
    dev = [q for q in qs if q["split"] == "dev"]; test = [q for q in qs if q["split"] == "test"]
    print(f"{len(qs)} questions ({len(dev)} dev / {len(test)} test)\n")
    print(f"{'chunking':8} {'#chunks':>7} {'split':5} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>6}")
    rows = {}
    for name in STRATEGIES:
        r = BM25Retriever(load_chunks(config.DOCS_DIR, name))
        for sp, part in (("dev", dev), ("test", test), ("all", qs)):
            m = evaluate(r, part)
            rows[(name, sp)] = m
            print(f"{name:8} {len(r.chunks):7} {sp:5} {m['R@1']:6.2f} {m['R@3']:6.2f} {m['R@5']:6.2f} {m['MRR']:6.2f}")
    r = BM25Retriever(load_chunks(config.DOCS_DIR, config.CHUNKING))
    t, acc = calibrate(r, dev)
    ans, ref = gate_accuracy(r, test, t)
    print(f"\nconfidence gate ({config.CHUNKING} chunks): threshold={t:.2f} chosen on dev (acc {acc:.2f})")
    print(f"test: answers {ans:.0%} of in-scope questions, refuses {ref:.0%} of out-of-scope/unanswerable")
    if args.dense:
        from supportagent.retriever import DenseRetriever, HybridRetriever, SentenceTransformerEmbedder
        chunks = load_chunks(config.DOCS_DIR, config.CHUNKING)
        bm = BM25Retriever(chunks); de = DenseRetriever(chunks, SentenceTransformerEmbedder())
        for nm, rt in (("dense", de), ("hybrid", HybridRetriever(bm, de))):
            m = evaluate(rt, test)
            print(f"{nm:8} test R@1 {m['R@1']:.2f} R@3 {m['R@3']:.2f} R@5 {m['R@5']:.2f} MRR {m['MRR']:.2f}")


if __name__ == "__main__":
    main()
