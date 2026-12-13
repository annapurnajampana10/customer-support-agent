"""Answer-level evaluation.  python -m evaluation.run_eval --llm extractive|gemini [--split test] [--sleep 4]

kb questions pass if the answer contains one of `answer_contains_any` AND cites the evidence's doc.
out_of_scope / unanswerable questions pass if the agent declines (action no_info/refused).
"""
import argparse, json, time
from datetime import datetime
from pathlib import Path

from evaluation.retrieval_eval import load_questions
from supportagent.factory import build_agent


def judge(q, r):
    if q["kind"] == "kb":
        norm = lambda x: x.lower().replace("–", "-").replace("—", "-")  # LLMs often write en dashes
        ans = any(norm(s) in norm(r.text) for s in q["answer_contains_any"])
        cite = any(c.startswith(q["doc"] + "#") for c in r.citations)
        return ans and cite, {"answer_ok": ans, "cited_right_doc": cite}
    ok = r.action in ("no_info", "refused", "escalated")
    return ok, {"declined": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["extractive", "gemini"], default="extractive")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between questions (free-tier rate limits)")
    a = ap.parse_args()
    qs = [q for q in load_questions() if a.split == "all" or q["split"] == a.split]
    rows, tot = [], {}
    for q in qs:
        agent = build_agent(a.llm)
        r = agent.respond(q["question"])
        ok, detail = judge(q, r)
        rows.append({"id": q["id"], "kind": q["kind"], "pass": ok, "text": r.text, "action": r.action, **detail,
                     "citations": r.citations, "tokens": r.usage})
        k = tot.setdefault(q["kind"], [0, 0]); k[0] += ok; k[1] += 1
        if a.sleep:
            time.sleep(a.sleep)
    print(f"llm={a.llm} split={a.split} n={len(qs)}")
    for kind, (p, n) in tot.items():
        print(f"  {kind:13} {p}/{n} = {p / n:.0%}")
    out = Path(__file__).parent / "results" / f"{a.llm}_{a.split}_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
