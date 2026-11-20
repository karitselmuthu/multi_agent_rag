"""Step 7, Evaluate: python evaluate.py generate <docs> [n]   (build eval_set.json from your documents)
                    python evaluate.py [eval_set.json]        (run it)
Per question: retrieval hit (expected source retrieved) + LLM-judged faithfulness and relevance (1-5).
Needs real Bedrock + an ingested index. Exits 1 if any mean falls below its threshold.
"""
import json
import sys
import uuid

sys.path.insert(0, "app")
import rag

MIN = {"hit": 0.8, "faithfulness": 4.0, "relevance": 4.0}
JUDGE = ("Judge: grade an answer. faithfulness = every claim is supported by the context (1-5); "
         "relevance = it answers the question (1-5). Reply JSON only: "
         '{"faithfulness": n, "relevance": n, "reason": "..."}')


def judge(q, contexts, answer):
    # ponytail: same model family judges its own output (self-preference bias); use a different judge model for stricter checks
    out = rag.llm(JUDGE, [rag.user(f"Question: {q}\n\nContext:\n" + "\n---\n".join(contexts) + f"\n\nAnswer: {answer}")], 300)
    return rag.parse_json(out)


def evaluate(cases):
    rows = []
    for c in cases:
        r = rag.ask(c["question"], str(uuid.uuid4()))  # fresh session: no memory leakage between cases
        j = judge(c["question"], r["contexts"], r["answer"])
        rows.append({"q": c["question"], "hit": any(c["expected_source"] in s for s in r["sources"]),
                     "in": rag.USAGE["in"], "out": rag.USAGE["out"],  # ask + judge tokens for this case
                     "faithfulness": j["faithfulness"], "relevance": j["relevance"], "reason": j.get("reason", "")})
    return rows


def summarize(rows):
    n = len(rows) or 1
    return {k: sum(r[k] for r in rows) / n for k in MIN}


def generate(path, n=20, out="eval_set.json"):
    """Build eval_set.json from YOUR documents: sample n chunks, have the model write a question each answers."""
    import random
    import vectors
    pool = [(s, c) for s, t in vectors.ingest(path) for c in vectors.chunk(t) if len(c) > 300]  # skip tiny chunks
    cases = []
    for s, c in random.Random(0).sample(pool, min(n, len(pool))):  # nosec B311
        q = rag.llm("Write one specific question that can be answered only from the passage, without mentioning "
                    "'the passage' or 'the text'. Reply with the question only.", [rag.user(c)], 100).strip()
        cases.append({"question": q, "expected_source": s})
    json.dump(cases, open(out, "w"), indent=2)
    return cases


if __name__ == "__main__":
    if sys.argv[1:2] == ["generate"]:  # python evaluate.py generate ./docs [n]
        print(len(generate(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20)), "questions -> eval_set.json (spot-check them)")
        sys.exit(0)
    rows = evaluate(json.load(open(sys.argv[1] if len(sys.argv) > 1 else "eval_set.json")))
    for r in rows:
        print(f"{'HIT ' if r['hit'] else 'MISS'} f={r['faithfulness']} r={r['relevance']}  {r['q']}  ({r['reason']})")
    s = summarize(rows)
    print({k: round(v, 2) for k, v in s.items()})
    ti, to = sum(r["in"] for r in rows), sum(r["out"] for r in rows)
    print(f"tokens: {ti} in / {to} out  ->  ${rag.cost(ti, to)} for {len(rows)} questions (${rag.cost(ti, to) / max(len(rows), 1):.4f} each) on {rag.MODEL_ID}")
    sys.exit(any(s[k] < MIN[k] for k in MIN))
