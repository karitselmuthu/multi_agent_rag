"""Run: python tests/test_rag.py  (no AWS, no network)"""
import asyncio
import base64
import io
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [os.path.join(ROOT, "app"), ROOT]
import evaluate
import handler
import rag
import vectors

calls_log = []


def fake_llm(system, messages, max_tokens=1500):
    if system.startswith("Plan:"):
        step = len(calls_log)
        calls_log.append(step)
        if step == 0:  # ReAct step 1: two agents (+ a bogus one, ignored)
            return 'thought... {"thought": "need web + docs", "calls": {"search": "capital of france", "local": "x", "bogus": "x"}}'
        if step == 1:  # step 2: follow up with cloud, which fails -> isolated
            return '{"thought": "check cloud", "calls": {"cloud": "y"}}'
        return '{"thought": "enough", "calls": {}}'
    if system.startswith("Extract"):
        return '{"facts": ["prefers short answers"]}'
    if system.startswith("Judge"):
        return '{"faithfulness": 5, "relevance": 4, "reason": "ok"}'
    return "Paris [1]"



# --- token usage: real llm() reads Bedrock's usage block; cost uses per-1M prices ---
class FakeBedrock:
    def converse(self, **kw):
        return {"output": {"message": {"content": [{"text": "hi"}]}}, "usage": {"inputTokens": 1000, "outputTokens": 200}}


rag.aws = lambda name: FakeBedrock()
rag.USAGE.update({"in": 0, "out": 0})
assert rag.llm("s", [rag.user("x")]) == "hi" and rag.llm("s", [rag.user("x")]) == "hi"
assert rag.USAGE == {"in": 2000, "out": 400}
assert rag.cost(1_000_000, 1_000_000) == round(rag.PRICE_IN + rag.PRICE_OUT, 6)
real_llm = rag.llm
rag.AGENTS = {}  # keep this block offline: no MCP subprocesses, no network
rag.llm = lambda s, m, t=0: "Paris [1]" if not s.startswith("Plan:") else '{"calls": {}}'
u = rag.ask("q", "su")["usage"]  # ask() resets the counter and reports this question only
assert u["model"] == rag.MODEL_ID and u["input_tokens"] == 0 and u["cost_usd"] == 0
rag.llm = real_llm
u = rag.ask("q", "su2")["usage"]  # planner + answer = 2 real llm() calls (non-JSON plan, no agents -> stop)
assert u["input_tokens"] == 2000 and u["output_tokens"] == 400 and u["cost_usd"] == rag.cost(2000, 400) > 0, u

rag.llm = fake_llm
rag.AGENTS = {
    "search": lambda q: [{"text": "Paris is the capital", "source": "wiki"}],
    "local": lambda q: [{"text": "map of France", "source": "docs/france.md"},
                        {"text": "Paris is the capital", "source": "wiki"}],  # duplicate of search hit
    "cloud": lambda q: 1 / 0,
}

# ReAct loop: 3 planner calls, parallel agents, dedupe, failing agent swallowed
r = rag.ask("capital of France?", "s1", "u1")
assert r["answer"] == "Paris [1]" and sorted(r["sources"]) == ["docs/france.md", "wiki"], r
assert len(calls_log) == 3 and len(r["contexts"]) == 2

# short-term + long-term memory
assert len(rag.load_memory("s1")) == 2
assert rag.load_facts("u1") == ["prefers short answers"]
assert rag.load_facts(None) == []
rag.ask("again", "s2", "u1")
assert rag.load_facts("u1") == ["prefers short answers"]  # deduped across sessions

# bad plan -> ask everyone once, then stop
calls_log.clear()
rag.llm = lambda s, m, t=0: "not json" if s.startswith("Plan:") else "ok"
assert sorted(rag.ask("q", "s3")["sources"]) == ["docs/france.md", "wiki"]

# real MCP round-trip over stdio against the actual server subprocess (unconfigured servers return [])
assert asyncio.run(rag._call("local", "x")) == []
assert asyncio.run(rag._call("azure", "x")) == []

# --- pipeline: chunk ---
text = "word " * 2000
cs = vectors.chunk(text)
assert all(len(c) <= vectors.CHUNK for c in cs) and len(cs) > 5
assert cs[0][-50:] in cs[1]  # overlap: next chunk repeats the tail of the previous
assert vectors.chunk("") == [] and vectors.chunk("short") == ["short"]
assert "".join(c.split()[0] for c in cs) and len(vectors.chunk("x" * 5000)) >= 4  # no whitespace: hard split still terminates


# --- pipeline: ingest (local files) -> embed -> store -> retrieve, with a fake AWS ---
class FakeAws:
    def __init__(self):
        self.vecs = {}
        self.puts = 0

    def invoke_model(self, modelId, body):
        assert json.loads(body)["dimensions"] == 1024
        return {"body": io.BytesIO(json.dumps({"embedding": [0.1] * 1024}).encode())}

    def put_vectors(self, vectorBucketName, indexName, vectors):
        self.puts += 1
        assert len(vectors) <= 100
        self.vecs.update({v["key"]: v for v in vectors})

    def query_vectors(self, **kw):
        assert kw["topK"] == 4 and kw["returnMetadata"] and len(kw["queryVector"]["float32"]) == 1024
        return {"vectors": [{"key": k, "metadata": v["metadata"]} for k, v in self.vecs.items()][:4]}


fake = FakeAws()
vectors.aws = lambda name: fake
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_docs")
os.makedirs(d, exist_ok=True)
open(os.path.join(d, "a.md"), "w").write(" ".join(f"Fact {i} about Paris, the capital of France." for i in range(200)))
open(os.path.join(d, "skip.png"), "wb").write(b"x")
vectors.ensure_index = lambda: None
n = vectors.run_ingest(d)
assert n == len(fake.vecs) and n > 1 and all("a.md" in v["metadata"]["source"] for v in fake.vecs.values())
puts = fake.puts
vectors.run_ingest(d)  # re-ingest is idempotent: same keys
assert len(fake.vecs) == n and fake.puts == 2 * puts
hits = vectors.search("capital?")
assert hits and set(hits[0]) == {"text", "source"}
os.remove(os.path.join(d, "a.md"))
os.remove(os.path.join(d, "skip.png"))
os.rmdir(d)

# --- evaluate: hit rate + judged scores, aggregated, with threshold check ---
rag.llm = fake_llm
calls_log.clear()
rows = evaluate.evaluate([{"question": "capital?", "expected_source": "france"},
                          {"question": "other?", "expected_source": "nowhere"}])
assert [r["hit"] for r in rows] == [True, False] and rows[0]["faithfulness"] == 5
s = evaluate.summarize(rows)
assert s == {"hit": 0.5, "faithfulness": 5.0, "relevance": 4.0}

# --- evaluate.generate: questions come from sampled chunks of the user's own docs ---
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_docs2")
os.makedirs(d, exist_ok=True)
open(os.path.join(d, "b.md"), "w").write(" ".join(f"Item {i} describes thing number {i}." for i in range(300)))
rag.llm = lambda s, m, t=0: " What is item 5? "
out = os.path.join(d, "set.json")
cases = evaluate.generate(d, 3, out)
assert len(cases) == 3 and cases[0] == {"question": "What is item 5?", "expected_source": os.path.join(d, "b.md")}
assert json.load(open(out)) == cases
os.remove(out)
os.remove(os.path.join(d, "b.md"))
os.rmdir(d)

# --- handler ---
rag.llm = lambda s, m, t=0: "not json" if s.startswith("Plan:") else "ok"
assert handler.handler({"body": "{}"}, None)["statusCode"] == 400
assert handler.handler({"body": "[1]"}, None)["statusCode"] == 400
b64 = base64.b64encode(b'{"query": "hi", "user_id": "u2"}').decode()
res = json.loads(handler.handler({"body": b64, "isBase64Encoded": True}, None)["body"])
assert res["answer"] == "ok" and "contexts" not in res
rag.ask = lambda *a: 1 / 0
assert handler.handler({"body": '{"query": "hi"}'}, None)["statusCode"] == 500
print("ok")
