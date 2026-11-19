"""Multi-agent RAG.
Aggregator (memory + ReAct planner + dispatch + evidence merge) -> MCP agents (parallel) -> generative model -> answer + sources.
"""
import asyncio
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache

MODEL_ID = os.environ.get("MODEL_ID", "us.amazon.nova-lite-v1:0")
PRICE_IN = float(os.environ.get("PRICE_IN", "0.06"))    # USD per 1M input tokens (Nova Lite list price; verify)
PRICE_OUT = float(os.environ.get("PRICE_OUT", "0.24"))  # USD per 1M output tokens
USAGE = {"in": 0, "out": 0}  # tokens for the current ask(). ponytail: process-global, one ask at a time (true per Lambda instance); embeddings not counted (~$0)
VECTOR_BUCKET = os.environ.get("VECTOR_BUCKET", "")  # S3 Vectors bucket for the "local" agent (see vectors.py)
TABLE = os.environ.get("TABLE", "")  # DynamoDB table for memory; empty = in-process (local dev)
MAX_TURNS = 10      # short-term memory: last N exchanges per session
MAX_FACTS = 50      # long-term memory: durable facts per user
MAX_STEPS = 3       # ReAct iterations
MAX_EVIDENCE = 12
SERVERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "servers.py")


@cache
def aws(name):
    import boto3  # lazy: keeps tests/local import free of boto3
    return boto3.client(name)


def llm(system, messages, max_tokens=1500):
    r = aws("bedrock-runtime").converse(
        modelId=MODEL_ID,
        system=[{"text": system}],
        messages=messages,
        inferenceConfig={"maxTokens": max_tokens},
    )
    USAGE["in"] += r["usage"]["inputTokens"]
    USAGE["out"] += r["usage"]["outputTokens"]
    return r["output"]["message"]["content"][0]["text"]


def cost(tokens_in, tokens_out):
    return round((tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6, 6)


def user(text):
    return {"role": "user", "content": [{"text": text}]}


def parse_json(out):
    return json.loads(out[out.index("{"): out.rindex("}") + 1])


# ---- Memory: short-term (turns per session) and long-term (facts per user), one DynamoDB table ----
_local_mem = {}


def _get(key):
    if not TABLE:
        return _local_mem.get(key, [])
    item = aws("dynamodb").get_item(TableName=TABLE, Key={"sid": {"S": key}}).get("Item")
    return json.loads(item["data"]["S"]) if item else []


def _put(key, value, ttl_days=None):
    if not TABLE:
        _local_mem[key] = value
        return
    item = {"sid": {"S": key}, "data": {"S": json.dumps(value)}}
    if ttl_days:
        item["ttl"] = {"N": str(int(time.time()) + ttl_days * 86400)}
    aws("dynamodb").put_item(TableName=TABLE, Item=item)


def load_memory(sid):
    return _get(f"st#{sid}")


def save_memory(sid, turns):
    _put(f"st#{sid}", turns[-MAX_TURNS * 2:], 30)


def load_facts(uid):
    return _get(f"lt#{uid}") if uid else []


def learn(uid, q, answer, facts):
    """Long-term memory: keep durable user facts/preferences. ponytail: facts are listed, not vector-searched; add embeddings past ~50 facts."""
    if not uid:
        return
    try:
        out = llm('Extract durable facts or preferences about the user worth remembering across sessions. '
                  'JSON only: {"facts": ["..."]}. Use [] if none.',
                  [user(f"Known facts: {facts}\nUser: {q}\nAssistant: {answer}")], 300)
        new = [f for f in parse_json(out)["facts"] if isinstance(f, str)]
    except (ValueError, KeyError, TypeError):
        return
    _put(f"lt#{uid}", list(dict.fromkeys(facts + new))[-MAX_FACTS:])


# ---- Agents: MCP clients. Each spawns its stdio server (servers.py) and calls its `query` tool -> [{"text","source",...}] ----
async def _call(name, q):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=sys.executable, args=[SERVERS, name], env=dict(os.environ))
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        res = await s.call_tool("query", {"q": q})
        if res.isError:
            raise RuntimeError(res.content[0].text)
        return json.loads(res.content[0].text)


def mcp_agent(name):
    # ponytail: one subprocess per call (~1s); keep sessions open or run servers remotely if latency matters
    return lambda q: asyncio.run(_call(name, q))


DESC = {
    "local": "private documents (vector store)",
    "search": "public web",
    "cloud": "our AWS resources",
    "azure": "our Azure resources",
}
AGENTS = {n: mcp_agent(n) for n in DESC
          if n != "local" or VECTOR_BUCKET
          if n != "azure" or os.environ.get("AZURE_SUBSCRIPTION_ID")}


def run_agent(name, sub_q):
    try:
        return AGENTS[name](sub_q)
    except Exception as e:  # one failing specialist must not kill the answer
        print(f"agent {name} failed: {e!r}")
        return []


# ---- Planning: ReAct (thought -> act -> observe), reasoning stated before each action ----
def plan_step(q, history, evidence, facts):
    agents = "; ".join(f"{k} ({DESC.get(k, k)})" for k in AGENTS)
    system = (f"Plan: you are the planner of a multi-agent RAG system. Agents: {agents}. "
              "Think step by step, then choose agents to call with focused sub-queries to gather missing evidence. "
              'Reply JSON only: {"thought": "...", "calls": {"<agent>": "<sub-query>"}}. '
              'Use "calls": {} when the evidence already suffices.')
    out = llm(system, history + [user(f"Known about user: {facts}\nQuestion: {q}\nEvidence so far:\n{fmt(evidence) or '(none)'}")], 400)
    return parse_json(out)["calls"]


def fmt(evidence):
    return "\n\n".join(f"[{i}] ({e['source']}) {e['text']}" for i, e in enumerate(evidence, 1))


# ---- Aggregator: owns memory, planning, dispatch, evidence merge; hands merged evidence to the generative model ----
def merge(evidence):
    seen, out = set(), []
    for e in evidence:
        k = (e["source"], e["text"])
        if k not in seen:
            seen.add(k)
            out.append(e)
    return out[:MAX_EVIDENCE]


def ask(q, sid, uid=None):
    USAGE.update({"in": 0, "out": 0})
    history, facts = load_memory(sid), load_facts(uid)
    evidence, done = [], set()
    for step in range(MAX_STEPS):
        try:
            calls = plan_step(q, history, evidence, facts)
            if not isinstance(calls, dict):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            calls = {k: q for k in AGENTS} if step == 0 else {}  # bad plan: ask everyone once
        calls = {k: v for k, v in calls.items() if k in AGENTS and isinstance(v, str) and (k, v) not in done}
        if not calls:
            break
        done.update(calls.items())
        with ThreadPoolExecutor(len(calls)) as pool:
            evidence += [e for r in pool.map(lambda kv: run_agent(*kv), calls.items()) for e in r]
    evidence = merge(evidence)
    answer = llm(
        "Answer using only the numbered context; cite sources like [1]. "
        f"Say so if the context is insufficient. Known about user (for personalisation, not evidence): {facts}",
        history + [user(f"Context:\n{fmt(evidence) or '(none)'}\n\nQuestion: {q}")],
    )
    save_memory(sid, history + [user(q), {"role": "assistant", "content": [{"text": answer}]}])
    learn(uid, q, answer, facts)
    usage = {"model": MODEL_ID, "input_tokens": USAGE["in"], "output_tokens": USAGE["out"], "cost_usd": cost(USAGE["in"], USAGE["out"])}
    print(json.dumps({"usage": usage}))  # one line per question -> CloudWatch Logs
    return {"session_id": sid, "answer": answer, "sources": [e["source"] for e in evidence], "usage": usage,
            "contexts": [e["text"] for e in evidence]}  # contexts: for evaluate.py; handler strips it
