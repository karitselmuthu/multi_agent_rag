"""MCP servers (stdio), one tool each: query(q) -> JSON list of {text, source}.
Run one: python servers.py local|search|cloud|azure   (also usable from any MCP client)
"""
import json
import os
import sys
import urllib.parse
import urllib.request


def _http(url, data=None, headers=None):
    if not url.startswith("https://"):
        raise ValueError("only https URLs are allowed")
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "multi-agent-rag/0.2", **(headers or {})})
    with urllib.request.urlopen(req, timeout=15) as resp:  # nosec B310
        return json.load(resp)


def local(q):
    """Private documents (semantic search over the S3 Vectors index)."""
    import vectors
    return vectors.search(q) if vectors.BUCKET else []


def search(q):
    """Public web search (Tavily when TAVILY_API_KEY is set, else Wikipedia)."""
    key = os.environ.get("TAVILY_API_KEY")
    if key:
        r = _http("https://api.tavily.com/search",
                  json.dumps({"query": q, "max_results": 4}).encode(),
                  {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        return [{"text": h["content"], "source": h["url"]} for h in r["results"]]
    r = _http("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
        {"action": "query", "list": "search", "srsearch": q, "format": "json", "srlimit": 3}))
    return [{"text": h["snippet"], "source": f"https://en.wikipedia.org/?curid={h['pageid']}"}
            for h in r["query"]["search"]]


def cloud(q):
    """Read-only view of this AWS account (S3 buckets, Lambda functions)."""
    import boto3
    buckets = [b["Name"] for b in boto3.client("s3").list_buckets()["Buckets"]]
    fns = [f["FunctionName"] for f in boto3.client("lambda").list_functions()["Functions"]]
    return [{"text": f"AWS S3 buckets: {buckets}\nAWS Lambda functions: {fns}", "source": "aws-account"}]


def azure(q):
    """Read-only view of an Azure subscription's resources (service principal from env)."""
    e = os.environ
    if not all(e.get(k) for k in ("AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET", "AZURE_SUBSCRIPTION_ID")):
        return []
    tok = _http(f"https://login.microsoftonline.com/{e['AZURE_TENANT_ID']}/oauth2/v2.0/token",
                urllib.parse.urlencode({"grant_type": "client_credentials", "client_id": e["AZURE_CLIENT_ID"],
                                        "client_secret": e["AZURE_CLIENT_SECRET"],
                                        "scope": "https://management.azure.com/.default"}).encode())["access_token"]
    res = _http(f"https://management.azure.com/subscriptions/{e['AZURE_SUBSCRIPTION_ID']}/resources?api-version=2021-04-01",
                headers={"Authorization": f"Bearer {tok}"})["value"][:50]  # ponytail: first page only
    return [{"text": "Azure resources: " + "; ".join(f"{r['name']} ({r['type']})" for r in res), "source": "azure-subscription"}]


TOOLS = {"local": local, "search": search, "cloud": cloud, "azure": azure}

if __name__ == "__main__":
    from mcp.server.fastmcp import FastMCP
    name = sys.argv[1]
    fn = TOOLS[name]
    app = FastMCP(name)

    @app.tool(name="query", description=fn.__doc__)
    def query(q: str) -> str:
        return json.dumps(fn(q))

    app.run()  # stdio
