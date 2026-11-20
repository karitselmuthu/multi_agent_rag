import base64
import json
import uuid

import rag


def _id(v):
    return v if isinstance(v, str) and 0 < len(v) <= 128 else None


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Multi-Agent RAG</title>
<style>body{font:16px system-ui;max-width:760px;margin:0 auto;padding:16px;display:flex;flex-direction:column;height:100vh;box-sizing:border-box}
#log{flex:1;overflow:auto}.m{margin:8px 0;padding:10px 12px;border-radius:10px;white-space:pre-wrap}
.u{background:#e8f0fe;margin-left:15%}.a{background:#f1f3f4;margin-right:15%}.s{font-size:12px;color:#555;margin-top:6px}
form{display:flex;gap:8px}input{flex:1;padding:10px;font:inherit}button{padding:10px 16px;font:inherit}</style>
<h2>Multi-Agent RAG</h2><div id=log></div>
<form id=f><input id=q placeholder="Ask a question" autofocus autocomplete=off><button>Send</button></form>
<script>
let sid;const log=document.getElementById('log');
function add(c,t,extra){const d=document.createElement('div');d.className='m '+c;d.textContent=t;
if(extra){const e=document.createElement('div');e.className='s';e.textContent=extra;d.appendChild(e)}
log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
f.onsubmit=async e=>{e.preventDefault();const t=q.value.trim();if(!t)return;q.value='';add('u',t);const w=add('a','Thinking...');
try{const r=await fetch(location.pathname,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({query:t,session_id:sid})});
const j=await r.json();if(!r.ok){w.textContent='Error: '+(j.error||r.status);return}
sid=j.session_id;w.textContent=j.answer;const x=document.createElement('div');x.className='s';
x.textContent='Sources: '+(j.sources||[]).join(', ')+(j.usage?' | cost $'+j.usage.cost_usd:'');w.appendChild(x)}
catch(err){w.textContent='Error: '+err}};
</script>"""


def handler(event, context):
    if event.get("requestContext", {}).get("http", {}).get("method") == "GET":
        return {"statusCode": 200, "headers": {"content-type": "text/html; charset=utf-8"}, "body": PAGE}
    raw = event.get("body") or "{}"
    try:
        body = json.loads(base64.b64decode(raw) if event.get("isBase64Encoded") else raw)
        if not isinstance(body, dict):
            raise ValueError
    except ValueError:
        body = {}
    q = body.get("query")
    if not isinstance(q, str) or not q.strip():
        return _resp(400, {"error": "query (string) required"})
    sid = _id(body.get("session_id")) or str(uuid.uuid4())
    try:
        res = rag.ask(q.strip(), sid, _id(body.get("user_id")))  # user_id enables long-term memory
        res.pop("contexts", None)  # internal (evaluation) only
        return _resp(200, res)
    except Exception as e:  # Bedrock/DynamoDB failure: JSON 500, details only in logs
        print(f"ask failed: {e!r}")
        return _resp(500, {"error": "internal error"})


def _resp(code, obj):
    return {"statusCode": code, "headers": {"content-type": "application/json"}, "body": json.dumps(obj)}
