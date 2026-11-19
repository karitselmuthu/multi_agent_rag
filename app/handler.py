import base64
import json
import uuid

import rag


def _id(v):
    return v if isinstance(v, str) and 0 < len(v) <= 128 else None


def handler(event, context):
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
