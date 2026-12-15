# Multi-Agent RAG on AWS
**Languages:** [![Python 99.0%](https://img.shields.io/badge/Python-99.0%25-3776AB?style=flat-square)](https://github.com/karitselmuthu/multi_agent_rag/languages) [![Shell 1.0%](https://img.shields.io/badge/Shell-1.0%25-4EAA25?style=flat-square)](https://github.com/karitselmuthu/multi_agent_rag/languages)

query → aggregator (memory + ReAct planner) → MCP agents (local KB · web search · AWS · Azure) → Bedrock model → answer + sources

Lambda (Function URL, IAM auth) + Bedrock Converse + DynamoDB (short-term session memory + long-term per-user facts).
Agents are MCP clients; each tool lives in `app/servers.py` as a stdio MCP server (`python app/servers.py search`), reusable from any MCP client.

## RAG pipeline (7 steps, S3 Vectors: no always-on cost)
1. **Ingest** `.txt/.md/.pdf` from a folder or `s3://` prefix · 2. **Chunk** 1500 chars, 200 overlap · 3. **Embed** Titan Text v2 (1024-d)
4. **Store** S3 Vectors (idempotent re-ingest) · 5. **Retrieve** `local` MCP agent · 6. **Generate** Bedrock Claude · 7. **Evaluate** `evaluate.py`

    export VECTOR_BUCKET=multi-agent-rag-vectors AWS_REGION=us-east-1
    python app/vectors.py ./docs          # steps 1-4 (creates bucket + index on first run)
    python evaluate.py generate ./docs 20 # writes eval_set.json from YOUR docs (model writes a question per sampled chunk); spot-check it, add hand-written ones
    python evaluate.py                    # hit rate + faithfulness + relevance; exit 1 below threshold

Optional config (`--parameter-overrides`): `VectorBucket`/`VectorIndex` (must match the ingest bucket), `TavilyApiKey` (real web search; else Wikipedia), `AzureTenantId/ClientId/ClientSecret/SubscriptionId` (Azure agent; read-only Reader role).
Send `user_id` in the request body to enable long-term memory.

## Test (no AWS)
    python tests/test_rag.py

## Deploy
Prereqs: `brew install aws-sam-cli`, Bedrock model access enabled in your region.

Use a least-privilege IAM user, never root: policy scoped to this project's `multi-agent-rag-*` resources (stack, Lambda, table, roles, S3 Vectors bucket, Bedrock invoke).

    export AWS_PROFILE=rag AWS_REGION=us-east-1

    ./build.sh   # Linux wheels into build/, no Docker needed
    sam deploy --template-file template.yaml --stack-name multi-agent-rag --region us-east-1 \
      --capabilities CAPABILITY_IAM --resolve-s3 --parameter-overrides ModelId=<bedrock model/profile id>
    # optional: --parameter-overrides KnowledgeBaseId=XXXX ModelId=<bedrock id>

## Call (SigV4-signed)
    pip install awscurl
    awscurl --service lambda -X POST -d '{"query":"What S3 buckets do we have?"}' <Url output>

Send the returned `session_id` back to continue a conversation.

Every response includes `usage` (real Bedrock tokens + estimated USD); the same line is logged to CloudWatch as `{"usage": ...}`.
Prices default to Nova Lite list prices; override with `PRICE_IN` / `PRICE_OUT` (USD per 1M tokens) when changing `ModelId`.

## Local, real Bedrock
    python main.py "your question"
