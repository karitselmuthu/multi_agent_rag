"""RAG data pipeline on S3 Vectors: ingest -> chunk -> embed -> store, and retrieve.
Ingest:  python app/vectors.py <folder|file|s3://bucket/prefix>   (.txt .md .pdf)
"""
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import cache

BUCKET = os.environ.get("VECTOR_BUCKET", "")
INDEX = os.environ.get("VECTOR_INDEX", "docs")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "amazon.titan-embed-text-v2:0")
DIM = 1024
CHUNK, OVERLAP = 1500, 200  # chars (~375 tokens)
EXTS = (".txt", ".md", ".pdf")


@cache
def aws(name):
    import boto3
    return boto3.client(name)


# 1. Ingest: yield (source, text)
def _text(name, data):
    if name.lower().endswith(".pdf"):
        import io
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", "ignore")


def ingest(path):
    if path.startswith("s3://"):
        bucket, _, prefix = path[5:].partition("/")
        for page in aws("s3").get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for o in page.get("Contents", []):
                if o["Key"].lower().endswith(EXTS):
                    yield f"s3://{bucket}/{o['Key']}", _text(o["Key"], aws("s3").get_object(Bucket=bucket, Key=o["Key"])["Body"].read())
        return
    files = [path] if os.path.isfile(path) else [os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs]
    for f in sorted(files):
        if f.lower().endswith(EXTS):
            yield f, _text(f, open(f, "rb").read())


# 2. Chunk: fixed window with overlap, preferring to break on whitespace. ponytail: flattens newlines; use heading-aware splitting for structured docs
def chunk(text, size=CHUNK, overlap=OVERLAP):
    text = re.sub(r"\s+", " ", text).strip()
    out, i = [], 0
    while i < len(text):
        j = min(i + size, len(text))
        if j < len(text):
            k = text.rfind(" ", i + size // 2, j)
            j = k if k > 0 else j
        out.append(text[i:j])
        if j == len(text):
            break
        i = j - overlap  # size//2 > overlap, so i always advances
    return out


# 3. Embed: Titan Text v2 (normalized, so cosine == dot)
def embed(text):
    r = aws("bedrock-runtime").invoke_model(
        modelId=EMBED_MODEL, body=json.dumps({"inputText": text, "dimensions": DIM, "normalize": True}))
    return json.loads(r["body"].read())["embedding"]


# 4. Store: S3 Vectors; deterministic keys make re-ingest idempotent
def ensure_index():
    c = aws("s3vectors")
    for f, kw in ((c.create_vector_bucket, {}),
                  (c.create_index, {"indexName": INDEX, "dataType": "float32", "dimension": DIM, "distanceMetric": "cosine",
                                    "metadataConfiguration": {"nonFilterableMetadataKeys": ["text"]}})):
        try:
            f(vectorBucketName=BUCKET, **kw)
        except c.exceptions.ConflictException:
            pass  # already exists


def store(items):
    """items: [(source, chunk_text, embedding)]"""
    vecs = [{"key": hashlib.sha1(f"{s}\0{t}".encode(), usedforsecurity=False).hexdigest()[:16], "data": {"float32": e},
             "metadata": {"source": s, "text": t}} for s, t, e in items]
    for i in range(0, len(vecs), 100):
        aws("s3vectors").put_vectors(vectorBucketName=BUCKET, indexName=INDEX, vectors=vecs[i:i + 100])


# 5. Retrieve
def search(q, k=4):
    r = aws("s3vectors").query_vectors(vectorBucketName=BUCKET, indexName=INDEX, topK=k,
                                       queryVector={"float32": embed(q)}, returnMetadata=True)
    return [{"text": v["metadata"]["text"], "source": v["metadata"]["source"]} for v in r["vectors"]]


def run_ingest(path):
    ensure_index()
    n = 0
    for source, text in ingest(path):
        chunks = chunk(text)
        with ThreadPoolExecutor(8) as pool:
            store([(source, c, e) for c, e in zip(chunks, pool.map(embed, chunks))])
        n += len(chunks)
        print(f"{source}: {len(chunks)} chunks")
    return n


if __name__ == "__main__":
    if not BUCKET:
        sys.exit("set VECTOR_BUCKET")
    print("stored", run_ingest(sys.argv[1]), "chunks")
