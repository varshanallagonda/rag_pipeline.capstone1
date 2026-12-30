# Fast restart for Parts 3-6. No Docling, no Presidio, no parsing: the chunks are read from data/chunks.json.
# Needs: the light installs (see the notebook cell), your keys in Colab Secrets, and the working folder with data/chunks.json.
# Run:  %run -i resume.py
import json, os, re, time, warnings, logging
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cache, wraps
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
pd.set_option("display.width", 200, "display.max_colwidth", 90)

# ---- keys from Colab Secrets ----
from google.colab import userdata
def secret(name):
    try:
        return userdata.get(name)
    except Exception:
        return None
PINECONE_API_KEY = secret("PINECONE_API_KEY")
GEMINI_API_KEY = secret("GEMINI_API_KEY")
print("Pinecone key set:", bool(PINECONE_API_KEY), "| Gemini key set:", bool(GEMINI_API_KEY))
assert PINECONE_API_KEY, "PINECONE_API_KEY secret missing: add it in Colab Secrets and switch Notebook access on."

# ---- chunks ----
DATA = Path("data")
assert (DATA / "chunks.json").exists(), "data/chunks.json not found: are you in the project folder? (see the Drive cell)"
chunks = json.loads((DATA / "chunks.json").read_text())
by_id = {c["chunk_id"]: c for c in chunks}

# ---- embedder and Pinecone (connect only, nothing is uploaded) ----
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
INDEX = "rag-capstone"
index = Pinecone(api_key=PINECONE_API_KEY).Index(INDEX)
n_vectors = index.describe_index_stats().total_vector_count
assert n_vectors == len(chunks), f"Pinecone has {n_vectors} vectors but chunks.json has {len(chunks)}: run Part 2 of the notebook to rebuild the index."
print(f"{len(chunks)} chunks, {n_vectors} vectors in Pinecone")

STEPS = Path("experiments/steps.json")
saved = json.loads(STEPS.read_text()) if STEPS.exists() else {}
current_trace = ContextVar("current_trace", default=None)

def step(name):
    def wrap(fn):
        memo = saved.setdefault(name, {})
        @wraps(fn)
        def run(*args):
            key = json.dumps(args)
            if key not in memo:
                start = time.perf_counter()
                result = fn(*args)
                memo[key] = {"result": result, "seconds": round(time.perf_counter() - start, 3)}
            hit, trace = memo[key], current_trace.get()
            if trace is not None:
                trace.append({"step": name, "input": " ".join(str(args[0]).split())[:60], "seconds": hit["seconds"]})
            return hit["result"]
        return run
    return wrap

def save():
    STEPS.parent.mkdir(exist_ok=True)
    STEPS.write_text(json.dumps(saved))

from rank_bm25 import BM25Okapi

def passes(chunk, filter):
    return filter is None or chunk[filter[0]] == filter[1]

def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())

@cache
def bm25_index(filter):
    docs = [c for c in chunks if passes(c, filter)]
    return docs, BM25Okapi([tokenize(c["text"]) for c in docs])

@step("vector")
def vector_search(query, k, filter):
    q = embedder.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    pc_filter = {filter[0]: {"$eq": filter[1]}} if filter else None
    return [m.id for m in index.query(vector=q, top_k=k, filter=pc_filter).matches]

@step("bm25")
def bm25_search(query, k, filter):
    docs, bm25 = bm25_index(filter)
    scores = bm25.get_scores(tokenize(query))
    return [docs[i]["chunk_id"] for i in np.argsort(scores)[::-1][:k]]

def fuse(lists, k):
    scores = {}
    for ids in lists:
        for rank, id in enumerate(ids, 1):
            scores[id] = scores.get(id, 0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)[:k]

def search(query, retriever, k, filter=None):
    filter = tuple(filter) if filter else None
    if retriever == "vector":
        return vector_search(query, k, filter)
    if retriever == "bm25":
        return bm25_search(query, k, filter)
    return fuse([vector_search(query, k, filter), bm25_search(query, k, filter)], k)

from sentence_transformers import CrossEncoder

RERANKERS = {"minilm": "cross-encoder/ms-marco-MiniLM-L6-v2", "bge": "BAAI/bge-reranker-v2-m3"}

@cache
def reranker(name):
    return CrossEncoder(RERANKERS[name])

@step("rerank")
def rerank(query, ids, name):
    scores = reranker(name).predict([(query, by_id[i]["text"]) for i in ids])
    return [ids[i] for i in np.argsort(scores)[::-1]]

reranker("minilm")   # load it now, so the load time is not counted in the first rerank

@dataclass(frozen=True)
class Config:
    name: str
    retriever: str = "vector"       # vector | bm25 | hybrid
    rerank: str | None = None       # None | "minilm" | "bge"
    k: int = 4                      # chunks kept at the end
    fetch_k: int = 20               # candidates fetched when reranking
    filter: tuple | None = None     # None | ("year", 2017)

def retrieve(question, cfg):
    ids = search(question, cfg.retriever, cfg.fetch_k if cfg.rerank else cfg.k, cfg.filter)
    if cfg.rerank:
        ids = rerank(question, ids, cfg.rerank)[:cfg.k]
    return ids

BASELINE = Config("baseline")
HYBRID = replace(BASELINE, name="+hybrid", retriever="hybrid")
RERANK = replace(HYBRID, name="+reranker", rerank="minilm")
LADDER = [BASELINE, HYBRID, RERANK]

print("\nReady. Next:  %run -i part4_5.py   then   %run -i part6.py")
