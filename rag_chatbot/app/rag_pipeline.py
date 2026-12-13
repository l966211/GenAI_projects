"""
Phase 2 — RAG Indexing Pipeline
Chunks articles, embeds them, and stores in ChromaDB with metadata.

Why this RAG approach:
  - ChromaDB: runs fully local (inside Docker), no API key needed for the vector store
  - Sentence-level chunking with overlap: preserves context across chunk boundaries
  - Metadata filtering: enables date-range queries directly at retrieval time
  - OpenAI embeddings (or sentence-transformers for free option): high quality semantic search
"""

import os
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions
from langchain.text_splitter import RecursiveCharacterTextSplitter
from tqdm import tqdm

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma_db")
COLLECTION_NAME = "rag_articles"

# Chunking
CHUNK_SIZE = 512        # tokens approx (characters / 4)
CHUNK_OVERLAP = 64

# Embedding model — switch between OpenAI and free local model
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai")  # "openai" or "local"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


# ---------------------------------------------------------------------------
# Embedding function factory
# ---------------------------------------------------------------------------

def get_embedding_function():
    if EMBEDDING_PROVIDER == "openai" and OPENAI_API_KEY:
        log.info("Using OpenAI embeddings (text-embedding-3-small)")
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=OPENAI_API_KEY,
            model_name="text-embedding-3-small",
        )
    else:
        log.info("Using local HuggingFace embeddings (all-MiniLM-L6-v2) — free, no API key needed")
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )


# ---------------------------------------------------------------------------
# ChromaDB client
# ---------------------------------------------------------------------------

def get_chroma_collection(reset: bool = False):
    Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = get_embedding_function()

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            log.info("Deleted existing collection '%s'", COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},  # cosine similarity
    )
    return collection


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split article body into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size * 4,   # chars (approx 4 chars / token)
        chunk_overlap=overlap * 4,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text)


def date_to_timestamp(date_str: str) -> int:
    """Convert 'YYYY-MM-DD' to Unix timestamp for ChromaDB filtering."""
    if not date_str:
        return 0
    try:
        return int(datetime.strptime(date_str[:10], "%Y-%m-%d").timestamp())
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def build_index(csv_path: str, reset: bool = False) -> int:
    """
    Read scraped CSV, chunk every article, embed and store in ChromaDB.
    Returns the number of chunks indexed.
    """
    log.info("Loading articles from %s", csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    required_cols = {"title", "industry", "body_text", "published_date", "url"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")

    df = df.dropna(subset=["body_text"])
    df["body_text"] = df["body_text"].astype(str)
    df = df[df["body_text"].str.len() > 100]

    log.info("Indexing %d articles …", len(df))
    collection = get_chroma_collection(reset=reset)

    total_chunks = 0
    batch_docs, batch_ids, batch_metas = [], [], []
    BATCH_SIZE = 100

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Indexing"):
        chunks = chunk_text(str(row["body_text"]))
        ts = date_to_timestamp(str(row.get("published_date", "")))

        for i, chunk in enumerate(chunks):
            chunk_id = f"{abs(hash(row['url']))}-{i}"
            metadata = {
                "title":          str(row.get("title", ""))[:500],
                "industry":       str(row.get("industry", "Unknown")),
                "url":            str(row.get("url", "")),
                "published_date": str(row.get("published_date", "")),
                "timestamp":      ts,
                "chunk_index":    i,
                "total_chunks":   len(chunks),
            }
            batch_docs.append(chunk)
            batch_ids.append(chunk_id)
            batch_metas.append(metadata)

            if len(batch_docs) >= BATCH_SIZE:
                collection.upsert(documents=batch_docs, ids=batch_ids, metadatas=batch_metas)
                total_chunks += len(batch_docs)
                batch_docs, batch_ids, batch_metas = [], [], []

    # Flush remaining
    if batch_docs:
        collection.upsert(documents=batch_docs, ids=batch_ids, metadatas=batch_metas)
        total_chunks += len(batch_docs)

    log.info("Indexed %d chunks from %d articles into ChromaDB", total_chunks, len(df))
    return total_chunks


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    n_results: int = 5,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    industry_filter: Optional[str] = None,
) -> list[dict]:
    """
    Retrieve the top-k most relevant chunks for a query.

    Applies optional metadata filters:
      - date_from / date_to  : restrict to articles published in the range
      - industry_filter       : restrict to a specific industry tag
    """
    collection = get_chroma_collection()

    where_clauses = []

    if date_from:
        ts_from = date_to_timestamp(date_from)
        if ts_from:
            where_clauses.append({"timestamp": {"$gte": ts_from}})

    if date_to:
        ts_to = date_to_timestamp(date_to)
        if ts_to:
            where_clauses.append({"timestamp": {"$lte": ts_to}})

    if industry_filter and industry_filter.lower() != "all":
        where_clauses.append({"industry": {"$eq": industry_filter}})

    where = None
    if len(where_clauses) == 1:
        where = where_clauses[0]
    elif len(where_clauses) > 1:
        where = {"$and": where_clauses}

    try:
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        log.warning("Query with filters failed (%s), retrying without filters", e)
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "content":        doc,
            "title":          meta.get("title", ""),
            "industry":       meta.get("industry", ""),
            "url":            meta.get("url", ""),
            "published_date": meta.get("published_date", ""),
            "relevance_score": round(1 - dist, 4),  # cosine: closer to 1 = more relevant
        })

    # Sort by relevance descending
    chunks.sort(key=lambda x: x["relevance_score"], reverse=True)
    return chunks


def get_collection_stats() -> dict:
    """Return basic stats about what's been indexed."""
    collection = get_chroma_collection()
    count = collection.count()
    return {"total_chunks": count, "collection": COLLECTION_NAME, "path": CHROMA_PATH}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv",   default="data/scraped_articles.csv")
    ap.add_argument("--reset", action="store_true", help="Wipe existing index and rebuild")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO)
    n = build_index(args.csv, reset=args.reset)
    print(f"✅  Indexed {n} chunks")
