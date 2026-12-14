"""Idempotent Weaviate Cloud collection setup for symmetric hybrid RAG."""

from __future__ import annotations

import os
from pathlib import Path

import weaviate
from dotenv import load_dotenv
from weaviate.classes.config import Configure, DataType, Property, VectorDistances
from weaviate.classes.init import Auth


def ensure_collection() -> None:
    """Create the Weaviate KnowledgeChunk collection if it does not already exist."""
    root_env = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(root_env)

    weaviate_url = os.environ["WEAVIATE_URL"].strip()
    weaviate_api_key = os.environ["WEAVIATE_API_KEY"].strip()
    collection_name = os.getenv("WEAVIATE_COLLECTION", "KnowledgeChunk").strip()

    with weaviate.connect_to_weaviate_cloud(
        cluster_url=weaviate_url,
        auth_credentials=Auth.api_key(weaviate_api_key),
    ) as client:
        if client.collections.exists(collection_name):
            print(f"Collection '{collection_name}' already exists.")
            return

        client.collections.create(
            name=collection_name,
            vectorizer_config=Configure.Vectorizer.none(),
            vector_index_config=Configure.VectorIndex.hnsw(
                distance_metric=VectorDistances.COSINE
            ),
            properties=[
                Property(name="document_id", data_type=DataType.TEXT),
                Property(name="chunk_id", data_type=DataType.TEXT),
                Property(name="chunk_index", data_type=DataType.INT),
                Property(name="title", data_type=DataType.TEXT),
                Property(name="source_uri", data_type=DataType.TEXT),
                Property(name="content", data_type=DataType.TEXT),
                Property(name="status", data_type=DataType.TEXT),
                Property(name="tenant_id", data_type=DataType.TEXT),
                Property(name="embedding_model", data_type=DataType.TEXT),
            ],
        )
        print(f"Created Weaviate collection '{collection_name}'.")


if __name__ == "__main__":
    ensure_collection()
