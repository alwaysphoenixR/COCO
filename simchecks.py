"""
compare_from_qdrant.py
----------------------
Compare embedding performance between MiniLM and BGE models
by retrieving text chunks from their Qdrant collections.

Make sure you already have two collections in Qdrant:
- "minilm_collection"  → built using MiniLM embeddings
- "bge_collection"     → built using BGE embeddings
"""

import time
import numpy as np
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

# ---- Step 1: Define your test queries ----
queries = [
    "tell me about Setting up SSH Keys and its commands",
    "how to do Deploying Node.js to Heroku",
    "mongodb and promises",
]

# ---- Step 2: Define model ↔ collection mapping ----
# keys = model names from Hugging Face
# values = corresponding Qdrant collection names
models = {
    "sentence-transformers/all-MiniLM-L6-v2": "minilm",
    "BAAI/bge-large-en-v1.5": "bgelarge",
}

# ---- Step 3: Loop through each model ----
for model_name, collection_name in models.items():
    print(f"\n🚀 Testing retrieval from Qdrant collection: {collection_name}")
    print(f"🧠 Using embedding model: {model_name}")

    # Initialize embedder
    embedder = HuggingFaceEmbeddings(model_name=model_name)

    # Connect to existing Qdrant collection
    vector_db = QdrantVectorStore.from_existing_collection(
        embedding=embedder,
        url="http://localhost:6333",   # your local Qdrant Docker
        collection_name=collection_name,
    )

    # ---- Step 4: Query the vector store ----
    start = time.time()
    for query in queries:
        print(f"\n🔍 Query: {query}")
        # Retrieve top-3 most relevant chunks
        results = vector_db.similarity_search(query, k=3)
        for i, doc in enumerate(results, start=1):
            print(f"{i}. {doc.page_content[:200]}...")  # show snippet of each chunk
        print("-" * 60)
    end = time.time()
    print(f"⏱️ Total retrieval time: {end - start:.2f}s")
    print("=" * 80)
