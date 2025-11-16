# """
# test_chunk_sizes.py
# --------------------
# Test different chunk sizes for your PDF text using RecursiveCharacterTextSplitter.

# This script:
# 1. Loads your PDF
# 2. Extracts all text
# 3. Tests multiple chunk_size values
# 4. Prints how many chunks are created for each
# 5. Optionally shows a few sample chunks to inspect manually
# """

# from pathlib import Path
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_qdrant import QdrantVectorStore

# # ---- Step 1: Load PDF ----
# pdf_path = Path(__file__).parent / "nodejs_sample.pdf"
# if not pdf_path.exists():
#     raise FileNotFoundError(f"❌ PDF not found: {pdf_path}")

# print(f"📄 Loading PDF: {pdf_path.name}")
# loader = PyPDFLoader(str(pdf_path))
# docs = loader.load()

# # Combine all pages into one big text string
# text = "\n".join([doc.page_content for doc in docs])
# print(f"✅ Loaded PDF with total length = {len(text)} characters\n")


# # ---- Step 2: Try different chunk sizes ----
# # for size in [800, 1000, 1200, 1500]:
# splitter = RecursiveCharacterTextSplitter(
#         chunk_size=1200,
#         chunk_overlap=150,
#         separators=["\n\n", "\n", ".", " ", ""],
#     )

# chunks = splitter.split_text(text)
#     # print(f"📏 Chunk size = {size} chars → Created {len(chunks)} chunks")

#     # # Optional: print a sample of chunks to inspect manually
#     # print(f"--- Preview for chunk size {size} ---")
#     # for i, c in enumerate(chunks[:5]):  # print first 2 chunks
#     #     print(f"\n🔹 Chunk {i+1} (len={len(c)}):\n")
#     #     print(c[:500], "...\n")  # truncate to 500 chars
#     # print("-" * 80)
# model_name = "sentence-transformers/all-MiniLM-L6-v2"
# embeddings = HuggingFaceEmbeddings(model_name=model_name)

# # ---- Create / connect to Qdrant vector store ----
# vector_store = QdrantVectorStore.from_documents(
#     documents=chunks,
#     embedding=embeddings,
#     url="http://localhost:6333",   # your local Qdrant Docker
#     collection_name="minilm",
# )

# print("✅ INDEXING DONE with Hugging Face embeddings.")





from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv
import os

# ---- Load environment variables (optional) ----
load_dotenv()

# ---- Load PDF ----
pdf_path = Path(__file__).parent / "nodejs_sample.pdf"
loader = PyPDFLoader(pdf_path)
docs = loader.load()

# ---- Split into smaller text chunks ----
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=150,
)
chunks = text_splitter.split_documents(docs)

# ---- Initialize Hugging Face Sentence Transformer model ----
# Choose a small, fast, high-quality model (can run on CPU)
# model_name = "sentence-transformers/all-MiniLM-L6-v2"
model_name = "BAAI/bge-large-en-v1.5"
embeddings = HuggingFaceEmbeddings(model_name=model_name)

# ---- Create / connect to Qdrant vector store ----
vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    url="http://localhost:6333",   # your local Qdrant Docker
    collection_name="bgelarge",
)

print("✅ INDEXING DONE with Hugging Face embeddings.")


