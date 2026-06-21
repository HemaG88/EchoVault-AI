"""
Central configuration for the RAG Knowledge Base.
Tweak these values to change models, chunking behavior, or storage paths.
"""

# --- Embedding model (turns text into vectors for FAISS) ---
# Small, fast, runs comfortably on CPU. 384-dim vectors.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Generation model (answers questions, summarizes, finds contradictions) ---
# Apache-2.0 licensed, no gated access needed, runs on CPU (slowly) or GPU (fast).
# Swap for "Qwen/Qwen2.5-0.5B-Instruct" for more speed / less quality,
# or "microsoft/Phi-3-mini-4k-instruct" for more quality / more RAM.
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# --- Chunking ---
CHUNK_SIZE = 500       # target words per chunk
CHUNK_OVERLAP = 75     # words of overlap between consecutive chunks

# --- Retrieval ---
TOP_K = 5              # chunks retrieved per query in normal chat

# --- Generation length ---
MAX_NEW_TOKENS = 256

# --- Storage paths ---
DATA_DIR = "data"
INDEX_PATH = f"{DATA_DIR}/index.faiss"
METADATA_PATH = f"{DATA_DIR}/metadata.pkl"
DOCS_DIR = f"{DATA_DIR}/documents"