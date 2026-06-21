"""
Document ingestion: extract raw text from PDFs/txt/md files and split it
into overlapping, sentence-aware chunks ready for embedding.
"""

import os
import re
from pypdf import PdfReader


def split_into_sentences(text):
    """Lightweight sentence splitter (no NLTK dependency needed)."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'])', text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text, chunk_size=500, overlap=75):
    """
    Groups sentences into chunks of ~chunk_size words, keeping ~overlap
    words of context from the end of one chunk at the start of the next.
    This avoids cutting sentences in half and preserves context across
    chunk boundaries (important for retrieval quality).
    """
    sentences = split_into_sentences(text)
    if not sentences:
        return []

    chunks = []
    current, current_len = [], 0

    for sent in sentences:
        sent_len = len(sent.split())
        if current_len + sent_len > chunk_size and current:
            chunks.append(" ".join(current))
            # carry the tail of the previous chunk forward as overlap
            overlap_sents, overlap_words = [], 0
            for s in reversed(current):
                overlap_sents.insert(0, s)
                overlap_words += len(s.split())
                if overlap_words >= overlap:
                    break
            current, current_len = overlap_sents, overlap_words
        current.append(sent)
        current_len += sent_len

    if current:
        chunks.append(" ".join(current))
    return chunks


def extract_pages_from_pdf(path):
    """Returns [(page_number, page_text), ...], skipping blank pages."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i + 1, text))
    return pages


def process_document(path, doc_name, chunk_size=500, overlap=75):
    """
    Reads a file (.pdf, .txt, .md) and returns a list of chunk records:
    {doc_name, chunk_id, text, page}
    PDFs are chunked per-page so each chunk keeps an accurate page number
    for citations; plain text files don't have pages, so page=None.
    """
    ext = os.path.splitext(path)[1].lower()
    records = []
    chunk_id = 0

    if ext == ".pdf":
        for page_num, page_text in extract_pages_from_pdf(path):
            for chunk in chunk_text(page_text, chunk_size, overlap):
                records.append({
                    "doc_name": doc_name,
                    "chunk_id": f"{doc_name}_{chunk_id}",
                    "text": chunk,
                    "page": page_num,
                })
                chunk_id += 1
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        for chunk in chunk_text(text, chunk_size, overlap):
            records.append({
                "doc_name": doc_name,
                "chunk_id": f"{doc_name}_{chunk_id}",
                "text": chunk,
                "page": None,
            })
            chunk_id += 1

    return records