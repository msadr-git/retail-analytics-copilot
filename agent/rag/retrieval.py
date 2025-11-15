import os
import re
import json
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class DocumentChunk:
    """Represents a retrievable text chunk with metadata."""

    def __init__(self, chunk_id: str, source: str, content: str):
        self.chunk_id = chunk_id
        self.source = source
        self.content = content


class LocalRetriever:
    """
    Simple TF-IDF based document retriever for RAG.
    Loads and chunks local Markdown documents for search.
    """

    def __init__(self, docs_dir: str = "docs", chunk_size: int = 1200):
        self.docs_dir = docs_dir
        self.chunk_size = chunk_size
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.chunks: List[DocumentChunk] = []
        self.matrix = None

    def load_docs(self):
        """Read all markdown files and split into manageable chunks."""
        print(f" Loading documents from {self.docs_dir} ...")
        for fname in os.listdir(self.docs_dir):
            if not fname.endswith(".md"):
                continue
            with open(os.path.join(self.docs_dir, fname), "r", encoding="utf-8") as f:
                text = f.read()
            # Break on blank lines or markdown headings so each chunk reads naturally.
            raw_chunks = re.split(r"\n\s*\n|^#+", text)
            for i, chunk in enumerate(raw_chunks):
                cleaned = chunk.strip()
                if len(cleaned) < 20:
                    continue
                chunk_id = f"{fname.replace('.md','')}::chunk{i}"
                self.chunks.append(DocumentChunk(chunk_id, fname, cleaned))
        print(f" Loaded {len(self.chunks)} text chunks.")

    def build_index(self):
        """Compute TF-IDF vectors for all chunks."""
        docs = [c.content for c in self.chunks]
        self.matrix = self.vectorizer.fit_transform(docs)
        print(" TF-IDF index built.")

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Return top_k relevant chunks for a query."""
        if self.matrix is None:
            raise RuntimeError("You must call build_index() before retrieval.")
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.matrix)[0]
        ranked = sorted(
            zip(self.chunks, sims), key=lambda x: x[1], reverse=True
        )[:top_k]
        return [
            {
                "chunk_id": c.chunk_id,
                "source": c.source,
                "content": c.content,
                "score": float(score),
            }
            for c, score in ranked
        ]

    def save_index(self, path: str = "docs/index.json"):
        """Optional: save retriever index for quick reload."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump([c.__dict__ for c in self.chunks], f, indent=2)

    def load_index(self, path: str = "docs/index.json"):
        """Optional: reload saved index."""
        with open(path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        self.chunks = [DocumentChunk(**c) for c in chunks]
        self.build_index()


if __name__ == "__main__":
    retriever = LocalRetriever(docs_dir="docs")
    retriever.load_docs()
    retriever.build_index()
    results = retriever.retrieve("return policy for beverages", top_k=2)
    print(json.dumps(results, indent=2))
