from __future__ import annotations
import json
import os
import numpy as np
import faiss
import pandas as pd
from datasets import load_dataset

from evaluation.reference_bank import ReferenceBank
from core.style_metrics import _get_embed_model  # Reuse our embedding singleton

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

class RAGReferenceBank(ReferenceBank):
    """
    Empirically grounded version of ReferenceBank.
    Instead of hardcoded definitions, it uses RAG (Retrieval-Augmented Generation)
    to dynamically retrieve the most factually relevant paragraph from an
    OpenStax textbook JSON dump.
    """
    
    def __init__(self):
        super().__init__()
        self.embed_model = _get_embed_model()
        self.index = None
        self.openstax_chunks = self._load_openstax_data()
        
        if self.openstax_chunks:
            self._build_faiss_index()

    def _load_openstax_data(self) -> list[dict]:
        # Try full parquet dataset first, fallback to JSON subset
        parquet_path = os.path.join(DATA_DIR, "openstax_full.parquet")
        json_path = os.path.join(DATA_DIR, "openstax_subset.json")
        
        try:
            if os.path.exists(parquet_path):
                # Memory map massive parquet files to prevent OOM
                ds = load_dataset("parquet", data_files=parquet_path, split="train")
                return ds.to_list()
            elif os.path.exists(json_path):
                with open(json_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            else:
                raise FileNotFoundError("OpenStax data missing.")
        except Exception as e:
            print(f"CRITICAL: Could not load OpenStax dataset: {e}")
            raise RuntimeError("Missing OpenStax dataset.") from e

    def _build_faiss_index(self):
        """Pre-computes embeddings and builds a FAISS index for ultra-fast retrieval."""
        texts = [chunk["text"] for chunk in self.openstax_chunks]
        embeddings = self.embed_model.encode(texts, normalize_embeddings=True)
        
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension) # Inner Product == Cosine Sim when normalized
        self.index.add(embeddings)

    def lookup(self, topic: str = "", query: str = "", threshold: float = 0.4) -> str:
        """
        Retrieves the most semantically relevant textbook chunk for the query.
        Falls back to the hardcoded ReferenceBank if RAG fails.
        """
        if not self.openstax_chunks or self.index is None:
            return super().lookup(topic=topic, query=query, threshold=threshold)
            
        # Combine topic and query for richer semantic search
        search_text = f"{topic} {query}".strip() if topic else query
        
        # Embed the query (normalized for cosine similarity)
        query_emb = self.embed_model.encode([search_text], normalize_embeddings=True)
        
        # FAISS search
        similarities, indices = self.index.search(query_emb, 1)
        
        best_idx = indices[0][0]
        best_score = similarities[0][0]
        
        # Set a retrieval threshold (e.g., 0.3)
        if best_score < 0.3:
            return super().lookup(topic=topic, query=query, threshold=threshold)
            
        best_chunk = self.openstax_chunks[best_idx]
        return f"[Source: {best_chunk['source']}]\n{best_chunk['text']}"
