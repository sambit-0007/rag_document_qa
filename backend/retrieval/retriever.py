"""

Step 4: Retrieval chain with Reranking
Two Stage retrieval

Stage-1: Bi-encoder recall (ChromaDB):
    - Fast approximate nearest neighbor search
    - Retrieves top-10 semantically similar chunks
    - Uses the same embedding model as ingestion

Stage-2: Cross-encoder reranking(FREE, Local):
    - Re-scores each chunk against the query using a more
      powerful model that looks at both texts together
    - Cross-encoders are slower but much more precize
    - Keeps top-5 after reranking

"""


import os
from typing import List, Dict, Any, Optional
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
from backend.ingestion.vector_store import VectorStore

load_dotenv()

#Configuration
RERANK_MODEL_NAME = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", "10"))  # ChromaDB retrieval count
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", "5"))       # Post-reranking count


class Retriever:
    """
    Two Stage retrieval: ChromaDB similarity search -> Cross-encoder reranking
    Usage:
    retriever: Retriever(vector_store)
    results: retriever.retrieve("What is SEBI's regulation on IPOs?")
    """

    def __init__(self, vector_store:VectorStore):
        self.vector_store = vector_store

        print(f" Loading Reranking model: {RERANK_MODEL_NAME}")
        print("First run downloads  70MB model")

        self.cross_encoder = CrossEncoder(RERANK_MODEL_NAME)
        print("Retriever Ready (ChromaDB + Cross-encoder Reranking)")

    
    def retrieve(
            self, 
            query: str, 
            top_k_retrieve: int = TOP_K_RETRIEVE,
            top_k_rerank: int=TOP_K_RERANK,
            filter_filename: Optional[str] =None,
            ) -> Dict[str,Any]:
        """
        Full retrieval pipeline: search-> rerank-> return top chunks.
        Args:
        query: User's question
        top_k_retrieve: How many chunks to retrieve from ChromaDB
        top_k_rerank: How many Chunks to keep after reranking
        filter_filename: Optional PDF filename filter

        Return:
            {
            "query": "original question",
            "chunks": [list of top chunks with metadata],
            "sources": [deduplicated source list for citation]
            }
        """

        # Stage 1: ChromaDB Similarity Search
        # Fast but Approximate
        raw_chunks = self.vector_store.search(
            query=query,
            top_k=top_k_retrieve,
            filter_filename=filter_filename,
        )

        if not raw_chunks:
            return {
                "query": query,
                "chunks": [],
                "sources":[],
                "context": "",
            }
        # Stage 2
        ## Presise but slower
        ## Prepare (query, chunk_text) pair for the cross-encoder

        pairs = [(query, chunk["text"]) for chunk in raw_chunks]
        # Get relevance scores — higher is more relevant
        rerank_scores = self.cross_encoder.predict(pairs)

        for chunk, score in zip(raw_chunks, rerank_scores):
            chunk["rerank_score"] = float(score)
        
        #sort by rerank score
        reranked_chunks = sorted(
            raw_chunks,
            key=lambda x: x["rerank_score"],
            reverse=True
        )[:top_k_rerank]

        ## # ── Build Sources List for Citations ─────────────────────
        # Deduplicate sources (same file might appear multiple times)

        seen_sources = set()
        sources = []
        for chunk in reranked_chunks:
            meta=chunk["metadata"]
            source_key=f"{meta['filename']}__page{meta['page_number']}"
            if source_key not in seen_sources:
                seen_sources.add(source_key)
                sources.append({
                    "filename": meta["filename"],
                    "page_number": meta["page_number"],
                    "chunk_id": meta["chunk_id"],
                    "similarity_score": chunk["similarity_score"],
                    "rerank_score": chunk["rerank_score"],
                })

        # ── Build Context String for LLM ─────────────────────────
        # Format the retrieved chunks into a context block
        context_parts = []
        for i, chunk in enumerate(reranked_chunks, 1):
            meta = chunk["metadata"]
            context_parts.append(
                f"[Source {i}: {meta['filename']}, Page {meta['page_number']}]\n"
                f"{chunk['text']}"
            )
        
        context = "\n\n---\n\n".join(context_parts)
        
        return {
            "query": query,
            "chunks": reranked_chunks,
            "sources": sources,
            "context": context,
        }
    
    def log_retrieval_stats(self, results:Dict[str, Any]) -> None:
        """Print retrieval stats for debugging."""
        print(f"\n📊 Retrieval Stats:")
        print(f"   Query   : {results['query'][:80]}...")
        print(f"   Chunks  : {len(results['chunks'])} returned")
        print(f"   Sources : {len(results['sources'])} unique sources")
        if results["chunks"]:
            best = results["chunks"][0]
            print(f"   Best    : {best['metadata']['filename']} "
                  f"p.{best['metadata']['page_number']} "
                  f"(rerank: {best['rerank_score']:.3f})")

