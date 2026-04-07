"""
STEP 3:
Embedding _ ChromaDB Vector Store

ChromaDB stores: 
    -   Vector Embeddings (For Similarity search)
    -   Document Text (so we can retrieve in one call)
    -   All metadata(filename, page, chunk_id)

The embedding model runs entirely on CPU
no cost, no rate limits 
"""

import os
import time
from typing import List, Dict, Any, Optional
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

## Configuration

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "document_qa")
BATCH_SIZE = 100

class VectorStore:

    """
    Manages embeddings generation and ChromaDB storage/retrieval
    Usage:
        store = VectorStore()
        store.upsert_chunks(chunks)
        results = store.search("your query", top_k = 10)
    """

    def __init__(self):
        print(f" loading embedding model: {EMBEDDING_MODEL_NAME}")
        print(f" (First run downloads ~90MB model — subsequent runs use cache)")

        # Load the sentence transformer model
        # all-MiniLM-L6-v2: 384 dimensions, fast, great for semantic search
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        # Initialize ChromaDB with persistent storage
        # Data Survices restars - you only embed once
        self.client = chromadb.PersistentClient(
            path = CHROMA_PERSIST_DIR,
            settings= Settings(anonymized_telemetry=False)
        )

        # Get or create the collection
        # Collection = equivalent of a Pinecone index
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        
        print(f"✅ ChromaDB ready. Collection '{COLLECTION_NAME}' has "
              f"{self.collection.count()} existing chunks.")
        
    def embed_texts(self, texts:List[str])->List[List[float]]:
        """
        Generate embeddings for a list of texts
        Runs locally - no API calls, no cost.
        """
        embeddings= self.embedding_model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings = True,
        )
        return embeddings.tolist()
    
    def upsert_chunks(self, chunks: List[Dict[str, Any]]) -> None:

        """
        Embed chunks and store them in ChromaDB.
        ChromaDB upsert = insert or update 
        Re-running this with the same chunks won't create duplicates. 

        IMPORTANT: Embed Once. Don't re-embed the same corpus.
        Check existing chunk count before embedding.
        """

        if not chunks:
            print(" No chunks to upsert")
            return
        
        # Check if chunks already exist
        existing_ids = set()
        try:
            existing = self.collection.get(include=[])
            existing_ids=set(existing["ids"])
            if existing_ids:
                print(f"  Found {len(existing_ids)} existing chunks in ChromaDB.")
        except Exception:
            pass

        # Filter out chunks that are already embedded

        new_chunks = [
            c for c in chunks
            if c["metadata"]['chunk_id'] not in existing_ids
        ]

        if not new_chunks:
            print(" Alll chunks already embedded. Skipping")
            return
        
        print(f"\n📤 Upserting {len(new_chunks)} new chunks to ChromaDB...")
        print(f"   (Skipping {len(chunks) - len(new_chunks)} already-embedded chunks)")
        
        # Process in batches of BATCH_SIZE

        for i in tqdm(range(0, len(new_chunks), BATCH_SIZE), desc="Embedding batches"):
            batch = new_chunks[i:i + BATCH_SIZE]

            #Extract texts, IDs, and metadata from batch
            texts = [chunk['text'] for chunk in batch]
            ids = [chunk["metadata"]["chunk_id"] for chunk in batch]
            metadatas = [chunk["metadata"] for chunk in batch]


            # Generate embeddings for this batch (runs locally)
            embeddings = self.embed_texts(texts)

            # Upsert to ChromaDB
            # ChromaDB stores: id, embedding, document (text), metadata

            self.collection.upsert(
                ids=ids,
                embeddings= embeddings,
                documents=texts,
                metadatas=metadatas,
            )

            #small delay to avoid overwhelming the CPU
            time.sleep(0.01)

        print(f"\n✅ ChromaDB now has {self.collection.count()} total chunks.")
    

    def search(
            self,
            query: str,
            top_k: int = 10,
            filter_filename: Optional[str]= None,
    )-> List[Dict[str, Any]]:
        """
        Search ChromaDB for chunks similar to the query.
        Returns top_k most similar chunks with their metadata.
        Equivalent to Pinecone's query() call

        Args:
            query: the user's question
            top_k: Number of chunks to retrieve (before reranking)
            filter_filename: optional - restrict to a specific PDF file

        """

        ##Embed the query using the same model
        query_embedding = self.embed_texts([query])[0]

        # build optional filter (equivalent to Pinecone metadata filtering)

        where_filter = None
        if filter_filename:
            where_filter = {"filename": {"$eq": filter_filename}}

        #Search ChromaDB

        results = self.collection.query(
            query_embeddings = [query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
            where = where_filter,
        )

        # Format results into a clean list of dicts
        chunks = []
        for i in range(len(results["ids"][0])):
            # Distance in ChromaDB(cosine) -> convert to similarity score
            # distance = 0 means identical, distance=2 means opposite

            distance = results["distances"][0][i]
            similarity_score = 1-(distance/2)

            chunks.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "similarity_score": similarity_score,
            })
        return chunks
    

    def get_collection_stats(self)-> Dict[str, Any]:
        """Return stats about the current collection."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": COLLECTION_NAME,
            "embedding_model": EMBEDDING_MODEL_NAME,
            "persist_dir": CHROMA_PERSIST_DIR,
        }
    
    def delete_collection(self) -> None:
        """Delete the collection — use with caution!"""
        self.client.delete_collection(COLLECTION_NAME)
        print(f"🗑️  Collection '{COLLECTION_NAME}' deleted.")