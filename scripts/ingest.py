"""
Ingestion CLI Script

Usage:

    python scripts/ingest.py --pdf_dir ./sample_pdfs
    python scripts/ingest.py --pdf_dir ./docs --chunk_size 256
    python scripts/ingest.py --pdf_dir ./single_doc.pdf

This script:
    1. Loads all PDFs from the directory
    2. Extract text with PyMuPDF
    3. Cleans and chunks text
    4. Embeds with sentence-transformers (runs locally)
    5. Stores in ChromaDB
    Cost:$0.00    
"""

import sys
import argparse
from pathlib import Path

#add project root to python path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.ingestion.pdf_loader import extract_text_from_pdf, load_pdf_directory
from backend.ingestion.chunker import chunk_pages, clean_text
from backend.ingestion.vector_store import VectorStore


def ingest_directory(pdf_dir:str, chunk_size: int=512, chunk_overlap:int=50):

    """Ingest all PDFs from a directory"""
    print(f"\n{'='*60}")
    print("RAG Ingestion Pipeline")
    print(f"\n{'='*60}")
    print(f"Source: {pdf_dir}")
    print(f"Chunk Size: {chunk_size} tokens")
    print(f"Overlap: {chunk_overlap} tokens")
    print(f"\n{'='*60}")

    # Step1: Load all pdfs
    all_pages = load_pdf_directory(pdf_dir)

    # Step2: Clean Text 
    print("Cleaning Extracted Text...")
    for page in all_pages:
        page["text"] = clean_text(page["text"])

    #Step 3: Chunk
    print("Chunking Pages")
    chunks = chunk_pages(all_pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    #Step4: Embed and Store
    print("Embedding and storing in ChromaDB")
    store = VectorStore()
    store.upsert_chunks(chunks)

    stats = store.get_collection_stats()
    print(f"{'='*60}")
    print("Ingestion Complete")
    print(f"Total chunks in store: {stats['total_chunks']}")
    print(f"Embeddings model: {stats['embedding_model']}")
    print(f"ChromaDB location: {stats['persist_dir']}")
    print(f"{'='*60}")
    print(f"Now start the API.")
    print(f"   uvicorn backend.api.main:app --reload")
    print(f"\n🖥️  And the frontend:")
    print(f"   streamlit run frontend/app.py\n")


def ingest_single_file(pdf_path:str, chunk_size:int=512, chunk_overlap:int = 50):
    """Ingest a Single PDF File"""

    print(f"Ingesting Single File: {pdf_path}")
    pages = extract_text_from_pdf(pdf_path)
    for page in pages:
        page["text"]= clean_text(page["text"])
    
    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    store = VectorStore()
    store.upsert_chunks(chunks)

    print(f"Done!, {len(chunks)} chunks added to ChromaDB")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDFs into RAG vector store")
    
    # Mutually exclusive: either directory or single file
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pdf_dir", type=str, help="Directory containing PDF files")
    group.add_argument("--pdf_file", type=str, help="Single PDF file to ingest")
    
    parser.add_argument("--chunk_size", type=int, default=512,
                        help="Chunk size in tokens (default: 512)")
    parser.add_argument("--chunk_overlap", type=int, default=50,
                        help="Chunk overlap in tokens (default: 50)")
    
    args = parser.parse_args()
    
    if args.pdf_dir:
        ingest_directory(args.pdf_dir, args.chunk_size, args.chunk_overlap)
    elif args.pdf_file:
        ingest_single_file(args.pdf_file, args.chunk_size, args.chunk_overlap)