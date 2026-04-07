"""
Step 2:

Chunking Strategy
Why Chunking matters:
    - LLMs have context limits - can't send entire PDFs
    - Too large chunks - irrelevant content includes in answer
    - Too small chunks - not enough context for the LLM

Strategy: RecursiveCharacterTextSplitter
    - Tries to split on: paragraphs- newlines - sentences-words
    - Respects natural language boudaries
    - chunk_size = 512 tokens is the sweet spot for most use cases

Each chunk gets a unique ID:
    chunk_id = "{file_name}_page{N}_chunk{M}"

"""

import os
import re

from typing import List, Dict, Any
import tiktoken #Token Counting
from langchain_text_splitters import RecursiveCharacterTextSplitter

#Load tokenizer for counting tokens
tokenizer = tiktoken.get_encoding("cl100k_base")

def count_tokens(text:str)-> int:
    """Count the number of tokens in a text string."""
    return len(tokenizer.encode(text))

def chunk_pages(
        pages:List[Dict[str, Any]],
        chunk_size: int=512,
        chunk_overlap: int=50,
        min_chunk_token: int=50,
) -> List[Dict[str, Any]]:
    
    """
    Split pages into smaller, overlapping chunks.
    Args:
        pages: List of pages dicts from pdf_loader.py
        chunk_size : Max Tokens per chunk(512 is a good default)
        chunk_overlap:  Overlap between consecutive chunks (50 tokens)
                        Overlap helps answers that span chunk boundaries
        min_chunk_tokens: Skip chunks shorter that this 

    Returns:

        List of chunk dicts:
        [
            {
                "text": "chunk text...",
                "metadata": {
                    "chunk_id": "sebi.pdf__page1__chunk0",
                    "filename": "sebi.pdf",
                    "page_number": 1,
                    "total_pages": 42,
                    "source": "path/to/file",
                    "chunk_index": 0,
                    "token_count": 312
                }
            },
            ...
        ]
    """

    # RecursiveCharacterTextSplitter splits on these separators IN Order:
    # 1. Double newline (paragraph break) - preferred
    # 2. Single newline
    # 3. Period
    # 4. Space (word boundary) - last resort
    # This hierarchy ensures we never cut mid-sentence when avoidable

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
        )
    
    all_chunks = []
    total_skipped = 0

    for page in pages:
        page_text=page["text"]
        page_metadata=page["metadata"]

        #Split this page's text into chunks
        raw_chunks = splitter.split_text(page_text)

        for chunk_index, chunk_text in enumerate(raw_chunks):
            #clean up whitespace
            chunk_text = chunk_text.strip()
            token_count = count_tokens(chunk_text)

            # Skip chunks that are too short- they're usually 
            # headers, page_numbers, or other noise

            if token_count<min_chunk_token:
                total_skipped += 1
                continue

            # Build a unique ID for this chunk
            # Format: "filename_pageN_chunkM"

            chunk_id = (
                f"{page_metadata['filename']}"
                f"__page{page_metadata['page_number']}"
                f"__chunk{chunk_index}"
            )

            # Build the chunk dict with all metadata

            all_chunks.append({
                "text": chunk_text,
                "metadata": {
                    "chunk_id": chunk_id,
                    "filename": page_metadata["filename"],
                    "page_number": page_metadata["page_number"],
                    "total_pages": page_metadata["total_pages"],
                    "source": page_metadata["source"],
                    "chunk_index": chunk_index,
                    "token_count": token_count,
                }
            })
    
    print(f"\n Chunking complete:")
    print(f" Input pages : {len(pages)}")
    print(f" Output Chunks: {len(all_chunks)}")
    print(f" skipped (noise): {total_skipped}")
    print(f"   Avg chunk size : {sum(c['metadata']['token_count'] for c in all_chunks) // max(1, len(all_chunks))} tokens")

    # Print a sample chunk so you can verify quality

    if all_chunks:
        sample = all_chunks[0]
        print(f"\n Sample chunk: ")
        print(f" ID: {sample['metadata']['chunk_id']}")
        print(f" Tokens: {sample['metadata']['token_count']}")
    return all_chunks


def clean_text(text:str) -> str:
    """
    Clean extracted PDF text.
    Handles common PDF artifacts like:
        - Excessive whitespace/newlines
        - Hyphenated line breaks(re-join split words)
        - Page header/footers (optional)
    """

    # Re-join hyphenated words split across lines: "infor-\nmation" → "information"

    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)

    # Collapse multiple spaces into one
    text = re.sub(r' +', ' ', text)

    # Collapse more than 2 newlines into 2 (preserve paragraph breaks)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()

