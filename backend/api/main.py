"""
Step 5: FastAPI Backend with Server-Sent Events Streaming

Endpoints: 
    POST /ingest: Upload and process a PDF File
    POST /ask: Ask a question(streaming SSE Response)
    GET /health: Health Check(Needed for load balancers)
    GET /stats: Vector Store Statistics
    DELETE /reset: Delete all Embeddings(Dev Use Only)

    SSE Streaming:
    Sends requests to frontend in Real Time:
    1. "sources" event - list of retrieved source chunks
    2. "token" events - each word as the LLM generates it
    3. "done" event - signals completion 
"""

import os
import json
import tempfile
from pathlib import Path
from typing import AsyncGenerator, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv

from backend.ingestion.pdf_loader import extract_text_from_pdf
from backend.ingestion.chunker import chunk_pages, clean_text
from backend.ingestion.vector_store import VectorStore
from backend.retrieval.retriever import Retriever

load_dotenv()

## App Set up
app = FastAPI(
    title = "Smart Document Q&A API",
    description="RAG Powered question answering",
    version="1.0.0"
)

# CORS — allows the Streamlit frontend (port 8501) to call this API (port 8000)
app.add_middleware(
    CORSMiddleware, 
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

#initialize Services
vector_store = None
retriever = None
groq_client = None

@app.on_event("startup")
async def startup_event():
    """Initialize vector store, retriever and LLM client on startup"""
    global vector_store, retriever, groq_client

    print("Starting RAG Q&A API...")
    # Initialize ChromaDB Vector Store 
    vector_store = VectorStore()

    # Initalize two-stage Retriever 
    retriever = Retriever(vector_store)

    #Initialize Groq Client
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("⚠️  GROQ_API_KEY not set. LLM calls will fail.")
        print("   Get a free key at: https://console.groq.com")

    else:
        groq_client = Groq(api_key=api_key)
        print("✅ Groq client initialized (llama-3.3-70b-versatile)")
    
    print("\n✅ API ready. Visit http://localhost:8000/docs for the Swagger UI\n")


#Request/Response Models
class AskRequest(BaseModel):
    quesion: str
    filter_filename: Optional[str]=None
    stream: bool= True

class HealthResponse(BaseModel):
    status:str
    chunk_in_store:int


## System Prompts
SYSTEM_PROMPT="""You are a precise document Q&A assistant.

STRICT RULES:
1. Answer ONLY from the provided context below. Never Use outside knowledge.
2. For every Factual claim, cite the source using format:[Source: filename, Page N]
3. If the context does not contain enough information to answer the question, 
    respond EXACTLY with: "I can not find a reliable answer in the provided documents.
    Please Consult the original source directly."
4. Do not make assumptions, extrapolate, or synthesize information not in the context.
5. Keep your answer slear and concise.

CONTEXT:
{context}
"""


#Endpoint 1: POST /ingest - Upload and process a PDF

@app.post("/ingest")
async def ingest_pdf(file: UploadFile=File(...)):
    """
    Upload a PDF file and process it into the vector store.
    Steps: PDF-> extract texts -> Chunk -> Embed -> store in ChromaDB
    """

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail= "Only PDF files are supported.")
    
    ## Save Uploaded file Temporarily
    with tempfile.NamedTempoararyFile(delete=False, suffix=".pdf") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        #Step 1: Extract text from PDF
        print(f" Ingesting: {file.filename}")
        pages = extract_text_from_pdf(tmp_path)

        if not pages:
            raise HTTPException(
                status_code=422,
                detail= "No text could be extracted. PDF may be scanned- enable OCR."
            )

        #Step 2: Clean and Chunk Pages
        for page in pages:
            page["text"] = clean_text(page["text"])
            #Update filename to use original name, not the temp path
            page["metadata"]["filename"] = file.filename
            page["metadata"]["source"]=file.filename

        chunks = chunk_pages(pages)

        # Step 3: Embed and store in ChromaDB
        vector_store.upsert_chunks(chunks)
        return{
            "status": "success",
            "filename": file.filename,
            "pages_processed":len(pages),
            "chunks_created": len(chunks),
            "total_chunks_in_store": vector_store.collection.count(),
        }
    
    finally:
        # Clean Up temp file
        Path(tmp_path).unlink(missing_ok=True)


# Endpoint 2: POST /ask - Ask a Question

@app.post("/ask")
async def ask_question(request:AskRequest):
    """
    Ask a question over your documents.
    Returns a streaming SSE response with sources and answer tokens

    SSE Event Format:
      data: {"type": "sources", "sources": [...]}
      data: {"type": "token", "content": "word "}
      data: {"type": "done", "message": "Complete"}
      data: {"type": "error", "message": "..."}
    """

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    
    if vector_store.collection.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested yet. Upload a PDF via POST /ingest first."
        )
    
    return StreamingResponse(
        stream_answer(request.question, request.filter_filename),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Disable Nginx buffering
        }
    )


async def stream_answer(
        question: str,
        filter_filename: Optional[str]=None
)-> AsyncGenerator[str, None]:
    
    """
    Generator that yields SSE events for the streaming response.

    Event sequence:
    1. Sources event (immediately)
    2. token events (as LLM Generates)
    3. done event(when complete)
    """

    try:
        # stage 1: Retriev relevant chunks
        retrieval_result=retriever.retrieve(
            query=question,
            filter_filename=filter_filename,
        )

        sources=retrieval_result['sources']
        context=retrieval_result["context"]

        # ── Emit sources event immediately ───────────────────────
        # Frontend shows source list before the answer starts streaming
        sources_event = {
            "type": "sources",
            "sources": sources,
            "chunks_retrieved": len(retrieval_result["chunks"]),
        }
        yield f"data: {json.dumps(sources_event)}\n\n"

        ## stage 2: Generate answer with Groq LLM
        if not groq_client:
            yield f"data: {json.dumps({'type': 'error', 'message': 'GROQ_API_KEY not configured'})}\n\n"
            return
        
        # Build the final system prompt with retrieved context
        system_prompt=SYSTEM_PROMPT.format(context=context)


        # Stream response from Groq (llama-3.3-70b)
        # Groq's free tier gives very fast inference (~500 tokens/sec)

        stream=groq_client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            messages=[
                {"role": "system", "content":system_prompt},
                {"role": "user", "content":question},
            ],
            stream=True,
            temperature=0.1,
            max_tokens=1024,
        )

        #Emit token events
        for chunk in stream:
            if chunk.choices[0].delta.content:
                token=chunk.choices[0].delta.content
                token_event={"type": "token", "content": token}
                yield f"data: {json.dumps(token_event)}\n\n"

        # ── Emit done event ──────────────────────────────────────
        yield f"data: {json.dumps({'type': 'done', 'message': 'Response complete'})}\n\n"
    
    except Exception as e:
        error_event = {"type": "error", "message": str(e)}
        yield f"data: {json.dumps(error_event)}\n\n"


# Endpoint3: GET /health - Health Check

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health Check endpoint.
    Required for AWS Application load Balancerhealth checks.
    Returns 200 OK if the service is running 
    """

    return HealthResponse(
        status="healthy",
        chunk_in_store=vector_store.collection.count() if vector_store else 0,
    )


## Endpoint 4: GET /stats - Vector Store Stats

@app.get("/stats")
async def get_stats():
    """Return statistics about the current vector store."""
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not initialized.")
    return vector_store.get_collection_stats()



#Endpoint 5: DELETE /reset- Clear All Embeddings

@app.delete("/reset")
async def reset_collection():
    """
    Delete all embeddings from ChromaDB.
    Warning: This is Irreversible. Use only during Developement.
    """
    global vector_store, retriever
    vector_store.delete_collection()
    # Re-initialize with empty collection
    vector_store = VectorStore()
    retriever = Retriever(vector_store)
    return {"status": "reset complete", "chunks_in_store": 0}


## Run directly with : Python -m backend.api.main

if __name__=="__main__":
    import uvicorn
    uvicorn.run(
        "backend.api.main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=True,
    )
