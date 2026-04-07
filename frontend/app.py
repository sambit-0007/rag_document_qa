"""
============================================================
STEP 6 (Frontend): Streamlit UI — frontend/app.py
============================================================
Features:
  - PDF upload with ingestion status
  - Question input with real-time streaming answer
  - Source citations with page numbers
  - Collection statistics sidebar
  
Run with: streamlit run frontend/app.py
"""

import json
import requests
import streamlit as st
from pathlib import Path

# ============================================================
# Configuration
# ============================================================
API_BASE = "http://localhost:8000"

# ============================================================
# Page Config
# ============================================================
st.set_page_config(
    page_title="Smart Document Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Custom CSS — clean, readable UI
# ============================================================
st.markdown("""
<style>
    .source-card {
        background: #f0f4ff;
        border-left: 4px solid #4f8ef7;
        padding: 10px 16px;
        margin: 6px 0;
        border-radius: 4px;
        font-size: 14px;
    }
    .score-badge {
        background: #4f8ef7;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 12px;
    }
    .answer-box {
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 16px;
        line-height: 1.7;
    }
    .stat-box {
        background: #eff6ff;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Sidebar — Upload & Stats
# ============================================================
with st.sidebar:
    st.title("📄 Document Q&A")
    st.markdown("*RAG-powered PDF Question Answering*")
    st.divider()
    
    # --- Health Check ---
    try:
        health = requests.get(f"{API_BASE}/health", timeout=3).json()
        st.success(f"✅ API Connected")
        
        # --- Stats ---
        stats = requests.get(f"{API_BASE}/stats", timeout=3).json()
        st.markdown("### 📊 Vector Store")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Chunks", stats.get("total_chunks", 0))
        with col2:
            st.metric("Status", "Ready" if stats.get("total_chunks", 0) > 0 else "Empty")
        
        st.caption(f"Model: {stats.get('embedding_model', 'N/A').split('/')[-1]}")
    except Exception:
        st.error("❌ API not running. Start with:\n```\nuvicorn backend.api.main:app --reload\n```")
    
    st.divider()
    
    # --- PDF Upload ---
    st.markdown("### 📤 Upload PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"],
        help="Upload any PDF to start asking questions"
    )
    
    if uploaded_file:
        if st.button("🚀 Ingest PDF", use_container_width=True, type="primary"):
            with st.spinner(f"Processing {uploaded_file.name}..."):
                try:
                    response = requests.post(
                        f"{API_BASE}/ingest",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                        timeout=120,
                    )
                    result = response.json()
                    
                    if response.status_code == 200:
                        st.success(f"✅ Done!")
                        st.markdown(f"""
                        - Pages: **{result['pages_processed']}**
                        - Chunks: **{result['chunks_created']}**
                        - Total in store: **{result['total_chunks_in_store']}**
                        """)
                        st.rerun()
                    else:
                        st.error(f"Error: {result.get('detail', 'Unknown error')}")
                except Exception as e:
                    st.error(f"Connection error: {e}")
    
    st.divider()
    
    # --- Optional File Filter ---
    st.markdown("### 🔍 Filter (Optional)")
    filter_filename = st.text_input(
        "Restrict to filename",
        placeholder="e.g. sebi_circular.pdf",
        help="Leave empty to search across all documents"
    )
    
    # --- Dev Tools ---
    with st.expander("⚙️ Dev Tools"):
        if st.button("🗑️ Reset All Embeddings", type="secondary"):
            if st.session_state.get("confirm_reset"):
                requests.delete(f"{API_BASE}/reset")
                st.session_state.confirm_reset = False
                st.rerun()
            else:
                st.session_state.confirm_reset = True
                st.warning("Click again to confirm deletion")


# ============================================================
# Main — Q&A Interface
# ============================================================
st.title("🔍 Ask Your Documents")
st.markdown("Upload PDFs in the sidebar, then ask questions below.")

# --- Question Input ---
question = st.text_area(
    "Your question",
    placeholder="e.g. What are the key requirements for SEBI IPO disclosure?",
    height=80,
)

col1, col2 = st.columns([1, 5])
with col1:
    ask_btn = st.button("Ask →", type="primary", use_container_width=True)
with col2:
    st.caption("Answers are grounded in your documents only. Sources are cited inline.")

# --- Conversation History ---
if "history" not in st.session_state:
    st.session_state.history = []

# --- Answer Display ---
if ask_btn and question.strip():
    
    # Add question to history
    st.session_state.history.append({"role": "user", "content": question})
    
    # Create placeholder containers
    sources_placeholder = st.empty()
    answer_placeholder = st.empty()
    
    full_answer = ""
    sources_shown = False
    
    try:
        # Stream the response from the API
        with requests.post(
            f"{API_BASE}/ask",
            json={
                "question": question,
                "filter_filename": filter_filename or None,
                "stream": True,
            },
            stream=True,
            timeout=60,
        ) as response:
            
            if response.status_code != 200:
                st.error(f"API Error: {response.json().get('detail', 'Unknown error')}")
            else:
                for line in response.iter_lines():
                    if line and line.startswith(b"data: "):
                        event_data = json.loads(line[6:])  # Strip "data: " prefix
                        
                        if event_data["type"] == "sources":
                            # Show sources immediately
                            sources = event_data["sources"]
                            sources_shown = True
                            
                            with sources_placeholder.container():
                                if sources:
                                    st.markdown(f"**📚 Sources Retrieved ({len(sources)} unique):**")
                                    for src in sources:
                                        rerank = src.get('rerank_score', 0)
                                        st.markdown(
                                            f'<div class="source-card">'
                                            f'📄 <b>{src["filename"]}</b> — Page {src["page_number"]} '
                                            f'<span class="score-badge">relevance: {rerank:.2f}</span>'
                                            f'</div>',
                                            unsafe_allow_html=True
                                        )
                                else:
                                    st.warning("⚠️ No relevant sources found in the documents.")
                        
                        elif event_data["type"] == "token":
                            # Accumulate tokens and update the answer in real-time
                            full_answer += event_data["content"]
                            answer_placeholder.markdown(
                                f'<div class="answer-box">{full_answer}▌</div>',
                                unsafe_allow_html=True
                            )
                        
                        elif event_data["type"] == "done":
                            # Final answer (remove cursor)
                            answer_placeholder.markdown(
                                f'<div class="answer-box">{full_answer}</div>',
                                unsafe_allow_html=True
                            )
                        
                        elif event_data["type"] == "error":
                            st.error(f"Error: {event_data['message']}")
        
        # Add to history
        if full_answer:
            st.session_state.history.append({
                "role": "assistant",
                "content": full_answer,
            })
    
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to API. Make sure the backend is running:\n```\nuvicorn backend.api.main:app --reload\n```")
    except Exception as e:
        st.error(f"Unexpected error: {e}")

# --- Display conversation history ---
if st.session_state.history:
    st.divider()
    st.markdown("### 💬 Conversation History")
    for msg in reversed(st.session_state.history[:-2] if ask_btn else st.session_state.history):
        if msg["role"] == "user":
            st.markdown(f"**🧑 You:** {msg['content']}")
        else:
            st.markdown(f"**🤖 Assistant:** {msg['content']}")
    
    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

# --- Empty state ---
if not st.session_state.history and not ask_btn:
    st.markdown("""
    ### 👋 Getting Started
    
    1. **Upload a PDF** in the sidebar (e.g. SEBI circular, ICMR guideline, any document)
    2. **Click "Ingest PDF"** to process and embed it
    3. **Type your question** and press Ask →
    
    The system will:
    - Search for the most relevant passages (ChromaDB)
    - Rerank them for precision (Cross-encoder)
    - Generate a cited answer (Groq LLaMA)
    
    *All answers are grounded in your documents only.*
    """)