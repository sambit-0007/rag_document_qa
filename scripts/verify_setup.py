"""
============================================================
Setup Verification Script — scripts/verify_setup.py
============================================================
Run this FIRST to verify all dependencies and config are correct.

Usage: python scripts/verify_setup.py
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

def check(name, fn):
    """Run a check and print pass/fail."""
    try:
        result = fn()
        print(f"  ✅ {name}: {result}")
        return True
    except Exception as e:
        print(f"  ❌ {name}: {e}")
        return False

print("\n" + "="*60)
print("Setup Verification — Smart Document Q&A")
print("="*60)

all_passed = True

# 1. Python version
print("\n📦 Python Environment:")
all_passed &= check("Python version", lambda: f"{sys.version_info.major}.{sys.version_info.minor} (need 3.9+)")

# 2. Core imports
print("\n📚 Package Imports:")
all_passed &= check("PyMuPDF (fitz)", lambda: __import__("fitz") and "OK")
all_passed &= check("sentence-transformers", lambda: __import__("sentence_transformers") and "OK")
all_passed &= check("chromadb", lambda: __import__("chromadb") and "OK")
all_passed &= check("groq", lambda: __import__("groq") and "OK")
all_passed &= check("fastapi", lambda: __import__("fastapi") and "OK")
all_passed &= check("streamlit", lambda: __import__("streamlit") and "OK")
all_passed &= check("langchain-text-splitters", lambda: __import__("langchain_text_splitters") and "OK")
all_passed &= check("tiktoken", lambda: __import__("tiktoken") and "OK")

# 3. Environment variables
print("\n🔑 Environment Variables:")
from dotenv import load_dotenv
load_dotenv()

groq_key = os.getenv("GROQ_API_KEY", "")
all_passed &= check(
    "GROQ_API_KEY",
    lambda: "Set ✓" if groq_key and groq_key != "your_groq_api_key_here" else (_ for _ in ()).throw(ValueError("Not set. Get free key at console.groq.com"))
)

# 4. Test embedding model (quick)
print("\n🤖 Embedding Model (will download on first run ~90MB):")
def test_embeddings():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embedding = model.encode(["test"])
    return f"Working, dimension={len(embedding[0])}"

all_passed &= check("sentence-transformers/all-MiniLM-L6-v2", test_embeddings)

# 5. Test ChromaDB
print("\n🗄️ ChromaDB:")
def test_chroma():
    import chromadb
    client = chromadb.Client()  # In-memory for test
    col = client.create_collection("test")
    col.add(ids=["1"], documents=["test"], embeddings=[[0.1]*384])
    client.delete_collection("test")
    return "Working"

all_passed &= check("ChromaDB in-memory", test_chroma)

# 6. Test Groq connection (if key exists)
if groq_key and groq_key != "your_groq_api_key_here":
    print("\n🌐 Groq API Connection:")
    def test_groq():
        from groq import Groq
        client = Groq(api_key=groq_key)
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "Say 'OK' and nothing else."}],
            max_tokens=5
        )
        return f"Connected, response: {resp.choices[0].message.content.strip()}"
    all_passed &= check("Groq API (llama-3.3-70b)", test_groq)

# 7. Summary
print("\n" + "="*60)
if all_passed:
    print("✅ All checks passed! You're ready to build.")
    print("\n🚀 Next steps:")
    print("   1. Add PDFs to ./sample_pdfs/")
    print("   2. python scripts/ingest.py --pdf_dir ./sample_pdfs")
    print("   3. uvicorn backend.api.main:app --reload")
    print("   4. streamlit run frontend/app.py")
else:
    print("❌ Some checks failed. Fix the issues above before proceeding.")
    print("\n   Run: pip install -r requirements.txt")
print("="*60 + "\n")