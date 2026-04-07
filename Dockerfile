# ============================================================
# Dockerfile — backend API server
# ============================================================
# Build: docker build -t rag-qa-api .
# Run:   docker run -p 8000:8000 --env-file .env rag-qa-api
#
# For local development, running without Docker is easier:
#   uvicorn backend.api.main:app --reload

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
# libGL and libglib are needed by PyMuPDF
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (Docker layer caching)
# This layer only rebuilds when requirements.txt changes
COPY requirements.txt .

# Install Python dependencies
# --no-cache-dir reduces image size
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY backend/ ./backend/
COPY .env.example ./.env

# Create directory for ChromaDB persistence
# In production, mount a volume here:
#   docker run -v $(pwd)/chroma_db:/app/chroma_db ...
RUN mkdir -p /app/chroma_db

# Expose FastAPI port
EXPOSE 8000

# Health check — Docker will restart container if this fails
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s \
    CMD curl -f http://localhost:8000/health || exit 1

# Start the API server
# --workers 1: Single worker for GPU model (embedding model is not thread-safe)
# For CPU-only with multiple workers, you'd need to handle model loading carefully
CMD ["uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]