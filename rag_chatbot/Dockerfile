# ── Base image ──────────────────────────────────────────────────────────────
FROM python:3.11-slim

# ── System deps (needed by some Python packages) ─────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ────────────────────────────────────────────────────────
WORKDIR /app

# ── Python deps (cached layer — only re-runs when requirements.txt changes) ──
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy source code ─────────────────────────────────────────────────────────
COPY . .

# ── Create data directory (ChromaDB + CSV will be mounted here) ───────────────
RUN mkdir -p /app/data /app/evaluation

# ── Expose Streamlit port ─────────────────────────────────────────────────────
EXPOSE 8501

# ── Healthcheck ──────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# ── Launch ────────────────────────────────────────────────────────────────────
CMD ["streamlit", "run", "app/main.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
