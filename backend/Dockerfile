# Slim Python base image keeps the container small
FROM python:3.13.15-slim

# Show log lines at once; keep the Hugging Face cache inside the application folder
ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/huggingface

# All application files live in /app
WORKDIR /app

# Install dependencies before copying the code, so a code change does not reinstall them.
# PyTorch comes from the CPU-only index: Codespaces has no GPU and the default build is several GB larger.
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Run as an ordinary user, not as root
RUN useradd --create-home --uid 1000 appuser && chown appuser /app
USER appuser

# Download the embedding model at build time, so it is part of the image.
# Name and revision come from rag_config.json: exactly the weights the index was built with.
COPY --chown=appuser rag_config.json .
RUN python -c "import json; \
from langchain_huggingface import HuggingFaceEmbeddings; \
c = json.load(open('rag_config.json')); \
HuggingFaceEmbeddings(model_name=c['embed_model'], \
                      model_kwargs={'device': 'cpu', 'revision': c['embed_revision']})"

# Use only the baked-in model at runtime (no calls to Hugging Face)
ENV TRANSFORMERS_OFFLINE=1 \
    HF_HUB_OFFLINE=1

# Application code and the FAISS index
COPY --chown=appuser . .

# Port of the Flask API
EXPOSE 7860

# Gunicorn: one worker, because each worker holds its own copy of the embedding model.
# Four threads, so that one slow or idle connection does not block other users.
# A worker that stops responding for 120 seconds is restarted.
CMD ["gunicorn", "-w", "1", "--threads", "4", "--timeout", "120", \
     "--access-logfile", "-", "-b", "0.0.0.0:7860", "app:rag_api"]
