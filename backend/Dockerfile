# Slim Python base image keeps the container small
FROM python:3.13.15-slim

# All application files live in /app
WORKDIR /app

# Install dependencies before copying the code, so a code change does not reinstall them.
# PyTorch comes from the CPU-only index: Codespaces has no GPU and the default build is several GB larger.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model at build time, so it is part of the image
ENV HF_HOME=/app/huggingface
RUN python -c "from langchain_huggingface import HuggingFaceEmbeddings; HuggingFaceEmbeddings(model_name='HarishMaths/Hotel-Policy-Embedding', model_kwargs={'device': 'cpu'})"

# Use only the baked-in model at runtime (no calls to Hugging Face)
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_OFFLINE=1

# Application code, settings and the FAISS index
COPY . .

# Port of the Flask API
EXPOSE 7860

# Gunicorn: one worker, because each worker holds its own copy of the embedding model; four threads, so that
# one slow or idle connection does not block other users; a worker that stops responding for 120 seconds is restarted
CMD ["gunicorn", "-w", "1", "--threads", "4", "--timeout", "120", "--access-logfile", "-", "-b", "0.0.0.0:7860", "app:rag_api"]
