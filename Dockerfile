# Reproduces the constrained ranking environment: CPU-only, no network needed
# at rank time (the encoder is baked into the image at build time).
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

# Bake the encoder into the image so ranking runs with network disabled.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Default: rank a candidates file mounted at /data/candidates.jsonl.
#   docker run --network none -v $PWD/data:/data redrob-ranker
CMD ["python", "rank.py", "--candidates", "/data/candidates.jsonl", "--out", "/data/submission.csv"]
