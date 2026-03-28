# ─── Stage: runtime ────────────────────────────────────────────────────────
FROM python:3.9-slim

# Metadata
LABEL maintainer="ML Internship Assessment"
LABEL description="MLOps batch job — rolling-mean signal pipeline"

# Working directory inside the container
WORKDIR /app

# ── Install Python dependencies ────────────────────────────────────────────
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application source and data ──────────────────────────────────────
COPY run.py       ./
COPY config.yaml  ./
COPY data.csv     ./

# ── Default entrypoint ────────────────────────────────────────────────────
# Writes metrics.json and run.log inside the container.
# Exit code 0 = success, non-zero = failure.
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
