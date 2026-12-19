# Scalpel v2 X-Ray demo — minimal runtime image (no PyTorch / GPU needed).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8080

WORKDIR /app

# gcc is only needed at build time to compile the small C GRU kernel.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-demo.txt ./
RUN pip install --no-cache-dir -r requirements-demo.txt

COPY app.py ./
COPY scalpel ./scalpel

# Portable build flags: do not use -march=native because build and runtime hosts may differ.
RUN gcc -O3 -ffast-math -shared -fPIC -o scalpel/scalpel_fast.so scalpel/scalpel_fast.c -lm \
    && rm -rf /var/lib/apt/lists/*

EXPOSE 8080
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080}"]
