FROM python:3.11-slim

WORKDIR /app

# build-essential covers native wheels transitively pulled in by
# sentence-transformers/tokenizers; libgl1 is needed by PyMuPDF's runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts

RUN mkdir -p data/raw_pdfs data/vector_store data/eval_reports

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
