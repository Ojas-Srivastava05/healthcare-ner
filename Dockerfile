FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-serve.txt \
 && python -m spacy download en_core_web_sm

COPY src/ src/
COPY app/ app/
COPY api/ api/
COPY .streamlit/ .streamlit/
COPY configs/ configs/
COPY README.md .
# Trained artefacts: the default PubMedBERT model, CRF, assertion and relation classifiers, test splits
# (the rule model builds its dictionary from train.jsonl) and the MeSH linker index.
COPY models/L4-pubmedbert-full-s13/ models/L4-pubmedbert-full-s13/
COPY models/crf/ models/crf/
COPY models/assertion_lr.pkl models/relation_gbm.pkl models/
COPY data/processed/train.jsonl data/processed/
COPY data/raw/kb/ data/raw/kb/
COPY results/main_table.md results/
COPY results/figures/ results/figures/

ENV NER_PROJECT_ROOT=/app
EXPOSE 8501 8000
HEALTHCHECK CMD curl -f http://localhost:8501/_stcore/health || curl -f http://localhost:8000/health || exit 1

# Streamlit by default; for the API run:  docker run -p 8000:8000 healthcare-ner uvicorn api.main:app --host 0.0.0.0
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
