"""REST API for the clinical NER pipeline.

    uvicorn api.main:app --port 8000
    curl -X POST localhost:8000/extract -H 'Content-Type: application/json' \
         -d '{"text": "Pt denies chest pain. Started aspirin 81 mg daily.", "model": "pubmedbert"}'
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.context.structured_output import analyze, available_models, load_ner  # noqa: E402

app = FastAPI(title="Healthcare NER API", version="1.0",
              description="DISEASE / MEDICATION / DOSAGE / SYMPTOM / PATIENT extraction with negation, "
                          "UMLS linking, medication-dosage relations and de-identification.")


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20_000)
    model: str = "pubmedbert"
    link_umls: bool = True
    deid: Literal["presidio", "obi", "ner", "obi+ner", "union"] | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def models():
    return available_models()


@app.post("/extract")
def extract(req: ExtractRequest):
    if req.model not in available_models():
        raise HTTPException(404, f"model '{req.model}' not available; see /models")
    return analyze(req.text, req.model, link_umls=req.link_umls, deid=req.deid, ner=load_ner(req.model))
