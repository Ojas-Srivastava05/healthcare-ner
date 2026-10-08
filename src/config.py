"""Project-wide constants and paths."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("NER_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"
CONFIGS_DIR = ROOT / "configs"

ENTITY_TYPES = ["DISEASE", "MEDICATION", "DOSAGE", "SYMPTOM", "PATIENT"]
LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

SOURCES = ["maccrobat", "bc5cdr", "synthetic", "ncbi", "gold", "llm_synthetic"]

# Test sets every model is scored on. NCBI-disease and gold are evaluation-only.
TEST_SETS = ["maccrobat", "bc5cdr", "ncbi", "synthetic", "gold"]

# Entity types each source actually annotates; scores on a test set are restricted to these
# so a model is not penalised for (correctly) tagging an entity the corpus never labels.
SOURCE_ENTITY_TYPES = {
    "maccrobat": ["DISEASE", "MEDICATION", "DOSAGE", "SYMPTOM"],
    "bc5cdr": ["DISEASE", "MEDICATION"],
    "ncbi": ["DISEASE"],
    "synthetic": ENTITY_TYPES,
    "gold": ENTITY_TYPES,
    "llm_synthetic": ENTITY_TYPES,
}

DEFAULT_SEED = 13


def set_seed(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


for _d in (PROCESSED_DIR, MODELS_DIR, METRICS_DIR, PREDICTIONS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)
