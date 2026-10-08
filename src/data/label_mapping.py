"""Map each corpus' native labels onto the unified clinical schema.

Unified schema: DISEASE, MEDICATION, DOSAGE, SYMPTOM, PATIENT. Anything else becomes ``O``.
"""
from __future__ import annotations

MACCROBAT_MAP = {
    "Disease_disorder": "DISEASE",
    "Medication": "MEDICATION",
    "Dosage": "DOSAGE",
    "Sign_symptom": "SYMPTOM",
}

# BC5CDR "Chemical" includes drugs but also toxins and other substances. We map it to
# MEDICATION and document the mismatch as a limitation.
BC5CDR_MAP = {"Chemical": "MEDICATION", "Disease": "DISEASE"}
BC5CDR_TNER_IDS = {0: "O", 1: "B-Chemical", 2: "B-Disease", 3: "I-Disease", 4: "I-Chemical"}

NCBI_MAP = {"Disease": "DISEASE"}
NCBI_IDS = {0: "O", 1: "B-Disease", 2: "I-Disease"}


def map_bio_tag(tag: str, mapping: dict[str, str]) -> str:
    if tag == "O":
        return "O"
    prefix, native = tag.split("-", 1)
    unified = mapping.get(native)
    return f"{prefix}-{unified}" if unified else "O"


def map_tags(tags: list[str], mapping: dict[str, str]) -> list[str]:
    from ..tagging import repair_bio

    return repair_bio([map_bio_tag(t, mapping) for t in tags])
