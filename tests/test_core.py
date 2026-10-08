"""Label mapping, BIO validity, tokenisation, gold markup, synthetic data and evaluation."""
import pytest

from src.config import ENTITY_TYPES, LABELS, SOURCE_ENTITY_TYPES
from src.data.gold import cohen_kappa, parse_line
from src.data.label_mapping import BC5CDR_MAP, MACCROBAT_MAP, map_tags
from src.evaluate import evaluate
from src.tagging import char_spans_to_token_spans, repair_bio, spans_from_tags, tags_from_spans, tokenize


def is_valid_bio(tags):
    prev = "O"
    for t in tags:
        if t.startswith("I-") and prev[2:] != t[2:]:
            return False
        prev = t
    return True


def test_label_set():
    assert len(LABELS) == 1 + 2 * len(ENTITY_TYPES)
    assert LABELS[0] == "O"


def test_span_roundtrip():
    spans = [(0, 2, "PATIENT"), (4, 5, "MEDICATION"), (5, 7, "DOSAGE")]
    tags = tags_from_spans(9, spans)
    assert tags[:2] == ["B-PATIENT", "I-PATIENT"]
    assert spans_from_tags(tags) == spans


def test_repair_bio_fixes_orphan_inside():
    fixed = repair_bio(["O", "I-DISEASE", "I-DISEASE", "B-SYMPTOM", "I-DOSAGE"])
    assert is_valid_bio(fixed)
    assert fixed[1] == "B-DISEASE"


def test_tokenize_offsets():
    text = "Ibuprofen 400mg, twice daily."
    for tok, s, e in tokenize(text):
        assert text[s:e] == tok


def test_char_to_token_spans():
    text = "Took ibuprofen 400 mg today"
    toks = tokenize(text)
    spans = char_spans_to_token_spans(toks, [(5, 14, "MEDICATION"), (15, 21, "DOSAGE")])
    assert sorted(spans) == [(1, 2, "MEDICATION"), (2, 4, "DOSAGE")]


def test_label_mapping():
    assert map_tags(["B-Medication", "I-Medication", "B-Sign_symptom", "B-Lab_value"], MACCROBAT_MAP) == \
        ["B-MEDICATION", "I-MEDICATION", "B-SYMPTOM", "O"]
    assert map_tags(["B-Chemical", "B-Disease"], BC5CDR_MAP) == ["B-MEDICATION", "B-DISEASE"]


def test_source_types_are_known():
    for types in SOURCE_ENTITY_TYPES.values():
        assert set(types) <= set(ENTITY_TYPES)


def test_gold_markup_parse():
    text, ents = parse_line("[John Doe](PATIENT) denies [chest pain](SYMPTOM|neg) on [aspirin](MEDICATION) [81 mg](DOSAGE).")
    assert text.startswith("John Doe denies chest pain")
    labels = [(text[s:e], t, c) for s, e, t, c in ents]
    assert ("chest pain", "SYMPTOM", "neg") in labels or ("chest pain", "SYMPTOM", "negated") in labels
    assert ("81 mg", "DOSAGE", None) in labels


def test_kappa_bounds():
    assert cohen_kappa(["A", "B", "A"], ["A", "B", "A"]) == pytest.approx(1.0)


def test_synthetic_generator_valid():
    from src.data.generate_synthetic import SyntheticGenerator

    recs = SyntheticGenerator(seed=1, split="train").generate(50, "train")
    for r in recs:
        assert len(r["tokens"]) == len(r["tags"])
        assert is_valid_bio(r["tags"])
        spans = {(s, e): t for s, e, t in spans_from_tags(r["tags"])}
        for dose, med in r.get("relations", []):
            assert spans.get(tuple(dose)) == "DOSAGE"
            assert spans.get(tuple(med)) == "MEDICATION"


def test_evaluate_perfect_and_restricted():
    recs = [{"id": "x", "tokens": ["Aspirin", "for", "fever", "John"],
             "tags": ["B-MEDICATION", "O", "B-SYMPTOM", "B-PATIENT"]}]
    res = evaluate(recs, [recs[0]["tags"]], "gold", set(), n_boot=0)
    assert res["strict"]["f1"] == pytest.approx(1.0)
    # BC5CDR does not annotate SYMPTOM / PATIENT, so predicting them is not penalised there.
    res = evaluate(recs, [["B-MEDICATION", "O", "O", "O"]], "bc5cdr", set(), n_boot=0)
    assert res["strict"]["f1"] == pytest.approx(1.0)
