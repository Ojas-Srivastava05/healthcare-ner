"""Subword alignment, LLM output parsing, ensembling and the clinical context layer."""
import pytest

from src.tagging import spans_from_tags


def test_subword_alignment_first_piece_only():
    from src.models.transformer_ner import encode, load_tokenizer

    try:
        tok = load_tokenizer("hf-internal-testing/tiny-random-BertForTokenClassification")
    except Exception:  # offline
        pytest.skip("tokenizer not available")
    rec = {"tokens": ["Hydroxychloroquine", "200", "mg"], "tags": ["B-MEDICATION", "B-DOSAGE", "I-DOSAGE"]}
    f = encode([rec], tok, 64)[0]
    labelled = [(w, lab) for w, lab in zip(f["word_ids"], f["labels"]) if lab != -100]
    assert [w for w, _ in labelled] == [0, 1, 2]          # exactly one labelled piece per word
    assert len(f["labels"]) > 3                            # the long drug name was split into pieces


def test_llm_parse_and_align():
    from src.models.llm_ner import align, parse_answer

    toks = "John Doe was given ibuprofen 400 mg .".split()
    out = 'Sure: {"entities": [{"text": "ibuprofen", "type": "MEDICATION"}, {"text": "400 mg", "type": "dosage"},' \
          ' {"text": "aspirin", "type": "MEDICATION"}]}'
    spans = align(toks, parse_answer(out))
    assert (4, 5, "MEDICATION") in spans and (5, 7, "DOSAGE") in spans
    assert len(spans) == 2                                 # hallucinated "aspirin" cannot be aligned
    assert parse_answer("no json here") == []


def test_ensemble_vote():
    from src.research.ensemble import vote

    a = ["B-DISEASE", "O", "B-MEDICATION"]
    b = ["B-DISEASE", "O", "O"]
    c = ["B-SYMPTOM", "O", "B-MEDICATION"]
    assert vote([a, b, c], 2) == ["B-DISEASE", "O", "B-MEDICATION"]
    assert vote([a, b, c], 3) == ["O", "O", "O"]


def test_negex_window():
    from src.context.negation import negex_window

    toks = "Patient denies chest pain but reports cough .".split()
    assert negex_window(toks, [(2, 4, "SYMPTOM")]) == ["negated"]
    assert negex_window("Mother had breast cancer .".split(), [(2, 4, "DISEASE")]) == ["family"]


def test_context_rules():
    pytest.importorskip("medspacy")
    from src.context.negation import ConTextAnnotator

    ann = ConTextAnnotator(extended=True)
    toks = "No evidence of pneumonia . Rule out sepsis .".split()
    assert ann(toks, [(3, 4, "DISEASE"), (7, 8, "DISEASE")]) == ["negated", "hypothetical"]


def test_relation_rule_link():
    from src.context.relations import rule_link

    toks = "aspirin 81 mg and 40 mg of atorvastatin".split()
    spans = [(0, 1, "MEDICATION"), (1, 3, "DOSAGE"), (4, 6, "DOSAGE"), (7, 8, "MEDICATION")]
    links = set(rule_link(toks, spans))
    assert ((1, 3), (0, 1)) in links
    assert ((4, 6), (7, 8)) in links


def test_deid_mask_merges_overlaps():
    from src.context.deid import mask

    assert mask("John Doe saw Dr Smith", [(0, 4, "NAME"), (2, 8, "NAME"), (16, 21, "NAME")]) == "[NAME] saw Dr [NAME]"


def test_abbreviation_dictionary():
    from src.context.abbreviations import expand

    assert expand("HTN")[0] == "hypertension"
    assert expand("CKD", {"CKD": "chronic kidney disease"}) == ("chronic kidney disease", "text")
    assert expand("aspirin") is None


def test_sentence_split_offsets():
    from src.context.structured_output import split_sentences

    text = "Pt has fever. Started aspirin 81 mg.\nNo rash."
    spans = split_sentences(text)
    assert [text[s:e] for s, e in spans] == ["Pt has fever.", "Started aspirin 81 mg.", "No rash."]


def test_pipeline_with_rules():
    from src.context.structured_output import analyze, load_ner

    res = analyze("John Smith denies chest pain. Started aspirin 81 mg daily.", "rules", link_umls=False,
                  ner=load_ner("rules"))
    assert {"entities", "medications", "summary", "patients"} <= set(res)
    by_text = {e["text"]: e for e in res["entities"]}
    if "chest pain" in by_text:
        assert by_text["chest pain"]["assertion"] == "negated"
    meds = {m["medication"]: m for m in res["medications"]}
    if "aspirin" in meds:
        assert meds["aspirin"]["dosage"] == "81 mg"
        assert meds["aspirin"]["frequency"] == "daily"


def test_perturbations_keep_alignment():
    from src.research.robustness import PERTURBATIONS, perturb

    rec = {"id": "t", "tokens": ["Pt", "denies", "chest", "pain", ",", "takes", "aspirin", "."],
           "tags": ["O", "O", "B-SYMPTOM", "I-SYMPTOM", "O", "O", "B-MEDICATION", "O"]}
    for kind in PERTURBATIONS:
        r = perturb(rec, kind)
        assert len(r["tokens"]) == len(r["tags"])
        assert [t for _, _, t in spans_from_tags(r["tags"])] == ["SYMPTOM", "MEDICATION"]
