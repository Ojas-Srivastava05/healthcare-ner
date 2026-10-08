"""Level 1 - off-the-shelf toolkits used without any training.

* scispaCy ``en_ner_bc5cdr_md`` (allenai/scispacy): CHEMICAL -> MEDICATION, DISEASE -> DISEASE
* Microsoft Presidio (microsoft/presidio): PERSON -> PATIENT
* HunFlair2 (flairNLP/flair): Disease -> DISEASE, Chemical -> MEDICATION (run on Kaggle; flair is heavy)
* ``toolkit-combo``: scispaCy + Presidio + the dosage patterns from the rule baseline, i.e. the
  best pipeline one can assemble from existing tools without training anything.
"""
from __future__ import annotations

import spacy
from spacy.tokens import Doc

from ..tagging import char_spans_to_token_spans, spans_from_tags, tags_from_spans


def _char_offsets(tokens: list[str]) -> tuple[str, list[tuple[str, int, int]]]:
    text, toks, pos = "", [], 0
    for t in tokens:
        toks.append((t, pos, pos + len(t)))
        text += t + " "
        pos += len(t) + 1
    return text, toks


class SciSpacyNER:
    MAP = {"CHEMICAL": "MEDICATION", "DISEASE": "DISEASE"}

    def __init__(self, model: str = "en_ner_bc5cdr_md"):
        self.nlp = spacy.load(model)

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        out = []
        docs = (Doc(self.nlp.vocab, words=t) for t in batch)
        for doc in self.nlp.pipe(docs, batch_size=256):
            spans = [(e.start, e.end, self.MAP[e.label_]) for e in doc.ents if e.label_ in self.MAP]
            out.append(tags_from_spans(len(doc), spans))
        return out


class PresidioNER:
    def __init__(self, threshold: float = 0.5):
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        provider = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]})
        self.engine = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
        self.threshold = threshold

    def person_char_spans(self, text: str) -> list[tuple[int, int]]:
        res = self.engine.analyze(text=text, entities=["PERSON"], language="en", score_threshold=self.threshold)
        return [(r.start, r.end) for r in res]

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        out = []
        for tokens in batch:
            text, toks = _char_offsets(tokens)
            spans = char_spans_to_token_spans(toks, [(s, e, "PATIENT") for s, e in self.person_char_spans(text)])
            out.append(tags_from_spans(len(tokens), spans))
        return out


class HunFlairNER:
    MAP = {"Disease": "DISEASE", "Chemical": "MEDICATION"}

    def __init__(self):
        from flair.nn import Classifier

        self.tagger = Classifier.load("hunflair2")

    def predict(self, batch: list[list[str]], mini_batch_size: int = 64) -> list[list[str]]:
        from flair.data import Sentence

        sents = [Sentence(t) for t in batch]
        self.tagger.predict(sents, mini_batch_size=mini_batch_size)
        out = []
        for s, toks in zip(sents, batch):
            spans = []
            for label in s.get_labels():
                etype = self.MAP.get(label.value)
                if etype is None:
                    continue
                idx = [tok.idx - 1 for tok in label.data_point.tokens]
                spans.append((min(idx), max(idx) + 1, etype))
            out.append(tags_from_spans(len(toks), spans))
        return out


class ComboNER:
    """scispaCy + Presidio + rule-based dosage patterns, merged without overlaps."""

    def __init__(self):
        from .rules import RuleNER

        self.sci = SciSpacyNER()
        self.presidio = PresidioNER()
        self.rules = RuleNER()

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        sci, per, rule = self.sci.predict(batch), self.presidio.predict(batch), self.rules.predict(batch)
        out = []
        for toks, a, b, c in zip(batch, sci, per, rule):
            spans, taken = [], [False] * len(toks)
            ordered = [s for s in spans_from_tags(c) if s[2] == "DOSAGE"] + spans_from_tags(b) + spans_from_tags(a) + \
                [s for s in spans_from_tags(c) if s[2] == "SYMPTOM"]
            for s, e, t in ordered:
                if not any(taken[s:e]):
                    spans.append((s, e, t))
                    for i in range(s, e):
                        taken[i] = True
            out.append(tags_from_spans(len(toks), spans))
        return out


if __name__ == "__main__":
    from ..evaluate import evaluate_model

    evaluate_model("L1-scispacy-bc5cdr", SciSpacyNER().predict, extra={"level": 1, "family": "toolkit"})
    evaluate_model("L1-presidio", PresidioNER().predict, test_sets=["synthetic", "gold"], extra={"level": 1, "family": "toolkit"})
    evaluate_model("L1-toolkit-combo", ComboNER().predict, extra={"level": 1, "family": "toolkit"})
