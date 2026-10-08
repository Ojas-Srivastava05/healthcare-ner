"""Template-based synthetic clinical notes with automatic BIO labels.

Real case reports are de-identified, so they never contain patient names. These notes add
``PATIENT`` (and extra ``DOSAGE``) supervision. To keep the synthetic test set honest:

* train and test use **disjoint templates**, and
* 20% of drugs, diseases and symptoms are held out and only appear in the test notes,
  so the synthetic test measures generalisation rather than template memorisation.

Notes also carry context labels (negated / family history / hypothetical) and
medication-dosage links, which the clinical context layer is evaluated on.
"""
from __future__ import annotations

import random
import re

from faker import Faker

from ..tagging import tokenize
from .lexicons import DISEASES, DRUGS, DURATIONS, FREQUENCIES, ROUTES, SYMPTOMS

TRAIN_TEMPLATES = [
    "{PATIENT}, a {AGE}-year-old {SEX}, presented with {SYMPTOM} and {SYMPTOM} for {DUR}.",
    "Patient {PATIENT} was diagnosed with {DISEASE} and started on {RX} {FREQ}.",
    "{PATIENT} reports {SYMPTOM} but denies {NEG_SYMPTOM}.",
    "Mr. {PATIENT} has a history of {DISEASE} and takes {RX} {FREQ}.",
    "Ms. {PATIENT} was admitted on {DATE} with {SYMPTOM}; a diagnosis of {DISEASE} was made.",
    "The patient was given {DOSE_MED} {ROUTE} for {SYMPTOM}.",
    "No evidence of {NEG_DISEASE} was found on examination.",
    "{PATIENT}'s mother had {FAM_DISEASE}.",
    "Family history is significant for {FAM_DISEASE}.",
    "Discharge medications: {RX} {FREQ} and {RX} {FREQ}.",
    "{PATIENT} complained of {SYMPTOM}, {SYMPTOM} and {SYMPTOM}.",
    "She was treated with {MED} for presumed {DISEASE}.",
    "He was switched from {MED} to {RX} because of {SYMPTOM}.",
    "Assessment: {DISEASE}. Plan: continue {RX} {FREQ}.",
    "{PATIENT} denies {NEG_SYMPTOM} or {NEG_SYMPTOM}.",
    "On arrival, {PATIENT} had {SYMPTOM} and was febrile.",
    "If symptoms worsen, consider {HYP_DISEASE}.",
    "Rule out {HYP_DISEASE}.",
    "{MED} was discontinued after {PATIENT} developed {SYMPTOM}.",
    "Known case of {DISEASE} on {RX} {FREQ} for {DUR}.",
    "Prescribed {RX} {ROUTE} {FREQ} for {DUR}.",
    "{PATIENT} was found to have {DISEASE} complicated by {DISEASE}.",
    "The patient, {PATIENT}, is a {AGE}-year-old {SEX} with {DISEASE}.",
    "Chief complaint: {SYMPTOM} since {DUR}.",
    "There is no history of {NEG_DISEASE}.",
    "Negative for {NEG_SYMPTOM}.",
    "{PATIENT} was counselled about {DISEASE} and advised to take {DOSE_MED} {FREQ}.",
    "Started empirical {MED} and {MED} for suspected {HYP_DISEASE}.",
    "Follow-up visit for {PATIENT}: {SYMPTOM} has resolved on {RX}.",
    "Allergic to {MED}; developed {SYMPTOM} after the first dose.",
    "Her father was diagnosed with {FAM_DISEASE} at age {AGE}.",
    "{PATIENT} presented to the emergency department with acute {SYMPTOM}.",
    "Received {DOSE_MED} {ROUTE} in the ambulance.",
    "Impression: {DISEASE} with associated {SYMPTOM}.",
    "Dose of {MED} was increased to {DOSE} {FREQ}.",
    "{PATIENT} has been taking {MED} {DOSE} {FREQ} without {NEG_SYMPTOM}.",
    "Mrs. {PATIENT} has {DISEASE}, {DISEASE} and {DISEASE}.",
    "The rash was attributed to {MED}.",
    "Screening was negative for {NEG_DISEASE}.",
    "Patient name: {PATIENT}. Diagnosis: {DISEASE}. Medication: {RX}.",
    "{PATIENT} tolerated {RX} well with improvement in {SYMPTOM}.",
    "Possible {HYP_DISEASE}; awaiting cultures.",
    "Labs were consistent with {DISEASE}; {MED} was initiated.",
    "{PATIENT} experienced {SYMPTOM} two hours after {DOSE_MED}.",
    "Continue home medications including {RX} and {RX}.",
]

TEST_TEMPLATES = [
    "{PATIENT}, {AGE}, came in with {SYMPTOM} after {DUR} of {SYMPTOM}.",
    "Diagnosis today: {DISEASE}. Prescription: {RX} {FREQ} for {DUR}.",
    "{PATIENT} has no {NEG_SYMPTOM} and no {NEG_SYMPTOM}.",
    "We gave {PATIENT} {DOSE_MED} {ROUTE}.",
    "History notable for {DISEASE}; currently on {MED}.",
    "A sibling of {PATIENT} has {FAM_DISEASE}.",
    "Concern for {HYP_DISEASE}, will obtain imaging.",
    "Treatment with {RX} was started for {DISEASE}.",
    "{PATIENT} returned with worsening {SYMPTOM} despite {MED}.",
    "Absence of {NEG_DISEASE} was confirmed.",
    "Medication list for {PATIENT}: {RX}, {RX}.",
    "Symptoms included {SYMPTOM}, {SYMPTOM} and mild {SYMPTOM}.",
    "Dr. Rao reviewed {PATIENT} for {DISEASE} and reduced {MED} to {DOSE}.",
    "Suspected {HYP_DISEASE} in a patient with {DISEASE}.",
    "{PATIENT} took {DOSE_MED} at home before arrival.",
]

_SLOT_RE = re.compile(r"\{([A-Z_]+)\}")
_CONTEXT = {"NEG_SYMPTOM": "negated", "NEG_DISEASE": "negated", "FAM_DISEASE": "family", "HYP_DISEASE": "hypothetical"}


def _split_vocab(items: list[str], rng: random.Random, holdout: float = 0.2) -> tuple[list[str], list[str]]:
    items = sorted(items)
    rng.shuffle(items)
    k = int(len(items) * holdout)
    return items[k:], items[:k]


class SyntheticGenerator:
    def __init__(self, seed: int = 13, split: str = "train"):
        self.rng = random.Random(seed)
        vocab_rng = random.Random(1234)  # identical vocabulary split for train and test
        drugs_tr, drugs_te = _split_vocab(list(DRUGS), vocab_rng)
        dis_tr, dis_te = _split_vocab(DISEASES, vocab_rng)
        sym_tr, sym_te = _split_vocab(SYMPTOMS, vocab_rng)
        if split == "train":
            self.drugs, self.diseases, self.symptoms = drugs_tr, dis_tr, sym_tr
            self.templates = TRAIN_TEMPLATES
            locales = ["en_US", "en_GB", "en_IN"]
        else:
            # test notes mix seen and held-out vocabulary
            self.drugs, self.diseases, self.symptoms = drugs_tr + drugs_te, dis_tr + dis_te, sym_tr + sym_te
            self.templates = TEST_TEMPLATES
            locales = ["en_US", "en_IN", "en_AU", "en_CA"]
        self.faker = Faker(locales)
        self.faker.seed_instance(seed)

    def _name(self) -> str:
        style = self.rng.random()
        if style < 0.6:
            return f"{self.faker.first_name()} {self.faker.last_name()}"
        if style < 0.85:
            return self.faker.last_name()
        return f"{self.faker.first_name()} {self.faker.last_name()} {self.faker.last_name()}"

    def _fill(self, slot: str) -> list[tuple[str, str | None]]:
        """Return ``[(text, entity_type_or_None), ...]`` fragments for one slot."""
        r = self.rng
        if slot == "PATIENT":
            return [(self._name(), "PATIENT")]
        if slot in ("DISEASE", "NEG_DISEASE", "FAM_DISEASE", "HYP_DISEASE"):
            return [(r.choice(self.diseases), "DISEASE")]
        if slot in ("SYMPTOM", "NEG_SYMPTOM"):
            return [(r.choice(self.symptoms), "SYMPTOM")]
        if slot == "MED":
            return [(self._drug_case(r.choice(self.drugs)), "MEDICATION")]
        if slot == "DOSE":
            return [(r.choice(DRUGS[r.choice(self.drugs)]), "DOSAGE")]
        if slot == "RX":
            drug = r.choice(self.drugs)
            return [(self._drug_case(drug), "MEDICATION"), (" ", None), (r.choice(DRUGS[drug]), "DOSAGE")]
        if slot == "DOSE_MED":
            drug = r.choice(self.drugs)
            return [(r.choice(DRUGS[drug]), "DOSAGE"), (" of ", None), (self._drug_case(drug), "MEDICATION")]
        if slot == "AGE":
            return [(str(r.randint(18, 92)), None)]
        if slot == "SEX":
            return [(r.choice(["man", "woman", "male", "female"]), None)]
        if slot == "FREQ":
            return [(r.choice(FREQUENCIES), None)]
        if slot == "ROUTE":
            return [(r.choice(ROUTES), None)]
        if slot == "DUR":
            return [(r.choice(DURATIONS), None)]
        if slot == "DATE":
            return [(self.faker.date_this_decade().strftime(r.choice(["%d %B %Y", "%m/%d/%Y", "%B %d"])), None)]
        raise KeyError(slot)

    def _drug_case(self, drug: str) -> str:
        return drug.capitalize() if self.rng.random() < 0.3 else drug

    def render(self, template: str, idx: int, split: str) -> dict:
        tokens: list[str] = []
        spans: list[tuple[int, int, str]] = []
        context: list[list] = []
        relations: list[list] = []

        def add_text(text: str, etype: str | None) -> tuple[int, int]:
            start = len(tokens)
            tokens.extend(t for t, _, _ in tokenize(text))
            if etype:
                spans.append((start, len(tokens), etype))
            return start, len(tokens)

        pos = 0
        for m in _SLOT_RE.finditer(template):
            add_text(template[pos:m.start()], None)
            slot = m.group(1)
            frag_spans = {}
            for text, etype in self._fill(slot):
                s, e = add_text(text, etype)
                if etype:
                    frag_spans[etype] = [s, e]
            if slot in _CONTEXT:
                s, e = next(iter(frag_spans.values()))
                context.append([s, e, _CONTEXT[slot]])
            if "DOSAGE" in frag_spans and "MEDICATION" in frag_spans:
                relations.append([frag_spans["DOSAGE"], frag_spans["MEDICATION"]])
            pos = m.end()
        add_text(template[pos:], None)

        tags = ["O"] * len(tokens)
        for s, e, t in spans:
            tags[s] = f"B-{t}"
            for i in range(s + 1, e):
                tags[i] = f"I-{t}"
        return {
            "id": f"synthetic-{split}-{idx}",
            "source": "synthetic",
            "doc_id": f"synthetic-{split}-{idx}",
            "tokens": tokens,
            "tags": tags,
            "relations": relations,
            "context": context,
        }

    def generate(self, n: int, split: str) -> list[dict]:
        return [self.render(self.rng.choice(self.templates), i, split) for i in range(n)]


def generate_splits(n_train: int = 3000, n_dev: int = 300, n_test: int = 600, seed: int = 13) -> dict[str, list[dict]]:
    return {
        "train": SyntheticGenerator(seed, "train").generate(n_train, "train"),
        "dev": SyntheticGenerator(seed + 1, "train").generate(n_dev, "dev"),
        "test": SyntheticGenerator(seed + 2, "test").generate(n_test, "test"),
    }


if __name__ == "__main__":
    for r in generate_splits(5, 2, 5)["test"]:
        print(" ".join(f"{t}/{g}" if g != "O" else t for t, g in zip(r["tokens"], r["tags"])), r["context"], r["relations"])
