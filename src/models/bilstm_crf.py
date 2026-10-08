"""Level 3 - BiLSTM-CRF with character CNN (Lample et al. 2016; Ma & Hovy 2016).

Architecture per token::

    word embedding (100d, optionally pretrained) ++ char-CNN (30d chars, 50 filters, width 3)
    -> BiLSTM (2 x 100) -> linear emission scores -> CRF (learned transition matrix, Viterbi)

The embedding ablation compares how the word embeddings are initialised:
``random``, ``word2vec`` / ``fasttext`` (trained on our own training sentences),
``glove`` (GloVe 6B 100d, general domain) and ``pubmed_w2v`` (word2vec trained on ~2M PubMed
abstract sentences, a lightweight stand-in for the 13 GB BioWordVec release).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..config import ID2LABEL, LABEL2ID, LABELS, SOURCE_ENTITY_TYPES, TEST_SETS, set_seed
from ..io_utils import load_split, write_jsonl
from ..tagging import repair_bio, spans_from_tags

PAD, UNK = "<pad>", "<unk>"


def norm_word(w: str) -> str:
    return "0" if w.isdigit() else w.lower()


class Vocab:
    def __init__(self, items: list[str]):
        self.itos = [PAD, UNK] + items
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def get(self, s: str) -> int:
        return self.stoi.get(s, 1)


class BiLSTMCRF(nn.Module):
    def __init__(self, n_words: int, n_chars: int, n_tags: int, word_dim=100, char_dim=30, char_filters=50,
                 hidden=200, dropout=0.5):
        super().__init__()
        from torchcrf import CRF

        self.word_emb = nn.Embedding(n_words, word_dim, padding_idx=0)
        self.char_emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.char_cnn = nn.Conv1d(char_dim, char_filters, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(word_dim + char_filters, hidden // 2, batch_first=True, bidirectional=True)
        self.emissions = nn.Linear(hidden, n_tags)
        self.crf = CRF(n_tags, batch_first=True)

    def _features(self, words, chars):
        b, t, c = chars.shape
        ch = self.char_emb(chars.view(b * t, c)).transpose(1, 2)
        ch = torch.relu(self.char_cnn(ch)).max(dim=2).values.view(b, t, -1)
        x = torch.cat([self.word_emb(words), ch], dim=-1)
        out, _ = self.lstm(self.dropout(x))
        return self.emissions(self.dropout(out))

    def loss(self, words, chars, tags, mask):
        return -self.crf(self._features(words, chars), tags, mask=mask, reduction="mean")

    def decode(self, words, chars, mask):
        return self.crf.decode(self._features(words, chars), mask=mask)


class Encoder:
    def __init__(self, word_vocab: Vocab, char_vocab: Vocab, max_word_len: int = 20):
        self.wv, self.cv, self.max_word_len = word_vocab, char_vocab, max_word_len

    def batch(self, token_lists: list[list[str]], tag_lists: list[list[str]] | None = None, device="cpu"):
        n = max(len(t) for t in token_lists)
        c = min(self.max_word_len, max(len(w) for t in token_lists for w in t))
        words = torch.zeros(len(token_lists), n, dtype=torch.long)
        chars = torch.zeros(len(token_lists), n, c, dtype=torch.long)
        mask = torch.zeros(len(token_lists), n, dtype=torch.bool)
        tags = torch.zeros(len(token_lists), n, dtype=torch.long)
        for i, toks in enumerate(token_lists):
            for j, w in enumerate(toks):
                words[i, j] = self.wv.get(norm_word(w))
                for k, ch in enumerate(w[:c]):
                    chars[i, j, k] = self.cv.get(ch)
                mask[i, j] = True
                if tag_lists is not None:
                    tags[i, j] = LABEL2ID[tag_lists[i][j]]
        return words.to(device), chars.to(device), tags.to(device), mask.to(device)


def build_vocabs(train: list[dict], extra_words: list[str] | None = None) -> tuple[Vocab, Vocab]:
    wc = Counter(norm_word(w) for r in train for w in r["tokens"])
    words = sorted(wc)
    if extra_words:
        known = set(words)
        words += [w for w in extra_words if w not in known]
    chars = sorted({ch for r in train for w in r["tokens"] for ch in w})
    return Vocab(words), Vocab(chars)


# --------------------------------------------------------------------------- embeddings

def load_pretrained_vectors(kind: str, train: list[dict], cache_dir: str = os.path.join(os.environ.get("TMPDIR", "/tmp"), "ner_emb")) -> dict[str, np.ndarray] | None:
    if kind == "random":
        return None
    os.makedirs(cache_dir, exist_ok=True)
    cache = Path(cache_dir) / f"{kind}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return dict(zip(z["words"].tolist(), z["vectors"]))
    vectors = _compute_vectors(kind, train)
    words = list(vectors)
    np.savez(cache, words=np.array(words, dtype=object), vectors=np.stack([vectors[w] for w in words]))
    return vectors


def _compute_vectors(kind: str, train: list[dict]) -> dict[str, np.ndarray]:
    sentences = [[norm_word(w) for w in r["tokens"]] for r in train]
    if kind in ("word2vec", "fasttext"):
        from gensim.models import FastText, Word2Vec

        cls = Word2Vec if kind == "word2vec" else FastText
        m = cls(sentences=sentences, vector_size=100, window=5, min_count=1, sg=1, epochs=10, workers=4, seed=13)
        return {w: m.wv[w] for w in m.wv.index_to_key}
    if kind == "glove":
        import gensim.downloader as api

        kv = api.load("glove-wiki-gigaword-100")
        return {w: kv[w] for w in kv.index_to_key}
    if kind == "pubmed_w2v":
        from datasets import load_dataset
        from gensim.models import Word2Vec

        from ..tagging import tokenize

        try:
            ds = load_dataset("pietrolesci/pubmed-200k-rct", split="train")
            texts = ds["text"] if "text" in ds.column_names else ds[ds.column_names[0]]
        except Exception as e:  # noqa: BLE001
            print("pubmed-200k-rct unavailable, falling back to pubmed-rct20k:", e)
            ds = load_dataset("armanc/pubmed-rct20k", split="train")
            texts = ds["text"]
        corpus = [[norm_word(t) for t, _, _ in tokenize(x)] for x in texts] + sentences
        print(f"pubmed_w2v corpus: {len(corpus)} sentences", flush=True)
        m = Word2Vec(sentences=corpus, vector_size=100, window=5, min_count=3, sg=1, epochs=5, workers=4, seed=13)
        return {w: m.wv[w] for w in m.wv.index_to_key}
    raise ValueError(kind)


def init_embeddings(model: BiLSTMCRF, vocab: Vocab, vectors: dict[str, np.ndarray] | None) -> float:
    if not vectors:
        return 0.0
    weight = model.word_emb.weight.data
    hits = 0
    for i, w in enumerate(vocab.itos):
        v = vectors.get(w)
        if v is not None and len(v) == weight.shape[1]:
            weight[i] = torch.tensor(v)
            hits += 1
    return hits / len(vocab)


# --------------------------------------------------------------------------- train / predict

def predict(model: BiLSTMCRF, enc: Encoder, token_lists: list[list[str]], device, batch_size: int = 128) -> list[list[str]]:
    model.eval()
    out: list[list[str]] = [[] for _ in token_lists]
    nonempty = [i for i, t in enumerate(token_lists) if t]
    with torch.no_grad():
        for i in range(0, len(nonempty), batch_size):
            idx = nonempty[i:i + batch_size]
            words, chars, _, mask = enc.batch([token_lists[j] for j in idx], device=device)
            for j, seq in zip(idx, model.decode(words, chars, mask)):
                out[j] = repair_bio([ID2LABEL[t] for t in seq])
    return out


def quick_f1(records, preds) -> float:
    tp = fp = fn = 0
    for r, p in zip(records, preds):
        allowed = set(SOURCE_ENTITY_TYPES.get(r["source"], LABELS))
        g = {s for s in spans_from_tags(r["tags"]) if s[2] in allowed}
        q = {s for s in spans_from_tags(p) if s[2] in allowed}
        tp, fp, fn = tp + len(g & q), fp + len(q - g), fn + len(g - q)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def train(run_name: str, embedding: str, out_dir: str, seed: int = 13, epochs: int = 15, train_fraction: float = 1.0,
          save_model: bool = False, vector_cache: dict | None = None) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_recs = load_split("train")
    if train_fraction < 1.0:
        train_recs = random.Random(seed).sample(train_recs, max(1, int(len(train_recs) * train_fraction)))
    dev = load_split("dev")
    random.Random(0).shuffle(dev)
    dev = dev[:3000]

    vectors = vector_cache.get(embedding) if vector_cache is not None and embedding in vector_cache else \
        load_pretrained_vectors(embedding, load_split("train"))
    if vector_cache is not None:
        vector_cache[embedding] = vectors
    # The most frequent pretrained words are added to the vocabulary even if they never occur in
    # training, so unseen test words can still get a meaningful vector (no test data is consulted).
    extra = list(vectors)[:150_000] if vectors else None
    wv, cv = build_vocabs(train_recs, extra)
    enc = Encoder(wv, cv)
    model = BiLSTMCRF(len(wv), len(cv), len(LABELS)).to(device)
    coverage = init_embeddings(model, wv, vectors)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_f1, best_state, history = -1.0, None, []
    t0 = time.time()
    idx = list(range(len(train_recs)))
    for epoch in range(epochs):
        model.train()
        random.Random(seed + epoch).shuffle(idx)
        losses = []
        for i in range(0, len(idx), 32):
            batch = [train_recs[j] for j in idx[i:i + 32]]
            words, chars, tags, mask = enc.batch([r["tokens"] for r in batch], [r["tags"] for r in batch], device)
            loss = model.loss(words, chars, tags, mask)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            losses.append(loss.item())
        f1 = quick_f1(dev, predict(model, enc, [r["tokens"] for r in dev], device))
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "dev_f1": round(f1, 4)})
        print(f"[{run_name}] epoch {epoch + 1} loss {np.mean(losses):.3f} dev F1 {f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_time = time.time() - t0
    model.load_state_dict(best_state)

    pred_dir = Path(out_dir) / "predictions"
    n, tp = 0, 0.0
    for ts in TEST_SETS:
        recs = load_split(f"test_{ts}")
        t1 = time.time()
        preds = predict(model, enc, [r["tokens"] for r in recs], device)
        tp += time.time() - t1
        n += len(recs)
        write_jsonl(({"id": r["id"], "pred": p} for r, p in zip(recs, preds)), pred_dir / f"{run_name}__{ts}.jsonl")
    meta = {
        "level": 3, "family": "bilstm-crf", "embedding": embedding, "seed": seed, "train_fraction": train_fraction,
        "n_train_sentences": len(train_recs), "vocab_size": len(wv), "pretrained_coverage": round(coverage, 4),
        "total_params": sum(p.numel() for p in model.parameters()), "train_time_sec": round(train_time, 1),
        "throughput_sents_per_sec": round(n / tp, 1), "best_dev_f1": round(best_f1, 4), "history": history,
    }
    (pred_dir / f"{run_name}__meta.json").write_text(json.dumps(meta, indent=2))
    if save_model:
        save_dir = Path(out_dir) / "models" / run_name
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / "model.pt")
        (save_dir / "vocab.json").write_text(json.dumps({"words": wv.itos, "chars": cv.itos}))
    return meta


class BiLSTMNER:
    """Local inference wrapper for a saved BiLSTM-CRF."""

    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        v = json.loads((model_dir / "vocab.json").read_text())
        wv, cv = Vocab(v["words"][2:]), Vocab(v["chars"][2:])
        self.enc = Encoder(wv, cv)
        self.model = BiLSTMCRF(len(wv), len(cv), len(LABELS))
        self.model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        return predict(self.model, self.enc, batch, torch.device("cpu"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--embedding", default="random")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--out", default=os.environ.get("NER_OUT", "outputs"))
    a = ap.parse_args()
    print(json.dumps(train(a.run_name, a.embedding, a.out, a.seed, a.epochs, a.train_fraction, a.save_model), indent=2)[:1500])
