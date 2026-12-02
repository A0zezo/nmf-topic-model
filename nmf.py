"""Topic modeling with NMF (multiplicative updates) on a TF-IDF matrix, in numpy."""
from __future__ import annotations
import numpy as np


def tfidf_matrix(docs_tokens: list[list[str]], vocab: list[str]) -> np.ndarray:
    idx = {w: i for i, w in enumerate(vocab)}
    n, v = len(docs_tokens), len(vocab)
    tf = np.zeros((n, v))
    df = np.zeros(v)
    for r, toks in enumerate(docs_tokens):
        for t in set(toks):
            if t in idx:
                df[idx[t]] += 1
        for t in toks:
            if t in idx:
                tf[r, idx[t]] += 1
    tf = tf / np.maximum(tf.sum(1, keepdims=True), 1)
    idf = np.log((1 + n) / (1 + df)) + 1
    return tf * idf


def nmf(X: np.ndarray, k: int, iters: int = 200, seed: int = 0, eps: float = 1e-9):
    rng = np.random.default_rng(seed)
    n, v = X.shape
    W = rng.random((n, k)) + 0.1
    H = rng.random((k, v)) + 0.1
    errs = []
    for _ in range(iters):
        H *= (W.T @ X) / np.maximum(W.T @ (W @ H), eps)
        W *= (X @ H.T) / np.maximum((W @ H) @ H.T, eps)
        errs.append(float(np.linalg.norm(X - W @ H)))
    return W, H, errs


def top_terms(H: np.ndarray, vocab: list[str], n: int = 8) -> list[list[str]]:
    return [[vocab[i] for i in np.argsort(-H[k])[:n]] for k in range(H.shape[0])]


def doc_topics(W: np.ndarray) -> np.ndarray:
    return np.argmax(W, axis=1)
