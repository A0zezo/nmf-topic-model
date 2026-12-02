import numpy as np, pytest
from nmf import nmf, tfidf_matrix, top_terms, doc_topics


def corpus():
    docs = ["goal goal match play", "election vote law", "goal play match", "vote law senate"]
    toks = [d.split() for d in docs]
    vocab = sorted(set(w for t in toks for w in t))
    return tfidf_matrix(toks, vocab), vocab


def test_tfidf_shape_and_nonneg():
    X, vocab = corpus()
    assert X.shape == (4, len(vocab)) and (X >= 0).all()


def test_error_decreases():
    X, _ = corpus()
    _, _, errs = nmf(X, 2, iters=50, seed=1)
    assert errs[-1] < errs[0]


def test_shapes_and_nonneg():
    X, _ = corpus()
    W, H, _ = nmf(X, 2, iters=10, seed=2)
    assert W.shape == (4, 2) and H.shape == (2, X.shape[1])
    assert (W >= 0).all() and (H >= 0).all()


def test_topics_are_separable():
    X, vocab = corpus()
    W, H, _ = nmf(X, 2, iters=300, seed=0)
    dt = doc_topics(W)
    assert dt[0] == dt[2] and dt[1] == dt[3] and dt[0] != dt[1]


def test_top_terms_known_word():
    X, vocab = corpus()
    _, H, _ = nmf(X, 2, iters=300, seed=0)
    flat = [w for ts in top_terms(H, vocab, 3) for w in ts]
    assert any(w in flat for w in ("goal", "match")) and any(w in flat for w in ("vote", "law"))
