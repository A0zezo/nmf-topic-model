import re
from sklearn.decomposition import NMF as SkNMF
from nmf import nmf, tfidf_matrix, top_terms, doc_topics

docs = ["team wins match goal league score play season",
        "match goal goal team play league win",
        "election vote policy government senate law debate",
        "government policy vote law senate election",
        "stock market shares price investors trading fund",
        "market price trading shares stock investors",
        "goal league season play team match",
        "senate debate law policy vote government"]
toks = [re.findall(r"[a-z]+", d.lower()) for d in docs]
vocab = sorted(set(w for t in toks for w in t))
X = tfidf_matrix(toks, vocab)
W, H, errs = nmf(X, 3, iters=300, seed=0)
print("mine, top terms per topic:")
for i, ts in enumerate(top_terms(H, vocab, 6)):
    print(f"  topic {i}: {ts}")
print(f"reconstruction error: {errs[0]:.4f} -> {errs[-1]:.4f}")
print("doc -> topic:", doc_topics(W).tolist())
sk = SkNMF(n_components=3, init="random", random_state=0, max_iter=300).fit(X)
print("sklearn, top terms per topic:")
for i, ts in enumerate(top_terms(sk.components_, vocab, 6)):
    print(f"  topic {i}: {ts}")
