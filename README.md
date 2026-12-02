# nmf-topic-model

Topic modeling from scratch: TF-IDF matrix plus NMF with multiplicative updates in numpy, checked against sklearn's NMF on the same matrix.

## Real output (python demo.py, 8 short synthetic documents about sports, politics and markets)

```
mine, top terms per topic:
  topic 0: ['law', 'government', 'senate', 'policy', 'vote', 'debate']
  topic 1: ['goal', 'league', 'play', 'match', 'team', 'season']
  topic 2: ['investors', 'market', 'price', 'shares', 'stock', 'trading']
reconstruction error: 1.7906 -> 0.7440
doc -> topic: [1, 1, 0, 0, 2, 2, 1, 0]
sklearn, top terms per topic:
  topic 0: ['law', 'government', 'senate', 'policy', 'vote', 'debate']
  topic 1: ['goal', 'league', 'play', 'match', 'team', 'season']
  topic 2: ['investors', 'market', 'price', 'shares', 'stock', 'trading']
```

## What the output shows

- The three recovered topics are exactly the three planted themes, and sklearn's NMF recovers the same top terms on the same matrix.
- Reconstruction error (Frobenius norm of X - W H) drops from 1.79 to 0.74 over 300 iterations.
- Doc -> topic assignments group the two sports, two politics, two market docs correctly (topics 1, 0, 2) plus the extra sports and politics docs.

## Honest limits

- 8 toy documents with cleanly separated vocabularies. Real corpora need more topics, regularization, and the topics are far less clean.
- Multiplicative updates can hit local minima; different seeds can permute or split topics.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 5 tests
```
