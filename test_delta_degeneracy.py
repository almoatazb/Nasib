#!/usr/bin/env python3
"""Reproducible illustration of the two-text degeneracy of Burrows' Delta.

With only TWO texts, z-scoring each word over those two texts gives mu=(f1+f2)/2 and
sigma=|f1-f2|/2, hence z1=+1, z2=-1 (or reverse) for EVERY word whose frequencies differ:
|z1-z2| = 2 regardless of how different the texts are. Delta is then constant (2.0) and
carries no stylistic information. Corpus-wide statistics (>=3 reference profiles) do not collapse.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import Nasib as N

S = N.SimilarityEngine

def two_text_zscore_delta(f1, f2):
    d = []
    for w in set(f1) | set(f2):
        a, b = f1.get(w, 0.0), f2.get(w, 0.0)
        mu, sd = (a + b) / 2, abs(a - b) / 2        # population SD over two values
        if sd > 0:
            d.append(abs((a - mu) / sd - (b - mu) / sd))
    return sum(d) / len(d)

A = {'w1': .10, 'w2': .05, 'w3': .02}
B_close = {'w1': .101, 'w2': .049, 'w3': .021}   # almost identical
B_far   = {'w1': .02,  'w2': .20,  'w3': .001}   # very different
print('two-text z-score Delta  (close):', two_text_zscore_delta(A, B_close))
print('two-text z-score Delta  (far)  :', two_text_zscore_delta(A, B_far))
assert abs(two_text_zscore_delta(A, B_close) - two_text_zscore_delta(A, B_far)) < 1e-9

# corpus-wide normalization with 4 reference profiles
refs = {'r1': {'burrows_mfw': {'w1': .09, 'w2': .06, 'w3': .02}},
        'r2': {'burrows_mfw': {'w1': .12, 'w2': .03, 'w3': .01}},
        'r3': {'burrows_mfw': {'w1': .05, 'w2': .10, 'w3': .03}},
        'r4': {'burrows_mfw': {'w1': .15, 'w2': .02, 'w3': .00}}}
stats = S.build_corpus_mfw_stats(refs, top_n=3)
dc, df = S.burrows_delta(A, B_close, stats), S.burrows_delta(A, B_far, stats)
print('corpus-wide Delta       (close):', round(dc, 3))
print('corpus-wide Delta       (far)  :', round(df, 3))
assert dc < df
print('OK: two-text Delta is constant; corpus-wide Delta separates close from far.')
