#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nasib_evidence.py  —  Supplementary, interpretable evidence for Nasib 1.0.0
===========================================================================
Two kinds of evidence, both based on EXCLUSIVITY (a feature is evidence for candidate A only if it
occurs in A's reference text and in no other candidate's):

  1. Exclusive vocabulary enrichment:  how many of the text's word types occur only in A's reference,
     compared with the number expected from the size of each candidate's exclusive vocabulary
     (z = (observed - expected) / sqrt(expected)).
  2. Exclusive word n-grams (default n = 4 and 8): the number of the text's n-grams found only in A's
     reference, and the share of the text's tokens covered by them.

IMPORTANT interpretation notes
  * A long exclusive n-gram shared with A's reference indicates TEXTUAL DEPENDENCE (an author reusing a
    formula, or copying/quoting a source); common authorship is read from the stylistic evidence.
  * Evidence is sparse: most chunks carry none; it complements the stylistic score.
  * Thresholds are calibrated on held-out data (nasib_validate.py).
Only numpy and the standard library are required. No dependency on Nasib.py.
"""
import re
import math
from collections import Counter, defaultdict
import numpy as np

NS_DEFAULT = (4, 8)

# Light stemming for exclusivity: one clitic group in front, one pronoun/ending behind (stem >= 3 letters).
# Input words are already normalized by Nasib (alef/teh marbuta/yeh unified).
_PRE = re.compile(r'^(?:[وف])?(?:بال|كال|لل|ال|[بكل])?')
_SUF = re.compile(r'(?:هما|هم|هن|ها|كم|كن|نا|ان|ين|ون|ات|ه|ك|ي)$')


def light_stem(w: str) -> str:
    s = w
    m = _PRE.match(w)
    if m and m.group(0) and len(w) - len(m.group(0)) >= 3:
        s = w[len(m.group(0)):]
    m = _SUF.search(s)
    if m and len(s) - len(m.group(0)) >= 3:
        s = s[:-len(m.group(0))]
    return s


_MK_PRE = r'^(?:[وف])?(?:لي|بال|كال|لل|ال|[بكلس])?(?:[يتنام])?'
_MK_SUF = r'(?:ت|وا|و|ا|ان|ون|ين|ات|ة|ه|ي)?(?:ني|نا|ك|كم|كن|ها|هما|هم|هن|ه)?$'


def marker_regex(marker: str, normalize):
    """Compile a user marker. Plain word -> the word with prefixes, verbal/participle letters, inflection and
    pronoun endings (derived forms); '=word' -> exact word; 're:pattern' -> a regular expression on normalized text."""
    m = marker.strip()
    if m.startswith('re:'):
        return re.compile(m[3:])
    if m.startswith('='):
        return re.compile('^' + re.escape(re.sub(r'[^\w]', '', normalize(m[1:]))) + '$')
    core = re.sub(r'[^\w]', '', normalize(m))
    return re.compile(_MK_PRE + re.escape(core) + _MK_SUF)
_MASK = (1 << 64) - 1


def _hashes(tokens, n):
    if len(tokens) < n:
        return np.zeros(0, dtype=np.uint64)
    return np.array([hash(tuple(tokens[i:i + n])) & _MASK for i in range(len(tokens) - n + 1)], dtype=np.uint64)


class AuthorPart:
    """Pre-computed reference material of one candidate (vocabulary + sorted n-gram hashes)."""

    def __init__(self, tokens, ns=NS_DEFAULT):
        self.n_tokens = len(tokens)
        self.vocab = set(tokens)
        self.stems = {light_stem(t) for t in self.vocab}
        self.grams = {n: np.unique(_hashes(tokens, n)) for n in ns}


class ReferenceIndex:
    def __init__(self, parts: dict, ns=NS_DEFAULT):
        self.parts, self.ns = parts, ns
        cnt = Counter()
        for p in parts.values():
            cnt.update(p.vocab)
        self._type_count = cnt
        scnt = Counter()
        for p in parts.values():
            scnt.update(p.stems)
        self._stem_count = scnt
        self.ex_size_stem = {a: sum(1 for w in p.stems if scnt[w] == 1) for a, p in parts.items()}
        self.ex_size = {a: sum(1 for w in p.vocab if cnt[w] == 1) for a, p in parts.items()}

    @staticmethod
    def _member(arr, H):
        if len(arr) == 0 or len(H) == 0:
            return np.zeros(len(H), dtype=bool)
        idx = np.searchsorted(arr, H)
        idx[idx >= len(arr)] = len(arr) - 1
        return arr[idx] == H

    def stats(self, tokens):
        """Evidence statistics of a token list against every candidate."""
        authors = sorted(self.parts)
        out = {a: dict(vocab_hits=0, vocab_expected=0.0, vocab_z=0.0) for a in authors}
        T = set(tokens)
        owner = {}
        for w in T:
            if self._type_count.get(w, 0) == 1:
                for a in authors:
                    if w in self.parts[a].vocab:
                        owner[w] = a
                        break
        s_owner = {}
        for w in {light_stem(t) for t in T}:
            if self._stem_count.get(w, 0) == 1:
                for a in authors:
                    if w in self.parts[a].stems:
                        s_owner[w] = a
                        break
        s_hits = Counter(s_owner.values())
        s_total, s_tot_ex = sum(s_hits.values()), (sum(self.ex_size_stem.values()) or 1)
        for a in authors:
            s_exp = s_total * self.ex_size_stem[a] / s_tot_ex
            out[a]['svocab_hits'] = s_hits.get(a, 0)
            out[a]['svocab_z'] = (s_hits.get(a, 0) - s_exp) / np.sqrt(s_exp) if s_exp > 0 else 0.0
        hits = Counter(owner.values())
        total_hits = sum(hits.values())
        tot_ex = sum(self.ex_size.values()) or 1
        for a in authors:
            exp = total_hits * self.ex_size[a] / tot_ex
            out[a]['vocab_hits'] = hits.get(a, 0)
            out[a]['vocab_expected'] = exp
            out[a]['vocab_z'] = (hits.get(a, 0) - exp) / np.sqrt(exp) if exp > 0 else 0.0
        for n in self.ns:
            H = _hashes(tokens, n)
            if len(H) == 0:
                for a in authors:
                    out[a][f'n{n}'] = 0; out[a][f'cov{n}'] = 0.0
                continue
            M = np.vstack([self._member(self.parts[a].grams[n], H) for a in authors])
            excl = M.sum(0) == 1
            for ai, a in enumerate(authors):
                pos = np.where(M[ai] & excl)[0]
                out[a][f'n{n}'] = int(len(pos))
                if len(pos):
                    diff = np.zeros(len(tokens) + 1, dtype=np.int32)
                    for p in pos:
                        diff[p] += 1; diff[p + n] -= 1
                    out[a][f'cov{n}'] = float((np.cumsum(diff)[:-1] > 0).mean())
                else:
                    out[a][f'cov{n}'] = 0.0
        return out

    def rare_terms(self, tokens, max_holders=3, min_len=4, top=8):
        """Stems of the text found in at most `max_holders` candidates. For each candidate holding them:
        [(stem, count in the text, number of holders, most frequent surface forms)], best first."""
        authors = sorted(self.parts)
        n_auth = max(1, len(authors))
        forms = defaultdict(Counter)
        for t in tokens:
            forms[light_stem(t)][t] += 1
        res = defaultdict(list)
        for st, fc in forms.items():
            if len(st) < min_len:
                continue
            holders = [a for a in authors if st in self.parts[a].stems]
            if 1 <= len(holders) <= max_holders:
                c = sum(fc.values())
                for a in holders:
                    res[a].append((st, c, len(holders), [f for f, _ in fc.most_common(3)]))
        return {a: sorted(v, key=lambda r: -(r[1] * math.log(n_auth / r[2])))[:top] for a, v in res.items()}

    def exclusive_runs(self, tokens, author, n=None, min_len=0):
        """Maximal runs of consecutive tokens covered by n-grams exclusive to `author`
        (for philological inspection). Returns [(start, length, phrase)] sorted by length."""
        n = n or self.ns[-1]
        authors = sorted(self.parts)
        H = _hashes(tokens, n)
        if len(H) == 0:
            return []
        M = np.vstack([self._member(self.parts[a].grams[n], H) for a in authors])
        excl = (M.sum(0) == 1) & M[authors.index(author)]
        cov = np.zeros(len(tokens), dtype=bool)
        for p in np.where(excl)[0]:
            cov[p:p + n] = True
        runs, i = [], 0
        while i < len(cov):
            if cov[i]:
                j = i
                while j < len(cov) and cov[j]:
                    j += 1
                if j - i >= max(min_len, n):
                    runs.append((i, j - i, ' '.join(tokens[i:j])))
                i = j
            else:
                i += 1
        return sorted(runs, key=lambda r: -r[1])
