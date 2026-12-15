#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nasib_validate.py  —  Evaluation suite for Nasib 1.0.0
=====================================================
Validation of Nasib attributions:

  1. Chunk-level, text-held-out evaluation with cluster-bootstrap CIs
     (leave-one-FILE-out; single-file authors use a first-half / second-half split
     and are labelled 'within-text' because they are NOT independent texts).
  2. Baselines under identical splits: classic Burrows' Delta, function-word cosine,
     word-unigram cosine, char 3/4-gram cosine, linear SVM on char 3-grams.
  3. Ablation (drop one feature / one family), single-feature accuracy, uniform
     and z-scored weightings, weight perturbation, and nested (grouped) weight
     selection so that weights are never tuned and evaluated on the same data.
  4. Author-level holdout (open-set): score of the best candidate when the true
     author is ABSENT from the reference set -> null distribution for unknown texts.
  5. Empirical calibration (logistic on rank-1/rank-2 gap and top score) with
     reliability table, Brier score and ECE.
  6. Chunk-vote stability and calibrated evidence for each unknown text.
  7. Normalization effect report + morphology-heuristic audit sample.
  8. Length curve (--length-curve 500,1000,2000,5000): accuracy versus text length,
     with suggested length thresholds for the evidence tiers.

Usage:  python nasib_validate.py --corpus Corpus --out validation_out [--chunk 2000]
"""
import argparse, csv, json, math, random, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import Nasib as N
import nasib_evidence as EV

COMPS = ['ngram', 'function_words', 'burrows', 'sentence', 'msttr',
         'punctuation', 'morphology', 'connectives', 'word_lengths', 'pos_proxies']
FAMILIES = {
    'lexical (ngram+burrows+function_words+connectives)': ['ngram', 'burrows', 'function_words', 'connectives'],
    'structural (sentence+punctuation+word_lengths)':      ['sentence', 'punctuation', 'word_lengths'],
    'richness (msttr)':                                    ['msttr'],
    'morpho-syntactic proxies (morphology+pos_proxies)':   ['morphology', 'pos_proxies'],
}


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


# ------------------------------------------------------------------ data ------
def load_known(root: Path):
    reader = N.FileReader()
    eng = N.ArabicEngine()
    recs = []
    for fp in sorted((root / 'KnownAuthors').glob('*.txt')):
        raw = reader.read(fp)
        author = N.Nasib._extract_author_from_header(raw)
        if not author:
            author = fp.stem
        author = N.Nasib.canonical_author(author)
        rec_ = dict(author=author, file=fp.name, body=eng.strip_header(raw), group=N.Nasib.file_group(fp.name))
        if eng.declared_translation(raw):          # the header names a translator
            rec_['genre'] = (N.Nasib.TRANSLATED_GENRES or ['scripture_translation'])[0]
        recs.append(rec_)
    ref_dir = root / 'ReferenceTexts'          # known translated / scriptural texts: reference only
    if ref_dir.exists():
        tg = (N.Nasib.TRANSLATED_GENRES or ['scripture_translation'])[0]
        for fp in sorted(ref_dir.glob('*.txt')):
            raw = reader.read(fp)
            recs.append(dict(author='(reference) ' + fp.stem, file=fp.name, body=eng.strip_header(raw),
                             group=N.Nasib.file_group(fp.name), genre=tg))
    return recs


def cap_author_tokens(recs, cap, seed=1, floor=3000):
    """Controlled-size references: authors with more than `cap` tokens are reduced to about `cap` tokens by keeping a seeded
    contiguous segment of each of their texts, in proportion to its length (a text keeps at least `floor` tokens)."""
    import random
    from collections import defaultdict
    rng = random.Random(seed)
    tot = defaultdict(int)
    for r in recs:
        tot[r['author']] += len(r['body'].split())
    out = []
    for r in recs:
        toks = r['body'].split(); n = len(toks); t = tot[r['author']]
        if t <= cap:
            out.append(r); continue
        keep = max(min(n, floor), int(n * cap / t))
        start = rng.randint(0, n - keep) if n > keep else 0
        r2 = dict(r); r2['body'] = ' '.join(toks[start:start + keep]); out.append(r2)
    return out


def load_unknown(root: Path):
    reader = N.FileReader()
    eng = N.ArabicEngine()
    fps = sorted((root / 'UnknownTexts').glob('*.txt'))
    tr = root / 'UnknownTranslated'
    if tr.exists():
        fps += sorted(tr.glob('*.txt'))
    return [dict(file=fp.name, body=eng.strip_header(reader.read(fp))) for fp in fps]


def apply_pool_policy(recs, translated_genres, keep_translated=False):
    """Candidate-pool policy shared with Nasib.py: translated/scriptural files are reference-only;
    labels matching an exclusion pattern and authors below min_profile_tokens are not candidates."""
    tg = set(translated_genres)
    is_ref = lambda r: (r.get('genre') in tg or N.Nasib.reference_label(r['author'])
                        or N.Nasib.reference_file(r['file']))
    ref = [r for r in recs if is_ref(r)]
    pool = recs if keep_translated else [r for r in recs if not is_ref(r)]
    tokens = defaultdict(int)
    for r in pool:
        tokens[r['author']] += len(r['body'].split())
    excluded = {}
    for a, t in tokens.items():
        why = N.Nasib.excluded_label(a)
        if why is None and N.Nasib.MIN_PROFILE_TOKENS and t < N.Nasib.MIN_PROFILE_TOKENS:
            why = f'profile below {N.Nasib.MIN_PROFILE_TOKENS:,} tokens'
        if why:
            excluded[a] = (t, why)
    pool = [r for r in pool if r['author'] not in excluded]
    return pool, ref, excluded


def audit_authors(recs, out):
    """Flags labels that are probably not individual authors, profiles that are too small, and probable
    spelling variants of one author; writes author_audit.csv and a ready-to-edit configuration snippet."""
    import difflib
    tok, files = defaultdict(int), defaultdict(int)
    for r in recs:
        tok[r['author']] += len(r['body'].split()); files[r['author']] += 1
    hints = ['مجهول', 'كتاب مقدس', 'الكتاب المقدس', 'الكنيسة', 'مجموعة من المؤلفين', 'منسوب', 'أحد علماء', 'ناقل', 'مترجم']
    key = N.Nasib.label_key
    rows, aliases, patterns = [], {}, set()
    names = sorted(tok, key=lambda a: -tok[a])
    for a in names:
        flags = []
        hit = [h for h in hints if h in a]
        if hit:
            flags.append('non-author label'); patterns.update(hit)
        if tok[a] < N.Nasib.MIN_PROFILE_TOKENS:
            flags.append(f'below {N.Nasib.MIN_PROFILE_TOKENS:,} tokens')
        for b in names:
            if b == a or tok[b] <= tok[a]:
                continue
            ka, kb = key(a), key(b)
            if difflib.SequenceMatcher(None, ka, kb).ratio() >= 0.82 or (min(len(ka), len(kb)) >= 10 and (ka in kb or kb in ka)):
                flags.append(f'probable variant of: {b}')
                if not hit:
                    aliases[a] = b
                break
        rows.append((a, files[a], tok[a], '; '.join(flags)))
    with open(out / 'author_audit.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['author', 'files', 'tokens', 'flags'])
        w.writerows(rows)
    with open(out / 'file_inventory.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['file', 'author', 'tokens', 'genre'])
        for r in sorted(recs, key=lambda r: (r['author'], r['file'])):
            w.writerow([r['file'], r['author'], len(r['body'].split()), r.get('genre', 'original')])
    snippet = dict(author_aliases=aliases, candidate_exclude_patterns=sorted(patterns))
    json.dump(snippet, open(out / 'author_audit_config_snippet.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    return rows, snippet


_CLEAN_ENG = N.ArabicEngine()
_KEPT = {}


def _kept(tok):
    """1 if the raw whitespace token survives cleaning (so L counts analysed tokens)."""
    r = _KEPT.get(tok)
    if r is None:
        r = _KEPT[tok] = 1 if _CLEAN_ENG.clean(tok) else 0
    return r


def chunk_tokens(toks, L, min_len):
    """Consecutive chunks holding exactly L analysed (cleaned) tokens each; the trailing
    remainder is dropped. If no full chunk exists but >= min_len tokens remain, one chunk."""
    out, cur, n = [], [], 0
    for t in toks:
        cur.append(t); n += _kept(t)
        if n >= L:
            out.append(' '.join(cur)); cur, n = [], 0
    if not out and sum(_kept(t) for t in toks) >= min_len:
        out = [' '.join(toks)]
    return out


def sample(lst, k, rng):
    if len(lst) <= k:
        return list(lst)
    return [lst[i] for i in sorted(rng.sample(range(len(lst)), k))]


OVERLAP = {}
AUTHOR_GROUP = {}          # author -> majority group of his files


def set_author_groups(recs):
    g = defaultdict(Counter)
    for r in recs:
        if r.get('group'):
            g[r['author']][r['group']] += 1
    AUTHOR_GROUP.clear()
    AUTHOR_GROUP.update({a: c.most_common(1)[0][0] for a, c in g.items()})


def scope_same():
    return N.Nasib.CANDIDATE_SCOPE == 'same_group'


def build_overlap(recs, eng):
    """Shared unique 8-word n-grams for every pair of files (one global index). Used to find textual
    reuse inside an author's texts and between authors (collections that contain other authors' works)."""
    files = [r['file'] for r in recs]
    H = [np.unique(EV._hashes(eng.tokens_for_evidence(eng.clean(r['body'])), 8)) for r in recs]
    n = [len(h) for h in H]
    allh = np.concatenate(H) if H else np.zeros(0, dtype=np.uint64)
    fid = np.concatenate([np.full(len(h), i, dtype=np.int32) for i, h in enumerate(H)]) if H else np.zeros(0, dtype=np.int32)
    order = np.argsort(allh, kind='stable')
    allh, fid = allh[order], fid[order]
    brk = np.flatnonzero(allh[1:] != allh[:-1]) + 1
    starts, ends = np.r_[0, brk], np.r_[brk, len(allh)]
    shared = defaultdict(int)
    for m in np.flatnonzero((ends - starts) >= 2):
        fs = [int(x) for x in fid[starts[m]:ends[m]]]
        for a in range(len(fs)):
            for b in range(a + 1, len(fs)):
                shared[(fs[a], fs[b])] += 1
    adj = defaultdict(list)
    for (a, b), s in shared.items():
        adj[a].append((b, s)); adj[b].append((a, s))
    OVERLAP.clear()
    OVERLAP.update(files=files, authors=[r['author'] for r in recs], n=n, idx={f: i for i, f in enumerate(files)}, adj=adj)


def overlap_partners(file, thr=0.0):
    """[(other_file, other_author, coverage_of_file_in_other, coverage_of_other_in_file)] with max coverage >= thr."""
    i = OVERLAP['idx'].get(file)
    if i is None:
        return []
    out = []
    for j, s in OVERLAP['adj'].get(i, []):
        a, b = s / max(1, OVERLAP['n'][i]), s / max(1, OVERLAP['n'][j])
        if max(a, b) >= thr:
            out.append((OVERLAP['files'][j], OVERLAP['authors'][j], a, b))
    return sorted(out, key=lambda t: -max(t[2], t[3]))


def reuse_neighbors(author, thr):
    """Authors owning a file that shares >= thr of its 8-word n-grams with a file of `author`."""
    out = set()
    for f, a in zip(OVERLAP['files'], OVERLAP['authors']):
        if a == author:
            out |= {o_a for _f, o_a, x, y in overlap_partners(f, thr) if o_a != author}
    return out


def build_folds(recs, L, max_probes, min_ref, min_probe, seed, dedup=0.2, scope='any'):
    rng = random.Random(seed)
    eng_ = N.ArabicEngine()
    if not OVERLAP:
        build_overlap(recs, eng_)
    by_a = defaultdict(list)
    for r in recs:
        by_a[r['author']].append(r)
    folds, skipped = [], []
    for r in recs:
        others = [x for x in by_a[r['author']] if x is not r]
        dups = []
        if dedup is not None and dedup > 0:
            near = {f for f, a_, c1, c2 in overlap_partners(r['file'], dedup) if scope == 'any' or a_ == r['author']}
            dups = [x for x in recs if x['file'] in near]
            others = [x for x in others if x['file'] not in near]
        toks = r['body'].split()
        if others:
            mode, ref_texts, ptoks = 'cross-text', [x['body'] for x in others], toks
        else:
            h = len(toks) // 2
            mode, ref_texts, ptoks = 'within-text', [' '.join(toks[:h])], toks[h:]
        ref_len = sum(len(t.split()) for t in ref_texts)
        chunks = chunk_tokens(ptoks, L, min_probe)
        if ref_len < min_ref or not chunks:
            skipped.append((r['author'], r['file'], ref_len, len(ptoks)))
            continue
        folds.append(dict(file=r['file'], author=r['author'], mode=mode, ref_texts=ref_texts,
                          ref_files=[x['file'] for x in others], dup_files=[x['file'] for x in dups],
                          held=r, probes=sample(chunks, max_probes, rng)))
    return folds, skipped


PART_CACHE = {}


def get_part(key, texts, eng):
    """AuthorPart (vocabulary + n-gram hashes) of a reference text set, cached by profile key."""
    p = PART_CACHE.get(key)
    if p is None:
        p = PART_CACHE[key] = EV.AuthorPart(eng.tokens_for_evidence(eng.clean('\n'.join(texts))))
    return p



# --------------------------------------------------------------- scoring ------
def char_ngrams(text, n):
    t = text.replace(' ', '_')
    c = Counter(t[i:i + n] for i in range(len(t) - n + 1))
    return c


SHARED_PROFILE_CACHE = {}


class Scorer:
    """Caches author profiles and scores probes against a reference set."""

    def __init__(self, eng, sim, mfw_top=200):
        self.eng, self.sim, self.mfw_top = eng, sim, mfw_top
        self.cache = SHARED_PROFILE_CACHE
        self.chars = True        # character n-gram profiles are needed only by the baselines

    def profile(self, key, texts):
        if key not in self.cache:
            f = self.eng.extract_all('\n'.join(texts))
            if self.chars:
                f['_c3'] = char_ngrams(f['_cleaned_text'], 3)
                f['_c4'] = char_ngrams(f['_cleaned_text'], 4)
            f['_raw_text'] = None
            f['_cleaned_text'] = None
            self.cache[key] = f
        return self.cache[key]

    def probe_features(self, chunk):
        f = self.eng.extract_all(chunk)
        if self.chars:
            f['_c3'] = char_ngrams(f['_cleaned_text'], 3)
            f['_c4'] = char_ngrams(f['_cleaned_text'], 4)
        return f

    def score_probe(self, fu, profiles, stats_by_n, extra=True):
        """profiles: {author: features}. Returns (raw tensor dict, baseline scores)."""
        raw, base = {}, defaultdict(dict)
        S = self.sim
        stats = stats_by_n[self.mfw_top]
        for a, fk in profiles.items():
            _, _, r = S.score(fu, fk, corpus_stats=stats)
            raw[a] = r
            if extra:
                for n, st in stats_by_n.items():
                    d = S.burrows_delta(fu['burrows_mfw'], fk['burrows_mfw'], st)
                    base[f'delta_classic_{n}'][a] = -d
                base['function_words_cosine'][a] = r['function_words']
                base['word_unigram_cosine'][a] = S.cosine(fu['burrows_mfw'], fk['burrows_mfw'])
                base['char3_cosine'][a] = S.cosine(fu['_c3'], fk['_c3'])
                base['char4_cosine'][a] = S.cosine(fu['_c4'], fk['_c4'])
        return raw, base

    def mfw_stats(self, profiles, ns=(100, 200, 500)):
        return {n: self.sim.build_corpus_mfw_stats(profiles, top_n=n) for n in ns}


def nasib_total(raw_a, w):
    return sum(raw_a[k] * w[k] for k in w)


def aggregate_instances(values, method='best', top_k=2):
    """Aggregate one author's per-file scores using a declared strategy."""
    v = sorted((float(x) for x in values), reverse=True)
    if not v:
        return float('-inf')
    if method == 'best':
        return v[0]
    if method == 'mean':
        return float(np.mean(v))
    if method == 'median':
        return float(np.median(v))
    if method == 'topk_mean':
        return float(np.mean(v[:max(1, int(top_k))]))
    raise ValueError(f'Unknown instance aggregation: {method}')


# ------------------------------------------------------------------ SVM -------
class SvmBaseline:
    def __init__(self, eng, recs, L, min_len, seed, cap=40):
        from sklearn.feature_extraction.text import CountVectorizer
        self.eng, self.seed, self.cap = eng, seed, cap
        self.vec = CountVectorizer(analyzer='char', ngram_range=(3, 3), min_df=3, lowercase=False)
        self.file_chunks = {}
        allc = []
        for r in recs:
            ch = chunk_tokens(r['body'].split(), L, min_len)
            ch = [eng.clean(c).replace(' ', '_') for c in ch]
            self.file_chunks[r['file']] = ch
            allc += ch
        self.vec.fit(allc)
        self.X = {f: self.vec.transform(c) for f, c in self.file_chunks.items()}
        self.L, self.min_len = L, min_len

    def run(self, fold, recs, probe_texts):
        from sklearn.feature_extraction.text import TfidfTransformer
        from sklearn.svm import LinearSVC
        import scipy.sparse as sp
        rng = random.Random(self.seed)
        rows, labels = [], []
        held_author = fold['author']
        by_author = defaultdict(list)
        for r in recs:
            if r['file'] == fold['file'] or r['file'] in fold.get('dup_files', ()):
                continue
            if r['author'] == held_author and fold['mode'] == 'within-text':
                continue
            by_author[r['author']].append(r['file'])
        for a, files in by_author.items():
            idx = [(f, i) for f in files for i in range(self.X[f].shape[0])]
            for f, i in sample(idx, self.cap, rng):
                rows.append(self.X[f][i]); labels.append(a)
        if fold['mode'] == 'within-text':
            ch = chunk_tokens(fold['ref_texts'][0].split(), self.L, 500)
            ch = [self.eng.clean(c).replace(' ', '_') for c in ch]
            if ch:
                M = self.vec.transform(ch)
                for i in sample(list(range(M.shape[0])), self.cap, rng):
                    rows.append(M[i]); labels.append(held_author)
        Xtr = sp.vstack(rows)
        tf = TfidfTransformer(sublinear_tf=True).fit(Xtr)
        clf = LinearSVC(C=1.0, class_weight='balanced', max_iter=5000).fit(tf.transform(Xtr), labels)
        Xp = tf.transform(self.vec.transform([self.eng.clean(t).replace(' ', '_') for t in probe_texts]))
        D = clf.decision_function(Xp)
        return [dict(zip(clf.classes_, d)) for d in D]


# ----------------------------------------------------------- closed set -------
_DUMMY_STATS = {'': (0.0, 1.0)}   # makes S.score cheap when the Burrows part is recomputed separately


def closed_set(recs, args, with_baselines=True, with_svm=True, tag='', with_extras=False, with_evidence=False):
    """Leave-one-file-out, chunk-level evaluation.
    with_extras adds three scoring variants evaluated under the SAME splits:
      instance          : author score = best match among that author's individual files
                          (instead of one merged profile);
      profile_hubnorm   : each candidate's score is standardized by that candidate's own
                          score distribution on chunks of OTHER authors (reduces 'hub'
                          candidates that attract many texts);
      instance_hubnorm  : both.
    The hubness null of a fold never uses the held-out file."""
    eng, sim = N.ArabicEngine(), N.SimilarityEngine()
    sc = Scorer(eng, sim)
    sc.chars = bool(with_baselines)
    folds, skipped = build_folds(recs, args.chunk, args.max_probes, args.min_ref, args.min_probe, args.seed, args.dedup, args.dedup_scope)
    if tag == '':
        for fo_ in folds:
            if fo_['dup_files']:
                log(f'  near-duplicate file(s) removed from the reference of {fo_["file"][:36]}: {len(fo_["dup_files"])}')
        for s in skipped:
            log(f'  skipped fold (insufficient text): {s[0][:30]} | ref={s[2]} tok, probe-pool={s[3]} tok')
    svm = SvmBaseline(eng, recs, args.chunk, args.min_probe, args.seed) if (with_baselines and with_svm) else None
    by_a = defaultdict(list)
    for r in recs:
        by_a[r['author']].append(r)
    full = {a: sc.profile(('full', a), [x['body'] for x in rs]) for a, rs in by_a.items()}
    Wt = dict(sim.WEIGHTS)
    pair_cache = {}
    with_inst = with_extras or getattr(args, 'scoring', 'instance') == 'instance'
    primary_instance = getattr(args, 'scoring', 'instance') == 'instance'
    aggregation = getattr(args, 'scoring_aggregation', 'best')
    top_k = getattr(args, 'scoring_top_k', 2)
    parts_full = {a: get_part(('full', a), [x['body'] for x in rs], eng) for a, rs in by_a.items()} if with_evidence else {}

    def pair_raw(ck, fu, fk, st):
        key = (ck, id(fk))
        base = pair_cache.get(key)
        if base is None:
            base = pair_cache[key] = sim.score(fu, fk, corpus_stats=_DUMMY_STATS)[2]
        r = dict(base)
        d = sim.burrows_delta(fu['burrows_mfw'], fk['burrows_mfw'], st)
        r['burrows'] = 1.0 / (1.0 + d)
        r['burrows_raw_delta'] = d
        return r

    inst_full, negs = {}, []
    if with_inst:
        inst_full = {r['file']: sc.profile(('file', r['file']), [r['body']]) for r in recs}
    if with_extras:
        rng_n = random.Random(args.seed + 7)
        for r in recs:
            for c in sample(chunk_tokens(r['body'].split(), args.chunk, args.min_probe), args.neg_per_file, rng_n):
                negs.append(dict(file=r['file'], author=r['author'], feat=sc.probe_features(c)))
        log(f'  hubness null chunks: {len(negs)}')

    probes = []
    for k, fo in enumerate(folds):
        t0 = time.time()
        profs = dict(full)
        key = ('ref', fo['author'], tuple(sorted(fo['ref_files'])), fo['mode'])
        profs[fo['author']] = sc.profile(key, fo['ref_texts'])
        drop = set(fo['dup_files'])                 # near-duplicates of the held-out file, any author
        gone, reduced = set(), {}
        for a_, rs_ in by_a.items():
            if a_ == fo['author'] or not any(x['file'] in drop for x in rs_):
                continue
            rem_ = [x for x in rs_ if x['file'] not in drop]
            if sum(len(x['body'].split()) for x in rem_) < N.Nasib.MIN_PROFILE_TOKENS:
                gone.add(a_); profs.pop(a_, None)
            else:
                reduced[a_] = rem_
                profs[a_] = sc.profile(('ref', a_, tuple(sorted(x['file'] for x in rem_)), 'x'), [x['body'] for x in rem_])
        fo_group = fo['held'].get('group')
        if scope_same() and fo_group:
            keep = {a_ for a_ in profs if AUTHOR_GROUP.get(a_) == fo_group}
            if fo['author'] in keep and len(keep) >= 2:
                for a_ in [a_ for a_ in profs if a_ not in keep]:
                    profs.pop(a_)
        stats = sc.mfw_stats(profs) if with_baselines else {200: sim.build_corpus_mfw_stats(profs, 200)}
        st = stats[200]
        ev_index = None
        if with_evidence:
            parts = dict(parts_full)
            parts[fo['author']] = get_part(key, fo['ref_texts'], eng)
            for a_ in [a_ for a_ in parts if a_ not in profs]:
                parts.pop(a_, None)
            for a_ in gone:
                parts.pop(a_, None)
            for a_, rem_ in reduced.items():
                parts[a_] = get_part(('ref', a_, tuple(sorted(x['file'] for x in rem_)), 'x'), [x['body'] for x in rem_], eng)
            parts = {a_: p_ for a_, p_ in parts.items() if a_ in profs}
            ev_index = EV.ReferenceIndex(parts)
        svm_scores = svm.run(fo, recs, fo['probes']) if svm else None
        totals_for = null = None
        if with_inst:
            inst = {}
            for a, rs in by_a.items():
                if a not in profs:
                    continue
                if a != fo['author']:
                    inst[a] = [inst_full[x['file']] for x in rs if x['file'] not in drop]
                elif fo['mode'] == 'cross-text':
                    inst[a] = [inst_full[x['file']] for x in rs if x['file'] in set(fo['ref_files'])]
                else:
                    inst[a] = [profs[a]]

            def totals_for(ck, fu, profs=profs, inst=inst):
                tp = {a: nasib_total(pair_raw(ck, fu, profs[a], st), Wt) for a in profs}
                ti = {a: [nasib_total(pair_raw(ck, fu, f, st), Wt) for f in inst[a]] for a in profs}
                return tp, ti

            neg_tot = []
            for i_, n in enumerate(negs if with_extras else []):
                if n['file'] == fo['file']:
                    continue
                tp, ti = totals_for(('n', i_), n['feat'])
                neg_tot.append((n['author'], tp, ti))
            null = {}
            for a in (profs if with_extras else []):
                xp = np.array([tp[a] for au, tp, ti in neg_tot if au != a])
                xi = np.array([max(ti[a]) for au, tp, ti in neg_tot if au != a])
                null[a] = ((xp.mean(), max(xp.std(), 1e-3)), (xi.mean(), max(xi.std(), 1e-3))) if len(xp) >= 5 else None
        for j, ch in enumerate(fo['probes']):
            fu = sc.probe_features(ch)
            raw, base = sc.score_probe(fu, profs, stats, extra=with_baselines)
            rec = dict(file=fo['file'], author=fo['author'], mode=fo['mode'], raw=raw, base=dict(base))
            if svm_scores:
                rec['base']['svm_char3'] = svm_scores[j]
            if ev_index is not None:
                rec['evidence'] = ev_index.stats(eng.tokens_for_evidence(eng.clean(ch)))
            if with_inst:
                tp, ti = totals_for(('p', len(probes)), fu)
                best_i = {a: max(ti[a]) for a in profs}
                primary_i = {a: aggregate_instances(ti[a], getattr(args, 'scoring_aggregation', 'best'),
                                                     getattr(args, 'scoring_top_k', 2)) for a in profs}
                rec['totals'] = primary_i if primary_instance else tp
                ex = {'nasib:instance': best_i,
                      'nasib:instance_mean': {a: float(np.mean(ti[a])) for a in profs},
                      'nasib:instance_median': {a: float(np.median(ti[a])) for a in profs},
                      'nasib:instance_top2_mean': {a: float(np.mean(sorted(ti[a], reverse=True)[:2])) for a in profs},
                      'nasib:instance_top3_mean': {a: float(np.mean(sorted(ti[a], reverse=True)[:3])) for a in profs}}
                if with_extras and all(null[a] for a in profs):
                    ex['nasib:profile_hubnorm'] = {a: (tp[a] - null[a][0][0]) / null[a][0][1] for a in profs}
                    ex['nasib:instance_hubnorm'] = {a: (best_i[a] - null[a][1][0]) / null[a][1][1] for a in profs}
                rec['extra_scores'] = ex
            else:
                rec['totals'] = {a: nasib_total(r_, Wt) for a, r_ in raw.items()}
            probes.append(rec)
        log(f'  fold {k + 1}/{len(folds)} [{fo["mode"]}] {fo["author"][:28]:<28} probes={len(fo["probes"])}  {time.time() - t0:.1f}s')
        # bound memory: fold-specific profiles and per-probe pair scores are not needed again
        for k_ in [k_ for k_ in SHARED_PROFILE_CACHE if isinstance(k_, tuple) and k_ and k_[0] == 'ref']:
            del SHARED_PROFILE_CACHE[k_]
        for k_ in [k_ for k_ in PART_CACHE if isinstance(k_, tuple) and k_ and k_[0] == 'ref']:
            del PART_CACHE[k_]
        for k_ in [k_ for k_ in pair_cache if k_[0][0] == 'p']:
            del pair_cache[k_]
    return probes, folds, skipped, full


# ------------------------------------------------------- genre + error analysis -
def load_genre_map(path, recs):
    """CSV with columns file,genre. Files not listed keep the genre 'original'."""
    gm = {}
    if path:
        with open(path, encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                gm[row['file'].strip()] = row['genre'].strip() or 'original'
    for r in recs:
        r['genre'] = gm.get(r['file'], r.get('genre', 'original'))
    return {r['file']: r['genre'] for r in recs}


def error_analysis(probes, methods, genre_of):
    out = {}
    for m in methods:
        if m not in probes[0].get('_scores', {}) and m not in probes[0].get('base', {}):
            continue
        perfile = defaultdict(lambda: [0, 0, Counter(), ''])
        pred, true, conf = Counter(), Counter(), defaultdict(Counter)
        for p in probes:
            sc = method_scores(p, m, None)
            top = max(sc, key=sc.get)
            d = perfile[p['file']]
            d[0] += int(top == p['author']); d[1] += 1; d[2][top] += 1; d[3] = p['author']
            pred[top] += 1; true[p['author']] += 1; conf[p['author']][top] += 1
        gen = defaultdict(lambda: [0, 0, set()])
        for f, (c, n, cn, au) in perfile.items():
            g = genre_of.get(f, 'original'); gen[g][0] += c; gen[g][1] += n; gen[g][2].add(f)
        out[m] = dict(
            per_file={f: dict(author=au, n=n, acc=c / n, top_predictions=dict(cn.most_common(3))) for f, (c, n, cn, au) in perfile.items()},
            predicted_vs_true={a: dict(true=true.get(a, 0), predicted=pred.get(a, 0), ratio=(pred.get(a, 0) / true[a]) if true.get(a) else None)
                               for a in sorted(set(true) | set(pred))},
            confusion={a: dict(c) for a, c in conf.items()},
            by_genre={g: dict(files=len(fs), probes=n, acc=c / n, wilson=list(wilson(c, n))) for g, (c, n, fs) in gen.items()})
    return out



# --------------------------------------------------------------- metrics ------
def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'),) * 2
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - a) / d, (c + a) / d


def method_scores(p, method, weights):
    if method.startswith('nasib:'):
        return p['_scores'][method]
    return p['base'][method]


def zrow(d):
    v = np.array(list(d.values()), float)
    s = v.std()
    return {a: (x - v.mean()) / (s if s > 1e-12 else 1.0) for a, x in d.items()}


def derive_nasib_variants(probes, weights):
    """Adds probe['_scores'][name] = {author: score} for every Nasib variant."""
    W = dict(weights)
    variants = {'nasib:default': W,
                'nasib:uniform': {k: 1 / len(COMPS) for k in COMPS}}
    for k in COMPS:
        w = {c: v for c, v in W.items() if c != k}
        t = sum(w.values()); variants[f'nasib:drop_{k}'] = {c: v / t for c, v in w.items()}
    for fam, members in FAMILIES.items():
        w = {c: v for c, v in W.items() if c not in members}
        t = sum(w.values()); variants[f'nasib:dropfam_{fam.split(" ")[0]}'] = {c: v / t for c, v in w.items()}
    for k in COMPS:
        variants[f'nasib:only_{k}'] = {c: (1.0 if c == k else 0.0) for c in COMPS}
    for p in probes:
        p['_scores'] = dict(p.get('extra_scores', {}))
        p['_scores']['nasib:primary'] = p['totals']
        for name, w in variants.items():
            p['_scores'][name] = {a: nasib_total(r, w) for a, r in p['raw'].items()}
        for name, w in (('nasib:zsum_default', W), ('nasib:zsum_uniform', variants['nasib:uniform'])):
            zs = {c: zrow({a: r[c] for a, r in p['raw'].items()}) for c in COMPS}
            p['_scores'][name] = {a: sum(w[c] * zs[c][a] for c in COMPS) for a in p['raw']}
    extra = sorted(probes[0].get('extra_scores', {})) if probes else []
    return ['nasib:primary'] + list(variants) + ['nasib:zsum_default', 'nasib:zsum_uniform'] + extra


def evaluate(probes, method, n_boot, seed):
    files = sorted({p['file'] for p in probes})
    fa = {f: next(p['author'] for p in probes if p['file'] == f) for f in files}
    per_file = {f: dict(n=0, c=0, rr=0.0, t3=0) for f in files}
    zsum = {f: defaultdict(float) for f in files}
    for p in probes:
        sc = method_scores(p, method, None)
        order = sorted(sc, key=sc.get, reverse=True)
        rank = order.index(p['author']) + 1
        d = per_file[p['file']]
        d['n'] += 1; d['c'] += int(rank == 1); d['rr'] += 1 / rank; d['t3'] += int(rank <= 3)
        for a, z in zrow(sc).items():
            zsum[p['file']][a] += z
    file_correct = {f: max(zsum[f], key=zsum[f].get) == fa[f] for f in files}
    n_tot = sum(d['n'] for d in per_file.values())
    micro = sum(d['c'] for d in per_file.values()) / n_tot
    authors = sorted(set(fa.values()))

    def stat(idx):
        n = sum(per_file[files[i]]['n'] for i in idx)
        micro_ = sum(per_file[files[i]]['c'] for i in idx) / n
        am = defaultdict(lambda: [0, 0])
        for i in idx:
            f = files[i]; am[fa[f]][0] += per_file[f]['c']; am[fa[f]][1] += per_file[f]['n']
        macro_ = float(np.mean([c / m for c, m in am.values()]))
        return micro_, macro_

    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.integers(0, len(files), len(files))) for _ in range(n_boot)])
    macro = stat(range(len(files)))[1]
    kf = sum(file_correct.values())
    return dict(method=method, n_probes=n_tot, n_files=len(files), n_authors=len(authors),
                micro=micro, micro_ci=list(np.percentile(boots[:, 0], [2.5, 97.5])),
                macro_author=macro, macro_ci=list(np.percentile(boots[:, 1], [2.5, 97.5])),
                mrr=sum(d['rr'] for d in per_file.values()) / n_tot,
                top3=sum(d['t3'] for d in per_file.values()) / n_tot,
                file_correct=kf, file_wilson=list(wilson(kf, len(files))),
                _boots=boots, _files=files, _perfile=per_file)


def paired_diff(ea, eb):
    """Bootstrap of (A - B) micro accuracy using the SAME file resamples."""
    d = ea['_boots'][:, 0] - eb['_boots'][:, 0]
    return float(ea['micro'] - eb['micro']), list(np.percentile(d, [2.5, 97.5])), float((d > 0).mean())


# ------------------------------------------------------- weights (nested) -----
def nested_weights(probes, weights, n_cand=400, outer=5, seed=0):
    """Random-search weights on training folds (grouped by FILE), evaluate on held-out files."""
    rng = np.random.default_rng(seed)
    authors = sorted({a for p in probes for a in p['raw']})
    R = np.array([[[p['raw'][a][c] if a in p['raw'] else 0.0 for c in COMPS] for a in authors] for p in probes])
    present = np.array([[a in p['raw'] for a in authors] for p in probes])
    y = np.array([authors.index(p['author']) for p in probes])
    files = sorted({p['file'] for p in probes})
    gid = np.array([files.index(p['file']) for p in probes])
    cands = np.vstack([np.array([weights[c] for c in COMPS])[None, :], rng.dirichlet(np.ones(len(COMPS)), n_cand)])
    perm = rng.permutation(len(files)); fold_of = {f: i % outer for i, f in enumerate(perm)}
    f_arr = np.array([fold_of[g] for g in gid])

    def mrr(idx, w):
        S = np.where(present[idx], R[idx] @ w, -np.inf)
        rank = (S > S[np.arange(len(idx)), y[idx]][:, None]).sum(1) + 1
        return float((1 / rank).mean()), float((rank == 1).mean())

    tuned_hits = default_hits = 0
    w_default = cands[0]
    for o in range(outer):
        te, tr = np.where(f_arr == o)[0], np.where(f_arr != o)[0]
        if len(te) == 0:
            continue
        best = max(cands, key=lambda w: mrr(tr, w)[0])
        tuned_hits += mrr(te, best)[1] * len(te); default_hits += mrr(te, w_default)[1] * len(te)
    n = len(probes)
    return dict(nested_tuned_acc=tuned_hits / n, default_acc=default_hits / n, candidates=n_cand, outer_folds=outer)


def weight_perturbation(probes, weights):
    out = {}
    for k in COMPS:
        for mult in (0.5, 1.5):
            w = dict(weights); w[k] *= mult
            t = sum(w.values()); w = {c: v / t for c, v in w.items()}
            hit = sum(max(p['raw'], key=lambda a: nasib_total(p['raw'][a], w)) == p['author'] for p in probes)
            out[f'{k}x{mult}'] = hit / len(probes)
    return out


# ---------------------------------------------------------- open set / calib --
def open_set(recs, args, full_by_author, scorer):
    """Author-level holdout: chunks of an author scored against a reference set that does NOT
    contain that author. Records the best score / gap (null distribution for unknown texts) and,
    optionally, the exclusivity evidence statistics."""
    eng, sim = scorer.eng, scorer.sim
    rng = random.Random(args.seed + 1)
    primary_instance = getattr(args, 'scoring', 'instance') == 'instance'
    aggregation = getattr(args, 'scoring_aggregation', 'best')
    top_k = getattr(args, 'scoring_top_k', 2)
    by_a = defaultdict(list)
    for r in recs:
        by_a[r['author']].append(r)
    inst_all = {a: [scorer.profile(('file', x['file']), [x['body']]) for x in rs] for a, rs in by_a.items()} if primary_instance else {}
    res = []
    for a, rs in by_a.items():
        toks = ' '.join(r['body'] for r in rs).split()
        chunks = chunk_tokens(toks, args.chunk, args.min_probe)
        if not chunks:
            continue
        neigh = reuse_neighbors(a, args.dedup) if (args.dedup and args.dedup_scope == 'any' and OVERLAP) else set()
        profs = {b: f for b, f in full_by_author.items() if b != a and b not in neigh}
        if scope_same() and AUTHOR_GROUP.get(a):
            same = {b: f for b, f in profs.items() if AUTHOR_GROUP.get(b) == AUTHOR_GROUP[a]}
            if len(same) >= 2:
                profs = same
        stats = {200: sim.build_corpus_mfw_stats(profs, 200)}
        ev_idx = None
        if getattr(args, 'evidence', True):
            ev_idx = EV.ReferenceIndex({b: get_part(('full', b), [x['body'] for x in by_a[b]], eng) for b in profs})
        for ch in sample(chunks, args.max_probes, rng):
            fu = scorer.probe_features(ch)
            if primary_instance:
                tots = {b: aggregate_instances([sim.score(fu, f, corpus_stats=stats[200])[0]
                                                for f in inst_all[b]], aggregation, top_k) for b in profs}
            else:
                tots = {b: sim.score(fu, profs[b], corpus_stats=stats[200])[0] for b in profs}
            tot = sorted(tots.values(), reverse=True)
            rec_o = dict(absent=a, top1=tot[0], gap=tot[0] - tot[1])
            if ev_idx is not None:
                st_ = ev_idx.stats(eng.tokens_for_evidence(eng.clean(ch)))
                rec_o['evidence_max'] = {k_: max(s_[k_] for s_ in st_.values()) for k_ in ('vocab_z', 'svocab_z', 'n4', 'n8', 'cov8')}
            res.append(rec_o)
        log(f'  open-set: author removed {a[:30]:<30} chunks={min(len(chunks), args.max_probes)}'
            + (f'  (+{len(neigh)} text-reuse neighbour(s) removed)' if neigh else ''))
    return res


def _logreg(Z, y, C=1.0, iters=100):
    """L2-regularized logistic regression (Newton/IRLS), numpy only. Returns (coef, intercept)."""
    X = np.hstack([Z, np.ones((len(Z), 1))])
    w = np.zeros(X.shape[1])
    reg = np.eye(X.shape[1]) / C
    reg[-1, -1] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + reg @ w
        H = (X * (p * (1 - p))[:, None]).T @ X + reg + 1e-8 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w[:-1], float(w[-1])


def _predict(Z, coef, b):
    return 1.0 / (1.0 + np.exp(-np.clip(Z @ coef + b, -30, 30)))


def _group_folds(groups, n_splits, seed):
    ug = sorted(set(groups))
    random.Random(seed).shuffle(ug)
    fold_of = {g: i % n_splits for i, g in enumerate(ug)}
    arr = np.array([fold_of[g] for g in groups])
    return [(np.where(arr != k)[0], np.where(arr == k)[0]) for k in range(n_splits)]



def calibration(probes, weights, seed):
    X, y, g = [], [], []
    for p in probes:
        t = sorted(((v_, a) for a, v_ in p['totals'].items()), reverse=True)
        X.append([t[0][0] - t[1][0], t[0][0]]); y.append(int(t[0][1] == p['author'])); g.append(p['file'])
    X, y = np.array(X), np.array(y)
    # OOF calibration must fit scaling on each training fold only. Computing
    # moments on all probes before CV leaks held-out feature-distribution information.
    oof = np.zeros(len(y))
    nsp = min(5, len(set(g)))
    for tr, te in _group_folds(g, nsp, seed):
        mu_tr = X[tr].mean(0)
        sd_tr = X[tr].std(0) + 1e-12
        Ztr, Zte = (X[tr] - mu_tr) / sd_tr, (X[te] - mu_tr) / sd_tr
        if len(set(y[tr])) < 2:
            oof[te] = y[tr].mean(); continue
        c_, b_ = _logreg(Ztr, y[tr].astype(float))
        oof[te] = _predict(Zte, c_, b_)
    # Deployment model is fitted on all available validation probes after OOF evaluation.
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    coef_all, b_all = _logreg(Z, y.astype(float))
    brier = float(np.mean((oof - y) ** 2))
    base_brier = float(np.mean((y.mean() - y) ** 2))
    bins = np.linspace(0, 1, 6); ece = 0.0; table = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (oof >= lo) & ((oof < hi) | (hi == 1.0))
        if m.sum():
            ece += m.mean() * abs(oof[m].mean() - y[m].mean())
            table.append(dict(p_lo=lo, p_hi=hi, n=int(m.sum()), mean_pred=float(oof[m].mean()),
                              obs_acc=float(y[m].mean()), wilson=list(wilson(int(y[m].sum()), int(m.sum())))))
    q = np.percentile(X[:, 0], [0, 25, 50, 75, 100]); gap_tab = []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (X[:, 0] >= lo) & (X[:, 0] <= hi)
        gap_tab.append(dict(gap_lo=float(lo), gap_hi=float(hi), n=int(m.sum()), acc=float(y[m].mean()),
                            wilson=list(wilson(int(y[m].sum()), int(m.sum())))))
    model = dict(features=['gap', 'top1'], mean=mu.tolist(), scale=sd.tolist(), coef=[float(c) for c in coef_all],
                 intercept=float(b_all), chunk_tokens=None,
                 note='Chunk-level calibration estimated on leave-one-file-out probes; corpus-, scoring-, aggregation-, and chunk-length-specific.')
    return dict(model=model, brier=brier, brier_prevalence_only=base_brier, ece=float(ece),
                reliability=table, by_gap_quartile=gap_tab, accuracy=float(y.mean()), n=int(len(y)))


def gap_table(probes, weights, openset, max_false_alarm=0.05):
    """Evidence threshold on the rank-1/rank-2 similarity gap.
    For each threshold t: closed-set precision (share of probes with gap >= t whose top-1 is
    correct), coverage (share of probes reaching t) and the open-set false-alarm rate (share of
    chunks whose TRUE author is absent that nevertheless reach gap >= t).
    Suggested threshold (rule declared in advance): the smallest t whose open-set false-alarm
    rate does not exceed max_false_alarm."""
    g, ok = [], []
    for p in probes:
        t = sorted(((v_, a) for a, v_ in p['totals'].items()), reverse=True)
        g.append(t[0][0] - t[1][0]); ok.append(int(t[0][1] == p['author']))
    g, ok = np.array(g), np.array(ok)
    og = np.array([o['gap'] for o in openset])
    grid = sorted({round(x, 3) for x in np.linspace(0.0, max(0.08, float(g.max())), 33)})
    rows = []
    for t in grid:
        m = g >= t; mo = og >= t
        k, n = int(ok[m].sum()), int(m.sum())
        ko, no = int(mo.sum()), len(og)
        rows.append(dict(threshold=t, closed_n=n, coverage=n / len(g), precision=(k / n) if n else None,
                         precision_wilson=list(wilson(k, n)) if n else None,
                         open_false_alarm=ko / no, open_false_alarm_wilson=list(wilson(ko, no))))
    sug = next((r['threshold'] for r in rows if r['open_false_alarm'] <= max_false_alarm and r['closed_n'] > 0), None)
    return dict(rows=rows, suggested_gap_threshold=sug, rule=f'smallest gap threshold with open-set false-alarm rate <= {max_false_alarm}',
                note='Chunk-level (probe length = --chunk tokens) and corpus-specific; not valid for other lengths or corpora.')



def evidence_summary(probes, openset, weights, gap_thr):
    """Coverage / precision of the exclusivity evidence, its open-set false-alarm rate, and its
    behaviour on the probes where the Nasib gap is below the strong-evidence threshold."""
    rows = []
    gaps = {}
    for i, p in enumerate(probes):
        t = sorted(p['totals'].values())
        gaps[i] = t[-1] - t[-2]
    variants = [('vocab_z', [2, 3, 4, 5, 6, 8, 10, 12, 15]), ('svocab_z', [2, 3, 4, 5, 6, 8, 10, 12, 15]), ('n4', [1, 3, 5, 10]), ('n8', [1, 2, 5, 10]), ('cov8', [0.001, 0.002, 0.003, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05])]
    for var, ths in variants:
        for th in ths:
            hit = ok = 0; weak_hit = weak_ok = 0; n_weak = 0
            for i, p in enumerate(probes):
                ev = p.get('evidence')
                if not ev:
                    continue
                best = max(ev, key=lambda a: ev[a][var])
                vals = sorted((ev[a][var] for a in ev), reverse=True)
                present = vals[0] >= th and (len(vals) < 2 or vals[0] > vals[1])
                weak = gap_thr is not None and gaps[i] < gap_thr
                n_weak += int(weak)
                if present:
                    hit += 1; ok += int(best == p['author'])
                    if weak:
                        weak_hit += 1; weak_ok += int(best == p['author'])
            n = sum(1 for p in probes if p.get('evidence'))
            fa_n = sum(1 for o in openset if 'evidence_max' in o)
            fa = sum(1 for o in openset if 'evidence_max' in o and o['evidence_max'][var] >= th)
            rows.append(dict(variant=var, threshold=th, coverage=hit / n if n else None, present=hit,
                             precision=ok / hit if hit else None, precision_wilson=list(wilson(ok, hit)) if hit else None,
                             open_false_alarm=fa / fa_n if fa_n else None, open_n=fa_n,
                             weak_gap_present=weak_hit, weak_gap_precision=(weak_ok / weak_hit) if weak_hit else None,
                             weak_gap_probes=n_weak))
    return rows



def build_calibration(args, gtab, ev_rows, openset, calibration_model=None, fa_max=0.05, min_present=10, min_precision=0.8):
    """The empirical constants that Nasib.py needs to assign evidence levels."""
    import nasib_assess as A
    th = {}
    # textual overlap is reported whenever the exclusive-phrase coverage exceeds what texts WITHOUT their author reach:
    # smallest coverage with an open-set false-alarm rate <= 1% (no precision requirement: it signals dependence,
    # not authorship)
    ov_rows = [r for r in (ev_rows or []) if r['variant'] == 'cov8' and r['open_false_alarm'] is not None and r['open_false_alarm'] <= 0.01]
    th['overlap'] = min(r['threshold'] for r in ov_rows) if ov_rows else None
    for var, key in (('cov8', 'cov8'), ('vocab_z', 'vocab_z'), ('svocab_z', 'svocab_z')):
        rows = [r for r in (ev_rows or []) if r['variant'] == var and r['open_false_alarm'] is not None
                and r['open_false_alarm'] <= fa_max and r['present'] >= min_present
                and (r['precision'] or 0) >= min_precision]
        th[key] = min(r['threshold'] for r in rows) if rows else None
    cal = A.Calibration(
        scoring=getattr(args, 'scoring', 'instance'), chunk_tokens=args.chunk,
        scoring_aggregation=getattr(args, 'scoring_aggregation', 'best'),
        scoring_top_k=getattr(args, 'scoring_top_k', 2), calibration_model=calibration_model,
        min_chunks_for_vote=args.min_chunks_vote, max_chunks=args.max_unknown_chunks,
        gap_strong=gtab['suggested_gap_threshold'], evidence_thresholds=th,
        open_null_top1=[round(o['top1'], 5) for o in openset], open_null_gap=[round(o['gap'], 5) for o in openset],
        translated_genres=[x.strip() for x in args.translated_genres.split(',') if x.strip()],
        candidate_scope=N.Nasib.CANDIDATE_SCOPE,
        source=f"nasib_validate {time.strftime('%Y-%m-%d')} | chunk={args.chunk} | scoring={getattr(args, 'scoring', 'instance')} | "
               f"aggregation={getattr(args, 'scoring_aggregation', 'best')} | top_k={getattr(args, 'scoring_top_k', 2)} | "
               f"rules: gap_strong = smallest gap with open-set false alarm <= {fa_max}; evidence thresholds likewise "
               f"(>= {min_present} chunks present, precision >= {min_precision})")
    return cal


def write_calibration(path, args, gtab, ev_rows, openset, **kw):
    cal = build_calibration(args, gtab, ev_rows, openset, **kw)
    cal.save(path)
    return cal


def calibrated_p(model, gap, top1):
    z = (np.array([gap, top1]) - np.array(model['mean'])) / np.array(model['scale'])
    return float(1 / (1 + math.exp(-(float(np.dot(model['coef'], z)) + model['intercept']))))


def file_diagnostics(recs_all, pool, ref_recs, excluded, folds, skipped, err_primary, out):
    """One row per known file: how it entered the experiment and how well it was recognised, so that
    positive files and problematic files can be identified before anything is removed or merged."""
    ref_files = {r['file'] for r in ref_recs}
    fold_of = {fo['file']: fo for fo in folds}
    skip_of = {fl: (rl, pp) for _a, fl, rl, pp in skipped}
    per = err_primary['per_file']
    aa = defaultdict(lambda: [0, 0])
    for d in per.values():
        aa[d['author']][0] += round(d['acc'] * d['n']); aa[d['author']][1] += d['n']
    rows = []
    for r in recs_all:
        f, a = r['file'], r['author']
        tokens = len(r['body'].split())
        acc = n = top = auth_acc = ''
        dups = ''
        if f in ref_files:
            status, flag = 'reference-only', 'translated / scriptural: reference for textual dependence; not a candidate'
        elif a in excluded:
            status, flag = 'excluded', excluded[a][1]
        elif f in per:
            status, d = 'candidate', per[f]
            acc, n = round(d['acc'], 3), d['n']
            top = '; '.join(f'{k}: {v}' for k, v in list(d['top_predictions'].items())[:2])
            auth_acc = round(aa[a][0] / aa[a][1], 3) if aa[a][1] else ''
            flag = 'positive' if acc >= 0.75 else ('problematic' if acc <= 0.25 else 'mixed')
            if flag == 'problematic' and n >= 3:
                wrong = [k for k in d['top_predictions'] if k != a]
                flag += f": mostly recognised as {wrong[0]}" if wrong else ''
            elif flag == 'problematic':
                flag += ' (few probes)'
            fo = fold_of.get(f)
            if fo and fo['dup_files']:
                dups = ' | '.join(fo['dup_files'])
                flag += '; near-duplicate file(s) removed from its reference'
        else:
            status = 'candidate'
            flag = 'not evaluated: too little text for a held-out probe or for a reference' if f in skip_of else 'not evaluated'
        shared = [(f2, a2, c1, c2) for f2, a2, c1, c2 in overlap_partners(f, 0.10) if a2 != a]
        shared_txt = ' | '.join(f"{a2} / {f2[:40]} ({max(c1, c2):.0%})" for f2, a2, c1, c2 in shared[:3])
        if shared and flag.startswith('problematic'):
            flag += f"; text shared with {shared[0][1]}"
        elif shared and status == 'candidate' and not flag.startswith('not evaluated'):
            flag += '; text shared with another author'
        rows.append([f, r.get('group') or '', a, status, tokens, n, acc, auth_acc, top, dups, shared_txt, flag])
    with open(out / 'file_diagnostics.csv', 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'group', 'author', 'status', 'tokens', 'probes', 'accuracy', 'author_accuracy',
                    'top_predictions', 'near_duplicates_removed', 'text_shared_with_other_authors', 'flag'])
        w.writerows(sorted(rows, key=lambda x: (x[3], x[2], x[0])))
    cnt = defaultdict(int)
    for row in rows:
        cnt[row[11].split(':')[0].split(';')[0]] += 1
    return dict(cnt)


# ------------------------------------------------- normalization & morphology --
def normalization_report(recs):
    import re
    eng = N.ArabicEngine()
    text = ' '.join(r['body'] for r in recs)
    base = [re.sub(r'[^\w\u064B-\u065F\u0670]', '', t) for t in text.split()]
    base = [t for t in base if t]
    cnt = Counter(base)
    steps = ['diacritics', 'alef', 'teh', 'yeh']
    report = {}
    saved = dict(N.ArabicEngine.NORMALIZE)
    for step in steps + ['all']:
        N.ArabicEngine.NORMALIZE = {k: (step == 'all' or k == step) for k in saved}
        groups = defaultdict(list)
        for w, c in cnt.items():
            groups[eng.normalize(w)].append((w, c))
        merged = {k: v for k, v in groups.items() if len(v) > 1}
        changed = sum(c for w, c in cnt.items() if eng.normalize(w) != w)
        top = sorted(merged.items(), key=lambda kv: -sorted(c for _, c in kv[1])[-2])[:8]
        report[step] = dict(types_before=len(cnt), types_after=len(groups),
                            types_merged=len(cnt) - len(groups),
                            tokens_changed_pct=100 * changed / sum(cnt.values()),
                            top_merges=[[ [w for w, _ in v], k] for k, v in top])
    N.ArabicEngine.NORMALIZE = saved
    return report


def morphology_audit(recs, n=60, seed=0):
    eng = N.ArabicEngine()
    rng = random.Random(seed)
    toks = eng.clean(' '.join(r['body'] for r in recs[:12])).split()
    cand = [t for t in toks if len(t) >= 3 and t[0] in 'وفبكل' and not t.startswith('ال')]
    smp = rng.sample(cand, min(n, len(cand)))
    return smp, len(cand) / max(1, len(toks))


def find_boilerplate(recs, unk, out, min_len=20, min_files=2):
    """Lines (>= min_len characters) that occur verbatim in at least `min_files` different files,
    e.g. an editor's transcription legend. Such lines are editorial apparatus, not authorial text, and
    can create false 'exclusive' evidence; write regexes for them in the 'editorial_patterns' config key."""
    where = defaultdict(set)
    for r in list(recs) + list(unk):
        for ln in set(l.strip() for l in r['body'].splitlines()):
            if len(ln) >= min_len:
                where[ln].add(r['file'])
    rows = sorted(((ln, sorted(fs)) for ln, fs in where.items() if len(fs) >= min_files), key=lambda x: -len(x[1]))
    with open(out / 'boilerplate_candidates.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['line', 'n_files', 'files'])
        for ln, fs in rows:
            w.writerow([ln, len(fs), ' | '.join(fs)])
    return rows



# ---------------------------------------------------------------- affinity -----
CONTENT_FREE = {
    'all_content_free': ['function_words', 'sentence', 'msttr', 'punctuation', 'morphology',
                         'connectives', 'word_lengths', 'pos_proxies'],
    'closed_class':     ['function_words', 'connectives'],
    'structural':       ['sentence', 'msttr', 'punctuation', 'word_lengths'],
}


def affinity(recs, unk, args, weights):
    """Do texts of one genre (e.g. scripture translations by different translators/authors)
    resemble each other more than they resemble other texts, using ONLY features that carry
    no word-level content (no n-grams, no MFW)?  Chunk-pair similarities are averaged per file pair;
    significance by permutation of genre labels over files. Cross-author pairs only, so that
    same-author similarity cannot produce the effect.
    NOTE: shared source text also shapes closed-class and structural features (e.g. calques of a
    Syriac/Greek syntax); a significant result documents resemblance."""
    eng, sim = N.ArabicEngine(), N.SimilarityEngine()
    sc = Scorer(eng, sim)
    rng = random.Random(args.seed + 11)
    items = []   # (file, author, genre, feat)
    for r in recs:
        ch = sample(chunk_tokens(r['body'].split(), args.chunk, args.min_probe), args.affinity_chunks, rng)
        for c in ch:
            items.append((r['file'], r['author'], r['genre'], sc.probe_features(c)))
    files = sorted({it[0] for it in items})
    fidx = {f: i for i, f in enumerate(files)}
    author = {it[0]: it[1] for it in items}
    genre = {it[0]: it[2] for it in items}
    log(f'affinity: {len(items)} chunks from {len(files)} files')
    comp = {n: [c for c in cs] for n, cs in CONTENT_FREE.items()}

    def sims(fa, fb):
        raw = sim.score(fa, fb, corpus_stats=_DUMMY_STATS)[2]
        out = {}
        for n, cs in comp.items():
            w = np.array([weights[c] for c in cs]); w = w / w.sum()
            out[n] = float(sum(wi * raw[c] for wi, c in zip(w, cs)))
        return out

    nf = len(files)
    acc = {n: np.zeros((nf, nf)) for n in comp}; cnt = np.zeros((nf, nf))
    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            fa, fb = items[a][0], items[b][0]
            if fa == fb:
                continue
            s = sims(items[a][3], items[b][3]); i, j = fidx[fa], fidx[fb]
            for n in comp:
                acc[n][i, j] += s[n]; acc[n][j, i] += s[n]
            cnt[i, j] += 1; cnt[j, i] += 1
    M = {n: np.divide(acc[n], cnt, out=np.zeros_like(acc[n]), where=cnt > 0) for n in comp}
    auth = np.array([author[f] for f in files])
    cross = auth[:, None] != auth[None, :]
    genres = sorted({g for g in genre.values() if g != 'original'})
    res = dict(n_files=nf, chunks=len(items), genres={}, interpretation=affinity.__doc__.split('NOTE:')[1].strip())
    prng = np.random.default_rng(args.seed)
    for g in genres:
        lab0 = np.array([genre[f] == g for f in files])
        if lab0.sum() < 2:
            continue
        rg = dict(n_files=int(lab0.sum()), files=[f for f, l in zip(files, lab0) if l])
        for n in comp:
            def stat(lab):
                inn = lab[:, None] & lab[None, :] & cross
                btw = lab[:, None] & ~lab[None, :] & cross
                np.fill_diagonal(inn, False)
                if not inn.any() or not btw.any():
                    return float('nan'), float('nan'), float('nan')
                return M[n][inn].mean() - M[n][btw].mean(), M[n][inn].mean(), M[n][btw].mean()
            t_obs, w_in, w_bt = stat(lab0)
            if math.isnan(t_obs):
                rg[n] = dict(note='no cross-author pairs within this genre: not testable')
                continue
            perms = []
            for _ in range(args.boot * 2):
                perms.append(stat(prng.permutation(lab0))[0])
            perms = np.array([x for x in perms if not math.isnan(x)])
            rg[n] = dict(within_mean=w_in, to_other_mean=w_bt, difference=t_obs,
                         permutation_p=float((1 + (perms >= t_obs).sum()) / (1 + len(perms))) if len(perms) else None,
                         n_within_pairs=int(((lab0[:, None] & lab0[None, :] & cross).sum()) // 2))
        res['genres'][g] = rg
    # unknown texts: affinity to each genre group and nearest files
    ures = []
    for u in unk:
        ch = sample(chunk_tokens(u['body'].split(), args.chunk, args.min_probe), args.affinity_chunks * 2, rng)
        if not ch:
            continue
        feats = [sc.probe_features(c) for c in ch]
        row = dict(file=u['file'], n_chunks=len(ch))
        for n in comp:
            per_file = defaultdict(list)
            for it in items:
                per_file[it[0]].append(np.mean([sims(f, it[3])[n] for f in feats]))
            fm = {f: float(np.mean(v)) for f, v in per_file.items()}
            gm = defaultdict(list)
            for f, s in fm.items():
                gm[genre[f]].append(s)
            row[n] = dict(mean_by_genre={g: float(np.mean(x)) for g, x in gm.items()},
                          nearest_files=[(f, genre[f], round(s, 4)) for f, s in sorted(fm.items(), key=lambda kv: -kv[1])[:3]])
        ures.append(row)
        log(f'  affinity unknown: {u["file"][:40]}')
    res['unknown'] = ures
    return res



# ------------------------------------------------------------- length curve ---
def length_curve(recs, args, lengths, weights):
    """Accuracy of the default ensemble as a function of probe length. Thresholds are
    suggested by a rule declared in advance (printed with the result):
      measurable = smallest length whose lower 95% CI exceeds chance (1/K candidates);
      stable     = smallest length whose accuracy is >= 95% of the best accuracy observed.
    A 'common-files' column restricts every length to the files evaluable at all lengths,
    removing the survivor effect (longer lengths exclude short texts)."""
    import copy
    per_len, probes_by_len = {}, {}
    for L in lengths:
        a = copy.copy(args); a.chunk = L; a.min_probe = L
        _KEPT.clear()
        log(f'Length curve: L={L}')
        pr, folds, skipped, full = closed_set(recs, a, with_baselines=False, with_svm=False, tag=f'L{L}')
        derive_nasib_variants(pr, weights)
        probes_by_len[L] = pr
        per_len[L] = dict(K=len(full), folds=len(folds), skipped=len(skipped))
    common = set.intersection(*[{p['file'] for p in pr} for pr in probes_by_len.values()])
    rows = []
    for L in lengths:
        pr = probes_by_len[L]
        row = dict(length=L, **per_len[L])
        if pr:
            e = evaluate(pr, 'nasib:primary', args.boot, args.seed)
            row.update({k: v for k, v in e.items() if not k.startswith('_')})
        c = [p for p in pr if p['file'] in common]
        if c:
            ec = evaluate(c, 'nasib:primary', args.boot, args.seed)
            row['common'] = {k: v for k, v in ec.items() if not k.startswith('_')}
        rows.append(row)
    K = max(r['K'] for r in rows)
    chance = 1.0 / K
    ok = [r for r in rows if 'micro' in r]
    best = max(r['micro'] for r in ok) if ok else None
    meas = next((r['length'] for r in ok if r['micro_ci'][0] > chance), None)
    stab = next((r['length'] for r in ok if r['micro'] >= 0.95 * best), None) if ok else None
    return dict(rows=rows, chance=chance, common_files=sorted(common), suggested=dict(
        min_tokens_measurable=meas, min_tokens_stable=stab),
        rule='measurable: lower 95% CI > chance (1/K); stable: accuracy >= 0.95 x best accuracy over the tested lengths',
        note='Suggestions only: inspect the curve (and the common-files columns) before fixing thresholds, and fix them before analysing any unknown text.')


def check_dependencies(args):
    missing = []
    try:
        import numpy  # noqa: F401
    except ImportError:
        missing.append('numpy')
    if not args.no_svm and not args.length_curve and not args.affinity:
        try:
            import sklearn  # noqa: F401
        except ImportError:
            missing.append('scikit-learn (needed only for the SVM baseline; or pass --no-svm)')
    if missing:
        sys.exit('Missing packages: ' + ', '.join(missing) + '\n  pip install numpy scikit-learn')



# ------------------------------------------------------------- text-level -----
def _segment(body, L, rng):
    """A contiguous segment of exactly L analysed tokens (random position), or the whole text for 'full'."""
    if L == 'full':
        return body
    L = int(L)
    toks = body.split()
    kept = np.array([_kept(t) for t in toks])
    total = int(kept.sum())
    if total < L:
        return None
    cum = np.cumsum(kept)
    i0 = int(np.searchsorted(cum, rng.randint(0, total - L), side='left'))
    n, j = 0, i0
    while j < len(toks) and n < L:
        n += int(kept[j]); j += 1
    return ' '.join(toks[i0:j]) if n >= L else None


def nested_calibration(args, probes, openset, weights, held_file, author, cond):
    """Calibration that never uses the held-out text (closed) or the held-out author (open)."""
    P = [p for p in probes if (p['file'] != held_file if cond == 'closed' else p['author'] != author)]
    O = [o for o in openset if o['absent'] != author]
    gt = gap_table(P, weights, O)
    ev = evidence_summary(P, O, weights, gt['suggested_gap_threshold']) if args_evidence(args) else None
    cal = build_calibration(args, gt, ev, O)
    cal.min_tokens_attribution = 0          # no length gate inside the experiment itself
    cal.min_chunks_for_vote = 1
    cal.max_chunks = args.tl_chunks
    return cal


def args_evidence(args):
    return bool(getattr(args, 'evidence', True))


def summarize_text_level(results, lengths):
    rows = {}
    for L in lengths:
        cl = [r for r in results if r['cond'] == 'closed' and r['length'] == L and not r.get('skipped')]
        op = [r for r in results if r['cond'] == 'open' and r['length'] == L and not r.get('skipped')]
        def cnt(rs, lv):
            return sum(1 for r in rs if r.get('level') == lv)
        n_s, n_u = cnt(cl, 'strong'), cnt(cl, 'supported')
        s_ok = sum(1 for r in cl if r.get('level') == 'strong' and r.get('correct'))
        u_ok = sum(1 for r in cl if r.get('level') == 'supported' and r.get('correct'))
        row = dict(length=L, closed_texts=len(cl), open_texts=len(op),
                   closed_strong=n_s, closed_strong_correct=s_ok,
                   closed_strong_precision=(s_ok / n_s) if n_s else None,
                   closed_strong_precision_wilson=list(wilson(s_ok, n_s)) if n_s else None,
                   closed_supported=n_u, closed_supported_correct=u_ok,
                   closed_supported_precision=(u_ok / n_u) if n_u else None,
                   closed_coverage=((n_s + n_u) / len(cl)) if cl else None,
                   closed_no_match=cnt(cl, 'no_match'), closed_inconclusive=cnt(cl, 'inconclusive'),
                   closed_modal_correct=sum(1 for r in cl if r.get('correct')) / len(cl) if cl else None,
                   open_strong=cnt(op, 'strong'), open_supported=cnt(op, 'supported'),
                   open_no_match=cnt(op, 'no_match'), open_inconclusive=cnt(op, 'inconclusive'),
                   open_false_strong_rate=(cnt(op, 'strong') / len(op)) if op else None,
                   open_false_strong_wilson=list(wilson(cnt(op, 'strong'), len(op))) if op else None,
                   open_false_decision_rate=((cnt(op, 'strong') + cnt(op, 'supported')) / len(op)) if op else None,
                   chance=(1.0 / np.mean([r['pool'] for r in cl])) if cl else None)
        n_l, n_i = cnt(cl, 'leaning'), cnt(cl, 'indicative')
        row.update(closed_leaning=n_l, closed_leaning_correct=sum(1 for r in cl if r.get('level') == 'leaning' and r.get('correct')),
                   closed_indicative=n_i, closed_indicative_correct=sum(1 for r in cl if r.get('level') == 'indicative' and r.get('correct')),
                   open_leaning=cnt(op, 'leaning'), open_indicative=cnt(op, 'indicative'),
                   open_false_assignment_rate=((cnt(op, 'strong') + cnt(op, 'supported') + cnt(op, 'leaning')) / len(op)) if op else None,
                   open_false_assignment_wilson=list(wilson(cnt(op, 'strong') + cnt(op, 'supported') + cnt(op, 'leaning'), len(op))) if op else None)
        rows[str(L)] = row
    return rows


def text_level(recs, args, probes, openset, weights, out):
    """Text-level decision experiment. Each eligible text is withheld and assessed by the full pipeline
    (chunking, votes, exclusivity evidence, evidence level) in two conditions:
      closed : its author is represented by his other texts (near-duplicates removed);
      open   : all texts of its author are removed.
    Calibration constants are re-estimated without the withheld text/author. Lengths are random contiguous
    segments of the text ('full' = the whole text)."""
    import nasib_assess as A
    eng, sim = N.ArabicEngine(), N.SimilarityEngine()
    sc = Scorer(eng, sim)
    lengths = [x.strip() for x in args.tl_lengths.split(',') if x.strip()]
    folds, _ = build_folds(recs, args.chunk, args.max_probes, args.min_ref, args.min_probe, args.seed, args.dedup, args.dedup_scope)
    have = {p['file'] for p in probes}
    elig = [fo for fo in folds if fo['mode'] == 'cross-text' and fo['file'] in have
            and sum(len(t.split()) for t in fo['ref_texts']) >= N.Nasib.MIN_PROFILE_TOKENS]
    if args.tl_max_texts:
        elig = elig[:args.tl_max_texts]
    log(f'text-level: {len(elig)} eligible texts x 2 conditions x {len(lengths)} lengths')
    cache_path = out / 'text_level_cache.jsonl'
    done = {}
    if cache_path.exists():
        for line in open(cache_path, encoding='utf-8'):
            try:
                r = json.loads(line); done[(r['file'], r['cond'], r['length'])] = r
            except Exception:
                pass
        log(f'  resuming: {len(done)} decisions already cached')
    results = list(done.values())
    rng = random.Random(args.seed + 21)
    t0, k_done, k_total = time.time(), 0, len(elig) * 2 * len(lengths)
    with open(cache_path, 'a', encoding='utf-8') as cf:
        for fo in elig:
            held, author = fo['held'], fo['author']
            for cond in ('closed', 'open'):
                todo = [L for L in lengths if (held['file'], cond, L) not in done]
                if not todo:
                    continue
                neigh = reuse_neighbors(author, args.dedup) if (args.dedup and args.dedup_scope == 'any') else set()
                ref = ([x for x in recs if x['file'] != held['file'] and x['file'] not in fo['dup_files']]
                       if cond == 'closed' else
                       [x for x in recs if x['author'] != author and x['author'] not in neigh
                        and x['file'] not in fo['dup_files']])
                groups = defaultdict(list)
                for x in ref:
                    groups[x['author']].append(x)
                groups = {a: rs for a, rs in groups.items()
                          if sum(len(x['body'].split()) for x in rs) >= N.Nasib.MIN_PROFILE_TOKENS}
                if scope_same() and held.get('group'):
                    same_ = {a_: rs_ for a_, rs_ in groups.items() if AUTHOR_GROUP.get(a_) == held['group']}
                    if len(same_) >= 2 and (cond == 'open' or author in same_):
                        groups = same_
                if len(groups) < 2 or (cond == 'closed' and author not in groups):
                    continue
                kf = {a: tuple(sorted(x['file'] for x in rs)) for a, rs in groups.items()}
                profs = {a: sc.profile(('tl', a, kf[a]), [x['body'] for x in rs]) for a, rs in groups.items()}
                inst = {a: [sc.profile(('file', x['file']), [x['body']]) for x in rs] for a, rs in groups.items()}
                meta = {a: [(x['file'], x.get('genre', 'original')) for x in rs] for a, rs in groups.items()}
                stats = sim.build_corpus_mfw_stats(profs, 200)
                ev_idx = (EV.ReferenceIndex({a: get_part(('tl', a, kf[a]), [x['body'] for x in rs], eng)
                                             for a, rs in groups.items()}) if args_evidence(args) else None)
                cal = nested_calibration(args, probes, openset, weights, held['file'], author, cond)
                scorer = A.AuthorScorer(sim, profs, inst, stats, scoring=args.scoring,
                                        aggregation=getattr(args, 'scoring_aggregation', 'best'),
                                        top_k=getattr(args, 'scoring_top_k', 2))
                assessor = A.Assessor(eng, sim, scorer, profs, inst, meta, cal, ev_index=ev_idx, pool_size=len(profs))
                for L in todo:
                    seg = _segment(held['body'], L, rng)
                    k_done += 1
                    if seg is None:
                        rec = dict(file=held['file'], author=author, cond=cond, length=L, skipped=True)
                    else:
                        res = assessor.assess(held['file'], seg, eng.extract_all(seg), 'original')
                        modal = res.get('modal')
                        rec = dict(file=held['file'], author=author, group=held.get('group'), cond=cond, length=L, tokens=res['n_tokens'],
                                   pool=len(profs), regime=res['regime'], level=res.get('level'), modal=modal,
                                   correct=(modal == author) if cond == 'closed' else None,
                                   n_strong=res.get('strong_gap_chunks'), share=res.get('modal_share'),
                                   chunks=res.get('chunks_analysed'),
                                   whole_top=res['whole_text_ranking'][0][0] if res.get('whole_text_ranking') else None)
                    cf.write(json.dumps(rec, ensure_ascii=False) + '\n'); cf.flush()
                    results.append(rec)
                el = time.time() - t0
                log(f'  {held["file"][:34]:<34} {cond:<6} done {k_done}/{k_total}  elapsed {el / 60:.1f} min')
                for k_ in [k_ for k_ in SHARED_PROFILE_CACHE if isinstance(k_, tuple) and k_ and k_[0] == 'tl'
                           and k_[1] == author]:
                    del SHARED_PROFILE_CACHE[k_]
                for k_ in [k_ for k_ in PART_CACHE if isinstance(k_, tuple) and k_ and k_[0] == 'tl' and k_[1] == author]:
                    del PART_CACHE[k_]
    summary = summarize_text_level(results, lengths)
    # methodological threshold: smallest numeric length meeting the rule declared in advance
    thr, rule = None, ('smallest length with >= 5 STRONG closed decisions of precision >= 0.90 '
                       'and an open-condition false-STRONG rate <= 0.05')
    for L in sorted(int(x) for x in lengths if x != 'full'):
        r = summary[str(L)]
        if (r['closed_strong'] >= 5 and (r['closed_strong_precision'] or 0) >= 0.90
                and r['open_false_strong_rate'] is not None and r['open_false_strong_rate'] <= 0.05):
            thr = L
            break
    with open(out / 'text_level_decisions.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        cols = ['file', 'author', 'group', 'cond', 'length', 'tokens', 'pool', 'regime', 'level', 'modal', 'correct', 'n_strong', 'share', 'chunks', 'whole_top']
        w.writerow(cols)
        for r in results:
            if not r.get('skipped'):
                w.writerow([r.get(c, '') for c in cols])
    return dict(summary=summary, min_tokens_attribution=thr, rule=rule, lengths=lengths, texts=len(elig))



# ------------------------------------------------------------------- main -----
def stratum_table(probes_s, methods, n_boot, seed):
    ev_s = {m: evaluate(probes_s, m, n_boot, seed) for m in methods}
    rows = []
    for m in methods:
        e = ev_s[m]
        row = {k: v for k, v in e.items() if not k.startswith('_')}
        if m != 'nasib:primary':
            raw_based = m.startswith(('nasib:drop', 'nasib:only', 'nasib:uniform', 'nasib:zsum')) and m != 'nasib:default'
            ref_ = 'nasib:default' if raw_based else 'nasib:primary'
            row['diff_reference'] = ref_
            row['diff_vs_nasib_default'], row['diff_ci'], row['p_nasib_better'] = paired_diff(ev_s[ref_], e)
        rows.append(row)
    return rows


def write_stratum_table(path, rows, mean_chance):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['method', 'probes', 'files', 'micro_acc', 'micro_lo', 'micro_hi', 'macro_author_acc', 'macro_lo', 'macro_hi',
                    'MRR', 'top3', 'file_level_correct', 'file_wilson_lo', 'file_wilson_hi', 'diff_vs_nasib', 'diff_lo', 'diff_hi',
                    'diff_reference', 'mean_chance_1_over_K'])
        for r in rows:
            w.writerow([r['method'], r['n_probes'], r['n_files'], f"{r['micro']:.3f}", f"{r['micro_ci'][0]:.3f}", f"{r['micro_ci'][1]:.3f}",
                        f"{r['macro_author']:.3f}", f"{r['macro_ci'][0]:.3f}", f"{r['macro_ci'][1]:.3f}", f"{r['mrr']:.3f}", f"{r['top3']:.3f}",
                        f"{r['file_correct']}/{r['n_files']}", f"{r['file_wilson'][0]:.3f}", f"{r['file_wilson'][1]:.3f}",
                        f"{r.get('diff_vs_nasib_default', 0):.3f}", *(f"{x:.3f}" for x in r.get('diff_ci', (0, 0))),
                        r.get('diff_reference', ''), f"{mean_chance:.3f}"])


def write_count_table(path, probes_s, methods):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['method', 'probes', 'files', 'top1_correct', 'accuracy'])
        for m in methods:
            ok = 0
            for p in probes_s:
                sc = method_scores(p, m, None)
                order = sorted(sc, key=sc.get, reverse=True)
                ok += int(order[0] == p['author'])
            w.writerow([m, len(probes_s), len({p['file'] for p in probes_s}), ok, f"{ok / len(probes_s):.3f}"])


def false_alarm_analysis(openset, gtab, n_boot, seed, max_false_alarm=0.05):
    """Open-set false-alarm rate at the suggested gap threshold with the absent author as the resampling unit,
    and a leave-one-absent-author-out estimate in which the threshold is re-selected without that author."""
    thr = gtab['suggested_gap_threshold']
    if thr is None or not openset:
        return None
    by = defaultdict(list)
    for o in openset:
        by[o['absent']].append(o['gap'])
    authors = sorted(by)
    grid = [r['threshold'] for r in gtab['rows']]
    closed_n = {r['threshold']: r['closed_n'] for r in gtab['rows']}

    def select(gaps):
        g_ = np.array(gaps)
        return next((t for t in grid if (g_ >= t).mean() <= max_false_alarm and closed_n[t] > 0), None)

    k_a = np.array([int(sum(g >= thr for g in by[a])) for a in authors])
    n_a = np.array([len(by[a]) for a in authors])
    rng = np.random.default_rng(seed + 2)
    idx_all = [rng.integers(0, len(authors), len(authors)) for _ in range(n_boot)]
    rates = np.array([k_a[i].sum() / n_a[i].sum() for i in idx_all])
    k, n = int(k_a.sum()), int(n_a.sum())
    folds = []
    for a in authors:
        rest = [g for b in authors if b != a for g in by[b]]
        t_a = select(rest)
        kk = int(sum(g >= t_a for g in by[a])) if t_a is not None else None
        folds.append(dict(author=a, threshold=t_a, chunks=len(by[a]), false_alarms=kk))
    ok_f = [f for f in folds if f['false_alarms'] is not None]
    kf = np.array([f['false_alarms'] for f in ok_f]); nf = np.array([f['chunks'] for f in ok_f])
    rng2 = np.random.default_rng(seed + 3)
    rates_f = np.array([kf[i].sum() / nf[i].sum() for i in (rng2.integers(0, len(ok_f), len(ok_f)) for _ in range(n_boot))]) if ok_f else np.array([])
    return dict(
        threshold=thr, rule=gtab['rule'], max_false_alarm=max_false_alarm, n_boot=n_boot,
        in_sample=dict(false_alarms=k, chunks=n, rate=k / n, wilson=list(wilson(k, n)),
                       author_bootstrap_ci=list(np.percentile(rates, [2.5, 97.5])),
                       share_of_resamples_above_max=float((rates > max_false_alarm).mean()),
                       macro_author_rate=float(np.mean(k_a / n_a))),
        per_author=[dict(author=a, chunks=int(n_a[i]), false_alarms=int(k_a[i]), rate=float(k_a[i] / n_a[i])) for i, a in enumerate(authors)],
        leave_one_author_out=dict(folds=folds,
                                  false_alarms=int(kf.sum()) if ok_f else None, chunks=int(nf.sum()) if ok_f else None,
                                  rate=float(kf.sum() / nf.sum()) if ok_f else None,
                                  author_bootstrap_ci=list(np.percentile(rates_f, [2.5, 97.5])) if ok_f else None,
                                  thresholds=sorted(f['threshold'] for f in ok_f)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', default='Corpus'); ap.add_argument('--out', default='validation_out')
    ap.add_argument('--chunk', type=int, default=2000); ap.add_argument('--max-probes', type=int, default=12)
    ap.add_argument('--min-ref', type=int, default=1500); ap.add_argument('--min-probe', type=int, default=1000)
    ap.add_argument('--max-unknown-chunks', type=int, default=60)
    ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ngram-max', type=int, default=3); ap.add_argument('--no-svm', action='store_true')
    ap.add_argument('--preproc-ablation', action='store_true')
    ap.add_argument('--cap-author-tokens', type=int, default=0, help='reduce every author with more tokens than this to about this size (controlled-size references)')
    ap.add_argument('--config', default=None, help='same JSON configuration as Nasib.py')
    ap.add_argument('--genre-map', default=None, help='CSV (file,genre); unlisted files are genre "original"')
    ap.add_argument('--translated-genres', default='', help='comma-separated genres counted as translated text in the binary strata')
    ap.add_argument('--neg-per-file', type=int, default=3, help='chunks per file used for the hubness null')
    ap.add_argument('--text-level', action='store_true', help='text-level decision experiment (closed and open conditions, by length); sets min_tokens_attribution')
    ap.add_argument('--tl-lengths', default='2000,4000,6000,10000,20000,full', help='segment lengths (analysed tokens) for --text-level')
    ap.add_argument('--tl-chunks', type=int, default=12, help='maximum chunks assessed per segment in --text-level')
    ap.add_argument('--tl-max-texts', type=int, default=0, help='limit the number of held-out texts (testing)')
    ap.add_argument('--audit-authors', action='store_true', help='list probable variants, non-author labels and too-small profiles, then exit')
    ap.add_argument('--include-translated', action='store_true', help='keep translated/scriptural files in the evaluation (default: reference-only)')
    ap.add_argument('--no-evidence', action='store_true', help='skip exclusivity evidence (exclusive vocabulary / n-grams)')
    ap.add_argument('--scoring', default='instance', choices=['instance', 'profile'], help='primary author-level scoring (default: instance)')
    ap.add_argument('--scoring-aggregation', default='best', choices=['best', 'mean', 'topk_mean', 'median'],
                    help="aggregation across an author reference files; default best preserves legacy behavior")
    ap.add_argument('--scoring-top-k', type=int, default=2, help='k for topk_mean aggregation (default: 2)')
    ap.add_argument('--dedup', type=float, default=0.2, help='remove from a fold\'s reference the same-author files sharing >= this fraction of 8-word n-grams with the held-out file (0 = off)')
    ap.add_argument('--dedup-scope', default='any', choices=['any', 'same'], help='near-duplicates removed from a fold reference: files of any author (default) or of the same author only')
    ap.add_argument('--min-chunks-vote', type=int, default=10, help='fewer analysable chunks than this => regime SHORT')
    ap.add_argument('--no-baselines', action='store_true', help='skip the baseline methods (classic Delta, cosine, character n-grams, SVM): much lighter')
    ap.add_argument('--no-extras', action='store_true', help='skip instance/hubness variants')
    ap.add_argument('--affinity', action='store_true', help='run ONLY the content-free genre-affinity analysis (needs --genre-map)')
    ap.add_argument('--find-boilerplate', action='store_true', help='list lines shared verbatim by >= 2 files (editorial legends) and exit')
    ap.add_argument('--affinity-chunks', type=int, default=6)
    ap.add_argument('--length-curve', default=None, help='comma-separated probe lengths (tokens), e.g. 500,1000,2000,5000; runs ONLY the length curve')
    args = ap.parse_args()
    args.evidence = not args.no_evidence
    args.scoring_top_k = max(1, args.scoring_top_k)
    if args.scoring == 'profile' and args.scoring_aggregation != 'best':
        ap.error('--scoring-aggregation applies only when --scoring=instance')
    check_dependencies(args)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    N.ArabicEngine.NGRAM_MAX = args.ngram_max
    if args.config:
        N.load_config(args.config)
    root = Path(args.corpus)
    recs = load_known(root); unk = load_unknown(root)
    genre_of = load_genre_map(args.genre_map, recs)
    if args.find_boilerplate:
        rows = find_boilerplate(recs, unk, out)
        log(f'{len(rows)} candidate lines -> {out / "boilerplate_candidates.csv"}')
        return
    if args.affinity:
        if not args.genre_map:
            sys.exit('--affinity needs --genre-map')
        aff_res = affinity(recs, unk, args, dict(N.SimilarityEngine.WEIGHTS))
        json.dump(aff_res, open(out / 'affinity.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
        log('Done ->', out / 'affinity.json')
        return
    if args.audit_authors:
        rows, snip = audit_authors(recs, out)
        flagged = [r for r in rows if r[3]]
        log(f'{len(rows)} author labels, {len(flagged)} flagged -> {out / "author_audit.csv"}; '
            f'suggested configuration -> {out / "author_audit_config_snippet.json"}')
        return
    tg_ = [x.strip() for x in args.translated_genres.split(',') if x.strip()]
    recs_all = list(recs)
    log('building the text-reuse index (8-word n-grams)...')
    build_overlap(recs_all, N.ArabicEngine())
    recs, ref_recs, excluded_ = apply_pool_policy(recs, tg_, keep_translated=args.include_translated)
    if args.cap_author_tokens:
        recs = cap_author_tokens(recs, args.cap_author_tokens, args.seed)
        log(f'controlled-size references: authors capped at about {args.cap_author_tokens:,} tokens')
    set_author_groups(recs)
    log(f'candidate pool: {len({r["author"] for r in recs})} authors from {len(recs)} texts '
        f'(chance 1/K = {1.0 / max(1, len({r["author"] for r in recs})):.1%}); '
        f'{len(excluded_)} labels excluded, {len(ref_recs)} translated/scriptural files reference-only')
    if args.length_curve:
        lengths = sorted({int(x) for x in args.length_curve.split(',')})
        weights = dict(N.SimilarityEngine.WEIGHTS)
        lc = length_curve(recs, args, lengths, weights)
        json.dump(lc, open(out / 'length_curve.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
        with open(out / 'length_curve.csv', 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['length', 'files', 'authors', 'probes', 'micro', 'lo', 'hi', 'macro_author', 'mrr', 'file_level',
                        'common_files_n', 'common_micro', 'common_lo', 'common_hi'])
            for r in lc['rows']:
                c = r.get('common', {})
                w.writerow([r['length'], r.get('n_files', 0), r.get('n_authors', 0), r.get('n_probes', 0),
                            *(f"{r[k]:.3f}" if k in r else '' for k in ('micro',)),
                            *(f"{x:.3f}" for x in r.get('micro_ci', ('', ''))),
                            f"{r['macro_author']:.3f}" if 'macro_author' in r else '', f"{r['mrr']:.3f}" if 'mrr' in r else '',
                            f"{r['file_correct']}/{r['n_files']}" if 'file_correct' in r else '',
                            c.get('n_files', ''), f"{c['micro']:.3f}" if c else '',
                            *(f"{x:.3f}" for x in c.get('micro_ci', ('', '')))])
        log('chance =', round(lc['chance'], 3), '| suggested thresholds:', lc['suggested'])
        log('Done ->', out)
        return
    log(f'known files={len(recs)} authors={len({r["author"] for r in recs})} unknown={len(unk)} chunk={args.chunk} ngram_max={args.ngram_max}')
    if not recs:
        sys.exit("No known texts were found. Put the .txt files of the known authors in Corpus/KnownAuthors/ (see README, 'Corpus layout').")

    log('Closed-set (leave-one-file-out, chunk-level)')
    probes, folds, skipped, full = closed_set(recs, args, not args.no_baselines, not args.no_svm and not args.no_baselines, with_extras=not args.no_extras, with_evidence=args.evidence)
    weights = dict(N.SimilarityEngine.WEIGHTS)
    variants = derive_nasib_variants(probes, weights)
    base_methods = sorted(probes[0]['base'])
    methods = ['nasib:primary', 'nasib:default'] + base_methods + [v for v in variants if v not in ('nasib:primary', 'nasib:default')]
    extra_methods = [m for m in variants if m.startswith('nasib:instance') or m == 'nasib:profile_hubnorm']
    log('Metrics + cluster bootstrap')
    ev = {m: evaluate(probes, m, args.boot, args.seed) for m in methods}
    table = []
    for m in methods:
        e = ev[m]
        row = {k: v for k, v in e.items() if not k.startswith('_')}
        if m != 'nasib:primary':
            # ablation variants share the merged-profile scoring of nasib:default: compare them with it, not with the
            # instance-scored primary (otherwise the scoring strategy and the feature change are confounded)
            raw_based = m.startswith(('nasib:drop', 'nasib:only', 'nasib:uniform', 'nasib:zsum')) and m != 'nasib:default'
            ref_ = 'nasib:default' if raw_based else 'nasib:primary'
            row['diff_reference'] = ref_
            row['diff_vs_nasib_default'], row['diff_ci'], row['p_nasib_better'] = paired_diff(ev[ref_], e)
        table.append(row)
    log('Nested weight selection / perturbation')
    nested = nested_weights(probes, weights, seed=args.seed)
    pert = weight_perturbation(probes, weights)
    cross_ = [p for p in probes if p.get('mode') == 'cross-text']
    cal_probes = cross_ if len(cross_) >= 60 else probes
    calib_basis = 'cross-text probes' if cal_probes is cross_ else 'all probes (fewer than 60 cross-text probes)'
    log('Calibration basis:', calib_basis, f'({len(cal_probes)} probes)')
    calib = calibration(cal_probes, weights, args.seed)
    calib['model']['chunk_tokens'] = args.chunk
    # the probability model is used in reports only when it beats the base rate (Brier score)
    calib['model']['useful'] = bool(calib['brier'] < calib['brier_prevalence_only'])
    log('Open-set (author-level holdout)')
    sc = Scorer(N.ArabicEngine(), N.SimilarityEngine())
    full2 = {a: sc.profile(('full', a), [x['body'] for x in recs if x['author'] == a]) for a in full}
    openset = open_set(recs, args, full2, sc)
    gtab = gap_table(cal_probes, weights, openset)
    log('suggested gap threshold:', gtab['suggested_gap_threshold'])
    ev_rows = evidence_summary(cal_probes, openset, weights, gtab['suggested_gap_threshold']) if args.evidence else None
    cal_obj = write_calibration(out / 'nasib_calibration.json', args, gtab, ev_rows, openset,
                                calibration_model=calib.get('model'))
    log('calibration written:', cal_obj.evidence_thresholds, 'gap_strong =', cal_obj.gap_strong)
    unk_res = None
    tl_res = None
    if args.text_level:
        tl_res = text_level(recs, args, probes, openset, weights, out)
        cj_path = out / 'nasib_calibration.json'
        cj = json.load(open(cj_path, encoding='utf-8'))
        cj['min_tokens_attribution'] = tl_res['min_tokens_attribution']
        cj['source'] = cj['source'] + ' | min_tokens_attribution: ' + tl_res['rule']
        json.dump(cj, open(cj_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        json.dump(tl_res, open(out / 'text_level_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
        log('text-level threshold (min_tokens_attribution):', tl_res['min_tokens_attribution'])
    log('Normalization / morphology audit')
    norm = normalization_report(recs)
    smp, share = morphology_audit(recs)
    with open(out / 'morphology_audit_sample.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['token', 'first_letter_is_true_prefix(y/n)'])
        for t in smp:
            w.writerow([t, ''])
    pre = None
    if args.preproc_ablation:
        pre = {}
        base_flags = dict(N.ArabicEngine.NORMALIZE)
        for name, flags in [('all_on', base_flags), ('none', {k: False for k in base_flags})] + \
                [(f'without_{k}', {**base_flags, k: False}) for k in base_flags]:
            N.ArabicEngine.NORMALIZE = flags; N.ArabicEngine.rebuild_lexicons()
            SHARED_PROFILE_CACHE.clear(); PART_CACHE.clear(); _KEPT.clear()
            log(f'Preprocessing ablation: {name}')
            pr, *_ = closed_set(recs, args, with_baselines=False, with_svm=False, tag=name)
            derive_nasib_variants(pr, weights)
            e = evaluate(pr, 'nasib:primary', 500, args.seed)
            pre[name] = {k: v for k, v in e.items() if not k.startswith('_')}
        N.ArabicEngine.NORMALIZE = base_flags; N.ArabicEngine.rebuild_lexicons()

    log('Error analysis + genre strata')
    ea_methods = ['nasib:primary', 'nasib:default'] + extra_methods + ['delta_classic_500', 'char3_cosine']
    err = error_analysis(probes, ea_methods, genre_of)
    strata = {}
    for g in sorted(set(genre_of.values())):
        pg = [p for p in probes if genre_of.get(p['file']) == g]
        if pg:
            strata[g] = {m: {k: v_ for k, v_ in evaluate(pg, m, min(args.boot, 500), args.seed).items() if not k.startswith('_')}
                         for m in ['nasib:primary', 'nasib:default'] + extra_methods if m in pg[0]['_scores']}
    tg = {x.strip() for x in args.translated_genres.split(',') if x.strip()}
    bin_groups = {
        'translated': lambda g: g in tg,
        'authorial_all': lambda g: g not in tg,
        'authorial_excluding_commentary': lambda g: g not in tg and g != 'commentary_on_scripture',
    }
    binary_strata = {}
    for name, fn in bin_groups.items():
        pg = [p for p in probes if fn(genre_of.get(p['file'], 'original'))]
        if pg:
            binary_strata[name] = {m: {k: v_ for k, v_ in evaluate(pg, m, min(args.boot, 500), args.seed).items() if not k.startswith('_')}
                                   for m in ['nasib:primary', 'nasib:default'] + extra_methods if m in pg[0]['_scores']}
    with open(out / 'gap_threshold_table.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['gap_threshold', 'closed_probes_above', 'coverage', 'precision', 'precision_lo', 'precision_hi',
                    'open_set_false_alarm', 'fa_lo', 'fa_hi'])
        for r in gtab['rows']:
            pw = r['precision_wilson'] or ['', '']
            w.writerow([r['threshold'], r['closed_n'], f"{r['coverage']:.3f}", '' if r['precision'] is None else f"{r['precision']:.3f}",
                        *(f"{x:.3f}" if x != '' else '' for x in pw), f"{r['open_false_alarm']:.3f}",
                        *(f"{x:.3f}" for x in r['open_false_alarm_wilson'])])
    diag_counts = file_diagnostics(recs_all, recs, ref_recs, excluded_, folds, skipped, err['nasib:primary'], out)
    log('file diagnostics:', diag_counts, '->', out / 'file_diagnostics.csv')
    with open(out / 'per_file_accuracy.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        mm = [m for m in ea_methods if m in err]
        w.writerow(['file', 'author', 'genre', 'probes'] + mm + ['top_predictions(' + mm[0] + ')'])
        for fl, d in sorted(err['nasib:primary']['per_file'].items(), key=lambda kv: (kv[1]['author'], kv[0])):
            w.writerow([fl, d['author'], genre_of.get(fl, 'original'), d['n']] + [f"{err[m]['per_file'][fl]['acc']:.2f}" for m in mm]
                       + [json.dumps(d['top_predictions'], ensure_ascii=False)])
    result = dict(args=vars(args), tool_version=N.TOOL_VERSION, weights=weights, gap_table=gtab, evidence_calibration=ev_rows, error_analysis=err, genre_strata=strata, binary_strata=binary_strata,
                  folds=[dict(file=f['file'], author=f['author'], mode=f['mode'], n_probes=len(f['probes'])) for f in folds],
                  skipped_folds=[dict(author=a, file=fl, ref_tokens=r, probe_pool_tokens=p) for a, fl, r, p in skipped],
                  table=table, nested_weights=nested, weight_perturbation_accuracy=pert,
                  calibration=calib, open_set=dict(n=len(openset), top1_mean=float(np.mean([o['top1'] for o in openset])),
                                                  gap_mean=float(np.mean([o['gap'] for o in openset])), raw=openset),
                  unknown=unk_res, text_level=tl_res, normalization=norm,
                  pool=dict(scope=N.Nasib.CANDIDATE_SCOPE, authors_by_group=dict(Counter(AUTHOR_GROUP.values())),
                            candidates=len({r['author'] for r in recs}), texts=len(recs), chance=1.0 / max(1, len({r['author'] for r in recs})),
                            excluded={a: list(x) for a, x in excluded_.items()}, reference_only_files=len(ref_recs)), preprocessing_ablation=pre,
                  morphology_prefix_candidate_share=share)
    json.dump(result, open(out / 'validation.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    json.dump(calib['model'], open(out / 'calibration.json', 'w', encoding='utf-8'), indent=1)
    with open(out / 'method_table.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['method', 'probes', 'files', 'micro_acc', 'micro_lo', 'micro_hi', 'macro_author_acc', 'macro_lo', 'macro_hi',
                    'MRR', 'top3', 'file_level_correct', 'file_wilson_lo', 'file_wilson_hi', 'diff_vs_nasib', 'diff_lo', 'diff_hi', 'diff_reference'])
        for r in table:
            w.writerow([r['method'], r['n_probes'], r['n_files'], f"{r['micro']:.3f}", f"{r['micro_ci'][0]:.3f}", f"{r['micro_ci'][1]:.3f}",
                        f"{r['macro_author']:.3f}", f"{r['macro_ci'][0]:.3f}", f"{r['macro_ci'][1]:.3f}", f"{r['mrr']:.3f}", f"{r['top3']:.3f}",
                        f"{r['file_correct']}/{r['n_files']}", f"{r['file_wilson'][0]:.3f}", f"{r['file_wilson'][1]:.3f}",
                        f"{r.get('diff_vs_nasib_default', 0):.3f}", *(f"{x:.3f}" for x in r.get('diff_ci', (0, 0))), r.get('diff_reference', '')])
    # evaluation strata that decide how far the numbers generalise: probes taken from a held-out TEXT of the author
    # (cross-text) versus from the same text as the reference (within-text), and each community group
    with open(out / 'mode_strata.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['stratum', 'method', 'probes', 'files', 'accuracy', 'lo', 'hi', 'mean_chance_1_over_K'])
        def _chance(pr):
            ks = []
            for p in pr:
                k = len(p['totals'])
                ks.append(1.0 / max(1, k))
            return float(np.mean(ks)) if ks else float('nan')
        strata_ = [('all', probes), ('cross-text', [p for p in probes if p.get('mode') == 'cross-text']),
                   ('within-text', [p for p in probes if p.get('mode') == 'within-text'])]
        for g_ in sorted({AUTHOR_GROUP.get(p['author']) for p in probes if AUTHOR_GROUP.get(p['author'])}):
            strata_.append((f'cross-text group {g_}', [p for p in probes if p.get('mode') == 'cross-text' and AUTHOR_GROUP.get(p['author']) == g_]))
        for name_, pr_ in strata_:
            if len(pr_) < 5:
                continue
            for m_ in ('nasib:primary', 'nasib:default'):
                if m_ in pr_[0]['_scores']:
                    e_ = evaluate(pr_, m_, min(args.boot, 1000), args.seed)
                    w.writerow([name_, m_, e_['n_probes'], e_['n_files'], f"{e_['micro']:.3f}", f"{e_['micro_ci'][0]:.3f}", f"{e_['micro_ci'][1]:.3f}", f"{_chance(pr_):.3f}"])
    cross_s = [p for p in probes if p.get('mode') == 'cross-text']
    within_s = [p for p in probes if p.get('mode') == 'within-text']
    if len(cross_s) >= 5:
        write_stratum_table(out / 'method_table_cross_text.csv', stratum_table(cross_s, methods, args.boot, args.seed),
                            float(np.mean([1.0 / max(1, len(p['totals'])) for p in cross_s])))
    if within_s:
        write_count_table(out / 'method_table_within_text.csv', within_s, methods)
    if len(cross_s) >= 5:
        json.dump(dict(stratum='cross-text', probes=len(cross_s), nested_weights=nested_weights(cross_s, weights, seed=args.seed),
                       weight_perturbation_accuracy=weight_perturbation(cross_s, weights)),
                  open(out / 'weights_cross_text.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    fa_res = false_alarm_analysis(openset, gtab, 10000, args.seed)
    if fa_res:
        json.dump(fa_res, open(out / 'open_set_false_alarm.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
        with open(out / 'open_set_false_alarm_by_author.csv', 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['absent_author', 'chunks', 'false_alarms_at_threshold', 'rate', 'leave_one_out_threshold', 'leave_one_out_false_alarms'])
            lo_ = {x['author']: x for x in fa_res['leave_one_author_out']['folds']}
            for r in fa_res['per_author']:
                x = lo_[r['author']]
                w.writerow([r['author'], r['chunks'], r['false_alarms'], f"{r['rate']:.3f}",
                            '' if x['threshold'] is None else x['threshold'], '' if x['false_alarms'] is None else x['false_alarms']])
        log('open-set false alarm at', fa_res['threshold'], ':', fa_res['in_sample']['false_alarms'], '/', fa_res['in_sample']['chunks'],
            '| leave-one-author-out:', fa_res['leave_one_author_out']['false_alarms'], '/', fa_res['leave_one_author_out']['chunks'])
    log('Done ->', out)


if __name__ == '__main__':
    main()
