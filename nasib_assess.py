#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nasib_assess.py  —  Evidence assessment of an unknown text (Nasib 1.0.0)
========================================================================
Turns raw similarity scores into an interpretable, *empirically calibrated* statement.

Each unknown text is assigned a REGIME first, because the three kinds of text call for different
claims:

  authored    long text, composed in Arabic by an author  -> attribution is assessed (evidence level
                         STRONG / SUPPORTED / INCONCLUSIVE, from calibrated criteria)
  translated  text whose genre is declared as translated    -> the report profiles the text by its affinity
                         to known translated / authored texts and by textual dependence
  below_threshold  shorter than the validated minimum length  -> catalogued, not scored for attribution
                         (an exploratory ranking is stored separately)

The regime defines WHAT is claimed; the evidence defines HOW STRONGLY. Nothing is declared positive in
advance. Calibration (gap threshold, open-set null, evidence thresholds) comes from nasib_validate.py,
which writes nasib_calibration.json. Without it, the report is descriptive.

This module depends only on numpy/stdlib and on objects handed to it (it does not import Nasib.py).
"""
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np

try:
    import nasib_evidence as EV
except ImportError:      # evidence is optional
    EV = None

CONTENT_FREE_COMPONENTS = ['function_words', 'sentence', 'msttr', 'punctuation', 'morphology',
                           'connectives', 'word_lengths', 'pos_proxies']


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - a) / d, (c + a) / d


# ------------------------------------------------------------------ calibration
class Calibration:
    DEFAULTS = dict(
        scoring='instance', chunk_tokens=2000, min_chunks_for_vote=10, max_chunks=60,
        gap_strong=None, strong_min_chunks=3, strong_agree=0.8,
        support_vote_share=0.5, absent_p_max=0.5,
        evidence_thresholds={}, open_null_top1=[], open_null_gap=[],
        translated_genres=['scripture_translation'], source='defaults (uncalibrated)',
        scoring_aggregation='best', scoring_top_k=2, calibration_model=None,
        min_tokens_attribution=None, absent_tail_min=0.5, candidate_scope='all')

    def __init__(self, **kw):
        d = dict(self.DEFAULTS); d.update(kw)
        self.__dict__.update(d)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding='utf-8')), ) if path else cls()

    def save(self, path):
        d = {k: getattr(self, k) for k in self.DEFAULTS}
        Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding='utf-8')

    @property
    def calibrated(self):
        # Legacy gap-based evidence tiers remain usable with older calibration files.
        return self.gap_strong is not None

    @property
    def probability_calibrated(self):
        m = self.calibration_model or {}
        return all(k in m for k in ('mean', 'scale', 'coef', 'intercept')) and bool(m.get('useful', False))


# ------------------------------------------------------------------ scoring
class AuthorScorer:
    """Author-level similarity under the chosen scoring mode.
       'profile'  : one merged profile per author
       'instance' : best match among the author's individual files"""

    AGGREGATIONS = {'best', 'mean', 'topk_mean', 'median'}

    def __init__(self, sim, author_feats, instance_feats, corpus_stats, scoring='instance',
                 aggregation='best', top_k=2):
        if scoring not in ('instance', 'profile'):
            raise ValueError("scoring must be 'instance' or 'profile'")
        if aggregation not in self.AGGREGATIONS:
            raise ValueError(f'aggregation must be one of {sorted(self.AGGREGATIONS)}')
        self.sim, self.A, self.I, self.stats, self.scoring = sim, author_feats, instance_feats, corpus_stats, scoring
        self.aggregation = aggregation if scoring == 'instance' else 'profile'
        self.top_k = max(1, int(top_k))

    def best_file_index(self, unk_feats, author):
        """Index (in the author's file list) of the best-matching reference file."""
        cands = self.I.get(author) or []
        if not cands:
            return None
        scores = [self.sim.score(unk_feats, c, corpus_stats=self.stats)[0] for c in cands]
        return int(np.argmax(scores))

    def totals_with_details(self, unk_feats):
        """Return author scores plus transparent per-instance diagnostics.

        The default 'best' exactly preserves the legacy max-instance behavior.
        Alternative aggregations are experimental and must be validated on identical folds.
        """
        out, details = {}, {}
        for a, f in self.A.items():
            cands = self.I.get(a) if self.scoring == 'instance' and self.I.get(a) else [f]
            scored = [(self.sim.score(unk_feats, c, corpus_stats=self.stats), i) for i, c in enumerate(cands)]
            scored.sort(key=lambda x: x[0][0], reverse=True)
            vals = [x[0][0] for x in scored]
            if self.scoring != 'instance' or self.aggregation == 'best':
                value = vals[0]
                selected = scored[:1]
            elif self.aggregation == 'mean':
                value = float(np.mean(vals)); selected = scored
            elif self.aggregation == 'median':
                value = float(np.median(vals)); selected = scored
            else:  # topk_mean
                selected = scored[:min(self.top_k, len(scored))]
                value = float(np.mean([x[0][0] for x in selected]))
            out[a] = float(value)
            details[a] = {
                'aggregation': self.aggregation if self.scoring == 'instance' else 'profile',
                'n_instances': len(scored),
                'selected_indices': [int(x[1]) for x in selected],
                'best_instance_score': float(vals[0]),
                'aggregated_score': float(value),
            }
        return out, details

    def totals(self, unk_feats):
        return self.totals_with_details(unk_feats)[0]


def calibrated_p(model, gap, top1):
    """Apply the fitted chunk-level logistic calibration model."""
    x = np.asarray([gap, top1], dtype=float)
    mean = np.asarray(model['mean'], dtype=float)
    scale = np.asarray(model['scale'], dtype=float)
    coef = np.asarray(model['coef'], dtype=float)
    if not (x.shape == mean.shape == scale.shape == coef.shape):
        raise ValueError('Invalid calibration model dimensions')
    z = (x - mean) / np.maximum(scale, 1e-12)
    logit = float(np.dot(coef, z) + float(model['intercept']))
    return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit)))))


def chunk_tokens(tokens, L, eng, min_len=None):
    """Consecutive chunks of exactly L analysed (cleaned) tokens; remainder dropped."""
    out, cur, n = [], [], 0
    for t in tokens:
        cur.append(t)
        n += 1 if eng.clean(t) else 0
        if n >= L:
            out.append(' '.join(cur)); cur, n = [], 0
    return out


# ------------------------------------------------------------------ assessment
class Assessor:
    def __init__(self, eng, sim, scorer, author_feats, instance_feats, instance_meta, cal: Calibration, seed=42,
                 ev_index=None, reference_files=None, pool_size=None, reference_feats=None, markers=None):
        self.eng, self.sim, self.scorer = eng, sim, scorer
        self.A, self.I, self.meta, self.cal, self.seed = author_feats, instance_feats, instance_meta, cal, seed
        self.pool_size = pool_size or len(author_feats)
        self.ev, self.ev_status = None, 'ok'
        if ev_index is not None:
            self.ev = ev_index
        elif EV is None:
            self.ev_status = 'nasib_evidence.py was not found next to Nasib.py'
        else:
            try:
                parts = {a: EV.AuthorPart(eng.tokens_for_evidence(f['_cleaned_text'])) for a, f in author_feats.items()
                         if f.get('_cleaned_text')}
                if not parts:
                    self.ev_status = 'no cleaned reference text is available'
                else:
                    self.ev = EV.ReferenceIndex(parts)
            except Exception as e:       # reported in the assessment instead of failing silently
                self.ev_status = f'index construction failed: {type(e).__name__}: {e}'
        # known translated / scriptural files, used only for textual-dependence analysis
        self.ref_feats = list(reference_feats or [])       # (filename, features) of reference-only translated files
        self.ref_index, self.ref_meta = None, {}
        if reference_files and EV is not None:
            try:
                self.ref_index = EV.ReferenceIndex({n: EV.AuthorPart(t) for n, t in reference_files})
            except Exception:
                self.ref_index = None
        # user-supplied distinctive words (derived forms included), searched in every known and reference text
        self.markers, self.marker_rx, self.marker_data = [m for m in (markers or []) if m.strip()], {}, {}
        if self.markers and EV is not None:
            self._build_markers(reference_files or [])

    def _build_markers(self, reference_files):
        eng = self.eng
        self.marker_rx = {m: EV.marker_regex(m, eng.normalize) for m in self.markers}
        data = {m: {} for m in self.markers}          # marker -> bucket -> [count, files, tokens]
        match_cache = {}

        def hit(t):
            r = match_cache.get(t)
            if r is None:
                r = match_cache[t] = [m for m, rx in self.marker_rx.items() if rx.match(t)]
            return r

        def scan(bucket, tokens):
            seen = set()
            for t, c in Counter(tokens).items():
                for m in hit(t):
                    d = data[m].setdefault(bucket, [0, 0, 0])
                    d[0] += c
                    seen.add(m)
            for m in seen:
                data[m][bucket][1] += 1               # number of files containing the marker
                data[m][bucket][2] += len(tokens)
        for a, feats_list in self.I.items():
            for f in feats_list:
                if f.get('_cleaned_text'):
                    scan(a, eng.tokens_for_evidence(f['_cleaned_text']))
        for name, toks in reference_files:
            scan('(reference) ' + name, toks)
        self.marker_data = data

    def _marker_evidence(self, tokens):
        out = []
        c = Counter(tokens)
        for m in self.markers:
            rx = self.marker_rx[m]
            forms = {t: n for t, n in c.items() if rx.match(t)}
            if not forms:
                continue
            holders = {b: d for b, d in self.marker_data.get(m, {}).items() if not b.startswith('(reference)')}
            refs = {b: d for b, d in self.marker_data.get(m, {}).items() if b.startswith('(reference)')}
            out.append(dict(marker=m, count=sum(forms.values()), forms=sorted(forms.items(), key=lambda kv: -kv[1])[:5],
                            authors=sorted(((b, d[0], d[1]) for b, d in holders.items()), key=lambda r: -r[1]),
                            references=sorted(((b, d[0]) for b, d in refs.items()), key=lambda r: -r[1])[:3],
                            exclusive=(next(iter(holders)) if len(holders) == 1 else None),
                            authors_with=len(holders), pool=len(self.A)))
        return out

    # -- helpers
    def _evidence(self, tokens):
        if self.ev is None:
            return None
        st = self.ev.stats(tokens)
        th = self.cal.evidence_thresholds or {}
        top_cov = max(st, key=lambda a: st[a]['cov8'])
        top_z = max(st, key=lambda a: st[a]['vocab_z'])
        top_sz = max(st, key=lambda a: st[a].get('svocab_z', 0.0))
        runs = self.ev.exclusive_runs(tokens, top_cov, 8)[:5] if st[top_cov]['cov8'] > 0 else []
        return dict(stats=st, top_cov8=top_cov, top_vocab_z=top_z, top_svocab_z=top_sz, runs=runs,
                    reference_basis='merged_author_profiles',
                    cov8_threshold=th.get('cov8'), vocab_z_threshold=th.get('vocab_z'))

    def _affinity(self, unk_feats):
        """Content-free similarity to every known file, grouped by genre (translated vs authored)."""
        w = {c: self.sim.WEIGHTS[c] for c in CONTENT_FREE_COMPONENTS}
        s = sum(w.values())
        rows = []
        for a, fl in self.I.items():
            for f, (fname, genre) in zip(fl, self.meta.get(a, [])):
                raw = self.sim.score(unk_feats, f, corpus_stats={'': (0.0, 1.0)})[2]
                rows.append((fname, genre, a, sum(w[c] * raw[c] for c in w) / s))
        tg = (self.cal.translated_genres or ['scripture_translation'])[0]
        for fname, f in self.ref_feats:
            raw = self.sim.score(unk_feats, f, corpus_stats={'': (0.0, 1.0)})[2]
            rows.append((fname, tg, '(reference)', sum(w[c] * raw[c] for c in w) / s))
        return rows

    # -- main entry
    def assess(self, name, raw_text, unk_feats, genre='original'):
        eng, cal = self.eng, self.cal
        body = eng.strip_header(raw_text)
        rawtok = body.split()
        clean_tokens = eng.tokens_for_evidence(unk_feats['_cleaned_text'] if unk_feats.get('_cleaned_text') else eng.clean(body))
        chunks = chunk_tokens(rawtok, cal.chunk_tokens, eng)
        n_chunks_total = len(chunks)
        if len(chunks) > cal.max_chunks:
            idx = np.linspace(0, len(chunks) - 1, cal.max_chunks).round().astype(int)
            chunks = [chunks[i] for i in sorted(set(idx))]
        translated = False   # every text is attributed to its owner (author or translator); genre is only reported
        n_tokens = unk_feats.get('word_count', 0)
        gate = (cal.min_tokens_attribution if cal.min_tokens_attribution is not None
                else cal.min_chunks_for_vote * cal.chunk_tokens)
        if translated:
            regime = 'translated'
        elif n_chunks_total < 1:
            regime = 'below_threshold'      # nothing to analyse; short texts are still scored and only flagged
        else:
            regime = 'authored'
        whole = self.scorer.totals(unk_feats)
        order = sorted(whole, key=whole.get, reverse=True)
        res = dict(file=name, regime=regime, genre=genre, n_tokens=unk_feats.get('word_count', 0),
                   n_chunks_total=n_chunks_total, chunk_tokens=cal.chunk_tokens, scoring=self.scorer.scoring,
                   scoring_aggregation=self.scorer.aggregation, scoring_top_k=self.scorer.top_k,
                   whole_text_ranking=[(a, round(whole[a], 4)) for a in order[:3]],
                   whole_text_gap=round(whole[order[0]] - whole[order[1]], 4) if len(order) > 1 else None,
                   calibrated=cal.calibrated, attribution_threshold_tokens=gate, short_text=bool(n_tokens < gate),
                   candidate_pool=self.pool_size, chance=1.0 / max(1, self.pool_size))
        if regime == 'below_threshold':
            res['exploratory_ranking'] = [(a, round(whole[a], 4)) for a in order[:5]]
            res['evidence'] = None
            res['evidence_status'] = 'not computed (below threshold)'
            return res
        best_files = {}
        for a_ in order[:3]:
            bi = self.scorer.best_file_index(unk_feats, a_)
            if bi is not None and self.meta.get(a_) and bi < len(self.meta[a_]):
                best_files[a_] = self.meta[a_][bi][0]
        res['best_files'] = best_files
        res['evidence'] = self._evidence(clean_tokens)
        res['evidence_status'] = self.ev_status
        if self.markers:
            res['markers'] = self._marker_evidence(clean_tokens)
            res['markers_missing'] = [m for m in self.markers if m not in {x['marker'] for x in res['markers']}]
        if self.ev is not None and regime != 'translated':
            rt = self.ev.rare_terms(clean_tokens)
            res['rare_terms'] = {a_: rt[a_] for a_ in order[:3] if a_ in rt}
        ov = (cal.evidence_thresholds or {}).get('overlap')
        ev0 = res['evidence']
        if ev0:
            allc = sorted(((x, s['cov8']) for x, s in ev0['stats'].items()), key=lambda t: -t[1])
            ovl = [(x, c) for x, c in allc if ov is not None and c >= ov]
            rule = 'threshold'
            # a dominant exclusive overlap is reported even when it is below the chunk-level threshold: the threshold is
            # estimated on 2,000-token chunks and is conservative for whole texts
            if not ovl and allc and allc[0][1] >= 0.005 and (len(allc) < 2 or allc[0][1] >= 3 * allc[1][1]):
                ovl, rule = [allc[0]], 'dominance'
            if ovl:
                res['textual_overlaps'] = dict(authors=ovl, threshold=ov, rule=rule, total=float(sum(c for _, c in ovl)),
                                               compilation=(len(ovl) >= 2 and ovl[1][1] >= 0.5 * ovl[0][1]))
        if regime == 'translated':
            aff = sorted(self._affinity(unk_feats), key=lambda r: -r[3])
            tr = [r[3] for r in aff if r[1] in set(cal.translated_genres)]
            au = [r[3] for r in aff if r[1] not in set(cal.translated_genres)]
            res['translated'] = dict(nearest=[(r[0], r[1], round(r[3], 4)) for r in aff[:3]],
                                     mean_to_translated=float(np.mean(tr)) if tr else None,
                                     mean_to_authored=float(np.mean(au)) if au else None)
            if self.ref_index is not None:
                rs = self.ref_index.stats(clean_tokens)
                top = sorted(rs.items(), key=lambda kv: -kv[1]['cov8'])[:3]
                res['translated']['reference_overlap'] = [(n_, round(s_['cov8'], 4), int(s_['n8'])) for n_, s_ in top]
            return res
        # chunk-level analysis (authored regime)
        votes, strong_votes = Counter(), Counter()
        gaps, top1s, chunk_probabilities, open_tail_probabilities = [], [], [], []
        for ch in chunks:
            f = eng.extract_all(ch)
            t = self.scorer.totals(f)
            o = sorted(t, key=t.get, reverse=True)
            g = t[o[0]] - t[o[1]]
            votes[o[0]] += 1; gaps.append(g); top1s.append(t[o[0]])
            if cal.probability_calibrated:
                chunk_probabilities.append(calibrated_p(cal.calibration_model, g, t[o[0]]))
            if cal.open_null_top1 and len(cal.open_null_top1) == len(cal.open_null_gap):
                n0 = np.asarray(cal.open_null_top1, dtype=float)
                ng = np.asarray(cal.open_null_gap, dtype=float)
                open_tail_probabilities.append(float((1 + np.sum((n0 >= t[o[0]]) & (ng >= g))) / (len(n0) + 1)))
            if cal.gap_strong is not None and g >= cal.gap_strong:
                strong_votes[o[0]] += 1
        n = len(chunks)
        modal, mc = votes.most_common(1)[0]
        share = mc / n
        lo, hi = wilson(mc, n)
        n_strong = sum(strong_votes.values())
        s_modal, s_cnt = (strong_votes.most_common(1)[0] if strong_votes else (None, 0))
        agree = (s_cnt / n_strong) if n_strong else 0.0
        mean_top1, mean_gap = float(np.mean(top1s)), float(np.mean(gaps))
        p_open = float(np.mean(open_tail_probabilities)) if open_tail_probabilities else None
        p_correct = float(np.mean(chunk_probabilities)) if chunk_probabilities else None
        ev = res['evidence']
        concordant = None
        if ev:
            th = cal.evidence_thresholds or {}
            cands = []
            if th.get('cov8') is not None and ev['stats'][modal]['cov8'] >= th['cov8']:
                cands.append('exclusive n-gram coverage')
            if th.get('vocab_z') is not None and ev['stats'][modal]['vocab_z'] >= th['vocab_z']:
                cands.append('exclusive vocabulary')
            if th.get('svocab_z') is not None and ev['stats'][modal].get('svocab_z', 0.0) >= th['svocab_z']:
                cands.append('exclusive vocabulary (stems)')
            concordant = cands
        level = 'uncalibrated'
        if cal.calibrated:
            if n_strong >= cal.strong_min_chunks and agree >= cal.strong_agree:
                level = 'strong'
            elif n < 5:
                level = 'indicative'      # too few chunks for a vote: the ranking is reported, no level is claimed
            elif (share >= cal.support_vote_share and (len(votes) < 2 or mc > votes.most_common(2)[1][1])
                  and (p_open is None or p_open <= cal.absent_p_max)):
                level = 'supported'
            elif (p_open is None or p_open <= cal.absent_p_max) and share >= 0.30 and \
                    (len(votes) < 2 or mc >= 2 * votes.most_common(2)[1][1]):
                level = 'leaning'
            elif p_open is not None and n_strong == 0 and p_open >= cal.absent_tail_min:
                level = 'no_match'
            else:
                level = 'inconclusive'
        res.update(chunks_analysed=n, votes=votes.most_common(5), modal=modal, modal_share=share,
                   modal_share_wilson=[lo, hi], strong_gap_chunks=n_strong,
                   strong_gap_modal=s_modal, strong_gap_agreement=agree,
                   mean_chunk_top1=mean_top1, mean_chunk_gap=mean_gap, open_set_p_top1=p_open,
                   open_set_mean_chunk_joint_tail=p_open, calibrated_chunk_p_correct=p_correct, probability_calibrated=cal.probability_calibrated,
                   concordant_evidence=concordant, level=level)
        return res


# ------------------------------------------------------------------ report text
def format_assessment(r, cal: Calibration, width=78):
    L = ["", "-" * width, "  EVIDENCE ASSESSMENT", "-" * width]
    reg = r['regime']
    L.append(f"  Analysis          : {'CHUNK VOTES' if reg == 'authored' else reg.upper()}   (text length {r['n_tokens']:,} tokens, "
             f"{r['n_chunks_total']} chunks of {r['chunk_tokens']})")
    if r.get('candidate_pool'):
        _scope = f", restricted to group {r['scope_group']}" if r.get('scope_group') else ""
        L.append(f"  Candidate pool    : {r['candidate_pool']} authors{_scope}   (chance level 1/K = {r['chance']:.1%})")
    L.append(f"  Scoring           : {r['scoring']} / {r.get('scoring_aggregation', 'best')}")
    if reg != 'below_threshold' and r.get('chunks_analysed') is not None and r['chunks_analysed'] < 5:
        L.append(f"  Length note       : {r['chunks_analysed']} analysable chunk(s), fewer than five: the ranking is shown "
                 "without a vote-based level.")
    if reg == 'below_threshold':
        L += ["",
              f"  Eligibility       : TEXT TOO SHORT TO FORM A CHUNK ({r['n_tokens']:,} tokens; a chunk has {r['chunk_tokens']:,}).",
              "  The text is catalogued and not scored.",
              "-" * width]
        return "\n".join(L)
    if r.get('probability_calibrated'):
        L.append('  Probability model : available (chunk-level; aggregate is descriptive)')
    else:
        L.append('  Probability model : not used (evidence levels rely on chunk votes and the open-set gap threshold)')
    o = r.get('textual_overlaps')
    if o:
        _basis = (f"threshold {o['threshold']:.1%} of tokens" if o.get('rule', 'threshold') == 'threshold'
                  else "at least 0.5% of tokens and at least three times the next candidate")
        L.append(f"  TEXTUAL OVERLAP   : shares 8-word phrases found only in the reference texts of ({_basis}):")
        L += [f"                        {a_}: {c_:.1%} of the text" for a_, c_ in o['authors']]
        if o['compilation']:
            L += ["                      Several authors each account for a large exclusive share: the text appears to be a",
                  "                      COMPILATION of passages found in their texts. Attribution of the whole to one",
                  "                      author is better replaced by a passage-by-passage comparison with these sources."]
        else:
            L += ["                      The text may be a version, excerpt or dependent of that author's text: compare",
                  "                      directly. The overlap indicates a textual relation; common authorship is read from the stylistic evidence."]
    top = r['whole_text_ranking']
    if reg != 'translated':
        L.append("  Whole-text ranking: " + "  >  ".join(f"{a} ({s})" for a, s in top) + f"   [gap {r['whole_text_gap']}]")
    if r.get('best_files') and reg != 'translated':
        L.append("  Best-matching reference file per candidate (compare genre and subject with the unknown text):")
        L += [f"     {a_}  ->  {f_}" for a_, f_ in r['best_files'].items()]
    if reg == 'translated':
        t = r['translated']
        L += ["",
              "  Genre: TRANSLATION. The text is profiled by affinity to known translated and authored texts;",
              "  resemblance among translations reflects source text and translation tradition.",
              "  Content-free affinity: " + ", ".join(
                  x for x in (f"to translated texts {t['mean_to_translated']:.3f}" if t['mean_to_translated'] is not None else "",
                              f"to authored texts {t['mean_to_authored']:.3f}" if t['mean_to_authored'] is not None else "") if x),
              "  Nearest known files (content-free features):"]
        L += [f"     {i}. {f}  [{g}]  {s}" for i, (f, g, s) in enumerate(t['nearest'], 1)]
        if t.get('reference_overlap'):
            L += ["  Textual dependence on known translated / scriptural reference texts (8-word phrases exclusive to one reference file):"]
            L += [f"     {n_}: {c_:.1%} of the text  ({k_} phrases)" for n_, c_, k_ in t['reference_overlap']]
    else:
        L += ["",
              f"  Chunk votes ({r['chunks_analysed']} chunks): " + ", ".join(f"{a}: {c}" for a, c in r['votes'][:4]),
              f"  Modal candidate   : {r['modal']}   share {r['modal_share']:.2f}  "
              f"(95% Wilson {r['modal_share_wilson'][0]:.2f}-{r['modal_share_wilson'][1]:.2f})",
              f"  Strong-gap chunks : {r['strong_gap_chunks']} of {r['chunks_analysed']}"
              + (f"  (threshold {cal.gap_strong}; {r['strong_gap_agreement']:.0%} for {r['strong_gap_modal']})"
                 if r['strong_gap_chunks'] else ""),
              f"  Mean chunk gap    : {r['mean_chunk_gap']:.4f}"]
        if r['open_set_p_top1'] is not None:
            L.append(f"  Open-set check    : mean chunk-level joint null-tail rate = {r['open_set_p_top1']:.2f} (both top score and gap)")
        if r.get('calibrated_chunk_p_correct') is not None:
            L.append(f"  Calibrated p(correct): mean chunk estimate = {r['calibrated_chunk_p_correct']:.2f} (not a text-level posterior)")
        if r['concordant_evidence'] is not None:
            L.append("  Concordant exclusivity evidence for the modal candidate: "
                     + (", ".join(r['concordant_evidence']) if r['concordant_evidence'] else "none"))
        lv = r['level']
        msg = {'strong': "STRONG: repeated strong-gap chunks agree on one candidate.",
               'supported': "SUPPORTED: most chunks point to one candidate" + (", with concordant exclusivity evidence" if r.get('concordant_evidence') else "") + "; not conclusive.",
               'indicative': "INDICATIVE: fewer than 5 analysable chunks; the ranking is shown but a vote-based level is not claimed.",
               'leaning': "LEANING: one candidate leads clearly (at least twice the chunks of the next) without a majority; read the ranked shares.",
               'inconclusive': "INCONCLUSIVE: the evidence does not separate one candidate from the others.",
               'no_match': "NO MATCH: the scores resemble those of texts whose author is absent from the reference set; no candidate is supported.",
               'uncalibrated': "PENDING CALIBRATION: pass --calibration (written by nasib_validate.py) to obtain an evidence level."}[lv]
        L += ["", f"  EVIDENCE LEVEL    : {msg}"]
    ev = r.get('evidence')
    if not ev and r.get('evidence_status') and r['evidence_status'] != 'ok':
        L += ["", f"  Exclusivity evidence: unavailable ({r['evidence_status']})."]
    if ev and reg != 'translated':
        st = ev['stats']
        a1, a2 = ev['top_cov8'], ev['top_vocab_z']
        L += ["", "  Exclusivity evidence (features found in one candidate's reference and in no other):",
              f"     exclusive-n-gram coverage : top {a1}  {st[a1]['cov8']:.3%} of tokens",
              ] + ([f"     exclusive-vocabulary z    : top {a2}  z = {st[a2]['vocab_z']:.1f}"] if reg != 'translated' else [])
        if reg != 'translated' and ev.get('top_svocab_z'):
            a3 = ev['top_svocab_z']
            L.append(f"     exclusive-stem vocabulary z : top {a3}  z = {st[a3].get('svocab_z', 0.0):.1f}")
        if ev['runs']:
            L.append(f"     longest exclusive phrases shared with {a1} (textual dependence; inspect for editorial apparatus):")
            L += [f"        [{n} words]  {ph[:110]}" for _, n, ph in ev['runs'][:3]]
    if r.get('markers'):
        L += ["", "  Marker evidence (words you supplied; prefixed, suffixed and inflected forms included):"]
        for m in r['markers']:
            forms = ', '.join(f"{f} x{n}" for f, n in m['forms'][:4])
            auth = '; '.join(f"{a_} {c_}x in {k_} file(s)" for a_, c_, k_ in m['authors'][:4]) or 'no candidate'
            tail = f"EXCLUSIVE to {m['exclusive']}" if m['exclusive'] else f"found in {m['authors_with']} of {m['pool']} candidates"
            L.append(f"     {m['marker']}: {m['count']}x in the text ({forms})")
            L.append(f"        known texts: {auth}  ->  {tail}")
            if m['references']:
                L.append("        reference texts: " + '; '.join(f"{n_[:40]} {c_}x" for n_, c_ in m['references']))
        if r.get('markers_missing'):
            L.append("     not found in the text: " + ', '.join(r['markers_missing']))
    if r.get('rare_terms'):
        L += ["", "  Rare terms shared with a candidate (stems found in at most 3 candidates; surface forms in the text;",
              "  names and subject terms reflect topic as well as authorship):"]
        for a_, terms in r['rare_terms'].items():
            L.append(f"     {a_}:")
            L += [f"        {st} ({c_}x, held by {k_} candidate(s)): {', '.join(fs)}" for st, c_, k_, fs in terms[:5]]
    L += ["", "  Scores and levels are empirical measures for ranking and comparing candidates; attributions are",
          "  hypotheses for philological corroboration.", "-" * width]
    return "\n".join(L)
