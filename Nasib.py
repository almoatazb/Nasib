#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
                              Nasib  ·  v1.0.0
        Arabic Authorship Attribution System  —  Stylometric Research Edition
================================================================================
Author       : Almoataz B. Al-Said
Organization : Moataz Tools
Year         : 2026   |   License: MIT

DESCRIPTION
  An interpretable, multi-feature stylometric framework for Arabic authorship
  attribution. A candidate ranking is produced by a weighted ensemble of ten
  feature families (word n-grams, function words, Burrows' Delta, sentence
  structure, MSTTR, punctuation, morphology, connectives, word lengths and
  POS-proxies). An optional legacy leave-one-out check and length-robustness test
  are available with --internal-check.

  Similarity scores and score bands rank the candidates; evidence levels come from
  calibration on held-out data. nasib_validate.py (companion script) provides held-out
  evaluation, baselines, ablation, an open-set null distribution and empirical calibration.

ARCHITECTURE (v1.0.0)
  - Core: Python with NumPy (required); optional: matplotlib, chardet, scikit-learn, scipy
  - Lexicons pass through the same normalization as the text (every entry matchable)
  - Burrows' Delta uses a global MFW list with corpus-wide z-scores (never two-text z)
  - Metadata headers are stripped before analysis (no author-name leakage)
  - Reproducible: deterministic, no randomness; all parameters in a JSON config

USAGE
  python Nasib.py --corpus Corpus [--out DIR] [--config nasib_config.json]
                  [--calibration nasib_calibration.json] [--genre-map genre.csv]
  python Nasib.py --version

COMPANION FILES (same folder)
  nasib_validate.py   held-out evaluation, baselines, calibration (writes nasib_calibration.json)
  nasib_assess.py     regimes (authored / translated / below_threshold) and calibrated evidence levels
  nasib_evidence.py   exclusivity evidence (exclusive vocabulary and n-grams, textual overlap)

CORPUS STRUCTURE
  Corpus/
    UnknownTexts/                (anonymous texts, .txt)
    UnknownTranslated/           (optional: anonymous texts that are translations)
    ReferenceTexts/              (optional: known translated / scriptural texts; reference only)
    KnownAuthors/                flat files (author read from the 'المؤلف:' header
                                 line) OR one subdirectory per author
================================================================================
"""

import os
import re
import statistics
import sys
import math
import json
import csv
import time
import warnings

ASSESS_ERROR = None
try:                                   # evidence assessment (companion modules, same folder)
    import nasib_assess as ASSESS
except Exception as _e:                # the core tool still works without them, but says so
    ASSESS = None
    ASSESS_ERROR = f"{type(_e).__name__}: {_e}"
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict

warnings.filterwarnings('ignore')

# -- Optional dependencies -----------------------------------------------------
try:
    import chardet
    HAS_CHARDET = True
except ImportError:
    HAS_CHARDET = False

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# ==============================================================================
#  SECTION 1  —  METADATA
# ==============================================================================

TOOL_NAME    = "Nasib"
TOOL_VERSION = "1.0.0"
TOOL_AUTHOR  = "Almoataz B. Al-Said"
TOOL_ORG     = "Moataz Tools"
TOOL_YEAR    = "2026"
TOOL_LICENSE = "MIT"
TOOL_DESC    = "Arabic Authorship Attribution System — Stylometric Research Edition"


def print_banner():
    w = 80
    inner = w - 2
    def row(text="", pad_char=" "):
        return "║" + text.center(inner) + "║"

    lines = [
        "╔" + "═" * inner + "╗",
        row(),
        row("N  A  S  I  B"),
        row("v" + TOOL_VERSION),
        row(),
        row(TOOL_DESC),
        row(),
        row("Author      : " + TOOL_AUTHOR),
        row("Organization: " + TOOL_ORG),
        row("Year: " + TOOL_YEAR + "   |   License: " + TOOL_LICENSE),
        row(),
        "╠" + "═" * inner + "╣",
        row("  FEATURE SET"),
        "║" + " " * inner + "║",
        "║  " + "Stylometric Features".ljust(38) + "Statistical Measures".ljust(38) + "  ║",
        "║  " + ("-" * 36).ljust(38) + ("-" * 36).ljust(38) + "  ║",
        "║  " + "N-gram profiles (1-10)".ljust(38) + "Burrows Delta (Z-score norm.)".ljust(38) + "  ║",
        "║  " + "Function-word fingerprints".ljust(38) + "Cosine similarity (TF vectors)".ljust(38) + "  ║",
        "║  " + "Morphological profiling".ljust(38) + "Cohen's d effect size".ljust(38) + "  ║",
        "║  " + "Connective frequency".ljust(38) + "MSTTR (segmental TTR)".ljust(38) + "  ║",
        "║  " + "Sentence rhythm analysis".ljust(38) + "Yule's K constant".ljust(38) + "  ║",
        "║  " + "Punctuation cadence".ljust(38) + "Hapax Legomena ratio".ljust(38) + "  ║",
        "║  " + "Word-length distribution".ljust(38) + "Honore's R statistic".ljust(38) + "  ║",
        "║  " + "Prefix / suffix patterns".ljust(38) + "Weighted ensemble scoring".ljust(38) + "  ║",
        row(),
        "║  " + "Output Files".ljust(inner - 2) + "  ║",
        "║  " + ("-" * 70).ljust(inner - 2) + "  ║",
        "║  " + "00_Log.txt   00_Snapshot.txt   results.json   results.csv".ljust(inner - 2) + "  ║",
        "║  " + "[text]_report.txt   assessment.json   candidate_pool.csv".ljust(inner - 2) + "  ║",
        "║  " + "viz_01..05 (PNG 300 DPI, publication-ready)".ljust(inner - 2) + "  ║",
        row(),
        "╚" + "═" * inner + "╝",
    ]
    print("\n" + "\n".join(lines) + "\n")


# ==============================================================================
#  SECTION 2  —  LOGGER
# ==============================================================================

class Logger:
    SEP  = "-" * 78
    SEP2 = "=" * 78

    def __init__(self, log_path: Path):
        self.log_path    = log_path
        self.start_time  = time.time()
        self._step_t     = 0.0
        self._entries    = []
        self._write_header()

    def _write_header(self):
        self._raw([
            self.SEP2,
            f"  {TOOL_NAME} v{TOOL_VERSION}  —  Processing Log",
            f"  {TOOL_DESC}",
            f"  Author: {TOOL_AUTHOR}  |  {TOOL_ORG}  |  {TOOL_YEAR}",
            self.SEP2,
            f"  Session started : {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}",
            f"  Log file        : {self.log_path.name}",
            self.SEP2, "",
        ])

    def _raw(self, lines):
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")

    def _ts(self):
        return datetime.now().strftime('%H:%M:%S')

    def step_start(self, label: str):
        self._step_t = time.time()
        msg = f"[{self._ts()}]  >>  {label}"
        print(f"\n{msg}")
        self._raw([msg])

    def step_end(self, label: str, detail: str = ""):
        elapsed = time.time() - self._step_t
        self._entries.append((label, elapsed, detail))
        msg = f"[{self._ts()}]  OK  {label}  ({elapsed:.2f}s)"
        if detail:
            msg += f"  --  {detail}"
        print(f"    {msg}")
        self._raw([f"    {msg}"])

    def info(self, message: str):
        msg = f"[{self._ts()}]  ..  {message}"
        print(f"    {msg}")
        self._raw([f"    {msg}"])

    def warn(self, message: str):
        msg = f"[{self._ts()}]  !!  {message}"
        print(f"    {msg}")
        self._raw([f"    {msg}"])

    def finalize(self):
        total = time.time() - self.start_time
        lines = [
            "", self.SEP2, "  PROCESSING SUMMARY", self.SEP2,
            f"  Session ended : {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}",
            f"  Total elapsed : {total:.2f}s  ({total / 60:.2f} min)", "",
            f"  {'Step':<50} {'Duration':>10}  {'Share':>7}  Note",
            f"  {self.SEP}",
        ]
        for lbl, dur, det in self._entries:
            pct  = f"{dur / total * 100:.1f}%" if total > 0 else "---"
            note = f"  {det}" if det else ""
            lines.append(f"  {lbl:<50} {dur:>8.2f}s  {pct:>7}{note}")
        lines += ["", self.SEP2, ""]
        self._raw(lines)


# ==============================================================================
#  SECTION 3  —  ARABIC TEXT ENGINE
# ==============================================================================

try:
    import numpy as np
except ImportError:
    sys.exit("Nasib requires numpy:  pip install numpy")


class NgramVector:
    """Compact word n-gram profile: sorted 64-bit n-gram keys with their counts (about 12 bytes per entry,
    versus roughly 150 for a dictionary keyed by strings). Keys come from a deterministic hash of the word
    sequence, so results do not depend on the Python hash seed."""
    __slots__ = ('keys', 'vals', 'norm', 'n_unigrams')

    def __init__(self, keys, vals, n_unigrams=0):
        self.keys, self.vals, self.n_unigrams = keys, vals, n_unigrams
        v = vals.astype(np.float64)
        self.norm = float(np.sqrt(np.dot(v, v))) if len(vals) else 0.0

    def __len__(self):
        return len(self.keys)

    def cosine(self, other) -> float:
        if not len(self.keys) or not len(other.keys) or not self.norm or not other.norm:
            return 0.0
        a, b = (self, other) if len(self.keys) <= len(other.keys) else (other, self)
        idx = np.searchsorted(b.keys, a.keys)
        idx[idx >= len(b.keys)] = len(b.keys) - 1
        hit = b.keys[idx] == a.keys
        if not hit.any():
            return 0.0
        num = float(np.dot(a.vals[hit].astype(np.float64), b.vals[idx[hit]].astype(np.float64)))
        return num / (self.norm * other.norm)


class ArabicEngine:
    """
    Full Arabic text normalization, cleaning, and stylometric feature extraction.
    All features are computed on normalized, cleaned text unless noted otherwise.
    """

    # -- Compiled regex patterns -----------------------------------------------
    _DIACRITICS  = re.compile(
        r'[\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]'
    )
    _WHITESPACE  = re.compile(r'\s+')
    _NON_ARABIC  = re.compile(r'[a-zA-Z0-9]')
    _PUNCT_STRIP = re.compile(r'[^\w\s.!?،؛؟]')
    _SENT_SPLIT  = re.compile(r'[.!?؟،؛\n]')

    # -- Translation tables (O(n) normalization) --------------------------------
    _ALEF = str.maketrans({'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا'})   # duplicate key removed
    _TATWEEL = re.compile('\u0640')                                    # kashida
    _AR_DIGITS = re.compile('[\u0660-\u0669\u06F0-\u06F9]')         # Arabic-Indic digits

    # Normalization steps can be switched off individually (preprocessing
    # ablation) and the word n-gram depth is configurable (default 3).
    NORMALIZE = {'diacritics': True, 'alef': True, 'teh': True, 'yeh': True}
    NGRAM_MAX = 3
    MFW_TOP_N = 200
    _TEH  = str.maketrans({'ة': 'ه', 'ۃ': 'ه'})
    _YEH  = str.maketrans({'ى': 'ي', 'ئ': 'ي'})

    # -- Arabic linguistic resources -------------------------------------------
    _RAW_FUNCTION_WORDS = {
        'في', 'من', 'إلى', 'على', 'أن', 'هذا', 'هذه', 'التي', 'الذي',
        'ولا', 'لكن', 'إن', 'كان', 'قد', 'لم', 'لن', 'ما', 'لا', 'عن',
        'مع', 'أو', 'له', 'بها', 'ذلك', 'كل', 'عند', 'غير', 'بعد', 'قبل',
        'حتى', 'ثم', 'هل', 'كيف', 'أي', 'اللذان', 'اللتان', 'هو', 'هي',
        'نحن', 'أنا', 'أنت', 'هم', 'إذا', 'حين', 'عندما', 'بين', 'منذ',
        'عليه', 'عليها', 'عليهم', 'منه', 'منها', 'منهم', 'فيه', 'فيها',
        'فيهم', 'إنه', 'إنها', 'إنهم', 'كما', 'مما', 'لما', 'بما', 'وما',
        'وقد', 'وإن', 'وأن', 'وكان', 'وكانت', 'وهو', 'وهي', 'وهم',
        'أنه', 'أنها', 'أنهم', 'ذلك', 'تلك', 'هؤلاء', 'أولئك',
    }
    _RAW_CONNECTIVES = {
        'و', 'ف', 'ثم', 'أو', 'أم', 'لكن', 'بل', 'حتى', 'إذ', 'إذن',
        'لذلك', 'وبالتالي', 'ومع', 'ولهذا', 'ولذا', 'فلذلك',
    }
    _RAW_PREFIXES = {'ال', 'وال', 'بال', 'فال', 'كال', 'و', 'ف', 'ب', 'ك', 'ل', 'لل', 'فل'}
    _RAW_SUFFIXES = {
        'ه', 'ها', 'هم', 'هن', 'هما', 'ك', 'كم', 'كن', 'ي', 'نا',
        'ان', 'ون', 'ين', 'ات', 'ية', 'تان', 'تين',
    }

    # ==========================================================================
    #  Normalization
    # ==========================================================================

    @classmethod
    def rebuild_lexicons(cls):
        """Lexicons are passed through the *same* normalization as the text,
        so every entry can match (e.g. 'إلى' is stored as the normalized 'الي')."""
        nz = cls().normalize
        cls.FUNCTION_WORDS = {nz(w) for w in cls._RAW_FUNCTION_WORDS}
        cls.CONNECTIVES    = {nz(w) for w in cls._RAW_CONNECTIVES}
        cls.PREFIXES       = {nz(w) for w in cls._RAW_PREFIXES}
        cls.SUFFIXES       = {nz(w) for w in cls._RAW_SUFFIXES}

    def normalize(self, text: str) -> str:
        f = self.NORMALIZE
        text = self._TATWEEL.sub('', text)
        if f.get('diacritics', True):
            text = self._DIACRITICS.sub('', text)
        if f.get('alef', True):
            text = text.translate(self._ALEF)
        if f.get('teh', True):
            text = text.translate(self._TEH)
        if f.get('yeh', True):
            text = text.translate(self._YEH)
        return self._WHITESPACE.sub(' ', text).strip()

    TRANSLATOR_KEYS = ('المترجم', 'الناقل')

    @classmethod
    def header_fields(cls, raw: str) -> dict:
        """'key: value' lines of the metadata header (only when a ----- separator closes it)."""
        lines = raw.splitlines()
        for i, ln in enumerate(lines[:40]):
            if re.fullmatch(r'\s*[-_=]{8,}\s*', ln):
                out = {}
                for h in lines[:i]:
                    m = re.match(r'^\s*([^:：]{1,25}?)\s*[:：]\s*(.*)$', h)
                    if m:
                        out[m.group(1).strip()] = m.group(2).strip()
                return out
        return {}

    @classmethod
    def declared_translation(cls, raw: str) -> bool:
        """True when the header names a translator (e.g. 'المترجم: ...')."""
        f = cls.header_fields(raw)
        return any(f.get(k, '').strip(' ؟?-–.') for k in cls.TRANSLATOR_KEYS)

    # Optional regular expressions; every LINE that matches is removed before analysis
    # (editorial apparatus: transcription conventions, folio markers, notes). Set via the
    # 'editorial_patterns' key of the JSON configuration. Default: none.
    EDITORIAL_PATTERNS = []
    # Optional [start_regex, end_regex] pairs; the lines from a start match to the next end match
    # (inclusive) are removed, e.g. an editor's manuscript legend. A block with no end within
    # 60 lines is left untouched. Set via 'editorial_blocks' in the JSON configuration.
    EDITORIAL_BLOCKS = []

    @classmethod
    def strip_header(cls, raw: str) -> str:
        """Remove the metadata block (Kitab / Mu'allif / ---- line) so that author names
        and 'majhul' do not leak into the analysed text, then any configured editorial lines."""
        lines = raw.splitlines()
        for i, ln in enumerate(lines[:40]):
            if re.fullmatch(r'\s*[-_=]{8,}\s*', ln):
                lines = lines[i + 1:]
                break
        for start, end in cls.EDITORIAL_BLOCKS:
            rs, re_ = re.compile(start), re.compile(end)
            out, i = [], 0
            while i < len(lines):
                if rs.search(lines[i]):
                    j = next((k for k in range(i + 1, min(i + 61, len(lines))) if re_.search(lines[k])), None)
                    if j is not None:
                        i = j + 1
                        continue
                out.append(lines[i]); i += 1
            lines = out
        if cls.EDITORIAL_PATTERNS:
            pats = [re.compile(p) for p in cls.EDITORIAL_PATTERNS]
            lines = [ln for ln in lines if not any(p.search(ln) for p in pats)]
        return '\n'.join(lines)

    _EV_PUNCT = re.compile(r'[.,!?،؛؟:؛]+')

    def tokens_for_evidence(self, cleaned: str) -> list:
        """Whitespace tokens of cleaned text with attached punctuation removed (for exclusivity evidence and
        markers; the stylometric features keep punctuation because sentence statistics need it)."""
        return [t for t in (self._EV_PUNCT.sub('', w) for w in cleaned.split()) if t]

    def clean(self, text: str) -> str:
        text = self.normalize(text)
        text = self._AR_DIGITS.sub('', text)
        text = self._NON_ARABIC.sub('', text)
        text = self._PUNCT_STRIP.sub('', text)
        return self._WHITESPACE.sub(' ', text).strip()

    # ==========================================================================
    #  Lexical features
    # ==========================================================================

    _WORD_ID = {}

    @classmethod
    def _word_id(cls, w: str) -> int:
        h = cls._WORD_ID.get(w)
        if h is None:                         # FNV-1a, 64 bit: stable across runs and machines
            h = 14695981039346656037
            for byte in w.encode('utf-8'):
                h = ((h ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            cls._WORD_ID[w] = h
        return h

    def ngrams(self, text: str, max_n: int = None) -> "NgramVector":
        """Word n-grams from unigrams to max_n-grams (default: NGRAM_MAX), as a compact NgramVector."""
        max_n = max_n or self.NGRAM_MAX
        words = text.split()
        L = len(words)
        if L == 0:
            return NgramVector(np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int32), 0)
        ids = np.fromiter((self._word_id(w) for w in words), dtype=np.uint64, count=L)
        mult, sep = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xD6E8FEB86659FD93)
        parts = []
        with np.errstate(over='ignore'):
            for n in range(1, min(max_n, L) + 1):
                m = L - n + 1
                h = ids[:m].copy()
                for k in range(1, n):
                    h = (h * mult) ^ ids[k:k + m]
                h ^= np.uint64(n) * sep
                parts.append(h)
        keys, counts = np.unique(np.concatenate(parts), return_counts=True)
        n_uni = int(len(np.unique(parts[0])))
        return NgramVector(keys, counts.astype(np.int32), n_uni)

    def ttr(self, text: str) -> float:
        """Type-Token Ratio — simple global."""
        words = text.split()
        return len(set(words)) / len(words) if words else 0.0

    def msttr(self, text: str, window: int = 200) -> float:
        """
        Mean Segmental TTR (MSTTR): the average type-token ratio over consecutive,
        non-overlapping segments of `window` tokens (a trailing partial segment is
        dropped). Less sensitive to text length than raw TTR.
        """
        words = text.split()
        if len(words) < window:
            return self.ttr(text)
        ttrs = []
        for i in range(0, len(words) - window + 1, window):
            chunk = words[i:i + window]
            ttrs.append(len(set(chunk)) / window)
        return sum(ttrs) / len(ttrs) if ttrs else 0.0

    def hapax_legomena_ratio(self, text: str) -> float:
        """Proportion of words appearing exactly once."""
        words = text.split()
        if not words:
            return 0.0
        freq = Counter(words)
        return sum(1 for c in freq.values() if c == 1) / len(words)

    def dis_legomena_ratio(self, text: str) -> float:
        """Proportion of words appearing exactly twice."""
        words = text.split()
        if not words:
            return 0.0
        freq = Counter(words)
        return sum(1 for c in freq.values() if c == 2) / len(words)

    def yules_k(self, text: str) -> float:
        """
        Yule's K characteristic constant.
        K = 10^4 * (sum(r^2 * V(r,N)) - N) / N^2
        Lower K = more diverse vocabulary.
        """
        words = text.split()
        N = len(words)
        if N < 100:
            return 0.0
        freq = Counter(words)
        spec = Counter(freq.values())
        s    = sum(r * r * v for r, v in spec.items())
        return 10_000 * (s - N) / (N * N)

    def honores_r(self, text: str) -> float:
        """
        Honore's R statistic — another richness measure.
        R = 100 * log(N) / (1 - V1/V)
        where V1 = hapax count, V = vocabulary size, N = token count.
        """
        words = text.split()
        N = len(words)
        if N < 50:
            return 0.0
        freq = Counter(words)
        V    = len(freq)
        V1   = sum(1 for c in freq.values() if c == 1)
        if V == 0 or V1 == V:
            return 0.0
        return 100.0 * math.log(N) / (1.0 - V1 / V)

    def avg_word_frequency(self, text: str) -> float:
        """Mean frequency of words (N / V)."""
        words = text.split()
        if not words:
            return 0.0
        return len(words) / max(len(set(words)), 1)

    # ==========================================================================
    #  Syntactic / structural features
    # ==========================================================================

    def sentence_stats(self, text: str) -> dict:
        """Detailed sentence-length statistics."""
        segs = [s.strip() for s in self._SENT_SPLIT.split(text) if len(s.strip()) > 2]
        if not segs:
            return {'count': 0, 'avg': 0.0, 'median': 0.0,
                    'std': 0.0, 'min': 0, 'max': 0, 'variance': 0.0}
        lens        = [len(s.split()) for s in segs]
        N           = len(lens)
        avg         = sum(lens) / N
        var         = sum((l - avg) ** 2 for l in lens) / N
        sorted_lens = sorted(lens)
        median      = sorted_lens[N // 2] if N % 2 == 1 else (sorted_lens[N // 2 - 1] + sorted_lens[N // 2]) / 2
        return {
            'count':    N,
            'avg':      avg,
            'median':   median,
            'std':      math.sqrt(var),
            'min':      min(lens),
            'max':      max(lens),
            'variance': var,
        }

    def function_word_profile(self, text: str) -> dict:
        """Relative frequency of each function word."""
        words = text.split()
        N     = len(words)
        freq  = Counter(w for w in words if w in self.FUNCTION_WORDS)
        if N == 0:
            return {}
        return {k: v / N for k, v in freq.items()}

    def connective_profile(self, text: str) -> dict:
        """Relative frequency of Arabic connectives / discourse markers."""
        words = text.split()
        N     = len(words)
        freq  = Counter(w for w in words if w in self.CONNECTIVES)
        if N == 0:
            return {}
        # wa-/fa- attached to a following word (they are never free tokens
        # once whitespace-tokenized). Heuristic: may also fire on words whose
        # radical starts with w/f (documented limitation).
        for w in words:
            if len(w) >= 4 and w[0] == 'و' and not w.startswith('وال'):
                freq['و-'] += 1
            elif len(w) >= 4 and w[0] == 'ف' and not w.startswith('فال'):
                freq['ف-'] += 1
        return {k: v / N for k, v in freq.items()}

    def morphological_profile(self, text: str) -> dict:
        """Prefix and suffix usage rates — Arabic morphological fingerprint."""
        words     = text.split()
        N         = len(words)
        pre_cnt   = Counter()
        suf_cnt   = Counter()
        for w in words:
            if len(w) >= 3:
                for p in sorted(self.PREFIXES, key=len, reverse=True):
                    if w.startswith(p):
                        pre_cnt[p] += 1
                        break
                for s in sorted(self.SUFFIXES, key=len, reverse=True):
                    if w.endswith(s):
                        suf_cnt[s] += 1
                        break
        if N == 0:
            return {'prefixes': {}, 'suffixes': {},
                    'prefix_rate': 0.0, 'suffix_rate': 0.0}
        return {
            'prefixes':     {k: v / N for k, v in pre_cnt.items()},
            'suffixes':     {k: v / N for k, v in suf_cnt.items()},
            'prefix_rate':  sum(pre_cnt.values()) / N,
            'suffix_rate':  sum(suf_cnt.values()) / N,
        }

    def word_length_dist(self, text: str) -> dict:
        """Distribution statistics of word lengths."""
        words = text.split()
        if not words:
            return {}
        lens         = [len(w) for w in words]
        N            = len(lens)
        avg          = sum(lens) / N
        var          = sum((l - avg) ** 2 for l in lens) / N
        sorted_lens  = sorted(lens)
        # Correct median: middle value of the sorted list
        median = sorted_lens[N // 2] if N % 2 == 1 else (sorted_lens[N // 2 - 1] + sorted_lens[N // 2]) / 2
        return {
            'mean':       avg,
            'median':     median,
            'std':        math.sqrt(var),
            'variance':   var,
            'short_pct':  sum(1 for l in lens if l <= 3) / N,
            'medium_pct': sum(1 for l in lens if 4 <= l <= 7) / N,
            'long_pct':   sum(1 for l in lens if l >= 8) / N,
            'max':        max(lens),
            'min':        min(lens),
        }

    def punctuation_profile(self, raw_text: str) -> dict:
        """Character-level punctuation frequency (use raw text, before cleaning)."""
        N = len(raw_text)
        if N == 0:
            return {}
        marks = list('.,،؛:!?؟()')
        return {p: raw_text.count(p) / N for p in marks}

    def burrows_mfw(self, text: str, top_n: int = None) -> dict:
        """Relative frequencies of ALL word types. The global MFW list is selected in
        build_corpus_mfw_stats, so a word is never scored 0 merely because it fell
        outside a single text's own top-N."""
        words = text.split()
        if not words:
            return {}
        N    = len(words)
        freq = Counter(words)
        items = freq.most_common(top_n) if top_n else freq.items()
        return {w: c / N for w, c in items}

    def pos_like_tags(self, text: str) -> dict:
        """
        Heuristic part-of-speech proxies for Arabic (no external tagger required).
        Counts words matching definite article, question particles, etc.
        """
        words = text.split()
        N     = len(words)
        if N == 0:
            return {}
        def_article = sum(1 for w in words if w.startswith('ال') and len(w) > 3)
        nz = self.normalize   # lexicon entries pass through the text normalization
        qset = {nz(x) for x in ('هل', 'كيف', 'ما', 'من', 'أين', 'متى', 'لماذا', 'أي')}
        nset = {nz(x) for x in ('لا', 'لم', 'لن', 'ما', 'ليس', 'غير')}
        question    = sum(1 for w in words if w in qset)
        neg         = sum(1 for w in words if w in nset)
        return {
            'def_article_rate': def_article / N,
            'question_rate':    question / N,
            'negation_rate':    neg / N,
        }

    # ==========================================================================
    #  Corpus-level statistics (for the unknown text standalone report)
    # ==========================================================================

    def full_text_statistics(self, raw_text: str, cleaned: str) -> dict:
        """
        Comprehensive descriptive statistics on the unknown text itself —
        independent of any comparison. Used in the standalone analysis section.
        """
        words    = cleaned.split()
        raw_words = raw_text.split()
        N        = len(words)
        freq     = Counter(words)
        V        = len(freq)
        sentences = [s.strip() for s in self._SENT_SPLIT.split(cleaned) if len(s.strip()) > 2]
        lens_s   = [len(s.split()) for s in sentences] if sentences else [0]
        lens_w   = [len(w) for w in words] if words else [0]

        hapax_cnt = sum(1 for c in freq.values() if c == 1)
        dis_cnt   = sum(1 for c in freq.values() if c == 2)

        avg_s    = sum(lens_s) / len(lens_s)
        avg_w    = sum(lens_w) / len(lens_w)
        std_s    = math.sqrt(sum((l - avg_s)**2 for l in lens_s) / len(lens_s))
        std_w    = math.sqrt(sum((l - avg_w)**2 for l in lens_w) / len(lens_w))

        def _median(lst):
            s = sorted(lst)
            n = len(s)
            return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2

        med_s = _median(lens_s)
        med_w = _median(lens_w)

        top20    = freq.most_common(20)
        func_cnt = sum(freq.get(w, 0) for w in self.FUNCTION_WORDS)
        conn_cnt = sum(freq.get(w, 0) for w in self.CONNECTIVES)
        def_cnt  = sum(1 for w in words if w.startswith('ال') and len(w) > 3)

        return {
            # Token counts
            'raw_char_count':     len(raw_text),
            'cleaned_char_count': len(cleaned),
            'token_count':        N,
            'raw_token_count':    len(raw_words),
            'sentence_count':     len(sentences),
            'vocabulary_size':    V,
            # Richness
            'ttr':                V / N if N else 0.0,
            'msttr_200':          self.msttr(cleaned, 200),
            'hapax_count':        hapax_cnt,
            'hapax_ratio':        hapax_cnt / N if N else 0.0,
            'dis_legomena_count': dis_cnt,
            'dis_legomena_ratio': dis_cnt / N if N else 0.0,
            'yules_k':            self.yules_k(cleaned),
            'honores_r':          self.honores_r(cleaned),
            'avg_word_frequency': N / V if V else 0.0,
            # Sentence metrics
            'sent_avg_length':    avg_s,
            'sent_std_length':    std_s,
            'sent_min_length':    min(lens_s),
            'sent_max_length':    max(lens_s),
            'sent_median_length': med_s,
            # Word metrics
            'word_avg_length':    avg_w,
            'word_std_length':    std_w,
            'word_median_length': med_w,
            'word_min_length':    min(lens_w) if lens_w else 0,
            'word_max_length':    max(lens_w) if lens_w else 0,
            # Style markers
            'function_word_rate': func_cnt / N if N else 0.0,
            'connective_rate':    conn_cnt / N if N else 0.0,
            'def_article_rate':   def_cnt / N if N else 0.0,
            # Top frequency
            'top20_words':        top20,
        }

    # ==========================================================================
    #  Full feature bundle
    # ==========================================================================

    def extract_all(self, raw_text: str) -> dict:
        raw_text = self.strip_header(raw_text)
        cleaned = self.clean(raw_text)
        return {
            'ngrams':           self.ngrams(cleaned),
            'sentence_stats':   self.sentence_stats(cleaned),
            'ttr':              self.ttr(cleaned),
            'msttr':            self.msttr(cleaned),
            'hapax':            self.hapax_legomena_ratio(cleaned),
            'dis_legomena':     self.dis_legomena_ratio(cleaned),
            'yules_k':          self.yules_k(cleaned),
            'honores_r':        self.honores_r(cleaned),
            'function_words':   self.function_word_profile(cleaned),
            'connectives':      self.connective_profile(cleaned),
            'morphology':       self.morphological_profile(cleaned),
            'word_lengths':     self.word_length_dist(cleaned),
            'punctuation':      self.punctuation_profile(raw_text),
            'burrows_mfw':      self.burrows_mfw(cleaned),
            'pos_proxies':      self.pos_like_tags(cleaned),
            'word_count':       len(cleaned.split()),
            'char_count':       len(cleaned),
            '_raw_text':        raw_text,
            '_cleaned_text':    cleaned,
        }


ArabicEngine.rebuild_lexicons()


# ==============================================================================
#  SECTION 4  —  SIMILARITY ENGINE
# ==============================================================================

class SimilarityEngine:
    """
    Multi-feature weighted similarity scorer with statistical normalization.

    Weights are grounded in the stylometric literature:
      - Burrows' Delta and n-gram profiles are the strongest discriminators.
      - Function words are highly author-specific (Mosteller & Wallace 1964).
      - MSTTR is more reliable than raw TTR for length-unequal corpora.
    """

    WEIGHTS = {
        'ngram':          0.25,   # strongest lexical discriminator
        'function_words': 0.18,   # subconscious syntactic habit
        'burrows':        0.17,   # gold-standard Delta
        'sentence':       0.09,   # rhythmic/structural pattern
        'msttr':          0.07,   # stable vocabulary diversity
        'punctuation':    0.06,   # typographic style
        'morphology':     0.06,   # Arabic-specific affixation
        'connectives':    0.05,   # discourse organization
        'word_lengths':   0.04,   # morphological complexity
        'pos_proxies':    0.03,   # definiteness / negation / question rate
    }

    # -- Vector operations -----------------------------------------------------

    @staticmethod
    def cosine(v1: dict, v2: dict) -> float:
        if isinstance(v1, NgramVector):
            return v1.cosine(v2)
        if not v1 or not v2:
            return 0.0
        keys  = set(v1) & set(v2)
        num   = sum(v1[k] * v2[k] for k in keys)
        d1    = math.sqrt(sum(x * x for x in v1.values()))
        d2    = math.sqrt(sum(x * x for x in v2.values()))
        return num / (d1 * d2) if d1 and d2 else 0.0

    @staticmethod
    def scalar_sim(a: float, b: float, scale: float = 1.0) -> float:
        """Proximity of two scalars; normalized by expected scale."""
        return 1.0 / (1.0 + abs(a - b) / scale)

    # -- Burrows' Delta (corpus-wide Z-score normalization) --------------------
    #
    #  METHODOLOGICAL NOTE:
    #  Z-scores computed from only 2 texts mathematically always yield |z1 - z2| = 2.0 for any differing word,
    #  making Delta a constant 2.0 regardless of actual stylistic distance
    #  (see test_delta_degeneracy.py). Nasib therefore uses corpus-wide statistics
    #  (cf. Burrows 2002; Evert et al. 2017 on Delta variants):
    #    For each word w in the global top-N MFW list:
    #      mu_w   = mean frequency of w across ALL known-author texts
    #      sig_w  = std dev of w across ALL known-author texts
    #      z_i(w) = (freq_i(w) - mu_w) / sig_w
    #    Delta(T1, T2) = mean( |z_T1(w) - z_T2(w)| ) over all MFW words
    #
    #  This requires pre-computing corpus-wide statistics from all known authors.
    #  They are passed in as `corpus_stats` = {word: (mu, sigma)}.
    #
    #  Eder's Simple Delta (fallback when corpus_stats unavailable):
    #    Delta = mean( |f1(w) - f2(w)| ) — Linear, not Z-normalized.
    #  -----------------------------------------------------------------------

    @staticmethod
    def build_corpus_mfw_stats(all_author_features: dict, top_n: int = None) -> dict:
        """
        The MFW list is GLOBAL — the top-N words by mean relative frequency
        across the reference author profiles (each author weighted equally) — and
        mean / population-SD are computed over those words using every author's
        full relative-frequency table.
        Returns {word: (mu, sigma)}.
        """
        top_n = top_n or ArabicEngine.MFW_TOP_N
        profiles = [f.get('burrows_mfw', {}) for f in all_author_features.values()]
        profiles = [p for p in profiles if p]
        if not profiles:
            return {}
        n = len(profiles)
        mean_rf: dict = {}
        for p in profiles:
            for w, f in p.items():
                mean_rf[w] = mean_rf.get(w, 0.0) + f / n
        top_words = sorted(mean_rf, key=mean_rf.get, reverse=True)[:top_n]
        stats: dict = {}
        for w in top_words:
            vals = [p.get(w, 0.0) for p in profiles]
            mu   = sum(vals) / n
            sig  = math.sqrt(sum((v - mu) ** 2 for v in vals) / n) if n > 1 else 0.0
            stats[w] = (mu, sig)
        return stats

    @staticmethod
    def burrows_delta(mfw1: dict, mfw2: dict,
                      corpus_stats: dict = None) -> float:
        """
        Burrows' Delta — stylometric distance between two texts.

        If corpus_stats (from build_corpus_mfw_stats) is provided:
            Uses full corpus-wide Z-score normalization (Burrows 2002).
            Delta = mean( |z1(w) - z2(w)| ) over MFW union.

        If corpus_stats is None (only 2 texts available):
            Falls back to Eder's Simple Delta:
            Delta = mean( |f1(w) - f2(w)| ) over MFW union.
            This is unbiased and avoids the constant-2.0 collapse.

        Lower Delta = more similar authors.
        """
        if not mfw1 or not mfw2:
            return 1.0

        deltas = []

        if corpus_stats:
            # Full Z-score normalized Burrows' Delta over the GLOBAL MFW list 
            for w in corpus_stats:
                mu, sig = corpus_stats.get(w, (0.0, 0.0))
                f1 = mfw1.get(w, 0.0)
                f2 = mfw2.get(w, 0.0)
                if sig > 1e-10:
                    z1 = (f1 - mu) / sig
                    z2 = (f2 - mu) / sig
                    deltas.append(abs(z1 - z2))
                else:
                    # Word has same frequency across all authors — skip
                    pass
        else:
            # Eder's Simple Delta fallback (restricted to each text's own top-200)
            top1 = set(sorted(mfw1, key=mfw1.get, reverse=True)[:200])
            top2 = set(sorted(mfw2, key=mfw2.get, reverse=True)[:200])
            for w in top1 | top2:
                deltas.append(abs(mfw1.get(w, 0.0) - mfw2.get(w, 0.0)))

        if not deltas:
            return 1.0

        return sum(deltas) / len(deltas)

    # -- Effect-size metric (Cohen's d proxy) -----------------------------------

    @staticmethod
    def cohens_d_proxy(v1: dict, v2: dict) -> float:
        """
        Estimates effect size between two frequency distributions.
        d = |mean1 - mean2| / pooled_std
        Returned as similarity: 1 / (1 + d).
        """
        if not v1 or not v2:
            return 0.0
        vals1 = list(v1.values())
        vals2 = list(v2.values())
        m1    = sum(vals1) / len(vals1)
        m2    = sum(vals2) / len(vals2)
        s1    = math.sqrt(sum((x - m1) ** 2 for x in vals1) / len(vals1)) if len(vals1) > 1 else 0
        s2    = math.sqrt(sum((x - m2) ** 2 for x in vals2) / len(vals2)) if len(vals2) > 1 else 0
        sp    = math.sqrt((s1 ** 2 + s2 ** 2) / 2) if (s1 or s2) else 1e-9
        d     = abs(m1 - m2) / sp
        return 1.0 / (1.0 + d)

    # -- Morphological similarity ----------------------------------------------

    @staticmethod
    def morph_sim(m1: dict, m2: dict) -> float:
        p = SimilarityEngine.cosine(m1.get('prefixes', {}), m2.get('prefixes', {}))
        s = SimilarityEngine.cosine(m1.get('suffixes', {}), m2.get('suffixes', {}))
        r = SimilarityEngine.scalar_sim(m1.get('prefix_rate', 0), m2.get('prefix_rate', 0), 0.1)
        return (p + s + r) / 3.0

    # -- Word-length distribution similarity -----------------------------------

    @staticmethod
    def wld_sim(d1: dict, d2: dict) -> float:
        if not d1 or not d2:
            return 0.0
        mean_d = abs(d1.get('mean', 0) - d2.get('mean', 0))
        std_d  = abs(d1.get('std', 0)  - d2.get('std', 0))
        shrt_d = abs(d1.get('short_pct', 0) - d2.get('short_pct', 0))
        lng_d  = abs(d1.get('long_pct', 0)  - d2.get('long_pct', 0))
        return 1.0 / (1.0 + mean_d + std_d + shrt_d + lng_d)

    # -- Sentence-stats similarity ---------------------------------------------

    @staticmethod
    def sent_sim(s1: dict, s2: dict) -> float:
        if not s1 or not s2:
            return 0.0
        avg_d = abs(s1.get('avg', 0) - s2.get('avg', 0))
        std_d = abs(s1.get('std', 0) - s2.get('std', 0))
        med_d = abs(s1.get('median', 0) - s2.get('median', 0))
        return 1.0 / (1.0 + (avg_d + std_d + med_d) / 5.0)

    # -- POS-proxy similarity --------------------------------------------------

    @staticmethod
    def pos_sim(p1: dict, p2: dict) -> float:
        if not p1 or not p2:
            return 0.0
        keys = set(p1) & set(p2)
        diffs = [abs(p1[k] - p2[k]) for k in keys]
        return 1.0 / (1.0 + sum(diffs) * 20) if diffs else 0.0

    # -- Main scorer -----------------------------------------------------------

    def score(self, f_unk: dict, f_known: dict,
              corpus_stats: dict = None) -> tuple:
        """
        Returns (total_similarity, score_breakdown, raw_components).
        corpus_stats: pre-computed from build_corpus_mfw_stats(); enables
                      proper Z-score Burrows' Delta. Pass None for fallback.
        """
        W = self.WEIGHTS

        # Raw sub-scores (before weighting)
        raw = {}
        raw['ngram']          = self.cosine(f_unk['ngrams'], f_known['ngrams'])
        raw['function_words'] = self.cosine(f_unk['function_words'], f_known['function_words'])
        delta                 = self.burrows_delta(
                                    f_unk['burrows_mfw'], f_known['burrows_mfw'],
                                    corpus_stats=corpus_stats)
        raw['burrows']        = 1.0 / (1.0 + delta)
        raw['burrows_raw_delta'] = delta
        raw['sentence']       = self.sent_sim(f_unk['sentence_stats'], f_known['sentence_stats'])
        raw['msttr']          = self.scalar_sim(f_unk['msttr'], f_known['msttr'], 0.15)
        raw['punctuation']    = self.cosine(f_unk['punctuation'], f_known['punctuation'])
        raw['morphology']     = self.morph_sim(f_unk['morphology'], f_known['morphology'])
        raw['connectives']    = self.cosine(f_unk['connectives'], f_known['connectives'])
        raw['word_lengths']   = self.wld_sim(f_unk['word_lengths'], f_known['word_lengths'])
        raw['pos_proxies']    = self.pos_sim(f_unk['pos_proxies'], f_known['pos_proxies'])

        # Weighted breakdown
        breakdown = {k: raw[k] * W[k] for k in W}
        total = sum(breakdown.values())

        return total, breakdown, raw

    @staticmethod
    def confidence_label(sim: float) -> str:
        """Score band of the weighted similarity (a ranking aid). Empirical, margin-based
        evidence levels are provided by the calibrated assessment (nasib_validate.py)."""
        if sim >= 0.85: return "Excellent"
        if sim >= 0.75: return "Very High"
        if sim >= 0.60: return "High"
        if sim >= 0.45: return "Moderate"
        if sim >= 0.30: return "Low"
        return "Very Low"


# ==============================================================================
#  SECTION 5  —  FILE READER
# ==============================================================================

class FileReader:
    ENCODINGS = ['utf-8', 'utf-8-sig', 'cp1256', 'iso-8859-6', 'windows-1256']

    def read(self, path: Path) -> str:
        for enc in self.ENCODINGS:
            try:
                return path.read_text(encoding=enc, errors='strict')
            except Exception:
                continue
        if HAS_CHARDET:
            try:
                raw    = path.read_bytes()[:200_000]
                res    = chardet.detect(raw)
                enc    = res.get('encoding')
                conf   = res.get('confidence', 0)
                if enc and conf > 0.70:
                    return path.read_text(encoding=enc, errors='strict')
            except Exception:
                pass
        return path.read_text(encoding='utf-8', errors='replace')


# ==============================================================================
#  SECTION 6  —  VISUALIZATIONS
# ==============================================================================

class Visualizer:
    """Publication-quality plots at 300 DPI."""

    PALETTE = [
        '#1B3A5C', '#2E6FAF', '#4AA8C8', '#6DC8B0', '#A8D8A8',
        '#F4D35E', '#F28C28', '#D94F3D', '#9B2335', '#5C1349',
    ]

    # ── Arabic → Latin transliteration table ----------------------------------
    #
    #  Purpose: matplotlib cannot render right-to-left Arabic script correctly
    #  in most environments (letters appear reversed/disconnected). Transliter-
    #  ation produces readable Latin labels for publication figures without any
    #  external dependency (no arabic_reshaper / bidi required).
    #
    #  Scheme: Simplified scholarly transliteration, legible for non-Arabicists.
    #  Long vowels marked with macron (ā, ū, ī); emphatics with underdot.
    # -------------------------------------------------------------------------
    _TRANSLIT_MAP = str.maketrans({
        'ا': 'a',  'أ': 'a',  'إ': 'i',  'آ': 'a',  'ٱ': 'a',
        'ب': 'b',  'ت': 't',  'ث': 'th', 'ج': 'j',  'ح': 'ḥ',
        'خ': 'kh', 'د': 'd',  'ذ': 'dh', 'ر': 'r',  'ز': 'z',
        'س': 's',  'ش': 'sh', 'ص': 'ṣ',  'ض': 'ḍ',  'ط': 'ṭ',
        'ظ': 'ẓ',  'ع': "'",  'غ': 'gh', 'ف': 'f',  'ق': 'q',
        'ك': 'k',  'ل': 'l',  'م': 'm',  'ن': 'n',  'ه': 'h',
        'و': 'w',  'ي': 'y',  'ى': 'a',  'ة': 'a',  'ء': "'",
        'ئ': 'y',  'ؤ': 'w',
        # Diacritics → strip
        '\u064B': '', '\u064C': '', '\u064D': '', '\u064E': '',
        '\u064F': '', '\u0650': '', '\u0651': '', '\u0652': '',
        '\u0670': '',
        # Common spacing
        ' ': ' ', '\u00A0': ' ',
    })

    # ── Scholarly name overrides for known corpus authors ─────────────────────
    #  These are the conventional Latin spellings used in academic literature.
    #  The transliteration fallback handles any name not listed here.
    _KNOWN_NAMES = {
        'أبو الفرج عبد الله بن الطيب':  'Abu al-Faraj Ibn al-Tayyib',
        'إيليا الثاني':                  'Eliya II',
        'إيليَّا مطران نصيبين':           'Eliya of Nisibis',
        'بشر بن السري':                  'Bishr ibn al-Sarri',
        'حنين بن إسحاق':                 'Hunayn ibn Ishaq',
        'صليبا بن يوحنا الموصلي':         'Saliba ibn Yuhanna al-Mawsili',
        'طيموثاوس الجاثليق':             'Timothy I (Catholicos)',
        'عبد المسيح بن إسحاق الكندي':   "'Abd al-Masih al-Kindi",
        'عبد يشوع الصوباوي':             "'Abdisho' al-Soba'i",
        'عمار البصري':                   "'Ammar al-Basri",
        'عمرو بن متى':                   "'Amr ibn Matta",
        'مكِّيخا الأوَّل':               'Makkikha I',
    }

    @classmethod
    def _translit(cls, arabic: str) -> str:
        """Return scholarly Latin form if known; otherwise transliterate."""
        name = arabic.strip()
        if name in cls._KNOWN_NAMES:
            return cls._KNOWN_NAMES[name]
        result = name.translate(cls._TRANSLIT_MAP)
        result = ' '.join(w.capitalize() for w in result.split() if w)
        return result if result else arabic

    @classmethod
    def _style(cls):
        plt.rcParams.update({
            'font.family':       'DejaVu Sans',
            'axes.spines.top':   False,
            'axes.spines.right': False,
            'axes.grid':         True,
            'grid.alpha':        0.22,
            'figure.facecolor':  '#F9FAFB',
            'axes.facecolor':    '#F9FAFB',
        })

    @classmethod
    def _wm(cls, fig):
        # Watermark: tool name only — no personal author name in figures
        fig.text(0.99, 0.005, f'{TOOL_NAME} v{TOOL_VERSION}',
                 ha='right', va='bottom', fontsize=7, alpha=0.30,
                 fontstyle='italic', color='#888')

    # ── viz 01: similarity histogram ------------------------------------------
    @classmethod
    def similarity_histogram(cls, all_results: list, out: Path):
        sims = [r['results'][0]['similarity'] for r in all_results if r['results']]
        if not sims:
            return
        cls._style()
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(sims, bins=min(20, len(sims)), color=cls.PALETTE[1],
                edgecolor='white', alpha=0.85, zorder=3)
        avg = sum(sims) / len(sims)
        med = sorted(sims)[len(sims) // 2]
        ax.axvline(avg, color=cls.PALETTE[7], lw=2, ls='--', label=f'Mean: {avg:.4f}')
        ax.axvline(med, color=cls.PALETTE[3], lw=2, ls=':',  label=f'Median: {med:.4f}')
        ax.set_xlabel('Weighted Similarity Score', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Distribution of Top Attribution Similarity Scores', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        cls._wm(fig)
        fig.tight_layout()
        fig.savefig(out / 'viz_01_similarity_distribution.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    # ── viz 02: feature importance ---------------------------------------------
    @classmethod
    def feature_importance(cls, all_results: list, out: Path):
        contrib = defaultdict(list)
        for rd in all_results:
            for match in rd['results']:
                for feat, val in match['score_breakdown'].items():
                    contrib[feat].append(val)
        if not contrib:
            return
        means  = {k: sum(v) / len(v) for k, v in contrib.items()}
        stds   = {k: math.sqrt(sum((x - means[k])**2 for x in v) / len(v))
                  for k, v in contrib.items()}
        items  = sorted(means.items(), key=lambda x: x[1], reverse=True)
        labels = [k.replace('_', ' ').title() for k, _ in items]
        vals   = [v for _, v in items]
        errs   = [stds[k] for k, _ in items]
        colors = [cls.PALETTE[i % len(cls.PALETTE)] for i in range(len(labels))]

        cls._style()
        fig, ax = plt.subplots(figsize=(12, 7))
        bars = ax.barh(labels, vals, xerr=errs, color=colors,
                       error_kw={'ecolor': '#666', 'capsize': 4}, alpha=0.88,
                       zorder=3)

        # Value labels: placed OUTSIDE the bar with a clear gap,
        # and the x-axis limit is expanded so they never overlap the error cap.
        x_max = max(v + e for v, e in zip(vals, errs))
        ax.set_xlim(0, x_max * 1.30)   # 30% breathing room on the right

        for bar, val, err in zip(bars, vals, errs):
            label_x = val + err + x_max * 0.025   # gap = 2.5% of axis width
            ax.text(label_x,
                    bar.get_y() + bar.get_height() / 2,
                    f'{val:.4f}',
                    va='center', ha='left', fontsize=9,
                    color='#222', zorder=4)

        ax.set_xlabel('Mean Weighted Contribution to Total Score', fontsize=12)
        ax.set_title('Feature Importance in Authorship Attribution',
                     fontsize=13, fontweight='bold')
        cls._wm(fig)
        fig.tight_layout()
        fig.savefig(out / 'viz_02_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    # ── viz 03: confidence distribution ----------------------------------------
    @classmethod
    def confidence_bar(cls, all_results: list, out: Path):
        order  = ['Very Low', 'Low', 'Moderate', 'High', 'Very High', 'Excellent']
        pal    = [cls.PALETTE[7], cls.PALETTE[6], cls.PALETTE[5],
                  cls.PALETTE[4], cls.PALETTE[2], cls.PALETTE[1]]
        counts = Counter()
        for rd in all_results:
            if rd['results']:
                counts[rd['results'][0]['confidence']] += 1
        labels = [l for l in order if l in counts]
        vals   = [counts[l] for l in labels]
        cols   = [pal[order.index(l)] for l in labels]

        cls._style()
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(labels, vals, color=cols, edgecolor='white', alpha=0.88)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.04,
                    str(v), ha='center', fontweight='bold', fontsize=11)
        ax.set_xlabel('Score band', fontsize=12)
        ax.set_ylabel('Number of Attributions', fontsize=12)
        ax.set_title('Distribution of Score Bands (descriptive)', fontsize=13, fontweight='bold')
        plt.xticks(rotation=25, ha='right')
        cls._wm(fig)
        fig.tight_layout()
        fig.savefig(out / 'viz_03_score_band_distribution.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    # ── viz 04: inter-author heatmap -------------------------------------------
    @classmethod
    def author_heatmap(cls, author_feats: dict, engine: SimilarityEngine,
                       corpus_stats: dict, out: Path):
        if len(author_feats) < 2:
            return
        authors        = list(author_feats.keys())
        authors_latin  = [cls._translit(a) for a in authors]
        n              = len(authors)
        matrix         = [[0.0] * n for _ in range(n)]
        for i, a1 in enumerate(authors):
            for j, a2 in enumerate(authors):
                matrix[i][j] = (1.0 if i == j
                                 else engine.score(author_feats[a1],
                                                   author_feats[a2],
                                                   corpus_stats)[0])

        cls._style()
        sz  = max(10, n)
        fig, ax = plt.subplots(figsize=(sz, sz - 1))
        im  = ax.imshow(matrix, cmap='RdYlGn', vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, label='Similarity (0 = maximally different, 1 = identical)')
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(authors_latin, rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(authors_latin, fontsize=9)
        for i in range(n):
            for j in range(n):
                c = 'white' if matrix[i][j] < 0.45 else 'black'
                ax.text(j, i, f'{matrix[i][j]:.3f}',
                        ha='center', va='center', fontsize=8, color=c)
        ax.set_title('Inter-Author Stylometric Similarity Matrix',
                     fontsize=13, fontweight='bold')
        cls._wm(fig)
        fig.tight_layout()
        fig.savefig(out / 'viz_04_author_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    # ── viz 05: radar chart ----------------------------------------------------
    @classmethod
    def radar_chart(cls, all_results: list, out: Path):
        if not all_results or not all_results[0]['results']:
            return
        match    = all_results[0]['results'][0]
        features = list(match['score_breakdown'].keys())
        values   = [match['score_breakdown'][f] for f in features]
        N        = len(features)
        angles   = [2 * math.pi * i / N for i in range(N)] + [0]
        values  += values[:1]
        labels   = [f.replace('_', '\n').title() for f in features]

        # Author name in title via transliteration
        author_label = cls._translit(match['author'])

        cls._style()
        fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
        ax.plot(angles, values, color=cls.PALETTE[1], lw=2.5)
        ax.fill(angles, values, color=cls.PALETTE[1], alpha=0.20)
        ax.set_thetagrids([math.degrees(a) for a in angles[:-1]], labels, fontsize=9)
        ax.set_title(
            f'Feature Profile — Top Match: {author_label}\n'
            f'Similarity: {match["similarity"]:.4f}  |  Score band: {match["confidence"]}',
            fontsize=11, fontweight='bold', pad=22,
        )
        cls._wm(fig)
        fig.tight_layout()
        fig.savefig(out / 'viz_05_feature_radar.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    @classmethod
    def generate_all(cls, all_results, author_feats, engine,
                     corpus_stats: dict, out: Path) -> list:
        if not HAS_MATPLOTLIB:
            return []
        generated = []
        tasks = [
            ('Similarity histogram',      lambda: cls.similarity_histogram(all_results, out)),
            ('Feature importance chart',  lambda: cls.feature_importance(all_results, out)),
            ('Score band bar chart',      lambda: cls.confidence_bar(all_results, out)),
            ('Author similarity heatmap', lambda: cls.author_heatmap(author_feats, engine, corpus_stats, out)),
            ('Feature radar chart',       lambda: cls.radar_chart(all_results, out)),
        ]
        for name, fn in tasks:
            try:
                fn()
                generated.append(name)
            except Exception:
                pass
        return generated


# ==============================================================================
#  SECTION 7  —  SNAPSHOT REPORTER
# ==============================================================================

class SnapshotReporter:
    """Writes the comprehensive 00_Snapshot.txt file."""

    L1 = "=" * 80
    L2 = "-" * 78
    L3 = "~" * 78

    def write(self, path: Path, all_results: list, author_feats: dict,
              engine: SimilarityEngine, arabic_engine: ArabicEngine,
              session: dict, unknown_raw_texts: dict,
              corpus_stats: dict = None,
              verification: dict = None,
              robustness: dict = None):
        with open(path, 'w', encoding='utf-8') as f:
            self._header(f, session)
            self._section_corpus_overview(f, session, author_feats)
            self._section_unknown_text_analysis(f, unknown_raw_texts, arabic_engine)
            self._section_attribution_results(f, all_results)
            self._section_feature_weights(f, engine)
            self._section_feature_importance(f, all_results)
            self._section_inter_author_matrix(f, author_feats, engine, corpus_stats)
            self._section_statistical_summary(f, all_results)
            self._section_methodology(f)
            self._section_examples(f, all_results)
            # Verification and robustness sections
            if verification is not None:
                self._section_verification(f, verification)
            if robustness is not None:
                self._section_robustness(f, robustness)
            self._footer(f)

    # --------------------------------------------------------------------------
    def _w(self, f, *lines):
        for l in lines:
            f.write(l + '\n')

    def _header(self, f, s):
        self._w(f,
            self.L1,
            f"  {TOOL_NAME}  v{TOOL_VERSION}  —  Session Snapshot",
            f"  {TOOL_DESC}",
            f"  Author: {TOOL_AUTHOR}  |  {TOOL_ORG}  |  {TOOL_YEAR}",
            self.L1,
            f"  Generated      : {s['timestamp']}",
            f"  Corpus path    : {s['corpus_path']}",
            f"  Known authors  : {s['num_authors']}",
            f"  Unknown texts  : {s['num_unknowns']}",
            f"  Elapsed time   : {s['elapsed']:.2f}s  ({s['elapsed']/60:.2f} min)",
            self.L1, "",
        )

    # --------------------------------------------------------------------------
    def _section_corpus_overview(self, f, session, author_feats):
        self._w(f, self.L1, "  SECTION 1  —  CORPUS OVERVIEW", self.L1, "")
        self._w(f, f"  {'Author':<40} {'Tokens':>10}  {'Vocab':>8}  {'TTR':>7}  {'MSTTR':>7}")
        self._w(f, "  " + self.L2)
        for name, feats in author_feats.items():
            wc  = feats.get('word_count', 0)
            cc  = feats.get('char_count', 0)
            ttr = feats.get('ttr', 0.0)
            ms  = feats.get('msttr', 0.0)
            # Approximate vocab from ngrams (unigrams)
            vocab = feats['ngrams'].n_unigrams
            self._w(f, f"  {name:<40} {wc:>10,}  {vocab:>8,}  {ttr:>7.4f}  {ms:>7.4f}")
        self._w(f, "")

    # --------------------------------------------------------------------------
    def _section_unknown_text_analysis(self, f, unknown_raw_texts: dict, eng: ArabicEngine):
        self._w(f, self.L1, "  SECTION 2  —  UNKNOWN TEXT ANALYSIS (STANDALONE)", self.L1, "")
        self._w(f,
            "  This section presents an independent descriptive analysis of each",
            "  anonymous text — its statistical profile BEFORE any comparison.",
            ""
        )
        for fname, (raw_text, cleaned) in unknown_raw_texts.items():
            stats = eng.full_text_statistics(raw_text, cleaned)
            self._w(f, f"  File: {fname}")
            self._w(f, "  " + self.L2)

            # A. Corpus size
            self._w(f, "  A. Corpus Size")
            self._w(f, f"     Raw characters       : {stats['raw_char_count']:>12,}")
            self._w(f, f"     Cleaned characters    : {stats['cleaned_char_count']:>12,}")
            self._w(f, f"     Raw tokens            : {stats['raw_token_count']:>12,}")
            self._w(f, f"     Cleaned tokens        : {stats['token_count']:>12,}")
            self._w(f, f"     Sentence count        : {stats['sentence_count']:>12,}")
            self._w(f, f"     Vocabulary size (V)   : {stats['vocabulary_size']:>12,}")
            self._w(f, "")

            # B. Vocabulary richness
            self._w(f, "  B. Vocabulary Richness")
            self._w(f, f"     TTR  (Type-Token Ratio)    : {stats['ttr']:.6f}")
            self._w(f, f"     MSTTR (window=200)         : {stats['msttr_200']:.6f}  [more reliable for long texts]")
            self._w(f, f"     Hapax legomena count       : {stats['hapax_count']:>8,}")
            self._w(f, f"     Hapax legomena ratio       : {stats['hapax_ratio']:.6f}  ({stats['hapax_ratio']*100:.2f}%)")
            self._w(f, f"     Dis-legomena count         : {stats['dis_legomena_count']:>8,}")
            self._w(f, f"     Dis-legomena ratio         : {stats['dis_legomena_ratio']:.6f}  ({stats['dis_legomena_ratio']*100:.2f}%)")
            self._w(f, f"     Yule's K constant          : {stats['yules_k']:.4f}  [lower = richer vocabulary]")
            self._w(f, f"     Honore's R statistic       : {stats['honores_r']:.4f}  [higher = richer vocabulary]")
            self._w(f, f"     Mean word frequency (N/V)  : {stats['avg_word_frequency']:.4f}")
            self._w(f, "")

            # C. Sentence structure
            self._w(f, "  C. Sentence Structure")
            self._w(f, f"     Average sentence length  : {stats['sent_avg_length']:.4f}  words")
            self._w(f, f"     Median sentence length   : {stats['sent_median_length']:.0f}  words")
            self._w(f, f"     Std dev of lengths       : {stats['sent_std_length']:.4f}")
            self._w(f, f"     Shortest sentence        : {stats['sent_min_length']}  words")
            self._w(f, f"     Longest sentence         : {stats['sent_max_length']}  words")
            self._w(f, "")

            # D. Word Morphology
            self._w(f, "  D. Word Morphology")
            self._w(f, f"     Average word length     : {stats['word_avg_length']:.4f}  characters")
            self._w(f, f"     Median word length      : {stats['word_median_length']}  characters")
            self._w(f, f"     Std dev of word lengths : {stats['word_std_length']:.4f}")
            self._w(f, f"     Shortest word           : {stats['word_min_length']}  characters")
            self._w(f, f"     Longest word            : {stats['word_max_length']}  characters")
            self._w(f, "")

            # E. Style markers
            self._w(f, "  E. Stylistic Markers")
            self._w(f, f"     Function word rate    : {stats['function_word_rate']:.6f}  ({stats['function_word_rate']*100:.2f}% of tokens)")
            self._w(f, f"     Connective rate       : {stats['connective_rate']:.6f}  ({stats['connective_rate']*100:.2f}% of tokens)")
            self._w(f, f"     Definite article rate : {stats['def_article_rate']:.6f}  ({stats['def_article_rate']*100:.2f}% of tokens)")
            self._w(f, "")

            # F. Top 20 words
            self._w(f, "  F. Top 20 Most Frequent Words")
            self._w(f, f"     {'Rank':<6} {'Word':<20} {'Count':>8}  {'Rel. Freq.':>12}")
            self._w(f, "     " + "-" * 52)
            total_toks = stats['token_count']
            for rank, (word, cnt) in enumerate(stats['top20_words'], 1):
                rf = cnt / total_toks if total_toks else 0
                self._w(f, f"     {rank:<6} {word:<20} {cnt:>8,}  {rf:>12.6f}")
            self._w(f, "")

    # --------------------------------------------------------------------------
    def _section_attribution_results(self, f, all_results):
        self._w(f, self.L1, "  SECTION 3  —  ATTRIBUTION RESULTS (DETAILED)", self.L1, "")
        for rd in all_results:
            fname = rd['filename']
            self._w(f, f"  File: {fname}")
            self._w(f, "  " + self.L2)
            if not rd['results']:
                self._w(f, "  No results available.\n")
                continue
            top = rd['results'][0]
            self._w(f,
                f"  Top-ranked candidate : {top['author']}",
                f"         Text length         : {top.get('unknown_tokens', 0):,} tokens  (tier: {top.get('length_tier') if top.get('length_tier') != 'uncalibrated' else 'pending calibration'})",
                f"         Overall similarity  : {top['similarity']:.6f}  ({top['similarity']:.2%})",
                f"         Score band (descriptive): {top['confidence']}",
                "",
                "  Weighted score breakdown:",
                f"  {'Feature':<30} {'Raw Score':>11}  {'Weight':>7}  {'Contribution':>13}  {'% of Total':>10}",
                "  " + self.L2,
            )
            raw_scores = rd['results'][0].get('raw_scores', {})
            for feat, contrib in top['score_breakdown'].items():
                w   = SimilarityEngine.WEIGHTS.get(feat, 0)
                raw = raw_scores.get(feat, contrib / w if w else 0)
                pct = contrib / top['similarity'] * 100 if top['similarity'] else 0
                bar = '#' * int(pct / 5)
                self._w(f,
                    f"  {feat.replace('_',' ').title():<30} "
                    f"{raw:>11.6f}  {w*100:>6.1f}%  {contrib:>13.6f}  {pct:>9.1f}%  {bar}"
                )

            if 'burrows_raw_delta' in rd['results'][0].get('raw_scores', {}):
                d = rd['results'][0]['raw_scores']['burrows_raw_delta']
                self._w(f, f"\n  Burrows' Delta (raw, Z-norm.): {d:.6f}  [lower = more similar]")

            self._w(f, "", "  All candidates ranked:", f"  {'Rank':<6} {'Author':<40} {'Similarity':>12}  {'Score band':>12}")
            self._w(f, "  " + "-" * 74)
            for i, r in enumerate(rd['results'], 1):
                flag = " <-- TOP MATCH" if i == 1 else ""
                self._w(f, f"  {i:<6} {r['author']:<40} {r['similarity']:>12.6f}  {r['confidence']:>12}{flag}")

            self._w(f, "")
            # Diagnostics
            if top['similarity'] < 0.30:
                self._w(f, "  [WARNING] All similarities are very low. The true author may be absent from the corpus.")
            elif len(rd['results']) > 1:
                gap = rd['results'][0]['similarity'] - rd['results'][1]['similarity']
                if gap < 0.05:
                    self._w(f, f"  [NOTE] Narrow gap between rank-1 and rank-2 ({gap:.4f}): the leading candidates are close.")
                elif gap < 0.10:
                    self._w(f, f"  [NOTE] Rank-1 has a slight advantage (gap = {gap:.4f}). Review rank-2 candidate.")
            self._w(f, "  [INFO] Similarity and score band rank the candidates; evidence levels are given by the calibrated assessment (nasib_validate.py).")
            self._w(f, "")

    # --------------------------------------------------------------------------
    def _section_feature_weights(self, f, engine):
        self._w(f, self.L1, "  SECTION 4  —  FEATURE WEIGHTS & SCORING SCHEME", self.L1, "")
        rationale = {
            'ngram':          'Strongest lexical discriminator across Arabic authors',
            'function_words': 'Subconscious syntactic habit (Mosteller & Wallace 1964)',
            'burrows':        'Gold-standard Delta with Z-score normalization (Burrows 2002)',
            'sentence':       'Rhythmic / structural writing pattern',
            'msttr':          'Stable vocabulary diversity for unequal-length corpora',
            'punctuation':    'Typographic cadence and style marker',
            'morphology':     'Arabic-specific affixation preferences',
            'connectives':    'Discourse organization and logical flow',
            'word_lengths':   'Morphological complexity indicator',
            'pos_proxies':    'Definiteness / negation / question rates (heuristic POS)',
        }
        self._w(f,
            f"  {'Feature':<28} {'Weight':>8}   Rationale",
            "  " + self.L2,
        )
        for feat, w in engine.WEIGHTS.items():
            self._w(f, f"  {feat:<28} {w*100:>7.1f}%   {rationale.get(feat, '')}")
        total_w = sum(engine.WEIGHTS.values())
        self._w(f, "  " + self.L2, f"  {'TOTAL':<28} {total_w*100:>7.1f}%", "")

    # --------------------------------------------------------------------------
    def _section_feature_importance(self, f, all_results):
        self._w(f, self.L1, "  SECTION 5  —  FEATURE IMPORTANCE ANALYSIS", self.L1, "")
        self._w(f,
            "  Aggregated across all attributions. Ranks features by mean contribution.",
            "  High std dev indicates the feature is context-sensitive.",
            ""
        )
        contrib = defaultdict(list)
        for rd in all_results:
            for match in rd['results']:
                for feat, val in match['score_breakdown'].items():
                    contrib[feat].append(val)
        if not contrib:
            self._w(f, "  No data available.\n")
            return
        means  = {k: sum(v) / len(v) for k, v in contrib.items()}
        stds   = {k: math.sqrt(sum((x - means[k])**2 for x in v) / len(v)) for k, v in contrib.items()}
        ranked = sorted(means.items(), key=lambda x: x[1], reverse=True)
        self._w(f,
            f"  {'Rank':<5} {'Feature':<28} {'Mean':>9}  {'Std':>9}  {'Min':>9}  {'Max':>9}  {'N':>5}",
            "  " + self.L2,
        )
        for rank, (feat, mean) in enumerate(ranked, 1):
            vals = contrib[feat]
            self._w(f,
                f"  {rank:<5} {feat.replace('_',' ').title():<28} "
                f"{mean:>9.6f}  {stds[feat]:>9.6f}  {min(vals):>9.6f}  {max(vals):>9.6f}  {len(vals):>5}"
            )
        self._w(f, "")

    # --------------------------------------------------------------------------
    def _section_inter_author_matrix(self, f, author_feats, engine, corpus_stats):
        self._w(f, self.L1, "  SECTION 6  —  INTER-AUTHOR SIMILARITY MATRIX", self.L1, "")
        self._w(f,
            "  Pairwise similarity between all known author profiles.",
            "  High similarity = authors write in a similar style.",
            ""
        )
        authors = list(author_feats.keys())
        if len(authors) < 2:
            self._w(f, "  Requires at least 2 known authors.\n")
            return
        col_w = 18
        header = " " * (col_w + 4)
        for a in authors:
            header += f"{a[:col_w-1]:>{col_w}}"
        self._w(f, "  " + header)
        self._w(f, "  " + self.L2)
        for a1 in authors:
            row = f"  {a1[:col_w-1]:<{col_w}}  "
            for a2 in authors:
                if a1 == a2:
                    row += f"{'1.000000':>{col_w}}"
                else:
                    sim, _, _ = engine.score(author_feats[a1], author_feats[a2],
                                             corpus_stats=corpus_stats)
                    row += f"{sim:>{col_w}.6f}"
            self._w(f, row)
        self._w(f, "",
                "  Diagonal = 1.000000 (self-comparison, expected).",
                "  Off-diagonal values close to 1 suggest very similar writing styles.",
                "")

    # --------------------------------------------------------------------------
    def _section_statistical_summary(self, f, all_results):
        self._w(f, self.L1, "  SECTION 7  —  GLOBAL STATISTICAL SUMMARY", self.L1, "")
        sims  = [r['results'][0]['similarity'] for r in all_results if r['results']]
        if not sims:
            self._w(f, "  No results.\n")
            return
        N     = len(sims)
        avg   = sum(sims) / N
        med   = sorted(sims)[N // 2]
        var   = sum((s - avg) ** 2 for s in sims) / N
        std   = math.sqrt(var)
        # 95% CI assuming normal approximation
        z95   = 1.96
        ci_lo = avg - z95 * std / math.sqrt(N)
        ci_hi = avg + z95 * std / math.sqrt(N)

        self._w(f,
            f"  Number of analyses        : {N}",
            f"  Mean similarity           : {avg:.6f}",
            f"  Median similarity         : {med:.6f}",
            f"  Variance                  : {var:.6f}",
            f"  Standard deviation        : {std:.6f}",
            f"  Min similarity            : {min(sims):.6f}",
            f"  Max similarity            : {max(sims):.6f}",
            f"  Range                     : {max(sims)-min(sims):.6f}",
            f"  95% CI (mean)             : [{ci_lo:.6f}, {ci_hi:.6f}]",
            "",
        )
        # Score band distribution table
        order = ['Excellent', 'Very High', 'High', 'Moderate', 'Low', 'Very Low']
        cnts  = Counter(r['results'][0]['confidence'] for r in all_results if r['results'])
        self._w(f,
            f"  {'Score band':<16}  {'Count':>6}  {'Pct':>7}  {'Bar'}",
            "  " + self.L2,
        )
        for lvl in order:
            cnt = cnts.get(lvl, 0)
            pct = cnt / N * 100
            bar = '#' * int(pct / 2)
            self._w(f, f"  {lvl:<16}  {cnt:>6}  {pct:>6.1f}%  {bar}")
        self._w(f, "")

        # Score distribution buckets
        buckets = [(0.0, 0.30, 'Very Low  [0.00-0.30)'),
                   (0.30, 0.45, 'Low       [0.30-0.45)'),
                   (0.45, 0.60, 'Moderate  [0.45-0.60)'),
                   (0.60, 0.75, 'High      [0.60-0.75)'),
                   (0.75, 0.85, 'Very High [0.75-0.85)'),
                   (0.85, 1.01, 'Excellent [0.85-1.00]')]
        self._w(f, "  Similarity score distribution by bucket:")
        for lo, hi, label in buckets:
            cnt = sum(1 for s in sims if lo <= s < hi)
            pct = cnt / N * 100
            bar = '#' * int(pct / 2)
            self._w(f, f"  {label:<28}  {cnt:>4}  ({pct:>5.1f}%)  {bar}")
        self._w(f, "")

    # --------------------------------------------------------------------------
    def _section_methodology(self, f):
        self._w(f, self.L1, "  SECTION 8  —  METHODOLOGY", self.L1, "")
        self._w(f,
            "  8.1  Text Preprocessing",
            "  " + self.L2,
            "  (a) Diacritics (harakat) removal — Unicode range U+064B to U+06ED.",
            "  (b) Alef normalization: variants -> base alef (U+0627).",
            "  (c) Teh marbuta normalization: U+0629 -> U+0647.",
            "  (d) Yeh normalization: alef maqsura / hamza above yeh -> yeh (U+064A).",
            "  (e) English characters and digits removed.",
            "  (f) Non-Arabic punctuation stripped; sentence delimiters preserved.",
            "  (g) Whitespace normalized to single spaces.",
            "",
            "  8.2  Feature Extraction",
            "  " + self.L2,
            "  N-GRAMS          : Word n-grams (n=1..10) stored as frequency Counters.",
            "  BURROWS MFW      : Top-200 most frequent word normalized frequencies.",
            "  FUNCTION WORDS   : Relative frequency per token for a 55+ word set.",
            "  MORPHOLOGY       : Prefix and suffix hit rates (Arabic-specific affixes).",
            "  CONNECTIVES      : Relative frequency of Arabic discourse markers.",
            "  SENTENCE STATS   : Mean, median, std, min, max sentence lengths (words).",
            "  TTR              : Type-Token Ratio (V/N).",
            "  MSTTR            : Mean Segmental TTR over consecutive 200-token segments.",
            "                     More stable than raw TTR for unequal-length texts.",
            "  HAPAX LEGOMENA   : Proportion of words appearing exactly once.",
            "  DIS-LEGOMENA     : Proportion of words appearing exactly twice.",
            "  YULE'S K         : Vocabulary constant. Lower = more diverse.",
            "                     K = 10^4 * (sum(r^2 * V(r,N)) - N) / N^2",
            "  HONORE'S R       : Richness statistic. Higher = richer vocabulary.",
            "                     R = 100 * log(N) / (1 - V1/V)",
            "  WORD LENGTHS     : Mean, median, std, short/medium/long percentages.",
            "  PUNCTUATION      : Per-character frequency of 10 punctuation marks.",
            "  POS PROXIES      : Heuristic definiteness, question, negation rates.",
            "",
            "  8.3  Similarity Metrics",
            "  " + self.L2,
            "  COSINE SIMILARITY:",
            "    sim(v1,v2) = dot(v1,v2) / (||v1|| * ||v2||)",
            "    Applied to n-gram, function-word, connective, and punctuation vectors.",
            "",
            "  BURROWS' DELTA (corpus-wide Z-score normalization):",
            "    Step 1: Select the global top-N MFW (mean relative frequency over author profiles).",
            "    Step 2: For each word w, compute corpus-wide mean (mu_w) and",
            "            std dev (sig_w) across all author profiles.",
            "    Step 3: z_i(w) = (freq_i(w) - mu_w) / sig_w",
            "    Step 4: Delta(T1,T2) = mean( |z_T1(w) - z_T2(w)| ) over all words",
            "            where sig_w > 0 (i.e., word shows variation across authors).",
            "    Words with sig_w = 0 are excluded (they add no discriminative signal).",
            "    Converted to similarity: sim = 1 / (1 + Delta). Lower Delta = closer.",
            "",
            "    NOTE: Z-scores computed from only the 2 texts being compared",
            "    mathematically always yield",
            "    |z1 - z2| = 2.0 for any differing word, collapsing Delta to a",
            "    constant regardless of actual stylistic distance.",
            "",
            "  SCALAR PROXIMITY:",
            "    sim(a,b) = 1 / (1 + |a - b| / scale)",
            "    Applied to MSTTR, morphological rates, and other scalar features.",
            "",
            "  8.4  Ensemble Scoring",
            "  " + self.L2,
            "  Final score = sum( weight_i * raw_sim_i ) for all 10 features.",
            "  Weights sum to 1.0. See Section 4 for individual weights and rationale.",
            "",
            "  8.5  Minimum Text Length",
            "  " + self.L2,
            "  Minimum: 500 characters (post-cleaning) to proceed with analysis.",
            "  Recommended for reliable stylometry: >= 1,500 tokens.",
            "  Texts of 1,500 tokens or more give the most stable profiles.",
            "",
            "  8.6  Key References",
            "  " + self.L2,
            "  Burrows, J. (2002). 'Delta': A measure of stylistic difference and a",
            "    guide to likely authorship. Literary & Linguistic Computing, 17(3).",
            "  Hoover, D.L. (2004). Testing Burrows's Delta. Literary & Linguistic",
            "    Computing, 19(4), 453-475.",
            "  Mosteller, F. & Wallace, D. (1964). Inference and Disputed Authorship:",
            "    The Federalist. Addison-Wesley.",
            "  Juola, P. (2008). Authorship Attribution. Foundations & Trends in",
            "    Information Retrieval, 1(3), 233-334.",
            "  Yule, G.U. (1944). The Statistical Study of Literary Vocabulary.",
            "    Cambridge University Press.",
            "  Honore, A. (1979). Some simple measures of richness of vocabulary.",
            "    ALLC Bulletin, 7(2), 172-177.",
            "  Eder, M., Rybicki, J. & Kestemont, M. (2016). Stylometry with R.",
            "    Digital Scholarship in the Humanities, 31(1), 107-121.",
            "",
        )

    # --------------------------------------------------------------------------
    def _section_examples(self, f, all_results):
        self._w(f, self.L1, "  SECTION 9  —  ANNOTATED EXAMPLES BY CONFIDENCE TIER", self.L1, "")
        self._w(f,
            "  This section describes how each score band is to be read,",
            "  with examples from this session. Bands describe the size of the weighted"
            "  similarity and serve to rank the candidates.",
            ""
        )
        tiers = [
            ("Excellent [>=0.85]",  lambda s: s >= 0.85,
             "Very high similarity to this candidate on most features.\n"
             "  Read it together with the rank-1/rank-2 gap and the stability across chunks."),
            ("Very High [0.75-0.85)", lambda s: 0.75 <= s < 0.85,
             "High similarity; one or two features diverge.\n"
             "  Interpret together with the gap, stability across lengths and the\n"
             "  length tier of the text."),
            ("High [0.60-0.75)",     lambda s: 0.60 <= s < 0.75,
             "Moderate-to-high similarity; some features align well, others diverge.\n"
             "  Treat as a hypothesis; corroborate with historical or philological evidence."),
            ("Moderate [0.45-0.60)", lambda s: 0.45 <= s < 0.60,
             "Limited similarity. The text shares some patterns with the candidate.\n"
             "  Expanding the reference corpus or adding methods is advisable."),
            ("Low [0.30-0.45)",      lambda s: 0.30 <= s < 0.45,
             "Weak similarity; stylistic evidence for this candidate is limited.\n"
             "  Consider whether the text is a translation or an edited work."),
            ("Very Low [<0.30]",     lambda s: s < 0.30,
             "Very weak similarity to every candidate; the true author may be\n"
             "  absent from the reference corpus. Extend the corpus or review text quality."),
        ]
        any_shown = False
        for label, cond, explanation in tiers:
            matches = [
                (rd['filename'], rd['results'][0])
                for rd in all_results
                if rd['results'] and cond(rd['results'][0]['similarity'])
            ]
            self._w(f, f"  Tier: {label}")
            self._w(f, f"  Interpretation:")
            for line in explanation.split('\n'):
                self._w(f, f"  {line}")
            if matches:
                fname, top = matches[0]
                self._w(f,
                    f"  Example from this session:",
                    f"    File            : {fname}",
                    f"    Attributed to   : {top['author']}",
                    f"    Similarity score: {top['similarity']:.6f}",
                    f"    Score band      : {top['confidence']}",
                )
                any_shown = True
            else:
                self._w(f, f"  [No example in this session falls in this tier]")
            self._w(f, "")
        if not any_shown:
            self._w(f, "  No session results available for examples.\n")

    # --------------------------------------------------------------------------
    def _section_verification(self, f, verification: dict):
        """
        Snapshot section: Leave-One-Out internal verification results.
        """
        self._w(f, self.L1,
                "  SECTION V  —  INTERNAL VERIFICATION (Leave-One-Out)",
                self.L1, "")

        if not verification or verification.get('n_total', 0) == 0:
            self._w(f,
                "  Verification was not performed or all authors were skipped.",
                "  To enable, ensure at least one author has either:",
                "    (a) More than one .txt file in their subdirectory, or",
                "    (b) A merged text of at least 600 tokens (for 50/50 split).",
                "")
            return

        acc        = verification['accuracy']
        n_correct  = verification['n_correct']
        n_total    = verification['n_total']
        skipped    = verification.get('skipped_authors', [])
        mean_sim_c = verification.get('mean_sim_correct')
        mean_sim_w = verification.get('mean_sim_wrong')
        mean_gap   = verification.get('mean_gap')

        self._w(f,
            "  Method : Leave-One-Out cross-validation on the known-author corpus.",
            "  Each author's text (or one half of it) is held out as a probe,",
            "  and the system must identify the correct author from the remainder.",
            "")

        self._w(f,
            f"  Overall accuracy          : {acc:.2%}  ({n_correct} / {n_total} probes correct)",
            f"  Mean similarity (correct) : "
            + (f"{mean_sim_c:.6f}" if mean_sim_c is not None else "N/A"),
            f"  Mean similarity (wrong)   : "
            + (f"{mean_sim_w:.6f}" if mean_sim_w is not None else "N/A"),
            f"  Mean rank-1/2 gap         : "
            + (f"{mean_gap:.6f}" if mean_gap is not None else "N/A"),
            "",
        )

        # Per-author table
        self._w(f,
            f"  {'Author':<40} {'Result':<12} {'Probes':>7}  {'Correct':>8}  "
            f"{'Acc.':>7}  {'Split mode'}",
            "  " + self.L2,
        )
        for author, pa in sorted(verification['per_author'].items()):
            c   = pa['correct']
            t   = pa['total']
            pct = c / t * 100 if t else 0
            ok  = "PASS" if c == t else ("FAIL" if c == 0 else "PARTIAL")
            self._w(f,
                f"  {author[:39]:<40} {ok:<12} {t:>7}  {c:>8}  {pct:>6.0f}%  "
                f"{pa.get('split_mode','?')}"
            )
        self._w(f, "")

        # Confusion matrix — errors only
        errors = {
            ta: pred_dict
            for ta, pred_dict in verification.get('confusion', {}).items()
            if any(pred != ta for pred in pred_dict)
        }
        if errors:
            self._w(f, "  Attribution errors (true -> predicted):", "  " + self.L2)
            for ta, pred_dict in sorted(errors.items()):
                for pred, cnt in sorted(pred_dict.items()):
                    if pred != ta:
                        self._w(f, f"    {ta[:35]:<36}  ->  {pred[:35]}")
            self._w(f, "")
        else:
            self._w(f, "  No attribution errors -- all probes correctly identified.", "")

        if skipped:
            self._w(f, "  Skipped authors (insufficient data for LOO split):")
            for s in skipped:
                self._w(f, f"    - {s}")
            self._w(f, "")

        # Interpretation
        if acc >= 1.00:
            interp = ("Perfect internal accuracy. The feature set separates all "
                      "authors in this corpus without error.")
        elif acc >= 0.80:
            interp = ("High internal accuracy. Minor errors may reflect genuinely "
                      "similar writing styles between authors.")
        elif acc >= 0.60:
            interp = ("Moderate accuracy. The system is useful but corpus overlap "
                      "or short texts may affect reliability.")
        else:
            interp = ("Low accuracy. Consider expanding the reference corpus, "
                      "increasing text lengths, or reviewing normalisation.")

        self._w(f,
            "  Interpretation:",
            f"    {interp}",
            "",
            "  Note: LOO accuracy is an optimistic upper bound when authors share",
            "  genre, period, or subject matter. Report it alongside corpus size.",
            "",
        )

    # --------------------------------------------------------------------------
    def _section_robustness(self, f, robustness: dict):
        """
        Snapshot section: text-length sensitivity (robustness) analysis.
        """
        self._w(f, self.L1,
                "  SECTION R  —  TEXT-LENGTH ROBUSTNESS ANALYSIS",
                self.L1, "")

        if not robustness:
            self._w(f, "  No robustness data available.\n")
            return

        self._w(f,
            "  Method : The unknown text is truncated to 25%, 50%, 75%, and 100%",
            "  of its cleaned token count. Attribution is re-run at each threshold.",
            "  This reveals at what length the system's answer stabilises.",
            "",
        )

        for fname, data in sorted(robustness.items()):
            self._w(f, f"  File: {fname}")
            self._w(f, "  " + self.L2)

            if data.get('skipped'):
                self._w(f, f"  Skipped: {data.get('reason', 'N/A')}", "")
                continue

            stable    = data.get('stable', False)
            conv_pct  = data.get('convergence_pct')
            final_aut = data.get('final_author', 'N/A')

            self._w(f,
                f"  Full text tokens   : {data.get('n_tokens_full', 0):,}",
                f"  Final attribution  : {final_aut}",
                f"  Fully stable       : "
                + ("Yes -- rank-1 never changed" if stable
                   else "No -- rank-1 changed between thresholds"),
                f"  Convergence at     : "
                + (f"{conv_pct*100:.0f}% of text" if conv_pct is not None else "N/A"),
                "",
            )

            # Threshold table
            self._w(f,
                f"  {'Threshold':>10}  {'Tokens':>8}  {'Top Author':<35}  "
                f"{'Similarity':>11}  {'Gap (1-2)':>10}",
                "  " + "-" * 76,
            )
            prev_author = None
            for tr in data.get('thresholds', []):
                if tr.get('error'):
                    self._w(f,
                        f"  {tr['pct']*100:>9.0f}%  {tr.get('n_tokens',0):>8,}  "
                        f"  ERROR: {tr['error'][:50]}"
                    )
                    continue
                ta      = tr.get('top_author', 'N/A')
                sim     = tr.get('similarity')
                gap     = tr.get('gap')
                changed = " <CHANGE" if prev_author and ta != prev_author else ""
                self._w(f,
                    f"  {tr['pct']*100:>9.0f}%  {tr.get('n_tokens',0):>8,}  "
                    f"  {(ta[:34] + changed):<43}"
                    + (f"  {sim:>11.6f}" if sim is not None else "  {'N/A':>11}")
                    + (f"  {gap:>10.6f}" if gap is not None else "  {'N/A':>10}")
                )
                prev_author = ta

            self._w(f, "")

            # Per-text interpretation
            if stable and conv_pct is not None:
                if conv_pct <= 0.25:
                    self._w(f,
                        "  [STRONG] Attribution stabilised at 25% of the text.",
                        "  The stylistic signal is concentrated and distinctive."
                    )
                elif conv_pct <= 0.50:
                    self._w(f,
                        "  [GOOD] Attribution stabilised by the halfway point.",
                        "  The system is reasonably robust for this text."
                    )
                else:
                    self._w(f,
                        "  [MODERATE] Full text needed to stabilise the result.",
                        "  The signal is spread across several features."
                    )
            elif not stable:
                self._w(f,
                    "  [NOTE] The rank-1 author changes across length thresholds.",
                    "  The attribution may be sensitive to text length.",
                    "  Consider collecting more text before drawing conclusions."
                )
            self._w(f, "")

        # Corpus-level stability summary
        n_files  = len([d for d in robustness.values() if not d.get('skipped')])
        n_stable = sum(1 for d in robustness.values()
                       if not d.get('skipped') and d.get('stable'))
        if n_files > 0:
            self._w(f,
                "  Corpus-level stability summary:",
                f"    Files analysed : {n_files}",
                f"    Fully stable   : {n_stable}  ({n_stable/n_files:.0%})",
                f"    Unstable       : {n_files - n_stable}",
                "",
            )

    # --------------------------------------------------------------------------
    def _footer(self, f):
        self._w(f,
            self.L1,
            f"  {TOOL_NAME} v{TOOL_VERSION}  |  {TOOL_AUTHOR}  |  {TOOL_ORG}  |  {TOOL_YEAR}",
            f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            self.L1, "",
        )


# ==============================================================================
#  SECTION 8  —  VERIFICATION ENGINE
# ==============================================================================

class VerificationEngine:
    """
    Internal consistency evaluation for Nasib.

    Purpose
    -------
    A common objection to authorship attribution systems is "how do we know it
    works on this corpus?"  VerificationEngine answers this question without
    requiring external labelled data by running a Leave-One-Out (LOO)
    cross-validation entirely on the *known-author* corpus.

    Algorithm (Leave-One-Out per author)
    -------------------------------------
    For every author A that has contributed ≥ 2 files (subdirectory mode) or
    whose merged corpus can be split into at least 2 halves (flat-file mode):
      1. Hold out one segment of A's text (the "probe").
      2. Build a reference profile for A using only the remaining segments.
      3. Build reference profiles for all other authors normally.
      4. Run attribution on the probe against all author references.
      5. Record whether rank-1 is A (correct) or someone else (error).

    Metrics produced
    ----------------
      - Overall accuracy  (correct / total probes)
      - Per-author result (correct / probes for that author)
      - Confusion matrix  (dict of {true_author: {predicted_author: count}})
      - Mean similarity   of correct attributions
      - Mean similarity   of incorrect attributions (if any)
      - Mean rank-1/rank-2 gap across all probes

    Flat-file mode (one big corpus per author)
    ------------------------------------------
    When each author has only one file, the text is split into two halves by
    token count.  The first half is the reference; the second half is the probe.
    This is less rigorous than multi-file LOO but still informative and honest
    about the limitation (reported in the output).

    Output
    ------
    Returns a structured dict suitable for JSON export and for
    SnapshotReporter._section_verification() (added below).
    """

    MIN_PROBE_TOKENS = 300   # Skip author if probe segment is too short

    def __init__(self, arabic_engine: "ArabicEngine",
                 scorer: "SimilarityEngine"):
        self.arabic_eng = arabic_engine
        self.scorer     = scorer

    # ------------------------------------------------------------------
    def run(self, author_feats: dict,
            author_raw_texts: dict,
            author_file_lists: dict,
            logger: "Logger") -> dict:
        """
        Run LOO verification.

        Parameters
        ----------
        author_feats      : {author_name: features}  — full merged profiles
        author_raw_texts  : {author_name: str}        — full merged raw text
                            (used for single-file split fallback)
        author_file_lists : {author_name: [str, ...]} — list of raw texts per
                            file, in order (empty list = single-file mode)
        logger            : Logger instance

        Returns
        -------
        dict with keys: 'mode', 'probes', 'accuracy', 'per_author',
                        'confusion', 'mean_sim_correct', 'mean_sim_wrong',
                        'mean_gap', 'skipped_authors'
        """
        logger.step_start("Phase V  —  Leave-One-Out internal verification")

        results_per_probe = []
        skipped           = []
        confusion         = defaultdict(lambda: defaultdict(int))

        for hold_author in sorted(author_feats.keys()):
            file_texts = author_file_lists.get(hold_author, [])

            # ── Determine probe and reference segments ────────────────────────
            if len(file_texts) >= 2:
                # Multi-file mode: hold out the last file
                probe_text     = file_texts[-1]
                reference_texts = file_texts[:-1]
                split_mode     = "file"
            else:
                # Single-file / flat mode: split by tokens
                raw = author_raw_texts.get(hold_author, "")
                words = raw.split()
                if len(words) < self.MIN_PROBE_TOKENS * 2:
                    skipped.append(
                        f"{hold_author} (< {self.MIN_PROBE_TOKENS * 2} tokens "
                        f"for 50/50 split)"
                    )
                    continue
                mid            = len(words) // 2
                probe_text     = " ".join(words[mid:])
                reference_texts = [" ".join(words[:mid])]
                split_mode     = "half-split"

            # ── Check probe length ────────────────────────────────────────────
            probe_cleaned = self.arabic_eng.clean(probe_text)
            if len(probe_cleaned.split()) < self.MIN_PROBE_TOKENS:
                skipped.append(
                    f"{hold_author} (probe < {self.MIN_PROBE_TOKENS} tokens)"
                )
                continue

            # ── Build probe features ──────────────────────────────────────────
            probe_feats = self.arabic_eng.extract_all(probe_text)

            # ── Build reference profiles for this LOO fold ────────────────────
            fold_refs = {}

            #   Author under test: use remaining segments only
            ref_corpus = " ".join(reference_texts)
            if len(self.arabic_eng.clean(ref_corpus).split()) >= 50:
                fold_refs[hold_author] = self.arabic_eng.extract_all(ref_corpus)

            #   All other authors: use their full merged profile
            for other_author, feats in author_feats.items():
                if other_author != hold_author:
                    fold_refs[other_author] = feats

            if hold_author not in fold_refs:
                skipped.append(
                    f"{hold_author} (reference segment too short after split)"
                )
                continue

            if len(fold_refs) < 2:
                skipped.append(f"{hold_author} (only one author in fold)")
                continue

            # ── Corpus-wide MFW stats for this fold ───────────────────────────
            fold_corpus_stats = SimilarityEngine.build_corpus_mfw_stats(fold_refs)

            # ── Score probe against all fold references ───────────────────────
            candidates = []
            for cand_author, cand_feats in fold_refs.items():
                sim, breakdown, raw_sc = self.scorer.score(
                    probe_feats, cand_feats,
                    corpus_stats=fold_corpus_stats
                )
                candidates.append({
                    'author':     cand_author,
                    'similarity': sim,
                    'breakdown':  breakdown,
                    'raw_scores': raw_sc,
                })
            candidates.sort(key=lambda x: x['similarity'], reverse=True)

            top1        = candidates[0]['author']
            top1_sim    = candidates[0]['similarity']
            correct     = (top1 == hold_author)
            gap         = (top1_sim - candidates[1]['similarity']
                           if len(candidates) > 1 else 0.0)

            confusion[hold_author][top1] += 1

            results_per_probe.append({
                'true_author':  hold_author,
                'predicted':    top1,
                'correct':      correct,
                'similarity':   top1_sim,
                'gap':          gap,
                'split_mode':   split_mode,
                'rank_list':    [(c['author'], round(c['similarity'], 6))
                                 for c in candidates],
            })

            status = "✓ CORRECT" if correct else f"✗ WRONG → {top1}"
            logger.info(
                f"LOO [{hold_author}] — {status}  "
                f"(sim={top1_sim:.4f}, gap={gap:.4f}, mode={split_mode})"
            )

        # ── Aggregate statistics ──────────────────────────────────────────────
        n_total   = len(results_per_probe)
        n_correct = sum(1 for r in results_per_probe if r['correct'])
        accuracy  = n_correct / n_total if n_total else 0.0

        correct_sims = [r['similarity'] for r in results_per_probe if r['correct']]
        wrong_sims   = [r['similarity'] for r in results_per_probe if not r['correct']]
        gaps         = [r['gap'] for r in results_per_probe]

        per_author = {}
        for r in results_per_probe:
            ta = r['true_author']
            if ta not in per_author:
                per_author[ta] = {'correct': 0, 'total': 0, 'split_mode': r['split_mode']}
            per_author[ta]['total']   += 1
            per_author[ta]['correct'] += int(r['correct'])

        logger.step_end(
            "LOO Verification",
            f"Accuracy={accuracy:.2%}  ({n_correct}/{n_total} correct, "
            f"{len(skipped)} skipped)"
        )

        return {
            'mode':              'leave-one-out',
            'probes':            results_per_probe,
            'n_total':           n_total,
            'n_correct':         n_correct,
            'accuracy':          accuracy,
            'per_author':        per_author,
            'confusion':         {k: dict(v) for k, v in confusion.items()},
            'mean_sim_correct':  (sum(correct_sims) / len(correct_sims)
                                  if correct_sims else None),
            'mean_sim_wrong':    (sum(wrong_sims) / len(wrong_sims)
                                  if wrong_sims else None),
            'mean_gap':          sum(gaps) / len(gaps) if gaps else None,
            'skipped_authors':   skipped,
        }


# ==============================================================================
#  SECTION 9  —  ROBUSTNESS CHECKER
# ==============================================================================

class RobustnessChecker:
    """
    Text-Length Sensitivity Analysis for Nasib.

    Purpose
    -------
    A critical question in any stylometric study is: *at what text length does
    the attribution become reliable?*  This section provides an empirical answer
    by progressively revealing increasing fractions of the unknown text and
    recording how the top-ranked author and similarity score evolve.

    Method
    ------
    For each unknown text (post-cleaning), the analysis is run at thresholds:
        25%, 50%, 75%, and 100% of the token count.

    At each threshold:
      - The truncated text is re-profiled (features re-extracted).
      - The truncated text is compared against all known-author profiles.
      - The top-ranked author, similarity score, and rank-1/2 gap are recorded.

    Stability metrics reported
    --------------------------
      - Convergence point  : the smallest threshold at which rank-1 is already
                             the same as at 100%.
      - Score trajectory   : the similarity score at each threshold.
      - Author stability   : whether rank-1 changes between thresholds.
      - Approximate token count at each threshold.

    Output
    ------
    Returns a dict keyed by filename, with sub-dicts per threshold.
    Also reports a corpus-level stability summary.
    """

    THRESHOLDS = [0.25, 0.50, 0.75, 1.00]

    def __init__(self, arabic_engine: "ArabicEngine",
                 scorer: "SimilarityEngine"):
        self.arabic_eng = arabic_engine
        self.scorer     = scorer

    # ------------------------------------------------------------------
    def run(self, unknown_raw_texts: dict,
            author_feats: dict,
            corpus_stats: dict,
            logger: "Logger") -> dict:
        """
        Parameters
        ----------
        unknown_raw_texts : {filename: (raw_text, cleaned_text)}
        author_feats      : {author_name: features}  — full merged profiles
        corpus_stats      : pre-built corpus-wide MFW stats
        logger            : Logger instance

        Returns
        -------
        {filename: {'thresholds': [...], 'convergence_pct': float|None,
                    'final_author': str, 'stable': bool}}
        """
        logger.step_start("Phase R  —  Text-length robustness analysis")

        output = {}

        for fname, (raw_text, cleaned_text) in unknown_raw_texts.items():
            words   = cleaned_text.split()
            n_total = len(words)

            if n_total < 100:
                logger.info(f"Robustness skip [{fname}]: text too short ({n_total} tokens)")
                output[fname] = {'skipped': True, 'reason': 'text too short'}
                continue

            threshold_results = []
            final_author      = None

            for pct in self.THRESHOLDS:
                n_words  = max(int(n_total * pct), 50)
                fragment = " ".join(words[:n_words])

                try:
                    frag_feats = self.arabic_eng.extract_all(fragment)
                except Exception as e:
                    threshold_results.append({
                        'pct': pct, 'n_tokens': n_words,
                        'top_author': None, 'similarity': None,
                        'gap': None, 'error': str(e),
                    })
                    continue

                candidates = []
                for author, afeats in author_feats.items():
                    sim, _, _ = self.scorer.score(
                        frag_feats, afeats, corpus_stats=corpus_stats
                    )
                    candidates.append((author, sim))
                candidates.sort(key=lambda x: x[1], reverse=True)

                top_author  = candidates[0][0]
                top_sim     = candidates[0][1]
                gap         = (top_sim - candidates[1][1]
                               if len(candidates) > 1 else 0.0)

                if pct == 1.00:
                    final_author = top_author

                threshold_results.append({
                    'pct':        pct,
                    'n_tokens':   n_words,
                    'top_author': top_author,
                    'similarity': round(top_sim, 6),
                    'gap':        round(gap, 6),
                })

            # ── Stability analysis ────────────────────────────────────────────
            convergence_pct = None
            if final_author is not None:
                for tr in threshold_results:
                    if tr.get('top_author') == final_author:
                        convergence_pct = tr['pct']
                        break

            stable = all(
                tr.get('top_author') == final_author
                for tr in threshold_results
                if tr.get('top_author') is not None
            )

            output[fname] = {
                'skipped':         False,
                'n_tokens_full':   n_total,
                'thresholds':      threshold_results,
                'final_author':    final_author,
                'convergence_pct': convergence_pct,
                'stable':          stable,
            }

            # Log trajectory
            traj = "  ".join(
                f"{tr['pct']*100:.0f}%→{tr.get('top_author','?')[:12]}"
                f"({tr.get('similarity',0):.3f})"
                for tr in threshold_results
            )
            logger.info(f"Robustness [{fname}]: {traj}  stable={stable}")

        logger.step_end("Robustness analysis",
                        f"{len(output)} text(s) analysed across "
                        f"{len(self.THRESHOLDS)} thresholds each")
        return output


# ==============================================================================
#  SECTION 10  —  MAIN ORCHESTRATOR
# ==============================================================================

class Nasib:
    """
    Nasib — Arabic Authorship Attribution System
    Main orchestrator. Coordinates all analysis phases.
    """

    MIN_CHARS = 500
    # Length thresholds (in cleaned tokens) for the evidence tiers. They are corpus- and
    # task-dependent and must be derived with `nasib_validate.py --length-curve`; None
    # means "not calibrated" (the tool then reports token counts but assigns no tier).
    MIN_TOKENS_MEASURABLE = None
    MIN_TOKENS_STABLE     = None
    SCORING = 'instance'        # 'instance' (individual files) or 'profile' (merged profile)
    SCORING_AGGREGATION = 'best'  # best | mean | topk_mean | median; best preserves legacy behavior
    SCORING_TOP_K = 2
    TRANSLATED_GENRES = []            # genre never changes who the author is: a translator is the owner of the text
    # Candidate-pool policy: only individual authors with a usable profile are candidates.
    AUTHOR_ALIASES = {}               # label -> canonical author (keys are matched after normalization)
    _ALIAS_KEYS = {}
    CANDIDATE_EXCLUDE_PATTERNS = []   # regexes for labels that are not authors (anonymous, scripture, collections)
    REFERENCE_LABEL_PATTERNS = []     # known texts whose author label matches are reference-only (translated / scriptural)
    REFERENCE_FILE_PATTERNS = []      # known texts whose FILE NAME matches are reference-only (collections, scriptural editions...)
    UNKNOWN_TRANSLATED_PATTERNS = []  # unknown texts whose file name matches are analysed as translations
    MIN_PROFILE_TOKENS = 5000         # authors with fewer analysed tokens are not candidates
    # Candidate scope: with 'same_group' an unknown text is compared only with authors of its own group
    # (e.g. a community or tradition coded in the file-name prefix). The group is read from the file name
    # with GROUP_REGEX (first capture group). Validation and calibration apply the same restriction.
    CANDIDATE_SCOPE = 'all'
    MARKERS = []     # distinctive words supplied by the user (derived forms are matched); see load_config
    GROUP_REGEX = r'^(\d{2}) - '

    @classmethod
    def file_group(cls, filename: str):
        m = re.match(cls.GROUP_REGEX, filename)
        return m.group(1) if m else None
    INTERNAL_CHECK = False            # legacy leave-one-out check and length robustness (off by default)

    @staticmethod
    def label_key(s: str) -> str:
        """Normalized form of an author label (diacritics, alef/teh/yeh variants, punctuation)."""
        s = ArabicEngine().normalize(s)
        s = re.sub(r'[^\w\s]', ' ', s)
        return re.sub(r'\s+', ' ', s).strip()

    @classmethod
    def set_aliases(cls, mapping: dict):
        cls.AUTHOR_ALIASES = dict(mapping)
        cls._ALIAS_KEYS = {cls.label_key(k): v for k, v in mapping.items()}

    @classmethod
    def canonical_author(cls, name: str) -> str:
        return cls._ALIAS_KEYS.get(cls.label_key(name), name)

    @classmethod
    def reference_label(cls, name: str) -> bool:
        key = cls.label_key(name)
        return any(re.search(p, name) or re.search(p, key) for p in cls.REFERENCE_LABEL_PATTERNS)

    @classmethod
    def reference_file(cls, filename: str) -> bool:
        return any(re.search(p, filename) for p in cls.REFERENCE_FILE_PATTERNS)

    @classmethod
    def unknown_is_translated(cls, filename: str) -> bool:
        return any(re.search(p, filename) for p in cls.UNKNOWN_TRANSLATED_PATTERNS)

    @classmethod
    def excluded_label(cls, name: str):
        """Reason string if the label matches a non-author pattern, else None."""
        key = cls.label_key(name)
        for p in cls.CANDIDATE_EXCLUDE_PATTERNS:
            if re.search(p, name) or re.search(p, key):
                return 'not an individual author (matches an exclusion pattern)'
        return None

    @classmethod
    def length_tier(cls, n_tokens: int) -> str:
        lo, hi = cls.MIN_TOKENS_MEASURABLE, cls.MIN_TOKENS_STABLE
        if lo is None or hi is None:
            return "uncalibrated"
        if n_tokens < lo:
            return "insufficient"
        return "tentative" if n_tokens < hi else "adequate"

    def __init__(self, corpus_root: str = "Corpus", output_root: str = None,
                 calibration: str = None, genre_map: str = None):
        self.corpus_root = Path(corpus_root)
        self.output_root = Path(output_root) if output_root else self.corpus_root
        self.unknown_dir = self.corpus_root / "UnknownTexts"
        self.known_dir   = self.corpus_root / "KnownAuthors"
        self.arabic_eng  = ArabicEngine()
        self.scorer      = SimilarityEngine()
        self.reader      = FileReader()
        self.all_results = []
        self.calibration_path = calibration
        self.genre_map_path   = genre_map
        self._instance_feats  = {}   # author -> [features per file]
        self._instance_meta   = {}   # author -> [(filename, genre)]
        self._reference_files = []   # (filename, cleaned tokens) of known translated / scriptural files
        self._reference_feats = []   # (filename, features) of the same files
        self.excluded_candidates = []

    @staticmethod
    def load_genre_map(path) -> dict:
        import csv
        gm = {}
        if path:
            with open(path, encoding='utf-8-sig', newline='') as f:
                for row in csv.DictReader(f):
                    gm[row['file'].strip()] = (row.get('genre') or 'original').strip() or 'original'
        return gm

    # -- I/O -------------------------------------------------------------------

    def _read(self, path: Path) -> str:
        return self.reader.read(path)

    # -- Author name extraction from file header --------------------------------

    @staticmethod
    def _extract_author_from_header(text: str) -> str:
        """
        Attempt to extract the author name from common Arabic header patterns.
        Looks for lines like:
            المؤلف: عمار البصري
            الكاتب: ...
            Author: ...
        Returns the extracted name, or empty string if not found.
        """
        patterns = [
            re.compile(r'المؤلف\s*[:\-]\s*(.+)', re.MULTILINE),
            re.compile(r'الكاتب\s*[:\-]\s*(.+)',  re.MULTILINE),
            re.compile(r'تأليف\s*[:\-]\s*(.+)',   re.MULTILINE),
            re.compile(r'Author\s*[:\-]\s*(.+)',   re.MULTILINE | re.IGNORECASE),
        ]
        for pat in patterns:
            m = pat.search(text[:2000])   # only scan the first 2000 chars
            if m:
                name = m.group(1).strip()
                # Remove trailing dashes, dots, parentheses artefacts
                name = re.sub(r'[\-\.\(\)]+$', '', name).strip()
                if name:
                    return name
        return ""

    # -- Author corpus analysis ------------------------------------------------

    def _analyze_author(self, author_dir: Path):
        """Analyze all .txt files inside an author subdirectory."""
        corpus = ""
        for fp in sorted(author_dir.glob("*.txt")):
            try:
                corpus += " " + self._read(fp)
            except Exception:
                pass
        if len(corpus.strip()) < self.MIN_CHARS:
            return None, f"Insufficient text (< {self.MIN_CHARS} chars)"
        return self.arabic_eng.extract_all(corpus), None

    def _analyze_author_file(self, filepath: Path):
        """
        Analyze a single .txt file that represents one known-author text.
        Returns (features, author_name, error).
        Author name is extracted from the file header; falls back to filename stem.
        """
        try:
            raw = self._read(filepath)
        except Exception as e:
            return None, filepath.stem, str(e)

        if len(raw.strip()) < self.MIN_CHARS:
            return None, filepath.stem, f"Insufficient text (< {self.MIN_CHARS} chars)"

        author_name = self._extract_author_from_header(raw)
        if not author_name:
            # Fall back to filename stem, strip leading date/code like "0230 - b - "
            stem = filepath.stem
            stem = re.sub(r'^[\d\s\-abcABC]+', '', stem).strip()
            author_name = stem if stem else filepath.stem

        return self.arabic_eng.extract_all(raw), author_name, None

    # -- Unknown text analysis -------------------------------------------------

    def _analyze_unknown(self, fp: Path):
        try:
            raw = self._read(fp)
        except Exception as e:
            return None, None, str(e)
        if len(raw.strip()) < self.MIN_CHARS:
            return None, None, f"Text too short (< {self.MIN_CHARS} chars)"
        feats = self.arabic_eng.extract_all(raw)
        return feats, raw, None

    # -- Comparison ------------------------------------------------------------

    def _compare(self, unk_feats: dict, known_feats: dict,
                 corpus_stats: dict) -> list:
        results = []
        for author, feats in known_feats.items():
            cands = [(None, feats)]
            if self.SCORING == 'instance' and self._instance_feats.get(author):
                cands = list(enumerate(self._instance_feats[author]))
            scored = []
            for i, f in cands:
                sim_i, breakdown_i, raw_i = self.scorer.score(unk_feats, f, corpus_stats=corpus_stats)
                scored.append((sim_i, breakdown_i, raw_i, i))
            scored.sort(key=lambda x: x[0], reverse=True)
            best = scored[0]
            selected = scored[:1]
            if self.SCORING == 'instance' and self.SCORING_AGGREGATION != 'best':
                if self.SCORING_AGGREGATION == 'mean':
                    selected = scored
                    sim = float(statistics.mean(x[0] for x in selected))
                elif self.SCORING_AGGREGATION == 'median':
                    selected = scored
                    sim = float(statistics.median(x[0] for x in selected))
                elif self.SCORING_AGGREGATION == 'topk_mean':
                    selected = scored[:min(max(1, int(self.SCORING_TOP_K)), len(scored))]
                    sim = float(statistics.mean(x[0] for x in selected))
                else:
                    raise ValueError(f'Unknown SCORING_AGGREGATION: {self.SCORING_AGGREGATION}')
                breakdown = {k: float(statistics.mean(x[1][k] for x in selected)) for k in best[1]}
                raw_scores = {k: float(statistics.mean(x[2][k] for x in selected)) for k in best[2]}
                bi = best[3]
            else:
                sim, breakdown, raw_scores, bi = best
            best_file = self._instance_meta[author][bi][0] if (bi is not None and self._instance_meta.get(author)) else None
            selected_files = []
            if self.SCORING == 'instance' and self._instance_meta.get(author):
                selected_files = [self._instance_meta[author][x[3]][0] for x in selected]
            results.append({
                'author':          author,
                'similarity':      sim,
                'score_breakdown': breakdown,
                'raw_scores':      raw_scores,
                'confidence':      SimilarityEngine.confidence_label(sim),
                'best_file':       best_file,
                'aggregation_files': selected_files,
                'aggregation_instance_count': len(selected),
                'scoring':         self.SCORING,
                'scoring_aggregation': self.SCORING_AGGREGATION if self.SCORING == 'instance' else 'profile',
                'scoring_top_k':   self.SCORING_TOP_K,
                'profile_tokens':  feats.get('word_count', 0),
                'unknown_tokens':  unk_feats.get('word_count', 0),
                'length_tier':     self.length_tier(unk_feats.get('word_count', 0)),
            })
        return sorted(results, key=lambda x: x['similarity'], reverse=True)

    # -- Per-file console/file report ------------------------------------------

    def _per_file_report(self, fname: str, results: list) -> str:
        SEP  = "-" * 78
        SEP2 = "=" * 78
        lines = [
            "", SEP2,
            f"  ATTRIBUTION REPORT  —  {fname}",
            f"  {TOOL_NAME} v{TOOL_VERSION}  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            SEP2, "",
        ]
        if not results:
            lines.append("  ERROR: No candidates could be evaluated.\n")
            return "\n".join(lines)

        top  = results[0]
        tier = top.get('length_tier', 'uncalibrated')
        n_unk = top.get('unknown_tokens', 0)
        tier_text = {
            'insufficient': "INSUFFICIENT LENGTH - descriptive ranking only",
            'tentative':    "TENTATIVE - length between the measurable and stable thresholds",
            'adequate':     "ADEQUATE LENGTH (not a guarantee of correct attribution)",
            'uncalibrated': "length thresholds pending calibration (nasib_validate.py --length-curve)",
        }[tier]

        lines += [
            f"  Text length          : {n_unk:,} tokens  ->  {tier_text}",
            f"  Scoring strategy     : {top.get('scoring', self.SCORING)} / {top.get('scoring_aggregation', 'best')}",
            f"  TOP-RANKED CANDIDATE : {top['author']}",
            f"          Overall similarity   : {top['similarity']:.6f}  ({top['similarity']:.2%})",
            f"          Score band (descriptive): {top['confidence']}",
            *( [f"          Aggregation files       : {', '.join(top.get('aggregation_files', []))}"]
               if top.get('aggregation_files') else [] ),
            "",
            f"  Weighted feature breakdown:",
            f"  {SEP}",
            f"  {'Feature':<28} {'Raw Score':>11}  {'Weight':>7}  {'Contrib.':>10}  {'% of Total':>10}",
            f"  {SEP}",
        ]
        raw_scores = top.get('raw_scores', {})
        for feat, contrib in top['score_breakdown'].items():
            w   = SimilarityEngine.WEIGHTS.get(feat, 0)
            raw = raw_scores.get(feat, contrib / w if w else 0)
            pct = contrib / top['similarity'] * 100 if top['similarity'] else 0
            bar = '#' * int(pct / 5)
            lines.append(
                f"  {feat.replace('_',' ').title():<28} {raw:>11.6f}  {w*100:>6.1f}%  "
                f"{contrib:>10.6f}  {pct:>9.1f}%  {bar}"
            )

        delta = raw_scores.get('burrows_raw_delta', None)
        if delta is not None:
            lines.append(f"\n  Burrows' Delta (Z-normalized): {delta:.6f}  [lower = more similar]")

        lines += [
            "", f"  All candidates (ranked):",
            f"  {'Rank':<5}  {'Author':<38}  {'Similarity':>11}  {'Band':>10}  {'Profile tok.':>12}",
            f"  {SEP}",
        ]
        hi = self.MIN_TOKENS_STABLE
        for i, r in enumerate(results, 1):
            flag = "  <-- TOP-RANKED" if i == 1 else ""
            short = "  (short profile)" if (hi is not None and r.get('profile_tokens', 0) < hi) else ""
            lines.append(f"  {i:<5}  {r['author']:<38}  {r['similarity']:>11.6f}  {r['confidence']:>10}  "
                         f"{r.get('profile_tokens', 0):>12,}{flag}{short}")

        lines += ["", SEP]
        if tier == 'insufficient':
            lines.append("  [LENGTH] Text length is below the calibrated measurable threshold; the ranking is descriptive.")
        if top['similarity'] < 0.30:
            lines.append("  [WARNING] All similarities < 0.30. True author may be absent from corpus.")
        elif len(results) > 1:
            gap = results[0]['similarity'] - results[1]['similarity']
            if gap < 0.05:
                lines.append(f"  [NOTE] Narrow gap to rank-2 ({gap:.4f}): the leading candidates are close.")
            elif gap < 0.10:
                lines.append(f"  [NOTE] Moderate gap ({gap:.4f}). Rank-2 candidate also plausible.")
        lines.append("  [INFO] Similarity and score band rank the candidates; evidence levels come from the calibrated assessment.")
        lines.append("")
        return "\n".join(lines)

    # -- CSV export ------------------------------------------------------------

    def _save_csv(self, path: Path):
        feats = [
            'ngram', 'function_words', 'burrows', 'sentence', 'msttr',
            'punctuation', 'morphology', 'connectives', 'word_lengths', 'pos_proxies',
        ]
        with open(path, 'w', encoding='utf-8-sig') as f:
            w = csv.writer(f, lineterminator='\n')
            header = ['File', 'Rank', 'Author', 'Similarity_pct', 'Score_band']
            header += [feat.replace('_', ' ').title() for feat in feats]
            w.writerow(header)
            for rd in self.all_results:
                fn = rd['filename']
                if not rd['results']:
                    w.writerow([fn, '1', 'No Match', '0.00', 'Very Low'] + ['0.0'] * len(feats))
                    continue
                for rank, match in enumerate(rd['results'], 1):
                    row = [fn, str(rank), match['author'],
                           f"{match['similarity']*100:.4f}", match['confidence']]
                    for feat in feats:
                        row.append(f"{match['score_breakdown'].get(feat, 0)*100:.4f}")
                    w.writerow(row)

    # -- Main run --------------------------------------------------------------

    def run(self):
        print_banner()

        for d, lbl in [(self.unknown_dir, 'UnknownTexts'), (self.known_dir, 'KnownAuthors')]:
            if not d.exists():
                print(f"  ERROR: Directory not found: {d}")
                print(f"  Please create Corpus/{lbl}/ and add your text files.")
                return

        unknown_files = sorted(self.unknown_dir.glob("*.txt"))
        translated_dir = self.corpus_root / "UnknownTranslated"
        translated_unknown = sorted(translated_dir.glob("*.txt")) if translated_dir.exists() else []
        self._translated_unknown_names = {p.name for p in translated_unknown}
        unknown_files = unknown_files + translated_unknown
        author_dirs   = [d for d in sorted(self.known_dir.iterdir()) if d.is_dir()]
        author_files  = sorted(self.known_dir.glob("*.txt"))   # flat-file mode

        # Determine corpus mode
        use_flat = (len(author_dirs) == 0 and len(author_files) > 0)
        use_dirs = (len(author_dirs) > 0)

        if not unknown_files:
            print(f"  ERROR: No .txt files found in {self.unknown_dir}"); return
        if not use_dirs and not use_flat:
            print(f"  ERROR: KnownAuthors is empty.")
            print(f"  Place either:")
            print(f"    (A) One .txt file per known text directly in KnownAuthors/")
            print(f"    (B) One subdirectory per author containing its .txt files")
            return

        mode_label = "flat files" if use_flat else "subdirectories"
        ts      = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir = self.output_root / f"Nasib_Results_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)

        logger = Logger(out_dir / "00_Log.txt")

        n_known = len(author_files) if use_flat else len(author_dirs)
        print(f"  Corpus     : {self.corpus_root.resolve()}")
        print(f"  Mode       : KnownAuthors/{mode_label}")
        print(f"  Unknowns   : {len(unknown_files)}  ({len(translated_unknown)} in UnknownTranslated)")
        if ASSESS is None:
            print("  !! Evidence assessment is UNAVAILABLE: " + str(ASSESS_ERROR))
            print("  !! Put nasib_assess.py and nasib_evidence.py in the same folder as Nasib.py (and install numpy).")
        if self.calibration_path and not Path(self.calibration_path).exists():
            print(f"  !! Calibration file not found: {self.calibration_path}  (run nasib_validate.py first)")
            sys.exit(1)
        print(f"  Calibration: {self.calibration_path or 'none (evidence levels pending calibration)'}")
        ref_dir = self.corpus_root / "ReferenceTexts"
        if ref_dir.exists():
            for fp in sorted(ref_dir.glob("*.txt")):
                body_ = self.arabic_eng.strip_header(self.reader.read(fp))
                self._reference_files.append((fp.name, self.arabic_eng.tokens_for_evidence(self.arabic_eng.clean(body_))))
                self._reference_feats.append((fp.name, self.arabic_eng.extract_all(body_)))
            print(f"  References : {len(self._reference_files)} files in ReferenceTexts (translated / scriptural; not candidates)")
        print(f"  Known texts: {n_known}")
        print(f"  Output dir : {out_dir}/")

        start = time.time()

        # -- Phase 1: Author profiles ------------------------------------------
        logger.step_start("Phase 1  —  Building author stylometric profiles")
        author_feats      = {}   # author_name -> features
        author_raw_texts  = {}   # author_name -> merged raw text  (for LOO split)
        author_file_lists = {}   # author_name -> [raw_text, ...]  (per file, for LOO)

        if use_flat:
            # ── Flat-file mode: each .txt is one reference text ────────────────
            # Files with the same detected author name are merged automatically.
            accumulated: dict = {}   # author_name -> list of raw texts
            acc_names: dict = {}     # author_name -> [filenames]

            for fp in author_files:
                try:
                    raw = self._read(fp)
                except Exception as e:
                    logger.warn(f"Cannot read {fp.name}: {e}")
                    continue

                author_name = self._extract_author_from_header(raw)
                if not author_name:
                    stem = re.sub(r'^[\d\s\-abcABCdefghij\.]+', '', fp.stem).strip()
                    author_name = stem if stem else fp.stem
                author_name = self.canonical_author(author_name)

                if (self.load_genre_map(self.genre_map_path).get(fp.name, 'original') in set(self.TRANSLATED_GENRES)
                        or self.reference_label(author_name) or self.reference_file(fp.name)):
                    # translated / scriptural text: a reference for textual dependence, not a candidate
                    body_ = self.arabic_eng.strip_header(raw)
                    self._reference_files.append((fp.name, self.arabic_eng.tokens_for_evidence(self.arabic_eng.clean(body_))))
                    self._reference_feats.append((fp.name, self.arabic_eng.extract_all(body_)))
                    logger.info(f"  Reference-only (translated/scriptural): '{fp.name}'")
                    continue

                accumulated.setdefault(author_name, []).append(self.arabic_eng.strip_header(raw))   # header stripped per file
                acc_names.setdefault(author_name, []).append(fp.name)
                logger.info(f"  Loaded: '{fp.name}'  ->  author: '{author_name}'")

            for author_name, texts in sorted(accumulated.items()):
                corpus = " ".join(texts)
                if len(corpus.strip()) < self.MIN_CHARS:
                    logger.warn(f"Skipping '{author_name}': insufficient text")
                    continue
                feats = self.arabic_eng.extract_all(corpus)
                author_feats[author_name]      = feats
                author_raw_texts[author_name]  = corpus
                author_file_lists[author_name] = texts
                genre_of = self.load_genre_map(self.genre_map_path)
                if len(texts) == 1:
                    self._instance_feats[author_name] = [feats]
                else:
                    self._instance_feats[author_name] = [self.arabic_eng.extract_all(t) for t in texts]
                self._instance_meta[author_name] = [(n_, genre_of.get(n_, 'original')) for n_ in acc_names[author_name]]
                logger.info(
                    f"Profiled: '{author_name}'  "
                    f"({len(texts)} file(s), {feats['word_count']:,} tokens)"
                )

        else:
            # ── Subdirectory mode (original behaviour) ─────────────────────────
            for adir in author_dirs:
                feats, err = self._analyze_author(adir)
                if err:
                    logger.warn(f"{adir.name}: {err}")
                else:
                    author_feats[adir.name] = feats
                    # Collect individual file texts for LOO
                    file_texts = []
                    merged_raw = ""
                    for fp in sorted(adir.glob("*.txt")):
                        try:
                            t = self._read(fp)
                            file_texts.append(t)
                            merged_raw += " " + t
                        except Exception:
                            pass
                    author_raw_texts[adir.name]  = merged_raw.strip()
                    gm_ = self.load_genre_map(self.genre_map_path)
                    fps_ = sorted(adir.glob("*.txt"))
                    self._instance_feats[adir.name] = ([feats] if len(file_texts) <= 1 else
                                                      [self.arabic_eng.extract_all(t) for t in file_texts])
                    self._instance_meta[adir.name] = [(p.name, gm_.get(p.name, 'original')) for p in fps_][:len(self._instance_feats[adir.name])]
                    author_file_lists[adir.name] = file_texts
                    n = len(list(adir.glob("*.txt")))
                    logger.info(
                        f"Profiled: {adir.name}  "
                        f"({n} text file(s), {feats['word_count']:,} tokens)"
                    )

        # -- Candidate pool: individual authors with a usable profile ----------
        for a_ in list(author_feats):
            reason = self.excluded_label(a_)
            if reason is None and self.MIN_PROFILE_TOKENS and author_feats[a_].get('word_count', 0) < self.MIN_PROFILE_TOKENS:
                reason = f"profile below {self.MIN_PROFILE_TOKENS:,} analysed tokens"
            if reason:
                self.excluded_candidates.append((a_, author_feats[a_].get('word_count', 0), reason))
                for d_ in (author_feats, author_raw_texts, author_file_lists, self._instance_feats, self._instance_meta):
                    d_.pop(a_, None)
        def _grp(a_):
            from collections import Counter as _C
            codes = [self.file_group(n_) for n_, _g in self._instance_meta.get(a_, []) if self.file_group(n_)]
            return _C(codes).most_common(1)[0][0] if codes else ''
        self._author_group = {a_: (_grp(a_) or None) for a_ in author_feats}
        pool_rows = [(a_, f_.get('word_count', 0), 'candidate', _grp(a_)) for a_, f_ in author_feats.items()] + \
                    [(a_, t_, 'excluded: ' + r_, '') for a_, t_, r_ in self.excluded_candidates]
        import csv as _csv
        with open(out_dir / "candidate_pool.csv", 'w', newline='', encoding='utf-8-sig') as _f:
            _w = _csv.writer(_f); _w.writerow(['author', 'tokens', 'status', 'group'])
            _w.writerows(sorted(pool_rows, key=lambda r: -r[1]))
        logger.step_end("Author profiles", f"{len(author_feats)} candidates "
                        f"({len(self.excluded_candidates)} excluded; chance 1/K = {1.0 / max(1, len(author_feats)):.1%}); "
                        f"{len(self._reference_files)} reference-only translated/scriptural files")

        if not author_feats:
            print("  ERROR: No valid author profiles. Aborting.")
            return

        # -- Build corpus-wide MFW statistics for proper Burrows' Delta --------
        logger.step_start("Phase 1b —  Computing corpus-wide MFW statistics")
        corpus_stats = SimilarityEngine.build_corpus_mfw_stats(author_feats)
        logger.step_end("Corpus MFW stats",
                        f"{len(corpus_stats)} unique words across all authors")

        # -- Evidence assessor (regimes, chunk votes, calibrated levels) -------
        assessor, assessments = None, []
        genre_of_all = self.load_genre_map(self.genre_map_path)
        if self.TRANSLATED_GENRES:   # without translated_genres every text is attributed like any other
            for n_ in getattr(self, '_translated_unknown_names', ()):
                genre_of_all[n_] = self.TRANSLATED_GENRES[0]
            for uf_ in unknown_files:
                if self.unknown_is_translated(uf_.name):
                    genre_of_all[uf_.name] = self.TRANSLATED_GENRES[0]
        if ASSESS is not None:
            cal = ASSESS.Calibration.load(self.calibration_path)
            # Calibration is corpus-, chunk-length-, and scoring-strategy-specific.
            # Never silently apply thresholds/model fitted under a different strategy.
            effective_aggregation = self.SCORING_AGGREGATION if self.SCORING == 'instance' else 'best'
            calibration_matches = (
                cal.scoring == self.SCORING and
                getattr(cal, 'candidate_scope', 'all') == self.CANDIDATE_SCOPE and
                getattr(cal, 'scoring_aggregation', 'best') == effective_aggregation and
                (effective_aggregation != 'topk_mean' or
                 int(getattr(cal, 'scoring_top_k', 2)) == int(self.SCORING_TOP_K))
            )
            if not calibration_matches:
                logger.warn('Calibration scoring strategy does not match the active configuration; '
                            'calibrated evidence levels and probability estimates are disabled. '
                            'Regenerate calibration with the same scoring settings.')
                cal.gap_strong = None
                cal.evidence_thresholds = {}
                cal.open_null_top1 = []
                cal.open_null_gap = []
                cal.calibration_model = None
            if self.TRANSLATED_GENRES:
                cal.translated_genres = list(self.TRANSLATED_GENRES)
            if not cal.calibrated:
                logger.warn("No compatible calibration supplied: pass a calibration file generated by nasib_validate.py "
                            "with the same scoring and aggregation settings to obtain evidence levels.")
            def make_assessor(feats_g, stats_g):
                inst_g = {x: self._instance_feats[x] for x in feats_g if x in self._instance_feats}
                meta_g = {x: self._instance_meta[x] for x in feats_g if x in self._instance_meta}
                asc = ASSESS.AuthorScorer(self.scorer, feats_g, inst_g, stats_g, scoring=self.SCORING,
                                          aggregation=self.SCORING_AGGREGATION, top_k=self.SCORING_TOP_K)
                return ASSESS.Assessor(self.arabic_eng, self.scorer, asc, feats_g, inst_g, meta_g, cal,
                                       reference_files=self._reference_files, pool_size=len(feats_g),
                                       reference_feats=self._reference_feats, markers=self.MARKERS)
            assessor = make_assessor(author_feats, corpus_stats)
            if assessor.ev_status != 'ok':
                logger.warn(f"Exclusivity evidence unavailable: {assessor.ev_status}")

        pool_cache = {}

        def pool_for(group):
            """(features, corpus stats, assessor, scope key) of the candidate pool for a text of this group."""
            members = ([a_ for a_ in author_feats if self._author_group.get(a_) == group]
                       if (self.CANDIDATE_SCOPE == 'same_group' and group) else [])
            key = group if len(members) >= 2 else None
            if key not in pool_cache:
                if key is None:
                    pool_cache[key] = (author_feats, corpus_stats, assessor)
                else:
                    f_g = {a_: author_feats[a_] for a_ in members}
                    st_g = SimilarityEngine.build_corpus_mfw_stats(f_g)
                    pool_cache[key] = (f_g, st_g, make_assessor(f_g, st_g) if ASSESS is not None else None)
                    logger.info(f"  Candidate pool restricted to group {key}: {len(f_g)} authors")
            return pool_cache[key] + (key,)

        # -- Phase 2: Unknown texts --------------------------------------------
        logger.step_start("Phase 2  —  Analyzing unknown texts")
        unknown_raw = {}   # fname -> (raw_text, cleaned_text)

        for uf in unknown_files:
            logger.info(f"Analyzing: {uf.name}")
            feats, raw_text, err = self._analyze_unknown(uf)
            if err:
                logger.warn(f"{uf.name}: {err}")
                self.all_results.append({'filename': uf.name, 'results': []})
                continue

            feats_g, stats_g, assessor_g, _scope_key = pool_for(self.file_group(uf.name))
            a_res = None
            if assessor_g is not None:
                try:
                    _genre = genre_of_all.get(uf.name, 'original')
                    # translated or not, the text belongs to its translator/author and is attributed like any other
                    a_res = assessor_g.assess(uf.name, raw_text, feats, _genre)
                    a_res['group'] = self.file_group(uf.name)
                    a_res['scope_group'] = _scope_key
                    assessments.append(a_res)
                except Exception as e:
                    logger.warn(f"Assessment failed for {uf.name}: {e}")
            if a_res is not None and a_res['regime'] == 'below_threshold':
                self.all_results.append({'filename': uf.name, 'results': [], 'status': 'below_threshold'})
                rpt = (f"\n{'=' * 78}\n  UNKNOWN TEXT: {uf.name}\n{'=' * 78}"
                       + ASSESS.format_assessment(a_res, assessor_g.cal))
            else:
                unknown_raw[uf.name] = (raw_text, feats['_cleaned_text'])
                comparison           = self._compare(feats, feats_g, stats_g)
                self.all_results.append({'filename': uf.name, 'results': comparison,
                                         'status': (a_res or {}).get('regime', 'unassessed')})
                rpt = self._per_file_report(uf.name, comparison)
                if a_res is not None:
                    rpt += ASSESS.format_assessment(a_res, assessor_g.cal)
            print(rpt)

            rpt_path = out_dir / f"{uf.stem}_report.txt"
            rpt_path.write_text(rpt, encoding='utf-8')
            logger.info(f"Saved: {rpt_path.name}")

        below = [x for x in assessments if x['regime'] == 'below_threshold']
        if below:
            with open(out_dir / "exploratory_below_threshold.csv", 'w', newline='', encoding='utf-8-sig') as _f:
                _w = _csv.writer(_f)
                _w.writerow(['file', 'tokens', 'threshold_tokens', 'rank', 'candidate', 'similarity'])
                for x in below:
                    for i_, (a_, v_) in enumerate(x.get('exploratory_ranking', []), 1):
                        _w.writerow([x['file'], x['n_tokens'], x['attribution_threshold_tokens'], i_, a_, v_])
        if assessments:
            (out_dir / "assessment.json").write_text(
                json.dumps(assessments, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
        logger.step_end("Unknown texts", f"{len(unknown_files)} file(s) processed")

        # -- Phase V: Internal verification (Leave-One-Out) --------------------
        verification_result = None
        if self.INTERNAL_CHECK and len(author_feats) >= 2:
            verifier = VerificationEngine(self.arabic_eng, self.scorer)
            verification_result = verifier.run(
                author_feats, author_raw_texts, author_file_lists, logger)
            # Persist to JSON
            ver_path = out_dir / "verification.json"
            with open(ver_path, 'w', encoding='utf-8') as vf:
                json.dump(verification_result, vf, ensure_ascii=False, indent=2,
                          default=str)
            logger.info("Saved: verification.json")
        else:
            logger.info("Legacy leave-one-out check skipped (use --internal-check; nasib_validate.py is the evaluation tool)")

        # -- Phase R: Text-length robustness analysis ---------------------------
        robustness_result = None
        if self.INTERNAL_CHECK and unknown_raw:
            robustness_checker = RobustnessChecker(self.arabic_eng, self.scorer)
            robustness_result  = robustness_checker.run(
                unknown_raw, author_feats, corpus_stats, logger)
            rob_path = out_dir / "robustness.json"
            with open(rob_path, 'w', encoding='utf-8') as rf:
                json.dump(robustness_result, rf, ensure_ascii=False, indent=2,
                          default=str)
            logger.info("Saved: robustness.json")

        # -- Phase 3: Exports --------------------------------------------------
        logger.step_start("Phase 3  —  Generating output files")

        json_path = out_dir / "results.json"
        _json_rows = [dict(rd, results=[{('score_band' if k == 'confidence' else k): v for k, v in m.items()}
                                        for m in rd['results']]) if rd.get('results') else rd
                      for rd in self.all_results]
        with open(json_path, 'w', encoding='utf-8') as jf:
            json.dump(_json_rows, jf, ensure_ascii=False, indent=2,
                      default=lambda o: dict(o) if isinstance(o, Counter) else str(o))
        logger.info("Saved: results.json")

        csv_path = out_dir / "results.csv"
        self._save_csv(csv_path)
        logger.info("Saved: results.csv")

        snap_path = out_dir / "00_Snapshot.txt"
        reporter  = SnapshotReporter()
        reporter.write(
            snap_path, self.all_results, author_feats, self.scorer,
            self.arabic_eng, {
                'timestamp':    datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'corpus_path':  str(self.corpus_root.resolve()),
                'num_authors':  len(author_feats),
                'num_unknowns': len(unknown_files),
                'elapsed':      time.time() - start,
            },
            unknown_raw,
            corpus_stats=corpus_stats,
            verification=verification_result,
            robustness=robustness_result,
        )
        logger.info("Saved: 00_Snapshot.txt")
        logger.step_end("Output files", "JSON + CSV + Snapshot written")

        # -- Phase 4: Visualizations -------------------------------------------
        logger.step_start("Phase 4  —  Generating visualizations")
        viz = Visualizer.generate_all(
            self.all_results, author_feats, self.scorer, corpus_stats, out_dir)
        for v in viz:
            logger.info(f"Plot: {v}")
        if not viz:
            logger.warn("matplotlib not available — visualizations skipped")
        logger.step_end("Visualizations", f"{len(viz)} plot(s) saved")

        logger.finalize()

        total = time.time() - start
        print(f"\n{'='*80}")
        print(f"  ANALYSIS COMPLETE  —  {TOOL_NAME} v{TOOL_VERSION}")
        print(f"{'='*80}")
        print(f"  Elapsed time    : {total:.2f}s  ({total/60:.2f} min)")
        print(f"  Output          : {out_dir}/")
        print(f"  Texts analyzed  : {len(self.all_results)}")
        print(f"  Author profiles : {len(author_feats)}")
        print()
        print(f"  Output Files (written in this run):")
        _descr = {'00_Log.txt': 'step-by-step processing log',
                  '00_Snapshot.txt': 'statistical report',
                  'results.json': 'machine-readable results',
                  'results.csv': 'spreadsheet export with feature scores',
                  'assessment.json': 'regime, evidence level and evidence per unknown text',
                  'candidate_pool.csv': 'candidate authors, exclusions and chance level',
                  'exploratory_below_threshold.csv': 'exploratory rankings of texts below the length threshold',
                  'verification.json': 'legacy leave-one-out data (--internal-check)',
                  'robustness.json': 'legacy length-sensitivity data (--internal-check)'}
        for _f in sorted(out_dir.iterdir()):
            if _f.name in _descr:
                print(f"    {_f.name:<34}{_descr[_f.name]}")
        _nrep = len(list(out_dir.glob('*_report.txt')))
        print(f"    {'[text]_report.txt':<34}attribution report per unknown text ({_nrep})")
        if viz:
            print(f"\n  Visualizations (300 DPI PNG):")
            for name in ['viz_01_similarity_distribution.png',
                         'viz_02_feature_importance.png',
                         'viz_03_score_band_distribution.png',
                         'viz_04_author_heatmap.png',
                         'viz_05_feature_radar.png'][:len(viz)]:
                print(f"    {name}")
        print(f"\n{'='*80}\n")


# ==============================================================================
#  ENTRY POINT
# ==============================================================================


# ==============================================================================
#  CONFIGURATION
# ==============================================================================

def load_config(path) -> dict:
    """Apply a JSON configuration file. Recognised keys (all optional):
        weights        : {feature: weight}  — must cover the ten features; renormalized to sum 1
        ngram_max      : int   (word n-gram depth, default 3)
        mfw_top_n      : int   (global MFW list size for Burrows' Delta, default 200)
        min_chars      : int   (minimum characters for a usable text, default 500)
        min_tokens_measurable / min_tokens_stable : int or null (evidence-tier length thresholds)
        scoring        : 'instance' (default) or 'profile'
        scoring_aggregation : 'best' (default), 'mean', 'topk_mean', or 'median' for instance scoring
        scoring_top_k  : number of top instances used by topk_mean (default 2)
        translated_genres : list of genre labels treated as translated text
        editorial_patterns : list of regexes; matching LINES are removed before analysis
        editorial_blocks   : list of [start_regex, end_regex]; the block between them is removed
        author_aliases     : {label: canonical author}; variants are merged into one author
        candidate_exclude_patterns : regexes for labels that are not individual authors
        min_profile_tokens : authors below this size are not candidates (default 5000)
        markers            : list of distinctive words; each is searched, with prefixes/suffixes, in every text
                             ('=word' exact, 're:pattern' regular expression)
        candidate_scope    : 'all' (default) or 'same_group': compare an unknown text only with authors of its own group
        group_regex        : regex whose first group, applied to the file name, gives the group code (default '^(\\d{2}) - ')
        reference_label_patterns : known texts whose author label matches are reference-only (translated / scriptural)
        reference_file_patterns  : known texts whose file name matches are reference-only (collections, scriptural editions)
        unknown_translated_title_patterns : unknown files whose name matches are analysed as translations
        normalization  : {diacritics, alef, teh, yeh: bool}
    Returns the effective configuration (for logging / reproducibility)."""
    if not Path(path).exists():
        here = ', '.join(sorted(p.name for p in Path('.').glob('*.json'))) or 'none'
        sys.exit(f"Configuration file not found: {path}\n"
                 f"  Current folder: {Path('.').resolve()}\n  JSON files here: {here}\n"
                 "  Copy the configuration file into this folder or give its full path to --config.")
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    known = {'weights', 'ngram_max', 'mfw_top_n', 'min_chars', 'normalization', 'scoring', 'translated_genres', 'editorial_patterns', 'editorial_blocks', 'author_aliases', 'candidate_exclude_patterns', 'min_profile_tokens', 'reference_label_patterns', 'reference_file_patterns', 'unknown_translated_title_patterns', 'candidate_scope', 'group_regex', 'markers',
             'min_tokens_measurable', 'min_tokens_stable', 'scoring_aggregation', 'scoring_top_k'}
    bad = set(cfg) - known
    if bad:
        raise ValueError(f"Unknown configuration keys: {sorted(bad)}")
    if 'weights' in cfg:
        w = cfg['weights']
        if set(w) != set(SimilarityEngine.WEIGHTS):
            raise ValueError(f"weights must define exactly: {sorted(SimilarityEngine.WEIGHTS)}")
        if any(v < 0 for v in w.values()) or sum(w.values()) <= 0:
            raise ValueError("weights must be non-negative with a positive sum")
        t = sum(w.values())
        SimilarityEngine.WEIGHTS = {k: v / t for k, v in w.items()}
    if 'ngram_max' in cfg:
        ArabicEngine.NGRAM_MAX = int(cfg['ngram_max'])
    if 'mfw_top_n' in cfg:
        ArabicEngine.MFW_TOP_N = int(cfg['mfw_top_n'])
    if 'min_chars' in cfg:
        Nasib.MIN_CHARS = int(cfg['min_chars'])
    if 'author_aliases' in cfg:
        Nasib.set_aliases(cfg['author_aliases'])
    if 'candidate_exclude_patterns' in cfg:
        import re as _re3
        for p_ in cfg['candidate_exclude_patterns']:
            _re3.compile(p_)
        Nasib.CANDIDATE_EXCLUDE_PATTERNS = list(cfg['candidate_exclude_patterns'])
    for key_, attr_ in (('reference_label_patterns', 'REFERENCE_LABEL_PATTERNS'), ('reference_file_patterns', 'REFERENCE_FILE_PATTERNS'), ('unknown_translated_title_patterns', 'UNKNOWN_TRANSLATED_PATTERNS')):
        if key_ in cfg:
            import re as _re4
            for p_ in cfg[key_]:
                _re4.compile(p_)
            setattr(Nasib, attr_, list(cfg[key_]))
    if 'markers' in cfg:
        Nasib.MARKERS = [m for m in cfg['markers'] if str(m).strip()]
    if 'candidate_scope' in cfg:
        if cfg['candidate_scope'] not in ('all', 'same_group'):
            raise ValueError("candidate_scope must be 'all' or 'same_group'")
        Nasib.CANDIDATE_SCOPE = cfg['candidate_scope']
    if 'group_regex' in cfg:
        import re as _re5
        _re5.compile(cfg['group_regex'])
        Nasib.GROUP_REGEX = cfg['group_regex']
    if 'min_profile_tokens' in cfg:
        Nasib.MIN_PROFILE_TOKENS = int(cfg['min_profile_tokens'])
    if 'editorial_blocks' in cfg:
        import re as _re2
        for pair in cfg['editorial_blocks']:
            if len(pair) != 2:
                raise ValueError('each editorial block is [start_regex, end_regex]')
            _re2.compile(pair[0]); _re2.compile(pair[1])
        ArabicEngine.EDITORIAL_BLOCKS = [tuple(p) for p in cfg['editorial_blocks']]
    if 'editorial_patterns' in cfg:
        import re as _re
        for p_ in cfg['editorial_patterns']:
            _re.compile(p_)          # fail early on a bad pattern
        ArabicEngine.EDITORIAL_PATTERNS = list(cfg['editorial_patterns'])
    if 'scoring' in cfg:
        if cfg['scoring'] not in ('instance', 'profile'):
            raise ValueError("scoring must be 'instance' or 'profile'")
        Nasib.SCORING = cfg['scoring']
    if 'scoring_aggregation' in cfg:
        if cfg['scoring_aggregation'] not in ('best', 'mean', 'topk_mean', 'median'):
            raise ValueError("scoring_aggregation must be best, mean, topk_mean, or median")
        Nasib.SCORING_AGGREGATION = cfg['scoring_aggregation']
    if 'scoring_top_k' in cfg:
        Nasib.SCORING_TOP_K = max(1, int(cfg['scoring_top_k']))
    if Nasib.SCORING == 'profile' and Nasib.SCORING_AGGREGATION != 'best':
        raise ValueError("scoring_aggregation is only applicable when scoring='instance'")
    if 'translated_genres' in cfg:
        Nasib.TRANSLATED_GENRES = list(cfg['translated_genres'])
    for key, attr in (('min_tokens_measurable', 'MIN_TOKENS_MEASURABLE'), ('min_tokens_stable', 'MIN_TOKENS_STABLE')):
        if key in cfg:
            setattr(Nasib, attr, None if cfg[key] is None else int(cfg[key]))
    lo, hi = Nasib.MIN_TOKENS_MEASURABLE, Nasib.MIN_TOKENS_STABLE
    if (lo is None) != (hi is None) or (lo is not None and lo > hi):
        raise ValueError("min_tokens_measurable and min_tokens_stable must be set together, with measurable <= stable")
    if 'normalization' in cfg:
        ArabicEngine.NORMALIZE = {**ArabicEngine.NORMALIZE, **{k: bool(v) for k, v in cfg['normalization'].items()}}
        ArabicEngine.rebuild_lexicons()
    return dict(weights=SimilarityEngine.WEIGHTS, ngram_max=ArabicEngine.NGRAM_MAX,
                mfw_top_n=ArabicEngine.MFW_TOP_N, min_chars=Nasib.MIN_CHARS,
                min_tokens_measurable=Nasib.MIN_TOKENS_MEASURABLE, min_tokens_stable=Nasib.MIN_TOKENS_STABLE,
                scoring=Nasib.SCORING, scoring_aggregation=Nasib.SCORING_AGGREGATION,
                scoring_top_k=Nasib.SCORING_TOP_K, translated_genres=Nasib.TRANSLATED_GENRES,
                editorial_patterns=ArabicEngine.EDITORIAL_PATTERNS, editorial_blocks=ArabicEngine.EDITORIAL_BLOCKS,
                author_aliases=Nasib.AUTHOR_ALIASES, candidate_exclude_patterns=Nasib.CANDIDATE_EXCLUDE_PATTERNS,
                min_profile_tokens=Nasib.MIN_PROFILE_TOKENS,
                candidate_scope=Nasib.CANDIDATE_SCOPE, group_regex=Nasib.GROUP_REGEX, markers=Nasib.MARKERS,
                reference_label_patterns=Nasib.REFERENCE_LABEL_PATTERNS, reference_file_patterns=Nasib.REFERENCE_FILE_PATTERNS, unknown_translated_title_patterns=Nasib.UNKNOWN_TRANSLATED_PATTERNS,
                normalization=ArabicEngine.NORMALIZE)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(prog="Nasib", description=TOOL_DESC)
    ap.add_argument("--corpus", default="Corpus", help="corpus root (UnknownTexts/ + KnownAuthors/)")
    ap.add_argument("--out", default=None, help="output root (default: inside the corpus folder)")
    ap.add_argument("--config", default=None, help="JSON configuration file (see load_config)")
    ap.add_argument("--markers", default=None, help="text file with one distinctive word per line (# comments); derived forms are matched")
    ap.add_argument("--internal-check", action="store_true", help="also run the legacy leave-one-out check and length robustness")
    ap.add_argument("--calibration", default=None, help="nasib_calibration.json written by nasib_validate.py")
    ap.add_argument("--genre-map", default=None, help="CSV (file,genre) for known AND unknown files")
    ap.add_argument("--version", action="version", version=f"{TOOL_NAME} {TOOL_VERSION}")
    args = ap.parse_args()

    print(f"\n  {TOOL_NAME} v{TOOL_VERSION}  |  {TOOL_AUTHOR}  |  {TOOL_ORG}  |  {TOOL_YEAR}")
    if args.config:
        eff = load_config(args.config)
        print(f"  Configuration loaded from {args.config}")

    CORPUS = args.corpus
    Nasib.INTERNAL_CHECK = bool(args.internal_check)
    if args.markers:
        _mk = [ln.strip() for ln in Path(args.markers).read_text(encoding='utf-8-sig').splitlines()
               if ln.strip() and not ln.strip().startswith('#')]
        Nasib.MARKERS = list(dict.fromkeys(Nasib.MARKERS + _mk))
    if not Path(CORPUS).exists():
        print(f"  Creating corpus structure at ./{CORPUS}/")
        Path(f"{CORPUS}/UnknownTexts").mkdir(parents=True, exist_ok=True)
        Path(f"{CORPUS}/KnownAuthors/SampleAuthor1").mkdir(parents=True, exist_ok=True)
        Path(f"{CORPUS}/KnownAuthors/SampleAuthor2").mkdir(parents=True, exist_ok=True)
        print("  Done. Add your .txt files (flat files with a 'المؤلف:' header, or one folder per author) and run again.\n")
    else:
        try:
            Nasib(corpus_root=CORPUS, output_root=args.out,
                  calibration=args.calibration, genre_map=args.genre_map).run()
        except KeyboardInterrupt:
            print("\n  Interrupted by user.\n")
        except Exception as e:
            print(f"\n  ERROR: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
