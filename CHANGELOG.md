# Changelog

## 1.0.0 — first public release

**Method**
- Ten-feature weighted ensemble (word n-grams, function words, Burrows' Delta with a global MFW list and corpus-wide z-scores,
  sentence length, MSTTR, punctuation, morphological affixes, connectives, word lengths, POS proxies).
- Author-level scoring by the best-matching reference text (`instance`, default) or by a merged profile (`profile`);
  further aggregation strategies (mean, median, top-k mean) and hubness-normalized variants are evaluated on identical folds.
- Lexicons are normalized with the same pipeline as the text; metadata headers and configurable editorial lines/blocks are stripped.
- All texts are attributed to their owner, whether author or translator: there is no separate regime for translated texts.
  Optional reference-only handling exists for collections that should not be candidates (`reference_label_patterns`,
  `reference_file_patterns`, `candidate_exclude_patterns`).

**Evidence**
- Chunk votes with Wilson intervals, rank-1/rank-2 gap, and a strong-gap threshold fitted on an open-set null
  (author-level holdout, false alarm at most 5%).
- Evidence levels, evaluated in this order: STRONG, INDICATIVE (fewer than five chunks), SUPPORTED (at least five chunks, strict
  plurality of at least 50%), LEANING, NO MATCH, INCONCLUSIVE. Texts of at least one chunk are scored and flagged, not skipped; a text shorter than one chunk is catalogued with an
  exploratory ranking (`exploratory_below_threshold.csv`) and receives no level.
- Exclusive-phrase textual overlap (8-word n-grams found in one candidate only) and compilation detection, reported separately from
  the stylistic evidence; an overlap is flagged when its coverage exceeds the smallest value with an open-set false-alarm rate of at most 1%, or when it
  is dominant (at least 0.5% of the text and at least three times the next candidate).

**Validation (`nasib_validate.py`)**
- Leave-one-text-out, chunk-level evaluation with cluster-bootstrap intervals; cross-text and within-text probes are separated
  (`mode_strata.csv`, with the mean chance level 1/K per stratum and per community).
- Calibration (strong-gap threshold, evidence thresholds) is estimated on cross-text probes when at least 60 are available.
- Baselines on identical folds: classical Delta (100/200/500), function words, unigram cosine, character 3/4-gram cosine, linear SVM.
- Ablation (drop-one, drop-family, keep-one) compared with the scoring it shares; nested weight selection; weight perturbation;
  preprocessing ablation (`--preproc-ablation`); text-level decision experiment; author audit; length curve; genre affinity.
- Controlled-size references (`--cap-author-tokens N`): authors with more than N tokens are reduced to about N tokens by keeping a seeded
  segment of each text, to test the effect of profile-size imbalance.
- Duplicate-aware validation (`--dedup`) and a text-reuse index over all files.
- Compact hashed word n-gram profiles (about 65% less memory than dictionaries, identical results).

**Tools**
- JSON configuration (`--config`), CLI (`--corpus`, `--out`, `--calibration`, `--genre-map`, `--version`).
- `test_delta_degeneracy.py`: reproducible two-text Delta example.
- `examples/make_demo_corpus.py`: synthetic corpus to test the installation.
- Empty `Corpus/` skeleton (`UnknownTexts/`, `KnownAuthors/`, short README) included so that the default `--corpus Corpus` works at once;
  `.gitignore` keeps the skeleton and ignores the texts.
- `nasib_validate.py` stops with a clear message when no known texts are found (it ended with a scikit-learn error). Results are unchanged.
- `nasib_gui.py`: PyQt6 interface (calibration, analysis, results and configuration in one window); it starts the command-line
  scripts in a separate process and changes nothing in the analysis.
