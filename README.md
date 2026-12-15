# Nasib: a multi-feature stylometric framework for Arabic authorship attribution

**DOI:** [10.5281/zenodo.25221192](https://doi.org/10.5281/zenodo.25221192) (version 1.0.0). All versions: [10.5281/zenodo.25221191](https://doi.org/10.5281/zenodo.25221191).

Stylometric attribution for Arabic texts with a transparent ten-feature ensemble, best-file scoring, and evidence levels calibrated on
an open-set null (texts whose author is absent from the reference set). Textual-overlap evidence is reported separately from
stylistic evidence.

Author: Almoataz B. Al-Said · Kuwait University / Cairo University · 2026 · License: MIT (see `LICENSE`)

## What it does
- Scores every chunk (2,000 tokens) of an anonymous text against each candidate author with ten features:
  word n-grams, function words, Burrows' Delta (corpus-wide z-scores), sentence length, MSTTR, punctuation, morphological affixes,
  connectives, word lengths and POS proxies. An author's score is that of its best-matching reference text.
- Reports vote shares with 95% Wilson intervals, the rank-1/rank-2 gap, strong-gap chunks and an **evidence level**.
- Reports exclusive 8-word phrase overlap with each candidate (shared passages, quotations, common sources) next to the stylistic score.
- Validates itself on the reference corpus (cross-text folds, baselines, ablation, bootstrap intervals, open-set holdout).

No external morphological analyzer is needed. Texts are attributed to their owner, author or translator alike.


## Contents
`Nasib.py`, `nasib_assess.py`, `nasib_evidence.py`, `nasib_validate.py` (tool); `nasib_gui.py` (optional window); `test_delta_degeneracy.py`; `configs/` (example and paper
configurations, genre map, markers); `examples/` (synthetic demo corpus); `paper_results/` (outputs behind the paper's tables);
`CHANGELOG.md`, `CITATION.cff`, `.zenodo.json`, `LICENSE`, `RELEASE.md`.

## Installation
    python -m pip install -r requirements.txt        # NumPy is required; the rest is optional
    python test_delta_degeneracy.py                  # reproducible check of the Delta normalization

## Graphical interface (optional)
    python -m pip install PyQt6
    python nasib_gui.py
The window offers the same settings as the command line and the configuration file, runs calibration (`nasib_validate.py`) and
analysis (`Nasib.py`) in a separate process, and shows the evidence levels, the calibration summary and the output files. Keep
`nasib_gui.py` in the same folder as `Nasib.py`. The command-line workflow below is unchanged.

## Quick demo (synthetic data)
    python examples/make_demo_corpus.py demo_corpus
    python nasib_validate.py --corpus demo_corpus --out demo_validation --config configs/nasib_config.example.json --no-baselines --no-svm --no-extras --max-probes 4
    python Nasib.py --corpus demo_corpus --out demo_results --config configs/nasib_config.example.json --calibration demo_validation/nasib_calibration.json
The demo texts are random pseudo-Arabic: they test the installation and carry no scholarly meaning.

## Corpus layout
    Corpus/
      UnknownTexts/   texts to attribute
      KnownAuthors/   known texts; the author is read from the header line  المؤلف: <name>  followed by a  -----  line
An optional file-name prefix such as `03 - 0420 - title.txt` carries a community code that `candidate_scope: "same_group"`
(with `group_regex`) uses to compare an unknown text only with candidates of its own group. This is a prior supplied by the user:
it lowers the number of candidates K and raises the chance level, so accuracies must be read next to the mean chance level 1/K.
The empty `Corpus/` skeleton (with `UnknownTexts/` and `KnownAuthors/`) is included so that the default `--corpus Corpus` works at once.
Texts are not distributed with this package (they come from published editions and manuscripts); see the configuration for
`author_aliases`, `candidate_exclude_patterns` (labels that are not individual authors), `min_profile_tokens`, and
`editorial_patterns` / `editorial_blocks` (removal of editorial apparatus).

## Typical workflow
    # 1. (optional) find lines shared verbatim by several files, such as editors' legends
    python nasib_validate.py --corpus Corpus --out bp --find-boilerplate
    # 2. calibrate on the known authors
    python nasib_validate.py --corpus Corpus --out validation_out --config configs/nasib_config.example.json
    # 3. analyse the unknown texts
    python Nasib.py --corpus Corpus --out results --config configs/nasib_config.example.json --calibration validation_out/nasib_calibration.json
Use the same configuration file in steps 2 and 3. Optional: `--genre-map configs/genre.example.csv` (genre strata),
`--preproc-ablation`, `--text-level`, `--length-curve`, `--audit-authors`, `--dedup`.

## Reading the report
The conditions are evaluated in the order listed; the first that holds gives the level.

| Level | Condition |
|---|---|
| STRONG | at least three strong chunks, at least 80% of them agreeing on one candidate |
| INDICATIVE | fewer than five chunks and STRONG not met: the ranking is shown, no level is claimed |
| SUPPORTED | at least five chunks; one candidate holds at least 50%, strictly more than the next; scores not more typical than the median absent-author chunk (mean open-set tail probability at most 0.5) |
| LEANING | at least five chunks; one candidate holds at least 30% of the chunks and at least twice as many as the next; scores not more typical than the median absent-author chunk (mean open-set tail probability at most 0.5) |
| NO MATCH | at least five chunks and no strong chunk; scores and gaps resemble the open-set null: the author may be absent |
| INCONCLUSIVE | none of the above: the evidence does not separate one candidate from the others |

Levels describe how consistently the stylistic evidence points to one candidate. They are not probabilities of authorship and not
statements of historical certainty. **Textual overlap** gives, for each candidate, the share of the text covered by 8-word phrases found
in that candidate's texts only; long runs indicate shared text (quotation, reuse, a common source), which is a different relation from
shared style. An overlap is flagged when it exceeds the open-set threshold or is dominant (at least 0.5% of the text and at least three
times the next candidate). Attributions are hypotheses for philological corroboration. Texts shorter than about 10,000 tokens give fewer than five chunks.

## Validation outputs (`nasib_validate.py`)
`validation.json`, `method_table.csv` (Nasib and baselines, paired differences with intervals), `mode_strata.csv` (cross-text / within-text
and per community, with chance level), `per_file_accuracy.csv`, `gap_threshold_table.csv` (precision, coverage, open-set false alarm),
`method_table_cross_text.csv`, `method_table_within_text.csv` and `weights_cross_text.json` (the method table and the weight analyses within each evaluation stratum),
`open_set_false_alarm.json` and `open_set_false_alarm_by_author.csv` (open-set false alarm by absent author, with a leave-one-author-out estimate),
`file_diagnostics.csv`, `nasib_calibration.json` (used by `Nasib.py`).

## Configuration
`configs/nasib_config.example.json` lists the keys: `weights`, `scoring` (`instance` / `profile`), `scoring_aggregation`, `ngram_max`,
`mfw_top_n`, `min_chars`, `normalization`, `min_profile_tokens`, `editorial_patterns`, `editorial_blocks`, `author_aliases`,
`candidate_exclude_patterns`, `markers`, `candidate_scope`, `group_regex`. `configs/paper_validation_corpus.json` is the configuration
used for the paper's validation corpus (Arabic patterns specific to that corpus).

## Reproducing the paper
With the corpora in `Corpus/` (file layout above):

    python nasib_validate.py --corpus Corpus --out runs/FINAL --config configs/paper_validation_corpus.json --max-probes 12 --boot 2000 --no-svm
    python nasib_validate.py --corpus Corpus --out runs/PRE --config configs/paper_validation_corpus.json --max-probes 12 --boot 2000 --no-svm --no-baselines --preproc-ablation
    python Nasib.py --corpus Corpus --out runs/results --config configs/paper_validation_corpus.json --calibration runs/FINAL/nasib_calibration.json

    python nasib_validate.py --corpus Corpus --out runs/SVM --config configs/paper_validation_corpus.json --max-probes 12 --boot 2000 --no-extras
    python nasib_validate.py --corpus Corpus --out runs/LEN --config configs/paper_validation_corpus.json --length-curve 500,1000,2000,3000,5000 --max-probes 12 --boot 1000
    python nasib_validate.py --corpus Corpus --out runs/CAP --config configs/paper_validation_corpus.json --cap-author-tokens 30000 --max-probes 12 --boot 2000 --no-svm --no-extras

    python nasib_validate.py --corpus Corpus --out runs/TL --config configs/paper_validation_corpus.json --max-probes 12 --boot 2000 --no-svm --no-baselines --no-extras --text-level
    python nasib_validate.py --corpus CorpusRep --out runs/REPVAL --config configs/paper_validation_corpus.json --max-probes 12 --boot 2000 --no-extras
    python Nasib.py --corpus CorpusRep --out runs/REPANON --config configs/paper_validation_corpus.json --calibration runs/REPVAL/nasib_calibration.json

`runs/FINAL` gives the baseline comparison, ablation, weight perturbation and calibration tables; `runs/PRE` the preprocessing ablation;
`runs/SVM` adds the linear-SVM baseline (requires scikit-learn); `runs/LEN` the probe-length curve; `runs/CAP` the controlled-size references;
`runs/TL` the text-level test of the evidence levels (its `nasib_calibration.json` is not used for attribution); `runs/REPVAL` and `runs/REPANON`
the validation and the anonymous texts of the replication corpus, kept in a second folder `CorpusRep/` with the same layout as `Corpus/`.

## Data availability
The corpora analysed in the paper are not distributed with this release. It contains the software, the configuration files and the derived result tables in `paper_results/`, which contain no corpus text. Reproducing the numbers of the paper requires the same texts; the tables in `paper_results/` allow them to be checked, and the commands above run unchanged on any corpus with the layout described in `Corpus/README.md`.

## Citation
See `CITATION.cff`. Please cite the software release (Zenodo DOI) and the paper.
