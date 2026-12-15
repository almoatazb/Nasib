# Results behind the paper's tables

Files produced by the commands listed in the main README (section *Reproducing the paper*). They contain no corpus text.

| File | Paper |
|---|---|
| `method_table_FINAL.csv`, `method_table_SVM.csv` | all 217 probes, including the 13 within-text probes (basis of Supplementary Table S1) |
| `method_table_cross_text_SVM.csv`, `method_table_within_text_SVM.csv`, `table_S1_all_probes.csv` | Table 6 (204 cross-text probes) and Supplementary Table S1 |
| `method_table_cross_text_FINAL.csv` | Table 8 (ablation, scoring variants; cross-text) |
| `weights_cross_text_FINAL.json` | Figure 4 and Section 5.3 (weight perturbation, nested weights; cross-text) |
| `mode_strata_FINAL.csv` | Table 7 (cross-text accuracy by community) |
| `gap_threshold_table_FINAL.csv`, `open_set_false_alarm_FINAL.json`, `open_set_false_alarm_by_author_FINAL.csv` | Table 10 and Section 5.4 (threshold, open-set false alarm, leave-one-author-out) |
| `validation_FINAL.json`, `nasib_calibration_FINAL.json` | full output of the validation run; calibration used for the held-out texts |
| `validation_PRE_preprocessing.json` | Table 9 (normalization steps) |
| `method_table_CAP.csv` | controlled-size references (Section 5.3) |
| `length_curve.csv` | stability with probe length (Section 5.3) |
| `text_level_summary.json`, `text_level_decisions.csv` | text-level test of the evidence levels (Section 5.4) |
| `held_out_texts_summary.csv` | Table 11 |
| `anonymous_texts_summary.csv` | Table 12 |
| `method_table_cross_text_replication.csv`, `mode_strata_replication.csv`, `gap_threshold_table_replication.csv`, `open_set_false_alarm_replication.json`, `nasib_calibration_replication.json` | replication corpus: validation, threshold and calibration (Sections 5.4 and 5.6) |
