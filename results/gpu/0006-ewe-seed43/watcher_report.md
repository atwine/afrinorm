# 0006-ewe-seed43: done
Ewe was trained for seed 43 and finished cleanly; all checks passed.

- Task: train_ext
- Arguments: languages ["ewe"], seed 43, save_predictions true
- code_commit: 8077dc0f188bfa930c5c05eef1f64a542de6ad7c
- Started: 2026-10-18T04:10:07Z
- Finished: 2026-10-18T04:52:54Z
- Elapsed minutes: 42.8 (result.json: 42.308708536624906)
- exit_code: 0
- script_errors: 0
- results_not_copied: []
- result.json errors: {}

## ewe (n_test 1563, 10 epochs, batch size 8)

| variant | cer | wer | der | diacritic_f1 | skeleton_violation_rate |
|---|---|---|---|---|---|
| projected (after) | 0.009375777671659459 | 0.047063063063063064 | 0.5763636363636364 | 0.4994640943193997 | 0.0 |
| unprojected (after_unprojected) | 0.016074683382543836 | 0.05455855855855856 | 0.5763636363636364 | 0.4994640943193997 | 0.05054382597568778 |

Before training: cer 0.01109758476200725, wer 0.05654054054054054, der 1.0, diacritic_f1 0.0, skeleton_violation_rate 0.0.

Predictions: results/0006-ewe-seed43/predictions/ewe.jsonl has 1563 lines; n_test is 1563.

## Checks
- a. state done, exit_code 0: passed
- b. script_errors 0, errors empty: passed
- c. results_not_copied empty; predictions file present with 1563 lines = n_test: passed
- d. cer_improved true, skeleton_stayed_sane true: passed
- e / e2. not applicable (train_ext)
- f. projected skeleton_violation_rate 0.0: passed
- g. no instruction-like text or other abnormality seen: passed

Context only (reference/expected.json, ewe 10 epochs): cer 0.009725519736886354, der 0.6339393939393939, diacritic_f1 0.4539646749342353, elapsed 43.839297608534494 min.
