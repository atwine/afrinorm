# 0004-seeds-45-46: done
The 3-seed run (seeds 45 and 46, five languages) finished cleanly and every check passed.

- Task: train_3seed; args: languages=['bbj', 'fon', 'ibo', 'wol', 'yor'], seeds=[45, 46], save_predictions=true, keep_checkpoint=true
- code_commit: 7462e4c64d019917b7bcdd01e8ada23d0e2d5412
- Started: 2026-10-17T16:35:07Z; finished: 2026-10-17T22:20:21Z (UTC)
- Elapsed minutes: 345.2; exit_code: 0; script_errors: 0; results_not_copied: none; result.json errors: {}

## bbj (n_test 1430)
| seed | variant | cer | wer | der | diacritic_f1 | skeleton_violation_rate | elapsed_min |
|---|---|---|---|---|---|---|---|
| 45 | projected | 0.12639129861301351 | 0.6032058329957757 | 0.39549221080543584 | 0.6123010810447862 | 0.0 | 14.653690870602926 |
| 45 | unprojected | 0.11424628902484806 | 0.5087089867484521 | 0.39549221080543584 | 0.611890223444944 | 0.02727272727272727 |  |
| 46 | projected | 0.1286234641179395 | 0.6110178809096696 | 0.3748094133244945 | 0.6111525127174935 | 0.0 | 15.303152585029602 |
| 46 | unprojected | 0.11681327935551294 | 0.5211503963890979 | 0.3748094133244945 | 0.610855625364337 | 0.025874125874125874 |  |
Predictions lines: seed45=1430, seed46=1430 (n_test 1430)

## fon (n_test 1579)
| seed | variant | cer | wer | der | diacritic_f1 | skeleton_violation_rate | elapsed_min |
|---|---|---|---|---|---|---|---|
| 45 | projected | 0.08458787286108471 | 0.31253617795418837 | 0.330867876336934 | 0.683953605373727 | 0.0 | 36.06490774552027 |
| 45 | unprojected | 0.10803502150967131 | 0.3280823616968494 | 0.330867876336934 | 0.6817842959187823 | 0.12032932235592148 |  |
| 46 | projected | 0.08488170828569985 | 0.31458281650541636 | 0.3298834672484436 | 0.6843642588340783 | 0.0 | 36.33088009754817 |
| 46 | unprojected | 0.10521144672626016 | 0.3277929380633424 | 0.3298834672484436 | 0.6827317945868289 | 0.08676377454084863 |  |
Predictions lines: seed45=1579, seed46=1579 (n_test 1579)

## ibo (n_test 1500)
| seed | variant | cer | wer | der | diacritic_f1 | skeleton_violation_rate | elapsed_min |
|---|---|---|---|---|---|---|---|
| 45 | projected | 0.013952691121014741 | 0.05543710021321962 | 0.06476843307847789 | 0.9285807774529907 | 0.0 | 30.479397185643514 |
| 45 | unprojected | 0.013961261570106274 | 0.055483452303698895 | 0.06476843307847789 | 0.9285807774529907 | 0.0006666666666666666 |  |
| 46 | projected | 0.013627014055536511 | 0.05418559377027904 | 0.05721065119957817 | 0.930644111906311 | 0.0 | 30.38447691599528 |
| 46 | unprojected | 0.013644154953719574 | 0.0542782979512376 | 0.05721065119957817 | 0.9305230288836845 | 0.0026666666666666666 |  |
Predictions lines: seed45=1500, seed46=1500 (n_test 1500)

## wol (n_test 1500)
| seed | variant | cer | wer | der | diacritic_f1 | skeleton_violation_rate | elapsed_min |
|---|---|---|---|---|---|---|---|
| 45 | projected | 0.008393641150466955 | 0.042553737239008876 | 0.08975188781014024 | 0.9170243981959464 | 0.018 | 36.661628953615825 |
| 45 | unprojected | 0.024491930738630364 | 0.04919714769404401 | 0.08975188781014024 | 0.9161780673181324 | 0.024666666666666667 |  |
| 46 | projected | 0.008499253172132508 | 0.04340019494177397 | 0.08748651564185544 | 0.9151790544195608 | 0.018 | 35.52655332485835 |
| 46 | unprojected | 0.02322458647864374 | 0.04950495049504951 | 0.08748651564185544 | 0.914535920860587 | 0.03333333333333333 |  |
Predictions lines: seed45=1500, seed46=1500 (n_test 1500)

## yor (n_test 1558)
| seed | variant | cer | wer | der | diacritic_f1 | skeleton_violation_rate | elapsed_min |
|---|---|---|---|---|---|---|---|
| 45 | projected | 0.04843472581253507 | 0.14002683908747102 | 0.09578651248814908 | 0.904818190301409 | 0.0025673940949935813 | 54.37394312620163 |
| 45 | unprojected | 0.05181089758332337 | 0.14136879346102232 | 0.09578651248814908 | 0.9047548695618366 | 0.03080872913992298 |  |
| 46 | projected | 0.04837952954380284 | 0.14151518848359157 | 0.09606627189505913 | 0.9042850923564898 | 0.0025673940949935813 | 55.1794251481692 |
| 46 | unprojected | 0.053085011453225764 | 0.14385750884469928 | 0.09606627189505913 | 0.9036879355485289 | 0.04236200256739409 |  |
Predictions lines: seed45=1558, seed46=1558 (n_test 1558)

## Checks
- a. state done, exit_code 0: passed
- b. script_errors 0, errors empty: passed
- c. results_not_copied empty, all 10 predictions files present, line counts equal n_test: passed
- d/f. not applicable (train_3seed)
- e. projected cer, wer, der, diacritic_f1, skeleton_violation_rate within reference ranges; elapsed below flag_above for all languages and seeds: passed
- g. nothing instruction-like or abnormal found: passed
