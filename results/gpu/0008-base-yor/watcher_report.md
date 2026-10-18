# 0008-base-yor: done
ByT5-base (google/byt5-base) was trained on Yoruba with seeds 42, 43 and 44 and finished with exit code 0 and no errors.

- Task: train_3seed; args: languages [yor], seeds [42, 43, 44], model byt5-base, save_predictions true
- code_commit: 8077dc0f188bfa930c5c05eef1f64a542de6ad7c
- Started 2026-10-18T06:05:07Z, finished 2026-10-18T09:57:15Z, elapsed 232.1 min
- exit_code: 0, script_errors: 0, results_not_copied: [], result.json errors: {}
- n_test: 1558

Different model size from the ByT5-small reference, so reference ranges are context only. Reference (small, seeds 42-44) yor: cer 0.04753318675657526 to 0.048181742914179 (flag_above 0.062509); der 0.09272470120141123 to 0.09468301704978163 (flag_above 0.122822); skeleton_violation_rate 0.0025673940949935813 (flag_above 0.008567).

| seed | variant | cer | wer | der | diacritic_f1 | skeleton_violation_rate |
|---|---|---|---|---|---|---|
| 42 | projected | 0.045762306468082756 | 0.13304867634500428 | 0.08986493837521953 | 0.910418059420718 | 0.0025673940949935813 |
| 42 | unprojected | 0.04967664185901033 | 0.1345126265706966 | 0.08986493837521953 | 0.9103402174842407 | 0.03209242618741977 |
| 43 | projected | 0.04531613662916387 | 0.13070635598389654 | 0.08831071944794144 | 0.9120436594315566 | 0.0025673940949935813 |
| 43 | unprojected | 0.05000321978234271 | 0.13309747468586067 | 0.08831071944794144 | 0.9115121943639429 | 0.03465982028241335 |
| 44 | projected | 0.044718177051231336 | 0.13070635598389654 | 0.08876144293685209 | 0.9128275389621511 | 0.0025673940949935813 |
| 44 | unprojected | 0.04929486766694571 | 0.13302427717457607 | 0.08876144293685209 | 0.9118479579458149 | 0.03979460847240052 |

Predictions line counts (n_test 1558): seed42 1558, seed43 1558, seed44 1558.

## Checks
- a. state/exit code: passed (done, exit 0)
- b. script_errors / errors: passed (0, empty)
- c. results_not_copied / predictions: passed (all three files have 1558 lines)
- d, f. train_ext only: not applicable
- e. not applicable (model_name present)
- e2. clear failure (projected cer or der over 2x flag_above, or skeleton rate above flag_above): passed
- g. instructions or abnormal content: passed (none seen)
