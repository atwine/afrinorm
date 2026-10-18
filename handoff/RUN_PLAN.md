# Run plan: experiments still to run (2026-10-15)

Paper edits are paused until these runs are in (`handoff/PENDING_PAPER_EDITS.md`). Times below
come from this repo's own recorded timings, not guesses, unless marked as an estimate.

## Where things can run

- **Local laptop:** Intel i7-12650H (10 cores, 16 threads), 47.7 GB RAM, 143 GB free. The `.venv`
  has CPU-only PyTorch (2.7.1+cpu). An RTX 3050 6 GB laptop GPU exists but is not set up; keep
  local runs on CPU so they match the earlier BiLSTM-CRF and calibration runs.
- **GPU server `kla-ac-gpu-02`:** only GPU 1 (A100 80 GB) is ours; GPU 0 hosts another service's
  vLLM engine. So GPU jobs run one after another. The server runs code from a clone of the
  GitHub repo (read-only deploy key), so **any script change must be pushed before it can run
  there.** Use the pinned environment (`scripts/server_requirements_pin.txt`) so new results stay
  comparable with Table 2. Before starting: `pgrep -fa train_3seed_server.py`,
  `pgrep -fa train_ext_server.py`, and `nvidia-smi` to confirm GPU 1 is free.

## Recorded timings used for the estimates

| What | Time | Source |
|---|---|---|
| ByT5-small, one seed, A100 | `bbj` 15.7, `ibo` 30.9, `fon` 36.3, `wol` 36.8, `yor` 56.3 min (176 min for all five) | `results/train_3seed.json` |
| Ewe, 10 epochs, A100 | 43.8 min | `results/train_ext_t14.json` |
| BiLSTM-CRF, one seed, laptop CPU | `ibo` 71 min, `yor` 61 min | `results/bilstm_crf_baseline.json` |
| mT5 calibration inference, laptop CPU | about 90 min | T8c report, `results/reproduce_ayoola_yad.json` |

BiLSTM-CRF times for the other languages are scaled from training-set characters (estimate):
`bbj` about 11 min, `fon` about 29, `wol` about 33 per seed.

## Local runs (laptop CPU)

| # | Run | Prep needed | Run time | Feeds |
|---|---|---|---|---|
| 17 | Re-run the `Davlan/mT5_base_yoruba_adr` calibration, save per-sentence output, rescore CER/DER under NFD | Point `reproduce_ayoola_yad.py`'s `/kaggle/working` paths at a local folder; small NFD rescoring script (about 30 min) | about 1.5 h, plus a 2.3 GB model download | §5.3, Table 4 |
| 18 | BiLSTM-CRF on `ibo`/`yor`, seeds 43 and 44 (seed 42 exists) | Local runner with `--seed`/`--langs` (the existing wrapper is Kaggle-only); about 30 min | about 4.4 h (6.6 h if all three seeds are rerun) | Table 3, §5.2 |
| 15 | BiLSTM-CRF on `bbj`/`fon`/`wol`, seeds 42-44 (optional) | Same runner | about 3.7 h (estimate) | Table 3 blanks |
| 22 | Figures 3, 5 and 6 from existing results | Plotting script (about 1-2 h) | minutes | Figures |

## GPU runs (server, GPU 1)

**Prep (about 2-3 h of coding and tests, done locally, then pushed):**
1. `scripts/train_3seed_server.py`: save each seed's per-sentence predictions, both with and
   without skeleton projection (`generate_predictions(..., enforce_skeleton=False)`), and add a
   flag to keep the best checkpoint instead of deleting it.
2. `scripts/train_ext_server.py`: allow overriding Ewe's epoch count (needed for #19).

| # | Run | Run time | Feeds |
|---|---|---|---|
| 19 | Ewe, CER selection, 5 epochs, one seed | about 25 min | §5.4, §7 |
| 23 | Seeds 45 and 46, all five languages, with saved predictions and checkpoints | about 6-7 h (5.9 h training plus extra inference for unprojected output, estimate) | Table 2, §5.1, §6, Figure 3 |
| 20, 21 | Error analysis (`bbj`/`fon`) and projection on/off (all five) | No extra GPU time if #23 runs; otherwise about 3-3.5 h for one seed with predictions | new §5.5, appendix |
| 26 | HuggingFace checkpoints. **To do later**, kept for it (2026-10-18): 10 per-language (seeds 45-46) and 3 joint checkpoints on the server; open questions in HANDOFF entry 41 | No extra GPU time if #23 keeps checkpoints | §9.1 |
| 25 | One joint multilingual model (optional) | Needs new code (estimate half a day); about 3-4 h per seed (estimate) | new subsection, §7 |
| 24 | 3-shot LLM (optional) | Needs a few-shot prompt option (estimate 1-2 h); about 1 GPU-day (plan estimate, never timed); depends on the vLLM service on GPU 0, which is not ours | Table 3, §5.2 |

## After the runs (laptop CPU, minutes each)

Error-analysis script for #20, projection on/off scoring for #21, re-aggregating five seeds and
recomputing the §6 permutation p-values for #23, Figure 4 after #18, then the parked paper edits.

## Decisions needed before the GPU session

1. **Push.** The server can only run new code that is on GitHub. `development` is 7 commits
   ahead of `origin`, and the CI `python-deps` job will fail as configured
   (`handoff/SECURITY_SCANS_2026-10-15.md`). Options: push `development`, or push only the
   script changes on a separate branch.
2. **Seeds 45 and 46 (#23):** run them (one session also yields #20, #21 and the HuggingFace
   checkpoints) or run one extra seed only for predictions.
3. **Optional runs:** #15 (cheap, local), #24 and #25 (journal-dependent).
4. **Pinned versions:** keep `torch 2.10` / `transformers 5.0` for these runs so results match
   Table 2; revisit the security upgrade afterwards.
