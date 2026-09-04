# AfriNorm — project audit and proposed updates

*Independent audit of the idea, the plan, the literature grounding, and everything built so far,
against the standard of "publishable, with impact." Written 2026-09-03, at the end of Phase 1.
Companion HTML version: `docs/proposed-updates.html`.*

---

## Verdict: 51 / 100 today — a strong build on top of results that are not yet publishable

| Dimension | Weight | Score | Why |
|---|---|---|---|
| Idea and positioning | 15% | 78 | Real gap, honestly scoped ("infrastructure, not a new model"), right venue (AfricaNLP). Loses points for a claim the build doesn't yet back (one system vs. five models). |
| Literature grounding | 15% | 60 | v4 design doc cites the right core papers. Misses two directly relevant ones (Chen et al. 2024 on 36 African languages; Toyin et al. 2025 which contradicts the "small model beats LLMs" slide), and never reproduced a published number. |
| Engineering and process | 20% | 82 | Validation-first, real bugs caught and fixed, tests, reviews, handoff log, credential hygiene, honest corrections in writing. This is the strongest part of the project. |
| Scientific validity of current results | 30% | 25 | A decoding setting very likely corrupts every reported number; the core "skeleton-preserving" constraint was promised but never implemented; the headline metric cannot see false positives; no baselines; single seed. |
| Publication readiness | 20% | 30 | No comparison point, no human evaluation, no statistical reporting, no released models/cards. |
| **Weighted total** | | **51** | Below ~50 would mean the idea itself is weak. It isn't — the *results layer* is. Every critical finding below is fixable in days, not months. |

**Projected score if the first five items in the roadmap land: ~72. If all nine land: ~80–85**, which is
a solid AfricaNLP workshop paper with a real, reusable release behind it.

---

## What was audited

1. The ideation trail: `v1-ten-ideas` → `v2-refined` → `v3-two-ideas-one-engine` → `v4-afrinorm-deep-dive`
   (= `docs/design.html`), plus the two Consensus research exports that fed them.
2. The plan in `design.html` §3–§8 (contributions, methodology, datasets, publication, phases, risks).
3. Everything built: `src/afrinorm` (metrics, config, data, ByT5 training), `scripts/`, `tests/`,
   `VALIDATION.md`, `PHASE1_SMOKE_TEST.md`, `PHASE1_TRAINING_RESULTS.md`, `CHANGELOG.md`, the handoff log,
   the real Kaggle results (all 5 languages, plus the `yor` fix and the in-flight `fon` fix).
4. A fresh Consensus literature pass (7 searches) to test the design doc's claims against what is published.
5. Two direct code checks run for this audit (results quoted below, reproducible from the repo).

### What the project already got right (keep doing this)

- **Validate before trusting.** Phase 0 proved the harness on real data before any model; the smoke test
  proved the pipeline before spending GPU budget. Both caught real bugs.
- **The correction trail is a publishable asset.** "More data → better" was proposed, then withdrawn; the
  case-artifact hypothesis was proposed, measured on 10 sentences, then on 3,058, then downgraded in every
  document it had appeared in. Reviewers reward this. Keep it in the paper's limitations/analysis.
- **Bugs caught and fixed, with evidence:** WDER per-sentence counting; `zip()` silent truncation; config
  type validation; NBSP/ellipsis encoding inconsistencies *in the benchmark itself* (a real AfriADR
  data-quality finding worth reporting upstream); Kaggle pagination; P100 silent failure; the misleading
  single-metric smoke-test check; checkpoint disk exhaustion; batch-16 OOM; and the `max_length`
  truncation (52% → 3% of `yor` outputs, DER 0.68 → 0.53).
- **Engineering hygiene:** 35 tests, ruff-clean, code review before promotion, append-only handoff log,
  credentials kept out of the repo with a safety net, community docs (CONTRIBUTING, templates, CITATION).

---

## Findings — ordered by how much they threaten publishability

Severity: **Critical** = the reported numbers cannot be trusted or defended until fixed.
**Major** = a reviewer will reject or demand revision. **Minor** = polish.

### C1 · `no_repeat_ngram_size=3` at *byte* level is very likely corrupting every result — Critical

`generate_predictions()` in `src/afrinorm/models/byt5.py` forbids the decoder from ever emitting the
same 3-byte sequence twice in one sentence. That guard was added during the smoke test to stop an
*undertrained* model from looping (`PHASE1_SMOKE_TEST.md`). But ByT5 tokens are bytes, and real
sentences repeat 3-byte sequences constantly — `" a "`, `"ti "`, and every second occurrence of a
diacritized vowel (`ọ̀` is 5 bytes in UTF-8; `ọ̀rọ̀` repeats it).

Measured for this audit on the real AfriADR test references:

| Language | References containing at least one repeated byte trigram |
|---|---|
| bbj | 97.9% (1,430) |
| fon | 98.4% (1,579) |
| ibo | 88.7% (1,500) |
| wol | 91.7% (1,500) |
| yor | 97.8% (1,558) |

So for ~90–98% of test sentences the decoder is *forbidden from producing the correct answer* and must
substitute something. Now re-read the sample predictions with that in mind:

- `yor` reference `lọ́wọ́` → model `lọ́wỌ́` — the second `ọ́` is capitalised (`Ọ́` is a different byte
  sequence, so it's allowed).
- `yor` reference `ọ̀rọ̀` → model `Ọ̀rỀ`.  `ìṣẹ̀lẹ̀` → `ìṣẸ̀l`.
- `wol` reference `nguur gi` (second `gi ` in the sentence) → model `nguur ge`; `koppar gi.` → `koppar Gi.`;
  `dayo bi des` → `Dayo be`.

This is one mechanism that plausibly explains, at once: the "random capitalisation" artifact seen in
every run; a large share of the "real divergence" substitutions the case-artifact rescore attributed to
model quality; CER getting *worse than doing nothing* in 4 of 5 languages; and possibly part of the
early truncation (once every allowed continuation is blocked, EOS becomes attractive).

**Not yet proven — that's the point.** It is a hypothesis with strong circumstantial evidence, and it
is cheap to test: reload the saved checkpoints (they're on Kaggle), regenerate with
`no_repeat_ngram_size=0` and a `max_new_tokens` bound instead, and rescore. That is an inference-only
kernel like `scripts/kaggle/rescore/`, ~1 GPU-hour. **Nothing else in this document should be acted on
before this test, because every number may move.** If confirmed, this also retroactively changes the
story in `PHASE1_TRAINING_RESULTS.md`: the model may be considerably better than reported.

### C2 · Skeleton preservation was promised as a hard constraint and never implemented — Critical

`design.html` §4.2: *"engineered as hard constraints rather than hoped-for behaviour… The model must
never alter base letters."* Every language config carries `skeleton_preserving: true`. The training and
inference code never reads that flag. The consequence is visible in the results: `skeleton_violation_rate`
is 90–97% after training, and CER is worse than the no-op baseline for `wol`, `ibo`, `fon`, `bbj`.

A diacritic restorer that makes text *worse by CER than leaving it alone* is not deployable, and a
reviewer who knows the literature will ask why the constraint every comparable system uses is missing:
Koshur Diacritizer ships "skeleton-preserving inference" as a named component
([Malik et al., 2026](https://consensus.app/papers/details/b072f0d3592753658553bc2712f096d1/?utm_source=claude_desktop));
constrained-lattice decoding restricts hypotheses to valid diacritised realisations of the input
([Marew et al., 2026](https://consensus.app/papers/details/0d4378a2ad9f55629e5368eb527f047c/?utm_source=claude_desktop));
TDP adds a penalty layer so only valid diacritic letters can be produced
([Dang et al., 2020](https://consensus.app/papers/details/1789712ce6d15dcba407494ee176fa4a/?utm_source=claude_desktop));
Deep Diacritization classifies over the enumerated valid diacritic combinations per character
([AlKhamissi et al., 2020](https://consensus.app/papers/details/dd1d787f951d5125bd68790f5f2c67cf/?utm_source=claude_desktop)).
Toyin et al. also report that *smaller* models hallucinate on Yorùbá diacritisation
([Toyin et al., 2025](https://consensus.app/papers/details/045f5bd2b05e5aed81eddd548fe79533/?utm_source=claude_desktop)) —
exactly the failure mode an unconstrained 300M byte-level decoder exhibits here.

Two ways to fix, cheapest first:

1. **Projection at inference (days):** align the model's output to the input on base letters (the harness
   already does this alignment with `SequenceMatcher`); keep the model's diacritics only where base
   letters align, fall back to the input character elsewhere. Guarantees CER ≤ no-op CER + diacritic
   errors, and turns `skeleton_violation_rate` into a monitoring number instead of a result.
2. **Reframe as per-character classification (a week):** ByT5/CANINE encoder + a tagging head that
   predicts the diacritic set for each input character. This is how most of the field does it, is
   non-autoregressive (fast), and makes C1 disappear by construction. It is also a clean ablation for
   the paper: seq2seq-with-projection vs. tagger.

### C3 · The headline metric cannot see false positives — Critical

`compute_der` counts errors only at positions where the *reference* carries a diacritic. A hypothesis
that adds diacritics where there should be none is not penalised at all. Verified for this audit:

```
compute_der(["abc"], ["ábć"])  ->  0.0        (CER 0.667)
```

and on a real Yorùbá reference, putting a grave accent on *every* letter scores DER 0.44 — better than
the trained `yor` model's 0.53 — while CER explodes to 1.48. The no-op baseline scoring DER = 1.000
exactly in `VALIDATION.md` is the same property seen from the other side: DER here is a *recall*
measure. Two supporting facts from the literature: Klyshinsky et al. argue accuracy-style metrics must be
replaced with precision and recall for this task because of the class imbalance
([Klyshinsky et al., 2021](https://consensus.app/papers/details/e13ecd5e0abc5a36b9c81e10a8d609f0/?utm_source=claude_desktop)),
and the field's own survey flags that "evaluation metrics needed to be more rigorously defined"
([Asahiah et al., 2017](https://consensus.app/papers/details/bfa8a5a4e9755625a94eaba3c3701783/?utm_source=claude_desktop)).
Also note the definitional mismatch with the paper AfriNorm plans to compare against: Ayoola et al. report
DER 43% alongside WDER 18% for the same system
([Ayoola et al., 2026](https://consensus.app/papers/details/8ac78f257d6a5705a65301699859f1e0/?utm_source=claude_desktop)),
whereas AfriNorm's WDER is consistently *higher* than its DER — the two projects are not computing the
same thing, so the numbers cannot be placed in one table yet.

**Fix:** add diacritic precision, recall and F1 (per mark and overall), keep DER but document its exact
definition in the paper, and report CER alongside as the guard against over-diacritisation. This is a
metrics-module change with unit tests — under a day.

### C4 · No baseline, no reproduced published number — Critical for publication

The design doc's own Phase 0 deliverable was to reproduce a published result (the `mT5_base_yoruba_adr`
scores on YAD) "within a small tolerance before writing a single new line of training code," and Phase 1
was to train BiLSTM-CRF and zero-shot-LLM baselines. None of the three exist. AfroBench's LLM numbers on
AfriADR were never pulled either
([Ojo et al., AfroBench](https://consensus.app/papers/details/597b8fb144f154d09e03710abd7973a5/?utm_source=claude_desktop)).
Today the only reference point for every result is the no-op baseline. For context on what "good" looks
like: Orife's 2018 seq2seq reports DER under 5% on its own Yorùbá set
([Orife, 2018](https://consensus.app/papers/details/f3c073984b545c19a496b1d84893bf2d/?utm_source=claude_desktop));
Ayoola's best system reports CER 34.9% / DER 43.4% on YAD; AfriNorm's `yor` is CER 33.1% / DER 52.6%
on AfriADR — different test sets, different metric definitions, so no conclusion is possible yet. That
is the gap to close.

### M1 · The pitch says "one system", the build is five separate models — Major

Slide 5 and the design thesis: "one system, not one model per language." What was trained: five
independent ByT5 fine-tunes. The config-driven *packaging* is real, but the scientific claim a reviewer
hears is *multilingual*, and that experiment hasn't been run. It is also the most interesting experiment
available: a single ByT5 restored diacritics for 12 languages at once
([Stankevičius et al., 2022](https://consensus.app/papers/details/297e93ba724e5f029fb72fd7d51fc9a8/?utm_source=claude_desktop)),
and multilingual ByT5 beat monolingual ByT5 on a related character task across ~100 languages
([Zhu et al., 2022](https://consensus.app/papers/details/45284cadb7ef5222a468b13c93d9e771/?utm_source=claude_desktop)).
Whether joint training helps the two smallest AfriADR languages (`bbj`, `fon`) is a genuine, publishable
question. **Fix:** train one joint model with a language tag prefix; report joint vs. monolingual per
language. Same data, one extra run.

### M2 · The "small model beats GPT-5.2 / Gemini" slide overstates mixed evidence — Major

Slide 8 rests on one paper where the specialised model won "slightly"
([Ayoola et al., 2026](https://consensus.app/papers/details/8ac78f257d6a5705a65301699859f1e0/?utm_source=claude_desktop)).
A second, independent study on Yorùbá found *many off-the-shelf LLMs outperform specialised diacritisation
models* ([Toyin et al., 2025](https://consensus.app/papers/details/045f5bd2b05e5aed81eddd548fe79533/?utm_source=claude_desktop)).
Present both, and run the zero-shot LLM baseline (C4) so AfriNorm has its own evidence.

### M3 · One seed, no intervals, unjustified hyperparameters — Major

Every reported number is a single run (seed 42). Ayoola et al. ran three full-dataset runs per model.
Learning rate 5e-4 and 5 epochs were never tuned or justified; the Trainer selects the "best" checkpoint
by validation *loss*, not by DER/CER. **Fix:** 3 seeds, mean ± std, `metric_for_best_model` on a real
diacritic metric, and a small LR sweep on one language.

### M4 · Unicode normalisation was a "hard constraint" in the design; the data path doesn't do it — Major

`design.html` §4.2 lists NFC/NFD normalisation before training as a must. `build_dataset` and
`load_split` do no normalisation (verified: no `unicodedata` call in `models/byt5.py` or `data/afriadr.py`);
only the metrics module decomposes to NFD. Phase 0 already found the benchmark itself is inconsistent
(NBSP vs. space, `…` vs. `...`). Normalise at the data layer, once, and say so in the paper — Gorman &
Sproat's position piece makes exactly this case
([Gorman et al., 2024](https://consensus.app/papers/details/9f1fb277c81251abafb11d68e04763af/?utm_source=claude_desktop)).
Reporting the AfriADR encoding inconsistencies upstream to Masakhane is also the collaboration signal the
design doc §6 wanted.

### M5 · Test set used for diagnosis and decisions — Major

The `max_length` decision, the case-artifact rescoring, and the truncation counts were all done on the
*test* split. Each individual step was reasonable, but a reviewer will read "decisions made on test" as
leakage. Redo diagnostics on the validation split; touch test once, at the end, per configuration.

### M6 · Evaluation realism and human validation are absent — Major

AfriADR inputs are synthetic (diacritics stripped from clean text). Real input is partially diacritised,
code-switched, and typo-laden. No native-speaker check exists, although the design doc §8 calls it
"not optional." Náplava et al. hand-checked their Czech errors and found ~44% were not real errors
(plausible variants or corrections of the reference)
([Náplava et al., 2021](https://consensus.app/papers/details/b5ec0fc5b75b59d899702d1ab02e3703/?utm_source=claude_desktop)) —
the same could be true of the 53% DER here. A 100-sentence-per-language error annotation by a speaker
turns "the number" into an analysis section.

### m1 · Reproducibility artefacts — Minor

Results JSONs are not committed systematically (only one partial file); the Kaggle environment is
unpinned; there is no lockfile; models live only on Kaggle (a deliberate interim choice) with no model
cards. A `results/` directory with every run's JSON, a pinned `requirements-kaggle.txt`, and HF model
cards at release time.

### m2 · Contribution 3 (complexity profiling) not started, and one key citation missing — Minor

The pre-registered complexity-vs-accuracy prediction is what the design doc said separates a paper from a
release; it has not been run. Cohen et al.'s framework
([Cohen et al., 2026](https://consensus.app/papers/details/ee93015e43225697a72335ea755c32ca/?utm_source=claude_desktop))
is the right tool, but Chen et al. already proposed diacritic-complexity metrics *and validated them on
36 African languages* while studying diacritisation jointly with MT
([Chen et al., 2024](https://consensus.app/papers/details/6c13590526135d7a81deed66594a9d6e/?utm_source=claude_desktop)) —
that paper is not in the design doc's sources and must be cited and compared against.

### m3 · Data QA — Minor

One `wol` target is 4,196 tokens long (p99 is 432). Run a length/duplication/encoding QA pass and report
what was excluded.

### m4 · Timeline honesty — Minor

The v4 plan compressed the build to one week. Two working days in, Phase 0 and Phase 1 are done and the
infrastructure is solid — the compression held for engineering. It does not hold for baselines, human
evaluation, and the joint-model experiment. Realistic remaining effort to a submittable draft: 1–2 weeks,
plus the native-speaker pass running in parallel.

---

## Literature check: the design doc's claims vs. a fresh search

| Claim in `design.html` | What the fresh search shows | Status |
|---|---|---|
| ByT5 byte-level is the right base for low-resource diacritics | Confirmed again: Stankevičius 2022 (12 langs), Coto-Solano 2025 (fine-tuned char-level best; ~10k words for reliable performance), Fine-Tashkeel 2023 (Arabic SOTA by fine-tuning ByT5) | Holds |
| Skeleton preservation must be a hard constraint | Confirmed as standard practice (Koshur 2026; constrained CTC 2026; TDP 2020; AlKhamissi 2020) | Holds — **but not implemented** |
| Specialised small models beat frontier LLMs | Mixed: Ayoola 2026 says slightly yes; Toyin 2025 says many LLMs win | Needs nuance |
| Complexity metrics predict restoration difficulty | Cohen 2026 (15 langs) *and* Chen 2024 (36 African langs) | Holds — cite Chen too |
| Lead with CER as headline metric | Reasonable, but for *this* task diacritic precision/recall are the missing pieces (Klyshinsky 2021; Asahiah 2017) | Needs extension |
| Evaluation harness as a contribution | Only if definitions are documented and match the comparison papers (they currently don't — C3) | Needs work |
| Native-speaker validation is not optional | Reinforced by Náplava 2021 (44% of "errors" weren't) | Holds — not done |
| "Reliable performance from ~10,000 words" | AfriADR train sets are 2.2k–7k *sentences*, well above that budget | Holds — data volume is not the excuse |

---

## Roadmap to publishable — in order, with what each step buys

| # | Action | Effort | Moves the score to |
|---|---|---|---|
| 1 | Rescore all saved checkpoints with `no_repeat_ngram_size=0` + `max_new_tokens`; if C1 confirms, retrain nothing — just re-report | 1 day, inference only | ~58 |
| 2 | Add diacritic precision / recall / F1 to `metrics.py`; document DER exactly; re-report with CER as guard | 1 day | ~62 |
| 3 | Skeleton-preserving projection at inference (option 1 in C2); keep the tagger reframing as an ablation if time allows | 2 days | ~66 |
| 4 | Baselines: no-op (have), char-level BiLSTM/CNN tagger, one zero-shot LLM, and reproduce Ayoola's YAD number with the harness | 3 days | ~70 |
| 5 | Joint multilingual ByT5 with language tags vs. the five monolingual models | 1 GPU day | ~72 |
| 6 | 3 seeds, mean ± std, best-model selection on a diacritic metric, small LR sweep | 2 GPU days | ~76 |
| 7 | Complexity profiling (Cohen + Chen metrics), written down *before* reading the seed-averaged results | 1 day | ~79 |
| 8 | Native-speaker error annotation, 100 sentences × 5 languages (parallel track) | 1–2 weeks elapsed | ~83 |
| 9 | Release: `results/` JSONs, pinned env, HF model + dataset cards, upstream AfriADR encoding report to Masakhane | 2 days | ~85 |

Items 1–3 change what the current numbers *mean*; do them before presenting the results table to
anyone again. Items 4–7 are what makes it a paper rather than a repo. Items 8–9 are what makes it land.

---

## On the score

Why not lower: the problem is real, the positioning is honest, the infrastructure works on real hardware,
the process caught its own mistakes and wrote them down, and every critical item above is a bounded fix.
Why not higher: today there is no number in this project that can be placed next to a published one and
defended, because of how the decoder was constrained (C1), what the metric can't see (C3), and the
absence of any comparison point (C4). Fix those three and the same repository is a different paper.

*Sources searched via Consensus for this audit (in addition to those already in `design.html` §9):
Toyin et al. 2025; Chen et al. 2024; Marew et al. 2026; Dang et al. 2020; AlKhamissi et al. 2020;
Klyshinsky et al. 2021; Asahiah et al. 2017; Náplava et al. 2021; Gorman et al. 2024; Zhu et al. 2022;
Orife 2018; Fine-Tashkeel (Al-Rfooh et al. 2023).*
