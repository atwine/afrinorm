# AfriNorm paper — outline

**Target venue:** AfricaNLP workshop (ACL-affiliated) + arXiv preprint, per `docs/design.html`
Section 6. Precedent: YAD appeared at AfricaNLP/ICLR 2024; a Whisper-PEFT African-ASR paper
appeared at AfricaNLP 2026. Realistic, appropriately-scoped target.

**Scope decision (2026-09-15, explicit):** one paper, not two. Every finding below — including
the zero-shot-LLM comparison and the data-availability audit — is a section/table in this one
paper, not a seed for separate publication.

**Positioning, read before drafting Related Work:** build and publish independently (don't
silently reuse Masakhane's benchmark as if it were novel), but cite AfroBench/AfriADR/MAFAND-MT
prominently and credit Masakhane's own participatory methodology (Nekoto et al., 2020) —
"built on top of, gave back to," not "built a rival benchmark." Consider a PR to
`masakhane-io` extending AfriADR with the new languages as the collaboration signal, timed
around submission (`docs/design.html` Section 6 has the full reasoning and citations).

---

## Working title (pick one, or riff)

1. "AfriNorm: A Reusable, Config-Driven Toolkit for Diacritic Restoration in African Languages"
2. "One System, Not One Model Per Language: Byte-Level Diacritic Restoration as Shared
   Infrastructure for African Languages"
3. "AfriNorm: Packaging Byte-Level Diacritic Restoration as Reusable Infrastructure"

(1) is safest/clearest for a workshop audience. (2) leans into the actual thesis (fragmentation,
not difficulty) more directly — stronger if reviewers know the space already.

---

## Abstract (draft after everything else — write last)

~150-200 words. Must state, in order: the problem (diacritics carry meaning, most digital text
lacks them), the actual gap (not difficulty — fragmentation; every language gets a bespoke
system), the contribution (a reusable package, not a new model or benchmark), the headline
result (final DER ranking + the Ewe extension), one honest limitation (the Bambara/Twi
data-availability finding, or the n=5 complexity-correlation caveat).

---

## 1. Introduction

**Source material:** `docs/design.html` Section 1 ("The problem") is close to final prose
already — the Yorùbá example sentence pair, the Hausa homograph citation (Abubakar et al.,
2024), the Jimoh et al. (2025) "diacritic dependency" citation are all ready to reuse.

- Open with the concrete example: `"Sugbon sibesibe, Mama o gbagbo"` vs.
  `"Ṣùgbọ́n síbẹ̀síbẹ̀, Màmá ò gbàgbọ́"` — different sentences to a reader, identical to a
  keyboard without diacritic support.
- State the downstream cost: translation, TTS, disambiguation all degrade without diacritics
  (cite Jimoh et al., 2025).
- **The actual thesis, stated directly and early**: this is not an unsolved technical problem —
  it's solved, repeatedly, per-language, from scratch, with nothing shared. State the Yorùbá
  count (4 independent systems, no shared codebase) as the single most concrete piece of
  evidence, right in the introduction, not buried in related work.
- End with the 3 contributions, numbered, each one sentence (expand in Section 3/6):
  1. A reusable, config-driven package.
  2. Real coverage past AfriADR's 5 languages (Ewe; documented why Bambara/Twi don't extend
     yet).
  3. A methodology contribution: complexity profiling applied to explain per-language
     performance.

---

## 2. Related Work

**Source material:** `docs/design.html` Section 2 is nearly a complete draft already — reuse
directly, tighten prose, add the actual citation list (Section 9 has the source links; convert
Consensus URLs to proper BibTeX entries before submission).

- **The benchmark**: AfriADR (Masakhane/AfroBench), 5 languages, built by stripping AfriADR
  from MAFAND-MT. State plainly: it's an eval set, not a deployable tool, and it stops at 5
  languages — the gap this paper fills, not a benchmark this paper competes with.
- **Bespoke single-language systems**: Yorùbá (4 systems — 2018 seq2seq, YAD/2024, LSTM+syllable,
  the 2026 GPT-5.2/Gemini comparison), Northern Sotho (Malema et al., 2022, rule-based),
  Hausa (Abubakar et al., 2024, ASR-integrated). None share code, harness, or protocol.
- **The architecture already has evidence, just not applied at scale here**: Stankevičius et al.
  (2022) — one ByT5 across 12 unrelated languages, >76% accuracy on unseen words. Coto-Solano
  et al. (2025) — byte-level wins under real low-resource data budgets (~10k words), massively
  multilingual models do worse. Koshur Diacritizer (2026) — the exact recipe, applied once more,
  still not packaged.
- **The prioritization theory nobody applied here**: Cohen & Pinter (2026), corpus-level
  information-theoretic complexity, predicts restoration difficulty across 15 languages.
- **Explicit positioning paragraph** (the "honesty check" callout in design.html): diacritic
  restoration isn't novel, ByT5 isn't novel, AfriADR isn't novel. The claim: first open,
  reusable, multi-language, config-extensible *package* for this task, evaluated against the
  existing benchmark and extended past it.

---

## 3. System Design

**Source material:** `docs/design.html` Section 4 (architecture rationale), plus the actual
`src/afrinorm/` code as ground truth for anything the design doc doesn't cover.

- **Byte-level ByT5**, not subword: three converging reasons already written in design.html
  Section 4 — no vocabulary/tokenizer work needed per new script or diacritic set (this is the
  literal mechanism that makes "add a language via config" true, tie this explicitly to
  Contribution 1).
- **Config-driven language definition**: `configs/languages/*.yaml` — diacritic inventory,
  script, eval metrics, source corpus, declared not coded. Show one real config as a figure
  (e.g. `bbj.yaml` or `bam.yaml` — the latter is a good example since it's real but currently
  held back, which itself is worth a sentence: "the config exists; only the training run is
  gated on a data-licensing question").
- **Two hard-engineered constraints, not hoped-for behavior** (this is a real strength, lean
  into it): skeleton-preserving projection at inference (model may only add/remove/change
  diacritic marks, never alter base letters — cite Malik et al.'s Kashmiri work for the
  precedent), and Unicode NFC normalization before training (cite Reasat et al., 2023 for the
  Indic-script precedent of the same NFC/NFD ambiguity).
- **The data-loader abstraction, proven not claimed**: `load_split(lang, split)` — the same
  shape for AfriADR (`afrinorm.data.afriadr`) and MAFAND-MT (`afrinorm.data.mafand_mt`,
  including this project's own `strip_diacritics`, since MAFAND-MT needed synthesizing rather
  than AfriADR's already-stripped pairs). **State directly: swapping data sources required zero
  changes to training/eval code** — this is the load-bearing evidence for Contribution 1, cite
  T10's own finding explicitly.

---

## 4. Experimental Setup

**Source material:** `results/README.md`, `handoff/TASKS.md`'s T9 row, `src/afrinorm/eval/metrics.py`.

- **Benchmark**: AfriADR, 5 languages (Ghomálá'/`bbj`, Fon/`fon`, Igbo/`ibo`, Wolof/`wol`,
  Yorùbá/`yor`), real train/val/test sizes (pull exact counts from `results/train_3seed.json`'s
  `n_train`/`n_validation`/`n_test` per language — already committed, just transcribe).
- **Model**: ByT5-small (300M params), 5 epochs, `google/byt5-small` checkpoint.
- **Metrics, and why so many**: CER, WER, DER, WDER, BLEU, ChrF, diacritic precision/recall/F1.
  State the actual motivating problem directly: "current papers mix WER, CER, DER, WDER, BLEU
  and ChrF inconsistently" (cite Imam et al., 2025) — this project's harness computes all of
  them from one shared alignment pass specifically so results are comparable across the
  literature's inconsistent conventions, not just internally consistent.
- **3-seed protocol + real checkpoint selection**: seeds 42/43/44, `metric_for_best_model="cer"`
  (not validation loss) — state the actual reason: loss and diacritic quality can diverge on an
  imbalanced byte-level vocabulary where base letters are almost always right and only the
  diacritic marks are hard. Report mean ± sample-stdev, not a single run — this is itself a
  methodological point worth a sentence: single-seed numbers in this literature (per Related
  Work) are common and this paper explicitly avoids that.

---

## 5. Results

**Source material:** `results/train_3seed.json`, `results/train_ext_t14.json`,
`results/bilstm_crf_baseline.json`, `results/zeroshot_llm/*.json`,
`results/reproduce_ayoola_yad.json` — all real, all committed, all ready to transcribe into
tables.

### Table 1 — Main result: 5-language DER, mean ± std across 3 seeds

| Language | Train (n) | DER (mean ± std) |
|---|---|---|
| `ibo` | 6,998 | 0.0596 ± 0.0015 |
| `wol` | 3,360 | 0.0852 ± 0.0029 |
| `yor` | 6,644 | 0.0938 ± 0.0010 |
| `fon` | 2,637 | 0.330 ± 0.004 |
| `bbj` | 2,232 | 0.389 ± 0.003 |

Worth a sentence: `wol`/`yor` swapped positions relative to this project's own earlier
single-seed numbers — a real, evidenced example of why single-seed results in this space
(Related Work) shouldn't be trusted at face value.

### Table 2 — Baseline comparison

BiLSTM-CRF (`ibo`/`yor` only — near-ties the fine-tuned model on `ibo`, 0.065 vs. 0.060, a
genuinely interesting result worth a sentence: a simple character-tagging baseline almost
matches a 300M-param model on the easiest language) vs. zero-shot Llama 3.3 (loses decisively
everywhere, DER 0.39-0.89) vs. AfriNorm's fine-tuned numbers.

### Table 3 — Calibration check

Ayoola et al. (2026) reproduction: 4/6 metrics within ±10% of published numbers; CER/DER
diverge, matching that field's own documented lack of a standardized DER definition (the same
motivating problem from Section 4). This table's job is to establish the harness is trustworthy
before Table 1's numbers are asked to stand on their own.

### 5.1 Language extension (Contribution 2)

- **Ewe**: DER 1.0 → 0.634 (T14, CER-based selection + justified 10-epoch budget). Real,
  substantial, not saturated — say so plainly, don't oversell it as solved.
- **Bambara/Twi — the honest negative finding, stated as a real result, not an excuse**:
  MAFAND-MT's real text for these two languages is 86%/99.9% already-undiacritized in practice
  — a data-availability limitation, not a pipeline failure. This is worth its own short
  subsection, not a footnote: it's evidence *for* the paper's own fragmentation thesis (a
  plausible-looking corpus doesn't guarantee real training signal), and the
  `fraction_with_diacritics` audit methodology used to find this is itself a small, reusable
  contribution worth naming.

---

## 6. Complexity Profiling (Contribution 3)

**Source material:** `COMPLEXITY_PROFILE.md` — already written, just needs the "Honesty note"
folded into careful academic phrasing rather than dropped.

- Apply Cohen & Pinter's (2026) framework to the 5 AfriADR languages: Rune Surprisal, Diacritic
  Token Surprisal, Diacritic Structural Surprisal, Diacritic Density.
- **State the honesty caveat directly and early in this section, not as a disclaimer at the
  end**: the original plan was a blind, pre-registered prediction; it ran retrospectively
  instead (training came first, driven by the more urgent decoding-bug investigation). Frame
  this as what it is — a retrospective consistency check, not a validated prediction — and
  point to Issue #12 (pre-registered application to future languages) as explicit future work.
- Report the real correlation: Diacritic Structural Surprisal correlates most with final DER
  (Spearman r=+0.60 of the 4 metrics tested), matching Cohen & Pinter's own finding for
  multi-diacritic scripts. `bbj` has the most distinct diacritic-marked letter forms (194) and
  the smallest corpus — state this as a real, evidence-backed hypothesis for its weak result,
  explicitly flagged as n=5 (too small to be statistically decisive alone).

---

## 7. Discussion

- **What "config-driven" bought in practice, not just in theory**: the AfriADR→MAFAND-MT swap
  required zero core-pipeline code changes — cite this as the direct empirical test of
  Contribution 1's claim, not an assertion.
- **A methodology point worth surfacing**: getting a *trustworthy* 3-seed result at real
  training scale surfaced real infrastructure bugs invisible at smaller scale (checkpoint
  selection silently truncated to ~21 bytes; a tokenizer performance bug; precision/NaN issues;
  an unsanitized padding sentinel) — optional, but a short paragraph on "reproducibility
  requires testing at the scale you actually report results at" is a legitimate, citable point
  for a systems paper, not just an engineering aside. Keep this brief (a paragraph, not a
  section) — it supports Contribution 1, it isn't itself a contribution.
- **Limitations** (be exhaustive and honest here — this is what separates a workshop-accepted
  systems paper from an overclaiming one):
  - Automatic-metric numbers against a *synthetic* benchmark (diacritics mechanically stripped
    from already-clean text) — not validated against real, naturally-undiacritized user text.
  - DER has no single standardized definition across this literature (Section 5's Table 3) —
    numbers are internally consistent, not universally comparable.
  - Complexity-profiling correlation is n=5, retrospective, not decisive (Section 6).
  - One model per language, not a joint multilingual model — `docs/design.html`'s own
    suggestion box flags this as the actual test of the "one system" claim, not yet done; name
    it as future work if not pursuing it before submission.
  - Bambara/Twi extension blocked on data availability/licensing, not attempted at all for Twi.

---

## 8. Conclusion

Restate the 3 contributions with their strongest evidence each: the package (proven
config-swap), the coverage (5+1 languages, honest reporting of what didn't extend), the
methodology (complexity profiling, honestly caveated). One forward-looking sentence: `pip
install afrinorm`, HF model/dataset cards to follow (Phase 3/T11), not yet released as of this
writing.

---

## 9. Reproducibility / Availability

- GitHub: `github.com/atwine/afrinorm` (state private/public status as of submission).
- All results in this paper are committed, versioned JSON — cite `results/` directly, not just
  "available upon request."
- Citation guidance: tracked separately as Issue #14 (a `CITATION.cff` file, due before
  release, not before submission).

---

## References to compile before submission

Every citation above already has a source link somewhere in `docs/design.html` (mostly
Consensus URLs). Before drafting for real: pull each into a proper BibTeX entry. Known citations
needed (non-exhaustive, cross-check against `docs/design.html` Section 9 "Sources"):

- Jimoh et al. (2025) — Yorùbá "diacritic dependency"
- Abubakar et al. (2024) — Hausa diacritic-aware ASR
- Ojo et al. (2023/2025) — AfroBench
- Malema et al. (2022) — Northern Sotho rule-based
- Ayoola & Olukanmi (2026) — GPT-5.2/Gemini comparison, YAD
- Alabi et al. (2024) — YAD, AfricaNLP/ICLR
- Stankevičius et al. (2022) — 12-language ByT5
- Coto-Solano et al. (2025) — Bribri/Cook Islands Māori
- Koshur Diacritizer (2026) — Kashmiri
- Cohen & Pinter (2026) — complexity framework
- Malik et al. (2026) — Kashmiri skeleton-preserving inference
- Reasat et al. (2023) — Indic NFC/NFD ambiguity
- Imam et al. (2025) — inconsistent ASR/restoration metrics
- Nekoto et al. (2020) — Masakhane participatory methodology
- Siminyu et al. (2023) — African-NLP ecosystem stakeholder study
- Sukairaj Hafiz et al. (2026) — AfricaNLP 2026 precedent

---

## Suggested drafting order

Not top-to-bottom. Fastest path to a full draft, given what's already real:

1. **Section 5 (Results) first** — it's almost pure transcription from committed JSON files.
2. **Section 4 (Setup)** — same, mostly transcription.
3. **Section 6 (Complexity)** — `COMPLEXITY_PROFILE.md` is already close to final prose.
4. **Section 3 (System Design)** — mostly transcription from `docs/design.html` Section 4.
5. **Section 2 (Related Work)** — `docs/design.html` Section 2 is close to a full draft already.
6. **Section 1 (Introduction)** — write after 2, so the contributions list matches what's
   actually been shown, not just planned.
7. **Section 7 (Discussion/Limitations)** — write last except abstract; needs the full picture.
8. **Abstract** — genuinely last.
