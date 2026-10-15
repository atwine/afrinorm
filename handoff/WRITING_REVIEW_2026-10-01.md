# Writing review notes, 1 October 2026

Status: notes only. No existing file in this repository was changed. This file is new and not committed.
Delete it or move it into `handoff/tasks/` when you pick the items up.

## Where this came from

Two tests of a paper-writing skill used this repository as the test bed. In each, a session with no
prior context read the repository and wrote an abstract and an introduction for `PAPER_DRAFT.md`.
The second test followed the skill's "source of truth" rule: results files first, then the README and
code, then plans. Every claim was tied to a file and line. The items below are what that check found
or could not settle. They are for the author to decide when working on this paper.

## Errors and unsupported statements in `PAPER_DRAFT.md`

1. **Bambara DER is misreported** (lines 493 to 494). The text says DER "remained at or near 1.0" for
   Bambara and Twi. `results/train_ext.json` records Bambara DER as 0.0 before and after training,
   because 86% of its test sentences carry no diacritics, so leaving the input unchanged is almost
   always correct. Twi is 1.0. The sentence needs correcting.
2. **"Missing diacritics measurably degrade every one of those tasks"** (lines 57 to 58). The
   repository holds no measurement. The cited Hausa paper concerns homographs, and the Jimoh citation
   names an obstacle for Yorùbá. The claim is wider than either source.
3. **"The majority of African-language digital text in the wild"** lacks diacritics (lines 54 to 57).
   No measurement exists in the repository. The repository's own data show mixed cases (Ewe 63%
   diacritized, Bambara 14%, Twi 0.1%, AfriADR 100% by construction).
4. **"Translation, search, sentiment analysis and speech synthesis depend on" diacritics** (lines
   55 to 58) is asserted without evidence.
5. **"Four Yorùbá systems sharing no codebase"** (lines 66 to 69 and 105 to 114). Lines 107 to 108 say
   the 2024 YAD system is the successor of Orife (2018) and was built on the same lineage, so two of
   the four are related. A reviewer may challenge "share no code".
6. **"Cohen and Pinter not applied to African languages"** (lines 134 to 136) is an absence claim. The
   repository records no literature search. Either run one or drop "to our knowledge" and the claim.
7. **Availability wording in the abstract** ("Code, configurations, and every result ... are released").
   The repository is private (lines 682 to 683) and the README says no checkpoint is published. State
   availability as it is on the submission date.
8. **The complexity analysis ran after the results** (PAPER_OUTLINE.md line 199, PAPER_DRAFT.md Section 6).
   Any summary that says difficulty was predicted before training is wrong. The outline still
   describes the original plan, which invites that mistake.
9. **The Ewe gain cannot be attributed** (lines 480 to 490). Checkpoint selection and the epoch budget
   changed together, and the run is a single seed. The abstract should say only that DER fell from
   1.0 to 0.634 in one seed.

## Checks that could not be completed

10. **p = 0.13 was not recomputed from code.** The environment lacked `jiwer`. The value agrees with an
    exact permutation test for n = 5 by hand, and rho = 0.8 was checked by hand from Tables 2 and 5.
11. **Citations to the literature were not opened.** Statements about Stankevičius, Coto-Solano, Malik,
    Cohen and Pinter, Jimoh, Orife, YAD, Ayoola and Olukanmi, Malema and Abubakar rest on the draft's
    Related Work only.
12. **Reference list problems.** Several entries carry "and others" in place of authors (Coto-Solano,
    Jimoh, Ogheneruemu, Nekoto, Olawole, Reasat). Malema lacks page numbers. The Stankevičius
    diacritics are garbled in BibTeX.
13. **Imam et al. (2025)** appears only in `PAPER_OUTLINE.md` (lines 130 and 275), not in the draft's
    reference list.
14. **Two details differed between the first test and the draft.** The first test cited YAD as "Alabi et
    al., 2024" where the draft says Olawole et al., and gave Coto-Solano as 2025 where the draft says
    2026. The draft's bibliography is the authority here, but confirm the real publication details
    against the DOIs.

## Suggestions for the abstract (not yet applied anywhere)

- Keep the Llama result with its caveat: its DER is an upper bound because the model rewrites base
  letters in 57 to 83% of sentences (Section 4.3).
- Add one sentence on what the numbers mean, for example that a small purpose-built model beats a
  zero-shot model of far greater size by about an order of magnitude on this benchmark.
- Include the gap as the introduction states it: a reusable implementation, coverage beyond five
  languages, and one shared evaluation protocol.

## Questions to ask when work on this paper resumes

1. Keep "most African-language digital text" in the abstract, or soften it to "much", or cite a source?
2. Keep "to our knowledge" in the gap sentence, or run a literature search first?
3. Should the abstract say where the code is available, given the repository is private today?

## Reference copies of the second test's output

The skill repository (https://github.com/atwine/paper-writing-skill) holds the rules. The abstract and
introduction the second test produced are not stored there. Ask for them again, or rerun the test, if
you want to compare.
