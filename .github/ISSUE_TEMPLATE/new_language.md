---
name: New language request
about: Propose adding a language to AfriNorm
title: "Add support for: "
labels: new-language
---

**Language and script**
(e.g. Twi, Latin script with tone marks)

**Where does the aligned corpus come from?**
(text ↔ correctly diacritized target — a source_corpus AfriNorm already supports
[`afriadr`, `mafand_mt`, `bloom_library`, `african_storybook`], or something new)

**Roughly how much data?**
(Phase 0's own results show data volume matters a lot for this task — see
PHASE1_SMOKE_TEST.md — so this shapes what's realistic)

**Are you able to contribute the config yourself?**
See [Plugging in → Add a new language](../../README.md#plugging-in) in the README — it's a
YAML file plus deriving the diacritic inventory from real data, not new code. Happy to help
if you want to open the PR yourself rather than just requesting it.
