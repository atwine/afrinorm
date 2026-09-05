# T1 — Add missing citation (Chen et al. 2024) to the complexity-profiling section

**Difficulty:** trivial. **Needs GPU/Kaggle/API:** no. **Files touched:** `docs/design.html` only.

## Background

`docs/design.html` Section 9 (the audit findings) flags a real gap, currently unfixed:

> Cohen et al. (2026) is the right complexity framework, but Chen et al. (2024) already
> proposed diacritic-complexity metrics and validated them on 36 African languages while
> studying diacritization jointly with machine translation — not currently in Section 9's
> source list.

Find this exact finding in `docs/design.html` (search for `"One relevant paper missing"`).

## What to do

1. Find the citation list this finding refers to (Section 9's sources — search for the other
   Consensus-linked citations near the top/bottom of `docs/design.html`, e.g. the existing
   `Cohen et al., 2026` link near the bottom of the file, to see the exact `<a>` tag format
   used for every other citation in this file).
2. Add a citation for Chen et al. (2024) in the same format and in the same list, right next to
   the Cohen et al. (2026) citation since they're the same topic. You'll need to find the real
   paper — it's described as proposing diacritic-complexity metrics validated on 36 African
   languages while studying diacritization jointly with machine translation. Use whatever
   search tool you have to confirm the real title/authors/year/link before citing it — don't
   invent a citation.
3. Mark the finding at line ~432 (search `"One relevant paper missing"`) as resolved, matching
   the style already used elsewhere in this file for resolved findings — e.g. look at how the
   `<span class="sev">done</span>` findings near the top of the audit section are marked, and
   apply the same `<s>...</s>` / `<b>Done</b>` pattern other resolved items in this file use.

## Done means

- The new citation appears in the same list/format as the other Consensus citations in this
  file.
- The finding itself is marked resolved in the text, not just fixed silently elsewhere.
- `docs/design.html`'s HTML tags stay balanced (no dangling `<div>`/`<p>`/`<a>` left open) —
  a broken tag anywhere in this file can visually break sections far below your edit.
- No other file needs to change for this task.
