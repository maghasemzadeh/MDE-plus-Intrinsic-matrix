# Pending thesis review updates

Colour legend: green = added, yellow = new words in an edited paragraph,
red highlight (black text, no strike) = removed words and deleted parts,
gray = moved without word changes.
Find every region of an update with `grep -n 'REVIEW R<n>' thesis/tex/*.tex`.

## Finalized — 2026-11-18 — all earlier updates (branch `refactor/final`)

At the author's request, every review mark that was still pending was made final before the last
full read of the thesis: R21, R25 and R26 in chapter 5, R30, R31 and R32 in chapter 3 and the English
abstract, and the gray R7 `edmoved` wrapper of §5.2.2. New text kept, deleted text and the old
`tab:hypothesis_verdicts_old` table dropped, `% REVIEW` lines removed. The source text before these
updates is in git history (R26: 1f2833a; R30–R32: b9c7246). The macros in `tex/commands.tex` stay.

## Finalized — 2026-11-19 — R33, R35–R40, R42, R45 (author's request)

At the author's request every pending review mark was made final, R42 (confidence-interval wording) and R45 (Figure 3.2 removed) last: new and replacement
text kept, deleted text, rows and list blocks dropped (abstracts, keywords, acknowledgement, chapters 1–5).
Their `% REVIEW` comment lines had already been removed. Pre-finalize copies of the sources were saved in the
session scratchpad; git history (last commit 7d5409a plus the working tree) holds the earlier text.


## R46 — 2026-12-03 — «بدحال» as the single Persian term for ill-posed (pending)

Author's request: every Persian rendering of "ill-posed" becomes «بدحال» (chapter 2 already used it).

- `tex/chapter3.tex` — focal-jitter paragraph (~l.374): edited, `\edrep{بدساخت}{بدحال}`.
- `tex/chapter4.tex` — single-image analysis paragraph (~l.619): edited, `\edrep{بدساختی}{بدحالی}`.
- `tex/chapter5.tex` — table cell on the exact transform (~l.157): edited, `\edrep{بدساخت}{بدحال}`.
- Unmarked (cannot carry inline markup), to restore on revert: `tex/words.tex` `IllPosed` entry and the two
  glossary rows in `tex/glossaries-settings.tex` (بدساخت → بدحال); `table.md` line 45 (بدوضعیت → بدحال).

## R47 — 2026-12-03 — new subsection «تحلیل موارد ناموفق» (failure analysis), post-defense item D1 (pending)

Author's request: a failure-analysis section on the places where the model did not get good results (the two
failing test sets) with probable causes. This brings DIODE indoor and Middlebury back into the thesis, in this
subsection only; the eight-set tables and counts are unchanged.

- `tex/chapter4.tex` — new `\subsection` `subsec:md_failure_analysis` between `subsec:revised_cross_dataset` and
  `subsec:md_campaign`: added (heading `\edadd`, four `edadded` paragraphs, new table `tab:md_failure_cases` in `\edaddbox`).
- `tex/chapter4.tex` — `subsec:md_campaign`, sentence «هر مدل بر هشت مجموعه آزمون…»: edited, one `\edins` clause pointing to the new subsection.
- `tex/chapter5.tex` — `sec:chapter5_limitations`, data/training-time paragraph: added one `\edadd` sentence after «…فقط با … هم‌تراز بود.».
- Evidence: `results/multidomain/{md1_P,md1_C,released_hypersim_vitl,md2s_P1,md2s_C,md5s_P6a}/{diode_indoor,middlebury,nyu}.json`,
  `results/multidomain/REPORT_md1_standard.md` (paired Wilcoxon). Persian wording by Codex from a fixed brief.
