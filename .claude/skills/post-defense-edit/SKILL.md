---
name: post-defense-edit
description: Apply a correction that the professors or committee asked for at or after the thesis defense, and record it in the change list thesis/post-defense-edits.pdf. Use whenever the author relays feedback on the thesis from a professor, supervisor, advisor, referee or the defense session ("the professor said…", "the referee asked…", "استاد گفت…", "داور گفت…", "اصلاحات دفاع", "post-defense", "after the defense"), or asks to apply an item of thesis/post-defend-corrections.md, or to update, rebuild or show the post-defense change list. It investigates which parts of the thesis the feedback concerns, corrects them or adds the missing part in the right place through the thesis-editor workflow (review markup, Codex for Persian wording, PDF build), and updates the change list every time. Use it instead of calling thesis-editor directly for any change that comes from defense feedback.
---

# Post-defense edit

After the defense the author brings feedback from the professors one item at a
time. Each item ends in two things: the thesis corrected in the right places, and
one new entry in the change list that the professors receive with the corrected
thesis. An edit without its change-list entry is not finished.

You own the outcome: you read the thesis, decide what the feedback really touches
and what each changed sentence must say. Other skills and Codex are tools for
parts of the job (listed under "Which skill does what").

## Files

| File | Role |
|---|---|
| `thesis/tex/*.tex` | thesis source, edited only through the `thesis-editor` rules |
| `thesis/post-defense-edits/post-defense-edits.tex` | source of the change list (Persian, one `\pdedit` per change) |
| `thesis/post-defense-edits/build.sh` | builds the change list |
| `thesis/post-defense-edits.pdf` | the change list handed to the professors |
| `thesis/post-defense-edits/log.md` | working log in English: full feedback, findings, decisions (create on first use) |
| `thesis/post-defend-corrections.md` | corrections the author prepared before the defense (C1, …), not yet applied |
| `thesis/REVIEW_PENDING.md` | ledger of marked-up thesis edits (`R<n>`), owned by `thesis-editor` |

## Workflow for one feedback item

### 1. Record the feedback

Give the item the next ID `D<n>` (highest in `log.md` plus one). Write into
`log.md`: the date, who gave the feedback if the author said so, and the
feedback in the author's own words. If one message carries several unrelated
remarks, make one ID per remark.

If the feedback is too vague to tell what would satisfy the professor (for
example "chapter 4 is weak"), ask the author once what was said. Otherwise do not
ask; investigate.

### 2. Investigate before editing

The professor points at one place; the same statement usually lives in several.
Find all of them and decide what is actually wrong before changing anything.

- Read the passage the feedback names, in full, with its section.
- Search the whole of `thesis/tex/` for the same claim, term, number, figure or
  table: both abstracts, chapter introductions and summaries, captions, the
  contributions and limitations in chapter 5, the glossary (`words.tex`,
  `glossaries-settings.tex`), and anything that `\ref`s the affected label.
- Check `thesis/post-defend-corrections.md`: if an item there already covers the
  feedback, use its analysis and its list of places as the starting point, and
  re-locate each place by its quoted text (the line numbers have drifted).
- Check the claim against the evidence: `results/`, `logs/`, the code, and the
  cited paper when the remark is about related work. If the professor is right,
  note what the correct statement is. If the thesis is already right and the
  remark comes from unclear writing, the fix is a clarification, not a changed
  claim. If you think the professor's remark is mistaken, do not edit; tell the
  author with the evidence and let them decide.
- Decide the kind of fix:
  - **Correct** an existing sentence, number, caption, figure or table in place.
  - **Add** a missing explanation, definition, experiment description or
    result. Put it where a reader first needs it (definitions at first use,
    method details in chapter 3, results in chapter 4, consequences in chapter
    5) and then update every later place that should now mention or reference
    it. Do not create an appendix or a new top-level section unless the
    professor asked for one.
  - **Remove** something the professor asked to drop, together with the
    sentences and references that depend on it.
- If the fix needs a new experiment or evaluation, stop and give the author the
  plan first; GPU work goes through the `gpu` skill and only when the author
  says the server is ready.

Write the findings into the `D<n>` entry of `log.md`: every place found, what
changes there, what was checked and left as it is, and why. Tell the author this
list in a few lines before a large edit (more than one section, or any changed
number or claim); for a small local fix, go on directly.

### 3. Edit the thesis

Follow `thesis-editor` for every write under `thesis/`: only the requested
change, visible review markup with a `% REVIEW R<n>` tag and a ledger entry,
build with `thesis/build.sh`, then the finalize / revert / keep question. Put the
`D<n>` ID in the ledger entry so the two can be matched.

Standing author rules that still apply after the defense (they are also in
memory; re-check there when in doubt):

- You decide the content; Codex only words the Persian. For each new or
  rewritten Persian sentence, write a fixed brief (the facts, the terms and
  macros to keep, the length) and get the wording from Codex. Then compare its
  text with the brief yourself, sentence by sentence: numbers, Latin terms,
  formulas, «فقط»-type qualifiers and who did what must be unchanged.
- Run Codex as
  `codex exec --sandbox read-only --skip-git-repo-check -o <out> "$(cat <prompt-file>)" < /dev/null`
  with the prompt written to a file in the scratchpad and a 9–10 minute timeout.
  Keep each prompt narrow. Codex never writes thesis files.
- Never mention Depth Anything 3. Eight test sets; no DIODE indoor, Middlebury
  or camera-shift test. No sentence that reads as a weakness of our model beyond
  the agreed data-and-training-time limitation.
- Several sessions may edit `thesis/` at once: re-read a region just before
  patching it and check `git status` first.

### 4. Update the change list (every time)

Add one `\pdedit` before the `%%% PDEDITS-END` line of
`thesis/post-defense-edits/post-defense-edits.tex`, and set `\pdupdated` to
today's date in the Persian calendar:

```latex
% D3 / R47
\pdedit{عنوان کوتاه}
  {نظر استاد در یک یا دو جمله}
  {آنچه تغییر کرد، در یک تا سه جمله}
  {فصل، بخش یا شکل/جدول و صفحه در نسخه اصلاح‌شده}
```

- Persian, plain and short: what was asked, what was done, where. A professor
  should be able to check an entry in a minute. No internal IDs, file names,
  line numbers or model code names (`md1_P`) in the visible text; the `D`/`R`
  IDs go in the LaTeX comment only.
- The entries are numbered by the document in order of appearance. Keep them
  in the order the author gave the feedback, unless the author asks to group
  them by professor or by chapter.
- One entry per feedback item, even when it changed ten places: summarise the
  kind of change and list the main places («فصل ۳، بخش ۳–۴؛ فصل ۵، جدول ۵–۱»).
- Page numbers come from the freshly built `thesis/main.pdf` (printed page
  numbers, not PDF page indices). Latin words go in `\lr{...}`; digits are
  typed as Persian digits.
- Follow `persian-writing` for the text. An entry is short enough to write
  yourself; use Codex only if a sentence will not come out naturally.
- If the author declined a remark or it needed no change, still add an entry
  when the author wants the answer on record, with «اصلاح» stating that the
  text was kept and why, in one sentence.

Build and look at the result:

```bash
bash thesis/post-defense-edits/build.sh
```

Render the changed page to PNG with PyMuPDF and read it (no poppler on this
machine); check that the new entry is complete, right-to-left, and that Latin
terms did not reorder.

Later changes to the same item: when the author reverts an edit, remove its
entry; when an edit is revised, rewrite the entry; when page numbers move
because of later edits, correct them. Before the author sends the file to the
professors, rebuild the thesis once and re-check every page number in the list.

### 5. Report

Report to the author in a few lines: what the feedback turned out to concern,
the places changed (with printed pages), anything checked and deliberately left
alone, the new change-list entry number, and both built PDFs
(`thesis/main.pdf`, `thesis/post-defense-edits.pdf`). Then ask the
`thesis-editor` finalize / revert / keep question for this edit.

Commit or push only when the author asks. When asked, stage by path: the thesis
sources, `thesis/post-defense-edits/`, `thesis/post-defense-edits.pdf`,
`thesis/REVIEW_PENDING.md` and, if touched, `thesis/post-defend-corrections.md`.

## Applying an item of `post-defend-corrections.md`

Those items were written before the defense for exactly this stage. When the
author asks to apply one, or a professor's remark matches one, run the same
workflow with the item as the investigation's starting point. After applying,
add the line `Applied <date> as D<n>.` under the item's heading; do not delete
the item. Update the file's opening paragraph the first time, since it says
nothing has been applied.

## Which skill does what

| Need | Skill |
|---|---|
| Any write under `thesis/`, markup, ledger, build, finalize/revert | `thesis-editor` |
| Persian orthography, RTL/LTR, natural wording | `persian-writing` |
| Smoothing an existing paragraph without changing its meaning | `paragraph-editor` |
| Claim scope, evidence, citations | `scientific-writing` |
| New or changed thesis figure or chart | `tikz-diagrams`, then `tikz-figure-review` |
| A professor asks for an overall readiness check | `academic-paper-review` |
| New evaluation or training for a requested result | `gpu`, after the author's go-ahead |
| DA2 paper-protocol numbers | `paper-eval-protocol` |

## Done means

- every place the feedback concerns is corrected or consciously left, and
  `log.md` says which;
- the thesis builds and the edit is visible as review markup;
- `thesis/post-defense-edits.pdf` is rebuilt with the new entry and you have
  looked at it;
- the author has been asked to finalize, revert or keep the edit.
