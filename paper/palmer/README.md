# Manuscript 2: the Palmer family (Paper B)

Ticket: REFIMPL-42, [#1644](https://github.com/monocongo/climate_indices/issues/1644). Venue: *Journal of Hydrometeorology*, Article.
Scope and order: [`portfolio.md`](../../docs/research/reference-papers/portfolio.md#amendment-of-2026-12-18-paper-b-first-narrowed).

All 13 sections and the abstract have draft text. The first version goes to EarthArXiv as a preprint. On 2026-12-29 the author approved the title, text and declarations as they stood at commit `9ee3e5aa`, and accepted the report of the independent check (#1647), which stays open for the deposited files. Later changes to the text need the author's approval before the upload. The preprint has no DOIs for the research bundle and the fixtures; a later version adds them, before the journal submission.

## Build

```bash
sh paper/palmer/build.sh
```

It needs `uv` and [`tectonic`](https://tectonic-typesetting.github.io/) (0.17.0 here), which downloads the LaTeX packages it uses on the first run. The script deletes any old `build/main.pdf` and `build/preprint.pdf`, so a failed build leaves neither, and then:

1. runs `intercomparison/figures/make.py --check`, and stops when a committed table or figure differs from what the generator writes;
2. runs `intercomparison/figures/check_numbers.py` on `main.tex` and every section, and stops at a typed number that is neither a ledger key nor on a `% ledger-allow:` line;
3. runs `wordcount.py`, and stops when a section is over its budget, or the abstract or significance statement breaks a rule under **Length**. Budgets or a body over 7,500 words only give a warning;
4. writes `build/main.pdf` (not committed).

CI has no LaTeX engine. It runs step 1 through `tests/test_manuscript_figures.py` (`test_committed_outputs_are_current`), and steps 2 and 3 through `tests/test_paper_palmer.py`.

## AMS template

Extract the root copies of `ametsocV6.2.cls` and `ametsocV6.bst` from the [official AMS template](https://www.ametsoc.org/ams/publications/author-information/latex-author-info/preparing-a-latex-manuscript-for-submission/) beside `main.tex`. Both are ignored by Git. The development build uses them if present, otherwise it uses the article stand-in.

For submission, install pdfLaTeX and BibTeX with the AMS template dependencies. Use the same command with one flag.

    sh paper/palmer/build.sh --submission

The submission build checks the original ZIP member hashes, selects the official class, flattens paths into a clean temporary directory and compiles there. A final pass settles line-number references. A failure removes any previous submission outputs. Successful runs produce `build/submission.pdf` and `build/submission.zip` containing matching flat sources. Upload the PDF initially and keep the ZIP for revision. Confirm the title, inspect continuous line numbering, equations, captions, colour accessibility and table widths, then compare the Editorial Manager proof with the reviewed PDF.

## Preprint cover sheet

EarthArXiv takes one PDF, with a cover sheet that states the preprint's status. `build.sh` does not build it. After `sh paper/palmer/build.sh`, run:

```bash
rm -f paper/palmer/build/cover.pdf paper/palmer/build/preprint.pdf &&
tectonic -X compile paper/palmer/cover.tex --outdir paper/palmer/build &&
pdfunite paper/palmer/build/cover.pdf paper/palmer/build/main.pdf paper/palmer/build/preprint.pdf
```

The old cover and preprint are deleted first, so a failed build leaves no `preprint.pdf`. `pdfunite` is part of Poppler. Name the journal on the cover sheet only after the paper is submitted there.

## Layout

| Path | What |
| --- | --- |
| `main.tex` | Preamble, title, abstract, and the order of the sections |
| `cover.tex` | Cover sheet of the EarthArXiv preprint, compiled on its own |
| `format.tex` | Selects the AMS class when both files are present, otherwise the stand-in |
| `fallback.tex` | Stand-in for the AMS class (see above) |
| `sections/*.tex` | One file per section. Its first line is `% budget: N`, in words |
| `wordcount.py` | Counts the words of each section against its budget, warns when the budgets or body pass the 7,500-word guide, and checks the abstract and significance statement |
| `build.sh` | The one build command |
| `submission.py` | Builds the flat submission ZIP and PDF for `build.sh --submission`, and refuses unfinished text |

The development build reads generated material in place: the numbers ledger, tables and figures from [`manuscript-2/`](../../docs/research/reference-papers/manuscript-2/) (`uv run python intercomparison/figures/make.py`), and [`references.bib`](../../docs/research/reference-papers/references.bib).

## Rules for the text

- **Numbers.** Write every number as `\ledger{key}`. In prose use the `-short` form where there is one (`m2_prose.py`): one decimal place, more only where needed. Tables keep full precision. A year, a registered threshold or a count of figures goes on a `% ledger-allow:` line of the file that uses it. The check reads mathematics too: it stops at a constant in an equation, at the `1` of the subscript in `X_{i-1}`, and at the `64` of `x86-64`. A `% ledger-allow:` line covers its whole file, so every later use of a listed number passes.
- **Missing evidence.** Resolve every pending quantity from hashed sources before submission. A number the ledger does not hold yet stays out of the text: store the result, add its entry, then write `\ledger{key}`. `main.tex` defines no `\pending` macro, and the submission build refuses one.
- **Evidence classes.** Use the vocabulary of [`VALIDATION.md`](../../VALIDATION.md) exactly. A comparison never upgrades a status.
- **scPDSI.** Out of the paper: no validation claim, no table row and no figure panel. Name it in Limitations (experimental since 3.4.0, lineage disclosed, replaced after release 3.4.1 by a clean-room rewrite, no adopted external product, global characterization deferred), and in one sentence saying that the registered comparison also holds scPDSI hypotheses, which [`palmer-comparison.md`](../../docs/research/reference-papers/palmer-comparison.md#registered-results) reports.
- **Fixtures.** Say that the standard-family fixtures in `tests/fixture/palmer/` are regression coverage generated by the library.
- **Statements.** The AI-use, competing-interest, funding and acknowledgment texts come from [`disclosures.md`](../../docs/research/reference-papers/disclosures.md), approved for the preprint on 2026-12-29. The preprint's Availability Statement is in [`availability.tex`](sections/availability.tex); [`reproducibility.md`](../../docs/research/reference-papers/reproducibility.md) has the draft for the journal version.
- **Length.** 7,500 words for body text, acknowledgments and appendixes is a guide until the journal's rule is confirmed before submission. It is from a search summary of the AMS page; `LIMIT` in `wordcount.py` holds it. The content comes first, so a longer text gives a warning and passes. Each section still has to fit its own `% budget:` line; raise the line when the content needs it, and say why in the pull request. The [AMS limits](https://www.ametsoc.org/ams/publications/author-information/formatting-and-manuscript-components/) are taken to exclude the availability statement, title page, abstract, captions, tables, figures and references; that list was read from an [archived copy](http://web.archive.org/web/20260302045033/https://www.ametsoc.org/ams/publications/author-information/formatting-and-manuscript-components/), so confirm it before submission. The availability statement has a budget of its own, outside the sum. The abstract has its own 250-word limit, and is one paragraph without citations, links or footnotes. The significance statement has a 120-word limit, confirm before submission. Both must be present. Check the final rendered counts because the source counter estimates citation lengths.

## Review and submission record

- #1945 tracks the paper. #1639 and #1953 landed. Keep #1626 open through #1647. Defer #1949 and #1634. The dependencies on #1634 for drafting and on Paper A for verification are superseded.
- For #1608 and #1803 the maintainer sends the private inquiries. Record only roles, dates and outcomes. Follow up after 14 and 28 days and record nonresponse after 42 days. Recruit a drought scientist privately for #1811 and provide the review PDF.
- Approve any change to the title and the declarations under #1609; both were approved for the preprint on 2026-12-29. Complete the [archive rehearsal](../../docs/research/reference-papers/reproducibility.md#bundle-recipe), confirm all four identifiers, and update the software citations after registration.
- Give a fresh verifier the manuscript, deposited files and primary sources. For #1647 record commands, environment, results and corrections for all displays, ledger values, allowlisted quantities, bibliography entries, pinned comparisons, independence and performance claims, defects and disclosures. The verifier independently selects and reruns at least two studies. Obtain a signed review of the report.
- Seek domain feedback on operational relevance, independence, recursion and grid utility. Record the response to each comment. Then the author reads the manuscript and closes the findings. Version any revised deposits and repeat affected checks.
- The maintainer checks identifiers, disclosures, cost worksheet, payment or waiver, cover letter, files and final proof. Submit only after sign-off. Close #1812 and #1945 after receipt of confirmation. Use the evidence for the March 8 review.
