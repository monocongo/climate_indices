# AI use, authorship and competing interests for the reference papers (REFIMPL-07)

Issue: [REFIMPL-07](https://github.com/monocongo/climate_indices/issues/1609), part of the [reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602).
Status: **proposed**. The maintainer made the decisions below on 2026-12-04; each statement takes effect when the maintainer approves its text in writing.
Date: 2026-12-04.

This document holds the statements that the manuscripts will use (#1643, #1644, #1645).
It drafts no other manuscript text and reports no result.
Papers A, B and C are defined in [portfolio.md](portfolio.md).

## Decisions

| Question | Decision (maintainer, 2026-12-04) |
| --- | --- |
| Venue of B | *Journal of Hydrometeorology* (JHM), fallback *Journal of Applied Meteorology and Climatology* (JAMC). [*GMD* is dropped](#gmd-considered-and-not-chosen) because of its AI policy |
| AI tools to name | Claude models in Claude Code, OpenAI GPT models, DeepSeek and Kimi models, and CodeRabbit review |
| Workflow to describe | Specification-driven development, the `mattpocock/skills` and `superpowers` skill packs, skills written by the maintainer, and repeated rounds of review and of resolving findings and conflicts until CI passes |
| Competing interests | The maintainer develops `climate_indices`; the maintainer worked on it earlier as a contractor or cooperative-institute employee supporting NOAA/NCEI, with no current tie |
| Funding | No external funding |
| Manuscript drafting | AI tools draft; the maintainer revises and takes responsibility |
| Authors | The maintainer only for now (decided 2026-12-01, [portfolio decisions](portfolio.md#decisions)) |
| Acknowledgments | Code contributors collectively, and data providers. Upstream names wait for REFIMPL-06 ([#1608](https://github.com/monocongo/climate_indices/issues/1608)) |
| `AGENTS.md` | [One sentence added](#repository-attribution-and-manuscript-disclosure) |

## Record of AI use

- [How this project is developed](../../ai-assisted-development.md) says that one maintainer directs AI coding agents and keeps merge, release and scientific sign-off.
- The [report of 2026-09-21](../../ai-assisted-development-report-2026-09-21.md) lists the harnesses and models of one window. It does not cover all the reference-paper work.
- The reference-paper work used AI tools for code, tests, analysis and data-preparation scripts, literature searches and bibliography checks, the research notes in this directory, and review.
- The commit history is not a record of AI use. The [attribution rule](../../../AGENTS.md#branch-names-and-attribution) keeps tool names out of commits, and some older commits still carry co-author trailers.
- The [Palmer (1965) fixtures](../../../tests/fixture/palmer_literature/README.md#transcription-protocol) record two transcription passes, the second made without access to the first. The maintainer confirmed on 2026-12-04 that AI tools made both passes. B must not present them as independent human checks.

## AMS journals (JHM for B and A, JAMC as fallback)

### Policy

AI use, quoted from [Author Disclosure and Obligations](https://www.ametsoc.org/ams/publications/ethical-guidelines-and-ams-policies/author-disclosure-and-obligations/). The maintainer copied the text from the page on 2026-12-04, because the site refuses automated fetches.

> AMS Publications follows a slightly modified version of the recommendations of the Committee on Publication Ethics (COPE) regarding the use of AI tools in manuscript preparation:
>
> Authors are fully responsible for the content of their manuscript, even those parts produced by an AI tool, and are thus liable for any breach of publication ethics.
>
> AI tools cannot meet the requirements for authorship as they cannot take responsibility for the submitted work. As non-legal entities, they cannot assert the presence or absence of conflicts of interest nor manage copyright and license agreements.
>
> Authors who make substantive use of AI tools in the writing of a manuscript, production of images or graphical elements of the paper, or in the collection and analysis of data, must be transparent in disclosing in the appropriate data/methods/materials sections of the paper how the AI tool was used and which tool was used.

Competing interests and funding: **not quoted**.
A web search on 2026-12-04, whose results included the AMS [plagiarism and self-plagiarism](https://ametsoc.org/index.cfm/ams/publications/ethical-guidelines-and-ams-policies/plagiarism-and-self-plagiarism) page, summarized AMS rules; the summary says that all funding sources are identified in the manuscript, and that authors tell the editor about a financial arrangement with a research sponsor that could appear to be a conflict of interest.
Confirm the wording and the placement of each statement on the AMS pages before submission.
No AMS requirement for an author contribution section was retrieved.

### Paper B (Palmer)

**AI use** (data and methods section):

> The author made substantive use of AI tools in this study.
> Claude models (Anthropic) run in Claude Code, OpenAI GPT models, and DeepSeek and Kimi models were used to write and revise software and tests; to write and run data-preparation and analysis scripts; to transcribe tables printed by Palmer (1965), in two passes that were both made by AI tools; to search and check the literature; to review code, documents, and pull requests, and to resolve review findings and merge conflicts; and to draft research notes and manuscript text.
> AI review services, including CodeRabbit, commented on pull requests.
> The work followed a specification-driven workflow, using written tickets and committed protocol documents, the agent skill packs mattpocock/skills (https://github.com/mattpocock/skills) and superpowers (https://github.com/obra/superpowers), and skills written by the author, with repeated rounds of review and of resolving findings and merge conflicts until continuous integration passed.
> The author revised the manuscript text drafted by AI tools.
> The author directed the work, decided what to merge and which scientific claims to accept, and is responsible for the whole content of this article, including the parts produced by AI tools.

**Competing interests:**

> The author develops and maintains climate_indices, the software evaluated in this study, is responsible for the evaluation protocol, and directed the studies.
> The author worked on an earlier version of the software as a contractor or cooperative-institute employee supporting NOAA's National Centers for Environmental Information (NCEI), whose data, Palmer program (pdi.f), and climate-division products serve here as inputs, comparators, and references, and has no current affiliation with NOAA or NCEI.
> The author declares no other competing interest.

**Funding:**

> This research received no external funding.

**Author contribution:**

> J. Adams is the sole author, designed the study, and is responsible for its software, analysis, interpretation, and text.

**Acknowledgments:**

> The author thanks the contributors to the climate_indices code, and NOAA's National Centers for Environmental Information for making the climate-division data, the nClimGrid data, and the pdi.f source publicly available.

### Paper A (intercomparison)

**AI use** (data and methods section):

> The author made substantive use of AI tools in this study.
> Claude models (Anthropic) run in Claude Code, OpenAI GPT models, and DeepSeek and Kimi models were used to write and revise software, tests, and the adapters that run the compared packages; to write and run data-preparation and analysis scripts; to search and check the literature; to review code, documents, and pull requests, and to resolve review findings and merge conflicts; and to draft research notes and manuscript text.
> AI review services, including CodeRabbit, commented on pull requests.
> The work followed a specification-driven workflow, using written tickets and committed protocol documents, the agent skill packs mattpocock/skills (https://github.com/mattpocock/skills) and superpowers (https://github.com/obra/superpowers), and skills written by the author, with repeated rounds of review and of resolving findings and merge conflicts until continuous integration passed.
> The author revised the manuscript text drafted by AI tools.
> The author directed the work, decided what to merge and which scientific claims to accept, and is responsible for the whole content of this article, including the parts produced by AI tools.

**Competing interests:**

> The author develops and maintains climate_indices, one of the software packages compared in this study, is responsible for the evaluation protocol, and directed the studies.
> The author worked on an earlier version of that package as a contractor or cooperative-institute employee supporting NOAA's National Centers for Environmental Information (NCEI), whose data and index products serve here as inputs and references, and has no current affiliation with NOAA or NCEI.
> The author declares no other competing interest.

**Funding:**

> This research received no external funding.

**Author contribution:**

> J. Adams is the sole author, designed the study, and is responsible for its software, analysis, interpretation, and text.

**Acknowledgments:**

> The author thanks the contributors to the climate_indices code; NOAA's National Centers for Environmental Information for climate-division, nClimGrid, and GHCN-Daily data; the Royal Netherlands Meteorological Institute (KNMI) for the De Bilt daily series (bron: KNMI); and the Climatic Research Unit, University of East Anglia, for CRU TS.
> Neither NOAA nor KNMI endorses the series derived from their data.

Before submission, add the providers of any input or service that the paper uses and that is not named here ([#1719](https://github.com/monocongo/climate_indices/issues/1719), [#1720](https://github.com/monocongo/climate_indices/issues/1720), [#1723](https://github.com/monocongo/climate_indices/issues/1723), [#1622](https://github.com/monocongo/climate_indices/issues/1622)), and remove those it does not use.
[inputs.md](inputs.md) holds the citations and licence terms for the data availability statement.
It does not hold the T2 terms or a licence for the Wells and `pdi.f` sources; the open items below cover them.
For B, do the same for the soil data ([#1639](https://github.com/monocongo/climate_indices/issues/1639)) and the global scPDSI product ([#1740](https://github.com/monocongo/climate_indices/issues/1740)).

## JOSS (C, deferred)

Quoted from the [JOSS policies](https://joss.readthedocs.io/en/latest/policies.html) (read 2026-12-04):

> The use of generative AI is permitted for most aspects of a JOSS submission (e.g., software creation and review, generating documentation, assisting with paper authoring).
>
> Required disclosure: All submissions must include an AI usage disclosure section in the paper that clearly states whether generative AI tools were used. This disclosure must include:
>
> - Tool identification: Specify which AI systems and versions were employed, noting exactly where they were applied (code, documentation, manuscript sections).
> - Scope of assistance: Describe the nature of support provided—examples include code generation, refactoring assistance, testing scaffolding, editorial review, or manuscript drafting.
> - Human verification confirmation: Authors must affirm that human team members thoroughly reviewed, modified, and validated all AI-generated content while making primary architectural and design decisions.

Draft:

> Generative AI tools were used: Claude models (Anthropic) in Claude Code, OpenAI GPT models, DeepSeek and Kimi models, and AI review services, including CodeRabbit.
> They were applied to code, tests, documentation, and this paper, for code generation, refactoring, test writing, review, and drafting.

This draft is **not ready to paste**.
Add the model versions and the manuscript sections from the records at the time of submission.
Only the maintainer can make the human verification confirmation, so the draft omits it.
The competing-interest, funding, authorship and acknowledgment statements follow B's, adjusted to the paper's scope.

## GMD (considered and not chosen)

The [GMD AI policy](https://www.geoscientific-model-development.net/policies/ai_policy.html) (read 2026-12-04) says:

> AI can be used to improve sentence structure and readability of manuscripts including punctuation, grammar, and spelling checks. This assistive use of AI does not need to be declared by authors. Use of AI that goes beyond assistive use is considered generative and, in this case, declaration is necessary. For example, AI use is permitted for the generation of illustrations and schematics provided that the AI tool is properly cited in the manuscript. Authors should provide the name of the specific AI tool utilised and clearly describe the purpose and extent of this use. This can be done either in the Methods or in the Acknowledgements sections of the manuscript. Generative AI must not be used for text or interpretations, and authors need to ensure that the manuscript does not include any AI-generated hallucinated or unverifiable data.

> During manuscript registration, authors have to certify that they have described in the Methods section or in the Acknowledgements the generative use of AI tools.

The [submission page](https://www.geoscientific-model-development.net/submission.html) is looser ("Should you have used AI tools to generate (parts of) your manuscript, please describe the usage either in the Methods section or the Acknowledgements").
The maintainer moved B to JHM.

## Repository attribution and manuscript disclosure

The [attribution rule](../../../AGENTS.md#branch-names-and-attribution) forbids crediting work to a tool in branches, commits, pull requests, issues and review comments.
For substantive AI use, the AMS policy requires the paper to say which tools were used and how.
The two do not conflict, and `AGENTS.md` now says so in one sentence.

## Open items

| Item | Owner |
| --- | --- |
| Approve each statement | Maintainer, #1609 |
| Quote the AMS competing-interest and funding wording | #1609 |
| State one definite role and employer for the past NOAA/NCEI relationship, in place of "contractor or cooperative-institute employee" | Maintainer, #1609 |
| Record the source of the T1 temperature subset | #1643, #1644 |
| Record that both Palmer transcription passes were AI work, and how the second pass was kept from the first | Maintainer, #1609 |
| Name every AI review service that commented on the pull requests, not CodeRabbit alone | #1609 |
| Record the T2 (CHIRPS, gridMET) terms and the Wells and `pdi.f` licence status for the data availability statement | #1643, #1644 |
| Upstream acknowledgments and any co-authors | [#1608](https://github.com/monocongo/climate_indices/issues/1608) |
| Add the [protocol safeguards](protocol.md#safeguards) to A's competing-interest statement, which #1609 requires, and name only those the finished studies met | Maintainer, #1609, #1643 |
| Add or remove data providers in A's and B's acknowledgments (see the note after A's) | #1643, #1644 |
| Confirm "is responsible for the evaluation protocol, and directed the studies". [protocol.md](protocol.md#safeguards) and [palmer-comparison-prereg.md](palmer-comparison-prereg.md) say the maintainer wrote the protocol and ran the studies; align them with the approved wording | Maintainer, #1609 |
| Check that each statement is still true of the finished draft, including whether AI tools produced figures or figure scripts | #1643, #1644 |
| Complete C's AI statement and draft its competing-interest, funding, authorship and acknowledgment statements, if C proceeds | #1645 |
