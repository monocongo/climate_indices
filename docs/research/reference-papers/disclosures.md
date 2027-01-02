# AI use, authorship and competing interests for the reference papers (REFIMPL-07)

Issue: [REFIMPL-07](https://github.com/monocongo/climate_indices/issues/1609), part of the [reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602).
Status: **proposed**. The maintainer made the decisions below on 2026-12-04; each statement takes effect when the maintainer approves its text in writing. **Paper B's statements were approved on 2026-12-29** for the EarthArXiv preprint, as they stand at commit `9ee3e5aa`. Paper B's AI-use text was shortened afterwards, for [#2115](https://github.com/monocongo/climate_indices/issues/2115): the list of model versions moved from the paper to [this file](#model-versions-tools-and-services-for-paper-b). The maintainer approved that change on 2027-01-02, as it stands at commit `d5ce8450`. Paper A's are still proposed.
Date: 2026-12-04.

This document holds the statements that the manuscripts will use (#1643, #1644, #1645).
It drafts no other manuscript text and reports no result.
Papers A, B and C are defined in [portfolio.md](portfolio.md).

## Decisions

| Question | Decision (maintainer, 2026-12-04) |
| --- | --- |
| Venue of B | *Journal of Hydrometeorology* (JHM), fallback *Journal of Applied Meteorology and Climatology* (JAMC). [*GMD* is dropped](#gmd-considered-and-not-chosen) because of its AI policy |
| AI tools to name | Claude models in Claude Code, OpenAI GPT models, DeepSeek and Kimi models, and CodeRabbit review. Amended 2026-12-22 for B: also Gemini, Qwen, GLM and Mistral models, model versions from session logs, and the other review services. Amended 2026-12-29 for B: the list says that it comes from session logs and review notes since November 2026. Amended 2027-01-02 for B (#2115): the paper names the providers and model families, and this file holds the versions |
| Workflow to describe | For A only (amended 2026-12-22): specification-driven development, the `mattpocock/skills` and `superpowers` skill packs, skills written by the maintainer, and repeated rounds of review and of resolving findings and conflicts until CI passes |
| Competing interests | The maintainer develops `climate_indices`; the maintainer worked on it earlier as a contractor supporting NOAA/NCEI (role stated 2026-12-29), with no current tie |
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

The [working text](https://github.com/monocongo/climate_indices/blob/main/paper/palmer/sections/03b-ai-tools.tex) fills the December 20 template on #1609 and corrects it where it does not match the records below. Both AI transcription passes, literature work, analysis scripts, plotting, code review and drafting belong in the account. Model names and versions come from session logs and pull-request review notes since 2026-11-01. A log shows that a model ran in this repository, not that it touched the manuscript, so the text says where the list comes from. The logs show that DeepSeek V4.1 Flash also edited files, so it is not listed as a review model. Example tool names on #1609 are insufficient evidence of use.

The study records span multiple revisions. Do not attribute all results to one release. Sentences marked **[Author review required]** are attestations the author has not yet made; they stay marked, and block the submission build, until a signed record supports them. On 2026-12-29 the author confirmed three: that software work followed specifications and tests, that the author reviewed the algorithms, tolerances and benchmarks, and that the author revised the text drafted by AI tools. The author did not claim to have verified every citation, equation and number, so that sentence is gone. The earlier wording "executed, and verified by the author on independent hardware" was cut to what the records show: the author ran the gridded calculation and its Rust and Python parity sample on an AWS EC2 instance on 2026-12-20 ([record](gridded-palmer-conus.md#second-machine-run)). No record shows the divisional validation studies on a second machine of the author. The table check of the same day is recorded in the [fixture README](../../../tests/fixture/palmer_literature/README.md#verification-result). The author confirmed the contact details and lack of affiliation. On 2026-12-29 the author approved the title, text and declarations of the preprint in writing. A later change to a statement needs a new approval.

**AI use** (data and methods section):

> AI coding and writing assistants were used to write and revise the climate_indices software and tests, to write and run data-preparation and analysis scripts, to plot figures, to compile the provenance record, to transcribe the tables of Palmer (1965) in two passes (the second without access to the first), to search and check the literature, to review code and pull requests, and to structure, draft, format, check and refine the manuscript from author-specified outlines and quantitative outputs.
> Software work followed human-defined specifications, test-driven contracts, and deterministic verification against legacy reference outputs.
> The assistants were Claude (Anthropic), GPT (OpenAI), Gemini (Google) and DeepSeek models. Qwen, GLM, Kimi and Mistral models and AI review services were used mainly for review.
> The file docs/research/reference-papers/disclosures.md in the repository lists the model versions, tools and services found in project records since November 2026. Earlier use is not listed.
>
> The author reviewed all scientific algorithms, numerical tolerances and validation benchmarks, and repeated the gridded calculation on a separate Linux cloud machine (Section 8).
>
> The author also checked all ten transcribed tables against the scan and found no error.

**AI use** (acknowledgments section):

> The uses of generative AI tools in this work are described under “Use of AI tools”.
> The numerical results and reference-implementation comparisons were computed by deterministic, version-controlled programs at the revisions recorded for each study, not generated by AI models.
> The author revised the manuscript text drafted by AI tools.
> The author directed the work, decided what to merge and which claims to accept, and takes full responsibility for the content.

**Competing interests:**

> The author develops and maintains climate_indices, the software evaluated in this study, is responsible for the evaluation protocol, and directed the studies.
> The author worked on an earlier version of the software as a contractor supporting NOAA's National Centers for Environmental Information (NCEI), whose data, Palmer program (pdi.f), and climate-division products serve here as inputs, comparators, and references, and has no current affiliation with NOAA or NCEI.
> The author declares no other competing interest.

**Funding:**

> This research received no external funding.

**Author contribution:**

> J. Adams is the sole author, designed the study, and is responsible for its software, analysis, interpretation, and text.

**Acknowledgments:**

> The author thanks the contributors to the climate_indices code, and NOAA's National Centers for Environmental Information for making the climate-division data, the nClimGrid data, and the pdi.f source publicly available, and the U.S. Geological Survey for its soil-properties dataset.

#### Model versions, tools and services for Paper B

The paper refers to this list. Before [#2115](https://github.com/monocongo/climate_indices/issues/2115) it was part of the paper's text, approved on 2026-12-29. Kimi K3.2 Flash is new; the multi-review notes on pull requests since then name it. The maintainer approved the list in this place, with that addition, on 2027-01-02.
Project session logs and pull-request review notes since November 2026 record these models:

| Provider | Models | Used in |
| --- | --- | --- |
| Anthropic | Claude Opus 5.5 and 5.6, Sonnet 4.5, 5.5 and 5.6, Fable 5.2, Haiku 5.5 | Claude Code and Pi |
| OpenAI | GPT-6.3-astra, GPT-6.2-sol, GPT-6.1-sol, GPT-6-sol, GPT-6-astra, GPT-6-luna | Codex and Pi |
| Google | Gemini 4 Neon | Antigravity CLI |
| DeepSeek | DeepSeek V4.1 Flash | Pi |
| Several, mainly for review | DeepSeek V4 Pro and V4 Flash, Gemini 4 Hydrogen, Qwen4 Max, Qwen3.8 Flash and 27B, Qwen3.7 Flash and Plus, Qwen3 Coder, GLM-5.3, 5.3 Flash, 5.3 FlashX and 5.2, Kimi K3.1 Pro and K3.2 Flash, Mistral Large 4 | |

AI review services that commented on pull requests: CodeRabbit, cubic, Gitar, Greptile, Qodo, Sourcery, Tessl.
Earlier use is not listed.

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
> The author worked on an earlier version of that package as a contractor supporting NOAA's National Centers for Environmental Information (NCEI), whose data and index products serve here as inputs and references, and has no current affiliation with NOAA or NCEI.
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
For B, do the same for the global scPDSI product ([#1740](https://github.com/monocongo/climate_indices/issues/1740)).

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
| Approve Paper A's statements, and Paper B's again if they change before the journal submission | Maintainer, #1609 |
| Quote the AMS competing-interest and funding wording | #1609 |
| Record the source of the T1 temperature subset | #1643, #1644 |
| Name every AI review service that commented on the pull requests, not CodeRabbit alone | #1609 |
| Record the T2 (CHIRPS, gridMET) terms and the Wells and `pdi.f` licence status for the data availability statement | #1643, #1644 |
| Upstream acknowledgments and any co-authors | [#1608](https://github.com/monocongo/climate_indices/issues/1608) |
| Add the [protocol safeguards](protocol.md#safeguards) to A's competing-interest statement, which #1609 requires, and name only those the finished studies met | Maintainer, #1609, #1643 |
| Add or remove data providers in A's and B's acknowledgments (see the note after A's) | #1643, #1644 |
| Confirm "is responsible for the evaluation protocol, and directed the studies". [protocol.md](protocol.md#safeguards) and [palmer-comparison-prereg.md](palmer-comparison-prereg.md) say the maintainer wrote the protocol and ran the studies; align them with the approved wording | Maintainer, #1609 |
| Check that each statement is still true of the finished draft, including whether AI tools produced figures or figure scripts | #1643, #1644 |
| Complete C's AI statement and draft its competing-interest, funding, authorship and acknowledgment statements, if C proceeds | #1645 |
