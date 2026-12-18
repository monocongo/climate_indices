# Paper portfolio for the reference-implementation studies (REFIMPL-01)

Issue: [REFIMPL-01](https://github.com/monocongo/climate_indices/issues/1603), part of the [reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602).
Status: **proposed**. The decisions below were given by the maintainer on 2026-12-01, except the change of venue B on 2026-12-04 and the [amendment of 2026-12-18](#amendment-of-2026-12-18-paper-b-first-narrowed); the document takes effect when the maintainer approves it in writing (see [Status](#status)).
Date: 2026-12-01; amended 2026-12-04 and 2026-12-18.

This document chooses the outputs, their claims, venues, authors and order.
It drafts no manuscript text, reports no new result, and upgrades no evidence status in [`VALIDATION.md`](../../../VALIDATION.md).

## Decisions

| Question | Decision (maintainer, 2026-12-01; venue B 2026-12-04) |
| --- | --- |
| Outputs | Paper A (intercomparison) and paper B (Palmer). The JOSS software paper (C) is deferred, see [Paper C](#paper-c-deferred) |
| Order | B first, then A. Since 2026-12-18, A is parked until B is submitted |
| Scope of B | Since 2026-12-18: the standard family only (PDSI, PHDI, PMDI, Z-Index) and the recursion divergence. scPDSI is a limitations paragraph, and there is no sensitivity study |
| Audience | Research-software users choosing an implementation |
| May A conclude that another package is preferable for an index? | Yes, for a stated use and against the relevant pre-registered criteria. Report each [criterion](protocol.md#criteria) separately, with no overall rank or score. |
| Authors | The maintainer only for now; co-authors only for a substantive contribution, decided per paper after REFIMPL-06 (#1608) |
| Open-access fees | Can be paid for both papers. Confirm the [applicable fees](#venue-policies) before submission. |
| Venue B | *Journal of Hydrometeorology* (JHM); fallback *Journal of Applied Meteorology and Climatology* (JAMC). Changed on 2026-12-04 from *Geoscientific Model Development* (GMD), because of the [GMD AI policy](disclosures.md#gmd-considered-and-not-chosen) |
| Venue A | JHM; fallback *Journal of Applied Meteorology and Climatology* (JAMC) |
| AMS meeting poster | Optional complement for either paper, not a venue; see [Meeting poster](#meeting-poster) |

## Paper B: Palmer validation, provenance and performance (submitted first)

**Working claim.** The open Palmer implementation quantifies agreement with reference results, explains differences between recursion lineages, and gives equivalent Python and Rust results on tested release targets.
This is a working claim, not a finding. Since the [amendment of 2026-12-18](#amendment-of-2026-12-18-paper-b-first-narrowed) it covers the standard family only: B makes no validation claim for scPDSI. The standard path follows NCEI `pdi.f`, and the self-calibrating path follows the Wells recursion.
The standard-path PDSI comparison with operational nClimDiv gives a pooled median absolute difference of 0.0127 across 344 divisions (qualified external validation in [`VALIDATION.md`](../../../VALIDATION.md)).
The cross-implementation comparison (#1633; tag `prereg/1633-1`, created and pushed on 2026-12-06, [Amendment 1](palmer-comparison-prereg.md#amendments); no hypothesis uses nClimDiv) has its results in [`palmer-comparison.md`](palmer-comparison.md). The project has not adopted an external scPDSI product for validation. A global comparison for characterization only is planned (#1740, [decision](scpdsi-decisions.md)); since 2026-12-18 it follows B's submission and is not part of B.

Three supporting results that exist today:

1. At `46481c48`, before the end-of-record fix, the two recursions disagreed on 6.316% of division-months by up to 8.135 PDSI units. The [study](palmer-recursion-divergence.md#results) used matched Z-Index inputs and national duration factors across 344 divisions. Harmonizing the recursion rules removed all differences above the study threshold in that configuration (REFIMPL-29, [#1631](https://github.com/monocongo/climate_indices/issues/1631)).
2. Each Palmer stage was checked against numbers printed in Palmer (1965); the `pdsi()` recursion reproduces the printed X within 0.02 in 32 of 40 months and the other 8 follow from three arithmetic inconsistencies in the print (REFIMPL-28, [#1630](https://github.com/monocongo/climate_indices/issues/1630), [PR #1674](https://github.com/monocongo/climate_indices/pull/1674)).
3. On the 344-division fixture, Rust and Python Palmer outputs were byte-identical on four release targets. The largest absolute difference on Linux x86-64 was 7.4e-14, and its cause was not established. Neither backend produced identical outputs across targets. A `log10` substitution explained the Python output differences between macOS arm64 and Linux aarch64. The [study](palmer-rust-parity.md) infers the cause of the other differences (REFIMPL-34, [#1636](https://github.com/monocongo/climate_indices/issues/1636)).

Results still owed, with the ticket that owns each: the second-machine rerun of the gridded demonstration (#1639), the month of each difference, which Figure 2 needs (#1895), and the build that isolates the `pdi.f` carry-over (#1942). The performance benchmark (#1637) and the gridded prototype (#1638) are done. Since 2026-12-18 the sensitivity study (#1634) and the global scPDSI comparison (#1740) are not owed for B; they follow its submission.
The equation-to-code record (REFIMPL-26, #1628) and the legacy-issue triage (#1640) are done and supply provenance, not results.

**Manuscript type.** JHM *Article* (7,500 words per a search summary of the AMS page; confirm before submission); a JHM *Data Technical Article* fits only the gridded dataset (#1639).
**Fallback.** JAMC *Article* (7,500 words per a search summary of the JAMC page; confirm against the journal page).
**Authors.** The maintainer; co-authors per the Decisions table, after REFIMPL-06 ([#1608](https://github.com/monocongo/climate_indices/issues/1608)).

## Paper A: SPI, SPEI and PET intercomparison (submitted second)

**Working claim.** Differences between packages reflect documented method choices, undocumented conventions and defects that can inform recommendations for particular uses of each index.
No full study has run. Report results separately on the criteria pre-registered for each study. Recommend a package only where those results support a stated use.

Three supporting results that exist today:

1. Five implementations support Gamma standardization with Thom's closed form. They form two independent triples, but neither triple aligns on all method choices. The [method matrix](method-matrix.md) found no independent triple for SPEI or non-parametric standardization (REFIMPL-09, [#1611](https://github.com/monocongo/climate_indices/issues/1611), [PR #1671](https://github.com/monocongo/climate_indices/pull/1671)).
2. Of 177 implementation pairs classed from source, 7 are derived, 22 validated against, 32 share a numerical routine, 66 are independent and 50 are unknown (REFIMPL-04, [#1606](https://github.com/monocongo/climate_indices/issues/1606), [PR #1667](https://github.com/monocongo/climate_indices/pull/1667)).
3. The `xclim` 1.0.0 adapter matches `climate_indices` gamma SPI-3 within 1.1e-14 on its fixture with `APP` and `floc=0`, while the two score an all-zero calendar month at opposite extremes and four `xclim` PET methods return wrong values without error on monthly input (REFIMPL-12, [#1614](https://github.com/monocongo/climate_indices/issues/1614), [PR #1715](https://github.com/monocongo/climate_indices/pull/1715)).

Results still owed: the adapters (#1615, #1616, #1617), the inputs (#1718 to #1721, #1723), the open check of a suspected sign error in February 1936 T1 temperatures in 12 climate divisions ([#1722](https://github.com/monocongo/climate_indices/issues/1722); settle it or treat the values explicitly before any study uses T1 temperature), and the studies #1619 to #1625.
Disclose that the maintainer develops one of the packages under comparison (REFIMPL-07, #1609).

**Manuscript type.** JHM *Article* (7,500 words on body text, acknowledgments and appendixes, per a search summary of the AMS page; confirm before submission).
**Fallback.** JAMC *Article* (7,500 words per a search summary of the JAMC page; confirm against the journal page).
**Authors.** The maintainer; co-authors per the Decisions table, after REFIMPL-06 ([#1608](https://github.com/monocongo/climate_indices/issues/1608)).
**Ordering.** The maintainer chose to submit B first, so A can cite B if it is available.

## Paper C (deferred)

The JOSS software paper (#1645) stays open and conditional. JOSS requires [evidence of research use and active public development](https://joss.readthedocs.io/en/latest/submitting.html) and [recommends 750 to 1,750 words](https://joss.readthedocs.io/en/latest/paper.html).
Revisit after B or A has a result to cite, or if the maintainer wants a citable software record sooner. If Paper C proceeds, arrange the repository archive before acceptance. See [Venue policies](#venue-policies).

## Venue policies

Each row names the page it came from. "Read" means the page text was fetched. "Search" means a web-search summary of the page, because direct fetches of every `ametsoc.org` page returned HTTP 403; confirm those against the page before submission. Accessed 2026-12-01, except the AMS AI wording, which the maintainer copied from the page on 2026-12-04.

| Venue | Manuscript type and length | Code and data policy | AI policy | Fees |
| --- | --- | --- | --- | --- |
| GMD (not chosen) | [Seven types](https://www.geoscientific-model-development.net/about/manuscript_types.html), including model description and development and technical papers (read). No length limit found on that page. | Cite the frozen, precise versions of the associated code and data in a "Code and data availability" section. Use a persistent public archive; a DOI is usual but not required. A supplement can be appropriate for code fragments. The code licence should conform to the Open Source Definition. For material that cannot be archived publicly for reasons outside the authors' control, state the restrictions and give editors and reviewers confidential access. Archive the rest publicly. Access is due at preprint submission, with no embargo ([code and data policy](https://www.geoscientific-model-development.net/policies/code_and_data_policy.html), read). | [AI policy](https://www.geoscientific-model-development.net/policies/ai_policy.html) (read): assistive edits to sentence structure, readability, punctuation, grammar and spelling need no declaration. Generative AI is not permitted for manuscript text or interpretations. The policy permits illustrations and schematics if the authors cite the tool. Declare the tool, purpose and scope in Methods or Acknowledgements and certify the declaration at registration. | [APC page](https://www.geoscientific-model-development.net/about/article_processing_charges.html) (read): full-length articles submitted from 1 January 2025 have a list price of EUR 1,980 net, or EUR 1,782 for eligible EGU members at the standard country rate. The earlier EUR 1,600 rate was for submissions before 2025. Confirm the applicable fee at submission. |
| JHM (B, A) | [JHM Article](https://www.ametsoc.org/ams/publications/journals/journal-of-hydrometeorology/): 7,500 words for body text, acknowledgments and appendixes; Data Technical Articles for freely available datasets (search) | [AMS data and software policy](https://www.ametsoc.org/ams/publications/ethical-guidelines-and-ams-policies/data-and-software-policy-guidelines-for-ams-publications/): archive data and software in FAIR-aligned repositories, cite them with persistent identifiers in an Availability Statement after Acknowledgments (search) | [AMS author disclosure](https://www.ametsoc.org/ams/publications/ethical-guidelines-and-ams-policies/author-disclosure-and-obligations/): AI tools cannot be authors; substantive AI use in writing, images or graphical elements, or the collection and analysis of data must be disclosed with the tool and how it was used ([quoted](disclosures.md#policy)) | [Page charges](https://www.ametsoc.org/ams/publications/author-information/page-charges-waivers-and-fees/): USD 120 per typeset page plus USD 1,300 for Open Choice; a search summary said Data Technical Articles had no page charge or Open Choice fee for submissions through June 2026; that date has passed, so treat the waiver as not in force (search; all figures unconfirmed) |
| JAMC (fallback for B and A) | [JAMC Article](https://www.ametsoc.org/ams/publications/journals/journal-of-applied-meteorology-and-climatology/): 7,500 words for body text, acknowledgments and appendixes (search). Confirm directly. | [AMS data and software policy](https://www.ametsoc.org/ams/publications/ethical-guidelines-and-ams-policies/data-and-software-policy-guidelines-for-ams-publications/) applies across AMS journals (search). | [AMS author disclosure](https://www.ametsoc.org/ams/publications/ethical-guidelines-and-ams-policies/author-disclosure-and-obligations/) applies across AMS journals ([quoted](disclosures.md#policy)). | Not retrieved |
| JOSS (C) | [750 to 1,750 words](https://joss.readthedocs.io/en/latest/paper.html) recommended, with required Summary, Statement of need, State of the field, Software design, Research impact statement and AI usage disclosure (read) | OSI-open source; repository public for more than six months with active development ([submitting](https://joss.readthedocs.io/en/latest/submitting.html), read). Archive the submission repositories before acceptance. Reviewers must be able to reproduce any original analysis, including access to its data ([policies](https://joss.readthedocs.io/en/latest/policies.html), read). | [AI usage policy](https://joss.readthedocs.io/en/latest/policies.html) (read): state whether generative AI was used, with tools, versions, scope and a human verification confirmation. | No fees ([submitting](https://joss.readthedocs.io/en/latest/submitting.html), read). |

### Meeting poster

A search summary of the [2027 AMS Annual Meeting dates](https://annual.ametsoc.org/2027/about/important-dates-overall-timeline/) gave 10 to 14 January 2027 in Denver and an abstract deadline of 11 August 2026, which has passed (search only; the meeting and its deadline are unconfirmed). A poster at a later annual meeting can complement either paper if the maintainer wants one. Whether a poster or extended abstract counts as prior publication for AMS journals was not retrieved. It does not change the venue choices above.

## Unverified

- Direct confirmation of the JHM and JAMC Article types and length limits, the AMS data policy, fees, and the Data Technical Article waiver. The AMS pages returned HTTP 403. The table marks facts from search summaries.
- The 2027 AMS meeting dates and abstract deadline, and the AMS prior-publication policy for conference posters.

## Open risks for the maintainer

- **B must fit a JHM *Article*.** Its planned scope was wide and the limit is 7,500 words (search summary). The [amendment of 2026-12-18](#amendment-of-2026-12-18-paper-b-first-narrowed) cut the scope, and [`paper/palmer/`](../../../paper/palmer/README.md) holds a word budget for each section. Check the limit on the AMS page; if the draft still runs over, cut, split, or submit over length with a justification and a request for Chief Editor approval (search summary, 2026-12-04) (#1644).
- **AMS expects archived data and software with persistent identifiers** (search summary). Prepare the archive before submission (#1641).
- If #1633 does not support the working claim, revise the claim for B. The maintainer's choice to submit B first still applies.

## Deferred pieces

| Piece | Owner |
| --- | --- |
| Manuscript text for A and B | #1643, #1644 |
| JOSS paper, if pursued | #1645 |
| Disclosure of AI assistance, authorship and conflict of interest ([disclosures.md](disclosures.md)) | #1609 |
| Co-author and reviewer invitations | #1608 |
| Archive and persistent identifiers for Papers A and B | #1641 |
| Reported results the claims name | B: #1639, #1895, #1942. After B is submitted: #1634, #1740, and for A #1619 to #1625 |

## Amendment of 2026-12-18: Paper B first, narrowed

Maintainer decisions of 2026-12-18. Driving every ticket to a pull request before any manuscript text existed was too slow, so the work is narrowed to what B needs and drafting starts. The [map](https://github.com/monocongo/climate_indices/issues/1602) lists the tickets by priority.

1. **Standard family only.** B validates PDSI, PHDI, PMDI and Z-Index, and keeps the divergence between the `pdi.f` and Wells recursions. scPDSI is a limitations paragraph: experimental since 3.4.0, lineage disclosed, rewrite under way ([#1765](https://github.com/monocongo/climate_indices/issues/1765)). #1765 and the global comparison ([#1740](https://github.com/monocongo/climate_indices/issues/1740)) no longer block the draft ([#1644](https://github.com/monocongo/climate_indices/issues/1644)). [Decision 1 of REFIMPL-33](scpdsi-decisions.md) says that the Palmer paper needs the global comparison and that #1740 blocks the manuscript. This amendment supersedes both for B: the comparison is not part of B. That file is not edited.
2. **No sensitivity study.** [#1634](https://github.com/monocongo/climate_indices/issues/1634) becomes a limitation sentence and a follow-up.
3. **A is parked** until B is submitted. The go/no-go memo ([#1809](https://github.com/monocongo/climate_indices/issues/1809)) moves with it, and the day-90 review ([#1813](https://github.com/monocongo/climate_indices/issues/1813)) runs on B's evidence.
4. **Drafting starts now**, in JHM *Article* format (7,500 words, still to be confirmed on the AMS page), in parallel with the remaining tickets. AI tools draft and the maintainer revises, as [disclosures.md](disclosures.md#decisions) records. GMD stays possible only if its AI policy changes.

The manuscript source is [`paper/palmer/`](../../../paper/palmer/README.md). By the same decision scPDSI is out of B's tables and figures: they carry the standard-family pairs only, and the gridded demonstration has no scPDSI panel. The scPDSI hypotheses registered for REFIMPL-31 stay in the record: [`palmer-comparison.md`](palmer-comparison.md#registered-results) reports them, and B says so in one sentence. The generator still writes every registered pair; [#1642](https://github.com/monocongo/climate_indices/issues/1642) owns the change.

## Status

Proposed. The portfolio takes effect when the maintainer accepts this file in writing. After approval, record the decisions under "Decisions so far" in the [reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602). Confirm the remaining venue requirements before closing [#1603](https://github.com/monocongo/climate_indices/issues/1603).
