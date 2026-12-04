# Paper portfolio for the reference-implementation studies (REFIMPL-01)

Issue: [REFIMPL-01](https://github.com/monocongo/climate_indices/issues/1603), part of the [reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602).
Status: **proposed**. The decisions below were given by the maintainer on 2026-12-01; the document takes effect when the maintainer approves it in writing (see [Status](#status)).
Date: 2026-12-01.

This document chooses the outputs, their claims, venues, authors and order.
It drafts no manuscript text, reports no new result, and upgrades no evidence status in [`VALIDATION.md`](../../../VALIDATION.md).

## Decisions

| Question | Decision (maintainer, 2026-12-01) |
| --- | --- |
| Outputs | Paper A (intercomparison) and paper B (Palmer). The JOSS software paper (C) is deferred, see [Paper C](#paper-c-deferred) |
| Order | B first, then A |
| Audience | Research-software users choosing an implementation |
| May A conclude that another package is preferable for an index? | Yes, for a stated use and against the relevant pre-registered criteria. Report each [criterion](protocol.md#criteria) separately, with no overall rank or score. |
| Authors | The maintainer only for now; co-authors only for a substantive contribution, decided per paper after REFIMPL-06 (#1608) |
| Open-access fees | Can be paid for both papers. Confirm the [applicable fees](#venue-policies) before submission. |
| Venue B | *Geoscientific Model Development* (GMD); fallback *Journal of Hydrometeorology* (JHM) |
| Venue A | JHM; fallback *Journal of Applied Meteorology and Climatology* (JAMC) |
| AMS meeting poster | Optional complement for either paper, not a venue; see [Meeting poster](#meeting-poster) |

## Paper B: Palmer validation, provenance and performance (submitted first)

**Working claim.** The open Palmer implementation quantifies agreement with reference results, explains differences between recursion lineages, and gives equivalent Python and Rust results on tested release targets.
This is a working claim, not a finding. The standard path follows NCEI `pdi.f`, and the self-calibrating path follows the Wells recursion.
The standard-path PDSI comparison with operational nClimDiv gives a pooled median absolute difference of 0.0127 across 344 divisions (qualified external validation in [`VALIDATION.md`](../../../VALIDATION.md)).
The cross-implementation comparison (#1633; the pre-registration file is merged in [PR #1716](https://github.com/monocongo/climate_indices/pull/1716), but its annotated tag `prereg/1633-1` does not exist yet, so under [protocol.md](protocol.md) it is not yet pre-registered; no hypothesis uses nClimDiv) has no result yet. The project has not adopted an external scPDSI product for validation. A global comparison for characterization only is planned (#1740, [decision](scpdsi-decisions.md)).

Three supporting results that exist today:

1. At `46481c48`, before the end-of-record fix, the two recursions disagreed on 6.316% of division-months by up to 8.135 PDSI units. The [study](palmer-recursion-divergence.md#results) used matched Z-Index inputs and national duration factors across 344 divisions. Harmonizing the recursion rules removed all differences above the study threshold in that configuration (REFIMPL-29, [#1631](https://github.com/monocongo/climate_indices/issues/1631)).
2. Each Palmer stage was checked against numbers printed in Palmer (1965); the `pdsi()` recursion reproduces the printed X within 0.02 in 32 of 40 months and the other 8 follow from three arithmetic inconsistencies in the print (REFIMPL-28, [#1630](https://github.com/monocongo/climate_indices/issues/1630), [PR #1674](https://github.com/monocongo/climate_indices/pull/1674)).
3. On the 344-division fixture, Rust and Python Palmer outputs were byte-identical on four release targets. The largest absolute difference on Linux x86-64 was 7.4e-14, and its cause was not established. Neither backend produced identical outputs across targets. A `log10` substitution explained the Python output differences between macOS arm64 and Linux aarch64. The [study](palmer-rust-parity.md) infers the cause of the other differences (REFIMPL-34, [#1636](https://github.com/monocongo/climate_indices/issues/1636)).

Results still owed, with the ticket that owns each: the 344-division cross-implementation comparison (#1633), the sensitivity study (#1634), the global scPDSI comparison (#1740), the performance benchmark (#1637), and the gridded demonstration (#1638, #1639).
The equation-to-code record (REFIMPL-26, #1628) and the legacy-issue triage (#1640) are done and supply provenance, not results.

**Manuscript type.** GMD *development and technical paper*, or *model description paper* for a comprehensive description. [GMD requires](https://www.geoscientific-model-development.net/about/manuscript_types.html) the model name and version in the title of a single-model technical paper. A model description title must include the model name and the version or another unique identifier. A model description should include the main paper, a user manual and the source code. Choose the type when drafting starts (#1644).
**Fallback.** JHM *Article* (7,500 words per a search summary of the AMS page; confirm before submission); a JHM *Data Technical Article* fits only the gridded dataset (#1639).
**Authors.** The maintainer; co-authors per the Decisions table, after REFIMPL-06 ([#1608](https://github.com/monocongo/climate_indices/issues/1608)).

## Paper A: SPI, SPEI and PET intercomparison (submitted second)

**Working claim.** Differences between packages reflect documented method choices, undocumented conventions and defects that can inform recommendations for particular uses of each index.
No full study has run. Report results separately on the criteria pre-registered for each study. Recommend a package only where those results support a stated use.

Three supporting results that exist today:

1. Five implementations support Gamma standardization with Thom's closed form. They form two independent triples, but neither triple aligns on all method choices. The [method matrix](method-matrix.md) found no independent triple for SPEI or non-parametric standardization (REFIMPL-09, [#1611](https://github.com/monocongo/climate_indices/issues/1611), [PR #1671](https://github.com/monocongo/climate_indices/pull/1671)).
2. Of 177 implementation pairs classed from source, 6 are derived, 22 validated against, 33 share a numerical routine, 66 are independent and 50 are unknown (REFIMPL-04, [#1606](https://github.com/monocongo/climate_indices/issues/1606), [PR #1667](https://github.com/monocongo/climate_indices/pull/1667)).
3. The `xclim` 1.0.0 adapter matches `climate_indices` gamma SPI-3 within 1.1e-14 on its fixture with `APP` and `floc=0`, while the two score an all-zero calendar month at opposite extremes and four `xclim` PET methods return wrong values without error on monthly input (REFIMPL-12, [#1614](https://github.com/monocongo/climate_indices/issues/1614), [PR #1715](https://github.com/monocongo/climate_indices/pull/1715)).

Results still owed: the adapters (#1615, #1616, #1617), the inputs (#1718 to #1721, #1723), the open check of a suspected sign error in February 1936 T1 temperatures in 12 climate divisions ([#1722](https://github.com/monocongo/climate_indices/issues/1722); settle it or treat the values explicitly before any study uses T1 temperature), and the studies #1619 to #1625.
Disclose that the maintainer develops one of the packages under comparison (REFIMPL-07, #1609).

**Manuscript type.** JHM *Article* (7,500 words on body text, acknowledgments and appendixes, per a search summary of the AMS page; confirm before submission).
**Fallback.** JAMC *Article* (7,500 words per a search summary of the JAMC page; confirm against the journal page).
**Authors.** The maintainer; co-authors per the Decisions table, after REFIMPL-06 ([#1608](https://github.com/monocongo/climate_indices/issues/1608)).
**Ordering rule.** [GMD requires a separate description](https://www.geoscientific-model-development.net/about/manuscript_types.html) for a stand-alone model evaluation. The description can already be under review. This requirement does not apply to A at JHM. The maintainer chose to submit B first, so A can cite B if it is available.

## Paper C (deferred)

The JOSS software paper (#1645) stays open and conditional. JOSS requires [evidence of research use and active public development](https://joss.readthedocs.io/en/latest/submitting.html) and [recommends 750 to 1,750 words](https://joss.readthedocs.io/en/latest/paper.html).
Revisit after B or A has a result to cite, or if the maintainer wants a citable software record sooner. If Paper C proceeds, arrange the repository archive before acceptance. See [Venue policies](#venue-policies).

## Venue policies

Each row names the page it came from. "Read" means the page text was fetched. "Search" means a web-search summary of the page, because direct fetches of every `ametsoc.org` page returned HTTP 403; confirm those against the page before submission. Accessed 2026-12-01.

| Venue | Manuscript type and length | Code and data policy | AI policy | Fees |
| --- | --- | --- | --- | --- |
| GMD (B) | [Seven types](https://www.geoscientific-model-development.net/about/manuscript_types.html), including model description and development and technical papers (read). No length limit found on that page. | Cite the frozen, precise versions of the associated code and data in a "Code and data availability" section. Use a persistent public archive; a DOI is usual but not required. A supplement can be appropriate for code fragments. The code licence should conform to the Open Source Definition. For material that cannot be archived publicly for reasons outside the authors' control, state the restrictions and give editors and reviewers confidential access. Archive the rest publicly. Access is due at preprint submission, with no embargo ([code and data policy](https://www.geoscientific-model-development.net/policies/code_and_data_policy.html), read). | [AI policy](https://www.geoscientific-model-development.net/policies/ai_policy.html) (read): assistive edits to sentence structure, readability, punctuation, grammar and spelling need no declaration. Generative AI is not permitted for manuscript text or interpretations. The policy permits illustrations and schematics if the authors cite the tool. Declare the tool, purpose and scope in Methods or Acknowledgements and certify the declaration at registration. | [APC page](https://www.geoscientific-model-development.net/about/article_processing_charges.html) (read): full-length articles submitted from 1 January 2025 have a list price of EUR 1,980 net, or EUR 1,782 for eligible EGU members at the standard country rate. The earlier EUR 1,600 rate was for submissions before 2025. Confirm the applicable fee at submission. |
| JHM (B fallback, A) | [JHM Article](https://www.ametsoc.org/ams/publications/journals/journal-of-hydrometeorology/): 7,500 words for body text, acknowledgments and appendixes; Data Technical Articles for freely available datasets (search) | [AMS data and software policy](https://www.ametsoc.org/ams/publications/ethical-guidelines-and-ams-policies/data-and-software-policy-guidelines-for-ams-publications/): archive data and software in FAIR-aligned repositories, cite them with persistent identifiers in an Availability Statement after Acknowledgments (search) | [AMS author disclosure](https://www.ametsoc.org/ams/publications/ethical-guidelines-and-ams-policies/author-disclosure-and-obligations/): AI tools cannot be authors; substantive AI use in writing, figures, or data analysis must be disclosed with the tool and how it was used (search) | [Page charges](https://www.ametsoc.org/ams/publications/author-information/page-charges-waivers-and-fees/): USD 120 per typeset page plus USD 1,300 for Open Choice; a search summary said Data Technical Articles had no page charge or Open Choice fee for submissions through June 2026; that date has passed, so treat the waiver as not in force (search; all figures unconfirmed) |
| JAMC (A fallback) | [JAMC Article](https://www.ametsoc.org/ams/publications/journals/journal-of-applied-meteorology-and-climatology/): 7,500 words for body text, acknowledgments and appendixes (search). Confirm directly. | [AMS data and software policy](https://www.ametsoc.org/ams/publications/ethical-guidelines-and-ams-policies/data-and-software-policy-guidelines-for-ams-publications/) applies across AMS journals (search). | [AMS author disclosure](https://www.ametsoc.org/ams/publications/ethical-guidelines-and-ams-policies/author-disclosure-and-obligations/) applies across AMS journals (search). | Not retrieved |
| JOSS (C) | [750 to 1,750 words](https://joss.readthedocs.io/en/latest/paper.html) recommended, with required Summary, Statement of need, State of the field, Software design, Research impact statement and AI usage disclosure (read) | OSI-open source; repository public for more than six months with active development ([submitting](https://joss.readthedocs.io/en/latest/submitting.html), read). Archive the submission repositories before acceptance. Reviewers must be able to reproduce any original analysis, including access to its data ([policies](https://joss.readthedocs.io/en/latest/policies.html), read). | [AI usage policy](https://joss.readthedocs.io/en/latest/policies.html) (read): state whether generative AI was used, with tools, versions, scope and a human verification confirmation. | No fees ([submitting](https://joss.readthedocs.io/en/latest/submitting.html), read). |

### Meeting poster

A search summary of the [2027 AMS Annual Meeting dates](https://annual.ametsoc.org/2027/about/important-dates-overall-timeline/) gave 10 to 14 January 2027 in Denver and an abstract deadline of 11 August 2026, which has passed (search only; the meeting and its deadline are unconfirmed). A poster at a later annual meeting can complement either paper if the maintainer wants one. Whether a poster or extended abstract counts as prior publication for AMS journals was not retrieved. It does not change the venue choices above.

## Unverified

- Direct confirmation of the JHM and JAMC Article types and length limits, AMS data and AI policies, fees, and the Data Technical Article waiver. The AMS pages returned HTTP 403. The table marks facts from search summaries.
- The 2027 AMS meeting dates and abstract deadline, and the AMS prior-publication policy for conference posters.
- Any GMD length limit. The GMD manuscript-types page does not state one.

## Open risks for the maintainer

- **GMD prohibits generative AI for manuscript text or interpretations.** Resolve whether the planned work for B meets this rule before drafting (REFIMPL-07, #1609). If it does not, use JHM as the primary venue after confirming its policy. A new fallback for B would need a decision.
- **GMD requires code and data access when the preprint is submitted, with no embargo.** Prepare the archive and any required confidential access before submission, not at acceptance.
- If #1633 does not support the working claim, revise the claim for B. The maintainer's choice to submit B first still applies.

## Deferred pieces

| Piece | Owner |
| --- | --- |
| Manuscript text for A and B | #1643, #1644 |
| JOSS paper, if pursued | #1645 |
| Disclosure of AI assistance, authorship and conflict of interest | #1609 |
| Co-author and reviewer invitations | #1608 |
| Archive and persistent identifiers for Papers A and B | #1641 |
| Reported results the claims name | #1619 to #1625, #1633, #1634, #1637 to #1639, #1740 |

## Status

Proposed. The portfolio takes effect when the maintainer accepts this file in writing. After approval, record the decisions under "Decisions so far" in the [reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602). Confirm the remaining venue requirements before closing [#1603](https://github.com/monocongo/climate_indices/issues/1603).
