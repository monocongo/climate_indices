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
| May A conclude that another package is preferable for an index? | Yes, per index, on the pre-registered criteria of [protocol.md](protocol.md), which has no composite score |
| Authors | The maintainer only for now; co-authors only for a substantive contribution, decided per paper after REFIMPL-06 (#1608) |
| Open-access fees | Can be paid for both papers |
| Venue B | *Geoscientific Model Development* (GMD); fallback *Journal of Hydrometeorology* (JHM) |
| Venue A | JHM; fallback *Journal of Applied Meteorology and Climatology* (JAMC) |
| AMS meeting poster | Optional complement for either paper, not a venue; see [Meeting poster](#meeting-poster) |

## Paper B: Palmer validation, provenance and performance (submitted first)

**Working claim.** An open Palmer implementation whose standard path follows NCEI `pdi.f` and whose self-calibrating path follows the Wells recursion reproduces the published and operational numbers it can be tested against, documents where the two recursion lineages disagree and why, and runs identically in Python and Rust.
This is a working claim, not a finding: the operational-product part waits on #1633, which has no result yet.

Three supporting results that exist today:

1. The two recursions disagree on 6.316% of months by up to 8.135 PDSI units on identical inputs, and six code-level differences explain every disagreeing month (REFIMPL-29, [#1631](https://github.com/monocongo/climate_indices/issues/1631), [PR #1658](https://github.com/monocongo/climate_indices/pull/1658)).
2. Each Palmer stage was checked against numbers printed in Palmer (1965); the `pdsi()` recursion reproduces the printed X in 32 of 40 months and the other 8 follow from three arithmetic inconsistencies in the print (REFIMPL-28, [#1630](https://github.com/monocongo/climate_indices/issues/1630), [PR #1674](https://github.com/monocongo/climate_indices/pull/1674)).
3. The Rust and Python Palmer paths agree on all five release targets: byte-identical on four, within 7.4e-14 on Linux x86-64, with the difference attributed to the platform `log10` (REFIMPL-34, [#1636](https://github.com/monocongo/climate_indices/issues/1636), [PR #1672](https://github.com/monocongo/climate_indices/pull/1672), [PR #1713](https://github.com/monocongo/climate_indices/pull/1713)).

Results still owed, with the ticket that owns each: the 344-division cross-implementation comparison (#1633), the sensitivity study (#1634), the scPDSI external-product and convergence decisions (#1635), the performance benchmark (#1637), and the gridded demonstration (#1638, #1639).
The equation-to-code record (REFIMPL-26, #1628) and the legacy-issue triage (#1640) are done and supply provenance, not results.

**Manuscript type.** GMD *development and technical paper* (technical developments relating to model improvements), or a *model description paper* if the maintainer prefers a user manual and a named, versioned release in the title. The choice is made when drafting starts (#1644).
**Fallback.** JHM *Article* (7,500-word limit); a JHM *Data Technical Article* fits only the gridded dataset (#1639).

## Paper A: SPI, SPEI and PET intercomparison (submitted second)

**Working claim.** Differences between packages decompose into documented method choices, undocumented conventions and defects, and on the pre-registered criteria the best implementation per index is X, which may be another package.
X is not known; no study has run.

Three supporting results that exist today:

1. Gamma standardization with Thom's closed form is reachable in five implementations with two mutually independent triples, while SPEI and non-parametric standardization have none (REFIMPL-09, [#1611](https://github.com/monocongo/climate_indices/issues/1611), [PR #1671](https://github.com/monocongo/climate_indices/pull/1671)).
2. Of 177 implementation pairs classed from source, 6 are derived, 22 validated against, 33 share a numerical routine, 66 are independent and 50 are unknown (REFIMPL-04, [#1606](https://github.com/monocongo/climate_indices/issues/1606), [PR #1667](https://github.com/monocongo/climate_indices/pull/1667)).
3. The `xclim` 1.0.0 adapter matches `climate_indices` gamma SPI-3 within 1.1e-14 on its fixture with `APP` and `floc=0`, while the two score an all-zero calendar month at opposite extremes and four `xclim` PET methods return wrong values without error on monthly input (REFIMPL-12, [#1614](https://github.com/monocongo/climate_indices/issues/1614), [PR #1715](https://github.com/monocongo/climate_indices/pull/1715)).

Results still owed: the adapters (#1615, #1616, #1617), the inputs (#1718 to #1721, #1723), and the studies #1619 to #1625.
Because A may name another package, the conflict of interest is disclosed (REFIMPL-07, #1609).

**Manuscript type.** JHM *Article* (7,500-word limit on body text, acknowledgments and appendixes, with a written justification for more).
**Fallback.** JAMC; its article types and length limits were not retrieved, see [Unverified](#unverified).
**Ordering rule.** A GMD *model evaluation* paper needs its model described in a published or in-review paper. A goes to JHM, so B does not gate A on that rule. B first is a choice, and the later paper can cite the earlier.

## Paper C (deferred)

The JOSS software paper (#1645) stays open and conditional. JOSS requires "evidence that the software is being used for research", a repository public for more than six months with active development, a 750 to 1,750-word paper with a research impact statement and an AI usage disclosure, and has no fees.
Revisit after B or A has a result to cite, or if the maintainer wants a citable software record sooner.

## Venue policies

Each row names the page it came from. "Read" means the page text was fetched. "Search" means a web-search summary of the page, because direct fetches of every `ametsoc.org` page returned HTTP 403; confirm those against the page before submission. Accessed 2026-12-01.

| Venue | Manuscript type and length | Code and data policy | AI policy | Fees |
| --- | --- | --- | --- | --- |
| GMD (B) | [Seven types](https://www.geoscientific-model-development.net/about/manuscript_types.html) including model description and development and technical papers (read). No length limit found on the readable parts of the page | Source code "must be published on a persistent public archive with a unique identifier or be uploaded to the supplement", preferably "a data repository with an associated DOI"; a "Code availability" section is required; personal websites do not suffice ([manuscript types](https://www.geoscientific-model-development.net/about/manuscript_types.html), read). The [code and data policy page](https://www.geoscientific-model-development.net/policies/code_and_data_policy.html) body was not readable | [AI policy](https://www.geoscientific-model-development.net/policies/ai_policy.html) (read): assistive use (grammar, spelling) needs no declaration; generative use must be declared in Methods or Acknowledgements with the tool and purpose; "Generative AI must not be used for text or interpretations"; authors certify the declaration at registration | [APC page](https://www.geoscientific-model-development.net/about/article_processing_charges.html) read, amount not visible. Search results disagree (EUR 1,600 net per paper on the official page per search; EUR 1,782 to 1,980 on others); confirm at submission. 10% discount for EGU members from 2025 submissions |
| JHM (B fallback, A) | [JHM Article](https://www.ametsoc.org/ams/publications/journals/journal-of-hydrometeorology/): 7,500 words for body text, acknowledgments and appendixes; Data Technical Articles for freely available datasets (search) | [AMS data and software policy](https://www.ametsoc.org/ams/publications/ethical-guidelines-and-ams-policies/data-and-software-policy-guidelines-for-ams-publications/): archive data and software in FAIR-aligned repositories, cite them with persistent identifiers in an Availability Statement after Acknowledgments (search) | [AMS author disclosure](https://www.ametsoc.org/ams/publications/ethical-guidelines-and-ams-policies/author-disclosure-and-obligations/): AI tools cannot be authors; substantive AI use in writing, figures, or data analysis must be disclosed with the tool and how it was used (search) | [Page charges](https://www.ametsoc.org/ams/publications/author-information/page-charges-waivers-and-fees/): USD 120 per typeset page plus USD 1,300 for Open Choice; no page charge or Open Choice fee for Data Technical Articles submitted through June 2026 (search; dates not shown) |
| JAMC (A fallback) | Not retrieved | Same AMS policy as JHM | Same AMS policy as JHM | Not retrieved |
| JOSS (C) | [750 to 1,750 words](https://joss.readthedocs.io/en/latest/paper.html) with required Summary, Statement of need, State of the field, Software design, Research impact statement and AI usage disclosure (read) | OSI-open source; repository public more than six months ([submitting](https://joss.readthedocs.io/en/latest/submitting.html), read) | [AI usage policy](https://joss.readthedocs.io/en/latest/policies.html) (read): state whether generative AI was used, with tools, versions, scope and a human verification confirmation | No fees (read) |

### Meeting poster

The 2027 AMS Annual Meeting (10 to 14 January 2027, Denver) abstract deadline was 11 August 2026 and has passed ([important dates](https://annual.ametsoc.org/2027/about/important-dates-overall-timeline/), search). A poster for the next meeting can complement either paper if the maintainer wants one. Whether a poster or extended abstract counts as prior publication for AMS journals was not retrieved. It does not change the venue choices above.

## Unverified

- JAMC article types, length limit and fees; every AMS page returned HTTP 403 to a direct fetch, so the AMS rows rest on search summaries.
- The GMD code and data policy body, any GMD length limit, and the GMD APC amount.
- AMS prior-publication policy for conference posters.
- The AI-policy fit, below.

## Open risks for the maintainer

- **GMD's AI policy forbids generative AI "for text or interpretations".** If any manuscript text or interpretation of B would be produced with generative AI, B does not fit GMD as written and the primary venue changes to JHM, whose policy requires disclosure but states no prohibition in the summary retrieved. REFIMPL-07 (#1609) decides the disclosure and should settle this before drafting.
- The B-first order puts the documented-defects paper before the paper that may name a better package; if #1633 is negative on the headline claim, B's claim must be reworded, not the order.

## Deferred pieces

| Piece | Owner |
| --- | --- |
| Manuscript text for A and B | #1643, #1644 |
| JOSS paper, if pursued | #1645 |
| Disclosure of AI assistance, authorship and conflict of interest | #1609 |
| Co-author and reviewer invitations | #1608 |
| Archive and DOI for code and data (both venues require one) | #1641 |
| Reported results the claims name | #1619 to #1625, #1633 to #1639 |

## Status

Proposed. Approval is the maintainer's written acceptance of this file; until then it binds no ticket. Approval does not close #1603.
