# Paper A comparator scope (FOCUS-05)

Issue: [FOCUS-05](https://github.com/monocongo/climate_indices/issues/1805), part of [FOCUS-00](https://github.com/monocongo/climate_indices/issues/1801).
Status: **proposed**. The scope freezes when the maintainer merges this file; later changes go under [Amendments](#amendments).
Date: 2026-12-06.
Evidence: [`lineage.json`](lineage.json) and [`lineage.md`](lineage.md) (REFIMPL-04), [`comparators.md`](comparators.md) and [`comparators.lock.yaml`](comparators.lock.yaml) (REFIMPL-03), read at `fb8061e6`.
`lineage.json` cites `climate_indices` at `a7235bf7`, before its clean-room L-moment rewrite, not at `fb8061e6` (see [The library's L-moments are clean-room](#the-librarys-l-moments-are-clean-room)).
Consumer: [FOCUS-06](https://github.com/monocongo/climate_indices/issues/1806), the Paper A pre-registration.

This file names the implementations that Paper A compares and says what each pair's independence class lets the paper claim.
It sets no threshold, sample or hypothesis (FOCUS-06 does), runs nothing, and changes no class in `lineage.json`.

## Decision

The core comparators are xclim, R `SPEI` and `spei` (Vonk).
The secondary comparators are the Climate Engine API and Earth Engine `GRIDMET/DROUGHT`.
Every other comparator for SPI, SPEI or PET that `comparators.md` includes is a supporting comparator.
R `climatekit`, the NDMC SPI Generator and NCL `dim_spi_n` are listed, not scheduled: Paper A runs them only if FOCUS-06 adds them to REFIMPL-17's list and each gets an adapter owner; `standard_precip` for SPEI is likewise listed (with an adapter on main) but not yet named in REFIMPL-19 (see [Not done](#not-done)).
No core pair is classed *independent* for SPI in `lineage.json` as it stands: [the first pair table](#climate_indices-and-the-core) shows none among `climate_indices`, xclim, `spei` and R `SPEI`.
That record predates the library's clean-room L-moment rewrite, which the next section sets out; the rewrite is what would change the SPI answer.
The paper labels every pair with its class, and the class decides the evidence weight, whatever the tier.

## The library's L-moments are clean-room

The library's L-moment code was rewritten from the published equations alone, so that it carries no GPL-3.0 code and the library stays BSD-3-Clause ([#1744](https://github.com/monocongo/climate_indices/issues/1744), [`LICENSE`](../../../LICENSE), [`docs/licensing.md`](../../licensing.md)).
`src/climate_indices/lmoments.py` is "a clean-room implementation of the equations in" Hosking and Wallis (1997), Appendix A, and its docstring says "No GPL source was consulted".
Hosking's Fortran, `lmoments3`, R `lmom` and R `lmomco` were not opened, depended on or used as oracles; the tests use closed forms, exact rational arithmetic, `scipy.stats`, numerical quadrature and the library's own Pearson III zero-mass fit only (`tests/test_lmoments.py`, header).
The Rust kernels `lmoments.rs`, `pearson.rs` and `zero_inflated.rs` render that code and carry the same note.

Paper A keeps what the rewrite bought, in two parts:

- **Licence.** The paper can state that the library's L-moment estimators are clean-room and BSD-3-Clause. The one exception is the Rust log-logistic fit behind SPEI: its GLO step "predates the clean-room rewrite of `climate_indices.lmoments` and has not been derived again" (`crates/climate-indices/src/loglogistic.rs`:8-10; [#1800](https://github.com/monocongo/climate_indices/issues/1800), open). The self-calibrating Palmer path is not clean-room (`docs/licensing.md`; [#1765](https://github.com/monocongo/climate_indices/issues/1765)) and is outside Paper A.
- **Independence.** Implementing the same published equations is not lineage ([`lineage.md`](lineage.md#how-the-method-was-applied), Method). Outside the Rust log-logistic fit, not yet derived again (#1800), the library therefore shares no code with R `lmom`, `lmoments3` or any package that ports Hosking's Fortran, and agreement with those packages compares two independent codes for one published estimator. It shows that both implement the estimator the same way; it does not show that the estimator is right (`VALIDATION.md`).

`lineage.json` has not caught up.
It cites the library at `a7235bf7`, when `lmoments.py` was a translation (#1744 cites commit `edb06b36`, "replaced lmoments3 with equivalent code from new lmoments module"), so its relations for the library record code that main no longer has.
Rule 2 reads that file.
Until `lineage.md` is amended, Paper A would count the library as same-lineage with packages it no longer shares code with, and would lose the independent evidence the rewrite created.
The cells that rest on the translation, by `lineage.json`:

| Index | `climate_indices` with | Class in `lineage.json` | Without the `lmoments.py` relation | Same-lineage after |
| --- | --- | --- | --- | --- |
| SPI | R `SPEI` | shared numerical routine | independent | no |
| SPI | `standard_precip` | shared numerical routine | independent | no |
| SPI | NCL `dim_spi_n` | shared numerical routine | independent | no |
| SPI | R `SEI` | validated against | validated against | no |
| SPI | xclim | validated against | validated against | no |
| SPEI | `standard_precip` | shared numerical routine | independent | no |
| SPEI | R `SEI` | shared numerical routine | independent | no |
| SPEI | R `SPEI` | validated against | validated against | no |
| SPEI | SPEIbase v2.11 | validated against | validated against | no |
| SPEI | xclim | validated against | validated against | no |

The SPI rows use the Pearson III fit, whose Python and Rust forms are both clean-room.
SPI `climate_indices` / R `SPEI`, a core pair, would be the first independent SPI pair in the core.
The SPEI rows hold only once the Rust log-logistic fit is also clean-room (#1800), except `climate_indices` with R `SEI`: R `SEI`'s `lmme` fit excludes log-logistic, so that row does not wait on it.
This file reclassifies nothing; the amendment is the next step (see [Not done](#not-done)).

## Rules

1. A tier sets run priority and how prominently a comparator is reported. It does not set evidence weight.
2. Agreement between two implementations is reported as independent evidence only when `lineage.json` classes the pair *independent* (reader: [`independence_class`](../../../intercomparison/metrics.py)). The class is the strongest over all configurations ([`lineage.md`](lineage.md#amendments), amendment 6), so a study configuration that avoids a recorded relation does not make a pair independent. A pair classed *unknown* is never counted as independent.
3. "Validated" is not used for a comparison between same-lineage implementations (REFIMPL-41, [#1643](https://github.com/monocongo/climate_indices/issues/1643)). A pair is same-lineage when `lineage.json` records a *derived* or *shared numerical routine* relation for it in any configuration, whatever its class; by amendment 8 a pair classed *validated against* can hold one. A *validated against* relation alone records that a comparison was made and does not say the two share code ([`lineage.md`](lineage.md#how-the-method-was-applied), Vocabulary; [finding 7](lineage.md#findings)), so it does not make a pair same-lineage, and under rule 2 it is not independent evidence either.
4. `climate_indices` is a comparator like the others ([`protocol.md`](protocol.md#safeguards)): same adapter interface, no private argument, no unreleased branch.
5. Pins of the other comparators come from `comparators.lock.yaml`; the library's pin is the commit of the FOCUS-06 pre-registration tag. A live service has no snapshot, so a run records the access date and the exact request, commits derived values only, and commits no raw response. Terms for committing provider output are not verified (REFIMPL-06, [#1608](https://github.com/monocongo/climate_indices/issues/1608); its contact table names Climate Engine but not Google/Earth Engine, per [`comparators.md`](comparators.md#deferred)), and SPEIbase v2.11 carries unresolved licensing terms (ODbL 1.0 share-alike on `spei.csic.es` vs. CC-BY 4.0 on Earth Engine; [`comparators.md`](comparators.md#services-and-products)).

## Tiers

Paper A compares SPI, SPEI and PET.
The secondary comparators are run by REFIMPL-20 ([#1622](https://github.com/monocongo/climate_indices/issues/1622)), the CONUS-scale provider study, one of the studies that [`portfolio.md`](portfolio.md#paper-a-spi-spei-and-pet-intercomparison-submitted-second) counts in Paper A.
Its EDDI comparisons are outside this file.

| Tier | Implementation (`lineage.json` id) | Pin | Paper A indices | Adapter on main (under `intercomparison/adapters/`) |
| --- | --- | --- | --- | --- |
| Library | `climate_indices` (`climate_indices`) | the commit of the FOCUS-06 pre-registration tag | SPI, SPEI, PET | `climate_indices_adapter.py` (gamma SPI only) |
| Core | xclim (`xclim`) | 1.0.0 | SPI, SPEI, PET | `xclim/` (no `PWM`; daily input required for `HG85`, `FAO_PM98`) |
| Core | R `SPEI` (`r_spei`) | 1.8.1 | SPI, SPEI, PET | `r_spei/` (only `ub-pwm` returns values; PET without FAO-56, [#1723](https://github.com/monocongo/climate_indices/issues/1723)) |
| Core | `spei` by Vonk (`spei`) | 0.8.3 | SPI, SPEI | `vonk_spei/` |
| Secondary | Climate Engine API `standard_index` (`climate_engine`) | live, accessed 2026-11-18 | SPI, SPEI | `climate_engine_adapter.py` (non-parametric only) |
| Secondary | Earth Engine `GRIDMET/DROUGHT` (`gridmet_drought`) | live, accessed 2026-11-18 | SPI, SPEI | `gridmet_drought_adapter.py` |
| Supporting | `standard_precip` (`standard_precip`) | 2.0.0 | SPI, SPEI | `standard_precip/` |
| Supporting | R `SCI` (`r_sci`) | 1.0-3 | SPI | none |
| Supporting | R `SEI` (`r_sei`) | 0.2.0 | SPI, SPEI | none |
| Supporting | R `climatekit` (`r_climatekit`), provisional | 0.2.3 | SPI | none |
| Supporting | NDMC SPI Generator (`ndmc_spi`) | 1.7.6.0, zip sha256 `ce8f37bc` | SPI | none |
| Supporting | NCL `dim_spi_n` (`ncl`) | 6.6.2, conda-forge linux-64 build `h7a63124_57` | SPI | none |
| Supporting | `pyet` (`pyet`) | 1.5.0 | PET (Hargreaves, FAO-56) | none |
| Supporting | `PyETo` (`pyeto`) | git `79ddd88d`, no release | PET | none |
| Supporting | R `Evapotranspiration` (`r_evapotranspiration`) | 1.16 | PET (Hargreaves, FAO-56) | none |
| Supporting, product | NCEI climdiv SPI (`ncei_climdiv_spi`) | fixture of 2026-09-12 | SPI | fixture |
| Supporting, product | SPEIbase v2.11 (`speibase`) | fixture of 2026-09-17 | SPEI | fixture |

Excluded, as in [`comparators.md`](comparators.md#decision-summary): `precip-index`, `standaRdized`, the SPEI Global Drought Monitor, nClimGrid SPI and MATLAB SDAT.
R `climatekit` is marked *provisional* in `comparators.md` because it is very new, only `ck_spi` was examined, and it has no calibration-period argument; FOCUS-06 decides whether it stays.
The three study tickets for these indices, REFIMPL-17 ([#1619](https://github.com/monocongo/climate_indices/issues/1619)), REFIMPL-19 ([#1621](https://github.com/monocongo/climate_indices/issues/1621)) and REFIMPL-21 ([#1623](https://github.com/monocongo/climate_indices/issues/1623)), name only comparators in these tiers, except the optional stretch in #1621 against the SPEI Global Drought Monitor, which is excluded.
REFIMPL-20 (#1622) names only the two secondary comparators and `climate_indices`.

## Independence evidence

Classes are read from `lineage.json`.
A cell reading "validated against (+ shared routine)" is a pair classed *validated against* that also records a *shared numerical routine* relation ([`lineage.md`](lineage.md#amendments), amendment 8); under rule 3 it is same-lineage.
A plain "validated against" cell records a comparison alone.
The evidence for each class (file, line and quote at the pinned version) is in the matching section of [`lineage.md`](lineage.md#pairs-by-index).

### `climate_indices` and the core

| Pair | SPI | SPEI | PET (all three methods) |
| --- | --- | --- | --- |
| `climate_indices` / xclim | validated against (+ shared routine) | validated against (+ shared routine) | independent |
| `climate_indices` / `spei` | validated against | independent | n/a |
| `climate_indices` / R `SPEI` | shared numerical routine | validated against (+ shared routine) | independent |
| xclim / `spei` | shared numerical routine | shared numerical routine | n/a |
| xclim / R `SPEI` | shared numerical routine | validated against (+ shared routine) | independent |
| `spei` / R `SPEI` | validated against | independent | n/a |

`spei` has no PET method.
What each non-independent class rests on:

- **xclim and the library.** SPI: xclim's tests use reference values from the library (gamma, `APP`). SPEI: xclim changed its offset to reproduce the library. At `a7235bf7` both also shared Hosking's L-moment routines as separate ports, when xclim runs `method = "PWM"` with an `lmoments3` distribution.
- **R `SPEI` and the library.** SPI: at `a7235bf7`, both ports of Hosking's Fortran (the library's Pearson III fit; R `SPEI`'s default `pp-pwm` and `ub-pwm` fits). SPEI: the library was compared against R `SPEI` (log-logistic), and at `a7235bf7` the two also shared the L-moment routines.
- **xclim and `spei`.** Both call `scipy.stats` `rv_continuous.fit`, which is maximum likelihood, xclim's default.
- **xclim and R `SPEI`.** SPI: separate ports of the same Fortran, only when xclim runs `PWM`; `lineage.json` records no other relation. SPEI: xclim's `fisk` maximum-likelihood tests use R `SPEI` reference values, and with `PWM` the two also share Hosking's routines as separate ports.
- **`spei` and R `SPEI`.** SPI: `spei`'s documentation notebook compares the two, and the comparison is textual.
- **`spei` and the library.** SPI: `spei`'s `example04_package_comparison` notebook discusses the library, but its comparison code is commented out at v0.8.3.

Because the class is the strongest over all configurations, the configuration a study runs can exercise a weaker relation than the class names, or none.
Under rules 2 and 3 that narrows what a result is said to show; it never makes a pair independent or removes its same-lineage label.
FOCUS-06 reads the `configuration` field of each relation before it states what a result shows for a pair.

### Services

| Service | With `climate_indices` (SPI, SPEI) | With every other implementation, supporting ones included (SPI, SPEI) | Open question |
| --- | --- | --- | --- |
| Climate Engine API | validated against | unknown | [`lineage.md`](lineage.md#questions-for-refimpl-06) question 1 |
| Earth Engine `GRIDMET/DROUGHT` | validated against | unknown | [`lineage.md`](lineage.md#questions-for-refimpl-06) question 2 |

The two services are *unknown* against each other (questions 1 and 2).
Their *validated against* class with the library comes from this repository's characterization pilot ([`lineage.md`](lineage.md#amendments), amendment 7).
It records that a comparison was made, not that the code differs or that it is shared.

### Supporting comparators

Each cell is the class of the pair; the row's comparator is one member, the column's comparator the other.

SPI:

| Supporting | `climate_indices` | xclim | `spei` | R `SPEI` |
| --- | --- | --- | --- | --- |
| `standard_precip` | shared numerical routine | shared numerical routine | validated against (+ shared routine) | shared numerical routine |
| R `SCI` | validated against | independent | independent | shared numerical routine |
| R `SEI` | validated against (+ shared routine) | shared numerical routine | independent | shared numerical routine |
| R `climatekit` | independent | independent | independent | independent |
| NDMC SPI Generator | independent | independent | independent | independent |
| NCL `dim_spi_n` | shared numerical routine | shared numerical routine | independent | shared numerical routine |
| NCEI climdiv SPI | validated against | unknown | unknown | unknown |

SPEI:

| Supporting | `climate_indices` | xclim | `spei` | R `SPEI` |
| --- | --- | --- | --- | --- |
| `standard_precip` | shared numerical routine | shared numerical routine | shared numerical routine | shared numerical routine |
| R `SEI` | shared numerical routine | shared numerical routine | independent | shared numerical routine |
| SPEIbase v2.11 | validated against (+ shared routine) | shared numerical routine | independent | shared numerical routine |

PET (Thornthwaite, Hargreaves, FAO-56 Penman-Monteith; `pyet` and R `Evapotranspiration` have no Thornthwaite):

| Supporting | `climate_indices` | xclim | R `SPEI` |
| --- | --- | --- | --- |
| `pyet` | independent | independent | independent |
| `PyETo` | derived (Thornthwaite, Hargreaves); independent (FAO-56) | independent | independent |
| R `Evapotranspiration` | independent | independent | independent |

Four groups of classes in these tables rest on a non-default option or a fit that a study may not run ([`lineage.md`](lineage.md#amendments), amendment 6).
The library's own shared-routine cells hold for its Pearson III SPI fit and its Pearson III, log-logistic and GEV SPEI fits; a gamma-only SPI comparison, with the library's Thom fit, shares no code with an L-moment package ([`lineage.md`](lineage.md#how-the-method-was-applied), Configurations).
xclim's *shared numerical routine* cells with R `SPEI`, R `SEI` and NCL (SPI) and with R `SEI` and SPEIbase v2.11 (SPEI) — and the `(+ shared routine)` relation on `climate_indices` / xclim (SPI, SPEI) and xclim / R `SPEI` (SPEI) — hold only when xclim runs `method = "PWM"`; its default is maximum likelihood, and the pinned `xclim` adapter on main lacks `lmoments3` and refuses `PWM`.
R `SEI` shares the L-moment routines only with `method = "lmme"`; its default is maximum likelihood.
SPI for R `SPEI` and R `SCI` is *shared numerical routine* through `lmomco` fallback paths only, which the study tickets do not use.

## What this means for Paper A

- **SPI.** In `lineage.json` as it stands, no pair among `climate_indices`, xclim, `spei` and R `SPEI` is classed *independent*; `climate_indices` / `spei` and `spei` / R `SPEI` rest on a comparison alone and are not same-lineage. The library's clean-room rewrite would make `climate_indices` / R `SPEI` independent once the record is amended ([above](#the-librarys-l-moments-are-clean-room)). Independent SPI evidence against them comes only from supporting comparators: R `climatekit` and the NDMC SPI Generator (all four), R `SCI` (xclim and `spei`), R `SEI` and NCL `dim_spi_n` (`spei` only). None of these has an adapter.
- **SPEI.** Two of the six core pairs are independent, `climate_indices` / `spei` and `spei` / R `SPEI`. No three of `climate_indices`, xclim, `spei` and R `SPEI` are mutually independent. Across every SPEI implementation in `lineage.json`, the only independent triple is `spei`, R `SEI` and SPEIbase v2.11.
- **PET.** Every pair among `climate_indices`, xclim and R `SPEI` is independent for all three methods. `climate_indices` is *derived* from `PyETo` for Thornthwaite and Hargreaves, so that comparison measures drift from the ancestor, not agreement.
- **Services.** Agreement with a service is reported with its class. Against the library the class is *validated against*, which rule 2 does not count as independent evidence. Against every package it is *unknown*, and stays so until REFIMPL-06 (#1608) answers questions 1 and 2 of `lineage.md`, with question 4 for the pairs with NCEI climdiv SPI.

## Not done

- **Amending the library's relations.** The table in [The library's L-moments are clean-room](#the-librarys-l-moments-are-clean-room) lists the ten cells that rest on the translation. No ticket owns the `lineage.md` amendment. It must re-check each row against the library at the pre-registration tag. The SPEI rows, except `climate_indices` with R `SEI`, wait on the Rust log-logistic re-derivation ([#1800](https://github.com/monocongo/climate_indices/issues/1800)). FOCUS-06 should not tag its pre-registration before the SPI rows are settled, or the paper keeps counting the library as same-lineage with packages it no longer shares code with.
- **Library and core adapter coverage.** `intercomparison/adapters/climate_indices_adapter.py` runs gamma SPI only; Pearson III and empirical SPI, SPEI and PET need adapter work that no ticket owns. The `xclim` adapter refuses `PWM` (no `lmoments3` in its lockfile) and requires daily input for `HG85` and `FAO_PM98` PET. The R `SPEI` adapter exposes `ub-pwm`, `pp-pwm` and `max-lik`, but `pp-pwm` and `max-lik` return all-NA under the pinned R 4.6.2 environment (`intercomparison/adapters/r_spei/README.md`); it also offers Thornthwaite and Hargreaves PET but not FAO-56, whose meteorology is not acquired yet (#1723), so no FAO-56 comparison is ready to run.
- **Adapters for supporting comparators.** R `SCI` and R `SEI` belong to REFIMPL-13 ([#1615](https://github.com/monocongo/climate_indices/issues/1615)). That ticket lists R `climatekit` and R `Evapotranspiration` as out of scope "unless REFIMPL-03 (#1605) includes them"; REFIMPL-03 does, so on that wording they may fall to it, though its deliverables do not yet name them. `pyet` and `PyETo` belong to REFIMPL-14 ([#1616](https://github.com/monocongo/climate_indices/issues/1616)). The NDMC SPI Generator and NCL have no adapter and no owning ticket.
- **The SPI and SPEI study lists.** REFIMPL-17 (#1619) names R `SCI` and R `SEI` but not R `climatekit`, the NDMC SPI Generator or NCL. Adding them changes that ticket, so FOCUS-06 decides it. Without them, under `lineage.json` as it stands, the independent SPI pairs in #1619's list are R `SCI` with xclim, `spei` and `standard_precip`, and R `SEI` with `spei` — none involving `climate_indices` (amending `lineage.json` for the clean-room rewrite would add `climate_indices` with R `SPEI` and `standard_precip`). Similarly, REFIMPL-19 (#1621) does not yet name `standard_precip` for SPEI even though it is listed in the tiers and has an SPEI adapter on main, so FOCUS-06 decides whether to include it.
- **Service and product classes.** Waiting on questions 1 and 2 of `lineage.md` through REFIMPL-06 (#1608) for the services, and question 4 for NCEI climdiv SPI. `#1608`'s contact table does not yet name Google/Earth Engine for Earth Engine terms ([`comparators.md`](comparators.md#deferred)) or carry question 2 for `GRIDMET/DROUGHT` SPI/SPEI, so both need adding before the maintainer sends it.
- **Thresholds, sample, hypotheses and what a null result means.** FOCUS-06 ([#1806](https://github.com/monocongo/climate_indices/issues/1806)).
- **Mapping each result to its configuration.** REFIMPL-09 ([#1611](https://github.com/monocongo/climate_indices/issues/1611), closed) delivered `method-matrix.json`; mapping each study run's actual configuration against `lineage.json` belongs to FOCUS-06 (#1806) and the study tickets.

## Amendments

None.
