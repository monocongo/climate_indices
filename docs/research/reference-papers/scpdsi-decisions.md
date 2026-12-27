# scPDSI: external product and rescaling passes (REFIMPL-33)

Decided by the maintainer on 2026-12-03 for
[#1635](https://github.com/monocongo/climate_indices/issues/1635).
No library behaviour changes, so no ADR is needed.

**Superseded for question 2.** [#1765](https://github.com/monocongo/climate_indices/issues/1765)
replaced the self-calibrating path after v3.4.1, and `scpdsi()` now makes one pass, as Wells et al.
(2004) describe. The text and the measurement below are about the earlier code. Its script is in the
repository at the `v3.4.1` tag.

## Decisions

| Question | Decision |
| --- | --- |
| 1. Does the Palmer paper need an external-product comparison for scPDSI? | Yes, two actions: add one comparison against a global self-calibrating PDSI dataset ([#1740](https://github.com/monocongo/climate_indices/issues/1740), characterization only), and contact the WestWide Drought Tracker authors through REFIMPL-06 ([#1608](https://github.com/monocongo/climate_indices/issues/1608)). |
| 2. Should `scpdsi()` keep three rescaling passes? | Keep three, and explain why. No convergence mode and no change of default. |

#1740 blocks the Palmer manuscript (#1644). A reply from the tracker authors does not.

## Question 1: external product

The project has not adopted an external scPDSI product for validation.

- WestWide Drought Tracker: assessed and not adopted
  ([assessment](../dri-wrcc-scpdsi-assessment.md): newest files empty, no data
  licence, unpublished PET treatment).
- nClimDiv: standard Palmer with national factors, so characterization only for
  scPDSI.
- CRU global scPDSI: 0.5 degree, 1903-2025, driven by CRU TS 4.10, Open Database
  License ([index page](https://crudata.uea.ac.uk/cru/data/drought/),
  [2025 readme](https://crudata.uea.ac.uk/cru/data/drought/scpdsi.global2025.readme.txt),
  read 2026-12-03). Neither page states the PET method or calibration period.
  The readme says the 2025 version was made with a new Python port of the
  earlier Fortran code.
- Dai sc_PDSI_pm ([NCAR GDEX d299000](https://gdex.ucar.edu/datasets/d299000/)):
  a web search reported 2.5 degree, 1850-2018, Penman-Monteith PET and CC BY 4.0.
  The page could not be loaded, so treat these as unverified.

The global products use their own inputs and soil data, and their methods are
not fully established here: the CRU pages state no PET method or calibration
period, and the Dai details are unverified. A comparison against either is
therefore scoped as characterization of `scpdsi()`, not as qualified
external-product validation like the `pdsi()` comparison with nClimDiv.

## Question 2: rescaling passes

### Sources

Outside the repository, nothing copied. Wells was read earlier for REFIMPL-26;
the others were re-read on 2026-12-03:

- Wells et al. (2004) describes one percentile rescale (pp. 2339, 2345; read for
  [REFIMPL-26](../../algorithm_refs/palmer-provenance.md), not re-read here).
- The original C++ calls `Calibrate()` once in `SCMonthlyPDSI`
  (`scpdsi.cpp:1825`, `greenleaf.unl.edu/downloads/scPDSI.zip`, sha256
  `52ceeb4287396e969556548bd8c2c12baa95bf14f80a92e366f6aeaef24e30ba`).
- The Sibada port calls it three times (`pdsi_ext.cpp:268-269`, commit
  `10f8c3b`).
- The committed scPDSI oracle was generated from the Sibada port
  (`tests/fixture/palmer/provenance.json`).

### Measurement

`uv run python scripts/measure_scpdsi_rescale_passes.py` on the 344 climate
divisions, calibration period 1931-1990, at most 100 passes. Full figures are in
[scpdsi-rescale-passes.json](scpdsi-rescale-passes.json). This is a descriptive
measurement made to inform the decision; it was not pre-registered.

Anchor deviation is the distance of the calibration-period 2nd and 98th
percentiles from -4 and +4. Each cell gives 2nd / 98th.

| Passes | Median deviation | Max deviation | Divisions within 0.05 |
| --- | --- | --- | --- |
| 0 | 0.692 / 0.718 | 3.37 / 1.46 | 2% / 0% |
| 1 (paper, original C++) | 0.044 / 0.062 | 0.83 / 1.40 | 55% / 44% |
| 2 | 0.022 / 0.028 | 0.99 / 1.11 | 69% / 60% |
| 3 (shipped) | 0.010 / 0.013 | 0.97 / 1.54 | 74% / 70% |
| 10 | < 0.001 / < 0.001 | 3.67 / 1.49 | 83% / 79% |
| 100 | < 0.001 / < 0.001 | 6.77 / 12.11 | 83% / 80% |

Where a pass cannot be applied (three divisions, below), later rows hold that
division at its last valid pass.

- Three passes reproduce the PDSI of `scpdsi()` bit for bit, and the oracle PDSI
  within `atol = 5e-5` in all 344 divisions. One pass matches it in none; against the
  oracle its PDSI differs by up to 7.23, with 18.9% of months more than 0.05
  apart.
- Iterating until both deviations are at most 1e-4 succeeds in 258 divisions
  (median 8 passes, maximum 92). The other 86 never get there within 100 passes.
- In three of those (0108, 0401, 3105) a pass produces an anchor of the wrong
  sign or a non-finite one and the library raises `ConvergenceError`
  (passes 26, 16 and 19).
- More passes improve the median and the share within 0.05 but make the worst
  divisions much worse.
- In the 258 converged divisions, the converged PDSI differs from the
  three-pass PDSI by up to 5.89, with 5.4% of months more than 0.05 apart and
  0.4% more than 0.5. Over all 344 divisions (unconverged ones taken at their
  last pass) the maximum is 18.62.

Only plain repetition of the shipped rescale was measured. Damped iteration, as
in the `ktripa/scpdsi-tools` comparator
([palmer-comparators.md](palmer-comparators.md)), was not tested, and the cause
of the divergence was not analysed.

### Why three

Three passes keep the oracle agreement, and plain iteration is not a usable
replacement: it leaves a quarter of divisions unconverged and widens the worst
misses. One pass would follow the paper and the original program but gives up the
oracle and centres the anchors less well.
