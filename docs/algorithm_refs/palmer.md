# Palmer Drought Indices

## Scope

The Palmer implementation computes five monthly drought products from
precipitation, PET, and available water capacity:

- Palmer Drought Severity Index (PDSI)
- Palmer Hydrological Drought Index (PHDI)
- Palmer Modified Drought Index (PMDI)
- Palmer Z-Index
- Self-calibrated Palmer Drought Severity Index (scPDSI)

:::{warning}
scPDSI is **experimental**: a later release may change its results. The papers
leave some steps open, and the [specification](https://github.com/monocongo/climate_indices/blob/main/docs/design/scpdsi-clean-room-spec.md)
records how the project decided them. Results differ from those of v3.4.1 and
earlier ([measured differences](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/scpdsi-cleanroom-differences.md)).
PDSI, PHDI, PMDI, and the Z-Index from `pdsi()` are not affected.
:::

The public NumPy APIs are `climate_indices.drought.palmer.pdsi()` and
`climate_indices.drought.palmer.scpdsi()`. `climate_indices.pdsi()` accepts labeled
xarray inputs and returns an `xr.Dataset` of the four standard outputs
(`pdsi`, `phdi`, `pmdi`, `z_index`) with CF metadata; scPDSI stays NumPy-only.
The 3.0.0 xarray notebook demonstrates the manual rewrap pattern for callers
who need it.

## Algorithm Notes

The implementation follows the water-balance structure described by Palmer
(1965):

1. Validate precipitation and PET arrays and available water capacity.
2. Initialize monthly water-balance terms.
3. Compute CAFEC coefficients for the calibration period.
4. Compute K weighting factors.
5. Calculate the Z-Index moisture anomaly.
6. Finish the recursive Palmer index calculations for PDSI, PHDI, and PMDI.

`scpdsi()` shares the water-balance and CAFEC stages. It then follows Wells et
al. (2004): it computes K-prime, fits separate wet and dry duration factors for
the location, computes the index, rescales K once from the 2nd and 98th
percentiles of that index in the calibration period, and computes the index
again. The recursion is Palmer's, with the fitted factors.

### The calibration period and later data

`calibration_year_initial` and `calibration_year_final` bound only the fit: the
CAFEC coefficients and K factors, and for `scpdsi()` the duration factors and
rescaling. The recursion still runs over the whole record, and a wet or dry spell
that is still open at the last calibration month is assigned its index
retroactively.

- `pdsi()`: data after `calibration_year_final` never change the fitted
  parameters or the Z-Index of the calibration-window months (later months have
  their own Z-Index values, which of course follow the later data). They can
  change the PDSI and PHDI of the months in that one open spell, which form a
  single block ending at the boundary. They do not change PMDI: both spell
  resolution and the end-of-record flush compute it from each month's own state
  (ADR-0030, #1666). The flush only writes months still pending when the record
  ends (ADR-0030, #1665). In contrast, NCEI's `pdi.f` can overwrite resolved months
  and gives flushed months the final month's PMDI.
- `scpdsi()`: the fitted parameters are likewise unaffected. Its rescaling
  takes percentiles of the calibration-window PDSI, which includes that open
  spell, so later data can in rare cases move the rescaling anchors and with them
  the Z-Index and the PDSI, PHDI, and PMDI of earlier months, not only the open
  spell.

`tests/test_scpdsi.py::test_data_after_the_calibration_period_never_changes_the_fitted_parameters`
pins the parameter and `pdsi()` Z-Index statements for every series it draws, and
the open-spell block shape of PDSI for one seeded draw that reaches such a spell
(issue #544). It does not pin PHDI or PMDI.

### Missing data

NCEI's `pdi.f` has no rule for gaps: it requires temperature and precipitation
that are serially complete over the analysis period, and its only option is to
fill a missing month with a constant monthly value before the computation.
`pdsi()` fills nothing.

- The first missing precipitation or PET month ends a location's record. The soil
  moisture state after it is unknown, so no later month is computable. When the
  month falls after the calibration period, earlier months match a `pdsi()` run on
  the record that ends there, and all four outputs are NaN from it onward.
- A location cannot be calibrated when a month is missing before the calibration
  period ends, or when a K factor is not finite (for example, a calendar month
  whose mean absolute departure is zero). A single series raises
  `ConvergenceError`; in a spatial block that cell is NaN. An entirely missing
  precipitation series is the exception: `pdsi()` returns all-NaN outputs and
  `None` parameters without raising.
- A location whose AWC is missing (masked, NaN, or negative, such as a -9999
  missing code) cannot be calibrated either, and the outcome is the same. That
  includes `scpdsi()`, which takes a single series only. An AWC from 0 to 1 inch
  is valid and acts as 1 inch, the capacity of the surface layer.
- A calibration period that ends in a partial final year cannot be calibrated.
  The xarray entry point therefore infers a final calibration year whose December
  is in the record. A record that contains no complete calendar year has no such
  year and still cannot be calibrated.
- A spatial block issues one `MissingDataWarning` per call with two counts: cells
  that cannot be calibrated, excluding cells with no precipitation at all, and
  cells cut short after the calibration period. A single series cut short does not
  warn.

`scpdsi()` has its own rules:

- A month missing in the calibration period raises `ConvergenceError`. An entirely
  missing precipitation series is the exception: `scpdsi()` returns all-NaN outputs and
  `None` parameters, as `pdsi()` does.
- A calendar month whose mean absolute moisture departure is too large also raises
  `ConvergenceError`. K-prime is then zero or negative, which would reverse the sign of
  the anomalies. The limit is 2.15 (r + 2.8) inches, where r is the ratio of moisture
  demand to supply in that month. The water balance keeps r at 1 or more, so the limit is
  never below 8.2 inches (208 mm). Sharp monsoon climates can reach this. Palmer (1965,
  p. 50) places very humid regions outside the design of the method. Precipitation passed
  in millimeters instead of inches has the same effect.
- Any other missing month is NaN in all four outputs. The recursion treats it as
  the end of one record and the start of another, so the next month starts with no
  spell.
- When the data do not support one of the steps, `scpdsi()` uses the substitute that
  the specification gives and issues a `ClimateIndicesWarning` that names it. An
  example is a side, wet or dry, with no usable duration factors: it uses those of
  the other side.
- A calibration period shorter than 25 years issues a `ShortCalibrationWarning` if the
  location can be calibrated: Wells et al. (2004) used stations with at least 25 complete
  years. Below 48 months a second warning says that the duration-factor intervals longer
  than the period are left out.

### Exact-zero comparisons

The recursions branch on exact comparisons against zero. Every float
equality comparison site in `src/climate_indices/drought/palmer.py` and the pdi.f
recursion in `src/climate_indices/drought/_palmer_pdi.py` carries a rationale comment
plus a `# NOSONAR` marker. Those zeros are state sentinels, not
near-equality: the statements that clear a spell, a candidate, or a calibration
sum assign `0.0` exactly. A tolerance would change the spell state machine and
the committed reference fixtures, so no tolerance is applied to these
comparisons.

| Compared value | Exact zero means | Assigned exact `0.0` by |
| --- | --- | --- |
| `px3`, read as `x3` inside `_case` | no established spell: `_case` selects the near-normal (larger-magnitude incipient) value, PHDI falls back to the PDSI value, and an incipient index may be promoted | the spell-end assignments, `_statement_190`'s `ppr >= 100` clamp, and the initial `0.0` |
| `px1` / `px2` | no incipient wet/dry index exists to promote | the `px1_computed > 0` / `px2_computed < 0` clamps, the post-promotion and `_statement_210` resets, and the initial `0.0` |
| `sx1` / `sx2` | the backtrack trail has no candidate from that index at this step | `_statement_200`'s deferral copy of the clamped-to-zero `px1`/`px2`; the initial zeros only fill rows the `i < k8` guard masks out |
| `pro` / `ppr`, at 100 and 0 | the spell certainly ends, or no abatement is underway | `ppr` clamped to `100.0` when `>= 100`, reset to `0.0` when a spell ends, reset by `_statement_210` when a spell intensifies or an abatement fizzles, and the initial `0.0` |
| CAFEC `numerator` / `denominator` | the month accumulated no water-balance term, so the ratio is undefined | the water-balance accumulators' initial `0.0`: `both_zero` when both sums vanish (`1.0` for alpha/beta/gamma, `0.0` for delta), `0.0` when only the denominator does |
| `k8` | no months are pending a spell flush (integer counter, not a float) | the recursion's own counter |

Exact-zero tests outside these sentinels are guards on a computed divisor, not
sentinels: `_palmer_pdi._weighting_fraction`'s divisor check raises
`ValueError` rather than dividing.

## Validation

`tests/test_palmer.py` compares PDSI, PHDI, PMDI, Z-Index, and CAFEC
coefficients against the committed fixture set for climate divisions. The test
module is marked `validation` and uses `atol=5e-5`, `rtol=0`. That fixture set
is regression coverage only: its provenance states the expected outputs were
generated from this library's own Palmer implementation.

For the standard family (`pdsi()`), qualified independent external-product
validation comes from the NOAA NCEI nClimDiv comparison in
`tests/test_nclimdiv_reference.py`: all 344 climate divisions, January 1895
through December 2022, median absolute difference 0.0127 with 86.2% of months
within 0.05. The comparison is qualified because NCEI publishes two decimal
places and the committed PE comes from the heat-index constants of 1998, which
NCEI has since revised. On NCEI's current inputs `pdsi()` is within 0.0051 of
the product in every month of 1895-2022 ([study](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/palmer-matched-inputs.md)).

Stage-level evidence from the literature is in `tests/test_palmer_literature.py`
(also marked `validation`): it checks the water balance, CAFEC coefficients, K
normalization, P-hat, d, Z and the X recursions against the worked examples
printed in Palmer (1965). `VALIDATION.md` states its tolerances and its measured
gaps.

`tests/test_palmer_selfcal.py` checks the self-calibrating core against the numbers
that Palmer (1965) and Wells et al. (2004) print. `tests/test_scpdsi.py` compares
`scpdsi()` on 344 climate divisions with the Wells-lineage arrays that the path used
up to v3.4.1 reproduced, and holds the differences at their recorded size; those
arrays are a baseline, not an oracle ({doc}`palmer-provenance`). The nClimDiv
comparison for `scpdsi()` in `tests/test_nclimdiv_reference.py` is characterization
only, because nClimDiv applies standard Palmer's fixed national calibration.

## Release Decision

Independent external-product validation for the standard Palmer family is
satisfied by the nClimDiv comparison above. scPDSI is checked against printed
tables and has no qualified external-product reference. DRI/WRCC scPDSI was assessed and not adopted, and a
global-dataset comparison, characterization only, is planned (issue #1740).

## References

For a step-by-step trace from each published equation or reference-code
statement to the Python and Rust functions, see {doc}`palmer-provenance`.

- Palmer, W. C. (1965). Meteorological Drought. U.S. Weather Bureau Research
  Paper No. 45.
  https://www.droughtmanagement.info/literature/USWB_Meteorological_Drought_1965.pdf
- Heddinghaus, T. R., and Sabol, P. (1991). A review of the Palmer Drought
  Severity Index and where do we go from here? Preprints, 7th Conference on
  Applied Climatology, American Meteorological Society.
- Wells, N., Goddard, S., and Hayes, M. J. (2004). A self-calibrating Palmer
  Drought Severity Index. Journal of Climate, 17, 2335-2351.
