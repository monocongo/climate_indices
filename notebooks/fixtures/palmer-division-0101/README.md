# Data of the Palmer companion notebook

`notebooks/palmer_paper_companion.ipynb` reads the two data files in this folder. Both are exact copies of files in
`intercomparison/studies/palmer-matched-inputs/results/`. A test compares them.

| File | What it holds |
| --- | --- |
| `division-0101.csv` | Monthly temperature (°F), precipitation (inches), PDSI, PHDI, PMDI and Z-Index of US climate division 0101, January 1895 to November 2026, with the two decimals that NCEI publishes |
| `division-0101.provenance.json` | The source, retrieval date and SHA-256 of the series, and the four soil and climate constants of the division with their own source |

## Sources and licenses

- **Series.** NOAA NCEI, nClimDiv monthly divisional files v1.0.0, stamped 2026-12-07 and retrieved 2026-12-23,
  [doi:10.7289/V5M32STR](https://doi.org/10.7289/V5M32STR). US Government work, public domain. NCEI replaces these
  files every month, so a new download gives other values.
- **Constants.** NOAA NCEI, `soilconstdiv.`, dated 2024-01-22. NCEI states no license for this file. The repository
  stores the four numbers of this one division, not the file. The maintainer decided this on 2026-12-31 in
  [#2049](https://github.com/monocongo/climate_indices/issues/2049).

The provenance file gives the addresses and the SHA-256 digests of the source files. The notebook checks the digest of
the CSV file before it reads it.

NCEI did not make this extract and does not endorse the library or the notebook.

## Make the files again

`intercomparison/studies/palmer-matched-inputs/posthoc.py` wrote them. Section 7 of
[the study record](../../../docs/research/reference-papers/palmer-matched-inputs.md) gives the command, which needs the
NCEI files.
