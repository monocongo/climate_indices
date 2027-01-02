# Reproducibility package for manuscript 2 (Paper B, the Palmer family)

**Ticket:** REFIMPL-39, [#1641](https://github.com/monocongo/climate_indices/issues/1641). **Map:** [#1602](https://github.com/monocongo/climate_indices/issues/1602). Also FOCUS-12 on the 90-day board.
**Status:** first slice, written 2026-12-10 at `origin/main` `637f53b5`. It covers Paper B only. It lists every artifact the Palmer studies read or wrote, and the tier and fixture records the package cites, gives one command per study, and fixes the recipe for the bundle. It deposits nothing. The pieces that wait on others are in [Not done here](#not-done-here).
**Rule for this file:** every licence, digest and URL below is copied from a record in the repository, named in the `Record` column or in the study's own document. Where no record states a licence, the cell says so.

## Identifiers

| Identifier | State on 2026-12-26 | Owner |
| --- | --- | --- |
| Software concept DOI (Zenodo, `climate_indices`) | [10.5281/zenodo.25668963](https://doi.org/10.5281/zenodo.25668963), minted 2026-12-26 | [#1804](https://github.com/monocongo/climate_indices/issues/1804) |
| Software version DOI | [10.5281/zenodo.25668964](https://doi.org/10.5281/zenodo.25668964) for `v3.4.1`, minted 2026-12-26 | #1804 |
| Bundle DOI (the research layer: recipes, records, stored results; references the software version DOI) | not deposited | maintainer |
| Fixtures dataset DOI (own versioned record, referenced by the bundle) | not deposited | maintainer |

The maintainer decided on 2026-12-10 that the fixtures get their own versioned dataset record. `CITATION.cff` carries the software concept DOI on `main`; the copy in the `v3.4.1` tag, and so in its Zenodo archive, has no DOI. The last release is `v3.4.1` (2026-12-26). The pre-registration tags are `prereg/1633-1` (on `7d09408abcdddbeb4ee7d423979d3ddaa3bf7a6d`) and `prereg/1639-1` (at `d38ba070`).

Source identifiers, from the provenance records: GHCN-Daily [doi:10.7289/V5D21VHZ](https://doi.org/10.7289/V5D21VHZ), CHIRPS3 [doi:10.15780/G2JQ0P](https://doi.org/10.15780/G2JQ0P), gridMET [doi:10.1002/joc.3413](https://doi.org/10.1002/joc.3413), CRU TS [doi:10.1038/s41597-020-0453-3](https://doi.org/10.1038/s41597-020-0453-3), nClimGrid [doi:10.7289/V5SX6B56](https://doi.org/10.7289/V5SX6B56), USGS gNATSGO soil properties [doi:10.5066/P9TI3IS8](https://doi.org/10.5066/P9TI3IS8). No provenance record holds a DOI for nClimDiv; [doi:10.7289/V5M32STR](https://doi.org/10.7289/V5M32STR) was checked at doi.org on 2026-12-23.

## Frozen environment

- Python: `uv sync --locked` from `uv.lock`; `requires-python` is `>=3.11,<3.16`. The studies ran on Python 3.14.7, 3.14.10 or 3.14.11 (the parity reports at `v3.4.1`) and NumPy 2.4.6.
- Rust: `rust-toolchain.toml` pins `1.99.0`, and `Cargo.lock` pins the crates. `uv run maturin develop --release` builds the extension that the Palmer studies need.
- Comparators: the Palmer comparators are not in [`comparators.lock.yaml`](comparators.lock.yaml), which covers the SPI, SPEI and PET packages of Paper A. Their pins are in [the pre-registration](palmer-comparison-prereg.md#implementations-and-configurations) (for I15 to I18) and in each `containers/palmer-*/run.sh` (rows I15 to I19 below). I19 is not in the pre-registration; its pin is in `palmer-sibada/run.sh` and `palmer-comparators.md`. Of the Palmer recipes, only the Octave image is pinned by digest. The gfortran version of the `pdi.f` recipe is the host's, recorded and not pinned.

## Artifact inventory

`Form` is one of:

- **shipped:** committed, so it travels with the software archive, the bundle or both.
- **derived records only:** the records and digests are committed; the data are not.
- **retrieval + digest:** not committed; a script or link fetches it from the provider, and a recorded digest checks it.
- **retrieval + commit pin:** not committed; a clone at a pinned commit fetches it, and no content digest checks it.
- **not archived:** no copy exists outside the provider's live service or the maintainer's machine.

`SHA-256` is of the file in `Where`, and of the uncompressed file for a committed `.gz` (R1, R7 to R11, R39 and R45 to R49). For a download it is the digest of the file as served, so I8 and I9 are the digests of the `.gz`. For a directory it is the tier or subset digest that the `Record` states, and for I5 it is the values digest of `input_checksum()`, not a file hash. For I17 it is the digest of the image, and for I19 of the Rcpp source, that the artifact cell names. A dash means the row has no digest. `tests/test_reproducibility_inventory.py` checks that every repository path in `Where` and `Record` exists, that only E1 to E3, I18 and R24 leave the digest blank, and every other digest against its file or its record (and, where the artifact cell states a size, that a record states it too).

| Id | Artifact | Form | Licence | Where | SHA-256 | Record |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | `climate_indices` source at the release tag | shipped (software DOI) | BSD-3-Clause AND BSL-1.0, as `pyproject.toml` states it: the Boost.Math-derived Lanczos coefficients keep BSL-1.0, and the self-calibrating implementation's terms are undetermined (`docs/licensing.md`, #1765). The archive also holds files under [other licences](#licences-of-the-software-record) | the v3.4.1 release tag, [doi:10.5281/zenodo.25668964](https://doi.org/10.5281/zenodo.25668964) | — | `LICENSE`, `THIRD_PARTY_NOTICES.md` and `docs/licensing.md` |
| E2 | Python environment lock | shipped | BSD-3-Clause AND BSL-1.0 (the project; locked packages keep their own licences) | `uv.lock` | — | `pyproject.toml` |
| E3 | Rust toolchain pin and crate lock | shipped | BSD-3-Clause AND BSL-1.0: `Cargo.toml` declares BSD-3-Clause, and the crate carries the same BSL-1.0 Lanczos coefficients as E1 | `rust-toolchain.toml` and `Cargo.lock` | — | `Cargo.toml` and `THIRD_PARTY_NOTICES.md` |
| I1 | T0 synthetic series: generator, grid and manifest (arrays regenerate from the grid) | derived records only | BSD-3-Clause (generated by the project's code) | `intercomparison/inputs/t0/grid.json` | eae1088d2933207af979c8aec70141437496f45cea78f8d276f21216c5315da5 | `intercomparison/inputs/t0/provenance.json` |
| I2 | T1: 344 CONUS climate divisions, 1895-01 to 2022-12 (`precip`, `pet`, `temp`, `awc`), version 1.0.1 | shipped | `precip`: US Government work, public domain. `awc`: derived from the public NCEI `soilcnst.asc`, whose licence carries to it (`sources.yaml` classes it `unknown`). `pet`: the Thornthwaite PE of NCEI `pdi.f`, which states no licence. `temp`: source not recorded, so no licence basis | `tests/fixture/palmer` and `tests/fixture/palmer_awc.json` | bceae3fe96d76216aa1271304e3758a1f73e0a8842cd00aca952c418d3077dcc | `intercomparison/inputs/t1/provenance.json` |
| I3 | T1b: monthly series of De Bilt and four GHCN-Daily stations, retrieved 2026-12-04 | shipped | Monthly aggregates, not original NOAA or KNMI data. GHCN-Daily: no redistribution clause found. KNMI: website content CC0 unless stated, which asks for the attribution "bron: KNMI"; no licence naming `etmgeg_260` found. The maintainer decided to commit all five | `intercomparison/inputs/t1b/series` | 9410e7347c2827a6b266197a2a7d830156a7ef99834d1a59340747f7d15bea1a | `intercomparison/inputs/t1b/provenance.json` |
| I4 | T2/morocco-chirps3: `mar_cli_chirps3_month1_1981_2024c.nc`, 34,164,848 bytes | not archived; deposit candidate | CHIRPS3 is CC BY 4.0. The World Bank (GOST/DEC) extract's own terms were not found, and its metadata names no licence | [Google Drive file](https://drive.google.com/file/d/1Px9dOCoqY7Ro-22Nl4pPKUOpJEb7AHsD/view), linked from xclim issue 2091 | 19e2f96275233cc88030639e641b2fe09d49937f315b5b1a3e97c819f6d28cea | `intercomparison/inputs/t2/morocco-chirps3/provenance.json` |
| I5 | T2/acf-gridmet: calendar-month sums of gridMET `pr`, `eto`, `etr`, 540 months, 133 x 58 cells, about 48 MB | not archived (Earth Engine read; a local cache holds the values); deposit candidate | Earth Engine catalog: "in the public domain and is free of known copyright restrictions"; it asks users to cite the source and the date of acquisition. The gridMET home page was only partly read | [Earth Engine collection IDAHO_EPSCOR/GRIDMET](https://developers.google.com/earth-engine/datasets/catalog/IDAHO_EPSCOR_GRIDMET) | acbafbb5b9e6174a7c0c10bae0d0dc9f20e0eeb37ce9ce70c4e4b85e808ead4e | `intercomparison/inputs/t2/acf-gridmet/provenance.json` |
| I6 | T3/speibase-divisions: CRU TS 4.09 cells in divisions 0101, 3405 and 0205 | shipped | Open Government Licence v3; attribution: "CRU TS 4.09 data developed by the Climatic Research Unit (CRU) at the University of East Anglia" | `tests/fixture/speibase_cru_ts` | 4f79aebb1782edf1cd5c093b9df5c3e6ebb1b7d089d0c72cdc13cf41fe26c088 | `tests/fixture/speibase_cru_ts/provenance.json` |
| I7 | T3/global-sample: 1,000 cells in five aridity strata (records and cell list; arrays not committed) | derived records only | Open Government Licence v3; attribution requested: "Climatic Research Unit (University of East Anglia) and Met Office" | `intercomparison/inputs/t3` | 8472cd2edd3d1be834fd59f2213c034515a8cc9cc057bf72af3f0689b4d52ffb | `intercomparison/inputs/t3/provenance.json` |
| I8 | CRU TS 4.09 `pre`, `cru_ts4.09.1901.2024.pre.dat.nc.gz`, 692,801,358 bytes | retrieval + digest | Open Government Licence v3; attribution requested: "Climatic Research Unit (University of East Anglia) and Met Office" | [CRU download](https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.09/cruts.2503051245.v4.09/pre/cru_ts4.09.1901.2024.pre.dat.nc.gz) | 2b0a8dc6a2969c28de8bfa89cfc569d12c706db7417b686837d7dc7c09b70aa5 | `intercomparison/inputs/t3/sources.json` (raw digests and sizes; `intercomparison/inputs/t3/provenance.json` points here) |
| I9 | CRU TS 4.09 `pet`, `cru_ts4.09.1901.2024.pet.dat.nc.gz`, 72,360,844 bytes | retrieval + digest | Open Government Licence v3; attribution requested: "Climatic Research Unit (University of East Anglia) and Met Office" | [CRU download](https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.09/cruts.2503051245.v4.09/pet/cru_ts4.09.1901.2024.pet.dat.nc.gz) | 068563688aa559a41ca923ea1769795221bbb750085b743cab243ac6934d8b77 | `intercomparison/inputs/t3/sources.json` (raw digests and sizes; `intercomparison/inputs/t3/provenance.json` points here) |
| I10 | T4/nclimgrid: 469,758 land cells by 528 months, 1981-01 to 2024-12 (records only) | derived records only | NOAA data disseminated through NODD are open to the public. This tier is a reduced, modified derivative and implies no NOAA endorsement | `intercomparison/inputs/t4` | b8f5cad31c4ea3578bdd70d0cf53b7e04183a01a4eb346ef709e52a79c4433ce | `intercomparison/inputs/t4/provenance.json` |
| I11 | nClimGrid `nclimgrid_prcp.nc`, pinned retrieval 2026-09-22, 1,796,927,222 bytes. The endpoint has since replaced the object | not archived; archiving the pinned bytes is owed by #1641 | NOAA data disseminated through NODD are open to the public and can be used as desired | [NODD bucket](https://noaa-nclimgrid-monthly-pds.s3.amazonaws.com/nclimgrid_prcp.nc) (live object differs) | 85118392e6be2321b76472631290916d45e81865866ee0d950fb1ad9b14b9c44 | `intercomparison/inputs/t4/sources.json` |
| I11b | nClimGrid `nclimgrid_prcp.nc`, retrieval 2026-11 (2026-11-12, browser quarantine stamp), 1,799,212,297 bytes, 1895-01 to 2026-10. The gridded study ran on this copy. NOAA replaced the live object on 2026-12-12 (now 1,800,318,261 bytes, ETag `e60d702d93352c2156ac2b7fa10c7415`), so this copy cannot be downloaded again from NODD | not archived; deposit candidate, and the only copy is on the maintainer's machine | NOAA data disseminated through NODD are open to the public and can be used as desired | [NODD bucket](https://noaa-nclimgrid-monthly-pds.s3.amazonaws.com/nclimgrid_prcp.nc) | cb0e87d5f6e054bafded01eea1d3154efb7f7b3b4a3aac4d05a469439327fb59 | `intercomparison/inputs/t4/sources.json` |
| I12 | nClimGrid `nclimgrid_tavg.nc`, pinned retrieval 2026-10-04, 1,524,227,199 bytes. The endpoint has since replaced the object | not archived; archiving the pinned bytes is owed by #1641 | NOAA data disseminated through NODD are open to the public and can be used as desired | [NODD bucket](https://noaa-nclimgrid-monthly-pds.s3.amazonaws.com/nclimgrid_tavg.nc) (live object differs) | 2a737e46bc08967912a320a0bcdd7a4c7fcb9d1ac1371e7fb321d9f0aa8b4d00 | `intercomparison/inputs/t4/sources.json` |
| I12b | nClimGrid `nclimgrid_tavg.nc`, retrieval 2026-11 (2026-11-12, browser quarantine stamp), 1,526,010,887 bytes, 1895-01 to 2026-10. The gridded study ran on this copy. NOAA replaced the live object on 2026-12-12 (now 1,527,014,887 bytes, ETag `44bcd6343c002218f83b1a1de7b64889`), so this copy cannot be downloaded again from NODD | not archived; deposit candidate, and the only copy is on the maintainer's machine | NOAA data disseminated through NODD are open to the public and can be used as desired | [NODD bucket](https://noaa-nclimgrid-monthly-pds.s3.amazonaws.com/nclimgrid_tavg.nc) | 26061ee94c6b1d7c3dc4f5a49574d6095d99a30077a0a4099a379c98b7d62a9a | `intercomparison/inputs/t4/sources.json` |
| I13 | USGS gNATSGO available water capacity, `awc_gNATSGO_US.tif`, 1,107,534,422 bytes (browser download) | retrieval + digest | USGS copyright policy: USGS-authored data are in the US public domain. The DataCite record lists no rights, and the item page was not read | [doi:10.5066/P9TI3IS8](https://doi.org/10.5066/P9TI3IS8) | d31bca9a73a3bd5cd68c8a769e35bf1948d17cb58e56e10dad5f1b71c91bf2b5 | `docs/research/reference-papers/gridded-palmer-conus.md` |
| I14 | NCEI division polygons, `CONUS_CLIMATE_DIVISIONS.shp.zip`, 35,544,701 bytes | retrieval + digest | not recorded for this file; the polygons are not redistributed | [NCEI download](https://www.ncei.noaa.gov/pub/data/cirs/climdiv/CONUS_CLIMATE_DIVISIONS.shp.zip) | edcfadfd390f41eafb8cd4e112d3ead7444a25e505f43fa29107f0c64516aeb3 | `docs/research/reference-papers/gridded-palmer-conus.md` |
| I15 | NCEI `pdi.f`, 33,877 bytes, last modified 2013-04-03 | retrieval + digest | not stated; `sources.yaml` classes it `unknown` | [NCEI download](https://www1.ncdc.noaa.gov/pub/data/nidis/software/ncei/palmer/pdi.f) | e0c58ccbdc5fe694e9218e317065cf14cb6095de329e1dd43087fab67f20cb9e | `docs/research/reference-papers/containers/palmer-ncei-pdi/run.sh` |
| I16 | NCEI `soilcnst.asc`, 17,286 bytes, last modified 1998-01-12 | retrieval + digest | not stated; `sources.yaml` classes it `unknown` | [NCEI download](https://www1.ncdc.noaa.gov/pub/data/nidis/software/ncei/palmer/soilcnst.asc) | 40fc3a55a0c91aa1f83ce753b45950b2dbebad7c2fb7d23c9e829416cae588c2 | `docs/research/reference-papers/containers/palmer-ncei-pdi/run.sh` |
| I17 | `JonKing93/pdsi` at `9a636117577f476a93f206897fb91dc94d4eddc2`, run in the Octave image whose digest is in the next column | retrieval + digest (clone at the pinned commit; nothing committed) | MIT per the `run.sh` header, not verified; `sources.yaml` classes it `unknown` | [JonKing93/pdsi](https://github.com/JonKing93/pdsi), and the Docker image gnuoctave/octave | 100d394c57b86469748d26ddafcf73a1074338a66dabcababe2e4e05146772b9 | `docs/research/reference-papers/containers/palmer-jonking93/run.sh` |
| I18 | `ktripa/scpdsi-tools` at `c73b22c89218236e766fbf2895f2a16ebd8f366e` (main on 2026-10-21) | retrieval + commit pin (nothing committed) | MIT per the `run.sh` header, not verified; no `sources.yaml` entry | [ktripa/scpdsi-tools](https://github.com/ktripa/scpdsi-tools) | — | `docs/research/reference-papers/containers/palmer-ktripa/run.sh` |
| I19 | `Sibada/scPDSI` 0.1.3 at `10f8c3b20465fca0547f2df60e2759d61d3d66b3`, with the Rcpp 1.1.2 source whose digest is in the next column | retrieval + digest (clone at the pinned commit; nothing committed) | GPL-3 | [Sibada/scPDSI](https://github.com/Sibada/scPDSI) | 2746cf2fb188e5f0a84dbf5c8f68915b54564ed33e5754572f174e7b32e7f4f3 | `docs/research/reference-papers/containers/palmer-sibada/run.sh` |
| I20 | NCEI nClimDiv operational Palmer indices, 344 divisions (comparison targets) | shipped | US Government work, public domain | `tests/fixture/nclimdiv` | c1bf2b37296d2518ffda33ad5445f2ec3d5958397bb686e30c12524bb9d0857f | `tests/fixture/nclimdiv/provenance.json` |
| I21 | Palmer (1965) Tables 1-6, 9, 12, 13 and 16, transcribed | shipped | Assumed US Government work (Weather Bureau); the scan is not redistributed | `tests/fixture/palmer_literature` | db45599d5ae2b700a631cc8b3cd61882c4eb23c26a0d40fcbba55de7fc0dc31b | `tests/fixture/palmer_literature/provenance.json` |
| I22 | Palmer (1965) scan, 65 pages (the transcription's source) | not archived | `sources.yaml`: licence unknown, not committable | [NCEI download](https://ncei.noaa.gov/monitoring-content/temp-and-precip/drought/docs/palmer.pdf) | 9b52259f8732de597f4c8c34982b196a03a5dc2668fdca0d0a5b22cf60d1e65f | `tests/fixture/palmer_literature/README.md` |
| I23 | NCEI nClimDiv monthly files stamped 2026-12-07: temperature, precipitation, PDSI, PHDI, PMDI and Z-Index, six files concatenated, 27,044,472 bytes | not archived | US Government work, public domain | [NCEI download](https://www.ncei.noaa.gov/monitoring-content/data/us/climdiv/monthly/current/), replaced every month | 907283514dfb8c23a634ca16477533229da2294d2e6c4279e9006f712e540abe | `docs/research/reference-papers/sources/sources.yaml` |
| I24 | NCEI `soilconstdiv.`, the constants dated 2024-01-22 | retrieval + digest | not stated; `sources.yaml` classes it `unknown` | [web archive copy](https://web.archive.org/web/20250803222745id_/https://www.ncei.noaa.gov/pub/data/cirs/software/palmer/soilconstdiv.) | 3dfbb2759d6b7181bc395e475f481c96a4d6172d3bb4261c64c4183ea6a1190d | `docs/research/reference-papers/sources/sources.yaml` |
| I25 | NCEI `pdi_v2.f90` | retrieval + digest | not stated; `sources.yaml` classes it `unknown` | [web archive copy](http://web.archive.org/web/20250218053536/https://www.ncei.noaa.gov/pub/data/cirs/software/palmer/pdi_v2.f90) | 57c4842bd2255b0ef23bdba6c5257b306d8fb536de57388516e4576654c2bef2 | `docs/research/reference-papers/sources/sources.yaml` |
| I26 | Z sequences on the branch limits of the recursion, and what `pdi.f` (I15) gives for them | shipped | BSD-3-Clause (project output) | `tests/fixture/palmer_ties/pdi_ties.json` | caf8f807f2f069a7681817738bb242ba77073b38cdcc6955d78dabb0e1a4678e | `scripts/record_palmer_tie_sequences.py` |
| R1 | REFIMPL-31 (#1633) per-division metrics of the registered comparison; gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/metrics.json.gz` | c6bcc95cb39be1b262628698b08501656fca2dcafc0acfbebcd100193be50b57 | — |
| R2 | REFIMPL-31 inputs: checksums and provenance of every run | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/inputs.json` | 85387e143500611de6d42cbfe8d892b5942f1747ca76d9887829ae414a660283 | — |
| R3 | REFIMPL-31 stage attribution | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/attribution.json` | 5dd3d1503e3013003bfaf849ab9b2eeb23fe097498eb4f0907ca988ec0ddc6cf | — |
| R4 | REFIMPL-31 verdicts of the registered hypotheses | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/verdicts.json` | 2ab922247acd00121db2b90f00c452efef690b775b576cb4c63b3a6ec4f98a2f | — |
| R5 | REFIMPL-31 exploratory summary (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/exploratory.json` | 60d10aee27160a8aa678ae29c1911fbe709e980d0157779003c771e33ae8bd0c | — |
| R6 | REFIMPL-31 `pdi.f` one process per division (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/exploratory-pdi-per-process.json` | 6f9d3f51ae8e0030f90c40907e0915ba81c605bdb6f99baac0144acb8cd23d9b | — |
| R7 | REFIMPL-34 (#1636) parity report, `aarch64-apple-darwin`, run 46069019548 at `b3854aaf`; gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-34-parity/results/parity-aarch64-apple-darwin.json.gz` | db16f5022b9f78494a89f02c4fdf4c72e229bca1b7dd36533f2d6dc10457e3be | — |
| R8 | REFIMPL-34 (#1636) parity report, `aarch64-unknown-linux-gnu`, run 46069019548 at `b3854aaf`; gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-34-parity/results/parity-aarch64-unknown-linux-gnu.json.gz` | 596f39c1e57cee2f187dcf2c64827bb94a1c060e980937ec6a1fc91dfdcc9069 | — |
| R9 | REFIMPL-34 (#1636) parity report, `x86_64-apple-darwin`, run 46069019548 at `b3854aaf`; gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-34-parity/results/parity-x86_64-apple-darwin.json.gz` | 2c94d10b429c289958646ba7ce7c3638950724492fb9c8a8faad19274b0ebff1 | — |
| R10 | REFIMPL-34 (#1636) parity report, `x86_64-pc-windows-msvc`, run 46069019548 at `b3854aaf`; gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-34-parity/results/parity-x86_64-pc-windows-msvc.json.gz` | af532e888d07233ec26a9890652174897c9649522206e1ebb72441bc1352b6a6 | — |
| R11 | REFIMPL-34 (#1636) parity report, `x86_64-unknown-linux-gnu`, run 46069019548 at `b3854aaf`; gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-34-parity/results/parity-x86_64-unknown-linux-gnu.json.gz` | e41726de7db4795a5a40cd6110bf193bd6178e22bdc2286cb124bc39b1fad119 | — |
| R12 | REFIMPL-29 (#1631) recursion-divergence results, rerun of 2026-12-24 at `273c7112` | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/palmer-recursion-divergence-results.json` | 430f1cd9d0e142fb329451e1f3b4350aebea0c3e833b20aa9a191cc872102762 | — |
| R13 | REFIMPL-29 reduced divergence sequences, same rerun | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/palmer-recursion-divergence-sequences.json` | 5c6ba37d370edf3641e9eaa48afc77e49b626b113ac7c654e4190ee833b0d03e | — |
| R14 | REFIMPL-33 (#1635) scPDSI rescale-pass measurement | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/scpdsi-rescale-passes.json` | d2c01aa0e0198e6d072384f98beef146f091514ab4aec5fbbd068706a67f2bfc | — |
| R15 | REFIMPL-36/37 (#1638, #1639) gridded Palmer manifest, first run | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-palmer-conus-manifest.json` | 5c125175d3f29c1a3706df38c2972a6cedabeaf4c7c9fb4fac768108feb08df3 | — |
| R16 | Same, second run (H1) | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-palmer-conus-manifest-run2.json` | b341bccd7f9066240f9bab660404b4792e078c7aacc672f492495b4d85bc2cc6 | — |
| R17 | Same, after amendment A2 | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-palmer-conus-manifest-a2.json` | d6352861d0e70eb1a7cf841aa76e77415c80fe807a414ceba9813143551396e2 | — |
| R18 | Gridded Palmer Rust-versus-Python parity record | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-palmer-conus-parity.json` | 4e26e0772bddff9bcc84f15d9784f23ead81cec198e31635baef3a183353dcaf | — |
| R19 | Gridded Palmer divisional comparison record | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-palmer-conus-divisions.json` | 75728abe1b0971e4581451e21721075d7ad90da2c73b5a461e6a51256dea4d07 | — |
| R20 | Gridded Palmer failure list | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-palmer-conus-failures.json` | 139ab2939f466a712d113c25451add0929e5c012aa4e95acefcdd764797b70ed | — |
| R21 | REFIMPL-35 (#1637) benchmark samples, comparators, at `379c6962` | shipped | BSD-3-Clause (project output) | `benchmarks/results/palmer_performance_comparators_20261205T230113Z.json` | ab590da4acbd15afe4a58df7d84c9d56b7ad749b47323af4334f72b97dc5cf18 | — |
| R22 | REFIMPL-35 benchmark samples, 1024-cell subset and full grid | shipped | BSD-3-Clause (project output) | `benchmarks/results/palmer_performance_grid_20261205T232246Z.json` | 0686461ea72452e0c2e21af32c307a4f8d7c2c3bb08d0d15b7a3761421628a3e | — |
| R23 | REFIMPL-35 benchmark samples, series and divisions | shipped | BSD-3-Clause (project output) | `benchmarks/results/palmer_performance_library_20261205T231309Z.json` | d47d0049998097fe0beba7ef3e681b88937ab2e3631cc139311ab3607f843778 | — |
| R24 | Gridded Palmer output `palmer.zarr` (Zarr v3, 7.4 GiB; `run` writes it in about two minutes) | not archived | BSD-3-Clause (project output), derived from T4 | the run's output directory, not committed | — | — |
| R25 | REFIMPL-36 (#1638) per-cell driver prototype, every 10th latitude and longitude | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-scpdsi-prototype-results.json` | 25e1952a4ea3b837dcdcfc377951c7a5c641dad86d9ea651f7bdd7684641b17b | — |
| R26 | Same, full grid | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-scpdsi-prototype-full-grid-results.json` | a7415c43d39d0a1adca9484763e701626af8fa9400e3ba4b0762de3068c4424a | — |
| R27 | Gridded Palmer map extract: July 2012 `pdsi` as stored, the division of each cell, the grid axes and the checksums of R17 and I14 (`extract` writes it from R24; a rerun writes the same bytes) | shipped | BSD-3-Clause (project output), derived from T4. The per-cell division index is derived from the NCEI polygons (I14), whose terms are not recorded for that file, and the polygons themselves are not in it | `docs/research/reference-papers/gridded-palmer-conus-maps.npz` | 6b63ac7c1b56a1d735096de5f2422d3c338adceb3ffed31d9f531d9f1862ef40 | — |
| R28 | Linux x86-64 gridded Palmer manifest | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-palmer-conus-manifest-machine2.json` | 8eadba2599dc1de35680b4bdd77b5675bc0368b3b7a99b6a5a07f92b74a524e1 | — |
| R29 | Linux gridded Palmer failure list | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-palmer-conus-failures-machine2.json` | 0a874954bba8986a9a88710e07463ebf1555738f76823c27949a0d9df0766a72 | — |
| R30 | Linux gridded Palmer Rust and Python parity sample | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-palmer-conus-parity-machine2.json` | 2ac07be04d4ce294343c7b9a8ce32c0dcc1ab62259c4ccdc37ab3003cd2e4be2 | — |
| R31 | Gridded Palmer comparison of A2 and Linux | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-palmer-conus-compare.json` | 20011429cd8450983043229e8d2d28e251f47ae76beea98a05d8ff44a66c463c | — |
| R32 | All differing stored values and their prepared input classifications | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/gridded-palmer-conus-compare-cells.json` | 4f6ede37a4dc0718ceb11f3d156e0471ae30d39eed558b9505c5b4edf0dc172b | — |
| R33 | REFIMPL-29 (#1631) recursion-divergence results, registered run at `46481c48` | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/palmer-recursion-divergence-results-46481c48.json` | 499e147850432e264819ac73b0749a3a6dd25e24905780d298b102025325ba39 | — |
| R34 | REFIMPL-29 reduced divergence sequences, registered run | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/palmer-recursion-divergence-sequences-46481c48.json` | c682cefe030d2ad6aac4433db1d02e8e45cbd28ca2afa4f1b6e3347091bf755b | — |
| R35 | Library on NCEI's inputs (#1644, post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/palmer-matched-inputs/results/matched.json` | baaa5ea431160c45e2516a06d6ac3308ac44074c2888d313b3d28889a61f0d97 | — |
| R36 | NCEI's two programs on the same inputs (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/palmer-matched-inputs/results/ncei-programs.json` | 9ed11d607366a04ae1ae8142b67292ded488e0b1f57e12eb437c4eac71e1b9f2 | — |
| R37 | Library with the grid's calibration period on NCEI's inputs (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/palmer-matched-inputs/results/calibration.json` | 1d639876d401c3419ede26e8d70641b6a22a5488b7440f2290e563c5c3bb31d6 | — |
| R38 | `JonKing93/pdsi` without each of three rules (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/palmer-jonking93-variants/results/variants.json` | 93a754e79c8200bacebd65dc71514e13bcf2e4ffcf1ad9db6d5bbd87e641315d | — |
| R39 | R1 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`); gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/metrics-v3.4.1.json.gz` | 8935a9176b4d20757a82af09e3e22cd99b7bf584ca46405040c951ffccce06cf | — |
| R40 | R2 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/inputs-v3.4.1.json` | 2c6b09381184d4d93d474858a1a5075fcef33f2adb2bb3eaf830183bb05288ac | — |
| R41 | R3 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`), byte-identical to R3 | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/attribution-v3.4.1.json` | 5dd3d1503e3013003bfaf849ab9b2eeb23fe097498eb4f0907ca988ec0ddc6cf | — |
| R42 | R4 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/verdicts-v3.4.1.json` | ea0b3bc7b6874e3b4f45c09c6affb8c9dac1de808d60d1d03957c6d9af27049f | — |
| R43 | R5 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`), byte-identical to R5 (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/exploratory-v3.4.1.json` | 60d10aee27160a8aa678ae29c1911fbe709e980d0157779003c771e33ae8bd0c | — |
| R44 | R6 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`) (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-31-palmer/results/exploratory-pdi-per-process-v3.4.1.json` | 652c82adc8139d7844a09d49ad0689c5e924d2bf8a91fa7abb9c75930906a975 | — |
| R45 | R7 (`aarch64-apple-darwin`), run 52014959789 of 2026-12-26 at `v3.4.1` (`e27bcd9a`); gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-34-parity/results/parity-aarch64-apple-darwin-v3.4.1.json.gz` | c59e5ef1244282b72362dd5fe3b7d26d00864624b31f650f27437558f4bce7d5 | — |
| R46 | R8 (`aarch64-unknown-linux-gnu`), run 52014959789 of 2026-12-26 at `v3.4.1` (`e27bcd9a`); gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-34-parity/results/parity-aarch64-unknown-linux-gnu-v3.4.1.json.gz` | cab11a66d5ce973b1079b484e67dd0799b5abad31a80a8f7451503f1b9cae553 | — |
| R47 | R9 (`x86_64-apple-darwin`), run 52014959789 of 2026-12-26 at `v3.4.1` (`e27bcd9a`); gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-34-parity/results/parity-x86_64-apple-darwin-v3.4.1.json.gz` | 40ec0b6077199247cac0b55e8f2f55aff47e0b0d6eb152a6450650d1caca6bd8 | — |
| R48 | R10 (`x86_64-pc-windows-msvc`), run 52014959789 of 2026-12-26 at `v3.4.1` (`e27bcd9a`); gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-34-parity/results/parity-x86_64-pc-windows-msvc-v3.4.1.json.gz` | cee71736691f0d9a15d96a729d4c67ee4d4cafa55d7318dde74ad976f68e6cea | — |
| R49 | R11 (`x86_64-unknown-linux-gnu`), run 52014959789 of 2026-12-26 at `v3.4.1` (`e27bcd9a`); gzip, digest of the uncompressed file | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-34-parity/results/parity-x86_64-unknown-linux-gnu-v3.4.1.json.gz` | e56c9188b30370de339719e4ea3141726b6ed7006c4d6996a423d9de1917b179 | — |
| R50 | R12 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`), byte-identical to R12 | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/palmer-recursion-divergence-results-v3.4.1.json` | 430f1cd9d0e142fb329451e1f3b4350aebea0c3e833b20aa9a191cc872102762 | — |
| R51 | R13 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`), byte-identical to R13 | shipped | BSD-3-Clause (project output) | `docs/research/reference-papers/palmer-recursion-divergence-sequences-v3.4.1.json` | 5c6ba37d370edf3641e9eaa48afc77e49b626b113ac7c654e4190ee833b0d03e | — |
| R52 | R35 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`) (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/palmer-matched-inputs/results/matched-v3.4.1.json` | 3473e95e9b0ef476ca9ca8c9c57fcde48265ef171d9760025e17b0fe26e83d9d | — |
| R53 | R36 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`) (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/palmer-matched-inputs/results/ncei-programs-v3.4.1.json` | d6459046ca21fbe14ed5fa7b268bea3e33e14c00a8bcb1b890746d0e24201eb0 | — |
| R54 | R37 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`) (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/palmer-matched-inputs/results/calibration-v3.4.1.json` | 9c827676d56e8462cb7d621a507b7355f07445b5d59d51f10ff9e77df1e63020 | — |
| R55 | R38 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`) (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/palmer-jonking93-variants/results/variants-v3.4.1.json` | 584dcda52346f3902bfff06f58dbe678a2f3e6b721546cec92c267deabd9ca70 | — |
| R56 | R58 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-46-pdi-fidelity/results/fidelity-v3.4.1.json` | 00482ebe875ba643c3fc667dd89189bf9bf86ebba64748527e4ca40f4467de5a | — |
| R57 | R59 rerun of 2026-12-26 at `v3.4.1` (`e27bcd9a`) (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-46-pdi-fidelity/results/isolation-v3.4.1.json` | f30d91bf645f5545f19a7f6a30e141ee5ee78fe4b1f0c465d3c6fbc9d9088207 | — |
| R58 | REFIMPL-46 (#1661) library against `pdi.f`, statement by statement and month by month | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-46-pdi-fidelity/results/fidelity.json` | 06675566f3b254bf2ade4e5a79c6125aca5d86c15d39479959131d5e8cc70caa | — |
| R59 | REFIMPL-48 (#1942) isolation of the carry-over between divisions in `pdi.f` (post hoc) | shipped | BSD-3-Clause (project output) | `intercomparison/studies/refimpl-46-pdi-fidelity/results/isolation.json` | 455bf8c1ac3d60e19f0338999d852d74a68b46dd0dde80e7db3871b0faf281a4 | — |

**Before depositing.** These are the open points that the records state; none is settled here.

- **I2.** `temp` has no recorded source, and `awc` and `pet` derive from NCEI files that state no licence. A dataset record needs a licence field, so the maintainer decides how to describe these.
- **`palmer/` outputs.** The record says the `sc*` arrays come from GPL-3 code that is not distributed here. Whether the dataset record describes them as project output, as oracle output, or leaves them out is the maintainer's decision.
- **I4.** Confirm the extract's terms, and credit the World Bank extraction and the NCO dimension reordering (CC BY 4.0 asks for attribution and an indication of changes). The file exists only on Google Drive today.
- **I5.** A deposited file must reproduce the values digest with `input_checksum()` in `scripts/earthengine_climate_engine_pilot.py`. Only the local cache holds these values outside Earth Engine, and `inputs.md` says a read with a different digest is not this subset.
- **I11 to I12b.** The pinned bytes (I11, I12) cannot be downloaded again. The gridded study ran on the 2026-11 copies (I11b, I12b). NOAA replaced both live objects on 2026-12-12, so those copies exist only on the maintainer's machine (the second-machine rerun uploads them). The tier content digest matched both earlier pairs, so a download is accepted when `intercomparison/t4_nclimgrid.py prepare` (the `verify` and `prepare` commands, with `--prcp` and `--tavg`, are in [the T4 section](inputs.md#t4-nclimgrid-conus)) reports that digest. Which copies to deposit, about 3.3 GB each pair, is the maintainer's decision.
- **I13.** Read the ScienceBase item page before any deposit.
- **I15 to I19.** I15 and I16 are downloaded and checked by digest; I17 to I19 are cloned at the pinned commit. None is redistributed, and their licences stay as recorded.
- **R-rows.** Results are the project's own output. The gridded manifests hold digests and counts, not nClimGrid values. The maintainer chose to [archive the recipe and checksums](gridded-palmer-conus.md#archiving-and-redistribution) for R24. R28 to R32 document the [second-machine reproduction](gridded-palmer-conus.md#second-machine-results). The gridded figures no longer need R24: they are drawn from the extract R27 and the divisional record R19.

## Licences of the software record

Zenodo takes one licence for the software record, BSD-3-Clause, from `CITATION.cff`. The archive also holds material that came under other licences. The maintainer decided on 2026-12-26 that the record lists every licence that covers something in the archive, and no other. For `v3.4.1`:

| Licence | What it covers | Record |
| --- | --- | --- |
| BSD-3-Clause | the library, with the code from Cephes, SciPy, NumPy and PyETo | `LICENSE`, `THIRD_PARTY_NOTICES.md` |
| BSL-1.0 | the Boost.Math Lanczos coefficients in `crates/climate-indices/src/special/mod.rs` | `THIRD_PARTY_NOTICES.md` |
| MIT | adapted code in `scripts/prepare_compound_reference_fixture.py`, and the values in `tests/fixture/flood/` | `tests/fixture/compound/NOTICE`, `tests/fixture/flood/provenance.json` |
| CC BY 4.0 | the input data in `tests/fixture/compound/`, the University of Reading series in `tests/fixture/energy_sei/`, `tests/fixture/hdw_srock_cedar/reference_daily.csv`, `tests/fixture/cff-1.2.0/schema.json` and `notebooks/fixtures/energy_era5_1991_2020.nc` | the `provenance.json` or `NOTICE` of each, and `notebooks/fixtures/energy_era5_README.md` |
| CC BY-NC 4.0 | `tests/fixture/nclimgrid_awc/` | its `provenance.json` |
| OGL v3.0 | `tests/fixture/speibase_cru_ts/`, and the cells chosen from CRU TS in `intercomparison/inputs/t3/` | the `provenance.json` of each |
| ODbL 1.0 | `tests/fixture/speibase/`. The files came from the publisher, CSIC, which states ODbL 1.0 for the database and DbCL 1.0 for its contents. The Earth Engine catalogue entry states CC BY 4.0; the maintainer chose the publisher's terms on 2026-12-27 | its `provenance.json` |

Not listed, and disclosed in the description instead:

- **GPL.** The archive holds numerical outputs of programs under GPL-2.0, GPL (>= 2) and GPL-3, and none of their source. The outputs are the `sc*` arrays in `tests/fixture/palmer/`, files in `cffwis_vwp1985/`, `energy_sei/`, `spei_loglogistic/` and `zero_handling/` beside it, and the `expected/` files in `intercomparison/adapters/r_spei/fixtures/`. The self-calibrating core of `scpdsi()` in releases up to v3.4.1 was written with reference to GPL-3 source, and its licence terms are undetermined (`docs/licensing.md`, #1765).
- **No recorded terms.** Some fixtures and input series have none, for example the `temp` series of I2.

Zenodo fills the description from the abstract in `CITATION.cff`, which names BSL-1.0, says that some fixtures have other terms or none recorded, and points to this file. It does not name the licences. Append this text to the description on Zenodo by hand:

> The library is BSD-3-Clause AND BSL-1.0. The other licences cover only these files: MIT, `scripts/prepare_compound_reference_fixture.py` and `tests/fixture/flood`; CC BY 4.0, the input data in `tests/fixture/compound`, the University of Reading series in `tests/fixture/energy_sei`, `tests/fixture/hdw_srock_cedar/reference_daily.csv`, `tests/fixture/cff-1.2.0/schema.json` and `notebooks/fixtures/energy_era5_1991_2020.nc`; CC BY-NC 4.0, `tests/fixture/nclimgrid_awc`; OGL v3.0, `tests/fixture/speibase_cru_ts` and `intercomparison/inputs/t3`; ODbL 1.0, `tests/fixture/speibase` (with DbCL 1.0 for its contents). The archive also holds numerical outputs of programs under GPL-2.0, GPL (>= 2) and GPL-3, and none of their source: the `sc*` arrays in `tests/fixture/palmer`, files in `tests/fixture/cffwis_vwp1985`, `tests/fixture/energy_sei`, `tests/fixture/spei_loglogistic` and `tests/fixture/zero_handling`, and the `expected` files in `intercomparison/adapters/r_spei/fixtures`. The self-calibrating Palmer code (`scpdsi`) in releases up to v3.4.1 was written with reference to GPL-3 source, and its licence terms are undetermined; see `docs/licensing.md`. Some fixtures and input series have no recorded terms; see their `provenance.json` files.

## Fixtures dataset

The fixtures dataset record holds the trees the Paper B studies read, taken from `tests/fixture/` at the release tag:

| Tree | Role in Paper B | Licence basis |
| --- | --- | --- |
| `palmer/` | T1 inputs for 344 divisions (`precips.npy`, `pet.npy`, `temps.npy`), plus outputs beside them. These are not NCEI data: the library's own standard-Palmer arrays (`pdsi`, `phdi`, `pmdi`, `zindex` and the `alphas`, `betas`, `gammas`, `deltas` coefficients), and the `sc*.npy` and `scdurfact.npy` arrays from the Sibada/scPDSI C++ oracle (GPL-3), which was built and run outside the repository with only the numbers committed | I2 for the inputs. Outputs: `tests/fixture/palmer/provenance.json`, which states no licence for the oracle arrays |
| `palmer_awc.json` | T1 `awc` | I2 |
| `nclimdiv/` | NCEI Palmer indices, the comparison targets | I20 |
| `palmer_literature/` | transcribed Palmer (1965) tables for [#1630](https://github.com/monocongo/climate_indices/issues/1630) | I21 |
| `palmer_ties/` | Z sequences on the branch limits of the recursion, with the values of `pdi.f` | I26 |

Left out of this slice:

- `nclimgrid_awc/`: POLARIS v1.0 is CC BY-NC 4.0, and the gridded study used the USGS gNATSGO file (I13) instead.
- `speibase_cru_ts/` (I6): no study named in this document reads it, so it stays with the software archive.
- `speibase/` (listed as [ODbL 1.0](#licences-of-the-software-record)), `ncei_spi/`, the EDDI trees and the rest: they belong to other studies. The golden SPI and SPEI fixtures and their DOI are [#1817](https://github.com/monocongo/climate_indices/issues/1817) (conditional).

## One command per study

The scripts for the recursion divergence and the scPDSI rescale passes, and the recursion that `matched.py` needs, were removed after v3.4.1 (#1765). Run those three at the `v3.4.1` tag.

Each row names the entry point and links to the study's own reproduction section. That section's setup and revision take precedence over the common steps here: a checkout of the software version, `uv sync --locked`, `uv run maturin develop --release`, and the fixtures dataset unpacked into `tests/fixture/` when the checkout lacks it.

| Study | Ticket | Command | Where the rest is | Compare with |
| --- | --- | --- | --- | --- |
| Palmer (1965) literature check | [#1630](https://github.com/monocongo/climate_indices/issues/1630) | `uv run pytest -m validation tests/test_palmer_literature.py` (without `-m validation` the default `addopts` collects none and pytest exits 5) | [fixture README](../../../tests/fixture/palmer_literature/README.md) | pass or fail |
| Recursion divergence | [#1631](https://github.com/monocongo/climate_indices/issues/1631) | `uv run python scripts/characterize_palmer_recursion_divergence.py` (it exits 1 because H5 fails, as the study reports), then `uv run python scripts/find_palmer_minimal_sequences.py`. Both write into the checkout. They refuse to run when a recursion module differs from the commit they name (`PINNED_COMMIT`). The registered run is R33 and R34, in a checkout of `9e99e05f`. The post hoc run of [#2046](https://github.com/monocongo/climate_indices/issues/2046) has a [command of its own](palmer-recursion-divergence.md#post-hoc-categories-single-changes-and-traces) | [Status line](palmer-recursion-divergence.md) | R12, R13; the study reports byte-identical reruns |
| Pre-registered comparison | [#1633](https://github.com/monocongo/climate_indices/issues/1633) | the "Analysis code" block, then `verdicts.py` and `exploratory.py summary` | [Analysis code](palmer-comparison-prereg.md#analysis-code), [Reproduce](palmer-comparison.md#reproduce) | R1 to R6. The stored `metrics.json.gz` regenerates R4 and R5 without the containers (see [Fresh-machine check](#fresh-machine-check)) |
| Library on NCEI's inputs | [#1644](https://github.com/monocongo/climate_indices/issues/1644) | `matched.py`, `ncei_programs.py` and `calibration.py` in `intercomparison/studies/palmer-matched-inputs/`, and `variants.py` in `intercomparison/studies/palmer-jonking93-variants/`, each with `--inputs` naming a directory that has I15, I16 and I23 to I25, and `--results` naming one outside the checkout (the default replaces the stored record) | [Report](palmer-matched-inputs.md) | R35 to R38 |
| Library against `pdi.f`, statement by statement | [#1661](https://github.com/monocongo/climate_indices/issues/1661), [#1942](https://github.com/monocongo/climate_indices/issues/1942) | `fidelity.py library` and `fidelity.py compare`, then `isolate.py`, in `intercomparison/studies/refimpl-46-pdi-fidelity/` (builds, arguments and setup in Reproduce) | [Reproduce](pdi-f-fidelity.md#6-reproduce) | R58, R59 |
| scPDSI rescale passes | [#1635](https://github.com/monocongo/climate_indices/issues/1635) | `uv run python scripts/measure_scpdsi_rescale_passes.py` | [Measurement](scpdsi-decisions.md#measurement) | R14 |
| Rust and Python parity | [#1636](https://github.com/monocongo/climate_indices/issues/1636) | `uv run python scripts/measure_palmer_parity.py measure --out parity.json` (about 25 seconds), then `compare` | [Status line](palmer-rust-parity.md) | R7 to R11 |
| Performance | [#1637](https://github.com/monocongo/climate_indices/issues/1637) | the Commands block in the benchmark README | [Palmer family performance](../../../benchmarks/README.md#palmer-family-performance-refimpl-35-1637) | R21 to R23 (hours; the full grid takes about three) |
| Gridded scPDSI prototype | [#1638](https://github.com/monocongo/climate_indices/issues/1638) | `uv run python scripts/prototype_gridded_scpdsi.py prepare`, then `sweep` (arguments and setup in Reproduce) | [Reproduce](gridded-scpdsi-prototype.md#reproduce) | R25, R26 |
| Gridded Palmer, CONUS | [#1638](https://github.com/monocongo/climate_indices/issues/1638), [#1639](https://github.com/monocongo/climate_indices/issues/1639) | `uv run python scripts/prototype_gridded_scpdsi.py prepare`, then `uv run python scripts/gridded_palmer_conus.py run`, `parity`, `divisions`, `compare` and `extract` (arguments and setup in Reproduce) | [Reproduce](gridded-palmer-conus.md#reproduce) | R15 to R20, R27 to R32 |

The stored parity reports are plain JSON once gunzipped. `compare` does not read `.gz`:

```bash
mkdir -p stored
for T in aarch64-apple-darwin aarch64-unknown-linux-gnu x86_64-apple-darwin x86_64-pc-windows-msvc x86_64-unknown-linux-gnu; do
  gunzip -c "intercomparison/studies/refimpl-34-parity/results/parity-$T.json.gz" > "stored/parity-$T.json"
done
uv run python scripts/measure_palmer_parity.py compare stored/parity-aarch64-apple-darwin.json parity.json
```

On macOS arm64 the last command must print `rust: 2 reports, 0 differing outputs`, and the same with `--backend python`. On another platform it reports the differences that [`palmer-rust-parity.md`](palmer-rust-parity.md) tabulates: against the macOS arm64 report, 1,980 Rust outputs on either Linux target, 9 on macOS x86-64 and 14 on Windows; and for the Python path 1,980 on Linux aarch64, 23 on Linux x86-64, 9 and 14.

### All Palmer studies at one release tag

The sections above pin the checkouts of the historical runs. To repeat every study on one release, use this sheet. Rehearse it on the release candidate first.

Rules:

- Every result goes to `$RUN`, outside the checkout. The scripts refuse a checkout with uncommitted files, so a result written into it stops the next step.
- `RUN` and `NCEI` are absolute paths. The scripts refuse a relative path that leaves the working directory.
- Docker runs `JonKing93/pdsi` and must be up. Do not upgrade `gfortran` or the Command Line Tools between the first build and the last step, because later steps check the compiler and the executables.
- `NCEI` has the files of I15, I16 and I23 to I25 under the relative paths that `INPUTS` in `matched.py` and `PROGRAMS` in `ncei_programs.py` give.

**1. Set up.** The last command must print nothing.

```bash
TAG=v3.4.1
NCEI=/absolute/path/to/ncei-files
RUN=/absolute/path/outside/the/checkout
WORK="$RUN/work"
git checkout --detach "$TAG"
uv sync --locked
uv run maturin develop --release
mkdir -p "$WORK/library" "$RUN/matched" "$RUN/variants" "$RUN/fidelity"
git status --porcelain
```

**2. Independent studies.** These can run at the same time as each other and as step 3.

```bash
uv run pytest -m validation tests/test_palmer_literature.py
uv run pytest tests/test_palmer_ties.py
uv run python intercomparison/studies/palmer-matched-inputs/matched.py --inputs "$NCEI" --results "$RUN/matched"
uv run python intercomparison/studies/palmer-matched-inputs/ncei_programs.py --inputs "$NCEI" --results "$RUN/matched"
uv run python intercomparison/studies/palmer-matched-inputs/calibration.py --inputs "$NCEI" --results "$RUN/matched"
uv run python intercomparison/studies/palmer-jonking93-variants/variants.py --inputs "$NCEI" --results "$RUN/variants"
(REPO="$PWD" && cd "$RUN" && "$REPO/.venv/bin/python" "$REPO/scripts/measure_palmer_parity.py" measure --out parity.json)
```

The recursion scripts write into their checkout, so they get one of their own. The first exits 1 because H5 fails.

```bash
git worktree add --detach "$RUN/section5" "$TAG"
(cd "$RUN/section5" && uv sync --locked && uv run maturin develop --release && { uv run python scripts/characterize_palmer_recursion_divergence.py; uv run python scripts/find_palmer_minimal_sequences.py; })
```

The parity workflow (`palmer-reproducibility`, started by hand on the tag) gives the reports of the five platforms. Its job for the Rust comparison fails by design where platforms differ, so compare the counts with the paper's platform table. The gridded study has its own [Reproduce](gridded-palmer-conus.md#reproduce) section. Its commands write into their checkout as well, and need the `aws` extra. Run them at the tag instead of the commits it names, in another worktree of their own, made like `$RUN/section5` but with the `uv sync` line of that section.

**3. The registered comparison.** All seven runs must come from the same clean commit.

```bash
STUDY=intercomparison/studies/refimpl-31-palmer
RECIPES=docs/research/reference-papers/containers
.venv/bin/python $STUDY/study.py library --work "$WORK" --backend python
.venv/bin/python $STUDY/study.py library --work "$WORK" --backend native
for MODE in published supplied-sp supplied-dp; do bash $RECIPES/palmer-ncei-pdi/run.sh . "$WORK/pdi_f-$MODE" $MODE; done
bash $RECIPES/palmer-jonking93/run.sh . "$WORK/jonking93"
bash $RECIPES/palmer-ktripa/run.sh . "$WORK/ktripa"
.venv/bin/python $STUDY/study.py compare --work "$WORK" --prereg-tag prereg/1633-1
.venv/bin/python $STUDY/verdicts.py "$WORK/results"
.venv/bin/python $STUDY/exploratory.py summary "$WORK/results"
.venv/bin/python $STUDY/exploratory.py pdi-per-process "$WORK/results" --work "$WORK"
```

**4. `pdi.f` statement by statement**, on the builds of step 3.

```bash
FIDELITY=intercomparison/studies/refimpl-46-pdi-fidelity
for PAIR in R0:394c23fa R1:0f37cefa R2:0fb9c78a R3:4aadaa0a; do mkdir -p "$RUN/src/${PAIR%%:*}"; git archive ${PAIR##*:} src | tar -x -C "$RUN/src/${PAIR%%:*}"; PYTHONPATH="$RUN/src/${PAIR%%:*}/src" uv run python $FIDELITY/fidelity.py library "$WORK/library/${PAIR%%:*}.npz" --revision $(git rev-parse ${PAIR##*:}); done
uv run python $FIDELITY/fidelity.py library "$WORK/library/main.npz" --revision $(git rev-parse HEAD) --stages
uv run python $FIDELITY/fidelity.py compare --work "$WORK" --results "$RUN/fidelity"
uv run python $FIDELITY/isolate.py --work "$WORK" --results "$RUN/fidelity"
```

**5. Compare, then store.** Compare each new record with the committed one before you copy it. Only these may differ:

- the environment, dates and commits;
- the digests of the built executables, and in `fidelity.json` also `double_is_the_refimpl31_executable` and the source digest of the current library;
- in `inputs.json`, the digests of the 14 `temps.npy` files that were corrected after the registered run ([#1722](https://github.com/monocongo/climate_indices/issues/1722)), and so `manifest_sha256` in `metrics.json`;
- in `matched.json` on another platform, the `sha256` under `pe`, which can change with the last bits of the math library.

`isolation.json` keeps its known count of 2,648 against an expected 2,649. If a result differs, stop and find out why.

Then, on a branch, store every new record beside the original, with the tag in its name, for example `metrics-v3.4.1.json.gz` (`gzip -n -9` for `metrics.json` and the parity reports). This applies to R1 to R13, R35 to R38, and `fidelity.json` and `isolation.json` in `intercomparison/studies/refimpl-46-pdi-fidelity/results/`. Replace no original: they are the runs that the reports state, and the paper's figures and tables keep reading them. Add a row for each new file to the [inventory](#artifact-inventory), update the row count in its test, and record the rerun as a dated amendment in each study's report. Then run `uv run python intercomparison/figures/make.py --check` and `uv run pytest tests/test_manuscript_figures.py tests/test_reproducibility_inventory.py tests/test_palmer_matched_inputs.py tests/test_palmer_jonking93_variants.py`.

Remove the second checkout with `git worktree remove "$RUN/section5"` once its two files are copied; git asks for `--force` because they are uncommitted.

**Run on `v3.4.1`.** The sheet was run on 2026-12-26 at `e27bcd9a876d152bc6275bd92c6f976d0b40edc4`, on macOS 27.3.1 arm64 with Python 3.14.7, NumPy 2.4.6 and GNU Fortran 16.2.0, and the five-platform parity run is [52014959789](https://github.com/monocongo/climate_indices/actions/runs/52014959789). Every difference from the original records is one that step 5 allows, so no result changed. The records are R39 to R57. The literature and tie tests passed. Each study's report has a dated amendment. The gridded studies, the performance timings and the scPDSI rescale-pass study (R14) were not part of this run; the parity reports do include `scpdsi()`.

## Figures and tables

| Item | Spec | Numbers come from | Regenerate command |
| --- | --- | --- | --- |
| Tables 1 to 5 and figures 1 to 3 of the comparison | [Specifications for manuscript 2](palmer-comparison.md#specifications-for-manuscript-2) | R1 to R6 | `uv run python intercomparison/figures/make.py` (`--check` compares with the committed outputs) |
| Divergence figure 1 (manuscript 2 Figure 4) | [Figure specifications](palmer-recursion-divergence.md#figure-specifications) | R12 | `uv run python intercomparison/figures/make.py`; `figures/figure4-divergence-rate.pdf`, SHA-256 `33715fd75a7c2622d459c5ab167cd1dffda939069278c5a2b38d463f1c17819d` |
| Divergence figure 2 (division 0101) | [Figure specifications](palmer-recursion-divergence.md#figure-specifications) | `intercomparison/studies/palmer-recursion-categories/results/categories.json`; [#1641](https://github.com/monocongo/climate_indices/issues/1641) adds its inventory row | `uv run python intercomparison/figures/make.py`; `figures/figure-division-0101-divergence.pdf`, SHA-256 `3832a5609fbf8d0e2a7b2326380a06a368da7b6206b2063648ac8f231ead45e8` |
| Parity table (manuscript 2), and the sentence, which is prose | [Table for manuscript 2](palmer-rust-parity.md#table-for-manuscript-2), [Sentence for the manuscript](palmer-rust-parity.md#sentence-for-the-manuscript) | R7 to R11 | `uv run python intercomparison/figures/make.py`; `tables/table6-parity.tex`, SHA-256 `64cbcdb0c2c23b74c33d7cd7c3bd977ffa9c1b8a29170b8dd3837fff4192ad45` |
| Performance table and figure (manuscript 2) | [palmer-performance.md](palmer-performance.md) | R21 to R23 | `uv run python intercomparison/figures/make.py`; `tables/table7-performance.tex`, SHA-256 `7b1e33b6e864d487148b3483112b25a83d3a15fd7dcd45d410b090a9088e07f9`; `figures/figure5-performance-grid.pdf`, SHA-256 `ec19cded80420016caf4dbbe513d2dfdd8fa6862ac825a742c40eb7a4922d09e` |
| Gridded Palmer figures | [Figure specifications](gridded-palmer-conus.md#figure-specifications), as amended by [A6](gridded-palmer-conus.md#amendments) | R15 to R19, R27 and I20. R27 is the extract of R24, so the 7.4 GiB store is not needed; I20 is the nClimDiv fixture that panel (b) paints | `uv run python intercomparison/figures/make.py`; `figures/figure-conus-drought-month.pdf`, SHA-256 `a4e8a6b347f19eaeb989b7f3334e7fde8a9734d4e3552f359c7e720d5ed9a2c9`; `figures/figure-conus-division-difference.pdf`, SHA-256 `9dd7683c00d268ba245c95b29319f255592a4b64c892079bb8184ffcbc8e798b` |

The figure and table pipeline is REFIMPL-40, #1642. The digests are of the files under `docs/research/reference-papers/manuscript-2/`, which `--check` compares byte for byte with a fresh run.

## Bundle recipe

The bundle is the research layer: recipes, tier records, studies, stored results, the inventory's test and `docs/algorithm_refs/palmer-provenance.md`, whose digest is in the numbers ledger. It leaves out everything else that the software version archives (`src/`, `crates/`, the rest of `tests/`, the environment files, `hatch_build.py`, `README.md` and the rest of `docs/`), and the fixtures dataset holds the Paper B trees of `tests/fixture/`. A reader unpacks the bundle at the root of a checkout of the software version with `tar -xzf <bundle>.tar.gz --strip-components=1`, and the fixtures dataset into `tests/fixture/`. That checkout serves the figures, the tables and the stored records. To repeat a study, use a second checkout without the bundle, because the study scripts refuse uncommitted files.

Cut it from a research tag on `main`, not from the release tag (maintainer decision, 2026-12-26). The `v3.4.1` tag is older than the DOI in `CITATION.cff` and than the records of the studies repeated on that release, which [step 5 of the sheet](#all-palmer-studies-at-one-release-tag) stores later. The bundle still cites the version DOI of `v3.4.1`, the code that the studies ran on.

- **When:** once `main` has every Paper B record, the repeated gridded run included, and before a release-prep commit changes the version in `CITATION.cff`.
- **Name:** `paper-b/1`, like the pre-registration tags. It starts neither release workflow.
- **No GitHub release:** push the tag only. Zenodo would archive a GitHub release as a new version of the software.
- **Environment files:** `pyproject.toml`, `uv.lock`, `Cargo.toml`, `Cargo.lock` and `rust-toolchain.toml` come with the checkout of the software version, so a later lock file cannot replace the one that the studies used.

Run this on a clean clone. Tagging and depositing are maintainer steps. The variable is `RESEARCH_TAG` because the sheet above sets `TAG` to the release tag. The parentheses make a subshell that stops at the first failure, including one inside the checksum pipeline, so a missing `RESEARCH_TAG` cannot leave a partial `SHA256SUMS`, and a rerun starts clean:

```bash
(
  set -euo pipefail
  RESEARCH_TAG="${RESEARCH_TAG:?set RESEARCH_TAG to the research tag, such as paper-b/1}"
  BUNDLE="climate_indices-reproducibility-${RESEARCH_TAG//\//-}"
  PATHS=(docs/research/reference-papers docs/algorithm_refs/palmer-provenance.md intercomparison scripts benchmarks tests/test_reproducibility_inventory.py LICENSE CITATION.cff)
  git archive --format=tar.gz --prefix="$BUNDLE/" --output="$BUNDLE.tar.gz" "refs/tags/$RESEARCH_TAG" -- "${PATHS[@]}"
  rm -rf "$BUNDLE.d"
  mkdir "$BUNDLE.d"
  tar -xzf "$BUNDLE.tar.gz" -C "$BUNDLE.d"
  (cd "$BUNDLE.d/$BUNDLE" && LC_ALL=C find . -type f | LC_ALL=C sort | xargs shasum -a 256) > SHA256SUMS
)
```

To verify a deposit, put the tarball and `SHA256SUMS` in one directory, extract the tarball, and run `(cd climate_indices-reproducibility-<tag> && shasum -a 256 -c ../SHA256SUMS)`, with `-` for the `/` in the tag.

Deposit the tarball and `SHA256SUMS`, list the software version DOI and the fixtures dataset DOI as related identifiers, and then write the bundle DOI into the Availability Statement. I4, I5, I11, I11b, I12 and I12b are not in the repository, so `PATHS` cannot carry them; whether the maintainer adds those files is the decision under "Before depositing".

## Draft Availability Statement for manuscript 2

The preprint has its own statement, approved on 2026-12-29: [`availability.tex`](https://github.com/monocongo/climate_indices/blob/main/paper/palmer/sections/availability.tex). Its sentence on licenses changed afterwards, for [#2115](https://github.com/monocongo/climate_indices/issues/2115), and was approved on 2027-01-02. It names release 3.4.1 and the commit with the records, and says that the records and fixtures will be deposited with a DOI before the journal submission. The draft below is for the journal version.

The venue is open ([#1812](https://github.com/monocongo/climate_indices/issues/1812)). The [portfolio](portfolio.md) records the AMS rule, from a search summary that it has not confirmed against the AMS page: archive data and software in FAIR-aligned repositories and cite them with persistent identifiers in an Availability Statement after the Acknowledgments. A GMD submission would call it "Code and data availability" and ask for the same content. Angle brackets are values still to be filled in; the software DOIs are under [Identifiers](#identifiers).

> **Availability Statement.** The software is `climate_indices` version `<version>`, archived at `<software version DOI>` (all versions: `<software concept DOI>`) under the BSD-3-Clause licence, with the Boost.Math-derived coefficients under BSL-1.0; the self-calibrating implementation's terms remain undetermined (#1765). The recipes, pre-registrations, tier records, stored results and per-study reproduction commands for this study are archived at `<bundle DOI>`, which references that software version. The fixtures that the studies read, namely 344 climate-division series, the NCEI nClimDiv Palmer indices and the transcribed tables of Palmer (1965), are archived as version `<fixtures version>` at `<fixtures dataset DOI>` under `<licence(s), pending the decisions on I2 and the palmer/ oracle arrays>`. The input data are public: NOAA nClimGrid-Monthly (Vose et al., 2014, doi:10.7289/V5SX6B56) and NCEI nClimDiv. The terms of the USGS soil properties dataset (doi:10.5066/P9TI3IS8) and of the NCEI climate-division polygons are not yet confirmed (I13, I14). NOAA replaces the nClimGrid files in place. The pinned retrievals can no longer be downloaded, and the gridded study ran on the 2026-11 retrieval; the archive holds the digests of both and the content digest of the 1981 to 2024 window, and `<state which copies are deposited>`. Comparator programs (NCEI `pdi.f`, JonKing93/pdsi, ktripa/scpdsi-tools, Sibada/scPDSI) are not redistributed; the bundle gives the pinned commits and, for the downloaded sources, the checksums that the recipes verify. The tables and figures are regenerated by `uv run python intercomparison/figures/make.py`.

## Not done here

| Piece | Why | Owner |
| --- | --- | --- |
| Deposit of the bundle and of the fixtures dataset | only the maintainer deposits | maintainer |
| Paper A rows and its availability statement | Paper A is a separate slice | [#1808](https://github.com/monocongo/climate_indices/issues/1808), [#1643](https://github.com/monocongo/climate_indices/issues/1643) |
| Archive of the pinned nClimGrid bytes, and the T2 files | decisions in "Before depositing" | maintainer |
| The full run from the deposited bundle, on a machine that has only the DOIs | needs every item above | the last #1641 pull request |

## Fresh-machine check

Steps, each run in a fresh clone with nothing carried over:

1. **Stored parity reports against a new measurement** (REFIMPL-34). Check out `b3854aaf`, run `uv sync --locked` and `uv run maturin develop --release`, then `measure --out parity.json`. Gunzip the stored `parity-aarch64-apple-darwin` report as above (from the branch or `main` that holds it, with `git show <ref>:<path> | gunzip`) and run `compare` against `parity.json`. All 3,440 output digests must match on macOS arm64. Then check out the head of the branch, run `uv sync --locked` and `uv run maturin develop --release` again (without the rebuild, `measure` would run the old extension), run `measure`, and compare it with the same stored report, to confirm that the Rust-equals-Python result (H1: maximum difference 0.0 on macOS arm64) holds on the current code.
2. **Stored metrics against stored results** (REFIMPL-31). In a clone of the branch head, copy `inputs.json`, `attribution.json` and `metrics.json.gz` from `intercomparison/studies/refimpl-31-palmer/results/` to a directory outside the clone, and pass that directory as an absolute path (the scripts refuse a relative path that leaves the working directory). Run `verdicts.py` and `exploratory.py summary` on that directory, and `diff` the two files they write against the committed `verdicts.json` and `exploratory.json`. Both scripts write beside their inputs, so never point them at the committed directory.
3. **Inventory test.** `uv run pytest tests/test_reproducibility_inventory.py`.

### Run record

Run on 2026-12-10 (local time) on an Apple M5 (4 performance and 6 efficiency cores), 32 GB, macOS 27.2.1, Python 3.14.7, NumPy 2.4.6, rustc 1.99.0 (`b940084d7`), uv 0.13.13. The machine was not idle. The 1-minute load average was between 4.7 and 6.2 for the two `measure` runs and the step 2 scripts, and about 10.9 when the first build started, just after the full test suite. The user's own applications held the load, so the times are upper bounds, not benchmarks.

Both clones were made with `git clone` from the maintainer's local checkout and not from GitHub, because the branch was unpushed. The stored reports were read from the branch ref with `git show <ref>:<path> | gunzip`, as step 1 says.

| Step | Commit | What ran | Result | Time |
| --- | --- | --- | --- | --- |
| 1 | `b3854aaf` | `uv sync --locked`; `uv run maturin develop --release` (24 crates compiled from scratch); `measure --out parity.json` | 344 divisions; maximum Rust-versus-Python difference 0.0; no sign, NaN or infinity mismatch; Rust identical to Python in all 344 divisions | sync 0.7 s (cached packages); build 9.1 s; measure 31.1 s wall, 72 s user |
| 1 | `b3854aaf` | `compare` of that report with the stored `parity-aarch64-apple-darwin` (R7), for each backend | `rust: 2 reports, 0 differing outputs` and `python: 2 reports, 0 differing outputs`: all 3,440 output digests match the CI run | seconds |
| 1 | `3f6ed671` (branch head, `origin/main` `637f53b5` plus the two commits before this record) | build; `measure`; `compare` with R7 | H1 holds on current code: maximum difference 0.0, 344 identical divisions, no mismatch; 0 differing outputs on both backends | build 8.4 s; measure 36.2 s wall, 91 s user |
| 2 | `3f6ed671` | `verdicts.py` and `exploratory.py summary` on a copy of `inputs.json`, `attribution.json` and `metrics.json.gz` | `verdicts.json` and `exploratory.json` are byte-identical to the committed files (digests R4 and R5). The verdict script prints `expectation 2: FAIL (H2a, H2b, H2c, H2d)`, which lists the members of the expectation: H2a and H2b fail, as registered, and H2c and H2d pass | 0.7 s and 0.6 s |
| 3 | `3f6ed671` | `uv run pytest tests/test_reproducibility_inventory.py` | 50 passed | 0.1 s |
| 3 | `3f6ed671` | `uv run pytest -m validation tests/test_palmer_literature.py` | 20 passed | 0.04 s |

The whole-file digest of a new `parity.json` differs from the stored report, because each report embeds the machine's toolchain strings and extension path. Only the per-output digests that `compare` reads are comparable.

The check found one error in this document: the first draft gave `uv run pytest tests/test_palmer_literature.py` for #1630, which collects no tests (see the study table). The inventory had 49 rows and its test 50 cases at `3f6ed671`; the inventory test checks each current row and the table structure.

**Not run in this slice.** The other four platforms of the parity run (they exist only in CI). The commands for #1631 (about 14 minutes), the pre-registered #1633 reruns from the containers, #1635, #1637 (hours), and #1638 and #1639 (about 3.3 GB of nClimGrid, a soil file, and about 12 GiB of memory). The T2, T3 and T4 downloads. The full run from deposited DOIs belongs to the last #1641 pull request.
