# Reference sources

One place for the papers and reference code behind the REFIMPL work (Palmer first,
other index families later). Each source has a stable id, a manifest entry, and, where
the licence allows, a file and a page-cited notes file. This folder is excluded from
Sphinx (`docs/conf.py`) and from the sdist and wheel (`docs/` is excluded in `pyproject.toml`).

## Layout

```
sources.yaml        manifest, one entry per source (field meanings in its header)
NOTES-TEMPLATE.md   template for a per-source notes file
<family>/pdf/       papers cleared for commit
<family>/notes/     page-cited notes, <id>.md
<family>/code/      reference code cleared for commit
local/              gitignored: files not cleared for commit, <id>.<ext>
external/           gitignored: clones and downloads of third-party code and data, one <id>/ directory each,
                    pinned by commit or sha256
```

`palmer/` is the first family workspace. Create other family folders only when their files are needed.
Keep cleared data and data documentation directly under `<family>/`.

Do not use Git LFS here: `.gitattributes` applies it to `*.nc` only, and anonymous
agent clones cannot fetch LFS objects.

## Ids

Use the id in the manifest, `palmer-provenance.md`, and ticket comments.
The id is the file stem under `local/` and `<family>/`.
Under `external/<id>/`, keep upstream file names unchanged. Papers: `<surnames>-<year>`, all surnames for one or two authors
(`palmer-1965`, `heddinghaus-sabol-1991`), the first author's for three or more
(`wells-2004`). Code: a short slug (`ncei-pdi-f`, `sibada-scpdsi-0.1.3`).

## What may be committed

This folder contains no tracked third-party source files (REFIMPL-27, #1629, maintainer 2026-12-04). Commit page-cited
notes with short quotes; keep files under `local/` or `external/`. Every manifest entry is
`committable: 'no'`. Quote `'yes'` and `'no'` to keep them YAML strings. A later `'yes'` needs a new
maintainer decision and a recorded `license_evidence`; revisit after REFIMPL-06 (#1608) if NCEI or NDMC
state terms.

- Publisher-copyright papers are not committed.
- Keep local GPL-3 clones under `external/<id>/`. Do not commit or vendor comparator code
  (`comparators.lock.yaml`).
- Keep each untrusted download in a new directory. Hash each file. Pass paths as arguments.
  Do not execute or compile the files unless the maintainer approves a comparator or oracle run.
  For an approved run, build and run the code in an isolated, disposable environment outside the repository.
  Give it no host credentials, secrets, or write access to the checkout.
  Commit only numeric outputs and their provenance (for example, `tests/fixture/palmer/provenance.json`).

Default pytest discovery searches only `tests/` to avoid importing downloaded reference code.

## Add a source

1. Add an entry to `sources.yaml`. Record only verified facts and their evidence; leave unknown fields `null`.
2. Place the file under `local/` or `external/` (or `<family>/` once cleared).
3. Record `local_path` and `sha256` (`shasum -a 256 <path>`).
4. Write `<family>/notes/<id>.md` from `NOTES-TEMPLATE.md`.
5. Update the tickets the source unblocks and the status table below.

## Prompt against a source

Cite the id, point at `<family>/notes/<id>.md` when it exists, and name the provenance
rows or D-items the work is for. Example: "Using `heddinghaus-sabol-1991`, check
provenance row 22 and D2; record the page in its notes file."

## Status

<!-- Regenerate from sources.yaml: id, kind, status, committable. -->

| id | kind | status | committable |
| --- | --- | --- | --- |
| `palmer-1965` | paper | opened | no |
| `alley-1984` | paper | opened | no |
| `karl-1986` | paper | opened | no |
| `wells-2004` | paper | opened | no |
| `heim-2002` | paper | opened | no |
| `ncei-divisional-readme` | data-doc | opened | no |
| `sibada-scpdsi-0.1.3` | code | opened | no |
| `heddinghaus-sabol-1991` | paper | opened | no |
| `karl-knight-1985` | paper | not-opened | no |
| `jacobi-2013` | paper | opened | no |
| `ncei-pdi-f` | code | opened | no |
| `ncei-spi-f` | code | located | no |
| `ncei-soilcnst-asc` | data | located | no |
| `ncei-soilconstdiv-2024` | data | opened | no |
| `ncei-pdi-v2` | code | opened | no |
| `ncei-nclimdiv-20261207` | data | opened | no |
| `wells-cpp-original` | code | opened | no |
| `cran-scpdsi-0.1.3` | code | located | no |
| `spade-2020` | paper | located | no |
| `dficklin-cageo-paper` | code | located | no |
| `jonking93-pdsi` | code | located | no |
| `vose-2014` | paper | opened | no |
| `cru-scpdsi-global-2025` | data | opened | no |
| `cru-scpdsi-readme-2025` | data-doc | opened | no |
| `vanderschrier-2013` | paper | located | no |
| `barichivich-2026` | paper | located | no |
| `webb-2000` | data | located | no |
| `dai-gdex-d299000` | data | opened | no |
