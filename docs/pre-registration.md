# Pre-registered studies

Reference-implementation studies run under the evaluation protocol fix their design before they
run. The pre-registration is committed and tagged `prereg/<ticket>-<n>`, and the results cite
that tag. This page says how the pieces fit together.
{doc}`adr/0029-reference-implementation-evaluation-protocol` records the decision, and the
[evaluation protocol](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/protocol.md)
holds the rules.

## Why studies are pre-registered

The project maintains one of the packages compared, so the design is fixed under a tag before
the run and a later change is an amendment. The Context section and decisions 2 and 3 of
ADR-0029 give the reasoning. The protocol's
[Pre-registration](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/protocol.md#pre-registration)
section lists what the file must name.

Pre-registered does not mean blind. Each study [listed below](#finding-the-studies) states what
was already known when its pre-registration was written.

## Creating the tag

The maintainer approves each tag and each push. The tag is annotated, with the date in its
message, and in practice goes on the `main` commit that merges the pre-registration file.

`prereg/1639-1` is instead on `d38ba070`, the branch commit that adds the file. A
merge commit brought that commit into the history of `main`. A squash merge would not have, and
the ancestry check below would then fail for a result committed on `main`.

## Checking a result against its tag

The protocol's
[Pre-registration](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/protocol.md#pre-registration)
section gives the two git commands to run. The tag must resolve to the commit the result cites,
and that commit must be an ancestor of the commit that adds the results. Passing both does not
prove when the study ran.

The REFIMPL-31 and REFIMPL-47 study scripts do part of this. `study.py compare --prereg-tag`
looks the tag up among the ancestors of `HEAD` and records the tag and its commit under
`preregistration` in `metrics.json`.

The scripts also accept a lightweight tag. That is unintended
([#1910](https://github.com/monocongo/climate_indices/issues/1910)), because the protocol
requires an annotated one. Until it is fixed, check that `git cat-file -t <tag>` prints `tag`.

## Amendments

Anything changed after the tag is an amendment. Step 4 of the protocol's
[procedure](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/protocol.md#pre-registration)
says how to record one. For worked records, see the amendments of the
[Palmer comparison](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/palmer-comparison-prereg.md#amendments)
and the
[gridded demonstration](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/gridded-palmer-conus.md#amendments).

## Adapter tags

The protocol's
[Safeguards](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/protocol.md#safeguards)
require every adapter configuration (the arguments passed to each package) to be committed and
tagged before the run, and they count `climate_indices` as a comparator like the others.
Criterion C6 requires each result to record that tag and its commit hash, and a result missing
either is not reportable. The
[Pre-registration](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/protocol.md#pre-registration)
check confirms that each adapter tag points to the configuration commit the pre-registration
names. No separate adapter tag has been made:

- REFIMPL-31 defines each configuration as the recipe or script at the tagged commit, so
  `prereg/1633-1` is its adapter tag, and the check applies to it.
  [Amendment 2](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/palmer-comparison-prereg.md#amendments)
  lists changes made to the recipes after the tag.
- REFIMPL-37 and REFIMPL-47 run only `climate_indices`, against stored products. Their
  pre-registrations fix its arguments under *Fixed choices*, but neither names an adapter tag:
  the REFIMPL-37 run record says it has no adapter configuration, and REFIMPL-47 has not run.
  Whether the pre-registration tag covers the library's configuration is open
  ([#1913](https://github.com/monocongo/climate_indices/issues/1913)).

## Tag protection

Since 2026-12-14 the repository's *Protect release tags* ruleset includes `refs/tags/prereg/*`.
It blocks moving or deleting a pushed pre-registration tag, and new tags can still be created.

A plain `git fetch` never replaces a tag that your clone already has. To compare your tags with
the repository's, where `origin` is this repository, run:

```bash
git ls-remote --tags origin 'prereg/*'
git show-ref --tags -d | grep prereg/
```

## Finding the studies

Each pre-registration's header names its tag. A header can name a tag that has not been made yet.

- [Palmer cross-implementation comparison](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/palmer-comparison-prereg.md)
  (REFIMPL-31), with its
  [results](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/palmer-comparison.md)
  and [study script](https://github.com/monocongo/climate_indices/blob/main/intercomparison/studies/refimpl-31-palmer/study.py)
- [Gridded CONUS Palmer demonstration](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/gridded-palmer-conus.md)
  (REFIMPL-37)
- [Global scPDSI characterization](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/global-scpdsi.md)
  (REFIMPL-47), with its
  [study script](https://github.com/monocongo/climate_indices/blob/main/intercomparison/studies/refimpl-47-global-scpdsi/study.py)
