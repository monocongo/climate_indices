# Release Process

This is the maintainer runbook for releasing `climate_indices`. Releases are
tag-based from `main`; pushing a valid release tag starts the GitHub Actions
release workflow and publishes to PyPI through Trusted Publishing.

The Rust crate `climate-indices` has its own release track, described under
*Rust crate release* below. It publishes to crates.io from a separate tag
namespace and never publishes to PyPI.

## Release invariants

- `main` is trunk and must be releasable.
- Release tags use exact SemVer format: `vX.Y.Z`.
- A release tag's commit must be reachable from `origin/main`.
- Package versions omit the leading `v`: `X.Y.Z`.
- The Git tag, `pyproject.toml`, GitHub Release, and PyPI version must match.
- The maintainer creates and pushes release tags; agents never perform these actions.
- Crate tags use their own namespace, `climate-indices-vX.Y.Z`, so neither release
  workflow can start the other.
- Long-lived `release/*` branches are avoided except for approved maintenance
  work on older supported versions.

## Pre-release checklist

1. Confirm the release scope, then number it by the largest change since the last release:

   | Change since the last release | Package version |
   |---|---|
   | A Stable API (README, *API stability*) or CLI option removed or changed incompatibly, or a numerical default changed (distribution, calibration period, zero handling) for input the last release could compute | major |
   | Output moves beyond an existing fixture's tolerance, bug fixes included | at least minor, with a *Numerical changes* entry |
   | New function or option, or a Beta or undocumented name removed or changed | minor |
   | Fix with no output shift beyond tolerance | patch |

   A default that changes only where the last release raised or returned invalid output (for
   example zeros) is not major. Number it by row 2 if output moves beyond an existing
   fixture's tolerance, and by row 4 if it does not.

   On the crate's `0.x` track, an addition that keeps the public API working raises the
   patch number, as `0.1.0` to `0.1.1` did, and a breaking change or an output move
   beyond a fixture's tolerance raises the middle number.
2. Fetch current `main`:
   ```bash
   git fetch origin
   ```
3. Create a release-prep branch in its own worktree:
   ```bash
   git worktree add ../climate_indices-release-X.Y.Z -b chore/release-X.Y.Z origin/main
   cd ../climate_indices-release-X.Y.Z
   ```
4. Update `pyproject.toml` to `X.Y.Z` and refresh `uv.lock` if the version changes.
   Set `version:` in `CITATION.cff` to the same `X.Y.Z`;
   `tests/test_release_integrity.py` compares the two at release time. The field
   went stale at 3.1.0 through the 3.1.1 and 3.2.0 releases.
5. Keep the versioned `CHANGELOG.md` entry marked `unreleased` while the date is
   undecided; replace it with `## [X.Y.Z] - YYYY-MM-DD` before freezing the
   candidate, and set `date-released` in `CITATION.cff` to the same day;
   `tests/test_release_integrity.py` compares the two. On a tag build it also requires
   that day to be the annotated tag's own tagger date, and any versioned release-notes
   document present to repeat it in its opening paragraph; if the tag slips past the
   recorded day, re-date all of them, freeze the candidate again, and rehearse it.
6. Reconcile the changelog, curated release notes, and migration guide with all
   changes selected for this release. Remove pre-publication draft notices from the
   release notes before freezing; refresh story-note metrics only against a named SHA.
   Also reconcile the install instructions: when this release changes an optional
   extra or a dependency pin, update `README.md` and the docs that quote the install
   command, and replace any "install from a checkout" note with the PyPI command
   once the new metadata is what PyPI will serve. If any changed file is listed in
   `SUMMARY_FILES` or `FULL_FILES` in `scripts/generate_llms_txt.py`, run
   `uv run scripts/generate_llms_txt.py` and commit `llms.txt` and `llms-full.txt`.
7. Give the changelog entry a `### Numerical changes` section that says which outputs
   moved and by how much, or that none did. Start from the merged pull requests
   labelled `numerical-change`, then read every commit since that tag that touches
   numerical code: the label is required only for a changed fixture, no gate applies
   it, and any subject, not only `fix`, can shift output. Merge commits stay in the
   list, because resolving a conflict can change output; `--full-history` keeps a
   merge that Git's default history simplification would drop for matching one
   parent. Read each one with `git show --remerge-diff`, which prints what the merge
   changed beyond Git's automatic merge, and nothing for a clean one; plain
   `git show` can hide a resolution that kept one side. Set `PREV` to the last
   release tag. The block fetches first, so the scan reads the current `main`; if
   `main` moves before the candidate is recorded, run it again and update the
   section:

   ```bash
   git fetch -q origin
   PREV=vX.Y.Z
   SINCE="$(git log -1 --format=%cs "$PREV")"
   gh pr list -R monocongo/climate_indices --state merged --label numerical-change \
     --limit 200 --search "merged:>=$SINCE" --json number,title --jq '.[] | "#\(.number) \(.title)"'
   git log --full-history --format='%h %s' "$PREV..origin/main" -- src crates Cargo.lock uv.lock
   ```

8. Check licence and lineage for everything new since that tag. No new code may derive
   from GPL or AGPL source; `docs/licensing.md` records the one exception, the
   self-calibrating Palmer path of releases up to v3.4.1, which
   [#1765](https://github.com/monocongo/climate_indices/issues/1765) replaced. New third-party
   code is listed in `THIRD_PARTY_NOTICES.md`, in `docs/licensing.md`, and for the crate
   in `crates/climate-indices/LICENSE`. Read every merged pull request and issue
   labelled `licence`. No gate applies that label, so also read every merged pull
   request that adds a dependency or a new source file. This lists the commits that
   change a dependency manifest, merge commits included because resolving a
   conflict can add a dependency; read each merge with `git show --remerge-diff`,
   as in step 7:

   ```bash
   PREV=vX.Y.Z
   git log --full-history --format='%h %s' "$PREV..origin/main" -- pyproject.toml uv.lock Cargo.lock 'crates/*/Cargo.toml'
   ```

9. Run validation locally.
10. Open a PR into `main`.
11. The maintainer merges after review and passing CI; agents never merge.

## Freeze the candidate before tagging

1. Resolve the maintainer-selected correctness and hardening scope, then merge the
   release-prep PR after review and green CI. An old PR's proposed date or candidate
   SHA is historical, not a release instruction. For 3.0.0, reconcile the still-open
   [PR #1266](https://github.com/monocongo/climate_indices/pull/1266) with the final
   release record instead of retaining its October 6 target date.
2. Record the candidate on the release ticket. Run this:

   ```bash
   git fetch -q origin && git log -1 --format='**CANDIDATE_SHA**=`%H`%n%n%H %ci %s' origin/main
   ```

   Check that the last line names the commit you intend to release. Then post the whole
   output, unchanged, as a new comment on the release ticket. It looks like this:

   ```markdown
   **CANDIDATE_SHA**=`0123456789abcdef0123456789abcdef01234567`

   0123456789abcdef0123456789abcdef01234567 2026-01-02 10:00:00 -0500 Merge pull request #1 from ...
   ```

   Add nothing to it and type nothing by hand. Also record the intended release date on
   the ticket. If you freeze again, edit the older candidate comment to say it is
   superseded.

   Wherever this page sets `CANDIDATE="..."`, paste only the 40 characters between the
   backticks. Never fill it from `origin/main` or `HEAD` afterwards: the comparison
   would then pass for a commit that was never frozen.
   Confirm the changelog no longer says `unreleased` and the release notes no longer say
   draft. Hold unrelated merges through the tag push.
3. Validate and rehearse that exact SHA, including every native-wheel and no-Rust
   install leg. Any change to the candidate requires another freeze and rehearsal;
   do not reuse a previous green run for a different commit.
4. The maintainer verifies the upstream `release` environment's required reviewers
   and PyPI Trusted Publishing settings before approving publication. Merely naming
   `environment: release` in YAML does not enforce approval. For 3.0.0, record these
   checks under [#1015](https://github.com/monocongo/climate_indices/issues/1015) and
   rehearsal evidence under [#1014](https://github.com/monocongo/climate_indices/issues/1014).
5. The maintainer confirms before tagging that an active Zenodo webhook receives
   release events; Zenodo does not archive a release made while its integration is
   off. This command prints `true` only when such a hook exists. It prints a boolean
   rather than the URL, which can carry a token:

   ```bash
   gh api repos/monocongo/climate_indices/hooks \
     --jq '[.[] | select(.active and any(.events[]; . == "release" or . == "*")) | .config.url] | any(test("zenodo\\.org"))'
   ```

## Validation commands

Prepare the development environment and verify that the lockfile is current:

```bash
uv sync --locked --dev
```

Run the normal quality gate in that prepared environment. Every
`uv run --no-sync` command must also include `--no-build` so `uv` uses only the
already prepared environment and does not implicitly build packages:

```bash
uv run --no-sync --no-build ruff check src/ tests/
uv run --no-sync --no-build ruff format --check src/ tests/
uv run --no-sync --no-build ty check
uv run --no-sync --no-build pytest
uv run --no-sync --no-build pytest -m validation
```

Run release integrity checks before pushing a tag:

```bash
uv run --no-sync --no-build pytest tests/test_release_integrity.py
```

Use the locked build backend when you prepare artifacts for the release PR:

```bash
uv run --no-sync --no-build python -m build --no-isolation
uv run --no-sync --no-build twine check dist/*
```

## Release rehearsal (pre-publication smoke test)

The release workflow cannot be rehearsed end to end upstream: `publish` either
publishes or fails, and `create-release` runs only after it. Rehearse everything
up to that boundary in a separate rehearsal repository, so a defect in the tag
guard, the version match, the test matrix, the build, or the wheel checks
surfaces before the real tag.

This rehearsal is the substitute for a release candidate: the workflow guard
accepts only exact `vX.Y.Z` tags, so there is no `rc` lane to publish.

Run it from the frozen release candidate — the commit the real tag will point
at, with the release-prep PR already merged.

### Rehearsal target

Rehearsals run in a **rehearsal repository**: a repository that is not
`monocongo/climate_indices`. The default is one copy,
`<owner>/climate_indices-rehearsal`, created once and reused for every release:
push each candidate as its `main`, then push the release tag. A fork under a
different owner is equivalent — upstream cannot be forked into its own owner,
and a fork costs an account switch without proving anything more. Repository
visibility does not change what the rehearsal proves: PyPI matches a trusted
publisher by owner, repository, workflow, and environment, not by visibility, and
the target is not a publisher either way. Keep the copy public where possible —
standard runners are free in public repositories, while a private copy spends the
account's included minutes and bills macOS legs at a 10x multiplier. Make it
private only if the run logs or artifacts must stay non-public.

Whichever target is used, it must have Actions enabled, must not be a PyPI
trusted publisher, and must not define a `release` environment protection rule:
a required review would park `publish` in an approval wait, which is not the
expected outcome and evidences nothing. Never add publishing credentials to the
rehearsal repository.

```bash
gh repo create <owner>/climate_indices-rehearsal --public \
  --description "Release-workflow rehearsal; not a PyPI publisher"
```

### Rehearsal steps

Set `CANDIDATE` to the SHA copied from the release ticket (see *Freeze the
candidate before tagging*, step 2), and `TAG` to the real release tag, not an rc.
For an equivalent fork, set `TARGET` to `<fork-owner>/climate_indices`.

```bash
CANDIDATE="<full 40-character SHA recorded on the release ticket>"
TAG=vX.Y.Z
TARGET="<owner>/climate_indices-rehearsal"

rehearsal_setup() {
  local head
  SHA=
  [[ -n ${CANDIDATE:-} ]] \
    || { echo "set CANDIDATE to the full 40-character SHA recorded on the release ticket"; return 1; }
  [[ -n ${TAG:-} ]] || { echo "set TAG to the release tag"; return 1; }
  [[ -n ${TARGET:-} ]] || { echo "set TARGET to the rehearsal repository"; return 1; }
  CANDIDATE="$(printf %s "$CANDIDATE" | tr A-F a-f)"
  [[ "$CANDIDATE" =~ ^[0-9a-f]{40}$ ]] \
    || { echo "CANDIDATE is not a full 40-character SHA: $CANDIDATE"; return 1; }
  [[ "$TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] \
    || { echo "TAG is not a vX.Y.Z release tag: $TAG"; return 1; }

  git fetch -q origin || { echo "cannot fetch origin"; return 1; }
  git checkout --detach "$CANDIDATE" || return 1
  head="$(git rev-parse HEAD)"
  [[ "$head" == "$CANDIDATE" ]] || { echo "not at the frozen candidate: $head"; return 1; }
  git merge-base --is-ancestor "$head" origin/main \
    || { echo "candidate is not on origin/main: $head"; return 1; }
  git status --short
  SHA="$head"
}
rehearsal_setup
```

These checks stop the setup before any push when a value is empty, or when
`CANDIDATE` or `TAG` is still a placeholder or otherwise malformed. They test
explicitly because, in an interactive shell, `${VAR:?}` reports the error but does
not stop the rest of a paste. They run inside a function so that a failure returns
from it and leaves the shell open; `exit` would close an interactive shell. `SHA`
is set only when every check passes. The `git status --short` output must be empty.

1. Push the candidate as the rehearsal repository's `main`, then its tag. The
   `validate-release-tag` job requires the tagged commit to be reachable from
   the repository's `origin/main`, so `main` lands first. The tag push starts the
   unchanged workflow. The rehearsal repository holds no unique state, so these
   pushes force it to the new candidate when a rehearsal is repeated. Pushing a SHA
   to a tag ref creates a lightweight tag, which has no tagger date: the changelog
   date guard therefore checks only that the record is dated here, and the tag-date
   equality is exercised by the annotated tag production uses:

```bash
rehearsal_push() {
  [[ -n ${SHA:-} ]] || { echo "SHA is not set: run the rehearsal setup block in this shell first"; return 1; }
  [[ -n ${TAG:-} ]] || { echo "TAG is not set: run the rehearsal setup block in this shell first"; return 1; }
  [[ -n ${TARGET:-} ]] || { echo "TARGET is not set: run the rehearsal setup block in this shell first"; return 1; }
  [[ "$TARGET" =~ ^[A-Za-z0-9-]+/[A-Za-z0-9._-]+$ ]] \
    || { echo "TARGET is not a plain owner/name repository: $TARGET"; return 1; }
  [[ "$(printf %s "$TARGET" | tr A-Z a-z)" != monocongo/climate_indices ]] \
    || { echo "TARGET is the upstream repository: never push a rehearsal there"; return 1; }

  git push --force "https://github.com/$TARGET.git" "${SHA}:refs/heads/main" || return 1
  [[ "$(git ls-remote "https://github.com/$TARGET.git" refs/heads/main | cut -f1)" == "$SHA" ]] \
    || { echo "rehearsal main is not at $SHA: tag not pushed"; return 1; }

  git push --force "https://github.com/$TARGET.git" "${SHA}:refs/tags/$TAG" || return 1
  git ls-remote --tags "https://github.com/$TARGET.git" "$TAG"
}
rehearsal_push
```

The tag is pushed only after the rehearsal `main` reads back as `$SHA`. The final
`git ls-remote` must print `$SHA` for the tag.

Never push a rehearsal tag upstream. Re-pushing the same candidate is a no-op,
so no new run starts: use `gh run rerun <run-id> -R "$TARGET"` to retry an identical
rehearsal.

2. Watch the run and read every job's conclusion. `gh run watch` is expected to
   exit non-zero:

```bash
gh run list -R "$TARGET" --workflow=release.yml --limit 3
RUN="<run id>"
gh run watch "$RUN" -R "$TARGET" --exit-status
gh run view "$RUN" -R "$TARGET" --json jobs --jq '.jobs[] | "\(.conclusion)\t\(.name)"'
```

Expected: `validate-release-tag`, every `test` leg, `security-audit`, `build`, every
`build-wheels` leg, every `wheel-check` leg, and both `no-rust-install` legs succeed;
`publish` fails; `create-release` is skipped. The `publish` failure must be PyPI rejecting
the OIDC exchange because the rehearsal repository is not a trusted publisher. A network
error, an approval wait, or an action-resolution failure is a different defect to diagnose
and not a pass, and that rejection must not be remedied by configuring the rehearsal
repository.

The first command lists every job that did not succeed. Its output must be exactly
the two lines for `publish` (`failure`) and `create-release` (`skipped`), in either
order. If any other line appears, or one of the two is missing, the rehearsal did
not pass: do not tag. The second command shows the `publish` rejection:

```bash
gh run view "$RUN" -R "$TARGET" --json jobs \
  --jq '.jobs[] | select(.conclusion != "success") | "\(.conclusion)\t\(.name)"'
gh run view "$RUN" -R "$TARGET" --log-failed \
  | grep -i -B2 -A6 "server refused the request\|invalid-publisher"
```

3. Collect the artifacts, checksums, and timing. Each artifact is downloaded into a
   directory of its own (`dist` for the sdist and pure wheel, `dist-native-<target>` per
   binary wheel), so `gh run download` is called without `-n`. Each run attempt gets its own
   parent directory, so files from an earlier rehearsal or attempt cannot join the checksum list:

```bash
ATTEMPT="$(gh run view "$RUN" -R "$TARGET" --json attempt --jq .attempt)"
DIST="/tmp/rehearsal-dist-${RUN}-${ATTEMPT}"
gh run download "$RUN" -R "$TARGET" -D "$DIST"
ls -lR "$DIST" && shasum -a 256 "$DIST"/*/*
gh run view "$RUN" -R "$TARGET" --json createdAt,updatedAt,attempt
```

4. Confirm nothing was published: `git ls-remote` must print nothing,
   `gh release view` must report that the release is not found, and the PyPI
   check must print `False`:

```bash
git ls-remote --tags origin "$TAG"
gh release view "$TAG" -R monocongo/climate_indices
curl -s https://pypi.org/pypi/climate-indices/json \
  | python3 -c "import json,sys; print('${TAG#v}' in json.load(sys.stdin)['releases'])"
```

5. Record the evidence on the release ticket — candidate SHA, rehearsal
   repository, run URL, attempt number, the full job table from step 2, the verbatim PyPI
   rejection, artifact filenames with `sha256`, timing, and the not-published
   confirmation above — before the run logs expire. Reuse or delete the rehearsal
   repository afterwards; it holds no unique state.

### What a rehearsal does not prove

- `create-release`: it is skipped because `publish` fails first, so GitHub
  Release creation still executes for the first time on the real tag. If it
  fails after a successful publish, the release is complete and the GitHub
  Release can be created manually from the run's `dist` artifacts, within their
  retention window.
- PyPI trusted publishing and the upstream `release` environment: only the real
  repository can validate these. Confirm the trusted publisher (owner,
  repository `climate_indices`, workflow `release.yml`, environment `release`)
  and the environment's required reviewers before tagging.

## Tag creation

After the release PR is merged and `main` is green, create the annotated tag
from a clean maintainer worktree only after approval. First confirm that local and
remote `main` still equal the SHA that passed the rehearsal:

```bash
CANDIDATE="<full 40-character SHA recorded on the release ticket>"
CANDIDATE="$(printf %s "$CANDIDATE" | tr A-F a-f)"

tag_preflight() {
  git switch main || return 1
  git pull --ff-only origin main || return 1
  test -z "$(git status --porcelain)" || { echo "working tree is not clean"; return 1; }
  test "$(git rev-parse HEAD)" = "$CANDIDATE" || { echo "local candidate changed"; return 1; }
  test "$(git rev-parse origin/main)" = "$CANDIDATE" || { echo "remote candidate changed"; return 1; }
  local url re='^(git@github\.com:|(ssh://git@|https://)github\.com/)monocongo/climate_indices(\.git)?$'
  url="$(git remote get-url --push --all origin)" || return 1
  [[ $url =~ $re ]] || { echo "unexpected push URL: $url"; return 1; }
  echo "pre-tag checks passed"
}
tag_preflight
```

Continue only after `pre-tag checks passed`. It fails
unless the push URL is `monocongo/climate_indices`, so a rehearsal remote cannot pass.

Confirm `vX.Y.Z` does not already exist locally or upstream and `X.Y.Z` is not
already published on PyPI. The tag build checks the dated changelog entry against
the annotated tag's own tagger date, so tag on the recorded release day. Then
create and inspect the annotated tag. The last command must print `$CANDIDATE`:

```bash
git tag -a vX.Y.Z "$CANDIDATE" -m "Release vX.Y.Z"
git show --stat vX.Y.Z
git rev-parse 'vX.Y.Z^{commit}'
```

**Pushing the tag starts the publishing workflow.** Push only this tag after
maintainer approval; do not use `git push --tags`:

```bash
git push origin vX.Y.Z
```

Do not force-push, rewrite release history, delete remote tags, or reuse a
published version.

## GitHub Actions release workflow

The release workflow is `.github/workflows/release.yml`.

It runs on tags matching `v*.*.*` and also has a bash regex guard requiring the
exact format `vX.Y.Z`. The workflow:

1. Checks out the tagged commit with full history.
2. Validates the release tag format and verifies that its commit is reachable
   from `origin/main`.
3. Runs linting, formatting checks, type checking, tests, and release integrity
   tests against the checked lockfile.
4. Runs the runtime-only security audit against the checked lockfile.
5. Verifies the tag version equals `pyproject.toml` version.
6. Builds the sdist and the `py3-none-any` wheel with `python -m build`, and the five
   abi3 binary wheels that carry `climate_indices._native` with maturin, in unprivileged
   jobs.
7. Runs `twine check`, installs each platform wheel outside the source checkout on the
   platform it was built for, checks that pip prefers it over the pure wheel, imports the
   public API, and asserts that SPI reaches its Rust kernels.
8. Installs the pure wheel and rebuilds the sdist with `cargo` and `rustc` removed from
   `PATH`, and runs the core suite against the installed package on the oldest and newest
   supported Pythons.
9. Uploads the tested build artifacts to the workflow run.
10. After environment approval, downloads and publishes those artifacts to PyPI through
    Trusted Publishing/OIDC from a publish-only job.
11. Creates a GitHub Release for the tag with generated release notes and attached
    artifacts.

Only the publish job uses the `release` environment and receives
`id-token: write`, so GitHub environment approval is required before PyPI
publication.

## PyPI Trusted Publishing

Publishing uses PyPI Trusted Publishing/OIDC. Maintainers should not add PyPI
API tokens to this repository or to the release workflow.

Expected PyPI project configuration:

- Project name: `climate-indices`
- Owner: `monocongo`
- Repository: `climate_indices`
- Workflow: `release.yml`
- Environment: `release`

This follows the [PyPA publishing guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/):
separate build and publish jobs, short-lived OIDC credentials, and explicit
production-environment approval. TestPyPI can be useful for future workflow
changes, but it is not configured here and is not a substitute for this
repository's frozen-candidate rehearsal. The current exact-tag guard rejects
`v3.0.0rc1`; do not try an RC tag as a production dry run. The crate has its own
pre-release lane in *Rust crate release* below, and it does not touch PyPI.

If publishing fails at the OIDC step, verify the PyPI trusted publisher settings
and the GitHub environment name before changing workflow credentials.

## Post-release checks

After the workflow completes:

1. Confirm the GitHub Release exists as `vX.Y.Z`.
2. Confirm PyPI has `climate-indices` version `X.Y.Z`.
3. On the live PyPI release page, confirm `Requires-Python` matches the constraint
   in `pyproject.toml` and every supported Python minor appears in the classifiers.
4. Confirm the Python support badge renders the same minimum and maximum versions
   listed in the release's classifiers:
   `https://img.shields.io/badge/Python-3.11--3.15-blue?logo=python`.
5. Install from PyPI in a fresh environment outside the checkout:
   ```bash
   CHECK_DIR="$(mktemp -d)"
   uv venv "$CHECK_DIR/venv"
   uv pip install --python "$CHECK_DIR/venv/bin/python" climate-indices==X.Y.Z
   (cd "$CHECK_DIR" && venv/bin/python -c "import climate_indices; print(climate_indices.__version__)")
   ```
   On a supported native-wheel platform, also confirm `climate_indices._native`
   imports; other platforms should retain the documented pure-Python path.
6. The workflow generates GitHub Release notes from merged PRs, not from
   `docs/release-notes-X.Y.Z.md`. The maintainer should add the curated highlights,
   migration warnings, and a permalink to the tagged release-notes document;
   convert relative documentation links to absolute URLs when copying text.
7. Confirm each documented install command works against the published release, in
   particular any optional extra whose requirement changed. A documented command
   that resolves to an older version than the release implies must be corrected
   before the next release.
8. Open a follow-up PR for any next-cycle changelog preparation if needed.
9. Confirm Zenodo made a record for `vX.Y.Z` and that the concept DOI in
   `CITATION.cff` and `README.md` resolves to it. That DOI covers every archived
   release, so the files that cite it need no edit. Zenodo reads one licence from
   `CITATION.cff`, so add the others and the description text to the new record by
   hand, from
   [Licences of the software record](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/reproducibility.md#licences-of-the-software-record).
   That list and its description text are for v3.4.1. First check both against the
   third-party files in the release. Where they differ, write new ones for the
   release, and keep those for v3.4.1 as they are. Do not list several licences in
   `CITATION.cff`: Zenodo's importer takes a single value, and the Citation File
   Format reads a list as a choice between them.
10. The maintainer closes the release's milestone once its open issues have moved.
    GitHub reads the number in this path, and a title such as `3.4.0` closes a
    different milestone, so list them and require `open=0` first:

    ```bash
    gh api "repos/monocongo/climate_indices/milestones?state=open" --jq '.[] | "\(.number) \(.title) open=\(.open_issues)"'
    ```

    Then run `gh api -X PATCH repos/monocongo/climate_indices/milestones/N -f state=closed`.
11. Open an issue in each downstream repository that pins `climate-indices`, asking
    it to read *Numerical changes* before it moves the pin.

## If publication fails

A failed workflow is not proof that nothing reached PyPI: an upload can partially
succeed. Inspect the publish log and PyPI file list before retrying. If no artifacts
were published, repair external setup and retry the unchanged run. If a fix changes
the candidate, use a new version and tag after freezing and rehearsing it; never
retarget the failed tag. If any artifacts were published, never replace their
contents or retarget that tag; assess whether the
unchanged run can finish uploading missing artifacts, otherwise prepare a patch
version from `main`. If only GitHub Release creation failed, recover that step
using the already-published run's artifacts, not a rebuilt package.

## Hotfix flow

Use the normal trunk flow for hotfixes whenever possible:

1. Start from updated `main`.
2. Create `hotfix/<topic>`.
3. Make the smallest safe fix with a regression test.
4. Run validation.
5. The maintainer merges the PR into `main` after review and passing CI.
6. Prepare and tag a patch release from `main`.

For an older supported version, a maintainer may approve a maintenance branch.
Keep it narrow, document the target version, and merge forward to `main` when
applicable.

## Rust crate release

The crate `climate-indices` (`crates/climate-indices`) publishes to crates.io on
its own `0.x` track, independently of the Python release above. See
[ADR-0021](adr/0021-climate-indices-crate-identity.md) for the identity, the
version scheme, and the tag namespace. Publishing runs from
`.github/workflows/crate-release.yml` through crates.io Trusted Publishing/OIDC,
so this repository stores no crates.io API token.

Only the maintainer releases the crate. Agents never create a crate tag, push
one, or approve the `release` environment.

### Crate release invariants

- Crate tags are annotated tags named `climate-indices-vX.Y.Z` for a stable
  release and `climate-indices-vX.Y.Z-rc.N` for the rehearsal pre-release. The
  workflow accepts those two shapes and refuses any other suffix, so a mistyped
  tag cannot spend a version nobody intended to publish. The rehearsal lane
  exists because `crates/climate-py` admits a pre-release (see *Crate rehearsal*
  below).
- The tag version, the `version` in `crates/climate-indices/Cargo.toml`, and the
  crate changelog heading must all name the same version. The workflow checks all
  three before it publishes anything.
- The crate version and the crate changelog are the crate's own.
  `crates/climate-indices/CHANGELOG.md` holds the crate history, and it does not
  follow `pyproject.toml` or the root `CHANGELOG.md`.
- A published crates.io version cannot be replaced or edited. A version is used
  once, and the remedy for a bad release is `cargo yank`, not a new upload of the
  same version.
- `climate-py` stays `publish = false`. Only the crate is published.

### Crate one-time setup

Confirm all five items before the first crate release:

1. On crates.io, the `climate-indices` crate has a trusted publisher with owner
   `monocongo`, repository `climate_indices`, workflow `crate-release.yml`, and
   environment `release`. The crate exists on crates.io already (the `0.0.0`
   placeholder), so no bootstrap token is needed to register the publisher.
2. The crates.io owner list is the intended one. Only `monocongo` is an owner
   today. ADR-0021 decision 5 leaves the second owner to the maintainer, and
   adding one is a crates.io account action rather than a repository change.
3. The GitHub tag ruleset covers the new namespace. The *Protect release tags*
   ruleset must include `refs/tags/climate-indices-v*` as well as
   `refs/tags/v*.*.*`. The pattern matches the prefix, so it covers a pre-release
   tag as well as a stable one. Without it, a crate tag can be moved or deleted,
   and the "never move a pushed tag" invariant has no enforcement. The same
   ruleset also includes `refs/tags/prereg/*`, which protects the
   pre-registration tags (ADR-0029).
4. The GitHub `release` environment still requires a reviewer. The crate publish
   job uses that same environment, so a crate release needs the same approval as
   the PyPI release.
5. This repository has no `CARGO_REGISTRY_TOKEN` secret. The publish job exchanges
   the workflow's OIDC identity for a short-lived token, and
   `crates-io-auth-action` revokes that token when the job ends.

### Crate release steps

These steps publish one version, stable or pre-release. A stable release runs them
once for the rehearsal pre-release and once for the stable version, as *Crate
rehearsal* below describes.

1. Set `version` in `crates/climate-indices/Cargo.toml` to the version being
   published (`X.Y.Z`, or `X.Y.Z-rc.N` for the rehearsal); the crate paragraph in
   step 1 of *Pre-release checklist* gives the bump rule. Then refresh the member
   version recorded in `Cargo.lock`. Every crate gate runs with `--locked`, and a
   stale lock fails them:
   ```bash
   cargo update --workspace
   ```
2. Give `crates/climate-indices/CHANGELOG.md` a heading for the version being
   published, as `## X.Y.Z - YYYY-MM-DD` with the intended tag day, and keep the
   earlier entries. A rehearsal names its full pre-release version, such as
   `## X.Y.Z-rc.N - YYYY-MM-DD`, because the workflow compares the whole version.
   The changelog carries no `## Unreleased` heading: the crate
   guard in `tests/test_release_integrity.py` refuses one in the tree, and the
   workflow refuses to publish while one is present. Give the entry a
   `### Numerical changes` section that says which outputs moved and by how much,
   or that none did. Find them as step 7 of *Pre-release checklist* does, with
   `PREV` set to the last stable crate tag and the `git log` pathspec narrowed to
   `-- crates Cargo.lock`. Skip `-rc.N` tags: the stable entry covers every change
   since the previous stable release, as the `0.1.0` entry repeats `0.1.0-rc.1`.
   Over the same range, check licence and lineage as step 8 of *Pre-release checklist*
   does, with its `git log` pathspec narrowed to `-- Cargo.lock 'crates/*/Cargo.toml'`.
   `crate-deny` checks dependency licences, not where the crate's own code came from.
3. Open a PR into `main`, then let the maintainer merge it after review and
   passing CI.
4. Record the candidate on the release ticket. Run this:

   ```bash
   git fetch -q origin && git log -1 --format='**CANDIDATE_SHA**=`%H`%n%n%H %ci %s' origin/main
   ```

   Check that the last line names the commit you intend to release. Then post the whole
   output, unchanged, as a new comment on the release ticket, in the format shown in
   step 2 of *Freeze the candidate before tagging*. Wherever this page sets
   `CANDIDATE="..."`, paste only the 40 characters between the backticks, never a value
   from `origin/main` or `HEAD`.
5. From a clean maintainer worktree, confirm that the candidate has not moved and
   that the tag is free. The PyPI checks in *Tag creation* above do not apply to
   the crate: this project publishes no crate to PyPI, and no crate job reads a
   tagger date. The push URL must be `monocongo/climate_indices`, and
   `git tag -l` must print nothing. Continue only after `pre-tag checks passed`.
   ```bash
   CANDIDATE="<full 40-character SHA recorded on the release ticket>"
   CANDIDATE="$(printf %s "$CANDIDATE" | tr A-F a-f)"

   crate_tag_preflight() {
     git switch main || return 1
     git pull --ff-only origin main || return 1
     test -z "$(git status --porcelain)" || { echo "working tree is not clean"; return 1; }
     test "$(git rev-parse HEAD)" = "$CANDIDATE" || { echo "local candidate changed"; return 1; }
     test "$(git rev-parse origin/main)" = "$CANDIDATE" || { echo "remote candidate changed"; return 1; }
     local url re='^(git@github\.com:|(ssh://git@|https://)github\.com/)monocongo/climate_indices(\.git)?$'
     url="$(git remote get-url --push --all origin)" || return 1
     [[ $url =~ $re ]] || { echo "unexpected push URL: $url"; return 1; }
     local tags
     tags="$(git tag -l climate-indices-vX.Y.Z)" || return 1
     [[ -z $tags ]] || { echo "crate tag already exists: $tags"; return 1; }
     echo "pre-tag checks passed"
   }
   crate_tag_preflight
   ```
6. Create and inspect the annotated tag. The last command must print
   `$CANDIDATE`:
   ```bash
   git tag -a climate-indices-vX.Y.Z "$CANDIDATE" -m "Release climate-indices vX.Y.Z"
   git show --stat climate-indices-vX.Y.Z
   git rev-parse 'climate-indices-vX.Y.Z^{commit}'
   ```
7. Confirm the version is absent from crates.io, then push only that tag. The
   crates.io API refuses a request without a `User-Agent`, so the read needs one:
   ```bash
   curl -s -H 'User-Agent: climate-indices-release (https://github.com/monocongo/climate_indices)' \
     https://crates.io/api/v1/crates/climate-indices/versions \
     | python3 -c "import json,sys; print([v['num'] for v in json.load(sys.stdin)['versions']])"
   git push origin climate-indices-vX.Y.Z
   ```
8. Approve the `release` environment when the run waits at `publish-crate`.
9. Read every job's conclusion and run the crate post-release checks below.

### The crate release workflow

`.github/workflows/crate-release.yml` runs on crate tags only, and it:

1. validates the tag format, the reachability of the tagged commit from
   `origin/main`, the tag version against the crate manifest, and the dated crate
   changelog heading;
2. runs the four crate quality gates on the tagged commit: `crate-gate`,
   `crate-msrv`, `crate-semver`, and `crate-deny`;
3. after environment approval, exchanges the OIDC identity for a short-lived
   crates.io token in the publish-only job and runs
   `cargo publish -p climate-indices --locked`.

It creates no GitHub Release and it does not touch PyPI. Only the publish job
receives `id-token: write`, and every job checks out the immutable event SHA, so
a tag moved during a run cannot publish unvalidated commits.

### Crate rehearsal

A release is rehearsed by publishing a pre-release version from a crate tag in
this repository, one tag before the stable one. The rehearsal is a real
publication: it spends the pre-release version, docs.rs builds it, and every stage
of the path runs, including the OIDC token exchange and crates.io accepting the
archive. No stable version is spent, and Cargo ignores a pre-release unless a user
names it.

The PyPI rehearsal in *Release rehearsal* above keeps its rehearsal repository and
its exact-tag guard; this lane is the crate's own, and the two cannot start each
other (ADR-0021 decision 5).

The lane needs `crates/climate-py` to admit the pre-release. Its requirement is
`climate-indices = ">=0.1.0, <1.0.0"`, a range that admits every stable `0.x`
release, so decision 3 of ADR-0021 holds for a stable release. Cargo matches a
pre-release only against a requirement that names that same version, so a rehearsal
moves the range's floor to its pre-release version, such as
`">=X.Y.Z-rc.N, <1.0.0"`. A caret requirement such as `"0"` matches no pre-release
at all, and `cargo package` would then fail to resolve the workspace:

```text
error: failed to select a version for the requirement `climate-indices = "^0"`
candidate versions found which didn't match: X.Y.Z-rc.N
```

Rehearse the packaging and verification steps locally first, at the candidate SHA
rather than at whatever the current worktree holds:

```bash
CANDIDATE="<full 40-character SHA recorded on the release ticket>"
CANDIDATE="$(printf %s "$CANDIDATE" | tr A-F a-f)"

crate_rehearsal() {
  git fetch -q origin || { echo "cannot fetch origin"; return 1; }
  git checkout --detach "$CANDIDATE" || return 1
  test "$(git rev-parse HEAD)" = "$CANDIDATE" || { echo "not at the candidate SHA: $(git rev-parse HEAD)"; return 1; }
  cargo publish --dry-run --locked -p climate-indices
}
crate_rehearsal
```

Then rehearse the tagged path:

1. Prepare a candidate whose version is the pre-release, such as `X.Y.Z-rc.N`: the
   same version in `crates/climate-indices/Cargo.toml` and in the crate changelog
   heading, and the bindings range in `crates/climate-py/Cargo.toml` set to
   `">=X.Y.Z-rc.N, <1.0.0"`. Every rehearsal sets this floor, because the stable
   range `">=0.1.0, <1.0.0"` admits no pre-release. Run *Crate release steps*
   above for it, so the PR merges into `main` and the tag reads
   `climate-indices-vX.Y.Z-rc.N`.
2. Read every job's conclusion. `validate-crate-tag`, `crate-gate`, `crate-msrv`,
   `crate-semver`, `crate-deny`, and `publish-crate` must all succeed, because the
   rehearsal is a real publication. A network error or an action-resolution
   failure is a defect to fix, not the expected outcome.
3. Run the crate post-release checks below against the pre-release, and record the
   run URL and each check on the release ticket.
4. Promote to the stable release: set the manifest to `X.Y.Z`, restore the
   bindings range to `">=0.1.0, <1.0.0"`, give the crate changelog a
   `## X.Y.Z - YYYY-MM-DD` heading while the pre-release entry stays below it, and
   run *Crate release steps* above again for the stable tag.

A pre-release does not prove that `cargo add climate-indices` resolves without a
version, and it does not make the crate's latest version anything other than the
newest stable release. crates.io lists the pre-release permanently, and the remedy
for a bad one is `cargo yank`.

### If a crate publication fails

- **crates.io rejects the OIDC exchange.** The trusted publisher on crates.io does
  not match this repository, the workflow file name, or the environment name.
  Correct the crates.io configuration. Do not add an API token to the repository.
- **`cargo publish` reports that the version is already uploaded.** A crates.io
  version cannot be replaced. Do not retag: prepare the next version from `main`.
- **The tag shape is refused.** `validate-crate-tag` fails before any gate runs, so
  nothing is published and no version is spent. Push a correctly named tag on the
  same candidate instead of moving the refused one.
- **A gate job fails.** Fix `main`, then tag a new version. Never move a pushed
  tag.
- **The publish state is unknown.** `cargo publish` creates a version or fails; it
  does not leave a partial upload. Check crates.io with the version-list command
  in *Crate release steps* above. If the version is listed, the publish succeeded
  and the post-release checks apply. If it is not listed, fix the cause and tag a
  new version.
- **A published version must be withdrawn.** Yank it. The command needs a
  crates.io API token, which Trusted Publishing does not supply, so the maintainer
  runs it from their own machine and not from this workflow:
   ```bash
   cargo yank --version X.Y.Z climate-indices
   ```
   A yank is the only available remedy for a single version. Deleting the crate
  itself is possible only under narrow crates.io policy conditions, and it would
  also remove the `0.0.0` name reservation.
- **The run waits at `publish-crate`.** The `release` environment requires a
  reviewer, so a maintainer must approve the deployment.

### Crate post-release checks

1. Confirm that crates.io lists the version and that the crate page shows the
   README and the license.
2. Confirm that docs.rs built the version without warnings. The build starts a few
   minutes after the publish, and a warning there is a defect to fix in the next
   version.
3. For a stable release, run the [published-crate consumer smoke test](#published-crate-consumer-smoke-test) below.
   For a pre-release, name the version explicitly: Cargo skips a pre-release it was not asked for.
   ```bash
   cargo new /tmp/crate-check
   cd /tmp/crate-check
   cargo add climate-indices@X.Y.Z
   cargo build
   ```
4. Confirm that the crate changelog heading carries the release day. Do not add a
   `## Unreleased` heading for the next cycle: the crate guard in
   `tests/test_release_integrity.py` refuses one, and the next version's dated
   heading is added when that release is prepared.
5. Add the crates.io link to the next release notes or the README when the
   maintainer asks for it.
6. After a stable release, the maintainer closes the crate's milestone (such as
   `crate-X.Y.Z`) once its open issues have moved, with the lookup and command in
   step 10 of *Post-release checks*.

### Published-crate consumer smoke test

Run this test after each stable crate release and monthly between releases.
It checks the published crate, not the workspace source or the Python extension.
The block starts with `EXPECTED_VERSION=0.1.0` for [#1315](https://github.com/monocongo/climate_indices/issues/1315).
Before running the test, set `EXPECTED_VERSION` to the stable release under test.
Do not add a version to `cargo add climate-indices`: that would bypass the default-selection check.

Use Bash on macOS or Linux with Rust and Cargo 1.85 or newer and access to crates.io.
The block creates a temporary project outside the checkout and uses fresh Cargo cache and build directories.
It does not publish anything or change the repository.
It keeps the temporary directory for evidence and prints its path before it starts.

```bash
(
    set -euo pipefail
    EXPECTED_VERSION=0.1.0
    scratch=$(mktemp -d "${TMPDIR:-/tmp}/climate-indices-smoke.XXXXXX")
    printf 'Evidence directory: %s\n' "$scratch"
    export CARGO_HOME="$scratch/cargo-home"
    export CARGO_TARGET_DIR="$scratch/target"
    cd "$scratch"
    date -u '+%Y-%m-%dT%H:%M:%SZ'
    rustc --version
    cargo --version
    cargo new --bin --vcs none --edition 2024 consumer
    cd consumer
    cargo add climate-indices
    cargo add ndarray@0.17
    cargo tree --locked -i climate-indices --depth 0 \
        | grep -Fx "climate-indices v$EXPECTED_VERSION"

    cat > src/main.rs <<'RS'
use climate_indices::{ClimateError, pnp::pnp_percentages};
use ndarray::{Array2, array};

fn main() -> Result<(), ClimateError> {
    let precipitation_mm = array![[50.0], [100.0], [150.0]];
    let monthly_normals_mm = Array2::from_elem((12, 1), 100.0);
    let pnp = pnp_percentages(precipitation_mm.view(), monthly_normals_mm.view())?;
    assert_eq!(pnp, array![[0.5], [1.0], [1.5]]);
    println!("PNP ratios: {:?}", pnp.column(0).to_vec());
    Ok(())
}
RS

    cargo run --locked
    RUSTDOCFLAGS="-D warnings" cargo doc --locked -p climate-indices --no-deps
    test -s "$CARGO_TARGET_DIR/doc/climate_indices/index.html"
    printf 'Local documentation: %s\n' "$CARGO_TARGET_DIR/doc/climate_indices/index.html"
)
```

The calculation uses synthetic monthly precipitation for one cell at Timescale 1.
The supplied monthly normals are 100 mm; the test does not estimate them from a Calibration Period.
PNP means Percentage of Normal Precipitation and returns a dimensionless ratio, not a value multiplied by 100.
The assertions require the ratios `[0.5, 1.0, 1.5]`.
This checks installation and a public kernel call, not scientific accuracy or all kernels.

A successful run must show `climate-indices v$EXPECTED_VERSION` with the configured version, the expected PNP ratios, and a documentation path.
Open the printed `index.html` in a browser and confirm that the crate page and its `pnp` module render correctly.
The shell checks that the page exists; it does not check browser rendering.

Record the UTC date, OS, Rust/Cargo versions, selected crate version, calculation output, and documentation result on the release ticket.
Keep the console output, `consumer/Cargo.toml`, and `consumer/Cargo.lock` with that record.
For #1315, record whether the browser check passed as well as the command results.
Only the maintainer closes the release ticket after checking its other requirements.

If the version check fails, inspect the selected version before continuing.
If Cargo selects an older release immediately after publication, wait for the registry index to include the expected version.
Then rerun the whole block; its fresh Cargo cache forces a new index request.
A later stable release can legitimately change the default selection.
Do not pin the dependency to make this check pass.
Local documentation success does not replace the separate docs.rs post-release check.
