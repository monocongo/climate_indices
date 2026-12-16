"""Record what produced a Palmer study run (REFIMPL-31): the protocol's C6 fields.

Each recipe, and ``study.py library``, writes ``<outdir>/provenance.json`` as its last step, so
the file also marks the run as complete. The caller takes a snapshot of the checkout before the
run reads its inputs: a HEAD that has moved since then stops the write, and a tree that was
modified at either point is recorded as dirty.

usage: _provenance.py <repo>                                     print the snapshot
       _provenance.py <repo> <outdir> <snapshot-at-start> [key=value ...]
       _provenance.py --artifact <file-or-directory>    print its SHA-256 fingerprint
"""

import hashlib
import json
import os
import platform
import subprocess  # nosec B404 # runs only git, with literal arguments and no shell
import sys
from importlib import metadata
from pathlib import Path

FILENAME = "provenance.json"


def _git(repo: Path, *arguments: str) -> str:
    # GIT_DIR, GIT_WORK_TREE and friends would point git at another repository
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    result = subprocess.run(  # nosec B603 B607 # git from PATH, literal subcommands, no shell
        ["git", *arguments], cwd=repo, check=True, capture_output=True, text=True, env=env
    )
    return result.stdout.strip()


def preregistration(repo: Path, tag: str | None) -> dict[str, str] | None:
    """The annotated tag among HEAD's ancestors and the commit behind it; None without a tag."""
    if tag is None:
        return None
    # git gets literal arguments only: the requested tag is looked up in its listing, never put in argv.
    # %(*objectname) is the commit behind an annotated tag. %(tag) is the name in the tag object: empty for a
    # lightweight tag, and another tag's name for a lightweight ref that points at that tag's object.
    listing = _git(
        repo,
        "for-each-ref",
        "--merged=HEAD",
        "--format=%(refname:strip=2) %(objectname) %(*objectname) %(tag)",
        "refs/tags/prereg",
    )
    objects = {name: rest for name, *rest in map(str.split, listing.splitlines())}
    if (found := objects.get(tag)) is None:
        raise SystemExit(f"{tag}: no such tag among the ancestors of HEAD")
    if found[-1] != tag:
        raise SystemExit(f"{tag} is a lightweight tag; the protocol requires an annotated tag")
    return {"tag": tag, "commit": found[1]}


def snapshot(repo: Path) -> str:
    """The checkout as one token: HEAD, with ``+dirty`` appended when the tree is modified."""
    dirty = "+dirty" if _git(repo, "status", "--porcelain") else ""
    return _git(repo, "rev-parse", "HEAD") + dirty


def environment(repo: Path) -> dict[str, object]:
    commit, _, dirty = snapshot(repo).partition("+")
    return {
        "git_commit": commit,
        "git_dirty": bool(dirty),
        "platform": platform.platform(),
        "python": platform.python_version(),
        **{name: metadata.version(name) for name in ("numpy", "scipy", "pandas")},
        "uv_lock_sha256": hashlib.sha256((repo / "uv.lock").read_bytes()).hexdigest(),
    }


def artifact_sha256(path: Path) -> str:
    """Hash a file or an installed package's relative filenames and file contents."""
    if path.is_file():
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    files = sorted(entry for entry in path.rglob("*") if entry.is_file())
    if not files:
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    for entry in files:
        digest.update(entry.relative_to(path).as_posix().encode() + b"\0")
        with entry.open("rb") as handle:
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


def write(repo: Path, out: Path, started_at: str, **extra: object) -> None:
    measured = environment(repo)
    commit, _, dirty_at_start = started_at.partition("+")
    if measured["git_commit"] != commit:
        raise SystemExit(f"HEAD moved during the run: {commit} to {measured['git_commit']}")
    measured["git_dirty"] = bool(dirty_at_start) or measured["git_dirty"]
    if replaced := sorted(measured.keys() & extra.keys()):
        raise SystemExit(f"measured provenance fields cannot be supplied: {replaced}")
    partial = out / "provenance.json.tmp"
    partial.write_text(json.dumps({**measured, **extra}, indent=2) + "\n")
    partial.replace(out / FILENAME)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I adds neither the script dir nor cwd
    from _safe_path import path_arg as _path  # type: ignore[import-not-found]

    if sys.argv[1:2] == ["--artifact"]:
        print(artifact_sha256(_path(sys.argv[2])))
    elif len(sys.argv) == 2:
        print(snapshot(_path(sys.argv[1])))
    else:
        extra = [item.split("=", 1) for item in sys.argv[4:]]
        write(_path(sys.argv[1]), _path(sys.argv[2]), sys.argv[3], **dict(extra))
