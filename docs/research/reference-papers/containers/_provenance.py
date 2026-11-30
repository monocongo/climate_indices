"""Record what produced a Palmer study run (REFIMPL-31): the protocol's C6 fields.

Each recipe, and ``study.py library``, writes ``<outdir>/provenance.json`` as its last step, so
the file also marks the run as complete. The caller reads HEAD before the run starts, and a
checkout that has moved since then stops the write.

usage: _provenance.py <repo> <outdir> <commit-at-start> [key=value ...]
"""

import hashlib
import json
import platform
import subprocess  # nosec B404 # runs only git, with literal arguments and no shell
import sys
from importlib import metadata
from pathlib import Path

FILENAME = "provenance.json"


def _git(repo: Path, *arguments: str) -> str:
    result = subprocess.run(  # nosec B603 B607 # git from PATH, literal subcommands, no shell
        ["git", *arguments], cwd=repo, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD")


def environment(repo: Path) -> dict[str, object]:
    return {
        "git_commit": head(repo),
        "git_dirty": bool(_git(repo, "status", "--porcelain")),
        "platform": platform.platform(),
        "python": platform.python_version(),
        **{name: metadata.version(name) for name in ("numpy", "scipy", "pandas")},
        "uv_lock_sha256": hashlib.sha256((repo / "uv.lock").read_bytes()).hexdigest(),
    }


def write(repo: Path, out: Path, started_at: str, **extra: object) -> None:
    measured = environment(repo)
    if measured["git_commit"] != started_at:
        raise SystemExit(f"HEAD moved during the run: {started_at} to {measured['git_commit']}")
    if replaced := sorted(measured.keys() & extra.keys()):
        raise SystemExit(f"measured provenance fields cannot be supplied: {replaced}")
    partial = out / "provenance.json.tmp"
    partial.write_text(json.dumps({**measured, **extra}, indent=2) + "\n")
    partial.replace(out / FILENAME)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I adds neither the script dir nor cwd
    from _safe_path import path_arg as _path  # type: ignore[import-not-found]

    extra = [item.split("=", 1) for item in sys.argv[4:]]
    write(_path(sys.argv[1]), _path(sys.argv[2]), sys.argv[3], **dict(extra))
