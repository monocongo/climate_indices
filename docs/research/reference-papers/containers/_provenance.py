"""Record what produced a Palmer study run (REFIMPL-31): the protocol's C6 fields.

Each recipe, and ``study.py library``, writes ``<outdir>/provenance.json`` as its last step, so
the file also marks the run as complete.

usage: _provenance.py <repo> <outdir> [key=value ...]
"""

import hashlib
import json
import platform
import subprocess  # nosec B404 # runs only git, with literal arguments and no shell
import sys
from importlib import metadata
from pathlib import Path


def _git(repo: Path, *arguments: str) -> str:
    result = subprocess.run(  # nosec B603 B607 # git from PATH, literal subcommands, no shell
        ["git", *arguments], cwd=repo, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def environment(repo: Path) -> dict[str, object]:
    return {
        "git_commit": _git(repo, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(repo, "status", "--porcelain")),
        "platform": platform.platform(),
        "python": platform.python_version(),
        **{name: metadata.version(name) for name in ("numpy", "scipy", "pandas")},
        "uv_lock_sha256": hashlib.sha256((repo / "uv.lock").read_bytes()).hexdigest(),
    }


def write(repo: Path, out: Path, **extra: object) -> None:
    (out / "provenance.json").write_text(json.dumps({**environment(repo), **extra}, indent=2) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I adds neither the script dir nor cwd
    from _safe_path import path_arg as _path  # type: ignore[import-not-found]

    write(_path(sys.argv[1]), _path(sys.argv[2]), **dict(item.split("=", 1) for item in sys.argv[3:]))
