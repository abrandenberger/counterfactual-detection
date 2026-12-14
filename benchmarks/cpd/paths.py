"""Locate project data regardless of where this package sits on disk.

The package lives in its own directory (`new/cpd`) while the datasets it reads
stay in the original repo (`us-counties.csv`, `covid_analysis_v2/`,
`superspreaders_v2/`). Resolving paths relative to `__file__` would break the
moment the package is moved, so instead walk upward until a marker is found.
"""

from __future__ import annotations

import os

__all__ = ["find_data_file", "find_data_dir", "new_root", "project_root"]

# any one of these identifies the original repo root
_MARKERS = ("us-counties.csv", "covid_analysis_v2", "superspreaders_v2",
            "data_generation_files")

_HERE = os.path.dirname(os.path.abspath(__file__))


def project_root(start: str | None = None, *, max_up: int = 6) -> str:
    """Nearest ancestor directory containing one of the repo markers.

    Falls back to the package's grandparent if nothing matches.
    """
    cur = os.path.abspath(start or _HERE)
    for _ in range(max_up):
        if any(os.path.exists(os.path.join(cur, m)) for m in _MARKERS):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.dirname(os.path.dirname(os.path.abspath(_HERE)))


def find_data_file(*relatives: str) -> str:
    """First existing path among `relatives`, searched from the project root.

    Raises FileNotFoundError listing everything tried.
    """
    root = project_root()
    tried = []
    for rel in relatives:
        cand = rel if os.path.isabs(rel) else os.path.join(root, rel)
        tried.append(cand)
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(
        f"none of these exist (project root {root!r}):\n  " + "\n  ".join(tried)
    )


def find_data_dir(name: str) -> str | None:
    """Absolute path to a directory in the project root, or None."""
    path = os.path.join(project_root(), name)
    return path if os.path.isdir(path) else None


def new_root() -> str:
    """Directory directly containing this package (`new/`, once moved there).

    Output directories (`results/`, `figures_regen/`) should live here rather
    than under `project_root()`, and should be resolved through this function
    rather than left as bare relative strings -- those resolve against the
    caller's cwd, which silently breaks the moment a script is invoked from
    somewhere other than this package's own directory.
    """
    return os.path.dirname(_HERE)
