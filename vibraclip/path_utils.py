"""
Helpers to resolve repo-relative paths from Hydra configs.
"""

import os

from hydra.utils import get_original_cwd


def resolve_root_dir(configured_root_dir: str) -> str:
    """Resolve root_dir relative to the original working directory."""
    original_cwd = get_original_cwd()
    if not configured_root_dir:
        return original_cwd

    expanded = os.path.expanduser(configured_root_dir)
    if "<<YOUR_PATH>>" in expanded:
        return original_cwd

    if not os.path.isabs(expanded):
        expanded = os.path.abspath(os.path.join(original_cwd, expanded))

    return expanded if os.path.isdir(expanded) else original_cwd


def resolve_project_path(root_dir: str, configured_path: str) -> str:
    """
    Resolve config paths that are intended to live under the project root.

    The repo configs use leading slashes for project-relative paths such as
    /data/... and /checkpoints/..., so we strip that prefix before joining.
    """
    if not configured_path:
        return root_dir

    expanded = os.path.expanduser(configured_path)
    if os.path.isabs(expanded):
        expanded = expanded.lstrip(os.sep)

    return os.path.abspath(os.path.join(root_dir, expanded))
