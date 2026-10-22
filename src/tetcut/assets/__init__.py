"""Shaders and meshes shipped with tetcut.

Use `shaders_path()` and `models_path()` rather than pyGandalf's SHADERS_PATH /
MODELS_PATH constants, so the assets resolve inside this package wherever it
is installed.
"""

from pathlib import Path

_HERE = Path(__file__).parent


def shaders_path() -> Path:
    """Directory holding tetcut's GLSL shaders."""
    return _HERE / 'shaders'


def models_path() -> Path:
    """Directory holding tetcut's bundled meshes."""
    return _HERE / 'models'


__all__ = ['shaders_path', 'models_path']
