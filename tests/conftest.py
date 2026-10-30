"""
Pytest configuration for the tetcut FEM verification suite.

tetcut is an installed package (``pip install -e .``), so nothing needs to be
added to ``sys.path`` for ``import tetcut`` to work -- unlike the pyGandalf fork
this suite came from, where the repo root had to be prepended. Only this
directory is added, so the test modules can ``import femkit``.

Importing ``tetcut`` initialises Taichi (see ``tetcut/__init__.py``), so this
file deliberately does NOT call ``ti.init``: re-initialising would drop every
allocated field.

    python -m pytest tests -v
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
