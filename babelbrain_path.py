'''
Locate a local clone of BabelBrain and make it importable.

BabelBrain is not (yet) a pip-installable package, and its modules use two
import roots: the repository root (for ``BabelBrain.*``, ``TranscranialModeling``,
``ThermalModeling``) and the inner ``BabelBrain/`` folder (for ``Utils``,
``GPUFunctions``, etc.). Both need to be on ``sys.path``.

The clone is searched for in this order:
  1. The ``BABELBRAIN_DIR`` environment variable.
  2. A ``BabelBrain`` folder next to this project (i.e. both repositories
     cloned side by side in the same parent directory).

Usage (before any BabelBrain import):

    import babelbrain_path
    babelbrain_path.setup()
'''
import os
import sys
from pathlib import Path

ENV_VAR = 'BABELBRAIN_DIR'


def _is_babelbrain_clone(path: Path) -> bool:
    return (path / 'BabelBrain' / 'CalculateMaskProcess.py').is_file() and \
           (path / 'TranscranialModeling').is_dir()


def find_babelbrain() -> Path:
    candidates = []
    if os.environ.get(ENV_VAR):
        candidates.append(Path(os.environ[ENV_VAR]).expanduser())
    candidates.append(Path(__file__).resolve().parent.parent / 'BabelBrain')

    for c in candidates:
        if _is_babelbrain_clone(c):
            return c.resolve()

    raise ImportError(
        'Could not find a BabelBrain clone. Looked in:\n  ' +
        '\n  '.join(str(c) for c in candidates) +
        f'\nEither clone BabelBrain next to this project, or set the {ENV_VAR} '
        'environment variable to the path of your BabelBrain clone.')


def setup() -> Path:
    '''Add the BabelBrain clone to sys.path (idempotent) and return its root.'''
    root = find_babelbrain()
    for p in (root / 'BabelBrain', root):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    return root
