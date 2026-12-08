"""Where the validation scripts find what they compare the model with: the mock catalogues, the measurements in the
simulation boxes and the records of the earlier tests. All of it lies in the folder ``analysis/`` of the halobias
repository (the repository that also holds the haloemu package); these data are not public.

The folder is taken from the environment variable ``HALOBIAS_ANALYSIS`` or, without it, from the place haloemu is
installed from: an editable install of halobias has ``analysis/`` beside ``haloemu/``.
"""
import importlib.util
import os
from pathlib import Path


def analysis():
    """The folder ``analysis/`` of halobias; a clear error when it cannot be found."""
    given = os.environ.get("HALOBIAS_ANALYSIS")
    if given:
        path = Path(given)
    else:
        spec = importlib.util.find_spec("haloemu")
        path = Path(spec.origin).resolve().parents[1] / "analysis" if spec is not None and spec.origin else None
    if path is None or not path.is_dir():
        raise FileNotFoundError("the validation scripts read catalogues and measurements kept in the folder analysis/ of the halobias "
                                "repository (not public): set HALOBIAS_ANALYSIS to that folder")
    return path
