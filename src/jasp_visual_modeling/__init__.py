"""NEO JASP Python NG Visual Modeling module (`jaspVisualModelingNeo`)."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import jasp

from .flexplot import FlexplotOptions, run_flexplot
from .glinmod import GlinmodOptions, run_glinmod
from .linmod import LinmodOptions, run_linmod
from .mixedmod import MixedmodOptions, run_mixedmod

_UI_DIR = Path(str(files("jasp_visual_modeling") / "jaspVisualModelingNeo"))

MODULE = jasp.JaspModule(
    name="jaspVisualModelingNeo",
    version="0.1.0",
    analyses={
        "flexplot": run_flexplot,
        "linmod": run_linmod,
        "mixedmod": run_mixedmod,
        "glinmod": run_glinmod,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "FlexplotOptions",
    "LinmodOptions",
    "MixedmodOptions",
    "GlinmodOptions",
    "run_flexplot",
    "run_linmod",
    "run_mixedmod",
    "run_glinmod",
]
