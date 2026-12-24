# SPDX-License-Identifier: Apache-2.0
"""VoxGlue: Differentiable neural automatic mixing controller for vocal and accompaniment stems."""

from voxglue.config import VoxGlueConfig
from voxglue.dsp import DiffVoxConsole
from voxglue.features import VoxGlueFeatureExtractor
from voxglue.model import VoxGlueNet, decode_global_params

__all__ = [
    "DiffVoxConsole",
    "VoxGlueConfig",
    "VoxGlueFeatureExtractor",
    "VoxGlueNet",
    "decode_global_params",
]

__version__ = "0.1.0"
