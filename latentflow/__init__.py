# `PYTORCH_ENABLE_MPS_FALLBACK` is read by torch at import time, so it is set before any
# submodule (and therefore any `import torch`) runs. See latentflow/utils/device.py.
from .utils.device import enable_mps_fallback as _enable_mps_fallback

_enable_mps_fallback()

__version__ = "0.1.0"
