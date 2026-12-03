"""Causal estimation of collateral antibiotic resistance from ARMD health records."""

__version__ = "3.0.0"

try:
    import xgboost as _xgboost
except ImportError:
    _xgboost = None

from armd.config import Config, resolve_data_dir

__all__ = ["Config", "resolve_data_dir"]
