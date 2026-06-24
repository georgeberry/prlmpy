"""prlmpy — Pseudo-observation Regularized LM (exact Python port of R `prlm`)."""
from prlmpy.core import PrlmResults, prlm, prlm_fit

__all__ = ["prlm", "prlm_fit", "PrlmResults"]
__version__ = "1.0.4"  # tracks the R package version it ports
