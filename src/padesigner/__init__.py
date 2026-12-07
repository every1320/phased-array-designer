"""padesigner: quick-design tool for planar phased-array antennas from frequency and element count."""

__version__ = "1.2.0"

from .analysis import run_design, scan_curve, sweep  # noqa: E402,F401
from .config import DesignInput, auto_spacing_mm, validate  # noqa: E402,F401
from .montecarlo import run_montecarlo  # noqa: E402,F401
from .patch import design_patch  # noqa: E402,F401
from .synth import synthesize  # noqa: E402,F401

__all__ = ["DesignInput", "auto_spacing_mm", "validate", "run_design", "scan_curve", "sweep",
           "run_montecarlo", "design_patch", "synthesize", "__version__"]
