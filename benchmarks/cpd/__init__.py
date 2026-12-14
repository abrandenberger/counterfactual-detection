"""Change-point detection for the PNAS Nexus revision.

Consolidates the simulation, detection, and evaluation code that was previously
duplicated across data_generation_files/, superspreaders_v2/, and
covid_analysis_v2/ with mutually incompatible conventions.
"""

from cpd.detect import (
    binned_counts,
    derivative_from_times,
    derivative_legacy_loop,
    discrete_derivative,
    stencil_kernel,
)
from cpd.perturb import (
    bin_thin,
    day_of_week,
    observe,
    reporting_delay,
    under_report,
)

__all__ = [
    "bin_thin",
    "binned_counts",
    "day_of_week",
    "derivative_from_times",
    "derivative_legacy_loop",
    "discrete_derivative",
    "observe",
    "reporting_delay",
    "stencil_kernel",
    "under_report",
]
