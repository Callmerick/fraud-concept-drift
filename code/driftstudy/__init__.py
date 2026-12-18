"""Implementation package for the concept-drift simulation study.

Modules
-------
config    protocol constants, dataset/detector specifications, calibration, paths
streams   stream synthesis and the drift construction of Section 3.1
panel     the four-metric panel of Section 3.3, ten seeds per cell
export    JSON, workbook, CSV, environment record and integrity manifest
tables    console rendering of the manuscript's tables
figures   Figures 1-3
"""

from .config import VERSION

__all__ = ["VERSION"]
