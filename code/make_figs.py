"""
Figures for the current simulation, drawn from ``data/results.json``.

    Figure 1  Detection latency under gradual drift, across the three datasets
    Figure 2  IEEE-CIS detector trajectories across the three drift regimes
              (a) detection latency (b) false-alarm rate (c) post-drift recovery
    Figure 3  Operational cost on IEEE-CIS across detectors and regimes

Written to ``figures/``. Run ``python code/simulate.py`` first.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from driftstudy import config as C
from driftstudy import export, figures


def main() -> int:
    C.ensure_utf8_console()
    payload = export.load_results()
    summary = payload["summary"]

    paths = figures.build_all(summary)
    for key in sorted(paths):
        from PIL import Image
        with Image.open(paths[key]) as image:
            print(f"{paths[key].relative_to(C.ROOT)}  {image.size[0]}x{image.size[1]} px")

    return 0


if __name__ == "__main__":
    sys.exit(main())
