"""
Prepare simulated versions of manuscript Tables 2-5.

The simulated tables are generated from
``data/results.json``. This tool prints what they would contain, and with ``--apply`` it writes
those values into the document's table cells. Text in the body is not touched - the numbers
quoted in the prose are listed at the end so they can be updated by hand if they changed.

    python code/tools/paper_tables.py                     # print the tables
    python code/tools/paper_tables.py --apply             # write them into the manuscript
    python code/tools/paper_tables.py --apply --docx PATH
"""

from __future__ import annotations

import argparse
import re
import json
import sys
from pathlib import Path

import docx

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from driftstudy import config as C

DASH = "\u2014"


def load_summary() -> dict:
    payload = json.loads(C.RESULTS_JSON.read_text(encoding="utf-8"))
    return {(r["dataset"], r["regime"], r["detector"]): r for r in payload["summary"]}


def table_values(summary: dict) -> dict[str, list[list[str]]]:
    """The rows of Tables 2-5, as the strings the manuscript should carry."""
    latency = []
    for detector in C.DETECTOR_ORDER:
        row = [detector]
        for regime in C.REGIMES:
            value = summary[(C.PRIMARY_DATASET, regime, detector)]["latency_mean"]
            row.append(DASH if value is None else f"{int(round(float(value))):,}")
        latency.append(row)

    false_alarms = []
    for detector in C.DETECTOR_ORDER:
        row = [detector]
        for regime in C.REGIMES:
            value = summary[(C.PRIMARY_DATASET, regime, detector)]["false_alarm_rate_mean"]
            row.append(DASH if value is None else f"{float(value):.2f}")
        false_alarms.append(row)

    recovery = []
    for detector in C.DETECTOR_ORDER:
        row = [detector]
        for regime in C.REGIMES:
            value = summary[(C.PRIMARY_DATASET, regime, detector)]["recovery_auprc_mean"]
            row.append(DASH if value is None else f"{float(value):.2f}")
        recovery.append(row)

    cost = []
    for detector in C.DETECTOR_ORDER:
        row = [detector]
        for dataset in C.DATASET_ORDER:
            value = summary[(dataset, "abrupt", detector)]["cost_mean"]
            row.append(DASH if value is None else f"{float(value):.2f}")
        cost.append(row)

    return {"Table 2": latency, "Table 3": false_alarms,
            "Table 4": recovery, "Table 5": cost}


def find_manuscript(path: Path | None = None) -> Path:
    if path is not None:
        source = path.expanduser().resolve()
        if not source.is_file():
            raise ValueError(f"manuscript not found: {source}")
        return source

    def normalise(stem: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", stem.casefold())

    for directory in (C.ROOT, C.ROOT.parent):
        matches = [p for p in directory.glob("*.docx")
                   if not p.name.startswith("~") and normalise(p.stem) == normalise(C.PAPER_TITLE)]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(f"ambiguous manuscripts in {directory}; specify a Word file")
    raise ValueError("manuscript not found; specify a Word file")


def set_cell(cell, text: str) -> None:
    """Replace a cell's text while keeping the paragraph's formatting."""
    paragraph = cell.paragraphs[0]
    if paragraph.runs:
        paragraph.runs[0].text = text
        for run in paragraph.runs[1:]:
            run.text = ""
    else:
        paragraph.add_run(text)


def write_tables(document, values: dict[str, list[list[str]]]) -> int:
    """Apply the values to tables 2-5 of an open document; returns the number of cells written."""
    written = 0
    mapping = {"Table 2": 1, "Table 3": 2, "Table 4": 3, "Table 5": 4}
    for name, index in mapping.items():
        if index >= len(document.tables):
            raise ValueError(f"missing manuscript {name}")
        table = document.tables[index]
        rows = values[name]
        axes = C.DATASET_ORDER if name == "Table 5" else C.REGIMES
        header = [cell.text.strip().casefold() for cell in table.rows[0].cells]
        if header != ["detector", *(a.casefold() for a in axes)] or len(table.rows) != len(rows) + 1:
            raise ValueError(f"unexpected table layout in {name}")
        for r, row in enumerate(rows, start=1):
            if table.cell(r, 0).text.strip() != row[0] or len(table.rows[r].cells) != len(row):
                raise ValueError(f"unexpected detector or row width in {name} row {r}")
            for c, text in enumerate(row[1:], start=1):
                set_cell(table.cell(r, c), text)
                written += 1
    return written


def main(argv: list[str]) -> int:
    C.ensure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true",
                        help="write the simulated values into the manuscript's tables")
    parser.add_argument("--docx", type=Path, default=None, help="path to the manuscript")
    parser.add_argument("--out", type=Path, default=None,
                        help="where to save the updated document (default: alongside, *_tables.docx)")
    args = parser.parse_args(argv[1:])

    summary = load_summary()
    values = table_values(summary)

    for name, rows in values.items():
        print(f"\n{name}")
        header = ["Detector"] + (list(C.REGIMES) if name != "Table 5" else list(C.DATASET_ORDER))
        widths = [24] + [12] * (len(header) - 1)
        print("  " + "".join(h.capitalize().ljust(w) for h, w in zip(header, widths)))
        for row in rows:
            print("  " + "".join(text.ljust(w) for text, w in zip(row, widths)))

    if not args.apply:
        print("\ndry run: pass --apply to write these values into the manuscript's tables")
        return 0

    manuscript = find_manuscript(args.docx)
    document = docx.Document(str(manuscript))
    written = write_tables(document, values)
    target = args.out or manuscript.with_name(manuscript.stem + "_tables.docx")
    document.save(str(target))
    print(f"\nwrote {written} table cells to {target}")
    print("body text is unchanged; review the numbers quoted in the prose by hand")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
