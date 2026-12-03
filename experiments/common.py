"""Small helpers shared by the experiment scripts: result tables as CSV + Markdown."""
import csv
import os
from typing import Dict, List, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figs")


def write_table(name: str, rows: List[Dict], columns: Sequence[str], title: str = "",
                note: str = "") -> str:
    """Write ``results/<name>.csv`` and ``results/<name>.md``; return the Markdown."""
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    lines = []
    if title:
        lines += ["### " + title, ""]
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "|".join("---" for _ in columns) + "|")
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |")
    if note:
        lines += ["", note]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(RESULTS, name + ".md"), "w") as f:
        f.write(md)
    print(md)
    return md


def fmt(v) -> str:
    if isinstance(v, float):
        if v != v:
            return "n/a"
        if v == float("inf"):
            return "inf"
        return "%.2f" % v
    return str(v)


def pct(x: float) -> str:
    return "%.0f%%" % (100.0 * x)
