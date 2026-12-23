"""Shared helpers for the vertical packs: JSON-safe conversion, Markdown tables, report writing, standard disclaimers."""
import datetime
import json
import math
import os

import numpy as np

DISCLAIMER = ("These results come from a classical simulation of quantum algorithms and from published resource-estimation models. "
              "They are decision-support evidence for a pilot, not a certification, not investment/medical/legal advice and not a "
              "claim of quantum advantage on production data.")


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fmt(x, nd=4):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not math.isfinite(x):
            return "inf" if x > 0 else "n/a"
        if x != 0 and (abs(x) >= 1e7 or abs(x) < 1e-3):
            return f"{x:.3e}"
        return f"{x:.{nd}g}"
    return str(x)


def md_table(rows, cols, headers=None):
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(out)


def write_report(name, data, markdown, outdir="reports/verticals"):
    os.makedirs(outdir, exist_ok=True)
    jp, mp = os.path.join(outdir, f"{name}.json"), os.path.join(outdir, f"{name}.md")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(jsonable(data), f, indent=2)
    with open(mp, "w", encoding="utf-8") as f:
        f.write(markdown)
    return jp, mp
