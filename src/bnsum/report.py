"""Write results into the LaTeX manuscript without hand-copying numbers.

* :func:`write_macros` turns a flat dict into ``\\newcommand`` definitions
  (``paper/numbers_*.tex``). The manuscript only references macros, so every
  number in the paper is traceable to a JSON file produced by a notebook.
* :func:`latex_table` renders a DataFrame as a booktabs tabular body.
"""
from __future__ import annotations

import json
import re
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


def macro_name(key: str) -> str:
    """'bn.n_raw' -> 'BnNRaw' (letters only; digits spelled out)."""
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
              "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
    parts = re.split(r"[^A-Za-z0-9]+", key)
    out = ""
    for p in parts:
        if not p:
            continue
        p = "".join(digits.get(c, c) for c in p)
        out += p[0].upper() + p[1:]
    return out


def fmt_value(v, decimals: int = 2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}".replace(",", "{,}")
    if isinstance(v, (float, np.floating)):
        return f"{v:,.{decimals}f}".replace(",", "{,}")
    return str(v).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def flatten(d: Dict, prefix: str = "") -> Dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def write_macros(values: Dict, path: str, prefix: str = "", decimals: int = 2) -> List[str]:
    flat = flatten(values, prefix)
    lines = ["% AUTO-GENERATED -- do not edit by hand. Source: " + path.rsplit("/", 1)[-1]]
    names = []
    for k, v in sorted(flat.items()):
        if isinstance(v, (list, tuple)):
            continue
        n = macro_name(k)
        names.append(n)
        lines.append(f"\\renewcommand{{\\{n}}}{{{fmt_value(v, decimals)}}}  % {k}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return names


def declare_macros(names: Iterable[str], path: str) -> None:
    """Placeholder declarations (\\TBD) so the paper compiles before results exist."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("% Placeholder declarations; values are \\renewcommand'ed by numbers_*.tex\n")
        for n in sorted(set(names)):
            f.write(f"\\providecommand{{\\{n}}}{{\\TBD}}\n")


def latex_table(df: pd.DataFrame, path: str, decimals: int = 2, bold_max: Optional[Sequence[str]] = None,
                col_format: Optional[str] = None) -> str:
    """booktabs tabular (no float wrapper) written to ``path``."""
    d = df.copy()
    bold_idx = {}
    for c in bold_max or []:
        if c in d.columns and pd.api.types.is_numeric_dtype(d[c]):
            bold_idx[c] = d[c].idxmax()
    cols = list(d.columns)
    col_format = col_format or ("l" * 1 + "r" * (len(cols) - 1))
    lines = [f"\\begin{{tabular}}{{{col_format}}}", "\\toprule",
             " & ".join(fmt_value(str(c)) for c in cols) + r" \\", "\\midrule"]
    for i, row in d.iterrows():
        cells = []
        for c in cols:
            s = fmt_value(row[c], decimals)
            if bold_idx.get(c) == i:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        lines.append(" & ".join(cells) + r" \\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write("% AUTO-GENERATED\n" + tex)
    return tex


def fmt_ci(mean: float, lo: float, hi: float, decimals: int = 2) -> str:
    return f"{mean:.{decimals}f} \\scriptsize{{[{lo:.{decimals}f}, {hi:.{decimals}f}]}}"


def save_json(obj, path: str) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=default)
