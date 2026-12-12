#!/usr/bin/env python3
"""Firing-pattern figure for the supplement of the consolidated Chaos manuscript (paper123), 2026-12-12.

Runs scripts/plot_firing_patterns.py (paper 1, Fig. S2) unchanged except for two strings:
  - the label of the last row, "branch 3B (paper 1)" with K = -6.5, becomes "branch 3B" with eps K = -1.95
    (eps = 0.3, so eps K = 0.3 K exactly; the consolidated manuscript gives the coupling as eps K);
  - the output, analysis/firing_gaps/firing_patterns, becomes analysis/paper123_figs/firing_patterns.
The figure of paper 1 (manuscript/figures/firing_patterns.pdf) and analysis/firing_gaps/ are not written.

  python3 scripts/paper123_fig_firing_patterns.py  -> analysis/paper123_figs/firing_patterns.{pdf,png}
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "plot_firing_patterns.py").read_text()
SUBS = [
    ('"3 clusters: branch 3B (paper 1)\\n" + rf"$\\varepsilon$=0.3, $K$=$-$6.5, g$_{{\\min}}$={gb:.3f}"',
     '"3 clusters: branch 3B\\n" + rf"$\\varepsilon$=0.3, $\\varepsilon K$=$-$1.95, g$_{{\\min}}$={gb:.3f}"'),
    ('out = ROOT / "analysis/firing_gaps/firing_patterns"', 'out = ROOT / "analysis/paper123_figs/firing_patterns"'),
]
for a, b in SUBS:
    if src.count(a) != 1:
        raise SystemExit(f"anchor not found once: {a!r}")
    src = src.replace(a, b)
g = {"__name__": "__main__", "__file__": str(HERE / "plot_firing_patterns.py")}
exec(compile(src, str(HERE / "plot_firing_patterns.py"), "exec"), g)
