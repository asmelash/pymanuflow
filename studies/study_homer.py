#!/usr/bin/env python3
"""Study 1 -- HOMER Pro energy-system data (existing data, no simulation).

SELF-CONTAINED: this single file needs only numpy and matplotlib.
You can copy it anywhere and run it:

    python study_homer.py [--quick] [--force] [--outdir DIR]

Writes (default: ./output/ in the folder you run from):
    figures/*.pdf and *.png     named figures
    tables/*.csv                the numbers behind every figure (readable data)
    metrics/homer.json    validation checks + numbers quoted in the paper
    cache/homer.npz       raw data (re-used when the parameters are unchanged)
pymanuflow.py calls this file and turns its outputs into the paper.
Tested with Python 3.12 on numpy 1.26-2.5, matplotlib 3.8-3.11.
"""
import argparse, csv, hashlib, io, json, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # no display needed
import matplotlib.pyplot as plt

# =====================================================================
# helpers: style, validation check, cache, command line (same in every study file)
# =====================================================================
COL = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00",
           purple="#CC79A7", sky="#56B4E9", black="#000000", grey="#7f7f7f")   # Okabe-Ito


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 9,
        "axes.titlesize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.8, "lines.linewidth": 1.4, "lines.markersize": 4,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "axes.grid": True, "grid.linewidth": 0.4, "grid.linestyle": "--", "grid.alpha": 0.6,
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
    })


def tag(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


def check(key, label, value, fmt, op, limit):
    """A validation check: value <op> limit.  Becomes a LaTeX macro AND a row in the paper's table."""
    ok = value < limit if op == "<" else value > limit
    return dict(key=key, label=label, value=float(value), fmt=fmt, crit=f"${op}$ {limit:g}", ok=bool(ok))


def param_key(p):
    return hashlib.sha1(json.dumps(p, sort_keys=True, default=str).encode()).hexdigest()[:12]


def load_or_run(name, p, simulate, cache_dir, force, cacheable=True):
    """Return (data, source, seconds); source is 'cached', 'simulated' or 'data file'."""
    if not cacheable:
        t0 = time.time(); d = simulate(p)
        return d, "data file", time.time() - t0
    f, key = cache_dir / f"{name}.npz", param_key(p)
    if not force and f.exists():
        z = np.load(f)
        if str(z["_key"]) == key:
            return {k: z[k] for k in z.files if not k.startswith("_")}, "cached", float(z["_secs"])
        print(f"[{name}] parameters changed -> re-running")
    t0 = time.time(); d = simulate(p); secs = time.time() - t0
    np.savez_compressed(f, _key=key, _secs=secs, **d)
    return d, "simulated", secs


def run_study(name, title, params, simulate, analyze, figures, cacheable=True, tables=None):
    ap = argparse.ArgumentParser(description=f"{title}: standalone study (also called by pymanuflow.py)")
    ap.add_argument("--quick", action="store_true", help="coarse, fast settings")
    ap.add_argument("--force", action="store_true", help="ignore saved data and re-run the simulation")
    ap.add_argument("--outdir", default=None, help="output folder (default: ./output or ./output_quick in the folder you run from)")
    a = ap.parse_args()
    out = Path(a.outdir) if a.outdir else Path.cwd() / ("output_quick" if a.quick else "output")
    figdir, cache, metdir, tabdir = out / "figures", out / "cache", out / "metrics", out / "tables"
    for q in (figdir, cache, metdir, tabdir):
        q.mkdir(parents=True, exist_ok=True)
    set_style()
    p = params(a.quick)
    print(f"[{name}] {title}{'  (quick mode)' if a.quick else ''}", flush=True)
    d, source, secs = load_or_run(name, p, simulate, cache, a.force, cacheable)
    print(f"[{name}] data: {source} ({secs:.1f} s)")
    checks, facts = analyze(d, p)
    saved = []

    def save(fig, fname):
        fig.savefig(figdir / f"{fname}.pdf"); fig.savefig(figdir / f"{fname}.png", dpi=200)
        plt.close(fig); saved.append(fname)

    figures(d, p, save)
    tabs = []

    def save_table(fname, header, rows):
        """Write a human-readable CSV: the numbers behind a figure."""
        with open(tabdir / f"{fname}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n"); w.writerow(header)
            for row in rows:
                w.writerow([f"{v:.8g}" if isinstance(v, (float, np.floating)) else v for v in row])
        tabs.append(fname)

    if tables:
        tables(d, p, save_table)
    (metdir / f"{name}.json").write_text(encoding="utf-8", data=json.dumps(dict(
        name=name, title=title, source=source, seconds=round(secs, 2), params=p,
        checks=checks, facts=facts, figures=saved, tables=tabs), indent=2, default=str))
    for c in checks:
        print(f"[{name}] {'PASS' if c['ok'] else 'FAIL'}  {c['key']} = {format(c['value'], c['fmt'])}")
    print(f"[{name}] figures: " + ", ".join(f"{s}.pdf/.png" for s in saved) + f"  -> {figdir}")
    if tabs:
        print(f"[{name}] tables:  " + ", ".join(f"{s}.csv" for s in tabs) + f"  -> {tabdir}")

# =====================================================================
# the study: parameters, simulate, analyze, figures
# =====================================================================
NAME, TITLE = "homer", "HOMER Pro"


E_SERVED = 63_875.0                       # kWh/yr served load (same for all cases)
CASE_COL = [COL["red"], COL["grey"], COL["purple"], COL["green"], COL["black"]]

HOMER_CSV = """case,lcoe,npc_k,battery_kwh,re_fraction,co2_kg
Case 1,0.2361452,228.092,250,100.0,0
Case 2,0.1569821,152.3429,100,92.2,3882
Case 3,0.1652967,159.8467,100,100.0,0
Case 4,0.1359223,131.521,100,100.0,0
Case 5,0.1020025,98.77346,50,100.0,0
"""


def find_csv():
    """Use data/homer_cases.csv if it exists next to this file or in the folder you run from;
    otherwise fall back to the identical copy embedded above (so this file works on its own)."""
    here = Path(__file__).resolve().parent
    for c in (Path.cwd() / "data" / "homer_cases.csv", here / "data" / "homer_cases.csv", here.parent / "data" / "homer_cases.csv"):
        if c.exists():
            return c
    return None


def params(quick):
    return {"csv": "data/homer_cases.csv, else embedded copy"}

def simulate(p):                          # "simulate" = read the data file
    f = find_csv()
    print(f"[homer] reading {f if f else 'embedded copy of the HOMER Pro outputs'}")
    src = f.read_text(encoding="utf-8") if f else HOMER_CSV
    raw = np.genfromtxt(io.StringIO(src), delimiter=",", names=True, dtype=None, encoding="utf-8")
    return {k: np.asarray(raw[k]) for k in raw.dtype.names}


def analyze(d, p):
    crf = d["lcoe"] * E_SERVED / (d["npc_k"] * 1e3)       # implied capital recovery factor
    spread = 100 * (crf.max() - crf.min()) / crf.mean()
    best = int(np.argmin(d["lcoe"]))
    red = 100 * (1 - d["lcoe"].min() / d["lcoe"].max())
    checks = [check("homerCrfSpread", "HOMER data: spread of implied CRF (\\%)", spread, ".2f", "<", 1.0)]
    facts = dict(homerBest=str(d["case"][best]), homerLcoeBest=f"{d['lcoe'][best]:.3f}",
                 homerLcoeWorst=f"{d['lcoe'].max():.3f}", homerReduction=f"{red:.0f}",
                 homerCrf=f"{crf.mean():.4f}")
    return checks, facts

def figures(d, p, save):
    x, c = np.arange(len(d["case"])), CASE_COL

    def bars(ax, key, lab, f):
        b = ax.bar(x, d[key], color=c, edgecolor="k", linewidth=0.6, zorder=3)
        top = max(float(d[key].max()), 1e-9)
        for bi, v in zip(b, d[key]):
            ax.text(bi.get_x() + bi.get_width() / 2, v + 0.015 * top, f.format(v), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(d["case"]); ax.set_ylabel(lab)
        ax.set_ylim(0, top * 1.18); ax.grid(axis="x", visible=False)

    panels = [("lcoe", "homer_lcoe", "LCOE (\\$/kWh)", "{:.3f}"), ("npc_k", "homer_npc", "NPC (k\\$)", "{:.0f}"),
              ("battery_kwh", "homer_battery", "Battery bank (kWh)", "{:.0f}"),
              ("co2_kg", "homer_co2", "Direct CO$_2$ (kg/yr)", "{:.0f}")]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.4))            # figure used in the paper
    for ax, (key, _, lab, f), t in zip(axs, panels[:2], ("(a)", "(b)")):
        bars(ax, key, lab, f); tag(ax, t)
    fig.tight_layout(); save(fig, "homer")
    for key, name, lab, f in panels:                             # four single figures (talk slides)
        fig, ax = plt.subplots(figsize=(4.0, 2.2))
        bars(ax, key, lab, f)
        fig.tight_layout(); save(fig, name)


def tables(d, p, save_table):
    crf = d["lcoe"] * E_SERVED / (d["npc_k"] * 1e3)
    save_table("homer_summary", ["case", "lcoe_usd_per_kwh", "npc_kusd", "battery_kwh", "re_fraction_pct",
                                 "co2_kg_per_yr", "implied_crf"],
               zip(d["case"], d["lcoe"], d["npc_k"], d["battery_kwh"], d["re_fraction"], d["co2_kg"], crf))


if __name__ == "__main__":
    run_study(NAME, TITLE, params, simulate, analyze, figures, cacheable=False, tables=tables)
