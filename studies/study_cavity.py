#!/usr/bin/env python3
"""Study 2 -- lid-driven cavity (LBM, D2Q9-BGK) validated against Ghia et al. (1982), Re = 100.

SELF-CONTAINED: this single file needs only numpy and matplotlib.
You can copy it anywhere and run it:

    python study_cavity.py [--quick] [--force] [--outdir DIR]

Writes (default: ./output/ in the folder you run from):
    figures/*.pdf and *.png     named figures
    tables/*.csv                the numbers behind every figure (readable data)
    metrics/cavity.json    validation checks + numbers quoted in the paper
    cache/cavity.npz       raw data (re-used when the parameters are unchanged)
pymanuflow.py calls this file and turns its outputs into the paper.
Tested with Python 3.12 on numpy 1.26-2.5, matplotlib 3.8-3.11.
"""
import argparse, csv, hashlib, json, time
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
# numerical solver
# =====================================================================
# =====================================================================
# Lattice Boltzmann, D2Q9
# =====================================================================
C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6]
# wall name -> (axis, index of the wall-adjacent node line, outward normal)
_WALLS = {"left": (0, 0, -1), "right": (0, -1, +1), "bottom": (1, 0, -1), "top": (1, -1, +1)}


class LBM2D:
    """Walls are given as {name: (ux, uy)} wall velocity.  Missing sides are periodic.
    Arrays are indexed [x, y]; y points up; wall sits half-way between nodes."""

    def __init__(self, nx, ny, tau, walls, gx=0.0):
        self.nx, self.ny, self.tau, self.walls, self.gx = nx, ny, tau, walls, gx
        self.nu = (tau - 0.5) / 3.0
        self.f = self.equilibrium(np.ones((nx, ny)), np.zeros((nx, ny)), np.zeros((nx, ny)))

    @staticmethod
    def equilibrium(rho, ux, uy):
        cu = C[:, 0, None, None] * ux + C[:, 1, None, None] * uy
        return W[:, None, None] * rho * (1 + 3 * cu + 4.5 * cu ** 2 - 1.5 * (ux ** 2 + uy ** 2))

    def macroscopic(self):
        rho = self.f.sum(0)
        ux = ((C[:, 0, None, None] * self.f).sum(0) + 0.5 * self.gx) / rho   # half-force shift
        uy = (C[:, 1, None, None] * self.f).sum(0) / rho
        return rho, ux, uy

    def step(self):
        rho, ux, uy = self.macroscopic()
        feq = self.equilibrium(rho, ux, uy)
        fp = self.f - (self.f - feq) / self.tau                              # BGK collision
        if self.gx:                                                          # Guo forcing
            cu = C[:, 0, None, None] * ux + C[:, 1, None, None] * uy
            fp += (1 - 0.5 / self.tau) * W[:, None, None] * 3 * (
                (C[:, 0, None, None] - ux) + 3 * cu * C[:, 0, None, None]) * self.gx
        fs = np.empty_like(fp)                                               # streaming
        for i in range(9):
            fs[i] = np.roll(np.roll(fp[i], C[i, 0], 0), C[i, 1], 1)
        for name, uw in self.walls.items():                                  # (moving) bounce-back
            ax, idx, nrm = _WALLS[name]
            for i in range(9):
                if C[i, ax] * nrm > 0:                                       # i points INTO the wall
                    sl = (OPP[i], idx, slice(None)) if ax == 0 else (OPP[i], slice(None), idx)
                    src = (i, idx, slice(None)) if ax == 0 else (i, slice(None), idx)
                    r = rho[idx, :] if ax == 0 else rho[:, idx]
                    fs[sl] = fp[src] - 6 * W[i] * r * (C[i, 0] * uw[0] + C[i, 1] * uw[1])
        self.f = fs

# =====================================================================
# the study: parameters, simulate, analyze, figures
# =====================================================================
NAME, TITLE = "cavity", "LBM cavity"


# Reference: Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411, Re = 100, Tables I and II (17 points each).
# Values and grid coordinates were cross-checked against independent published transcriptions.
GHIA_Y = np.array([1.0000, .9766, .9688, .9609, .9531, .8516, .7344, .6172, .5000, .4531, .2813, .1719, .1016, .0703, .0625, .0547, 0.0])
GHIA_U = np.array([1.0000, .84123, .78871, .73722, .68717, .23151, .00332, -.13641, -.20581, -.21090, -.15662, -.10150, -.06434, -.04775, -.04192, -.03717, 0.0])
GHIA_X = np.array([1.0000, .9688, .9609, .9531, .9453, .9063, .8594, .8047, .5000, .2344, .2266, .1563, .0938, .0781, .0703, .0625, 0.0])
GHIA_V = np.array([0.0, -.05906, -.07391, -.08864, -.10313, -.16914, -.22445, -.24533, .05454, .17527, .17507, .16077, .12317, .10890, .10091, .09233, 0.0])



def params(quick):
    return dict(n=33 if quick else 65, Re=100.0, U=0.1, max_steps=8000 if quick else 30000, tol=1e-6)

def simulate(p):
    n, U = p["n"], p["U"]
    nu = U * n / p["Re"]; tau = 0.5 + 3 * nu
    s = LBM2D(n, n, tau, {"left": (0, 0), "right": (0, 0), "bottom": (0, 0), "top": (U, 0)})
    prev, hist, steps = None, [], 0
    for it in range(1, p["max_steps"] + 1):
        s.step(); steps = it
        if it % 500 == 0:
            _, ux, _ = s.macroscopic()
            if prev is not None:
                hist.append((it, np.abs(ux - prev).max() / U))
                print(f"      step {it:6d}  d(u)/U = {hist[-1][1]:.2e}", flush=True)
                if hist[-1][1] < p["tol"]:
                    break
            prev = ux.copy()
    rho, ux, uy = s.macroscopic()
    return dict(ux=ux, uy=uy, rho=rho, tau=tau, steps=steps, hist=np.array(hist))

def _profiles(d, p):
    n, U = p["n"], p["U"]
    c = (np.arange(n) + 0.5) / n                          # node centres, wall half-way
    yy = np.r_[0, c, 1]; xx = np.r_[0, c, 1]
    u = np.r_[0, d["ux"][n // 2, :] / U, 1.0]             # u(y) on the vertical centreline
    v = np.r_[0, d["uy"][:, n // 2] / U, 0.0]             # v(x) on the horizontal centreline
    return yy, u, xx, v

def analyze(d, p):
    yy, u, xx, v = _profiles(d, p)
    eu = np.abs(np.interp(GHIA_Y, yy, u) - GHIA_U).max()
    ev = np.abs(np.interp(GHIA_X, xx, v) - GHIA_V).max()
    mass = abs(d["rho"].mean() - 1.0)
    checks = [check("cavityErrU", r"Cavity: $\max|u-u_{\rm Ghia}|/U$", eu, ".4f", "<", 0.03),
              check("cavityErrV", r"Cavity: $\max|v-v_{\rm Ghia}|/U$", ev, ".4f", "<", 0.03),
              check("cavityMass", "Cavity: mean density drift", mass, ".1e", "<", 1e-8)]
    facts = dict(cavityN=str(p["n"]), cavityRe=f"{p['Re']:.0f}", cavityTau=f"{float(d['tau']):.3f}",
                 cavitySteps=str(int(d["steps"])), cavityU=f"{p['U']}")
    return checks, facts

def figures(d, p, save):
    n, U = p["n"], p["U"]
    x = (np.arange(n) + 0.5) / n
    yy, u, xx, v = _profiles(d, p)
    fig = plt.figure(figsize=(6.5, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1], wspace=0.55)
    ax = fig.add_subplot(gs[0])
    sp = np.hypot(d["ux"], d["uy"]) / U
    cf = ax.contourf(x, x, sp.T, levels=np.linspace(0, 1, 11), cmap="viridis")
    ax.streamplot(x, x, d["ux"].T, d["uy"].T, color="w", density=1.3, linewidth=0.5, arrowsize=0.5)
    ax.set_aspect("equal"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(False)
    ax.set_xlabel("$x/L$"); ax.set_ylabel("$y/L$")
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03); cb.ax.set_title("$|\\mathbf{u}|/U$", fontsize=7.5)
    cb.ax.tick_params(labelsize=7); tag(ax, "(a)")
    ax = fig.add_subplot(gs[1])
    ax.plot(u, yy, color=COL["blue"], label="LBM")
    ax.plot(GHIA_U, GHIA_Y, "o", mfc="none", color=COL["red"], label="Ghia et al.")
    ax.set_xlabel("$u/U$"); ax.set_ylabel("$y/L$"); ax.legend(loc="upper left"); tag(ax, "(b)")
    ax = fig.add_subplot(gs[2])
    ax.plot(xx, v, color=COL["blue"], label="LBM")
    ax.plot(GHIA_X, GHIA_V, "o", mfc="none", color=COL["red"], label="Ghia et al.")
    ax.set_xlabel("$x/L$"); ax.set_ylabel("$v/U$"); ax.legend(loc="lower left"); tag(ax, "(c)")
    save(fig, "cavity")


def tables(d, p, save_table):
    yy, u, xx, v = _profiles(d, p)
    save_table("cavity_centreline_lbm", ["y_over_L", "u_over_U", "x_over_L", "v_over_U"], zip(yy, u, xx, v))
    save_table("cavity_vs_ghia", ["y_over_L", "u_Ghia", "u_LBM", "x_over_L", "v_Ghia", "v_LBM"],
               zip(GHIA_Y, GHIA_U, np.interp(GHIA_Y, yy, u), GHIA_X, GHIA_V, np.interp(GHIA_X, xx, v)))
    n, U = p["n"], p["U"]
    c = (np.arange(n) + 0.5) / n
    save_table("cavity_field", ["x_over_L", "y_over_L", "u_over_U", "v_over_U", "rho"],
               [(c[i], c[j], d["ux"][i, j] / U, d["uy"][i, j] / U, d["rho"][i, j]) for i in range(n) for j in range(n)])


if __name__ == "__main__":
    run_study(NAME, TITLE, params, simulate, analyze, figures, tables=tables)
