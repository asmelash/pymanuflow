#!/usr/bin/env python3
"""Study 3 -- body-force-driven Poiseuille flow (LBM) vs the exact parabola, with grid convergence.

SELF-CONTAINED: this single file needs only numpy and matplotlib.
You can copy it anywhere and run it:

    python study_poiseuille.py [--quick] [--force] [--outdir DIR]

Writes (default: ./output/ in the folder you run from):
    figures/*.pdf and *.png     named figures
    tables/*.csv                the numbers behind every figure (readable data)
    metrics/poiseuille.json    validation checks + numbers quoted in the paper
    cache/poiseuille.npz       raw data (re-used when the parameters are unchanged)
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
NAME, TITLE = "poiseuille", "LBM Poiseuille"



def params(quick):
    return dict(ny_list=[8, 16] if quick else [8, 12, 16, 24, 32], tau=1.0, g=1e-6)

def simulate(p):
    out = {}
    for ny in p["ny_list"]:
        s = LBM2D(4, ny, p["tau"], {"bottom": (0, 0), "top": (0, 0)}, gx=p["g"])
        for _ in range(int(36 * ny * ny)):                    # ~ 6 viscous diffusion times
            s.step()
        _, ux, _ = s.macroscopic()
        out[f"u_{ny}"] = ux[2, :]
    return out

def _exact(ny, p):
    nu = (p["tau"] - 0.5) / 3
    y = np.arange(ny) + 0.5
    return y, p["g"] / (2 * nu) * y * (ny - y)

def analyze(d, p):
    nys = np.array(p["ny_list"])
    errs = []
    for ny in nys:
        _, ua = _exact(ny, p)
        errs.append(np.abs(d[f"u_{ny}"] - ua).max() / ua.max())
    errs = np.array(errs)
    order = -np.polyfit(np.log(nys), np.log(errs), 1)[0]
    checks = [check("poisErr", f"Poiseuille: max rel. error ($N_y={nys[-1]}$)", errs[-1], ".1e", "<", 2e-3),
              check("poisOrder", "Poiseuille: observed convergence order", order, ".2f", ">", 1.8)]
    facts = dict(poisNy=str(nys[-1]), poisTau=f"{p['tau']:.1f}")
    return checks, facts

def figures(d, p, save):
    nys = np.array(p["ny_list"]); ny = nys[-1]
    errs = np.array([np.abs(d[f"u_{k}"] - _exact(k, p)[1]).max() / _exact(k, p)[1].max() for k in nys])
    y, ua = _exact(ny, p)
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.5))
    ax = axs[0]
    ax.plot(ua / ua.max(), y / ny, color=COL["black"], label="exact")
    ax.plot(d[f"u_{ny}"][::2] / ua.max(), y[::2] / ny, "o", mfc="none", color=COL["red"], label=f"LBM, $N_y={ny}$")
    ax.set_xlabel("$u/u_{\\max}$"); ax.set_ylabel("$y/H$"); ax.legend(loc="lower right"); tag(ax, "(a)")
    ax = axs[1]
    ax.loglog(nys, errs, "s-", color=COL["blue"], label="LBM (BGK, bounce-back)")
    ref = errs[0] * (nys / nys[0]) ** -2.0
    ax.loglog(nys, ref, "k--", lw=0.9, label="second order")
    ax.set_xlabel("$N_y$"); ax.set_ylabel("max relative error"); ax.legend(); tag(ax, "(b)")
    ax.set_xticks(nys); ax.set_xticklabels([str(k) for k in nys]); ax.xaxis.set_minor_locator(plt.NullLocator())
    fig.tight_layout(); save(fig, "poiseuille")


def tables(d, p, save_table):
    nys = p["ny_list"]; ny = nys[-1]
    y, ua = _exact(ny, p)
    save_table(f"poiseuille_profile_Ny{ny}", ["y_over_H", "u_LBM", "u_exact"], zip(y / ny, d[f"u_{ny}"], ua))
    errs = [np.abs(d[f"u_{k}"] - _exact(k, p)[1]).max() / _exact(k, p)[1].max() for k in nys]
    save_table("poiseuille_convergence", ["Ny", "max_relative_error"], zip(nys, errs))


if __name__ == "__main__":
    run_study(NAME, TITLE, params, simulate, analyze, figures, tables=tables)
