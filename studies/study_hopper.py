#!/usr/bin/env python3
"""Study 4 -- 2-D DEM hopper discharge; Beverloo-type scaling W^(2/3) ~ (D - k d).

SELF-CONTAINED: this single file needs only numpy, scipy and matplotlib.
You can copy it anywhere and run it:

    python study_hopper.py [--quick] [--force] [--outdir DIR]

Writes (default: ./output/ in the folder you run from):
    figures/*.pdf and *.png     named figures
    tables/*.csv                the numbers behind every figure (readable data)
    metrics/hopper.json    validation checks + numbers quoted in the paper
    cache/hopper.npz       raw data (re-used when the parameters are unchanged)
pymanuflow.py calls this file and turns its outputs into the paper.
Tested with Python 3.12 on numpy 1.26-2.5, matplotlib 3.8-3.11, scipy 1.11-1.18.
"""
import argparse, csv, hashlib, json, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # no display needed
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle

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
# DEM hopper (2-D, soft sphere)
# =====================================================================
G, RHO = 9.81, 2500.0
KN, ZETA, MUR, MU = 3e5, 0.25, 0.05, 0.4
DT = 2.5e-4


def contact_force(n, ov, vrel, meff, mu):
    t = np.stack([-n[:, 1], n[:, 0]], 1)
    vn, vt = (vrel * n).sum(1), (vrel * t).sum(1)
    cn = 2 * ZETA * np.sqrt(KN * meff)
    Fn = np.maximum(KN * ov - cn * vn, 0.0)               # no tensile force
    Ft = -np.clip(cn * vt, -mu * Fn, mu * Fn)             # Coulomb-capped friction
    return Fn, Ft, t


def neighbour_pairs(x, radius):
    """All index pairs closer than `radius` (works with old and new SciPy)."""
    tree = cKDTree(x)
    try:
        return tree.query_pairs(radius, output_type="ndarray")
    except TypeError:                                   # old SciPy has no output_type
        return np.array(sorted(tree.query_pairs(radius)), dtype=int).reshape(-1, 2)


class Hopper:
    """Flat-sided hopper, fixed 30-degree funnel half-angle, orifice width D [m].
    A gate closes the orifice while the packing settles; opening it starts discharge."""
    WIDTH, Y_TOP, ANGLE = 0.30, 0.62, np.radians(30)

    def __init__(self, D, seed=7, n_rows=16):
        self.D = D
        rng = np.random.default_rng(seed)
        dx = (self.WIDTH - D) / 2
        self.y_or = self.Y_TOP - dx / np.tan(self.ANGLE)          # orifice level
        W_, Yt, yo = self.WIDTH, self.Y_TOP, self.y_or
        self.walls = np.array([
            [(0, Yt + 0.30), (0, Yt)], [(0, Yt), (dx, yo)],
            [(W_, Yt + 0.30), (W_, Yt)], [(W_, Yt), (W_ - dx, yo)],
            [(-0.25, 0.0), (0.55, 0.0)], [(-0.25, 0.0), (-0.25, 0.3)], [(0.55, 0.0), (0.55, 0.3)],
        ], float)
        self.gate = np.array([[(dx, yo), (W_ - dx, yo)]], float)  # removed at t_open
        self.gate_open = False
        # polydisperse hex-lattice packing (spacing > max diameter => no initial overlap)
        sp, pts = 0.0172, []
        for j in range(n_rows + int((Yt - yo) / (sp * .866))):
            y = yo + 0.012 + j * sp * 0.866
            pts += [(x, y) for x in np.arange((j % 2) * sp / 2 + 0.012, W_, sp)]
        P = np.array(pts) + rng.uniform(-0.01, 0.01, (len(pts), 2)) * sp
        xl = np.where(P[:, 1] < Yt, dx * (Yt - P[:, 1]) / (Yt - yo), 0.0)       # funnel profile
        P = P[(P[:, 0] > xl + 0.010) & (P[:, 0] < W_ - xl - 0.010) & (P[:, 1] < Yt + 0.28)]
        self.x, self.r = P, rng.uniform(0.006, 0.0078, len(P))
        self.v, self.w = np.zeros_like(P), np.zeros(len(P))
        self.m = RHO * np.pi * self.r ** 2
        self.I = 0.5 * self.m * self.r ** 2
        self.k, self.pairs = 0, None

    @property
    def t(self):
        return self.k * DT

    def step(self):
        x, v, w, r, m, N = self.x, self.v, self.w, self.r, self.m, len(self.r)
        F = np.zeros((N, 2)); F[:, 1] = -m * G; T = np.zeros(N)
        if self.k % 5 == 0:
            self.pairs = neighbour_pairs(x, 2 * r.max() + 0.01)
        i, j = self.pairs.T
        d = x[i] - x[j]; dist = np.hypot(d[:, 0], d[:, 1]); ov = r[i] + r[j] - dist
        k = (ov > 0) & (dist > 1e-9)
        i, j, d, dist, ov = i[k], j[k], d[k], dist[k], ov[k]
        if len(i):
            n = d / dist[:, None]; t = np.stack([-n[:, 1], n[:, 0]], 1)
            vrel = v[i] - v[j] - (w[i] * r[i] + w[j] * r[j])[:, None] * t
            Fn, Ft, t = contact_force(n, ov, vrel, m[i] * m[j] / (m[i] + m[j]), MU)
            f = Fn[:, None] * n + Ft[:, None] * t
            for c in (0, 1):
                F[:, c] += np.bincount(i, f[:, c], N) - np.bincount(j, f[:, c], N)
            Mr = -MUR * Fn * (r[i] * r[j] / (r[i] + r[j])) * np.tanh(10 * (w[i] - w[j]))
            T += np.bincount(i, -r[i] * Ft + Mr, N) + np.bincount(j, -r[j] * Ft - Mr, N)
        segs = self.walls if self.gate_open else np.vstack([self.walls, self.gate])
        a, b = segs[:, 0], segs[:, 1]; ab = b - a; L2 = (ab ** 2).sum(1)
        X = x[:, None, :]
        tt = np.clip(((X - a) * ab).sum(2) / L2, 0, 1)
        dd = X - (a + tt[..., None] * ab); dw = np.hypot(dd[..., 0], dd[..., 1])
        pi, si = np.nonzero(r[:, None] - dw > 0)
        if len(pi):
            n = dd[pi, si] / dw[pi, si, None]; ov = (r[:, None] - dw)[pi, si]
            t = np.stack([-n[:, 1], n[:, 0]], 1)
            vrel = v[pi] - (w[pi] * r[pi])[:, None] * t
            Fn, Ft, t = contact_force(n, ov, vrel, m[pi], MU)
            np.add.at(F, pi, Fn[:, None] * n + Ft[:, None] * t)
            np.add.at(T, pi, -r[pi] * Ft - MUR * Fn * r[pi] * np.tanh(10 * w[pi]))
        self.v += F / m[:, None] * DT; self.x += self.v * DT          # semi-implicit Euler
        self.w += T / self.I * DT; self.k += 1

# =====================================================================
# the study: parameters, simulate, analyze, figures
# =====================================================================
NAME, TITLE = "hopper", "DEM hopper"



def params(quick):
    return dict(D_list=[0.05, 0.08, 0.11] if quick else [0.05, 0.065, 0.08, 0.095, 0.11],
                n_rows=14 if quick else 26, t_open=0.4, t_end=2.4 if quick else 3.6, seed=7)

def simulate(p):
    out = dict(N=[], d=[], escaped=[], y_or=[])
    for i, D in enumerate(p["D_list"]):
        h = Hopper(D, seed=p["seed"], n_rows=p["n_rows"]); N = len(h.r)
        ts, cnt, snap = [], [], None
        for s in range(int(p["t_end"] / DT)):
            if not h.gate_open and h.t >= p["t_open"]:
                h.gate_open = True
            h.step()
            if s % 40 == 0:
                ts.append(h.t); cnt.append(int((h.x[:, 1] < h.y_or - 0.01).sum()))
            if snap is None and h.t >= p["t_open"] + 0.30:
                snap = (h.x.copy(), h.r.copy(), np.hypot(*h.v.T))
        out[f"t_{i}"], out[f"cnt_{i}"] = np.array(ts), np.array(cnt)
        out[f"snap_x_{i}"], out[f"snap_r_{i}"], out[f"snap_v_{i}"] = snap
        out["N"].append(N); out["d"].append(2 * h.r.mean()); out["y_or"].append(h.y_or)
        out["escaped"].append(int((h.x[:, 1] < -0.01).sum()))
        print(f"      D={D*100:.1f} cm  N={N}  discharged={cnt[-1]}", flush=True)
    return {k: np.asarray(v) for k, v in out.items()}

def _rates(d, p):
    W = []
    for i in range(len(p["D_list"])):
        t, c, N = d[f"t_{i}"], d[f"cnt_{i}"], d["N"][i]
        m = (c > 0.10 * N) & (c < 0.80 * N)               # steady part of the discharge
        W.append(np.polyfit(t[m], c[m], 1)[0])
    return np.array(W)

def analyze(d, p):
    D, W = np.array(p["D_list"]), _rates(d, p)
    dm = float(np.mean(d["d"]))
    y = W ** (2 / 3)                                      # Beverloo (2-D): W^(2/3) linear in D
    a, b = np.polyfit(D, y, 1)
    r2 = 1 - ((y - (a * D + b)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    k = -b / a / dm
    checks = [check("hopperRtwo", r"Hopper: Beverloo fit $R^2$ of $W^{2/3}$ vs.\ $D$", r2, ".4f", ">", 0.95),
              check("hopperEscaped", "Hopper: particles escaping domain", d["escaped"].sum(), ".0f", "<", 1)]
    facts = dict(hopperN=str(int(d["N"].mean())), hopperDmean=f"{dm*1e3:.1f}", hopperK=f"{k:.2f}",
                 hopperND=str(len(D)), hopperDmin=f"{D.min()/dm:.1f}", hopperDmax=f"{D.max()/dm:.1f}")
    return checks, facts

def figures(d, p, save):
    D, W = np.array(p["D_list"]), _rates(d, p)
    dm = float(np.mean(d["d"]))
    im = len(D) // 2
    fig = plt.figure(figsize=(6.5, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1, 1], wspace=0.5)
    ax = fig.add_subplot(gs[0])                           # (a) snapshot
    x, r, v = d[f"snap_x_{im}"], d[f"snap_r_{im}"], d[f"snap_v_{im}"]
    ec = PatchCollection([Circle(xy, ri) for xy, ri in zip(x, r)], cmap="turbo", edgecolors="none")
    ec.set_array(v); ec.set_clim(0, 2.5); ax.add_collection(ec)
    h = Hopper(D[im], n_rows=2)
    for a_, b_ in h.walls[:4]:
        ax.plot([a_[0], b_[0]], [a_[1], b_[1]], "k-", lw=1.2)
    ax.plot([-0.25, 0.55], [0, 0], "k-", lw=1.2)
    ax.set_xlim(-0.12, 0.42); ax.set_ylim(-0.01, 0.95); ax.set_aspect("equal"); ax.grid(False)
    ax.set_xlabel("$x$ (m)"); ax.set_ylabel("$y$ (m)")
    cb = fig.colorbar(ec, ax=ax, fraction=0.08, pad=0.04, shrink=0.7); cb.ax.set_title("m/s", fontsize=7)
    cb.ax.tick_params(labelsize=6.5); tag(ax, "(a)")
    ax = fig.add_subplot(gs[1])                           # (b) discharge curves
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(D)))
    for i, Di in enumerate(D):
        ax.plot(d[f"t_{i}"] - p["t_open"], d[f"cnt_{i}"], color=cols[i], label=f"$D={Di*100:.1f}$ cm")
    ax.set_xlim(0, p["t_end"] - p["t_open"]); ax.set_xlabel("time since opening (s)")
    ax.set_ylabel("particles discharged"); ax.legend(loc="lower right", fontsize=6.5); tag(ax, "(b)")
    ax = fig.add_subplot(gs[2])                           # (c) Beverloo linearisation
    a, b = np.polyfit(D, W ** (2 / 3), 1)
    xx = np.linspace(-b / a, D.max() * 1.05, 20)
    ax.plot(xx / dm, a * xx + b, "k--", lw=0.9, label="linear fit")
    ax.plot(D / dm, W ** (2 / 3), "o", color=COL["red"], label="DEM")
    ax.set_xlabel("$D/d$"); ax.set_ylabel("$W^{2/3}$  (s$^{-2/3}$)"); ax.legend(loc="upper left"); tag(ax, "(c)")
    save(fig, "hopper")


def tables(d, p, save_table):
    D, W = np.array(p["D_list"]), _rates(d, p)
    dm = float(np.mean(d["d"]))
    save_table("hopper_beverloo", ["D_m", "D_over_d", "rate_particles_per_s", "rate_pow_2_3"], zip(D, D / dm, W, W ** (2 / 3)))
    t = d["t_0"]
    save_table("hopper_discharge", ["time_s"] + [f"discharged_D_{Di * 100:.1f}cm" for Di in D],
               [[t[k]] + [d[f"cnt_{i}"][k] for i in range(len(D))] for k in range(len(t))])


if __name__ == "__main__":
    run_study(NAME, TITLE, params, simulate, analyze, figures, tables=tables)
