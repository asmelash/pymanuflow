# PyManuFlow

**Research Manuscript Automation: a reproducible Python workflow**

[![CI](https://github.com/YOUR-USERNAME/pymanuflow/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR-USERNAME/pymanuflow/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

PyManuFlow turns independent study scripts (a simulation, or an existing data file) into a
**validated, compiled LaTeX manuscript**. Every figure, every table and every number quoted in the
text is produced by code, and the validation checks are printed inside the paper itself.
If a check fails, the manuscript says `FAIL`.

![workflow](docs/images/workflow.png)

This repository is a **reference implementation and worked example** (v0.1): four small studies
from CFD, granular flow and energy systems, and a 5-page paper that rebuilds from them.
See [`docs/example_paper.pdf`](docs/example_paper.pdf) for the result.

## Quickstart (about one minute)

```bash
git clone https://github.com/YOUR-USERNAME/pymanuflow.git
cd pymanuflow
pip install -r requirements.txt
python check_setup.py            # runs every study on its own: PASS / FAIL per study
python pymanuflow.py --quick     # coarse settings, ~30 s  ->  paper_quick.pdf
```

LaTeX (`pdflatex`) is only needed for the final PDF. Use `--no-latex` to run everything else without it.

## What you can run

| Command | What it does | Time* |
|---|---|---|
| `python studies/study_cavity.py` | One study, **alone**: simulate, validate, save figures, tables and metrics | seconds |
| `python pymanuflow.py` | Call all studies (re-using saved data), build `paper.pdf` | ~90 s first run, ~8 s after |
| `python pymanuflow.py --quick` | Coarse settings for demos | ~30 s |
| `python pymanuflow.py --no-run` | Do not call the studies; read their outputs and build the paper | ~1 s |
| `python pymanuflow.py --force cavity` | Re-run one study (no names = all) | per study |
| `python pymanuflow.py --clean` | Delete saved data and outputs | instant |

\*Measured on one Linux machine; yours will differ.

## The four demonstration studies

| Study | Type | Checked against | Result (full run) |
|---|---|---|---|
| HOMER Pro energy data | existing data, no simulation | cost-factor consistency across cases | 0.47 % spread |
| LBM lid-driven cavity, Re = 100 | simulation (D2Q9-BGK) | Ghia et al. (1982) benchmark table | max deviation 0.0057 (u), 0.0031 (v) |
| LBM Poiseuille flow | simulation | exact parabola, grid convergence | error 3.3e-4, order 2.01 |
| DEM hopper discharge | simulation (2-D soft-sphere) | Beverloo-type scaling, W^(2/3) linear in D | R² = 0.998 |

<p align="center">
<img src="docs/images/cavity.png" width="48%"> <img src="docs/images/hopper.png" width="48%">
</p>

## How it works

1. **Each study is one self-contained file** in [`studies/`](studies). It defines `params`, `simulate`,
   `analyze`, `figures` and `tables`, and runs with only numpy and matplotlib (plus scipy for the hopper).
   Copy one file to a colleague and it runs.
2. Each study saves, under `output/`: named **figures** (PDF and PNG), **CSV tables** with the numbers
   behind every figure, a **`metrics/<study>.json`** with its checks, and a **cache** of the raw data
   keyed by a hash of the parameters (same parameters: reused; changed parameters: re-run).
3. **`pymanuflow.py` conducts the studies.** It calls them, reads their metrics, and writes every number
   as a LaTeX macro (`\cavityErrU`, `\poisOrder`, ...) into `output/generated/results.tex`,
   together with the validation and provenance tables.
4. **`paper.tex` contains no result numbers and no figure files of its own.** It refers only to macros and to
   `output/figures/`. `pdflatex` builds the paper, so the text cannot disagree with the results.

## Scope and limitations (please read)

- **Reproducible is not the same as correct.** The checks show that results regenerate and agree with
  *specific references*; they do not show that a model is right outside the tested regimes.
- **References used:** a benchmark table (cavity), an exact solution (Poiseuille), a scaling-law form
  (hopper) and an internal consistency check (HOMER). **No experimental data are used.**
- The Ghia et al. values and grid coordinates were cross-checked against independent published
  transcriptions. Please verify against the original paper (Tables I and II) before relying on them.
- The hopper study uses five orifice widths and one packing: a consistency check, not a calibration.
- The HOMER numbers are the raw outputs of the demo data set. Replace `data/homer_cases.csv` with
  your own values; every figure and number updates on the next run.
- The studies are small demonstration problems, not production solvers.
- **v0.1 is a reference implementation, not yet a general framework:** the list of studies lives in
  `STUDIES` inside `pymanuflow.py`. A config file (`pymanuflow.toml`) is on the roadmap.
- Development environment: Python 3.12 (Linux), numpy 1.26-2.5, scipy 1.11-1.18, matplotlib 3.8-3.11.
  The CI workflow also runs Windows, macOS and Python 3.10.

## Add your own study

Copy any `studies/study_*.py`, keep the helper block, and replace the study section:

```python
NAME, TITLE = "mystudy", "My study"

def params(quick):  return dict(n=100 if quick else 1000)
def simulate(p):    return dict(x=..., y=...)            # or read a CSV
def analyze(d, p):
    err = ...
    return [check("myErr", "My study: max error", err, ".3f", "<", 0.05)], dict(myN="1000")
def figures(d, p, save):  ...  save(fig, "mystudy")      # -> output/figures/mystudy.pdf and .png
def tables(d, p, save_table):  save_table("mystudy_data", ["x", "y"], zip(d["x"], d["y"]))

if __name__ == "__main__":
    run_study(NAME, TITLE, params, simulate, analyze, figures, tables=tables)
```

Then add `("mystudy", "study_mystudy.py")` to `STUDIES` in `pymanuflow.py`, use
`\includegraphics{\figfile{mystudy.pdf}}` and `\myErr` in `paper.tex`, and run `python pymanuflow.py`.

## Repository layout

```
pymanuflow.py         the conductor: calls studies, writes LaTeX macros, runs pdflatex
paper.tex             the manuscript (no result numbers, no figure files of its own)
check_setup.py        "does it work on this computer?" self-test
studies/              four self-contained studies (helpers + solver inside each file)
data/                 homer_cases.csv (demo input data)
tests/                pytest suite (each study alone, cache, conductor)
docs/                 example paper (PDF) and figures used in this README
.github/workflows/    CI: tests on Linux, Windows, macOS; paper build with LaTeX
```

## Roadmap

- `pymanuflow.toml` config and a `pymanuflow init` command to start a new paper from a template
- `--reproduce` mode: compare recomputed numbers with the published ones, with tolerances
- Pinned environment and a PyPI release once the config interface is stable

## Citation, licence and acknowledgements

Please cite via [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).
Released under the [MIT licence](LICENSE).

The idea of automating the path from simulation to manuscript follows the
[`automan`](https://github.com/pypr/automan) framework (P. Ramachandran, *Computing in Science &
Engineering* 20(5), 2018). PyManuFlow is an independent, much smaller implementation.
References for the demonstration studies: Ghia, Ghia & Shin, *J. Comput. Phys.* 48 (1982);
Beverloo, Leniger & van de Velde, *Chem. Eng. Sci.* 15 (1961); Guo, Zheng & Shi, *Phys. Rev. E* 65 (2002).

---
Author: Asmelash Haftu, Indian Institute of Technology Bombay, Mumbai.
