# Changelog

## 0.1.0 - first public release
- Four self-contained demonstration studies: HOMER Pro data, LBM lid-driven cavity,
  LBM Poiseuille flow, DEM hopper discharge.
- Conductor (`pymanuflow.py`): calls the studies, reads their metrics, writes every quoted
  number as a LaTeX macro, builds the paper with `pdflatex`.
- Parameter-hashed cache, validation checks printed in the paper, CSV tables behind every figure.
- `check_setup.py` self-test; pytest suite; GitHub Actions on Linux, Windows and macOS.
