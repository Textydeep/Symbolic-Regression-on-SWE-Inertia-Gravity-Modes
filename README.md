# Symbolic Regression of the Shallow Water Dispersion Relation

A demonstration that machine learning can rediscover a known physical law — the
inertia-gravity wave dispersion relation — purely from numerical simulation data,
with no prior knowledge of the governing equations.

**Result:** PySR recovered the exact formula at complexity 9 with near-zero error:

```
ω = sqrt(f² + g·H·k²)
```

---

## Physics background

The linearised shallow water equations on an f-plane are

```
∂u/∂t − f v + g ∂η/∂x = 0
∂v/∂t + f u + g ∂η/∂y = 0
∂η/∂t + H (∂u/∂x + ∂v/∂y) = 0
```

where `u, v` are horizontal velocities, `η` surface displacement, `H` mean depth,
`f = 2Ω` the Coriolis parameter, and `g` gravity. Plane-wave solutions exist at
frequencies satisfying the **inertia-gravity dispersion relation**:

```
ω = sqrt(f² + g·H·k²),    k² = kx² + ky²
```

The project solves this system numerically for many parameter combinations, measures
the dominant wave frequency in each simulation, then asks PySR to find the algebraic
expression that best fits the data.

---

## Repository structure

```
.
├── shallow_water.py           # Dedalus simulation: single plane-wave IC, saves time series
├── sweep_and_pysr.py          # Parameter sweep (72 runs) + FFT extraction + PySR
├── test_case.ipynb            # Notebook: single test case — physics, plots, verification
├── sweep_and_pysr.ipynb       # Notebook: full workflow walkthrough for newcomers
├── build_notebook.py          # Generates test_case.ipynb (re-run to rebuild)
├── build_sweep_notebook.py    # Generates sweep_and_pysr.ipynb (re-run to rebuild)
├── shallow_water_og.py        # Original Dedalus Galewsky-jet example (reference only)
├── sweep_results/             # Per-simulation .npz files + X.npy / y.npy dataset
│   ├── f*.npz                 # One file per (f, g, H, nx, ny) combination
│   ├── X.npy                  # Feature matrix [f, g, H, k²], shape (72, 4)
│   └── y.npy                  # Target vector ω [rad/h], shape (72,)
├── hall_of_fame_*.csv         # PySR Pareto front (complexity vs accuracy)
├── pysr_result.png            # Parity plot + residuals (from sweep_and_pysr.py)
├── timeseries_grid.png        # 2×3 grid: wave oscillations varying k and f
├── fft_detail.png             # Time series + FFT spectrum for Earth-parameter case
├── dataset_exploration.png    # 3-panel scatter: progressive collapse onto dispersion law
├── pareto_front.png           # Complexity vs log-MSE Pareto curve with eureka marker
├── verification.png           # Parity plot + residuals for discovered formula
├── height_evolution.png       # η(x,y,t) over one wave period (test case)
├── fft_spectrum.png           # FFT spectrum with theoretical frequency marked (test case)
├── eta_mode_timeseries.png    # Mode projection over 20 periods (test case)
└── velocity_fields.png        # (η, u, v) fields at t ≈ T/4 (test case)
```

---

## Environment setup

All code runs inside the `dedalus3` conda environment.

### Create the environment

```bash
conda create -n dedalus3 -c conda-forge dedalus python=3.11 -y
conda install -n dedalus3 -c conda-forge pysr jupyter nbconvert -y
```

### Register the Jupyter kernel

```bash
conda run -n dedalus3 python -m ipykernel install --user \
    --name dedalus3 --display-name "Python (dedalus3)"
```

### Install the Julia backend for PySR (one-time, ~5 min)

```bash
conda run -n dedalus3 python -c "import pysr; pysr.install()"
```

---

## How to reproduce

Set `OMP_NUM_THREADS=1` before every run (required for Dedalus performance):

```bash
export OMP_NUM_THREADS=1
```

### 1. Run a single test simulation

```bash
conda run -n dedalus3 python shallow_water.py
# → sweep_results/f0.5250_g19.9472_H1.56956e-03_nx3_ny0.npz
```

Optional arguments (all in simulation units: R=1, time in hours):

| Flag | Default | Meaning |
|------|---------|---------|
| `--f` | 0.5250 | Coriolis parameter |
| `--g` | 19.9472 | Gravitational acceleration |
| `--H` | 0.001570 | Mean fluid depth |
| `--nx` | 3 | x wavenumber integer (kx = nx) |
| `--ny` | 0 | y wavenumber integer |
| `--n_periods` | 20 | Wave periods to simulate |
| `--outdir` | sweep_results | Output directory |

### 2. Open the test-case notebook

```bash
conda run -n dedalus3 jupyter notebook test_case.ipynb
```

Select the **Python (dedalus3)** kernel and run all cells. The notebook is
self-contained: it re-runs the simulation, produces all plots, and verifies the
frequency against theory.

### 3. Run the full parameter sweep + PySR

```bash
conda run -n dedalus3 python sweep_and_pysr.py
```

This takes ~15 minutes total (~7 min sweep, ~8 min PySR). Use flags to skip stages:

```bash
# skip simulations, re-use existing sweep_results/
conda run -n dedalus3 python sweep_and_pysr.py --skip-sweep

# run simulations only, skip PySR
conda run -n dedalus3 python sweep_and_pysr.py --sweep-only
```

### 4. Open the workflow notebook

```bash
conda run -n dedalus3 jupyter notebook sweep_and_pysr.ipynb
```

Select the **Python (dedalus3)** kernel and run all cells. The notebook is a
narrative walkthrough of the full pipeline — parameter sweep, FFT extraction,
dataset exploration, PySR Pareto front, and formula verification — using the
pre-computed results in `sweep_results/` and `hall_of_fame_*.csv`. No
simulations or PySR runs are triggered.

---

## Parameter grid

| Parameter | Values | Physical meaning |
|-----------|--------|-----------------|
| `f` | 0, f_E/2, f_E | Coriolis: non-rotating → Earth rotation |
| `g` | g_E/2, g_E | Gravity: half-Earth → Earth |
| `H` | H_E/4, H_E, 4·H_E | Depth: 2.5 km → 10 km → 40 km |
| `(nx, ny)` | (1,0), (2,0), (3,0), (1,1) | Wavenumber: k² = 1, 2, 4, 9 |

**Total: 72 simulations.** Each runs in ~6 seconds at 64×64 resolution.

---

## PySR results (Pareto front)

| Complexity | MSE | Expression |
|-----------|-----|------------|
| 7 | 1.6 × 10⁻² | `f + H·g·k²` |
| 8 | 9.4 × 10⁻³ | `sqrt(f² + sqrt(H)·k²)` |
| **9** | **3.9 × 10⁻⁸** | **`sqrt(f² + H·g·k²)`** ← exact formula |
| 10 | 3.9 × 10⁻⁸ | `sqrt(f·f + H·g·k²)` (equivalent) |

The five-order-of-magnitude MSE drop at complexity 9 is the symbolic regression
"eureka moment" — the algorithm discovered the correct physical law.

---

## Unit conventions

All simulations use internal units where the planetary radius R = 1 and the time
unit is one hour. The conversion factors are:

```python
_meter  = 1.0 / 6.37122e6   # 1 physical metre → simulation length
_second = 1.0 / 3600.0       # 1 physical second → simulation time
```

Earth values in these units:

| Quantity | Symbol | Sim value |
|----------|--------|-----------|
| Coriolis (f = 2Ω) | f_E | 0.5250 rad/h |
| Gravity | g_E | 19.947 R/h² |
| 10 km depth | H_E | 1.570 × 10⁻³ R |

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| dedalus | 3.0.5 | Pseudospectral PDE solver |
| pysr | latest | Symbolic regression via Julia |
| numpy | — | Numerics |
| scipy | — | FFT frequency extraction |
| matplotlib | — | Plotting |
| pandas | — | Hall-of-fame CSV loading in notebook |
| jupyter / nbconvert | — | Notebook execution |
