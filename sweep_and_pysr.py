"""
Parameter sweep of the linearised shallow water dispersion relation + PySR.

Step 1 – runs shallow_water.run() for a grid of (f, g, H, nx, ny) combinations.
Step 2 – extracts the dominant angular frequency ω from each time series via FFT.
Step 3 – runs PySR to discover ω(f, g, H, k²) from the dataset.

Expected result: ω = √(f² + g·H·k²)

Usage:
    python sweep_and_pysr.py                 # full sweep + PySR
    python sweep_and_pysr.py --skip-sweep    # re-use existing sweep_results/
    python sweep_and_pysr.py --sweep-only    # skip PySR (run it later)
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import glob
import argparse
import logging
from scipy.fft import rfft, rfftfreq

logging.getLogger('dedalus').setLevel(logging.ERROR)

# ── Unit conversions (R = 1, time unit = 1 hour) ────────────────────────────
_m = 1.0 / 6.37122e6
_s = 1.0 / 3600.0

f_E = 2 * 7.292e-5 / _s           # Earth Coriolis  [rad/h]
g_E = 9.80616 * _m / _s**2        # Earth gravity   [R/h²]
H_E = 1.0e4   * _m                # 10 km depth     [R]

OUTDIR    = 'sweep_results'
N_PERIODS = 20

# ── Parameter grid ────────────────────────────────────────────────────────────
# Vary f, g, H independently; vary k via (nx, ny) integer pairs.
# Total: 3 × 2 × 3 × 4 = 72 runs  (~6 s each → ~7 min)
PARAM_GRID = {
    'f'     : [0.0, f_E / 2, f_E],             # 3 Coriolis values  (incl. f=0)
    'g'     : [g_E / 2, g_E],                  # 2 gravity values
    'H'     : [H_E / 4, H_E, 4 * H_E],         # 3 depths
    'modes' : [(1, 0), (2, 0), (3, 0), (1, 1)],# 4 wavenumber combos
}


# ── Step 1: Parameter sweep ───────────────────────────────────────────────────

def run_sweep():
    from shallow_water import run

    combos = [
        (f, g, H, nx, ny)
        for f  in PARAM_GRID['f']
        for g  in PARAM_GRID['g']
        for H  in PARAM_GRID['H']
        for (nx, ny) in PARAM_GRID['modes']
    ]
    total = len(combos)
    print(f'\nSweep: {total} simulations\n' + '─' * 50)

    for i, (f, g, H, nx, ny) in enumerate(combos, 1):
        fname = f'f{f:.4f}_g{g:.4f}_H{H:.5e}_nx{nx}_ny{ny}.npz'
        path  = os.path.join(OUTDIR, fname)
        if os.path.exists(path):
            print(f'[{i:3d}/{total}]  skip (exists)  {fname}')
            continue
        print(f'[{i:3d}/{total}]  f={f:.4f}  g={g:.4f}  H={H:.4e}  '
              f'nx={nx} ny={ny}', end='  ', flush=True)
        run(f, g, H, nx, ny, outdir=OUTDIR, n_periods=N_PERIODS)
        print('done')

    print(f'\nSweep complete. Results in {OUTDIR}/\n')


# ── Step 2: Frequency extraction ─────────────────────────────────────────────

def extract_omega(times, eta_mode):
    """Return dominant angular frequency [rad/h] from the mode time series."""
    dt    = float(np.mean(np.diff(times)))
    freqs = rfftfreq(len(eta_mode), d=dt)
    spec  = np.abs(rfft(eta_mode))
    # exclude DC and frequencies below 1/(total simulation time)
    min_f = 1.0 / (times[-1] - times[0])
    mask  = freqs > min_f
    return 2 * np.pi * freqs[mask][np.argmax(spec[mask])]


def build_dataset():
    """Load all sweep .npz files, extract ω, return (X, y, meta)."""
    files = sorted(glob.glob(os.path.join(OUTDIR, 'f*.npz')))
    if not files:
        raise FileNotFoundError(f'No results in {OUTDIR}/ — run the sweep first.')

    rows, meta = [], []
    print(f'{"f":>8}  {"g":>8}  {"H":>10}  {"k²":>6}  '
          f'{"ω_meas":>10}  {"ω_theory":>10}  {"err%":>6}')
    print('─' * 70)

    for fpath in files:
        d = np.load(fpath)
        f, g, H = float(d['f']), float(d['g']), float(d['H'])
        nx, ny  = int(d['nx']), int(d['ny'])
        k_sq    = float(d['k_sq'])
        times   = d['times']
        eta_mode = d['eta_mode']

        if len(times) < 50:
            continue

        omega_meas   = extract_omega(times, eta_mode)
        omega_theory = np.sqrt(f**2 + g * H * k_sq)
        err          = abs(omega_meas - omega_theory) / omega_theory * 100

        print(f'{f:8.4f}  {g:8.4f}  {H:10.4e}  {k_sq:6.1f}  '
              f'{omega_meas:10.5f}  {omega_theory:10.5f}  {err:6.2f}%')

        rows.append([f, g, H, k_sq, omega_meas])
        meta.append({'f': f, 'g': g, 'H': H, 'k_sq': k_sq,
                     'omega_meas': omega_meas, 'omega_theory': omega_theory})

    arr = np.array(rows)
    X   = arr[:, :4]    # features: (f, g, H, k²)
    y   = arr[:, 4]     # target:    ω  [rad/h]
    print(f'\nDataset: {len(y)} samples, 4 features  →  (f, g, H, k²) → ω')
    return X, y, meta


# ── Step 3: PySR symbolic regression ─────────────────────────────────────────

def run_pysr(X, y):
    try:
        from pysr import PySRRegressor
    except ImportError:
        print('\nPySR not installed.  Run:\n'
              '  conda install -n dedalus3 -c conda-forge pysr\n'
              'then re-run this script.')
        return None

    print('\n' + '═' * 60)
    print('PySR symbolic regression')
    print('Features : f  g  H  k²')
    print('Target   : ω  [rad/h]')
    print('Expected : ω = √(f² + g·H·k²)')
    print('═' * 60 + '\n')

    model = PySRRegressor(
        niterations      = 60,
        populations      = 20,
        binary_operators = ['+', '*'],
        unary_operators  = ['sqrt', 'square'],
        extra_sympy_mappings = {'square': lambda x: x**2},
        elementwise_loss = 'loss(prediction, target) = (prediction - target)^2',
        maxsize          = 14,
        verbosity        = 1,
        random_state     = 42,
    )
    model.fit(X, y, variable_names=['f', 'g', 'H', 'k_sq'])

    print('\n' + '─' * 60)
    print('Pareto front (complexity → accuracy):')
    print(model)
    print('\nBest expression (sympy):')
    print(model.sympy())

    # ── Verification plot ─────────────────────────────────────────────────────
    import matplotlib.pyplot as plt
    y_pred = model.predict(X)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # parity plot
    lims = [y.min() * 0.95, y.max() * 1.05]
    axes[0].scatter(y, y_pred, c='steelblue', s=40, alpha=0.8, edgecolors='k', lw=0.4)
    axes[0].plot(lims, lims, 'k--', lw=1.5, label='perfect')
    axes[0].set_xlim(lims); axes[0].set_ylim(lims)
    axes[0].set_xlabel(r'$\omega$ measured  [rad/h]')
    axes[0].set_ylabel(r'$\omega$ PySR prediction  [rad/h]')
    axes[0].set_title('Parity plot')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # residuals
    rel_err = (y_pred - y) / y * 100
    axes[1].hist(rel_err, bins=20, color='steelblue', edgecolor='k', alpha=0.8)
    axes[1].axvline(0, color='tomato', lw=1.5, ls='--')
    axes[1].set_xlabel('Relative error  (%)')
    axes[1].set_ylabel('Count')
    axes[1].set_title(f'Residuals  (RMS = {np.sqrt(np.mean(rel_err**2)):.3f} %)')
    axes[1].grid(alpha=0.3)

    plt.suptitle(f'PySR result:  {model.sympy()}', fontsize=12)
    plt.tight_layout()
    plt.savefig('pysr_result.png', bbox_inches='tight', dpi=120)
    plt.show()
    print('Plot saved → pysr_result.png')

    return model


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-sweep', action='store_true',
                        help='skip simulations, use existing sweep_results/')
    parser.add_argument('--sweep-only', action='store_true',
                        help='run simulations only, skip PySR')
    args = parser.parse_args()

    if not args.skip_sweep:
        run_sweep()

    X, y, meta = build_dataset()
    np.save(os.path.join(OUTDIR, 'X.npy'), X)
    np.save(os.path.join(OUTDIR, 'y.npy'), y)

    if not args.sweep_only:
        run_pysr(X, y)
