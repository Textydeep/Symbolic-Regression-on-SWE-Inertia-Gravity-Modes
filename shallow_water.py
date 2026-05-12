"""
Linearized shallow water simulation on a Cartesian f-plane (doubly periodic).

Initializes a single plane wave  η = A·cos(kx·x + ky·y)  on a resting fluid
and evolves the linearized equations.  The projection of η onto the initial
mode oscillates at the inertia-gravity wave frequency:

    ω = sqrt(f² + g·H·(kx² + ky²))

Records that projection at every timestep for later FFT analysis.

Domain: [0, 2π] × [0, 2π]  with  R = 1  so integer modes n give  k = n rad.
Units : simulation units  (R = 1, time in hours).

Usage:
    python shallow_water.py
    python shallow_water.py --f 0.2625 --g 19.95 --H 0.00157 --nx 3 --ny 0
"""

import numpy as np
import dedalus.public as d3
import logging
import argparse
import os

logger = logging.getLogger(__name__)

# ── unit conversions (R = 1, time unit = 1 hour) ────────────────────────────
_meter  = 1.0 / 6.37122e6
_second = 1.0 / 3600.0

# Earth values in simulation units
f_E  = 2 * 7.292e-5 / _second        # 0.5250  rad/hour  (f = 2Ω)
g_E  = 9.80616 * _meter / _second**2  # 19.95   R/hour²
H_E  = 1.0e4   * _meter               # 0.001570 R  (10 km)
Lx   = 2 * np.pi                      # domain length (= 2π R in sim units)
Ly   = 2 * np.pi


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--f',         type=float, default=f_E,   help='Coriolis parameter [rad/hour]')
    p.add_argument('--g',         type=float, default=g_E,   help='gravity [R/hour²]')
    p.add_argument('--H',         type=float, default=H_E,   help='mean depth [R]')
    p.add_argument('--nx',        type=int,   default=3,     help='x wavenumber mode integer')
    p.add_argument('--ny',        type=int,   default=0,     help='y wavenumber mode integer')
    p.add_argument('--outdir',    type=str,   default='sweep_results')
    p.add_argument('--n_periods', type=int,   default=20,    help='wave periods to simulate')
    return p.parse_args()


def run(f, g, H, nx, ny, outdir='sweep_results', n_periods=20):
    """
    Run one simulation and save the η_mode time series to an npz file.

    Parameters (simulation units: R=1, time in hours)
    ----------
    f   : Coriolis parameter  [rad/hour]
    g   : gravitational acceleration  [R/hour²]
    H   : mean depth  [R]
    nx  : x wavenumber integer  (kx = nx  since domain width = 2π and R = 1)
    ny  : y wavenumber integer
    """
    Nxy     = 64
    dealias = 1    # linear equations have no aliasing; scale 1 keeps grid consistent
    dtype   = np.float64
    eta_pert = 1e-3 * H    # small amplitude (irrelevant for linear dynamics)

    kx   = float(nx)
    ky   = float(ny)
    k_sq = kx**2 + ky**2
    if k_sq == 0:
        raise ValueError("nx=ny=0 is a uniform mode with no wave; use nx or ny > 0.")

    # ── adaptive timestep and stop time from estimated wave period ────────────
    omega_est = np.sqrt(f**2 + g * H * k_sq)
    T_est     = 2 * np.pi / omega_est
    stop_time = n_periods * T_est
    timestep  = T_est / 100    # 100 steps per period gives well-resolved oscillation

    logger.info(
        f'f={f:.4f} g={g:.4f} H={H:.5e} nx={nx} ny={ny} '
        f'| ω_theory={omega_est:.4f} rad/h  T={T_est:.2f}h  '
        f'stop={stop_time:.1f}h  dt={timestep:.4f}h'
    )

    # ── Dedalus setup ─────────────────────────────────────────────────────────
    coords = d3.CartesianCoordinates('x', 'y')
    dist   = d3.Distributor(coords, dtype=dtype)
    xbasis = d3.RealFourier(coords['x'], size=Nxy, bounds=(0, Lx), dealias=dealias)
    ybasis = d3.RealFourier(coords['y'], size=Nxy, bounds=(0, Ly), dealias=dealias)

    u   = dist.Field(name='u',   bases=(xbasis, ybasis))
    v   = dist.Field(name='v',   bases=(xbasis, ybasis))
    eta = dist.Field(name='eta', bases=(xbasis, ybasis))

    dx = lambda A: d3.Differentiate(A, coords['x'])
    dy = lambda A: d3.Differentiate(A, coords['y'])

    # ── initial condition: single plane wave η, u = v = 0 ────────────────────
    x_g, y_g = dist.local_grids(xbasis, ybasis)
    mode    = np.cos(kx * x_g + ky * y_g)
    mode_n2 = float(np.mean(mode**2))
    eta['g'] = eta_pert * mode

    # ── linearized f-plane shallow water (no diffusion, no nonlinear terms) ──
    problem = d3.IVP([u, v, eta], namespace=locals())
    problem.add_equation("dt(u) - f*v + g*dx(eta) = 0")
    problem.add_equation("dt(v) + f*u + g*dy(eta) = 0")
    problem.add_equation("dt(eta) + H*(dx(u) + dy(v)) = 0")

    solver = problem.build_solver(d3.RK222)
    solver.stop_sim_time = stop_time

    # ── time series ───────────────────────────────────────────────────────────
    times    = []
    eta_mode = []    # ⟨η, mode⟩ / ⟨mode, mode⟩  — oscillates cleanly at ω

    # ── main loop ─────────────────────────────────────────────────────────────
    try:
        while solver.proceed:
            solver.step(timestep)
            times.append(solver.sim_time)
            eta_mode.append(float(np.mean(eta['g'] * mode) / mode_n2))
    except Exception:
        logger.error('Simulation failed', exc_info=True)
        raise
    finally:
        solver.log_stats()

    # ── save ──────────────────────────────────────────────────────────────────
    os.makedirs(outdir, exist_ok=True)
    fname = f'f{f:.4f}_g{g:.4f}_H{H:.5e}_nx{nx}_ny{ny}.npz'
    path  = os.path.join(outdir, fname)
    np.savez(path,
             times=np.array(times),
             eta_mode=np.array(eta_mode),
             f=f, g=g, H=H, nx=nx, ny=ny, k_sq=k_sq,
             omega_theory=omega_est, T_est=T_est)
    logger.info(f'Saved → {path}')
    return path


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    run(args.f, args.g, args.H, args.nx, args.ny, args.outdir, args.n_periods)
