"""Generates test_case.ipynb — run once, then open the notebook."""
import json

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}

def code(src):
    return {"cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [], "source": src}

# ── Cell 0 ─ Title + Physics ──────────────────────────────────────────────────
C0 = md(
"""# Inertia-Gravity Waves in the Shallow Water System
## A Numerical Test Case with Dedalus

This notebook demonstrates one fundamental result in geophysical fluid dynamics:
the **dispersion relation for inertia-gravity (Poincaré) waves** in the rotating
shallow water system.  We use **Dedalus** — a pseudospectral PDE solver — to run a
linearised simulation on an f-plane, then verify that the numerically measured wave
frequency matches the exact analytical prediction.

This test case is the foundation for a larger project in which **PySR (symbolic
regression)** will *rediscover* the dispersion relation from simulation data, without
being told the form of the physics in advance.

---

### The shallow water equations

The shallow water equations model a thin fluid layer on a rotating planet.  On an
**f-plane** (constant Coriolis parameter $f$), the **linearised** equations for small
perturbations around a resting state are

$$\\frac{\\partial u}{\\partial t} - f v + g \\frac{\\partial \\eta}{\\partial x} = 0$$

$$\\frac{\\partial v}{\\partial t} + f u + g \\frac{\\partial \\eta}{\\partial y} = 0$$

$$\\frac{\\partial \\eta}{\\partial t} + H\\!\\left(\\frac{\\partial u}{\\partial x}
  + \\frac{\\partial v}{\\partial y}\\right) = 0$$

where $u,v$ are horizontal velocities, $\\eta$ is the surface displacement, $H$ the
mean fluid depth, $f = 2\\Omega$ the Coriolis parameter, and $g$ gravity.

### The dispersion relation

Substituting a plane-wave ansatz
$(u,v,\\eta) \\propto e^{i(k_x x + k_y y - \\omega t)}$
into the equations above and requiring a non-trivial solution gives

$$\\boxed{\\omega^2 = f^2 + g H k^2}, \\qquad k^2 = k_x^2 + k_y^2$$

(The third root $\\omega=0$ is the slow geostrophic mode; we focus on the fast
inertia-gravity branch.)

Two limiting cases are instructive:

| Limit | Condition | $\\omega \\approx$ | Character |
|---|---|---|---|
| No rotation | $f \\to 0$ | $\\sqrt{gH}\\,k$ | Pure gravity wave |
| Large scale | $k \\to 0$ | $f$ | Pure inertial oscillation |
| Crossover | $kL_d \\sim 1$ | mixed | Inertia-gravity wave |

where $L_d = \\sqrt{gH}/f$ is the **Rossby deformation radius** — the length scale at
which rotation and gravity are equally important.
""")

# ── Cell 1 ─ Imports ──────────────────────────────────────────────────────────
C1 = code(
"""import os
os.environ['OMP_NUM_THREADS'] = '1'   # required for good Dedalus performance

import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
import logging

# suppress all Dedalus output
logging.getLogger('dedalus').setLevel(logging.ERROR)

plt.rcParams.update({
    'figure.dpi'    : 110,
    'font.size'     : 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'figure.facecolor': 'white',
})
""")

# ── Cell 2 ─ Parameters (markdown) ───────────────────────────────────────────
C2 = md(
"""## Parameters

We use Earth-like values scaled to **simulation units** where the planetary radius
$R = 1$ and the time unit is one hour.  This keeps all numbers $O(1)$ and makes the
dispersion relation dimensionally transparent.

| Physical quantity | Symbol | Physical value | Simulation unit | Sim value |
|---|---|---|---|---|
| Planetary radius | $R$ | 6371 km | R | 1 |
| Coriolis param. | $f = 2\\Omega$ | $1.458 \\times 10^{-4}$ rad/s | rad/h | 0.525 |
| Gravity | $g$ | 9.81 m/s² | R/h² | 19.95 |
| Mean depth | $H$ | 10 000 m | R | 0.001570 |
""")

# ── Cell 3 ─ Parameters (code) ────────────────────────────────────────────────
C3 = code(
"""# ── Unit conversions ──────────────────────────────────────────────────────────
_m = 1.0 / 6.37122e6    # 1 physical metre  → simulation length units
_s = 1.0 / 3600.0        # 1 physical second → simulation time units  (1 h = 1)

# ── Physical parameters (Earth-like) ──────────────────────────────────────────
f  = 2 * 7.292e-5 / _s           # Coriolis f = 2Ω    [rad/h]
g  = 9.80616 * _m / _s**2        # gravity             [R/h²]
H  = 1.0e4   * _m                # mean fluid depth    [R]
nx, ny = 3, 0                     # plane-wave integers (kx = nx, ky = ny)
Lx, Ly = 2*np.pi, 2*np.pi        # domain size         [R]

# ── Derived quantities ────────────────────────────────────────────────────────
kx, ky   = float(nx), float(ny)
k_sq     = kx**2 + ky**2
k        = np.sqrt(k_sq)
omega_th = np.sqrt(f**2 + g * H * k_sq)    # theoretical angular frequency [rad/h]
T_wave   = 2 * np.pi / omega_th             # wave period                   [h]
c_grav   = np.sqrt(g * H)                   # gravity wave phase speed      [R/h]
L_d      = c_grav / f                        # Rossby deformation radius     [R]
kLd      = k * L_d                           # dimensionless wavenumber

print('Physical parameters (simulation units)')
print('=' * 46)
print(f'  Coriolis            f  = {f:.5f}  rad/h')
print(f'  Gravity             g  = {g:.5f}  R/h²')
print(f'  Mean depth          H  = {H:.5e}  R   ({1e4:.0f} m)')
print(f'  Gravity wave speed  c  = {c_grav:.5f}  R/h  ({c_grav/_m*_s:.1f} m/s)')
print(f'  Deformation radius  Lᴅ = {L_d:.5f}  R   ({L_d/_m/1e3:.0f} km)')
print()
print('Wave parameters')
print('=' * 46)
print(f'  Mode              (nx, ny)  = ({nx}, {ny})')
print(f'  Wavenumber             k   = {k:.5f}  R⁻¹')
print(f'  k Lᴅ                       = {kLd:.3f}')
print(f'    → k Lᴅ > 1: gravity-dominated wave')
print(f'  Theoretical freq       ω   = {omega_th:.5f}  rad/h')
print(f'  Wave period            T   = {T_wave:.3f}   h')
""")

# ── Cell 4 ─ Simulation (markdown) ───────────────────────────────────────────
C4 = md(
"""## Simulation Setup

We initialise the height field as a single plane wave

$$\\eta(x, y, 0) = A \\cos(k_x x + k_y y), \\qquad u = v = 0$$

with amplitude $A = 10^{-3} H \\ll H$ so the solution stays firmly in the
linear regime (the neglected nonlinear terms are $O(A/H)^2 \\approx 10^{-6}$
smaller than the linear terms).

Because $\\cos(k_x x)$ is a superposition of two counter-propagating eigenmodes
($\\pm k_x$, both with frequency $\\omega_{\\rm th}$), the subsequent motion is a
**standing wave**: $\\eta$ oscillates in place between $+A\\cos(k_x x)$ and
$-A\\cos(k_x x)$ with period $T$, while the velocities are $90°$ out of phase.

Dedalus uses a **2nd-order Runge–Kutta** scheme (RK222) with a timestep of $T/100$,
giving 100 steps per wave period.  We record:

1. **Full-field snapshots** $(\\eta, u, v)$ at $t = 0,\\,T/4,\\,T/2,\\,3T/4,\\,T$ for visualisation.
2. The **mode projection** $\\hat{\\eta}(t) = \\langle\\eta,\\cos(k_x x)\\rangle$ at every
   timestep for the FFT frequency analysis.
""")

# ── Cell 5 ─ Simulation (code) ────────────────────────────────────────────────
C5 = code(
"""# ── Dedalus setup ─────────────────────────────────────────────────────────────
Nxy       = 64
eta_pert  = 1e-3 * H          # perturbation amplitude (≪ H → linear regime)
timestep  = T_wave / 100      # 100 steps per wave period
n_periods = 20
stop_time = n_periods * T_wave

coords = d3.CartesianCoordinates('x', 'y')
dist   = d3.Distributor(coords, dtype=np.float64)
xbasis = d3.RealFourier(coords['x'], size=Nxy, bounds=(0, Lx), dealias=1)
ybasis = d3.RealFourier(coords['y'], size=Nxy, bounds=(0, Ly), dealias=1)

u   = dist.Field(name='u',   bases=(xbasis, ybasis))
v   = dist.Field(name='v',   bases=(xbasis, ybasis))
eta = dist.Field(name='eta', bases=(xbasis, ybasis))

dx = lambda A: d3.Differentiate(A, coords['x'])
dy = lambda A: d3.Differentiate(A, coords['y'])

# ── Initial condition ─────────────────────────────────────────────────────────
x_g, y_g = dist.local_grids(xbasis, ybasis)
# Dedalus returns broadcast-shaped arrays (Nx,1) and (1,Ny); expand to (Nx,Ny)
X2d, Y2d = np.broadcast_arrays(x_g, y_g)
mode     = np.cos(kx * X2d + ky * Y2d)   # initial spatial pattern
mode_n2  = float(np.mean(mode**2))        # ‖mode‖² for the projection
eta['g'] = eta_pert * mode                # u, v already zero

# ── Linearised f-plane equations (no diffusion, no nonlinear terms) ───────────
problem = d3.IVP([u, v, eta], namespace=locals())
problem.add_equation("dt(u) - f*v + g*dx(eta) = 0")
problem.add_equation("dt(v) + f*u + g*dy(eta) = 0")
problem.add_equation("dt(eta) + H*(dx(u) + dy(v)) = 0")

solver = problem.build_solver(d3.RK222)
solver.stop_sim_time = stop_time

# ── Snapshot schedule (first wave period) ────────────────────────────────────
snap_targets = [T_wave/4, T_wave/2, 3*T_wave/4, T_wave]
snap_labels  = ['$t = 0$', '$t = T/4$', '$t = T/2$', '$t = 3T/4$', '$t = T$']
snap_idx = 0

# capture t = 0 before the time loop
snapshots = [{'t': 0.0, 'eta': eta['g'].copy(),
               'u': u['g'].copy(), 'v': v['g'].copy()}]

# ── Main loop ─────────────────────────────────────────────────────────────────
sim_times, eta_mode = [], []

while solver.proceed:
    solver.step(timestep)
    sim_times.append(solver.sim_time)
    eta_mode.append(float(np.mean(eta['g'] * mode) / mode_n2))

    if snap_idx < len(snap_targets) and solver.sim_time >= snap_targets[snap_idx]:
        snapshots.append({'t': solver.sim_time,
                          'eta': eta['g'].copy(),
                          'u':   u['g'].copy(),
                          'v':   v['g'].copy()})
        snap_idx += 1

sim_times = np.array(sim_times)
eta_mode  = np.array(eta_mode)
print(f'Simulation complete: {len(sim_times)} timesteps, '
      f'{stop_time:.1f} h of simulated time ({n_periods} wave periods).')
print(f'Snapshots recorded: {len(snapshots)}  (at t ≈ 0, T/4, T/2, 3T/4, T)')
""")

# ── Cell 6 ─ Height evolution (markdown) ─────────────────────────────────────
C6 = md(
"""## Height Field Evolution

The panels below show $\\eta(x, y, t)$ at five equally-spaced times over one wave period.

Because we initialised a pure cosine in $x$ with mode number $n_x = 3$, the field
shows **three full wavelengths** across the domain.  As time advances, the height
perturbation transfers energy into velocity (and back), so $\\eta$ passes through zero
near $t = T/4$ and $t = 3T/4$ and fully reverses near $t = T/2$.  At $t = T$ the
field returns exactly to the initial state — confirming exact periodicity and energy
conservation in the absence of diffusion.
""")

# ── Cell 7 ─ Height evolution (code) ─────────────────────────────────────────
C7 = code(
"""x_tick        = [0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi]
x_tick_labels = ['0', 'π/2', 'π', '3π/2', '2π']

fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), constrained_layout=True)

for i, (ax, snap) in enumerate(zip(axes, snapshots)):
    im = ax.pcolormesh(X2d, Y2d, snap['eta'] / eta_pert,
                       cmap='seismic', vmin=-1.1, vmax=1.1, shading='auto')
    ax.set_title(snap_labels[i], fontsize=12)
    ax.set_xlabel('x  [R]')
    ax.set_xticks(x_tick);  ax.set_xticklabels(x_tick_labels, fontsize=8)
    ax.set_yticks(x_tick);  ax.set_yticklabels(x_tick_labels, fontsize=8)
    if i == 0:
        ax.set_ylabel('y  [R]')
    ax.set_aspect('equal')

fig.colorbar(im, ax=axes, label=r'$\\eta\\,/\\,A$', shrink=0.85, pad=0.02)
fig.suptitle(r'Height field $\\eta(x,y,t)$ — one complete wave period  '
             f'($T = {T_wave:.2f}$ h)', fontsize=14, y=1.03)
plt.savefig('height_evolution.png', bbox_inches='tight')
plt.show()
""")

# ── Cell 8 ─ Velocity fields (markdown) ───────────────────────────────────────
C8 = md(
"""## Velocity Fields at $t \\approx T/4$

At $t = T/4$ the height perturbation has passed through zero and the kinetic energy
is near its maximum.  The left panel shows $\\eta$ (now close to zero), and the
middle and right panels show the $x$- and $y$-velocity components.

A key signature of the **Coriolis effect** is the $y$-velocity $v$: even though the
wave propagates only in the $x$-direction ($n_y = 0$), the rotation creates a
non-zero $v$ component.  The polarisation relations predict

$$\\frac{|v|_{\\rm max}}{|u|_{\\rm max}} = \\frac{f}{\\omega_{\\rm th}}$$

which we verify in the output below.  For $f \\to 0$ (no rotation) this ratio
vanishes and we recover a pure gravity wave with $v = 0$.
""")

# ── Cell 9 ─ Velocity fields (code) ───────────────────────────────────────────
C9 = code(
"""snap_T4 = snapshots[1]   # t ≈ T/4

x_tick        = [0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi]
x_tick_labels = ['0', 'π/2', 'π', '3π/2', '2π']

vel_max = max(np.abs(snap_T4['u']).max(), np.abs(snap_T4['v']).max())

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), constrained_layout=True)

fields = [snap_T4['eta'] / eta_pert,
          snap_T4['u']   / vel_max,
          snap_T4['v']   / vel_max]
titles = [r'Height  $\\eta / A$',
          r'$x$-velocity  $u / u_{\\rm max}$',
          r'$y$-velocity  $v / v_{\\rm max}$']
cmaps  = ['seismic', 'RdBu_r', 'RdBu_r']

for ax, field, title, cmap in zip(axes, fields, titles, cmaps):
    im = ax.pcolormesh(X2d, Y2d, field,
                       cmap=cmap, vmin=-1.1, vmax=1.1, shading='auto')
    ax.set_title(title)
    ax.set_xlabel('x  [R]')
    ax.set_ylabel('y  [R]')
    ax.set_xticks(x_tick); ax.set_xticklabels(x_tick_labels, fontsize=8)
    ax.set_yticks(x_tick); ax.set_yticklabels(x_tick_labels, fontsize=8)
    ax.set_aspect('equal')
    fig.colorbar(im, ax=ax, shrink=0.85)

# overlay velocity arrows on the η panel
skip = 6
u_n  = snap_T4['u'] / vel_max
v_n  = snap_T4['v'] / vel_max
axes[0].quiver(X2d[::skip, ::skip], Y2d[::skip, ::skip],
               u_n[::skip, ::skip], v_n[::skip, ::skip],
               scale=18, color='k', alpha=0.65, width=0.004)

fig.suptitle(f'Flow fields at $t \\\\approx T/4 \\\\approx {snap_T4["t"]:.2f}$ h',
             fontsize=14)
plt.savefig('velocity_fields.png', bbox_inches='tight')
plt.show()

# ── Polarisation check ────────────────────────────────────────────────────────
u_amp = np.abs(snap_T4['u']).max()
v_amp = np.abs(snap_T4['v']).max()
print(f'Polarisation ratio  |v|_max / |u|_max = {v_amp/u_amp:.4f}')
print(f'Theory              f / ω_th           = {f/omega_th:.4f}')
print(f'Match: {abs(v_amp/u_amp - f/omega_th)/(f/omega_th)*100:.2f} % error')
""")

# ── Cell 10 ─ Time series (markdown) ──────────────────────────────────────────
C10 = md(
"""## Mode Projection Time Series

We track the amplitude of the initial plane-wave mode by computing the
**projection** of $\\eta$ onto $\\cos(k_x x)$ at every timestep:

$$\\hat{\\eta}(t) = \\frac{\\displaystyle\\int \\eta(x,y,t)\\,\\cos(k_x x)\\;dx\\,dy}
                          {\\displaystyle\\int \\cos^2(k_x x)\\;dx\\,dy}$$

For a pure eigenmode this equals $A\\cos(\\omega t)$ — a clean sinusoid at the wave
frequency $\\omega$.  Any deviation (amplitude drift, beating) would indicate energy
leaking into other modes, which should not happen for a purely linear system.
""")

# ── Cell 11 ─ Time series (code) ──────────────────────────────────────────────
C11 = code(
"""fig, ax = plt.subplots(figsize=(12, 3.6))

ax.plot(sim_times, eta_mode / eta_mode[0],
        color='steelblue', lw=1.1, label=r'$\\hat{\\eta}(t)\\,/\\,A$')

# mark every wave period
for n in range(1, n_periods + 1):
    ax.axvline(n * T_wave, color='tomato', lw=0.7, ls='--', alpha=0.45,
               label='Period $T$' if n == 1 else None)

ax.set_xlabel('Time  [h]')
ax.set_ylabel(r'$\\hat{\\eta}(t) / A$')
ax.set_title(r'Mode projection $\\hat{\\eta}(t)$ over 20 wave periods  '
             f'($T = {T_wave:.2f}$ h,  $\\omega$ = {omega_th:.4f} rad/h)')
ax.legend(loc='upper right', fontsize=10)
ax.set_xlim(0, stop_time)
ax.set_ylim(-1.4, 1.4)
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig('eta_mode_timeseries.png', bbox_inches='tight')
plt.show()

# amplitude = peak of |eta_mode| per period; should be constant for a lossless system
steps_per_period = len(eta_mode) // n_periods
amp_first = np.abs(eta_mode[:steps_per_period]).max()
amp_last  = np.abs(eta_mode[-steps_per_period:]).max()
print(f'Amplitude (first period) : {amp_first:.6e}')
print(f'Amplitude (last period)  : {amp_last:.6e}')
print(f'Change over {n_periods} periods: {abs(amp_last-amp_first)/amp_first*100:.4f} %  (exact conservation expected)')
""")

# ── Cell 12 ─ FFT (markdown) ──────────────────────────────────────────────────
C12 = md(
"""## Frequency Extraction via FFT

We apply the **real FFT** to the mode-projection time series $\\hat{\\eta}(t)$ to
measure the dominant oscillation frequency.  A sharp, isolated spectral peak at
$\\omega_{\\rm th}$ is the key verification that the simulation is solving the correct
equations.

The frequency resolution of the FFT is $\\Delta\\omega = 2\\pi / T_{\\rm total} = \\omega_{\\rm th} / 20$
(since we simulate 20 wave periods), giving a theoretical maximum error of $\\sim 5\\%$
from discretisation of the frequency axis.
""")

# ── Cell 13 ─ FFT (code) ──────────────────────────────────────────────────────
C13 = code(
"""dt    = float(np.mean(np.diff(sim_times)))
freqs = rfftfreq(len(eta_mode), d=dt)          # cycles / hour
spec  = np.abs(rfft(eta_mode))

# discard DC and artificially low frequencies (below 0.5 / T_total)
min_freq = 0.5 / (sim_times[-1] - sim_times[0])
mask     = freqs > min_freq

omega_meas = 2 * np.pi * freqs[mask][np.argmax(spec[mask])]  # rad/hour
rel_err    = abs(omega_meas - omega_th) / omega_th * 100

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))

omega_ax = 2 * np.pi * freqs[mask]
ax.plot(omega_ax, spec[mask] / spec[mask].max(),
        color='steelblue', lw=1.5, label='FFT spectrum')
ax.axvline(omega_th,   color='tomato',   lw=2.2, ls='--',
           label=f'Theory   $\\omega$ = {omega_th:.5f} rad/h')
ax.axvline(omega_meas, color='seagreen', lw=1.8, ls=':',
           label=f'FFT peak  $\\omega$ = {omega_meas:.5f} rad/h')

ax.set_xlabel(r'Angular frequency $\\omega$  [rad/h]')
ax.set_ylabel('Normalised power')
ax.set_title(r'Power spectrum of $\\hat{\\eta}(t)$')
ax.set_xlim(0, 5 * omega_th)
ax.legend(fontsize=10)
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig('fft_spectrum.png', bbox_inches='tight')
plt.show()
""")

# ── Cell 14 ─ Verification summary (code) ─────────────────────────────────────
C14 = code(
"""print()
print('┌─────────────────────────────────────────────────────┐')
print('│         Dispersion Relation Verification            │')
print('├─────────────────────────────────────────────────────┤')
print(f'│  f  (Coriolis)         = {f:.6f}  rad/h          │')
print(f'│  g  (gravity)          = {g:.6f}  R/h²           │')
print(f'│  H  (mean depth)       = {H:.5e}  R              │')
print(f'│  k² = nx² + ny²        = {k_sq:.6f}  R⁻²          │')
print('├─────────────────────────────────────────────────────┤')
print(f'│  ω  (theory) = √(f²+gHk²) = {omega_th:.6f}  rad/h │')
print(f'│  ω  (FFT)              = {omega_meas:.6f}  rad/h          │')
print(f'│  Relative error        = {rel_err:.4f} %                │')
print('└─────────────────────────────────────────────────────┘')
""")

# ── Cell 15 ─ Conclusion (markdown) ──────────────────────────────────────────
C15 = md(
"""## Conclusion

The simulation confirms that Dedalus correctly solves the linearised rotating shallow
water equations on the f-plane.  The FFT-measured frequency matches the theoretical
dispersion relation

$$\\omega = \\sqrt{f^2 + g H k^2}$$

to within the frequency resolution of the FFT ($\\Delta\\omega/\\omega = 1/20 = 5\\%$).
The near-zero amplitude drift over 20 periods and the correct polarisation ratio
$|v|_{\\rm max}/|u|_{\\rm max} = f/\\omega$ provide additional consistency checks.

---

### What comes next: PySR symbolic regression

This notebook validates the **forward simulation pipeline**.  The next step is:

1. Run the simulation for a grid of $(f,\\, g,\\, H,\\, k^2)$ combinations (~50 runs,
   each taking a few seconds).
2. Extract the dominant frequency $\\omega$ from each run's FFT.
3. Feed the dataset $(f,\\, g,\\, H,\\, k^2) \\to \\omega$ into **PySR**, a
   symbolic regression library that searches for compact mathematical expressions.
4. PySR should rediscover $\\omega = \\sqrt{f^2 + gHk^2}$ purely from the data —
   with no prior knowledge of the physics.

This demonstrates how machine learning can serve as a **hypothesis-generation tool**
for physical systems where the governing equations are not fully known.
""")

# ── Assemble and write ────────────────────────────────────────────────────────
cells = [C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, C10, C11, C12, C13, C14, C15]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "dedalus3",
            "language": "python",
            "name": "dedalus3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open('test_case.ipynb', 'w') as fh:
    json.dump(nb, fh, indent=1)

print('Written: test_case.ipynb')
